# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils.blackwell_helpers as sm100_utils
import torch
from cutlass import BFloat16, Float32, Int32, Int64
from cutlass.cute.nvgpu import OperandMajorMode, tcgen05
from dense_common import block_ranges, gptr, key_match64, ld, st, st4z

DH_ = 128
BK = 64
BQ = 64
NT = 512
TRW_MAX = 256
LOG2E = 1.4426950408889634
LN2 = 0.6931471805599453
LIST_EPS = 1e-12
CSR_TILE = 128
TM_SA = 0
TM_SB = 64
TM_PA = 128
TM_PB = 192
TM_V = 256
TM_K = 320
TM_Q = 0
TM_MV = 384
TM_MK = 448
TERMS = ((2, 0), (0, 2), (1, 1), (1, 0), (0, 1), (0, 0))
KV_PIECE = BK * DH_
PS_PIECE = BK * BQ
ATTN_CUTOFF_SMOOTH = True
CM_DELTA = 0.5
_CM_KNEE = 8.0
_CM_W = 2.0
_CM_K = -2.0 * 1.4426950408889634 / _CM_W


@cute.jit
def cut_taper(d, c, dl):
    rdl = Float32(1.0 / CM_DELTA)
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
def env_d2_bf(d2: Float32, rc: Float32, l2rc: Float32, a: Float32, b: Float32, c1sq: Float32):
    d2z = d2 > Float32(LIST_EPS)
    inside = d2 < c1sq
    d2s = d2 if d2z else Float32(1.0)
    l2x = Float32(0.5) * cute.math.log2(d2s, approx=True, ftz=True) + l2rc
    u0 = cute.math.exp2((a - Float32(2.0)) * l2x + (l2rc + l2rc), approx=True, ftz=True)
    t = u0 * d2 if d2z else Float32(0.0)
    inner = Float32(1.0) - t
    ipos = inner > Float32(0.0)
    ins = inner if ipos else Float32(1.0)
    l2i = cute.math.log2(ins, approx=True, ftz=True)
    p0 = cute.math.exp2((b - Float32(1.0)) * l2i, approx=True, ftz=True)
    ipm1 = p0 if ipos else Float32(0.0)
    env = ipm1 * inner
    g_ = b * ipm1 * a
    k_ = g_ * t
    ddv_d = -g_ * u0
    dc = k_ * rc
    da = -b * ipm1 * t * (l2x * Float32(LN2))
    db = env * (l2i * Float32(LN2))
    z = Float32(0.0)
    return (
        env if inside else z,
        ddv_d if inside and d2z else z,
        dc if inside else z,
        da if inside else z,
        db if inside else z,
    )


@cute.jit
def swz_off(r: Int32, c: Int32):
    return r * 64 + (c % 64 ^ r % 8 * 8) + c // 64 * 4096


@cute.jit
def bf2_word(v: cute.TensorSSA):
    wv = cute.make_rmem_tensor(cute.make_layout(1), Int32)
    wv.store(cute.TensorSSA(cute.arch.cvt_f32x2_bf16x2(v), (2,), BFloat16).bitcast(Int32))
    w = wv[0]
    u = cute.make_rmem_tensor(cute.make_layout(2), Int32)
    u[0] = w << 16
    u[1] = w & Int32(-65536)
    return (w, u.load().bitcast(Float32))


@cute.jit
def split_words(x0: Float32, x1: Float32):
    f2 = cute.make_rmem_tensor(cute.make_layout(2), Float32)
    f2[0] = x0
    f2[1] = x1
    x = f2.load()
    wh, hf = bf2_word(x)
    r1 = x - hf
    wm, mf = bf2_word(r1)
    r2 = r1 - mf
    u2 = cute.make_rmem_tensor(cute.make_layout(1), Int32)
    u2.store(cute.TensorSSA(cute.arch.cvt_f32x2_bf16x2(r2), (2,), BFloat16).bitcast(Int32))
    wl = u2[0]
    return (wh, wm, wl)


@cute.jit
def bptr(t: cute.Tensor, off_bf16, dtype: cutlass.Constexpr, align: cutlass.Constexpr[int]):
    return cute.make_ptr(
        dtype, t.iterator.toint() + off_bf16 * Int64(2), t.memspace, assumed_align=align
    )


@cute.jit
def split_store8(
    s_t: cute.Tensor, off: Int32, v: cute.Tensor, piece_stride: cutlass.Constexpr[int]
):
    b = cute.make_rmem_tensor(cute.make_layout(12), Int32)
    for k in cutlass.range_constexpr(4):
        wh, wm, wl = split_words(v[2 * k], v[2 * k + 1])
        b[k] = wh
        b[4 + k] = wm
        b[8 + k] = wl
    for pc in cutlass.range_constexpr(3):
        cute.autovec_copy(
            cute.make_tensor(b.iterator + 4 * pc, cute.make_layout(4)),
            cute.make_tensor(bptr(s_t, off + pc * piece_stride, Int32, 16), cute.make_layout(4)),
        )


@cute.jit
def split_store2(
    s_t: cute.Tensor, off: Int32, a0: Float32, a1: Float32, piece_stride: cutlass.Constexpr[int]
):
    wh, wm, wl = split_words(a0, a1)
    bptr(s_t, off, Int32, 4).store(wh)
    bptr(s_t, off + piece_stride, Int32, 4).store(wm)
    bptr(s_t, off + 2 * piece_stride, Int32, 4).store(wl)


@cute.jit
def load_split_rows(
    mX: cute.Tensor, xbase, xs_n: Int32, r0: Int32, nrows: Int32, s_t: cute.Tensor, tidx: Int32
):
    for it in cutlass.range_constexpr(BK * DH_ // 8 // NT):
        idx = it * NT + tidx
        rr = idx // (DH_ // 8)
        cc = idx % (DH_ // 8) * 8
        f8 = cute.make_rmem_tensor(cute.make_layout(8), Float32)
        f8.fill(0.0)
        if r0 + rr < nrows:
            g = xbase + Int64(r0 + rr) * Int64(xs_n) + Int64(cc)
            cute.autovec_copy(cute.make_tensor(gptr(mX, g, Float32, 32), cute.make_layout(8)), f8)
        split_store8(s_t, swz_off(rr, cc), f8, KV_PIECE)


RDP0 = 256
DV_WARP = 8
SCAN0 = 128
QCAP = 256


@cute.jit
def gather_rows(
    mX: cute.Tensor, xbase, xs_n: Int32, s_ids: cute.Tensor, ib: Int32, tidx: Int32, f: cute.Tensor
):
    for it in cutlass.range_constexpr(BQ * DH_ // 8 // NT):
        idx = it * NT + tidx
        rr = idx // (DH_ // 8)
        cc = idx % (DH_ // 8) * 8
        rid = s_ids[ib * BQ + rr]
        ridv = rid if rid >= 0 else s_ids[ib * BQ]
        g = xbase + Int64(ridv) * Int64(xs_n) + Int64(cc)
        cute.autovec_copy(
            cute.make_tensor(gptr(mX, g, Float32, 32), cute.make_layout(8)),
            cute.make_tensor(f.iterator + it * 8, cute.make_layout(8)),
        )


@cute.jit
def split_rows(f: cute.Tensor, s_t: cute.Tensor, tidx: Int32):
    for it in cutlass.range_constexpr(BQ * DH_ // 8 // NT):
        idx = it * NT + tidx
        rr = idx // (DH_ // 8)
        cc = idx % (DH_ // 8) * 8
        split_store8(
            s_t,
            swz_off(rr, cc),
            cute.make_tensor(f.iterator + it * 8, cute.make_layout(8)),
            KV_PIECE,
        )


@cute.jit
def promote_tmem(
    ldKV: cute.TiledCopy,
    stKV: cute.TiledCopy,
    tLpart: cute.Tensor,
    tLmain: cute.Tensor,
    tSmain: cute.Tensor,
    cKV: cute.Tensor,
):
    vp = cute.make_rmem_tensor(cKV.shape, Float32)
    vm = cute.make_rmem_tensor(cKV.shape, Float32)
    cute.copy(ldKV, tLpart, vp)
    cute.copy(ldKV, tLmain, vm)
    cute.arch.fence_view_async_tmem_load()
    for e in cutlass.range_constexpr(cute.size(cKV)):
        vm[e] = vm[e] + vp[e]
    cute.copy(stKV, vm, tSmain)
    cute.arch.fence_view_async_tmem_store()


@cute.jit
def rowdpos_tail(
    sPS: cute.Tensor,
    s_mp: cute.Tensor,
    s_ids: cute.Tensor,
    s_kp: cute.Tensor,
    mDpos: cute.Tensor,
    pb: Int32,
    p64,
    N64,
    row0: Int32,
    tidx: Int32,
):
    sPf = cute.make_tensor(
        cute.recast_ptr(sPS.iterator, dtype=Float32), cute.make_layout(BK * 65 + 8 * BQ * 3)
    )
    qr = tidx % BQ
    hf = tidx // BQ
    rpx = s_mp[(pb * BQ + qr) * 3]
    rpy = s_mp[(pb * BQ + qr) * 3 + 1]
    rpz = s_mp[(pb * BQ + qr) * 3 + 2]
    sx = Float32(0.0)
    sy = Float32(0.0)
    sz = Float32(0.0)
    for kk in cutlass.range_constexpr(BK // 8):
        kr = hf * (BK // 8) + kk
        cf_ = sPf[kr * 65 + qr]
        sx = sx + cf_ * (rpx - s_kp[kr * 4])
        sy = sy + cf_ * (rpy - s_kp[kr * 4 + 1])
        sz = sz + cf_ * (rpz - s_kp[kr * 4 + 2])
    sPf[BK * 65 + hf * (BQ * 3) + qr * 3] = sx
    sPf[BK * 65 + hf * (BQ * 3) + qr * 3 + 1] = sy
    sPf[BK * 65 + hf * (BQ * 3) + qr * 3 + 2] = sz
    cute.arch.barrier()
    t3 = tidx - RDP0
    if t3 >= 0 and t3 < BQ * 3:
        rid = s_ids[pb * BQ + t3 // 3]
        if rid >= 0:
            acc3 = Float32(0.0)
            for g8 in cutlass.range_constexpr(8):
                acc3 = acc3 + sPf[BK * 65 + g8 * (BQ * 3) + t3]
            cute.arch.atomic_add(
                mDpos.iterator + (p64 * N64 + Int64(row0 + rid)) * Int64(3) + Int64(t3 % 3), acc3
            )
    cute.arch.barrier()


@cute.jit
def tile_advance(
    tc: Int32,
    s_bits: cute.Tensor,
    TR: Int32,
    rst: Int32,
    tpi: cute.Tensor,
    tpf: cute.Tensor,
    mHm: cute.Tensor,
    mAmask: cute.Tensor,
    mSid: cute.Tensor,
    mPos: cute.Tensor,
    p64,
    h64,
    N64,
    NR64,
    NR: Int32,
    row0: Int32,
    tidx: Int32,
    HL: cutlass.Constexpr[int],
):
    H = 2 * HL
    more = Int32(1)
    while tc < TR and more != 0:
        rt = tc + rst
        if rt >= TR:
            rt = rt - TR
        if s_bits[rt // 32] >> rt % 32 & Int32(1) != 0:
            more = Int32(0)
        else:
            tc = tc + 1
    if tc < TR:
        if tidx >= SCAN0 and tidx < SCAN0 + CSR_TILE:
            rt = tc + rst
            if rt >= TR:
                rt = rt - TR
            r = rt * CSR_TILE + (tidx - SCAN0)
            tpi[0] = Int32(0)
            tpi[1] = Int32(-1)
            tpf.fill(0.0)
            if r < NR:
                rowc = p64 * N64 + Int64(row0 + r)
                tpf[0] = ld(mHm, (p64 * NR64 + Int64(r)) * Int64(H) + h64)
                tpi[0] = ld(mAmask, rowc)
                tpi[1] = ld(mSid, rowc)
                tpf[1] = ld(mPos, rowc * Int64(3))
                tpf[2] = ld(mPos, rowc * Int64(3) + Int64(1))
                tpf[3] = ld(mPos, rowc * Int64(3) + Int64(2))
    return tc


@cute.jit
def produce_chunk(
    qh: Int32,
    qt: Int32,
    tc: Int32,
    cbuf: Int32,
    pbuf: Int32,
    s_bits: cute.Tensor,
    s_q: cute.Tensor,
    s_wc: cute.Tensor,
    s_ids: cute.Tensor,
    s_mrs: cute.Tensor,
    s_mp: cute.Tensor,
    s_ml: cute.Tensor,
    s_md: cute.Tensor,
    s_kr: cute.Tensor,
    s_ks: cute.Tensor,
    tpi: cute.Tensor,
    tpf: cute.Tensor,
    mpi: cute.Tensor,
    mpf: cute.Tensor,
    mHm: cute.Tensor,
    mAmask: cute.Tensor,
    mSid: cute.Tensor,
    mPos: cute.Tensor,
    mLse: cute.Tensor,
    mDelta: cute.Tensor,
    p64,
    h64,
    N64,
    NR64,
    NR: Int32,
    row0: Int32,
    TR: Int32,
    rst: Int32,
    cut2: Float32,
    tidx: Int32,
    lane: Int32,
    wi: Int32,
    HL: cutlass.Constexpr[int],
):
    H = 2 * HL
    ts = tidx - SCAN0
    if pbuf >= 0:
        if ts >= 0 and ts < BQ:
            s_mrs[pbuf * BQ + ts] = mpi[0]
            s_ml[pbuf * BQ + ts] = mpf[0] * Float32(LOG2E)
            s_md[pbuf * BQ + ts] = mpf[1]
            s_mp[(pbuf * BQ + ts) * 3] = mpf[2]
            s_mp[(pbuf * BQ + ts) * 3 + 1] = mpf[3]
            s_mp[(pbuf * BQ + ts) * 3 + 2] = mpf[4]
    while qh - qt < BQ and tc < TR:
        rt = tc + rst
        if rt >= TR:
            rt = rt - TR
        fl = Int32(0)
        sc = Int32(0)
        if ts >= 0 and ts < CSR_TILE:
            sdv = tpi[1]
            mk0, mk1 = key_match64(s_ks, sdv)
            if tpi[0] != 0 and tpf[0] != Float32(0.0) and (sdv >= 0) and ((mk0 | mk1) != 0):
                gap = Float32(0.0)
                for c in cutlass.range_constexpr(3):
                    b_lo = cute.arch.fmin(s_kr[2 + c], s_kr[10 + c])
                    b_hi = cute.arch.fmax(s_kr[5 + c], s_kr[13 + c])
                    g = cute.arch.fmax(
                        cute.arch.fmax(b_lo - tpf[1 + c], tpf[1 + c] - b_hi), Float32(0.0)
                    )
                    gap = gap + g * g
                if gap < cut2:
                    fl = Int32(1)
            sc = fl
            for o in cutlass.range_constexpr(5):
                y = cute.arch.shuffle_sync_up(sc, 1 << o)
                if lane >= 1 << o:
                    sc = sc + y
            if lane == 31:
                s_wc[wi - SCAN0 // 32] = sc
        cute.arch.barrier()
        if ts >= 0 and ts < CSR_TILE:
            if fl != 0:
                off = sc - 1
                for w in cutlass.range_constexpr(CSR_TILE // 32):
                    if w < wi - SCAN0 // 32:
                        off = off + s_wc[w]
                s_q[(qh + off) % QCAP] = rt * CSR_TILE + ts
        qh = qh + s_wc[0] + s_wc[1] + s_wc[2] + s_wc[3]
        cute.arch.barrier()
        tc = tile_advance(
            tc + 1,
            s_bits,
            TR,
            rst,
            tpi,
            tpf,
            mHm,
            mAmask,
            mSid,
            mPos,
            p64,
            h64,
            N64,
            NR64,
            NR,
            row0,
            tidx,
            HL,
        )
    n = qh - qt
    if n > BQ:
        n = Int32(BQ)
    if ts >= 0 and ts < BQ:
        rid = Int32(-1)
        mpi[0] = Int32(-1)
        mpf.fill(0.0)
        if ts < n:
            rid = s_q[(qt + ts) % QCAP]
            rowc = p64 * N64 + Int64(row0 + rid)
            mpi[0] = ld(mSid, rowc)
            mpf[0] = ld(mLse, (p64 * Int64(H) + h64) * NR64 + Int64(rid))
            mpf[1] = ld(mDelta, (p64 * Int64(H) + h64) * NR64 + Int64(rid))
            mpf[2] = ld(mPos, rowc * Int64(3))
            mpf[3] = ld(mPos, rowc * Int64(3) + Int64(1))
            mpf[4] = ld(mPos, rowc * Int64(3) + Int64(2))
        s_ids[cbuf * BQ + ts] = rid
    qt = qt + n
    cute.arch.barrier()
    return (n, qh, qt, tc)


@cute.kernel
def k_dtc(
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
    mRowptr: cute.Tensor,
    mCols: cute.Tensor,
    mDq: cute.Tensor,
    mDk: cute.Tensor,
    mDv: cute.Tensor,
    mDpar: cute.Tensor,
    mDpos: cute.Tensor,
    N: Int32,
    NR: Int32,
    row0: Int32,
    TR: Int32,
    W: Int32,
    scale: Float32,
    NSPLIT: Int32,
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
    sdk_p: Int32,
    sdk_h: Int32,
    sdk_n: Int32,
    sdv_p: Int32,
    sdv_h: Int32,
    sdv_n: Int32,
    mma_s: cute.TiledMma,
    mma_kv: cute.TiledMma,
    mma_q: cute.TiledMma,
    HL: cutlass.Constexpr[int],
    WANT_GEOM: cutlass.Constexpr[bool],
    WANT_PARAMS: cutlass.Constexpr[bool],
    SPLIT: cutlass.Constexpr[bool],
    PDLW: cutlass.Constexpr[bool] = False,
):
    if cutlass.const_expr(PDLW):
        run_body = Int32(1)
        gxd, _, _ = cute.arch.grid_dim()
        bxd, hdd, pdd = cute.arch.block_idx()
        if bxd == gxd - 1:
            run_body = Int32(0)
            if hdd == 0 and pdd == 0:
                cute.arch.griddepcontrol_wait()
        cute.arch.griddepcontrol_launch_dependents()
        if run_body != 0:
            k_dtc_body(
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
                mRowptr,
                mCols,
                mDq,
                mDk,
                mDv,
                mDpar,
                mDpos,
                N,
                NR,
                row0,
                TR,
                W,
                scale,
                NSPLIT,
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
                mma_s,
                mma_kv,
                mma_q,
                HL,
                WANT_GEOM,
                WANT_PARAMS,
                SPLIT,
            )
    else:
        cute.arch.griddepcontrol_launch_dependents()
        k_dtc_body(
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
            mRowptr,
            mCols,
            mDq,
            mDk,
            mDv,
            mDpar,
            mDpos,
            N,
            NR,
            row0,
            TR,
            W,
            scale,
            NSPLIT,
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
            mma_s,
            mma_kv,
            mma_q,
            HL,
            WANT_GEOM,
            WANT_PARAMS,
            SPLIT,
        )


@cute.jit
def k_dtc_body(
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
    mRowptr: cute.Tensor,
    mCols: cute.Tensor,
    mDq: cute.Tensor,
    mDk: cute.Tensor,
    mDv: cute.Tensor,
    mDpar: cute.Tensor,
    mDpos: cute.Tensor,
    N: Int32,
    NR: Int32,
    row0: Int32,
    TR: Int32,
    W: Int32,
    scale: Float32,
    NSPLIT: Int32,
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
    sdk_p: Int32,
    sdk_h: Int32,
    sdk_n: Int32,
    sdv_p: Int32,
    sdv_h: Int32,
    sdv_n: Int32,
    mma_s: cute.TiledMma,
    mma_kv: cute.TiledMma,
    mma_q: cute.TiledMma,
    HL: cutlass.Constexpr[int],
    WANT_GEOM: cutlass.Constexpr[bool],
    WANT_PARAMS: cutlass.Constexpr[bool],
    SPLIT: cutlass.Constexpr[bool],
):
    tidx, _, _ = cute.arch.thread_idx()
    bx, hd, p = cute.arch.block_idx()
    NKB = (N + BK - 1) // BK
    kb = bx % NKB
    sp = bx // NKB
    lane = cute.arch.lane_idx()
    wi = cute.arch.warp_idx()
    _H = 2 * HL
    h = hd + HL
    p64 = Int64(p)
    h64 = Int64(h)
    N64 = Int64(N)
    NR64 = Int64(NR)
    c0 = kb * BK
    ktile = c0 // CSR_TILE
    smem = cutlass.utils.SmemAllocator()
    sK = smem.allocate_tensor(BFloat16, cute.make_layout(3 * KV_PIECE), byte_alignment=1024)
    sV = smem.allocate_tensor(BFloat16, cute.make_layout(3 * KV_PIECE), byte_alignment=1024)
    sQ = smem.allocate_tensor(BFloat16, cute.make_layout(3 * KV_PIECE), byte_alignment=1024)
    sO = smem.allocate_tensor(BFloat16, cute.make_layout(3 * KV_PIECE), byte_alignment=1024)
    sPS = smem.allocate_tensor(BFloat16, cute.make_layout(3 * PS_PIECE), byte_alignment=1024)
    s_bits = smem.allocate_tensor(Int32, cute.make_layout(TRW_MAX), byte_alignment=16)
    s_kp = smem.allocate_tensor(Float32, cute.make_layout(BK * 4), byte_alignment=16)
    s_ks = smem.allocate_tensor(Int32, cute.make_layout(BK), byte_alignment=16)
    s_q = smem.allocate_tensor(Int32, cute.make_layout(QCAP), byte_alignment=16)
    s_ids = smem.allocate_tensor(Int32, cute.make_layout(3 * BQ), byte_alignment=16)
    s_mrs = smem.allocate_tensor(Int32, cute.make_layout(3 * BQ), byte_alignment=16)
    s_mp = smem.allocate_tensor(Float32, cute.make_layout(3 * BQ * 3), byte_alignment=16)
    s_ml = smem.allocate_tensor(Float32, cute.make_layout(3 * BQ), byte_alignment=16)
    s_md = smem.allocate_tensor(Float32, cute.make_layout(3 * BQ), byte_alignment=16)
    s_pr = smem.allocate_tensor(Float32, cute.make_layout(NT // 32 * 3), byte_alignment=16)
    s_kr = smem.allocate_tensor(Float32, cute.make_layout(16), byte_alignment=16)
    s_wc = smem.allocate_tensor(Int32, cute.make_layout(4), byte_alignment=16)
    s_tm = smem.allocate_tensor(Int32, cute.make_layout(4), byte_alignment=16)
    s_mb = smem.allocate_tensor(Int64, cute.make_layout(4), byte_alignment=16)
    c1 = ld(mPar, Int64(4))
    cm_dl = Float32(CM_DELTA)
    cm_c1 = c1
    a1 = ld(mPar, Int64(5))
    b1 = ld(mPar, Int64(6))
    m1 = ld(mPar, Int64(7))
    rc1 = Float32(1.0) / c1
    l2rc1 = cute.math.log2(rc1)
    c1sq = c1 * c1
    sc2 = scale * Float32(LOG2E)
    m2 = m1 * Float32(LOG2E)
    cut2 = c1 * c1 * Float32(1.0001)
    TRW = (TR + 31) // 32
    rpb = p64 * Int64(TR + 1)
    cb = p64 * Int64(W)
    for w in cutlass.range(tidx, TRW, NT):
        s_bits[w] = Int32(0)
    if tidx == 0:
        s_tm[1] = Int32(0)
    cute.arch.barrier()
    e_lo = ld(mRowptr, rpb)
    e_hi = ld(mRowptr, rpb + Int64(TR))
    for eb in cutlass.range(e_lo, e_hi, NT * 4):
        cv = cute.make_rmem_tensor(cute.make_layout(4), Int32)
        for u in cutlass.range_constexpr(4):
            cv[u] = Int32(-1)
            if eb + u * NT + tidx < e_hi:
                cv[u] = ld(mCols, cb + Int64(eb + u * NT + tidx))
        for u in cutlass.range_constexpr(4):
            if cv[u] == ktile:
                e = eb + u * NT + tidx
                lo = Int32(0)
                hi = TR
                for _bs in cutlass.range_constexpr(16):
                    if hi - lo > 1:
                        mid = (lo + hi) // 2
                        if ld(mRowptr, rpb + Int64(mid)) <= e:
                            lo = mid
                        else:
                            hi = mid
                cute.arch.atomic_or(s_bits.iterator + lo // 32, Int32(1) << lo % 32)
                s_tm[1] = Int32(1)
    cute.arch.barrier()
    dense_live = s_tm[1] != 0
    if dense_live and tidx < BK:
        jg = c0 + tidx
        ks = Int32(-2)
        kpx = Float32(0.0)
        kpy = Float32(0.0)
        kpz = Float32(0.0)
        if jg < N:
            rowc = p64 * N64 + Int64(jg)
            if ld(mAmask, rowc) != 0:
                sd = ld(mSid, rowc)
                if sd >= 0:
                    ks = sd
            kpx = ld(mPos, rowc * Int64(3))
            kpy = ld(mPos, rowc * Int64(3) + Int64(1))
            kpz = ld(mPos, rowc * Int64(3) + Int64(2))
        s_ks[tidx] = ks
        s_kp[tidx * 4] = kpx
        s_kp[tidx * 4 + 1] = kpy
        s_kp[tidx * 4 + 2] = kpz
        block_ranges(s_kr, ks >= 0, Int32(0), kpx, kpy, kpz, wi, lane)
    kbase = p64 * Int64(sk_p) + h64 * Int64(sk_h)
    vbase = p64 * Int64(sv_p) + h64 * Int64(sv_h)
    dkbase = p64 * Int64(sdk_p) + h64 * Int64(sdk_h)
    dvbase = p64 * Int64(sdv_p) + h64 * Int64(sdv_h)
    z4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
    z4.fill(0.0)
    if cutlass.const_expr(not SPLIT):
        if not dense_live:
            for it in cutlass.range_constexpr(BK * DH_ // 4 // NT):
                idx = it * NT + tidx
                rr = idx // (DH_ // 4)
                cc = idx % (DH_ // 4) * 4
                if c0 + rr < N:
                    st4z(mDk, dkbase + Int64(c0 + rr) * Int64(sdk_n) + Int64(cc), z4)
                    st4z(mDv, dvbase + Int64(c0 + rr) * Int64(sdv_n) + Int64(cc), z4)
    if dense_live:
        if wi == 0:
            cute.arch.alloc_tmem(512, s_tm.iterator)
        if tidx == 0:
            cute.arch.mbarrier_init(s_mb.iterator, 4)
            cute.arch.mbarrier_init(s_mb.iterator + 1, 1)
            cute.arch.mbarrier_init(s_mb.iterator + 2, 2)
        cute.arch.mbarrier_init_fence()
    cute.arch.barrier()
    if dense_live:
        tmem_ptr = cute.arch.retrieve_tmem_ptr(Float32, 16, s_tm.iterator)
        at_s = cute.make_mma_atom(mma_s.op)
        at_kv = cute.make_mma_atom(mma_kv.op)
        at_q = cute.make_mma_atom(mma_q.op)
        if wi == 0:
            cute.arch.relinquish_tmem_alloc_permit()
        la_s = sm100_utils.make_smem_layout_a(mma_s, (BK, BQ, DH_), BFloat16, 3)
        lb_s = sm100_utils.make_smem_layout_b(mma_s, (BK, BQ, DH_), BFloat16, 3)
        la_kv = sm100_utils.make_smem_layout_a(mma_kv, (DH_, BK, BQ), BFloat16, 3)
        lb_kv = sm100_utils.make_smem_layout_b(mma_kv, (DH_, BK, BQ), BFloat16, 3)
        la_q = sm100_utils.make_smem_layout_a(mma_q, (DH_, BQ, BK), BFloat16, 3)
        lb_q = sm100_utils.make_smem_layout_b(mma_q, (DH_, BQ, BK), BFloat16, 3)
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
            cute.make_tensor(cute.recast_ptr(sO.iterator, lb_s.inner, dtype=BFloat16), lb_s.outer)
        )
        fB_PS = mma_kv.make_fragment_B(
            cute.make_tensor(
                cute.recast_ptr(sPS.iterator, lb_kv.inner, dtype=BFloat16), lb_kv.outer
            )
        )
        fA_dOm = mma_kv.make_fragment_A(
            cute.make_tensor(cute.recast_ptr(sO.iterator, la_kv.inner, dtype=BFloat16), la_kv.outer)
        )
        fA_Qm = mma_kv.make_fragment_A(
            cute.make_tensor(cute.recast_ptr(sQ.iterator, la_kv.inner, dtype=BFloat16), la_kv.outer)
        )
        fA_Km = mma_q.make_fragment_A(
            cute.make_tensor(cute.recast_ptr(sK.iterator, la_q.inner, dtype=BFloat16), la_q.outer)
        )
        fB_dSm = mma_q.make_fragment_B(
            cute.make_tensor(cute.recast_ptr(sPS.iterator, lb_q.inner, dtype=BFloat16), lb_q.outer)
        )
        accS_f = mma_s.make_fragment_C(mma_s.partition_shape_C((BK, BQ)))
        accKV_f = mma_kv.make_fragment_C(mma_kv.partition_shape_C((DH_, BK)))
        accQ_f = mma_q.make_fragment_C(mma_q.partition_shape_C((DH_, BQ)))
        tS = cute.make_tensor(tmem_ptr + TM_SA, accS_f.layout)
        tSb = cute.make_tensor(tmem_ptr + TM_SB, accS_f.layout)
        tdP = cute.make_tensor(tmem_ptr + TM_PA, accS_f.layout)
        tdPb = cute.make_tensor(tmem_ptr + TM_PB, accS_f.layout)
        tdQ = cute.make_tensor(tmem_ptr + TM_Q, accQ_f.layout)
        tdV = cute.make_tensor(tmem_ptr + TM_V, accKV_f.layout)
        tdK = cute.make_tensor(tmem_ptr + TM_K, accKV_f.layout)
        wg = tidx // 128
        t128 = tidx % 128
        epiS = ((cute.size(tS, mode=[0, 0]), cute.size(tS, mode=[0, 1]) // 4),)
        ldS = tcgen05.make_tmem_copy(
            cute.make_copy_atom(tcgen05.Ld16x256bOp(tcgen05.Repetition.x2), Float32),
            cute.zipped_divide(tS, epiS)[None, 0],
        )
        thrS = ldS.get_slice(t128)
        cS = thrS.partition_D(
            cute.zipped_divide(
                mma_s.get_slice(0).partition_C(cute.make_identity_tensor((BK, BQ))), epiS
            )
        )[None, None, wg]
        tLS = thrS.partition_S(cute.zipped_divide(tS, epiS))[None, None, wg]
        tLdP = thrS.partition_S(cute.zipped_divide(tdP, epiS))[None, None, wg]
        tLSb = thrS.partition_S(cute.zipped_divide(tSb, epiS))[None, None, wg]
        tLdPb = thrS.partition_S(cute.zipped_divide(tdPb, epiS))[None, None, wg]
        epiKV = ((cute.size(tdV, mode=[0, 0]), cute.size(tdV, mode=[0, 1]) // 4),)
        ldKV = tcgen05.make_tmem_copy(
            cute.make_copy_atom(tcgen05.Ld32x32bOp(tcgen05.Repetition.x16), Float32),
            cute.zipped_divide(tdV, epiKV)[None, 0],
        )
        thrKV = ldKV.get_slice(t128)
        cKV = thrKV.partition_D(
            cute.zipped_divide(
                mma_kv.get_slice(0).partition_C(cute.make_identity_tensor((DH_, BK))), epiKV
            )
        )[None, None, wg]
        tMV = cute.make_tensor(tmem_ptr + TM_MV, accKV_f.layout)
        tMK = cute.make_tensor(tmem_ptr + TM_MK, accKV_f.layout)
        tLMV = thrKV.partition_S(cute.zipped_divide(tMV, epiKV))[None, None, wg]
        tLMK = thrKV.partition_S(cute.zipped_divide(tMK, epiKV))[None, None, wg]
        stKV = tcgen05.make_tmem_copy(
            cute.make_copy_atom(tcgen05.St32x32bOp(tcgen05.Repetition.x16), Float32),
            cute.zipped_divide(tMV, epiKV)[None, 0],
        )
        thrStKV = stKV.get_slice(t128)
        tSMV = thrStKV.partition_D(cute.zipped_divide(tMV, epiKV))[None, None, wg]
        tSMK = thrStKV.partition_D(cute.zipped_divide(tMK, epiKV))[None, None, wg]
        zk = cute.make_rmem_tensor(cKV.shape, Float32)
        zk.fill(0.0)
        cute.copy(stKV, zk, tSMV)
        cute.copy(stKV, zk, tSMK)
        cute.arch.fence_view_async_tmem_store()
        tLV = thrKV.partition_S(cute.zipped_divide(tdV, epiKV))[None, None, wg]
        tLK = thrKV.partition_S(cute.zipped_divide(tdK, epiKV))[None, None, wg]
        epiQ = ((cute.size(tdQ, mode=[0, 0]), cute.size(tdQ, mode=[0, 1]) // 4),)
        ldQ = tcgen05.make_tmem_copy(
            cute.make_copy_atom(tcgen05.Ld32x32bOp(tcgen05.Repetition.x16), Float32),
            cute.zipped_divide(tdQ, epiQ)[None, 0],
        )
        thrQ = ldQ.get_slice(t128)
        cQ = thrQ.partition_D(
            cute.zipped_divide(
                mma_q.get_slice(0).partition_C(cute.make_identity_tensor((DH_, BQ))), epiQ
            )
        )[None, None, wg]
        tLQ = thrQ.partition_S(cute.zipped_divide(tdQ, epiQ))[None, None, wg]
        NE = cute.size(cS)
        NKV = cute.size(cKV)
        km0 = Int32(cS[0][0])
        km1 = Int32(cS[2][0])
        ks0 = s_ks[km0]
        ks1 = s_ks[km1]
        kx0 = s_kp[km0 * 4]
        ky0 = s_kp[km0 * 4 + 1]
        kz0 = s_kp[km0 * 4 + 2]
        kx1 = s_kp[km1 * 4]
        ky1 = s_kp[km1 * 4 + 1]
        kz1 = s_kp[km1 * 4 + 2]
        kdp = cute.make_rmem_tensor(cute.make_layout(6), Float32)
        kdp.fill(0.0)
        dpa = Float32(0.0)
        dpb = Float32(0.0)
        dpc = Float32(0.0)
        qbase = p64 * Int64(sq_p) + h64 * Int64(sq_h)
        gbase = p64 * Int64(sgo_p) + h64 * Int64(sgo_h)
        dqbase = p64 * Int64(sdq_p) + h64 * Int64(sdq_h)
        sdqn64 = Int64(sdq_n)
        ph1 = Int32(0)
        ph2 = Int32(0)
        ph3 = Int32(0)
        rst = kb % TR
        qh = Int32(0)
        qt = Int32(0)
        tc = Int32(0)
        cnt = Int32(0)
        pfq = cute.make_rmem_tensor(cute.make_layout(BQ * DH_ // NT), Float32)
        pfo = cute.make_rmem_tensor(cute.make_layout(BQ * DH_ // NT), Float32)
        tpi = cute.make_rmem_tensor(cute.make_layout(2), Int32)
        tpf = cute.make_rmem_tensor(cute.make_layout(4), Float32)
        mpi = cute.make_rmem_tensor(cute.make_layout(1), Int32)
        mpf = cute.make_rmem_tensor(cute.make_layout(5), Float32)
        tpi.fill(0)
        tpf.fill(0.0)
        mpi.fill(-1)
        mpf.fill(0.0)
        tc = tile_advance(
            tc,
            s_bits,
            TR,
            rst,
            tpi,
            tpf,
            mHm,
            mAmask,
            mSid,
            mPos,
            p64,
            h64,
            N64,
            NR64,
            NR,
            row0,
            tidx,
            HL,
        )
        n_cur, qh, qt, tc = produce_chunk(
            qh,
            qt,
            tc,
            Int32(0),
            Int32(-1),
            s_bits,
            s_q,
            s_wc,
            s_ids,
            s_mrs,
            s_mp,
            s_ml,
            s_md,
            s_kr,
            s_ks,
            tpi,
            tpf,
            mpi,
            mpf,
            mHm,
            mAmask,
            mSid,
            mPos,
            mLse,
            mDelta,
            p64,
            h64,
            N64,
            NR64,
            NR,
            row0,
            TR,
            rst,
            cut2,
            tidx,
            lane,
            wi,
            HL,
        )
        if cutlass.const_expr(SPLIT):
            nown = Int32(0) if cnt % NSPLIT == sp else Int32(1)
            cnt = cnt + 1
            while n_cur > 0 and nown != 0:
                n_cur, qh, qt, tc = produce_chunk(
                    qh,
                    qt,
                    tc,
                    Int32(0),
                    Int32(0),
                    s_bits,
                    s_q,
                    s_wc,
                    s_ids,
                    s_mrs,
                    s_mp,
                    s_ml,
                    s_md,
                    s_kr,
                    s_ks,
                    tpi,
                    tpf,
                    mpi,
                    mpf,
                    mHm,
                    mAmask,
                    mSid,
                    mPos,
                    mLse,
                    mDelta,
                    p64,
                    h64,
                    N64,
                    NR64,
                    NR,
                    row0,
                    TR,
                    rst,
                    cut2,
                    tidx,
                    lane,
                    wi,
                    HL,
                )
                nown = Int32(0) if cnt % NSPLIT == sp else Int32(1)
                cnt = cnt + 1
        if n_cur > 0:
            gather_rows(mQ, qbase, sq_n, s_ids, Int32(0), tidx, pfq)
            gather_rows(mGo, gbase, sgo_n, s_ids, Int32(0), tidx, pfo)
            load_split_rows(mK, kbase, sk_n, c0, N, sK, tidx)
            load_split_rows(mV, vbase, sv_n, c0, N, sV, tidx)
            split_rows(pfq, sQ, tidx)
            split_rows(pfo, sO, tidx)
            cute.arch.fence_view_async_shared()
            cute.arch.barrier()
            for wsel in cutlass.range_constexpr(4):
                if wi == wsel:
                    for tj in cutlass.range_constexpr(3):
                        ti = wsel % 2 * 3 + tj
                        for k in cutlass.range_constexpr(DH_ // 16):
                            if cutlass.const_expr(tj == 0 and k <= 1):
                                at_s.set(tcgen05.Field.ACCUMULATE, k != 0)
                            if cutlass.const_expr(wsel == 0):
                                cute.gemm(
                                    at_s,
                                    tS,
                                    fA_K[None, None, k, TERMS[ti][0]],
                                    fB_Q[None, None, k, TERMS[ti][1]],
                                    tS,
                                )
                            elif cutlass.const_expr(wsel == 1):
                                cute.gemm(
                                    at_s,
                                    tSb,
                                    fA_K[None, None, k, TERMS[ti][0]],
                                    fB_Q[None, None, k, TERMS[ti][1]],
                                    tSb,
                                )
                            elif cutlass.const_expr(wsel == 2):
                                cute.gemm(
                                    at_s,
                                    tdP,
                                    fA_V[None, None, k, TERMS[ti][0]],
                                    fB_dO[None, None, k, TERMS[ti][1]],
                                    tdP,
                                )
                            else:
                                cute.gemm(
                                    at_s,
                                    tdPb,
                                    fA_V[None, None, k, TERMS[ti][0]],
                                    fB_dO[None, None, k, TERMS[ti][1]],
                                    tdPb,
                                )
                    with cute.arch.elect_one():
                        tcgen05.commit(s_mb.iterator)
        n_nxt, qh, qt, tc = produce_chunk(
            qh,
            qt,
            tc,
            Int32(1),
            Int32(0),
            s_bits,
            s_q,
            s_wc,
            s_ids,
            s_mrs,
            s_mp,
            s_ml,
            s_md,
            s_kr,
            s_ks,
            tpi,
            tpf,
            mpi,
            mpf,
            mHm,
            mAmask,
            mSid,
            mPos,
            mLse,
            mDelta,
            p64,
            h64,
            N64,
            NR64,
            NR,
            row0,
            TR,
            rst,
            cut2,
            tidx,
            lane,
            wi,
            HL,
        )
        if cutlass.const_expr(SPLIT):
            nown = Int32(0) if cnt % NSPLIT == sp else Int32(1)
            cnt = cnt + 1
            while n_nxt > 0 and nown != 0:
                n_nxt, qh, qt, tc = produce_chunk(
                    qh,
                    qt,
                    tc,
                    Int32(1),
                    Int32(1),
                    s_bits,
                    s_q,
                    s_wc,
                    s_ids,
                    s_mrs,
                    s_mp,
                    s_ml,
                    s_md,
                    s_kr,
                    s_ks,
                    tpi,
                    tpf,
                    mpi,
                    mpf,
                    mHm,
                    mAmask,
                    mSid,
                    mPos,
                    mLse,
                    mDelta,
                    p64,
                    h64,
                    N64,
                    NR64,
                    NR,
                    row0,
                    TR,
                    rst,
                    cut2,
                    tidx,
                    lane,
                    wi,
                    HL,
                )
                nown = Int32(0) if cnt % NSPLIT == sp else Int32(1)
                cnt = cnt + 1
        cbf = Int32(0)
        while n_cur > 0:
            cbn = cbf + 1
            if cbn == 3:
                cbn = Int32(0)
            cbnn = cbn + 1
            if cbnn == 3:
                cbnn = Int32(0)
            cute.arch.mbarrier_wait(s_mb.iterator, ph1)
            ph1 = ph1 ^ 1
            vS = cute.make_rmem_tensor(cS.shape, Float32)
            vP = cute.make_rmem_tensor(cS.shape, Float32)
            vSb = cute.make_rmem_tensor(cS.shape, Float32)
            vPb = cute.make_rmem_tensor(cS.shape, Float32)
            cute.copy(ldS, tLS, vS)
            cute.copy(ldS, tLdP, vP)
            cute.copy(ldS, tLSb, vSb)
            cute.copy(ldS, tLdPb, vPb)
            cute.arch.fence_view_async_tmem_load()
            for e in cutlass.range_constexpr(NE):
                vS[e] = vS[e] + vSb[e]
                vP[e] = vP[e] + vPb[e]
            ddv = cute.make_rmem_tensor(cS.shape, Float32)
            ecc = cute.make_rmem_tensor(cS.shape, Float32)
            eca = cute.make_rmem_tensor(cS.shape, Float32)
            ecb = cute.make_rmem_tensor(cS.shape, Float32)
            cmf = cute.make_rmem_tensor(cS.shape, Float32)
            cmf.fill(1.0)
            cmg = cute.make_rmem_tensor(cS.shape, Float32)
            cmg.fill(0.0)
            cmp_ = cute.make_rmem_tensor(cS.shape, Float32)
            cmp_.fill(0.0)
            if cutlass.const_expr(WANT_PARAMS):
                ecc.fill(0.0)
                eca.fill(0.0)
                ecb.fill(0.0)
            r_rs = cute.make_rmem_tensor(cute.make_layout(2), Int32)
            r_ps = cute.make_rmem_tensor(cute.make_layout(8), Float32)
            for hh in cutlass.range_constexpr(2):
                for jj in cutlass.range_constexpr(2):
                    rb_ = cbf * BQ + Int32(cS[jj + 4 * hh][1])
                    r_rs[jj] = s_mrs[rb_]
                    r_ps[jj * 4] = s_mp[rb_ * 3]
                    r_ps[jj * 4 + 1] = s_mp[rb_ * 3 + 1]
                    r_ps[jj * 4 + 2] = s_mp[rb_ * 3 + 2]
                    r_ps[jj * 4 + 3] = m2 - s_ml[rb_]
                for e4 in cutlass.range_constexpr(4):
                    e = 4 * hh + e4
                    jj = e % 2
                    ksv = ks0
                    kx = kx0
                    ky = ky0
                    kz = kz0
                    if cutlass.const_expr(e // 2 % 2 == 1):
                        ksv = ks1
                        kx = kx1
                        ky = ky1
                        kz = kz1
                    rs = r_rs[jj]
                    dx = r_ps[jj * 4] - kx
                    dy = r_ps[jj * 4 + 1] - ky
                    dz = r_ps[jj * 4 + 2] - kz
                    d2 = dx * dx + dy * dy + dz * dz
                    env, ddv_d, edc, eda, edb = env_d2_bf(d2, rc1, l2rc1, a1, b1, c1sq)
                    cm_ok = d2 > Float32(LIST_EPS)
                    cm_rd = cute.math.rsqrt(d2 if cm_ok else Float32(1.0), approx=True, ftz=True)
                    cm_rd = cm_rd if cm_ok else Float32(0.0)
                    cm_t, cm_tp = cut_taper(d2 * cm_rd, cm_c1, cm_dl)
                    cm_c2, cm_cd = cut_cap_l2(vS[e] * sc2)
                    vS[e] = cm_t * cm_c2
                    cmf[e] = cm_t * cm_cd
                    cmg[e] = cm_tp * cm_c2 * Float32(0.6931471805599453) * cm_rd
                    cmp_[e] = cm_tp * cm_c2 * Float32(0.6931471805599453)
                    pv = cute.math.exp2(
                        vS[e] + (r_ps[jj * 4 + 3] - m2 * env), approx=True, ftz=True
                    )
                    ok = rs >= 0 and rs == ksv and (env > Float32(0.0))
                    vS[e] = pv if ok else Float32(0.0)
                    if cutlass.const_expr(WANT_GEOM):
                        ddv[e] = ddv_d if ok else Float32(0.0)
                    if cutlass.const_expr(WANT_PARAMS):
                        ecc[e] = edc if ok else Float32(0.0)
                        eca[e] = eda if ok else Float32(0.0)
                        ecb[e] = edb if ok else Float32(0.0)
            for e in cutlass.range_constexpr(0, NE, 2):
                km = Int32(cS[e][0])
                qn = Int32(cS[e][1])
                split_store2(sPS, km * 64 + (qn ^ km % 8 * 8), vS[e], vS[e + 1], PS_PIECE)
            cute.arch.fence_view_async_shared()
            cute.arch.barrier()
            if wi == DV_WARP:
                for ti in cutlass.range_constexpr(6):
                    for k in cutlass.range_constexpr(BQ // 16):
                        if cutlass.const_expr(ti == 0 and k <= 1):
                            at_kv.set(tcgen05.Field.ACCUMULATE, k != 0)
                        cute.gemm(
                            at_kv,
                            tdV,
                            fA_dOm[None, None, k, TERMS[ti][1]],
                            fB_PS[None, None, k, TERMS[ti][0]],
                            tdV,
                        )
                with cute.arch.elect_one():
                    tcgen05.commit(s_mb.iterator + 1)
            if n_nxt > 0:
                gather_rows(mGo, gbase, sgo_n, s_ids, cbn, tidx, pfo)
            cf = cute.make_rmem_tensor(cS.shape, Float32)
            for hh in cutlass.range_constexpr(2):
                for jj in cutlass.range_constexpr(2):
                    rb_ = cbf * BQ + Int32(cS[jj + 4 * hh][1])
                    r_ps[jj * 4] = s_mp[rb_ * 3]
                    r_ps[jj * 4 + 1] = s_mp[rb_ * 3 + 1]
                    r_ps[jj * 4 + 2] = s_mp[rb_ * 3 + 2]
                    r_ps[jj * 4 + 3] = s_md[rb_]
                for e4 in cutlass.range_constexpr(4):
                    e = 4 * hh + e4
                    jj = e % 2
                    dsv = vS[e] * (vP[e] - r_ps[jj * 4 + 3])
                    gm = -m1 * dsv
                    if cutlass.const_expr(WANT_GEOM):
                        kx = kx0
                        ky = ky0
                        kz = kz0
                        if cutlass.const_expr(e // 2 % 2 == 1):
                            kx = kx1
                            ky = ky1
                            kz = kz1
                        coef = gm * ddv[e]
                        coef = coef + dsv * cmg[e]
                        dx = r_ps[jj * 4] - kx
                        dy = r_ps[jj * 4 + 1] - ky
                        dz = r_ps[jj * 4 + 2] - kz
                        kdp[e // 2 % 2 * 3] = kdp[e // 2 % 2 * 3] - coef * dx
                        kdp[e // 2 % 2 * 3 + 1] = kdp[e // 2 % 2 * 3 + 1] - coef * dy
                        kdp[e // 2 % 2 * 3 + 2] = kdp[e // 2 % 2 * 3 + 2] - coef * dz
                        cf[e] = coef
                    if cutlass.const_expr(WANT_PARAMS):
                        dpa = dpa + gm * ecc[e]
                        dpa = dpa - dsv * cmp_[e]
                        dpb = dpb + gm * eca[e]
                        dpc = dpc + gm * ecb[e]
                    vP[e] = dsv * scale
                    vP[e] = vP[e] * cmf[e]
            cute.arch.mbarrier_wait(s_mb.iterator + 1, ph2)
            ph2 = ph2 ^ 1
            for e in cutlass.range_constexpr(0, NE, 2):
                km = Int32(cS[e][0])
                qn = Int32(cS[e][1])
                split_store2(sPS, km * 64 + (qn ^ km % 8 * 8), vP[e], vP[e + 1], PS_PIECE)
            cute.arch.fence_view_async_shared()
            cute.arch.barrier()
            for wsel in cutlass.range_constexpr(2):
                if wi == wsel:
                    for ti in cutlass.range_constexpr(6):
                        for k in cutlass.range_constexpr(BQ // 16):
                            if cutlass.const_expr(wsel == 0):
                                if cutlass.const_expr(ti == 0 and k <= 1):
                                    at_kv.set(tcgen05.Field.ACCUMULATE, k != 0)
                                cute.gemm(
                                    at_kv,
                                    tdK,
                                    fA_Qm[None, None, k, TERMS[ti][1]],
                                    fB_PS[None, None, k, TERMS[ti][0]],
                                    tdK,
                                )
                            else:
                                if cutlass.const_expr(ti == 0 and k <= 1):
                                    at_q.set(tcgen05.Field.ACCUMULATE, k != 0)
                                cute.gemm(
                                    at_q,
                                    tdQ,
                                    fA_Km[None, None, k, TERMS[ti][0]],
                                    fB_dSm[None, None, k, TERMS[ti][1]],
                                    tdQ,
                                )
                    with cute.arch.elect_one():
                        tcgen05.commit(s_mb.iterator + 2)
            if n_nxt > 0:
                gather_rows(mQ, qbase, sq_n, s_ids, cbn, tidx, pfq)
                split_rows(pfo, sO, tidx)
                cute.arch.fence_view_async_shared()
            cute.arch.barrier()
            if n_nxt > 0:
                for wsel in cutlass.range_constexpr(2, 4):
                    if wi == wsel:
                        for tj in cutlass.range_constexpr(3):
                            ti = wsel % 2 * 3 + tj
                            for k in cutlass.range_constexpr(DH_ // 16):
                                if cutlass.const_expr(tj == 0 and k <= 1):
                                    at_s.set(tcgen05.Field.ACCUMULATE, k != 0)
                                if cutlass.const_expr(wsel == 2):
                                    cute.gemm(
                                        at_s,
                                        tdP,
                                        fA_V[None, None, k, TERMS[ti][0]],
                                        fB_dO[None, None, k, TERMS[ti][1]],
                                        tdP,
                                    )
                                else:
                                    cute.gemm(
                                        at_s,
                                        tdPb,
                                        fA_V[None, None, k, TERMS[ti][0]],
                                        fB_dO[None, None, k, TERMS[ti][1]],
                                        tdPb,
                                    )
                        with cute.arch.elect_one():
                            tcgen05.commit(s_mb.iterator)
            n_nn, qh, qt, tc = produce_chunk(
                qh,
                qt,
                tc,
                cbnn,
                cbn,
                s_bits,
                s_q,
                s_wc,
                s_ids,
                s_mrs,
                s_mp,
                s_ml,
                s_md,
                s_kr,
                s_ks,
                tpi,
                tpf,
                mpi,
                mpf,
                mHm,
                mAmask,
                mSid,
                mPos,
                mLse,
                mDelta,
                p64,
                h64,
                N64,
                NR64,
                NR,
                row0,
                TR,
                rst,
                cut2,
                tidx,
                lane,
                wi,
                HL,
            )
            if cutlass.const_expr(SPLIT):
                nown = Int32(0) if cnt % NSPLIT == sp else Int32(1)
                cnt = cnt + 1
                while n_nn > 0 and nown != 0:
                    n_nn, qh, qt, tc = produce_chunk(
                        qh,
                        qt,
                        tc,
                        cbnn,
                        cbnn,
                        s_bits,
                        s_q,
                        s_wc,
                        s_ids,
                        s_mrs,
                        s_mp,
                        s_ml,
                        s_md,
                        s_kr,
                        s_ks,
                        tpi,
                        tpf,
                        mpi,
                        mpf,
                        mHm,
                        mAmask,
                        mSid,
                        mPos,
                        mLse,
                        mDelta,
                        p64,
                        h64,
                        N64,
                        NR64,
                        NR,
                        row0,
                        TR,
                        rst,
                        cut2,
                        tidx,
                        lane,
                        wi,
                        HL,
                    )
                    nown = Int32(0) if cnt % NSPLIT == sp else Int32(1)
                    cnt = cnt + 1
            cute.arch.mbarrier_wait(s_mb.iterator + 2, ph3)
            ph3 = ph3 ^ 1
            if cutlass.const_expr(WANT_GEOM):
                sPf = cute.make_tensor(
                    cute.recast_ptr(sPS.iterator, dtype=Float32),
                    cute.make_layout(BK * 65 + 8 * BQ * 3),
                )
                for e in cutlass.range_constexpr(NE):
                    sPf[Int32(cS[e][0]) * 65 + Int32(cS[e][1])] = cf[e]
            vQ = cute.make_rmem_tensor(cQ.shape, Float32)
            cute.copy(ldQ, tLQ, vQ)
            cute.arch.fence_view_async_tmem_load()
            if n_nxt > 0:
                split_rows(pfq, sQ, tidx)
                cute.arch.fence_view_async_shared()
            cute.arch.barrier()
            if n_nxt > 0:
                for wsel in cutlass.range_constexpr(2):
                    if wi == wsel:
                        for tj in cutlass.range_constexpr(3):
                            ti = wsel % 2 * 3 + tj
                            for k in cutlass.range_constexpr(DH_ // 16):
                                if cutlass.const_expr(tj == 0 and k <= 1):
                                    at_s.set(tcgen05.Field.ACCUMULATE, k != 0)
                                if cutlass.const_expr(wsel == 0):
                                    cute.gemm(
                                        at_s,
                                        tS,
                                        fA_K[None, None, k, TERMS[ti][0]],
                                        fB_Q[None, None, k, TERMS[ti][1]],
                                        tS,
                                    )
                                else:
                                    cute.gemm(
                                        at_s,
                                        tSb,
                                        fA_K[None, None, k, TERMS[ti][0]],
                                        fB_Q[None, None, k, TERMS[ti][1]],
                                        tSb,
                                    )
                        with cute.arch.elect_one():
                            tcgen05.commit(s_mb.iterator)
            pq = dqbase + Int64(Int32(cQ[0][0]))
            rid0 = s_ids[cbf * BQ]
            for e in cutlass.range_constexpr(cute.size(cQ)):
                rid = s_ids[cbf * BQ + Int32(cQ[e][1])]
                ridv = rid if rid >= 0 else rid0
                cute.arch.atomic_add(mDq.iterator + (pq + Int64(ridv) * sdqn64), vQ[e])
            promote_tmem(ldKV, stKV, tLV, tLMV, tSMV, cKV)
            promote_tmem(ldKV, stKV, tLK, tLMK, tSMK, cKV)
            if cutlass.const_expr(WANT_GEOM):
                rowdpos_tail(sPS, s_mp, s_ids, s_kp, mDpos, cbf, p64, N64, row0, tidx)
            cbf = cbn
            n_cur = n_nxt
            n_nxt = n_nn
        mainV = cute.make_rmem_tensor(cKV.shape, Float32)
        mainK = cute.make_rmem_tensor(cKV.shape, Float32)
        cute.copy(ldKV, tLMV, mainV)
        cute.copy(ldKV, tLMK, mainK)
        cute.arch.fence_view_async_tmem_load()
        dmk = Int32(cKV[0][0])
        for mat in cutlass.range_constexpr(2):
            gb = dvbase if cutlass.const_expr(mat == 0) else dkbase
            gs = sdv_n if cutlass.const_expr(mat == 0) else sdk_n
            mT = mDv if cutlass.const_expr(mat == 0) else mDk
            for e in cutlass.range_constexpr(NKV):
                km = Int32(cKV[e][1])
                if c0 + km < N:
                    val = mainV[e] if cutlass.const_expr(mat == 0) else mainK[e]
                    if cutlass.const_expr(SPLIT):
                        cute.arch.atomic_add(
                            mT.iterator + (gb + Int64(c0 + km) * Int64(gs) + Int64(dmk)), val
                        )
                    else:
                        st(mT, gb + Int64(c0 + km) * Int64(gs) + Int64(dmk), val)
        if cutlass.const_expr(WANT_GEOM):
            for c in cutlass.range_constexpr(6):
                v_ = kdp[c]
                v_ = v_ + cute.arch.shuffle_sync_bfly(v_, 1)
                v_ = v_ + cute.arch.shuffle_sync_bfly(v_, 2)
                kdp[c] = v_
            if lane % 4 == 0:
                if c0 + km0 < N and ks0 >= 0:
                    for c in cutlass.range_constexpr(3):
                        cute.arch.atomic_add(
                            mDpos.iterator + (p64 * N64 + Int64(c0 + km0)) * Int64(3) + Int64(c),
                            kdp[c],
                        )
                if c0 + km1 < N and ks1 >= 0:
                    for c in cutlass.range_constexpr(3):
                        cute.arch.atomic_add(
                            mDpos.iterator + (p64 * N64 + Int64(c0 + km1)) * Int64(3) + Int64(c),
                            kdp[3 + c],
                        )
        if cutlass.const_expr(WANT_PARAMS):
            for o in cutlass.range_constexpr(5):
                dpa = dpa + cute.arch.shuffle_sync_bfly(dpa, 1 << o)
                dpb = dpb + cute.arch.shuffle_sync_bfly(dpb, 1 << o)
                dpc = dpc + cute.arch.shuffle_sync_bfly(dpc, 1 << o)
            if lane == 0:
                s_pr[wi * 3] = dpa
                s_pr[wi * 3 + 1] = dpb
                s_pr[wi * 3 + 2] = dpc
    cute.arch.barrier()
    if dense_live:
        if cutlass.const_expr(WANT_PARAMS):
            if tidx < 3:
                acc = Float32(0.0)
                for w4 in cutlass.range_constexpr(NT // 32):
                    acc = acc + s_pr[w4 * 3 + tidx]
                cute.arch.atomic_add(
                    mDpar.iterator + p64 * Int64(6) + Int64(3 + tidx), Float32(acc)
                )
        if wi == 0:
            cute.arch.dealloc_tmem(cute.arch.retrieve_tmem_ptr(Float32, 16, s_tm.iterator), 512)


@cute.kernel
def k_dzkv(
    mDk: cute.Tensor,
    mDv: cute.Tensor,
    N: Int32,
    sdk_p: Int32,
    sdk_h: Int32,
    sdk_n: Int32,
    sdv_p: Int32,
    sdv_h: Int32,
    sdv_n: Int32,
    HL: cutlass.Constexpr[int],
):
    tidx, _, _ = cute.arch.thread_idx()
    bx, hd, p = cute.arch.block_idx()
    t = bx * NT + tidx
    if t < N * (DH_ // 4):
        rr = t // (DH_ // 4)
        cc = t % (DH_ // 4) * 4
        z4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
        z4.fill(0.0)
        h64 = Int64(hd + HL)
        st4z(
            mDk,
            Int64(p) * Int64(sdk_p) + h64 * Int64(sdk_h) + Int64(rr) * Int64(sdk_n) + Int64(cc),
            z4,
        )
        st4z(
            mDv,
            Int64(p) * Int64(sdv_p) + h64 * Int64(sdv_h) + Int64(rr) * Int64(sdv_n) + Int64(cc),
            z4,
        )


@cute.jit
def host(
    mQ: cute.Tensor,
    mK: cute.Tensor,
    mV: cute.Tensor,
    mGo: cute.Tensor,
    mO: cute.Tensor,
    mLse: cute.Tensor,
    mHm: cute.Tensor,
    mAmask: cute.Tensor,
    mSid: cute.Tensor,
    mPos: cute.Tensor,
    mPar: cute.Tensor,
    mRowptr: cute.Tensor,
    mCols: cute.Tensor,
    mDq: cute.Tensor,
    mDk: cute.Tensor,
    mDv: cute.Tensor,
    mDpar: cute.Tensor,
    mDpos: cute.Tensor,
    mDelta: cute.Tensor,
    P: Int32,
    N: Int32,
    NR: Int32,
    row0: Int32,
    TR: Int32,
    W: Int32,
    scale: Float32,
    NSPLIT: Int32,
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
    sdk_p: Int32,
    sdk_h: Int32,
    sdk_n: Int32,
    sdv_p: Int32,
    sdv_h: Int32,
    sdv_n: Int32,
    stream: cuda.CUstream,
    HL: cutlass.Constexpr[int],
    WANT_GEOM: cutlass.Constexpr[bool],
    WANT_PARAMS: cutlass.Constexpr[bool],
    SPLIT: cutlass.Constexpr[bool],
    SKIP_DZ: cutlass.Constexpr[bool] = False,
    PDLW: cutlass.Constexpr[bool] = False,
):
    if cutlass.const_expr(SPLIT and not SKIP_DZ):
        k_dzkv(mDk, mDv, N, sdk_p, sdk_h, sdk_n, sdv_p, sdv_h, sdv_n, HL).launch(
            grid=(cute.ceil_div(N * (DH_ // 4), NT), HL, P), block=(NT, 1, 1), stream=stream
        )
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
        OperandMajorMode.MN,
        OperandMajorMode.K,
        Float32,
        tcgen05.CtaGroup.ONE,
        (DH_, BK),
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
    k_dtc(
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
        mRowptr,
        mCols,
        mDq,
        mDk,
        mDv,
        mDpar,
        mDpos,
        N,
        NR,
        row0,
        TR,
        W,
        scale,
        NSPLIT,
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
        mma_s,
        mma_kv,
        mma_q,
        HL,
        WANT_GEOM,
        WANT_PARAMS,
        SPLIT,
        PDLW,
    ).launch(
        grid=(cute.ceil_div(N, BK) * NSPLIT + (1 if cutlass.const_expr(PDLW) else 0), HL, P),
        block=(NT, 1, 1),
        stream=stream,
        use_pdl=PDLW,
    )


_COMPILED = {}
_MAX_FLAT_EXTENT = (1 << 31) - 1
_I32_MAX = (1 << 31) - 1
_TARGS = (
    [(Float32, 16)] * 6
    + [(Float32, 4), (Int32, 4), (Int32, 4), (Float32, 4), (Float32, 4), (Int32, 4), (Int32, 4)]
    + [(Float32, 16)] * 3
    + [(Float32, 4), (Float32, 4), (Float32, 4)]
)
_TARGS[16] = (Float32, 8)
_NSTRIDES = 21
_FFI = "--enable-tvm-ffi"
_DEBUG_PRINT = False


def _fake(dtype, align):
    from cutlass.cute.runtime import make_fake_compact_tensor

    return make_fake_compact_tensor(dtype, (cute.sym_int(),), assumed_align=align)


def _get_compiled(HL, want_geom, want_params, split, skip_dz=False, pdlw=False):
    key = (int(HL), bool(want_geom), bool(want_params), bool(split), bool(skip_dz), bool(pdlw))
    fn = _COMPILED.get(key)
    if fn is None:
        from cutlass.cute.runtime import make_fake_stream

        fakes = [_fake(d, a) for d, a in _TARGS]
        args = (
            *fakes,
            Int32(1),
            Int32(1),
            Int32(1),
            Int32(0),
            Int32(1),
            Int32(4),
            Float32(1.0),
            Int32(1),
            *[Int32(8)] * _NSTRIDES,
            make_fake_stream(),
            int(HL),
            bool(want_geom),
            bool(want_params),
            bool(split),
            bool(skip_dz),
            bool(pdlw),
        )
        fn = cute.compile(host, *args, options=_FFI) if _FFI else cute.compile(host, *args)
        _COMPILED[key] = fn
    return fn


_NSM = {}


def _num_sms(dev):
    key = dev.index if dev.index is not None else torch.cuda.current_device()
    n = _NSM.get(key)
    if n is None:
        n = int(torch.cuda.get_device_properties(key).multi_processor_count)
        _NSM[key] = n
    return n


def _pick_split(base, TR, W, dev):
    if TR > 1 and W <= 4:
        return 1
    nsm = _num_sms(dev)
    if base > 2 * nsm:
        return 1
    best, best_cost = (1, None)
    for s in range(1, min(2 * TR, 16) + 1):
        cost = (base * s + nsm - 1) // nsm * (1 + (2 * TR + s - 1) // s)
        if best_cost is None or cost < best_cost:
            best, best_cost = (s, cost)
    cost1 = (base + nsm - 1) // nsm * (1 + 2 * TR)
    return best if best_cost < 0.92 * cost1 else 1


def _flat_view(t):
    return t.as_strided((min(t.numel(), _MAX_FLAT_EXTENT),), (1,))


def _contig(name, t):
    if not t.is_contiguous():
        raise ValueError(f"{name} must be contiguous")
    return _flat_view(t)


def _strided(name, t):
    if t.dtype != torch.float32:
        raise ValueError(f"{name} must be float32")
    st_ = t.stride()
    if st_[-1] != 1:
        raise ValueError(f"{name}: the last dim must be unit-stride")
    if any(s_ % 8 != 0 or s_ < 0 for s_ in st_[:-1]):
        raise ValueError(f"{name}: strides must be non-negative multiples of 8 elements")
    if t.data_ptr() & 31:
        raise ValueError(f"{name} must be 32-byte aligned")
    span = 1 + sum(((sz - 1) * s_ for sz, s_ in zip(t.shape, st_))) if t.numel() else 1
    sts = []
    for sz, s_ in zip(t.shape[:-1], st_[:-1]):
        if s_ > _I32_MAX:
            if sz != 1:
                raise ValueError(f"{name}: stride {s_} exceeds int32")
            s_ = 0
        sts.append(int(s_))
    return (t.as_strided((min(span, _MAX_FLAT_EXTENT),), (1,)), sts)


def _sv(views, name, t):
    if views is None:
        return _strided(name, t)
    f, sts = views[name]
    if any(s_ % 8 != 0 for s_ in sts) or t.data_ptr() & 31:
        raise ValueError(f"{name}: strides must be multiples of 8 elements and 32-byte aligned")
    return (f, list(sts))


def _cv(views, name, t):
    if views is None or name not in views:
        return _contig(name, t)
    return views[name]


def run(
    q,
    k,
    v,
    pos,
    amask,
    sid,
    params,
    head_mask,
    scale,
    want_geom,
    want_params,
    tile_rowptr,
    tile_cols,
    o32,
    lse,
    go,
    dq,
    dk,
    dv,
    dparams,
    dpos,
    delta=None,
    row0=0,
    skip_dzkv=False,
    pdlw=False,
    views=None,
):
    P, H, NR, Dh = (int(s) for s in q.shape)
    N = int(k.shape[2])
    HL = H // 2
    if Dh != DH_ or H != 2 * HL:
        raise ValueError("dense: geometry mismatch")
    if P == 0 or N == 0 or NR == 0:
        return
    TR = int(tile_rowptr.shape[1]) - 1
    if (TR + 31) // 32 > TRW_MAX:
        raise ValueError("dense: too many row tiles")
    W = int(tile_cols.shape[-1])
    fq, (sq_p, sq_h, sq_n) = _sv(views, "q", q)
    fk, (sk_p, sk_h, sk_n) = _sv(views, "k", k)
    fv, (sv_p, sv_h, sv_n) = _sv(views, "v", v)
    fgo, (sgo_p, sgo_n, sgo_h) = _sv(views, "go", go)
    fdq, (sdq_p, sdq_h, sdq_n) = _sv(views, "dq", dq)
    fdk, (sdk_p, sdk_h, sdk_n) = _sv(views, "dk", dk)
    fdv, (sdv_p, sdv_h, sdv_n) = _sv(views, "dv", dv)
    if (
        delta is None
        or delta.dtype != torch.float32
        or (not delta.is_contiguous())
        or (delta.numel() < P * H * NR)
    ):
        raise ValueError("dense: expected the full (P,H,NR) Delta workspace from the list pre-pass")
    nsplit = _pick_split(P * HL * ((N + BK - 1) // BK), TR, W, q.device)
    c = _contig
    stream = (
        views["stream"]
        if views is not None
        else cuda.CUstream(int(torch.cuda.current_stream(q.device).cuda_stream))
    )
    args = (
        fq,
        fk,
        fv,
        fgo,
        _cv(views, "o32", o32),
        _cv(views, "lse", lse),
        _cv(views, "head_mask", head_mask),
        _cv(views, "amask", amask),
        _cv(views, "sid", sid),
        _cv(views, "pos", pos),
        _cv(views, "params", params),
        c("tile_rowptr", tile_rowptr),
        c("tile_cols", tile_cols),
        fdq,
        fdk,
        fdv,
        _cv(views, "dparams", dparams),
        _cv(views, "dpos", dpos),
        _flat_view(delta),
        P,
        N,
        NR,
        int(row0),
        TR,
        W,
        float(scale),
        nsplit,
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
    _get_compiled(
        HL, int(want_geom) != 0, int(want_params) != 0, nsplit > 1, bool(skip_dzkv), bool(pdlw)
    )(*args)


def needs_dzkv(q, k, tile_rowptr, tile_cols, prez=False):
    P, H, NR, Dh = (int(s) for s in q.shape)
    N = int(k.shape[2])
    HL = H // 2
    TR = int(tile_rowptr.shape[1]) - 1
    W = int(tile_cols.shape[-1])
    if P == 0 or N == 0 or NR == 0:
        return False
    return _pick_split(P * HL * ((N + BK - 1) // BK), TR, W, q.device) > 1
