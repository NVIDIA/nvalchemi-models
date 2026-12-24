# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils.blackwell_helpers as sm100_utils
import torch
from cutlass import BFloat16, Float32, Int32, Int64
from cutlass.cute.nvgpu import OperandMajorMode, tcgen05
from dense_common import block_ranges, gptr, ld, ld4, st, st4z
from dense_flags import DFLG_NW as DFLG_NW_EXACT
from dense_flags import k_dflg as k_dflg_exact
from table_ops import add_band, load_band4

DH_ = 128
BK = 64
BQ = 64
NT = 512
TRW_MAX = 256
LOG2E = 1.4426950408889634
LN2 = 0.6931471805599453
LIST_EPS = 1e-12
CSR_TILE = 128
INV_CH = 1024
TM_LANE16 = 16 << 16
TM_SA = 0
TM_SB = TM_LANE16
TM_V = 0
TM_PA = 64
TM_PB = 128
TM_Q = 64
TM_K = 128
TM_MV = 192
TM_MK = 256
TM_VP = 320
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
    rdl = Float32(1.0) / dl
    u = cute.arch.fmin(cute.arch.fmax((d - c) * rdl + Float32(1.0), Float32(0.0)), Float32(1.0))
    t = Float32(1.0) - u * u * (Float32(3.0) - Float32(2.0) * u)
    tp = Float32(-6.0) * rdl * u * (Float32(1.0) - u)
    return (t, tp)


@cute.jit
def cut_cap(x):
    ax = cute.arch.fmax(x, -x)
    big = ax > Float32(_CM_KNEE)
    e = cute.math.exp2((ax - Float32(_CM_KNEE)) * Float32(_CM_K), approx=True, ftz=True)
    r = cute.math.rcp(Float32(1.0) + e, approx=True, ftz=True)
    y = Float32(_CM_KNEE) + Float32(_CM_W) * ((Float32(1.0) - e) * r)
    ys = y if x >= Float32(0.0) else -y
    c = ys if big else x
    g = Float32(4.0) * e * (r * r) if big else Float32(1.0)
    return (c, g)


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
def env_d2_fast(d2: Float32, rc: Float32, l2rc: Float32, a: Float32, b: Float32, c1sq: Float32):
    inside = d2 < c1sq
    l2x = Float32(0.5) * cute.math.log2(d2, approx=True, ftz=True) + l2rc
    u0 = cute.math.exp2((a - Float32(2.0)) * l2x + (l2rc + l2rc), approx=True, ftz=True)
    t = u0 * d2
    inner = Float32(1.0) - t
    ins = cute.arch.fmax(inner, Float32(1e-38))
    l2i = cute.math.log2(ins, approx=True, ftz=True)
    ipm1 = cute.math.exp2((b - Float32(1.0)) * l2i, approx=True, ftz=True)
    env = ipm1 * inner
    g_ = b * ipm1 * a
    k_ = g_ * t
    ddv_d = -g_ * u0
    dc = k_ * rc
    da = -b * ipm1 * t * (cute.arch.fmax(l2x, Float32(-126.0)) * Float32(LN2))
    db = env * (l2i * Float32(LN2))
    z = Float32(0.0)
    return (
        env if inside else z,
        ddv_d if inside else z,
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
def bf2_vals(v: cute.TensorSSA):
    b = cute.TensorSSA(cute.arch.cvt_f32x2_bf16x2(v), (2,), BFloat16)
    wv = cute.make_rmem_tensor(cute.make_layout(1), Int32)
    wv.store(b.bitcast(Int32))
    w = wv[0]
    u = cute.make_rmem_tensor(cute.make_layout(2), Int32)
    u[0] = w << 16
    u[1] = w & Int32(-65536)
    return (b, u.load().bitcast(Float32))


@cute.jit
def split_words(x0: Float32, x1: Float32):
    f2 = cute.make_rmem_tensor(cute.make_layout(2), Float32)
    f2[0], f2[1] = (x0, x1)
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
        b[k], b[4 + k], b[8 + k] = (wh, wm, wl)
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
def key_subboxes(
    s_kb: cute.Tensor,
    ok,
    sd: Int32,
    px: Float32,
    py: Float32,
    pz: Float32,
    tidx: Int32,
    lane: Int32,
):
    vals = [
        Float32(sd) if ok else Float32(3e38),
        Float32(sd) if ok else Float32(-3e38),
        px if ok else Float32(3e38),
        py if ok else Float32(3e38),
        pz if ok else Float32(3e38),
        px if ok else Float32(-3e38),
        py if ok else Float32(-3e38),
        pz if ok else Float32(-3e38),
    ]
    for o in cutlass.range_constexpr(3):
        for c in cutlass.range_constexpr(8):
            peer = cute.arch.shuffle_sync_bfly(vals[c], 1 << o)
            if cutlass.const_expr(c in (0, 2, 3, 4)):
                vals[c] = cute.arch.fmin(vals[c], peer)
            else:
                vals[c] = cute.arch.fmax(vals[c], peer)
    if lane % 8 == 0:
        g = tidx // 8
        for c in cutlass.range_constexpr(8):
            s_kb[g * 8 + c] = vals[c]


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
DV_WARP = 12
S_WARPS = (10, 15)
SCAN_W0 = 4
SCAN_BAR = 1
SCAN0 = 128
QCAP = 448
HPC_MULTI = 8
INV_HPC = 1
NSLOT = 3
RP_CAP = 64
ZPRE_ALLH_TR = 8


@cute.jit
def gather_rows(mX: cute.Tensor, xbase, s_ro: cute.Tensor, ro0: Int32, tidx: Int32, f: cute.Tensor):
    for it in cutlass.range_constexpr(BQ * DH_ // 8 // NT):
        idx = it * NT + tidx
        rr = idx // (DH_ // 8)
        cc = idx % (DH_ // 8) * 8
        g = xbase + s_ro[ro0 + rr] + Int64(cc)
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
def split_rows_half(f: cute.Tensor, s_t: cute.Tensor, tidx: Int32, hh: cutlass.Constexpr[int]):
    idx = hh * NT + tidx
    rr = idx // (DH_ // 8)
    cc = idx % (DH_ // 8) * 8
    split_store8(
        s_t, swz_off(rr, cc), cute.make_tensor(f.iterator + hh * 8, cute.make_layout(8)), KV_PIECE
    )


@cute.jit
def promote_one(
    ldKV: cute.TiledCopy,
    stKV: cute.TiledCopy,
    tLp: cute.Tensor,
    tLm: cute.Tensor,
    tSm: cute.Tensor,
    cKV: cute.Tensor,
):
    vp = cute.make_rmem_tensor(cKV.shape, Float32)
    vm = cute.make_rmem_tensor(cKV.shape, Float32)
    cute.copy(ldKV, tLp, vp)
    cute.copy(ldKV, tLm, vm)
    cute.arch.fence_view_async_tmem_load()
    for e in cutlass.range_constexpr(cute.size(cKV)):
        vm[e] = vm[e] + vp[e]
    cute.copy(stKV, vm, tSm)
    cute.arch.fence_view_async_tmem_store()


@cute.jit
def store_first(
    ldKV: cute.TiledCopy, stKV: cute.TiledCopy, tLp: cute.Tensor, tSm: cute.Tensor, cKV: cute.Tensor
):
    vp = cute.make_rmem_tensor(cKV.shape, Float32)
    cute.copy(ldKV, tLp, vp)
    cute.arch.fence_view_async_tmem_load()
    cute.copy(stKV, vp, tSm)
    cute.arch.fence_view_async_tmem_store()


@cute.jit
def store_v_tmem(
    mV: cute.Tensor,
    vbase,
    sv_n: Int32,
    c0: Int32,
    N: Int32,
    tVt: cute.Tensor,
    cVa: cute.Tensor,
    wg: Int32,
    t128: Int32,
):
    atom_vst = cute.make_copy_atom(
        tcgen05.St16x256bOp(tcgen05.Repetition(1), tcgen05.Unpack.NONE), BFloat16
    )
    r2t = tcgen05.make_tmem_copy(atom_vst, tVt[None, None, None, 0])
    thr = r2t.get_slice(t128)
    tVd = thr.partition_D(tVt)
    tVc = thr.partition_S(cVa)
    fhi = cute.make_rmem_tensor(tVc[None, 0, 0, 0].shape, BFloat16)
    fmi = cute.make_rmem_tensor(tVc[None, 0, 0, 0].shape, BFloat16)
    flo = cute.make_rmem_tensor(tVc[None, 0, 0, 0].shape, BFloat16)
    for kk in cutlass.range_constexpr(2):
        kb = 2 * wg + kk
        f8 = cute.make_rmem_tensor(cute.make_layout(8), Float32)
        f8.fill(0.0)
        for half in cutlass.range_constexpr(2):
            m_ = Int32(tVc[4 * half, 0, 0, 0][0])
            k_ = Int32(tVc[4 * half, 0, 0, 0][1]) + kb * 16
            if c0 + m_ < N:
                ld4(
                    mV,
                    vbase + Int64(c0 + m_) * Int64(sv_n) + Int64(k_),
                    cute.make_tensor(f8.iterator + 4 * half, cute.make_layout(4)),
                )
        for j in cutlass.range_constexpr(0, 8, 2):
            f2 = cute.make_rmem_tensor(cute.make_layout(2), Float32)
            f2[0], f2[1] = (f8[j], f8[j + 1])
            x = f2.load()
            hb, hf = bf2_vals(x)
            r1 = x - hf
            mb, mf = bf2_vals(r1)
            lb = cute.TensorSSA(cute.arch.cvt_f32x2_bf16x2(r1 - mf), (2,), BFloat16)
            for jj in cutlass.range_constexpr(2):
                fhi[j + jj] = hb[jj]
                fmi[j + jj] = mb[jj]
                flo[j + jj] = lb[jj]
        cute.copy(r2t, fhi, tVd[None, 0, 0, kb, 0])
        cute.copy(r2t, fmi, tVd[None, 0, 0, kb, 1])
        cute.copy(r2t, flo, tVd[None, 0, 0, kb, 2])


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
    if tidx < 4 * BQ:
        sPf = cute.make_tensor(
            cute.recast_ptr(sPS.iterator, dtype=Float32), cute.make_layout(BK * BQ)
        )
        qr = tidx % BQ
        hf = tidx // BQ
        rpx = s_mp[(pb * BQ + qr) * 3]
        rpy = s_mp[(pb * BQ + qr) * 3 + 1]
        rpz = s_mp[(pb * BQ + qr) * 3 + 2]
        sx = Float32(0.0)
        sy = Float32(0.0)
        sz = Float32(0.0)
        for kk in cutlass.range_constexpr(BK // 4):
            kr = hf * (BK // 4) + kk
            cf_ = sPf[kr * BQ + (qr ^ kr % 8 * 8)]
            dx, dy = cute.arch.add_packed_f32x2((rpx, rpy), (-s_kp[kr * 4], -s_kp[kr * 4 + 1]))
            sx, sy = cute.arch.fma_packed_f32x2((cf_, cf_), (dx, dy), (sx, sy))
            sz = sz + cf_ * (rpz - s_kp[kr * 4 + 2])
        rid = s_ids[pb * BQ + qr]
        if rid >= 0:
            pd = (p64 * N64 + Int64(row0 + rid)) * Int64(3)
            cute.arch.atomic_add(mDpos.iterator + pd, sx)
            cute.arch.atomic_add(mDpos.iterator + pd + Int64(1), sy)
            cute.arch.atomic_add(mDpos.iterator + pd + Int64(2), sz)
    cute.arch.barrier()


@cute.jit
def row_hit(
    am: Int32,
    sdv: Int32,
    px: Float32,
    py: Float32,
    pz: Float32,
    s_kb: cute.Tensor,
    s_kp: cute.Tensor,
    s_ks: cute.Tensor,
    cut2: Float32,
):
    fl = Int32(0)
    if am != 0 and sdv >= 0:
        cgap = Float32(0.0)
        pp = [px, py, pz]
        for c in cutlass.range_constexpr(3):
            blo = cute.arch.fmin(s_kb[66 + c], s_kb[74 + c])
            bhi = cute.arch.fmax(s_kb[69 + c], s_kb[77 + c])
            g = cute.arch.fmax(cute.arch.fmax(blo - pp[c], pp[c] - bhi), Float32(0.0))
            cgap = cgap + g * g
        if cgap < cut2:
            for g8 in cutlass.range_constexpr(8):
                if fl == 0:
                    kb = g8 * 8
                    bb = cute.make_rmem_tensor(cute.make_layout(8), Float32)
                    cute.autovec_copy(
                        cute.make_tensor(gptr(s_kb, Int32(kb), Float32, 16), cute.make_layout(4)),
                        cute.make_tensor(bb.iterator, cute.make_layout(4)),
                    )
                    cute.autovec_copy(
                        cute.make_tensor(
                            gptr(s_kb, Int32(kb + 4), Float32, 16), cute.make_layout(4)
                        ),
                        cute.make_tensor(bb.iterator + 4, cute.make_layout(4)),
                    )
                    gap = Float32(0.0)
                    for c in cutlass.range_constexpr(3):
                        g = cute.arch.fmax(
                            cute.arch.fmax(bb[2 + c] - pp[c], pp[c] - bb[5 + c]), Float32(0.0)
                        )
                        gap = gap + g * g
                    if gap < cut2:
                        ksv8 = cute.make_rmem_tensor(cute.make_layout(8), Int32)
                        cute.autovec_copy(
                            cute.make_tensor(gptr(s_ks, Int32(kb), Int32, 16), cute.make_layout(4)),
                            cute.make_tensor(ksv8.iterator, cute.make_layout(4)),
                        )
                        cute.autovec_copy(
                            cute.make_tensor(
                                gptr(s_ks, Int32(kb + 4), Int32, 16), cute.make_layout(4)
                            ),
                            cute.make_tensor(ksv8.iterator + 4, cute.make_layout(4)),
                        )
                        hit = Int32(0)
                        for kk in cutlass.range_constexpr(8):
                            kp4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                            cute.autovec_copy(
                                cute.make_tensor(
                                    gptr(s_kp, Int32((kb + kk) * 4), Float32, 16),
                                    cute.make_layout(4),
                                ),
                                kp4,
                            )
                            dx0 = px - kp4[0]
                            dy0 = py - kp4[1]
                            dz0 = pz - kp4[2]
                            near = dx0 * dx0 + dy0 * dy0 + dz0 * dz0 < cut2
                            samek = ksv8[kk] == sdv
                            hit = hit | (Int32(1) if near and samek else Int32(0))
                        fl = fl | hit
    return fl


MK_T = 128
MK_CH = 16
MK_CTAS = 4096
RF_T = 128


@cute.kernel
def k_base(mInv: cute.Tensor, mBase: cute.Tensor, mAny: cute.Tensor, N: Int32, TR: Int32):
    cute.arch.griddepcontrol_launch_dependents()
    cute.arch.griddepcontrol_wait()
    tidx, _, _ = cute.arch.thread_idx()
    _, _, p = cute.arch.block_idx()
    TRW = (TR + 31) // 32
    NKT = (N + CSR_TILE - 1) // CSR_TILE
    NKB = 2 * NKT
    smem = cutlass.utils.SmemAllocator()
    s_sum = smem.allocate_tensor(Int32, cute.make_layout(NT + 1), byte_alignment=16)
    p64 = Int64(p)
    for kb in cutlass.range(tidx, NKB, NT):
        st(mAny, p64 * Int64(NKB) + Int64(kb), Int32(0))
    C = (NKT + NT - 1) // NT
    k0 = tidx * C
    k1 = k0 + C
    if k1 > NKT:
        k1 = NKT
    loc = Int32(0)
    for kk in cutlass.range(k0, k1, 1):
        for w in cutlass.range(0, TRW, 1):
            loc = loc + cute.arch.popc(
                ld(mInv, (p64 * Int64(NKT) + Int64(kk)) * Int64(TRW) + Int64(w))
            )
    s_sum[tidx] = loc
    cute.arch.barrier()
    if tidx == 0:
        run = Int32(0)
        for t in cutlass.range(0, NT, 1):
            v = s_sum[t]
            s_sum[t] = run
            run = run + v
        s_sum[NT] = run
    cute.arch.barrier()
    run = s_sum[tidx]
    for kk in cutlass.range(k0, k1, 1):
        st(mBase, p64 * Int64(NKT + 1) + Int64(kk), run)
        for w in cutlass.range(0, TRW, 1):
            run = run + cute.arch.popc(
                ld(mInv, (p64 * Int64(NKT) + Int64(kk)) * Int64(TRW) + Int64(w))
            )
    if tidx == 0:
        st(mBase, p64 * Int64(NKT + 1) + Int64(NKT), s_sum[NT])


@cute.kernel
def k_masks(
    mRowptr: cute.Tensor,
    mCols: cute.Tensor,
    mInv: cute.Tensor,
    mBase: cute.Tensor,
    mAmask: cute.Tensor,
    mSid: cute.Tensor,
    mPos: cute.Tensor,
    mPar: cute.Tensor,
    mMask: cute.Tensor,
    mAny: cute.Tensor,
    N: Int32,
    NR: Int32,
    row0: Int32,
    TR: Int32,
    W: Int32,
):
    cute.arch.griddepcontrol_launch_dependents()
    cute.arch.griddepcontrol_wait()
    tidx, _, _ = cute.arch.thread_idx()
    rt, chy, p = cute.arch.block_idx()
    lane = cute.arch.lane_idx()
    wi = cute.arch.warp_idx()
    TRW = (TR + 31) // 32
    NKT = (N + CSR_TILE - 1) // CSR_TILE
    smem = cutlass.utils.SmemAllocator()
    s_kp = smem.allocate_tensor(Float32, cute.make_layout(MK_T * 4), byte_alignment=16)
    s_ks = smem.allocate_tensor(Int32, cute.make_layout(MK_T), byte_alignment=16)
    s_kb = smem.allocate_tensor(Float32, cute.make_layout(2 * 80), byte_alignment=16)
    s_red = smem.allocate_tensor(Int32, cute.make_layout(4), byte_alignment=16)
    p64 = Int64(p)
    N64 = Int64(N)
    c1 = ld(mPar, Int64(4))
    cut2 = c1 * c1 * Float32(1.0001)
    r = rt * CSR_TILE + tidx
    am = Int32(0)
    sd = Int32(-1)
    px = Float32(0.0)
    py = Float32(0.0)
    pz = Float32(0.0)
    if r < NR:
        rowc = p64 * N64 + Int64(row0 + r)
        am = ld(mAmask, rowc)
        sd = ld(mSid, rowc)
        px = ld(mPos, rowc * Int64(3))
        py = ld(mPos, rowc * Int64(3) + Int64(1))
        pz = ld(mPos, rowc * Int64(3) + Int64(2))
    rpb = p64 * Int64(TR + 1)
    e0 = ld(mRowptr, rpb + Int64(rt))
    e1 = ld(mRowptr, rpb + Int64(rt + 1))
    _, nch, _ = cute.arch.grid_dim()
    for e in cutlass.range(e0 + chy, e1, nch):
        ct = ld(mCols, p64 * Int64(W) + Int64(e))
        ib = (p64 * Int64(NKT) + Int64(ct)) * Int64(TRW)
        wfull = rt // 32
        cntp = Int32(0)
        for w in cutlass.range(tidx, wfull, MK_T):
            cntp = cntp + cute.arch.popc(ld(mInv, ib + Int64(w)))
        if tidx == 0:
            cntp = cntp + cute.arch.popc(
                ld(mInv, ib + Int64(wfull)) & (Int32(1) << rt % 32) - Int32(1)
            )
        for o in cutlass.range_constexpr(5):
            cntp = cntp + cute.arch.shuffle_sync_bfly(cntp, 1 << o)
        if lane == 0:
            s_red[wi] = cntp
        jg = ct * CSR_TILE + tidx
        ks = Int32(-2)
        kpx = Float32(0.0)
        kpy = Float32(0.0)
        kpz = Float32(0.0)
        if jg < N:
            rowk = p64 * N64 + Int64(jg)
            if ld(mAmask, rowk) != 0:
                sdk = ld(mSid, rowk)
                if sdk >= 0:
                    ks = sdk
            kpx = ld(mPos, rowk * Int64(3))
            kpy = ld(mPos, rowk * Int64(3) + Int64(1))
            kpz = ld(mPos, rowk * Int64(3) + Int64(2))
        s_ks[tidx] = ks
        s_kp[tidx * 4] = kpx
        s_kp[tidx * 4 + 1] = kpy
        s_kp[tidx * 4 + 2] = kpz
        hk = tidx // 64
        s_kbh = cute.make_tensor(s_kb.iterator + hk * 80, cute.make_layout(80))
        key_subboxes(s_kbh, ks >= 0, Int32(0), kpx, kpy, kpz, tidx % 64, lane)
        block_ranges(
            cute.make_tensor(s_kbh.iterator + 64, cute.make_layout(16)),
            ks >= 0,
            Int32(0),
            kpx,
            kpy,
            kpz,
            wi % 2,
            lane,
        )
        cute.arch.barrier()
        slot = (
            ld(mBase, p64 * Int64(NKT + 1) + Int64(ct)) + s_red[0] + s_red[1] + s_red[2] + s_red[3]
        )
        for hh in cutlass.range_constexpr(2):
            fl = row_hit(
                am,
                sd,
                px,
                py,
                pz,
                cute.make_tensor(s_kb.iterator + hh * 80, cute.make_layout(80)),
                cute.make_tensor(s_kp.iterator + hh * 64 * 4, cute.make_layout(64 * 4)),
                cute.make_tensor(s_ks.iterator + hh * 64, cute.make_layout(64)),
                cut2,
            )
            bal = cute.arch.vote_ballot_sync(fl != 0)
            if lane == 0:
                st(
                    mMask,
                    ((p64 * Int64(2) + Int64(hh)) * Int64(W) + Int64(slot)) * Int64(4) + Int64(wi),
                    bal,
                )
                if bal != 0:
                    cute.arch.atomic_or(
                        mAny.iterator + p64 * Int64(2 * NKT) + Int64(2 * ct + hh), Int32(1)
                    )
        cute.arch.barrier()


@cute.kernel
def k_refine(
    mInv: cute.Tensor,
    mBase: cute.Tensor,
    mMask: cute.Tensor,
    mInv2: cute.Tensor,
    N: Int32,
    TR: Int32,
    W: Int32,
):
    cute.arch.griddepcontrol_launch_dependents()
    cute.arch.griddepcontrol_wait()
    tidx, _, _ = cute.arch.thread_idx()
    bxr, _, p = cute.arch.block_idx()
    lane = cute.arch.lane_idx()
    wi = cute.arch.warp_idx()
    TRW = (TR + 31) // 32
    NKT = (N + CSR_TILE - 1) // CSR_TILE
    smem = cutlass.utils.SmemAllocator()
    s_pc = smem.allocate_tensor(Int32, cute.make_layout(RF_T // 32 * TRW_MAX), byte_alignment=16)
    gw = bxr * (RF_T // 32) + wi
    p64 = Int64(p)
    if gw < 2 * NKT:
        ct = gw // 2
        hh = gw % 2
        ib = (p64 * Int64(NKT) + Int64(ct)) * Int64(TRW)
        ob = (p64 * Int64(2 * NKT) + Int64(gw)) * Int64(TRW)
        pcb = wi * TRW_MAX
        run = Int32(0)
        for w0 in cutlass.range(0, TRW, 32):
            w = w0 + lane
            bw = Int32(0)
            if w < TRW:
                bw = ld(mInv, ib + Int64(w))
            c = cute.arch.popc(bw)
            inc = c
            for o in cutlass.range_constexpr(5):
                y = cute.arch.shuffle_sync_up(inc, 1 << o)
                if lane >= 1 << o:
                    inc = inc + y
            if w < TRW:
                s_pc[pcb + w] = run + inc - c
                st(mInv2, ob + Int64(w), Int32(0))
            run = run + cute.arch.shuffle_sync(inc, 31)
        cute.arch.sync_warp()
        nl = run
        mb = (p64 * Int64(2) + Int64(hh)) * Int64(W) + Int64(
            ld(mBase, p64 * Int64(NKT + 1) + Int64(ct))
        )
        kept = Int32(0)
        for r0 in cutlass.range(0, nl, 32):
            r = r0 + lane
            v4 = cute.make_rmem_tensor(cute.make_layout(4), Int32)
            v4.fill(0)
            if r < nl:
                cute.autovec_copy(
                    cute.make_tensor(
                        gptr(mMask, (mb + Int64(r)) * Int64(4), Int32, 16), cute.make_layout(4)
                    ),
                    v4,
                )
            nz = v4[0] | v4[1] | v4[2] | v4[3] != 0
            bal = cute.arch.vote_ballot_sync(nz)
            rr = kept + cute.arch.popc(bal & (Int32(1) << lane) - Int32(1))
            cute.arch.sync_warp()
            if nz:
                cute.autovec_copy(
                    v4,
                    cute.make_tensor(
                        gptr(mMask, (mb + Int64(rr)) * Int64(4), Int32, 16), cute.make_layout(4)
                    ),
                )
                lo = Int32(0)
                hi = TRW
                for _bs in cutlass.range_constexpr(9):
                    if hi - lo > 1:
                        mid = (lo + hi) // 2
                        if s_pc[pcb + mid] <= r:
                            lo = mid
                        else:
                            hi = mid
                x = ld(mInv, ib + Int64(lo))
                kk = r - s_pc[pcb + lo]
                pos = Int32(0)
                for sbit in cutlass.range_constexpr(5):
                    sw = 16 >> sbit
                    cl = cute.arch.popc(x & (Int32(1) << sw) - Int32(1))
                    if kk >= cl:
                        kk = kk - cl
                        x = x >> sw
                        pos = pos + sw
                rt = lo * 32 + pos
                cute.arch.atomic_or(mInv2.iterator + ob + Int64(rt // 32), Int32(1) << rt % 32)
            kept = kept + cute.arch.popc(bal)


@cute.kernel
def k_inv_csr(
    mRowptr: cute.Tensor, mCols: cute.Tensor, mInv: cute.Tensor, N: Int32, TR: Int32, W: Int32
):
    tidx, _, _ = cute.arch.thread_idx()
    w, ch, p = cute.arch.block_idx()
    TRW = (TR + 31) // 32
    NKT = (N + CSR_TILE - 1) // CSR_TILE
    smem = cutlass.utils.SmemAllocator()
    s_map = smem.allocate_tensor(Int32, cute.make_layout(INV_CH), byte_alignment=16)
    s_rp = smem.allocate_tensor(Int32, cute.make_layout(33), byte_alignment=16)
    p64 = Int64(p)
    rpb = p64 * Int64(TR + 1)
    cb = p64 * Int64(W)
    rt0 = w * 32
    nrt = TR - rt0
    if nrt > 32:
        nrt = Int32(32)
    for i in cutlass.range(tidx, INV_CH, NT):
        s_map[i] = Int32(0)
    if tidx < 33:
        ri = rt0 + tidx
        if ri > TR:
            ri = TR
        s_rp[tidx] = ld(mRowptr, rpb + Int64(ri))
    cute.arch.barrier()
    e0 = s_rp[0]
    e1 = s_rp[nrt]
    cbase = ch * INV_CH
    for e in cutlass.range(e0 + tidx, e1, NT):
        col = ld(mCols, cb + Int64(e)) - cbase
        if col >= 0 and col < INV_CH:
            lo = Int32(0)
            for b in cutlass.range_constexpr(5):
                step = 16 >> b
                if lo + step < nrt:
                    if s_rp[lo + step] <= e:
                        lo = lo + step
            cute.arch.atomic_or(s_map.iterator + col, Int32(1) << lo)
    cute.arch.barrier()
    for i in cutlass.range(tidx, INV_CH, NT):
        kt = cbase + i
        if kt < NKT:
            st(mInv, (p64 * Int64(NKT) + Int64(kt)) * Int64(TRW) + Int64(w), s_map[i])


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
    mk: cute.Tensor,
    s_cum: cute.Tensor,
    mslot: Int64,
    HL: cutlass.Constexpr[int],
    MASKED: cutlass.Constexpr[bool],
    PERIODIC: cutlass.Constexpr[bool] = False,
):
    _H = 2 * HL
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
            if cutlass.const_expr(MASKED):
                jr = s_cum[rt // 32] + cute.arch.popc(
                    s_bits[rt // 32] & (Int32(1) << rt % 32) - Int32(1)
                )
                tpi[0] = ld(mk, (mslot + Int64(jr)) * Int64(4) + Int64((tidx - SCAN0) // 32))
                if r < NR:
                    tpf[0] = Float32(
                        ld(mHm, p64 * NR64 + Int64(r))
                        >> Int32(h64 - HL if cutlass.const_expr(HL > 16) else h64)
                        & Int32(1)
                    )
            elif r < NR:
                rowc = p64 * N64 + Int64(row0 + r)
                tpf[0] = Float32(
                    ld(mHm, p64 * NR64 + Int64(r))
                    >> Int32(h64 - HL if cutlass.const_expr(HL > 16) else h64)
                    & Int32(1)
                )
                tpi[0] = ld(mAmask, rowc)
                tpi[1] = ld(mSid, rowc)
                if cutlass.const_expr(not PERIODIC):
                    tpf[1] = ld(mPos, rowc * Int64(3))
                    tpf[2] = ld(mPos, rowc * Int64(3) + Int64(1))
                    tpf[3] = ld(mPos, rowc * Int64(3) + Int64(2))
    return tc


@cute.jit
def scan_bar():
    cute.arch.barrier(barrier_id=SCAN_BAR, number_of_threads=NT - 32 * SCAN_W0)


@cute.jit
def tile_advance3(
    tc: Int32,
    s_bits: cute.Tensor,
    TR: Int32,
    rst: Int32,
    tpi: cute.Tensor,
    tpf: cute.Tensor,
    mHm: cute.Tensor,
    p64,
    h64,
    NR64,
    NR: Int32,
    tidx: Int32,
    mk: cute.Tensor,
    s_cum: cute.Tensor,
    mslot: Int64,
    rts: cute.Tensor,
    HL: cutlass.Constexpr[int],
):
    _H = 2 * HL
    ts = tidx - SCAN0
    slot = ts // CSR_TILE
    for s_ in cutlass.range_constexpr(NSLOT):
        more = Int32(1)
        while tc < TR and more != 0:
            rt = tc + rst
            if rt >= TR:
                rt = rt - TR
            if s_bits[rt // 32] >> rt % 32 & Int32(1) != 0:
                more = Int32(0)
            else:
                tc = tc + 1
        rts[s_] = Int32(-1)
        if ts >= 0 and slot == s_:
            tpi[0] = Int32(0)
            tpf[0] = Float32(0.0)
        if tc < TR:
            rt = tc + rst
            if rt >= TR:
                rt = rt - TR
            rts[s_] = rt
            if ts >= 0 and slot == s_:
                rr = ts - s_ * CSR_TILE
                r = rt * CSR_TILE + rr
                jr = s_cum[rt // 32] + cute.arch.popc(
                    s_bits[rt // 32] & (Int32(1) << rt % 32) - Int32(1)
                )
                tpi[0] = ld(mk, (mslot + Int64(jr)) * Int64(4) + Int64(rr // 32))
                if r < NR:
                    tpf[0] = Float32(
                        ld(mHm, p64 * NR64 + Int64(r))
                        >> Int32(h64 - HL if cutlass.const_expr(HL > 16) else h64)
                        & Int32(1)
                    )
            tc = tc + 1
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
    s_kb: cute.Tensor,
    s_kp: cute.Tensor,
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
    m2: Float32,
    tidx: Int32,
    lane: Int32,
    wi: Int32,
    s_tm: cute.Tensor,
    mk: cute.Tensor,
    s_cum: cute.Tensor,
    mslot: Int64,
    rts: cute.Tensor,
    HL: cutlass.Constexpr[int],
    MASKED: cutlass.Constexpr[bool],
    s_ro: cute.Tensor,
    sq_n: Int32,
    sgo_n: Int32,
    sdq_n: Int32,
    PERIODIC: cutlass.Constexpr[bool] = False,
):
    H = 2 * HL
    ts = tidx - SCAN0
    if pbuf >= 0:
        if ts >= 0 and ts < BQ:
            s_mrs[pbuf * BQ + ts] = mpi[0]
            lse2 = cute.fma(mpf[0], Float32(LOG2E), Float32(0.0))
            s_ml[pbuf * BQ + ts] = m2 - lse2
            s_md[pbuf * BQ + ts] = mpf[1]
            s_mp[(pbuf * BQ + ts) * 3] = mpf[2]
            s_mp[(pbuf * BQ + ts) * 3 + 1] = mpf[3]
            s_mp[(pbuf * BQ + ts) * 3 + 2] = mpf[4]
    if cutlass.const_expr(MASKED):
        slot = ts // CSR_TILE
        while qh - qt < BQ and rts[0] >= 0:
            rt_my = rts[0]
            if slot == 1:
                rt_my = rts[1]
            if slot == 2:
                rt_my = rts[2]
            fl = Int32(0)
            if ts >= 0 and rt_my >= 0:
                if tpi[0] >> ts % 32 & Int32(1) != 0 and tpf[0] != Float32(0.0):
                    fl = Int32(1)
            bal = cute.arch.vote_ballot_sync(fl != 0)
            sc = cute.arch.popc(bal & ~(Int32(-1) << lane))
            if lane == 0:
                s_wc[wi - SCAN_W0] = cute.arch.popc(bal)
            scan_bar()
            if ts >= 0 and fl != 0:
                off = sc
                for w in cutlass.range_constexpr(NT // 32 - SCAN_W0):
                    if w < wi - SCAN_W0:
                        off = off + s_wc[w]
                s_q[(qh + off) % QCAP] = rt_my * CSR_TILE + ts % CSR_TILE
            tot = Int32(0)
            for w in cutlass.range_constexpr(NT // 32 - SCAN_W0):
                tot = tot + s_wc[w]
            qh = qh + tot
            scan_bar()
            tc = tile_advance3(
                tc,
                s_bits,
                TR,
                rst,
                tpi,
                tpf,
                mHm,
                p64,
                h64,
                NR64,
                NR,
                tidx,
                mk,
                s_cum,
                mslot,
                rts,
                HL,
            )
    else:
        while qh - qt < BQ and tc < TR:
            rt = tc + rst
            if rt >= TR:
                rt = rt - TR
            fl = Int32(0)
            sc = Int32(0)
            if ts >= 0 and ts < CSR_TILE:
                if cutlass.const_expr(MASKED):
                    if tpi[0] >> ts % 32 & Int32(1) != 0 and tpf[0] != Float32(0.0):
                        fl = Int32(1)
                else:
                    sdv = tpi[1]
                    if cutlass.const_expr(PERIODIC):
                        if tpi[0] != 0 and tpf[0] != Float32(0.0) and sdv >= 0:
                            fl = Int32(1)
                    else:
                        if tpi[0] != 0 and tpf[0] != Float32(0.0) and (sdv >= 0):
                            cgap = Float32(0.0)
                            for c in cutlass.range_constexpr(3):
                                blo = cute.arch.fmin(s_kb[66 + c], s_kb[74 + c])
                                bhi = cute.arch.fmax(s_kb[69 + c], s_kb[77 + c])
                                g = cute.arch.fmax(
                                    cute.arch.fmax(blo - tpf[1 + c], tpf[1 + c] - bhi), Float32(0.0)
                                )
                                cgap = cgap + g * g
                            if cgap < cut2:
                                for g8 in cutlass.range_constexpr(8):
                                    if fl == 0:
                                        kb = g8 * 8
                                        bb = cute.make_rmem_tensor(cute.make_layout(8), Float32)
                                        cute.autovec_copy(
                                            cute.make_tensor(
                                                gptr(s_kb, Int32(kb), Float32, 16),
                                                cute.make_layout(4),
                                            ),
                                            cute.make_tensor(bb.iterator, cute.make_layout(4)),
                                        )
                                        cute.autovec_copy(
                                            cute.make_tensor(
                                                gptr(s_kb, Int32(kb + 4), Float32, 16),
                                                cute.make_layout(4),
                                            ),
                                            cute.make_tensor(bb.iterator + 4, cute.make_layout(4)),
                                        )
                                        gap = Float32(0.0)
                                        for c in cutlass.range_constexpr(3):
                                            g = cute.arch.fmax(
                                                cute.arch.fmax(
                                                    bb[2 + c] - tpf[1 + c], tpf[1 + c] - bb[5 + c]
                                                ),
                                                Float32(0.0),
                                            )
                                            gap = gap + g * g
                                        if gap < cut2:
                                            ksv8 = cute.make_rmem_tensor(cute.make_layout(8), Int32)
                                            cute.autovec_copy(
                                                cute.make_tensor(
                                                    gptr(s_ks, Int32(kb), Int32, 16),
                                                    cute.make_layout(4),
                                                ),
                                                cute.make_tensor(
                                                    ksv8.iterator, cute.make_layout(4)
                                                ),
                                            )
                                            cute.autovec_copy(
                                                cute.make_tensor(
                                                    gptr(s_ks, Int32(kb + 4), Int32, 16),
                                                    cute.make_layout(4),
                                                ),
                                                cute.make_tensor(
                                                    ksv8.iterator + 4, cute.make_layout(4)
                                                ),
                                            )
                                            hit = Int32(0)
                                            for kk in cutlass.range_constexpr(8):
                                                kp4 = cute.make_rmem_tensor(
                                                    cute.make_layout(4), Float32
                                                )
                                                cute.autovec_copy(
                                                    cute.make_tensor(
                                                        gptr(
                                                            s_kp, Int32((kb + kk) * 4), Float32, 16
                                                        ),
                                                        cute.make_layout(4),
                                                    ),
                                                    kp4,
                                                )
                                                dx0 = tpf[1] - kp4[0]
                                                dy0 = tpf[2] - kp4[1]
                                                dz0 = tpf[3] - kp4[2]
                                                near = dx0 * dx0 + dy0 * dy0 + dz0 * dz0 < cut2
                                                samek = ksv8[kk] == sdv
                                                hit = hit | (
                                                    Int32(1) if near and samek else Int32(0)
                                                )
                                            fl = fl | hit
                sc = fl
                for o in cutlass.range_constexpr(5):
                    y = cute.arch.shuffle_sync_up(sc, 1 << o)
                    if lane >= 1 << o:
                        sc = sc + y
                if lane == 31:
                    s_wc[wi - SCAN0 // 32] = sc
            scan_bar()
            if ts >= 0 and ts < CSR_TILE:
                if fl != 0:
                    off = sc - 1
                    for w in cutlass.range_constexpr(CSR_TILE // 32):
                        if w < wi - SCAN0 // 32:
                            off = off + s_wc[w]
                    s_q[(qh + off) % QCAP] = rt * CSR_TILE + ts
            qh = qh + s_wc[0] + s_wc[1] + s_wc[2] + s_wc[3]
            scan_bar()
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
                mk,
                s_cum,
                mslot,
                HL,
                MASKED,
                PERIODIC,
            )
    n = qh - qt
    if n > BQ:
        n = Int32(BQ)
    if ts >= 0 and ts < BQ:
        rid = Int32(-1)
        mpi[0] = Int32(-1)
        mpf.fill(0.0)
        ridv = s_q[qt % QCAP]
        if ts < n:
            rid = s_q[(qt + ts) % QCAP]
            ridv = rid
            rowc = p64 * N64 + Int64(row0 + rid)
            mpi[0] = ld(mSid, rowc)
            mpf[0] = ld(mLse, (p64 * Int64(H) + h64) * NR64 + Int64(rid))
            mpf[1] = ld(mDelta, (p64 * Int64(H) + h64) * NR64 + Int64(rid))
            if cutlass.const_expr(not PERIODIC):
                mpf[2] = ld(mPos, rowc * Int64(3))
                mpf[3] = ld(mPos, rowc * Int64(3) + Int64(1))
                mpf[4] = ld(mPos, rowc * Int64(3) + Int64(2))
        s_ids[cbuf * BQ + ts] = rid
        s_ro[cbuf * 3 * BQ + ts] = Int64(ridv) * Int64(sq_n)
        s_ro[(cbuf * 3 + 1) * BQ + ts] = Int64(ridv) * Int64(sgo_n)
        s_ro[(cbuf * 3 + 2) * BQ + ts] = Int64(ridv) * Int64(sdq_n)
    if ts == 0:
        s_tm[4 + cbuf] = n
    qt = qt + n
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
    mInv: cute.Tensor,
    mBase: cute.Tensor,
    mMask: cute.Tensor,
    mAny: cute.Tensor,
    mInv2: cute.Tensor,
    mFlg: cute.Tensor,
    mDq: cute.Tensor,
    mDk: cute.Tensor,
    mDv: cute.Tensor,
    mDpar: cute.Tensor,
    mDpos: cute.Tensor,
    mPdLb: cute.Tensor,
    mPdBand: cute.Tensor,
    mPdCount: cute.Tensor,
    mDLb: cute.Tensor,
    mDBand: cute.Tensor,
    N: Int32,
    NR: Int32,
    row0: Int32,
    TR: Int32,
    W: Int32,
    NCP: Int32,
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
    mma_ts: cute.TiledMma,
    HL: cutlass.Constexpr[int],
    WANT_GEOM: cutlass.Constexpr[bool],
    WANT_PARAMS: cutlass.Constexpr[bool],
    SPLIT: cutlass.Constexpr[bool],
    USE_INV: cutlass.Constexpr[bool],
    HPC: cutlass.Constexpr[int] = 1,
    FLAGS: cutlass.Constexpr[bool] = False,
    PREZ: cutlass.Constexpr[bool] = False,
    PDLW: cutlass.Constexpr[bool] = False,
    ZPRE: cutlass.Constexpr[bool] = False,
    PREW: cutlass.Constexpr[bool] = False,
    PERIODIC: cutlass.Constexpr[bool] = False,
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
                mInv,
                mBase,
                mMask,
                mAny,
                mInv2,
                mFlg,
                mDq,
                mDk,
                mDv,
                mDpar,
                mDpos,
                mPdLb,
                mPdBand,
                mPdCount,
                mDLb,
                mDBand,
                N,
                NR,
                row0,
                TR,
                W,
                NCP,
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
                mma_ts,
                HL,
                WANT_GEOM,
                WANT_PARAMS,
                SPLIT,
                USE_INV,
                HPC,
                FLAGS,
                PREZ,
                ZPRE,
                PREW,
                PERIODIC,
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
            mInv,
            mBase,
            mMask,
            mAny,
            mInv2,
            mFlg,
            mDq,
            mDk,
            mDv,
            mDpar,
            mDpos,
            mPdLb,
            mPdBand,
            mPdCount,
            mDLb,
            mDBand,
            N,
            NR,
            row0,
            TR,
            W,
            NCP,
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
            mma_ts,
            HL,
            WANT_GEOM,
            WANT_PARAMS,
            SPLIT,
            USE_INV,
            HPC,
            FLAGS,
            PREZ,
            ZPRE,
            PREW,
            PERIODIC,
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
    mInv: cute.Tensor,
    mBase: cute.Tensor,
    mMask: cute.Tensor,
    mAny: cute.Tensor,
    mInv2: cute.Tensor,
    mFlg: cute.Tensor,
    mDq: cute.Tensor,
    mDk: cute.Tensor,
    mDv: cute.Tensor,
    mDpar: cute.Tensor,
    mDpos: cute.Tensor,
    mPdLb: cute.Tensor,
    mPdBand: cute.Tensor,
    mPdCount: cute.Tensor,
    mDLb: cute.Tensor,
    mDBand: cute.Tensor,
    N: Int32,
    NR: Int32,
    row0: Int32,
    TR: Int32,
    W: Int32,
    NCP: Int32,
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
    mma_ts: cute.TiledMma,
    HL: cutlass.Constexpr[int],
    WANT_GEOM: cutlass.Constexpr[bool],
    WANT_PARAMS: cutlass.Constexpr[bool],
    SPLIT: cutlass.Constexpr[bool],
    USE_INV: cutlass.Constexpr[bool],
    HPC: cutlass.Constexpr[int] = 1,
    FLAGS: cutlass.Constexpr[bool] = False,
    PREZ: cutlass.Constexpr[bool] = False,
    ZPRE: cutlass.Constexpr[bool] = False,
    PREW: cutlass.Constexpr[bool] = False,
    PERIODIC: cutlass.Constexpr[bool] = False,
):
    tidx, _, _ = cute.arch.thread_idx()
    bx, hdg, p = cute.arch.block_idx()
    assert HPC == 1 or not SPLIT, "k_dtc: a head loop only on the non-split paths"  # noqa: S101
    hd = hdg * HPC
    NKB = (N + BK - 1) // BK
    if cutlass.const_expr(PERIODIC):
        nx_body = NKB * NSPLIT
        lid = hdg * nx_body + bx
        bx = lid // (HL // HPC)
        hdg = lid - bx * (HL // HPC)
        hd = hdg * HPC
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
    PFE = not USE_INV
    pf_c1 = Float32(0.0)
    pf_a1 = Float32(0.0)
    pf_b1 = Float32(0.0)
    pf_m1 = Float32(0.0)
    pf_elo = Int32(0)
    pf_ehi = Int32(0)
    pf_col = Int32(-1)
    pf_rp = Int32(0)
    pf_am = Int32(0)
    pf_sd = Int32(-1)
    pf_px = Float32(0.0)
    pf_py = Float32(0.0)
    pf_pz = Float32(0.0)
    pf_fb = Int32(0)
    if cutlass.const_expr(FLAGS):
        for hz in cutlass.range_constexpr(HPC):
            if ld(mFlg, (p64 * Int64(HL) + Int64(hd + hz)) * Int64(NKB) + Int64(kb)) != 0:
                pf_fb = pf_fb | Int32(1 << hz)
    if cutlass.const_expr(PFE):
        if cutlass.const_expr(not PERIODIC):
            pf_c1 = ld(mPar, Int64(4))
            pf_a1 = ld(mPar, Int64(5))
            pf_b1 = ld(mPar, Int64(6))
            pf_m1 = ld(mPar, Int64(7))
            rpb0 = p64 * Int64(TR + 1)
            pf_elo = ld(mRowptr, rpb0)
            pf_ehi = ld(mRowptr, rpb0 + Int64(TR))
            if tidx < W:
                pf_col = ld(mCols, p64 * Int64(W) + Int64(tidx))
            if tidx <= TR and TR < RP_CAP:
                pf_rp = ld(mRowptr, rpb0 + Int64(tidx))
        if tidx < BK:
            if c0 + tidx < N:
                rowk0 = p64 * N64 + Int64(c0 + tidx)
                pf_am = ld(mAmask, rowk0)
                pf_sd = ld(mSid, rowk0)
                if cutlass.const_expr(not PERIODIC):
                    pf_px = ld(mPos, rowk0 * Int64(3))
                    pf_py = ld(mPos, rowk0 * Int64(3) + Int64(1))
                    pf_pz = ld(mPos, rowk0 * Int64(3) + Int64(2))
    smem = cutlass.utils.SmemAllocator()
    sK = smem.allocate_tensor(BFloat16, cute.make_layout(3 * KV_PIECE), byte_alignment=1024)
    sQ = smem.allocate_tensor(BFloat16, cute.make_layout(3 * KV_PIECE), byte_alignment=1024)
    sO = smem.allocate_tensor(BFloat16, cute.make_layout(3 * KV_PIECE), byte_alignment=1024)
    sPS = smem.allocate_tensor(BFloat16, cute.make_layout(3 * PS_PIECE), byte_alignment=1024)
    s_bits = smem.allocate_tensor(Int32, cute.make_layout(TRW_MAX), byte_alignment=16)
    s_cum = smem.allocate_tensor(Int32, cute.make_layout(TRW_MAX), byte_alignment=16)
    s_kp = smem.allocate_tensor(Float32, cute.make_layout(BK * 4), byte_alignment=16)
    s_ks = smem.allocate_tensor(Int32, cute.make_layout(BK), byte_alignment=16)
    s_q = smem.allocate_tensor(Int32, cute.make_layout(QCAP), byte_alignment=16)
    s_ids = smem.allocate_tensor(Int32, cute.make_layout(3 * BQ), byte_alignment=16)
    s_ro = smem.allocate_tensor(Int64, cute.make_layout(3 * 3 * BQ), byte_alignment=16)
    s_mrs = smem.allocate_tensor(Int32, cute.make_layout(3 * BQ), byte_alignment=16)
    s_mp = smem.allocate_tensor(Float32, cute.make_layout(3 * BQ * 3), byte_alignment=16)
    s_ml = smem.allocate_tensor(Float32, cute.make_layout(3 * BQ), byte_alignment=16)
    s_md = smem.allocate_tensor(Float32, cute.make_layout(3 * BQ), byte_alignment=16)
    if cutlass.const_expr(WANT_PARAMS):
        s_pr = smem.allocate_tensor(Float32, cute.make_layout(NT // 32 * 3), byte_alignment=16)
        s_pacc = smem.allocate_tensor(Float32, cute.make_layout(NT * 3), byte_alignment=16)
    s_kb = smem.allocate_tensor(Float32, cute.make_layout(80), byte_alignment=16)
    s_wc = smem.allocate_tensor(Int32, cute.make_layout(NT // 32 - SCAN_W0), byte_alignment=16)
    s_tm = smem.allocate_tensor(Int32, cute.make_layout(8), byte_alignment=16)
    s_mb = smem.allocate_tensor(Int64, cute.make_layout(8), byte_alignment=16)
    s_rp = smem.allocate_tensor(Int32, cute.make_layout(RP_CAP), byte_alignment=16)
    live0 = Int32(1)
    fbits = Int32(-1)
    if cutlass.const_expr(FLAGS):
        fbits = pf_fb
        if fbits == 0:
            live0 = Int32(0)
        if live0 == 0:
            if cutlass.const_expr(not SPLIT):
                z8f = cute.make_rmem_tensor(cute.make_layout(8), Float32)
                z8f.fill(0.0)
                for hz in cutlass.range_constexpr(HPC):
                    hzf = Int64(hd + hz + HL)
                    dkf0 = p64 * Int64(sdk_p) + hzf * Int64(sdk_h)
                    dvf0 = p64 * Int64(sdv_p) + hzf * Int64(sdv_h)
                    for it in cutlass.range_constexpr(BK * DH_ // 8 // NT):
                        idx = it * NT + tidx
                        rr = idx // (DH_ // 8)
                        cc = idx % (DH_ // 8) * 8
                        if c0 + rr < N:
                            cute.autovec_copy(
                                z8f,
                                cute.make_tensor(
                                    gptr(
                                        mDk,
                                        dkf0 + Int64(c0 + rr) * Int64(sdk_n) + Int64(cc),
                                        Float32,
                                        32,
                                    ),
                                    cute.make_layout(8),
                                ),
                            )
                            cute.autovec_copy(
                                z8f,
                                cute.make_tensor(
                                    gptr(
                                        mDv,
                                        dvf0 + Int64(c0 + rr) * Int64(sdv_n) + Int64(cc),
                                        Float32,
                                        32,
                                    ),
                                    cute.make_layout(8),
                                ),
                            )
    TRW = (TR + 31) // 32
    k_am = Int32(0)
    k_sd = Int32(-1)
    kpx = Float32(0.0)
    kpy = Float32(0.0)
    kpz = Float32(0.0)
    mbv = Int32(0)
    bwv = Int32(0)
    if cutlass.const_expr(USE_INV):
        live0 = ld(mAny, p64 * Int64(NKB) + Int64(kb))
        if live0 != 0:
            if tidx < BK:
                if c0 + tidx < N:
                    rowk = p64 * N64 + Int64(c0 + tidx)
                    k_am = ld(mAmask, rowk)
                    k_sd = ld(mSid, rowk)
                    kpx = ld(mPos, rowk * Int64(3))
                    kpy = ld(mPos, rowk * Int64(3) + Int64(1))
                    kpz = ld(mPos, rowk * Int64(3) + Int64(2))
            NKT0 = (N + CSR_TILE - 1) // CSR_TILE
            mbv = ld(mBase, p64 * Int64(NKT0 + 1) + Int64(ktile))
            if tidx < TRW:
                bwv = ld(mInv2, (p64 * Int64(2 * NKT0) + Int64(kb)) * Int64(TRW) + Int64(tidx))
        if live0 == 0:
            if cutlass.const_expr(not SPLIT):
                z8d = cute.make_rmem_tensor(cute.make_layout(8), Float32)
                z8d.fill(0.0)
                for hz in cutlass.range_constexpr(HPC):
                    hzd = Int64(hd + hz + HL)
                    dkb0 = p64 * Int64(sdk_p) + hzd * Int64(sdk_h)
                    dvb0 = p64 * Int64(sdv_p) + hzd * Int64(sdv_h)
                    for it in cutlass.range_constexpr(BK * DH_ // 8 // NT):
                        idx = it * NT + tidx
                        rr = idx // (DH_ // 8)
                        cc = idx % (DH_ // 8) * 8
                        if c0 + rr < N:
                            cute.autovec_copy(
                                z8d,
                                cute.make_tensor(
                                    gptr(
                                        mDk,
                                        dkb0 + Int64(c0 + rr) * Int64(sdk_n) + Int64(cc),
                                        Float32,
                                        32,
                                    ),
                                    cute.make_layout(8),
                                ),
                            )
                            cute.autovec_copy(
                                z8d,
                                cute.make_tensor(
                                    gptr(
                                        mDv,
                                        dvb0 + Int64(c0 + rr) * Int64(sdv_n) + Int64(cc),
                                        Float32,
                                        32,
                                    ),
                                    cute.make_layout(8),
                                ),
                            )
    if live0 != 0:
        c1 = pf_c1
        a1 = pf_a1
        b1 = pf_b1
        m1 = pf_m1
        if cutlass.const_expr(not PFE and not PERIODIC):
            c1 = ld(mPar, Int64(4))
            a1 = ld(mPar, Int64(5))
            b1 = ld(mPar, Int64(6))
            m1 = ld(mPar, Int64(7))
        cm_dl = Float32(CM_DELTA)
        if cutlass.const_expr(not PERIODIC):
            cm_dl = Float32(CM_DELTA)
        cm_c1 = c1
        rc1 = Float32(1.0)
        l2rc1 = Float32(0.0)
        if cutlass.const_expr(not PERIODIC):
            rc1 = Float32(1.0) / c1
            l2rc1 = cute.math.log2(rc1)
        c1sq = c1 * c1
        sc2 = scale * Float32(LOG2E)
        m2 = m1 * Float32(LOG2E)
        cut2 = c1 * c1 * Float32(1.0001)
        fastenv = a1 > Float32(2.0) and b1 > Float32(1.0)
        nband = Int32(0)
        if cutlass.const_expr(PERIODIC):
            nband = ld(mPdCount, p64)
            nband = nband if nband < Int32(16) else Int32(16)
        rpb = p64 * Int64(TR + 1)
        cb = p64 * Int64(W)
        mslot = Int64(0)
        if cutlass.const_expr(PERIODIC):
            for w in cutlass.range(tidx, TRW, NT):
                s_bits[w] = Int32(-1)
            if tidx == 0:
                s_tm[1] = Int32(1)
            cute.arch.barrier()
        elif cutlass.const_expr(USE_INV):
            _NKT = (N + CSR_TILE - 1) // CSR_TILE
            mslot = (p64 * Int64(2) + Int64(kb % 2)) * Int64(W) + Int64(mbv)
            if tidx < TRW:
                s_bits[tidx] = bwv
            cute.arch.barrier()
            if tidx == 0:
                anyb = Int32(0)
                cum = Int32(0)
                for w in cutlass.range(0, TRW, 1):
                    bw = s_bits[w]
                    anyb = anyb | bw
                    s_cum[w] = cum
                    cum = cum + cute.arch.popc(bw)
                s_tm[1] = anyb
            cute.arch.barrier()
        else:
            for w in cutlass.range(tidx, TRW, NT):
                s_bits[w] = Int32(0)
            if tidx == 0:
                s_tm[1] = Int32(0)
            fastcsr = W <= NT and TR < RP_CAP
            if fastcsr and tidx <= TR:
                s_rp[tidx] = pf_rp
            cute.arch.barrier()
            e_lo = pf_elo
            e_hi = pf_ehi
            if fastcsr:
                e = tidx
                if e < W and e >= e_lo and e < e_hi and pf_col == ktile:
                    lo = Int32(0)
                    hi = TR
                    for _bs in cutlass.range_constexpr(16):
                        if hi - lo > 1:
                            mid = (lo + hi) // 2
                            if s_rp[mid] <= e:
                                lo = mid
                            else:
                                hi = mid
                    cute.arch.atomic_or(s_bits.iterator + lo // 32, Int32(1) << lo % 32)
                    s_tm[1] = Int32(1)
                e_hi = e_lo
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
            if cutlass.const_expr(not USE_INV):
                if c0 + tidx < N:
                    if cutlass.const_expr(PFE):
                        k_am = pf_am
                        k_sd = pf_sd
                        kpx = pf_px
                        kpy = pf_py
                        kpz = pf_pz
                    else:
                        rowk = p64 * N64 + Int64(c0 + tidx)
                        k_am = ld(mAmask, rowk)
                        k_sd = ld(mSid, rowk)
                        if cutlass.const_expr(not PERIODIC):
                            kpx = ld(mPos, rowk * Int64(3))
                            kpy = ld(mPos, rowk * Int64(3) + Int64(1))
                            kpz = ld(mPos, rowk * Int64(3) + Int64(2))
            ks = Int32(-2)
            if c0 + tidx < N and k_am != 0 and (k_sd >= 0):
                ks = k_sd
            s_ks[tidx] = ks
            s_kp[tidx * 4] = kpx
            s_kp[tidx * 4 + 1] = kpy
            s_kp[tidx * 4 + 2] = kpz
            if cutlass.const_expr(not PERIODIC):
                key_subboxes(s_kb, ks >= 0, Int32(0), kpx, kpy, kpz, tidx, lane)
                block_ranges(
                    cute.make_tensor(s_kb.iterator + 64, cute.make_layout(16)),
                    ks >= 0,
                    Int32(0),
                    kpx,
                    kpy,
                    kpz,
                    wi,
                    lane,
                )
        kbase = p64 * Int64(sk_p) + h64 * Int64(sk_h)
        vbase = p64 * Int64(sv_p) + h64 * Int64(sv_h)
        dkbase = p64 * Int64(sdk_p) + h64 * Int64(sdk_h)
        dvbase = p64 * Int64(sdv_p) + h64 * Int64(sdv_h)
        z4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
        z4.fill(0.0)
        if cutlass.const_expr(ZPRE):
            if dense_live:
                cute.arch.griddepcontrol_wait()
        if cutlass.const_expr(not SPLIT and not ZPRE):
            if not dense_live:
                for hz in cutlass.range_constexpr(HPC):
                    hz64 = Int64(hd + hz + HL)
                    dkz = p64 * Int64(sdk_p) + hz64 * Int64(sdk_h)
                    dvz = p64 * Int64(sdv_p) + hz64 * Int64(sdv_h)
                    for it in cutlass.range_constexpr(BK * DH_ // 4 // NT):
                        idx = it * NT + tidx
                        rr = idx // (DH_ // 4)
                        cc = idx % (DH_ // 4) * 4
                        if c0 + rr < N:
                            st4z(mDk, dkz + Int64(c0 + rr) * Int64(sdk_n) + Int64(cc), z4)
                            st4z(mDv, dvz + Int64(c0 + rr) * Int64(sdv_n) + Int64(cc), z4)
        if dense_live:
            if wi == 0:
                cute.arch.alloc_tmem(512, s_tm.iterator)
            if tidx == 0:
                cute.arch.mbarrier_init(s_mb.iterator, 2)
                cute.arch.mbarrier_init(s_mb.iterator + 1, 1)
                cute.arch.mbarrier_init(s_mb.iterator + 2, 1)
                cute.arch.mbarrier_init(s_mb.iterator + 3, 1)
                cute.arch.mbarrier_init(s_mb.iterator + 4, 2)
                cute.arch.mbarrier_init(s_mb.iterator + 5, 1)
            cute.arch.mbarrier_init_fence()
        cute.arch.barrier()
        if dense_live:
            tmem_ptr = cute.arch.retrieve_tmem_ptr(Float32, 16, s_tm.iterator)
            at_s = cute.make_mma_atom(mma_s.op)
            at_kv = cute.make_mma_atom(mma_kv.op)
            at_q = cute.make_mma_atom(mma_q.op)
            at_ts = cute.make_mma_atom(mma_ts.op)
            if wi == 0:
                cute.arch.relinquish_tmem_alloc_permit()
            la_s = sm100_utils.make_smem_layout_a(mma_s, (BK, BQ, DH_), BFloat16, 3)
            lb_s = sm100_utils.make_smem_layout_b(mma_s, (BK, BQ, DH_), BFloat16, 3)
            la_kv = sm100_utils.make_smem_layout_a(mma_kv, (DH_, BK, BQ), BFloat16, 3)
            lb_kv = sm100_utils.make_smem_layout_b(mma_kv, (DH_, BK, BQ), BFloat16, 3)
            la_q = sm100_utils.make_smem_layout_a(mma_q, (DH_, BQ, BK), BFloat16, 3)
            lb_q = sm100_utils.make_smem_layout_b(mma_q, (DH_, BQ, BK), BFloat16, 3)
            fA_K = mma_s.make_fragment_A(
                cute.make_tensor(
                    cute.recast_ptr(sK.iterator, la_s.inner, dtype=BFloat16), la_s.outer
                )
            )
            la_vt = sm100_utils.make_smem_layout_a(mma_ts, (BK, BQ, DH_), BFloat16, 3)
            tVt = cute.make_tensor(
                cute.recast_ptr(tmem_ptr + TM_VP, dtype=BFloat16),
                mma_ts.make_fragment_A(la_vt.outer).layout,
            )
            cVa = mma_ts.get_slice(0).partition_A(cute.make_identity_tensor((BK, DH_)))
            fB_Q = mma_s.make_fragment_B(
                cute.make_tensor(
                    cute.recast_ptr(sQ.iterator, lb_s.inner, dtype=BFloat16), lb_s.outer
                )
            )
            fB_dO = mma_s.make_fragment_B(
                cute.make_tensor(
                    cute.recast_ptr(sO.iterator, lb_s.inner, dtype=BFloat16), lb_s.outer
                )
            )
            fB_PS = mma_kv.make_fragment_B(
                cute.make_tensor(
                    cute.recast_ptr(sPS.iterator, lb_kv.inner, dtype=BFloat16), lb_kv.outer
                )
            )
            fA_dOm = mma_kv.make_fragment_A(
                cute.make_tensor(
                    cute.recast_ptr(sO.iterator, la_kv.inner, dtype=BFloat16), la_kv.outer
                )
            )
            fA_Qm = mma_kv.make_fragment_A(
                cute.make_tensor(
                    cute.recast_ptr(sQ.iterator, la_kv.inner, dtype=BFloat16), la_kv.outer
                )
            )
            fA_Km = mma_q.make_fragment_A(
                cute.make_tensor(
                    cute.recast_ptr(sK.iterator, la_q.inner, dtype=BFloat16), la_q.outer
                )
            )
            fB_dSm = mma_q.make_fragment_B(
                cute.make_tensor(
                    cute.recast_ptr(sPS.iterator, lb_q.inner, dtype=BFloat16), lb_q.outer
                )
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
            if cutlass.const_expr(WANT_PARAMS):
                for ac in cutlass.range_constexpr(3):
                    s_pacc[tidx * 3 + ac] = Float32(0.0)
            _sdqn64 = Int64(sdq_n)
            ph1 = Int32(0)
            ph2 = Int32(0)
            ph3 = Int32(0)
            ph4 = Int32(0)
            ph5 = Int32(0)
            rst = kb % TR
            if cutlass.const_expr(PREW):
                cute.arch.griddepcontrol_wait()
            for hi in cutlass.range(HPC):
                h64 = Int64(hd + hi + HL)
                kbase = p64 * Int64(sk_p) + h64 * Int64(sk_h)
                vbase = p64 * Int64(sv_p) + h64 * Int64(sv_h)
                dkbase = p64 * Int64(sdk_p) + h64 * Int64(sdk_h)
                dvbase = p64 * Int64(sdv_p) + h64 * Int64(sdv_h)
                qbase = p64 * Int64(sq_p) + h64 * Int64(sq_h)
                gbase = p64 * Int64(sgo_p) + h64 * Int64(sgo_h)
                dqbase = p64 * Int64(sdq_p) + h64 * Int64(sdq_h)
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
                rts = cute.make_rmem_tensor(cute.make_layout(NSLOT), Int32)
                rts.fill(-1)
                if cutlass.const_expr(USE_INV):
                    tc = tile_advance3(
                        tc,
                        s_bits,
                        TR,
                        rst,
                        tpi,
                        tpf,
                        mHm,
                        p64,
                        h64,
                        NR64,
                        NR,
                        tidx,
                        mMask,
                        s_cum,
                        mslot,
                        rts,
                        HL,
                    )
                else:
                    if fbits >> hi & Int32(1) != 0:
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
                            mMask,
                            s_cum,
                            mslot,
                            HL,
                            USE_INV,
                            PERIODIC,
                        )
                    else:
                        tc = TR
                n_cur = Int32(0)
                nown = Int32(1)
                if wi >= SCAN_W0:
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
                        s_kb,
                        s_kp,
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
                        m2,
                        tidx,
                        lane,
                        wi,
                        s_tm,
                        mMask,
                        s_cum,
                        mslot,
                        rts,
                        HL,
                        USE_INV,
                        s_ro,
                        sq_n,
                        sgo_n,
                        sdq_n,
                        PERIODIC,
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
                                s_kb,
                                s_kp,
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
                                m2,
                                tidx,
                                lane,
                                wi,
                                s_tm,
                                mMask,
                                s_cum,
                                mslot,
                                rts,
                                HL,
                                USE_INV,
                                s_ro,
                                sq_n,
                                sgo_n,
                                sdq_n,
                                PERIODIC,
                            )
                            nown = Int32(0) if cnt % NSPLIT == sp else Int32(1)
                            cnt = cnt + 1
                cute.arch.barrier()
                n_cur = s_tm[4]
                if n_cur > 0:
                    gather_rows(mQ, qbase, s_ro, Int32(0), tidx, pfq)
                    gather_rows(mGo, gbase, s_ro, Int32(BQ), tidx, pfo)
                    load_split_rows(mK, kbase, sk_n, c0, N, sK, tidx)
                    store_v_tmem(mV, vbase, sv_n, c0, N, tVt, cVa, wg, t128)
                    split_rows(pfq, sQ, tidx)
                    split_rows(pfo, sO, tidx)
                    cute.arch.fence_view_async_shared()
                    cute.arch.fence_view_async_tmem_store()
                    cute.arch.barrier()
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
                    if cutlass.const_expr(DP_EARLY):
                        for wsel in cutlass.range_constexpr(2, 4):
                            if wi == wsel:
                                for tj in cutlass.range_constexpr(3):
                                    ti = wsel % 2 * 3 + tj
                                    for k in cutlass.range_constexpr(DH_ // 16):
                                        if cutlass.const_expr(tj == 0 and k <= 1):
                                            at_ts.set(tcgen05.Field.ACCUMULATE, k != 0)
                                        if cutlass.const_expr(wsel == 2):
                                            cute.gemm(
                                                at_ts,
                                                tdP,
                                                tVt[None, None, k, TERMS[ti][0]],
                                                fB_dO[None, None, k, TERMS[ti][1]],
                                                tdP,
                                            )
                                        else:
                                            cute.gemm(
                                                at_ts,
                                                tdPb,
                                                tVt[None, None, k, TERMS[ti][0]],
                                                fB_dO[None, None, k, TERMS[ti][1]],
                                                tdPb,
                                            )
                                with cute.arch.elect_one():
                                    tcgen05.commit(s_mb.iterator + 4)
                n_nxt = Int32(0)
                nown = Int32(1)
                if wi >= SCAN_W0:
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
                        s_kb,
                        s_kp,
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
                        m2,
                        tidx,
                        lane,
                        wi,
                        s_tm,
                        mMask,
                        s_cum,
                        mslot,
                        rts,
                        HL,
                        USE_INV,
                        s_ro,
                        sq_n,
                        sgo_n,
                        sdq_n,
                        PERIODIC,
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
                                s_kb,
                                s_kp,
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
                                m2,
                                tidx,
                                lane,
                                wi,
                                s_tm,
                                mMask,
                                s_cum,
                                mslot,
                                rts,
                                HL,
                                USE_INV,
                                s_ro,
                                sq_n,
                                sgo_n,
                                sdq_n,
                                PERIODIC,
                            )
                            nown = Int32(0) if cnt % NSPLIT == sp else Int32(1)
                            cnt = cnt + 1
                cute.arch.barrier()
                n_nxt = s_tm[5]
                if cutlass.const_expr(not DP_EARLY):
                    if n_cur > 0:
                        for wsel in cutlass.range_constexpr(2, 4):
                            if wi == wsel:
                                for tj in cutlass.range_constexpr(3):
                                    ti = wsel % 2 * 3 + tj
                                    for k in cutlass.range_constexpr(DH_ // 16):
                                        if cutlass.const_expr(tj == 0 and k <= 1):
                                            at_ts.set(tcgen05.Field.ACCUMULATE, k != 0)
                                        if cutlass.const_expr(wsel == 2):
                                            cute.gemm(
                                                at_ts,
                                                tdP,
                                                tVt[None, None, k, TERMS[ti][0]],
                                                fB_dO[None, None, k, TERMS[ti][1]],
                                                tdP,
                                            )
                                        else:
                                            cute.gemm(
                                                at_ts,
                                                tdPb,
                                                tVt[None, None, k, TERMS[ti][0]],
                                                fB_dO[None, None, k, TERMS[ti][1]],
                                                tdPb,
                                            )
                                with cute.arch.elect_one():
                                    tcgen05.commit(s_mb.iterator + 4)
                cbf = Int32(0)
                first_chunk = Int32(1)
                while n_cur > 0:
                    cbn = cbf + 1
                    if cbn == 3:
                        cbn = Int32(0)
                    cbnn = cbn + 1
                    if cbnn == 3:
                        cbnn = Int32(0)
                    if cutlass.const_expr(PERIODIC):
                        hLb = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                        hBand = cute.make_rmem_tensor(cute.make_layout(32), Float32)
                        for pe in cutlass.range_constexpr(4):
                            qr, kr = Int32(cS[pe][1]), Int32(cS[pe][0])
                            rid, col = s_ids[cbf * BQ + qr], c0 + kr
                            live = rid >= 0 and col < N and s_mrs[cbf * BQ + qr] == s_ks[kr]
                            off = Int64(0)
                            if live:
                                off = (p64 * NR64 + Int64(rid)) * Int64(NCP) + Int64(col)
                            hLb[pe] = ld(mPdLb, off)
                        for pe in cutlass.range_constexpr(4):
                            qr, kr = Int32(cS[pe][1]), Int32(cS[pe][0])
                            rid, col = s_ids[cbf * BQ + qr], c0 + kr
                            live = rid >= 0 and col < N and s_mrs[cbf * BQ + qr] == s_ks[kr]
                            off = Int64(0)
                            if live:
                                off = (p64 * NR64 + Int64(rid)) * Int64(NCP) + Int64(col)
                            bandsh = load_band4(mPdBand, off * Int64(32))
                            for be in cutlass.range_constexpr(8):
                                hBand[pe * 8 + be] = bandsh[be]
                    cute.arch.mbarrier_wait(s_mb.iterator, ph1)
                    ph1 = ph1 ^ 1
                    vS = cute.make_rmem_tensor(cS.shape, Float32)
                    vSb = cute.make_rmem_tensor(cS.shape, Float32)
                    cute.copy(ldS, tLS, vS)
                    cute.copy(ldS, tLSb, vSb)
                    cute.arch.fence_view_async_tmem_load()
                    for e in cutlass.range_constexpr(0, NE, 2):
                        vS[e], vS[e + 1] = cute.arch.add_packed_f32x2(
                            (vS[e], vS[e + 1]), (vSb[e], vSb[e + 1])
                        )
                    ddv = cute.make_rmem_tensor(cS.shape, Float32)
                    ecc = cute.make_rmem_tensor(cS.shape, Float32)
                    eca = cute.make_rmem_tensor(cS.shape, Float32)
                    ecb = cute.make_rmem_tensor(cS.shape, Float32)
                    cmf = cute.make_rmem_tensor(cS.shape, Float32)
                    cmf.fill(1.0)
                    axm = Float32(0.0)
                    if cutlass.const_expr(PERIODIC):
                        for e in cutlass.range_constexpr(NE):
                            vS[e] = vS[e] * scale
                            axm = cute.arch.fmax(axm, cute.arch.fmax(vS[e], -vS[e]))
                        if cute.arch.vote_ballot_sync(axm > Float32(_CM_KNEE)) != 0:
                            for e in cutlass.range_constexpr(NE):
                                vS[e], cmf[e] = cut_cap(vS[e])
                    else:
                        for e in cutlass.range_constexpr(NE):
                            vS[e] = vS[e] * sc2
                            axm = cute.arch.fmax(axm, cute.arch.fmax(vS[e], -vS[e]))
                        if (
                            cute.arch.vote_ballot_sync(axm > Float32(_CM_KNEE * 1.4426950408889634))
                            != 0
                        ):
                            for e in cutlass.range_constexpr(NE):
                                vS[e], cmf[e] = cut_cap_l2(vS[e])
                    if cutlass.const_expr(WANT_PARAMS):
                        ecc.fill(0.0)
                        eca.fill(0.0)
                        ecb.fill(0.0)
                    r_rs = cute.make_rmem_tensor(cute.make_layout(2), Int32)
                    r_ps = cute.make_rmem_tensor(cute.make_layout(8), Float32)
                    vP = cute.make_rmem_tensor(cS.shape, Float32)
                    vPb = cute.make_rmem_tensor(cS.shape, Float32)
                    if cutlass.const_expr(PERIODIC):
                        cute.arch.mbarrier_wait(s_mb.iterator + 4, ph4)
                        ph4 = ph4 ^ 1
                        cute.copy(ldS, tLdP, vP)
                        cute.copy(ldS, tLdPb, vPb)
                        cute.arch.fence_view_async_tmem_load()
                        for e in cutlass.range_constexpr(0, NE, 2):
                            vP[e], vP[e + 1] = cute.arch.add_packed_f32x2(
                                (vP[e], vP[e + 1]), (vPb[e], vPb[e + 1])
                            )
                    if cutlass.const_expr(PERIODIC):
                        for ep in cutlass.range_constexpr(0, NE, 4):
                            pairOff = cute.make_rmem_tensor(cute.make_layout(4), Int64)
                            pairLive = cute.make_rmem_tensor(cute.make_layout(4), Int32)
                            pairLse = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                            pairLb = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                            pairP = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                            pairW = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                            pairP.fill(0.0)
                            pairW.fill(0.0)
                            bandBatch = cute.make_rmem_tensor(cute.make_layout(32), Float32)
                            for pe in cutlass.range_constexpr(4):
                                e = ep + pe
                                qr, kr = Int32(cS[e][1]), Int32(cS[e][0])
                                rid, col = s_ids[cbf * BQ + qr], c0 + kr
                                pairLse[pe] = s_ml[cbf * BQ + qr]
                                vP[e] = vP[e] - s_md[cbf * BQ + qr]
                                live = rid >= 0 and col < N and s_mrs[cbf * BQ + qr] == s_ks[kr]
                                pairLive[pe] = Int32(1) if live else Int32(0)
                                pairOff[pe] = Int64(0)
                                if live:
                                    pairOff[pe] = (p64 * NR64 + Int64(rid)) * Int64(NCP) + Int64(
                                        col
                                    )
                            if cutlass.const_expr(ep == 0):
                                pairLb, bandBatch = hLb, hBand
                            else:
                                for pe in cutlass.range_constexpr(4):
                                    pairLb[pe] = ld(mPdLb, pairOff[pe])
                                for pe in cutlass.range_constexpr(4):
                                    bands0 = load_band4(mPdBand, pairOff[pe] * Int64(32))
                                    for be in cutlass.range_constexpr(8):
                                        bandBatch[pe * 8 + be] = bands0[be]
                            for pe in cutlass.range_constexpr(4):
                                e = ep + pe
                                if pairLive[pe] != 0 and pairLb[pe] > Float32(-5.0e29):
                                    pc = cute.math.exp2(
                                        vS[e] * Float32(LOG2E) + pairLb[pe] + pairLse[pe],
                                        approx=True,
                                        ftz=True,
                                    )
                                    pairP[pe], pairW[pe] = pc, pc
                                    cute.arch.atomic_add(
                                        mDLb.iterator + pairOff[pe], vP[e] * pc * Float32(LN2)
                                    )
                            wmore = Int32(1)
                            for kb4 in cutlass.range(0, nband, 4, unroll=1):
                                if wmore != Int32(0):
                                    if kb4 > Int32(0):
                                        for pe in cutlass.range_constexpr(4):
                                            if pairLive[pe] != 0:
                                                boff4 = (
                                                    pairOff[pe] * Int64(16) + Int64(kb4)
                                                ) * Int64(2)
                                                bands = load_band4(mPdBand, boff4)
                                                for be in cutlass.range_constexpr(8):
                                                    bandBatch[pe * 8 + be] = bands[be]
                                    for pe in cutlass.range_constexpr(4):
                                        e = ep + pe
                                        if pairLive[pe] != 0:
                                            boff4 = (pairOff[pe] * Int64(16) + Int64(kb4)) * Int64(
                                                2
                                            )
                                            for bi in cutlass.range_constexpr(4):
                                                bt, bb = (
                                                    bandBatch[pe * 8 + bi * 2],
                                                    bandBatch[pe * 8 + bi * 2 + 1],
                                                )
                                                pb = cute.math.exp2(
                                                    bt * (vS[e] * Float32(LOG2E))
                                                    + bb
                                                    + pairLse[pe],
                                                    approx=True,
                                                    ftz=True,
                                                )
                                                if bb > Float32(-5.0e29):
                                                    pairP[pe] = pairP[pe] + pb
                                                    pairW[pe] = pairW[pe] + bt * pb
                                                    gu = vP[e] * pb
                                                    add_band(
                                                        mDBand,
                                                        boff4 + Int64(bi * 2),
                                                        gu * vS[e],
                                                        gu * Float32(LN2),
                                                    )
                                    tail = Int32(0)
                                    for pe in cutlass.range_constexpr(4):
                                        if pairLive[pe] != Int32(0):
                                            pairLive[pe] = (
                                                Int32(1)
                                                if bandBatch[pe * 8 + 7] > Float32(-5.0e29)
                                                else Int32(0)
                                            )
                                        tail = tail | pairLive[pe]
                                    wmore = (
                                        Int32(1)
                                        if cute.arch.vote_any_sync(tail != Int32(0))
                                        else Int32(0)
                                    )
                            for pe in cutlass.range_constexpr(4):
                                e = ep + pe
                                vS[e] = pairP[pe]
                                cmf[e] = vP[e] * pairW[pe] * cmf[e] * scale
                    else:
                        if fastenv:
                            for hh in cutlass.range_constexpr(2):
                                for jj in cutlass.range_constexpr(2):
                                    rb_ = cbf * BQ + Int32(cS[jj + 4 * hh][1])
                                    r_rs[jj] = s_mrs[rb_]
                                    r_ps[jj * 4] = s_mp[rb_ * 3]
                                    r_ps[jj * 4 + 1] = s_mp[rb_ * 3 + 1]
                                    r_ps[jj * 4 + 2] = s_mp[rb_ * 3 + 2]
                                    r_ps[jj * 4 + 3] = s_ml[rb_]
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
                                    dx, dy = cute.arch.add_packed_f32x2(
                                        (r_ps[jj * 4], r_ps[jj * 4 + 1]), (-kx, -ky)
                                    )
                                    dz = r_ps[jj * 4 + 2] - kz
                                    d2 = dx * dx + dy * dy + dz * dz
                                    env, ddv_d, edc, eda, edb = env_d2_fast(
                                        d2, rc1, l2rc1, a1, b1, c1sq
                                    )
                                    cm_ok = d2 > Float32(LIST_EPS)
                                    cm_rd = cute.math.rsqrt(
                                        d2 if cm_ok else Float32(1.0), approx=True, ftz=True
                                    )
                                    cm_rd = cm_rd if cm_ok else Float32(0.0)
                                    cm_t, cm_tp = cut_taper(d2 * cm_rd, cm_c1, cm_dl)
                                    cm_c2 = vS[e]
                                    cm_cd = cmf[e]
                                    vS[e] = cm_t * cm_c2
                                    cmf[e] = cm_t * cm_cd * scale
                                    cmq = cm_tp * cm_c2 * Float32(0.6931471805599453)
                                    pv = cute.math.exp2(
                                        vS[e] + (r_ps[jj * 4 + 3] - m2 * env), approx=True, ftz=True
                                    )
                                    ok = rs == ksv and env > Float32(0.0)
                                    vS[e] = pv if ok else Float32(0.0)
                                    if cutlass.const_expr(WANT_GEOM):
                                        ddv[e] = cmq * cm_rd - m1 * ddv_d
                                    if cutlass.const_expr(WANT_PARAMS):
                                        ecc[e] = -m1 * (edc if ok else Float32(0.0)) - cmq
                                        eca[e] = -m1 * (eda if ok else Float32(0.0))
                                        ecb[e] = -m1 * (edb if ok else Float32(0.0))
                        else:
                            for hh in cutlass.range_constexpr(2):
                                for jj in cutlass.range_constexpr(2):
                                    rb_ = cbf * BQ + Int32(cS[jj + 4 * hh][1])
                                    r_rs[jj] = s_mrs[rb_]
                                    r_ps[jj * 4] = s_mp[rb_ * 3]
                                    r_ps[jj * 4 + 1] = s_mp[rb_ * 3 + 1]
                                    r_ps[jj * 4 + 2] = s_mp[rb_ * 3 + 2]
                                    r_ps[jj * 4 + 3] = s_ml[rb_]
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
                                    dx, dy = cute.arch.add_packed_f32x2(
                                        (r_ps[jj * 4], r_ps[jj * 4 + 1]), (-kx, -ky)
                                    )
                                    dz = r_ps[jj * 4 + 2] - kz
                                    d2 = dx * dx + dy * dy + dz * dz
                                    env, ddv_d, edc, eda, edb = env_d2_bf(
                                        d2, rc1, l2rc1, a1, b1, c1sq
                                    )
                                    cm_ok = d2 > Float32(LIST_EPS)
                                    cm_rd = cute.math.rsqrt(
                                        d2 if cm_ok else Float32(1.0), approx=True, ftz=True
                                    )
                                    cm_rd = cm_rd if cm_ok else Float32(0.0)
                                    cm_t, cm_tp = cut_taper(d2 * cm_rd, cm_c1, cm_dl)
                                    cm_c2 = vS[e]
                                    cm_cd = cmf[e]
                                    vS[e] = cm_t * cm_c2
                                    cmf[e] = cm_t * cm_cd * scale
                                    cmq = cm_tp * cm_c2 * Float32(0.6931471805599453)
                                    pv = cute.math.exp2(
                                        vS[e] + (r_ps[jj * 4 + 3] - m2 * env), approx=True, ftz=True
                                    )
                                    ok = rs == ksv and env > Float32(0.0)
                                    vS[e] = pv if ok else Float32(0.0)
                                    if cutlass.const_expr(WANT_GEOM):
                                        ddv[e] = cmq * cm_rd - m1 * ddv_d
                                    if cutlass.const_expr(WANT_PARAMS):
                                        ecc[e] = -m1 * (edc if ok else Float32(0.0)) - cmq
                                        eca[e] = -m1 * (eda if ok else Float32(0.0))
                                        ecb[e] = -m1 * (edb if ok else Float32(0.0))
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
                        gather_rows(mGo, gbase, s_ro, (cbn * 3 + 1) * BQ, tidx, pfo)
                    if cutlass.const_expr(not PERIODIC):
                        cute.arch.mbarrier_wait(s_mb.iterator + 4, ph4)
                        ph4 = ph4 ^ 1
                        cute.copy(ldS, tLdP, vP)
                        cute.copy(ldS, tLdPb, vPb)
                        cute.arch.fence_view_async_tmem_load()
                        for e in cutlass.range_constexpr(0, NE, 2):
                            vP[e], vP[e + 1] = cute.arch.add_packed_f32x2(
                                (vP[e], vP[e + 1]), (vPb[e], vPb[e + 1])
                            )
                    dpa = Float32(0.0)
                    dpb = Float32(0.0)
                    dpc = Float32(0.0)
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
                            if cutlass.const_expr(WANT_GEOM):
                                kx = kx0
                                ky = ky0
                                kz = kz0
                                if cutlass.const_expr(e // 2 % 2 == 1):
                                    kx = kx1
                                    ky = ky1
                                    kz = kz1
                                coef = dsv * ddv[e]
                                dx, dy = cute.arch.add_packed_f32x2(
                                    (r_ps[jj * 4], r_ps[jj * 4 + 1]), (-kx, -ky)
                                )
                                dz = r_ps[jj * 4 + 2] - kz
                                kp = e // 2 % 2 * 3
                                kdp[kp], kdp[kp + 1] = cute.arch.fma_packed_f32x2(
                                    (-coef, -coef), (dx, dy), (kdp[kp], kdp[kp + 1])
                                )
                                kdp[kp + 2] = kdp[kp + 2] - coef * dz
                                cf[e] = coef
                            if cutlass.const_expr(WANT_PARAMS):
                                dpa, dpb = cute.arch.fma_packed_f32x2(
                                    (dsv, dsv), (ecc[e], eca[e]), (dpa, dpb)
                                )
                                dpc = dpc + dsv * ecb[e]
                            if cutlass.const_expr(PERIODIC):
                                vP[e] = cmf[e]
                            else:
                                vP[e] = dsv * cmf[e]
                    if cutlass.const_expr(WANT_PARAMS):
                        s_pacc[tidx * 3] = s_pacc[tidx * 3] + dpa
                        s_pacc[tidx * 3 + 1] = s_pacc[tidx * 3 + 1] + dpb
                        s_pacc[tidx * 3 + 2] = s_pacc[tidx * 3 + 2] + dpc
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
                            if cutlass.const_expr(wsel == 0):
                                for kh in cutlass.range_constexpr(2):
                                    for ti in cutlass.range_constexpr(6):
                                        for kk in cutlass.range_constexpr(2):
                                            k = 2 * kh + kk
                                            if cutlass.const_expr(
                                                kh == 0 and ti == 0 and (kk <= 1)
                                            ):
                                                at_kv.set(tcgen05.Field.ACCUMULATE, kk != 0)
                                            cute.gemm(
                                                at_kv,
                                                tdK,
                                                fA_Qm[None, None, k, TERMS[ti][1]],
                                                fB_PS[None, None, k, TERMS[ti][0]],
                                                tdK,
                                            )
                                    with cute.arch.elect_one():
                                        tcgen05.commit(s_mb.iterator + (3 if kh == 0 else 2))
                            else:
                                for ti in cutlass.range_constexpr(6):
                                    for k in cutlass.range_constexpr(BQ // 16):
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
                                    tcgen05.commit(s_mb.iterator + 5)
                    if n_nxt > 0:
                        gather_rows(mQ, qbase, s_ro, cbn * 3 * BQ, tidx, pfq)
                        split_rows(pfo, sO, tidx)
                    if first_chunk != 0:
                        store_first(ldKV, stKV, tLV, tSMV, cKV)
                    else:
                        promote_one(ldKV, stKV, tLV, tLMV, tSMV, cKV)
                    n_nn = Int32(0)
                    nown = Int32(1)
                    if wi >= SCAN_W0:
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
                            s_kb,
                            s_kp,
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
                            m2,
                            tidx,
                            lane,
                            wi,
                            s_tm,
                            mMask,
                            s_cum,
                            mslot,
                            rts,
                            HL,
                            USE_INV,
                            s_ro,
                            sq_n,
                            sgo_n,
                            sdq_n,
                            PERIODIC,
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
                                    s_kb,
                                    s_kp,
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
                                    m2,
                                    tidx,
                                    lane,
                                    wi,
                                    s_tm,
                                    mMask,
                                    s_cum,
                                    mslot,
                                    rts,
                                    HL,
                                    USE_INV,
                                    s_ro,
                                    sq_n,
                                    sgo_n,
                                    sdq_n,
                                    PERIODIC,
                                )
                                nown = Int32(0) if cnt % NSPLIT == sp else Int32(1)
                                cnt = cnt + 1
                    if n_nxt > 0:
                        cute.arch.mbarrier_wait(s_mb.iterator + 3, ph3)
                        split_rows_half(pfq, sQ, tidx, 0)
                    else:
                        cute.arch.mbarrier_wait(s_mb.iterator + 3, ph3)
                    cute.arch.mbarrier_wait(s_mb.iterator + 2, ph3)
                    ph3 = ph3 ^ 1
                    cute.arch.mbarrier_wait(s_mb.iterator + 5, ph5)
                    ph5 = ph5 ^ 1
                    if cutlass.const_expr(WANT_GEOM):
                        sPf = cute.make_tensor(
                            cute.recast_ptr(sPS.iterator, dtype=Float32), cute.make_layout(BK * BQ)
                        )
                        for e in cutlass.range_constexpr(NE):
                            kr = Int32(cS[e][0])
                            qr = Int32(cS[e][1])
                            sPf[kr * BQ + (qr ^ kr % 8 * 8)] = cf[e]
                    if n_nxt > 0:
                        split_rows_half(pfq, sQ, tidx, 1)
                        cute.arch.fence_view_async_shared()
                    cute.arch.barrier()
                    if n_nxt > 0:
                        for wsel in cutlass.range_constexpr(2):
                            if wi == S_WARPS[wsel]:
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
                    vQ = cute.make_rmem_tensor(cQ.shape, Float32)
                    cute.copy(ldQ, tLQ, vQ)
                    cute.arch.fence_view_async_tmem_load()
                    pqp = mDq.iterator + (dqbase + Int64(Int32(cQ[0][0])))
                    ro2 = (cbf * 3 + 2) * BQ
                    for e in cutlass.range_constexpr(cute.size(cQ)):
                        cute.arch.atomic_add(pqp + s_ro[ro2 + Int32(cQ[e][1])], vQ[e])
                    if first_chunk != 0:
                        store_first(ldKV, stKV, tLK, tSMK, cKV)
                        first_chunk = Int32(0)
                    else:
                        promote_one(ldKV, stKV, tLK, tLMK, tSMK, cKV)
                    if cutlass.const_expr(WANT_GEOM):
                        rowdpos_tail(sPS, s_mp, s_ids, s_kp, mDpos, cbf, p64, N64, row0, tidx)
                    else:
                        cute.arch.barrier()
                    if n_nxt > 0:
                        for wsel in cutlass.range_constexpr(2, 4):
                            if wi == wsel:
                                for tj in cutlass.range_constexpr(3):
                                    ti = wsel % 2 * 3 + tj
                                    for k in cutlass.range_constexpr(DH_ // 16):
                                        if cutlass.const_expr(tj == 0 and k <= 1):
                                            at_ts.set(tcgen05.Field.ACCUMULATE, k != 0)
                                        if cutlass.const_expr(wsel == 2):
                                            cute.gemm(
                                                at_ts,
                                                tdP,
                                                tVt[None, None, k, TERMS[ti][0]],
                                                fB_dO[None, None, k, TERMS[ti][1]],
                                                tdP,
                                            )
                                        else:
                                            cute.gemm(
                                                at_ts,
                                                tdPb,
                                                tVt[None, None, k, TERMS[ti][0]],
                                                fB_dO[None, None, k, TERMS[ti][1]],
                                                tdPb,
                                            )
                                with cute.arch.elect_one():
                                    tcgen05.commit(s_mb.iterator + 4)
                    n_nn = s_tm[4 + cbnn]
                    cbf = cbn
                    n_cur = n_nxt
                    n_nxt = n_nn
                mainV = cute.make_rmem_tensor(cKV.shape, Float32)
                mainK = cute.make_rmem_tensor(cKV.shape, Float32)
                if first_chunk == 0:
                    cute.copy(ldKV, tLMV, mainV)
                    cute.copy(ldKV, tLMK, mainK)
                    cute.arch.fence_view_async_tmem_load()
                else:
                    mainV.fill(0.0)
                    mainK.fill(0.0)
                dmk = Int32(cKV[0][0])
                kfull = c0 + BK <= N
                for mat in cutlass.range_constexpr(2):
                    gb = dvbase if cutlass.const_expr(mat == 0) else dkbase
                    gs64 = Int64(sdv_n if cutlass.const_expr(mat == 0) else sdk_n)
                    mT = mDv if cutlass.const_expr(mat == 0) else mDk
                    pkv = mT.iterator + (gb + Int64(c0) * gs64 + Int64(dmk))
                    if kfull:
                        for e in cutlass.range_constexpr(NKV):
                            km = Int32(cKV[e][1])
                            val = mainV[e] if cutlass.const_expr(mat == 0) else mainK[e]
                            if cutlass.const_expr(SPLIT):
                                cute.arch.atomic_add(pkv + Int64(km) * gs64, val)
                            else:
                                (pkv + Int64(km) * gs64).store(val)
                    else:
                        for e in cutlass.range_constexpr(NKV):
                            km = Int32(cKV[e][1])
                            if c0 + km < N:
                                val = mainV[e] if cutlass.const_expr(mat == 0) else mainK[e]
                                if cutlass.const_expr(SPLIT):
                                    cute.arch.atomic_add(pkv + Int64(km) * gs64, val)
                                else:
                                    (pkv + Int64(km) * gs64).store(val)
                if hi + 1 < HPC:
                    cute.arch.barrier()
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
                                mDpos.iterator
                                + (p64 * N64 + Int64(c0 + km0)) * Int64(3)
                                + Int64(c),
                                kdp[c],
                            )
                    if c0 + km1 < N and ks1 >= 0:
                        for c in cutlass.range_constexpr(3):
                            cute.arch.atomic_add(
                                mDpos.iterator
                                + (p64 * N64 + Int64(c0 + km1)) * Int64(3)
                                + Int64(c),
                                kdp[3 + c],
                            )
            if cutlass.const_expr(WANT_PARAMS):
                dpa = s_pacc[tidx * 3]
                dpb = s_pacc[tidx * 3 + 1]
                dpc = s_pacc[tidx * 3 + 2]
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
    mInv: cute.Tensor,
    mBase: cute.Tensor,
    mMask: cute.Tensor,
    mAny: cute.Tensor,
    mInv2: cute.Tensor,
    mFlg: cute.Tensor,
    mHmF: cute.Tensor,
    mPdLb: cute.Tensor,
    mPdBand: cute.Tensor,
    mPdCount: cute.Tensor,
    mDLb: cute.Tensor,
    mDBand: cute.Tensor,
    P: Int32,
    N: Int32,
    NR: Int32,
    row0: Int32,
    TR: Int32,
    W: Int32,
    NCP: Int32,
    scale: Float32,
    NSPLIT: Int32,
    MK_CHY: Int32,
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
    USE_INV: cutlass.Constexpr[bool],
    HPC: cutlass.Constexpr[int] = 1,
    FLAGS: cutlass.Constexpr[bool] = False,
    PREZ: cutlass.Constexpr[bool] = False,
    SKIP_DZ: cutlass.Constexpr[bool] = False,
    PDLW: cutlass.Constexpr[bool] = False,
    PART: cutlass.Constexpr[int] = 0,
    ZPRE: cutlass.Constexpr[bool] = False,
    DFLG_RELEASE: cutlass.Constexpr[bool] = False,
    PREW: cutlass.Constexpr[bool] = False,
    PERIODIC: cutlass.Constexpr[bool] = False,
):
    if cutlass.const_expr(FLAGS and PART != 2):
        k_dflg_exact(
            mHmF, mAmask, mSid, mFlg, N, NR, row0, TR, HL, True, True, DFLG_RELEASE
        ).launch(
            grid=(cute.ceil_div(N, BK), P, 1),
            block=(32 * DFLG_NW_EXACT, 1, 1),
            stream=stream,
            use_pdl=True,
        )
    if cutlass.const_expr(USE_INV and PART != 2):
        nkt = cute.ceil_div(N, CSR_TILE)
        k_inv_csr(mRowptr, mCols, mInv, N, TR, W).launch(
            grid=((TR + 31) // 32, (nkt + INV_CH - 1) // INV_CH, P), block=(NT, 1, 1), stream=stream
        )
        k_base(mInv, mBase, mAny, N, TR).launch(
            grid=(1, 1, P), block=(NT, 1, 1), stream=stream, use_pdl=True
        )
        k_masks(
            mRowptr, mCols, mInv, mBase, mAmask, mSid, mPos, mPar, mMask, mAny, N, NR, row0, TR, W
        ).launch(grid=(TR, MK_CHY, P), block=(MK_T, 1, 1), stream=stream, use_pdl=True)
        k_refine(mInv, mBase, mMask, mInv2, N, TR, W).launch(
            grid=(cute.ceil_div(2 * nkt, RF_T // 32), 1, P),
            block=(RF_T, 1, 1),
            stream=stream,
            use_pdl=True,
        )
    if cutlass.const_expr(SPLIT and not SKIP_DZ and PART != 2):
        k_dzkv(mDk, mDv, N, sdk_p, sdk_h, sdk_n, sdv_p, sdv_h, sdv_n, HL).launch(
            grid=(cute.ceil_div(N * (DH_ // 4), NT), HL, P), block=(NT, 1, 1), stream=stream
        )
    if cutlass.const_expr(PART != 1):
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
        mma_ts = sm100_utils.make_trivial_tiled_mma(
            BFloat16,
            BFloat16,
            OperandMajorMode.K,
            OperandMajorMode.K,
            Float32,
            tcgen05.CtaGroup.ONE,
            (BK, BQ),
            tcgen05.OperandSource.TMEM,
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
            mInv,
            mBase,
            mMask,
            mAny,
            mInv2,
            mFlg,
            mDq,
            mDk,
            mDv,
            mDpar,
            mDpos,
            mPdLb,
            mPdBand,
            mPdCount,
            mDLb,
            mDBand,
            N,
            NR,
            row0,
            TR,
            W,
            NCP,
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
            mma_ts,
            HL,
            WANT_GEOM,
            WANT_PARAMS,
            SPLIT,
            USE_INV,
            HPC,
            FLAGS,
            PREZ,
            PDLW,
            ZPRE,
            PREW,
            PERIODIC,
        ).launch(
            grid=(
                (W * (CSR_TILE // BK) if cutlass.const_expr(PREZ) else cute.ceil_div(N, BK))
                * NSPLIT
                + (1 if cutlass.const_expr(PDLW) else 0),
                HL // HPC,
                P,
            ),
            block=(NT, 1, 1),
            stream=stream,
            use_pdl=PDLW,
        )


_COMPILED = {}
_MAX_FLAT_EXTENT = (1 << 31) - 1
_I32_MAX = (1 << 31) - 1
_TARGS = (
    [(Float32, 16)] * 6
    + [(Int32, 4), (Int32, 4), (Int32, 4), (Float32, 4), (Float32, 4), (Int32, 4), (Int32, 4)]
    + [(Float32, 16)] * 3
    + [
        (Float32, 4),
        (Float32, 4),
        (Float32, 4),
        (Int32, 4),
        (Int32, 4),
        (Int32, 4),
        (Int32, 4),
        (Int32, 4),
    ]
)
_TARGS[16] = (Float32, 8)
_TARGS += [(Int32, 4), (Float32, 4)]
_TARGS += [(Float32, 4), (Float32, 4), (Int32, 4), (Float32, 4), (Float32, 4)]
_NSTRIDES = 21
_FFI = "--enable-tvm-ffi"
_DEBUG_PRINT = False


def _fake(dtype, align):
    from cutlass.cute.runtime import make_fake_compact_tensor

    return make_fake_compact_tensor(dtype, (cute.sym_int(),), assumed_align=align)


def _get_compiled(
    HL,
    want_geom,
    want_params,
    split,
    use_inv,
    hpc=1,
    flags=False,
    prez=False,
    skip_dz=False,
    pdlw=False,
    part=0,
    zpre=False,
    dflg_release=False,
    prew=False,
    periodic=False,
):
    key = (
        int(HL),
        bool(want_geom),
        bool(want_params),
        bool(split),
        bool(use_inv),
        int(hpc),
        bool(flags),
        bool(prez),
        bool(skip_dz),
        bool(pdlw),
        int(part),
        bool(zpre),
        bool(dflg_release),
        bool(prew),
        bool(periodic),
    )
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
            Int32(4),
            Float32(1.0),
            Int32(1),
            Int32(MK_CH),
            *[Int32(8)] * _NSTRIDES,
            make_fake_stream(),
            int(HL),
            bool(want_geom),
            bool(want_params),
            bool(split),
            bool(use_inv),
            int(hpc),
            bool(flags),
            bool(prez),
            bool(skip_dz),
            bool(pdlw),
            int(part),
            bool(zpre),
            bool(dflg_release),
            bool(prew),
            bool(periodic),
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


SPLIT_SETUP = 6
DP_EARLY = True


def _pick_split(base, TR, W, dev, periodic=False):
    setup = 1 if periodic else SPLIT_SETUP
    nsm = _num_sms(dev)
    if not periodic and TR > 1 and W <= 4 and not (TR == 2 and base <= nsm):
        return 1
    if TR == 1 and 72 <= base <= nsm:
        return 1
    if base > 2 * nsm:
        return 1
    best, best_cost = (1, None)
    for s in range(1, min(2 * TR, 16) + 1):
        cost = (base * s + nsm - 1) // nsm * (setup + (2 * TR + s - 1) // s)
        if best_cost is None or cost < best_cost:
            best, best_cost = (s, cost)
    cost1 = (base + nsm - 1) // nsm * (setup + 2 * TR)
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
    rowbits=None,
    row0=0,
    prez=False,
    skip_dzkv=False,
    pdlw=False,
    part=0,
    dws=None,
    views=None,
    zpre=False,
    max_split=0,
    dflg_release=False,
    prew=False,
    pd_lb=None,
    pd_band=None,
    pd_maxcount=None,
    d_lb=None,
    d_band=None,
    pd_mode=0,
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
    periodic = bool(int(pd_mode))
    use_inv = W >= 128 and not periodic
    if periodic:
        want_geom, want_params = 0, 0
        prez, zpre = False, False
        if any(t is None for t in (pd_lb, pd_band, pd_maxcount, d_lb, d_band)):
            raise ValueError("dense periodic mode requires tables and cotangent outputs")
    ncp = int(pd_lb.shape[2]) if periodic else 4
    if dws is None:
        dws = {
            "inv": torch.empty(
                P * ((N + CSR_TILE - 1) // CSR_TILE) * ((TR + 31) // 32) if use_inv else 1,
                dtype=torch.int32,
                device=q.device,
            ),
            "mbase": torch.empty(
                P * ((N + CSR_TILE - 1) // CSR_TILE + 1) if use_inv else 1,
                dtype=torch.int32,
                device=q.device,
            ),
            "mmask": torch.empty(
                P * 2 * W * 4 if use_inv else 1, dtype=torch.int32, device=q.device
            ),
            "many": torch.empty(
                P * 2 * ((N + CSR_TILE - 1) // CSR_TILE) if use_inv else 1,
                dtype=torch.int32,
                device=q.device,
            ),
            "inv2": torch.empty(
                P * 2 * ((N + CSR_TILE - 1) // CSR_TILE) * ((TR + 31) // 32) if use_inv else 1,
                dtype=torch.int32,
                device=q.device,
            ),
            "flg": None,
        }
    inv, mbase, mmask, many, inv2 = dws["inv"], dws["mbase"], dws["mmask"], dws["many"], dws["inv2"]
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
    if (
        rowbits is None
        or rowbits.dtype != torch.int32
        or (not rowbits.is_contiguous())
        or (rowbits.numel() < P * NR)
    ):
        raise ValueError(
            "dense: expected the full (P,NR) head-liveness bits from the list pre-pass"
        )
    nsplit = _pick_split(P * HL * ((N + BK - 1) // BK), TR, W, q.device, periodic=periodic)
    if max_split:
        nsplit = min(nsplit, int(max_split))
    flags = P > 1 and not use_inv and not periodic
    if dws["flg"] is None:
        dws["flg"] = torch.empty(
            P * HL * ((N + BK - 1) // BK) if flags else 1, dtype=torch.int32, device=q.device
        )
    flg = dws["flg"]
    mask_ch = max(MK_CH, min(128, (W + TR - 1) // TR, (MK_CTAS + TR - 1) // TR))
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
        _flat_view(rowbits),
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
        _flat_view(inv),
        _flat_view(mbase),
        _flat_view(mmask),
        _flat_view(many),
        _flat_view(inv2),
        _flat_view(flg),
        _cv(views, "head_mask", head_mask),
        c("pd_lb", pd_lb) if periodic else c("params", params),
        c("pd_band", pd_band) if periodic else c("params", params),
        c("pd_maxcount", pd_maxcount) if periodic else c("tile_cols", tile_cols),
        c("d_lb", d_lb) if periodic else c("dparams", dparams),
        c("d_band", d_band) if periodic else c("dparams", dparams),
        P,
        N,
        NR,
        int(row0),
        TR,
        W,
        ncp,
        float(scale),
        nsplit,
        mask_ch,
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
    hpc_limit = 16 if HL == 16 else HPC_MULTI
    if zpre and TR >= ZPRE_ALLH_TR:
        hpc_limit = HL
    nkb_all = P * ((N + BK - 1) // BK)
    nsm_d = _num_sms(q.device)
    hpc_div = [d for d in range(1, hpc_limit + 1) if HL % d == 0]
    hpc = max(hpc_div) if (P > 1 or zpre) and nsplit == 1 and not use_inv else 1
    if use_inv and P == 1 and nsplit == 1 and NR != N:
        hpc = max(d for d in hpc_div if d <= INV_HPC)
    elif hpc > 1 and nkb_all * (HL // hpc) < 2 * nsm_d and not (zpre and TR >= ZPRE_ALLH_TR):
        hpc = min(
            hpc_div, key=lambda d: (-(-(nkb_all * (HL // d)) // nsm_d) * d, -d if TR == 1 else d)
        )
    if zpre and not zpre_ok(q, k, tile_rowptr, tile_cols):
        raise ValueError(
            "dense: zpre (gate pre-zeroed dense dq / dk / dv) is only valid on single-pack, non-split, non-inverse square calls"
        )
    _get_compiled(
        HL,
        int(want_geom) != 0,
        int(want_params) != 0,
        nsplit > 1,
        use_inv,
        hpc,
        flags,
        bool(prez),
        bool(skip_dzkv),
        bool(pdlw),
        int(part),
        bool(zpre),
        bool(dflg_release),
        bool(prew) and bool(pdlw),
        periodic,
    )(*args)
    return dws


def zpre_ok(q, k, tile_rowptr, tile_cols):
    P, H, NR, Dh = (int(s) for s in q.shape)
    N = int(k.shape[2])
    HL = H // 2
    TR = int(tile_rowptr.shape[1]) - 1
    W = int(tile_cols.shape[-1])
    if P != 1 or N == 0 or NR != N or W >= 128:
        return False
    return _pick_split(P * HL * ((N + BK - 1) // BK), TR, W, q.device) == 1


def needs_dzkv(q, k, tile_rowptr, tile_cols, prez=False):
    P, H, NR, Dh = (int(s) for s in q.shape)
    N = int(k.shape[2])
    HL = H // 2
    TR = int(tile_rowptr.shape[1]) - 1
    W = int(tile_cols.shape[-1])
    if P == 0 or N == 0 or NR == 0:
        return False
    return _pick_split(P * HL * ((N + BK - 1) // BK), TR, W, q.device) > 1 and not prez


def needs_prep(q, k, tile_rowptr, tile_cols, skip_dzkv=False):
    P, H, NR, Dh = (int(s) for s in q.shape)
    N = int(k.shape[2])
    HL = H // 2
    TR = int(tile_rowptr.shape[1]) - 1
    W = int(tile_cols.shape[-1])
    if P == 0 or N == 0 or NR == 0:
        return False
    use_inv = W >= 128
    split = _pick_split(P * HL * ((N + BK - 1) // BK), TR, W, q.device) > 1
    return use_inv or (P > 1 and not use_inv) or (split and not skip_dzkv)


def dense_ctas(q, k, tile_rowptr, tile_cols):
    P, H, NR, Dh = (int(s) for s in q.shape)
    N = int(k.shape[2])
    HL = H // 2
    TR = int(tile_rowptr.shape[1]) - 1
    W = int(tile_cols.shape[-1])
    use_inv = W >= 128
    nsplit = _pick_split(P * HL * ((N + BK - 1) // BK), TR, W, q.device)
    hpc_limit = 16 if HL == 16 else HPC_MULTI
    nkb_all = P * ((N + BK - 1) // BK)
    nsm_d = _num_sms(q.device)
    hpc_div = [d for d in range(1, hpc_limit + 1) if HL % d == 0]
    hpc = max(hpc_div) if P > 1 and nsplit == 1 and not use_inv else 1
    if hpc > 1 and nkb_all * (HL // hpc) < 2 * nsm_d:
        hpc = min(
            hpc_div, key=lambda d: (-(-(nkb_all * (HL // d)) // nsm_d) * d, -d if TR == 1 else d)
        )
    return nkb_all * nsplit * (HL // hpc)
