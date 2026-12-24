# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import threading

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils.blackwell_helpers as sm100_utils
import torch
from cutlass.cute.nvgpu import OperandMajorMode, cpasync, tcgen05
from cutlass.cute.runtime import make_fake_stream, make_fake_tensor

F32 = cutlass.Float32
BF16 = cutlass.BFloat16
I32 = cutlass.Int32
I64 = cutlass.Int64
U32 = cutlass.Uint32

BM = 128
BKL = 32
NCW = 8
TMA_WARP = 8
MMA_WARP = 9
B_WARP = NCW + 2
NSW = 4
SPLIT_W0 = NCW + 4
NSPT = 32 * NSW
NTHR = 32 * (NCW + 4 + NSW)
SK_REG_HI = 176
SK_REG_LO = 80
QA = 3
QB = 3
A_FULL = 0
A_EMPTY = QA
B_FULL = 2 * QA
B_EMPTY = 2 * QA + QB
Q_S16 = 3


_DUMMY: dict = {}
_SMS: dict = {}
_OPTS = "--enable-tvm-ffi"


def _f32_layout(rows: int, nst: int = 0):
    """fp32 TMA stage(s) (rows, BKL[, nst]) of the K-major activation: 128-byte swizzled rows."""
    atom = cute.make_composed_layout(
        cute.make_swizzle(3, 4, 3), 0, cute.make_layout((8, 32), stride=(32, 1))
    )
    if nst:
        return cute.tile_to_shape(atom, (rows, BKL, nst), (0, 1, 2))
    return cute.tile_to_shape(atom, (rows, BKL), (0, 1))


@cute.jit
def _gptr(t: cute.Tensor, off: I64, n: cutlass.Constexpr):
    """``n`` consecutive fp32 at element offset ``off`` of ``t`` (16-byte aligned)."""
    return cute.make_tensor(
        cute.make_ptr(t.element_type, t.iterator.toint() + off * 4, t.memspace, assumed_align=16),
        cute.make_layout(n),
    )


def _sms(dev):
    idx = dev.index if dev.index is not None else torch.cuda.current_device()
    n = _SMS.get(idx)
    if n is None:
        n = torch.cuda.get_device_properties(idx).multi_processor_count
        _SMS[idx] = n
    return n


def _f2(dtype, div_last=4):
    return make_fake_tensor(
        dtype,
        (cute.sym_int64(), cute.sym_int64()),
        stride=(cute.sym_int64(divisibility=div_last), 1),
        assumed_align=16,
    )


def _dummy(dev, dtype, nd):
    key = (dev, dtype, nd)
    t = _DUMMY.get(key)
    if t is None:
        box = []

        def _mk():
            with torch.cuda.device(dev):
                box.append(torch.empty((16,) * nd if nd == 1 else (1, 16), dtype=dtype, device=dev))

        th = threading.Thread(target=_mk)
        th.start()
        th.join()
        t = _DUMMY[key] = box[0]
    return t


def _workspace(dev, rows, cols):
    return torch.empty((rows, cols), dtype=torch.float32, device=dev)


if not (Q_S16 == QB):
    raise AssertionError("assertion failed: Q_S16 == QB")
B16_FULL = 2 * QA + 2 * QB
B16_EMPTY = B16_FULL + Q_S16
ACC_FULL = B16_FULL + 2 * Q_S16
ACC_EMPTY = ACC_FULL + 2
NBAR = ACC_EMPTY + 2
RG = 16
RG_BYTES = 64 << 20


def raster_group(kk):
    """Pair-rows (256 activation rows) per raster group: the group's fp32 activation band stays ~RG_BYTES."""
    return max(2, min(RG, RG_BYTES // (256 * 4 * max(kk, 1))))


def _fA_layout(a_mn: bool, nst: int = 0):
    """fp32 activation TMA stage(s) over (m, k): K-major 128-byte swizzled rows, or MN-major plain columns."""
    if a_mn:
        sw = cute.make_swizzle(0, 4, 3)
        if nst:
            return cute.make_composed_layout(
                sw, 0, cute.make_layout((BM, BKL, nst), stride=(1, BM, BM * BKL))
            )
        return cute.make_composed_layout(sw, 0, cute.make_layout((BM, BKL), stride=(1, BM)))
    return _f32_layout(BM, nst)


def _v8m(dtype):
    """NSPT-thread tiler of a (BM, BKL) block in 8-element m vectors (MN-major activation)."""
    atom = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), dtype, num_bits_per_copy=128)
    return cute.make_tiled_copy_tv(
        atom,
        cute.make_layout((BM // 8, NSPT // (BM // 8)), stride=(1, BM // 8)),
        cute.make_layout((8, 1)),
    )


def _v8k(dtype):
    """NSPT-thread tiler of a (BM, BKL) block in 8-element k vectors (K-major activation); threads run down the rows."""
    atom = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), dtype, num_bits_per_copy=128)
    tr = min(BM, NSPT)
    tk = min(NSPT // tr, BKL // 8)
    return cute.make_tiled_copy_tv(
        atom, cute.make_layout((tr, tk), stride=(1, tr)), cute.make_layout((1, 8))
    )


@cute.jit
def _tile(t, mtp, ntn, rg, RASTER: cutlass.Constexpr):
    """(pm, bn) of tile t: M-band fastest, or (RASTER) groups of RG pair-rows across all N tiles before the next M band group, so the concurrently running pairs share their activation bands and weight tiles in L2."""
    pm = t % mtp
    bn = t // mtp
    if cutlass.const_expr(RASTER):
        g = t // (rg * ntn)
        gm = mtp - g * rg
        if gm > rg:
            gm = rg
        idx = t - g * rg * ntn
        pm = g * rg + idx % gm
        bn = idx // gm
    return pm, bn


@cute.jit
def _seg(sg: cute.Tensor, i, p, R, P, Ur, nk, mtp, ntn, rg, RASTER: cutlass.Constexpr):
    """sg <- (pm, bn, klo, khi, first-stream-K flag) of segment i of pair p."""
    t = i * P + p
    klo = I32(0)
    khi = nk
    sg[4] = I32(0)
    if i >= R:
        u0 = (p * Ur) // P
        u1 = ((p + 1) * Ur) // P
        if i == R:
            sg[4] = I32(1)
        tr = u0 // nk + (i - R)
        lo = tr * nk
        if u0 > lo:
            lo = u0
        hi = (tr + 1) * nk
        if u1 < hi:
            hi = u1
        t = R * P + tr
        klo = lo - tr * nk
        khi = hi - tr * nk
    pm, bn = _tile(t, mtp, ntn, rg, RASTER)
    sg[0] = pm
    sg[1] = bn
    sg[2] = klo
    sg[3] = khi


@cute.jit
def _seglen(i, R, nk, u0, u1, tr0):
    """k blocks of segment i of the pair whose stream-K units are [u0, u1) (tr0 = u0 // nk): the MMA and split warps need only this, so their segment switch carries no runtime division (raster mapping, stream-K bounds)."""
    n = nk
    if i >= R:
        tr = tr0 + (i - R)
        lo = tr * nk
        if u0 > lo:
            lo = u0
        hi = (tr + 1) * nk
        if u1 < hi:
            hi = u1
        n = hi - lo
    return n


@cute.jit
def _split_int(
    src: cute.Tensor, dh: cute.Tensor, dm: cute.Tensor, dl: cute.Tensor, xr: cute.Tensor
):
    """Pieces of the thread's (already loaded) fp32 vectors xr -> hi / mid / lo bf16 smem."""
    i8h = cute.make_rmem_tensor(cute.make_layout(8), I32)
    i8m = cute.make_rmem_tensor(cute.make_layout(8), I32)
    i8l = cute.make_rmem_tensor(cute.make_layout(8), I32)
    p4h = cute.make_rmem_tensor(cute.make_layout(4), U32)
    p4m = cute.make_rmem_tensor(cute.make_layout(4), U32)
    p4l = cute.make_rmem_tensor(cute.make_layout(4), U32)
    NKK = cute.size(src.shape[2])
    for m in cutlass.range_constexpr(cute.size(src.shape[1])):
        for k in cutlass.range_constexpr(NKK):
            x = xr[None, m * NKK + k].load()
            hi = (x.bitcast(I32) + I32(0x8000)) & I32(-65536)
            r = x - hi.bitcast(F32)
            md = (r.bitcast(I32) + I32(0x8000)) & I32(-65536)
            lo = (r - md.bitcast(F32)).bitcast(I32)
            i8h.store(hi)
            i8m.store(md)
            i8l.store(lo)
            for q in cutlass.range_constexpr(4):
                p4h[q] = (U32(i8h[2 * q]) >> U32(16)) | (U32(i8h[2 * q + 1]) & U32(0xFFFF0000))
                p4m[q] = (U32(i8m[2 * q]) >> U32(16)) | (U32(i8m[2 * q + 1]) & U32(0xFFFF0000))
                p4l[q] = (U32(i8l[2 * q]) >> U32(16)) | (U32(i8l[2 * q + 1]) & U32(0xFFFF0000))
            cute.autovec_copy(cute.recast_tensor(p4h, BF16), dh[None, m, k])
            cute.autovec_copy(cute.recast_tensor(p4m, BF16), dm[None, m, k])
            cute.autovec_copy(cute.recast_tensor(p4l, BF16), dl[None, m, k])


@cute.jit
def _split_step(
    jg,
    xa,
    fA: cute.Tensor,
    tAsh: cute.Tensor,
    tAsm: cute.Tensor,
    tAsl: cute.Tensor,
    xr: cute.Tensor,
    mb,
    lane,
):
    """Split k block jg (global count) of this CTA's 128 activation rows into the bf16 stage jg % Q_S16 (every fp32 vector is loaded before any piece is computed: independent chains)."""
    sa = jg % QA
    s16 = jg % Q_S16
    cute.arch.mbarrier_wait(mb + A_FULL + sa, (jg // QA) % 2)
    srcA = xa.partition_S(fA[None, None, sa])
    NKK = cute.size(srcA.shape[2])
    for m in cutlass.range_constexpr(cute.size(srcA.shape[1])):
        for k in cutlass.range_constexpr(NKK):
            cute.autovec_copy(srcA[None, m, k], xr[None, m * NKK + k])
    if jg >= Q_S16:
        cute.arch.mbarrier_wait(mb + B_EMPTY + s16, ((jg // Q_S16) - 1) % 2)
    _split_int(
        srcA,
        tAsh[None, None, None, s16],
        tAsm[None, None, None, s16],
        tAsl[None, None, None, s16],
        xr,
    )
    cute.arch.fence_view_async_shared()
    cute.arch.sync_warp()
    if lane == 0:
        cute.arch.mbarrier_arrive(mb + A_EMPTY + sa)
        cute.arch.mbarrier_arrive(mb + B16_FULL + s16, 0)


@cute.jit
def _promote_groups(
    tld: cute.TiledCopy,
    tLd_s0: cute.Tensor,
    tLd_s1: cute.Tensor,
    half,
    vt: cute.Tensor,
    racc: cute.Tensor,
    mbar,
    lane,
    g_lo,
    g_hi,
    NCH: cutlass.Constexpr,
):
    """racc += the TMEM partials of global groups g_lo .. g_hi - 1 (in order, RN FADD); release their slots."""
    for gg in cutlass.range(g_lo, g_hi):
        cute.arch.mbarrier_wait(mbar + ACC_FULL + (gg % 2), (gg // 2) % 2)
        if (gg % 2) == 0:
            _promote(tld, tLd_s0, half, vt, racc, NCH)
        else:
            _promote(tld, tLd_s1, half, vt, racc, NCH)
        cute.arch.fence_view_async_tmem_load()
        cute.arch.sync_warp()
        if lane == 0:
            cute.arch.mbarrier_arrive(mbar + ACC_EMPTY + (gg % 2), 0)


@cute.jit
def _promote(
    tld: cute.TiledCopy,
    src: cute.Tensor,
    half,
    vt: cute.Tensor,
    racc: cute.Tensor,
    nch: cutlass.Constexpr,
):
    """racc += TMEM partial: this warpgroup's 16-column chunks 8 half .. 8 half + 7 (128 contiguous columns)."""
    for j in cutlass.range_constexpr(nch):
        cute.copy(tld, src[None, None, 8 * half + j], vt)
        for e in cutlass.range_constexpr(cute.size(vt)):
            racc[e, j] = racc[e, j] + vt[e]


@cute.jit
def _gptr8(t: cute.Tensor, off: I64):
    """8 consecutive fp32 at element offset ``off`` of ``t`` (32-byte aligned: one 256-bit store)."""
    return cute.make_tensor(
        cute.make_ptr(t.element_type, t.iterator.toint() + off * 4, t.memspace, assumed_align=32),
        cute.make_layout(8),
    )


@cute.jit
def _row8(racc: cute.Tensor, ja: cutlass.Constexpr, g: cutlass.Constexpr, q, w: cute.Tensor):
    """Row group g of the chunk pair (ja, ja + 1) (16x256b layout: lane q = lane % 4 holds the column pairs 8 s + 2q, 8 s + 2q + 1, s = 0 .. 3, of one row) -> w = the 8 consecutive columns 8q .. 8q + 7 of that row: a 4 x 4 transpose of column pairs across the row's 4 lanes in two butterfly shuffle steps."""
    e0 = 2 * (g % 2) + 8 * (g // 2)
    for t in cutlass.range_constexpr(2):
        w[2 * t] = racc[e0 + 4 * t, ja]
        w[2 * t + 1] = racc[e0 + 4 * t + 1, ja]
        w[4 + 2 * t] = racc[e0 + 4 * t, ja + 1]
        w[4 + 2 * t + 1] = racc[e0 + 4 * t + 1, ja + 1]
    for bit in cutlass.range_constexpr(1, 3):
        hi = (q & bit) != 0
        for k in cutlass.range_constexpr(4):
            if cutlass.const_expr((k & bit) == 0):
                sa = k
                sb = k | bit
                x0 = w[2 * sb]
                x1 = w[2 * sb + 1]
                if hi:
                    x0 = w[2 * sa]
                    x1 = w[2 * sa + 1]
                y0 = cute.arch.shuffle_sync_bfly(x0, offset=bit)
                y1 = cute.arch.shuffle_sync_bfly(x1, offset=bit)
                if hi:
                    w[2 * sa] = y0
                    w[2 * sa + 1] = y1
                else:
                    w[2 * sb] = y0
                    w[2 * sb + 1] = y1


@cute.jit
def _epi(
    racc: cute.Tensor,
    tLd_c: cute.Tensor,
    half,
    rank,
    sg: cute.Tensor,
    M: I32,
    N: I32,
    mY: cute.Tensor,
    mWS: cute.Tensor,
    wrow,
    nk,
    lane,
):
    """Epilogue of one segment straight from the accumulator registers (no shared-memory transpose): the 4 lanes of a row transpose their column pairs so each lane stores 8 consecutive columns with one 256-bit store and a warp store writes 8 full 128-byte row segments (the epilogue's L1 wavefronts compete with the MMA operand traffic)."""
    BN = 256
    EPI = 16
    NCH = BN // EPI // 2
    w = cute.make_rmem_tensor(cute.make_layout(8), F32)
    q = lane % 4
    if (sg[3] - sg[2]) == nk:
        r0 = (sg[0] * 2 + rank) * BM
        c0 = sg[1] * BN
        ldy = I64(mY.stride[0])
        for jp in cutlass.range_constexpr(NCH // 2):
            c = tLd_c[None, None, 8 * half + 2 * jp]
            for g in cutlass.range_constexpr(4):
                _row8(racc, 2 * jp, g, q, w)
                rc = c[2 * (g % 2) + 8 * (g // 2)]
                row = r0 + rc[0]
                col = c0 + rc[1] + 6 * q
                if row < M and col < N:
                    cute.autovec_copy(w, _gptr8(mY, I64(row) * ldy + I64(col)))
    else:
        wb = wrow + rank * BM
        wlim = wrow + M - sg[0] * 256
        ldw = I64(mWS.stride[0])
        for jp in cutlass.range_constexpr(NCH // 2):
            c = tLd_c[None, None, 8 * half + 2 * jp]
            for g in cutlass.range_constexpr(4):
                _row8(racc, 2 * jp, g, q, w)
                rc = c[2 * (g % 2) + 8 * (g // 2)]
                wr = wb + rc[0]
                if wr < wlim:
                    cute.autovec_copy(w, _gptr8(mWS, I64(wr) * ldw + I64(rc[1] + 6 * q)))


@cute.kernel
def plain_kernel(
    mY: cute.Tensor,
    mWS: cute.Tensor,
    tiled_mma: cute.TiledMma,
    tiled_mma1: cute.TiledMma,
    tma_a: cute.CopyAtom,
    mTA: cute.Tensor,
    tma_bh: cute.CopyAtom,
    mTBh: cute.Tensor,
    tma_bm: cute.CopyAtom,
    mTBm: cute.Tensor,
    tma_bl: cute.CopyAtom,
    mTBl: cute.Tensor,
    v8f_a: cute.TiledCopy,
    v8h_a: cute.TiledCopy,
    fA_layout: cute.ComposedLayout,
    sA_layout: cute.ComposedLayout,
    uA_layout: cute.ComposedLayout,
    uB_layout: cute.ComposedLayout,
    M: I32,
    N: I32,
    nk: I32,
    R: I32,
    Ur: I32,
    P: I32,
    mtp: I32,
    T: I32,
    rg: I32,
    A_MN: cutlass.Constexpr,
    SPLITANY: cutlass.Constexpr,
    PDL: cutlass.Constexpr,
    PR: cutlass.Constexpr,
    LAG: cutlass.Constexpr,
    RASTER: cutlass.Constexpr,
):
    BN = 256
    EPI = 16
    if cutlass.const_expr(PDL):
        cute.arch.griddepcontrol_wait()
    if cutlass.const_expr(SPLITANY):
        cute.arch.griddepcontrol_launch_dependents()
    tid, _, _ = cute.arch.thread_idx()
    wi = cute.arch.make_warp_uniform(cute.arch.warp_idx())
    lane = cute.arch.lane_idx()
    bx, _, _ = cute.arch.block_idx()
    rank = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
    p = bx // 2
    ntn = T // mtp
    u0 = (p * Ur) // P
    u1 = ((p + 1) * Ur) // P
    tr0 = u0 // nk
    nseg = R
    if Ur > 0:
        if u1 > u0:
            nseg = R + (u1 - 1) // nk - u0 // nk + 1
    else:
        nseg = (T - p + P - 1) // P
    if wi == TMA_WARP:
        cpasync.prefetch_descriptor(tma_a)
    if wi == B_WARP:
        cpasync.prefetch_descriptor(tma_bh)
        cpasync.prefetch_descriptor(tma_bm)
        cpasync.prefetch_descriptor(tma_bl)

    smem = cutlass.utils.SmemAllocator()
    fA = smem.allocate_tensor(F32, fA_layout.outer, byte_alignment=1024, swizzle=fA_layout.inner)
    sBh = smem.allocate_tensor(BF16, uB_layout.outer, byte_alignment=1024, swizzle=uB_layout.inner)
    sBm = smem.allocate_tensor(BF16, uB_layout.outer, byte_alignment=1024, swizzle=uB_layout.inner)
    sBl = smem.allocate_tensor(BF16, uB_layout.outer, byte_alignment=1024, swizzle=uB_layout.inner)
    rAh = smem.allocate_tensor(BF16, sA_layout.outer, byte_alignment=1024)
    rAm = smem.allocate_tensor(BF16, sA_layout.outer, byte_alignment=1024)
    rAl = smem.allocate_tensor(BF16, sA_layout.outer, byte_alignment=1024)
    s_mb = smem.allocate_tensor(I64, cute.make_layout(NBAR), byte_alignment=16)
    s_tm = smem.allocate_tensor(I32, cute.make_layout(4), byte_alignment=16)
    mb = s_mb.iterator

    def sview(t, lay):
        return cute.make_tensor(cute.recast_ptr(t.iterator, lay.inner, dtype=BF16), lay.outer)

    if tid == 0:
        for i in cutlass.range_constexpr(QA):
            cute.arch.mbarrier_init(mb + A_FULL + i, 1)
            cute.arch.mbarrier_init(mb + A_EMPTY + i, NSW)
        for i in cutlass.range_constexpr(QB):
            cute.arch.mbarrier_init(mb + B_FULL + i, 1)
            cute.arch.mbarrier_init(mb + B_EMPTY + i, 1)
        for i in cutlass.range_constexpr(Q_S16):
            cute.arch.mbarrier_init(mb + B16_FULL + i, 2 * NSW)
            cute.arch.mbarrier_init(mb + B16_EMPTY + i, 1)
        for i in cutlass.range_constexpr(2):
            cute.arch.mbarrier_init(mb + ACC_FULL + i, 1)
            cute.arch.mbarrier_init(mb + ACC_EMPTY + i, 2 * NCW)
    cute.arch.mbarrier_init_fence()
    cute.arch.cluster_arrive()
    cute.arch.cluster_wait()
    if wi == 0:
        cute.arch.alloc_tmem(2 * BN, s_tm.iterator, is_two_cta=True)
    if wi != TMA_WARP and wi != B_WARP and wi <= NCW + 2:
        cute.arch.barrier(barrier_id=1, number_of_threads=32 * (NCW + 1))
    if wi == 0:
        cute.arch.relinquish_tmem_alloc_permit(is_two_cta=True)

    sg = cute.make_rmem_tensor(cute.make_layout(5), I32)
    if wi == TMA_WARP:
        cute.arch.setmaxregister_decrease(SK_REG_LO)
        jg = I32(0)
        for i in cutlass.range(nseg):
            _seg(sg, i, p, R, P, Ur, nk, mtp, ntn, rg, RASTER)
            gA = cute.local_tile(mTA, (BM, BKL), (sg[0] * 2 + rank, None))
            for kb in cutlass.range(sg[2], sg[3]):
                s = jg % QA
                if jg >= QA:
                    cute.arch.mbarrier_wait(mb + A_EMPTY + s, ((jg // QA) - 1) % 2)
                tAs, tAg = cpasync.tma_partition(
                    tma_a,
                    0,
                    cute.make_layout(1),
                    cute.group_modes(fA[None, None, s], 0, 2),
                    cute.group_modes(gA[None, None, kb], 0, 2),
                )
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive_and_expect_tx(mb + A_FULL + s, BM * BKL * 4)
                cute.copy(tma_a, tAg, tAs, tma_bar_ptr=mb + A_FULL + s)
                jg = jg + 1
    elif wi == B_WARP:
        cute.arch.setmaxregister_decrease(SK_REG_LO)
        thr = tiled_mma.get_slice(rank)
        jg = I32(0)
        for i in cutlass.range(nseg):
            _seg(sg, i, p, R, P, Ur, nk, mtp, ntn, rg, RASTER)
            bn = sg[1]
            tBh_s, tBh_g = cpasync.tma_partition(
                tma_bh,
                0,
                cute.make_layout(1),
                cute.group_modes(sBh, 0, 3),
                cute.group_modes(
                    thr.partition_B(cute.local_tile(mTBh, (256, BKL), (bn, None))), 0, 3
                ),
            )
            tBm_s, tBm_g = cpasync.tma_partition(
                tma_bm,
                0,
                cute.make_layout(1),
                cute.group_modes(sBm, 0, 3),
                cute.group_modes(
                    thr.partition_B(cute.local_tile(mTBm, (256, BKL), (bn, None))), 0, 3
                ),
            )
            tBl_s, tBl_g = cpasync.tma_partition(
                tma_bl,
                0,
                cute.make_layout(1),
                cute.group_modes(sBl, 0, 3),
                cute.group_modes(
                    thr.partition_B(cute.local_tile(mTBl, (256, BKL), (bn, None))), 0, 3
                ),
            )
            for kb in cutlass.range(sg[2], sg[3]):
                s = jg % QB
                if jg >= QB:
                    cute.arch.mbarrier_wait(mb + B_EMPTY + s, ((jg // QB) - 1) % 2)
                if rank == 0:
                    with cute.arch.elect_one():
                        cute.arch.mbarrier_arrive_and_expect_tx(
                            mb + B_FULL + s, 2 * 3 * 128 * BKL * 2
                        )
                cute.copy(tma_bh, tBh_g[None, kb], tBh_s[None, s], tma_bar_ptr=mb + B_FULL + s)
                cute.copy(tma_bm, tBm_g[None, kb], tBm_s[None, s], tma_bar_ptr=mb + B_FULL + s)
                cute.copy(tma_bl, tBl_g[None, kb], tBl_s[None, s], tma_bar_ptr=mb + B_FULL + s)
                jg = jg + 1
    elif wi == MMA_WARP:
        cute.arch.setmaxregister_decrease(SK_REG_LO)
        if rank == 0:
            tmem_ptr = cute.arch.retrieve_tmem_ptr(F32, 16, s_tm.iterator)
            acc_fake = tiled_mma.make_fragment_C(tiled_mma.partition_shape_C((2 * BM, BN)))
            uA = (
                tiled_mma.make_fragment_A(sview(rAh, uA_layout)),
                tiled_mma.make_fragment_A(sview(rAm, uA_layout)),
                tiled_mma.make_fragment_A(sview(rAl, uA_layout)),
            )
            uB = (
                tiled_mma.make_fragment_B(sBh),
                tiled_mma.make_fragment_B(sBm),
                tiled_mma.make_fragment_B(sBl),
            )
            jg = I32(0)
            gb = I32(0)
            for i in cutlass.range(nseg):
                nj = _seglen(i, R, nk, u0, u1, tr0)
                for j in cutlass.range(nj):
                    s16 = jg % Q_S16
                    sb_ = jg % QB
                    g = gb + j // PR
                    slot = g % 2
                    if ((j % PR) == 0) and (g >= 2):
                        cute.arch.mbarrier_wait(mb + ACC_EMPTY + slot, ((g - 2) // 2) % 2)
                    cute.arch.mbarrier_wait(mb + B_FULL + sb_, (jg // QB) % 2)
                    cute.arch.mbarrier_wait(mb + B16_FULL + s16, (jg // Q_S16) % 2)
                    acc_flag = (j % PR) != 0
                    tAccS = cute.make_tensor(tmem_ptr + slot * BN, acc_fake.layout)
                    for pi in cutlass.range_constexpr(6):
                        ia = (2, 0, 1, 1, 0, 0)[pi]
                        ib = (0, 2, 1, 0, 1, 0)[pi]
                        for q in cutlass.range_constexpr(BKL // 16):
                            if cutlass.const_expr(pi == 0 and q == 0):
                                tiled_mma.set(tcgen05.Field.ACCUMULATE, acc_flag)
                            else:
                                tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                            cute.gemm(
                                tiled_mma,
                                tAccS,
                                uA[ia][None, None, q, s16],
                                uB[ib][None, None, q, sb_],
                                tAccS,
                            )
                    with cute.arch.elect_one():
                        tcgen05.commit(mb + B_EMPTY + sb_, 3, tcgen05.CtaGroup.TWO)
                    if ((j % PR) == PR - 1) or (j == nj - 1):
                        with cute.arch.elect_one():
                            tcgen05.commit(mb + ACC_FULL + slot, 3, tcgen05.CtaGroup.TWO)
                    jg = jg + 1
                gb = gb + (nj + PR - 1) // PR
    elif wi < NCW:
        cute.arch.setmaxregister_increase(SK_REG_HI)
        tmem_ptr = cute.arch.retrieve_tmem_ptr(F32, 16, s_tm.iterator)
        acc1 = tiled_mma1.make_fragment_C(tiled_mma1.partition_shape_C((BM, BN)))
        tAcc0 = cute.make_tensor(tmem_ptr, acc1.layout)
        tAcc1 = cute.make_tensor(tmem_ptr + BN, acc1.layout)
        ld_atom = cute.make_copy_atom(tcgen05.Ld16x256bOp(tcgen05.Repetition.x2), F32)
        epi_tiler = ((cute.size(tAcc0, mode=[0, 0]), EPI),)
        tld = tcgen05.make_tmem_copy(ld_atom, cute.zipped_divide(tAcc0, epi_tiler)[None, 0])
        thr_ld = tld.get_slice(tid % 128)
        cC_epi = cute.zipped_divide(
            tiled_mma1.get_slice(0).partition_C(cute.make_identity_tensor((BM, BN))), epi_tiler
        )
        tLd_c = thr_ld.partition_D(cC_epi)
        tLd_s0 = thr_ld.partition_S(cute.zipped_divide(tAcc0, epi_tiler))
        tLd_s1 = thr_ld.partition_S(cute.zipped_divide(tAcc1, epi_tiler))
        NCH = BN // EPI // 2
        half = wi // 4
        vt = cute.make_rmem_tensor(tLd_c[None, None, 0].shape, F32)
        racc = cute.make_rmem_tensor((EPI, NCH), F32)
        gb = I32(0)
        for i in cutlass.range(nseg):
            _seg(sg, i, p, R, P, Ur, nk, mtp, ntn, rg, RASTER)
            ng = (sg[3] - sg[2] + PR - 1) // PR
            racc.fill(0.0)
            _promote_groups(tld, tLd_s0, tLd_s1, half, vt, racc, mb, lane, gb, gb + ng, NCH)
            gb = gb + ng
            wrow = (p * 2 + 1) * 256
            if sg[4] == 1:
                wrow = (p * 2) * 256
            _epi(racc, tLd_c, half, rank, sg, M, N, mY, mWS, wrow, nk, lane)
    elif wi >= SPLIT_W0:
        cute.arch.setmaxregister_decrease(SK_REG_LO)
        stid = tid - 32 * SPLIT_W0
        sAh = sview(rAh, sA_layout)
        sAm = sview(rAm, sA_layout)
        sAl = sview(rAl, sA_layout)
        xa = v8f_a.get_slice(stid)
        ya = v8h_a.get_slice(stid)
        tAsh = ya.partition_D(sAh)
        tAsm = ya.partition_D(sAm)
        tAsl = ya.partition_D(sAl)
        xr = cute.make_rmem_tensor(cute.make_layout((8, BM * BKL // (8 * NSPT))), F32)
        jg = I32(0)
        for i in cutlass.range(nseg):
            for j in cutlass.range(_seglen(i, R, nk, u0, u1, tr0)):
                _split_step(jg, xa, fA, tAsh, tAsm, tAsl, xr, mb, lane)
                jg = jg + 1
    else:
        cute.arch.setmaxregister_decrease(SK_REG_LO)
    cute.arch.cluster_arrive()
    cute.arch.cluster_wait()
    if wi == 0:
        cute.arch.dealloc_tmem(
            cute.arch.retrieve_tmem_ptr(F32, 16, s_tm.iterator), 2 * BN, is_two_cta=True
        )
    cute.arch.griddepcontrol_wait()


@cute.jit
def plain_host(
    mA: cute.Tensor,
    mBh: cute.Tensor,
    mBm: cute.Tensor,
    mBl: cute.Tensor,
    mY: cute.Tensor,
    mWS: cute.Tensor,
    M: I32,
    N: I32,
    nk: I32,
    R: I32,
    Ur: I32,
    P: I32,
    mtp: I32,
    T: I32,
    rg: I32,
    stream: cuda.CUstream,
    A_MN: cutlass.Constexpr,
    B_KMAJOR: cutlass.Constexpr,
    SPLITANY: cutlass.Constexpr,
    PDL: cutlass.Constexpr,
    PR: cutlass.Constexpr,
    RASTER: cutlass.Constexpr,
):
    BN = 256
    a_mode = OperandMajorMode.MN if A_MN else OperandMajorMode.K
    b_mode = OperandMajorMode.K if B_KMAJOR else OperandMajorMode.MN
    tiled_mma = sm100_utils.make_trivial_tiled_mma(
        BF16, BF16, a_mode, b_mode, F32, tcgen05.CtaGroup.TWO, (2 * BM, BN)
    )
    tiled_mma1 = sm100_utils.make_trivial_tiled_mma(
        BF16, BF16, a_mode, b_mode, F32, tcgen05.CtaGroup.ONE, (BM, BN)
    )
    sA_layout = sm100_utils.make_smem_layout(a_mode, (BM, BKL), BF16, Q_S16)
    uA_layout = sm100_utils.make_smem_layout_a(tiled_mma, (2 * BM, BN, BKL), BF16, Q_S16)
    uB_layout = sm100_utils.make_smem_layout_b(tiled_mma, (2 * BM, BN, BKL), BF16, QB)
    uB_one = cute.slice_(uB_layout, (None, None, None, 0))
    fA_layout = _fA_layout(A_MN, QA)
    tma_a, mTA = cpasync.make_tiled_tma_atom(
        cpasync.CopyBulkTensorTileG2SOp(), mA, _fA_layout(A_MN), (BM, BKL)
    )
    op = cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.TWO)
    tile = (2 * BM, BN, BKL)
    cl_vmnk = cute.tiled_divide(cute.make_layout((2, 1, 1)), (tiled_mma.thr_id.shape,)).shape
    tma_bh, mTBh = cute.nvgpu.make_tiled_tma_atom_B(op, mBh, uB_one, tile, tiled_mma, cl_vmnk)
    tma_bm, mTBm = cute.nvgpu.make_tiled_tma_atom_B(op, mBm, uB_one, tile, tiled_mma, cl_vmnk)
    tma_bl, mTBl = cute.nvgpu.make_tiled_tma_atom_B(op, mBl, uB_one, tile, tiled_mma, cl_vmnk)
    if cutlass.const_expr(A_MN):
        v8f, v8h = _v8m(F32), _v8m(BF16)
    else:
        v8f, v8h = _v8k(F32), _v8k(BF16)
    plain_kernel(
        mY,
        mWS,
        tiled_mma,
        tiled_mma1,
        tma_a,
        mTA,
        tma_bh,
        mTBh,
        tma_bm,
        mTBm,
        tma_bl,
        mTBl,
        v8f,
        v8h,
        fA_layout,
        sA_layout,
        uA_layout,
        uB_layout,
        M,
        N,
        nk,
        R,
        Ur,
        P,
        mtp,
        T,
        rg,
        A_MN,
        SPLITANY,
        PDL,
        PR,
        3 if PR == 2 else 2,
        RASTER,
    ).launch(
        grid=(2 * P, 1, 1),
        block=(NTHR, 1, 1),
        cluster=(2, 1, 1),
        stream=stream,
        min_blocks_per_mp=1,
        use_pdl=PDL,
    )


FIN_THR = 256


@cute.kernel
def pfin_kernel(
    mWS: cute.Tensor,
    mY: cute.Tensor,
    M: I32,
    N: I32,
    nk: I32,
    R: I32,
    Ur: I32,
    P: I32,
    mtp: I32,
    ntn: I32,
    rg: I32,
    RASTER: cutlass.Constexpr,
):
    """Block (x, y): rows x * RB .. of the tile split by stream-K boundary q = y + 1 (only the tile's first interior boundary does the work)."""
    tid, _, _ = cute.arch.thread_idx()
    bq, by, _ = cute.arch.block_idx()
    NQ = 64
    RPI = FIN_THR // NQ
    IT = 4
    RB = RPI * IT
    q = by + 1
    ubq = (q * Ur) // P
    ubm = ((q - 1) * Ur) // P
    tr = ubq // nk
    pm, bn = _tile(R * P + tr, mtp, ntn, rg, RASTER)
    rlim = M - pm * 256
    if ((ubq - tr * nk) != 0) and (ubm <= tr * nk) and (bq * RB < rlim):
        plast = ((tr + 1) * nk * P - 1) // Ur
        cq = tid % NQ
        r0 = bq * RB + tid // NQ
        c = cq * 4
        cute.arch.griddepcontrol_wait()
        ldw = I64(mWS.stride[0])
        ldy = I64(mY.stride[0])
        acc = cute.make_rmem_tensor((4, IT), F32)
        tmp = cute.make_rmem_tensor(cute.make_layout(4), F32)
        acc.fill(0.0)
        NPU = 3
        pv = cute.make_rmem_tensor((4, IT, NPU), F32)
        pv.fill(0.0)
        for pi in cutlass.range_constexpr(NPU):
            pp = q - 1 + pi
            if pp <= plast:
                wr = (pp * 2 + 1) * 256 + r0
                if ((pp * Ur) // P) >= tr * nk:
                    wr = (pp * 2) * 256 + r0
                for it in cutlass.range_constexpr(IT):
                    if r0 + it * RPI < rlim:
                        cute.autovec_copy(
                            _gptr(mWS, I64(wr + it * RPI) * ldw + I64(c), 4), pv[None, it, pi]
                        )
        for pi in cutlass.range_constexpr(NPU):
            for it in cutlass.range_constexpr(IT):
                for e in cutlass.range_constexpr(4):
                    acc[e, it] = acc[e, it] + pv[e, it, pi]
        for pp in cutlass.range(q - 1 + NPU, plast + 1):
            wr = (pp * 2 + 1) * 256 + r0
            if ((pp * Ur) // P) >= tr * nk:
                wr = (pp * 2) * 256 + r0
            for it in cutlass.range_constexpr(IT):
                if r0 + it * RPI < rlim:
                    cute.autovec_copy(_gptr(mWS, I64(wr + it * RPI) * ldw + I64(c), 4), tmp)
                    for e in cutlass.range_constexpr(4):
                        acc[e, it] = acc[e, it] + tmp[e]
        col = bn * 256 + c
        if col < N:
            for it in cutlass.range_constexpr(IT):
                if r0 + it * RPI < rlim:
                    cute.autovec_copy(
                        acc[None, it], _gptr(mY, I64(pm * 256 + r0 + it * RPI) * ldy + I64(col), 4)
                    )
    cute.arch.griddepcontrol_wait()


@cute.jit
def pfin_host(
    mWS: cute.Tensor,
    mY: cute.Tensor,
    M: I32,
    N: I32,
    nk: I32,
    R: I32,
    Ur: I32,
    P: I32,
    mtp: I32,
    ntn: I32,
    rg: I32,
    stream: cuda.CUstream,
    RASTER: cutlass.Constexpr,
):
    RB = (FIN_THR // 64) * 4
    pfin_kernel(mWS, mY, M, N, nk, R, Ur, P, mtp, ntn, rg, RASTER).launch(
        grid=(256 // RB, P - 1, 1), block=(FIN_THR, 1, 1), stream=stream, use_pdl=True
    )


PAD_THR = 256


@cute.kernel
def pad_b_kernel(
    mBh: cute.Tensor,
    mBm: cute.Tensor,
    mBl: cute.Tensor,
    mPh: cute.Tensor,
    mPm: cute.Tensor,
    mPl: cute.Tensor,
    N: I32,
    K: I32,
    KP: I32,
):
    """K-major planes whose row stride is not 16-byte aligned (K % 8 == 4) -> (N, KP = ceil8(K)) copies with exact zero columns [K, KP): a per-call workspace the TMA-fed engine can load (one element of each plane per thread)."""
    tid, _, _ = cute.arch.thread_idx()
    bid, _, _ = cute.arch.block_idx()
    idx = I64(bid) * I64(PAD_THR) + I64(tid)
    if idx < I64(N) * I64(KP):
        row = I32(idx // I64(KP))
        col = I32(idx - I64(row) * I64(KP))
        if col < K:
            mPh[row, col] = mBh[row, col]
            mPm[row, col] = mBm[row, col]
            mPl[row, col] = mBl[row, col]
        else:
            mPh[row, col] = BF16(0.0)
            mPm[row, col] = BF16(0.0)
            mPl[row, col] = BF16(0.0)


@cute.jit
def pad_b_host(
    mBh: cute.Tensor,
    mBm: cute.Tensor,
    mBl: cute.Tensor,
    mPh: cute.Tensor,
    mPm: cute.Tensor,
    mPl: cute.Tensor,
    N: I32,
    K: I32,
    KP: I32,
    stream: cuda.CUstream,
):
    nblk = (I64(N) * I64(KP) + I64(PAD_THR - 1)) // I64(PAD_THR)
    pad_b_kernel(mBh, mBm, mBl, mPh, mPm, mPl, N, K, KP).launch(
        grid=(nblk, 1, 1), block=(PAD_THR, 1, 1), stream=stream
    )


_CACHE: dict = {}


def _fake_a(a_mn):
    if a_mn:
        return make_fake_tensor(
            F32,
            (cute.sym_int64(), cute.sym_int64()),
            stride=(1, cute.sym_int64(divisibility=4)),
            assumed_align=16,
        )
    return _f2(F32)


def _fake_b(b_kmajor):
    if b_kmajor:
        return _f2(BF16, 8)
    return make_fake_tensor(
        BF16,
        (cute.sym_int64(), cute.sym_int64()),
        stride=(1, cute.sym_int64(divisibility=8)),
        assumed_align=16,
    )


def _plain_fn(a_mn, b_kmajor, splitany, pdl, pr, raster):
    key = ("plain", a_mn, b_kmajor, splitany, pdl, pr, raster)
    fn = _CACHE.get(key)
    if fn is None:
        stream = make_fake_stream(use_tvm_ffi_env_stream=True)
        args = (
            _fake_a(a_mn),
            _fake_b(b_kmajor),
            _fake_b(b_kmajor),
            _fake_b(b_kmajor),
            _f2(F32),
            _f2(F32),
            I32(1),
            I32(1),
            I32(1),
            I32(1),
            I32(1),
            I32(1),
            I32(1),
            I32(1),
            I32(1),
            stream,
        )
        fn = cute.compile(
            plain_host, *args, a_mn, b_kmajor, splitany, pdl, pr, raster, options=_OPTS
        )
        _CACHE[key] = fn
    return fn


def _pad_fn():
    key = ("pad_b",)
    fn = _CACHE.get(key)
    if fn is None:
        stream = make_fake_stream(use_tvm_ffi_env_stream=True)
        fn = cute.compile(
            pad_b_host,
            _f2(BF16, 4),
            _f2(BF16, 4),
            _f2(BF16, 4),
            _f2(BF16, 8),
            _f2(BF16, 8),
            _f2(BF16, 8),
            I32(1),
            I32(1),
            I32(1),
            stream,
            options=_OPTS,
        )
        _CACHE[key] = fn
    return fn


_PAD_WS: dict = {}


def pad_planes(bh, bm_, bl):
    """(N, K) K-major planes with K % 8 != 0 -> per-call (N, ceil8(K)) zero-padded copies (a per-shape-class workspace rewritten on every call)."""
    n, k = bh.shape
    kp = (k + 7) // 8 * 8
    ts = tuple(torch.empty((n, kp), dtype=torch.bfloat16, device=bh.device) for _ in range(3))
    _pad_fn()(bh, bm_, bl, ts[0], ts[1], ts[2], n, k, kp)
    return ts


def _pfin_fn(raster):
    key = ("pfin", raster)
    fn = _CACHE.get(key)
    if fn is None:
        stream = make_fake_stream(use_tvm_ffi_env_stream=True)
        fn = cute.compile(
            pfin_host,
            _f2(F32),
            _f2(F32),
            I32(1),
            I32(1),
            I32(1),
            I32(1),
            I32(1),
            I32(1),
            I32(1),
            I32(1),
            I32(1),
            stream,
            raster,
            options=_OPTS,
        )
        _CACHE[key] = fn
    return fn


_PLAN: dict = {}
FORCE_SK = False
T_KB = 0.83


def plan(m, n, kk, sms):
    """(nk, P, mtp, ntn, R, Ur, T, splitany, est_us): stream-K when the saved k blocks pay for the finalize."""
    key = (m, n, kk, sms)
    pl = _PLAN.get(key)
    if pl is None:
        nk = -(-kk // BKL)
        P = sms // 2
        mtp = -(-m // 256)
        ntn = -(-n // 256)
        T = mtp * ntn
        R = T // P
        Ur = (T - R * P) * nk
        nsplit = sum(1 for q in range(1, P) if ((q * Ur) // P) % nk != 0)
        t_dp = -(-T // P) * nk * T_KB
        t_sk = (R * nk + -(-Ur // P)) * T_KB + 4.0 + 0.06 * nsplit
        if R == 0 and 0 < Ur < P:
            P = Ur
            nsplit = sum(1 for q in range(1, P) if ((q * Ur) // P) % nk != 0)
            t_sk = T_KB + 4.0 + 0.06 * nsplit
        if FORCE_SK and Ur >= P and nsplit > 0:
            pl = (nk, P, mtp, ntn, R, Ur, T, True, t_sk)
        elif Ur == 0 or nsplit == 0 or t_dp <= t_sk or Ur < P:
            pl = (nk, sms // 2, mtp, ntn, -(-T // (sms // 2)), 0, T, False, t_dp)
        else:
            pl = (nk, P, mtp, ntn, R, Ur, T, True, t_sk)
        _PLAN[key] = pl
    return pl


def small(m, n, kk, dev):
    """<= 32 k blocks per pair: latency / weight-streaming bound (12-MMA partials, the small-M accuracy class)."""
    nk, P, mtp, ntn, R, Ur, T, splitany, _ = plan(m, n, kk, _sms(dev))
    return T * nk <= 32 * (_sms(dev) // 2)


class OutputStrideError(ValueError):
    """The output of :func:`gemm` has a row length or row stride that is not a multiple of 8 floats."""


def gemm(a_l, bh, bm_, bl, y, n, a_mn, b_kmajor, pdl=False, pr=None):
    """y[:, :n] = A W^T: a_l (M, K) (K-major or the MN-major view), planes (N, K) views (K-major or N-major)."""
    dev = a_l.device
    m, kk = a_l.shape
    if y.shape[1] % 8 or y.stride(0) % 8:
        raise OutputStrideError(
            f"plain.gemm: output rows of {y.shape[1]} floats at row stride {y.stride(0)} (N = {n}): the row length and stride must be multiples of 8 floats "
            f"(a ceil16(N) store layout: nvalchemi_models.models.chi._cute.x6_gemm._out_view)"
        )
    nk, P, mtp, ntn, R, Ur, T, splitany, _ = plan(m, n, kk, _sms(dev))
    if pr is None:
        pr = 1 if (a_mn and kk <= 320) else 2
    ws = _workspace(dev, 2 * P * 256, 256) if splitany else _dummy(dev, torch.float32, 2)
    ny = y.shape[1]
    fixed_rg16 = (
        (not a_mn)
        and (not b_kmajor)
        and m > 19000
        and kk > 4096
        and kk % 64 == 0
        and n % 256 == 0
        and ny == n
    )
    rg = RG if fixed_rg16 else raster_group(kk)
    raster = mtp > rg and ntn > 1
    _plain_fn(bool(a_mn), bool(b_kmajor), splitany, bool(pdl), int(pr), raster)(
        a_l, bh, bm_, bl, y, ws, m, ny, nk, R, Ur, P, mtp, T, rg
    )
    if splitany:
        _pfin_fn(raster)(ws, y, m, ny, nk, R, Ur, P, mtp, ntn, rg)
