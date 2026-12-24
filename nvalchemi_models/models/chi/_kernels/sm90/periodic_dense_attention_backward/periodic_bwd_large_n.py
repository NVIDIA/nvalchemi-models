# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Hybrid CuTe DSL checkpoint for periodic dense attention backward."""

from typing import Type  # noqa: F401

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass.cute.nvgpu import cpasync, warpgroup
from cutlass.cute.runtime import from_dlpack
from cutlass.utils import LayoutEnum
from cutlass.utils import hopper_helpers as sm90_utils

RT = 128
CT = 32
DH = 128
HD = 12
PAIR = RT * CT
THREADS = 128
EMPTY_HALF = -5.0e29
LOG2E = 1.4426950408889634
LN2 = 0.6931471805599453
KNEE = 8.0
INV_WIDTH = 0.5
WIDTH = 2.0
_compile_cache = {}


def setup(context):
    """Allocate only transient state, once per concrete workload."""
    axes = context["axes"] if isinstance(context, dict) else context.axes
    device = context["device"] if isinstance(context, dict) else context.device
    n = int(axes["N"])
    nrt = n // RT
    nct = n // CT
    if not (n > 4096):
        raise AssertionError()
    work_tiles = min(8, nrt) * nct
    p = torch.empty((work_tiles, HD, PAIR), dtype=torch.bfloat16, device=device)
    p_res = torch.empty_like(p)
    p_res2 = torch.empty_like(p)
    dx = torch.empty_like(p)
    dx_res = torch.empty_like(p)
    dx_res2 = torch.empty_like(p)
    drow = torch.empty((HD, n), dtype=torch.float32, device=device)
    tile_row = torch.empty((work_tiles,), dtype=torch.int32, device=device)
    pair_begin = torch.empty((work_tiles, PAIR), dtype=torch.int32, device=device)
    pair_end = torch.empty_like(pair_begin)
    pad_shape = (nct // 2, HD, 64, DH)
    dk_pad = torch.empty(pad_shape, dtype=torch.float32, device=device)
    dv_pad = torch.empty_like(dk_pad)
    state = (
        p,
        p_res,
        p_res2,
        dx,
        dx_res,
        dx_res2,
        drow,
        tile_row,
        pair_begin,
        pair_end,
        dk_pad,
        dv_pad,
    )
    return {"state": state, "input_buffers": {}}


@cute.kernel
def _zero_entries(mDentT: cute.Tensor, mDentB: cute.Tensor, cape: cutlass.Constexpr[int]):
    tx, _, _ = cute.arch.thread_idx()
    bx, _, _ = cute.arch.block_idx()
    e = bx * THREADS + tx
    if e < cape:
        mDentT[0, 0, e] = 0.0
        mDentB[0, 0, e] = 0.0


@cute.kernel
def _zero_dlb(mDlb: cute.Tensor, capt: cutlass.Constexpr[int]):
    tx, _, _ = cute.arch.thread_idx()
    bx, _, _ = cute.arch.block_idx()
    linear = bx * THREADS + tx
    if linear < capt * PAIR:
        cc = linear % CT
        rem = linear // CT
        rr = rem % RT
        tile = cutlass.Int64(rem // RT)
        mDlb[0, 0, tile, rr, cc] = 0.0


@cute.kernel
def _drow_kernel(mO: cute.Tensor, mdO: cute.Tensor, mD: cute.Tensor, n: cutlass.Constexpr[int]):
    tx, _, _ = cute.arch.thread_idx()
    bx, _, _ = cute.arch.block_idx()
    linear = bx * THREADS + tx
    if linear < HD * n:
        i = linear % n
        h = linear // n
        if cutlass.const_expr(n >= 4096):
            acc64 = cutlass.Float64(0.0)
            for d in cutlass.range_constexpr(DH):
                acc64 += cutlass.Float64(mO[0, 0, i, h, d]) * cutlass.Float64(mdO[0, 0, i, h, d])
            mD[h, i] = cutlass.Float32(acc64)
        else:
            acc = cutlass.Float32(0.0)
            for d in cutlass.range_constexpr(DH):
                acc += cutlass.Float32(mO[0, 0, i, h, d]) * cutlass.Float32(mdO[0, 0, i, h, d])
            mD[h, i] = acc


@cute.kernel
def _build_pair_index_kernel(
    mRowPtr: cute.Tensor,
    mOff: cute.Tensor,
    mPair: cute.Tensor,
    mTileRow: cute.Tensor,
    mPairBegin: cute.Tensor,
    mPairEnd: cute.Tensor,
    n: cutlass.Constexpr[int],
    work_tiles: cutlass.Constexpr[int],
    rt0: cutlass.Constexpr[int],
    rt1: cutlass.Constexpr[int],
    chunked: cutlass.Constexpr[bool],
):
    """Build deterministic tile-row and relative pair-entry offsets once."""
    tx, _, _ = cute.arch.thread_idx()
    tile, _, _ = cute.arch.block_idx()
    if tile < work_tiles:
        tile_base = cutlass.Int32(mRowPtr[0, 0, rt0])
        tile_end = cutlass.Int32(mRowPtr[0, 0, rt1])
        if cutlass.const_expr(chunked):
            global_tile = cutlass.Int64(tile_base) + cutlass.Int64(tile)
            tile_valid = global_tile < cutlass.Int64(tile_end)
        else:
            global_tile = tile
            tile_valid = tile < tile_end
        if tx == 0:
            lo = cutlass.Int32(rt0)
            hi = cutlass.Int32(rt1)
            while lo < hi:
                mid = (lo + hi) // 2
                if mRowPtr[0, 0, mid + 1] <= global_tile:
                    lo = mid + 1
                else:
                    hi = mid
            mTileRow[tile] = lo
        for pair in cutlass.range(tx, PAIR, THREADS, unroll=1):
            mPairBegin[tile, pair] = cutlass.Int32(0)
            mPairEnd[tile, pair] = cutlass.Int32(0)
        cute.arch.sync_threads()
        if tile_valid:
            e0 = cutlass.Int64(mOff[0, 0, global_tile])
            e1 = cutlass.Int64(mOff[0, 0, global_tile + 1])
            for e in cutlass.range(e0 + tx, e1, THREADS, unroll=1):
                pair = cutlass.Int32(mPair[0, 0, e])
                first = e == e0
                last = (e + 1) == e1
                if not first:
                    first = cutlass.Int32(mPair[0, 0, e - 1]) != pair
                if not last:
                    last = cutlass.Int32(mPair[0, 0, e + 1]) != pair
                if first:
                    mPairBegin[tile, pair] = cutlass.Int32(e - e0)
                if last:
                    mPairEnd[tile, pair] = cutlass.Int32(e - e0 + 1)


@cute.kernel
def _fused_pair_score_kernel(
    mQ: cute.Tensor,
    mK: cute.Tensor,
    mV: cute.Tensor,
    mLSE: cute.Tensor,
    mdO: cute.Tensor,
    mRowPtr: cute.Tensor,
    mCols: cute.Tensor,
    mLB: cute.Tensor,
    mOff: cute.Tensor,
    mPair: cute.Tensor,
    mEntT: cute.Tensor,
    mEntB: cute.Tensor,
    mCounts: cute.Tensor,
    mTileRow: cute.Tensor,
    mPairBegin: cute.Tensor,
    mPairEnd: cute.Tensor,
    mD: cute.Tensor,
    mP: cute.Tensor,
    mPRes: cute.Tensor,
    mPRes2: cute.Tensor,
    mDX: cute.Tensor,
    mDXRes: cute.Tensor,
    mDXRes2: cute.Tensor,
    mDlb: cute.Tensor,
    mDentT: cute.Tensor,
    mDentB: cute.Tensor,
    tiled_mma: cute.TiledMma,
    g2s_a: cute.TiledCopy,
    g2s_b: cute.TiledCopy,
    sA_layout: cute.ComposedLayout,
    sB_layout: cute.ComposedLayout,
    SharedStorage: cutlass.Constexpr[type],
    softmax_scale: cutlass.Float32,
    n: cutlass.Constexpr[int],
    work_tiles: cutlass.Constexpr[int],
    rt0: cutlass.Constexpr[int],
    rt1: cutlass.Constexpr[int],
    chunked: cutlass.Constexpr[bool],
    use_residual: cutlass.Constexpr[bool],
    use_p_residual: cutlass.Constexpr[bool],
    use_p_third: cutlass.Constexpr[bool],
    use_third: cutlass.Constexpr[bool],
):
    """Fuse both pair GEMMs with pointwise/table backward for one tile half."""
    tx, _, _ = cute.arch.thread_idx()
    bx, _, _ = cute.arch.block_idx()
    half = bx % 2
    tile = bx // 2
    tile_base = cutlass.Int32(mRowPtr[0, 0, rt0])
    tile_end = cutlass.Int32(mRowPtr[0, 0, rt1])
    if cutlass.const_expr(chunked):
        global_tile = cutlass.Int64(tile_base) + cutlass.Int64(tile)
        tile_valid = global_tile < cutlass.Int64(tile_end)
    else:
        global_tile = tile
        tile_valid = tile < tile_end
    col_tile = cutlass.Int32(-1)
    if tile_valid:
        col_tile = cutlass.Int32(mCols[0, 0, global_tile])
        tile_valid = col_tile >= 0
    if not tile_valid:
        for it in cutlass.range_constexpr(PAIR // (2 * THREADS)):
            local_pair = tx + it * THREADS
            rr = local_pair // CT
            cc = local_pair - rr * CT
            rr_full = half * 64 + rr
            if cutlass.const_expr(not chunked):
                mDlb[0, 0, global_tile, rr_full, cc] = 0.0
            for h in cutlass.range(HD, unroll=1):
                pair = rr_full * CT + cc
                mP[tile, h, pair] = cutlass.BFloat16(0.0)
                if cutlass.const_expr(use_p_residual):
                    mPRes[tile, h, pair] = cutlass.BFloat16(0.0)
                if cutlass.const_expr(use_p_third):
                    mPRes2[tile, h, pair] = cutlass.BFloat16(0.0)
                mDX[tile, h, pair] = cutlass.BFloat16(0.0)
                if cutlass.const_expr(use_residual):
                    mDXRes[tile, h, pair] = cutlass.BFloat16(0.0)
                if cutlass.const_expr(use_third):
                    mDXRes2[tile, h, pair] = cutlass.BFloat16(0.0)
    else:
        row_tile = cutlass.Int32(mTileRow[tile])
        i0 = row_tile * RT + half * 64
        j0 = col_tile * CT
        smem = cutlass.utils.SmemAllocator()
        storage = smem.allocate(SharedStorage)
        sQ_staged = storage.sQ.get_tensor(sA_layout.outer, swizzle=sA_layout.inner)
        sDO_staged = storage.sDO.get_tensor(sA_layout.outer, swizzle=sA_layout.inner)
        sK_staged = storage.sK.get_tensor(sB_layout.outer, swizzle=sB_layout.inner)
        sV_staged = storage.sV.get_tensor(sB_layout.outer, swizzle=sB_layout.inner)
        sQ = cute.slice_(sQ_staged, (None, None, 0))
        sDO = cute.slice_(sDO_staged, (None, None, 0))
        sK = cute.slice_(sK_staged, (None, None, 0))
        sV = cute.slice_(sV_staged, (None, None, 0))
        point_layout = cute.make_layout((64, CT), stride=(CT, 1))
        sScore = storage.sScore.get_tensor(point_layout)
        sDP = storage.sDP.get_tensor(point_layout)
        copy_a = g2s_a.get_slice(tx)
        copy_b = g2s_b.get_slice(tx)
        thr_mma = tiled_mma.get_slice(tx)
        tCrQ = thr_mma.make_fragment_A(thr_mma.partition_A(sQ))
        tCrDO = thr_mma.make_fragment_A(thr_mma.partition_A(sDO))
        tCrK = thr_mma.make_fragment_B(thr_mma.partition_B(sK))
        tCrV = thr_mma.make_fragment_B(thr_mma.partition_B(sV))
        acc_shape = thr_mma.partition_shape_C((64, CT))
        copy_atom_c = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), cutlass.Float32)
        tiled_copy_c = cute.make_tiled_copy_C(copy_atom_c, tiled_mma)
        thread_copy_c = tiled_copy_c.get_slice(tx)
        score_dst = thread_copy_c.partition_D(sScore)
        dp_dst = thread_copy_c.partition_D(sDP)
        for it in cutlass.range_constexpr(PAIR // (2 * THREADS)):
            local_pair = tx + it * THREADS
            rr = local_pair // CT
            cc = local_pair - rr * CT
            mDlb[0, 0, global_tile, half * 64 + rr, cc] = 0.0
        for h in cutlass.range(HD, unroll=1):
            q0 = cute.domain_offset((0, 0, h, i0, 0), mQ)
            k0 = cute.domain_offset((0, 0, h, j0, 0), mK)
            do0 = cute.domain_offset((0, 0, i0, h, 0), mdO)
            v0 = cute.domain_offset((0, 0, h, j0, 0), mV)
            gQ = cute.make_tensor(
                q0.iterator,
                cute.make_layout((64, DH), stride=(mQ.stride[3], mQ.stride[4])),
            )
            gK = cute.make_tensor(
                k0.iterator,
                cute.make_layout((CT, DH), stride=(mK.stride[3], mK.stride[4])),
            )
            gDO = cute.make_tensor(
                do0.iterator,
                cute.make_layout((64, DH), stride=(mdO.stride[2], mdO.stride[4])),
            )
            gV = cute.make_tensor(
                v0.iterator,
                cute.make_layout((CT, DH), stride=(mV.stride[3], mV.stride[4])),
            )
            cute.copy(g2s_a, copy_a.partition_S(gQ), copy_a.partition_D(sQ))
            cute.copy(g2s_a, copy_a.partition_S(gDO), copy_a.partition_D(sDO))
            cute.copy(g2s_b, copy_b.partition_S(gK), copy_b.partition_D(sK))
            cute.copy(g2s_b, copy_b.partition_S(gV), copy_b.partition_D(sV))
            cute.arch.cp_async_commit_group()
            cute.arch.cp_async_wait_group(0)
            cute.arch.sync_threads()
            acc_score = cute.make_rmem_tensor(acc_shape, cutlass.Float32)
            acc_dp = cute.make_rmem_tensor(acc_shape, cutlass.Float32)
            acc_score.fill(0.0)
            acc_dp.fill(0.0)
            if cutlass.const_expr(n >= 4096):
                acc_score_tail = cute.make_rmem_tensor(acc_shape, cutlass.Float32)
                acc_dp_tail = cute.make_rmem_tensor(acc_shape, cutlass.Float32)
                acc_score_tail.fill(0.0)
                acc_dp_tail.fill(0.0)
            cute.nvgpu.warpgroup.fence()
            if cutlass.const_expr(n >= 4096):
                k_blocks = cute.size(tCrQ.shape[2])
                k_half = k_blocks // 2
                tiled_mma.set(cute.nvgpu.warpgroup.Field.ACCUMULATE, False)
                for kb in cutlass.range_constexpr(k_half):
                    cute.gemm(
                        tiled_mma,
                        acc_score,
                        tCrQ[None, None, kb],
                        tCrK[None, None, kb],
                        acc_score,
                    )
                    tiled_mma.set(cute.nvgpu.warpgroup.Field.ACCUMULATE, True)
                tiled_mma.set(cute.nvgpu.warpgroup.Field.ACCUMULATE, False)
                for kb in cutlass.range_constexpr(k_half):
                    kbt = kb + k_half
                    cute.gemm(
                        tiled_mma,
                        acc_score_tail,
                        tCrQ[None, None, kbt],
                        tCrK[None, None, kbt],
                        acc_score_tail,
                    )
                    tiled_mma.set(cute.nvgpu.warpgroup.Field.ACCUMULATE, True)
                tiled_mma.set(cute.nvgpu.warpgroup.Field.ACCUMULATE, False)
                for kb in cutlass.range_constexpr(k_half):
                    cute.gemm(
                        tiled_mma,
                        acc_dp,
                        tCrDO[None, None, kb],
                        tCrV[None, None, kb],
                        acc_dp,
                    )
                    tiled_mma.set(cute.nvgpu.warpgroup.Field.ACCUMULATE, True)
                tiled_mma.set(cute.nvgpu.warpgroup.Field.ACCUMULATE, False)
                for kb in cutlass.range_constexpr(k_half):
                    kbt = kb + k_half
                    cute.gemm(
                        tiled_mma,
                        acc_dp_tail,
                        tCrDO[None, None, kbt],
                        tCrV[None, None, kbt],
                        acc_dp_tail,
                    )
                    tiled_mma.set(cute.nvgpu.warpgroup.Field.ACCUMULATE, True)
            else:
                tiled_mma.set(cute.nvgpu.warpgroup.Field.ACCUMULATE, False)
                for kb in cutlass.range_constexpr(cute.size(tCrQ.shape[2])):
                    cute.gemm(
                        tiled_mma,
                        acc_score,
                        tCrQ[None, None, kb],
                        tCrK[None, None, kb],
                        acc_score,
                    )
                    tiled_mma.set(cute.nvgpu.warpgroup.Field.ACCUMULATE, True)
                tiled_mma.set(cute.nvgpu.warpgroup.Field.ACCUMULATE, False)
                for kb in cutlass.range_constexpr(cute.size(tCrDO.shape[2])):
                    cute.gemm(
                        tiled_mma,
                        acc_dp,
                        tCrDO[None, None, kb],
                        tCrV[None, None, kb],
                        acc_dp,
                    )
                    tiled_mma.set(cute.nvgpu.warpgroup.Field.ACCUMULATE, True)
            cute.nvgpu.warpgroup.commit_group()
            cute.nvgpu.warpgroup.wait_group(0)
            score_src = thread_copy_c.retile(acc_score)
            dp_src = thread_copy_c.retile(acc_dp)
            if cutlass.const_expr(n >= 4096):
                score_tail_src = thread_copy_c.retile(acc_score_tail)
                dp_tail_src = thread_copy_c.retile(acc_dp_tail)
                score_src.store(score_src.load() + score_tail_src.load())
                dp_src.store(dp_src.load() + dp_tail_src.load())
            cute.copy(copy_atom_c, score_src, score_dst)
            cute.copy(copy_atom_c, dp_src, dp_dst)
            cute.arch.sync_threads()
            for it in cutlass.range_constexpr(PAIR // (2 * THREADS)):
                local_pair = tx + it * THREADS
                rr = local_pair // CT
                cc = local_pair - rr * CT
                rr_full = half * 64 + rr
                pair = rr_full * CT + cc
                i = i0 + rr
                j = j0 + cc
                e0 = cutlass.Int64(mOff[0, 0, global_tile])
                pe0 = e0 + cutlass.Int64(mPairBegin[tile, pair])
                pe1 = e0 + cutlass.Int64(mPairEnd[tile, pair])
                lb = cutlass.Float32(mLB[0, 0, global_tile, rr_full, cc])
                core_live = lb > EMPTY_HALF
                band_live = pe0 < pe1
                live = (i < n) and (j < n) and (core_live or band_live)
                if not live:
                    mP[tile, h, pair] = cutlass.BFloat16(0.0)
                    if cutlass.const_expr(use_p_residual):
                        mPRes[tile, h, pair] = cutlass.BFloat16(0.0)
                    if cutlass.const_expr(use_p_third):
                        mPRes2[tile, h, pair] = cutlass.BFloat16(0.0)
                    mDX[tile, h, pair] = cutlass.BFloat16(0.0)
                    if cutlass.const_expr(use_residual):
                        mDXRes[tile, h, pair] = cutlass.BFloat16(0.0)
                    if cutlass.const_expr(use_third):
                        mDXRes2[tile, h, pair] = cutlass.BFloat16(0.0)
                else:
                    qk = cutlass.Float32(sScore[rr, cc])
                    dp = cutlass.Float32(sDP[rr, cc])
                    x = qk * softmax_scale
                    ax = x if x >= 0.0 else -x
                    cap = x
                    cap_prime = cutlass.Float32(1.0)
                    if ax > KNEE:
                        th = cute.math.tanh((ax - KNEE) * INV_WIDTH, fastmath=True)
                        sg = cutlass.Float32(1.0) if x >= 0.0 else cutlass.Float32(-1.0)
                        cap = sg * (KNEE + WIDTH * th)
                        cap_prime = 1.0 - th * th
                    c2 = cap * LOG2E
                    core = c2 + lb
                    mx = core if core_live else cutlass.Float32(-1.0e30)
                    for e in cutlass.range(pe0, pe1, unroll=1):
                        z = cutlass.Float32(mEntT[0, 0, e]) * c2 + cutlass.Float32(mEntB[0, 0, e])
                        if z > mx:
                            mx = z
                    sm = cutlass.Float32(0.0)
                    if core_live:
                        sm += cute.math.exp2(core - mx, fastmath=True)
                    for e in cutlass.range(pe0, pe1, unroll=1):
                        z = cutlass.Float32(mEntT[0, 0, e]) * c2 + cutlass.Float32(mEntB[0, 0, e])
                        sm += cute.math.exp2(z - mx, fastmath=True)
                    s2 = mx + cute.math.log2(sm, fastmath=True)
                    p = cute.math.exp2(
                        s2 - cutlass.Float32(mLSE[0, 0, h, i]) * LOG2E,
                        fastmath=True,
                    )
                    ds = p * (dp - cutlass.Float32(mD[h, i]))
                    g = ds * LN2
                    dc2 = cutlass.Float32(0.0)
                    if core_live:
                        wc = cute.math.exp2(core - s2, fastmath=True)
                        core_grad = g * wc
                        mDlb[0, 0, global_tile, rr_full, cc] = (
                            cutlass.Float32(mDlb[0, 0, global_tile, rr_full, cc]) + core_grad
                        )
                        dc2 += core_grad
                    for e in cutlass.range(pe0, pe1, unroll=1):
                        et = cutlass.Float32(mEntT[0, 0, e])
                        z = et * c2 + cutlass.Float32(mEntB[0, 0, e])
                        gw = g * cute.math.exp2(z - s2, fastmath=True)
                        mDentB[0, 0, e] = cutlass.Float32(mDentB[0, 0, e]) + gw
                        mDentT[0, 0, e] = cutlass.Float32(mDentT[0, 0, e]) + gw * c2
                        dc2 += gw * et
                    dx = dc2 * (LOG2E * softmax_scale) * cap_prime
                    p_hi = cutlass.BFloat16(p)
                    mP[tile, h, pair] = p_hi
                    if cutlass.const_expr(use_p_residual):
                        p_rem = p - cutlass.Float32(p_hi)
                        p_mid = cutlass.BFloat16(p_rem)
                        mPRes[tile, h, pair] = p_mid
                        if cutlass.const_expr(use_p_third):
                            mPRes2[tile, h, pair] = cutlass.BFloat16(p_rem - cutlass.Float32(p_mid))
                    dx_hi = cutlass.BFloat16(dx)
                    mDX[tile, h, pair] = dx_hi
                    if cutlass.const_expr(use_residual):
                        dx_rem = dx - cutlass.Float32(dx_hi)
                        dx_mid = cutlass.BFloat16(dx_rem)
                        mDXRes[tile, h, pair] = dx_mid
                        if cutlass.const_expr(use_third):
                            mDXRes2[tile, h, pair] = cutlass.BFloat16(
                                dx_rem - cutlass.Float32(dx_mid)
                            )
            cute.arch.sync_threads()


@cute.kernel
def _dq_wgmma_kernel(
    mK: cute.Tensor,
    mRowPtr: cute.Tensor,
    mCols: cute.Tensor,
    mDX: cute.Tensor,
    mDXRes: cute.Tensor,
    mDXRes2: cute.Tensor,
    mDQ: cute.Tensor,
    tiled_mma: cute.TiledMma,
    g2s_a: cute.TiledCopy,
    g2s_b: cute.TiledCopy,
    sA_layout: cute.ComposedLayout,
    sB_layout: cute.ComposedLayout,
    SharedStorage: cutlass.Constexpr[type],
    n: cutlass.Constexpr[int],
    rt0: cutlass.Constexpr[int],
    chunked: cutlass.Constexpr[bool],
    use_residual: cutlass.Constexpr[bool],
    use_third: cutlass.Constexpr[bool],
):
    """Deterministic row-owner dQ = dX @ K using one SM90 warpgroup."""
    tx, _, _ = cute.arch.thread_idx()
    bx, _, _ = cute.arch.block_idx()
    half = bx % 2
    rem = bx // 2
    h = rem % HD
    if cutlass.const_expr(chunked):
        rt = rt0 + rem // HD
    else:
        rt = rem // HD
    i0 = rt * RT + half * 64
    if cutlass.const_expr(chunked):
        tile_base = cutlass.Int32(mRowPtr[0, 0, rt0])
    dq0 = cute.domain_offset((0, 0, h, i0, 0), mDQ)
    gDQ = cute.make_tensor(
        dq0.iterator,
        cute.make_layout((64, DH), stride=(mDQ.stride[3], mDQ.stride[4])),
    )
    smem = cutlass.utils.SmemAllocator()
    storage = smem.allocate(SharedStorage)
    sA_staged = storage.sDX.get_tensor(sA_layout.outer, swizzle=sA_layout.inner)
    sB_staged = storage.sK.get_tensor(sB_layout.outer, swizzle=sB_layout.inner)
    sA = cute.slice_(sA_staged, (None, None, 0))
    sB = cute.slice_(sB_staged, (None, None, 0))
    copy_a = g2s_a.get_slice(tx)
    copy_b = g2s_b.get_slice(tx)
    thr_mma = tiled_mma.get_slice(tx)
    tCrA = thr_mma.make_fragment_A(thr_mma.partition_A(sA))
    tCrB = thr_mma.make_fragment_B(thr_mma.partition_B(sB))
    acc_shape = thr_mma.partition_shape_C((64, DH))
    acc = cute.make_rmem_tensor(acc_shape, cutlass.Float32)
    acc.fill(0.0)
    cute.nvgpu.warpgroup.fence()
    tiled_mma.set(cute.nvgpu.warpgroup.Field.ACCUMULATE, False)
    t0 = cutlass.Int32(mRowPtr[0, 0, rt])
    t1 = cutlass.Int32(mRowPtr[0, 0, rt + 1])
    for tile in cutlass.range(t0, t1, unroll=1):
        col_tile = cutlass.Int32(mCols[0, 0, tile])
        if cutlass.const_expr(chunked):
            local_tile = cutlass.Int64(tile) - cutlass.Int64(tile_base)
        else:
            local_tile = tile
        dx0 = cute.domain_offset((local_tile, h, half * 64 * CT), mDX)
        gA = cute.make_tensor(
            cute.make_ptr(
                cutlass.BFloat16,
                dx0.iterator.toint(),
                cutlass.AddressSpace.gmem,
                assumed_align=16,
            ),
            cute.make_layout((64, CT), stride=(CT, 1)),
        )
        k0 = cute.domain_offset((0, 0, h, col_tile * CT, 0), mK)
        gB = cute.make_tensor(
            k0.iterator,
            cute.make_layout((DH, CT), stride=(mK.stride[4], mK.stride[3])),
        )
        cute.copy(g2s_a, copy_a.partition_S(gA), copy_a.partition_D(sA))
        cute.copy(g2s_b, copy_b.partition_S(gB), copy_b.partition_D(sB))
        cute.arch.cp_async_commit_group()
        cute.arch.cp_async_wait_group(0)
        cute.arch.sync_threads()
        for kb in cutlass.range_constexpr(cute.size(tCrA.shape[2])):
            cute.gemm(
                tiled_mma,
                acc,
                tCrA[None, None, kb],
                tCrB[None, None, kb],
                acc,
            )
            tiled_mma.set(cute.nvgpu.warpgroup.Field.ACCUMULATE, True)
        cute.nvgpu.warpgroup.commit_group()
        cute.nvgpu.warpgroup.wait_group(0)
        cute.arch.sync_threads()
        if cutlass.const_expr(use_residual):
            dxr0 = cute.domain_offset((local_tile, h, half * 64 * CT), mDXRes)
            gAR = cute.make_tensor(
                cute.make_ptr(
                    cutlass.BFloat16,
                    dxr0.iterator.toint(),
                    cutlass.AddressSpace.gmem,
                    assumed_align=16,
                ),
                cute.make_layout((64, CT), stride=(CT, 1)),
            )
            cute.copy(g2s_a, copy_a.partition_S(gAR), copy_a.partition_D(sA))
            cute.arch.cp_async_commit_group()
            cute.arch.cp_async_wait_group(0)
            cute.arch.sync_threads()
            for kb in cutlass.range_constexpr(cute.size(tCrA.shape[2])):
                cute.gemm(
                    tiled_mma,
                    acc,
                    tCrA[None, None, kb],
                    tCrB[None, None, kb],
                    acc,
                )
            cute.nvgpu.warpgroup.commit_group()
            cute.nvgpu.warpgroup.wait_group(0)
            cute.arch.sync_threads()
            if cutlass.const_expr(use_third):
                dxr20 = cute.domain_offset((local_tile, h, half * 64 * CT), mDXRes2)
                gAR2 = cute.make_tensor(
                    cute.make_ptr(
                        cutlass.BFloat16,
                        dxr20.iterator.toint(),
                        cutlass.AddressSpace.gmem,
                        assumed_align=16,
                    ),
                    cute.make_layout((64, CT), stride=(CT, 1)),
                )
                cute.copy(g2s_a, copy_a.partition_S(gAR2), copy_a.partition_D(sA))
                cute.arch.cp_async_commit_group()
                cute.arch.cp_async_wait_group(0)
                cute.arch.sync_threads()
                for kb in cutlass.range_constexpr(cute.size(tCrA.shape[2])):
                    cute.gemm(
                        tiled_mma,
                        acc,
                        tCrA[None, None, kb],
                        tCrB[None, None, kb],
                        acc,
                    )
                cute.nvgpu.warpgroup.commit_group()
                cute.nvgpu.warpgroup.wait_group(0)
                cute.arch.sync_threads()
    cute.nvgpu.warpgroup.wait_group(0)
    copy_atom_c = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), cutlass.BFloat16)
    tiled_copy_c = cute.make_tiled_copy_C(copy_atom_c, tiled_mma)
    thread_copy_c = tiled_copy_c.get_slice(tx)
    acc_src = thread_copy_c.retile(acc)
    dq_dst = thread_copy_c.partition_D(gDQ)
    dq_regs = cute.make_rmem_tensor_like(acc_src, cutlass.BFloat16)
    dq_regs.store(acc_src.load().to(cutlass.BFloat16))
    cute.copy(copy_atom_c, dq_regs, dq_dst)


@cute.kernel
def _dkv_wgmma_kernel(
    mQ: cute.Tensor,
    mdO: cute.Tensor,
    mRowPtr: cute.Tensor,
    mCols: cute.Tensor,
    mP: cute.Tensor,
    mPRes: cute.Tensor,
    mPRes2: cute.Tensor,
    mDX: cute.Tensor,
    mDXRes: cute.Tensor,
    mDXRes2: cute.Tensor,
    mDKPad: cute.Tensor,
    mDVPad: cute.Tensor,
    tiled_mma: cute.TiledMma,
    g2s_a: cute.TiledCopy,
    g2s_b: cute.TiledCopy,
    sA_layout: cute.ComposedLayout,
    sB_layout: cute.ComposedLayout,
    SharedStorage: cutlass.Constexpr[type],
    n: cutlass.Constexpr[int],
    rt0: cutlass.Constexpr[int],
    rt1: cutlass.Constexpr[int],
    first_chunk: cutlass.Constexpr[bool],
    chunked: cutlass.Constexpr[bool],
    use_residual: cutlass.Constexpr[bool],
    use_p_residual: cutlass.Constexpr[bool],
    use_p_third: cutlass.Constexpr[bool],
    use_third: cutlass.Constexpr[bool],
):
    """Column-owner fixed-order dK/dV reduction using SM90 BF16 WGMMA."""
    tidx, _, _ = cute.arch.thread_idx()
    bx, _, _ = cute.arch.block_idx()
    ncp = n // (2 * CT)
    target_group = bx % ncp
    h = bx // ncp
    col0 = target_group * 2
    col1 = col0 + 1
    if cutlass.const_expr(chunked):
        tile_base = cutlass.Int32(mRowPtr[0, 0, rt0])
    smem = cutlass.utils.SmemAllocator()
    storage = smem.allocate(SharedStorage)
    sDX_staged = storage.sDX.get_tensor(sA_layout.outer, swizzle=sA_layout.inner)
    sP_staged = storage.sP.get_tensor(sA_layout.outer, swizzle=sA_layout.inner)
    sQ_staged = storage.sQ.get_tensor(sB_layout.outer, swizzle=sB_layout.inner)
    sDO_staged = storage.sDO.get_tensor(sB_layout.outer, swizzle=sB_layout.inner)
    sDX = cute.slice_(sDX_staged, (None, None, 0))
    sP = cute.slice_(sP_staged, (None, None, 0))
    sQ = cute.slice_(sQ_staged, (None, None, 0))
    sDO = cute.slice_(sDO_staged, (None, None, 0))
    dk0 = cute.domain_offset((target_group, h, 0, 0), mDKPad)
    dv0 = cute.domain_offset((target_group, h, 0, 0), mDVPad)
    out_layout = cute.make_layout((64, DH), stride=(DH, 1))
    gDKPad = cute.make_tensor(dk0.iterator, out_layout)
    gDVPad = cute.make_tensor(dv0.iterator, out_layout)
    thr_mma = tiled_mma.get_slice(tidx)
    tCrDX = tiled_mma.make_fragment_A(thr_mma.partition_A(sDX_staged))
    tCrP = tiled_mma.make_fragment_A(thr_mma.partition_A(sP_staged))
    tCrQ = tiled_mma.make_fragment_B(thr_mma.partition_B(sQ_staged))
    tCrDO = tiled_mma.make_fragment_B(thr_mma.partition_B(sDO_staged))
    acc_shape = thr_mma.partition_shape_C((64, DH))
    acc_k = cute.make_rmem_tensor(acc_shape, cutlass.Float32)
    acc_v = cute.make_rmem_tensor(acc_shape, cutlass.Float32)
    if cutlass.const_expr(chunked and not first_chunk):
        load_atom = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), cutlass.Float32)
        load_c = cute.make_tiled_copy_C(load_atom, tiled_mma).get_slice(tidx)
        cute.copy(load_atom, load_c.partition_S(gDKPad), load_c.retile(acc_k))
        cute.copy(load_atom, load_c.partition_S(gDVPad), load_c.retile(acc_v))
    else:
        acc_k.fill(0.0)
        acc_v.fill(0.0)
    tiled_mma.set(warpgroup.Field.ACCUMULATE, True)
    copy_a = g2s_a.get_slice(tidx)
    copy_b = g2s_b.get_slice(tidx)
    sDXLow = cute.local_tile(sDX, (CT, 64), (0, 0))
    sPLow = cute.local_tile(sP, (CT, 64), (0, 0))
    sDXHigh = cute.local_tile(sDX, (CT, 64), (1, 0))
    sPHigh = cute.local_tile(sP, (CT, 64), (1, 0))
    tDXLow = copy_a.partition_D(sDXLow)
    tPLow = copy_a.partition_D(sPLow)
    tDXHigh = copy_a.partition_D(sDXHigh)
    tPHigh = copy_a.partition_D(sPHigh)
    stage0 = (None, None, None, 0)
    for rt in cutlass.range(rt0, rt1, unroll=1):
        t0 = cutlass.Int32(mRowPtr[0, 0, rt])
        t1 = cutlass.Int32(mRowPtr[0, 0, rt + 1])
        tile0 = cutlass.Int32(-1)
        tile1 = cutlass.Int32(-1)
        for tile in cutlass.range(t0, t1, unroll=1):
            tc = cutlass.Int32(mCols[0, 0, tile])
            if tc == col0:
                tile0 = tile
            if tc == col1:
                tile1 = tile
        if cutlass.const_expr(chunked):
            local0 = cutlass.Int64(tile0) - cutlass.Int64(tile_base)
            local1 = cutlass.Int64(tile1) - cutlass.Int64(tile_base)
        else:
            local0 = tile0
            local1 = tile1
        if (tile0 >= 0) or (tile1 >= 0):
            a_layout = cute.make_layout((CT, 64), stride=(1, CT))
            b_layout_q = cute.make_layout((DH, 64), stride=(mQ.stride[4], mQ.stride[3]))
            b_layout_do = cute.make_layout((DH, 64), stride=(mdO.stride[4], mdO.stride[2]))
            for half in cutlass.range_constexpr(2):
                rr0 = half * 64
                i0 = rt * RT + rr0
                if tile0 >= 0:
                    dx0 = cute.domain_offset((local0, h, rr0 * CT), mDX)
                    p0 = cute.domain_offset((local0, h, rr0 * CT), mP)
                    gDX0 = cute.make_tensor(
                        cute.make_ptr(
                            cutlass.BFloat16,
                            dx0.iterator.toint(),
                            cutlass.AddressSpace.gmem,
                            assumed_align=16,
                        ),
                        a_layout,
                    )
                    gP0 = cute.make_tensor(
                        cute.make_ptr(
                            cutlass.BFloat16,
                            p0.iterator.toint(),
                            cutlass.AddressSpace.gmem,
                            assumed_align=16,
                        ),
                        a_layout,
                    )
                    cute.copy(g2s_a, copy_a.partition_S(gDX0), tDXLow)
                    cute.copy(g2s_a, copy_a.partition_S(gP0), tPLow)
                else:
                    for z in cutlass.range_constexpr(cute.size(tDXLow)):
                        tDXLow[z] = cutlass.BFloat16(0.0)
                        tPLow[z] = cutlass.BFloat16(0.0)
                if tile1 >= 0:
                    dx1 = cute.domain_offset((local1, h, rr0 * CT), mDX)
                    p1 = cute.domain_offset((local1, h, rr0 * CT), mP)
                    gDX1 = cute.make_tensor(
                        cute.make_ptr(
                            cutlass.BFloat16,
                            dx1.iterator.toint(),
                            cutlass.AddressSpace.gmem,
                            assumed_align=16,
                        ),
                        a_layout,
                    )
                    gP1 = cute.make_tensor(
                        cute.make_ptr(
                            cutlass.BFloat16,
                            p1.iterator.toint(),
                            cutlass.AddressSpace.gmem,
                            assumed_align=16,
                        ),
                        a_layout,
                    )
                    cute.copy(g2s_a, copy_a.partition_S(gDX1), tDXHigh)
                    cute.copy(g2s_a, copy_a.partition_S(gP1), tPHigh)
                else:
                    for z in cutlass.range_constexpr(cute.size(tDXHigh)):
                        tDXHigh[z] = cutlass.BFloat16(0.0)
                        tPHigh[z] = cutlass.BFloat16(0.0)
                q0 = cute.domain_offset((0, 0, h, i0, 0), mQ)
                do0 = cute.domain_offset((0, 0, i0, h, 0), mdO)
                gQ = cute.make_tensor(q0.iterator, b_layout_q)
                gDO = cute.make_tensor(do0.iterator, b_layout_do)
                cute.copy(g2s_b, copy_b.partition_S(gQ), copy_b.partition_D(sQ))
                cute.copy(g2s_b, copy_b.partition_S(gDO), copy_b.partition_D(sDO))
                cute.arch.cp_async_commit_group()
                cute.arch.cp_async_wait_group(0)
                cute.arch.sync_threads()
                warpgroup.fence()
                cute.gemm(tiled_mma, acc_k, tCrDX[stage0], tCrQ[stage0], acc_k)
                cute.gemm(tiled_mma, acc_v, tCrP[stage0], tCrDO[stage0], acc_v)
                warpgroup.commit_group()
                warpgroup.wait_group(0)
                cute.arch.sync_threads()
                if cutlass.const_expr(use_residual or use_p_residual):
                    if tile0 >= 0:
                        if cutlass.const_expr(use_residual):
                            dxr0 = cute.domain_offset((local0, h, rr0 * CT), mDXRes)
                            gDXR0 = cute.make_tensor(
                                cute.make_ptr(
                                    cutlass.BFloat16,
                                    dxr0.iterator.toint(),
                                    cutlass.AddressSpace.gmem,
                                    assumed_align=16,
                                ),
                                a_layout,
                            )
                            cute.copy(g2s_a, copy_a.partition_S(gDXR0), tDXLow)
                        if cutlass.const_expr(use_p_residual):
                            pr0 = cute.domain_offset((local0, h, rr0 * CT), mPRes)
                            gPR0 = cute.make_tensor(
                                cute.make_ptr(
                                    cutlass.BFloat16,
                                    pr0.iterator.toint(),
                                    cutlass.AddressSpace.gmem,
                                    assumed_align=16,
                                ),
                                a_layout,
                            )
                            cute.copy(g2s_a, copy_a.partition_S(gPR0), tPLow)
                    else:
                        for z in cutlass.range_constexpr(cute.size(tDXLow)):
                            if cutlass.const_expr(use_residual):
                                tDXLow[z] = cutlass.BFloat16(0.0)
                            if cutlass.const_expr(use_p_residual):
                                tPLow[z] = cutlass.BFloat16(0.0)
                    if tile1 >= 0:
                        if cutlass.const_expr(use_residual):
                            dxr1 = cute.domain_offset((local1, h, rr0 * CT), mDXRes)
                            gDXR1 = cute.make_tensor(
                                cute.make_ptr(
                                    cutlass.BFloat16,
                                    dxr1.iterator.toint(),
                                    cutlass.AddressSpace.gmem,
                                    assumed_align=16,
                                ),
                                a_layout,
                            )
                            cute.copy(g2s_a, copy_a.partition_S(gDXR1), tDXHigh)
                        if cutlass.const_expr(use_p_residual):
                            pr1 = cute.domain_offset((local1, h, rr0 * CT), mPRes)
                            gPR1 = cute.make_tensor(
                                cute.make_ptr(
                                    cutlass.BFloat16,
                                    pr1.iterator.toint(),
                                    cutlass.AddressSpace.gmem,
                                    assumed_align=16,
                                ),
                                a_layout,
                            )
                            cute.copy(g2s_a, copy_a.partition_S(gPR1), tPHigh)
                    else:
                        for z in cutlass.range_constexpr(cute.size(tDXHigh)):
                            if cutlass.const_expr(use_residual):
                                tDXHigh[z] = cutlass.BFloat16(0.0)
                            if cutlass.const_expr(use_p_residual):
                                tPHigh[z] = cutlass.BFloat16(0.0)
                    cute.arch.cp_async_commit_group()
                    cute.arch.cp_async_wait_group(0)
                    cute.arch.sync_threads()
                    warpgroup.fence()
                    if cutlass.const_expr(use_residual):
                        cute.gemm(tiled_mma, acc_k, tCrDX[stage0], tCrQ[stage0], acc_k)
                    if cutlass.const_expr(use_p_residual):
                        cute.gemm(tiled_mma, acc_v, tCrP[stage0], tCrDO[stage0], acc_v)
                    warpgroup.commit_group()
                    warpgroup.wait_group(0)
                    cute.arch.sync_threads()
                    if cutlass.const_expr(use_third) and tile0 >= 0:
                        dxr20 = cute.domain_offset((local0, h, rr0 * CT), mDXRes2)
                        gDXR20 = cute.make_tensor(
                            cute.make_ptr(
                                cutlass.BFloat16,
                                dxr20.iterator.toint(),
                                cutlass.AddressSpace.gmem,
                                assumed_align=16,
                            ),
                            a_layout,
                        )
                        cute.copy(g2s_a, copy_a.partition_S(gDXR20), tDXLow)
                        if cutlass.const_expr(use_p_third):
                            pr20 = cute.domain_offset((local0, h, rr0 * CT), mPRes2)
                            gPR20 = cute.make_tensor(
                                cute.make_ptr(
                                    cutlass.BFloat16,
                                    pr20.iterator.toint(),
                                    cutlass.AddressSpace.gmem,
                                    assumed_align=16,
                                ),
                                a_layout,
                            )
                            cute.copy(g2s_a, copy_a.partition_S(gPR20), tPLow)
                    elif cutlass.const_expr(use_third):
                        for z in cutlass.range_constexpr(cute.size(tDXLow)):
                            tDXLow[z] = cutlass.BFloat16(0.0)
                            if cutlass.const_expr(use_p_third):
                                tPLow[z] = cutlass.BFloat16(0.0)
                    if cutlass.const_expr(use_third) and tile1 >= 0:
                        dxr21 = cute.domain_offset((local1, h, rr0 * CT), mDXRes2)
                        gDXR21 = cute.make_tensor(
                            cute.make_ptr(
                                cutlass.BFloat16,
                                dxr21.iterator.toint(),
                                cutlass.AddressSpace.gmem,
                                assumed_align=16,
                            ),
                            a_layout,
                        )
                        cute.copy(g2s_a, copy_a.partition_S(gDXR21), tDXHigh)
                        if cutlass.const_expr(use_p_third):
                            pr21 = cute.domain_offset((local1, h, rr0 * CT), mPRes2)
                            gPR21 = cute.make_tensor(
                                cute.make_ptr(
                                    cutlass.BFloat16,
                                    pr21.iterator.toint(),
                                    cutlass.AddressSpace.gmem,
                                    assumed_align=16,
                                ),
                                a_layout,
                            )
                            cute.copy(g2s_a, copy_a.partition_S(gPR21), tPHigh)
                    elif cutlass.const_expr(use_third):
                        for z in cutlass.range_constexpr(cute.size(tDXHigh)):
                            tDXHigh[z] = cutlass.BFloat16(0.0)
                            if cutlass.const_expr(use_p_third):
                                tPHigh[z] = cutlass.BFloat16(0.0)
                    if cutlass.const_expr(use_third):
                        cute.arch.cp_async_commit_group()
                        cute.arch.cp_async_wait_group(0)
                        cute.arch.sync_threads()
                        warpgroup.fence()
                        cute.gemm(tiled_mma, acc_k, tCrDX[stage0], tCrQ[stage0], acc_k)
                        if cutlass.const_expr(use_p_third):
                            cute.gemm(tiled_mma, acc_v, tCrP[stage0], tCrDO[stage0], acc_v)
                        warpgroup.commit_group()
                        warpgroup.wait_group(0)
                        cute.arch.sync_threads()
    if cutlass.const_expr(chunked):
        pad_dtype = cutlass.Float32
    else:
        pad_dtype = cutlass.BFloat16
    copy_atom_c = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), pad_dtype)
    tiled_copy_c = cute.make_tiled_copy_C(copy_atom_c, tiled_mma)
    thread_copy_c = tiled_copy_c.get_slice(tidx)
    acc_k_src = thread_copy_c.retile(acc_k)
    acc_v_src = thread_copy_c.retile(acc_v)
    dk_dst = thread_copy_c.partition_D(gDKPad)
    dv_dst = thread_copy_c.partition_D(gDVPad)
    out_k = cute.make_rmem_tensor_like(acc_k_src, pad_dtype)
    out_v = cute.make_rmem_tensor_like(acc_v_src, pad_dtype)
    out_k.store(acc_k_src.load().to(pad_dtype))
    out_v.store(acc_v_src.load().to(pad_dtype))
    cute.copy(copy_atom_c, out_k, dk_dst)
    cute.copy(copy_atom_c, out_v, dv_dst)


@cute.kernel
def _compact_dkv_kernel(
    mDKPad: cute.Tensor,
    mDVPad: cute.Tensor,
    mDK: cute.Tensor,
    mDV: cute.Tensor,
    n: cutlass.Constexpr[int],
    chunked: cutlass.Constexpr[bool],
):
    """Unpack adjacent 32-row column tiles to strided DPS outputs."""
    tx, _, _ = cute.arch.thread_idx()
    bx, _, _ = cute.arch.block_idx()
    linear = bx * THREADS + tx
    total = HD * n * DH
    if linear < total:
        d = linear % DH
        rem = linear // DH
        j = rem % n
        h = rem // n
        ct = j // CT
        cc = j - ct * CT
        group = ct // 2
        packed_row = (ct % 2) * CT + cc
        if cutlass.const_expr(chunked):
            mDK[0, 0, h, j, d] = cutlass.BFloat16(mDKPad[group, h, packed_row, d])
            mDV[0, 0, h, j, d] = cutlass.BFloat16(mDVPad[group, h, packed_row, d])
        else:
            mDK[0, 0, h, j, d] = mDKPad[group, h, packed_row, d]
            mDV[0, 0, h, j, d] = mDVPad[group, h, packed_row, d]


@cute.jit
def _launch_large(
    mQ: cute.Tensor,
    mK: cute.Tensor,
    mV: cute.Tensor,
    mO: cute.Tensor,
    mLSE: cute.Tensor,
    mdO: cute.Tensor,
    mRowPtr: cute.Tensor,
    mCols: cute.Tensor,
    mLB: cute.Tensor,
    mOff: cute.Tensor,
    mPair: cute.Tensor,
    mEntT: cute.Tensor,
    mEntB: cute.Tensor,
    mCounts: cute.Tensor,
    mP: cute.Tensor,
    mPRes: cute.Tensor,
    mPRes2: cute.Tensor,
    mDX: cute.Tensor,
    mDXRes: cute.Tensor,
    mDXRes2: cute.Tensor,
    mD: cute.Tensor,
    mTileRow: cute.Tensor,
    mPairBegin: cute.Tensor,
    mPairEnd: cute.Tensor,
    mDKPad: cute.Tensor,
    mDVPad: cute.Tensor,
    mDQ: cute.Tensor,
    mDK: cute.Tensor,
    mDV: cute.Tensor,
    mDlb: cute.Tensor,
    mDentT: cute.Tensor,
    mDentB: cute.Tensor,
    softmax_scale: cutlass.Float32,
    stream: cuda.CUstream,
):
    n = mQ.shape[3]
    capt = mLB.shape[2]
    cape = mEntT.shape[2]
    nrt = n // RT
    n // CT
    chunked = cutlass.const_expr(n > 4096)
    chunk_rts = cutlass.const_expr(8 if chunked else nrt)
    chunks = cutlass.const_expr((nrt + chunk_rts - 1) // chunk_rts)
    work_tiles = mP.shape[0]
    use_residual = cutlass.const_expr((mQ.stride[3] != DH) or (n >= 4096))
    use_p_residual = cutlass.const_expr(n >= 4096)
    use_p_third = cutlass.const_expr(n >= 4096)
    use_third = cutlass.const_expr(n >= 4096)
    _zero_entries(mDentT, mDentB, cape).launch(
        grid=[(cape + THREADS - 1) // THREADS, 1, 1], block=[THREADS, 1, 1], stream=stream
    )
    _drow_kernel(mO, mdO, mD, n).launch(
        grid=[(HD * n + THREADS - 1) // THREADS, 1, 1], block=[THREADS, 1, 1], stream=stream
    )
    if cutlass.const_expr(chunked):
        _zero_dlb(mDlb, capt).launch(
            grid=[(capt * PAIR + THREADS - 1) // THREADS, 1, 1],
            block=[THREADS, 1, 1],
            stream=stream,
        )
    mma_tiler = (64, CT, DH)
    tiled_mma = sm90_utils.make_trivial_tiled_mma(
        cutlass.BFloat16,
        cutlass.BFloat16,
        cute.nvgpu.OperandMajorMode.K,
        cute.nvgpu.OperandMajorMode.K,
        cutlass.Float32,
        (1, 1, 1),
        tiler_mn=(64, CT),
    )
    sA_layout = sm90_utils.make_smem_layout_a(LayoutEnum.ROW_MAJOR, mma_tiler, cutlass.BFloat16, 1)
    sB_layout = sm90_utils.make_smem_layout_b(LayoutEnum.ROW_MAJOR, mma_tiler, cutlass.BFloat16, 1)
    g2s_atom = cute.make_copy_atom(
        cpasync.CopyG2SOp(),
        cutlass.BFloat16,
        num_bits_per_copy=128,
    )
    g2s_thread_layout = cute.make_ordered_layout((8, 16), order=(1, 0))
    g2s_value_layout = cute.make_layout((1, 8))
    g2s_a = cute.make_tiled_copy_tv(g2s_atom, g2s_thread_layout, g2s_value_layout)
    g2s_b = cute.make_tiled_copy_tv(g2s_atom, g2s_thread_layout, g2s_value_layout)

    @cute.struct
    class FusedPairScoreStorage:
        sQ: cute.struct.Align[cute.struct.MemRange[cutlass.BFloat16, cute.cosize(sA_layout)], 1024]
        sDO: cute.struct.Align[cute.struct.MemRange[cutlass.BFloat16, cute.cosize(sA_layout)], 1024]
        sK: cute.struct.Align[cute.struct.MemRange[cutlass.BFloat16, cute.cosize(sB_layout)], 1024]
        sV: cute.struct.Align[cute.struct.MemRange[cutlass.BFloat16, cute.cosize(sB_layout)], 1024]
        sScore: cute.struct.Align[cute.struct.MemRange[cutlass.Float32, 64 * CT], 128]
        sDP: cute.struct.Align[cute.struct.MemRange[cutlass.Float32, 64 * CT], 128]

    dq_mma_tiler = (64, DH, CT)
    dq_tiled_mma = sm90_utils.make_trivial_tiled_mma(
        cutlass.BFloat16,
        cutlass.BFloat16,
        cute.nvgpu.OperandMajorMode.K,
        cute.nvgpu.OperandMajorMode.MN,
        cutlass.Float32,
        (1, 1, 1),
        tiler_mn=(64, DH),
    )
    dq_sA_layout = sm90_utils.make_smem_layout_a(
        LayoutEnum.ROW_MAJOR, dq_mma_tiler, cutlass.BFloat16, 1
    )
    dq_sB_layout = sm90_utils.make_smem_layout_b(
        LayoutEnum.COL_MAJOR, dq_mma_tiler, cutlass.BFloat16, 1
    )
    dq_g2s_atom = cute.make_copy_atom(cpasync.CopyG2SOp(), cutlass.BFloat16, num_bits_per_copy=128)
    dq_a_thr = cute.make_ordered_layout((32, 4), order=(1, 0))
    dq_a_val = cute.make_layout((1, 8))
    dq_g2s_a = cute.make_tiled_copy_tv(dq_g2s_atom, dq_a_thr, dq_a_val)
    dq_b_thr = cute.make_ordered_layout((16, 8), order=(0, 1))
    dq_b_val = cute.make_layout((8, 1))
    dq_g2s_b = cute.make_tiled_copy_tv(dq_g2s_atom, dq_b_thr, dq_b_val)

    @cute.struct
    class DQStorage:
        sDX: cute.struct.Align[
            cute.struct.MemRange[cutlass.BFloat16, cute.cosize(dq_sA_layout)], 1024
        ]
        sK: cute.struct.Align[
            cute.struct.MemRange[cutlass.BFloat16, cute.cosize(dq_sB_layout)], 1024
        ]

    dkv_tiler = (64, DH, 64)
    dkv_mma = sm90_utils.make_trivial_tiled_mma(
        cutlass.BFloat16,
        cutlass.BFloat16,
        cute.nvgpu.OperandMajorMode.MN,
        cute.nvgpu.OperandMajorMode.MN,
        cutlass.Float32,
        (1, 1, 1),
        tiler_mn=(64, DH),
    )
    dkv_sA_layout = sm90_utils.make_smem_layout_a(
        LayoutEnum.COL_MAJOR, dkv_tiler, cutlass.BFloat16, 1
    )
    dkv_sB_layout = sm90_utils.make_smem_layout_b(
        LayoutEnum.COL_MAJOR, dkv_tiler, cutlass.BFloat16, 1
    )
    dkv_copy_atom = cute.make_copy_atom(
        cpasync.CopyG2SOp(), cutlass.BFloat16, num_bits_per_copy=128
    )
    dkv_g2s_a = cute.make_tiled_copy_tv(
        dkv_copy_atom,
        cute.make_layout((4, 32), stride=(32, 1)),
        cute.make_layout((8, 2), stride=(1, 8)),
    )
    dkv_g2s_b = cute.make_tiled_copy_tv(
        dkv_copy_atom,
        cute.make_layout((16, 8), stride=(8, 1)),
        cute.make_layout((8, 8), stride=(1, 8)),
    )

    @cute.struct
    class DKVStorage:
        sDX: cute.struct.Align[
            cute.struct.MemRange[cutlass.BFloat16, cute.cosize(dkv_sA_layout)], 1024
        ]
        sP: cute.struct.Align[
            cute.struct.MemRange[cutlass.BFloat16, cute.cosize(dkv_sA_layout)], 1024
        ]
        sQ: cute.struct.Align[
            cute.struct.MemRange[cutlass.BFloat16, cute.cosize(dkv_sB_layout)], 1024
        ]
        sDO: cute.struct.Align[
            cute.struct.MemRange[cutlass.BFloat16, cute.cosize(dkv_sB_layout)], 1024
        ]

    for chunk in cutlass.range_constexpr(chunks):
        rt0 = chunk * chunk_rts
        rt1 = min(rt0 + chunk_rts, nrt)
        _build_pair_index_kernel(
            mRowPtr,
            mOff,
            mPair,
            mTileRow,
            mPairBegin,
            mPairEnd,
            n,
            work_tiles,
            rt0,
            rt1,
            chunked,
        ).launch(
            grid=[work_tiles, 1, 1],
            block=[THREADS, 1, 1],
            stream=stream,
        )
        _fused_pair_score_kernel(
            mQ,
            mK,
            mV,
            mLSE,
            mdO,
            mRowPtr,
            mCols,
            mLB,
            mOff,
            mPair,
            mEntT,
            mEntB,
            mCounts,
            mTileRow,
            mPairBegin,
            mPairEnd,
            mD,
            mP,
            mPRes,
            mPRes2,
            mDX,
            mDXRes,
            mDXRes2,
            mDlb,
            mDentT,
            mDentB,
            tiled_mma,
            g2s_a,
            g2s_b,
            sA_layout,
            sB_layout,
            FusedPairScoreStorage,
            softmax_scale,
            n,
            work_tiles,
            rt0,
            rt1,
            chunked,
            use_residual,
            use_p_residual,
            use_p_third,
            use_third,
        ).launch(
            grid=[work_tiles * 2, 1, 1],
            block=[THREADS, 1, 1],
            smem=FusedPairScoreStorage.size_in_bytes(),
            stream=stream,
            min_blocks_per_mp=1,
        )
        _dq_wgmma_kernel(
            mK,
            mRowPtr,
            mCols,
            mDX,
            mDXRes,
            mDXRes2,
            mDQ,
            dq_tiled_mma,
            dq_g2s_a,
            dq_g2s_b,
            dq_sA_layout,
            dq_sB_layout,
            DQStorage,
            n,
            rt0,
            chunked,
            use_residual,
            use_third,
        ).launch(
            grid=[(rt1 - rt0) * HD * 2, 1, 1],
            block=[THREADS, 1, 1],
            smem=DQStorage.size_in_bytes(),
            stream=stream,
            min_blocks_per_mp=1,
        )
        _dkv_wgmma_kernel(
            mQ,
            mdO,
            mRowPtr,
            mCols,
            mP,
            mPRes,
            mPRes2,
            mDX,
            mDXRes,
            mDXRes2,
            mDKPad,
            mDVPad,
            dkv_mma,
            dkv_g2s_a,
            dkv_g2s_b,
            dkv_sA_layout,
            dkv_sB_layout,
            DKVStorage,
            n,
            rt0,
            rt1,
            chunk == 0,
            chunked,
            use_residual,
            use_p_residual,
            use_p_third,
            use_third,
        ).launch(
            grid=[(n // (2 * CT)) * HD, 1, 1],
            block=[THREADS, 1, 1],
            smem=DKVStorage.size_in_bytes(),
            stream=stream,
            min_blocks_per_mp=1,
        )
    _compact_dkv_kernel(mDKPad, mDVPad, mDK, mDV, n, chunked).launch(
        grid=[(HD * n * DH + THREADS - 1) // THREADS, 1, 1],
        block=[THREADS, 1, 1],
        stream=stream,
    )


def _cute_tensor(t):
    return from_dlpack(t, assumed_align=16)


@torch.no_grad()
def run(
    q,
    k,
    v,
    o,
    lse,
    do,
    pos,
    cell,
    amask,
    sid,
    params,
    tile_rowptr,
    tile_cols,
    pt_rowptr,
    pt_cols,
    pt_lb,
    pt_off,
    pt_pair,
    pt_t,
    pt_b,
    pt_counts,
    scale,
    delta,
    periodic,
    layout,
    state,
    dq,
    dk,
    dv,
    dlb,
    dent_t,
    dent_b,
):
    if not (q.shape[0] == q.shape[1] == 1):
        raise ValueError()
    if not (q.shape[2] == HD and q.shape[4] == DH):
        raise ValueError()
    if not (q.shape[3] > 4096 and q.shape[3] % RT == 0):
        raise ValueError()
    (
        p,
        p_res,
        p_res2,
        dx,
        dx_res,
        dx_res2,
        drow,
        tile_row,
        pair_begin,
        pair_end,
        dk_pad,
        dv_pad,
    ) = state
    used = (
        q,
        k,
        v,
        o,
        lse,
        do,
        pt_rowptr,
        pt_cols,
        pt_lb,
        pt_off,
        pt_pair,
        pt_t,
        pt_b,
        pt_counts,
        p,
        p_res,
        p_res2,
        dx,
        dx_res,
        dx_res2,
        drow,
        tile_row,
        pair_begin,
        pair_end,
        dk_pad,
        dv_pad,
        dq,
        dk,
        dv,
        dlb,
        dent_t,
        dent_b,
    )
    cute_args = tuple(_cute_tensor(t) for t in used)
    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    key = (
        tuple(q.shape),
        tuple(q.stride()),
        tuple(k.stride()),
        tuple(v.stride()),
        tuple(o.stride()),
        tuple(lse.stride()),
        tuple(do.stride()),
        tuple(dq.stride()),
        tuple(dk.stride()),
        tuple(dv.stride()),
        int(pt_lb.shape[2]),
        int(pt_t.shape[2]),
    )
    compiled = _compile_cache.get(key)
    if compiled is None:
        compiled = cute.compile(
            _launch_large,
            *cute_args,
            cutlass.Float32(scale),
            stream,
            options="--enable-tvm-ffi",
        )
        _compile_cache[key] = compiled
    compiled(*used, scale, stream)
