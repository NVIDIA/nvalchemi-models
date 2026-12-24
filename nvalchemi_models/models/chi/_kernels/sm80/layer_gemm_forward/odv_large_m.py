# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import math

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
import torch
from cutlass import BFloat16, Float32, const_expr
from cutlass.cute.nvgpu import cpasync, warp
from cutlass.cute.nvgpu.warpgroup import SmemLayoutAtomKind, make_smem_layout_atom
from cutlass.cute.runtime import from_dlpack

SHORT_ACCUM = True

_compiled = {}


@cute.kernel
def _kernel(
    mA: cute.Tensor,
    mB: cute.Tensor,
    mA2: cute.Tensor,
    mB2: cute.Tensor,
    mY: cute.Tensor,
    BM: cutlass.Constexpr,
    BN: cutlass.Constexpr,
    BK: cutlass.Constexpr,
    WM: cutlass.Constexpr,
    WN: cutlass.Constexpr,
    WK: cutlass.Constexpr,
    STAGES: cutlass.Constexpr,
    K: cutlass.Constexpr,
    K2: cutlass.Constexpr,
    SHORT: cutlass.Constexpr,
    GM: cutlass.Constexpr,
):
    NT = 32 * WM * WN * WK
    KT = K // BK
    CHUNK_TILES = max(1, 256 // BK)
    PERIOD = math.lcm(STAGES, CHUNK_TILES)
    BULK_TILES = ((KT - STAGES + 1) // PERIOD) * PERIOD
    TKT = (K2 + BK - 1) // BK
    tidx, _, _ = cute.arch.thread_idx()
    lm, nt, mg = cute.arch.block_idx()
    mt = mg * GM + lm

    atom_l = make_smem_layout_atom(SmemLayoutAtomKind.K_SW128, BFloat16)
    sAl = cute.tile_to_shape(atom_l, (BM, BK, STAGES), order=(0, 1, 2))
    sBl = cute.tile_to_shape(atom_l, (BN, BK, STAGES), order=(0, 1, 2))

    @cute.struct
    class SharedAB:
        a: cute.struct.Align[cute.struct.MemRange[BFloat16, cute.cosize(sAl.outer)], 128]
        b: cute.struct.Align[cute.struct.MemRange[BFloat16, cute.cosize(sBl.outer)], 128]

    alloc = utils.SmemAllocator()
    storage = alloc.allocate(SharedAB.size_in_bytes(), byte_alignment=128)
    sA = SharedAB(storage).a.get_tensor(sAl.outer, swizzle=sAl.inner)
    sB = SharedAB(storage).b.get_tensor(sBl.outer, swizzle=sBl.inner)

    gA = cute.local_tile(mA, (BM, BK), (mt, None))
    gB = cute.local_tile(mB, (BN, BK), (nt, None))
    atom_g2s = cute.make_copy_atom(
        cpasync.CopyG2SOp(cache_mode=cpasync.LoadCacheMode.GLOBAL), BFloat16, num_bits_per_copy=128
    )
    CH = BK // 8
    ATHR = min(NT, BM * CH)
    cpA = cute.make_tiled_copy_tv(
        atom_g2s, cute.make_layout((ATHR // CH, CH), stride=(CH, 1)), cute.make_layout((1, 8))
    )
    cpB = cute.make_tiled_copy_tv(
        atom_g2s, cute.make_layout((NT // CH, CH), stride=(CH, 1)), cute.make_layout((1, 8))
    )
    thA = cpA.get_slice(tidx % ATHR)
    thB = cpB.get_slice(tidx)
    tAgA = thA.partition_S(gA)
    tAsA = thA.partition_D(sA)
    tBgB = thB.partition_S(gB)
    tBsB = thB.partition_D(sB)
    mma = cute.make_tiled_mma(
        warp.MmaF16BF16Op(BFloat16, Float32, (16, 8, 16)),
        cute.make_layout((WM, WN, WK)),
        permutation_mnk=(WM * 16, WN * 16, WK * 16),
    )
    thr = mma.get_slice(tidx)
    tCsA = thr.partition_A(sA)
    tCsB = thr.partition_B(sB)
    MMA_K = cute.size(tCsA, mode=[2])
    RING = 2 if MMA_K > 1 else 1
    CROSS = MMA_K >= 2 and MMA_K % 2 == 0
    rA = cute.make_rmem_tensor((tCsA.shape[0], tCsA.shape[1], RING), BFloat16)
    rB = cute.make_rmem_tensor((tCsB.shape[0], tCsB.shape[1], RING), BFloat16)
    ld = cute.make_copy_atom(warp.LdMatrix8x8x16bOp(False, 4), BFloat16)
    cpAs = cute.make_tiled_copy_A(ld, mma)
    cpBs = cute.make_tiled_copy_B(ld, mma)
    sAv = cpAs.get_slice(tidx).partition_S(sA)
    sBv = cpBs.get_slice(tidx).partition_S(sB)
    rAv = cpAs.get_slice(tidx).retile(rA)
    rBv = cpBs.get_slice(tidx).retile(rB)
    cC = thr.partition_C(cute.make_identity_tensor((BM, BN)))
    acc = cute.make_rmem_tensor(cC.shape, Float32)
    acc.fill(0.0)
    chunk = cute.make_rmem_tensor(cC.shape, Float32)

    for s in cutlass.range_constexpr(STAGES - 1):
        if tidx < ATHR:
            cute.copy(cpA, tAgA[None, None, None, s], tAsA[None, None, None, s])
        cute.copy(cpB, tBgB[None, None, None, s], tBsB[None, None, None, s])
        cute.arch.cp_async_commit_group()

    if const_expr(CROSS):
        cute.arch.cp_async_wait_group(STAGES - 2)
        cute.arch.sync_threads()
        cute.copy(cpAs, sAv[None, None, 0, 0], rAv[None, None, 0])
        cute.copy(cpBs, sBv[None, None, 0, 0], rBv[None, None, 0])

    for it in cutlass.range(BULK_TILES // PERIOD, unroll=1):
        for span in cutlass.range_constexpr(PERIOD // CHUNK_TILES):
            chunk.fill(0.0)
            for part in cutlass.range_constexpr(CHUNK_TILES):
                j = span * CHUNK_TILES + part
                u = j % STAGES
                t = it * PERIOD + j
                if const_expr(not CROSS):
                    cute.arch.cp_async_wait_group(STAGES - 2)
                    cute.arch.sync_threads()
                    cute.copy(cpAs, sAv[None, None, 0, u], rAv[None, None, 0])
                    cute.copy(cpBs, sBv[None, None, 0, u], rBv[None, None, 0])
                if const_expr(not CROSS):
                    future = t + STAGES - 1
                    if tidx < ATHR:
                        cute.copy(
                            cpA,
                            tAgA[None, None, None, future],
                            tAsA[None, None, None, (u + STAGES - 1) % STAGES],
                        )
                    cute.copy(
                        cpB,
                        tBgB[None, None, None, future],
                        tBsB[None, None, None, (u + STAGES - 1) % STAGES],
                    )
                    cute.arch.cp_async_commit_group()
                for kb in cutlass.range_constexpr(MMA_K):
                    if const_expr(kb + 1 < MMA_K):
                        cute.copy(
                            cpAs, sAv[None, None, kb + 1, u], rAv[None, None, (kb + 1) % RING]
                        )
                        cute.copy(
                            cpBs, sBv[None, None, kb + 1, u], rBv[None, None, (kb + 1) % RING]
                        )
                    elif const_expr(CROSS):
                        cute.arch.cp_async_wait_group(STAGES - 2)
                        cute.arch.sync_threads()
                        cute.copy(cpAs, sAv[None, None, 0, (u + 1) % STAGES], rAv[None, None, 0])
                        cute.copy(cpBs, sBv[None, None, 0, (u + 1) % STAGES], rBv[None, None, 0])
                    cute.gemm(
                        mma, chunk, rA[None, None, kb % RING], rB[None, None, kb % RING], chunk
                    )
                    if const_expr(CROSS and kb == 0):
                        future = t + STAGES - 1
                        if tidx < ATHR:
                            cute.copy(
                                cpA,
                                tAgA[None, None, None, future],
                                tAsA[None, None, None, (u + STAGES - 1) % STAGES],
                            )
                        cute.copy(
                            cpB,
                            tBgB[None, None, None, future],
                            tBsB[None, None, None, (u + STAGES - 1) % STAGES],
                        )
                        cute.arch.cp_async_commit_group()
            acc.store(acc.load() + chunk.load())

    gB2 = cute.local_tile(mB2, (BN, BK), (nt, None))
    tB2g = thB.partition_S(gB2)
    b_chunk = (tidx % CH) * 8
    for span in cutlass.range_constexpr((KT - BULK_TILES) // CHUNK_TILES):
        chunk.fill(0.0)
        for part in cutlass.range_constexpr(CHUNK_TILES):
            pt = BULK_TILES + span * CHUNK_TILES + part
            pu = pt % STAGES
            if const_expr(not CROSS):
                cute.arch.cp_async_wait_group(STAGES - 2)
                cute.arch.sync_threads()
                cute.copy(cpAs, sAv[None, None, 0, pu], rAv[None, None, 0])
                cute.copy(cpBs, sBv[None, None, 0, pu], rBv[None, None, 0])
            pfuture = pt + STAGES - 1
            if const_expr(pfuture < KT):
                if tidx < ATHR:
                    cute.copy(
                        cpA,
                        tAgA[None, None, None, pfuture],
                        tAsA[None, None, None, (pu + STAGES - 1) % STAGES],
                    )
                cute.copy(
                    cpB,
                    tBgB[None, None, None, pfuture],
                    tBsB[None, None, None, (pu + STAGES - 1) % STAGES],
                )
            else:
                tail_future = pfuture - KT
                if const_expr(tail_future < TKT):
                    if tail_future * BK + b_chunk < K2:
                        cute.copy(
                            cpB,
                            tB2g[None, None, None, tail_future],
                            tBsB[None, None, None, (pu + STAGES - 1) % STAGES],
                        )
                    for p in cutlass.range_constexpr((BM * CH + NT - 1) // NT):
                        idx = tidx + p * NT
                        row = idx // CH
                        col = (idx % CH) * 8
                        gk = tail_future * BK + col
                        if idx < BM * CH and gk < K2:
                            src = cute.make_tensor(
                                (mA2.iterator + (mt * BM + row) * mA2.layout.stride[0] + gk).align(
                                    16
                                ),
                                cute.make_layout((1, 8)),
                            )
                            frag = cute.make_rmem_tensor((1, 8), BFloat16)
                            frag.store(src.load().to(BFloat16))
                            dst = cute.local_tile(
                                sA[None, None, (pu + STAGES - 1) % STAGES], (1, 8), (row, col // 8)
                            )
                            cute.autovec_copy(frag, dst)
            cute.arch.cp_async_commit_group()
            for kb in cutlass.range_constexpr(MMA_K):
                if const_expr(kb + 1 < MMA_K):
                    cute.copy(cpAs, sAv[None, None, kb + 1, pu], rAv[None, None, (kb + 1) % RING])
                    cute.copy(cpBs, sBv[None, None, kb + 1, pu], rBv[None, None, (kb + 1) % RING])
                elif const_expr(CROSS):
                    if const_expr(pt + 1 < KT):
                        cute.arch.cp_async_wait_group(STAGES - 2)
                        cute.arch.sync_threads()
                        cute.copy(cpAs, sAv[None, None, 0, (pu + 1) % STAGES], rAv[None, None, 0])
                        cute.copy(cpBs, sBv[None, None, 0, (pu + 1) % STAGES], rBv[None, None, 0])
                cute.gemm(mma, chunk, rA[None, None, kb % RING], rB[None, None, kb % RING], chunk)
        acc.store(acc.load() + chunk.load())

    chunk.fill(0.0)
    for tt in cutlass.range_constexpr(TKT):
        stage = (KT + tt) % STAGES
        cute.arch.cp_async_wait_group(STAGES - 2)
        cute.arch.sync_threads()
        tf = tt + STAGES - 1
        if const_expr(tf < TKT):
            future_stage = (KT + tf) % STAGES
            if tf * BK + b_chunk < K2:
                cute.copy(cpB, tB2g[None, None, None, tf], tBsB[None, None, None, future_stage])
            for p in cutlass.range_constexpr((BM * CH + NT - 1) // NT):
                idx = tidx + p * NT
                row = idx // CH
                col = (idx % CH) * 8
                gk = tf * BK + col
                if idx < BM * CH and gk < K2:
                    src = cute.make_tensor(
                        (mA2.iterator + (mt * BM + row) * mA2.layout.stride[0] + gk).align(16),
                        cute.make_layout((1, 8)),
                    )
                    frag = cute.make_rmem_tensor((1, 8), BFloat16)
                    frag.store(src.load().to(BFloat16))
                    dst = cute.local_tile(sA[None, None, future_stage], (1, 8), (row, col // 8))
                    cute.autovec_copy(frag, dst)
        cute.arch.cp_async_commit_group()
        for kb in cutlass.range_constexpr(min(BK, K2 - tt * BK) // 16):
            cute.copy(cpAs, sAv[None, None, kb, stage], rAv[None, None, kb % RING])
            cute.copy(cpBs, sBv[None, None, kb, stage], rBv[None, None, kb % RING])
            cute.gemm(mma, chunk, rA[None, None, kb % RING], rB[None, None, kb % RING], chunk)
    cute.arch.cp_async_wait_group(0)
    acc.store(acc.load() + chunk.load())
    gY = cute.local_tile(mY, (BM, BN), (mt, nt))
    cute.autovec_copy(acc, thr.partition_C(gY))


@cute.jit
def _host(
    a,
    b,
    a2,
    b2,
    y,
    stream: cuda.CUstream,
    BM: cutlass.Constexpr,
    BN: cutlass.Constexpr,
    BK: cutlass.Constexpr,
    WM: cutlass.Constexpr,
    WN: cutlass.Constexpr,
    WK: cutlass.Constexpr,
    STAGES: cutlass.Constexpr,
    K: cutlass.Constexpr,
    K2: cutlass.Constexpr,
    SHORT: cutlass.Constexpr,
    GM: cutlass.Constexpr,
):
    _kernel(a, b, a2, b2, y, BM, BN, BK, WM, WN, WK, STAGES, K, K2, SHORT, GM).launch(
        grid=(GM, b.shape[0] // BN, a.shape[0] // BM // GM),
        block=(WM * WN * WK * 32, 1, 1),
        stream=stream,
        min_blocks_per_mp=1,
    )


from odv_planning import (  # noqa: E402
    _plan,  # noqa: E402
    _tile_cost,  # noqa: E402
)


def run_o_dv(o, dmom, w_o, w_dv, y, *, pdl=False):
    if any(t.dim() != 2 for t in (o, dmom, w_o, w_dv, y)):
        raise ValueError("o_dv operands must be matrices")
    m, k = o.shape
    n, kw = w_o.shape
    k2 = w_dv.shape[1]
    if not (
        o.dtype == torch.bfloat16
        and w_o.dtype == torch.bfloat16
        and dmom.dtype == torch.float32
        and w_dv.dtype == torch.bfloat16
        and y.dtype == torch.float32
    ):
        raise ValueError("o_dv operand dtypes")
    if not (
        16 <= m <= 131072
        and m % 16 == 0
        and 512 <= k <= 4096
        and k % 512 == 0
        and kw == k
        and 128 <= n <= 32768
        and n % 128 == 0
        and k2 in (96, 192, 288, 384)
        and k // 128 in (k2 // 24, 2 * (k2 // 24))
    ):
        raise ValueError("o_dv geometry outside contract")
    if dmom.shape != (m, k2) or w_dv.shape != (n, k2) or y.shape != (m, n):
        raise ValueError("o_dv operand shapes")
    if max(m * k, m * k2, m * n) > 2**31:
        raise ValueError("o_dv activation-side element limit")
    tensors = o, w_o, dmom, w_dv, y
    if any(t.stride(1) != 1 or t.stride(0) * t.element_size() % 16 for t in tensors):
        raise ValueError("o_dv requires contiguous columns and 16-byte-aligned rows")
    bm, bn, bk, wm, wn, wk, stages = _plan(m, n, k, k2)
    cfg = (bm, bn, 128, wm, wn, wk, max(2, stages // 2))
    narrow_waves = ((m // bm) * (n // bn) + 107) // 108
    wide_waves = ((m // 128) * (n // 128) + 107) // 108
    if m >= 256 and m % 128 == 0 and wk == 1 and 1.6 * wide_waves < narrow_waves:
        cfg = (128, 128, 64, 4, 2, 1, 4)
        bm = 128
    bm0, bn0, bk0, wm0, wn0, wk0, stages0 = cfg
    if m % 96 == 0 and wk0 == 1:
        current_cost = _tile_cost(m, n, k, k2, bm0, bn0, wk0)
        middle_cost = _tile_cost(m, n, k, k2, 96, 128, 1)
        if middle_cost < current_cost:
            cfg = (96, 128, 64, 2, 4, 1, 4)
            bm = 96
    if not (m >= 384 and k >= 2048 and cfg[5] == 1):
        pass
        return odv_warp_k_router.run_o_dv(o, dmom, w_o, w_dv, y, pdl=pdl)
    current_ctas = (m // cfg[0]) * (n // cfg[1])
    middle_ctas = (m // 96) * (n // 64)
    if m % 96 == 0 and current_ctas < middle_ctas <= 108 and cfg[0] == 64 and cfg[1] == 128:
        cfg = (96, 64, 128, 2, 2, 1, 3)
        bm = 96
    gm = max(g for g in range(1, 9) if (m // bm) % g == 0)
    key = tuple((tuple(t.shape), tuple(t.stride())) for t in tensors), cfg, SHORT_ACCUM
    args = tuple(from_dlpack(t, assumed_align=16) for t in tensors)
    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    fn = _compiled.get(key)
    if fn is None:
        bm, bn, bk, wm, wn, wk, stages = cfg
        fn = cute.compile(
            _host,
            *args,
            stream,
            BM=bm,
            BN=bn,
            BK=bk,
            WM=wm,
            WN=wn,
            WK=wk,
            STAGES=stages,
            K=k,
            K2=k2,
            SHORT=SHORT_ACCUM,
            GM=gm,
        )
        _compiled[key] = fn
    fn(*args, stream)


import odv_warp_k_router  # noqa: E402
