# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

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
    RED_LD = BN + 8
    CHUNK_TILES = max(1, 256 // BK) if STAGES % max(1, 256 // BK) == 0 else 1
    TBK = 64
    TKT = (K2 + TBK - 1) // TBK
    TSTAGES = min(3, max(2, ((BM + BN) * BK * STAGES * 2) // ((BM * 4 + BN * 2) * TBK)))
    tidx, _, _ = cute.arch.thread_idx()
    lm, nt, mg = cute.arch.block_idx()
    mt = mg * GM + lm
    wk = cute.arch.warp_idx() // (WM * WN)

    atom_l = make_smem_layout_atom(SmemLayoutAtomKind.K_SW128, BFloat16)
    sAl = cute.tile_to_shape(atom_l, (BM, BK, STAGES), order=(0, 1, 2))
    sBl = cute.tile_to_shape(atom_l, (BN, BK, STAGES), order=(0, 1, 2))

    @cute.struct
    class SharedAB:
        a: cute.struct.Align[cute.struct.MemRange[BFloat16, cute.cosize(sAl.outer)], 128]
        b: cute.struct.Align[cute.struct.MemRange[BFloat16, cute.cosize(sBl.outer)], 128]

    atom_tf = make_smem_layout_atom(SmemLayoutAtomKind.K_SW128, Float32)
    sTAl = cute.tile_to_shape(atom_tf, (BM, TBK, TSTAGES), order=(0, 1, 2))
    sTBl = cute.tile_to_shape(atom_l, (BN, TBK, TSTAGES), order=(0, 1, 2))

    @cute.struct
    class SharedTail:
        a: cute.struct.Align[cute.struct.MemRange[Float32, cute.cosize(sTAl.outer)], 128]
        b: cute.struct.Align[cute.struct.MemRange[BFloat16, cute.cosize(sTBl.outer)], 128]

    @cute.struct
    class SharedRed:
        r: cute.struct.Align[cute.struct.MemRange[Float32, max(1, 2 * (WK - 1) * BM * RED_LD)], 128]

    alloc = utils.SmemAllocator()
    storage = alloc.allocate(
        max(SharedAB.size_in_bytes(), SharedTail.size_in_bytes(), SharedRed.size_in_bytes()),
        byte_alignment=128,
    )
    sA = SharedAB(storage).a.get_tensor(sAl.outer, swizzle=sAl.inner)
    sB = SharedAB(storage).b.get_tensor(sBl.outer, swizzle=sBl.inner)
    if const_expr(WK > 1):
        sRed = SharedRed(storage).r.get_tensor(
            cute.make_layout(
                (2, WK - 1, BM, BN), stride=((WK - 1) * BM * RED_LD, BM * RED_LD, RED_LD, 1)
            )
        )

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
    if const_expr(SHORT):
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

    for it in cutlass.range((KT + STAGES - 1) // STAGES, unroll=1):
        for u in cutlass.range_constexpr(STAGES):
            t = it * STAGES + u
            if t < KT:
                if const_expr(not CROSS):
                    cute.arch.cp_async_wait_group(STAGES - 2)
                    cute.arch.sync_threads()
                future = t + STAGES - 1
                if future < KT:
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

                if const_expr(SHORT):
                    if t % CHUNK_TILES == 0:
                        chunk.fill(0.0)
                if const_expr(not CROSS):
                    cute.copy(cpAs, sAv[None, None, 0, u], rAv[None, None, 0])
                    cute.copy(cpBs, sBv[None, None, 0, u], rBv[None, None, 0])
                for kb in cutlass.range_constexpr(MMA_K):
                    if const_expr(kb + 1 < MMA_K):
                        cute.copy(
                            cpAs, sAv[None, None, kb + 1, u], rAv[None, None, (kb + 1) % RING]
                        )
                        cute.copy(
                            cpBs, sBv[None, None, kb + 1, u], rBv[None, None, (kb + 1) % RING]
                        )
                    elif const_expr(CROSS):
                        if t + 1 < KT:
                            cute.arch.cp_async_wait_group(STAGES - 2)
                            cute.arch.sync_threads()
                            cute.copy(
                                cpAs, sAv[None, None, 0, (u + 1) % STAGES], rAv[None, None, 0]
                            )
                            cute.copy(
                                cpBs, sBv[None, None, 0, (u + 1) % STAGES], rBv[None, None, 0]
                            )
                    if const_expr(SHORT):
                        cute.gemm(
                            mma, chunk, rA[None, None, kb % RING], rB[None, None, kb % RING], chunk
                        )
                    else:
                        cute.gemm(
                            mma, acc, rA[None, None, kb % RING], rB[None, None, kb % RING], acc
                        )
                if const_expr(SHORT):
                    if t % CHUNK_TILES == CHUNK_TILES - 1 or t == KT - 1:
                        acc.store(acc.load() + chunk.load())

    cute.arch.cp_async_wait_group(0)
    cute.arch.sync_threads()

    dv = cute.make_rmem_tensor(cC.shape, Float32)
    dv.fill(0.0)
    if const_expr(K2 > 0):
        sTA = SharedTail(storage).a.get_tensor(sTAl.outer, swizzle=sTAl.inner)
        sTB = SharedTail(storage).b.get_tensor(sTBl.outer, swizzle=sTBl.inner)
        gTA = cute.local_tile(mA2, (BM, TBK), (mt, None))
        gTB = cute.local_tile(mB2, (BN, TBK), (nt, None))
        atom_ta = cute.make_copy_atom(
            cpasync.CopyG2SOp(cache_mode=cpasync.LoadCacheMode.GLOBAL),
            Float32,
            num_bits_per_copy=128,
        )
        TCHA = TBK // 4
        TCHB = TBK // 8
        TATHR = min(NT, BM * TCHA)
        cpTA = cute.make_tiled_copy_tv(
            atom_ta,
            cute.make_layout((TATHR // TCHA, TCHA), stride=(TCHA, 1)),
            cute.make_layout((1, 4)),
        )
        cpTB = cute.make_tiled_copy_tv(
            atom_g2s,
            cute.make_layout((NT // TCHB, TCHB), stride=(TCHB, 1)),
            cute.make_layout((1, 8)),
        )
        thTA = cpTA.get_slice(tidx % TATHR)
        thTB = cpTB.get_slice(tidx)
        tTAg = thTA.partition_S(gTA)
        tTAs = thTA.partition_D(sTA)
        tTBg = thTB.partition_S(gTB)
        tTBs = thTB.partition_D(sTB)
        pTA = cute.make_rmem_tensor(
            cute.make_layout(
                (1, cute.size(tTAg, mode=[1]), cute.size(tTAg, mode=[2])), stride=(0, 0, 1)
            ),
            cutlass.Boolean,
        )
        pTB = cute.make_rmem_tensor(
            cute.make_layout(
                (1, cute.size(tTBg, mode=[1]), cute.size(tTBg, mode=[2])), stride=(0, 0, 1)
            ),
            cutlass.Boolean,
        )
        a_chunk = (tidx % TCHA) * 4
        b_chunk = (tidx % TCHB) * 8
        for ts in cutlass.range_constexpr(TSTAGES - 1):
            if const_expr(ts < TKT):
                pTA.fill(ts * TBK + a_chunk < K2)
                pTB.fill(ts * TBK + b_chunk < K2)
                if tidx < TATHR:
                    cute.copy(
                        cpTA, tTAg[None, None, None, ts], tTAs[None, None, None, ts], pred=pTA
                    )
                cute.copy(cpTB, tTBg[None, None, None, ts], tTBs[None, None, None, ts], pred=pTB)
            cute.arch.cp_async_commit_group()

        tCsTA = thr.partition_A(sTA)
        sTBv = cpBs.get_slice(tidx).partition_S(sTB)
        TMMA_K = cute.size(tCsTA, mode=[2])
        fTA = cute.make_fragment_like(tCsTA[None, None, 0, 0], Float32)
        for tt in cutlass.range_constexpr(TKT):
            stage = tt % TSTAGES
            cute.arch.cp_async_wait_group(TSTAGES - 2)
            cute.arch.sync_threads()
            tf = tt + TSTAGES - 1
            if const_expr(tf < TKT):
                pTA.fill(tf * TBK + a_chunk < K2)
                pTB.fill(tf * TBK + b_chunk < K2)
                if tidx < TATHR:
                    cute.copy(
                        cpTA,
                        tTAg[None, None, None, tf],
                        tTAs[None, None, None, tf % TSTAGES],
                        pred=pTA,
                    )
                cute.copy(
                    cpTB, tTBg[None, None, None, tf], tTBs[None, None, None, tf % TSTAGES], pred=pTB
                )
            cute.arch.cp_async_commit_group()
            for tkb in cutlass.range_constexpr(TMMA_K):
                cute.autovec_copy(tCsTA[None, None, tkb, stage], fTA)
                for e in cutlass.range_constexpr(cute.size(fTA)):
                    rA[None, None, tkb % RING][e] = fTA[e].to(BFloat16)
                cute.copy(cpBs, sTBv[None, None, tkb, stage], rBv[None, None, tkb % RING])
                cute.gemm(mma, dv, rA[None, None, tkb % RING], rB[None, None, tkb % RING], dv)

    cute.arch.cp_async_wait_group(0)
    if const_expr(WK > 1):
        cute.arch.sync_threads()
        if wk > 0:
            cute.autovec_copy(acc, thr.partition_C(sRed[0, wk - 1, None, None]))
            cute.autovec_copy(dv, thr.partition_C(sRed[1, wk - 1, None, None]))
        cute.arch.sync_threads()
        if wk == 0:
            for w in cutlass.range_constexpr(1, WK):
                main_part = thr.partition_C(sRed[0, w - 1, None, None])
                tail_part = thr.partition_C(sRed[1, w - 1, None, None])
                for e in cutlass.range_constexpr(cute.size(acc)):
                    acc[e] = acc[e] + main_part[e]
                    dv[e] = dv[e] + tail_part[e]
    if wk == 0:
        acc.store(acc.load() + dv.load())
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
    if k2 < 192 and cfg[0] != 96:
        pass
        return odv_narrow_dv.run_o_dv(o, dmom, w_o, w_dv, y, pdl=pdl)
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


import odv_narrow_dv  # noqa: E402
