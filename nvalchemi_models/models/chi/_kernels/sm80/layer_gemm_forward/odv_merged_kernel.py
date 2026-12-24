# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0


import cuda.bindings.driver as cuda  # noqa: F401
import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
from cutlass import BFloat16, Float32, const_expr
from cutlass.cute.nvgpu import cpasync, warp
from cutlass.cute.nvgpu.warpgroup import SmemLayoutAtomKind, make_smem_layout_atom

SHORT_ACCUM = True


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
    TSTAGES = STAGES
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
    sTBpacked = cute.tile_to_shape(atom_l, (BN, TBK, TSTAGES), order=(0, 1, 2))
    sTBouter = cute.make_layout(
        sTBpacked.outer.shape,
        stride=(sTBpacked.outer.stride[0], sTBpacked.outer.stride[1], sBl.outer.stride[2]),
    )

    @cute.struct
    class SharedRed:
        r: cute.struct.Align[cute.struct.MemRange[Float32, max(1, 2 * (WK - 1) * BM * RED_LD)], 128]

    alloc = utils.SmemAllocator()
    storage = alloc.allocate(
        max(SharedAB.size_in_bytes(), SharedRed.size_in_bytes()), byte_alignment=128
    )
    sA = SharedAB(storage).a.get_tensor(sAl.outer, swizzle=sAl.inner)
    sB = SharedAB(storage).b.get_tensor(sBl.outer, swizzle=sBl.inner)
    sTA = SharedAB(storage).a.get_tensor(sTAl.outer, swizzle=sTAl.inner, dtype=Float32)
    sTB = SharedAB(storage).b.get_tensor(sTBouter, swizzle=sTBpacked.inner)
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

    gTA = cute.local_tile(mA2, (BM, TBK), (mt, None))
    gTB = cute.local_tile(mB2, (BN, TBK), (nt, None))
    atom_ta = cute.make_copy_atom(
        cpasync.CopyG2SOp(cache_mode=cpasync.LoadCacheMode.GLOBAL), Float32, num_bits_per_copy=128
    )
    TCHA = TBK // 4
    TCHB = TBK // 8
    TATHR = min(NT, BM * TCHA)
    cpTA = cute.make_tiled_copy_tv(
        atom_ta, cute.make_layout((TATHR // TCHA, TCHA), stride=(TCHA, 1)), cute.make_layout((1, 4))
    )
    cpTB = cute.make_tiled_copy_tv(
        atom_g2s, cute.make_layout((NT // TCHB, TCHB), stride=(TCHB, 1)), cute.make_layout((1, 8))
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
                if const_expr(not CROSS):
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
                    elif future < KT + TKT:
                        tail_future = future - KT
                        pTA.fill(tail_future * TBK + a_chunk < K2)
                        pTB.fill(tail_future * TBK + b_chunk < K2)
                        if tidx < TATHR:
                            cute.copy(
                                cpTA,
                                tTAg[None, None, None, tail_future],
                                tTAs[None, None, None, (u + STAGES - 1) % STAGES],
                                pred=pTA,
                            )
                        cute.copy(
                            cpTB,
                            tTBg[None, None, None, tail_future],
                            tTBs[None, None, None, (u + STAGES - 1) % STAGES],
                            pred=pTB,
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
                    if const_expr(CROSS and kb == 0):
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
                        elif future < KT + TKT:
                            tail_future = future - KT
                            pTA.fill(tail_future * TBK + a_chunk < K2)
                            pTB.fill(tail_future * TBK + b_chunk < K2)
                            if tidx < TATHR:
                                cute.copy(
                                    cpTA,
                                    tTAg[None, None, None, tail_future],
                                    tTAs[None, None, None, (u + STAGES - 1) % STAGES],
                                    pred=pTA,
                                )
                            cute.copy(
                                cpTB,
                                tTBg[None, None, None, tail_future],
                                tTBs[None, None, None, (u + STAGES - 1) % STAGES],
                                pred=pTB,
                            )
                        cute.arch.cp_async_commit_group()
                if const_expr(SHORT):
                    if t % CHUNK_TILES == CHUNK_TILES - 1 or t == KT - 1:
                        acc.store(acc.load() + chunk.load())

    dv = cute.make_rmem_tensor(cC.shape, Float32)
    dv.fill(0.0)
    if const_expr(K2 > 0):
        tCsTA = thr.partition_A(sTA)
        sTBv = cpBs.get_slice(tidx).partition_S(sTB)
        TMMA_K = cute.size(tCsTA, mode=[2])
        fTA = cute.make_fragment_like(tCsTA[None, None, 0, 0], Float32)
        for tt in cutlass.range_constexpr(TKT):
            stage = (KT + tt) % TSTAGES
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
                        tTAs[None, None, None, (KT + tf) % TSTAGES],
                        pred=pTA,
                    )
                cute.copy(
                    cpTB,
                    tTBg[None, None, None, tf],
                    tTBs[None, None, None, (KT + tf) % TSTAGES],
                    pred=pTB,
                )
            cute.arch.cp_async_commit_group()
            for tkb in cutlass.range_constexpr(TMMA_K):
                if tt * TBK + tkb * (16 * WK) + wk * 16 < K2:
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
