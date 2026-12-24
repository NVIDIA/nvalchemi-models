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

SHORT_ACCUM = False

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
    BULK_TILES = ((KT - STAGES + 1) // STAGES) * STAGES
    NOWNER = 32 * WM * WN
    CVALS = BM * BN // NOWNER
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
        r: cute.struct.Align[cute.struct.MemRange[Float32, max(1, (WK - 1) * BM * BN)], 128]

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
            cute.make_layout((WK - 1, 4, NOWNER, CVALS // 4), stride=(BM * BN, 1, 4, 4 * NOWNER))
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

    for it in cutlass.range(BULK_TILES // STAGES, unroll=1):
        for u in cutlass.range_constexpr(STAGES):
            t = it * STAGES + u
            if const_expr(True):
                if const_expr(not CROSS):
                    cute.arch.cp_async_wait_group(STAGES - 2)
                    cute.arch.sync_threads()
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
                if const_expr(SHORT):
                    if const_expr(u % CHUNK_TILES == 0):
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
                        if const_expr(True):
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
                    if const_expr(u % CHUNK_TILES == CHUNK_TILES - 1):
                        acc.store(acc.load() + chunk.load())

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

    for z in cutlass.range_constexpr(KT - BULK_TILES):
        t = BULK_TILES + z
        u = t % STAGES
        if const_expr(t < KT):
            if const_expr(not CROSS):
                cute.arch.cp_async_wait_group(STAGES - 2)
                cute.arch.sync_threads()
            if const_expr(not CROSS):
                future = t + STAGES - 1
                if const_expr(future < KT):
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
                elif const_expr(future < KT + TKT):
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
                if const_expr(t % CHUNK_TILES == 0):
                    chunk.fill(0.0)
            if const_expr(not CROSS):
                cute.copy(cpAs, sAv[None, None, 0, u], rAv[None, None, 0])
                cute.copy(cpBs, sBv[None, None, 0, u], rBv[None, None, 0])
            for kb in cutlass.range_constexpr(MMA_K):
                if const_expr(kb + 1 < MMA_K):
                    cute.copy(cpAs, sAv[None, None, kb + 1, u], rAv[None, None, (kb + 1) % RING])
                    cute.copy(cpBs, sBv[None, None, kb + 1, u], rBv[None, None, (kb + 1) % RING])
                elif const_expr(CROSS):
                    if const_expr(t + 1 < KT):
                        cute.arch.cp_async_wait_group(STAGES - 2)
                        cute.arch.sync_threads()
                        cute.copy(cpAs, sAv[None, None, 0, (u + 1) % STAGES], rAv[None, None, 0])
                        cute.copy(cpBs, sBv[None, None, 0, (u + 1) % STAGES], rBv[None, None, 0])
                if const_expr(SHORT):
                    cute.gemm(
                        mma, chunk, rA[None, None, kb % RING], rB[None, None, kb % RING], chunk
                    )
                else:
                    cute.gemm(mma, acc, rA[None, None, kb % RING], rB[None, None, kb % RING], acc)
                if const_expr(CROSS and kb == 0):
                    future = t + STAGES - 1
                    if const_expr(future < KT):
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
                    elif const_expr(future < KT + TKT):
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
                if const_expr(t % CHUNK_TILES == CHUNK_TILES - 1 or t == KT - 1):
                    acc.store(acc.load() + chunk.load())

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
                    cute.gemm(mma, acc, rA[None, None, tkb % RING], rB[None, None, tkb % RING], acc)

    cute.arch.cp_async_wait_group(0)
    if const_expr(WK > 1):
        cute.arch.sync_threads()
        owner = tidx % NOWNER
        mvec = cute.make_rmem_tensor((4,), Float32)
        if wk > 0:
            for group in cutlass.range_constexpr(CVALS // 4):
                for lane in cutlass.range_constexpr(4):
                    mvec[lane] = acc[4 * group + lane]
                cute.autovec_copy(mvec, sRed[wk - 1, None, owner, group])
        cute.arch.sync_threads()
        if wk == 0:
            for w in cutlass.range_constexpr(1, WK):
                for group in cutlass.range_constexpr(CVALS // 4):
                    cute.autovec_copy(sRed[w - 1, None, owner, group], mvec)
                    for lane in cutlass.range_constexpr(4):
                        e = 4 * group + lane
                        acc[e] = acc[e] + mvec[lane]
    if wk == 0:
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
    if m < 64 or m > 256 or m % 64 or n % 64 or k < 2048:
        pass
        return fallback.run_o_dv(o, dmom, w_o, w_dv, y, pdl=pdl)
    cfg = (64, 64, 128, 2, 1, 4, 5)
    bm, bn, bk, wm, wn, wk, stages = cfg
    main_bytes = (bm + bn) * bk * stages * 2
    reduction_bytes = max(1, 2 * (wk - 1) * bm * (bn + 8)) * 4
    if (
        bk != 128
        or 64 < 16 * wk
        or stages < 2
        or stages > k // bk
        or max(main_bytes, reduction_bytes) > 160 * 1024
    ):
        pass
        return odv_warp_k_router.run_o_dv(o, dmom, w_o, w_dv, y, pdl=pdl)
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


import odv_generic as fallback  # noqa: E402
import odv_warp_k_router  # noqa: E402
