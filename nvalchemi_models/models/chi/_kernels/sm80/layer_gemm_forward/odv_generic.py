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
    NT = 32 * WM * WN
    KT = K // BK
    CHUNK_TILES = 512 // BK
    PERIOD = math.lcm(STAGES, CHUNK_TILES)
    TBK = 64
    TKT = (K2 + TBK - 1) // TBK
    TSTAGES = 2
    tidx, _, _ = cute.arch.thread_idx()
    lm, nt, mg = cute.arch.block_idx()
    mt = mg * GM + lm

    atom_l = make_smem_layout_atom(SmemLayoutAtomKind.K_SW64, BFloat16)
    sAl = cute.tile_to_shape(atom_l, (BM, BK, STAGES), order=(0, 1, 2))
    sBl = cute.tile_to_shape(atom_l, (BN, BK, STAGES), order=(0, 1, 2))
    atom_t = make_smem_layout_atom(SmemLayoutAtomKind.K_SW128, BFloat16)
    sTAl = cute.tile_to_shape(atom_t, (BM, TBK), order=(0, 1))
    sTBl = cute.tile_to_shape(atom_t, (BN, TBK, TSTAGES), order=(0, 1, 2))
    CVALS = BM * BN // NT
    sCl = cute.make_layout((4, NT, CVALS // 4), stride=(1, 4, NT * 4))

    @cute.struct
    class SharedAB:
        a: cute.struct.Align[cute.struct.MemRange[BFloat16, cute.cosize(sAl.outer)], 128]
        b: cute.struct.Align[cute.struct.MemRange[BFloat16, cute.cosize(sBl.outer)], 128]

    @cute.struct
    class SharedTail:
        a: cute.struct.Align[cute.struct.MemRange[BFloat16, cute.cosize(sTAl.outer)], 128]
        b: cute.struct.Align[cute.struct.MemRange[BFloat16, cute.cosize(sTBl.outer)], 128]

    @cute.struct
    class SharedC:
        c: cute.struct.Align[cute.struct.MemRange[Float32, cute.cosize(sCl)], 128]

    alloc = utils.SmemAllocator()
    storage = alloc.allocate(
        max(SharedAB.size_in_bytes(), SharedTail.size_in_bytes()), byte_alignment=128
    )
    cstorage = alloc.allocate(SharedC.size_in_bytes(), byte_alignment=128)
    sA = SharedAB(storage).a.get_tensor(sAl.outer, swizzle=sAl.inner)
    sB = SharedAB(storage).b.get_tensor(sBl.outer, swizzle=sBl.inner)
    sC = SharedC(cstorage).c.get_tensor(sCl)

    gA = cute.local_tile(mA, (BM, BK), (mt, None))
    gB = cute.local_tile(mB, (BN, BK), (nt, None))
    atom_g2s = cute.make_copy_atom(
        cpasync.CopyG2SOp(cache_mode=cpasync.LoadCacheMode.GLOBAL), BFloat16, num_bits_per_copy=128
    )
    CH = BK // 8
    ATHR = 256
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
    gBc = cute.local_tile(cute.make_identity_tensor(mB.shape), (BN, BK), (nt, None))
    tBcB = thB.partition_S(gBc)
    pB = cute.make_rmem_tensor(
        cute.make_layout(
            (1, cute.size(tBgB, mode=[1]), cute.size(tBgB, mode=[2])),
            stride=(0, cute.size(tBgB, mode=[2]), 1),
        ),
        cutlass.Boolean,
    )
    for ri in cutlass.range_constexpr(cute.size(tBgB, mode=[1])):
        for ki in cutlass.range_constexpr(cute.size(tBgB, mode=[2])):
            pB[0, ri, ki] = tBcB[0, ri, ki, 0][0] < mB.shape[0]
            if tBcB[0, ri, ki, 0][0] >= mB.shape[0]:
                tBsB[None, ri, ki, None].fill(0.0)

    mma = cute.make_tiled_mma(
        warp.MmaF16BF16Op(BFloat16, Float32, (16, 8, 16)),
        cute.make_layout((WM, WN, 1)),
        permutation_mnk=(WM * 16, WN * 16, 16),
    )
    thr = mma.get_slice(tidx)
    tCsA = thr.partition_A(sA)
    tCsB = thr.partition_B(sB)
    MMA_K = cute.size(tCsA, mode=[2])
    RING = 2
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
    chunk = cute.make_rmem_tensor(cC.shape, Float32)
    cvec = cute.make_rmem_tensor((4,), Float32)
    cvec.fill(0.0)
    for group in cutlass.range_constexpr(cute.size(chunk) // 4):
        cute.autovec_copy(cvec, sC[None, tidx, group])

    for ss in cutlass.range_constexpr(STAGES - 1):
        if tidx < ATHR:
            cute.copy(cpA, tAgA[None, None, None, ss], tAsA[None, None, None, ss])
        cute.copy(cpB, tBgB[None, None, None, ss], tBsB[None, None, None, ss], pred=pB)
        cute.arch.cp_async_commit_group()
    cute.arch.cp_async_wait_group(STAGES - 2)
    cute.arch.sync_threads()
    cute.copy(cpAs, sAv[None, None, 0, 0], rAv[None, None, 0])
    cute.copy(cpBs, sBv[None, None, 0, 0], rBv[None, None, 0])

    for it in cutlass.range((KT + PERIOD - 1) // PERIOD, unroll=1):
        for span in cutlass.range_constexpr(PERIOD // CHUNK_TILES):
            first = it * PERIOD + span * CHUNK_TILES
            if first < KT:
                chunk.fill(0.0)
                for part in cutlass.range_constexpr(CHUNK_TILES):
                    j = span * CHUNK_TILES + part
                    u = j % STAGES
                    t = it * PERIOD + j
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
                            pred=pB,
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
                        else:
                            if t + 1 < KT:
                                cute.arch.cp_async_wait_group(STAGES - 2)
                                cute.arch.sync_threads()
                                cute.copy(
                                    cpAs, sAv[None, None, 0, (u + 1) % STAGES], rAv[None, None, 0]
                                )
                                cute.copy(
                                    cpBs, sBv[None, None, 0, (u + 1) % STAGES], rBv[None, None, 0]
                                )
                        cute.gemm(
                            mma, chunk, rA[None, None, kb % RING], rB[None, None, kb % RING], chunk
                        )
                for group in cutlass.range_constexpr(cute.size(chunk) // 4):
                    cute.autovec_copy(sC[None, tidx, group], cvec)
                    for lane in cutlass.range_constexpr(4):
                        cvec[lane] = cvec[lane] + chunk[4 * group + lane]
                    cute.autovec_copy(cvec, sC[None, tidx, group])

    cute.arch.cp_async_wait_group(0)
    cute.arch.sync_threads()
    sTA = SharedTail(storage).a.get_tensor(sTAl.outer, swizzle=sTAl.inner)
    sTB = SharedTail(storage).b.get_tensor(sTBl.outer, swizzle=sTBl.inner)
    gTB = cute.local_tile(mB2, (BN, TBK), (nt, None))
    TCHB = TBK // 8
    cpTB = cute.make_tiled_copy_tv(
        atom_g2s, cute.make_layout((NT // TCHB, TCHB), stride=(TCHB, 1)), cute.make_layout((1, 8))
    )
    thTB = cpTB.get_slice(tidx)
    tTBg = thTB.partition_S(gTB)
    tTBs = thTB.partition_D(sTB)
    gTBc = cute.local_tile(cute.make_identity_tensor(mB2.shape), (BN, TBK), (nt, None))
    tTBc = thTB.partition_S(gTBc)
    pTB = cute.make_rmem_tensor(
        cute.make_layout(
            (1, cute.size(tTBg, mode=[1]), cute.size(tTBg, mode=[2])),
            stride=(0, cute.size(tTBg, mode=[2]), 1),
        ),
        cutlass.Boolean,
    )
    for ri in cutlass.range_constexpr(cute.size(tTBg, mode=[1])):
        for ki in cutlass.range_constexpr(cute.size(tTBg, mode=[2])):
            pTB[0, ri, ki] = tTBc[0, ri, ki, 0][0] < mB2.shape[0]
            if tTBc[0, ri, ki, 0][0] >= mB2.shape[0]:
                tTBs[None, ri, ki, None].fill(0.0)
    b_chunk = (tidx % TCHB) * 8
    if b_chunk < K2:
        cute.copy(cpTB, tTBg[None, None, None, 0], tTBs[None, None, None, 0], pred=pTB)
    cute.arch.cp_async_commit_group()
    sTAv = cpAs.get_slice(tidx).partition_S(sTA)
    sTBv = cpBs.get_slice(tidx).partition_S(sTB)
    chunk.fill(0.0)
    for tt in cutlass.range_constexpr(TKT):
        for p in cutlass.range_constexpr((BM * TCHB + NT - 1) // NT):
            idx = tidx + p * NT
            row = idx // TCHB
            col = (idx % TCHB) * 8
            gk = tt * TBK + col
            if idx < BM * TCHB and gk < K2:
                src = cute.make_tensor(
                    (mA2.iterator + (mt * BM + row) * mA2.layout.stride[0] + gk).align(16),
                    cute.make_layout((1, 8)),
                )
                frag = cute.make_rmem_tensor((1, 8), BFloat16)
                frag.store(src.load().to(BFloat16))
                dst = cute.local_tile(sTA, (1, 8), (row, col // 8))
                cute.autovec_copy(frag, dst)
        cute.arch.cp_async_wait_group(0)
        cute.arch.sync_threads()
        tf = tt + 1
        if const_expr(tf < TKT):
            if tf * TBK + b_chunk < K2:
                cute.copy(
                    cpTB, tTBg[None, None, None, tf], tTBs[None, None, None, tf % TSTAGES], pred=pTB
                )
        cute.arch.cp_async_commit_group()
        for kb in cutlass.range_constexpr(min(TBK, K2 - tt * TBK) // 16):
            cute.copy(cpAs, sTAv[None, None, kb], rAv[None, None, kb % RING])
            cute.copy(cpBs, sTBv[None, None, kb, tt % TSTAGES], rBv[None, None, kb % RING])
            cute.gemm(mma, chunk, rA[None, None, kb % RING], rB[None, None, kb % RING], chunk)
        if const_expr(tt + 1 < TKT):
            cute.arch.sync_threads()
    cute.arch.cp_async_wait_group(0)
    for group in cutlass.range_constexpr(cute.size(chunk) // 4):
        cute.autovec_copy(sC[None, tidx, group], cvec)
        for lane in cutlass.range_constexpr(4):
            chunk[4 * group + lane] = cvec[lane] + chunk[4 * group + lane]
    gY = cute.local_tile(mY, (BM, BN), (mt, nt))
    tY = thr.partition_C(gY)
    if (nt + 1) * BN <= mY.shape[1]:
        cute.autovec_copy(chunk, tY)
    else:
        for e in cutlass.range_constexpr(cute.size(chunk)):
            if nt * BN + cC[e][1] < mY.shape[1]:
                tY[e] = chunk[e]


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
        grid=(GM, (b.shape[0] + BN - 1) // BN, a.shape[0] // BM // GM),
        block=(WM * WN * WK * 32, 1, 1),
        stream=stream,
        min_blocks_per_mp=1,
    )


def _fallback(o, dmom, w_o, w_dv, y, *, pdl=False):
    m, k = o.shape
    n = w_o.shape[0]
    if m >= 384 and k >= 2048:
        pass
        return odv_large_m.run_o_dv(o, dmom, w_o, w_dv, y, pdl=pdl)
    if m >= 384 and w_dv.shape[1] <= 128 and n <= 512:
        raise BundleUnsupported(
            f"small_m_gemm_fwd sm80: no o_dv route for m={m} n={n} k={k} "
            "(N <= 512 is outside the release envelope)",
            "small_m_fwd_sm80_odv_narrow_n",
        )
    pass
    return odv_merged.run_o_dv(o, dmom, w_o, w_dv, y, pdl=pdl)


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
    if m < 768 or m % 128 or k < 2048:
        return _fallback(o, dmom, w_o, w_dv, y, pdl=pdl)
    pass
    bm0, bn0, bk0, wm0, wn0, wk0, stages0 = base._plan(m, n, k, k2)
    old_cfg = (bm0, bn0, 128, wm0, wn0, wk0, max(2, stages0 // 2))
    narrow_waves = ((m // bm0) * (n // bn0) + 107) // 108
    wide_waves = ((m // 128) * (n // 128) + 107) // 108
    if m >= 256 and m % 128 == 0 and wk0 == 1 and 1.6 * wide_waves < narrow_waves:
        old_cfg = (128, 128, 64, 4, 2, 1, 4)
    obm, obn, obk, owm, own, owk, ostages = old_cfg
    if m % 96 == 0 and owk == 1:
        if base._tile_cost(m, n, k, k2, 96, 128, 1) < base._tile_cost(m, n, k, k2, obm, obn, owk):
            old_cfg = (96, 128, 64, 2, 4, 1, 4)
    obm, obn = old_cfg[:2]
    old_ctas = (m // obm) * ((n + obn - 1) // obn)
    new_ctas = (m // 128) * ((n + 159) // 160)
    old_waves = (old_ctas + 107) // 108
    new_waves = (new_ctas + 107) // 108
    old_bytes = (obm + obn) * k * 2 + (obm * 4 + obn * 2) * k2
    new_bytes = (128 + 160) * k * 2 + (128 * 4 + 160 * 2) * k2
    dep_time = (k + k2) / 16 * 0.012e-6
    old_cost = old_waves * (
        max(old_bytes / 30e9, 2 * obm * obn * (k + k2) / 2e12, dep_time) + 1.2e-6
    )
    new_cost = new_waves * (
        max(new_bytes / 30e9, 2 * 128 * 160 * (k + k2) / 2e12, dep_time) + 1.2e-6
    )
    if new_cost >= old_cost or new_ctas > 108:
        return _fallback(o, dmom, w_o, w_dv, y, pdl=pdl)
    cfg = (128, 160, 32, 2, 5, 1, 4)
    bm = 128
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


import odv_large_m  # noqa: E402
import odv_merged  # noqa: E402
import odv_merged as base  # noqa: E402
from refusal import BundleUnsupported  # noqa: E402
