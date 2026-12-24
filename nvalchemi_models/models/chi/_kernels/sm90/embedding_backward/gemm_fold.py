# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Weight-only fp64 fold and fp32-class fused CuTe readout GEMM."""

import cutlass
import cutlass.cute as cute
from cutlass import Float32, Float64
from cutlass.utils import SmemAllocator


@cute.kernel
def weight_fold_fp64(
    w1: cute.Tensor,
    wo0: cute.Tensor,
    wm0: cute.Tensor,
    wo1: cute.Tensor,
    wm1: cute.Tensor,
    folded: cute.Tensor,
):
    bm, bq, _ = cute.arch.block_idx()
    tid, _, _ = cute.arch.thread_idx()
    K = wo0.shape[0]
    NB = wo0.shape[1]
    CHANNELS = 4
    NTILES = (NB + 63) // 64
    group = bq // (CHANNELS * NTILES)
    component = (bq // NTILES) % CHANNELS
    ntile = bq % NTILES
    wp = wo0.iterator
    if group == 0:
        if component != 0:
            wp = wm0.iterator
    else:
        if component == 0:
            wp = wo1.iterator
        else:
            wp = wm1.iterator
    W = cute.make_tensor(wp, wo0.layout)
    allocator = SmemAllocator()
    sa = allocator.allocate_tensor(Float32, cute.make_layout((16, 16), stride=(16, 1)))
    sb = allocator.allocate_tensor(Float32, cute.make_layout((16, 64), stride=(64, 1)))
    acc = cute.make_rmem_tensor((8,), Float64)
    acc.fill(Float64(0.0))
    nc = tid % 64
    mr = tid // 64
    for kb in cutlass.range((K + 15) // 16):
        for q in cutlass.range_constexpr(2):
            ix = tid + q * 128
            r = bm * 16 + ix // 16
            kk = kb * 16 + ix % 16
            v = Float32(0.0)
            if r < w1.shape[0] and kk < K:
                v = w1[r, (group * CHANNELS + component) * K + kk]
            sa[ix // 16, ix % 16] = v
        for q in cutlass.range_constexpr(8):
            ix = tid + q * 128
            kk = kb * 16 + ix // 64
            n = ntile * 64 + ix % 64
            v = Float32(0.0)
            if kk < K and n < NB:
                v = W[kk, n]
            sb[ix // 64, ix % 64] = v
        cute.arch.sync_threads()
        for kk in cutlass.range_constexpr(16):
            bv = Float64(sb[kk, nc])
            for q in cutlass.range_constexpr(8):
                av = Float64(sa[mr + q * 2, kk])
                acc[q] = cute.fma(av, bv, acc[q])
        cute.arch.sync_threads()
    for q in cutlass.range_constexpr(8):
        r = bm * 16 + mr + q * 2
        n = ntile * 64 + nc
        if r < w1.shape[0] and n < NB:
            folded[r, (group * CHANNELS + component) * NB + n] = Float32(acc[q])


@cute.jit
def prep_fold(
    w1: cute.Tensor,
    wo0: cute.Tensor,
    wm0: cute.Tensor,
    wo1: cute.Tensor,
    wm1: cute.Tensor,
    folded: cute.Tensor,
    stream,
):
    groups = w1.shape[1] // (4 * wo0.shape[0])
    weight_fold_fp64(w1, wo0, wm0, wo1, wm1, folded).launch(
        grid=((w1.shape[0] + 15) // 16, groups * 4 * ((wo0.shape[1] + 63) // 64), 1),
        block=(128, 1, 1),
        stream=stream,
    )
