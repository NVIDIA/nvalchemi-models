# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CuTe GEMMs fed by per-call, range-safe bf16 operand planes."""

import cutlass
import cutlass.cute as cute
from cutlass import BFloat16, Float32, Int32


@cute.jit
def _plane_tile(X: cute.Tensor, P: cute.Tensor, OFFSET: cutlass.Constexpr, tile):
    tid, _, _ = cute.arch.thread_idx()
    for j in cutlass.range_constexpr(4):
        ix = tile * 1024 + tid + j * 256
        if ix < P.shape[1] * P.shape[2]:
            r = ix // P.shape[2]
            n = ix % P.shape[2]
            v = X[r, OFFSET + n]
            hf = (v.bitcast(Int32) & Int32(-65536)).bitcast(Float32)
            h = hf.to(BFloat16)
            residual = v - hf
            m = residual.to(BFloat16)
            ln = (residual - m.to(Float32)).to(BFloat16)
            P[0, r, n] = h
            P[1, r, n] = m
            P[2, r, n] = ln


@cute.kernel
def _prep_weights(
    wn: cute.Tensor,
    w2: cute.Tensor,
    w1: cute.Tensor,
    wo0: cute.Tensor,
    wm0: cute.Tensor,
    wo1: cute.Tensor,
    wm1: cute.Tensor,
    pn: cute.Tensor,
    p2: cute.Tensor,
    p1: cute.Tensor,
    po0: cute.Tensor,
    pm0: cute.Tensor,
    po1: cute.Tensor,
    pm1: cute.Tensor,
):
    tile, _, _ = cute.arch.block_idx()
    bn = (pn.shape[1] * pn.shape[2] + 1023) // 1024
    b2 = (p2.shape[1] * p2.shape[2] + 1023) // 1024
    b1 = (p1.shape[1] * p1.shape[2] + 1023) // 1024
    bo = (po0.shape[1] * po0.shape[2] + 1023) // 1024
    if tile < bn:
        _plane_tile(wn, pn, wn.shape[1] - pn.shape[2], tile)
    elif tile < bn + b2:
        _plane_tile(w2, p2, 0, tile - bn)
    elif tile < bn + b2 + b1:
        _plane_tile(w1, p1, 0, tile - bn - b2)
    elif tile < bn + b2 + b1 + bo:
        _plane_tile(wo0, po0, 0, tile - bn - b2 - b1)
    elif tile < bn + b2 + b1 + 2 * bo:
        _plane_tile(wm0, pm0, 0, tile - bn - b2 - b1 - bo)
    elif tile < bn + b2 + b1 + 3 * bo:
        _plane_tile(wo1, po1, 0, tile - bn - b2 - b1 - 2 * bo)
    else:
        _plane_tile(wm1, pm1, 0, tile - bn - b2 - b1 - 3 * bo)


@cute.jit
def _plane_mma(
    A: cute.Tensor,
    B: cute.Tensor,
    C: cute.Tensor,
    AOFFSET,
    bm,
    bn,
    K: cutlass.Constexpr,
    N: cutlass.Constexpr,
    tid,
):
    """Return one 16x64 tile in the warp MMA accumulator layout."""
    mma = cute.make_tiled_mma(
        cute.nvgpu.warp.MmaF16BF16Op(BFloat16, Float32, (16, 8, 16)),
        cute.make_layout((1, 4, 1)),
    )
    thr = mma.get_slice(tid)
    ac = thr.partition_A(cute.make_identity_tensor((16, 16)))
    bc = thr.partition_B(cute.make_identity_tensor((64, 16)))
    cc = thr.partition_C(cute.make_identity_tensor((16, 64)))
    a0 = mma.make_fragment_A(ac.shape)
    a1 = mma.make_fragment_A(ac.shape)
    a2 = mma.make_fragment_A(ac.shape)
    b0 = mma.make_fragment_B(bc.shape)
    b1 = mma.make_fragment_B(bc.shape)
    b2 = mma.make_fragment_B(bc.shape)
    result = cute.make_rmem_tensor(thr.partition_shape_C((16, 64)), Float32)
    main = cute.make_rmem_tensor_like(result)
    corr = cute.make_rmem_tensor_like(result)
    result.fill(Float32(0.0))
    for kt in cutlass.range((K + 63) // 64):
        main.fill(Float32(0.0))
        corr.fill(Float32(0.0))
        for ki in cutlass.range_constexpr(4):
            for i in cutlass.range_constexpr(cute.size(a0)):
                r = bm * 16 + ac[i][0]
                k = kt * 64 + ki * 16 + ac[i][1]
                v0 = BFloat16(0.0)
                v1 = BFloat16(0.0)
                v2 = BFloat16(0.0)
                if r < A.shape[1] and k < K:
                    v0 = A[0, r, AOFFSET + k]
                    v1 = A[1, r, AOFFSET + k]
                    v2 = A[2, r, AOFFSET + k]
                a0[i] = v0
                a1[i] = v1
                a2[i] = v2
            for i in cutlass.range_constexpr(cute.size(b0)):
                n = bn * 64 + bc[i][0]
                k = kt * 64 + ki * 16 + bc[i][1]
                v0 = BFloat16(0.0)
                v1 = BFloat16(0.0)
                v2 = BFloat16(0.0)
                if n < N and k < K:
                    v0 = B[0, k, n]
                    v1 = B[1, k, n]
                    v2 = B[2, k, n]
                b0[i] = v0
                b1[i] = v1
                b2[i] = v2
            cute.gemm(mma, corr, a2, b0, corr)
            cute.gemm(mma, corr, a1, b1, corr)
            cute.gemm(mma, corr, a0, b2, corr)
            cute.gemm(mma, corr, a1, b0, corr)
            cute.gemm(mma, corr, a0, b1, corr)
            cute.gemm(mma, main, a0, b0, main)
        result.store(result.load() + (main.load() + corr.load()))
    return result, cc


@cute.kernel
def _gemm_planes(
    A: cute.Tensor, B: cute.Tensor, H: cute.Tensor, C: cute.Tensor, ACT: cutlass.Constexpr
):
    bm, bn, _ = cute.arch.block_idx()
    tid, _, _ = cute.arch.thread_idx()
    result, cc = _plane_mma(A, B, C, 0, bm, bn, B.shape[1], B.shape[2], tid)
    for i in cutlass.range_constexpr(cute.size(result)):
        r = bm * 16 + cc[i][0]
        n = bn * 64 + cc[i][1]
        if r < C.shape[0] and n < C.shape[1]:
            v = result[i]
            if cutlass.const_expr(ACT):
                z = H[r, n]
                s = Float32(1.0) / (Float32(1.0) + cute.exp(-z))
                v = v * (s * (Float32(1.0) + z * (Float32(1.0) - s)))
            C[r, n] = v


@cute.jit
def gemm_planes(
    A: cute.Tensor, B: cute.Tensor, H: cute.Tensor, C: cute.Tensor, ACT: cutlass.Constexpr, stream
):
    _gemm_planes(A, B, H, C, ACT).launch(
        grid=((C.shape[0] + 15) // 16, (C.shape[1] + 63) // 64, 1),
        block=(128, 1, 1),
        stream=stream,
    )
