# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""FP32-class small-M GEMM using public CuTe warp MMA primitives."""

import cutlass
import cutlass.cute as cute
from cutlass import BFloat16, Float32, Int32


@cute.jit
def _tc_dsilu(v: Float32):
    s = Float32(1.0) / (Float32(1.0) + cute.exp(-v))
    return s * (Float32(1.0) + v * (Float32(1.0) - s))


@cute.kernel
def _gemm_tc(
    A: cute.Tensor,
    B: cute.Tensor,
    H: cute.Tensor,
    C: cute.Tensor,
    K: cutlass.Constexpr,
    N: cutlass.Constexpr,
    OFFSET: cutlass.Constexpr,
    ACT: cutlass.Constexpr,
):
    """A[M,K] @ B[K,OFFSET:OFFSET+N], optional SiLU-prime epilogue."""
    bm, bn, _ = cute.arch.block_idx()
    tid, _, _ = cute.arch.thread_idx()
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
                av = Float32(0.0)
                if r < A.shape[0] and k < K:
                    av = A[r, k]
                hi = (av.bitcast(Int32) & Int32(-65536)).bitcast(Float32).to(BFloat16)
                rem = av - hi.to(Float32)
                mid = rem.to(BFloat16)
                lo = (rem - mid.to(Float32)).to(BFloat16)
                a0[i] = hi
                a1[i] = mid
                a2[i] = lo
            for i in cutlass.range_constexpr(cute.size(b0)):
                n = bn * 64 + bc[i][0]
                k = kt * 64 + ki * 16 + bc[i][1]
                bv = Float32(0.0)
                if n < N and k < K:
                    bv = B[k, OFFSET + n]
                hi = (bv.bitcast(Int32) & Int32(-65536)).bitcast(Float32).to(BFloat16)
                rem = bv - hi.to(Float32)
                mid = rem.to(BFloat16)
                lo = (rem - mid.to(Float32)).to(BFloat16)
                b0[i] = hi
                b1[i] = mid
                b2[i] = lo

            cute.gemm(mma, corr, a2, b0, corr)
            cute.gemm(mma, corr, a1, b1, corr)
            cute.gemm(mma, corr, a0, b2, corr)
            cute.gemm(mma, corr, a1, b0, corr)
            cute.gemm(mma, corr, a0, b1, corr)
            cute.gemm(mma, main, a0, b0, main)
        result.store(result.load() + (main.load() + corr.load()))

    for i in cutlass.range_constexpr(cute.size(result)):
        r = bm * 16 + cc[i][0]
        n = bn * 64 + cc[i][1]
        if r < A.shape[0] and n < N:
            v = result[i]
            if cutlass.const_expr(ACT):
                v = v * _tc_dsilu(H[r, n])
            C[r, n] = v


@cute.jit
def gemm_tc(
    A: cute.Tensor,
    B: cute.Tensor,
    H: cute.Tensor,
    C: cute.Tensor,
    K: cutlass.Constexpr,
    N: cutlass.Constexpr,
    OFFSET: cutlass.Constexpr,
    ACT: cutlass.Constexpr,
    stream,
):
    _gemm_tc(A, B, H, C, K, N, OFFSET, ACT).launch(
        grid=((A.shape[0] + 15) // 16, (N + 63) // 64, 1),
        block=(128, 1, 1),
        stream=stream,
    )


@cute.kernel
def _grouped_readout_tc(
    df: cute.Tensor,
    occ: cute.Tensor,
    wo0: cute.Tensor,
    wm0: cute.Tensor,
    wo1: cute.Tensor,
    wm1: cute.Tensor,
    am: cute.Tensor,
    go: cute.Tensor,
    gm: cute.Tensor,
):
    bm, bq, _ = cute.arch.block_idx()
    tid, _, _ = cute.arch.thread_idx()
    K = wo0.shape[0]
    N = wo0.shape[1]
    CHANNELS = gm.shape[3] + 1
    NTILES = (N + 63) // 64
    group = bq // (CHANNELS * NTILES)
    component = (bq // NTILES) % CHANNELS
    ntile = bq % NTILES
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
                av = Float32(0.0)
                if r < df.shape[0] and k < K:
                    av = df[r, (group * CHANNELS + component) * K + k]
                hi = (av.bitcast(Int32) & Int32(-65536)).bitcast(Float32).to(BFloat16)
                rem = av - hi.to(Float32)
                mid = rem.to(BFloat16)
                lo = (rem - mid.to(Float32)).to(BFloat16)
                a0[i] = hi
                a1[i] = mid
                a2[i] = lo
            for i in cutlass.range_constexpr(cute.size(b0)):
                n = ntile * 64 + bc[i][0]
                k = kt * 64 + ki * 16 + bc[i][1]
                bv = Float32(0.0)
                if n < N and k < K:
                    if group == 0:
                        if component == 0:
                            bv = wo0[k, n]
                        else:
                            bv = wm0[k, n]
                    else:
                        if component == 0:
                            bv = wo1[k, n]
                        else:
                            bv = wm1[k, n]
                hi = (bv.bitcast(Int32) & Int32(-65536)).bitcast(Float32).to(BFloat16)
                rem = bv - hi.to(Float32)
                mid = rem.to(BFloat16)
                lo = (rem - mid.to(Float32)).to(BFloat16)
                b0[i] = hi
                b1[i] = mid
                b2[i] = lo
            cute.gemm(mma, corr, a2, b0, corr)
            cute.gemm(mma, corr, a1, b1, corr)
            cute.gemm(mma, corr, a0, b2, corr)
            cute.gemm(mma, corr, a1, b0, corr)
            cute.gemm(mma, corr, a0, b1, corr)
            cute.gemm(mma, main, a0, b0, main)
        result.store(result.load() + (main.load() + corr.load()))
    for i in cutlass.range_constexpr(cute.size(result)):
        r = bm * 16 + cc[i][0]
        n = ntile * 64 + cc[i][1]
        if r < df.shape[0] and n < N:
            v = result[i]
            if am[r] == 0:
                v = Float32(0.0)
            if component == 0:
                oc = occ[r, group, n]
                if oc >= Float32(0.0):
                    go[r, group, n] = v / (Float32(1.0) + oc)
                else:
                    go[r, group, n] = Float32(0.0)
            else:
                gm[r, group, n, component - 1] = -v


@cute.jit
def grouped_readout_tc(
    df: cute.Tensor,
    occ: cute.Tensor,
    wo0: cute.Tensor,
    wm0: cute.Tensor,
    wo1: cute.Tensor,
    wm1: cute.Tensor,
    am: cute.Tensor,
    go: cute.Tensor,
    gm: cute.Tensor,
    stream,
):
    _grouped_readout_tc(df, occ, wo0, wm0, wo1, wm1, am, go, gm).launch(
        grid=(
            (df.shape[0] + 15) // 16,
            occ.shape[1] * (gm.shape[3] + 1) * ((wo0.shape[1] + 63) // 64),
            1,
        ),
        block=(128, 1, 1),
        stream=stream,
    )
