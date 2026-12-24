# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CuTe readout with one CTA per row and register-retained norm intermediates."""

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import Float32
from cutlass.cute.runtime import from_dlpack
from cutlass.utils import SmemAllocator
from gemm_tc import gemm_tc, grouped_readout_tc


@cute.jit
def _warp_sum(v: Float32):
    for j in cutlass.range_constexpr(5):
        v = v + cute.arch.shuffle_sync_bfly(v, 16 >> j)
    return v


@cute.jit
def _sigmoid(v: Float32):
    e = cute.exp2(-v * Float32(1.4426950408889634), approx=True)
    return cute.rcp(Float32(1.0) + e, approx=True)


@cute.jit
def _cta_sum2(v0: Float32, v1: Float32, parts: cute.Tensor, tid: cutlass.Int32):
    w0 = _warp_sum(v0)
    w1 = _warp_sum(v1)
    if tid % 32 == 0:
        parts[tid // 32, 0] = w0
        parts[tid // 32, 1] = w1
    cute.arch.sync_threads()
    a0 = (parts[0, 0] + parts[1, 0]) + (parts[2, 0] + parts[3, 0])
    a1 = (parts[0, 1] + parts[1, 1]) + (parts[2, 1] + parts[3, 1])
    return a0, a1


@cute.kernel
def _norm01(
    dx0: cute.Tensor,
    dxn0: cute.Tensor,
    x0: cute.Tensor,
    node: cute.Tensor,
    gin: cute.Tensor,
    gn: cute.Tensor,
    am: cute.Tensor,
    out: cute.Tensor,
    eps: Float32,
    D: cutlass.Constexpr,
):
    row, _, _ = cute.arch.block_idx()
    tid, _, _ = cute.arch.thread_idx()
    smem = SmemAllocator()
    part0 = smem.allocate_tensor(Float32, cute.make_layout((4, 2), stride=(2, 1)))
    part1 = smem.allocate_tensor(Float32, cute.make_layout((4, 2), stride=(2, 1)))
    fv = cute.make_rmem_tensor((D // 128,), Float32)
    fgc = cute.make_rmem_tensor((D // 128,), Float32)
    fd = cute.make_rmem_tensor((D // 128,), Float32)
    sx = Float32(0.0)
    sxc = Float32(0.0)
    for j in cutlass.range_constexpr(D // 128):
        k = tid + 128 * j
        x = x0[row, k]
        gc = gin[k] * dxn0[row, k]
        fv[j] = x
        fgc[j] = gc
        fd[j] = dx0[row, k]
        sx = cute.fma(x, x, sx)
        sxc = cute.fma(x, gc, sxc)
    tx, tc = _cta_sum2(sx, sxc, part0, tid)
    rx = cute.rsqrt(tx / Float32(D) + eps)
    xc = tc / Float32(D)
    sn = Float32(0.0)
    snc = Float32(0.0)
    for j in cutlass.range_constexpr(D // 128):
        k = tid + 128 * j
        d = fd[j] + rx * (fgc[j] - fv[j] * rx * rx * xc)
        z = node[row, k]
        s = _sigmoid(z)
        v = z * s
        gc = gn[k] * d
        fv[j] = v
        fgc[j] = gc
        fd[j] = s * (Float32(1.0) + z * (Float32(1.0) - s))
        sn = cute.fma(v, v, sn)
        snc = cute.fma(v, gc, snc)
    tn, tnc = _cta_sum2(sn, snc, part1, tid)
    rn = cute.rsqrt(tn / Float32(D) + eps)
    nc = tnc / Float32(D)
    for j in cutlass.range_constexpr(D // 128):
        k = tid + 128 * j
        result = rn * (fgc[j] - fv[j] * rn * rn * nc) * fd[j]
        if am[row] == 0:
            result = Float32(0.0)
        out[row, k] = result


@cute.kernel
def _norm2(
    ddn: cute.Tensor,
    p2: cute.Tensor,
    gain: cute.Tensor,
    am: cute.Tensor,
    out: cute.Tensor,
    eps: Float32,
    D: cutlass.Constexpr,
):
    row, _, _ = cute.arch.block_idx()
    tid, _, _ = cute.arch.thread_idx()
    smem = SmemAllocator()
    parts = smem.allocate_tensor(Float32, cute.make_layout((4, 2), stride=(2, 1)))
    fv = cute.make_rmem_tensor((D // 128,), Float32)
    fgc = cute.make_rmem_tensor((D // 128,), Float32)
    fd = cute.make_rmem_tensor((D // 128,), Float32)
    sv = Float32(0.0)
    sc = Float32(0.0)
    for j in cutlass.range_constexpr(D // 128):
        k = tid + 128 * j
        z = p2[row, k]
        s = _sigmoid(z)
        v = z * s
        gc = gain[k] * ddn[row, k]
        fv[j] = v
        fgc[j] = gc
        fd[j] = s * (Float32(1.0) + z * (Float32(1.0) - s))
        sv = cute.fma(v, v, sv)
        sc = cute.fma(v, gc, sc)
    tv, tc = _cta_sum2(sv, sc, parts, tid)
    r = cute.rsqrt(tv / Float32(D) + eps)
    vc = tc / Float32(D)
    for j in cutlass.range_constexpr(D // 128):
        k = tid + 128 * j
        result = r * (fgc[j] - fv[j] * r * r * vc) * fd[j]
        if am[row] == 0:
            result = Float32(0.0)
        out[row, k] = result


@cute.jit
def _host(
    dx0: cute.Tensor,
    dxn0: cute.Tensor,
    x0: cute.Tensor,
    occ: cute.Tensor,
    h: cute.Tensor,
    p2: cute.Tensor,
    node: cute.Tensor,
    am: cute.Tensor,
    wm0: cute.Tensor,
    wo0: cute.Tensor,
    wm1: cute.Tensor,
    wo1: cute.Tensor,
    w1: cute.Tensor,
    w2: cute.Tensor,
    gd: cute.Tensor,
    wn: cute.Tensor,
    gn: cute.Tensor,
    gi: cute.Tensor,
    eps: Float32,
    go: cute.Tensor,
    gm: cute.Tensor,
    a: cute.Tensor,
    b: cute.Tensor,
    c: cute.Tensor,
    dh: cute.Tensor,
    df: cute.Tensor,
    stream,
):
    M = x0.shape[0]
    D = x0.shape[1]
    _norm01(dx0, dxn0, x0, node, gi, gn, am, a, eps, D).launch(
        grid=(M, 1, 1), block=(128, 1, 1), stream=stream
    )
    gemm_tc(a, wn, h, b, D, D, D, False, stream)
    _norm2(b, p2, gd, am, c, eps, D).launch(grid=(M, 1, 1), block=(128, 1, 1), stream=stream)
    gemm_tc(c, w2, h, dh, D, 1024, 0, True, stream)
    gemm_tc(dh, w1, h, df, 1024, 4096, 0, False, stream)
    grouped_readout_tc(df, occ, wo0, wm0, wo1, wm1, am, go, gm, stream)


_CACHE = {}


def run(
    dx0,
    dxn0,
    x0,
    occ,
    h_pre,
    p2_pre,
    node_pre,
    amask,
    w_mom0,
    w_occ0,
    w_mom1,
    w_occ1,
    w_post1,
    w_post2,
    g_disp,
    w_node,
    g_node,
    g_in0,
    eps,
    gocc,
    gmom,
):
    m, d = x0.shape
    a = torch.empty((m, d), dtype=torch.float32, device=x0.device)
    b = torch.empty((m, d), dtype=torch.float32, device=x0.device)
    c = torch.empty((m, d), dtype=torch.float32, device=x0.device)
    dh = torch.empty((m, 1024), dtype=torch.float32, device=x0.device)
    df = torch.empty((m, 4096), dtype=torch.float32, device=x0.device)
    tensors = (
        dx0,
        dxn0,
        x0,
        occ.view(m, 2, 128),
        h_pre,
        p2_pre,
        node_pre,
        amask.view(m),
        w_mom0,
        w_occ0,
        w_mom1,
        w_occ1,
        w_post1,
        w_post2,
        g_disp,
        w_node,
        g_node,
        g_in0,
    )
    args = (
        tuple(from_dlpack(t) for t in tensors)
        + (Float32(eps),)
        + tuple(
            from_dlpack(t) for t in (gocc.view(m, 2, 128), gmom.view(m, 2, 128, 3), a, b, c, dh, df)
        )
    )
    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    key = (m, d)
    fn = _CACHE.get(key)
    if fn is None:
        fn = cute.compile(_host, *args, stream)
        _CACHE[key] = fn
    fn(*args, stream)
