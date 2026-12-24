# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""rows_last, ONE plain kernel for Hopper and Ampere, ec and sp: the layer's last row phases in one pass over (M, D) rows."""

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import BFloat16, Constexpr, Float32, Int32, Int64
from cutlass.cute.runtime import from_dlpack
from cutlass.utils import SmemAllocator

TPR = 128
WARPS = TPR // 32


@cute.jit
def _warp_sum(value: Float32):
    for i in cutlass.range_constexpr(5):
        value = value + cute.arch.shuffle_sync_bfly(value, offset=1 << i)
    return value


@cute.jit
def _row_sum(partial: Float32, sums: cute.Tensor, slot: Constexpr[int], warp: Int32, lane: Int32):
    partial = _warp_sum(partial)
    if lane == 0:
        sums[warp, slot] = partial
    cute.arch.barrier()
    total = Float32(0.0)
    for w in cutlass.range_constexpr(WARPS):
        total = total + sums[w, slot]
    return total


@cute.kernel
def _rows_kernel(
    eps: Float32,
    X: cute.Pointer,
    Y: cute.Pointer,
    A: cute.Pointer,
    B: cute.Pointer,
    S: cute.Pointer,
    Mask: cute.Pointer,
    V: cute.Pointer,
    N: cute.Pointer,
    pro: Constexpr[int],
    D: Constexpr[int],
    bf16: Constexpr[bool],
):
    tid, _, _ = cute.arch.thread_idx()
    row, _, _ = cute.arch.block_idx()
    lane, warp = tid % 32, tid // 32
    groups = (D + TPR * 4 - 1) // (TPR * 4)
    off = cute.assume(Int64(row) * D + tid * 4, divby=4)
    lay = cute.make_layout((4, groups), stride=(1, TPR * 4))
    gx = cute.make_tensor(X + off, lay)
    gy = cute.make_tensor(Y + off, lay)
    gv = cute.make_tensor(V + off, lay)
    gn = cute.make_tensor(N + off, lay)
    ga = cute.make_tensor(A + cute.assume(tid * 4, divby=4), lay)
    gb = cute.make_tensor(B + cute.assume(tid * 4, divby=4), lay)
    live = cute.make_tensor(Mask + row, cute.make_layout(1))[0] != 0
    x = cute.make_rmem_tensor((4, groups), Float32)
    y = cute.make_rmem_tensor((4, groups), Float32)
    a = cute.make_rmem_tensor((4, groups), Float32)
    b = cute.make_rmem_tensor((4, groups), Float32)
    ld = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), Float32, num_bits_per_copy=128)
    scale = Float32(1.0)
    if cutlass.const_expr(pro == 3):
        scale = cute.make_tensor(S, cute.make_layout(1))[0]
    for j in cutlass.range_constexpr(groups):
        if cutlass.const_expr((j + 1) * TPR * 4 <= D):
            cute.copy(ld, gx[None, j], x[None, j])
            cute.copy(ld, gy[None, j], y[None, j])
            cute.copy(ld, ga[None, j], a[None, j])
            cute.copy(ld, gb[None, j], b[None, j])
        else:
            x[None, j].fill(0.0)
            y[None, j].fill(0.0)
            a[None, j].fill(0.0)
            b[None, j].fill(0.0)
            if tid * 4 + j * (TPR * 4) < D:
                cute.copy(ld, gx[None, j], x[None, j])
                cute.copy(ld, gy[None, j], y[None, j])
                cute.copy(ld, ga[None, j], a[None, j])
                cute.copy(ld, gb[None, j], b[None, j])
    sums = SmemAllocator().allocate_tensor(Float32, cute.make_layout((WARPS, 2)))
    part = Float32(0.0)
    for j in cutlass.range_constexpr(groups):
        for k in cutlass.range_constexpr(4):
            part = cute.fma(y[k, j], y[k, j], part)
    inv_y = cute.rsqrt(
        cute.fma(_row_sum(part, sums, 0, warp, lane), Float32(1.0 / D), eps), approx=True
    )
    v = cute.make_rmem_tensor((4, groups), Float32)
    part = Float32(0.0)
    for j in cutlass.range_constexpr(groups):
        for k in cutlass.range_constexpr(4):
            val = Float32(
                cutlass.select_(
                    live, cute.fma(y[k, j] * inv_y, a[k, j], x[k, j]) * scale, Float32(0.0)
                )
            )
            v[k, j] = val
            part = cute.fma(val, val, part)
    for j in cutlass.range_constexpr(groups):
        if tid * 4 + j * (TPR * 4) < D:
            cute.copy(ld, v[None, j], gv[None, j])
    inv_v = cute.rsqrt(
        cute.fma(_row_sum(part, sums, 1, warp, lane), Float32(1.0 / D), eps), approx=True
    )
    n = cute.make_rmem_tensor((4, groups), Float32)
    for j in cutlass.range_constexpr(groups):
        for k in cutlass.range_constexpr(4):
            n[k, j] = Float32(cutlass.select_(live, (v[k, j] * inv_v) * b[k, j], Float32(0.0)))
    if cutlass.const_expr(bf16):
        nb = cute.make_rmem_tensor((4, groups), BFloat16)
        nb.store(n.load().to(BFloat16))
        st = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), BFloat16, num_bits_per_copy=64)
        for j in cutlass.range_constexpr(groups):
            if tid * 4 + j * (TPR * 4) < D:
                cute.copy(st, nb[None, j], gn[None, j])
    else:
        for j in cutlass.range_constexpr(groups):
            if tid * 4 + j * (TPR * 4) < D:
                cute.copy(ld, n[None, j], gn[None, j])


@cute.jit
def _launch(
    X: cute.Tensor,
    Y: cute.Tensor,
    A: cute.Tensor,
    B: cute.Tensor,
    S: cute.Tensor,
    Mask: cute.Tensor,
    V: cute.Tensor,
    N: cute.Tensor,
    eps: Float32,
    stream: cuda.CUstream,
    pro: Constexpr[int],
    D: Constexpr[int],
    bf16: Constexpr[bool],
):
    _rows_kernel(
        eps,
        X.iterator,
        Y.iterator,
        A.iterator,
        B.iterator,
        S.iterator,
        Mask.iterator,
        V.iterator,
        N.iterator,
        pro,
        D,
        bf16,
    ).launch(grid=(X.shape[0], 1, 1), block=(TPR, 1, 1), stream=stream)


_compiled = {}


def run(x_res, y_br, g_a, g_b, scalar, mask, eps, pro, v_out, xn):
    """One launch on the current stream; the operands are contiguous 16-byte aligned fp32 (``mask`` int32, ``xn`` fp32 or bf16), M rows of D."""
    d, bf16 = int(x_res.shape[1]), xn.dtype == torch.bfloat16
    key = (d, int(pro), bf16)
    tensors = (x_res, y_br, g_a, g_b, scalar, mask, v_out, xn)
    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    if key not in _compiled:
        views = [from_dlpack(t, assumed_align=16, enable_tvm_ffi=True) for t in tensors]
        for i in (0, 1, 6, 7):
            views[i] = views[i].mark_compact_shape_dynamic(mode=0, stride_order=(0, 1))
        views[5] = views[5].mark_layout_dynamic()
        _compiled[key] = cute.compile(
            _launch, *views, Float32(eps), stream, int(pro), d, bf16, options="--enable-tvm-ffi"
        )
    _compiled[key](*tensors, Float32(eps), stream)
