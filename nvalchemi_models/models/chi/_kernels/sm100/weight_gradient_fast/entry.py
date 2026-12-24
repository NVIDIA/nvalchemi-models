# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CuTe DSL (sm100) entry of the fast weight gradient (``weight_gradient_fast``).

``run(a, b, trans, r, m, n, a_ld, a_off, b_ld, b_off, y)``: y (M, N) = A^T B with A[i, j] = a[a_off + i a_ld + j] (R x M)
and B[i, j] = b[b_off + i b_ld + j] (R x N) read IN PLACE from the flat fp32 buffers and split on chip: ``trans`` 3 =
two bf16 pieces each, ah.bh + ah.bl + al.bh. No host-side copy / cast / split of any operand; compiled kernels are the
only state kept."""

import three_term_persistent
import three_term_short_m
import torch


def run(a, b, trans, r, m, n, a_ld, a_off, b_ld, b_off, y):
    t = int(trans)
    R, M, N = int(r), int(m), int(n)
    ald, aoff, bld, boff = int(a_ld), int(a_off), int(b_ld), int(b_off)
    if t != 3:
        raise ValueError(f"trans must be 3 (the three-product split), got {trans}")
    if (
        a.dtype != torch.float32
        or b.dtype != torch.float32
        or y.dtype != torch.float32
        or not a.is_cuda
        or a.dim() != 1
        or b.dim() != 1
        or a.stride(0) != 1
        or b.stride(0) != 1
    ):
        raise ValueError("a, b must be flat contiguous fp32 CUDA buffers, y fp32")
    if tuple(y.shape) != (M, N) or y.stride(1) != 1 or y.stride(0) % 16 or y.data_ptr() % 16:
        raise ValueError(
            f"y {tuple(y.shape)} must be a row-major ({M}, {N}) fp32 matrix with 16-byte rows"
        )
    if not 1 <= R <= 32768 or M % 4 or not 4 <= M <= 524288 or N % 128 or not 256 <= N <= 32768:
        raise ValueError(f"R {R}, M {M}, N {N} outside the scope")
    if R * M >= 2**31 or R * N >= 2**31 or M * N >= 2**31:
        raise ValueError("R M, R N and M N must be below 2^31")
    if ald < M or ald % 4 or bld < N or bld % 4 or not 0 <= aoff <= 32768 or not 0 <= boff <= 32768:
        raise ValueError(
            f"a_ld {ald}, b_ld {bld} (>= M / N, multiples of 4), offsets {aoff}, {boff} (<= 32768)"
        )
    if a.numel() < aoff + (R - 1) * ald + M or b.numel() < boff + (R - 1) * bld + N:
        raise ValueError("a / b buffers shorter than their logical views")
    if (
        (a.data_ptr() - 4 * a.storage_offset()) % 16
        or (b.data_ptr() - 4 * b.storage_offset()) % 16
        or a.storage_offset() % 4
        or b.storage_offset() % 4
    ):
        raise ValueError("a / b buffers must start 16-byte aligned")
    engine = three_term_short_m if M <= 768 else three_term_persistent
    engine.gemm_x3s_flat(a, b, R, M, N, ald, aoff, bld, boff, y)
