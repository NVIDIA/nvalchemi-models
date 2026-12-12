# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Bitwise contracts for the SM80 UMA register and predicated-memory helpers."""

from __future__ import annotations

import pytest
import torch

cute = pytest.importorskip("cutlass.cute")

pytestmark = [
    pytest.mark.cuda(),
    pytest.mark.skipif(
        not torch.cuda.is_available(), reason="CUDA is required to compile CuTe kernels"
    ),
]


def test_sm80_uma_packed_residual_order_and_inactive_loads():
    """Catch swapped BF16 halves, changed residual rounding, and unguarded loads."""
    import cuda.bindings.driver as cuda
    import cutlass
    from cutlass.cute.runtime import from_dlpack

    from nvalchemi_models.models.uma._kernels.sm80.conv1 import backward_grouped as backward
    from nvalchemi_models.models.uma._kernels.sm80.conv1 import scheduled_forward as forward

    @cute.kernel
    def kernel(values: cute.Tensor, packed: cute.Tensor, loaded: cute.Tensor):
        tid, _, _ = cute.arch.thread_idx()
        x, y = values[tid, 0], values[tid, 1]
        f0, f1, f2 = forward.split_pair(x, y)
        b0, b1, b2 = backward._split_bf16x3(x, y)
        packed[tid, 0], packed[tid, 1], packed[tid, 2] = f0, f1, f2
        packed[tid, 3], packed[tid, 4], packed[tid, 5] = b0, b1, b2
        # An inactive null address must never be dereferenced. Distinct old
        # values also make loss/reordering of tied output operands visible.
        p0, p1 = forward.ld_f32x2_pred(cutlass.Int64(0), 0, x, y)
        q0, q1, q2, q3 = forward.ld_f32x4_pred(
            cutlass.Int64(0), 0, x, y, cutlass.Float32(17), cutlass.Float32(-19)
        )
        loaded[tid, 0], loaded[tid, 1] = p0, p1
        loaded[tid, 2], loaded[tid, 3] = q0, q1
        loaded[tid, 4], loaded[tid, 5] = q2, q3
        addr = values.iterator.toint() + cutlass.Int64(tid * 4 * 4)
        predicate = tid % 3 - 1
        guarded_addr = forward.sel(predicate != 0, addr, cutlass.Int64(0))
        a0, a1 = forward.ld_f32x2_pred(guarded_addr, predicate, 7.0, -8.0)
        v0, v1, v2, v3 = forward.ld_f32x4_pred(guarded_addr, predicate, 11.0, -12.0, 13.0, -14.0)
        loaded[tid, 6], loaded[tid, 7] = a0, a1
        loaded[tid, 8], loaded[tid, 9] = v0, v1
        loaded[tid, 10], loaded[tid, 11] = v2, v3

    @cute.jit
    def launch(values: cute.Tensor, packed: cute.Tensor, loaded: cute.Tensor, stream):
        kernel(values, packed, loaded).launch(grid=(1, 1, 1), block=(32, 1, 1), stream=stream)

    # Include RNE ties, signs, distinct exponent scales, and normal values
    # whose first and second residuals are both nonzero.
    values_cpu = (
        torch.tensor(
            [
                1.00390625,
                -2.01171875,
                17.0,
                19.0,
                3.1415927410125732,
                -0.3333333432674408,
                23.0,
                29.0,
                0.0,
                -0.0,
                31.0,
                37.0,
                12345.6787109375,
                -0.00012345678987912834,
                41.0,
                43.0,
            ],
            dtype=torch.float32,
        )
        .repeat(8)
        .reshape(32, 4)
    )
    values = values_cpu.cuda()
    packed = torch.empty((32, 6), dtype=torch.int32, device="cuda")
    loaded = torch.empty((32, 12), dtype=torch.float32, device="cuda")
    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    arguments = tuple(from_dlpack(tensor) for tensor in (values, packed, loaded))
    compiled = cute.compile(launch, *arguments, stream)
    compiled(*arguments, stream)

    residual = values_cpu[:, :2].clone()
    words = []
    for _ in range(3):
        component = residual.to(torch.bfloat16)
        halves = component.view(torch.int16).to(torch.int64) & 0xFFFF
        words.append((halves[:, 0] | (halves[:, 1] << 16)).to(torch.int32))
        residual = residual - component.float()
    expected_words = torch.stack(words, dim=1).repeat(1, 2)
    assert torch.equal(packed.cpu(), expected_words)
    expected_pairs = values_cpu[:, :2].clone()
    expected_quads = values_cpu.clone()
    inactive = torch.arange(32) % 3 == 1
    expected_pairs[inactive] = torch.tensor([7.0, -8.0])
    expected_quads[inactive] = torch.tensor([11.0, -12.0, 13.0, -14.0])
    expected_loads = torch.cat(
        (
            values_cpu[:, :2],
            values_cpu[:, :2],
            torch.tensor([17.0, -19.0]).expand(32, 2),
            expected_pairs,
            expected_quads,
        ),
        dim=1,
    )
    assert torch.equal(loaded.cpu().view(torch.int32), expected_loads.view(torch.int32))


def test_sm80_uma_bf16_pair_conversion_does_not_saturate():
    """Catch accidental use of CuTe's satfinite paired conversion helper."""
    import cuda.bindings.driver as cuda
    from cutlass.cute.runtime import from_dlpack

    from nvalchemi_models.models.uma._kernels.sm80.conv1.scheduled_forward import cvt_pack_bf16x2

    @cute.kernel
    def kernel(values: cute.Tensor, packed: cute.Tensor):
        tid, _, _ = cute.arch.thread_idx()
        packed[tid] = cvt_pack_bf16x2(values[tid, 1], values[tid, 0])

    @cute.jit
    def launch(values: cute.Tensor, packed: cute.Tensor, stream):
        kernel(values, packed).launch(grid=(1, 1, 1), block=(32, 1, 1), stream=stream)

    values = torch.tensor(
        [
            [torch.finfo(torch.float32).max, -torch.finfo(torch.float32).max],
            [float("inf"), -float("inf")],
            [0.0, -0.0],
            [1.00390625, -2.01171875],
        ],
        dtype=torch.float32,
        device="cuda",
    ).repeat(8, 1)
    packed = torch.empty((32,), dtype=torch.int32, device="cuda")
    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    arguments = tuple(from_dlpack(tensor) for tensor in (values, packed))
    compiled = cute.compile(launch, *arguments, stream)
    compiled(*arguments, stream)
    # Literal BF16 encodings: +/-infinity, signed zero, and RNE rounding.
    expected = (
        torch.tensor([0xFF807F80, 0xFF807F80, 0x80000000, 0xC0013F80], dtype=torch.int64)
        .to(torch.int32)
        .repeat(8)
    )
    assert torch.equal(packed.cpu(), expected)


def test_sm80_radial_streaming_store_only_writes_for_positive_flags():
    """Negative and zero store predicates preserve the destination bitwise."""
    import cuda.bindings.driver as cuda
    import cutlass
    from cutlass.cute.runtime import from_dlpack

    from nvalchemi_models.models.uma._kernels.sm80.radial_wigner.forward_common import (
        st_global_cs_v4_pred,
    )

    @cute.kernel
    def kernel(values: cute.Tensor, output: cute.Tensor):
        tid, _, _ = cute.arch.thread_idx()
        ptr = cute.make_ptr(
            cutlass.Float32,
            output.iterator.toint() + cutlass.Int64(tid) * 16,
            cute.AddressSpace.gmem,
            assumed_align=16,
        )
        st_global_cs_v4_pred(
            ptr,
            values[tid, 0],
            values[tid, 1],
            values[tid, 2],
            values[tid, 3],
            tid % 3 - 1,
        )

    @cute.jit
    def launch(values: cute.Tensor, output: cute.Tensor, stream):
        kernel(values, output).launch(grid=(1, 1, 1), block=(32, 1, 1), stream=stream)

    values_cpu = torch.arange(128, dtype=torch.float32).reshape(32, 4) / 8
    values_cpu[:, 0] = -0.0
    initial = torch.tensor([-31.0, 0.0, 37.0, -41.0]).expand(32, 4).clone()
    values = values_cpu.cuda()
    output = initial.cuda()
    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    arguments = tuple(from_dlpack(tensor) for tensor in (values, output))
    compiled = cute.compile(launch, *arguments, stream)
    compiled(*arguments, stream)
    expected = initial.clone()
    active = torch.arange(32) % 3 == 2
    expected[active] = values_cpu[active]
    assert torch.equal(output.cpu().view(torch.int32), expected.view(torch.int32))


def test_sm80_masked_load_preserves_nan_payloads_signed_zero_and_null_passthrough():
    """Both load widths preserve lane bits for signed predicates and inactive null pointers."""
    import cuda.bindings.driver as cuda
    import cutlass
    from cutlass.cute.runtime import from_dlpack

    from nvalchemi_models.models.uma._kernels.sm80.conv1 import scheduled_forward as forward

    @cute.kernel
    def kernel(source: cute.Tensor, old: cute.Tensor, result: cute.Tensor):
        tid, _, _ = cute.arch.thread_idx()
        predicate = tid % 3 - 1
        address = source.iterator.toint() + cutlass.Int64(tid * 16)
        guarded = forward.sel(predicate != 0, address, cutlass.Int64(0))
        o0, o1, o2, o3 = old[tid, 0], old[tid, 1], old[tid, 2], old[tid, 3]
        p0, p1 = forward.ld_f32x2_pred(guarded, predicate, o0, o1)
        q0, q1, q2, q3 = forward.ld_f32x4_pred(guarded, predicate, o0, o1, o2, o3)
        result[tid, 0], result[tid, 1] = p0, p1
        result[tid, 2], result[tid, 3] = q0, q1
        result[tid, 4], result[tid, 5] = q2, q3
        # An unconditional false mask at a null address must preserve all bits.
        u0, u1 = forward.ld_f32x2_pred(cutlass.Int64(0), 0, o0, o1)
        v0, v1, v2, v3 = forward.ld_f32x4_pred(cutlass.Int64(0), 0, o0, o1, o2, o3)
        result[tid, 6], result[tid, 7] = u0, u1
        result[tid, 8], result[tid, 9] = v0, v1
        result[tid, 10], result[tid, 11] = v2, v3

    @cute.jit
    def launch(source: cute.Tensor, old: cute.Tensor, result: cute.Tensor, stream):
        kernel(source, old, result).launch(grid=(1, 1, 1), block=(32, 1, 1), stream=stream)

    source_bits = (
        torch.tensor([0x3F812345, 0xC0234567, 0x7FC23456, 0x00000000], dtype=torch.int64)
        .to(torch.int32)
        .repeat(32, 1)
    )
    old_bits = (
        torch.tensor([0x80000000, 0x7FC12345, 0xFF800000, 0x3F000000], dtype=torch.int64)
        .to(torch.int32)
        .repeat(32, 1)
    )
    source, old = source_bits.view(torch.float32).cuda(), old_bits.view(torch.float32).cuda()
    result = torch.empty((32, 12), device="cuda", dtype=torch.float32)
    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    arguments = tuple(from_dlpack(tensor) for tensor in (source, old, result))
    compiled = cute.compile(launch, *arguments, stream)
    compiled(*arguments, stream)
    selected = source_bits.clone()
    selected[torch.arange(32) % 3 == 1] = old_bits[torch.arange(32) % 3 == 1]
    expected = torch.cat((selected[:, :2], selected, old_bits[:, :2], old_bits), dim=1)
    assert torch.equal(result.cpu().view(torch.int32), expected)
