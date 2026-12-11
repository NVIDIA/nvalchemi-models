# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: PLC0415 -- Import CuTe only after checking for an SM90 CUDA device.

"""Bit-level contracts for SM90 Conv1 and radial-Wigner primitives."""

from __future__ import annotations

import pytest
import torch

pytestmark = pytest.mark.cuda


@pytest.fixture
def sm90_primitives():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0):
        pytest.skip("NVIDIA SM90 GPU required")
    import cutlass
    import cutlass.cute as cute
    from cutlass.cute.runtime import from_dlpack

    from nvalchemi_models.models.uma._kernels.sm90.conv1 import forward

    return cutlass, cute, from_dlpack, forward


def test_sm90_packed_conversion_and_ftz_math(sm90_primitives):
    """Catch swapped packed lanes, saturation, numeric casts, or lost FTZ."""
    cutlass, cute, from_dlpack, forward = sm90_primitives

    @cute.kernel
    def kernel(pairs, args, packed, results):
        tidx, _, _ = cute.arch.thread_idx()
        if tidx < 7:
            high = pairs[tidx, 0].to(cutlass.Float16)
            low = pairs[tidx, 1].to(cutlass.Float16)
            packed[tidx] = forward.pack_f16x2(high, low)
            results[tidx, 0] = forward.ex2_approx(args[tidx, 0])
            results[tidx, 1] = forward.rcp_approx(args[tidx, 1])

    @cute.jit
    def launch(pairs, args, packed, results):
        kernel(pairs, args, packed, results).launch(grid=(1, 1, 1), block=(32, 1, 1))

    largest = torch.finfo(torch.float32).max
    pairs = torch.tensor(
        [
            [1.0, 2.0],
            [1.0 + 2.0**-11, 1.0 + 3.0 * 2.0**-11],
            [-0.0, 0.0],
            [largest, -largest],
            [float("inf"), -float("inf")],
            [2.0**-24, 2.0**-25],
            [0.0, 0.0],
        ],
        dtype=torch.float32,
        device="cuda",
    )
    args = torch.tensor(
        [
            [0.0, 1.0],
            [1.0, 2.0],
            [-1.0, -2.0],
            [-126.0, 2.0**-149],
            [-127.0, -(2.0**-149)],
            [-float("inf"), float("inf")],
            [float("inf"), -float("inf")],
        ],
        dtype=torch.float32,
        device="cuda",
    )
    packed = torch.empty(7, dtype=torch.int32, device="cuda")
    results = torch.empty((7, 2), dtype=torch.float32, device="cuda")
    tensors = tuple(from_dlpack(t, assumed_align=16) for t in (pairs, args, packed, results))
    cute.compile(launch, *tensors)(*tensors)
    expected_packed = torch.tensor(
        [0x3C004000, 0x3C003C02, -0x80000000, 0x7C00FC00, 0x7C00FC00, 0x00010000, 0],
        dtype=torch.int32,
    )
    expected_results = torch.tensor(
        [
            [1.0, 1.0],
            [2.0, 0.5],
            [0.5, -0.5],
            [2.0**-126, float("inf")],
            [0.0, -float("inf")],
            [0.0, 0.0],
            [float("inf"), -0.0],
        ],
        dtype=torch.float32,
    )
    assert torch.equal(packed.cpu(), expected_packed)
    assert torch.equal(results.cpu().view(torch.int32), expected_results.view(torch.int32))


def test_sm90_vector_memory_preserves_lane_bits(sm90_primitives):
    """Catch wrong address spaces, vector offsets, or dropped vector lanes."""
    cutlass, cute, from_dlpack, forward = sm90_primitives
    from cutlass.memory import SmemAllocator

    @cute.kernel
    def kernel(source, output):
        tidx, _, _ = cute.arch.thread_idx()
        shared_bias = SmemAllocator().allocate_tensor(cutlass.Float32, cute.make_layout((128,)), 16)
        for item in cutlass.range_constexpr(4):
            shared_bias[4 * tidx + item] = source[4 * tidx + item]
        cute.arch.barrier()
        values = cute.make_rmem_tensor(cute.make_layout((8,)), cutlass.Float32)
        policy = forward.make_policy("evict_first")
        src_addr = source.iterator.toint() + cutlass.Int64(tidx) * 16
        forward.prefetch_l1(src_addr)
        forward.ldg_v4h(src_addr, values, 4, policy)
        forward.lds_v4(shared_bias.iterator.toint() + cutlass.Int32(tidx) * 16, values, 0)
        dst_addr = output.iterator.toint() + cutlass.Int64(tidx) * 16
        forward.stg_v4h(dst_addr, values, 4, policy)
        # Both the hinted global load and the shared bias-cache load must
        # independently preserve all four lanes.
        forward.stg_v4h(dst_addr + 128 * 4, values, 0, forward.make_policy("evict_normal"))

    @cute.jit
    def launch(source, output):
        kernel(source, output).launch(grid=(1, 1, 1), block=(32, 1, 1))

    bits = torch.tensor(
        [0, -0x80000000, 1, 0x7F800000, -0x800000, 0x7FC01234, 0x3F800001, -1] * 16,
        dtype=torch.int32,
        device="cuda",
    )
    source = bits.view(torch.float32)
    output = torch.empty((2, 128), dtype=torch.float32, device="cuda")
    tensors = tuple(from_dlpack(t, assumed_align=16) for t in (source, output))
    cute.compile(launch, *tensors)(*tensors)
    assert torch.equal(output.view(torch.int32), bits.expand(2, -1))


def test_sm90_radial_vector_load_and_reduction(sm90_primitives):
    """Preserve node/row offsets and all four lanes under contended reductions."""
    cutlass, cute, from_dlpack, forward = sm90_primitives
    from nvalchemi_models.models.uma._kernels.sm90.radial_wigner import backward

    @cute.kernel
    def kernel(source, loaded, output):
        lane, _, _ = cute.arch.thread_idx()
        block, _, _ = cute.arch.block_idx()
        layout = cute.make_layout((2, 4, (4, 32)), stride=(512, 128, (1, 4)))
        x_r = cute.make_tensor(source.iterator, layout)
        gx_r = cute.make_tensor(output.iterator, layout)
        fragments = [
            cute.make_rmem_tensor((4,), cutlass.Float32),
            cute.make_rmem_tensor((4,), cutlass.Float32),
        ]
        backward._x_load(x_r, 1, 1, 2, lane, fragments)
        for row in cutlass.range_constexpr(2):
            for item in cutlass.range_constexpr(4):
                loaded[block, row, lane * 4 + item] = fragments[row][item]
        policy = forward.make_policy("evict_last")
        backward._deposit(gx_r, 1, 1, 2, lane, fragments, policy)

    @cute.jit
    def launch(source, loaded, output):
        kernel(source, loaded, output).launch(grid=(2, 1, 1), block=(32, 1, 1))

    source = torch.arange(1024, dtype=torch.float32, device="cuda").reshape(2, 4, 128)
    source = source - 512
    loaded = torch.empty((2, 2, 128), dtype=torch.float32, device="cuda")
    output = torch.full_like(source, -7)
    tensors = tuple(from_dlpack(t, assumed_align=16) for t in (source, loaded, output))
    cute.compile(launch, *tensors)(*tensors)
    assert torch.equal(loaded, source[1, 1:3].expand(2, -1, -1))
    expected = torch.full_like(source, -7)
    expected[1, 1:3] += source[1, 1:3] * 2
    assert torch.equal(output, expected)
