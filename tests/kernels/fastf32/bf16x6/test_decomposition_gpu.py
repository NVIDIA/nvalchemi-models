# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The packed split must preserve scalar RNE overflow and special values."""

import pytest
import torch

_ARCHITECTURES = (
    pytest.param((8, 0), id="sm80", marks=pytest.mark.exact_capability(8, 0)),
    pytest.param((9, 0), id="sm90", marks=pytest.mark.exact_capability(9, 0)),
)


@pytest.mark.parametrize("capability", _ARCHITECTURES)
def test_pair_split_matches_scalar_rne_at_overflow_and_subnormals(capability) -> None:
    """Reject saturation, swapped lanes, and changed finite residual bits."""
    assert torch.cuda.get_device_capability() == capability
    import cuda.bindings.driver as cuda
    import cutlass.cute as cute
    from cutlass.cute.runtime import from_dlpack

    from nvalchemi_models._kernels.fastf32.bf16x6.decomposition import (
        split_fp32,
        split_fp32_pair,
    )

    @cute.kernel
    def decompose(inputs: cute.Tensor, packed: cute.Tensor, scalar: cute.Tensor):
        pair = cute.arch.thread_idx()[0] + cute.arch.block_idx()[0] * 128
        index = pair * 2
        if index + 1 < inputs.shape[0]:
            first, second = inputs[index], inputs[index + 1]
            p00, p01, p10, p11, p20, p21 = split_fp32_pair(first, second)
            packed[index, 0], packed[index + 1, 0] = p00, p01
            packed[index, 1], packed[index + 1, 1] = p10, p11
            packed[index, 2], packed[index + 1, 2] = p20, p21
            s00, s10, s20 = split_fp32(first)
            s01, s11, s21 = split_fp32(second)
            scalar[index, 0], scalar[index + 1, 0] = s00, s01
            scalar[index, 1], scalar[index + 1, 1] = s10, s11
            scalar[index, 2], scalar[index + 1, 2] = s20, s21

    @cute.jit
    def launch(inputs, packed, scalar, stream: cuda.CUstream):
        decompose(inputs, packed, scalar).launch(
            grid=[cute.ceil_div(inputs.shape[0], 256), 1, 1],
            block=[128, 1, 1],
            stream=stream,
        )

    positive_bits = [
        0x00000000,  # Signed zeros and FP32/BF16 subnormal rounding boundaries.
        0x00000001,
        0x00007FFF,
        0x00008000,
        0x00008001,
        0x00010000,
        0x007FFFFF,
        0x00800000,
        0x3F812345,  # Ordinary values with three nonzero residual pieces.
        0x41D80625,
        0x7F7F0000,  # BF16 maximum and the exact RNE overflow threshold.
        0x7F7F7FFF,
        0x7F7F8000,
        0x7F7F8001,
        0x7F7FFFFF,
        0x7F800000,
        0x7FC12345,
        0x7F812345,
    ]
    # Adjacent lanes deliberately carry different magnitudes to expose reversal.
    bits = positive_bits + [bits | 0x80000000 for bits in positive_bits[::-1]]
    cases = torch.tensor(bits, dtype=torch.uint32).view(torch.float32)
    generator = torch.Generator().manual_seed(20261124)
    ordinary = (torch.rand(4096, generator=generator) - 0.5) * 2e6
    inputs = torch.cat((cases, ordinary)).cuda()
    packed = torch.empty((inputs.numel(), 3), dtype=torch.bfloat16, device=inputs.device)
    scalar = torch.empty_like(packed)
    views = [from_dlpack(tensor, assumed_align=16) for tensor in (inputs, packed, scalar)]
    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    compiled = cute.compile(launch, *views, stream)
    compiled(*views, stream)
    torch.cuda.current_stream().synchronize()

    def normalized_bits(tensor: torch.Tensor) -> torch.Tensor:
        words = tensor.cpu().view(torch.int16).to(torch.int32).bitwise_and(0xFFFF)
        # PTX does not specify NaN payloads; preserve every other output bit.
        return torch.where(words.bitwise_and(0x7FFF) > 0x7F80, 0x7FC0, words)

    actual_bits = normalized_bits(packed)
    expected_bits = normalized_bits(scalar)
    torch.testing.assert_close(actual_bits, expected_bits, rtol=0, atol=0)
    # Independent literals pin the RNE behavior rather than only comparing helpers.
    assert expected_bits[positive_bits.index(0x7F7F8000)].tolist() == [0x7F80, 0xFF80, 0x7FC0]
    assert expected_bits[positive_bits.index(0x7F800000)].tolist() == [0x7F80, 0x7FC0, 0x7FC0]
