# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import pytest
import torch

from nvalchemi_models._kernels.fastf32.bf16x6.packed_weights import (
    PackedBF16x6Weights,
    pack_bf16x6_weights,
    split_fp32_tensor,
)


def _reference_planes(
    values: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    leading = values.to(torch.bfloat16)
    residual1 = values - leading.float()
    small = residual1.to(torch.bfloat16)
    tiny = (residual1 - small.float()).to(torch.bfloat16)
    return leading, small, tiny


def test_split_fp32_tensor_uses_exact_three_piece_rne_chain() -> None:
    values = torch.linspace(-1024.0, 1024.0, 8193, dtype=torch.float32).reshape(3, 2731)
    noncontiguous = values.mT.contiguous().mT
    assert not noncontiguous.is_contiguous()
    actual = split_fp32_tensor(noncontiguous)
    expected = _reference_planes(values)

    for actual_plane, expected_plane in zip(actual, expected, strict=True):
        assert actual_plane.dtype == torch.bfloat16
        assert actual_plane.is_contiguous()
        assert not actual_plane.is_inference()
        assert torch.equal(actual_plane, expected_plane)


def test_pack_uses_shared_two_buffer_layout_and_transposes_matrix_axes() -> None:
    values = torch.linspace(-2.0, 2.0, 2 * 3 * 5, dtype=torch.float32).reshape(2, 3, 5)
    leading, small, tiny = _reference_planes(values)

    with torch.inference_mode():
        packed = pack_bf16x6_weights(values)
        transposed = packed.transpose_last_two()

    assert packed.group_count == 2
    assert torch.equal(packed.leading, leading)
    assert torch.equal(packed.small, small)
    assert torch.equal(packed.tiny, tiny)
    assert torch.equal(transposed.leading, leading.transpose(-2, -1))
    assert torch.equal(transposed.small, small.transpose(-2, -1))
    assert torch.equal(transposed.tiny, tiny.transpose(-2, -1))
    assert transposed.leading.is_contiguous()
    assert transposed.residuals.is_contiguous()
    assert not transposed.leading.is_inference()
    assert not transposed.residuals.is_inference()


@pytest.mark.parametrize(
    ("values", "error", "message"),
    (
        (torch.zeros(2, 2, dtype=torch.float64), TypeError, "dtype torch.float32"),
        (
            torch.zeros(1, 2, 2, requires_grad=True),
            ValueError,
            "must be frozen",
        ),
        (torch.empty(0, 2, 2), ValueError, "at least one weight group"),
        (torch.tensor([[[float("nan")]]]), ValueError, "must be finite"),
    ),
)
def test_pack_rejects_invalid_weights(
    values: torch.Tensor,
    error: type[Exception],
    message: str,
) -> None:
    with pytest.raises(error, match=message):
        pack_bf16x6_weights(values)


def test_packed_value_rejects_inconsistent_residual_layout() -> None:
    with pytest.raises(ValueError, match="second and third planes"):
        PackedBF16x6Weights(
            leading=torch.zeros((2, 3, 5), dtype=torch.bfloat16),
            residuals=torch.zeros((3, 3, 5), dtype=torch.bfloat16),
        )
