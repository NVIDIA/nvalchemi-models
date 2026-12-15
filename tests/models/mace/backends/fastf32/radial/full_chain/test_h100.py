# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""H100 numerical and dynamic-row checks for fused MACE radial chains."""

from __future__ import annotations

import math

import pytest
import torch
from torch.nn import functional as F

from nvalchemi_models._kernels.fastf32.bf16x6 import pack_bf16x6_weights
from nvalchemi_models.models.mace._kernels.radial.exact_k64 import (
    prepare_exact_k64_projection,
)
from nvalchemi_models.models.mace._kernels.sm90 import (
    full_radial_backward as full_backward,
)
from nvalchemi_models.models.mace._kernels.sm90 import (
    full_radial_forward as full_forward,
)
from nvalchemi_models.nn._o3.nonlinear import _SILU_NORMALIZE2MOM as SILU_NORMALIZE2MOM


def _require_h100() -> torch.device:
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    device = torch.device("cuda", torch.cuda.current_device())
    if torch.cuda.get_device_capability(device) != (9, 0):
        pytest.skip("exact compute capability 9.0 is required")
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if torch.is_autocast_enabled("cuda"):
        raise RuntimeError("CUDA autocast must be disabled")
    return device


def _effective_weights(
    input_width: int,
    output_width: int,
    *,
    device: torch.device,
) -> tuple[torch.Tensor, ...]:
    generator = torch.Generator(device=device).manual_seed(input_width * 1009 + output_width)
    raw = (
        torch.randn((input_width, 64), device=device, generator=generator),
        torch.randn((64, 64), device=device, generator=generator),
        torch.randn((64, 64), device=device, generator=generator),
        torch.randn((64, output_width), device=device, generator=generator),
    )
    return tuple(weight / math.sqrt(float(weight.shape[0])) for weight in raw)


def _packs(
    weights: tuple[torch.Tensor, ...],
) -> tuple[tuple[torch.Tensor, ...], tuple[torch.Tensor, ...], object]:
    canonical = torch.zeros((3, 64, 64), dtype=torch.float32, device=weights[0].device)
    for index, weight in enumerate(weights[:3]):
        canonical[index, : weight.shape[0]].copy_(weight)
    hidden_dx = pack_bf16x6_weights(canonical, name="test hidden weights")
    hidden_forward = hidden_dx.transpose_last_two()
    final = prepare_exact_k64_projection(weights[3], name="test final weight")
    return (
        (hidden_forward.leading, hidden_forward.small, hidden_forward.tiny),
        (hidden_dx.leading, hidden_dx.small, hidden_dx.tiny),
        final,
    )


def _reference(
    source: torch.Tensor,
    weights: tuple[torch.Tensor, ...],
) -> tuple[torch.Tensor, torch.Tensor]:
    hidden = source
    derivatives = []
    for weight in weights[:3]:
        value = hidden @ weight
        sigmoid = torch.sigmoid(value)
        derivatives.append(sigmoid * (1.0 + value * (1.0 - sigmoid)) * SILU_NORMALIZE2MOM)
        hidden = F.silu(value) * SILU_NORMALIZE2MOM
    return hidden @ weights[3], torch.stack(derivatives, dim=1)


@pytest.mark.cuda
@pytest.mark.exact_capability(9, 0)
@pytest.mark.parametrize("rows", (1, 63, 64, 65))
@pytest.mark.parametrize(
    ("input_width", "output_width"),
    ((8, 384), (8, 512), (8, 1280), (10, 512), (10, 1280)),
)
def test_full_radial_forward_and_dx_match_strict_fp32(
    rows: int,
    input_width: int,
    output_width: int,
) -> None:
    device = _require_h100()
    weights = _effective_weights(input_width, output_width, device=device)
    hidden_forward, hidden_dx, final = _packs(weights)
    generator = torch.Generator(device=device).manual_seed(rows * 65537 + output_width)
    source = torch.randn((rows, input_width), device=device, generator=generator)
    grad_output = torch.randn((rows, output_width), device=device, generator=generator)

    expected_source = source.detach().clone().requires_grad_(True)
    expected_output, expected_derivatives = _reference(expected_source, weights)
    (expected_dx,) = torch.autograd.grad(expected_output, expected_source, grad_output)

    actual_output, actual_derivatives = full_forward.run_forward(
        source,
        *hidden_forward,
        *final._planes(final._forward),
    )
    actual_dx = full_backward.run_dx(
        grad_output,
        actual_derivatives,
        *final._planes(final._dx),
        *hidden_dx,
        input_width=input_width,
    )
    torch.cuda.synchronize(device)

    torch.testing.assert_close(actual_output, expected_output, rtol=5.0e-4, atol=5.0e-4)
    torch.testing.assert_close(
        actual_derivatives,
        expected_derivatives,
        rtol=5.0e-4,
        atol=5.0e-4,
    )
    torch.testing.assert_close(actual_dx, expected_dx, rtol=1.0e-3, atol=1.0e-3)


@pytest.mark.cuda
@pytest.mark.exact_capability(9, 0)
@pytest.mark.parametrize(
    ("input_width", "output_width"),
    ((8, 384), (8, 512), (8, 1280), (10, 512), (10, 1280)),
)
def test_dynamic_rows_reuse_one_full_and_tail_schedule_pair(
    input_width: int,
    output_width: int,
) -> None:
    device = _require_h100()
    weights = _effective_weights(input_width, output_width, device=device)
    hidden_forward, hidden_dx, final = _packs(weights)
    full_forward._CACHE.clear()
    full_backward._CACHE.clear()

    for rows in (64, 65, 127, 128, 63):
        source = torch.randn((rows, input_width), device=device)
        grad_output = torch.randn((rows, output_width), device=device)
        _, derivatives = full_forward.run_forward(
            source,
            *hidden_forward,
            *final._planes(final._forward),
        )
        full_backward.run_dx(
            grad_output,
            derivatives,
            *final._planes(final._dx),
            *hidden_dx,
            input_width=input_width,
        )

    torch.cuda.synchronize(device)
    assert full_forward.compiled_artifact_count() == 2
    assert full_backward.compiled_artifact_count() == 2
