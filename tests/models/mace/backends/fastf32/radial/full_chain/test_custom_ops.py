# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU-safe fake-tensor and autograd ABI tests for fused radial chains."""

from __future__ import annotations

import pytest
import torch

import nvalchemi_models.models.mace._kernels.radial.full_chain.custom_ops as custom_ops


def _planes() -> tuple[torch.Tensor, ...]:
    return tuple(torch.empty(0) for _ in range(6))


@pytest.mark.parametrize(
    ("input_width", "output_width"),
    ((8, 384), (8, 512), (8, 1280), (10, 512), (10, 1280)),
)
def test_fake_forward_retains_descriptor_widths(
    input_width: int,
    output_width: int,
) -> None:
    source = torch.empty((17, input_width), dtype=torch.float32)
    hidden_planes = _planes()
    final_planes = _planes()

    output, derivatives = custom_ops._fake_full_radial_chain(
        source,
        *hidden_planes,
        *final_planes,
        input_width,
        output_width,
        [],
        [],
        [],
        [],
        [],
    )

    assert output.shape == (17, output_width)
    assert derivatives.shape == (17, 3, 64)
    assert output.dtype is source.dtype
    assert derivatives.dtype is source.dtype


@pytest.mark.parametrize(
    ("input_width", "output_width"),
    ((8, 384), (8, 512), (8, 1280), (10, 512), (10, 1280)),
)
def test_fake_dx_returns_descriptor_input_width(
    input_width: int,
    output_width: int,
) -> None:
    grad_output = torch.empty((19, output_width), dtype=torch.float32)
    derivatives = torch.empty((19, 3, 64), dtype=torch.float32)
    final_dx = tuple(torch.empty(0) for _ in range(3))
    hidden_dx = tuple(torch.empty(0) for _ in range(3))

    grad_input = custom_ops._fake_full_radial_chain_dx(
        grad_output,
        derivatives,
        *final_dx,
        *hidden_dx,
        input_width,
        [],
        [],
        [],
        [],
        [],
    )

    assert grad_input.shape == (19, input_width)
    assert grad_input.dtype is grad_output.dtype


@pytest.mark.parametrize("input_width", (8, 10))
def test_autograd_context_and_backward_preserve_input_width(
    monkeypatch: pytest.MonkeyPatch,
    input_width: int,
) -> None:
    rows, output_width = 5, 512
    source = torch.empty((rows, input_width))
    hidden_forward = tuple(torch.empty(0) for _ in range(3))
    hidden_dx = tuple(torch.empty(0) for _ in range(3))
    final_forward = tuple(torch.empty(0) for _ in range(3))
    final_dx = tuple(torch.empty(0) for _ in range(3))
    weights = [torch.empty(0) for _ in range(4)]
    guards = [torch.empty(0), torch.empty(0)]
    sentinels = [torch.empty(0), torch.empty(0)]
    output = torch.empty((rows, output_width))
    derivatives = torch.empty((rows, 3, 64))

    class _Context:
        def set_materialize_grads(self, value: bool) -> None:
            self.materialize_grads = value

        def mark_non_differentiable(self, value: torch.Tensor) -> None:
            self.non_differentiable = value

        def save_for_backward(self, *values: torch.Tensor) -> None:
            self.saved_tensors = values

    ctx = _Context()
    inputs = (
        source,
        *hidden_forward,
        *hidden_dx,
        *final_forward,
        *final_dx,
        input_width,
        output_width,
        weights,
        [1, 2, 3, 4],
        [0, 1, 2, 3, 4],
        guards,
        sentinels,
    )
    custom_ops._setup_context(ctx, inputs, (output, derivatives))

    assert ctx.input_width == input_width
    assert ctx.guard_count == 2
    assert ctx.materialize_grads is False
    assert ctx.non_differentiable is derivatives

    observed: dict[str, object] = {}

    def fake_dx(
        grad_output: torch.Tensor,
        saved_derivatives: torch.Tensor,
        *_args: object,
    ) -> torch.Tensor:
        observed["grad_output"] = grad_output
        observed["derivatives"] = saved_derivatives
        observed["input_width"] = _args[6]
        return grad_output.new_empty((grad_output.shape[0], int(_args[6])))

    monkeypatch.setattr(custom_ops, "full_radial_chain_dx", fake_dx)
    grad_output = torch.empty((rows, output_width))
    result = custom_ops._backward(ctx, grad_output, None)

    assert len(result) == len(inputs)
    assert result[0].shape == (rows, input_width)
    assert all(item is None for item in result[1:15])
    assert result[15] == [None] * len(weights)
    assert result[16:18] == (None, None)
    assert result[18] == [None] * len(guards)
    assert result[19] == [None] * len(sentinels)
    assert observed["grad_output"] is grad_output
    assert observed["derivatives"] is derivatives
    assert observed["input_width"] == input_width
