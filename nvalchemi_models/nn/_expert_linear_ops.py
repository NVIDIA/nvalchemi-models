# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Registered segmented operations for graph-conditioned expert linear maps."""

from __future__ import annotations

import torch


def _read_segment_boundaries(
    batch_ptr: torch.Tensor,
    *,
    num_groups: int,
    num_rows: int,
    validate: bool,
) -> list[int]:
    """Read the full pointer vector once for one opaque segmented operation."""
    boundaries = batch_ptr.tolist()
    if validate:
        if boundaries[0] != 0:
            raise ValueError("batch_ptr must start at zero")
        if boundaries[-1] != num_rows:
            raise ValueError("batch_ptr must end at the row count")
        if any(end < start for start, end in zip(boundaries[:-1], boundaries[1:], strict=True)):
            raise ValueError("batch_ptr must be nondecreasing")
        if len(boundaries) != num_groups + 1:
            raise ValueError("batch_ptr must contain one more boundary than coefficient rows")
    return boundaries


@torch.library.custom_op("nvalchemi_models::expert_mixture_apply", mutates_args=())
def _expert_mixture_apply(
    inputs: torch.Tensor,
    weights: torch.Tensor,
    batch_ptr: torch.Tensor,
    validate: bool,
) -> torch.Tensor:
    """Apply one dense matrix product to each ragged row segment."""
    boundaries = _read_segment_boundaries(
        batch_ptr,
        num_groups=weights.shape[0],
        num_rows=inputs.shape[0],
        validate=validate,
    )
    output = inputs.new_empty((inputs.shape[0], weights.shape[2]))
    for group, (start, end) in enumerate(zip(boundaries[:-1], boundaries[1:], strict=True)):
        if start != end:
            output[start:end].copy_(inputs[start:end] @ weights[group])
    return output


@_expert_mixture_apply.register_fake
def _expert_mixture_apply_fake(
    inputs: torch.Tensor,
    weights: torch.Tensor,
    batch_ptr: torch.Tensor,
    validate: bool,
) -> torch.Tensor:
    del batch_ptr, validate
    return inputs.new_empty((inputs.shape[0], weights.shape[2]))


@torch.library.custom_op("nvalchemi_models::expert_mixture_stack", mutates_args=())
def _expert_mixture_stack(
    inputs: torch.Tensor,
    values: torch.Tensor,
    batch_ptr: torch.Tensor,
    validate: bool,
) -> torch.Tensor:
    """Stack one feature-transpose product for each ragged row segment."""
    num_groups = batch_ptr.shape[0] - 1
    boundaries = _read_segment_boundaries(
        batch_ptr,
        num_groups=num_groups,
        num_rows=inputs.shape[0],
        validate=validate,
    )
    output = inputs.new_zeros((num_groups, inputs.shape[1], values.shape[1]))
    for group, (start, end) in enumerate(zip(boundaries[:-1], boundaries[1:], strict=True)):
        if start != end:
            output[group].copy_(inputs[start:end].mT @ values[start:end])
    return output


@_expert_mixture_stack.register_fake
def _expert_mixture_stack_fake(
    inputs: torch.Tensor,
    values: torch.Tensor,
    batch_ptr: torch.Tensor,
    validate: bool,
) -> torch.Tensor:
    del validate
    return inputs.new_empty((batch_ptr.shape[0] - 1, inputs.shape[1], values.shape[1]))


def _expert_mixture_setup_context(
    ctx: torch.autograd.function.FunctionCtx,
    inputs: tuple[torch.Tensor, torch.Tensor, torch.Tensor, bool],
    output: torch.Tensor,
) -> None:
    del output
    ctx.save_for_backward(inputs[0], inputs[1], inputs[2])


def _expert_mixture_apply_backward(
    ctx: torch.autograd.function.FunctionCtx,
    grad_output: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, None, None]:
    inputs, weights, batch_ptr = ctx.saved_tensors
    grad_inputs = _expert_mixture_apply(grad_output, weights.mT, batch_ptr, False)
    grad_weights = _expert_mixture_stack(inputs, grad_output, batch_ptr, False)
    return grad_inputs, grad_weights, None, None


def _expert_mixture_stack_backward(
    ctx: torch.autograd.function.FunctionCtx,
    grad_output: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, None, None]:
    inputs, values, batch_ptr = ctx.saved_tensors
    grad_inputs = _expert_mixture_apply(values, grad_output.mT, batch_ptr, False)
    grad_values = _expert_mixture_apply(inputs, grad_output, batch_ptr, False)
    return grad_inputs, grad_values, None, None


torch.library.register_autograd(
    "nvalchemi_models::expert_mixture_apply",
    _expert_mixture_apply_backward,
    setup_context=_expert_mixture_setup_context,
)
torch.library.register_autograd(
    "nvalchemi_models::expert_mixture_stack",
    _expert_mixture_stack_backward,
    setup_context=_expert_mixture_setup_context,
)
