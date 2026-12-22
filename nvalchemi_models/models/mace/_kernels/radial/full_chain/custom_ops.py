# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compiler-visible autograd boundary for the fused MACE radial chain."""

from __future__ import annotations

from typing import Any

import torch
from torch import Tensor

from nvalchemi_models._kernels.fastf32.validation import (
    check_guard_versions,
    check_parameter_binding,
    validate_cuda_autocast_disabled,
)
from nvalchemi_models.models.mace._kernels.radial.full_chain.shapes import (
    SUPPORTED_INPUT_WIDTHS,
    SUPPORTED_OUTPUT_WIDTHS,
)

_HIDDEN_WIDTH = 64
_LAYERS = 3
_WEIGHT_COUNT = 4


def _check_weight_bindings(
    bound_weights: list[Tensor],
    weight_binding_metadata: list[int],
    weight_binding_offsets: list[int],
    *,
    device: torch.device,
    input_width: int,
    output_width: int,
) -> None:
    """Check all four live checkpoint weights consumed by the fused packs."""
    if len(bound_weights) != _WEIGHT_COUNT or len(weight_binding_offsets) != _WEIGHT_COUNT + 1:
        raise RuntimeError("full-radial parameter binding metadata is inconsistent")
    if weight_binding_offsets[0] != 0 or weight_binding_offsets[-1] != len(weight_binding_metadata):
        raise RuntimeError("full-radial parameter binding offsets are inconsistent")
    widths = ((input_width, 64), (64, 64), (64, 64), (64, output_width))
    for index, (weight, (current_input_width, current_output_width)) in enumerate(
        zip(bound_weights, widths, strict=True)
    ):
        begin = weight_binding_offsets[index]
        end = weight_binding_offsets[index + 1]
        if begin >= end:
            raise RuntimeError("full-radial parameter binding offsets are not increasing")
        check_parameter_binding(
            weight,
            None,
            weight_binding_metadata[begin:end],
            [],
            input_width=current_input_width,
            output_width=current_output_width,
            device=device,
        )


@torch.library.custom_op(
    "nvalchemi_models::mace_fastf32_full_radial_chain_dx",
    mutates_args=(),
    device_types="cuda",
)
def full_radial_chain_dx(
    grad_output: Tensor,
    derivatives: Tensor,
    final_dx_p0: Tensor,
    final_dx_p1: Tensor,
    final_dx_p2: Tensor,
    hidden_dx_p0: Tensor,
    hidden_dx_p1: Tensor,
    hidden_dx_p2: Tensor,
    input_width: int,
    bound_weights: list[Tensor],
    weight_binding_metadata: list[int],
    weight_binding_offsets: list[int],
    guard_tensors: list[Tensor],
    guard_sentinels: list[Tensor],
) -> Tensor:
    """Apply the fused radial-chain input adjoint on exact pair rows."""
    validate_cuda_autocast_disabled()
    check_guard_versions(guard_tensors, guard_sentinels)
    if input_width not in SUPPORTED_INPUT_WIDTHS:
        raise ValueError("full-radial input width must be 8 or 10")
    if grad_output.ndim != 2 or int(grad_output.shape[1]) not in SUPPORTED_OUTPUT_WIDTHS:
        raise ValueError("full-radial grad_output must have width 384, 512, or 1280")
    _check_weight_bindings(
        bound_weights,
        weight_binding_metadata,
        weight_binding_offsets,
        device=grad_output.device,
        input_width=input_width,
        output_width=int(grad_output.shape[1]),
    )
    if not grad_output.is_contiguous():
        raise ValueError("full-radial grad_output must be contiguous")
    grad_input = grad_output.new_empty((grad_output.shape[0], input_width))
    from nvalchemi_models.models.mace._kernels.sm90.full_radial_backward import run_dx_into

    return run_dx_into(
        grad_output.detach(),
        derivatives,
        final_dx_p0,
        final_dx_p1,
        final_dx_p2,
        hidden_dx_p0,
        hidden_dx_p1,
        hidden_dx_p2,
        grad_input,
    )


@full_radial_chain_dx.register_fake
def _fake_full_radial_chain_dx(
    grad_output: Tensor,
    derivatives: Tensor,
    final_dx_p0: Tensor,
    final_dx_p1: Tensor,
    final_dx_p2: Tensor,
    hidden_dx_p0: Tensor,
    hidden_dx_p1: Tensor,
    hidden_dx_p2: Tensor,
    input_width: int,
    bound_weights: list[Tensor],
    weight_binding_metadata: list[int],
    weight_binding_offsets: list[int],
    guard_tensors: list[Tensor],
    guard_sentinels: list[Tensor],
) -> Tensor:
    del derivatives, final_dx_p0, final_dx_p1, final_dx_p2
    del hidden_dx_p0, hidden_dx_p1, hidden_dx_p2
    del bound_weights, weight_binding_metadata, weight_binding_offsets
    del guard_tensors, guard_sentinels
    return grad_output.new_empty((grad_output.shape[0], input_width))


@torch.library.custom_op(
    "nvalchemi_models::mace_fastf32_full_radial_chain",
    mutates_args=(),
    device_types="cuda",
)
def full_radial_chain(
    source: Tensor,
    hidden_forward_p0: Tensor,
    hidden_forward_p1: Tensor,
    hidden_forward_p2: Tensor,
    hidden_dx_p0: Tensor,
    hidden_dx_p1: Tensor,
    hidden_dx_p2: Tensor,
    final_forward_p0: Tensor,
    final_forward_p1: Tensor,
    final_forward_p2: Tensor,
    final_dx_p0: Tensor,
    final_dx_p1: Tensor,
    final_dx_p2: Tensor,
    input_width: int,
    output_width: int,
    bound_weights: list[Tensor],
    weight_binding_metadata: list[int],
    weight_binding_offsets: list[int],
    guard_tensors: list[Tensor],
    guard_sentinels: list[Tensor],
) -> tuple[Tensor, Tensor]:
    """Evaluate the fused radial MLP and save its three SiLU derivatives."""
    validate_cuda_autocast_disabled()
    check_guard_versions(guard_tensors, guard_sentinels)
    if input_width not in SUPPORTED_INPUT_WIDTHS:
        raise ValueError("full-radial input width must be 8 or 10")
    if source.ndim != 2 or source.shape[1] != input_width:
        raise ValueError(f"full-radial source must have shape [rows, {input_width}]")
    if output_width not in SUPPORTED_OUTPUT_WIDTHS:
        raise ValueError("full-radial output width must be 384, 512, or 1280")
    _check_weight_bindings(
        bound_weights,
        weight_binding_metadata,
        weight_binding_offsets,
        device=source.device,
        input_width=input_width,
        output_width=output_width,
    )
    output = source.new_empty((source.shape[0], output_width))
    derivatives = source.new_empty((source.shape[0], _LAYERS, _HIDDEN_WIDTH))
    from nvalchemi_models.models.mace._kernels.sm90.full_radial_forward import run_forward_into

    return run_forward_into(
        source.detach(),
        derivatives,
        hidden_forward_p0,
        hidden_forward_p1,
        hidden_forward_p2,
        final_forward_p0,
        final_forward_p1,
        final_forward_p2,
        output,
    )


@full_radial_chain.register_fake
def _fake_full_radial_chain(
    source: Tensor,
    hidden_forward_p0: Tensor,
    hidden_forward_p1: Tensor,
    hidden_forward_p2: Tensor,
    hidden_dx_p0: Tensor,
    hidden_dx_p1: Tensor,
    hidden_dx_p2: Tensor,
    final_forward_p0: Tensor,
    final_forward_p1: Tensor,
    final_forward_p2: Tensor,
    final_dx_p0: Tensor,
    final_dx_p1: Tensor,
    final_dx_p2: Tensor,
    input_width: int,
    output_width: int,
    bound_weights: list[Tensor],
    weight_binding_metadata: list[int],
    weight_binding_offsets: list[int],
    guard_tensors: list[Tensor],
    guard_sentinels: list[Tensor],
) -> tuple[Tensor, Tensor]:
    del hidden_forward_p0, hidden_forward_p1, hidden_forward_p2
    del hidden_dx_p0, hidden_dx_p1, hidden_dx_p2
    del final_forward_p0, final_forward_p1, final_forward_p2
    del final_dx_p0, final_dx_p1, final_dx_p2
    del bound_weights, weight_binding_metadata, weight_binding_offsets
    del guard_tensors, guard_sentinels
    return (
        source.new_empty((source.shape[0], output_width)),
        source.new_empty((source.shape[0], _LAYERS, _HIDDEN_WIDTH)),
    )


def _setup_context(
    ctx: Any,
    inputs: tuple[Any, ...],
    output: tuple[Tensor, Tensor],
) -> None:
    hidden_dx = inputs[4:7]
    final_dx = inputs[10:13]
    input_width = inputs[13]
    bound_weights = inputs[15]
    weight_binding_metadata = inputs[16]
    weight_binding_offsets = inputs[17]
    guard_tensors = inputs[18]
    guard_sentinels = inputs[19]
    _activated, derivatives = output
    ctx.weight_binding_metadata = weight_binding_metadata
    ctx.weight_binding_offsets = weight_binding_offsets
    ctx.input_width = input_width
    ctx.guard_count = len(guard_tensors)
    ctx.set_materialize_grads(False)
    ctx.mark_non_differentiable(derivatives)
    ctx.save_for_backward(
        *final_dx,
        *hidden_dx,
        derivatives,
        *bound_weights,
        *guard_tensors,
        *guard_sentinels,
    )


def _backward(
    ctx: Any,
    grad_output: Tensor,
    grad_derivatives: Tensor | None,
) -> tuple[Any, ...]:
    del grad_derivatives
    final_dx_p0, final_dx_p1, final_dx_p2 = ctx.saved_tensors[:3]
    hidden_dx_p0, hidden_dx_p1, hidden_dx_p2 = ctx.saved_tensors[3:6]
    derivatives = ctx.saved_tensors[6]
    bound_weights = list(ctx.saved_tensors[7:11])
    guard_begin = 11
    guard_end = guard_begin + ctx.guard_count
    guard_tensors = list(ctx.saved_tensors[guard_begin:guard_end])
    guard_sentinels = list(ctx.saved_tensors[guard_end : guard_end + ctx.guard_count])
    grad_source = full_radial_chain_dx(
        grad_output.contiguous(),
        derivatives,
        final_dx_p0,
        final_dx_p1,
        final_dx_p2,
        hidden_dx_p0,
        hidden_dx_p1,
        hidden_dx_p2,
        ctx.input_width,
        bound_weights,
        ctx.weight_binding_metadata,
        ctx.weight_binding_offsets,
        guard_tensors,
        guard_sentinels,
    )
    return (
        grad_source,
        *(None for _ in range(14)),
        [None] * len(bound_weights),
        None,
        None,
        [None] * ctx.guard_count,
        [None] * ctx.guard_count,
    )


full_radial_chain.register_autograd(_backward, setup_context=_setup_context)

__all__ = ("full_radial_chain", "full_radial_chain_dx")
