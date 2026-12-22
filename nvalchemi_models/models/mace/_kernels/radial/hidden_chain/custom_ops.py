# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Autograd boundary for the SM80 hidden radial chain."""

from __future__ import annotations

from typing import Any

import torch
from torch import Tensor

from nvalchemi_models._kernels.fastf32.validation import (
    check_guard_versions,
    check_parameter_binding,
    validate_cuda_autocast_disabled,
)

_INPUT_WIDTH = 10
_HIDDEN_WIDTH = 64
_HIDDEN_LAYERS = 3
_WEIGHT_COUNT = 3


def _check_weight_bindings(
    bound_weights: list[Tensor],
    weight_binding_metadata: list[int],
    weight_binding_offsets: list[int],
    *,
    device: torch.device,
) -> None:
    if len(bound_weights) != _WEIGHT_COUNT or len(weight_binding_offsets) != _WEIGHT_COUNT + 1:
        raise RuntimeError("hidden-radial parameter binding metadata is inconsistent")
    if weight_binding_offsets[0] != 0 or weight_binding_offsets[-1] != len(weight_binding_metadata):
        raise RuntimeError("hidden-radial parameter binding offsets are inconsistent")
    widths = ((_INPUT_WIDTH, _HIDDEN_WIDTH),) + ((_HIDDEN_WIDTH, _HIDDEN_WIDTH),) * 2
    for index, (weight, (input_width, output_width)) in enumerate(
        zip(bound_weights, widths, strict=True)
    ):
        begin = weight_binding_offsets[index]
        end = weight_binding_offsets[index + 1]
        if begin >= end:
            raise RuntimeError("hidden-radial parameter binding offsets are not increasing")
        check_parameter_binding(
            weight,
            None,
            weight_binding_metadata[begin:end],
            [],
            input_width=input_width,
            output_width=output_width,
            device=device,
        )


@torch.library.custom_op(
    "nvalchemi_models::mace_fastf32_hidden_radial_chain_dx",
    mutates_args=(),
    device_types="cuda",
)
def hidden_radial_chain_dx(
    grad_hidden: Tensor,
    derivatives: Tensor,
    hidden_dx_p0: Tensor,
    hidden_dx_p1: Tensor,
    hidden_dx_p2: Tensor,
    bound_weights: list[Tensor],
    weight_binding_metadata: list[int],
    weight_binding_offsets: list[int],
    guard_tensors: list[Tensor],
    guard_sentinels: list[Tensor],
) -> Tensor:
    """Apply the hidden-chain input adjoint to exact pair rows."""
    validate_cuda_autocast_disabled()
    check_guard_versions(guard_tensors, guard_sentinels)
    if grad_hidden.ndim != 2 or grad_hidden.shape[1] != _HIDDEN_WIDTH:
        raise ValueError("hidden-radial grad_hidden must have shape [rows, 64]")
    _check_weight_bindings(
        bound_weights,
        weight_binding_metadata,
        weight_binding_offsets,
        device=grad_hidden.device,
    )
    from nvalchemi_models.models.mace._kernels.sm80.hidden_radial_backward import run_dx

    return run_dx(
        grad_hidden.detach().contiguous(),
        derivatives,
        hidden_dx_p0,
        hidden_dx_p1,
        hidden_dx_p2,
    )


@hidden_radial_chain_dx.register_fake
def _fake_hidden_radial_chain_dx(
    grad_hidden: Tensor,
    derivatives: Tensor,
    hidden_dx_p0: Tensor,
    hidden_dx_p1: Tensor,
    hidden_dx_p2: Tensor,
    bound_weights: list[Tensor],
    weight_binding_metadata: list[int],
    weight_binding_offsets: list[int],
    guard_tensors: list[Tensor],
    guard_sentinels: list[Tensor],
) -> Tensor:
    del derivatives, hidden_dx_p0, hidden_dx_p1, hidden_dx_p2
    del bound_weights, weight_binding_metadata, weight_binding_offsets
    del guard_tensors, guard_sentinels
    return grad_hidden.new_empty((grad_hidden.shape[0], _INPUT_WIDTH))


@torch.library.custom_op(
    "nvalchemi_models::mace_fastf32_hidden_radial_chain",
    mutates_args=(),
    device_types="cuda",
)
def hidden_radial_chain(
    source: Tensor,
    hidden_forward_p0: Tensor,
    hidden_forward_p1: Tensor,
    hidden_forward_p2: Tensor,
    hidden_dx_p0: Tensor,
    hidden_dx_p1: Tensor,
    hidden_dx_p2: Tensor,
    bound_weights: list[Tensor],
    weight_binding_metadata: list[int],
    weight_binding_offsets: list[int],
    guard_tensors: list[Tensor],
    guard_sentinels: list[Tensor],
) -> tuple[Tensor, Tensor]:
    """Evaluate ``10 -> 64 -> 64 -> 64`` and save SiLU derivatives."""
    validate_cuda_autocast_disabled()
    check_guard_versions(guard_tensors, guard_sentinels)
    if source.ndim != 2 or source.shape[1] != _INPUT_WIDTH:
        raise ValueError("hidden-radial source must have shape [rows, 10]")
    _check_weight_bindings(
        bound_weights,
        weight_binding_metadata,
        weight_binding_offsets,
        device=source.device,
    )
    from nvalchemi_models.models.mace._kernels.sm80.hidden_radial_forward import run_forward

    return run_forward(
        source.detach(),
        hidden_forward_p0,
        hidden_forward_p1,
        hidden_forward_p2,
    )


@hidden_radial_chain.register_fake
def _fake_hidden_radial_chain(
    source: Tensor,
    hidden_forward_p0: Tensor,
    hidden_forward_p1: Tensor,
    hidden_forward_p2: Tensor,
    hidden_dx_p0: Tensor,
    hidden_dx_p1: Tensor,
    hidden_dx_p2: Tensor,
    bound_weights: list[Tensor],
    weight_binding_metadata: list[int],
    weight_binding_offsets: list[int],
    guard_tensors: list[Tensor],
    guard_sentinels: list[Tensor],
) -> tuple[Tensor, Tensor]:
    del hidden_forward_p0, hidden_forward_p1, hidden_forward_p2
    del hidden_dx_p0, hidden_dx_p1, hidden_dx_p2
    del bound_weights, weight_binding_metadata, weight_binding_offsets
    del guard_tensors, guard_sentinels
    return (
        source.new_empty((source.shape[0], _HIDDEN_WIDTH)),
        source.new_empty((source.shape[0], _HIDDEN_LAYERS, _HIDDEN_WIDTH)),
    )


def _setup_context(
    ctx: Any,
    inputs: tuple[Any, ...],
    output: tuple[Tensor, Tensor],
) -> None:
    hidden_dx = inputs[4:7]
    bound_weights = inputs[7]
    weight_binding_metadata = inputs[8]
    weight_binding_offsets = inputs[9]
    guard_tensors = inputs[10]
    guard_sentinels = inputs[11]
    _hidden, derivatives = output
    ctx.weight_binding_metadata = weight_binding_metadata
    ctx.weight_binding_offsets = weight_binding_offsets
    ctx.guard_count = len(guard_tensors)
    ctx.set_materialize_grads(False)
    ctx.mark_non_differentiable(derivatives)
    ctx.save_for_backward(
        *hidden_dx,
        derivatives,
        *bound_weights,
        *guard_tensors,
        *guard_sentinels,
    )


def _backward(
    ctx: Any,
    grad_hidden: Tensor,
    grad_derivatives: Tensor | None,
) -> tuple[Any, ...]:
    del grad_derivatives
    hidden_dx_p0, hidden_dx_p1, hidden_dx_p2 = ctx.saved_tensors[:3]
    derivatives = ctx.saved_tensors[3]
    bound_weights = list(ctx.saved_tensors[4:7])
    guard_begin = 7
    guard_end = guard_begin + ctx.guard_count
    guard_tensors = list(ctx.saved_tensors[guard_begin:guard_end])
    guard_sentinels = list(ctx.saved_tensors[guard_end : guard_end + ctx.guard_count])
    grad_source = hidden_radial_chain_dx(
        grad_hidden.contiguous(),
        derivatives,
        hidden_dx_p0,
        hidden_dx_p1,
        hidden_dx_p2,
        bound_weights,
        ctx.weight_binding_metadata,
        ctx.weight_binding_offsets,
        guard_tensors,
        guard_sentinels,
    )
    return (
        grad_source,
        *(None for _ in range(6)),
        [None] * len(bound_weights),
        None,
        None,
        [None] * ctx.guard_count,
        [None] * ctx.guard_count,
    )


hidden_radial_chain.register_autograd(_backward, setup_context=_setup_context)

__all__ = ("hidden_radial_chain", "hidden_radial_chain_dx")
