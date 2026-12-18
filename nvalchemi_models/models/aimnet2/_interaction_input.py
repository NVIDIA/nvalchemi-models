# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Portable and prepared interaction-MLP assembly for AIMNet2-NSE."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn.functional import linear, pad


def _norms_first_columns(tensor: torch.Tensor, norm_width: int, scalar_width: int) -> torch.Tensor:
    prefix_width = tensor.shape[1] - norm_width - scalar_width
    prefix, scalars, norms = tensor.split((prefix_width, scalar_width, norm_width), dim=-1)
    return torch.cat((norms, scalars, prefix), dim=-1)


class _NormsFirstLinear(nn.Linear):
    """Use a prepared column permutation while retaining the checkpoint weights."""

    def __init__(self, source: nn.Linear, norm_width: int, scalar_width: int) -> None:
        nn.Module.__init__(self)
        self.in_features, self.out_features = source.in_features, source.out_features
        self.weight, self.bias = source.weight, source.bias
        self.training = source.training
        self.register_buffer(
            "_norms_first_weight",
            _norms_first_columns(source.weight.detach(), norm_width, scalar_width),
            persistent=False,
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return linear(inputs, self._norms_first_weight, self.bias)


def _norms_first_interaction_input(
    features: torch.Tensor,
    atomic: torch.Tensor,
    channels: torch.Tensor,
    moments: torch.Tensor,
    projection: torch.Tensor,
) -> torch.Tensor:
    projected = torch.einsum("ncrd,crv->ncvd", moments[..., 1:4], projection)
    scalars = moments[..., 0].flatten(start_dim=1)
    norms = projected.square().sum(dim=-1).flatten(start_dim=1)
    # On Hopper, ptxas 12.9.86 can drop the starting-column subtraction in
    # fused vector indexing and read the wrong components. Putting the norms
    # first makes that offset zero. The frozen linear weights use the same order.
    invariants = torch.cat((norms, scalars), dim=-1)
    return torch.cat((invariants, features.flatten(start_dim=1), atomic, channels), dim=-1)


@torch.library.custom_op("nvalchemi_models::aimnet2_portable_interaction_input", mutates_args=())
def _assemble(
    features: torch.Tensor,
    atomic: torch.Tensor,
    channels: torch.Tensor,
    moments: torch.Tensor,
    projected: torch.Tensor,
) -> torch.Tensor:
    # Preserve the eager feature order and keep the strided scalar gather,
    # squared vector norms and concatenation opaque to Inductor to avoid the
    # same ptxas miscompilation in canonical execution.
    return torch.cat(
        (
            features.flatten(start_dim=1),
            atomic,
            channels,
            moments[..., 0].flatten(start_dim=1),
            projected.square().sum(dim=-1).flatten(start_dim=1),
        ),
        dim=-1,
    )


@_assemble.register_fake
def _assemble_fake(
    features: torch.Tensor,
    atomic: torch.Tensor,
    channels: torch.Tensor,
    moments: torch.Tensor,
    projected: torch.Tensor,
) -> torch.Tensor:
    operands = features, atomic, channels, moments, projected
    width = sum(tensor.shape[1:-1].numel() for tensor in (moments, projected))
    width += sum(tensor.shape[1:].numel() for tensor in operands[:3])
    dtype = features.dtype
    for tensor in operands[1:]:
        dtype = torch.promote_types(dtype, tensor.dtype)
    return features.new_empty((features.shape[0], width), dtype=dtype)


def _save_assembly_inputs(
    ctx: torch.autograd.function.FunctionCtx,
    inputs: tuple[torch.Tensor, ...],
    output: torch.Tensor,
) -> None:
    del output
    features, atomic, channels, moments, projected = inputs
    ctx.features_shape = features.shape[1:]
    ctx.prefix_widths = (features.shape[1:].numel(), atomic.shape[1], channels.shape[1])
    ctx.scalar_shape = moments.shape[1:-1]
    ctx.save_for_backward(projected)


def _assembly_backward(
    ctx: torch.autograd.function.FunctionCtx, grad_output: torch.Tensor
) -> tuple[torch.Tensor, ...]:
    (projected,) = ctx.saved_tensors
    scalar_width = ctx.scalar_shape.numel()
    vector_width = projected.shape[1:-1].numel()
    grad_features, grad_atomic, grad_channels, grad_scalars, grad_norms = grad_output.split(
        (*ctx.prefix_widths, scalar_width, vector_width), dim=-1
    )
    grad_moments = pad(grad_scalars.unflatten(-1, ctx.scalar_shape).unsqueeze(-1), (0, 3))
    grad_norms = grad_norms.unflatten(-1, projected.shape[1:-1]).unsqueeze(-1).to(projected.dtype)
    grad_projected = grad_norms * (2 * projected)
    return (
        grad_features.unflatten(-1, ctx.features_shape),
        grad_atomic,
        grad_channels,
        grad_moments,
        grad_projected,
    )


_assemble.register_autograd(_assembly_backward, setup_context=_save_assembly_inputs)


def portable_interaction_input(
    features: torch.Tensor,
    atomic: torch.Tensor,
    channels: torch.Tensor,
    moments: torch.Tensor,
    projection: torch.Tensor,
) -> torch.Tensor:
    """Leave the vector projection in the graph and keep its assembly opaque."""
    projected = torch.einsum("ncrd,crv->ncvd", moments[..., 1:4], projection)
    return _assemble(features, atomic, channels, moments, projected)
