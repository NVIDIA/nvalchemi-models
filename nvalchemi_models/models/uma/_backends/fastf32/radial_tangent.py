# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Carry the distance derivative through the frozen pre-FC3 UMA-S branches."""

from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from nvalchemi_models.models.uma._kernels.radial_tangent import radial_tangent_dot


def has_global_module_hooks() -> bool:
    """Check process-wide call hooks that can change the radial primal or VJP."""
    hooks = nn.modules.module
    return bool(
        hooks._global_forward_pre_hooks
        or hooks._global_forward_hooks
        or hooks._global_backward_pre_hooks
        or hooks._global_backward_hooks
    )


def uses_stock_module_call(module: nn.Module) -> bool:
    """Check instance overrides and hooks on a module used by the radial tail."""
    return not (
        "forward" in module.__dict__
        or module._compiled_call_impl is not None
        or module._forward_pre_hooks
        or module._forward_hooks
        or module._backward_pre_hooks
        or module._backward_hooks
    )


def gaussian_tangent(distance: Tensor, rbf: Tensor, centers: Tensor, width: Tensor) -> Tensor:
    """Differentiate each shifted Gaussian with respect to its edge distance."""
    return (-2 * width * (distance[:, None] - centers)) * rbf


def _norm_silu_pair(
    value: Tensor, tangent: Tensor, layer: nn.LayerNorm, activation: nn.SiLU
) -> tuple[Tensor, Tensor]:
    affine, mean, inv_std = torch.native_layer_norm(
        value, layer.normalized_shape, layer.weight, layer.bias, layer.eps
    )
    normalized = (value - mean) * inv_std
    centered_tangent = tangent - tangent.mean(dim=-1, keepdim=True)
    covariance = (normalized * centered_tangent).mean(dim=-1, keepdim=True)
    affine_tangent = (centered_tangent - normalized * covariance) * inv_std
    if layer.weight is not None:
        affine_tangent = affine_tangent * layer.weight
    sigmoid = affine.sigmoid()
    silu_derivative = sigmoid * (1 + affine * (1 - sigmoid))
    return activation(affine), silu_derivative * affine_tangent


def tail_pair(radial: nn.Sequential, value: Tensor, tangent: Tensor) -> tuple[Tensor, Tensor]:
    """Evaluate the standard radial tail and push a scalar distance tangent through it."""
    value, tangent = _norm_silu_pair(value, tangent, radial[1], radial[2])
    linear = radial[3]
    value, tangent = linear(value), F.linear(tangent, linear.weight)
    return _norm_silu_pair(value, tangent, radial[4], radial[5])


class DistanceAdjoint(torch.autograd.Function):
    """Connect detached pre-FC3 activations to their first-order distance VJP."""

    @staticmethod
    def forward(ctx, distance, *buffers):
        branches = len(buffers) // 2
        ctx.save_for_backward(*buffers[branches:])
        return buffers[:branches]

    @staticmethod
    def backward(ctx, *gradients):
        # AOT traces this first-order backward with grad enabled internally.
        if not torch.compiler.is_compiling() and torch.is_grad_enabled():
            raise RuntimeError(
                "UMA radial tangent does not support create_graph or higher derivatives"
            )
        distance_grad = radial_tangent_dot(list(gradients), list(ctx.saved_tensors))
        return (distance_grad, *(None,) * (2 * len(gradients)))
