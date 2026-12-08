# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

"""Opt-in canonical UMA-S FP32 radial distance tangent for the precision study.

The analytic tangent and compiler-visible dot are reused from the existing
FastF32 radial-tangent implementation. This adapter differentiates only the
Gaussian-basis prefix of canonical radial W1 and carries that scalar distance
derivative through the pre-FC3 tail.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from nvalchemi_models.models.uma._backends.fastf32.radial_tangent import (
    DistanceAdjoint,
    gaussian_tangent,
    has_global_module_hooks,
    tail_pair,
    uses_stock_module_call,
)
from nvalchemi_models.models.uma._layers import (
    EdgeDegreeEmbedding,
    Edgewise,
    SO2Convolution,
    SpectralBlock,
)
from nvalchemi_models.nn._mlp import MLP
from nvalchemi_models.nn._radial.basis import ShiftedGaussianBasis


def supported_radial_tangent(
    distance: Tensor,
    basis: nn.Module,
    branches: tuple[nn.Module, ...],
    consumers: tuple[nn.Module, ...],
    input_channels: int,
) -> bool:
    """Return whether the exact five-branch UMA-S tangent contract applies."""
    if (
        distance.device.type != "cuda"
        or torch.cuda.get_device_capability(distance.device) not in ((8, 0), (9, 0))
        or distance.dtype is not torch.float32
        or distance.numel() == 0
        or not distance.requires_grad
        or not torch.is_grad_enabled()
        or torch.is_autocast_enabled("cuda")
        or len(branches) != 5
        or len(consumers) != 16
        or type(basis) is not ShiftedGaussianBasis
        or not uses_stock_module_call(basis)
        or has_global_module_hooks()
        or type(consumers[1]) is not nn.Embedding
        or type(consumers[2]) is not nn.Embedding
        or consumers[1].weight.dtype is not torch.float32
        or consumers[2].weight.dtype is not torch.float32
        or consumers[1].weight.requires_grad
        or consumers[2].weight.requires_grad
        or type(consumers[3]) is not EdgeDegreeEmbedding
        or any(
            type(consumers[index]) is not expected
            for index, expected in zip(
                range(4, len(consumers)),
                (value for _ in range(4) for value in (SpectralBlock, Edgewise, SO2Convolution)),
                strict=True,
            )
        )
        or any(not uses_stock_module_call(module) for module in consumers)
    ):
        return False

    basis_width = basis.centers.numel()
    if (
        basis_width <= 0
        or basis.centers.dtype is not torch.float32
        or basis.width.dtype is not torch.float32
        or basis.centers.requires_grad
        or basis.width.requires_grad
        or input_channels <= basis_width
    ):
        return False

    expected_layers = (
        nn.Linear,
        nn.LayerNorm,
        nn.SiLU,
        nn.Linear,
        nn.LayerNorm,
        nn.SiLU,
        nn.Linear,
    )
    for radial in branches:
        if (
            type(radial) is not MLP
            or len(radial) != 7
            or tuple(type(layer) for layer in radial) != expected_layers
            or not uses_stock_module_call(radial)
            or any(not uses_stock_module_call(layer) for layer in radial)
            or radial[1].normalized_shape != (128,)
            or radial[4].normalized_shape != (128,)
            or radial[0].in_features != input_channels
            or radial[0].out_features != 128
            or radial[3].in_features != 128
            or radial[3].out_features != 128
            or radial[6].in_features != 128
            or radial[0].weight.dtype is not torch.float32
            or radial[3].weight.dtype is not torch.float32
            or radial[6].weight.dtype is not torch.float32
            or radial[0].bias is None
            or radial[3].bias is None
            or radial[6].bias is None
            or any(parameter.requires_grad for parameter in radial.parameters())
            or radial[0].bias.dtype is not torch.float32
            or radial[3].bias.dtype is not torch.float32
            or radial[6].bias.dtype is not torch.float32
        ):
            return False
    return True


def pre_fc3_tangents(
    distance: Tensor,
    rbf: Tensor,
    edge_features: Tensor,
    basis: ShiftedGaussianBasis,
    branches: tuple[MLP, ...],
) -> tuple[Tensor, ...]:
    """Build five pre-FC3 activations and attach one first-order distance VJP.

    Each ordinary, biased W1 call consumes the full canonical edge feature
    vector. Its tangent uses only the Gaussian-basis input prefix; source and
    target embedding columns have zero distance derivative. W1 and W2 primal
    calls, layer normalization, and SiLU retain their existing per-branch
    order. The caller evaluates each unchanged FC3 at its original consumer.
    """
    rbf_tangent = gaussian_tangent(distance.detach(), rbf, basis.centers, basis.width)
    values: list[Tensor] = []
    tangents: list[Tensor] = []
    basis_width = rbf_tangent.shape[1]
    for radial in branches:
        value = radial[0](edge_features)
        tangent = F.linear(rbf_tangent, radial[0].weight[:, :basis_width])
        value, tangent = tail_pair(radial, value, tangent)
        values.append(value)
        tangents.append(tangent)
    return DistanceAdjoint.apply(distance, *values, *tangents)
