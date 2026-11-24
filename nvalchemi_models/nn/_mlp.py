# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Configurable dense multilayer perceptrons.

The :class:`MLP` keeps numbered :class:`~torch.nn.Sequential` children while
allowing callers to define activation, normalization, and initialization policy.
"""

from collections.abc import Callable, Sequence

import torch
from torch import nn

__all__ = ("MLP", "NormalizationFactory")


ActivationFactory = Callable[[], nn.Module]
NormalizationFactory = Callable[[int], nn.Module]
TensorInitializer = Callable[[torch.Tensor], torch.Tensor]


class MLP(nn.Sequential):
    """Dense MLP with caller-defined activation, normalization, and initialization.

    Parameters
    ----------
    widths : Sequence[int]
        Linear-stage widths ``(input, hidden_0, ..., output)``.
    activation : Callable[[], torch.nn.Module]
        Factory constructing a fresh activation after each selected linear stage.
    normalization : Callable[[int], torch.nn.Module] | None, optional
        Factory constructing a normalization module for a stage width. Default is
        ``None``.
    activate_output : bool, optional
        Whether to append activation after the final linear stage. Default is
        ``False``.
    normalize_output : bool, optional
        Whether to append normalization after the final linear stage. Default is
        ``False``.
    weight_initializer : Callable[[torch.Tensor], torch.Tensor], optional
        Initializer applied to every linear weight. Default is Xavier normal.
    bias_initializer : Callable[[torch.Tensor], torch.Tensor], optional
        Initializer applied to every linear bias. Default is zeros.

    Raises
    ------
    ValueError
        If fewer than two widths are supplied.
    """

    def __init__(
        self,
        widths: Sequence[int],
        *,
        activation: ActivationFactory,
        normalization: NormalizationFactory | None = None,
        activate_output: bool = False,
        normalize_output: bool = False,
        weight_initializer: TensorInitializer = nn.init.xavier_normal_,
        bias_initializer: TensorInitializer = nn.init.zeros_,
    ) -> None:
        """Build linear stages with optional normalization and activation modules."""
        if len(widths) < 2:
            raise ValueError("widths must contain an input and output width")
        layers: list[nn.Module] = []
        for index, (in_features, out_features) in enumerate(
            zip(widths[:-1], widths[1:], strict=True)
        ):
            linear = nn.Linear(in_features, out_features)
            weight_initializer(linear.weight)
            if linear.bias is not None:
                bias_initializer(linear.bias)
            layers.append(linear)
            is_output = index == len(widths) - 2
            if normalization is not None and (not is_output or normalize_output):
                layers.append(normalization(out_features))
            if not is_output or activate_output:
                layers.append(activation())
        super().__init__(*layers)
