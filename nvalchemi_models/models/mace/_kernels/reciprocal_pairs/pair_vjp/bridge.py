# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Autograd splice for MACE's pair-major weight derivative."""

from __future__ import annotations

from typing import Any

import torch
from torch.autograd.function import once_differentiable

from .custom_ops import pair_weight_vjp_descriptor


class PairWeightGradientBridge(torch.autograd.Function):
    """Keep native node/edge gradients and replace only d(pair weights)."""

    @staticmethod
    def forward(
        ctx: Any,
        raw_output: torch.Tensor,
        pair_weights: torch.Tensor,
        node_features: torch.Tensor,
        edge_features: torch.Tensor,
        sender: torch.Tensor,
        receiver: torch.Tensor,
        descriptor: str,
        channels: int,
    ) -> torch.Tensor:
        """Return the unchanged cuEq output and save no pair-row table."""
        del pair_weights
        ctx.descriptor = descriptor
        ctx.channels = channels
        ctx.save_for_backward(
            node_features.detach(),
            edge_features.detach(),
            sender.detach(),
            receiver.detach(),
        )
        return raw_output

    @staticmethod
    @once_differentiable
    def backward(ctx: Any, grad_output: torch.Tensor) -> tuple[Any, ...]:
        """Pass dY to cuEq and compute dW from arithmetic reciprocal rows."""
        node_features, edge_features, sender, receiver = ctx.saved_tensors
        grad_pair_weights = pair_weight_vjp_descriptor(
            grad_output.detach(),
            node_features,
            edge_features,
            sender,
            receiver,
            ctx.descriptor,
            ctx.channels,
        )
        return grad_output, grad_pair_weights, None, None, None, None, None, None


__all__ = ("PairWeightGradientBridge",)
