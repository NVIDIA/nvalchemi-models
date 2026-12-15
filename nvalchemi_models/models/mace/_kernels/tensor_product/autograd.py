# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Autograd bridge for the complete strict-FP32 MACE tensor product."""

from __future__ import annotations

from typing import Any

import torch
from torch.autograd.function import once_differentiable

from nvalchemi_models.models.mace._kernels.reciprocal_pairs.pair_vjp.custom_ops import (
    pair_weight_vjp_descriptor,
)

from .custom_ops import fastf32_tensor_product_node_edge_vjp


class FastF32TensorProductGradientBridge(torch.autograd.Function):
    """Attach all three strict-FP32 operand adjoints to a detached forward."""

    @staticmethod
    def forward(
        ctx: Any,
        raw_output: torch.Tensor,
        pair_weights: torch.Tensor,
        node_features: torch.Tensor,
        edge_features: torch.Tensor,
        sender: torch.Tensor,
        receiver: torch.Tensor,
        directed_to_pair: torch.Tensor,
        descriptor: str,
        channels: int,
    ) -> torch.Tensor:
        """Save detached tensor-product operands for the custom backward."""
        ctx.descriptor = descriptor
        ctx.channels = channels
        ctx.save_for_backward(
            pair_weights.detach(),
            node_features.detach(),
            edge_features.detach(),
            sender,
            receiver,
            directed_to_pair,
        )
        return raw_output

    @staticmethod
    @once_differentiable
    def backward(ctx: Any, grad_output: torch.Tensor) -> tuple[Any, ...]:
        """Return strict-FP32 adjoints for pair, node, and edge features."""
        (
            pair_weights,
            node_features,
            edge_features,
            sender,
            receiver,
            directed_to_pair,
        ) = ctx.saved_tensors
        detached_grad_output = grad_output.detach()
        grad_pair_weights = pair_weight_vjp_descriptor(
            detached_grad_output,
            node_features,
            edge_features,
            sender,
            receiver,
            ctx.descriptor,
            ctx.channels,
        )
        grad_node, grad_edge = fastf32_tensor_product_node_edge_vjp(
            detached_grad_output,
            pair_weights,
            node_features,
            edge_features,
            sender,
            receiver,
            directed_to_pair,
            ctx.descriptor,
            ctx.channels,
        )
        # The opaque forward consumes detached operands. This bridge supplies
        # their complete first derivatives and deliberately stops at one VJP.
        return (
            None,
            grad_pair_weights,
            grad_node,
            grad_edge,
            None,
            None,
            None,
            None,
            None,
        )


__all__ = ("FastF32TensorProductGradientBridge",)
