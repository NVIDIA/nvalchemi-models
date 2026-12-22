# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""PyTorch oracle for MACE pair-major radial-weight gradients."""

from __future__ import annotations

import torch

from .specs import UniformPathSpec


def pair_weight_vjp_reference(
    grad_output: torch.Tensor,
    node_features: torch.Tensor,
    edge_features: torch.Tensor,
    sender: torch.Tensor,
    receiver: torch.Tensor,
    spec: UniformPathSpec,
) -> torch.Tensor:
    """Evaluate dW for directed rows ``[forward P][reverse P]``."""
    edge_count = int(edge_features.shape[0])
    if edge_count == 0 or edge_count % 2:
        raise ValueError("edge_features must contain positive pair-major rows")
    pair_count = edge_count // 2
    source = sender.to(torch.int64)
    destination = receiver.to(torch.int64)
    node = node_features.index_select(0, source).reshape(2, pair_count, -1)
    edge = edge_features.reshape(2, pair_count, -1)
    grad = grad_output.index_select(0, destination).reshape(2, pair_count, -1)
    result = grad_output.new_zeros((pair_count, spec.weight_width))
    for path in spec.paths:
        node_values = node[
            ...,
            path.node * spec.channels : (path.node + 1) * spec.channels,
        ]
        grad_values = grad[
            ...,
            path.output * spec.channels : (path.output + 1) * spec.channels,
        ]
        edge_values = edge[..., path.edge].unsqueeze(-1)
        contribution = (node_values * edge_values * grad_values).sum(dim=0)
        result[
            :,
            path.weight * spec.channels : (path.weight + 1) * spec.channels,
        ].add_(
            contribution,
            alpha=path.coefficient,
        )
    return result


__all__ = ("pair_weight_vjp_reference",)
