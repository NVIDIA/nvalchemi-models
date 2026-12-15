# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shape-only contracts for descriptor-driven custom-op fake kernels."""

from __future__ import annotations

import pytest
import torch

from nvalchemi_models.models.mace._kernels.tensor_product.custom_ops import (
    _fake_fastf32_tensor_product_forward,
    _fake_fastf32_tensor_product_node_edge_vjp,
)
from nvalchemi_models.models.mace._kernels.tensor_product.reciprocal_features import (
    _fake_forward as _fake_pair_forward,
)
from nvalchemi_models.models.mace._kernels.tensor_product.reciprocal_features import (
    _fake_node_edge_vjp as _fake_pair_node_edge_vjp,
)
from nvalchemi_models.models.mace._kernels.tensor_product.reciprocal_features import (
    _fake_weight_vjp as _fake_pair_weight_vjp,
)
from nvalchemi_models.models.mace._kernels.tensor_product.specs import (
    forward_spec_for_descriptor,
)


@pytest.mark.parametrize(
    ("descriptor", "channels"),
    (
        ("simple_l3_c96", 96),
        ("simple_l3_c128", 128),
        ("mixed_l3_c128", 128),
    ),
)
@pytest.mark.parametrize(("nodes", "pairs"), ((7, 11), (13, 19)))
def test_fake_kernels_preserve_exact_dynamic_extents(
    descriptor: str,
    channels: int,
    nodes: int,
    pairs: int,
) -> None:
    """Fake results use live N/E/P while widths come from the descriptor."""
    spec = forward_spec_for_descriptor(descriptor, channels)
    edges = 2 * pairs
    pair_weights = torch.empty((pairs, spec.weight_width))
    node_features = torch.empty((nodes, spec.node_width))
    edge_features = torch.empty((edges, spec.edge_width))
    pair_edge_features = torch.empty((pairs, spec.edge_width))
    grad_output = torch.empty((nodes, spec.output_width))
    sender = torch.empty((edges,), dtype=torch.int32)
    receiver = torch.empty((edges,), dtype=torch.int32)
    mapping = torch.empty((edges,), dtype=torch.int32)
    row_ptr = torch.empty((nodes + 1,), dtype=torch.int32)
    edge_ids = torch.empty((edges,), dtype=torch.int32)

    forward = _fake_fastf32_tensor_product_forward(
        pair_weights,
        node_features,
        edge_features,
        sender,
        mapping,
        row_ptr,
        edge_ids,
        descriptor,
        channels,
    )
    grad_node, grad_edge = _fake_fastf32_tensor_product_node_edge_vjp(
        grad_output,
        pair_weights,
        node_features,
        edge_features,
        sender,
        receiver,
        mapping,
        descriptor,
        channels,
    )
    pair_forward = _fake_pair_forward(
        pair_weights,
        node_features,
        pair_edge_features,
        sender,
        mapping,
        row_ptr,
        edge_ids,
        descriptor,
        channels,
    )
    grad_pair_weight = _fake_pair_weight_vjp(
        grad_output,
        node_features,
        pair_edge_features,
        sender,
        receiver,
        descriptor,
        channels,
    )
    pair_grad_node, grad_pair_edge = _fake_pair_node_edge_vjp(
        grad_output,
        pair_weights,
        node_features,
        pair_edge_features,
        sender,
        receiver,
        descriptor,
        channels,
    )

    assert forward.shape == pair_forward.shape == (nodes, spec.output_width)
    assert grad_node.shape == pair_grad_node.shape == (nodes, spec.node_width)
    assert grad_edge.shape == (edges, spec.edge_width)
    assert grad_pair_weight.shape == (pairs, spec.weight_width)
    assert grad_pair_edge.shape == (pairs, spec.edge_width)
