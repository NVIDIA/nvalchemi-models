# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compiler-visible interaction-1 fused tensor-product forward boundary."""

from __future__ import annotations

import torch
from torch import Tensor

from ..specs import forward_spec_for_layer

_LAYER = 1


@torch.library.custom_op(
    "nvalchemi_models::mace_fastf32_i1_fused_pair_feature_forward",
    mutates_args=(),
    device_types="cuda",
)
def i1_fused_pair_feature_forward(
    pair_weights: Tensor,
    node_features: Tensor,
    pair_edge_features: Tensor,
    sender: Tensor,
    directed_to_pair: Tensor,
    row_ptr: Tensor,
    edge_ids: Tensor,
) -> Tensor:
    """Run both interaction-1 output bands in one strict-FP32 launch."""
    values = tuple(
        tensor.detach().contiguous()
        for tensor in (
            pair_weights,
            node_features,
            pair_edge_features,
            sender,
            directed_to_pair,
            row_ptr,
            edge_ids,
        )
    )
    from .forward import run_i1_fused_pair_feature_forward

    return run_i1_fused_pair_feature_forward(*values)


@i1_fused_pair_feature_forward.register_fake
def _fake_i1_fused_pair_feature_forward(
    pair_weights: Tensor,
    node_features: Tensor,
    pair_edge_features: Tensor,
    sender: Tensor,
    directed_to_pair: Tensor,
    row_ptr: Tensor,
    edge_ids: Tensor,
) -> Tensor:
    del pair_weights, pair_edge_features, sender, directed_to_pair, row_ptr, edge_ids
    return node_features.new_empty(
        (node_features.shape[0], forward_spec_for_layer(_LAYER).output_width)
    )


__all__ = ("i1_fused_pair_feature_forward",)
