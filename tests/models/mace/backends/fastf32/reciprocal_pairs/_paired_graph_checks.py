# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Test assertions for the arithmetic MACE reciprocal-pair layout."""

import torch


def validate_pair_major_coo(
    edge_index: torch.Tensor,
    shifts: torch.Tensor,
) -> int:
    """Check the produced pair-major layout and return its pair count."""
    if not isinstance(edge_index, torch.Tensor):
        raise TypeError("edge_index must be a torch.Tensor")
    if not isinstance(shifts, torch.Tensor):
        raise TypeError("shifts must be a torch.Tensor")
    if edge_index.ndim != 2 or edge_index.shape[0] != 2:
        raise ValueError("edge_index must have shape [2, 2 * pair_count]")
    if edge_index.dtype != torch.int32:
        raise TypeError("pair-major MACE edge_index must use int32")
    edge_count = int(edge_index.shape[1])
    if edge_count == 0 or edge_count % 2:
        raise ValueError("pair-major MACE requires a positive even edge count")
    if shifts.ndim != 2 or tuple(shifts.shape) != (edge_count, 3):
        raise ValueError("shifts must have shape [2 * pair_count, 3]")
    if shifts.device != edge_index.device:
        raise ValueError("edge_index and shifts must share one device")
    pair_count = edge_count // 2
    forward_edges = edge_index[:, :pair_count]
    reverse_edges = edge_index[:, pair_count:]
    if not torch.equal(reverse_edges, forward_edges.flip(0)):
        raise ValueError("edge_index is not [forward P][reverse P] pair-major COO")
    if not torch.equal(shifts[pair_count:], -shifts[:pair_count]):
        raise ValueError("pair-major reciprocal shifts are not exact negatives")
    return pair_count
