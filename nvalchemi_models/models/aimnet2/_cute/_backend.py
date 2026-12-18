# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CuTe environment operations bound to a prepared AIMNet2 model."""

from __future__ import annotations

import torch
from torch import nn

from . import _ops
from ._dispatch import InferenceRoute, supports_shape


class _CuTeEnvironments(nn.Module):
    """Bind the environment operations to one device launch profile."""

    def __init__(self, route: InferenceRoute, shared_memory_limit: int) -> None:
        super().__init__()
        self.route = route
        self._shared_memory_limit = shared_memory_limit

    def supports_shape(self, neighbors: torch.Tensor) -> bool:
        """Check whether the neighbor matrix fits the selected launch profile."""
        return supports_shape(neighbors.shape, self.route, self._shared_memory_limit)

    def initial(
        self,
        features: torch.Tensor,
        neighbors: torch.Tensor,
        distances: torch.Tensor,
        directions: torch.Tensor,
        valid: torch.Tensor,
        counts: torch.Tensor,
        centers: torch.Tensor,
        width: torch.Tensor,
        cutoff: torch.Tensor,
        projection: torch.Tensor,
    ) -> torch.Tensor:
        """Evaluate the atomic environment for the first interaction."""
        route = self.route
        environment, _ = _ops.initial_environment(
            features.contiguous(),
            neighbors,
            distances,
            directions,
            valid,
            counts,
            centers,
            width,
            cutoff,
            projection,
            route.initial_projection_schedule,
            route.initial_projection_threads,
            route.initial_geometry_threads,
        )
        return environment

    def paired(
        self,
        features: torch.Tensor,
        channels: torch.Tensor,
        neighbors: torch.Tensor,
        distances: torch.Tensor,
        directions: torch.Tensor,
        valid: torch.Tensor,
        counts: torch.Tensor,
        centers: torch.Tensor,
        width: torch.Tensor,
        cutoff: torch.Tensor,
        projection: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Evaluate the atomic environment and charge moments for a later interaction."""
        route = self.route
        environment, _, moments = _ops.paired_environment(
            features.contiguous(),
            channels.contiguous(),
            neighbors,
            distances,
            directions,
            valid,
            counts if route.paired_counted else None,
            centers,
            width,
            cutoff,
            projection,
            route.paired_unroll,
            route.paired_radial_pitch,
            route.paired_fused_reverse_edges,
        )
        return environment, moments
