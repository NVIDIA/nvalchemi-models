# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Engine-side graph record."""

from dataclasses import dataclass

import torch


@dataclass
class Graph:
    """A batch of structures with a full (symmetric) neighbor list.

    ``dst`` is the atom that aggregates each edge's message and ``edge_vec`` points from ``dst`` to
    ``src`` (``pos[src] - pos[dst]`` plus the periodic shift).
    """

    edge_vec: torch.Tensor  # [E, 3]
    dst: torch.Tensor  # [E] int64
    src: torch.Tensor  # [E] int64
    Z: torch.Tensor  # [N] int64 atomic numbers
    batch: torch.Tensor  # [N] int64 structure index
    modal: torch.Tensor  # [B] int64 task index
    volume: torch.Tensor  # [B] float64 (unused by the energy path)
    n_struct: int
    # The producer's neighbor-list revision, or None when it gives no guarantee. Two graphs with one
    # revision have the same edge order, species and batch assignment; with ``images`` they also have
    # the same periodic image on every edge (a full list of exact images, each edge with its reverse).
    # The engine reuses a plan across calls of one revision without comparing or reading anything back,
    # and caches reverse-edge pairs only under ``images``. ``verify`` asks for the value comparison
    # anyway (input diagnostics).
    revision: int | None = None
    images: bool = False
    verify: bool = False
