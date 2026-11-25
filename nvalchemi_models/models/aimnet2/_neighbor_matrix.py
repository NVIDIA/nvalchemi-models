# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Primitives for rectangular, padded neighbor matrices."""

from __future__ import annotations

import torch

__all__ = (
    "neighbor_matrix_gather_indices",
    "gather_neighbor_matrix",
    "neighbor_matrix_distances_and_directions",
)


def neighbor_matrix_gather_indices(
    neighbors: torch.Tensor,
    num_atoms: int | torch.SymInt,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Prepare safe gather indices and the corresponding valid-slot mask.

    Parameters
    ----------
    neighbors : torch.Tensor
        Rectangular neighbor-index matrix, with negative or out-of-range entries
        marking padding.
    num_atoms : int or torch.SymInt
        Number of atom rows available for gathering.

    Returns
    -------
    tuple of torch.Tensor
        Safe indices replacing invalid slots with zero, and a boolean mask marking
        which original entries refer to atoms.
    """
    valid = (neighbors >= 0) & (neighbors < num_atoms)
    return torch.where(valid, neighbors, torch.zeros_like(neighbors)), valid


def _gather_neighbors(
    values: torch.Tensor,
    safe_neighbors: torch.Tensor,
) -> torch.Tensor:
    """Gather rectangular neighbors through the optimized index-select backward.

    Parameters
    ----------
    values : torch.Tensor, shape (N, ...)
        Per-atom values to gather.
    safe_neighbors : torch.Tensor, shape (N, K)
        Valid atom indices with padding already replaced by a safe index.

    Returns
    -------
    torch.Tensor, shape (N, K, ...)
        Gathered values in the rectangular neighbor layout.
    """
    return torch.index_select(values, 0, safe_neighbors.flatten()).unflatten(
        0, safe_neighbors.shape
    )


def gather_neighbor_matrix(
    values: torch.Tensor,
    safe_neighbors: torch.Tensor,
    valid: torch.Tensor,
) -> torch.Tensor:
    """Gather node values into a rectangular matrix while zeroing padding.

    Parameters
    ----------
    values : torch.Tensor, shape (N, ...)
        Per-atom values to gather.
    safe_neighbors : torch.Tensor, shape (N, K)
        Safe atom indices produced by :func:`neighbor_matrix_gather_indices`.
    valid : torch.Tensor, shape (N, K)
        Boolean mask indicating which rectangular slots contain valid neighbors.

    Returns
    -------
    torch.Tensor, shape (N, K, ...)
        Gathered atom values with padded neighbor slots set to zero.
    """
    gathered = _gather_neighbors(values, safe_neighbors)
    return gathered * valid.reshape(*valid.shape, *([1] * (values.ndim - 1))).to(dtype=values.dtype)


def neighbor_matrix_distances_and_directions(
    positions: torch.Tensor,
    safe_neighbors: torch.Tensor,
    valid: torch.Tensor,
    cartesian_shifts: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return masked pair distances and finite unit displacement vectors.

    Parameters
    ----------
    positions : torch.Tensor, shape (N, 3)
        Cartesian atom positions.
    safe_neighbors : torch.Tensor, shape (N, K)
        Safe atom indices for each rectangular neighbor slot.
    valid : torch.Tensor, shape (N, K)
        Boolean mask marking real neighbors rather than padding.
    cartesian_shifts : torch.Tensor, shape (N, K, 3)
        Cartesian displacement shifts for each atom-neighbor slot.

    Returns
    -------
    tuple of torch.Tensor
        Pair distances ``[N, K]`` and finite unit displacements ``[N, K, 3]``;
        padded slots have zero distance and zero displacement.
    """
    neighbor_positions = _gather_neighbors(positions, safe_neighbors)
    displacement = neighbor_positions + cartesian_shifts - positions[:, None, :]
    displacement = torch.where(valid[..., None], displacement, torch.zeros_like(displacement))
    distances = torch.linalg.vector_norm(displacement, dim=-1)
    safe_distances = distances.clamp_min(torch.finfo(positions.dtype).eps)
    return distances, displacement / safe_distances[..., None]
