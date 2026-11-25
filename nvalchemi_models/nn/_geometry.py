# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Reusable Cartesian geometry operations for atomistic models."""

from __future__ import annotations

import torch

__all__ = ("cartesian_shifts", "deform_positions_and_cell", "edge_vectors_and_distances")


def cartesian_shifts(
    unit_shifts: torch.Tensor,
    cell: torch.Tensor,
    edge_index: torch.Tensor,
    batch: torch.Tensor,
) -> torch.Tensor:
    """Convert per-edge unit-cell shifts to Cartesian shifts.

    Parameters
    ----------
    unit_shifts : torch.Tensor
        Integer image shifts with shape ``(E, 3)``.
    cell : torch.Tensor
        Per-graph cell matrices with shape ``(B, 3, 3)``.
    edge_index : torch.Tensor
        Sender and receiver indices with shape ``(2, E)``; row zero selects the
        graph of each edge's sender.
    batch : torch.Tensor
        Graph index for each atom with shape ``(N,)``.

    Returns
    -------
    torch.Tensor
        Cartesian edge shifts with shape ``(E, 3)``.
    """
    edge_batch = torch.index_select(batch, 0, edge_index[0])
    edge_cell = torch.index_select(cell, 0, edge_batch)
    return torch.einsum("ei,eij->ej", unit_shifts.to(cell.dtype), edge_cell)


def edge_vectors_and_distances(
    positions: torch.Tensor,
    edge_index: torch.Tensor,
    shifts: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute sender-to-receiver edge vectors and their Euclidean lengths.

    Parameters
    ----------
    positions : torch.Tensor
        Cartesian positions with shape ``(N, 3)``.
    edge_index : torch.Tensor
        Sender and receiver indices with shape ``(2, E)``.
    shifts : torch.Tensor
        Cartesian edge shifts with shape ``(E, 3)``.

    Returns
    -------
    tuple of torch.Tensor
        Edge vectors with shape ``(E, 3)`` and their lengths with shape
        ``(E,)``.
    """
    src = edge_index[0]
    dst = edge_index[1]
    vectors = torch.index_select(positions, 0, dst) - torch.index_select(positions, 0, src) + shifts
    return vectors, torch.linalg.vector_norm(vectors, dim=1)


def deform_positions_and_cell(
    positions: torch.Tensor,
    cell: torch.Tensor,
    batch: torch.Tensor,
    strain: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply the symmetrized per-graph strain to Cartesian positions and cells.

    Parameters
    ----------
    positions : torch.Tensor
        Cartesian atom positions with shape ``(N, 3)``.
    cell : torch.Tensor
        Per-graph cell matrices with shape ``(B, 3, 3)``.
    batch : torch.Tensor
        Graph index for each atom with shape ``(N,)``.
    strain : torch.Tensor
        Per-graph strain tensors with shape ``(B, 3, 3)``. The deformation uses
        ``0.5 * (strain + strain.mT)``.

    Returns
    -------
    tuple of torch.Tensor
        Deformed positions with shape ``(N, 3)`` and deformed cells with shape
        ``(B, 3, 3)``.
    """
    symmetric_strain = 0.5 * (strain + strain.mT)
    deformation = torch.eye(3, dtype=positions.dtype, device=positions.device) + symmetric_strain
    atom_deformation = torch.index_select(deformation, 0, batch)
    deformed_positions = torch.einsum("ni,nij->nj", positions, atom_deformation)
    deformed_cell = torch.einsum("bij,bjk->bik", cell, deformation)
    return deformed_positions, deformed_cell
