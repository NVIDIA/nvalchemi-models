# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared deterministic benchmark workloads."""

from __future__ import annotations

from typing import NamedTuple

import torch

from tools._workloads import PeriodicGeometry, alpha_quartz_primitive


class PeriodicGraph(NamedTuple):
    """One alpha-quartz geometry plus its full-directed periodic neighbor graph.

    Attributes
    ----------
    geometry : PeriodicGeometry
        Repeated geometry for the requested atom count.
    edge_index : torch.Tensor
        Full-directed sender/receiver indices with shape ``(2, n_edges)``.
    lattice_shifts : torch.Tensor
        Integer lattice shifts for directed edges, with shape ``(n_edges, 3)``.
    """

    geometry: PeriodicGeometry
    edge_index: torch.Tensor
    lattice_shifts: torch.Tensor


_ALPHA_QUARTZ_REPETITIONS = {
    576: (4, 4, 4),
    1125: (5, 5, 5),
    2268: (6, 7, 6),
    4608: (8, 8, 8),
    9000: (10, 10, 10),
    18252: (12, 13, 13),
    36864: (16, 16, 16),
    72000: (20, 20, 20),
}


def alpha_quartz_geometry(
    atom_count: int, *, device: torch.device, dtype: torch.dtype
) -> PeriodicGeometry:
    """Materialize a supported alpha-quartz supercell geometry.

    Parameters
    ----------
    atom_count : int
        Requested number of atoms; must be one of the standard capacity ladder
        sizes.
    device : torch.device
        Device for geometry tensors.
    dtype : torch.dtype
        Floating-point dtype for positions and the cell.

    Returns
    -------
    PeriodicGeometry
        Atomic numbers with shape ``(atom_count,)``, Cartesian positions with
        shape ``(atom_count, 3)``, and row-vector cell with shape ``(1, 3, 3)``.

    Raises
    ------
    ValueError
        If ``atom_count`` is not in the supported capacity ladder.
    """
    repetitions = _ALPHA_QUARTZ_REPETITIONS.get(atom_count)
    if repetitions is None:
        raise ValueError("alpha_quartz supports only the standard capacity ladder")
    primitive = alpha_quartz_primitive(device=device, dtype=dtype)
    lattice = primitive.cell
    offsets = torch.cartesian_prod(
        *(torch.arange(size, device=device, dtype=dtype) for size in repetitions)
    )
    positions = (primitive.positions + offsets[:, None, :] @ lattice).reshape(-1, 3)
    cell = lattice * torch.tensor(repetitions, device=device, dtype=dtype)[:, None]
    return PeriodicGeometry(
        atomic_numbers=primitive.atomic_numbers.repeat(offsets.shape[0]),
        positions=positions,
        cell=cell.unsqueeze(0),
    )


def alpha_quartz_neighbor_graph(
    atom_count: int,
    cutoff: float,
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> PeriodicGraph:
    """Build alpha-quartz's exact full-directed periodic graph without ASE or a plugin.

    The structure is a repeated nine-atom primitive cell. We enumerate the
    finite primitive-cell offsets that can lie within ``cutoff`` once, then tile
    that topology over the requested supercell and encode periodic wraps as
    integer shifts of the supercell cell matrix.

    Parameters
    ----------
    atom_count : int
        Requested number of atoms; must be one of the standard capacity ladder
        sizes.
    cutoff : float
        Strict distance cutoff in the geometry's length units.
    device : torch.device
        Device for geometry and graph tensors.
    dtype : torch.dtype
        Floating-point dtype for geometry and distance calculations.

    Returns
    -------
    PeriodicGraph
        Geometry, full-directed edge indices with shape ``(2, n_edges)``, and
        integer periodic shifts with shape ``(n_edges, 3)``.

    Raises
    ------
    ValueError
        If the atom count is unsupported or the cutoff is not positive.
    """
    repetitions = _ALPHA_QUARTZ_REPETITIONS.get(atom_count)
    if repetitions is None:
        raise ValueError("alpha_quartz supports only the standard capacity ladder")
    if cutoff <= 0:
        raise ValueError("cutoff must be positive")

    geometry = alpha_quartz_geometry(atom_count, device=device, dtype=dtype)
    primitive = alpha_quartz_primitive(device=device, dtype=dtype)
    lattice = primitive.cell
    primitive_positions = primitive.positions
    shortest_lattice_scale = torch.linalg.svdvals(lattice).min()
    offset_radius = (
        int(torch.ceil(torch.tensor(cutoff, device=device) / shortest_lattice_scale)) + 1
    )
    translations = torch.cartesian_prod(
        *(
            torch.arange(-offset_radius, offset_radius + 1, device=device, dtype=torch.int64)
            for _ in range(3)
        )
    )
    basis = torch.arange(primitive_positions.shape[0], device=device, dtype=torch.int64)
    source_grid, target_grid, translation_grid = torch.meshgrid(
        basis,
        basis,
        torch.arange(translations.shape[0], device=device, dtype=torch.int64),
        indexing="ij",
    )
    source_basis = source_grid.reshape(-1)
    target_basis = target_grid.reshape(-1)
    primitive_shifts = translations.index_select(0, translation_grid.reshape(-1))
    displacements = (
        torch.index_select(primitive_positions, 0, target_basis)
        + primitive_shifts.to(dtype=dtype) @ lattice
        - torch.index_select(primitive_positions, 0, source_basis)
    )
    distances = torch.linalg.vector_norm(displacements, dim=1)
    selected = (distances < cutoff) & (distances > 0)
    source_basis = source_basis[selected]
    target_basis = target_basis[selected]
    primitive_shifts = primitive_shifts[selected]

    cell_offsets = torch.cartesian_prod(
        *(torch.arange(size, device=device, dtype=torch.int64) for size in repetitions)
    )
    num_cells, num_edges_per_cell = cell_offsets.shape[0], source_basis.shape[0]
    source_cell = torch.arange(num_cells, device=device, dtype=torch.int64).reshape(-1, 1)
    source = source_cell * primitive_positions.shape[0] + source_basis.reshape(1, -1)
    unwrapped_target_cell = cell_offsets[:, None, :] + primitive_shifts.reshape(1, -1, 3)
    repetition_tensor = torch.tensor(repetitions, device=device, dtype=torch.int64)
    wrapped_target_cell = torch.remainder(unwrapped_target_cell, repetition_tensor)
    lattice_shifts = torch.div(unwrapped_target_cell, repetition_tensor, rounding_mode="floor")
    target_cell = (
        wrapped_target_cell[..., 0] * (repetitions[1] * repetitions[2])
        + wrapped_target_cell[..., 1] * repetitions[2]
        + wrapped_target_cell[..., 2]
    )
    target = target_cell * primitive_positions.shape[0] + target_basis.reshape(1, -1)
    return PeriodicGraph(
        geometry=geometry,
        edge_index=torch.stack((source.reshape(-1), target.reshape(-1))).to(dtype=torch.int32),
        lattice_shifts=lattice_shifts.reshape(num_cells * num_edges_per_cell, 3).to(
            dtype=torch.int32
        ),
    )
