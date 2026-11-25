# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tensor-only adapters to actual Toolkit/Ops physics, with caller-owned topology."""

from __future__ import annotations

from collections.abc import Mapping

import torch
from torch import nn

from nvalchemi_models.geometry import GeometryContext


def prepare_physics_inputs(batch: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Prepare a separate full-list matrix at the eager caller boundary.

    Existing ``physics_neighbor_matrix`` and aligned integer shifts take
    precedence. Otherwise use the native matrix or adapt source-sorted COO.
    The supplied topology must cover the physics cutoffs; this function does
    not build neighbors or enlarge the cutoff. Counts define valid prefixes.
    Run this before ``compile_calculation``. After changing topology, update or
    remove any retained physics fields and reprepare before evaluating the calculation.
    """
    result = dict(batch)
    if "physics_neighbor_matrix" in result:
        if "physics_neighbor_matrix_shifts" not in result:
            raise ValueError("physics matrix requires aligned integer image shifts")
        return result
    nodes = batch["atomic_numbers"].shape[0]
    if "neighbor_matrix" in batch:
        matrix = batch["neighbor_matrix"]
        valid = (
            torch.arange(matrix.shape[1], device=matrix.device)[None, :]
            < batch["num_neighbors"][:, None]
        )
        matrix = torch.where(valid, matrix, nodes).to(torch.int32)
        shifts = batch.get("neighbor_matrix_shifts")
        if shifts is None:
            shifts = torch.zeros((*matrix.shape, 3), dtype=torch.int32, device=matrix.device)
        shifts = torch.where(valid[..., None], shifts, 0)
    else:
        source, target = batch["edge_index"].long()
        if source.numel() > 1 and bool((source[1:] < source[:-1]).any()):
            raise ValueError("COO sources must be nondecreasing before physics adaptation")
        counts = torch.bincount(source, minlength=nodes)
        width = int(counts.max()) if nodes else 0
        matrix = torch.full((nodes, width), nodes, dtype=torch.int32, device=source.device)
        shifts = torch.zeros((nodes, width, 3), dtype=torch.int32, device=source.device)
        slot = (
            torch.arange(source.shape[0], device=source.device)
            - (counts.cumsum(0) - counts)[source]
        )
        matrix[source, slot] = target.to(torch.int32)
        edge_shifts = batch.get("edge_shifts")
        if edge_shifts is not None:
            if edge_shifts.is_floating_point():
                raise ValueError(
                    "physics adapters require integer lattice shifts; supply physics_neighbor_matrix_shifts explicitly"
                )
            shifts[source, slot] = edge_shifts.to(torch.int32)
    if shifts.is_floating_point():
        raise ValueError("physics adapters require integer lattice image shifts")
    result["physics_neighbor_matrix"] = matrix.contiguous()
    result["physics_neighbor_matrix_shifts"] = shifts.to(torch.int32).contiguous()
    return result


def _physics_cutoff_topology(batch, geometry, cutoff):
    """Admit one term's image-aware cutoff without changing matrix capacity."""
    matrix = batch["physics_neighbor_matrix"]
    shifts = batch["physics_neighbor_matrix_shifts"]
    positions = geometry.positions
    nodes = positions.shape[0]
    vectors = positions[matrix.long().clamp(0, nodes - 1)] - positions[:, None, :]
    if geometry.cell is not None:
        atom_cell = geometry.cell[geometry.batch_idx.long()]
        vectors = vectors + torch.einsum("nks,nsd->nkd", shifts.to(positions.dtype), atom_cell)
    keep = (matrix < nodes) & (vectors.square().sum(-1) < cutoff**2)
    return torch.where(keep, matrix, nodes), torch.where(keep[..., None], shifts, 0)


def _native_cutoff_inputs(batch, layout, cutoff):
    """Filter the shared Toolkit source eagerly while retaining physics neighbors."""
    from nvalchemi.models._ops.neighbor_filter import (
        filter_neighbor_matrix,
        neighbor_matrix_to_list,
    )

    result = dict(batch)
    matrix, counts, shifts = filter_neighbor_matrix(
        positions=batch["positions"],
        cutoff=cutoff,
        neighbor_matrix=batch["physics_neighbor_matrix"],
        num_neighbors=(batch["physics_neighbor_matrix"] < batch["positions"].shape[0]).sum(1).int(),
        fill_value=batch["positions"].shape[0],
        cell=batch.get("cell"),
        neighbor_matrix_shifts=batch["physics_neighbor_matrix_shifts"],
        batch_idx=batch["batch_idx"],
    )
    if layout == "matrix":
        result.update(neighbor_matrix=matrix, num_neighbors=counts, neighbor_matrix_shifts=shifts)
    else:
        edges, _, edge_shifts = neighbor_matrix_to_list(
            matrix,
            counts,
            batch["positions"].shape[0],
            shifts,
        )
        result.update(edge_index=edges.T, edge_shifts=edge_shifts)
    return result


class D3Contribution(nn.Module):
    """Use actual Ops D3 with parameters registered by a Toolkit D3 wrapper.

    ``toolkit_d3`` must be a ``DFTD3ModelWrapper`` from the pinned Toolkit.
    The fixed analytical force/stress route avoids requiring D3 double backward.
    The adapter filters each term's image-aware cutoff, converts units, and reduces per-system outputs.
    """

    fixed = True

    def __init__(self, toolkit_d3: nn.Module) -> None:
        super().__init__()
        from nvalchemi.models.dftd3 import DFTD3ModelWrapper

        if not isinstance(toolkit_d3, DFTD3ModelWrapper):
            raise TypeError("D3Contribution requires a Toolkit DFTD3ModelWrapper")
        self.d3 = toolkit_d3
        self.cutoff = toolkit_d3.cutoff

    def forward(
        self,
        batch: Mapping[str, torch.Tensor],
        geometry: GeometryContext,
        outputs: Mapping[str, torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        """Return fixed D3 energy, forces, and unmasked tensile-positive stress."""
        from nvalchemi.models.dftd3 import ANGSTROM_TO_BOHR, HARTREE_TO_EV
        from nvalchemiops.torch.interactions.dispersion import D3Parameters, dftd3

        del outputs
        positions = geometry.positions.detach()
        cell = None if geometry.cell is None else geometry.cell.detach()
        systems = geometry.batch_ptr.shape[0] - 1
        groups = geometry.batch_idx.long()
        # The Toolkit's periodic route computes per-atom energies/virials and
        # reduces them with the true system index. Match that actual route.
        per_atom = cell is not None
        d3_groups = (
            torch.arange(positions.shape[0], dtype=torch.int32, device=positions.device)
            if per_atom
            else geometry.batch_idx
        )
        d3_cell = cell.index_select(0, groups) if per_atom else None
        matrix, shifts = _physics_cutoff_topology(batch, geometry, self.cutoff)
        result = dftd3(
            positions=positions * ANGSTROM_TO_BOHR,
            numbers=batch["atomic_numbers"].to(torch.int32),
            a1=self.d3.a1,
            a2=self.d3.a2,
            s8=self.d3.s8,
            k1=self.d3.k1,
            k3=self.d3.k3,
            s6=self.d3.s6,
            s5_smoothing_on=self.cutoff * (1.0 - self.d3.smoothing_fraction) * ANGSTROM_TO_BOHR,
            s5_smoothing_off=self.cutoff * ANGSTROM_TO_BOHR,
            d3_params=D3Parameters(
                rcov=self.d3.rcov, r4r2=self.d3.r4r2, c6ab=self.d3.c6ab, cn_ref=self.d3.cn_ref
            ),
            fill_value=positions.shape[0],
            batch_idx=d3_groups,
            cell=None if d3_cell is None else d3_cell * ANGSTROM_TO_BOHR,
            neighbor_matrix=matrix,
            neighbor_matrix_shifts=shifts,
            compute_virial=cell is not None,
            num_systems=positions.shape[0] if per_atom else systems,
        )
        energy = result[0].double() * HARTREE_TO_EV
        if per_atom:
            energy = energy.new_zeros(systems).index_add(0, groups, energy)
        stress = positions.new_zeros((systems, 3, 3))
        if cell is not None:
            virial = result[3].new_zeros((systems, 3, 3)).index_add(0, groups, result[3])
            volume = torch.linalg.det(cell).abs()
            if geometry.pbc is not None:
                volume = torch.where(geometry.pbc.any(-1), volume, torch.ones_like(volume))
            stress = -virial * HARTREE_TO_EV / volume[:, None, None]
        return {
            "energy": energy[:, None],
            "forces": result[1] * (HARTREE_TO_EV * ANGSTROM_TO_BOHR),
            "stress": stress,
        }


class EwaldContribution(nn.Module):
    """Call actual public Ops Ewald energy with registered setup state.

    Parameters
    ----------
    alpha : torch.Tensor
        Detached numerical splitting parameter ``[B]``; matches the eager
        Toolkit convention. This is setup data, not a cell degree of freedom.
    miller_indices : torch.Tensor
        Retained signed integer reciprocal topology ``[K,3]`` from public
        ``generate_ewald_miller_indices``. It must conservatively cover the
        cell envelope used by this calculation; rebuild setup beyond it.
    cutoff : float
        Real-space neighbor cutoff in Angstrom. Supply complete full-list
        physics neighbors through ``prepare_physics_inputs``.
    max_atoms_per_system : int
        Host-known positive atom bound for the reciprocal launch. Reprepare
        for larger systems. Cartesian reciprocal vectors are recomputed from
        the live cell inside every forward, preserving physical stress.
    coulomb_constant : float, default=14.3996
        Same eV/Angstrom/elementary-charge convention as Toolkit Ewald.
    """

    fixed = False

    def __init__(
        self,
        alpha: torch.Tensor,
        miller_indices: torch.Tensor,
        *,
        cutoff: float,
        max_atoms_per_system: int,
        coulomb_constant: float = 14.3996,
    ) -> None:
        super().__init__()
        if max_atoms_per_system <= 0:
            raise ValueError("max_atoms_per_system must be positive")
        if (
            miller_indices.ndim != 2
            or miller_indices.shape[1] != 3
            or miller_indices.dtype not in (torch.int32, torch.int64)
        ):
            raise ValueError("miller_indices must be signed integer [K,3] topology")
        self.register_buffer("alpha", alpha.detach().clone())
        self.register_buffer("miller_indices", miller_indices.detach().clone())
        self.cutoff = cutoff
        self.max_atoms_per_system = max_atoms_per_system
        self.coulomb_constant = coulomb_constant

    def forward(
        self,
        batch: Mapping[str, torch.Tensor],
        geometry: GeometryContext,
        outputs: Mapping[str, torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        """Return total differentiable Coulomb energy with predicted-charge response."""
        from nvalchemiops.torch.interactions.electrostatics.ewald import (
            ewald_real_space,
            ewald_reciprocal_space_from_miller_indices,
        )

        if geometry.cell is None:
            raise ValueError("EwaldContribution requires periodic cell geometry")
        if "charges" not in outputs:
            raise ValueError("EwaldContribution requires native predicted charges")
        systems = geometry.batch_ptr.shape[0] - 1
        # Ops accumulates reciprocal corrections in float64. Matching all
        # differentiable inputs to that precision also matches its registered
        # backward metadata; these casts retain native charge/cell response.
        positions = geometry.positions.double()
        charges = outputs["charges"].double()
        cell = geometry.cell.double()
        alpha = self.alpha.double()
        # The shared source covers the largest physics cutoff. Ops consumes
        # every unmasked real-space slot, so admit Ewald's own cutoff here.
        matrix, shifts = _physics_cutoff_topology(batch, geometry, self.cutoff)
        # Single-system entry points avoid inferring a per-system launch bound.
        groups = geometry.batch_idx if systems > 1 else None
        real = ewald_real_space(
            positions=positions,
            charges=charges,
            cell=cell,
            alpha=alpha,
            neighbor_matrix=matrix,
            neighbor_matrix_shifts=shifts,
            mask_value=geometry.positions.shape[0],
            batch_idx=groups,
        )
        reciprocal = ewald_reciprocal_space_from_miller_indices(
            positions=positions,
            charges=charges,
            cell=cell,
            miller_indices=self.miller_indices,
            alpha=alpha,
            batch_idx=groups,
            max_atoms_per_system=self.max_atoms_per_system,
        )
        per_atom = (real + reciprocal) * self.coulomb_constant
        energy = per_atom.new_zeros(systems).index_add(0, geometry.batch_idx.long(), per_atom)
        return {"energy": energy[:, None]}
