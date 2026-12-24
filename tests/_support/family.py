# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Minimal immutable descriptors for the supported native model families."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, Literal, Protocol

import torch


class LogicalScenario(Protocol):
    """Literal logical data that can be encoded into a family's public batch."""

    name: str


# ``positions_cell`` is the graph-free encoding: positions, per-system cells and
# periodic flags with no neighbor input, for families that build their own
# neighbor or image lists.
GeometryInputMode = Literal["lattice_shifts", "cartesian_shifts", "edge_vectors", "positions_cell"]
RunnerFactory = Literal["predictor", "training"]


@dataclass(frozen=True)
class FamilyCapabilities:
    """Public input capabilities and CPU model-construction support.

    Attributes
    ----------
    layout : {"coo", "matrix", "graph_free"}
        Neighbor input layout; ``graph_free`` families take no neighbor input.
    supports_cpu_construction : bool
        CPU construction and boundary checks; operator execution is tested
        separately.
    geometry_modes : tuple of GeometryInputMode
        Public geometry encodings the family accepts.
    conditioning : tuple of str
        Conditioning inputs added by the family encoder.
    extra_outputs : tuple of str
        Direct outputs beyond energy returned by the output evaluator.
    runner_factories : tuple of {"predictor", "training"}
        Shared runner conveniences exposed by the model as ``make_predictor``
        and ``make_training_runner``. An inference-only family omits
        ``training``.
    derivatives : {"autograd", "direct"}
        Whether forces and stress come from autograd through the geometry
        inputs or are direct model outputs with no input adjoints.
    """

    layout: Literal["coo", "matrix", "graph_free"]
    supports_cpu_construction: bool
    geometry_modes: tuple[GeometryInputMode, ...]
    conditioning: tuple[str, ...] = ()
    extra_outputs: tuple[str, ...] = ()
    runner_factories: tuple[RunnerFactory, ...] = ("predictor", "training")
    derivatives: Literal["autograd", "direct"] = "autograd"


@dataclass(frozen=True)
class FamilyCase:
    """Fresh public model construction, input encoding, and raw-output evaluation."""

    name: str
    model_factory: Callable[[torch.device, bool], Any]
    encoder: Callable[[LogicalScenario, torch.device, GeometryInputMode], dict[str, torch.Tensor]]
    energy_evaluator: Callable[[Any, Mapping[str, torch.Tensor]], torch.Tensor]
    capabilities: FamilyCapabilities
    output_evaluator: (
        Callable[[Any, Mapping[str, torch.Tensor]], Mapping[str, torch.Tensor]] | None
    ) = None

    def make_model(self, device: torch.device, validate_inputs: bool = False) -> Any:
        """Return a new model using this family's retained tiny test profile."""
        return self.model_factory(device, validate_inputs)

    def encode(
        self,
        scenario: LogicalScenario,
        device: torch.device,
        geometry_mode: GeometryInputMode,
    ) -> dict[str, torch.Tensor]:
        """Create fresh caller-owned tensors for one named scenario."""
        if geometry_mode not in self.capabilities.geometry_modes:
            raise ValueError(f"{self.name} does not support {geometry_mode!r} inputs")
        return self.encoder(scenario, device, geometry_mode)

    def evaluate_energy(self, model: Any, batch: Mapping[str, torch.Tensor]) -> torch.Tensor:
        """Evaluate the real family's raw forward and return per-system energy."""
        return self.energy_evaluator(model, batch)

    def evaluate_outputs(
        self, model: Any, batch: Mapping[str, torch.Tensor]
    ) -> Mapping[str, torch.Tensor]:
        """Evaluate raw named outputs when the test adapter exposes them."""
        if self.output_evaluator is None:
            return {"energy": self.evaluate_energy(model, batch)}
        outputs = self.output_evaluator(model, batch)
        if "energy" not in outputs:
            raise ValueError(f"{self.name} output evaluator must return energy")
        missing = set(self.capabilities.extra_outputs) - set(outputs)
        if missing:
            raise ValueError(
                f"{self.name} output evaluator omitted capabilities: {sorted(missing)}"
            )
        return outputs


def family_unsupported_reason(
    case: FamilyCase,
    *factories: RunnerFactory,
    neighbor_inputs: bool = False,
    autograd_derivatives: bool = False,
) -> str | None:
    """Return why a family's declared capabilities do not cover a shared test.

    Parameters
    ----------
    case : FamilyCase
        Family under test.
    *factories : {"predictor", "training"}
        Shared runner conveniences the test calls on the model.
    neighbor_inputs : bool, default=False
        Whether the test builds or edits public neighbor inputs.
    autograd_derivatives : bool, default=False
        Whether the test differentiates energy through the geometry inputs.

    Returns
    -------
    str or None
        The missing capability, or ``None`` when the family covers the test.
    """
    capabilities = case.capabilities
    missing = sorted(set(factories) - set(capabilities.runner_factories))
    if missing:
        return f"{case.name}: no {' / '.join(missing)} runner"
    if neighbor_inputs and capabilities.layout == "graph_free":
        return f"{case.name}: graph-free, takes no neighbor inputs"
    if autograd_derivatives and capabilities.derivatives != "autograd":
        return f"{case.name}: {capabilities.derivatives} forces and stress, no autograd through the geometry"
    return None


def family_supports(
    case: FamilyCase,
    *factories: RunnerFactory,
    neighbor_inputs: bool = False,
    autograd_derivatives: bool = False,
) -> bool:
    """Return whether a family declares every capability a shared test needs."""
    return (
        family_unsupported_reason(
            case,
            *factories,
            neighbor_inputs=neighbor_inputs,
            autograd_derivatives=autograd_derivatives,
        )
        is None
    )


def family_index_key(case: FamilyCase) -> str:
    """Return the canonical neighbor-index field for a family's geometry layout."""
    return "neighbor_matrix" if case.capabilities.layout == "matrix" else "edge_index"


def family_shift_key(case: FamilyCase) -> str:
    """Return the geometry-helper shift field for a family's geometry layout."""
    return "neighbor_matrix_shifts" if case.capabilities.layout == "matrix" else "edge_shifts"


def common_graph_tensors(scenario: Any, device: torch.device) -> dict[str, torch.Tensor]:
    """Build fresh common graph tensors from immutable scenario literals."""
    return {
        "atomic_numbers": torch.tensor(scenario.atomic_numbers, dtype=torch.int32, device=device),
        "positions": torch.tensor(scenario.positions, dtype=torch.float32, device=device),
        "batch_idx": torch.tensor(scenario.batch_idx, dtype=torch.int32, device=device),
        "batch_ptr": torch.tensor(scenario.batch_ptr, dtype=torch.int32, device=device),
        "cell": torch.tensor(scenario.cells, dtype=torch.float32, device=device),
    }


def coo_edge_index(scenario: Any, device: torch.device) -> torch.Tensor:
    """Build sender and receiver rows directly as canonical ``[2,E]`` COO."""
    senders = tuple(sender for sender, _receiver in scenario.edge_pairs)
    receivers = tuple(receiver for _sender, receiver in scenario.edge_pairs)
    return torch.tensor((senders, receivers), dtype=torch.int32, device=device)


def encode_coo_batch(
    scenario: Any,
    device: torch.device,
    geometry_mode: GeometryInputMode,
) -> dict[str, torch.Tensor]:
    """Encode logical graph data directly in the canonical COO layout."""
    batch = common_graph_tensors(scenario, device)
    edge_index = coo_edge_index(scenario, device)
    batch["edge_index"] = edge_index
    if geometry_mode == "lattice_shifts":
        batch["edge_shifts"] = torch.tensor(
            scenario.lattice_shifts, dtype=torch.int32, device=device
        ).reshape(-1, 3)
    elif geometry_mode == "cartesian_shifts":
        batch.pop("cell")
        batch["edge_shifts"] = torch.tensor(
            scenario.cartesian_shifts, dtype=torch.float32, device=device
        ).reshape(-1, 3)
    elif geometry_mode == "edge_vectors":
        positions = batch["positions"]
        source = edge_index[0].to(torch.long)
        target = edge_index[1].to(torch.long)
        edge_system = batch["batch_idx"].index_select(0, source).to(torch.long)
        cell = batch["cell"].index_select(0, edge_system)
        shifts = torch.tensor(scenario.lattice_shifts, dtype=torch.float32, device=device).reshape(
            -1, 3
        )
        shift_cart = torch.einsum("ei,eij->ej", shifts, cell)
        vectors = positions.index_select(0, target) - positions.index_select(0, source) + shift_cart
        batch["edge_vectors"] = vectors
        batch["edge_distances"] = torch.linalg.vector_norm(vectors, dim=1)
    else:  # pragma: no cover - Literal plus capabilities make this unreachable.
        raise ValueError(f"unknown COO geometry input mode {geometry_mode!r}")
    return batch


def encode_graph_free_batch(
    scenario: Any,
    device: torch.device,
    geometry_mode: GeometryInputMode,
) -> dict[str, torch.Tensor]:
    """Encode logical atoms, batching and periodic cells without neighbor inputs.

    Every scenario cell is a periodic box, so each system is periodic along all
    three axes. The scenario's edge literals are not encoded.
    """
    if geometry_mode != "positions_cell":
        raise ValueError(f"graph-free inputs do not accept {geometry_mode!r} geometry")
    batch = common_graph_tensors(scenario, device)
    batch["pbc"] = torch.ones((batch["cell"].shape[0], 3), dtype=torch.bool, device=device)
    return batch


def encode_matrix_batch(
    scenario: Any,
    device: torch.device,
    geometry_mode: GeometryInputMode,
) -> dict[str, torch.Tensor]:
    """Encode logical directed graph edges in AIMNet2's padded neighbor matrix."""
    batch = common_graph_tensors(scenario, device)
    neighbors: list[list[int]] = [[] for _ in scenario.atomic_numbers]
    for central_atom, neighbor_atom in scenario.edge_pairs:
        neighbors[central_atom].append(neighbor_atom)
    width = max((len(row) for row in neighbors), default=0)
    matrix = torch.full((len(neighbors), width), -1, dtype=torch.int32, device=device)
    counts = torch.tensor([len(row) for row in neighbors], dtype=torch.int32, device=device)
    for atom, row in enumerate(neighbors):
        if row:
            matrix[atom, : len(row)] = torch.tensor(row, dtype=torch.int32, device=device)
    shift_dtype = torch.int32 if geometry_mode == "lattice_shifts" else torch.float32
    matrix_shifts = torch.zeros((len(neighbors), width, 3), dtype=shift_dtype, device=device)
    if geometry_mode == "cartesian_shifts":
        batch.pop("cell")
    elif geometry_mode != "lattice_shifts":
        raise ValueError("AIMNet2's public matrix input does not accept edge vectors")
    next_slot = [0] * len(neighbors)
    for edge, (central_atom, neighbor_atom) in enumerate(scenario.edge_pairs):
        slot = next_slot[central_atom]
        next_slot[central_atom] += 1
        matrix[central_atom, slot] = neighbor_atom
        shift = (
            scenario.lattice_shifts[edge]
            if geometry_mode == "lattice_shifts"
            else scenario.cartesian_shifts[edge]
        )
        matrix_shifts[central_atom, slot] = torch.tensor(shift, dtype=shift_dtype, device=device)
    batch.update(
        neighbor_matrix=matrix,
        neighbor_matrix_shifts=matrix_shifts,
        num_neighbors=counts,
        charge=torch.tensor(scenario.charge, dtype=torch.float32, device=device),
        spin=torch.tensor(scenario.spin, dtype=torch.float32, device=device),
    )
    return batch
