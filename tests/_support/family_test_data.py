# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Named literal inputs used by the shared family contract tests."""

from __future__ import annotations

from typing import Any

import pytest
import torch

from tests._support.families import FAMILY_CASES
from tests._support.family import (
    FamilyCase,
    GeometryInputMode,
    RunnerFactory,
    family_index_key,
    family_unsupported_reason,
)
from tests._support.scenarios import PERIODIC_THREE_SYSTEMS, GraphScenario

TWO_ATOM_PERIODIC = GraphScenario(
    name="two_atom_periodic",
    atomic_numbers=(1, 8),
    positions=((0.0, 0.0, 0.0), (1.1, 0.3, 0.2)),
    batch_idx=(0, 0),
    batch_ptr=(0, 2),
    edge_pairs=((0, 1), (1, 0)),
    cells=(((8.0, 0.0, 0.0), (0.0, 8.0, 0.0), (0.0, 0.0, 8.0)),),
    lattice_shifts=((0, 0, 0), (0, 0, 0)),
    cartesian_shifts=((0.0, 0.0, 0.0), (0.0, 0.0, 0.0)),
    edge_weights=(1.0, 1.0),
    charge=(0.0,),
    spin=(0.0,),
)


THREE_SYSTEMS_WITH_EMPTY_MIDDLE = GraphScenario(
    name="three_systems_with_empty_middle",
    atomic_numbers=(1, 8, 1, 8, 1, 8),
    positions=(
        (0.0, 0.0, 0.0),
        (1.1, 0.3, 0.2),
        (0.0, 0.0, 0.0),
        (1.1, 0.3, 0.2),
        (0.0, 0.0, 0.0),
        (1.1, 0.3, 0.2),
    ),
    batch_idx=(0, 0, 1, 1, 2, 2),
    batch_ptr=(0, 2, 4, 6),
    edge_pairs=((0, 1), (1, 0), (4, 5), (5, 4)),
    cells=(
        ((8.0, 0.0, 0.0), (0.0, 8.0, 0.0), (0.0, 0.0, 8.0)),
        ((8.0, 0.0, 0.0), (0.0, 8.0, 0.0), (0.0, 0.0, 8.0)),
        ((8.0, 0.0, 0.0), (0.0, 8.0, 0.0), (0.0, 0.0, 8.0)),
    ),
    lattice_shifts=((0, 0, 0),) * 4,
    cartesian_shifts=((0.0, 0.0, 0.0),) * 4,
    edge_weights=(1.0, 1.0, 1.0, 1.0),
    charge=(0.0, 0.0, 0.0),
    spin=(0.0, 0.0, 0.0),
)


def family_batch(
    case: FamilyCase,
    device: torch.device,
    *,
    geometry_mode: GeometryInputMode | None = None,
    scenario: GraphScenario = TWO_ATOM_PERIODIC,
) -> dict[str, torch.Tensor]:
    """Encode one named literal scenario through a family adapter.

    An omitted ``geometry_mode`` selects the family's first declared mode.
    """
    if geometry_mode is None:
        geometry_mode = case.capabilities.geometry_modes[0]
    return case.encode(scenario, device, geometry_mode)


def family_params(
    *factories: RunnerFactory,
    neighbor_inputs: bool = False,
    autograd_derivatives: bool = False,
    cpu_only: bool = False,
    mark_cuda: bool = True,
) -> tuple[Any, ...]:
    """Return every registered family as a parameter of one shared test.

    A family whose declared capabilities do not cover the test stays in the
    parameter list as a skipped ``pytest.param`` with the missing capability
    as its reason, so its test id is reported, never dropped.

    Parameters
    ----------
    *factories : {"predictor", "training"}
        Shared runner conveniences the test calls on the model.
    neighbor_inputs : bool, default=False
        Whether the test builds or edits public neighbor inputs.
    autograd_derivatives : bool, default=False
        Whether the test differentiates energy through the geometry inputs.
    cpu_only : bool, default=False
        Keep only families constructible on CPU.
    mark_cuda : bool, default=True
        Mark families without CPU construction ``cuda``.

    Returns
    -------
    tuple
        Family cases or marked ``pytest.param`` entries.
    """
    params = []
    for case in FAMILY_CASES:
        if cpu_only and not case.capabilities.supports_cpu_construction:
            continue
        reason = family_unsupported_reason(
            case,
            *factories,
            neighbor_inputs=neighbor_inputs,
            autograd_derivatives=autograd_derivatives,
        )
        marks = [] if reason is None else [pytest.mark.skip(reason=reason)]
        if mark_cuda and not case.capabilities.supports_cpu_construction:
            marks.append(pytest.mark.cuda)
        params.append(pytest.param(case, marks=marks, id=case.name) if marks else case)
    return tuple(params)


def _lifecycle_scenario(
    name: str,
    positions: tuple[tuple[float, float, float], ...],
    batch_idx: tuple[int, ...],
    batch_ptr: tuple[int, ...],
    edge_pairs: tuple[tuple[int, int], ...],
) -> GraphScenario:
    """Create zero-shift size variants for one runner reuse sequence."""
    system_count = len(batch_ptr) - 1
    cells = tuple(((8.0, 0.0, 0.0), (0.0, 8.0, 0.0), (0.0, 0.0, 8.0)) for _ in range(system_count))
    shifts = ((0, 0, 0),) * len(edge_pairs)
    return GraphScenario(
        name=name,
        atomic_numbers=tuple((1, 8, 1, 8, 1)[: len(positions)]),
        positions=positions,
        batch_idx=batch_idx,
        batch_ptr=batch_ptr,
        edge_pairs=edge_pairs,
        cells=cells,
        lattice_shifts=shifts,
        cartesian_shifts=((0.0, 0.0, 0.0),) * len(edge_pairs),
        edge_weights=(1.0,) * len(edge_pairs),
        charge=(0.0,) * system_count,
        spin=(0.0,) * system_count,
    )


_PAIR_POSITIONS = ((0.0, 0.0, 0.0), (1.1, 0.3, 0.2))
_GROWN_POSITIONS = (*_PAIR_POSITIONS, *_PAIR_POSITIONS)
_FIVE_POSITIONS = (*_GROWN_POSITIONS, (1.6, 0.5, 0.1))
_PAIR_EDGES = ((0, 1), (1, 0))
_BOTH_PAIR_EDGES = (*_PAIR_EDGES, (2, 3), (3, 2))

LIFECYCLE_ORIGINAL = _lifecycle_scenario(
    "original",
    _PAIR_POSITIONS,
    (0, 0),
    (0, 2),
    _PAIR_EDGES,
)
LIFECYCLE_TWO_SYSTEMS = _lifecycle_scenario(
    "two_systems",
    _GROWN_POSITIONS,
    (0, 0, 1, 1),
    (0, 2, 4),
    _PAIR_EDGES,
)
LIFECYCLE_WITH_EDGES = _lifecycle_scenario(
    "with_edges",
    _GROWN_POSITIONS,
    (0, 0, 1, 1),
    (0, 2, 4),
    _BOTH_PAIR_EDGES,
)
LIFECYCLE_WITH_MORE_NODES = _lifecycle_scenario(
    "with_more_nodes",
    _FIVE_POSITIONS,
    (0, 0, 1, 1, 1),
    (0, 2, 5),
    _BOTH_PAIR_EDGES,
)
LIFECYCLE_ZERO_EDGES = _lifecycle_scenario(
    "zero_edges",
    _FIVE_POSITIONS,
    (0, 0, 1, 1, 1),
    (0, 2, 5),
    (),
)
LIFECYCLE_ONE_EDGE = _lifecycle_scenario(
    "one_edge",
    _GROWN_POSITIONS,
    (0, 0, 1, 1),
    (0, 2, 4),
    ((0, 1),),
)
LIFECYCLE_ONE_NODE = _lifecycle_scenario(
    "one_node",
    ((0.0, 0.0, 0.0),),
    (0,),
    (0, 1),
    (),
)


def family_lifecycle_batches(
    case: FamilyCase,
    device: torch.device,
    geometry_mode: GeometryInputMode,
) -> tuple[tuple[str, dict[str, torch.Tensor]], ...]:
    """Encode named independent-size cases for one reusable public runner."""
    scenarios = (
        LIFECYCLE_ORIGINAL,
        LIFECYCLE_TWO_SYSTEMS,
        LIFECYCLE_WITH_EDGES,
        LIFECYCLE_WITH_MORE_NODES,
        LIFECYCLE_ZERO_EDGES,
        LIFECYCLE_ONE_EDGE,
        LIFECYCLE_ONE_NODE,
        PERIODIC_THREE_SYSTEMS,
        LIFECYCLE_ORIGINAL,
    )
    names = (*tuple(scenario.name for scenario in scenarios[:-1]), "returned_original")
    return tuple(
        (name, case.encode(scenario, device, geometry_mode))
        for name, scenario in zip(names, scenarios, strict=True)
    )


def lifecycle_index_variants(
    case: FamilyCase, batch: dict[str, torch.Tensor]
) -> tuple[tuple[str, dict[str, torch.Tensor | int]], ...]:
    """Return the four supported wide/mixed index forms for one lifecycle batch."""
    edge_name = (
        "neighbor_matrix" if case.capabilities.layout == "matrix" else family_index_key(case)
    )
    variants: list[tuple[str, dict[str, torch.Tensor | int]]] = []
    for name, edge_dtype, batch_dtype, pointer_dtype, sizing in (
        ("all_wide", torch.int64, torch.int64, torch.int64, "batch_ptr"),
        ("mixed_with_pointer", torch.int64, torch.int32, torch.int64, "batch_ptr"),
        ("mixed_with_num_systems", torch.int32, torch.int64, torch.int32, "num_systems"),
        ("inferred", torch.int64, torch.int64, torch.int32, "inferred"),
    ):
        variant: dict[str, torch.Tensor | int] = dict(batch)
        variant[edge_name] = batch[edge_name].to(dtype=edge_dtype)
        variant["batch_idx"] = batch["batch_idx"].to(dtype=batch_dtype)
        if sizing == "batch_ptr":
            variant["batch_ptr"] = batch["batch_ptr"].to(dtype=pointer_dtype)
        else:
            variant.pop("batch_ptr")
            if sizing == "num_systems":
                variant["num_systems"] = int(batch["cell"].shape[0])
        variants.append((name, variant))
    return tuple(variants)


_GEOMETRY_INPUTS = frozenset(
    {
        "positions",
        "cell",
        "edge_shifts",
        "neighbor_list_shifts",
        "neighbor_matrix_shifts",
        "edge_vectors",
        "edge_distances",
    }
)


def mixed_geometry_batch(batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Cast floating geometry fields across float64, float16, and bfloat16."""
    result = dict(batch)
    floating_index = 0
    dtypes = (torch.float64, torch.float16, torch.bfloat16)
    for name, value in batch.items():
        if name in _GEOMETRY_INPUTS and value.is_floating_point():
            result[name] = value.detach().to(dtypes[floating_index % len(dtypes)]).clone()
            result[name].requires_grad_(True)
            floating_index += 1
    return result


def float32_geometry_batch(batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Return an explicit float32 reference for a mixed-precision geometry batch."""
    return {
        name: value.detach().to(torch.float32).clone().requires_grad_(True)
        if name in _GEOMETRY_INPUTS and value.is_floating_point()
        else value
        for name, value in batch.items()
    }


def float64_geometry_batch(batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Widen every floating public geometry field to float64."""
    return {
        name: value.detach().to(torch.float64).clone().requires_grad_(True)
        if name in _GEOMETRY_INPUTS and value.is_floating_point()
        else value
        for name, value in batch.items()
    }
