# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Literal public-batch checks for the explicit family scenario adapters."""

from __future__ import annotations

from dataclasses import replace

import pytest
import torch

from tests._support.families import AIMNET2, FAMILY_CASES, MACE, SEVENNET, UMA
from tests._support.family import family_index_key, family_shift_key
from tests._support.scenarios import PERIODIC_THREE_SYSTEMS


def _assert_tensor_fields(batch, expected_fields) -> None:
    for name, (values, dtype) in expected_fields.items():
        actual = batch[name]
        assert actual.dtype == dtype
        torch.testing.assert_close(
            actual,
            torch.tensor(values, dtype=dtype),
            rtol=0,
            atol=0,
        )


_COMMON_EXPECTED_FIELDS = {
    "atomic_numbers": ((1, 8, 8, 1, 8, 1), torch.int32),
    "positions": (
        (
            (0.2, -0.3, 0.1),
            (1.1, 0.25, -0.15),
            (-0.4, 0.6, 0.2),
            (0.45, 1.3, -0.1),
            (1.25, 0.95, 0.55),
            (-0.7, -0.2, 0.8),
        ),
        torch.float32,
    ),
    "batch_idx": ((0, 0, 1, 1, 1, 2), torch.int32),
    "batch_ptr": ((0, 2, 5, 6), torch.int32),
    "cell": (
        (
            ((5.0, 0.2, 0.0), (0.0, 4.0, 0.1), (0.0, 0.0, 3.0)),
            ((4.0, 0.0, 0.1), (0.3, 3.0, 0.0), (0.0, 0.0, 2.0)),
            ((2.5, 0.0, 0.0), (0.0, 3.5, 0.2), (0.1, 0.0, 4.5)),
        ),
        torch.float32,
    ),
}


@pytest.mark.parametrize("case", FAMILY_CASES, ids=lambda case: case.name)
def test_family_case_capabilities_are_explicit(case) -> None:
    assert case.capabilities.layout in {"coo", "matrix", "graph_free"}
    assert case.capabilities.geometry_modes
    assert isinstance(case.capabilities.supports_cpu_construction, bool)
    assert set(case.capabilities.runner_factories) <= {"predictor", "training"}
    assert case.capabilities.derivatives in {"autograd", "direct"}
    graph_free_modes = {"positions_cell"}
    if case.capabilities.layout == "graph_free":
        assert set(case.capabilities.geometry_modes) <= graph_free_modes
    else:
        assert not set(case.capabilities.geometry_modes) & graph_free_modes


@pytest.mark.parametrize(
    "case",
    tuple(case for case in FAMILY_CASES if case.capabilities.layout == "graph_free"),
    ids=lambda case: case.name,
)
def test_graph_free_adapter_matches_literal_public_batch(case) -> None:
    batch = case.encode(PERIODIC_THREE_SYSTEMS, torch.device("cpu"), "positions_cell")
    _assert_tensor_fields(batch, _COMMON_EXPECTED_FIELDS)
    _assert_tensor_fields(batch, {"pbc": (((True, True, True),) * 3, torch.bool)})
    neighbor_fields = {
        "edge_index",
        "edge_shifts",
        "edge_vectors",
        "edge_distances",
        "neighbor_matrix",
        "neighbor_matrix_shifts",
        "num_neighbors",
    }
    assert not batch.keys() & neighbor_fields
    assert set(case.capabilities.conditioning) <= batch.keys()


@pytest.mark.parametrize("case", (MACE, SEVENNET, UMA), ids=lambda case: case.name)
def test_graph_adapter_matches_literal_public_batch(case) -> None:
    batch = case.encode(PERIODIC_THREE_SYSTEMS, torch.device("cpu"), "lattice_shifts")
    _assert_tensor_fields(batch, _COMMON_EXPECTED_FIELDS)
    edge_values = ((0, 0, 1, 2, 3, 3, 4), (1, 1, 0, 3, 2, 4, 3))
    _assert_tensor_fields(
        batch,
        {
            family_index_key(case): (edge_values, torch.int32),
            family_shift_key(case): (
                (
                    (0, 0, 0),
                    (0, 1, 0),
                    (0, 0, 0),
                    (0, 0, 0),
                    (0, 0, 0),
                    (1, 0, 0),
                    (-1, 0, 0),
                ),
                torch.int32,
            ),
        },
    )


def test_uma_adapter_encodes_neutral_integer_conditioning() -> None:
    batch = UMA.encode(PERIODIC_THREE_SYSTEMS, torch.device("cpu"), "lattice_shifts")
    _assert_tensor_fields(
        batch,
        {
            "charge": ((0, 0, 0), torch.int32),
            "spin": ((0, 0, 0), torch.int32),
            "task_index": (0, torch.int32),
        },
    )


def test_aimnet2_matrix_adapter_preserves_duplicate_neighbor_images() -> None:
    batch = AIMNET2.encode(PERIODIC_THREE_SYSTEMS, torch.device("cpu"), "lattice_shifts")
    _assert_tensor_fields(batch, _COMMON_EXPECTED_FIELDS)
    _assert_tensor_fields(
        batch,
        {
            "neighbor_matrix": (
                ((1, 1), (0, -1), (3, -1), (2, 4), (3, -1), (-1, -1)),
                torch.int32,
            ),
            "neighbor_matrix_shifts": (
                (
                    ((0, 0, 0), (0, 1, 0)),
                    ((0, 0, 0), (0, 0, 0)),
                    ((0, 0, 0), (0, 0, 0)),
                    ((0, 0, 0), (1, 0, 0)),
                    ((-1, 0, 0), (0, 0, 0)),
                    ((0, 0, 0), (0, 0, 0)),
                ),
                torch.int32,
            ),
            "num_neighbors": ((2, 1, 1, 2, 1, 0), torch.int32),
            "charge": ((0.35, -0.2, 0.0), torch.float32),
            "spin": ((0.15, 0.3, 0.0), torch.float32),
        },
    )


def test_family_adapter_rejects_unsupported_geometry_mode_explicitly() -> None:
    with pytest.raises(ValueError, match="does not support 'edge_vectors'"):
        AIMNET2.encode(PERIODIC_THREE_SYSTEMS, torch.device("cpu"), "edge_vectors")


def test_family_encoders_preserve_rank_for_empty_edge_layouts() -> None:
    scenario = replace(
        PERIODIC_THREE_SYSTEMS,
        name="one_atom_no_edges",
        atomic_numbers=(1,),
        positions=((0.2, -0.3, 0.1),),
        batch_idx=(0,),
        batch_ptr=(0, 1),
        edge_pairs=(),
        cells=(PERIODIC_THREE_SYSTEMS.cells[0],),
        lattice_shifts=(),
        cartesian_shifts=(),
        edge_weights=(),
        charge=(0.35,),
        spin=(0.15,),
    )
    device = torch.device("cpu")
    for case in (MACE, SEVENNET, UMA):
        lattice = case.encode(scenario, device, "lattice_shifts")
        edge_count = 0
        assert lattice[family_index_key(case)].shape == (2, edge_count)
        assert lattice[family_shift_key(case)].shape == (edge_count, 3)

        cartesian = case.encode(scenario, device, "cartesian_shifts")
        assert cartesian[family_index_key(case)].shape == (2, edge_count)
        assert cartesian[family_shift_key(case)].shape == (edge_count, 3)

        edge_vectors = case.encode(scenario, device, "edge_vectors")
        assert edge_vectors[family_index_key(case)].shape == (2, edge_count)
        assert edge_vectors["edge_vectors"].shape == (0, 3)
        if case in (MACE, SEVENNET, UMA):
            assert "edge_distances" not in edge_vectors
            assert "positions" not in edge_vectors

    matrix = AIMNET2.encode(scenario, device, "lattice_shifts")
    assert matrix["neighbor_matrix"].shape == (1, 0)
    assert matrix["neighbor_matrix_shifts"].shape == (1, 0, 3)


def test_uma_adapter_returns_independent_caller_owned_batches() -> None:
    device = torch.device("cpu")
    first = UMA.encode(PERIODIC_THREE_SYSTEMS, device, "lattice_shifts")
    second = UMA.encode(PERIODIC_THREE_SYSTEMS, device, "lattice_shifts")

    assert first.keys() == second.keys()
    for name, value in first.items():
        other = second[name]
        assert value is not other
        assert value.data_ptr() != other.data_ptr()
        assert not value.requires_grad
