# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Runtime derivative behavior at empty and disconnected graph boundaries."""

from __future__ import annotations

import pytest
import torch

from nvalchemi_models.derivatives import derive
from nvalchemi_models.geometry import coo_geometry


def _batch(edge_count: int, *, independent_edges: bool = False) -> dict[str, torch.Tensor]:
    positions = torch.tensor(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]], dtype=torch.float32
    )
    if edge_count:
        edge_index = torch.tensor([[0], [1]], dtype=torch.int32)
        shifts = torch.zeros((1, 3), dtype=torch.int32)
        edge_vectors = torch.tensor([[1.0, 0.0, 0.0]], dtype=torch.float32)
        edge_distances = torch.ones((1,), dtype=torch.float32)
    else:
        edge_index = torch.empty((2, 0), dtype=torch.int32)
        shifts = torch.empty((0, 3), dtype=torch.int32)
        edge_vectors = torch.empty((0, 3), dtype=torch.float32)
        edge_distances = torch.empty((0,), dtype=torch.float32)
    batch = {
        "atomic_numbers": torch.ones((3,), dtype=torch.int32),
        "batch_idx": torch.tensor([0, 0, 1], dtype=torch.int32),
        "batch_ptr": torch.tensor([0, 2, 3], dtype=torch.int32),
        "edge_index": edge_index,
        "cell": torch.eye(3, dtype=torch.float32).expand(2, 3, 3).clone(),
    }
    if independent_edges:
        batch["edge_vectors"] = edge_vectors
        batch["edge_distances"] = edge_distances
    else:
        batch["positions"] = positions
        batch["edge_shifts"] = shifts
    return batch


@pytest.mark.parametrize("energy_value", (1.0e100, 1.0e308))
def test_empty_edge_derivatives_are_zero_and_keep_parameter_backward(energy_value: float) -> None:
    batch = _batch(edge_count=0)
    parameter = torch.tensor(energy_value, dtype=torch.float64, requires_grad=True)
    _inputs, geometry = coo_geometry(batch, forces=True, stress=True)
    energy = parameter.expand(2, 1)
    outputs = derive(energy, geometry, forces=True, stress=True, create_graph=True)
    forces, stress = outputs["forces"], outputs["stress"]

    assert energy.shape == (2, 1)
    torch.testing.assert_close(energy, torch.full((2, 1), energy_value, dtype=torch.float64))
    assert torch.isfinite(energy).all()
    assert forces.shape == (3, 3) and forces.dtype == geometry._position_target.dtype
    assert stress.shape == (2, 3, 3) and stress.dtype == geometry._position_target.dtype
    assert torch.count_nonzero(forces) == 0
    assert torch.count_nonzero(stress) == 0
    assert forces.requires_grad and stress.requires_grad
    force_loss = (forces - 0.5).square().sum()
    stress_loss = (stress + 0.25).square().sum()
    force_gradient = torch.autograd.grad(force_loss, parameter, retain_graph=True)[0]
    stress_gradient = torch.autograd.grad(stress_loss, parameter)[0]
    assert force_gradient.item() == 0.0
    assert stress_gradient.item() == 0.0


def test_empty_precomputed_edge_derivatives_return_exact_zero_efs() -> None:
    batch = _batch(edge_count=0, independent_edges=True)
    parameter = torch.tensor(1.0e100, dtype=torch.float64, requires_grad=True)
    _inputs, geometry = coo_geometry(batch, mode="independent_edges", forces=True, stress=True)
    energy = parameter.expand(2, 1)
    outputs = derive(energy, geometry, forces=True, stress=True, create_graph=False)
    forces, stress = outputs["forces"], outputs["stress"]

    torch.testing.assert_close(energy, torch.full((2, 1), 1.0e100, dtype=torch.float64))
    assert torch.isfinite(energy).all()
    assert forces.shape == (3, 3) and forces.dtype == geometry.edge_vectors.dtype
    assert stress.shape == (2, 3, 3) and stress.dtype == geometry.edge_vectors.dtype
    assert torch.count_nonzero(forces) == 0
    assert torch.count_nonzero(stress) == 0


def test_nonempty_disconnected_geometry_returns_connected_zero_derivatives() -> None:
    for independent_edges in (False, True):
        batch = _batch(edge_count=1, independent_edges=independent_edges)
        parameter = torch.tensor(2.0, dtype=torch.float64, requires_grad=True)
        _inputs, geometry = coo_geometry(
            batch,
            mode="independent_edges" if independent_edges else "positions",
            forces=True,
            stress=True,
        )
        energy = parameter.expand(2, 1)
        outputs = derive(energy, geometry, forces=True, stress=True, create_graph=True)

        assert torch.isfinite(outputs["forces"]).all()
        assert torch.isfinite(outputs["stress"]).all()
        assert torch.count_nonzero(outputs["forces"]) == 0
        assert torch.count_nonzero(outputs["stress"]) == 0
        assert outputs["forces"].requires_grad and outputs["stress"].requires_grad
        (outputs["forces"].square().sum() + outputs["stress"].square().sum()).backward()
        assert parameter.grad is not None
        assert parameter.grad.item() == 0.0


@pytest.mark.parametrize(("forces", "stress"), [(True, False), (False, True), (True, True)])
@pytest.mark.parametrize("constant", [False, True])
@pytest.mark.parametrize(
    ("context", "enabled"),
    [
        (torch.no_grad, False),
        (lambda: torch.set_grad_enabled(False), False),
        (torch.inference_mode, False),
        (torch.inference_mode, True),
    ],
    ids=["no_grad", "set_grad_disabled", "inference", "inference_enable_grad"],
)
def test_derivation_requires_grad_context_even_for_prebuilt_graphs_and_constants(
    forces, stress, constant, context, enabled
) -> None:
    _, geometry = coo_geometry(_batch(1), forces=True, stress=True)
    energy = torch.ones(2, 1) if constant else geometry.positions.square().sum().expand(2, 1)
    with context(), torch.set_grad_enabled(enabled):
        message = (
            "Energy-derived outputs do not support torch.inference_mode"
            if context is torch.inference_mode
            else "Gradient recording is disabled"
        )
        with pytest.raises(RuntimeError, match=message):
            derive(energy, geometry, forces=forces, stress=stress, create_graph=True)
