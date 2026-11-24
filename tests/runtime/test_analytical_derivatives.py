# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Independent eager contracts for shared conservative runtime behavior."""

from __future__ import annotations

import pytest
import torch

from nvalchemi_models.derivatives import derive
from nvalchemi_models.geometry import coo_geometry
from nvalchemi_models.potentials import PotentialRequest
from nvalchemi_models.runners import make_predictor, make_training_runner
from tests._support.analytical import AnalyticalPotential
from tests._support.analytical_reference import reference, squared_loss_parameter_gradient
from tests._support.family import coo_edge_index
from tests._support.scenarios import PERIODIC_THREE_SYSTEMS, GraphScenario


def _batch(scenario: GraphScenario, geometry_input_mode: str, device: torch.device):
    positions = torch.tensor(scenario.positions, dtype=torch.float32, device=device)
    edge_index = coo_edge_index(scenario, device)
    cell = torch.tensor(scenario.cells, dtype=torch.float32, device=device)
    batch = {
        "atomic_numbers": torch.tensor(scenario.atomic_numbers, dtype=torch.int32, device=device),
        "batch_idx": torch.tensor(scenario.batch_idx, dtype=torch.int32, device=device),
        "batch_ptr": torch.tensor(scenario.batch_ptr, dtype=torch.int32, device=device),
        "edge_index": edge_index,
        "edge_weights": torch.tensor(scenario.edge_weights, dtype=torch.float32, device=device),
    }
    if geometry_input_mode == "lattice_shifts":
        batch["positions"] = positions
        batch["cell"] = cell
        batch["edge_shifts"] = torch.tensor(
            scenario.lattice_shifts, dtype=torch.int32, device=device
        ).reshape(-1, 3)
    elif geometry_input_mode == "cartesian_shifts":
        batch["positions"] = positions
        batch["edge_shifts"] = torch.tensor(
            scenario.cartesian_shifts, dtype=torch.float32, device=device
        ).reshape(-1, 3)
    elif geometry_input_mode == "edge_vectors":
        source, target = edge_index[0].long(), edge_index[1].long()
        edge_batch = batch["batch_idx"].index_select(0, source).long()
        cell_for_edge = cell.index_select(0, edge_batch)
        lattice = torch.tensor(scenario.lattice_shifts, dtype=torch.float32, device=device)
        cartesian = torch.einsum("ei,eij->ej", lattice, cell_for_edge)
        batch["cell"] = cell
        batch["edge_vectors"] = (
            positions.index_select(0, target) - positions.index_select(0, source) + cartesian
        )
    else:
        raise ValueError(geometry_input_mode)
    return batch


_REQUESTS = tuple(
    (geometry_input_mode, outputs)
    for geometry_input_mode in ("lattice_shifts", "edge_vectors")
    for outputs in (
        ("energy",),
        ("forces",),
        ("stress",),
        ("energy", "forces"),
        ("energy", "stress"),
        ("forces", "stress"),
        ("energy", "forces", "stress"),
    )
) + tuple(
    ("cartesian_shifts", outputs) for outputs in (("energy",), ("forces",), ("energy", "forces"))
)


@pytest.mark.parametrize(
    ("geometry_input_mode", "outputs"),
    _REQUESTS,
    ids=[
        f"{PERIODIC_THREE_SYSTEMS.name}-{geometry_input_mode}-{'-'.join(outputs)}"
        for geometry_input_mode, outputs in _REQUESTS
    ],
)
def test_analytical_runtime_matches_literal_energy_force_stress_and_parameter_losses(
    geometry_input_mode: str, outputs: tuple[str, ...]
) -> None:
    model = AnalyticalPotential()
    batch = _batch(PERIODIC_THREE_SYSTEMS, geometry_input_mode, torch.device("cpu"))
    request = PotentialRequest(outputs)
    runner = make_training_runner(model, batch, request)
    values = runner(batch)
    expected = reference(
        PERIODIC_THREE_SYSTEMS,
        geometry_input_mode,
        a=float(model.a.detach()),
        b=float(model.b.detach()),
        c=float(model.c.detach()),
    )
    if "energy" in outputs:
        torch.testing.assert_close(
            values["energy"].reshape(-1), expected.energy, rtol=2e-5, atol=2e-5
        )

    if "forces" in outputs:
        forces = values["forces"]
        assert forces.shape == (6, 3)
        torch.testing.assert_close(
            forces, expected.forces.to(dtype=forces.dtype), rtol=2e-5, atol=2e-5
        )
        assert forces[5].tolist() == [0.0, 0.0, 0.0]
    if "stress" in outputs:
        stress = values["stress"]
        assert stress.shape == (3, 3, 3)
        torch.testing.assert_close(
            stress, expected.stress.to(dtype=stress.dtype), rtol=2e-5, atol=2e-5
        )
    assert tuple(values) == tuple(sorted(outputs))

    reference_outputs = {
        "energy": expected.energy.reshape(-1, 1),
        "forces": expected.forces.to(dtype=torch.float32),
        "stress": expected.stress.to(dtype=torch.float32),
    }
    parameters = model.state_tensors()
    for name in outputs:
        # Independent loss gradients use independent eager derivative graphs.
        value = runner(batch)[name]
        delta = torch.linspace(0.2, 0.6, value.numel(), dtype=value.dtype).reshape_as(value)
        target = reference_outputs[name] + delta
        loss = (value - target).square().sum()
        gradients = torch.autograd.grad(loss, parameters, retain_graph=False, allow_unused=True)
        expected_gradient = squared_loss_parameter_gradient(expected, name, target.detach())
        if name in {"forces", "stress"}:
            assert gradients[2] is None or torch.count_nonzero(gradients[2]) == 0
        actual_gradient = torch.stack(
            [
                torch.zeros((), dtype=torch.float64)
                if gradient is None
                else gradient.to(torch.float64)
                for gradient in gradients
            ]
        )
        torch.testing.assert_close(actual_gradient, expected_gradient, rtol=3e-4, atol=5e-5)
        assert torch.count_nonzero(actual_gradient) > 0


@pytest.mark.parametrize(
    "geometry_input_mode",
    ("lattice_shifts", "edge_vectors"),
    ids=lambda geometry_input_mode: f"{PERIODIC_THREE_SYSTEMS.name}-{geometry_input_mode}",
)
def test_analytical_reference_discriminates_force_sign_volume_and_shear(
    geometry_input_mode: str,
) -> None:
    expected = reference(PERIODIC_THREE_SYSTEMS, geometry_input_mode)
    assert torch.linalg.vector_norm(expected.forces) > 0
    assert torch.linalg.vector_norm(expected.stress) > 0
    assert not torch.allclose(expected.forces, -expected.forces)

    volumes = []
    for cell in PERIODIC_THREE_SYSTEMS.cells:
        determinant = torch.det(torch.tensor(cell, dtype=torch.float64)).abs()
        volumes.append(determinant)
    per_system_volume = torch.stack(volumes).reshape(-1, 1, 1)
    assert not torch.allclose(expected.stress, expected.stress * per_system_volume)

    # The off-axis anisotropic term makes unsymmetrized and doubled virials distinct.
    assert torch.allclose(expected.stress, expected.stress.transpose(-1, -2))
    assert not torch.allclose(expected.stress, expected.unsymmetrized_stress)
    assert torch.count_nonzero(expected.stress[:, (0, 1), (1, 0)]) > 0
    doubled_shear = expected.stress.clone()
    doubled_shear[:, 0, 1] *= 2
    doubled_shear[:, 1, 0] *= 2
    assert not torch.allclose(expected.stress, doubled_shear)


def test_supplied_distance_cache_is_energy_only_and_geometry_connected_for_derivatives() -> None:
    model = AnalyticalPotential()
    batch = _batch(PERIODIC_THREE_SYSTEMS, "edge_vectors", torch.device("cpu"))
    wrong_cache = torch.full((batch["edge_index"].shape[1],), 2.75, dtype=torch.float32)
    energy_batch = {**batch, "edge_distances": wrong_cache}
    cached_energy = make_predictor(model, energy_batch, PotentialRequest(("energy",)))(
        energy_batch
    )["energy"]

    valid_vectors = batch["edge_vectors"].detach().clone().requires_grad_(True)
    connected_cache = torch.linalg.vector_norm(valid_vectors, dim=-1)
    derivative_batch = {**batch, "edge_vectors": valid_vectors, "edge_distances": connected_cache}
    values = make_predictor(
        model,
        derivative_batch,
        PotentialRequest(("energy", "forces")),
    )(derivative_batch)
    expected = reference(PERIODIC_THREE_SYSTEMS, "edge_vectors")
    assert not torch.allclose(cached_energy.reshape(-1), expected.energy)
    torch.testing.assert_close(values["energy"].reshape(-1), expected.energy, rtol=2e-5, atol=2e-5)
    torch.testing.assert_close(
        values["forces"], expected.forces.to(torch.float32), rtol=2e-5, atol=2e-5
    )

    diagnostic_model = AnalyticalPotential(validate_inputs=True)
    with pytest.raises(ValueError, match="finite norms"):
        make_predictor(
            diagnostic_model,
            energy_batch,
            PotentialRequest(("energy", "forces")),
        )(energy_batch)


def test_analytical_runtime_reads_live_parameters_without_mutating_callers() -> None:
    model = AnalyticalPotential()
    batch = _batch(PERIODIC_THREE_SYSTEMS, "lattice_shifts", torch.device("cpu"))
    positions_before = batch["positions"].clone()
    runner = make_training_runner(model, batch, PotentialRequest(("energy", "forces", "stress")))
    first = runner(batch)["energy"]
    with torch.no_grad():
        model.a.add_(0.4)
    second = runner(batch)["energy"]
    assert not torch.allclose(first, second)
    torch.testing.assert_close(batch["positions"], positions_before)


@pytest.mark.parametrize("mode", ("positions", "independent_edges"))
def test_public_empty_geometry_preserves_constant_energy_parameter_loss_graph(mode: str) -> None:
    parameter = torch.nn.Parameter(torch.tensor(0.8))
    data = {
        "atomic_numbers": torch.tensor([1], dtype=torch.int32),
        "batch_idx": torch.tensor([0], dtype=torch.int32),
        "batch_ptr": torch.tensor([0, 1, 1], dtype=torch.int32),
        "edge_index": torch.empty((2, 0), dtype=torch.int32),
        "cell": torch.eye(3).repeat(2, 1, 1),
    }
    data["positions" if mode == "positions" else "edge_vectors"] = torch.zeros(
        (1 if mode == "positions" else 0, 3)
    )
    _, geometry = coo_geometry(data, mode=mode, forces=True, stress=True)
    result = derive(parameter.expand(2, 1), geometry, forces=True, stress=True, create_graph=True)
    assert result["forces"].shape == (1, 3)
    assert result["stress"].shape == (2, 3, 3)
    loss = result["forces"].square().sum() + result["stress"].square().sum()
    loss.backward()
    assert parameter.grad is not None
    assert parameter.grad.item() == 0
