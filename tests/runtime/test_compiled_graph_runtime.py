# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Small real-compiler graph runtime sentinels for CUDA and CPU Inductor."""

from __future__ import annotations

import pytest
import torch

from nvalchemi_models.potentials import PotentialRequest
from nvalchemi_models.runners import make_predictor, make_training_runner
from tests._support.analytical import AnalyticalPotential
from tests._support.analytical_reference import reference, squared_loss_parameter_gradient
from tests._support.family import coo_edge_index
from tests._support.scenarios import PERIODIC_THREE_SYSTEMS


def _batch(geometry_input_mode: str, device: torch.device) -> dict[str, torch.Tensor]:
    scenario = PERIODIC_THREE_SYSTEMS
    positions = torch.tensor(scenario.positions, dtype=torch.float32, device=device)
    edge_index = coo_edge_index(scenario, device)
    batch = {
        "atomic_numbers": torch.tensor(scenario.atomic_numbers, dtype=torch.int32, device=device),
        "batch_idx": torch.tensor(scenario.batch_idx, dtype=torch.int32, device=device),
        "batch_ptr": torch.tensor(scenario.batch_ptr, dtype=torch.int32, device=device),
        "edge_index": edge_index,
        "edge_weights": torch.tensor(scenario.edge_weights, dtype=torch.float32, device=device),
    }
    if geometry_input_mode == "lattice_shifts":
        batch["positions"] = positions
        batch["cell"] = torch.tensor(scenario.cells, dtype=torch.float32, device=device)
        batch["edge_shifts"] = torch.tensor(
            scenario.lattice_shifts, dtype=torch.int32, device=device
        )
    elif geometry_input_mode == "cartesian_shifts":
        batch["positions"] = positions
        batch["edge_shifts"] = torch.tensor(
            scenario.cartesian_shifts, dtype=torch.float32, device=device
        )
    elif geometry_input_mode == "edge_vectors":
        cell = torch.tensor(scenario.cells, dtype=torch.float32, device=device)
        source, receiver = edge_index[0].long(), edge_index[1].long()
        edge_system = batch["batch_idx"].index_select(0, source).long()
        lattice = torch.tensor(scenario.lattice_shifts, dtype=torch.float32, device=device)
        cartesian = torch.einsum("ei,eij->ej", lattice, cell.index_select(0, edge_system))
        batch["cell"] = cell
        batch["edge_vectors"] = (
            positions.index_select(0, receiver) - positions.index_select(0, source) + cartesian
        )
    else:
        raise ValueError(geometry_input_mode)
    return batch


def _reference(model: AnalyticalPotential):
    return reference(
        PERIODIC_THREE_SYSTEMS,
        "lattice_shifts",
        a=float(model.a.detach()),
        b=float(model.b.detach()),
        c=float(model.c.detach()),
    )


@pytest.mark.cuda
@pytest.mark.compile
@pytest.mark.parametrize(
    "compile_derivatives",
    (False, True),
    ids=(
        f"{PERIODIC_THREE_SYSTEMS.name}-lattice-shifts-derivatives-outside",
        f"{PERIODIC_THREE_SYSTEMS.name}-lattice-shifts-derivatives-compiled",
    ),
)
def test_compiled_periodic_analytical_predictor_matches_independent_efs(
    compile_derivatives: bool,
) -> None:
    model = AnalyticalPotential().cuda()
    batch = _batch("lattice_shifts", torch.device("cuda"))
    runner = make_predictor(
        model,
        batch,
        PotentialRequest(("energy", "forces", "stress")),
        compile_derivatives=compile_derivatives,
    )
    outputs = runner(batch)
    expected = _reference(model)
    torch.testing.assert_close(
        outputs["energy"].reshape(-1), expected.energy.cuda(), rtol=3e-5, atol=3e-5
    )
    torch.testing.assert_close(
        outputs["forces"],
        expected.forces.to(dtype=outputs["forces"].dtype, device=outputs["forces"].device),
        rtol=3e-5,
        atol=3e-5,
    )
    torch.testing.assert_close(
        outputs["stress"],
        expected.stress.to(dtype=outputs["stress"].dtype, device=outputs["stress"].device),
        rtol=3e-5,
        atol=3e-5,
    )


@pytest.mark.cuda
@pytest.mark.compile
def test_compiled_periodic_three_systems_analytical_training_keeps_parameter_gradients() -> None:
    model = AnalyticalPotential().cuda()
    batch = _batch("lattice_shifts", torch.device("cuda"))
    expected = _reference(model)
    runner = make_training_runner(model, batch, PotentialRequest(("energy", "forces", "stress")))
    for name, output_name, target in (
        ("energy", "energy", expected.energy.reshape(-1, 1).cuda()),
        ("forces", "forces", expected.forces.to(device="cuda", dtype=torch.float32)),
        ("stress", "stress", expected.stress.to(device="cuda", dtype=torch.float32)),
    ):
        # Each call builds a fresh autograd graph. AOTAutograd may donate saved
        # buffers, so independent losses must not retain or reuse that graph.
        outputs = runner(batch)
        energy, forces, stress = outputs["energy"], outputs["forces"], outputs["stress"]
        torch.testing.assert_close(energy.reshape(-1), expected.energy.cuda(), rtol=3e-5, atol=3e-5)
        torch.testing.assert_close(
            forces,
            expected.forces.to(dtype=forces.dtype, device=forces.device),
            rtol=3e-5,
            atol=3e-5,
        )
        torch.testing.assert_close(
            stress,
            expected.stress.to(dtype=stress.dtype, device=stress.device),
            rtol=3e-5,
            atol=3e-5,
        )
        observed = {"energy": energy, "forces": forces, "stress": stress}[output_name]
        residual = torch.linspace(
            0.2, 0.6, observed.numel(), dtype=observed.dtype, device=observed.device
        ).reshape_as(observed)
        target = target + residual
        gradients = torch.autograd.grad(
            (observed - target).square().sum(),
            model.state_tensors(),
            retain_graph=False,
            allow_unused=True,
        )
        if name in {"forces", "stress"}:
            assert gradients[2] is None or torch.count_nonzero(gradients[2]) == 0
        actual = torch.stack(
            [
                torch.zeros((), dtype=torch.float64, device="cuda")
                if gradient is None
                else gradient.to(torch.float64)
                for gradient in gradients
            ]
        ).cpu()
        expected_gradient = squared_loss_parameter_gradient(expected, name, target.cpu())
        assert torch.linalg.vector_norm(expected_gradient[:2]) > 1e-2
        torch.testing.assert_close(
            actual,
            expected_gradient,
            rtol=5e-4,
            atol=1e-4,
            msg=(
                f"{name} loss; observed={observed.detach().cpu().tolist()}, "
                f"target={target.detach().cpu().tolist()}, "
                f"actual_grad={actual.tolist()}, oracle_grad={expected_gradient.tolist()}"
            ),
        )


def _radial_batch(geometry_mode: str) -> dict[str, torch.Tensor]:
    positions = torch.tensor([[0.1, 0.2, -0.3], [1.3, 0.5, 0.4]], dtype=torch.float64)
    edge_index = torch.tensor([[0, 1], [1, 0]], dtype=torch.int32)
    cell = torch.diag(torch.tensor([3.0, 4.0, 5.0], dtype=positions.dtype))[None]
    lattice_shifts = torch.tensor([[1, 0, 0], [-1, 0, 0]], dtype=torch.int32)
    shifts = torch.tensor([[0.2, 0.1, 0.0], [-0.2, -0.1, 0.0]], dtype=positions.dtype)
    if geometry_mode == "lattice_shifts":
        shifts = lattice_shifts.to(positions.dtype) @ cell[0]
    vectors = positions[edge_index[1]] - positions[edge_index[0]] + shifts
    batch = {
        "atomic_numbers": torch.ones(2, dtype=torch.int32),
        "batch_idx": torch.zeros(2, dtype=torch.int32),
        "batch_ptr": torch.tensor([0, 2], dtype=torch.int32),
        "edge_index": edge_index,
        "edge_weights": torch.ones(2, dtype=torch.float32),
    }
    if geometry_mode == "lattice_shifts":
        batch.update(
            positions=positions,
            cell=cell,
            edge_shifts=lattice_shifts,
        )
    elif geometry_mode == "cartesian_shifts":
        batch.update(positions=positions, edge_shifts=shifts)
    elif geometry_mode == "precomputed":
        batch.update(cell=cell, edge_vectors=vectors.to(torch.float32))
    else:
        raise ValueError(geometry_mode)
    return batch


class _RadialPotential(AnalyticalPotential):
    def forward(
        self, inputs: dict[str, torch.Tensor], *, halo: object | None = None
    ) -> dict[str, torch.Tensor]:
        if halo is not None:
            raise ValueError("radial test potential does not support halo execution")
        vectors = inputs["edge_vectors"]
        distances = inputs.get("edge_distances")
        if distances is None:
            distances = torch.linalg.vector_norm(vectors, dim=-1)
        energy = distances.pow(3).sum() + 0.125 * vectors.square().sum()
        return {"energy": energy.to(torch.float64).reshape(1, 1)}


@pytest.mark.compile
@pytest.mark.parametrize(
    ("geometry_mode", "compute_stress"),
    (
        pytest.param("lattice_shifts", False, id="periodic-no-stress"),
        pytest.param("lattice_shifts", True, id="periodic-stress"),
        pytest.param("cartesian_shifts", False, marks=pytest.mark.slow, id="cartesian"),
        pytest.param("precomputed", False, marks=pytest.mark.slow, id="precomputed-no-stress"),
        pytest.param("precomputed", True, marks=pytest.mark.slow, id="precomputed-stress"),
    ),
)
def test_radial_energy_geometry_produces_conservative_derivatives(
    geometry_mode: str, compute_stress: bool
) -> None:
    batch = _radial_batch(geometry_mode)
    vectors = (
        batch["edge_vectors"]
        if "edge_vectors" in batch
        else batch["positions"][batch["edge_index"][1].long()]
        - batch["positions"][batch["edge_index"][0].long()]
        + (
            batch["edge_shifts"].to(batch["positions"].dtype) @ batch["cell"][0]
            if geometry_mode == "lattice_shifts"
            else batch["edge_shifts"]
        )
    )
    vectors = vectors.to(torch.float32)
    radii = torch.linalg.vector_norm(vectors, dim=1)
    edge_gradient = (3 * radii[:, None] + 0.25) * vectors
    expected_forces = vectors.new_zeros((2, 3))
    expected_forces.index_add_(0, batch["edge_index"][0].long(), edge_gradient)
    expected_forces.index_add_(0, batch["edge_index"][1].long(), -edge_gradient)
    expected_energy = (radii.pow(3).sum() + 0.125 * vectors.square().sum()).reshape(1, 1)
    runner = make_predictor(
        _RadialPotential(),
        batch,
        PotentialRequest(
            ("energy", "forces", "stress") if compute_stress else ("energy", "forces")
        ),
    )
    outputs = runner(batch)
    torch.testing.assert_close(outputs["energy"], expected_energy.to(outputs["energy"]))
    torch.testing.assert_close(outputs["forces"], expected_forces.to(outputs["forces"]))
    if compute_stress:
        virial = (vectors[:, :, None] * edge_gradient[:, None, :]).sum(dim=0)
        expected_stress = (0.5 * (virial + virial.mT))[None] / torch.det(
            batch["cell"]
        ).abs().reshape(1, 1, 1)
        torch.testing.assert_close(outputs["stress"], expected_stress.to(outputs["stress"]))
