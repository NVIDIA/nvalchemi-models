# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Raw-energy parity and independent force/stress finite differences for compiled families."""

from __future__ import annotations

import pytest
import torch

from nvalchemi_models.potentials import PotentialRequest
from tests._support.family import FamilyCase
from tests._support.family_test_data import family_params
from tests._support.scenarios import DERIVATIVE_VALUE_SCENARIO


def _derivative_value_batch(case: FamilyCase, device: torch.device) -> dict[str, torch.Tensor]:
    """Encode the calibrated asymmetric periodic fixture through each adapter."""
    return case.encode(DERIVATIVE_VALUE_SCENARIO, device, "lattice_shifts")


def _raw_total_energy(case: FamilyCase, model, batch: dict[str, torch.Tensor]) -> float:
    with torch.no_grad():
        return case.evaluate_energy(model, batch).sum().item()


def _energy_difference_reference(
    case: FamilyCase,
    model,
    batch: dict[str, torch.Tensor],
    *,
    position_step: float,
    strain_step: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Differentiate scalar energy calls with independently perturbed inputs."""
    positions, cell = batch["positions"], batch["cell"]
    forces = torch.empty_like(positions, dtype=torch.float64)
    stress = torch.empty_like(cell, dtype=torch.float64)
    for atom in range(positions.shape[0]):
        for axis in range(3):
            plus, minus = positions.clone(), positions.clone()
            plus[atom, axis] += position_step
            minus[atom, axis] -= position_step
            energy_plus = _raw_total_energy(case, model, {**batch, "positions": plus})
            energy_minus = _raw_total_energy(case, model, {**batch, "positions": minus})
            forces[atom, axis] = -(energy_plus - energy_minus) / (2 * position_step)

    original_volume = torch.linalg.det(cell.double()).abs().item()
    for row in range(3):
        for column in range(row, 3):
            direction = positions.new_zeros((3, 3))
            direction[row, column] += 0.5
            direction[column, row] += 0.5
            energies = []
            for sign in (1, -1):
                affine = torch.eye(3, dtype=positions.dtype, device=positions.device)
                affine += sign * strain_step * direction
                perturbed = {**batch, "positions": positions @ affine, "cell": cell @ affine}
                energies.append(_raw_total_energy(case, model, perturbed))
            component = (energies[0] - energies[1]) / (2 * strain_step * original_volume)
            stress[0, row, column] = stress[0, column, row] = component
    return forces, stress


@pytest.mark.cuda
@pytest.mark.compile
@pytest.mark.parametrize(
    "case",
    family_params("predictor", neighbor_inputs=True, mark_cuda=False),
    ids=lambda case: case.name,
)
def test_family_predictors_match_raw_energy_and_finite_difference_derivatives(
    case: FamilyCase,
) -> None:
    torch.manual_seed(0)
    device = torch.device("cuda")
    batch = _derivative_value_batch(case, device)
    model = case.make_model(device).eval()
    forces, stress = _energy_difference_reference(
        case, model, batch, position_step=0.005, strain_step=0.005
    )
    # Frozen after float32 calibration at h=0.01 and h=0.005 for positions and strain.
    force_atol, stress_atol, rtol = 2e-5, 6e-7, 0.005
    shear = stress[0][torch.triu(torch.ones((3, 3), device=device, dtype=torch.bool), diagonal=1)]
    assert forces.abs().max() > 10 * force_atol
    assert shear.abs().max() > 10 * stress_atol
    assert not torch.allclose(-forces, forces, atol=force_atol, rtol=rtol)
    assert not torch.allclose(
        stress * torch.linalg.det(batch["cell"].double()).abs(),
        stress,
        atol=stress_atol,
        rtol=rtol,
    )
    assert not torch.allclose(2 * shear, shear, atol=stress_atol, rtol=rtol)

    energy = _raw_total_energy(case, model, batch)
    request = PotentialRequest(("energy", "forces", "stress"))
    for compile_derivatives in (False, True):
        predictor = model.make_predictor(batch, request, compile_derivatives=compile_derivatives)
        outputs = predictor(batch)
        torch.testing.assert_close(
            outputs["energy"].sum(), outputs["energy"].new_tensor(energy), atol=1e-6, rtol=1e-5
        )
        torch.testing.assert_close(outputs["forces"].double(), forces, atol=force_atol, rtol=rtol)
        torch.testing.assert_close(outputs["stress"].double(), stress, atol=stress_atol, rtol=rtol)
