# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Execution and ownership contracts for the checkout's tensor-only calculation."""

from __future__ import annotations

import pytest
import torch
from torch import nn

from examples import combined_calculation
from examples.combined_calculation import CombinedCalculation
from nvalchemi_models.compilation import compile_calculation
from nvalchemi_models.execution import prepare_execution, validate_execution
from nvalchemi_models.geometry import matrix_geometry
from nvalchemi_models.potentials import PotentialRequest
from tests._support.families import AIMNET2
from tests._support.families.aimnet2 import make_optimized_aimnet2, require_optimized_aimnet2
from tests._support.family_test_data import TWO_ATOM_PERIODIC
from tests._support.prepared_execution import (
    _batch,
    _BoundOwner,
    _ChargeEnergy,
    _OptimizedModel,
    _StaticOwner,
)

REQUEST = PotentialRequest(("energy", "forces", "stress"))


class _ComposableOwner(_BoundOwner):
    def _validate_optimized_context(self):
        if torch.is_autocast_enabled("cpu"):
            raise RuntimeError("synthetic optimized execution does not support autocast")


class _ComposableModel(_OptimizedModel):
    """Prepare an immediately callable owner through the public execution factory."""

    def _prepare_optimized_execution(self, *, example_inputs):
        return _ComposableOwner(_StaticOwner(self), _batch())


class _EnergyContribution(nn.Module):
    def forward(self, batch, geometry, outputs):
        return {"energy": 0.25 * outputs["energy"]}


def _periodic_batch():
    batch = _batch(index_dtype=torch.int32)
    batch["cell"] = (torch.eye(3) * 8)[None]
    batch["pbc"] = torch.ones((1, 3), dtype=torch.bool)
    return batch


@pytest.mark.parametrize("warmed", (False, True), ids=("fresh", "warmed"))
def test_specialized_calculation_rejects_replaced_native_before_input_adaptation(
    warmed, monkeypatch
):
    native = _ComposableModel().eval()
    execution = prepare_execution(native, mode="optimized")
    calculation = CombinedCalculation(native, REQUEST, execution=execution).eval()
    batch = _periodic_batch()
    if warmed:
        with torch.no_grad():
            calculation(batch)

    replacement = _ComposableModel().eval()
    with torch.no_grad():
        replacement.scale.mul_(3)
    calculation.native = replacement

    def reject_adaptation(*args, **kwargs):
        pytest.fail("input adaptation ran after the native module was replaced")

    monkeypatch.setattr(combined_calculation, "prepare_inputs", reject_adaptation)
    with pytest.raises(ValueError, match="associated with this exact model"):
        calculation(batch)


@pytest.mark.parametrize(
    "compiled",
    (
        pytest.param(False, id="eager"),
        pytest.param(True, id="fullgraph", marks=pytest.mark.compile),
    ),
)
def test_specialized_calculation_freezes_weights_and_checks_context(compiled, monkeypatch):
    monkeypatch.setattr(_StaticOwner, "compilation", True)
    native = _ComposableModel().eval()
    execution = prepare_execution(native, mode="optimized")
    assert execution.report.selected_implementations == ("toy.optimized",)
    batch = _periodic_batch()
    canonical = CombinedCalculation(native, REQUEST, terms=(_EnergyContribution(),)).eval()
    calculation = CombinedCalculation(
        native, REQUEST, terms=(_EnergyContribution(),), execution=execution
    ).eval()
    assert tuple(calculation.named_parameters()) == (("native.scale", native.scale),)
    assert tuple(calculation.state_dict()) == ("native.scale",)
    runner = compile_calculation(calculation, batch, fullgraph=True) if compiled else calculation

    with torch.no_grad():
        expected = canonical(batch)
        warmed = runner(batch)
        native.scale.mul_(3)
        assert not torch.equal(canonical(batch)["energy"], expected["energy"])

    def reject_audit(*args, **kwargs):
        pytest.fail("replay audited the specialized state")

    monkeypatch.setattr(_ComposableOwner, "_validate_optimized_state", reject_audit)
    with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
        with pytest.raises(RuntimeError, match="autocast"):
            runner(batch)
    with torch.no_grad():
        replayed = runner(batch)
    for name in REQUEST.outputs:
        torch.testing.assert_close(warmed[name], expected[name])
        torch.testing.assert_close(replayed[name], expected[name])
    if compiled:
        calculation.native = _ComposableModel().eval()
        with pytest.raises(RuntimeError, match="module structure or mode changed"):
            runner(batch)


def test_live_calculation_trains_registered_native_and_rejects_stale_mode():
    native = _OptimizedModel().eval()
    batch = _periodic_batch()
    specialized = prepare_execution(native, state="specialized")
    with pytest.raises(ValueError, match="Training requires live execution"):
        CombinedCalculation(native, REQUEST, execution=specialized, training=True)

    live = prepare_execution(native, state="live")
    calculation = CombinedCalculation(native, REQUEST, execution=live, training=True).eval()
    assert tuple(calculation.named_parameters()) == (("native.scale", native.scale),)
    optimizer = torch.optim.SGD(calculation.parameters(), lr=0.01)
    before = native.scale.detach().clone()
    calculation(batch)["forces"].square().sum().backward()
    optimizer.step()
    assert not torch.equal(native.scale, before)
    assert not native.training

    native.train()
    with pytest.raises(RuntimeError, match="changed"):
        calculation(batch)


def test_combined_calculation_rejects_unbound_optimized_execution():
    native = _OptimizedModel().eval()
    execution = prepare_execution(native, mode="optimized")
    request = PotentialRequest(("energy",))
    validate_execution(native, request, execution=execution)
    with pytest.raises(ValueError, match="unbound optimized execution.*use make_predictor"):
        CombinedCalculation(native, request, execution=execution)


@pytest.mark.min_capability(8, 0)
@pytest.mark.compile
def test_actual_aimnet2_nse_optimized_charge_composition():
    torch.manual_seed(83)
    device = torch.device("cuda")
    require_optimized_aimnet2(device, variant="aimnet2-nse")
    native = make_optimized_aimnet2(device, variant="aimnet2-nse")
    execution = prepare_execution(native, mode="optimized")
    assert execution.report.selected_implementations == ("cute", "cute")
    batch = AIMNET2.encode(TWO_ATOM_PERIODIC, device, "lattice_shifts")
    batch["charge"] = torch.tensor([0.2], device=device)
    batch["spin"] = torch.tensor([1.0], device=device)
    optimized = CombinedCalculation(
        native, REQUEST, terms=(_ChargeEnergy(),), execution=execution
    ).eval()
    runner = compile_calculation(optimized, batch, fullgraph=True)

    moved_positions = batch["positions"].clone()
    moved_positions[1, 0] += 0.15
    for current in (batch, {**batch, "positions": moved_positions}):
        with torch.no_grad():
            actual = runner(current)

        # Apply one system's symmetric strain explicitly and differentiate the
        # eager native energy plus the predicted-charge pair energy.
        positions = current["positions"].detach().requires_grad_()
        cell = current["cell"]
        strain = torch.zeros_like(cell[0], requires_grad=True)
        deformation = torch.eye(3, device=device) + 0.5 * (strain + strain.mT)
        deformed = positions @ deformation
        inputs, _ = matrix_geometry({**current, "positions": deformed, "cell": cell @ deformation})
        native_outputs = native(inputs)
        distance = (deformed[1] - deformed[0]).norm()
        q0, q1 = native_outputs["charges"].unbind()
        native_energy = native_outputs["energy"]
        energy = native_energy + q0 * q1 / distance
        position_grad, strain_grad = torch.autograd.grad(
            energy.sum(), (positions, strain), retain_graph=True
        )
        expected = {
            "energy": energy,
            "forces": -position_grad,
            "stress": strain_grad[None] / torch.linalg.det(cell).abs().reshape(1, 1, 1),
        }

        detached_energy = native_energy + (q0 * q1).detach() / distance
        (detached_position_grad,) = torch.autograd.grad(detached_energy.sum(), (positions,))
        assert not torch.allclose(
            -detached_position_grad, expected["forces"], rtol=5e-4, atol=5e-5
        ), "the force comparison must detect a detached charge response"
        for name in REQUEST.outputs:
            torch.testing.assert_close(actual[name], expected[name], rtol=5e-4, atol=5e-5)
