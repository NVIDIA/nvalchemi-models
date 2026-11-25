# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Scheduled real-compiler geometry variants for the analytical graph model."""

from __future__ import annotations

import pytest
import torch

from nvalchemi_models.potentials import PotentialRequest
from nvalchemi_models.runners import make_predictor, make_training_runner
from tests._support.analytical import AnalyticalPotential
from tests._support.analytical_reference import reference, squared_loss_parameter_gradient
from tests._support.family import GeometryInputMode, encode_coo_batch
from tests._support.scenarios import PERIODIC_THREE_SYSTEMS


def _batch(geometry_input_mode: GeometryInputMode) -> dict[str, torch.Tensor]:
    batch = encode_coo_batch(PERIODIC_THREE_SYSTEMS, torch.device("cuda"), geometry_input_mode)
    batch["edge_weights"] = torch.tensor(
        PERIODIC_THREE_SYSTEMS.edge_weights, dtype=torch.float32, device="cuda"
    )
    if geometry_input_mode == "edge_vectors":
        # Exercise independent-edge geometry; the model computes norms inside
        # its call so training and complete derivative compilation own that graph.
        batch.pop("positions")
        batch.pop("edge_distances")
    return batch


def _assert_values(outputs, expected, *, compute_stress: bool) -> None:
    torch.testing.assert_close(
        outputs["energy"].reshape(-1), expected.energy.to(outputs["energy"]), rtol=3e-5, atol=3e-5
    )
    torch.testing.assert_close(
        outputs["forces"], expected.forces.to(outputs["forces"]), rtol=3e-5, atol=3e-5
    )
    if compute_stress:
        torch.testing.assert_close(
            outputs["stress"], expected.stress.to(outputs["stress"]), rtol=3e-5, atol=3e-5
        )
    else:
        assert "stress" not in outputs


def _offset_target(reference_value: torch.Tensor) -> torch.Tensor:
    residual = torch.linspace(
        0.2,
        0.6,
        reference_value.numel(),
        dtype=reference_value.dtype,
        device=reference_value.device,
    ).reshape_as(reference_value)
    return reference_value + residual


@pytest.mark.cuda
@pytest.mark.compile
@pytest.mark.slow
@pytest.mark.parametrize(
    "compile_derivatives",
    (False, True),
    ids=(
        f"{PERIODIC_THREE_SYSTEMS.name}-derivatives-outside",
        f"{PERIODIC_THREE_SYSTEMS.name}-derivatives-compiled",
    ),
)
def test_compiled_cartesian_analytical_ef_predictor(compile_derivatives: bool) -> None:
    model = AnalyticalPotential().cuda()
    batch = _batch("cartesian_shifts")
    request = PotentialRequest(("energy", "forces"))
    runner = make_predictor(model, batch, request, compile_derivatives=compile_derivatives)
    outputs = runner(batch)
    expected = reference(
        PERIODIC_THREE_SYSTEMS,
        "cartesian_shifts",
        a=float(model.a.detach()),
        b=float(model.b.detach()),
        c=float(model.c.detach()),
    )
    _assert_values(outputs, expected, compute_stress=False)


@pytest.mark.cuda
@pytest.mark.compile
@pytest.mark.slow
def test_compiled_cartesian_analytical_ef_training_three_systems_off_axis() -> None:
    model = AnalyticalPotential().cuda()
    batch = _batch("cartesian_shifts")
    expected = reference(
        PERIODIC_THREE_SYSTEMS,
        "cartesian_shifts",
        a=float(model.a.detach()),
        b=float(model.b.detach()),
        c=float(model.c.detach()),
    )
    runner = make_training_runner(model, batch, PotentialRequest(("energy", "forces")))
    for name in ("energy", "forces"):
        outputs = runner(batch)
        _assert_values(outputs, expected, compute_stress=False)
        value = outputs[name]
        reference_value = {
            "energy": expected.energy.to(value).reshape(-1, 1),
            "forces": expected.forces.to(value),
        }[name]
        target = _offset_target(reference_value)
        gradients = torch.autograd.grad(
            (value - target).square().sum(),
            model.state_tensors(),
            retain_graph=False,
            allow_unused=True,
        )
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
                f"{name} loss; observed={value.detach().cpu().tolist()}, "
                f"target={target.detach().cpu().tolist()}, "
                f"actual_grad={actual.tolist()}, oracle_grad={expected_gradient.tolist()}"
            ),
        )


@pytest.mark.cuda
@pytest.mark.compile
@pytest.mark.slow
@pytest.mark.parametrize(
    "compile_derivatives",
    (False, True),
    ids=(
        f"{PERIODIC_THREE_SYSTEMS.name}-derivatives-outside",
        f"{PERIODIC_THREE_SYSTEMS.name}-derivatives-compiled",
    ),
)
def test_compiled_edge_vectors_analytical_efs_predictor(
    compile_derivatives: bool,
) -> None:
    model = AnalyticalPotential().cuda()
    batch = _batch("edge_vectors")
    request = PotentialRequest(("energy", "forces", "stress"))
    runner = make_predictor(model, batch, request, compile_derivatives=compile_derivatives)
    outputs = runner(batch)
    expected = reference(
        PERIODIC_THREE_SYSTEMS,
        "edge_vectors",
        a=float(model.a.detach()),
        b=float(model.b.detach()),
        c=float(model.c.detach()),
    )
    _assert_values(outputs, expected, compute_stress=True)


@pytest.mark.cuda
@pytest.mark.compile
@pytest.mark.slow
def test_compiled_edge_vectors_analytical_efs_training_three_systems_off_axis() -> None:
    model = AnalyticalPotential().cuda()
    batch = _batch("edge_vectors")
    expected = reference(
        PERIODIC_THREE_SYSTEMS,
        "edge_vectors",
        a=float(model.a.detach()),
        b=float(model.b.detach()),
        c=float(model.c.detach()),
    )
    runner = make_training_runner(
        model,
        batch,
        PotentialRequest(("energy", "forces", "stress")),
    )
    for name in ("energy", "forces", "stress"):
        outputs = runner(batch)
        _assert_values(outputs, expected, compute_stress=True)
        value = outputs[name]
        reference_value = {
            "energy": expected.energy.to(value).reshape(-1, 1),
            "forces": expected.forces.to(value),
            "stress": expected.stress.to(value),
        }[name]
        target = _offset_target(reference_value)
        gradients = torch.autograd.grad(
            (value - target).square().sum(),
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
                f"{name} loss; observed={value.detach().cpu().tolist()}, "
                f"target={target.detach().cpu().tolist()}, "
                f"actual_grad={actual.tolist()}, oracle_grad={expected_gradient.tolist()}"
            ),
        )
