# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Prepared execution value and input-adjoint checks on canonical MACE."""

from __future__ import annotations

import pytest
import torch

from nvalchemi_models.execution import prepare_execution
from nvalchemi_models.geometry import coo_geometry
from nvalchemi_models.models.mace import MACEConfig, MACEModel
from tests._support.families import MACE
from tests._support.family_test_data import family_batch


@pytest.mark.cuda
@pytest.mark.compile
def test_mace_prepared_execution_matches_full_model_and_input_adjoints() -> None:
    """Compare live and specialized callable outputs and coordinate gradients.

    Notes
    -----
    This deliberately uses the existing full MACE/cuEquivariance model and
    its canonical interaction/product kernels. Preparation must not replace
    fused operations, layouts, or checkpoint state.
    """
    device = torch.device("cuda")
    config = MACEConfig(
        atomic_numbers=(1, 8),
        hidden_irreps="4x0e + 4x1o",
        num_interactions=1,
        correlation=2,
        radial_mlp_hidden_channels=(8,),
    )
    model = MACEModel(config, device=device).eval()
    batch = family_batch(MACE, device)
    before = _registered_model_state(model)
    canonical_inputs, canonical_geometry = coo_geometry(batch, forces=True)
    canonical_outputs = model(canonical_inputs)
    canonical_gradient = torch.autograd.grad(
        canonical_outputs["energy"].sum(), canonical_geometry.positions
    )[0]

    for state in ("live", "specialized"):
        execution = prepare_execution(model, state=state)
        assert _registered_model_state(model) == before
        assert execution.report.state == state
        assert execution._report.mode == "canonical"
        assert execution._report.operations
        assert all(
            selection.selected == selection.alternatives[0].name
            for selection in execution._report.operations
        )

        inputs, geometry = coo_geometry(batch, forces=True)
        outputs = execution(inputs)
        torch.testing.assert_close(outputs["energy"], canonical_outputs["energy"])
        torch.testing.assert_close(outputs["atomic_energies"], canonical_outputs["atomic_energies"])
        gradient = torch.autograd.grad(outputs["energy"].sum(), geometry.positions)[0]
        torch.testing.assert_close(gradient, canonical_gradient)
        if state == "specialized":
            assert execution.report.derivatives.parameter_gradients is False
            assert all(parameter.grad is None for parameter in model.parameters())

    live = prepare_execution(model, state="live")
    inputs, _geometry = coo_geometry(batch)
    baseline = live(inputs)["energy"].detach()
    parameter = next(model.parameters())
    with torch.no_grad():
        parameter.add_(0.01)
    updated = live(inputs)["energy"].detach()
    assert not torch.allclose(updated, baseline)

    specialized = prepare_execution(model, state="specialized")
    specialized_before = specialized(inputs)["energy"].detach()
    with torch.no_grad():
        parameter.add_(0.01)
    torch.testing.assert_close(specialized(inputs)["energy"].detach(), specialized_before)


def _registered_model_state(model: torch.nn.Module) -> tuple[object, ...]:
    """Describe registered identities, modes, and trainability without values."""
    parameters = tuple(
        (name, id(parameter), parameter.requires_grad, parameter.device, parameter.dtype)
        for name, parameter in model.named_parameters(remove_duplicate=False)
    )
    buffers = tuple(
        (name, id(buffer), buffer.device, buffer.dtype, tuple(buffer.shape))
        for name, buffer in model.named_buffers(remove_duplicate=False)
    )
    modules = tuple((name, type(module), module.training) for name, module in model.named_modules())
    return parameters, buffers, modules
