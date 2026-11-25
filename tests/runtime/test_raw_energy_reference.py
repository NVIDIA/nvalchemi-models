# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Focused tests for raw-energy reference graph retention."""

from __future__ import annotations

from collections.abc import Mapping

import pytest
import torch
from torch import nn

from tests._support.family import FamilyCapabilities, FamilyCase
from tests._support.family_runtime import raw_energy_efs


class _QuadraticEnergy(nn.Module):
    def __init__(self, device: torch.device) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.tensor(2.0, device=device))


def _energy(model: _QuadraticEnergy, batch: Mapping[str, torch.Tensor]) -> torch.Tensor:
    return (model.weight * batch["positions"][:, 0].square()).sum().reshape(1)


def _test_case() -> FamilyCase:
    return FamilyCase(
        name="quadratic-test",
        model_factory=lambda device, _validate_inputs: _QuadraticEnergy(device),
        encoder=lambda _scenario, _device, _representation: {},
        energy_evaluator=_energy,
        capabilities=FamilyCapabilities("coo", True, ("lattice_shifts",)),
    )


def _case_with_output_evaluator(call_count: list[int]) -> FamilyCase:
    def evaluate_outputs(
        model: _QuadraticEnergy, batch: Mapping[str, torch.Tensor]
    ) -> dict[str, torch.Tensor]:
        call_count[0] += 1
        energy = _energy(model, batch)
        charges = model.weight * batch["positions"][:, 0]
        return {"energy": energy, "charges": charges, "spin_charges": charges * 0.5}

    return FamilyCase(
        name="quadratic-with-aux-test",
        model_factory=lambda device, _validate_inputs: _QuadraticEnergy(device),
        encoder=lambda _scenario, _device, _representation: {},
        energy_evaluator=_energy,
        capabilities=FamilyCapabilities(
            "coo", True, ("lattice_shifts",), extra_outputs=("charges", "spin_charges")
        ),
        output_evaluator=evaluate_outputs,
    )


def _batch(device: torch.device, *, with_cell: bool) -> dict[str, torch.Tensor]:
    batch = {
        "positions": torch.tensor(
            [[1.0, 0.0, 0.0], [2.0, 0.0, 0.0]], device=device, dtype=torch.float32
        ),
        "neighbor_list": torch.empty((2, 0), device=device, dtype=torch.int32),
    }
    if with_cell:
        batch["batch_idx"] = torch.tensor([0, 0], device=device, dtype=torch.int32)
        batch["cell"] = torch.eye(3, device=device, dtype=torch.float32).unsqueeze(0) * 5
    return batch


def _detached(value: torch.Tensor) -> bool:
    return not value.requires_grad and value.grad_fn is None


@pytest.mark.parametrize("with_cell", (False, True))
def test_raw_energy_efs_detaches_value_only_outputs_and_keeps_requested_gradient_graphs(
    with_cell: bool,
) -> None:
    case = _test_case()
    model = case.make_model(torch.device("cpu"))
    batch = _batch(torch.device("cpu"), with_cell=with_cell)

    values = raw_energy_efs(case, model, batch, create_graph=False)
    expected_names = ("energy", "forces", "stress") if with_cell else ("energy", "forces")
    assert tuple(values) == expected_names
    assert all(_detached(value) for value in values.values())

    differentiated = raw_energy_efs(case, model, batch, create_graph=True)
    assert tuple(differentiated) == tuple(values)
    assert all(
        value.requires_grad and value.grad_fn is not None for value in differentiated.values()
    )
    for name in values:
        torch.testing.assert_close(differentiated[name], values[name])

    gradient_loss = differentiated["forces"].square().mean()
    if "stress" in differentiated:
        gradient_loss = gradient_loss + differentiated["stress"].square().mean()
    gradient = torch.autograd.grad(gradient_loss, model.weight)[0]
    assert torch.isfinite(gradient) and torch.count_nonzero(gradient)


def test_raw_energy_efs_captures_extra_outputs_from_the_initial_raw_call() -> None:
    call_count = [0]
    case = _case_with_output_evaluator(call_count)
    model = case.make_model(torch.device("cpu"))
    batch = _batch(torch.device("cpu"), with_cell=False)

    values = raw_energy_efs(case, model, batch, create_graph=False, include_extra_outputs=True)

    assert call_count == [1]
    assert tuple(values) == ("charges", "energy", "forces", "spin_charges")
    assert values["charges"].shape == values["spin_charges"].shape == (2,)
    assert all(_detached(value) for value in values.values())

    differentiated = raw_energy_efs(
        case, model, batch, create_graph=True, include_extra_outputs=True
    )
    assert call_count == [2]
    assert tuple(differentiated) == tuple(values)
    assert all(
        value.requires_grad and value.grad_fn is not None for value in differentiated.values()
    )
