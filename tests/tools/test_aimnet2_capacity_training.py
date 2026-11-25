# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

"""CPU checks for the shared AIMNet2 capacity training result contract."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from tools.capacity import _aimnet2
from tools.capacity._common import EFSResult


class _ScalarModel(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor(0.5))


def _outputs(weight: torch.Tensor) -> dict[str, torch.Tensor]:
    return {
        "energy": (weight.square() + 1.0).reshape(1),
        "forces": weight * torch.tensor(((1.0, -2.0),)),
        "stress": weight * torch.tensor((((0.5, 0.25), (0.25, -0.5)),)),
    }


def _validate_update(runner: SimpleNamespace) -> dict[str, float | list[float]]:
    outputs = runner.run()
    assert isinstance(outputs, EFSResult)
    initial = runner.model.weight.detach().clone()
    loss = _aimnet2._training_validation_runner(runner, outputs=outputs)
    serialized = _aimnet2._training_validation_outputs(outputs, loss)

    assert torch.isfinite(loss)
    assert runner.model.weight.detach() != initial
    assert set(serialized) == {"energy", "forces", "stress", "training_loss"}
    assert all(torch.isfinite(torch.tensor(values)).all() for values in serialized.values())
    return serialized


def test_upstream_efs_tuple_boundary_runs_cpu_training_step_and_serialization(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = _ScalarModel()
    session = object.__new__(_aimnet2._AIMNet2Session)
    session.model = model
    session.calculator = SimpleNamespace(cutoff=3.0)
    session.optimizer = torch.optim.AdamW(model.parameters(), lr=1.0e-3)
    request = {
        "implementation": "upstream",
        "mode": "training",
        "device": "cpu",
        "atom_count": 2,
    }
    monkeypatch.setattr(_aimnet2, "_build_batch", lambda *args: SimpleNamespace())
    monkeypatch.setattr(_aimnet2, "_prepare_upstream_inputs", lambda calculator, batch: {})
    monkeypatch.setattr(
        _aimnet2,
        "_run_upstream_core",
        lambda calculator, inputs, **kwargs: _outputs(model.weight),
    )

    runner = session._point_runner(request)
    serialized = _validate_update(runner)

    assert serialized["training_loss"] > 0.0


def test_native_potential_mapping_normalizes_to_same_training_contract(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = _ScalarModel()
    session = object.__new__(_aimnet2._AIMNet2Session)
    session.model = model
    session.model.config = SimpleNamespace(cutoff=3.0)
    session.training_predictor = lambda batch: _outputs(model.weight)
    session.optimizer = torch.optim.AdamW(model.parameters(), lr=1.0e-3)
    request = {
        "implementation": "native",
        "mode": "training",
        "device": "cpu",
        "atom_count": 2,
    }
    monkeypatch.setattr(_aimnet2, "_build_batch", lambda *args: SimpleNamespace())

    runner = session._point_runner(request)
    serialized = _validate_update(runner)

    assert serialized["training_loss"] > 0.0
