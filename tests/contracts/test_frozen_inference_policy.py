# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Frozen optimized replay audits private state only at explicit boundaries."""

from __future__ import annotations

import pytest
import torch
from torch import nn

import nvalchemi_models.compilation as compilation
import nvalchemi_models.execution as execution_module
from nvalchemi_models.execution import _specialized_execution_for_compilation, prepare_execution
from nvalchemi_models.geometry import coo_geometry
from nvalchemi_models.inputs import prepare_inputs
from nvalchemi_models.potentials import PotentialRequest
from nvalchemi_models.runners import make_predictor
from tests.contracts.test_optimized_execution import _batch, _BoundOwner, _execution, _StaticOwner
from tests.contracts.test_prepared_execution import _GeometryToyModel


@pytest.fixture(autouse=True)
def _setup(monkeypatch):
    torch._dynamo.reset()
    monkeypatch.setattr(compilation, "create_compiled_runner", lambda graph, **kw: graph)
    yield
    torch._dynamo.reset()


@pytest.mark.parametrize("compiled", (False, True))
def test_normal_prediction_and_prepared_call_skip_full_owner_audits(monkeypatch, compiled):
    monkeypatch.setattr(_StaticOwner, "compilation", compiled)

    def unexpected(*args, **kwargs):
        raise AssertionError("full owner state audit on frozen replay")

    monkeypatch.setattr(_StaticOwner, "_prepared_parameter_sources", unexpected, raising=False)
    predictor = make_predictor(
        _execution(),
        _batch(),
        PotentialRequest(("energy", "forces")),
        compile_derivatives=compiled,
        auto_convert_inputs=True,
    )
    predictor(_batch())

    monkeypatch.setattr(execution_module._PreparedExecution, "_validate_current_state", unexpected)
    monkeypatch.setattr(execution_module, "_state_signature", unexpected)
    monkeypatch.setattr(execution_module, "_state_versions", unexpected)
    monkeypatch.setattr(compilation, "_state_signature", unexpected)
    monkeypatch.setattr(execution_module._PreparedStateGuard, "metadata_matches", unexpected)
    monkeypatch.setattr(execution_module._PreparedStateGuard, "versions_match", unexpected)
    assert set(predictor(_batch())) == {"energy", "forces"}
    inputs, _ = coo_geometry(_batch())
    assert "energy" in predictor._prepared_execution(inputs)
    if compiled:
        # The private compiler consumes native inputs after the public
        # predictor's declared conversion, not a new raw-dtype variant.
        native_batch = prepare_inputs(predictor._model, _batch(), auto_convert_inputs=True)
        assert set(predictor._complete(native_batch)) == {"energy", "forces"}
    with pytest.raises(ValueError, match="species"):
        predictor(_batch(8))


@pytest.mark.parametrize("target", ("execution", "predictor", "compiled"))
def test_explicit_audit_returns_none_then_rejects_changed_owned_values(monkeypatch, target):
    monkeypatch.setattr(_StaticOwner, "compilation", target == "compiled")
    predictor = make_predictor(
        _execution(),
        _batch(),
        PotentialRequest(("energy", "forces")),
        compile_derivatives=target == "compiled",
        auto_convert_inputs=True,
    )
    owner = predictor._prepared_execution
    subject = {"execution": owner, "predictor": predictor, "compiled": predictor._complete}[target]
    assert subject.validate_state() is None
    owner._call_model.packs.model.offset.add_(1)
    with pytest.raises(RuntimeError, match="changed"):
        subject.validate_state()


def test_predictor_explicit_audit_ignores_original_source_changes():
    source = _GeometryToyModel().eval()
    execution = prepare_execution(source, state="specialized")
    batch = {
        name: value.to(torch.int32) if name in {"batch_idx", "batch_ptr", "edge_index"} else value
        for name, value in _batch().items()
    }
    predictor = make_predictor(execution, batch, PotentialRequest(("energy",)))
    source.train()
    assert predictor.validate_state() is None


def test_explicit_audit_runs_full_family_validator_even_when_extra_hook_exists(monkeypatch):
    predictor = make_predictor(
        _execution(), _batch(), PotentialRequest(("energy",)), auto_convert_inputs=True
    )
    calls = []

    def extra(self):
        calls.append("extra")

    def full(self):
        calls.append("full")
        raise RuntimeError("full family reconstruction state changed")

    monkeypatch.setattr(_BoundOwner, "_validate_optimized_extra_state", extra, raising=False)
    monkeypatch.setattr(_BoundOwner, "_validate_optimized_state", full)
    with pytest.raises(RuntimeError, match="reconstruction state changed"):
        predictor.validate_state()
    assert calls == ["full"]


@pytest.mark.parametrize("mutation", ("values", "metadata"))
def test_explicit_full_family_audit_rejects_its_own_registered_state_mutation(
    monkeypatch, mutation
):
    predictor = make_predictor(
        _execution(), _batch(), PotentialRequest(("energy",)), auto_convert_inputs=True
    )

    def full(self):
        if mutation == "values":
            self.packs.model.offset.add_(1)
        else:
            self.packs.model.offset.data = torch.ones(2)

    monkeypatch.setattr(
        _BoundOwner, "_validate_optimized_extra_state", lambda self: None, raising=False
    )
    monkeypatch.setattr(_BoundOwner, "_validate_optimized_state", full)
    with pytest.raises(RuntimeError, match="specialized execution (values|state) changed"):
        predictor.validate_state()


@pytest.mark.parametrize("compiled", (False, True))
def test_cheap_context_check_is_live_before_prediction(monkeypatch, compiled):
    monkeypatch.setattr(_StaticOwner, "compilation", compiled)
    predictor = make_predictor(
        _execution(),
        _batch(),
        PotentialRequest(("energy", "forces")),
        compile_derivatives=compiled,
        auto_convert_inputs=True,
    )

    def unsupported(self):
        raise ValueError("synthetic unsupported execution context")

    monkeypatch.setattr(_BoundOwner, "_validate_optimized_context", unsupported, raising=False)
    with pytest.raises(ValueError, match="execution context"):
        predictor(_batch())
    inputs, _ = coo_geometry(_batch())
    with pytest.raises(ValueError, match="execution context"):
        predictor._prepared_execution(inputs)
    if compiled:
        with pytest.raises(ValueError, match="execution context"):
            predictor._complete(_batch())


def test_context_hook_requires_none_result(monkeypatch):
    predictor = make_predictor(
        _execution(), _batch(), PotentialRequest(("energy",)), auto_convert_inputs=True
    )
    monkeypatch.setattr(
        _BoundOwner, "_validate_optimized_context", lambda self: True, raising=False
    )
    with pytest.raises(TypeError, match="_validate_optimized_context must return None"):
        predictor(_batch())


class _Mixed(nn.Module):
    def __init__(self, execution):
        super().__init__()
        self.owner = execution._call_model
        self.execution = _specialized_execution_for_compilation(execution)
        self.live = _GeometryToyModel().eval()
        self.register_buffer("shift", torch.tensor(2.0))

    def forward(self, inputs):
        return self.execution(inputs)["energy"] + self.live(inputs)["energy"] + self.shift


def test_mixed_replay_prunes_frozen_owner_but_preserves_all_live_state(monkeypatch):
    monkeypatch.setattr(_StaticOwner, "compilation", True)
    predictor = make_predictor(
        _execution(), _batch(), PotentialRequest(("energy",)), auto_convert_inputs=True
    )
    calculation = _Mixed(predictor._prepared_execution)
    inputs, _ = coo_geometry(_batch())
    compiled = compilation.compile_calculation(calculation, inputs)
    expected = compiled(inputs)

    def unexpected(*args, **kwargs):
        raise AssertionError("enumerated frozen owner during mixed replay")

    for name in ("named_modules", "named_parameters", "named_buffers"):
        monkeypatch.setattr(calculation.owner, name, unexpected)
    monkeypatch.setattr(compilation, "_state_names_and_values", unexpected)
    calculation.shift.add_(3)
    calculation.live.offset.add_(5)
    torch.testing.assert_close(compiled(inputs), expected + 8)
    calculation.live.train()
    with pytest.raises(RuntimeError, match="calculation state"):
        compiled(inputs)


@pytest.mark.parametrize(
    "change", ("parent_buffer", "parent_mode", "child_registration", "live_shape")
)
def test_mixed_replay_rejects_nonoptimized_structure_changes(monkeypatch, change):
    monkeypatch.setattr(_StaticOwner, "compilation", True)
    predictor = make_predictor(
        _execution(), _batch(), PotentialRequest(("energy",)), auto_convert_inputs=True
    )
    calculation = _Mixed(predictor._prepared_execution)
    inputs, _ = coo_geometry(_batch())
    compiled = compilation.compile_calculation(calculation, inputs)
    if change == "parent_buffer":
        calculation.shift = calculation.shift.clone()
    elif change == "parent_mode":
        calculation.training = not calculation.training
    elif change == "child_registration":
        calculation.extra = nn.Identity()
    else:
        calculation.live.offset.data = torch.ones(2)
    with pytest.raises(RuntimeError, match="calculation state"):
        compiled(inputs)
