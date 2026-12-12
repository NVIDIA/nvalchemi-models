# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Extra family state complements, never bypasses, generic specialized guards."""

from __future__ import annotations

import pytest
import torch
from torch import nn

import nvalchemi_models.compilation as compilation
from nvalchemi_models.execution import _specialized_execution_for_compilation
from nvalchemi_models.geometry import coo_geometry
from nvalchemi_models.potentials import PotentialRequest
from nvalchemi_models.runners import make_predictor
from tests.contracts.test_optimized_execution import _batch, _BoundOwner, _execution, _StaticOwner
from tests.contracts.test_optimized_rebinding import _Bound, _predictor


@pytest.fixture(autouse=True)
def _isolate_dynamo_cache():
    torch._dynamo.reset()
    yield
    torch._dynamo.reset()


def _ready():
    return make_predictor(
        _execution(), _batch(), PotentialRequest(("energy",)), auto_convert_inputs=True
    )


def test_extra_hook_selected_and_full_hook_remains_standalone(monkeypatch):
    predictor = _ready()
    calls = []
    original = _BoundOwner._validate_optimized_state

    def full(self):
        calls.append("full")
        original(self)

    def extra(self):
        calls.append("extra")

    monkeypatch.setattr(_BoundOwner, "_validate_optimized_state", full)
    monkeypatch.setattr(_BoundOwner, "_validate_optimized_extra_state", extra, raising=False)
    predictor._prepared_execution._validate_current_state()
    assert calls == ["extra"]
    predictor._model._validate_optimized_state()
    assert calls == ["extra", "full"]


@pytest.mark.parametrize("value", (False, True, 0, {}))
def test_extra_hook_requires_none_return(monkeypatch, value):
    predictor = _ready()
    monkeypatch.setattr(
        _BoundOwner, "_validate_optimized_extra_state", lambda self: value, raising=False
    )
    with pytest.raises(TypeError, match="_validate_optimized_extra_state must return None"):
        predictor._prepared_execution._validate_current_state()


def test_extra_hook_must_be_callable_at_admission(monkeypatch):
    monkeypatch.setattr(_BoundOwner, "_validate_optimized_extra_state", 7, raising=False)
    with pytest.raises(TypeError, match="_validate_optimized_extra_state must be callable"):
        _ready()


def test_extra_hook_requires_full_standalone_guard(monkeypatch):
    monkeypatch.setattr(
        _BoundOwner, "_validate_optimized_extra_state", lambda self: None, raising=False
    )
    monkeypatch.setattr(_BoundOwner, "_validate_optimized_state", None)
    with pytest.raises(TypeError, match="requires.*_validate_optimized_state"):
        _ready()


@pytest.mark.parametrize("mutation", ("metadata", "version"))
def test_extra_hook_error_order_and_post_hook_versions(monkeypatch, mutation):
    predictor = _ready()
    calls = []

    def extra(self):
        calls.append("extra")
        self.packs.model.offset.add_(1)

    monkeypatch.setattr(_BoundOwner, "_validate_optimized_extra_state", extra, raising=False)
    if mutation == "metadata":
        predictor._model.train()
        message = "specialized execution state"
    else:
        message = "specialized execution values"
    with pytest.raises(RuntimeError, match=message):
        predictor._prepared_execution._validate_current_state()
    assert calls == ([] if mutation == "metadata" else ["extra"])


def test_extra_hook_exception_precedes_generic_version_error(monkeypatch):
    predictor = _ready()

    def extra(self):
        raise RuntimeError("family plan changed")

    monkeypatch.setattr(_BoundOwner, "_validate_optimized_extra_state", extra, raising=False)
    predictor._model.packs.model.offset.add_(1)
    with pytest.raises(RuntimeError, match="family plan changed"):
        predictor._prepared_execution._validate_current_state()


@pytest.mark.parametrize("real_compiler", (False, True))
def test_complete_predictor_runs_full_checks_only_on_explicit_audit(monkeypatch, real_compiler):
    monkeypatch.setattr(_StaticOwner, "compilation", True)

    def compiler(graph, *, preserve_setup_rng=False, **kwargs):
        return (
            torch.compile(graph, backend="eager", dynamic=True, **kwargs)
            if real_compiler
            else graph
        )

    monkeypatch.setattr(compilation, "create_compiled_runner", compiler)
    predictor = make_predictor(
        _execution(),
        _batch(),
        PotentialRequest(("energy", "forces")),
        compile_derivatives=True,
        auto_convert_inputs=True,
    )
    assert predictor._complete is not None
    calls = []
    monkeypatch.setattr(
        _BoundOwner,
        "_validate_optimized_state",
        lambda self: calls.append(self),
        raising=False,
    )
    predictor(_batch())
    assert calls == []
    predictor.validate_state()
    assert calls and all(owner is predictor._model for owner in calls)


def test_standalone_compiled_calculation_explicit_generic_and_full_checks(monkeypatch):
    monkeypatch.setattr(_StaticOwner, "compilation", True)
    monkeypatch.setattr(compilation, "create_compiled_runner", lambda graph, **kw: graph)
    predictor = _ready()

    class Calculation(nn.Module):
        def __init__(self):
            super().__init__()
            self.model = predictor._model
            self.execution = _specialized_execution_for_compilation(predictor._prepared_execution)

        def forward(self, inputs):
            return self.execution(inputs)

    inputs, _ = coo_geometry(_batch())
    compiled = compilation.compile_calculation(Calculation(), inputs, fullgraph=True)
    calls = []
    monkeypatch.setattr(
        _BoundOwner,
        "_validate_optimized_state",
        lambda self: calls.append(self),
        raising=False,
    )
    compiled(inputs)
    assert calls == []
    compiled.validate_state()
    assert calls == [predictor._model]
    predictor._model.packs.model.offset.add_(1)
    with pytest.raises(RuntimeError, match="specialized execution values"):
        compiled.validate_state()


def test_rebinding_predictor_explicit_audit_checks_current_owner_before_query(monkeypatch):
    predictor = _predictor()
    calls = []

    def full(self):
        calls.append(self)
        raise RuntimeError("full plan changed")

    monkeypatch.setattr(_Bound, "_validate_optimized_state", full)

    def query(self, batch):
        raise AssertionError("query must not observe stale owner")

    monkeypatch.setattr(_Bound, "_requires_optimized_rebind", query)
    for _ in range(2):
        with pytest.raises(RuntimeError, match="full plan changed"):
            predictor.validate_state()
    assert calls == [predictor._active._model] * 2


def test_generic_versions_reject_on_explicit_rebinding_predictor_audit(monkeypatch):
    predictor = _predictor()
    monkeypatch.setattr(_Bound, "_validate_optimized_extra_state", lambda self: None, raising=False)

    def query(self, batch):
        raise AssertionError("query must not observe mutated specialized tensors")

    monkeypatch.setattr(_Bound, "_requires_optimized_rebind", query)
    predictor._active._model.packs.model.offset.add_(1)
    with pytest.raises(RuntimeError, match="specialized execution values"):
        predictor.validate_state()
