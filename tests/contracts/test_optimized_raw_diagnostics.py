# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Owner transforms retain raw-input diagnostics without imposing raw layouts."""

from __future__ import annotations

from types import MethodType, SimpleNamespace

import pytest
import torch
from torch.fx.experimental.proxy_tensor import get_proxy_mode

from nvalchemi_models.execution import _validate_optimized_owner, _validate_prepared_operations
from nvalchemi_models.geometry import coo_geometry
from nvalchemi_models.potentials import PotentialRequest
from nvalchemi_models.runners import _core_inputs, make_predictor
from tests.contracts.test_optimized_execution import (
    _batch,
    _BoundOwner,
    _execution,
    _OptimizedModel,
    _StaticOwner,
)

_MUTABLE_DIAGNOSTIC_STATE = []


def _global_raw_validator(owner, batch):
    _MUTABLE_DIAGNOSTIC_STATE.append(batch)


class _RawDiagnosticsOwner(_BoundOwner):
    def __init__(self):
        super().__init__(_StaticOwner(_OptimizedModel().eval().requires_grad_(False)), _batch())
        self.diagnostic_calls = []

    def _validate_optimized_raw_inputs(self, batch):
        self.diagnostic_calls.append("raw")
        inputs, _ = coo_geometry(batch, validate_inputs=True)
        self.packs.validate_prepared_inputs(inputs, check_values=True)

    def validate_prepared_inputs(self, inputs, *, check_values=False):
        self.diagnostic_calls.append(("prepared", check_values))
        super().validate_prepared_inputs(inputs, check_values=check_values)


def _inputs(owner, batch, *, optimized=True, diagnostics=True):
    return _core_inputs(
        owner,
        owner.spec,
        batch,
        forces=False,
        stress=False,
        diagnostics=diagnostics,
        layout="coo",
        geometry_mode="positions",
        optimized=optimized,
    )


def test_diagnostics_validate_original_before_unsorted_internal_transform():
    owner = _RawDiagnosticsOwner()
    batch = _batch()
    inputs, _ = _inputs(owner, batch)
    assert owner.diagnostic_calls == ["raw", ("prepared", False)]
    assert inputs["edge_index"].shape[1] == 2 * batch["edge_index"].shape[1]


@pytest.mark.parametrize("optimized,diagnostics", ((False, True), (True, False)))
def test_raw_diagnostics_hook_is_opt_in_and_not_a_warm_unvalidated_call(optimized, diagnostics):
    owner = _RawDiagnosticsOwner()
    _inputs(owner, _batch(), optimized=optimized, diagnostics=diagnostics)
    assert owner.diagnostic_calls == [("prepared", diagnostics)]


def test_raw_diagnostic_failure_is_not_hidden_by_transform():
    owner = _RawDiagnosticsOwner()
    batch = _batch()
    invalid = {**batch, "edge_index": batch["edge_index"].flip(1)}
    with pytest.raises(ValueError, match="nondecreasing"):
        _inputs(owner, invalid)
    assert owner.diagnostic_calls == ["raw"]


@pytest.mark.compile
def test_complete_runner_diagnoses_each_real_raw_batch_with_family_hook(monkeypatch):
    class PendingDiagnostics(_BoundOwner):
        validate_inputs = True

        def _validate_optimized_raw_inputs(self, batch):
            if get_proxy_mode() is None and bool((batch["positions"] < 0).any()):
                raise ValueError("family raw position domain")

    def bind(self, *, example_batch, request):
        return PendingDiagnostics(self, example_batch)

    monkeypatch.setattr(_StaticOwner, "_bind_optimized_execution", bind)
    monkeypatch.setattr(_StaticOwner, "compilation", True)
    batch = _batch()
    predictor = make_predictor(
        _execution(),
        batch,
        PotentialRequest(("energy", "forces")),
        compile_derivatives=True,
        auto_convert_inputs=True,
    )
    assert torch.isfinite(predictor(batch)["energy"]).all()
    with pytest.raises(ValueError, match="family raw position domain"):
        predictor({**batch, "positions": -batch["positions"]})


def test_raw_diagnostic_hook_must_return_none():
    class InvalidResult(_RawDiagnosticsOwner):
        def _validate_optimized_raw_inputs(self, batch):
            return batch

    with pytest.raises(TypeError, match="_validate_optimized_raw_inputs must return None"):
        _inputs(InvalidResult(), _batch())


@pytest.mark.parametrize("hook", (1, lambda batch: None))
def test_raw_diagnostic_hook_is_a_registered_bound_method(hook):
    owner = _RawDiagnosticsOwner()
    owner._validate_optimized_raw_inputs = hook
    with pytest.raises(TypeError, match="_validate_optimized_raw_inputs"):
        _validate_optimized_owner(owner, spec=owner.spec)


@pytest.mark.parametrize("state", ("closure", "default", "global"))
def test_raw_diagnostic_trace_hook_cannot_hide_unregistered_state(state):
    owner = _RawDiagnosticsOwner()
    cache = []
    if state == "closure":

        def validator(owner, batch):
            cache.append(batch)

    elif state == "default":

        def validator(owner, batch, cache=None):
            return None

    else:
        validator = _global_raw_validator
    owner._validate_optimized_raw_inputs = MethodType(validator, owner)
    execution = SimpleNamespace(
        _call_model=owner, _operations={}, _report=SimpleNamespace(mode="optimized")
    )
    with pytest.raises(TypeError, match="_validate_optimized_raw_inputs"):
        _validate_prepared_operations((execution,))
