# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Frozen replay omits owner audits while preserving mixed live state."""

from __future__ import annotations

import inspect

import pytest
import torch
from torch import nn

import nvalchemi_models.compilation as compilation
from nvalchemi_models.execution import _specialized_execution_for_compilation
from nvalchemi_models.geometry import coo_geometry
from nvalchemi_models.potentials import PotentialRequest
from nvalchemi_models.runners import make_predictor
from tests.contracts.test_optimized_execution import _batch, _BoundOwner, _execution, _StaticOwner


@pytest.fixture(autouse=True)
def _setup(monkeypatch):
    torch._dynamo.reset()
    monkeypatch.setattr(_StaticOwner, "compilation", True)
    monkeypatch.setattr(compilation, "create_compiled_runner", lambda graph, **kw: graph)
    yield
    torch._dynamo.reset()


def _predictor():
    return make_predictor(
        _execution(),
        _batch(),
        PotentialRequest(("energy", "forces")),
        compile_derivatives=True,
        auto_convert_inputs=True,
    )


def test_frozen_replay_avoids_recursive_signature_and_unused_live_gather(monkeypatch):
    predictor = _predictor()
    captured = inspect.getclosurevars(predictor._complete).nonlocals
    assert all(not variant[2] for variants in captured["runners"].values() for variant in variants)

    def fail(*args, **kwargs):
        raise AssertionError("unnecessary recursive state walk during frozen replay")

    monkeypatch.setattr(compilation, "_state_signature", fail)
    monkeypatch.setattr(compilation, "_state_names_and_values", fail)
    outputs = predictor(_batch())
    assert set(outputs) == {"energy", "forces"}


def test_no_live_gather_and_no_full_owner_checks_during_replay(monkeypatch):
    predictor = _predictor()
    calls = []
    monkeypatch.setattr(
        _BoundOwner,
        "_validate_optimized_state",
        lambda self: calls.append(self),
        raising=False,
    )

    def fail(*args, **kwargs):
        raise AssertionError("unused live-state gathering")

    monkeypatch.setattr(compilation, "_state_names_and_values", fail)
    predictor(_batch())
    assert calls == []
    predictor.validate_state()
    assert calls and all(owner is predictor._model for owner in calls)


@pytest.mark.parametrize("mutation", ("mode", "shape", "replacement", "values"))
def test_explicit_compiled_audit_rejects_stale_state(mutation):
    predictor = _predictor()
    if mutation == "mode":
        predictor._model.train()
    elif mutation == "shape":
        predictor._model.packs.model.offset.data = torch.ones(2)
    elif mutation == "replacement":
        predictor._model.packs.model.scale = nn.Parameter(
            predictor._model.packs.model.scale.clone(), requires_grad=False
        )
    else:
        predictor._model.packs.model.offset.add_(1)
    with pytest.raises(RuntimeError, match="state|changed"):
        predictor._complete.validate_state()


def test_compiler_retains_dynamic_caller_custom_traversal_fallback(monkeypatch):
    predictor = _predictor()
    calculation = inspect.getclosurevars(predictor._complete).nonlocals["calculation"]
    original = calculation.named_modules
    calls = []

    def equivalent(*args, **kwargs):
        calls.append(True)
        return original(*args, **kwargs)

    monkeypatch.setattr(calculation, "named_modules", equivalent)
    predictor._complete(_batch())
    assert calls
    monkeypatch.setattr(
        calculation, "named_modules", lambda *a, **k: iter(tuple(original(*a, **k))[:1])
    )
    with pytest.raises(RuntimeError, match="calculation state"):
        predictor._complete(_batch())


class _MixedCalculation(nn.Module):
    def __init__(self, execution, *, inference_buffer):
        super().__init__()
        self.model = execution._call_model
        self.execution = _specialized_execution_for_compilation(execution)
        with torch.inference_mode(inference_buffer):
            self.register_buffer("shift", torch.tensor(3.0))

    def forward(self, inputs):
        return self.execution(inputs)["energy"] + self.shift


class _AlternateBufferNameCalculation(_MixedCalculation):
    def named_buffers(self, prefix="", recurse=True, remove_duplicate=True):
        for name, value in super().named_buffers(prefix, recurse, remove_duplicate):
            yield ("caller_shift" if name == "shift" else name), value


class _AlternateParameterNameCalculation(_MixedCalculation):
    def __init__(self, execution, *, inference_buffer):
        super().__init__(execution, inference_buffer=inference_buffer)
        shift = self.shift
        del self.shift
        self.register_parameter("shift", nn.Parameter(shift, requires_grad=False))

    def named_parameters(self, prefix="", recurse=True, remove_duplicate=True):
        for name, value in super().named_parameters(prefix, recurse, remove_duplicate):
            yield ("caller_shift" if name == "shift" else name), value


@pytest.mark.parametrize(
    "calculation_type", (_AlternateBufferNameCalculation, _AlternateParameterNameCalculation)
)
@pytest.mark.parametrize("metadata_change", ("shape", "dtype"))
def test_mixed_custom_state_names_remain_live_and_reject_metadata_changes(
    calculation_type, metadata_change
):
    predictor = _predictor()
    calculation = calculation_type(predictor._prepared_execution, inference_buffer=False)
    inputs, _ = coo_geometry(_batch())
    compiled = compilation.compile_calculation(calculation, inputs, fullgraph=True)

    torch.testing.assert_close(compiled(inputs), torch.tensor([[7.5]]))
    calculation.shift.add_(2)
    torch.testing.assert_close(compiled(inputs), torch.tensor([[9.5]]))

    if metadata_change == "shape":
        calculation.shift.data = torch.ones(2)
    else:
        calculation.shift.data = calculation.shift.double()
    with pytest.raises(RuntimeError, match="calculation state"):
        compiled(inputs)


@pytest.mark.parametrize("metadata_change", ("shape", "dtype", "replacement", "storage"))
def test_mixed_custom_state_getter_is_applied_once(metadata_change):
    class ScaledBias(nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("bias", torch.tensor(3.0))

        def __getattr__(self, name):
            value = super().__getattr__(name)
            return value * 2 if name == "bias" else value

        def forward(self):
            return self.bias

    class Calculation(nn.Module):
        def __init__(self, execution):
            super().__init__()
            self.model = execution._call_model
            self.execution = _specialized_execution_for_compilation(execution)
            self.extra = ScaledBias()

        def forward(self, inputs):
            return self.execution(inputs)["energy"] + self.extra()

    predictor = _predictor()
    calculation = Calculation(predictor._prepared_execution)
    inputs, _ = coo_geometry(_batch())
    compiled = compilation.compile_calculation(calculation, inputs, fullgraph=True)
    torch.testing.assert_close(calculation(inputs), torch.tensor([[10.5]]))
    torch.testing.assert_close(compiled(inputs), torch.tensor([[10.5]]))

    bias = calculation.extra._buffers["bias"]
    bias.add_(2)
    torch.testing.assert_close(compiled(inputs), torch.tensor([[14.5]]))

    if metadata_change == "shape":
        bias.data = torch.ones(2)
    elif metadata_change == "dtype":
        bias.data = bias.double()
    elif metadata_change == "replacement":
        calculation.extra._buffers["bias"] = bias.clone()
    else:
        bias.data = bias.clone()
    with pytest.raises(RuntimeError, match="calculation state"):
        compiled(inputs)


@pytest.mark.parametrize("inference_buffer", (False, True))
def test_mixed_live_state_remains_live_including_unversioned_buffers(monkeypatch, inference_buffer):
    predictor = _predictor()
    calculation = _MixedCalculation(
        predictor._prepared_execution, inference_buffer=inference_buffer
    )
    inputs, _ = coo_geometry(_batch())
    compiled = compilation.compile_calculation(calculation, inputs, fullgraph=True)
    initial = compiled(inputs)
    assert calculation.shift.is_inference() == inference_buffer
    original = compilation._state_names_and_values
    calls = []

    def gather(model):
        calls.append(model)
        return original(model)

    monkeypatch.setattr(compilation, "_state_names_and_values", gather)
    with torch.inference_mode(inference_buffer):
        calculation.shift.add_(2)
    torch.testing.assert_close(compiled(inputs), initial + 2)
    assert calls == []
    calculation.shift = calculation.shift.clone()
    with pytest.raises(RuntimeError, match="calculation state"):
        compiled(inputs)


def test_canonical_compiler_keeps_recursive_metadata_contract(monkeypatch):
    class Calculation(nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("bias", torch.tensor(1.0))

        def forward(self, inputs):
            return inputs["x"] + self.bias

    calculation = Calculation()
    batch = {"x": torch.ones(2)}
    compiled = compilation.compile_calculation(calculation, batch)
    original = compilation._state_signature
    calls = []

    def signature(model):
        calls.append(model)
        return original(model)

    monkeypatch.setattr(compilation, "_state_signature", signature)
    calculation.bias.add_(1)
    torch.testing.assert_close(compiled(batch), torch.full((2,), 3.0))
    assert calls == [calculation]


@pytest.mark.parametrize("alias_owner", ("live", "frozen"))
def test_mixed_input_alias_guard_preserves_safety_without_frozen_walk(monkeypatch, alias_owner):
    predictor = _predictor()
    calculation = _MixedCalculation(predictor._prepared_execution, inference_buffer=False)
    inputs, _ = coo_geometry(_batch())
    compiled = compilation.compile_calculation(calculation, inputs, fullgraph=True)
    frozen_values = tuple(calculation.model.parameters()) + tuple(calculation.model.buffers())
    frozen_ids = {id(value) for value in frozen_values}
    original_storage_identity = compilation._storage_identity

    def storage_identity(value):
        if id(value) in frozen_ids:
            raise AssertionError("frozen registered storage was scanned during replay")
        return original_storage_identity(value)

    def fail(*args, **kwargs):
        raise AssertionError("registered tensor traversal during replay")

    monkeypatch.setattr(compilation, "_storage_identity", storage_identity)
    monkeypatch.setattr(compilation, "_state_names_and_values", fail)
    calculation.shift.add_(2)
    torch.testing.assert_close(compiled(inputs), torch.tensor([[9.5]]))
    alias = calculation.shift if alias_owner == "live" else frozen_values[0]
    aliased_inputs = {**inputs, "unused_alias": alias.detach()}
    with pytest.raises(ValueError, match="registered model state"):
        compiled(aliased_inputs)


@pytest.mark.parametrize("storage_change", ("allocation", "offset", "size"))
def test_mixed_live_state_retains_latest_storage_metadata_guards(storage_change):
    predictor = _predictor()
    calculation = _MixedCalculation(predictor._prepared_execution, inference_buffer=False)
    calculation.shift.data = torch.tensor([3.0, 4.0])[0]
    inputs, _ = coo_geometry(_batch())
    compiled = compilation.compile_calculation(calculation, inputs, fullgraph=True)
    torch.testing.assert_close(compiled(inputs), torch.tensor([[7.5]]))
    if storage_change == "allocation":
        calculation.shift.data = calculation.shift.clone()
    elif storage_change == "offset":
        calculation.shift.data = calculation.shift.as_strided((), (), 1)
    else:
        calculation.shift.untyped_storage().resize_(12)
    with pytest.raises(RuntimeError, match="calculation state"):
        compiled(inputs)
