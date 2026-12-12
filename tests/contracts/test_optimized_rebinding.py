# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Transactional, opt-in optimized binding changes through make_predictor."""

import random
from dataclasses import replace

import numpy as np
import pytest
import torch

import nvalchemi_models._runtime.compile as runtime_compiler
import nvalchemi_models.compilation as compilation
import nvalchemi_models.runners as runners
from nvalchemi_models.execution import prepare_execution
from nvalchemi_models.geometry import coo_geometry
from nvalchemi_models.potentials import PotentialRequest
from nvalchemi_models.runners import make_predictor
from nvalchemi_models.specs import ConditioningSpec, TensorSpec
from tests.contracts.test_optimized_execution import (
    _batch,
    _BoundOwner,
    _execution,
    _OptimizedModel,
    _StaticOwner,
)


@pytest.fixture(autouse=True)
def _isolate_dynamo_cache():
    """Keep independent toy owners from exhausting a shared code-object cache."""
    torch._dynamo.reset()
    yield
    torch._dynamo.reset()


class _Native(_OptimizedModel):
    def __init__(self):
        super().__init__()
        self._spec = replace(
            self.spec,
            required_inputs=self.spec.required_inputs | {"condition"},
            tensors={
                **self.spec.tensors,
                "condition": TensorSpec(
                    shape="[]", native_dtype=torch.int64, quantity="conditioning", unit=None
                ),
            },
        )

    def _prepare_optimized_execution(self, *, example_inputs):
        return _Packs(self)


def _condition(batch):
    value = batch.get("condition")
    if not isinstance(value, torch.Tensor) or value.ndim != 0 or value.dtype != torch.int64:
        raise ValueError("condition must be a scalar int64 tensor")
    if value.item() < 0 or value.item() > 10:
        raise ValueError("condition outside supported raw range")
    return value.item()


class _Packs(_StaticOwner):
    failure = None

    def _bind_optimized_execution(self, *, example_batch, request):
        value = _condition(example_batch)
        if value == 2 and self.failure == "construction":
            torch.rand(1)
            raise RuntimeError("construction failed")
        return _Bound(self, example_batch)


class _Bound(_BoundOwner):
    external_rng = False

    def __init__(self, packs, batch):
        super().__init__(packs, batch)
        self.register_buffer("condition", batch["condition"].clone())
        self.condition_value = _condition(batch)
        self.failure = packs.failure if self.condition_value == 2 else None
        self.query_calls = 0
        self.forward_calls = 0

    def _requires_optimized_rebind(self, batch):
        # Pure query: counters belong only in tests observing the wrapper below.
        return _condition(batch) != self.condition_value

    def _validate_optimized_batch(self, batch):
        if _condition(batch) != self.condition_value:
            raise ValueError("condition differs from binding")

    def _energy(self, inputs):
        self.forward_calls += 1
        noise = torch.rand((), device=inputs["edge_vectors"].device)
        if self.external_rng:
            # Python and NumPy are deliberately outside the numerical compiler
            # in tests enabling this eager-only failure injection.
            random.random()
            np.random.random()
        if self.failure == "prediction":
            raise RuntimeError("first prediction failed")
        raw = self.packs.model(inputs)
        energy = raw["energy"] + self.condition + noise
        if self.failure == "nan":
            energy = energy * float("nan")
        if self.failure == "shape":
            energy = energy.reshape(1)
        if self.failure == "keys":
            return {}
        return {"energy": energy}


def _raw(condition=1, count=2, edges=2):
    batch = _batch()
    batch.update(
        condition=torch.tensor(condition, dtype=torch.int64),
        atomic_numbers=torch.ones(count, dtype=torch.int32),
        batch_idx=torch.zeros(count, dtype=torch.int64),
        batch_ptr=torch.tensor([0, count], dtype=torch.int64),
        positions=torch.arange(count * 3, dtype=torch.float32).reshape(count, 3),
        edge_index=torch.tensor([[0, 1], [1, 0]], dtype=torch.int64).repeat(1, edges // 2),
    )
    return batch


def _prepared():
    source = _Native().eval()
    return source, prepare_execution(source, mode="optimized", state="specialized")


def _predictor(execution=None, *, compile_derivatives=False):
    if execution is None:
        _, execution = _prepared()
    return make_predictor(
        execution,
        _raw(),
        PotentialRequest(("energy",)),
        compile_derivatives=compile_derivatives,
        auto_convert_inputs=True,
    )


def test_changed_condition_rebinds_once_and_publishes_actual_report():
    predictor = _predictor()
    first = predictor._active
    assert predictor.report is first.report
    state = torch.random.get_rng_state().clone()
    torch.rand(())
    expected_rng = torch.random.get_rng_state().clone()
    torch.random.set_rng_state(state)
    result = predictor(_raw(2))
    assert set(result) == {"energy"}
    assert predictor._active is not first
    assert predictor._active._model.condition_value == 2
    assert predictor._active._model.forward_calls == 1
    assert first._model.forward_calls == 0
    assert predictor.report is predictor._active.report
    torch.testing.assert_close(torch.random.get_rng_state(), expected_rng)
    selected = predictor._active
    predictor(_raw(2))
    assert predictor._active is selected
    assert selected._model.forward_calls == 2


def test_energy_rebind_under_inference_mode_keeps_version_guard():
    predictor = _predictor()
    previous = predictor._active
    with torch.inference_mode():
        assert torch.isfinite(predictor(_raw(2))["energy"]).all()
        predictor.validate_state()
    assert predictor._active is not previous
    assert predictor.report.selected_implementations == ("toy.optimized",)
    with torch.no_grad():
        predictor._active._model.condition.add_(1)
    with pytest.raises(RuntimeError, match="values changed"):
        predictor.validate_state()


def test_two_predictors_isolate_binding_and_keep_original_snapshot():
    source, execution = _prepared()
    first, second = _predictor(execution), _predictor(execution)
    old_second = second._active
    with torch.no_grad():
        source.scale.add_(100)
    source.train()
    first(_raw(2))
    assert second._active is old_second
    assert first._active._model.packs is second._active._model.packs is execution._call_model
    assert first._active._model.packs.model.scale.item() != source.scale.item()
    second(_raw())


@pytest.mark.parametrize("failure", ("construction", "prediction", "nan", "shape", "keys"))
def test_failed_transition_keeps_previous_runner_and_rng(monkeypatch, failure):
    monkeypatch.setattr(_Packs, "failure", failure)
    predictor = _predictor()
    previous, report = predictor._active, predictor.report
    state = torch.random.get_rng_state().clone()
    with pytest.raises((RuntimeError, ValueError, KeyError)):
        predictor(_raw(2))
    assert predictor._active is previous
    assert predictor.report is report
    torch.testing.assert_close(torch.random.get_rng_state(), state)
    assert torch.isfinite(predictor(_raw())["energy"]).all()


def test_failed_compile_keeps_previous_runner_and_rng(monkeypatch):
    monkeypatch.setattr(_Packs, "compilation", True)

    def compile_or_fail(module, **kwargs):
        owner = module.model
        if owner.condition_value == 2:
            torch.rand(1)
            raise RuntimeError("compile failed")
        return module

    monkeypatch.setattr(runners, "create_compiled_runner", compile_or_fail)
    predictor = _predictor()
    previous = predictor._active
    state = torch.random.get_rng_state().clone()
    with pytest.raises(RuntimeError, match="compile failed"):
        predictor(_raw(2))
    assert predictor._active is previous
    torch.testing.assert_close(torch.random.get_rng_state(), state)
    predictor(_raw())


@pytest.mark.parametrize("fail", (False, True))
def test_full_predictor_setup_restores_all_application_rng(monkeypatch, fail):
    monkeypatch.setattr(_Packs, "compilation", True)
    _, execution = _prepared()
    torch_state = torch.random.get_rng_state().clone()
    python_state = random.getstate()
    numpy_state = np.random.get_state()

    def randomized_compiler(module, **kwargs):
        torch.rand(1)
        random.random()
        np.random.random()
        if fail:
            raise RuntimeError("randomized setup failure")
        return module

    monkeypatch.setattr(runners, "create_compiled_runner", randomized_compiler)
    if fail:
        with pytest.raises(RuntimeError, match="randomized setup failure"):
            _predictor(execution)
    else:
        _predictor(execution)
    torch.testing.assert_close(torch.random.get_rng_state(), torch_state)
    assert random.getstate() == python_state
    observed = np.random.get_state()
    assert observed[0] == numpy_state[0]
    np.testing.assert_array_equal(observed[1], numpy_state[1])
    assert observed[2:] == numpy_state[2:]


def test_rebind_setup_rng_is_hidden_but_successful_prediction_advances_once(monkeypatch):
    monkeypatch.setattr(_Packs, "compilation", True)

    def randomized_compiler(module, **kwargs):
        torch.rand(1)
        random.random()
        np.random.random()
        return module

    monkeypatch.setattr(runners, "create_compiled_runner", randomized_compiler)
    predictor = _predictor()
    state = torch.random.get_rng_state().clone()
    torch.rand(())
    expected_rng = torch.random.get_rng_state().clone()
    torch.random.set_rng_state(state)
    python_state = random.getstate()
    numpy_state = np.random.get_state()
    predictor(_raw(2))
    torch.testing.assert_close(torch.random.get_rng_state(), expected_rng)
    assert random.getstate() == python_state
    observed = np.random.get_state()
    np.testing.assert_array_equal(observed[1], numpy_state[1])
    assert observed[2:] == numpy_state[2:]


@pytest.mark.parametrize("failure", ("prediction", "nan"))
def test_first_prediction_failure_rolls_back_python_and_numpy(monkeypatch, failure):
    monkeypatch.setattr(_Packs, "failure", failure)
    monkeypatch.setattr(_Bound, "external_rng", True)
    predictor = _predictor()
    previous = predictor._active
    python_state = random.getstate()
    numpy_state = np.random.get_state()
    with pytest.raises((ValueError, RuntimeError)):
        predictor(_raw(2))
    assert predictor._active is previous
    assert random.getstate() == python_state
    observed = np.random.get_state()
    np.testing.assert_array_equal(observed[1], numpy_state[1])
    assert observed[2:] == numpy_state[2:]


@pytest.mark.parametrize(
    "bad", (None, 2, torch.tensor(2, dtype=torch.int32), torch.tensor(2**32 + 1))
)
def test_invalid_raw_condition_is_rejected_before_binding(monkeypatch, bad):
    predictor = _predictor()
    previous = predictor._active

    def forbidden(*args, **kwargs):
        pytest.fail("invalid raw condition reached binding")

    monkeypatch.setattr(_Packs, "_bind_optimized_execution", forbidden)
    batch = _raw()
    if bad is None:
        batch.pop("condition")
    else:
        batch["condition"] = bad
    with pytest.raises(ValueError, match="condition"):
        predictor(batch)
    assert predictor._active is previous


@pytest.mark.parametrize("value", (None, 0, 1, torch.tensor(False)))
def test_query_must_return_a_strict_bool(monkeypatch, value):
    predictor = _predictor()
    monkeypatch.setattr(_Bound, "_requires_optimized_rebind", lambda *args: value)
    with pytest.raises(TypeError, match="bool"):
        predictor(_raw())


def test_new_owner_must_accept_its_binding_without_retry(monkeypatch):
    predictor = _predictor()
    previous = predictor._active
    monkeypatch.setattr(_Bound, "_requires_optimized_rebind", lambda *args: True)
    with pytest.raises(RuntimeError, match="rebind"):
        predictor(_raw(2))
    assert predictor._active is previous


def test_topology_and_compatible_dynamic_atom_count_do_not_rebind(monkeypatch):
    predictor = _predictor()
    previous = predictor._active

    def forbidden(*args, **kwargs):
        pytest.fail("compatible dynamic batch rebound")

    monkeypatch.setattr(_Packs, "_bind_optimized_execution", forbidden)
    for count, edges in ((2, 0), (4, 4), (3, 2)):
        predictor(_raw(count=count, edges=edges))
        assert predictor._active is previous


def test_old_owner_forward_keeps_backward_after_replacement():
    predictor = _predictor()
    old = predictor._active._prepared_execution
    inputs, _ = coo_geometry(_raw())
    vectors = inputs["edge_vectors"].detach().requires_grad_(True)
    before = old({**inputs, "edge_vectors": vectors})["energy"]
    predictor(_raw(2))
    (gradient,) = torch.autograd.grad(before.sum(), vectors)
    torch.testing.assert_close(gradient, 2 * old._call_model.packs.model.scale * vectors)
    assert old._call_model.condition_value == 1


def test_absent_query_preserves_existing_fixed_runner():
    predictor = make_predictor(
        _execution(), _batch(), PotentialRequest(("energy",)), auto_convert_inputs=True
    )
    assert type(predictor) is runners._ModelRunner
    assert not hasattr(predictor, "_active")
    predictor(_batch())


def test_opt_in_requires_original_static_execution():
    bound_execution = _predictor()._active._prepared_execution
    with pytest.raises(ValueError, match="original static execution"):
        make_predictor(
            bound_execution, _raw(), PotentialRequest(("energy",)), auto_convert_inputs=True
        )


def test_rebinding_halo_failure_does_not_publish_or_predict():
    predictor = _predictor()
    previous = predictor._active
    with pytest.raises(ValueError, match="halo"):
        predictor(_raw(2), halo=object())
    assert predictor._active is previous
    assert previous._model.forward_calls == 0


def test_opt_in_shape_syntax_limitation_is_explicit(monkeypatch):
    original = _Native.__init__

    def custom_shape(self):
        original(self)
        energy = self.spec.outputs["energy"]
        self._spec = replace(
            self.spec,
            outputs={
                "energy": replace(energy, tensor=replace(energy.tensor, shape="[B,channels]")),
            },
        )

    monkeypatch.setattr(_Native, "__init__", custom_shape)
    predictor = _predictor()
    previous = predictor._active
    with pytest.raises(ValueError, match="cannot validate output shape"):
        predictor(_raw(2))
    assert predictor._active is previous


@pytest.mark.parametrize("complete", (False, True))
def test_real_compiler_transition_smoke(monkeypatch, complete):
    monkeypatch.setattr(_Packs, "compilation", True)
    monkeypatch.setattr(
        runners,
        "create_compiled_runner",
        lambda model, preserve_setup_rng=False, **kw: torch.compile(
            model, backend="eager", dynamic=True, **kw
        ),
    )
    monkeypatch.setattr(compilation, "create_compiled_runner", lambda graph, **kw: graph)
    _, execution = _prepared()
    request = PotentialRequest(("energy", "forces"))
    predictor = make_predictor(
        execution, _raw(), request, compile_derivatives=complete, auto_convert_inputs=True
    )
    result = predictor(_raw(2))
    assert result["energy"].shape == (1, 1)
    assert result["forces"].shape == (2, 3)
    assert predictor._active._model.condition_value == 2
    assert torch.isfinite(result["forces"]).all()


@pytest.mark.parametrize("complete", (False, True))
@pytest.mark.parametrize("none_at_setup", (False, True))
def test_optional_conditioning_none_matches_omission(monkeypatch, complete, none_at_setup):
    original = _Native.__init__

    def optional_conditioning(self):
        original(self)
        tensor = TensorSpec(
            shape="[B]", native_dtype=torch.float32, quantity="conditioning", unit=None
        )
        self._spec = replace(
            self.spec,
            optional_inputs=self.spec.optional_inputs | {"charge", "spin"},
            tensors={**self.spec.tensors, "charge": tensor, "spin": tensor},
            conditioning={
                "charge": ConditioningSpec(
                    meaning="charge",
                    omission="model_default",
                    domain="real",
                ),
                "spin": ConditioningSpec(meaning="spin", omission="none", domain="real"),
            },
        )

    monkeypatch.setattr(_Native, "__init__", optional_conditioning)
    monkeypatch.setattr(_Packs, "compilation", True)
    monkeypatch.setattr(
        runners,
        "create_compiled_runner",
        lambda model, preserve_setup_rng=False, **kw: torch.compile(
            model, backend="eager", dynamic=True, **kw
        ),
    )
    monkeypatch.setattr(compilation, "create_compiled_runner", lambda graph, **kw: graph)
    observed = []
    validate = _Bound._validate_optimized_batch

    def raw_validator(self, batch):
        observed.append(("charge" in batch, batch.get("charge")))
        validate(self, batch)

    monkeypatch.setattr(_Bound, "_validate_optimized_batch", raw_validator)
    _, execution = _prepared()
    omitted = _raw()
    with_none = {**omitted, "charge": None, "spin": None}
    predictor = make_predictor(
        execution,
        with_none if none_at_setup else omitted,
        PotentialRequest(("energy", "forces")),
        compile_derivatives=complete,
        auto_convert_inputs=True,
    )
    rng = torch.random.get_rng_state().clone()
    expected = predictor(omitted)
    torch.random.set_rng_state(rng)
    result = predictor(with_none)
    for key in expected:
        torch.testing.assert_close(result[key], expected[key])
    assert any(present and value is None for present, value in observed)
    changed = {**with_none, "condition": torch.tensor(2, dtype=torch.int64)}
    predictor(changed)
    assert predictor._active._model.condition_value == 2


@pytest.mark.parametrize("fail", (False, True))
@pytest.mark.parametrize("complete", (False, True))
def test_rebinding_real_lazy_backend_preserves_setup_rng(monkeypatch, fail, complete):
    monkeypatch.setattr(_Packs, "compilation", True)
    calls = []

    def backend(graph, inputs):
        calls.append(1)
        torch.rand(1)
        random.random()
        np.random.random()
        if fail:
            raise RuntimeError("lazy rebind backend failed")
        return graph.forward

    monkeypatch.setattr(runtime_compiler, "_default_inductor_backend", lambda options: backend)
    _, execution = _prepared()
    predictor = make_predictor(
        execution,
        _raw(),
        PotentialRequest(("energy", "forces")),
        compile_derivatives=complete,
        auto_convert_inputs=True,
    )
    previous = predictor._active
    state = torch.random.get_rng_state().clone()
    torch.rand(())
    expected_rng = torch.random.get_rng_state().clone()
    torch.random.set_rng_state(state)
    python_state, numpy_state = random.getstate(), np.random.get_state()
    if fail:
        with pytest.raises(RuntimeError, match="lazy rebind backend failed"):
            predictor(_raw(2))
        assert predictor._active is previous
        torch.testing.assert_close(torch.random.get_rng_state(), state)
    else:
        predictor(_raw(2))
        assert predictor._active is not previous
        torch.testing.assert_close(torch.random.get_rng_state(), expected_rng)
    assert calls == [1]
    assert random.getstate() == python_state
    observed = np.random.get_state()
    np.testing.assert_array_equal(observed[1], numpy_state[1])
    assert observed[2:] == numpy_state[2:]


@pytest.mark.parametrize("route", ("eager", "forward", "complete"))
@pytest.mark.parametrize("initial_mode", ("positions", "independent_edges"))
@pytest.mark.parametrize("changed_condition", (False, True))
def test_rebinding_preserves_constructor_geometry_mode(
    monkeypatch, route, initial_mode, changed_condition
):
    """Condition changes cannot admit a geometry mode rejected by the old owner."""
    monkeypatch.setattr(_Packs, "compilation", route != "eager")
    monkeypatch.setattr(
        runtime_compiler,
        "_default_inductor_backend",
        lambda options: lambda graph, inputs: graph.forward,
    )
    positions = _raw()
    inputs, _ = coo_geometry(positions)
    independent = {**positions, "edge_vectors": inputs["edge_vectors"]}
    independent.pop("positions")
    example, other = (
        (positions, independent) if initial_mode == "positions" else (independent, positions)
    )
    _, execution = _prepared()
    predictor = make_predictor(
        execution,
        example,
        PotentialRequest(("energy", "forces")),
        compile_derivatives=route == "complete",
        auto_convert_inputs=True,
    )
    predictor(example)
    previous, report = predictor._active, predictor.report
    bindings = []
    bind = _Packs._bind_optimized_execution

    def counted_binding(self, **kwargs):
        bindings.append(kwargs["example_batch"])
        return bind(self, **kwargs)

    monkeypatch.setattr(_Packs, "_bind_optimized_execution", counted_binding)
    changed = {**other, "condition": torch.tensor(2 if changed_condition else 1)}
    torch_state = torch.random.get_rng_state().clone()
    python_state, numpy_state = random.getstate(), np.random.get_state()
    with pytest.raises(
        ValueError, match=f"geometry mode must match constructor mode {initial_mode}"
    ):
        predictor(changed)
    assert bindings == []
    assert predictor._active is previous
    assert predictor.report is report
    torch.testing.assert_close(torch.random.get_rng_state(), torch_state)
    assert random.getstate() == python_state
    observed = np.random.get_state()
    np.testing.assert_array_equal(observed[1], numpy_state[1])
    assert observed[2:] == numpy_state[2:]
    assert torch.isfinite(predictor(example)["energy"]).all()
    predictor({**example, "condition": torch.tensor(2)})
    assert len(bindings) == 1
    assert predictor._active is not previous
    assert predictor._active._geometry_mode == initial_mode
