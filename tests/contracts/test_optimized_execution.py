# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Family-neutral optimized ownership, raw-graph and compiler contracts."""

from __future__ import annotations

import copy
import types
import weakref
from dataclasses import FrozenInstanceError, replace

import pytest
import torch
from torch import nn

import nvalchemi_models.compilation as compilation
import nvalchemi_models.execution as execution_api
import nvalchemi_models.runners as runners
from nvalchemi_models.execution import (
    _OperationBinding,
    _OperationCandidate,
    _specialized_execution_for_compilation,
    prepare_execution,
)
from nvalchemi_models.geometry import coo_geometry
from nvalchemi_models.potentials import PotentialRequest
from nvalchemi_models.runners import make_predictor
from nvalchemi_models.specs import StressFromEnergy
from tests.contracts.test_prepared_execution import _GeometryToyModel


@pytest.fixture(autouse=True)
def _isolate_dynamo_cache():
    """Keep independent toy owners from exhausting a shared code-object cache."""
    torch._dynamo.reset()
    yield
    torch._dynamo.reset()


class _OptimizedModel(_GeometryToyModel):
    """Native source whose private snapshot can build static packs."""

    def __init__(self):
        super().__init__()
        self._spec = replace(
            self.spec,
            tensors={
                name: replace(tensor, convertible_dtypes=("int",))
                if name in {"batch_idx", "batch_ptr", "edge_index"}
                else tensor
                for name, tensor in self.spec.tensors.items()
            },
            outputs={**self.spec.outputs, "stress": StressFromEnergy()},
        )

    def _prepare_optimized_execution(self, *, example_inputs):
        torch.rand(1)  # Setup must not advance application RNG streams.
        return _StaticOwner(self)


class _StaticOwner(nn.Module):
    """Read-only packs shared by independent predictor owners."""

    compilation = False

    def __init__(self, model):
        super().__init__()
        self.model = model
        self.spec = model.spec
        self.canonical_derivatives = model.canonical_derivatives
        self.canonical_transforms = replace(
            model.canonical_transforms,
            compilation=self.compilation,
            fullgraph_forward_required=self.compilation,
            fullgraph_derivatives_required=self.compilation,
        )

    def validate_prepared_inputs(self, inputs, *, check_values=False):
        self.model.validate_prepared_inputs(inputs, check_values=check_values)

    def _bind_optimized_execution(self, *, example_batch, request):
        torch.rand(1)
        if example_batch.get("fail_binding", False):
            raise ValueError("synthetic binding failure")
        return _BoundOwner(self, example_batch)


class _BoundOwner(nn.Module):
    """Registered numerics plus predictor-local input guard state."""

    def __init__(self, packs, batch):
        super().__init__()
        self.packs = packs
        self.spec = packs.spec
        self.canonical_derivatives = packs.canonical_derivatives
        self.canonical_transforms = packs.canonical_transforms
        self.register_buffer("species", batch["atomic_numbers"].clone())
        self.scale_version = packs.model.scale._version
        self.checked_batches = 0
        self.reject_independent = False

    def validate_prepared_inputs(self, inputs, *, check_values=False):
        self.packs.validate_prepared_inputs(inputs, check_values=check_values)

    def __deepcopy__(self, memo):
        duplicate = type(self).__new__(type(self))
        memo[id(self)] = duplicate
        duplicate.__dict__.update(copy.deepcopy(self.__dict__, memo))
        duplicate.scale_version = duplicate.packs.model.scale._version
        return duplicate

    def _validate_optimized_state(self):
        if self.packs.model.scale._version != self.scale_version:
            raise RuntimeError("packed weights changed")

    def _validate_optimized_batch(self, batch):
        self.checked_batches += 1
        if not torch.equal(batch["atomic_numbers"], self.species):
            raise ValueError("bound species changed")
        if self.reject_independent and ("edge_vectors" in batch or "edge_distances" in batch):
            raise ValueError("this family requires positions")
        if batch["edge_index"].numel() and bool((batch["edge_index"] > 100).any()):
            raise ValueError("invalid raw edge indices")

    def _prepare_optimized_batch(self, batch):
        # Non-idempotent transformation proves it runs once, before geometry.
        transformed = dict(batch)
        transformed["edge_index"] = torch.cat((batch["edge_index"], batch["edge_index"]), dim=1)
        for name in ("edge_shifts", "edge_vectors", "edge_distances"):
            if name in batch:
                transformed[name] = torch.cat((batch[name], batch[name]), dim=0)
        return transformed

    def _energy(self, inputs):
        return self.packs.model(inputs)

    def _build_execution_operations(self, *, mode, state, example_inputs):
        return (
            _OperationBinding(
                path="energy",
                canonical_name="native",
                canonical=self._energy,
                alternatives=(
                    _OperationCandidate(
                        name="toy.optimized",
                        operation=self._energy,
                        eligibility="eligible",
                        derivatives=self.canonical_derivatives,
                        transforms=self.canonical_transforms,
                        numerical_policy="toy-fp32",
                        restrictions=("fixed species",),
                    ),
                ),
            ),
        )

    def _forward_with_operations(self, inputs, *, operation_table, halo=None):
        return operation_table["energy"](inputs)


def _batch(species=1):
    return {
        "atomic_numbers": torch.tensor([species, species], dtype=torch.int32),
        "batch_idx": torch.tensor([0, 0], dtype=torch.int64),
        "batch_ptr": torch.tensor([0, 2], dtype=torch.int64),
        "edge_index": torch.tensor([[0, 1], [1, 0]], dtype=torch.int64),
        "positions": torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]),
    }


def _execution():
    return prepare_execution(_OptimizedModel().eval(), mode="optimized", state="specialized")


def test_family_operation_records_export_the_existing_record_types():
    assert {"OperationBinding", "OperationCandidate"} <= set(execution_api.__all__)
    assert execution_api.OperationBinding is _OperationBinding
    assert execution_api.OperationCandidate is _OperationCandidate


def test_optimized_admission_and_unbound_report():
    execution = _execution()
    assert execution.report.state == "specialized"
    assert execution._report.mode == "optimized"
    assert execution._report.operations == ()
    assert execution._report.numerical_policy == "unbound"
    assert execution.report.selected_implementations == ()
    assert not execution.report.derivatives.parameter_gradients
    with pytest.raises(RuntimeError, match="binding|make_predictor"):
        execution({})


def test_unsupported_and_live_are_explicit():
    with pytest.raises(ValueError, match="specialized"):
        prepare_execution(_OptimizedModel(), mode="optimized", state="live")
    with pytest.raises(ValueError, match="does not support.*optimized"):
        prepare_execution(_GeometryToyModel(), mode="optimized", state="specialized")


def test_two_predictors_share_packs_not_binding_and_source_is_independent():
    source = _OptimizedModel().eval()
    original = source.scale.detach().clone()
    execution = prepare_execution(source, mode="optimized", state="specialized")
    a, b = _batch(1), _batch(8)
    request = PotentialRequest(("energy", "forces"))
    first = make_predictor(execution, a, request, auto_convert_inputs=True)
    second = make_predictor(execution, b, request, auto_convert_inputs=True)
    assert first._model is not second._model
    assert first._model.packs is second._model.packs is execution._call_model
    assert first.report.numerical_policy == "toy-fp32"
    assert first.report.operations[0].selected == "toy.optimized"
    assert first.report.selected_implementations == ("toy.optimized",)
    with pytest.raises(FrozenInstanceError):
        first.report.selected_implementations = ()
    expected = first(a)
    with torch.no_grad():
        source.scale.add_(7)
    torch.testing.assert_close(first(a)["energy"], expected["energy"])
    torch.testing.assert_close(second(b)["energy"], expected["energy"])
    torch.testing.assert_close(execution._call_model.model.scale, original)
    with pytest.raises(ValueError, match="species"):
        first(b)


def test_failed_binding_leaves_existing_predictor_and_rng_unchanged():
    rng = torch.random.get_rng_state().clone()
    execution = _execution()
    torch.testing.assert_close(torch.random.get_rng_state(), rng)
    batch = _batch()
    predictor = make_predictor(
        execution, batch, PotentialRequest(("energy",)), auto_convert_inputs=True
    )
    expected = predictor(batch)["energy"]
    torch.testing.assert_close(torch.random.get_rng_state(), rng)
    with pytest.raises(ValueError, match="synthetic binding failure"):
        make_predictor(
            execution,
            {**batch, "fail_binding": True},
            PotentialRequest(("energy",)),
            auto_convert_inputs=True,
        )
    torch.testing.assert_close(torch.random.get_rng_state(), rng)
    torch.testing.assert_close(predictor(batch)["energy"], expected)


def test_optimized_prepare_and_bind_under_inference_mode_own_versioned_tensors():
    source = _OptimizedModel().eval()
    request = PotentialRequest(("energy",))
    with torch.inference_mode():
        batch = _batch()
        assert torch.is_inference(batch["atomic_numbers"])
        execution = prepare_execution(source, mode="optimized")
        predictor = make_predictor(execution, batch, request, auto_convert_inputs=True)
        expected = predictor(batch)["energy"]
        execution.validate_state()
        predictor.validate_state()
    torch.testing.assert_close(predictor(batch)["energy"], expected)
    with torch.no_grad():
        predictor._model.species.add_(1)
    with pytest.raises(RuntimeError, match="values changed"):
        predictor.validate_state()


def test_optimized_derivative_construction_under_inference_mode_has_context_error():
    execution = _execution()
    with torch.inference_mode(), pytest.raises(RuntimeError, match="use torch.no_grad"):
        make_predictor(
            execution,
            _batch(),
            PotentialRequest(("energy", "forces")),
            auto_convert_inputs=True,
        )


def test_unbound_optimized_preparation_is_not_publicly_composable():
    source = _OptimizedModel().eval()
    prepared = prepare_execution(source, mode="optimized")

    class Calculation(nn.Module):
        def __init__(self):
            super().__init__()
            self.model = source
            self.execution = prepared

        def forward(self, inputs):
            return self.execution(inputs)

    inputs, _ = coo_geometry(_batch())
    with pytest.raises(ValueError, match="optimized.*composition.*make_predictor"):
        compilation.compile_calculation(Calculation(), inputs)


class _FixedBound(_BoundOwner):
    _optimized_graph_inputs = execution_api.OptimizedGraphInputs(
        wide_indices=frozenset({"batch_idx", "batch_ptr", "edge_index"}),
        fixed_buffers=("atomic_numbers", "batch_idx", "batch_ptr"),
    )

    def __init__(self, packs, batch):
        super().__init__(packs, batch)
        self.register_buffer("atomic_numbers", batch["atomic_numbers"].clone())
        self.register_buffer("batch_idx", batch["batch_idx"].to(dtype=torch.int32, copy=True))
        self.register_buffer("batch_ptr", torch.tensor([0, 2], dtype=torch.int32))

    def _validate_optimized_batch(self, batch):
        # A trusted family may delegate presence/shape to shared intake.
        return None


def _fixed_execution(monkeypatch, bound_class, *, compilation=False):
    def bind(self, *, example_batch, request):
        return bound_class(self, example_batch)

    monkeypatch.setattr(_StaticOwner, "_bind_optimized_execution", bind)
    monkeypatch.setattr(_StaticOwner, "compilation", compilation)
    return _execution()


@pytest.mark.parametrize("compile_derivatives", (False, True))
def test_fixed_graph_metadata_is_owned_before_sizing_and_outside_compiler_inputs(
    monkeypatch, compile_derivatives
):
    batch = _batch()
    batch.pop("batch_ptr")
    predictor = make_predictor(
        _fixed_execution(monkeypatch, _FixedBound, compilation=True),
        batch,
        PotentialRequest(("energy", "forces")),
        compile_derivatives=compile_derivatives,
    )
    expected = predictor(batch)
    fresh = {name: value.clone() for name, value in batch.items()}
    for name, result in predictor(fresh).items():
        torch.testing.assert_close(result, expected[name])
    with pytest.raises(ValueError, match="batch_idx.*shape"):
        predictor({**batch, "batch_idx": batch["batch_idx"][:1]})
    for name in ("atomic_numbers", "batch_idx"):
        with pytest.raises(ValueError, match=f"missing.*{name}"):
            predictor({key: value for key, value in batch.items() if key != name})


@pytest.mark.parametrize("alias_of", ("atomic_numbers", "batch_idx"))
def test_fixed_graph_metadata_cannot_alias_any_caller_tensor(monkeypatch, alias_of):
    class AliasingBound(_FixedBound):
        def __init__(self, packs, batch):
            super().__init__(packs, batch)
            self.atomic_numbers = batch[alias_of].view_as(batch[alias_of])

    batch = _batch()
    batch["batch_idx"] = batch["batch_idx"].int()
    with pytest.raises(ValueError, match=f"atomic_numbers.*aliases.*{alias_of}"):
        make_predictor(
            _fixed_execution(monkeypatch, AliasingBound),
            batch,
            PotentialRequest(("energy",)),
        )


@pytest.mark.parametrize("offset", (0, 1))
def test_fixed_graph_metadata_rejects_dlpack_storage_overlap(monkeypatch, offset):
    class DLPackBound(_FixedBound):
        def __init__(self, packs, batch):
            super().__init__(packs, batch)
            caller = batch["atomic_numbers"]
            exported = caller.as_strided(caller.shape, caller.stride(), storage_offset=offset)
            self.atomic_numbers = torch.from_dlpack(exported)
            # DLPack imports get a different StorageImpl. In the offset case
            # even the two storage start addresses differ.
            assert not torch._C._is_alias_of(caller, self.atomic_numbers)
            if offset:
                assert (
                    caller.untyped_storage().data_ptr()
                    != self.atomic_numbers.untyped_storage().data_ptr()
                )

    batch = _batch()
    batch["atomic_numbers"] = torch.ones(3, dtype=torch.int32)[:2]
    with pytest.raises(ValueError, match="atomic_numbers.*aliases.*atomic_numbers"):
        make_predictor(
            _fixed_execution(monkeypatch, DLPackBound), batch, PotentialRequest(("energy",))
        )


def test_fixed_graph_metadata_accepts_dlpack_import_of_independent_clone(monkeypatch):
    class IndependentBound(_FixedBound):
        def __init__(self, packs, batch):
            super().__init__(packs, batch)
            self.atomic_numbers = torch.from_dlpack(batch["atomic_numbers"].clone())

    batch = _batch()
    predictor = make_predictor(
        _fixed_execution(monkeypatch, IndependentBound), batch, PotentialRequest(("energy",))
    )
    expected = predictor(batch)["energy"]
    batch["atomic_numbers"].fill_(7)
    torch.testing.assert_close(predictor(batch)["energy"], expected)
    torch.testing.assert_close(predictor._model.atomic_numbers, torch.ones(2, dtype=torch.int32))


@pytest.mark.parametrize("compile_derivatives", (False, True))
def test_diagnostics_inspect_original_fixed_values_and_wide_indices_once(
    monkeypatch, compile_derivatives
):
    class CheckedBound(_FixedBound):
        validate_inputs = True

        def __init__(self, packs, batch):
            super().__init__(packs, batch)
            self.raw_calls = 0

        def _validate_optimized_raw_inputs(self, batch):
            self.raw_calls += 1
            if not torch.equal(batch["atomic_numbers"], self.atomic_numbers):
                raise ValueError("caller species differs")
            if bool((batch["edge_index"] > 1).any()):
                raise ValueError("caller edge is outside the graph")

    batch = _batch()
    predictor = make_predictor(
        _fixed_execution(monkeypatch, CheckedBound, compilation=compile_derivatives),
        batch,
        PotentialRequest(("energy", "forces")),
        compile_derivatives=compile_derivatives,
    )
    before = predictor._model.raw_calls
    predictor(batch)
    assert predictor._model.raw_calls == before + 1
    with pytest.raises(ValueError, match="caller species"):
        predictor({**batch, "atomic_numbers": batch["atomic_numbers"] + 1})
    with pytest.raises(ValueError, match="caller edge"):
        predictor({**batch, "edge_index": batch["edge_index"] + 2**32})
    assert predictor._model.raw_calls == before + 3
    with pytest.raises(TypeError, match="batch_ptr must be a tensor"):
        predictor({**batch, "batch_ptr": 0})
    with pytest.raises(ValueError, match="missing.*atomic_numbers"):
        predictor({name: value for name, value in batch.items() if name != "atomic_numbers"})
    assert predictor._model.raw_calls == before + 3


def test_rebind_validates_results_using_bound_pointer_with_trailing_empty_graph(monkeypatch):
    class TrailingEmptyBound(_FixedBound):
        def __init__(self, packs, batch):
            super().__init__(packs, batch)
            self.batch_ptr = torch.tensor([0, 2, 2], dtype=torch.int32)

        def _requires_optimized_rebind(self, batch):
            return not torch.equal(batch["atomic_numbers"], self.atomic_numbers)

        def _energy(self, inputs):
            return {"energy": torch.ones((inputs["batch_ptr"].shape[0] - 1, 1))}

    first = _batch()
    first.pop("batch_ptr")
    predictor = make_predictor(
        _fixed_execution(monkeypatch, TrailingEmptyBound), first, PotentialRequest(("energy",))
    )
    existing = predictor._active
    assert predictor(first)["energy"].shape == (2, 1)
    assert predictor({**first, "atomic_numbers": first["atomic_numbers"] + 1})["energy"].shape == (
        2,
        1,
    )
    assert predictor._active is not existing


@pytest.mark.parametrize("hook", ("prepare", "bind"))
@pytest.mark.parametrize("bad", (None, {}, nn.Identity()))
def test_invalid_owner_rejected(monkeypatch, hook, bad):
    if hook == "prepare":
        monkeypatch.setattr(_OptimizedModel, "_prepare_optimized_execution", lambda *a, **k: bad)
        with pytest.raises(TypeError, match="Module|ModelSpec"):
            _execution()
    else:
        execution = _execution()
        monkeypatch.setattr(_StaticOwner, "_bind_optimized_execution", lambda *a, **k: bad)
        with pytest.raises(TypeError, match="Module|ModelSpec"):
            make_predictor(
                execution, _batch(), PotentialRequest(("energy",)), auto_convert_inputs=True
            )


def test_binding_must_be_distinct(monkeypatch):
    execution = _execution()
    monkeypatch.setattr(_StaticOwner, "_bind_optimized_execution", lambda self, **k: self)
    with pytest.raises(TypeError, match="distinct|independent"):
        make_predictor(execution, _batch(), PotentialRequest(("energy",)), auto_convert_inputs=True)


@pytest.mark.parametrize("route", ("eager", "dynamo", "complete"))
def test_transform_before_geometry_derivative_parity_and_eager_guards(monkeypatch, route):
    monkeypatch.setattr(_StaticOwner, "compilation", route != "eager")
    execution = _execution()
    monkeypatch.setattr(
        runners,
        "create_compiled_runner",
        lambda model, preserve_setup_rng=False, **kw: torch.compile(
            model, backend="eager", dynamic=True, **kw
        ),
    )
    monkeypatch.setattr(compilation, "create_compiled_runner", lambda graph, **kw: graph)
    batch = _batch()
    indices = batch["edge_index"].clone()
    request = PotentialRequest(("energy", "forces"))
    predictor = make_predictor(
        execution, batch, request, compile_derivatives=route == "complete", auto_convert_inputs=True
    )
    # Transformation doubles edges, not coordinates or derivative target leaves.
    scale = execution._call_model.model.scale.detach()
    offset = execution._call_model.model.offset.detach()
    result = predictor(batch)
    torch.testing.assert_close(result["energy"], (scale * 4 + offset).reshape(1, 1))
    torch.testing.assert_close(
        result["forces"], scale * torch.tensor([[8.0, 0.0, 0.0], [-8.0, 0.0, 0.0]])
    )
    torch.testing.assert_close(batch["edge_index"], indices)
    assert batch["edge_index"].dtype == torch.int64
    assert predictor._model.checked_batches >= 2
    with pytest.raises(ValueError, match="raw edge"):
        predictor({**batch, "edge_index": indices + 2**32})
    with torch.no_grad():
        predictor._model.packs.model.scale.add_(1)
    with pytest.raises(RuntimeError, match="packed weights"):
        predictor.validate_state()


def test_bound_deepcopy_preserves_registered_operation_ownership():
    predictor = make_predictor(
        _execution(), _batch(), PotentialRequest(("energy",)), auto_convert_inputs=True
    )
    duplicate = copy.deepcopy(predictor._prepared_execution)
    assert duplicate._call_model is not predictor._model
    assert duplicate._operations["energy"].__self__ is duplicate._call_model


def test_independent_geometry_restriction_is_family_owned():
    batch = _batch()
    batch.pop("positions")
    batch["edge_vectors"] = torch.tensor([[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]])
    predictor = make_predictor(
        _execution(), batch, PotentialRequest(("energy", "forces")), auto_convert_inputs=True
    )
    predictor(batch)
    predictor._model.reject_independent = True
    with pytest.raises(ValueError, match="family requires positions"):
        predictor(batch)


@pytest.mark.parametrize("route", ("eager", "dynamo", "complete"))
def test_changed_graph_images_empty_graph_and_stress(monkeypatch, route):
    monkeypatch.setattr(_StaticOwner, "compilation", route != "eager")
    execution = _execution()
    monkeypatch.setattr(
        runners,
        "create_compiled_runner",
        lambda model, preserve_setup_rng=False, **kw: torch.compile(
            model, backend="eager", dynamic=True, **kw
        ),
    )
    monkeypatch.setattr(compilation, "create_compiled_runner", lambda graph, **kw: graph)
    batch = {
        **_batch(),
        "cell": torch.eye(3).reshape(1, 3, 3) * 3,
        "pbc": torch.ones(1, 3, dtype=torch.bool),
        "edge_shifts": torch.tensor([[1, 0, 0], [-1, 0, 0]], dtype=torch.int64),
    }
    request = PotentialRequest(("energy", "forces", "stress"))
    predictor = make_predictor(
        execution, batch, request, compile_derivatives=route == "complete", auto_convert_inputs=True
    )
    canonical = make_predictor(
        execution._call_model.model, batch, request, auto_convert_inputs=True
    )
    offset = execution._call_model.model.offset.detach()
    for count in (2, 4, 0, 2):
        live = dict(batch)
        live["edge_index"] = batch["edge_index"].repeat(1, 2)[:, :count].flip(1)
        live["edge_shifts"] = batch["edge_shifts"].repeat(2, 1)[:count].flip(0) * 2
        actual, reference = predictor(live), canonical(live)
        torch.testing.assert_close(actual["energy"], 2 * (reference["energy"] - offset) + offset)
        torch.testing.assert_close(actual["forces"], 2 * reference["forces"])
        torch.testing.assert_close(actual["stress"], 2 * reference["stress"])


def test_raw_guard_preserves_original_tensor_identity(monkeypatch):
    batch = _batch()
    seen = []
    original = _BoundOwner._validate_optimized_batch

    def validate(self, raw):
        seen.append(raw)
        original(self, raw)

    monkeypatch.setattr(_BoundOwner, "_validate_optimized_batch", validate)
    predictor = make_predictor(
        _execution(), batch, PotentialRequest(("energy",)), auto_convert_inputs=True
    )
    predictor(batch)
    assert len(seen) >= 2
    assert all(raw["atomic_numbers"] is batch["atomic_numbers"] for raw in seen)
    assert all(raw["edge_index"] is batch["edge_index"] for raw in seen)


@pytest.mark.parametrize(
    "hook", ("_validate_optimized_batch", "_validate_optimized_state", "_prepare_optimized_batch")
)
def test_hook_return_validation(monkeypatch, hook):
    monkeypatch.setattr(_BoundOwner, hook, lambda *args: 1)
    with pytest.raises(TypeError, match=hook):
        make_predictor(
            _execution(), _batch(), PotentialRequest(("energy",)), auto_convert_inputs=True
        )


def test_transform_cannot_hide_unregistered_closure_state(monkeypatch):
    tensor = torch.tensor(2.0)

    def hidden(self, batch):
        return {**batch, "positions": batch["positions"] * tensor}

    original = _StaticOwner._bind_optimized_execution

    def bind(self, **kwargs):
        bound = original(self, **kwargs)
        bound._prepare_optimized_batch = types.MethodType(hidden, bound)
        return bound

    monkeypatch.setattr(_StaticOwner, "_bind_optimized_execution", bind)
    with pytest.raises(TypeError, match="closes over"):
        make_predictor(
            _execution(), _batch(), PotentialRequest(("energy",)), auto_convert_inputs=True
        )


def test_static_compiled_predictor_releases_original_model(monkeypatch):
    monkeypatch.setattr(_StaticOwner, "compilation", True)
    monkeypatch.setattr(
        compilation,
        "create_compiled_runner",
        lambda model, preserve_setup_rng=False, **kw: torch.compile(
            model, backend="eager", dynamic=True, **kw
        ),
    )
    batch = _batch()

    def prepare(snapshot, *, example_inputs):
        return _BoundOwner(_StaticOwner(snapshot), batch)

    monkeypatch.setattr(_OptimizedModel, "_prepare_optimized_execution", prepare)
    source = _OptimizedModel().eval()
    source_ref = weakref.ref(source)
    execution = prepare_execution(source, mode="optimized")
    predictor = make_predictor(
        execution,
        batch,
        PotentialRequest(("energy", "forces")),
        compile_derivatives=True,
        auto_convert_inputs=True,
    )

    assert execution._canonical_model is source
    expected = predictor(batch)
    del source, execution
    assert source_ref() is None
    torch.testing.assert_close(predictor(batch), expected)


def test_failed_static_setup_preserves_source_and_rng(monkeypatch):
    source = _OptimizedModel().eval()
    expected = source.scale.detach().clone()
    rng = torch.random.get_rng_state().clone()

    def fail(snapshot, *, example_inputs):
        snapshot.scale.add_(10)
        torch.rand(1)
        raise ValueError("packing failed")

    monkeypatch.setattr(_OptimizedModel, "_prepare_optimized_execution", fail)
    with pytest.raises(ValueError, match="packing failed"):
        prepare_execution(source, mode="optimized", state="specialized")
    torch.testing.assert_close(source.scale, expected)
    torch.testing.assert_close(torch.random.get_rng_state(), rng)


def test_canonical_does_not_invoke_optimized_hooks(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("canonical invoked an optimized hook")

    monkeypatch.setattr(_OptimizedModel, "_prepare_optimized_execution", forbidden)
    monkeypatch.setattr(_OptimizedModel, "_prepare_optimized_batch", forbidden, raising=False)
    monkeypatch.setattr(
        runners,
        "create_compiled_runner",
        lambda model, preserve_setup_rng=False, **kw: torch.compile(
            model, backend="eager", dynamic=True, **kw
        ),
    )
    execution = prepare_execution(_OptimizedModel(), state="specialized")
    predictor = make_predictor(
        execution, _batch(), PotentialRequest(("energy",)), auto_convert_inputs=True
    )
    predictor(_batch())


def test_optimized_owner_cannot_broaden_native_derivative_support(monkeypatch):
    native_support = _OptimizedModel().canonical_derivatives
    monkeypatch.setattr(
        _OptimizedModel,
        "canonical_derivatives",
        property(
            lambda self: replace(
                native_support, input_adjoints=False, force_stress_parameter_gradients=False
            )
        ),
    )
    original = _StaticOwner.__init__

    def overclaim(self, model):
        original(self, model)
        self.canonical_derivatives = native_support

    monkeypatch.setattr(_StaticOwner, "__init__", overclaim)
    execution = _execution()
    assert not execution.report.derivatives.input_adjoints
    with pytest.raises(ValueError, match="input derivatives"):
        make_predictor(
            execution, _batch(), PotentialRequest(("energy", "forces")), auto_convert_inputs=True
        )


def test_custom_compiled_calculation_explicitly_audits_optimized_state(monkeypatch):
    monkeypatch.setattr(_StaticOwner, "compilation", True)
    monkeypatch.setattr(compilation, "create_compiled_runner", lambda graph, **kw: graph)
    predictor = make_predictor(
        _execution(), _batch(), PotentialRequest(("energy",)), auto_convert_inputs=True
    )

    class Calculation(nn.Module):
        def __init__(self, prepared):
            super().__init__()
            self.model = prepared._call_model
            self.execution = _specialized_execution_for_compilation(prepared)

        def forward(self, inputs):
            return self.execution(inputs)

    inputs, _ = coo_geometry(_batch())
    calculation = Calculation(predictor._prepared_execution)
    compiled = compilation.compile_calculation(calculation, inputs, fullgraph=True)
    compiled(inputs)
    with torch.no_grad():
        predictor._model.packs.model.scale.add_(1)
    with pytest.raises(RuntimeError, match="packed weights changed"):
        compiled.validate_state()
