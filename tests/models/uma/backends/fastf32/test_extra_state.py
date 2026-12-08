# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0
"""Family checks complement shared registration guards without walking modules."""

from __future__ import annotations

import copy
from types import MethodType, SimpleNamespace

import pytest
import torch
from torch import nn

from nvalchemi_models._kernels.fastf32.linear.plan import _TensorGuard
from nvalchemi_models.models.uma._backends.fastf32.ownership import (
    OptimizedOwner,
    RegisteredPlans,
)
from nvalchemi_models.potentials import PotentialRequest
from nvalchemi_models.runners import make_predictor
from tests.models.uma.backends.fastf32 import test_activation as activation_tests


class _Owner(OptimizedOwner):
    def __init__(self):
        super().__init__()
        self.model = nn.Module()
        self.model.register_parameter(
            "weight", nn.Parameter(torch.arange(6.0).reshape(2, 3).clone(), requires_grad=False)
        )
        self.model.register_buffer("unplanned", torch.arange(6.0))
        self.runtime = SimpleNamespace(
            guard=_TensorGuard.capture("weight_view", self.model.weight.T),
            record=SimpleNamespace(),
        )
        self.plans = RegisteredPlans(
            self.runtime, registered=(*self.model.parameters(), *self.model.buffers())
        )
        self.eval()
        self._snapshot_state()


@pytest.fixture
def fake_backend(monkeypatch):
    return activation_tests.fake_backend.__wrapped__(monkeypatch)


def test_extra_guard_does_not_walk_registered_state(monkeypatch):
    owner = _Owner()

    def forbidden(*args, **kwargs):
        pytest.fail("family-extra validation repeated registered-state traversal")

    for name in (
        "modules",
        "parameters",
        "buffers",
        "named_modules",
        "named_parameters",
        "named_buffers",
    ):
        monkeypatch.setattr(owner, name, forbidden)
    assert owner._validate_optimized_extra_state() is None


@pytest.mark.parametrize("change", ("storage_impl", "tensor_impl"))
def test_extra_guard_checks_identity_beyond_equal_data_pointer(change):
    owner = _Owner()
    value = owner.model.unplanned
    before = (value.data_ptr(), value._version, value._cdata, value.untyped_storage()._cdata)
    if change == "storage_impl":
        value.data = torch.from_numpy(value.numpy())
        assert value.untyped_storage()._cdata != before[3]
    else:
        torch.utils.swap_tensors(value, value.detach())
        assert value._cdata != before[2]
    assert (value.data_ptr(), value._version) == before[:2]
    with pytest.raises(RuntimeError, match="changed"):
        owner._validate_optimized_extra_state()


def test_extra_guard_rejects_opaque_plan_replacement():
    owner = _Owner()
    owner.runtime.record = SimpleNamespace()
    with pytest.raises(RuntimeError, match="plan identity"):
        owner._validate_optimized_extra_state()


def test_extra_guard_keeps_real_root_view_checks_after_deepcopy():
    original = _Owner()
    owner = copy.deepcopy(original)
    assert owner.runtime.guard.root is owner.model.weight
    assert owner.runtime.guard.source is not original.runtime.guard.source
    owner._validate_optimized_extra_state()
    torch.autograd.graph.increment_version(owner.model.weight)
    with pytest.raises(RuntimeError, match="modified"):
        owner._validate_optimized_extra_state()
    original._validate_optimized_extra_state()


@pytest.mark.parametrize("hook", ("_validate_optimized_state", "_validate_optimized_extra_state"))
def test_both_guard_entrypoints_reject_cuda_autocast(monkeypatch, hook):
    owner = _Owner()
    monkeypatch.setattr(torch, "is_autocast_enabled", lambda device: device == "cuda")
    with pytest.raises(RuntimeError, match="autocast"):
        getattr(owner, hook)()


@pytest.mark.parametrize("bound", (False, True))
@pytest.mark.parametrize("receiver", ("backbone", "energy_readout"))
@pytest.mark.parametrize("hook", ("_validate_optimized_state", "_validate_optimized_extra_state"))
def test_static_and_bound_dispatch_are_guarded(fake_backend, bound, receiver, hook):
    execution = activation_tests._execution(activation_tests._model().eval())
    owner = (activation_tests._bound(execution) if bound else execution)._call_model
    getattr(owner.model, receiver)._fastf32_backend = object()
    with pytest.raises(RuntimeError, match="dispatch changed"):
        getattr(owner, hook)()


@pytest.mark.parametrize("bound", (False, True))
def test_standalone_dispatch_invokes_family_extra_once(fake_backend, monkeypatch, bound):
    execution = activation_tests._execution(activation_tests._model().eval())
    owner = (activation_tests._bound(execution) if bound else execution)._call_model
    original = OptimizedOwner._validate_optimized_extra_state
    calls = []

    def counted(self):
        calls.append(self)
        return original(self)

    monkeypatch.setattr(OptimizedOwner, "_validate_optimized_extra_state", counted)
    assert owner._validate_optimized_state() is None
    assert calls == [owner]


@pytest.mark.parametrize("change", ("mode", "trainability", "identity", "version", "inventory"))
def test_standalone_guard_retains_registered_state_checks(change):
    owner = _Owner()
    if change == "mode":
        owner.model.train()
    elif change == "trainability":
        owner.model.weight.requires_grad_()
    elif change == "identity":
        owner.model.unplanned = owner.model.unplanned.clone()
    elif change == "version":
        owner.model.unplanned.add_(1)
    else:
        owner.model.register_buffer("added", torch.zeros(1))
    with pytest.raises(RuntimeError, match="evaluation|frozen|changed"):
        owner._validate_optimized_state()


@pytest.fixture(params=(False, True), ids=("static", "bound"))
def prepared(fake_backend, request):
    execution = activation_tests._execution(activation_tests._model().eval())
    return activation_tests._bound(execution) if request.param else execution


@pytest.mark.parametrize("change", (None, "metadata", "version_in_extra"))
def test_common_diagnostic_guard_orders_metadata_extra_and_versions(prepared, monkeypatch, change):
    owner = prepared._call_model
    flat_guard = prepared._flat_guard
    calls = []
    original_extra = owner._validate_optimized_extra_state
    original_metadata = flat_guard.metadata_matches
    original_versions = flat_guard.versions_match

    def metadata(model):
        calls.append("metadata")
        return original_metadata(model)

    def extra(self):
        calls.append("extra")
        original_extra()
        if change == "version_in_extra":
            self.model._default_charge.add_(1)

    def versions(model):
        calls.append("versions")
        return original_versions(model)

    def forbidden_full(self):
        pytest.fail("shared extra-state path called the standalone full guard")

    monkeypatch.setattr(flat_guard, "metadata_matches", metadata)
    monkeypatch.setattr(flat_guard, "versions_match", versions)
    monkeypatch.setattr(owner, "_validate_optimized_extra_state", MethodType(extra, owner))
    monkeypatch.setattr(owner, "_validate_optimized_state", MethodType(forbidden_full, owner))
    if change == "metadata":
        owner.model.train()
        with pytest.raises(RuntimeError, match="specialized execution state"):
            prepared._validate_current_state()
        assert calls == ["metadata"]
    else:
        if change == "version_in_extra":
            with pytest.raises(RuntimeError, match="specialized execution values"):
                prepared._validate_current_state()
        else:
            assert prepared._validate_current_state() is None
        assert calls == ["metadata", "extra", "versions"]


@pytest.mark.parametrize("flat", (False, True))
@pytest.mark.parametrize("in_extra", (False, True))
def test_explicit_audit_rejects_data_rebinding_without_version_change(
    prepared, monkeypatch, flat, in_extra
):
    owner = prepared._call_model
    value = owner.model._default_charge
    original_extra = owner._validate_optimized_extra_state
    before = (value.data_ptr(), value._version, value.untyped_storage()._cdata)

    def rebind_storage():
        value.data = torch.from_numpy(value.numpy())
        assert (value.data_ptr(), value._version) == before[:2]
        assert value.untyped_storage()._cdata != before[2]

    def extra(self):
        rebind_storage()
        original_extra()

    if not flat:
        prepared._flat_guard = None
    if in_extra:
        monkeypatch.setattr(owner, "_validate_optimized_extra_state", MethodType(extra, owner))
    else:
        rebind_storage()
    with pytest.raises(
        RuntimeError, match="captured tensor .* changed|specialized execution state changed"
    ):
        prepared.validate_state()


def test_explicit_audit_deepcopy_rebases_owner_without_repacking(prepared, fake_backend):
    preparation_calls = tuple(fake_backend)
    duplicate = copy.deepcopy(prepared)
    assert tuple(fake_backend) == preparation_calls
    assert duplicate._call_model is not prepared._call_model
    assert duplicate._flat_guard is not prepared._flat_guard
    duplicate.validate_state()
    duplicate._call_model._validate_optimized_state()

    prepared._call_model.model._default_charge.add_(1)
    with pytest.raises(RuntimeError, match="captured tensor .*_default_charge changed"):
        prepared.validate_state()
    duplicate.validate_state()
    duplicate._call_model._validate_optimized_state()

    duplicate._call_model.model._default_charge.data = (
        duplicate._call_model.model._default_charge.clone()
    )
    with pytest.raises(RuntimeError, match="specialized execution state changed"):
        duplicate.validate_state()
    with pytest.raises(RuntimeError, match="captured tensor .* changed"):
        duplicate._call_model._validate_optimized_state()


@pytest.fixture
def host_compiler(monkeypatch):
    return activation_tests.host_compiler.__wrapped__(monkeypatch)


@pytest.mark.parametrize("compile_derivatives", (False, True))
def test_repeated_predictions_skip_static_audits_but_explicit_audit_detects_mutation(
    fake_backend, host_compiler, monkeypatch, compile_derivatives
):
    import nvalchemi_models.execution as execution_module
    from nvalchemi_models._kernels.fastf32.linear import _validation
    from nvalchemi_models.models.uma._backends.fastf32 import ownership

    source = activation_tests._model().eval().requires_grad_(False)
    batch = activation_tests._batch()
    predictor = make_predictor(
        activation_tests._execution(source),
        batch,
        PotentialRequest(("energy", "forces")),
        compile_derivatives=compile_derivatives,
    )
    runner = activation_tests._active_runner(predictor)
    owner = runner._model
    frames = (activation_tests._batch(delta=0.03), activation_tests._batch(edges="partial"))
    references = []
    for frame in frames:
        reference = {name: value.clone() for name, value in frame.items()}
        positions = reference["positions"].requires_grad_()
        expected = activation_tests._evaluate(source, reference)
        expected["forces"] = -torch.autograd.grad(expected["energy"].sum(), positions)[0]
        references.append(expected)
        # Finish lazy compilation before forbidding static work on repeated calls.
        predictor(frame)

    static_tensor_ids = {id(entry[1]) for entry in owner._tensor_state}
    binding_metadata = _validation._parameter_binding_metadata

    def forbidden(*args, **kwargs):
        pytest.fail("normal prepared prediction repeated a static state or plan audit")

    def dynamic_metadata_only(tensor):
        if id(tensor) in static_tensor_ids:
            forbidden()
        return binding_metadata(tensor)

    with monkeypatch.context() as checks:
        for name in ("_state_signature", "_state_versions"):
            checks.setattr(execution_module, name, forbidden)
        for name in ("metadata_matches", "versions_match"):
            checks.setattr(type(runner._prepared_execution._flat_guard), name, forbidden)
        for name in ("_validate_optimized_state", "_validate_optimized_extra_state"):
            checks.setattr(OptimizedOwner, name, forbidden)
        for name in (
            "modules",
            "parameters",
            "buffers",
            "named_modules",
            "named_parameters",
            "named_buffers",
        ):
            checks.setattr(OptimizedOwner, name, forbidden)
        checks.setattr(ownership, "plan_objects", forbidden)
        checks.setattr(ownership.PlanIdentityGuard, "check", forbidden)
        checks.setattr(_validation, "_parameter_binding_metadata", dynamic_metadata_only)
        checks.setattr(_TensorGuard, "check", forbidden)
        for _ in range(2):
            for frame, expected in zip(frames, references, strict=True):
                actual = predictor(frame)
                for name in ("energy", "forces"):
                    assert not actual[name].requires_grad
                    torch.testing.assert_close(actual[name], expected[name], atol=3e-5, rtol=3e-5)
                assert activation_tests._active_runner(predictor) is runner
        for field in ("charge", "spin"):
            invalid = dict(batch, **{field: torch.tensor([0.25, 1.0])})
            with pytest.raises((ValueError, RuntimeError), match="integral|range"):
                predictor(invalid)
        invalid_edges = batch["edge_index"].to(torch.int64)
        invalid_edges[0, 0] = 2**32 + 1
        with pytest.raises((ValueError, RuntimeError), match="indices|range"):
            predictor(dict(batch, edge_index=invalid_edges))

    assert predictor.validate_state() is None
    owner.model._default_charge.add_(1)
    with pytest.raises(RuntimeError, match="changed|modified"):
        predictor.validate_state()
