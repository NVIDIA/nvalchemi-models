# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Flat optimized guards retain recursive-state and lifecycle semantics."""

from __future__ import annotations

import copy
import gc
import importlib
import sys
import weakref

import pytest
import torch
from torch import nn

import nvalchemi_models.execution as execution_module
from nvalchemi_models.execution import (
    _specialized_execution_for_compilation,
    _state_signature,
    _state_versions,
)
from nvalchemi_models.potentials import PotentialRequest
from nvalchemi_models.runners import make_predictor
from tests.contracts.test_optimized_execution import _batch, _BoundOwner, _execution


def _guard(model, **kwargs):
    name = "nvalchemi_models._runtime.state_guard"
    assert importlib.util.find_spec(name) is not None, "flat state guard is not implemented"
    return importlib.import_module(name)._PreparedStateGuard(model, **kwargs)


def _tree():
    root = nn.Module()
    child = nn.Module()
    child.register_parameter("weight", nn.Parameter(torch.arange(8.0)[:6].reshape(2, 3), False))
    child.register_buffer("offset", torch.ones(2, 3), persistent=False)
    root.first = child
    root.second = nn.Module()
    root.alias = child
    root.register_buffer("shared", child.offset)
    root.register_buffer("other", torch.zeros(2, 3))
    return root.eval()


def test_metadata_only_guard_accepts_unversioned_buffers_and_live_value_updates():
    root = _tree()
    with torch.inference_mode():
        root.register_buffer("unversioned", torch.ones(3))
    guard = _guard(root, check_versions=False)
    assert guard.metadata_matches(root)
    root.first.weight.add_(1)
    with torch.inference_mode():
        root.unversioned.add_(1)
    assert guard.metadata_matches(root)
    root.unversioned = torch.ones(3)
    assert not guard.metadata_matches(root)


@pytest.mark.parametrize("method", ("versions_match", "matches"))
def test_metadata_only_guard_cannot_silently_certify_versions(method):
    root = _tree()
    guard = _guard(root, check_versions=False)
    with pytest.raises(ValueError, match="check_versions=True"):
        getattr(guard, method)(root)


def test_metadata_only_custom_traversal_fallback_never_reads_versions():
    class Custom(nn.Module):
        def named_buffers(self, *args, **kwargs):
            return super().named_buffers(*args, **kwargs)

    root = Custom()
    with torch.inference_mode():
        root.register_buffer("buffer", torch.ones(3))
    guard = _guard(root, check_versions=False)
    assert guard.metadata_matches(root)
    root.buffer = torch.ones(3)
    assert not guard.metadata_matches(root)


def test_unchanged_plain_registries_do_not_rebuild_registration_tuples(monkeypatch):
    root = _tree()
    guard = _guard(root, check_storage=True)

    def fail(*args):
        raise AssertionError("unchanged registry was enumerated again")

    monkeypatch.setattr("nvalchemi_models._runtime.state_guard._entries", fail)
    assert guard.metadata_matches(root)
    assert guard.versions_match(root)
    assert guard.matches(root)
    assert guard.storage_matches(root)


def test_registry_change_is_checked_even_when_tensor_versions_are_unchanged():
    root = _tree()
    guard = _guard(root)
    root.first._buffers["offset"] = torch.ones(2, 3)
    assert not guard.metadata_matches(root)
    assert not guard.versions_match(root)


def test_registry_none_slot_changes_remain_allowed():
    root = _tree()
    guard = _guard(root)
    root.first._buffers["unused"] = None
    assert guard.matches(root)
    del root.first._buffers["unused"]
    assert guard.matches(root)


def test_raising_optional_dict_version_uses_reference_registration_checks(monkeypatch):
    def unsupported(registry):
        raise RuntimeError("optional dict version API is unavailable")

    monkeypatch.setattr(torch._C._dynamo.guards, "dict_version", unsupported)
    root = _tree()
    guard = _guard(root)
    assert guard.matches(root)
    root.first.offset = root.first.offset.clone()
    assert not guard.matches(root)


def test_later_dict_version_failure_still_checks_registration_identity():
    root = _tree()
    guard = _guard(root)

    def unsupported(registry):
        raise RuntimeError("optional dict version API is unavailable")

    guard._dict_version = unsupported
    assert guard.matches(root)
    root.first.offset = root.first.offset.clone()
    assert not guard.matches(root)


def _change(root, change):
    if change == "value":
        root.first.weight.add_(1)
    elif change == "child_mode":
        root.first.train()
    elif change == "root_mode":
        root.train()
    elif change == "parameter_identity":
        root.first.weight = nn.Parameter(root.first.weight.clone(), False)
    elif change == "buffer_identity":
        root.first.offset = root.first.offset.clone()
    elif change == "child_identity":
        root.first = copy.deepcopy(root.first)
    elif change == "child_added":
        root.third = nn.Module()
    elif change == "child_deleted":
        del root.second
    elif change == "child_alias_repointed":
        root.alias = root.second
    elif change == "tensor_alias_repointed":
        root.shared = root.other
    elif change == "child_order":
        root._modules = dict(reversed(tuple(root._modules.items())))
    elif change == "buffer_order":
        root._buffers = dict(reversed(tuple(root._buffers.items())))
    elif change == "parameter_added":
        root.first.register_parameter("extra", nn.Parameter(torch.ones(1), False))
    elif change == "buffer_deleted":
        del root.other
    elif change == "shape":
        root.first.weight.data = root.first.weight.data.reshape(3, 2)
    elif change == "stride":
        root.first.weight.data = root.first.weight.data.t().contiguous().t()
    elif change == "dtype":
        root.first.weight.data = root.first.weight.data.double()
    elif change == "requires_grad":
        root.first.weight.requires_grad_(True)
    elif change == "same_registries":
        root._modules = dict(root._modules)
        root.first._parameters = dict(root.first._parameters)
        root._buffers = dict(root._buffers)
    elif change == "none_entries":
        root.add_module("absent", None)
        root.register_parameter("missing_parameter", None)
        root.register_buffer("missing_buffer", None)
    elif change == "storage_only":
        weight = root.first.weight
        weight.data = torch.empty(0, dtype=weight.dtype, device=weight.device).set_(
            weight.untyped_storage().clone(),
            weight.storage_offset(),
            weight.shape,
            weight.stride(),
        )
    elif change == "storage_offset":
        root.first.weight.data = root.first.weight.as_strided((2, 3), (3, 1), 1)
    elif change == "storage_size":
        root.first.weight.untyped_storage().resize_(40)
    else:
        raise AssertionError(change)


@pytest.mark.parametrize(
    "change",
    (
        "value",
        "child_mode",
        "root_mode",
        "parameter_identity",
        "buffer_identity",
        "child_identity",
        "child_added",
        "child_deleted",
        "child_alias_repointed",
        "tensor_alias_repointed",
        "child_order",
        "buffer_order",
        "parameter_added",
        "buffer_deleted",
        "shape",
        "stride",
        "dtype",
        "requires_grad",
        "same_registries",
        "none_entries",
        "storage_only",
        "storage_offset",
        "storage_size",
    ),
)
def test_flat_guard_matches_existing_recursive_contract(change):
    root = _tree()
    guard = _guard(root)
    signature, versions = _state_signature(root), _state_versions(root)
    assert guard.metadata_matches(root) and guard.versions_match(root) and guard.matches(root)
    _change(root, change)
    metadata_matches = _state_signature(root) == signature
    versions_match = _state_versions(root) == versions
    assert guard.metadata_matches(root) == metadata_matches
    # Combined checks must preserve the original metadata + version contract.
    assert guard.matches(root) == (metadata_matches and versions_match)


def test_pointer_guard_detects_storage_without_version_change():
    root = _tree()
    guard = _guard(root, check_storage=True)
    _change(root, "storage_only")
    assert not guard.metadata_matches(root)
    assert not guard.matches(root)


@pytest.mark.parametrize("fallback", (False, True))
@pytest.mark.parametrize("change", ("storage_only", "storage_offset", "storage_size"))
def test_latest_storage_metadata_is_guarded_on_native_and_fallback_paths(fallback, change):
    root = _tree()
    if fallback:

        class Custom(nn.Module):
            def named_buffers(self, *args, **kwargs):
                return super().named_buffers(*args, **kwargs)

        root.__class__ = Custom
    guard = _guard(root)
    signature = _state_signature(root)
    _change(root, change)
    assert _state_signature(root) != signature
    assert not guard.metadata_matches(root)
    assert not guard.matches(root)


def _storage_matches(guard, model):
    method = getattr(guard, "storage_matches", None)
    assert callable(method), "storage-only guard is not implemented"
    return method(model)


@pytest.mark.parametrize(
    "change",
    (
        "storage_only",
        "parameter_identity",
        "child_alias_repointed",
        "tensor_alias_repointed",
        "child_order",
    ),
)
def test_storage_only_guard_rejects_pointer_or_registration_changes(change):
    root = _tree()
    guard = _guard(root, check_storage=True)
    assert _storage_matches(guard, root)
    assert not _storage_matches(guard, copy.deepcopy(root))
    _change(root, change)
    assert not _storage_matches(guard, root)


def test_storage_only_guard_requires_pointer_snapshot():
    root = _tree()
    with pytest.raises(ValueError, match="check_storage=True"):
        _storage_matches(_guard(root), root)


@pytest.mark.parametrize("fallback", (False, True))
def test_storage_only_guard_does_not_repeat_metadata_or_version_checks(monkeypatch, fallback):
    root = _tree()
    if fallback:

        class Custom(nn.Module):
            def named_buffers(self, *args, **kwargs):
                return super().named_buffers(*args, **kwargs)

        root.__class__ = Custom
    guard = _guard(root, check_storage=True)
    _change(root, "value")
    _change(root, "shape")
    assert not guard.matches(root)

    def fail(*args):
        raise AssertionError("storage-only check must not repeat metadata/versions")

    module = importlib.import_module("nvalchemi_models._runtime.state_guard")
    monkeypatch.setattr(module, "_metadata", fail)
    monkeypatch.setattr(module, "_recursive_versions", fail)
    assert _storage_matches(guard, root)


@pytest.mark.parametrize("initial_override", (False, True))
def test_storage_only_guard_retains_traversal_fallback(monkeypatch, initial_override):
    class Custom(nn.Module):
        def named_buffers(self, *args, **kwargs):
            return super().named_buffers(*args, **kwargs)

    root = _tree()
    if initial_override:
        root.__class__ = Custom
    guard = _guard(root, check_storage=True)
    assert _storage_matches(guard, root)
    original = root.named_buffers
    monkeypatch.setattr(root, "named_buffers", lambda *a, **k: iter(tuple(original(*a, **k))[:-1]))
    assert not _storage_matches(guard, root)


def test_owner_attached_guard_does_not_delay_owner_release_until_gc():
    enabled = gc.isenabled()
    gc.disable()
    try:
        root = _tree()
        root.guard = _guard(root)
        owner = weakref.ref(root)
        child = weakref.ref(root.first)
        del root
        assert owner() is None
        assert child() is None
    finally:
        if enabled:
            gc.enable()
        gc.collect()


def test_guard_is_bound_to_owner_and_checks_each_call():
    root = _tree()
    guard = _guard(root)
    assert not guard.matches(copy.deepcopy(root))
    assert guard.matches(root)
    root.first.weight.add_(1)
    assert not guard.versions_match(root)
    assert not guard.matches(root)


def test_standard_guard_does_not_reenter_named_traversal():
    root = _tree()
    guard = _guard(root)
    traversals = {
        getattr(nn.Module, name).__code__
        for name in ("named_modules", "named_parameters", "named_buffers")
    }
    calls = []

    def profile(frame, event, arg):
        if event == "call" and frame.f_code in traversals:
            calls.append(frame.f_code.co_name)

    previous = sys.getprofile()
    try:
        sys.setprofile(profile)
        assert guard.metadata_matches(root)
        assert guard.versions_match(root)
        assert guard.matches(root)
    finally:
        sys.setprofile(previous)
    assert calls == []


@pytest.mark.parametrize("method", ("named_modules", "named_parameters", "named_buffers"))
def test_overridden_traversal_preserves_fallback(method):
    root = _tree()
    original = getattr(nn.Module, method)

    class Custom(nn.Module):
        calls = 0

    def custom(self, *args, **kwargs):
        self.calls += 1
        return original(self, *args, **kwargs)

    setattr(Custom, method, custom)
    root.first.__class__ = Custom
    guard = _guard(root)
    before = root.first.calls
    assert guard.matches(root)
    # Parameter/buffer traversal overrides only apply at a traversal root.
    if method == "named_modules":
        assert root.first.calls > before
    root.__class__ = Custom
    guard = _guard(root)
    before = root.calls
    assert guard.matches(root)
    assert root.calls > before


@pytest.mark.parametrize("method", ("named_modules", "named_parameters", "named_buffers"))
@pytest.mark.parametrize("location", ("instance", "class"))
def test_later_traversal_override_preserves_legacy_semantics(monkeypatch, method, location):
    class Custom(nn.Module):
        pass

    root = _tree()
    root.__class__ = Custom
    original = getattr(nn.Module, method)
    guard = _guard(root)
    signature, versions = _state_signature(root), _state_versions(root)

    def altered(self, *args, **kwargs):
        return iter(tuple(original(self, *args, **kwargs))[:-1])

    if location == "instance":
        monkeypatch.setattr(root, method, altered.__get__(root))
    else:
        monkeypatch.setattr(Custom, method, altered)
    assert _state_signature(root) != signature or _state_versions(root) != versions
    assert not guard.matches(root)


def test_hidden_child_traversal_override_remains_on_legacy_fallback(monkeypatch):
    class Hidden(nn.Module):
        def named_modules(self, *args, **kwargs):
            return iter(())

    root = _tree()
    root.first.__class__ = Hidden
    guard = _guard(root)
    root.first.weight.add_(1)
    # Legacy traversal excludes this entire child, even its own module record.
    assert guard.matches(root)
    monkeypatch.setattr(Hidden, "named_modules", nn.Module.named_modules)
    assert not guard.matches(root)


def test_optimized_execution_uses_flat_guards_and_preserves_family_order(monkeypatch):
    predictor = make_predictor(
        _execution(), _batch(), PotentialRequest(("energy",)), auto_convert_inputs=True
    )
    execution = predictor._prepared_execution
    assert getattr(execution, "_flat_guard", None) is not None

    def fail(*args, **kwargs):
        raise AssertionError("recursive generic guard on optimized eager path")

    monkeypatch.setattr(execution_module, "_state_signature", fail)
    monkeypatch.setattr(execution_module, "_state_versions", fail)
    execution._validate_current_state()
    execution._call_model.packs.model.scale.add_(1)
    with pytest.raises(RuntimeError, match="packed weights changed"):
        execution._validate_current_state()


def test_generic_versions_detect_family_validator_mutation_in_same_invocation(monkeypatch):
    predictor = make_predictor(
        _execution(), _batch(), PotentialRequest(("energy",)), auto_convert_inputs=True
    )

    def mutate(self):
        self.packs.model.offset.add_(1)

    monkeypatch.setattr(_BoundOwner, "_validate_optimized_state", mutate)
    with pytest.raises(RuntimeError, match="specialized execution values"):
        predictor._prepared_execution._validate_current_state()


def test_generic_metadata_rejects_before_family_validator(monkeypatch):
    predictor = make_predictor(
        _execution(), _batch(), PotentialRequest(("energy",)), auto_convert_inputs=True
    )

    def fail(self):
        raise AssertionError("family guard must not run on structurally stale state")

    monkeypatch.setattr(_BoundOwner, "_validate_optimized_state", fail)
    predictor._model.train()
    with pytest.raises(RuntimeError, match="specialized execution state"):
        predictor._prepared_execution._validate_current_state()


def test_tracing_retains_legacy_compiler_visible_metadata(monkeypatch):
    predictor = make_predictor(
        _execution(), _batch(), PotentialRequest(("energy",)), auto_convert_inputs=True
    )
    execution = predictor._prepared_execution
    assert execution._flat_guard is not None
    calls = []

    def signature(model):
        calls.append(model)
        return _state_signature(model)

    def fail(*args):
        raise AssertionError("flat eager guard must not run during tracing")

    monkeypatch.setattr(execution_module, "skip_eager_validation", lambda: True)
    monkeypatch.setattr(execution_module, "_state_signature", signature)
    monkeypatch.setattr(type(execution._flat_guard), "metadata_matches", fail)
    execution._validate_current_state()
    assert calls == [execution._call_model]


def test_flat_guard_deepcopy_rebases_and_compiler_association_shares_owner(monkeypatch):
    monkeypatch.setattr(_BoundOwner, "_validate_optimized_state", None)
    predictor = make_predictor(
        _execution(), _batch(), PotentialRequest(("energy",)), auto_convert_inputs=True
    )
    execution = predictor._prepared_execution
    assert getattr(execution, "_flat_guard", None) is not None
    associated = _specialized_execution_for_compilation(execution)
    assert associated._flat_guard is execution._flat_guard
    duplicate = copy.deepcopy(execution)
    assert duplicate._flat_guard is not execution._flat_guard
    duplicate._validate_current_state()
    duplicate._call_model.packs.model.offset.add_(1)
    with pytest.raises(RuntimeError, match="specialized execution values"):
        duplicate._validate_current_state()
    execution._validate_current_state()
