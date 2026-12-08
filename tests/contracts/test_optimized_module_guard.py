# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Optional module-topology acceleration must preserve the reference checker."""

import gc
from copy import deepcopy
from weakref import ref

import pytest
import torch
from torch import nn

from nvalchemi_models._runtime.state_guard import _PreparedStateGuard


def _model():
    model = nn.Sequential(nn.Linear(3, 3), nn.Linear(3, 3))
    model.register_buffer("extra", torch.ones(2))
    return model


def _guards(model):
    accelerated = _PreparedStateGuard(model, check_storage=True)
    native = getattr(accelerated, "_native_module_guard", None)
    assert native is not None, "ordinary module topology must select native acceleration"
    assert native.check(modes=True)
    reference = _PreparedStateGuard(model, check_storage=True)
    reference._native_module_guard = None
    return accelerated, reference


@pytest.mark.parametrize(
    "mutation",
    [
        "unchanged",
        "mode",
        "child",
        "parameter",
        "buffer",
        "alias",
        "tensor_alias",
        "none_slot",
        "equivalent_registry",
        "registry_order",
        "value",
        "storage",
        "dtype",
        "instance_traversal",
        "class_traversal",
        "class_observer",
        "training_descriptor",
    ],
)
def test_native_topology_matches_reference_after_mutations(mutation, monkeypatch):
    model = _model()
    accelerated, reference = _guards(model)
    if mutation == "mode":
        model[0].training = False
    elif mutation == "child":
        model[0] = nn.Linear(3, 3)
    elif mutation == "parameter":
        model[0].weight = nn.Parameter(model[0].weight.detach().clone())
    elif mutation == "buffer":
        model.extra = model.extra.clone()
    elif mutation == "alias":
        model.add_module("alias", model[0])
    elif mutation == "tensor_alias":
        model.register_buffer("alias", model.extra)
    elif mutation == "none_slot":
        model.register_buffer("absent", None)
    elif mutation == "equivalent_registry":
        model._modules = dict(model._modules)
    elif mutation == "registry_order":
        model._modules = dict(reversed(list(model._modules.items())))
    elif mutation == "value":
        model.extra.add_(1)
    elif mutation == "storage":
        model.extra.data = model.extra.clone()
    elif mutation == "dtype":
        model.extra.data = model.extra.double()
    elif mutation == "instance_traversal":
        model.named_buffers = lambda **kwargs: iter(())
    elif mutation == "class_traversal":
        monkeypatch.setattr(nn.Sequential, "named_buffers", lambda self, **kwargs: iter(()))
    elif mutation == "class_observer":
        original = nn.Module.__getattribute__
        monkeypatch.setattr(
            nn.Sequential, "__getattribute__", lambda self, name: original(self, name)
        )
    elif mutation == "training_descriptor":
        monkeypatch.setattr(nn.Sequential, "training", property(lambda self: False), raising=False)
    for method in ("metadata_matches", "versions_match", "storage_matches", "matches"):
        assert getattr(accelerated, method)(model) == getattr(reference, method)(model)


def test_positive_native_topology_does_not_walk_python_modules(monkeypatch):
    model = _model()
    guard, _ = _guards(model)

    def unexpected(*args, **kwargs):
        raise AssertionError("positive native topology unexpectedly walked Python modules")

    monkeypatch.setattr(guard, "_standard_traversal", unexpected)
    monkeypatch.setattr(guard, "_topology_matches", unexpected)
    monkeypatch.setattr("nvalchemi_models._runtime.module_guard._class_attribute", unexpected)
    assert guard.matches(model)
    assert guard.metadata_matches(model)
    assert guard.storage_matches(model)
    assert guard.versions_match(model)


def test_native_guards_do_not_retain_owner_with_gc_disabled():
    enabled = gc.isenabled()
    gc.disable()
    try:
        model = _model()
        guard, _ = _guards(model)
        owner_ref, child_ref = ref(model), ref(model[0])
        model.prepared_guard = guard
        del model
        assert owner_ref() is None
        assert child_ref() is None
        assert not guard._native_module_guard.check(modes=True)
    finally:
        if enabled:
            gc.enable()


def test_wrong_owner_and_post_callback_registration_mutation():
    model = _model()
    guard, _ = _guards(model)
    assert not guard.matches(_model())
    assert guard.metadata_matches(model)
    model[0].weight = nn.Parameter(model[0].weight.detach().clone())
    assert not guard.versions_match(model)


def test_custom_observer_is_ineligible():
    class Observed(nn.Module):
        def __getattribute__(self, name):
            return super().__getattribute__(name)

    model = Observed()
    guard = _PreparedStateGuard(model)
    assert getattr(guard, "_native_module_guard", None) is None
    assert guard.matches(model)


def test_base_module_observer_patch_is_ineligible(monkeypatch):
    model = _model()
    original = nn.Module.__getattribute__
    monkeypatch.setattr(nn.Module, "__getattribute__", lambda self, name: original(self, name))
    guard = _PreparedStateGuard(model)
    assert guard._native_module_guard is None
    assert guard.matches(model)


@pytest.mark.parametrize("registry", ("_modules", "_parameters", "_buffers"))
def test_registry_descriptor_is_ineligible(registry, monkeypatch):
    model = _model()
    monkeypatch.setattr(
        nn.Sequential,
        registry,
        property(lambda self: object.__getattribute__(self, "__dict__")[registry]),
        raising=False,
    )
    guard = _PreparedStateGuard(model)
    assert guard._native_module_guard is None
    assert guard.matches(model)


def test_unavailable_native_api_uses_reference(monkeypatch):
    import torch._C._dynamo.guards as api

    def unavailable():
        raise RuntimeError("optional API unavailable")

    monkeypatch.setattr(api, "RootGuardManager", unavailable)
    model = _model()
    guard = _PreparedStateGuard(model)
    assert guard._native_module_guard is None
    assert guard.matches(model)
    model.extra.add_(1)
    assert not guard.matches(model)


@pytest.mark.parametrize("exception", (AttributeError, RuntimeError, TypeError, ValueError))
def test_native_check_failure_uses_reference(exception):
    model = _model()
    guard, reference = _guards(model)

    class Unavailable:
        def check(self, refs):
            raise exception("optional API unavailable")

    guard._native_module_guard._roots = {False: Unavailable(), True: Unavailable()}
    assert guard.matches(model)
    model._modules = dict(reversed(list(model._modules.items())))
    assert not guard.matches(model)
    assert guard.matches(model) == reference.matches(model)


def test_deepcopy_uses_new_snapshot_and_preserves_independent_owners():
    model = _model()
    original, _ = _guards(model)
    copied = deepcopy(model)
    clone, _ = _guards(copied)
    assert not original.matches(copied)
    assert not clone.matches(model)
    model.extra.add_(1)
    assert not original.matches(model)
    assert clone.matches(copied)


def test_native_registry_versions_never_cache_tensor_validity():
    model = _model()
    guard, _ = _guards(model)
    assert guard._native_module_guard.check(modes=True)
    model.extra.add_(1)
    assert guard._native_module_guard.check(modes=True)
    assert guard.metadata_matches(model)
    assert not guard.versions_match(model)


def test_metadata_only_native_topology_accepts_inference_buffers():
    model = _model()
    with torch.inference_mode():
        model.register_buffer("inference", torch.ones(2))
    guard = _PreparedStateGuard(model, check_versions=False)
    assert guard._native_module_guard is not None
    assert guard.metadata_matches(model)
    with torch.inference_mode():
        model.inference.add_(1)
    assert guard.metadata_matches(model)
    model.inference = model.inference.clone()
    assert not guard.metadata_matches(model)


@pytest.mark.parametrize("change", ("mro", "base_method", "classmethod", "descriptor"))
def test_later_class_changes_preserve_reference(change, monkeypatch):
    class Base(nn.Module):
        pass

    class Owner(Base):
        pass

    class Other(nn.Module):
        @property
        def training(self):
            return False

    model = Owner()
    model.register_buffer("extra", torch.ones(2))
    guard, reference = _guards(model)
    if change == "mro":
        Owner.__bases__ = (Other,)
    elif change == "base_method":
        monkeypatch.setattr(Base, "named_buffers", lambda self, **kwargs: iter(()))
    elif change == "classmethod":
        monkeypatch.setattr(Owner, "named_buffers", classmethod(lambda cls, **kwargs: iter(())))
    else:
        monkeypatch.setattr(Base, "training", property(lambda self: False), raising=False)
    assert not guard._native_module_guard.check(modes=True)
    for method in ("metadata_matches", "versions_match", "storage_matches", "matches"):
        assert getattr(guard, method)(model) == getattr(reference, method)(model)


def test_native_class_snapshot_preserves_mro_identity_until_guard_release():
    class Base(nn.Module):
        pass

    class Other(nn.Module):
        pass

    class Owner(Base):
        pass

    model = Owner()
    guard, _ = _guards(model)
    original_mro = Owner.__mro__
    Owner.__bases__ = (Other,)
    assert any(mro is original_mro for mro in guard._native_module_guard._mros)
    assert not guard._native_module_guard.check(modes=True)
    # Unrelated inheritance changes remain accepted by the Python contract.
    assert guard.matches(model)


def test_many_distinct_types_use_native_without_python_observer_walk(monkeypatch):
    kinds = [type(f"Layer{i}", (nn.Linear,), {}) for i in range(32)]
    model = nn.Sequential(*(kinds[i % 32](3, 3) for i in range(75)))
    guard, _ = _guards(model)

    def unexpected(*args, **kwargs):
        raise AssertionError("native topology must batch class-observer checks too")

    monkeypatch.setattr("nvalchemi_models._runtime.module_guard._class_attribute", unexpected)
    monkeypatch.setattr(guard, "_standard_traversal", unexpected)
    monkeypatch.setattr(guard, "_topology_matches", unexpected)
    assert guard.matches(model)


def test_dynamic_module_classes_do_not_introduce_owner_retention():
    class Owner(nn.Module):
        pass

    model = Owner()
    guard, _ = _guards(model)
    model.guard = guard
    owner_ref, class_ref = ref(model), ref(Owner)
    enabled = gc.isenabled()
    gc.disable()
    try:
        del model
        assert owner_ref() is None
    finally:
        if enabled:
            gc.enable()
    del guard, _, Owner
    gc.collect()
    assert class_ref() is None
