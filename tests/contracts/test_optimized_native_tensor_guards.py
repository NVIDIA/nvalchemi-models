# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Batched checks must preserve the existing Python tensor-state contract."""

from __future__ import annotations

import pytest
import torch
from torch import nn

from nvalchemi_models._runtime.state_guard import _PreparedStateGuard


def _owner():
    owner = nn.Module()
    owner.register_parameter("weight", nn.Parameter(torch.arange(6.0).reshape(2, 3), False))
    owner.register_buffer("offset", torch.ones(3))
    return owner.eval()


def test_standard_tensor_checks_use_batched_native_guards(monkeypatch):
    owner = _owner()
    guard = _PreparedStateGuard(owner, check_storage=True)
    assert guard._native_tensor_guards is not None

    def fail(*args, **kwargs):
        raise AssertionError("unchanged tensor metadata must not use the Python loop")

    monkeypatch.setattr("nvalchemi_models._runtime.state_guard._metadata", fail)
    assert guard.metadata_matches(owner)
    assert guard.matches(owner)
    assert guard.versions_match(owner)
    assert guard.storage_matches(owner)


@pytest.mark.parametrize("mode", ("metadata", "versions", "storage", "all"))
@pytest.mark.parametrize("change", ("value", "pointer", "shape", "stride", "dtype", "grad"))
def test_native_and_python_guard_results_match(mode, change):
    owner = _owner()
    guard = _PreparedStateGuard(owner, check_storage=True)
    native = guard._native_tensor_guards
    assert native is not None
    if change == "value":
        owner.weight.add_(1)
    elif change == "pointer":
        owner.weight.data = owner.weight.clone()
    elif change == "shape":
        owner.weight.data = owner.weight.reshape(3, 2)
    elif change == "stride":
        owner.weight.data = owner.weight.as_strided((2, 3), (1, 2))
    elif change == "dtype":
        owner.weight.data = owner.weight.double()
    else:
        owner.weight.requires_grad_(True)
    method = {
        "metadata": guard.metadata_matches,
        "versions": guard.versions_match,
        "storage": guard.storage_matches,
        "all": guard.matches,
    }[mode]
    actual = method(owner)
    guard._native_tensor_guards = None
    assert actual == method(owner)


def test_native_checker_failure_falls_back_without_skipping_state_checks():
    owner = _owner()
    guard = _PreparedStateGuard(owner, check_storage=True)

    class Unavailable:
        def check(self, *args):
            return False

    guard._native_tensor_guards = Unavailable()
    assert guard.matches(owner)
    owner.weight.add_(1)
    assert not guard.matches(owner)


def test_native_metadata_only_accepts_unversioned_tensors():
    owner = _owner()
    with torch.inference_mode():
        owner.register_buffer("unversioned", torch.ones(3))
    guard = _PreparedStateGuard(owner, check_versions=False)
    assert guard._native_tensor_guards is not None
    assert guard.metadata_matches(owner)


def test_native_unavailable_api_retains_python_guard(monkeypatch):
    import nvalchemi_models._runtime.state_guard as module

    monkeypatch.setattr(module, "_build_native_tensor_guards", lambda *args, **kwargs: None)
    owner = _owner()
    guard = _PreparedStateGuard(owner, check_storage=True)
    assert guard._native_tensor_guards is None
    assert guard.matches(owner)
    owner.weight.data = owner.weight.clone()
    assert not guard.matches(owner)


def test_tensor_subclasses_use_python_contract():
    class Custom(torch.Tensor):
        pass

    owner = nn.Module()
    owner.register_buffer("custom", torch.ones(3).as_subclass(Custom))
    guard = _PreparedStateGuard(owner)
    assert guard._native_tensor_guards is None
    assert guard.matches(owner)


def test_instance_stride_override_cannot_bypass_python_metadata_contract():
    owner = _owner()
    guard = _PreparedStateGuard(owner)
    owner.weight.stride = lambda: (1, 2)
    assert not guard.metadata_matches(owner)


def test_later_class_descriptor_override_cannot_bypass_metadata(monkeypatch):
    owner = _owner()
    guard = _PreparedStateGuard(owner)
    monkeypatch.setattr(torch.Tensor, "shape", property(lambda _: torch.Size((6,))))
    assert not guard.metadata_matches(owner)


def test_preexisting_python_descriptor_uses_reference_checker(monkeypatch):
    original = torch.Tensor.shape
    monkeypatch.setattr(torch.Tensor, "shape", property(lambda value: original.__get__(value)))
    guard = _PreparedStateGuard(_owner())
    assert guard._native_tensor_guards is None


def test_preexisting_instance_override_uses_reference_checker():
    owner = _owner()
    owner.weight.stride = lambda: (3, 1)
    guard = _PreparedStateGuard(owner)
    assert guard._native_tensor_guards is None
    assert guard.matches(owner)


def test_preexisting_swapped_builtin_descriptor_uses_reference_checker(monkeypatch):
    owner = _owner()
    monkeypatch.setattr(torch.Tensor, "device", torch.Tensor._version)
    guard = _PreparedStateGuard(owner, check_versions=False)
    assert guard._native_tensor_guards is None
    assert guard.metadata_matches(owner)
    owner.weight.add_(1)
    assert not guard.metadata_matches(owner)


@pytest.mark.parametrize("before_preparation", (False, True))
def test_custom_tensor_getattribute_never_bypasses_reference_metadata(
    monkeypatch, before_preparation
):
    owner = _owner()
    original = torch.Tensor.__getattribute__

    def altered(value, name):
        if name == "shape":
            return torch.Size((6,))
        return original(value, name)

    if before_preparation:
        monkeypatch.setattr(torch.Tensor, "__getattribute__", altered)
        guard = _PreparedStateGuard(owner)
        assert guard._native_tensor_guards is None
    else:
        guard = _PreparedStateGuard(owner)
        monkeypatch.setattr(torch.Tensor, "__getattribute__", altered)
        assert not guard.metadata_matches(owner)


def test_torch_function_mode_cannot_bypass_observed_tensor_metadata():
    from torch.overrides import TorchFunctionMode

    class AlterShape(TorchFunctionMode):
        def __torch_function__(self, func, types, args=(), kwargs=None):
            if getattr(func, "__self__", None) is torch.Tensor.shape:
                return torch.Size((6,))
            return func(*args, **(kwargs or {}))

    owner = _owner()
    guard = _PreparedStateGuard(owner)
    with AlterShape():
        assert owner.weight.shape == torch.Size((6,))
        assert not guard.metadata_matches(owner)


def test_preexisting_torch_function_mode_uses_reference_checker():
    from torch.overrides import TorchFunctionMode

    class Passthrough(TorchFunctionMode):
        def __torch_function__(self, func, types, args=(), kwargs=None):
            return func(*args, **(kwargs or {}))

    with Passthrough():
        guard = _PreparedStateGuard(_owner())
        assert guard._native_tensor_guards is None


def test_raising_optional_mode_query_falls_back(monkeypatch):
    def unsupported():
        raise RuntimeError("optional native guard API is unavailable")

    monkeypatch.setattr(torch._C, "_is_torch_function_mode_enabled", unsupported)
    owner = _owner()
    guard = _PreparedStateGuard(owner)
    assert guard._native_tensor_guards is None
    assert guard.matches(owner)
    owner.weight.add_(1)
    assert not guard.matches(owner)


@pytest.mark.parametrize("context", (torch.no_grad, torch.inference_mode))
def test_context_only_native_mismatch_keeps_legacy_metadata_result(context):
    owner = _owner()
    owner.weight.requires_grad_(True)
    guard = _PreparedStateGuard(owner)
    with context():
        assert guard.metadata_matches(owner)
        assert guard.matches(owner)
