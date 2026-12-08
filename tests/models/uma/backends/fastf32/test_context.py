# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0
"""Prediction context checks stay independent of fixed prepared-model audits."""

from __future__ import annotations

import pytest
import torch

from nvalchemi_models._kernels.fastf32.linear import _validation
from nvalchemi_models._kernels.fastf32.linear.plan import _TensorGuard
from nvalchemi_models.models.uma._backends.fastf32 import ownership
from tests.models.uma.backends.fastf32 import test_activation as activation_tests


@pytest.fixture
def fake_backend(monkeypatch):
    return activation_tests.fake_backend.__wrapped__(monkeypatch)


@pytest.fixture(params=(False, True), ids=("static", "bound"))
def owner(fake_backend, request):
    execution = activation_tests._execution(activation_tests._model().eval())
    return (activation_tests._bound(execution) if request.param else execution)._call_model


def test_context_rejects_cuda_autocast_and_accepts_restored_state(owner):
    previous = torch.is_autocast_enabled("cuda")
    try:
        torch.set_autocast_enabled("cuda", False)
        assert owner._validate_optimized_context() is None
        with torch.autocast("cpu", dtype=torch.bfloat16):
            assert owner._validate_optimized_context() is None
        torch.set_autocast_enabled("cuda", True)
        with pytest.raises(RuntimeError, match="CUDA autocast is unsupported"):
            owner._validate_optimized_context()
        torch.set_autocast_enabled("cuda", False)
        assert owner._validate_optimized_context() is None
    finally:
        torch.set_autocast_enabled("cuda", previous)


def test_context_does_not_enter_static_audits_or_cuda_runtime(owner, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("context validation entered a static audit or CUDA runtime")

    for name in (
        "_validate_optimized_state",
        "_validate_optimized_extra_state",
        "modules",
        "parameters",
        "buffers",
        "named_modules",
        "named_parameters",
        "named_buffers",
    ):
        monkeypatch.setattr(owner, name, forbidden)
    monkeypatch.setattr(owner._plan_guard, "check", forbidden)
    monkeypatch.setattr(ownership, "plan_objects", forbidden)
    monkeypatch.setattr(_TensorGuard, "check", forbidden)
    monkeypatch.setattr(_validation, "_parameter_binding_metadata", forbidden)
    for name in ("_lazy_init", "synchronize", "current_device", "get_device_properties"):
        monkeypatch.setattr(torch.cuda, name, forbidden)

    assert owner._validate_optimized_context() is None


@pytest.mark.parametrize("hook", ("_validate_optimized_state", "_validate_optimized_extra_state"))
def test_full_audit_calls_context_once(owner, monkeypatch, hook):
    original = owner._validate_optimized_context
    calls = []

    def counted():
        calls.append(owner)
        return original()

    monkeypatch.setattr(owner, "_validate_optimized_context", counted)
    assert getattr(owner, hook)() is None
    assert calls == [owner]
