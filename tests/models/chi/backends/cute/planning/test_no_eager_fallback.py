# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""NO eager fallback on the kernel path; a separate, explicit reference torch run is allowed (CPU, faked CUDA)."""

from __future__ import annotations

import pytest
import torch

from nvalchemi_models.models.chi._backends.cute.planning import route_report as rr
from nvalchemi_models.models.chi._kernels import _operations as registry


@pytest.fixture
def fake_cuda(monkeypatch):
    """A process that sees a CUDA device (the predicate's view only; nothing launches)."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a, **k: (8, 6))
    monkeypatch.setattr(registry, "_KERNEL_IMPL", "auto")


def test_strict_is_the_default_on_cuda_and_off_for_every_explicit_reference_run(
    fake_cuda, monkeypatch
):
    assert rr.strict() and rr.strict("cuda:0")
    assert not rr.strict("cpu")  # a CPU call: no kernel exists, the reference run by nature
    with rr.reference_allowed("test"):
        assert not rr.strict()
    assert rr.strict()
    monkeypatch.setattr(registry, "_KERNEL_IMPL", "reference")
    assert not rr.strict()
    monkeypatch.setattr(registry, "_KERNEL_IMPL", "auto")
    monkeypatch.setattr(rr, "_TORCH_FALLBACK_ALLOWED", True)  # training
    assert not rr.strict()


def test_strict_is_off_without_a_cuda_device_unless_the_gates_force_it(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(registry, "_KERNEL_IMPL", "auto")
    assert not rr.strict()
    monkeypatch.setattr(
        "nvalchemi_models.models.chi._backends.cute.planning.route_report.FORCE_STRICT", True
    )  # the gates / tests: strict everywhere, a CPU reference route included
    assert rr.strict() and rr.strict("cpu")
    with rr.reference_allowed(
        "test"
    ):  # an explicit reference run is never refused, the gates' env included
        assert not rr.strict()
    monkeypatch.setattr(registry, "_KERNEL_IMPL", "reference")
    assert not rr.strict()


def test_a_torch_route_behind_a_cuda_kernel_call_raises(fake_cuda):
    with pytest.raises(rr.KernelFallback, match="kernel_impl='reference'"):
        rr.report_torch_route("test.stage", "no kernel for this shape")
    rr.report_torch_route(
        "test.stage", "no kernel for this shape", device="cpu"
    )  # the reference run: reported, not refused
    with pytest.raises(rr.KernelFallback):
        rr.note_fallback("test.stage", "missed")
    rep = rr.RouteReport("t", device="cpu")
    with rep.active():
        rr.note_fallback("test.stage", "missed")  # the report's own device: CPU
    assert rep.fallback_reasons


def test_kernel_unavailable_names_the_op_the_gpu_and_the_remedy(fake_cuda, monkeypatch):
    with pytest.raises(
        registry.KernelUnavailable, match=r"list attention.*sm_86.*kernel_impl='reference'"
    ) as e:
        registry.refuse_unavailable("list attention (canonical execution)", "bundles do not load")
    assert e.value.code == "kernel_unavailable" and isinstance(e.value, RuntimeError)
    monkeypatch.setattr(rr, "_TORCH_FALLBACK_ALLOWED", True)  # training
    registry.refuse_unavailable(
        "list attention (canonical execution)", "bundles do not load"
    )  # training: not refused


def _model():
    from tests.models.chi.conftest import make_tiny_atomistics

    return make_tiny_atomistics().eval()


def test_load_release_refuses_a_cpu_device():
    from nvalchemi_models.models.chi._backends.cute import load_release

    model = _model()
    with pytest.raises(RuntimeError, match="canonical execution runs the torch reference") as e:
        load_release(model=model, high_precision=False, device="cpu")
    assert getattr(e.value, "code", None) == "no_cuda_device"
    rt = load_release(model=model, high_precision=False, device="cpu", release_bundles="reference")
    assert (
        rt.pipeline is None and rt.options.release_bundles == "reference"
    )  # the explicit reference run is served by canonical execution
