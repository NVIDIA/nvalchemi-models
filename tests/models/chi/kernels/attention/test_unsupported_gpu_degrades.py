# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``kernel_impl=auto`` on a GPU the bundles do not run on (sm_89...): in TRAINING (``route_report.set_torch_fallback_allowed``) the list attention degrades to the torch reference with a one-line log, never raising from the bundle's device check; anywhere else it is the typed ``registry.KernelUnavailable``."""

from __future__ import annotations

import logging

import pytest
import torch

from nvalchemi_models.models.chi._backends.cute.attention import list_attention as LFA
from nvalchemi_models.models.chi._backends.cute.planning import route_report as rr
from nvalchemi_models.models.chi._kernels import _operations as reg


@pytest.fixture(autouse=True)
def _fresh_route_decision(monkeypatch):
    """``_unsupported_gpu`` memoizes its process-wide decision (so the compiled trace reads a stored bool): every test decides afresh."""
    monkeypatch.setattr(LFA, "_UNSUPPORTED_DECIDED", [])


def _fake_gpu(monkeypatch, cap, training=True):
    monkeypatch.setattr(
        rr, "_TORCH_FALLBACK_ALLOWED", training
    )  # the degrade route is training's (the no-eager-fallback exemption)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a, **k: cap)
    monkeypatch.setattr(LFA, "_LOGGED_UNSUPPORTED", False)
    monkeypatch.setattr(LFA, "_REFERENCE", False)
    monkeypatch.setattr(reg, "_KERNEL_IMPL", "auto")


@pytest.mark.parametrize(
    "cap", [(8, 9)]
)  # sm_80 and sm_90 carry every path-1 bundle now (below): only a capability no bundle declares (Ada, sm_89) still goes to the reference
def test_hopper_ampere_route_to_the_reference_with_one_log_line(monkeypatch, caplog, cap):
    _fake_gpu(monkeypatch, cap)
    # an earlier test on the REAL GPU leaves its bundles loaded (a loaded bundle skips its device check) and the per-line Hopper / Ampere
    # decision cached: the full suite then decided "supported" on the faked sm_89
    monkeypatch.setattr(reg, "_MODULES", {})
    monkeypatch.setattr(LFA, "_HOPPER_PAIR", {})
    with caplog.at_level(logging.INFO, logger=LFA.__name__):
        assert LFA._reference_route() is True
        assert LFA._reference_route() is True
    lines = [r for r in caplog.records if "torch reference" in r.getMessage()]
    assert len(lines) == 1 and f"sm_{cap[0]}{cap[1]}" in lines[0].getMessage()


@pytest.mark.parametrize("cap", [(8, 9)])
def test_outside_training_an_unsupported_gpu_is_a_typed_refusal(monkeypatch, cap):
    """Inference / a direct model call (no training exemption): the typed KernelUnavailable naming the GPU and the remedy, not the torch reference."""
    _fake_gpu(monkeypatch, cap, training=False)
    monkeypatch.setattr(reg, "_MODULES", {})
    with pytest.raises(reg.KernelUnavailable, match=r"sm_89.*kernel_impl='reference'"):
        LFA._reference_route()


def test_blackwell_keeps_the_kernel_route(monkeypatch):
    _fake_gpu(monkeypatch, (10, 3))
    assert LFA._reference_route() is False


def test_cpu_only_is_unchanged(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(LFA, "_REFERENCE", False)
    monkeypatch.setattr(reg, "_KERNEL_IMPL", "auto")
    assert LFA._reference_route() is False


@pytest.mark.parametrize(
    "cap", [(8, 9)]
)  # sm_80 and sm_90 are served now: Ada (sm_89) still decides the reference route
def test_reference_route_is_traceable_under_the_compiled_vjp_on_hopper_ampere(monkeypatch, cap):
    """The default grad-FT's compiled vjp region (``torch.func.vjp`` inside ``torch.compile``, fullgraph) on a GPU without the attention
    kernels: the route was decided eagerly (``build_backbone_vjp`` asks before the trace), so the trace reads the stored decision
    (the reference route) and never reaches ``registry.kernel`` / its lock. Before the memo, ``_unsupported_gpu`` called
    ``kernel("list_attn_fwd_bf16")`` inside the trace and Dynamo failed on the lock."""
    # no bundle loaded in this process (a real GPU host may have loaded it under an earlier test's faked Blackwell capability)
    monkeypatch.setattr(reg, "_MODULES", {})
    with (
        monkeypatch.context() as m
    ):  # the eager decision, made on the faked GPU; the compile below must NOT see a faked CUDA
        _fake_gpu(m, cap)
        assert (
            LFA._reference_route() is True
        )  # the bundle's device check raises its "Blackwell" error
    assert LFA._UNSUPPORTED_DECIDED == [True]

    class _NoLock:
        def __enter__(self):
            raise AssertionError("registry._LOCK taken inside the trace")

        def __exit__(self, *a):
            return False

    monkeypatch.setattr(reg, "_LOCK", _NoLock())

    def backbone(x):
        return x * (2.0 if LFA._reference_route() else 3.0)

    @torch.compile(backend="eager", fullgraph=True)
    def step(x):
        out, vjp_fn = torch.func.vjp(backbone, x)
        return vjp_fn(torch.ones_like(out))[0]

    assert float(step(torch.ones(()))) == 2.0


@pytest.mark.parametrize(
    "missing", LFA.CANONICAL_BF16_BUNDLES
)  # (the bf16 line; the x6 line has its own class set, below)
def test_canonical_needs_every_bf16_bundle_it_can_launch(
    monkeypatch, missing, _fresh_pair_decision
):
    """Probing the backward alone said "supported" on A100 (no forward there) and
    on H100 (no double backward). The probe walks ``CANONICAL_BUNDLES`` (the forwards and backwards of both lines; one process-wide decision for both lines): ONE bundle without a kernel for this GPU sends canonical execution to the torch reference."""
    _fake_gpu(monkeypatch, (9, 0))
    seen = []

    def fake_kernel(name, *a, **k):
        seen.append(name)
        if name == missing:
            raise RuntimeError(
                f"bundle {name}: no kernel for sm_90 (the kernels are Blackwell ...)"
            )

    monkeypatch.setattr(LFA, "kernel", fake_kernel)
    assert LFA._reference_route() is True
    assert missing in seen and LFA._UNSUPPORTED_DECIDED == [True]


@pytest.fixture
def _fresh_pair_decision(monkeypatch):
    monkeypatch.setattr(LFA, "_HOPPER_PAIR", {})
