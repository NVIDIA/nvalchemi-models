# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A CUDA-graph capture failure in ``OptimizedRuntime._run`` RAISES the typed ``RuntimeRefused`` (code ``graph_capture_failed``, the capture exception as ``__cause__``, the remedies ``cuda_graph=False`` / ``release_bundles='reference'`` in the message) in every mode: it used to warn once and run eagerly for the rest of the runtime."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from nvalchemi_models.models.chi._backends.cute.runtime import (
    GRAPH_CAPTURE_FAILED,
    REFERENCE_REMEDY,
    OptimizedRuntime,
)
from nvalchemi_models.models.chi._backends.cute.spec import kernel_package

R, _WHY = kernel_package()
pytestmark = pytest.mark.skipif(R is None, reason=f"kernel package absent: {_WHY}")


class _Pipe:
    def __init__(self):
        self.runs = 0
        self.captures = 0

    def run(self, inputs, plan):
        self.runs += 1
        return "eager-out"

    def capture(self, inputs, plan):
        self.captures += 1
        raise RuntimeError("Cannot copy between CPU and CUDA tensors during CUDA graph capture")


def _rt():
    rt = object.__new__(OptimizedRuntime)
    rt.options = SimpleNamespace(cuda_graph=True, capture_on_call=1, compile=None)
    rt.model = SimpleNamespace(
        parameters=lambda: iter([SimpleNamespace(device=SimpleNamespace(type="cuda"))])
    )
    rt.pipeline = _Pipe()
    rt._refill = lambda b, batch, md_io=None: None
    rt._buckets = {}  # the bucket under test is not cached: no other bucket to evict
    return rt


def _bucket():
    return SimpleNamespace(
        key=("k", 0, 0), calls=0, captured=None, inputs=None, plan=None, step=None
    )


@pytest.mark.parametrize("strict", [False, True])
def test_capture_failure_is_a_typed_refusal_in_every_mode(monkeypatch, strict):
    """Default and ``route_report.FORCE_STRICT`` (not read by the runtime; it changes nothing here): the capture
    failure raises, typed, every call (no "graph off" state: the next call tries the capture again and refuses again, never eager)."""
    if strict:
        monkeypatch.setattr(
            "nvalchemi_models.models.chi._backends.cute.planning.route_report.FORCE_STRICT", True
        )
    else:
        monkeypatch.setattr(
            "nvalchemi_models.models.chi._backends.cute.planning.route_report.FORCE_STRICT", False
        )
    rrm = __import__(f"{R.__name__}.route_report", fromlist=["route_report"])
    rt, b = _rt(), _bucket()
    for call in (1, 2):
        with pytest.raises(rrm.RuntimeRefused) as ei:
            rt._run(b, None)
        exc = ei.value
        assert (
            isinstance(exc, RuntimeError)
            and exc.code == GRAPH_CAPTURE_FAILED == "graph_capture_failed"
        )
        assert isinstance(
            exc.__cause__, RuntimeError
        ) and "Cannot copy between CPU and CUDA" in str(exc)
        assert "cuda_graph=False" in str(exc) and REFERENCE_REMEDY in str(exc)
        assert b.captured is None and rt.pipeline.captures == call
    assert not hasattr(rt, "_graph_off")


def test_cuda_graph_off_runs_eagerly_without_a_capture(monkeypatch):
    """The explicit opt-out: ``cuda_graph=False`` never captures, so nothing refuses."""
    rt, b = _rt(), _bucket()
    rt.options.cuda_graph = False
    assert rt._run(b, None) == "eager-out" and rt._run(b, None) == "eager-out"
    assert rt.pipeline.captures == 0
