# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``stage_oom`` and a CUDA-graph capture failure evict the OTHER cached buckets and retry once, as ``arena_capacity`` already did (CPU, stub pipeline).

The runtime keeps the plans, graphs and arenas of the last ``max_cached_buckets`` shapes. A bucket that does not fit after other sizes were served
is not refused for its size: the others are evicted (and ``empty_cache`` runs) and the bucket is planned / captured again once; only if it still
does not fit is the typed refusal raised."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from nvalchemi_models.models.chi._backends.cute.runtime import (
    GRAPH_CAPTURE_FAILED,
    OptimizedRuntime,
    _EvictedForMemory,
)
from nvalchemi_models.models.chi._backends.cute.spec import kernel_package

R, _WHY = kernel_package()
pytestmark = pytest.mark.skipif(R is None, reason=f"kernel package absent: {_WHY}")


@pytest.fixture(autouse=True)
def _no_device(monkeypatch):
    """The eviction helper calls ``empty_cache`` / ``mem_get_info`` for a CUDA runtime: stubbed, the runtime here is a stub."""
    import torch

    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda dev=None: (1 << 30, 2 << 30))


class _Coded(RuntimeError):
    def __init__(self, code):
        super().__init__(code)
        self.code = code


class _Pipe:
    """``run`` / ``capture`` follow a script: an exception to raise, or ``None`` to succeed."""

    def __init__(self, runs=(), captures=()):
        self.run_script, self.capture_script = list(runs), list(captures)
        self.runs = self.captures = 0

    def run(self, inputs, plan):
        self.runs += 1
        step = self.run_script.pop(0) if self.run_script else None
        if step is not None:
            raise step
        return "out"

    def capture(self, inputs, plan):
        self.captures += 1
        step = self.capture_script.pop(0) if self.capture_script else None
        if step is not None:
            raise step
        return SimpleNamespace(replay=lambda: "replayed")


def _rt(pipe, others=(("other", 1), ("other", 2)), cuda_graph=False, device="cpu"):
    rt = object.__new__(OptimizedRuntime)
    rt.options = SimpleNamespace(cuda_graph=cuda_graph, capture_on_call=1, compile=None)
    rt.model = SimpleNamespace(
        parameters=lambda: iter([SimpleNamespace(device=SimpleNamespace(type=device))])
    )
    rt.pipeline = pipe
    rt._refill = lambda b, batch, md_io=None: None
    rt._buckets = {
        ("mine", 0): _bucket(),
        **{k: SimpleNamespace(plan=SimpleNamespace(workspace_bytes=1 << 20)) for k in others},
    }
    rt.arena_evictions, rt._arena_warned = 0, set()
    rt.evicted = []

    def evict(key):
        rt.evicted.append(key)
        rt._buckets.pop(key, None)

    rt._evict_bucket = evict
    return rt


def _bucket():
    return SimpleNamespace(
        key=("mine", 0), calls=0, captured=None, inputs=None, plan=None, step=None
    )


def test_stage_oom_evicts_this_bucket_and_every_other_and_asks_for_a_re_plan():
    oom = _Coded("stage_oom")
    rt = _rt(_Pipe(runs=[oom]))
    with pytest.raises(_EvictedForMemory) as e:
        rt._run(_bucket(), None)
    assert e.value.__cause__ is oom
    assert rt.evicted == [("mine", 0), ("other", 1), ("other", 2)] and rt.arena_evictions == 2


def test_stage_oom_with_no_other_bucket_is_the_typed_refusal_as_before():
    oom = _Coded("stage_oom")
    rt = _rt(_Pipe(runs=[oom]), others=())
    with pytest.raises(_Coded) as e:
        rt._run(_bucket(), None)
    assert e.value is oom and rt.evicted == [("mine", 0)]


def test_a_capture_failure_evicts_the_others_and_captures_once_more():
    rt = _rt(
        _Pipe(captures=[RuntimeError("CUDA out of memory"), None]), cuda_graph=True, device="cuda"
    )
    out = rt._run(_bucket(), None)
    assert out == "replayed" and rt.pipeline.captures == 2
    assert rt.evicted == [("other", 1), ("other", 2)]


def test_a_capture_failure_that_persists_after_the_eviction_is_the_typed_refusal():
    rrm = __import__(f"{R.__name__}.route_report", fromlist=["route_report"])
    rt = _rt(
        _Pipe(captures=[RuntimeError("oom 1"), RuntimeError("oom 2")]),
        cuda_graph=True,
        device="cuda",
    )
    with pytest.raises(rrm.RuntimeRefused) as e:
        rt._run(_bucket(), None)
    assert e.value.code == GRAPH_CAPTURE_FAILED and rt.pipeline.captures == 2


def test_a_capture_failure_with_no_other_bucket_is_refused_without_a_second_capture():
    rrm = __import__(f"{R.__name__}.route_report", fromlist=["route_report"])
    rt = _rt(_Pipe(captures=[RuntimeError("oom")]), others=(), cuda_graph=True, device="cuda")
    with pytest.raises(rrm.RuntimeRefused):
        rt._run(_bucket(), None)
    assert rt.pipeline.captures == 1
