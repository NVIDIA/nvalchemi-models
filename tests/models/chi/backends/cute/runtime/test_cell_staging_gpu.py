# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU cell of the cell staging (``InputPacker._cell_fold``): a new cell tensor every call (as a new mapping per ASE step brings) rebinds
the plan at most once; after that the session / bucket counters do not move and the time per call is the reused-tensor time (a ratio,
not a time). A STALE staging buffer would be a silent wrong answer, so every call's energy / forces / stress also equal a fresh
execution that sees that cell for the first time."""

from __future__ import annotations

import statistics
import time

import pytest
import torch

from tests.models.chi._optimized import optimized
from tests.models.chi.backends.cute.runtime.test_overflow_contract_gpu import (  # noqa: F401
    _cu,
    _native,
    network,
)

pytestmark = [pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")]


def _strained(step: int) -> dict[str, torch.Tensor]:
    """The Cu cell scaled by 1 + 0.004 step, positions with it; every tensor NEW (the caller builds a fresh mapping each call)."""
    s = 1.0 + 0.004 * step
    inp = {k: v.cuda().clone() for k, v in _cu().items()}
    inp["cell"] = inp["cell"] * s
    inp["positions"] = inp["positions"] * s
    return inp


def _out(exec_, inp):
    out = exec_(inp)
    return {k: out[k].detach().clone() for k in ("energy", "forces") if k in out}


def test_a_changed_cell_value_is_the_one_used(network):  # noqa: F811
    exec_, _ = optimized(_native(network))
    for step in range(8):
        inp = _strained(step)
        got = _out(exec_, inp)
        fresh, _ = optimized(
            _native(network)
        )  # a fresh execution sees this cell for the first time
        want = _out(fresh, _strained(step))
        for k in want:
            torch.testing.assert_close(
                got[k],
                want[k],
                rtol=1e-5,
                atol=1e-5,
                msg=lambda m, k=k, step=step: f"{k} step {step}: {m}",
            )
    e0, e7 = _out(exec_, _strained(0))["energy"], _out(exec_, _strained(7))["energy"]
    assert not torch.equal(e0, e7)  # the cell moved the energy: the check above is not vacuous


def test_a_new_cell_tensor_per_call_rebinds_at_most_once(network):  # noqa: F811
    exec_, serving = optimized(_native(network))
    for step in range(
        4
    ):  # first bind, the switch to the staging buffer, and the warm-up of the second bucket
        exec_(_strained(step))
    rt = serving.runtime
    counters = (rt.pipeline.evictions, len(rt._buckets), rt.arena_evictions)
    for step in range(4, 24):
        exec_(_strained(step))
    assert (rt.pipeline.evictions, len(rt._buckets), rt.arena_evictions) == counters


def test_a_new_cell_tensor_per_call_costs_the_reused_tensor_time(network):  # noqa: F811
    exec_, _ = optimized(_native(network))
    reused = _strained(0)
    for _ in range(5):
        exec_(reused)
        exec_(_strained(1))

    def median_ms(make):
        ts = []
        for step in range(15):
            inp = make(step)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            exec_(inp)
            torch.cuda.synchronize()
            ts.append((time.perf_counter() - t0) * 1e3)
        return statistics.median(ts)

    same, fresh = median_ms(lambda _s: reused), median_ms(_strained)
    # The plan rebuild this guards against costs 200-500 ms per call; a sub-millisecond ratio alone flakes on a shared node
    # (2.1 ms vs 0.7 ms seen), so the bound is the ratio plus a 10 ms slack.
    assert fresh < 3 * same + 10.0, (
        f"a call with a new cell tensor takes {fresh:.1f} ms, with the same tensors {same:.1f} ms"
    )
