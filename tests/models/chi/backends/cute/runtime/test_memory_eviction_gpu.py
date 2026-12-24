# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU cells of the memory-pressure eviction of ``OptimizedRuntime``: a bucket that does not fit after other sizes were served evicts the OTHER
cached buckets and is run / captured once more; only a second failure is the typed refusal.

The memory pressure is forced (a patched ``pipeline.run`` / ``pipeline.capture`` raising once for the third bucket), the runtime, the buckets, the
CUDA graphs and the evictions are real. Three Cu supercells (4, 108 and 256 atoms: 64, 128 and 256 padded rows) give three buckets; the warm-up asserts that two distinct buckets exist before the third is served."""

from __future__ import annotations

import logging

import pytest
import torch

from tests.models.chi._optimized import optimized

pytestmark = [pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")]

_LOG = "nvalchemi_models.models.chi._backends.cute"


def _cu(k: int) -> dict[str, torch.Tensor]:
    """A rattled k x k x k fcc Cu supercell (a = 3.6 A) as the ``make_spec`` mapping."""
    a = 3.6
    basis = torch.tensor([[0.0, 0.0, 0.0], [0.0, 0.5, 0.5], [0.5, 0.0, 0.5], [0.5, 0.5, 0.0]])
    ijk = (
        torch.stack(torch.meshgrid(*[torch.arange(k)] * 3, indexing="ij"), -1)
        .reshape(-1, 3)
        .float()
    )
    g = torch.Generator().manual_seed(k)
    pos = ((ijk[:, None, :] + basis[None]) * a).reshape(-1, 3)
    pos = pos + torch.randn(pos.shape, generator=g) * 0.02
    n = pos.shape[0]
    return {
        "atomic_numbers": torch.full((n,), 29, dtype=torch.int32),
        "positions": pos,
        "batch_idx": torch.zeros(n, dtype=torch.int32),
        "batch_ptr": torch.tensor([0, n], dtype=torch.int32),
        "cell": (torch.eye(3) * a * k).unsqueeze(0),
        "pbc": torch.ones(1, 3, dtype=torch.bool),
        "charge": torch.zeros(1, dtype=torch.int32),
        "spin": torch.zeros(1, dtype=torch.int32),
    }


@pytest.fixture(scope="module")
def network():
    import tests.models.chi._v3_builders as vb
    from tests.models.chi._systems import builder_args

    args = builder_args(
        n_atoms=4,
        mode="crystal",
        grad_force=False,
        dense_heads="auto",
        hidden=768,
        intermediate=3072,
        layers=2,
        num_heads=8,
    )
    args.init_params = True
    torch.manual_seed(0)
    return vb.build_shipped_model(args).eval()


def _native(network):
    from tests.models.chi._release_fakes import _native as native_of

    return native_of(network, device="cuda", high_precision=True)


def _serve(fast_exec, k: int, calls: int = 3):
    inp = {name: v.cuda() for name, v in _cu(k).items()}
    out = None
    for _ in range(calls):  # the 2nd call of a bucket captures its CUDA graph
        out = fast_exec(inp)
    return inp, out


def _warm_two_buckets(fast_exec, fast):
    _serve(fast_exec, 1)
    _serve(fast_exec, 3)
    rt = fast.runtime
    assert len(rt._buckets) == 2 and all(b.captured is not None for b in rt._buckets.values())
    return rt


def _agrees_with_the_reference(network, inp, out):
    ref = _native(network)(inp)
    tol = 2e-3 * max(1.0, float(ref["forces"].abs().max()))
    df = float((out["forces"] - ref["forces"]).abs().max())
    assert torch.isfinite(out["forces"]).all() and df <= tol, f"dF {df:.3e} > {tol:.3e}"


def test_a_capture_that_runs_out_of_memory_evicts_the_other_buckets_and_captures_again(
    network, caplog
):
    fast_exec, fast = optimized(_native(network))
    rt = _warm_two_buckets(fast_exec, fast)
    real, calls = rt.pipeline.capture, {"n": 0}

    def capture(inputs, plan):
        calls["n"] += 1
        if calls["n"] == 1:  # the first capture of the third bucket: out of memory
            raise torch.OutOfMemoryError("CUDA out of memory (forced)")
        return real(inputs, plan)

    rt.pipeline.capture = capture
    with caplog.at_level(logging.WARNING, logger=_LOG):
        inp, out = _serve(fast_exec, 4)
    assert calls["n"] == 2, "one failed capture, one retry"
    assert rt.arena_evictions == 2 and len(rt._buckets) == 1
    assert any("evicted 2 cached bucket(s)" in r.getMessage() for r in caplog.records)
    _agrees_with_the_reference(network, inp, out)


def test_a_capture_that_fails_again_is_the_typed_refusal_after_one_retry(network):
    fast_exec, fast = optimized(_native(network))
    rt = _warm_two_buckets(fast_exec, fast)
    calls = {"n": 0}

    def capture(inputs, plan):
        calls["n"] += 1
        raise torch.OutOfMemoryError("CUDA out of memory (forced)")

    rt.pipeline.capture = capture
    with pytest.raises(Exception) as e:  # noqa: PT011
        _serve(fast_exec, 4)
    chain, exc = [], e.value
    while exc is not None:
        chain.append(getattr(exc, "code", None))
        exc = exc.__cause__ or exc.__context__
    assert "graph_capture_failed" in chain and calls["n"] == 2


class _StageOom(RuntimeError):
    code = "stage_oom"


def test_a_stage_oom_evicts_the_other_buckets_and_runs_the_bucket_again(network, caplog):
    fast_exec, fast = optimized(_native(network))
    rt = _warm_two_buckets(fast_exec, fast)
    real, calls = rt.pipeline.run, {"n": 0}

    def run(inputs, plan=None):
        calls["n"] += 1
        if calls["n"] == 1:  # the first run of the third bucket
            raise _StageOom("device out of memory inside a stage (forced)")
        return real(inputs, plan)

    rt.pipeline.run = run
    with caplog.at_level(logging.WARNING, logger=_LOG):
        inp, out = _serve(fast_exec, 4)
    assert rt.arena_evictions == 2 and len(rt._buckets) == 1
    assert any("evicted 2 cached bucket(s)" in r.getMessage() for r in caplog.records)
    _agrees_with_the_reference(network, inp, out)


def test_a_stage_oom_that_repeats_is_raised_after_one_retry(network):
    fast_exec, fast = optimized(_native(network))
    rt = _warm_two_buckets(fast_exec, fast)
    calls = {"n": 0}

    def run(inputs, plan=None):
        calls["n"] += 1
        raise _StageOom("device out of memory inside a stage (forced)")

    rt.pipeline.run = run
    with pytest.raises(Exception) as e:  # noqa: PT011
        _serve(fast_exec, 4, calls=1)
    chain, exc = [], e.value
    while exc is not None:
        chain.append(getattr(exc, "code", None))
        exc = exc.__cause__ or exc.__context__
    assert "stage_oom" in chain and calls["n"] == 2 and rt.arena_evictions == 2
