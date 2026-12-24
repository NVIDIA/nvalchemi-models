# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""A dropped native model (``ChiModel``, its release runtime) gives its GPU memory and graphs back by REFERENCE COUNTING (Python's cyclic GC disabled): and a pbox cell left the process's live-graph count at +1 for good (a second, manual count in ``periodic_dense._capture`` that only an explicit drop decremented; with the count above 0 the bundles' retired workspaces were never freed)."""

from __future__ import annotations

import functools
import gc
import sys
from contextlib import contextmanager
from pathlib import Path

import pytest
import torch

from tests.models.chi._optimized import class_id, optimized

REPO = Path(__file__).resolve().parents[6]
sys.path[:0] = [str(REPO / "src"), str(REPO)]


def _skip_reason() -> str | None:
    if not torch.cuda.is_available():
        return "CUDA needed"
    from nvalchemi_models.models.chi._backends.cute.spec import kernel_package

    return None if kernel_package()[0] is not None else "release kernel package unavailable"


pytestmark = pytest.mark.skipif(_skip_reason() is not None, reason=_skip_reason() or "")

WATCH = ("Arena", "LayerWeights", "AttnOperands", "_Session", "OptimizedPipeline")


@contextmanager
def _no_gc():
    gc.collect()
    torch.cuda.synchronize()
    gc.disable()
    try:
        yield
    finally:
        gc.enable()
        gc.collect()


CLASS = {"default": False, "high_precision": True}  # the route key -> high_precision


@functools.cache
def _construction(mode: str):
    """A random-weight model at the shipped embedding dims and a release width: direct with the dense head group off on its dataset for
    ``crystal`` (the plain lattice route); gradient with it on for ``pbox`` (a periodic sample of a dense dataset: the periodic dense
    route, which captures its step for a gradient head, as the shipped models are)."""
    from nvalchemi_models.models.chi._settings import ChiSettings
    from tests.models.chi._systems import builder_args
    from tests.models.chi._v3_builders import SHIPPED_EMBED_DIMS, base_cfg, heads_spec, v3_cfg

    args = builder_args(
        n_atoms=4096,
        mode="crystal",
        hidden=768,
        intermediate=3072,
        layers=2,
        num_heads=8,
        dense_heads="on" if mode == "pbox" else "off",
    )
    grad = (
        mode == "pbox"
    )  # the periodic dense step captures for a gradient head (periodic_dense.PeriodicDenseSession)
    cfg = {
        **base_cfg(),
        **v3_cfg(args),
        **SHIPPED_EMBED_DIMS,
        "direct_forces": not grad,
        "heads": heads_spec(grad),
    }
    return ChiSettings(**cfg).construction


def _cell(mode: str, n: int, seed: int = 0):
    """crystal: an Al / Si / Fe / Cu fcc crystal; pbox: a periodic H / O box (the periodic dense route); the ``make_spec`` mapping."""
    from tests.models.chi._batches import stack_systems
    from tests.models.chi._release_fakes import chi_inputs
    from tests.models.chi._systems import builder_args, make_system

    structure = "fcc" if mode == "crystal" else "lattice"
    a = builder_args(n_atoms=n, mode="crystal", seed=n + seed, structure=structure)
    a.elements = "13,14,26,29" if mode == "crystal" else "1,8"
    return chi_inputs(stack_systems([make_system(a, "cuda")]))


def _crystal(n: int):
    return _cell("crystal", n, seed=0)


def _allocated() -> int:
    """Allocated CUDA memory after torch's own per-stream cuBLAS workspaces are dropped (a capture stream caches one: torch's, not
    the model's; on a small test model it is a sizeable fraction of what the model adds)."""
    torch.cuda.synchronize()
    clear = getattr(torch._C, "_cuda_clearCublasWorkspaces", None)
    if (
        clear is not None and _live_graphs() == 0
    ):  # never under a live capture: its replays may read a cached workspace
        clear()
    return torch.cuda.memory_allocated()


def _counts() -> dict:
    out = dict.fromkeys(WATCH, 0)
    for o in gc.get_objects():
        t = type(o)
        if t.__name__ in out and (t.__module__ or "").startswith(
            "nvalchemi_models.models.chi._backends.cute.planning"
        ):
            out[t.__name__] += 1
    return out


def _live_graphs() -> int:
    from nvalchemi_models.models.chi._backends.cute.planning import kernel_state as graph_count

    return graph_count.live()


class _Served:
    """A prepared optimized execution together with its snapshot: calling it runs the kernel path, ``runtime`` is the snapshot's release
    runtime, and dropping it drops both (the execution owns the snapshot)."""

    def __init__(self, execution, snapshot):
        self.execution, self.snapshot = execution, snapshot

    def __call__(self, inputs):
        return self.execution(inputs)

    @property
    def runtime(self):
        return self.snapshot.runtime


def _native(cls, mode: str = "crystal", **opts):
    """A fresh native model (random weights) on the kernel path (its optimized execution); ``opts`` are ``OptimizedOptions`` fields set on
    its runtime."""
    from nvalchemi_models.models.chi import ChiModel
    from nvalchemi_models.models.chi.checkpoint import ChiServing

    serving = ChiServing(
        high_precision=CLASS[cls], dense_periodic="image_sum" if mode == "pbox" else None
    )
    execution, snap = optimized(
        ChiModel(_construction(mode), serving=serving, device="cuda").eval()
    )
    rt = snap._ensure_runtime(execution._call_model.periodic_route)
    for k, v in opts.items():
        setattr(rt.options, k, v)
    return _Served(execution, snap)


def _retired_bytes() -> int:
    """The bytes of every retired bundle / package workspace (freed by ``release_retired`` at a zero live-graph count)."""
    from nvalchemi_models.models.chi._backends.cute.planning import kernel_state as bs

    seen: set = set()
    lists = [d.get("_retired") for d in bs.bundle_module_dicts()] + bs._package_retired()
    return sum(bs._tensor_bytes(r, seen) for r in lists if isinstance(r, list))


def _warm(cls, mode, n) -> int:
    """One warm-up cell of the shape (gc on): the process-level workspace caches it allocates are the baseline; returns their bytes."""
    gc.collect()
    torch.cuda.synchronize()
    m = torch.cuda.memory_allocated()
    w = _native(cls, mode)
    b = _cell(mode, n)
    for _ in range(3):
        w(b)
    del w, b
    gc.collect()
    torch.cuda.synchronize()
    return torch.cuda.memory_allocated() - m


CELLS = [
    ("default", "crystal", 2048),
    ("high_precision", "crystal", 2048),
    ("default", "pbox", 4096),
    ("high_precision", "pbox", 4096),
]


@pytest.mark.parametrize("cls,mode,n", CELLS, ids=[f"{class_id(c)}-{m}{n}" for c, m, n in CELLS])
def test_dropped_model_frees_by_refcount(cls, mode, n, monkeypatch, record_property):
    from nvalchemi_models.models.chi._backends.cute.planning import kernel_state as bundle_state

    cache = _warm(cls, mode, n)
    print(
        f"CACHE_BASELINE {torch.cuda.get_device_name()} {cls} {mode}{n}: {cache / 2**30:.2f} GiB",
        flush=True,
    )
    record_property("cache_baseline_gib", round(cache / 2**30, 3))
    runs = []
    real = bundle_state.release_retired
    monkeypatch.setattr(
        bundle_state, "release_retired", lambda *a, **k: runs.append(1) or real(*a, **k)
    )
    with _no_gc(), torch.no_grad():
        c0, g0, m0 = _counts(), _live_graphs(), _allocated()
        w = _native(cls, mode)
        b = _cell(mode, n)
        for _ in range(3):  # call 2 captures, call 3 replays
            out = w(b)
        torch.cuda.synchronize()
        g1, m1 = _live_graphs(), _allocated()
        assert g1 > g0, "the cell captured no graph"
        n_runs = len(runs)
        del w, out
        torch.cuda.synchronize()
        c2, g2, m2, ret = _counts(), _live_graphs(), _allocated(), _retired_bytes()
    rec = {
        "added_gib": (m1 - m0) / 2**30,
        "left_gib": (m2 - m0) / 2**30,
        "graphs": (g0, g1, g2),
        "objects": c2,
        "retired": ret,
    }
    assert c2 == c0, rec
    assert g2 == g0, rec
    if (
        g0 == 0
    ):  # the count reached 0 at the drop: graph_count.dropped ran release_retired, and nothing is left retired
        assert len(runs) > n_runs and ret == 0, (runs, n_runs, rec)
    assert m2 - m0 <= 0.05 * (m1 - m0), rec


def test_reset_and_eviction_never_double_decrement():
    """An explicit drop path (an eviction past ``max_cached_buckets``; ``reset_periodic_dense``, which closes the periodic dense session)
    and the graph's own finalizer count each graph once: the live count never goes below its value before the model, and is back to it."""
    with _no_gc(), torch.no_grad():
        g0 = _live_graphs()
        w = _native("default", "pbox", max_cached_buckets=1)
        trace = [g0]
        for n in (
            1024,
            1024,
            1536,
            1536,
            1024,
            1024,
        ):  # A, A (capture), B, B (capture: evicts A), A, A (recapture: evicts B)
            w(_cell("pbox", n))
            torch.cuda.synchronize()
            trace.append(_live_graphs())
        st = dict(w.runtime.pd_stats)
        assert st.get("captures", 0) >= 3, st
        assert max(trace) == g0 + 1 and min(trace) == g0, (
            trace
        )  # one live capture at a time (max_cached 1), never below g0
        w.runtime.reset_periodic_dense()
        torch.cuda.synchronize()
        trace.append(_live_graphs())
        del w
        torch.cuda.synchronize()
        trace.append(_live_graphs())
    assert trace[-2] == g0 and trace[-1] == g0, (trace, st)


def test_reset_returns_memory_to_the_preload_value():
    """``reset_periodic_dense`` (the session close + ``bundle_state.release_all``) and a drop return the memory to within 3 % of what the
    model added, the process-level workspace caches included (no warm-up baseline here)."""
    gc.collect()
    torch.cuda.synchronize()
    with torch.no_grad():
        m0 = _allocated()
        w = _native("default", "pbox")
        b = _cell("pbox", 4096)
        for _ in range(3):
            out = w(b)
        torch.cuda.synchronize()
        m1 = _allocated()
        del out, b
        w.runtime.reset_periodic_dense()
        del w
        gc.collect()
        torch.cuda.synchronize()
        m2 = _allocated()
    assert m2 - m0 <= 0.03 * (m1 - m0), {
        "added_gib": (m1 - m0) / 2**30,
        "left_gib": (m2 - m0) / 2**30,
    }


def test_a_held_captured_step_outlives_the_model_and_replays_bitwise():
    """Supported: a caller may keep a captured step (``CapturedPipeline``) after dropping the model / runtime / pipeline. The graph keeps
    every tensor it reads alive (the session's arena is pinned by the graph; the DAG holds the weights), so a replay is exact; dropping the
    step then frees the session by refcount. Freed allocator blocks are poisoned in between, so a read of freed memory would show."""
    _warm(
        "default", "crystal", 2048
    )  # the process-level workspace caches go into the baseline (alone or first on an xdist worker)
    with _no_gc(), torch.no_grad():
        c0, g0, m0 = _counts(), _live_graphs(), _allocated()
        w = _native("default")
        b = _crystal(2048)
        for _ in range(3):
            w(b)
        torch.cuda.synchronize()
        m1 = _allocated()
        (bk,) = (x for x in w.runtime._buckets.values() if x.captured is not None)
        cap = bk.captured
        ref = cap.replay().energy.clone()
        del w, bk
        torch.cuda.synchronize()
        poison = torch.full(
            (int(1.5 * 2**30) // 4,), float("nan"), device="cuda"
        )  # reuses freed blocks, if any were freed under the graph
        del poison
        e = cap.replay().energy
        torch.cuda.synchronize()
        assert torch.equal(e, ref), (e, ref)
        del cap, e
        torch.cuda.synchronize()
        c2, g2, m2 = _counts(), _live_graphs(), _allocated()
    assert c2 == c0 and g2 == g0, (c2, g2)
    assert m2 - m0 <= 0.05 * (m1 - m0) + ref.numel() * ref.element_size(), (m0, m1, m2)


def test_a_held_periodic_capture_outlives_the_model_and_replays_bitwise():
    """The periodic dense attention references its step weakly (the step owns it): a caller that keeps only a ``CapturedTableStep`` after
    dropping the model, runtime, session and pipeline still replays it (energy bit for bit, forces within the replay-to-replay control: the capture holds its step strongly, the step its
    bundle / arenas / attention; freed allocator blocks are poisoned in between), and dropping the capture then frees everything."""
    with _no_gc(), torch.no_grad():
        c0, g0 = _counts(), _live_graphs()
        w = _native("default", "pbox")
        b = _cell("pbox", 1024)
        for _ in range(3):
            w(b)
        torch.cuda.synchronize()
        sess = w.runtime._pd_session
        caps = list(sess._caps.values())
        assert caps, dict(w.runtime.pd_stats)
        cap = caps[0]
        pos, cell = cap.pos_buf[: cap.n_in].clone(), cap.cell_buf.clone()
        e0, f0, _s0 = cap.run(pos, cell)
        e0, f0 = e0.clone(), f0.clone()
        # the control: the default class's replay-to-replay force noise (the energy is bitwise); the largest of 16 replays against the first, not 3:
        # its spread is ~1e-2 eV/A on H100 (up to ~2e-2 on GB300) and varies between processes, so a 3-replay control can come out at half of it
        ctl = max(float((cap.run(pos, cell)[1] - f0).abs().max()) for _ in range(16))
        del w, b, sess, caps
        torch.cuda.synchronize()
        assert _live_graphs() >= g0 + 1  # the held capture's graph
        poison = torch.full((int(1.5 * 2**30) // 4,), float("nan"), device="cuda")
        del poison
        e1, f1, _s1 = cap.run(pos, cell)
        torch.cuda.synchronize()
        df = float((f1 - f0).abs().max())
        assert torch.equal(e1, e0), (
            e1,
            e0,
        )  # a read of a freed / NaN-poisoned block would show here and in the finite check
        assert bool(torch.isfinite(f1).all()), "non-finite forces after the drop"
        assert df <= max(2.0 * ctl, 2e-2), (df, ctl)
        del cap, e1, f1, _s0, _s1
        torch.cuda.synchronize()
        c2, g2 = _counts(), _live_graphs()
    assert c2 == c0 and g2 == g0, (c2, c0, g2, g0)


def _fused_embedding_weight_entries() -> dict:
    """The entries of every FUSED_EMBEDDING weight-derived cache (``_backends/cute/embedding/fused.py::_WEIGHT_CACHES``) of the loaded arch entries and siblings."""
    from nvalchemi_models.models.chi._backends.cute.embedding import fused as fused_embedding

    out: dict = {}
    for m in (
        fused_embedding.weight_cache_modules()
    ):  # the entries, siblings and the per-arch modules an arch_entry loads
        for name in fused_embedding._WEIGHT_CACHES:
            d = getattr(m, name, None)
            if isinstance(d, dict) and d:
                key = f"{getattr(m, '__name__', '?')}.{name}"
                out[key] = out.get(key, 0) + len(d)
    return out


def _seeded_native(cls, seed: int = 7):
    torch.manual_seed(seed)
    return _native(cls)


@pytest.mark.parametrize("cls", ["default", "high_precision"], ids=class_id)
def test_weight_caches_die_with_the_weights_and_an_address_reuse_recomputes(cls):
    """The FUSED_EMBEDDING weight-derived caches (keyed on the weights' ids / addresses) hold their weights weakly and drop an entry when its weights
    die: a dropped model leaves no entry behind. A second model with the same weights, built right after (its weights reuse the freed
    addresses / ids), prepares its own planes and computes the first model's energy bit for bit."""
    with _no_gc(), torch.no_grad():
        base = _fused_embedding_weight_entries()
        w = _seeded_native(cls)
        b = _crystal(256)
        e0 = w(b)["energy"].detach().clone()
        w(b)
        held = _fused_embedding_weight_entries()
        if (
            torch.cuda.get_device_capability()[0] >= 9
        ):  # the sm90 / sm100 entries cache weight planes; sm80's prepares per call
            assert held != base, (
                "the cell prepared no FUSED_EMBEDDING weight entry: vacuous",
                base,
                held,
            )
        del w
        torch.cuda.synchronize()
        assert _fused_embedding_weight_entries() == base, (
            "entries of the dropped model's weights are left",
            base,
        )
        w = _seeded_native(cls)
        e1 = w(b)["energy"].detach().clone()
        assert torch.equal(e1, e0), (e0, e1)
        del w
        torch.cuda.synchronize()
        assert _fused_embedding_weight_entries() == base


@pytest.mark.parametrize("cls", ["default", "high_precision"], ids=class_id)
def test_a_held_capture_keeps_the_weight_entries_alive(cls):
    """A capture kept after its model is dropped holds the weights, so the FUSED_EMBEDDING weight entries its graph reads stay (the weight-death
    callbacks drop an entry outright, which is safe only because no live graph can outlive the weights it reads). The entry count is
    unchanged while the capture exists, a replay is bitwise, and dropping the capture then drops the entries."""
    with _no_gc(), torch.no_grad():
        base = _fused_embedding_weight_entries()
        w = _native(cls)
        b = _crystal(2048)
        for _ in range(3):
            w(b)
        torch.cuda.synchronize()
        held = _fused_embedding_weight_entries()
        (bk,) = (x for x in w.runtime._buckets.values() if x.captured is not None)
        cap = bk.captured
        ref = cap.replay().energy.clone()
        del w, bk
        torch.cuda.synchronize()
        assert _fused_embedding_weight_entries() == held, (
            "an entry died under a live capture",
            held,
            _fused_embedding_weight_entries(),
        )
        poison = torch.full((int(1.5 * 2**30) // 4,), float("nan"), device="cuda")
        del poison
        e = cap.replay().energy
        torch.cuda.synchronize()
        assert torch.equal(e, ref), (e, ref)
        del cap, e
        torch.cuda.synchronize()
        assert _fused_embedding_weight_entries() == base, (
            "entries left after the capture was dropped",
            base,
        )
