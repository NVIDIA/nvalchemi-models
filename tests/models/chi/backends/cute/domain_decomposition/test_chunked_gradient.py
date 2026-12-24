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
"""The row-chunked gradient step of ``DomainStep`` (``gradient_row_chunk_size`` with a gradient head) on CPU / gloo (reference routes, tiny model):
forces and energy equal the one-call gradient step at worlds 1 and 2, with chunks of 128 (disjoint), 384 on one rank (the moved-back last chunk: zero seeds on its
overlap rows) and a cut at row 200 of the 256 owned rows on two ranks (an interior overlap plus a moved-back tail), a periodic crystal (list heads) and a non-periodic cluster (dense attention heads live), for the global-input and the owned-input steps.

Both sides run in exact fp32 (the reference attention's bf16 operand rounding off): chunking changes the GEMM shapes (M = chunk rows), and with the
rounding on a last-bit difference flips a bf16 rounding of q / k / v."""

from __future__ import annotations

import gc
import inspect
import os
import pickle
import tempfile
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from nvalchemi_models.models.chi._backends.cute.domain_decomposition import (
    chunked_gradient as chunked_module,  # noqa: E402
)
from nvalchemi_models.models.chi._backends.cute.domain_decomposition import (
    step as step_module,  # noqa: E402
)
from nvalchemi_models.models.chi._backends.cute.domain_decomposition.context import (
    partition_rows,  # noqa: E402
)
from nvalchemi_models.models.chi._backends.cute.domain_decomposition.options import (  # noqa: E402
    DomainDecompositionOptions,
)
from nvalchemi_models.models.chi._layers.attention.list_attention import (  # noqa: E402
    set_operand_rounding,
)
from tests.models.chi.backends.cute.domain_decomposition._tiny_pipelines import (  # noqa: E402
    SPEC,
    N,
    cluster_system,
    crystal_pipeline,
    crystal_system,
    dense_heads_pipeline,
    shortcut_pipeline,
)

DomainStep = step_module.DomainStep


def _put(q, obj):
    """Send ``obj`` to the parent by value (plain pickle bytes): no torch storage crosses the processes as a shared handle."""
    q.put(pickle.dumps(obj))


def _get(q, timeout):
    return pickle.loads(q.get(timeout=timeout))  # noqa: S301  the ranks of this test queued it


def _check_compact_lists():
    """Wrap the step's local geometry build: every compact geometry is built twice (stored lists / compact) and the compact one's rebuilt spans
    (chunk-aligned and ragged) must equal the stored lists BIT FOR BIT (the same builder call over the same columns); wrap the chunk set build: every
    chunk's rebuilt list columns and per-column arrays equal the stored per-chunk copy. Returns ``(seen, undo)``: the counters, and the call that unwraps both builds."""
    orig, seen = step_module.build_local_geometry, {"geometries": 0, "spans": 0}

    def wrapped(*args, **kw):
        geo = orig(*args, **kw)
        if not kw.get("compact_lists"):
            return geo
        full = orig(*args, **{**kw, "compact_lists": False}).g
        src = geo.g["_lists"]
        nr = int(full["nbr_dist"].shape[1])
        assert "nbr_dist" not in geo.g and src.width == int(full["nbr_dist"].shape[-1])
        assert torch.equal(geo.g["att_nbr_col"], full["att_nbr_col"]) and torch.equal(
            geo.nbr_cnt, orig(*args, **kw).nbr_cnt
        )
        for r0, n in [
            (0, min(128, nr)),
            (nr - min(100, nr), min(100, nr)),
            (min(37, nr - 1), min(200, nr - min(37, nr - 1))),
        ]:
            nd, ndist = src.rows(r0, n)
            assert torch.equal(nd, full["nbr_disp"][0, r0 : r0 + n]) and torch.equal(
                ndist, full["nbr_dist"][0, r0 : r0 + n]
            )
            seen["spans"] += 1
        seen["geometries"] += 1
        return geo

    orig_cs = chunked_module.build_chunk_set

    def wrapped_cs(g, *args, **kw):
        cs = orig_cs(g, *args, **kw)
        if "_lists" in g:
            ref = orig_cs({k: v for k, v in g.items() if k != "_lists"}, *args, **kw)
            for a, b in zip(cs.chunks, ref.chunks, strict=True):
                assert "att_nbr_col" not in a.g and torch.equal(
                    a.g["_att_cols"].build(), b.g["att_nbr_col"][0]
                )
                built = a.g["_colgeom"].build()
                assert "att_pos" not in a.g and all(
                    torch.equal(built[k], b.g[k])
                    for k in ("pos", "sid", "col_amask", "att_pos", "att_sid", "att_col_amask")
                )
                seen["chunk_cols"] = seen.get("chunk_cols", 0) + 1
        return cs

    step_module.build_local_geometry = wrapped
    chunked_module.build_chunk_set = wrapped_cs

    def undo():
        step_module.build_local_geometry = orig
        chunked_module.build_chunk_set = orig_cs

    return seen, undo


def _arm(chunk, cuts=(), **opts):
    """One arm of a multi-arm run: the gradient row chunk, the forced interior cuts and the step options."""
    return (chunk, tuple(cuts), tuple(sorted(opts.items())))


def _worker(rank, world, path, q, kind, arms):
    """One process of the ranks: the system and pipeline of ``kind`` built once, then one gradient step per arm (every arm of a run shares the spawn, the import and the pipeline build)."""
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=f"file://{path}", rank=rank, world_size=world)
    set_operand_rounding(False)
    ds = torch.zeros(1, dtype=torch.int64)
    if kind == "dense":
        pipe, (pos, cell, z), pbc = (
            dense_heads_pipeline(SPEC),
            cluster_system(),
            torch.zeros(3, dtype=torch.bool),
        )
    elif kind == "shortcut":  # the dense embedding group live, inside the list cutoff
        pipe, (pos, cell, z), pbc = (
            shortcut_pipeline(SPEC),
            cluster_system(),
            torch.zeros(3, dtype=torch.bool),
        )
    else:
        pipe, (pos, cell, z), pbc = (
            crystal_pipeline(SPEC),
            crystal_system(),
            torch.ones(3, dtype=torch.bool),
        )
    results = []
    for chunk, cuts, opts_items in arms:
        opts = dict(opts_items)
        checked, undo = _check_compact_lists() if opts.pop("check_lists", False) else (None, None)
        options = DomainDecompositionOptions(
            neighbor_slots=128,
            gradient_row_chunk_size=chunk,
            gradient_activations="recompute",
            **opts,
        )
        step = DomainStep(pipe, rank, world, options=options)
        if cuts:  # interior overlaps: a chunk that would straddle a cut is moved back over its predecessor
            step._chunk_cuts = lambda geo, nr, ch, cuts=cuts: list(cuts)
        gc.collect()
        gc.disable()  # cyclic garbage of the step stays until the explicit collect below
        if kind == "local":
            sl = slice(*partition_rows(N, world)[rank : rank + 2])
            out = step.run_gradient_local(
                pos[sl].contiguous(), z[sl].contiguous(), N, cell, pbc, ds
            )
        else:
            out = step.run_gradient(pos, cell, pbc, z, ds)
        gc.set_debug(gc.DEBUG_SAVEALL)
        gc.collect()
        cyclic = sorted(
            {
                f"{o.__module__}.{o.__qualname__}"
                for o in gc.garbage
                if inspect.isfunction(o) and (o.__module__ or "").startswith("nvalchemi_models.")
            }
        )
        gc.set_debug(0)
        gc.garbage.clear()
        gc.enable()
        if checked is not None:
            undo()
            assert (
                checked["geometries"] >= 1
                and checked["spans"] >= 2
                and checked.get("chunk_cols", 0) >= 2
            ), checked
        results.append((rank, out.energy, out.forces, out.stress, out.ctx.row0, out.ctx.nr, cyclic))
        del step, out
    _put(q, results)
    dist.destroy_process_group()


def _run(world, kind, *arms):
    """The result rows of every arm, one spawn: ``[rows of arm 0, rows of arm 1, ...]``, each sorted by row0."""
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "rdv")
        ps = [
            ctx.Process(target=_worker, args=(r, world, path, q, kind, list(arms)))
            for r in range(world)
        ]
        for p in ps:
            p.start()
        per_rank = [_get(q, timeout=1800) for _ in range(world)]
        for p in ps:
            p.join()
    return [sorted((r[i] for r in per_rank), key=lambda row: row[4]) for i in range(len(arms))]


def _close(ref, got):
    for a, b in zip(ref, got, strict=True):
        assert a[4] == b[4] and a[5] == b[5]
        assert float((a[1] - b[1]).abs().max() / a[1].abs().max()) < 1e-5  # energy
        assert float((a[2] - b[2]).norm() / a[2].norm()) < 1e-4  # forces
        assert float((a[2] - b[2]).abs().max() / a[2].abs().max()) < 1e-3
        if a[3] is not None:
            assert (
                float((a[3] - b[3]).abs().max() / a[3].abs().max().clamp_min(1e-12)) < 1e-4
            )  # stress


_TAIL = _arm(
    128, cuts=(200,)
)  # two ranks own 256 rows each: a cut at row 200 makes an interior overlap and a moved-back last chunk
_LEVERS = [
    {"gradient_checkpoint_every_layers": 2},
    {"gradient_inputs_owned_only": True},
    {"gradient_checkpoint_every_layers": 2, "gradient_inputs_owned_only": True},
    {"gradient_inputs_on_host": True},
]
_STATIC = {
    "halo_capacity_lower": 640,
    "halo_capacity_upper": 384,
}  # above any rank's halo of the 512-atom cell


def test_row_chunked_gradient_step_on_one_rank_matches_the_one_call_step():
    """Periodic crystal, 512 rows on 1 rank, chunk 384: 2 chunks, the last one moved back over its predecessor (zero seeds on its overlap rows)."""
    ref, got = _run(1, "crystal", _arm(0), _arm(384))
    _close(ref, got)


def test_row_chunked_gradient_step_on_a_crystal_matches_the_one_call_step():
    """Periodic crystal on 2 ranks (256 rows each, a real halo exchange), all against the one-call step: chunk 128 (2 disjoint chunks); a cut at row 200 (chunks (start, first fresh row) = (0, 0)
    (72, 56) (200, 0) (128, 72): every overlapping chunk writes only its fresh rows forward and seeds only them backward); the offload's STREAMED forward (every layer's output rows go chunk by chunk
    to the host buffer, the next full input is built from the host after the current one is released) with the overlapping chunks, with and without segment recompute. The column backward's pieces and
    dpos hand-off stop at each chunk's live range (the dead slack against the shared capacities contributes exactly zero): the disjoint chunks leave the one-call energy and forces."""
    ref, disjoint, overlap, host, host_ckpt = _run(
        2,
        "crystal",
        _arm(0),
        _arm(128),
        _arm(128, cuts=(200,)),
        _arm(128, cuts=(200,), gradient_inputs_on_host=True),
        _arm(
            128,
            cuts=(200,),
            gradient_checkpoint_every_layers=2,
            gradient_inputs_owned_only=True,
            gradient_inputs_on_host=True,
        ),
    )
    for got in (disjoint, overlap, host, host_ckpt):
        _close(ref, got)


def test_row_chunked_gradient_step_with_dense_attention_heads():
    """Non-periodic cluster, dense attention heads live: the dense heads' column-sized dpos rides the chunk's column cotangent (scatter-added into the rank buffer, one reverse exchange per layer),
    and the column backward stops at each chunk's live range (the dead slack against the shared capacities contributes exactly zero)."""
    ref, got = _run(2, "dense", _arm(0), _arm(128))
    _close(ref, got)


def test_row_chunked_gradient_step_with_the_dense_embedding_group_live():
    """Non-periodic cluster with the dense embedding group live through the list shortcut: the per-chunk embedding forward / backward take the gradient step's embedding options; chunked (a
    moved-back tail) equals unchunked."""
    ref, got = _run(2, "shortcut", _arm(0), _TAIL)
    _close(ref, got)


def test_row_chunked_gradient_step_with_owned_inputs_and_the_saved_input_levers():
    """``run_gradient_local`` (owned atoms only, neighbor-exchange halo) chunked equals unchunked, and the saved-input memory levers (``gradient_checkpoint_every_layers``: segment recompute from every
    k-th layer input; ``gradient_inputs_owned_only``: owned atoms kept, halo rebuilt by the forward's exchange; ``gradient_inputs_on_host``: kept inputs on the host) replay the forward's calls in its
    order: energy, forces and stress equal the default (keep every input whole), on 2 ranks with a moved-back last chunk. To the fp32 floor, not bit for bit: the default chunked step itself is not
    bitwise run to run on CPU / gloo. No function of the chunked steps ends in cyclic garbage: a self-referencing closure pinned the call's frame (the layer-session arena, the key buffer, the last
    hidden rows) until a generation-2 collection."""
    ref, tail, *levers = _run(
        2, "local", _arm(0), _TAIL, *[_arm(128, (200,), **lv) for lv in _LEVERS]
    )
    _close(ref, tail)
    for got in levers:
        _close(tail, got)
    for arm in (tail, levers[2]):
        for row in arm:
            assert row[6] == [], f"cyclic garbage functions: {row[6]}"


def test_row_chunked_gradient_step_with_rebuilt_lists_and_real_column_buffers():
    """The compact rank geometry (list columns and counts kept, ``nbr_disp`` / ``nbr_dist`` rebuilt per chunk and use): its rebuilt spans equal the stored lists bit for bit (periodic crystal: image
    shifts != 0), and energy / forces equal the one-call step (2 ranks; alone, with the saved-input levers, and with interior overlapping chunks: the fold takes the fresh rows' slice of the chunk's
    rebuilt lists). The rank-column buffers hold the real columns only (no dead front / tail columns of the static capacities, the padding receive slots on a dump row): the static capacities with the
    fixed-shape exchange, alone and with the saved-input levers, equal the one-call step."""
    levers = {"gradient_checkpoint_every_layers": 2, "gradient_inputs_owned_only": True}
    ref, *arms = _run(
        2,
        "local",
        _arm(0),
        _arm(128, check_lists=True),
        _arm(128, check_lists=True, **levers),
        _arm(128, (200,), check_lists=True),
        _arm(128, (200,), **_STATIC),
        _arm(128, (200,), **_STATIC, **levers),
    )
    for got in arms:
        _close(ref, got)


def _teardown_worker(path, q):
    import weakref

    dist.init_process_group("gloo", init_method=f"file://{path}", rank=0, world_size=1)
    set_operand_rounding(False)
    pipe, (pos, cell, z), pbc = (
        crystal_pipeline(SPEC),
        crystal_system(),
        torch.ones(3, dtype=torch.bool),
    )
    pos, z = (
        pos[:256].contiguous(),
        z[:256].contiguous(),
    )  # a 256-atom fragment of the crystal: two chunks of 128 are all the arena logic needs
    ds = torch.zeros(1, dtype=torch.int64)
    options = DomainDecompositionOptions(
        neighbor_slots=128, gradient_row_chunk_size=128, gradient_activations="recompute"
    )
    step = DomainStep(pipe, 0, 1, options=options)
    step.run_gradient(pos, cell, pbc, z, ds)
    arenas = [weakref.ref(s.arena) for s in step.bundle._sessions.values()]
    gc.collect()
    gc.disable()
    del step
    alive = sum(a() is not None for a in arenas)
    gc.enable()
    _put(q, (len(arenas), alive))
    dist.destroy_process_group()


def test_discarded_gradient_step_frees_its_arenas_without_gc():
    """A discarded ``DomainStep`` frees its layer-session arenas by reference count (``close`` from ``__del__`` breaks the plans' arena-view cycles): a
    multi-arm driver would otherwise keep every discarded step's arenas until a cyclic collection."""
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    with tempfile.TemporaryDirectory() as d:
        p = ctx.Process(target=_teardown_worker, args=(os.path.join(d, "rdv"), q))
        p.start()
        n, alive = _get(q, timeout=1800)
        p.join()
    assert n > 0 and alive == 0, f"{alive} of {n} arenas alive after del (cyclic garbage)"


def test_gradient_activations_full_is_refused_with_row_chunks():
    """The row-chunked step keeps every layer input and recomputes: an explicit ``gradient_activations='full'`` with a gradient row chunk is refused (the default
    and ``'recompute'`` pass)."""
    st = DomainStep.__new__(DomainStep)
    st.pipe = SimpleNamespace(spec=None, device=None)
    st.row_chunk_size = 256
    st._gradient_activations_asked = "full"
    P = SimpleNamespace(ctx=None, geo=None, halo=None, nr=512, nc=512)
    with pytest.raises(ValueError, match="applies only to the unchunked step"):
        st._forward_gradient_impl(P, None, None, None, None, None)


def test_deferred_check_raises_at_the_next_boundary():
    """``defer_check`` only accumulates on the device (no host read on the step's path, capture-safe); ``check_deferred`` (run at the next epoch boundary /
    single-point call) raises once any counter is non-zero."""
    st = DomainStep.__new__(DomainStep)
    st._deferred, st.world, st.group = {}, 1, None
    st.defer_check("compact columns", torch.tensor(0))
    st.check_deferred()
    st.defer_check("compact columns", torch.tensor(3))
    with pytest.raises(RuntimeError, match="compact columns"):
        st.check_deferred()
