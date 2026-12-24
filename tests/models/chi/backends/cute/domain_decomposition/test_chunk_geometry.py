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
"""Host-side layout of the row-chunked domain step on CPU (no process group: one rank of a 2-rank partition built from the full system): the chunk starts, the chunk-local key columns, the in-place frontier, the reach marks,
the owned-first column ids, and the chunk-key staging (the ``src`` override of the in-place forward, the staging plan against the per-window copies, the batched gather)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from nvalchemi_models.models.chi._backends.cute.domain_decomposition import (
    step as step_module,  # noqa: E402
)
from nvalchemi_models.models.chi._backends.cute.domain_decomposition.context import (  # noqa: E402
    DomainContext,
    rank_columns,
)
from nvalchemi_models.models.chi._backends.cute.domain_decomposition.geometry import (  # noqa: E402
    build_chunk_set,
    build_rank_geometry,
    chunk_caps,
    chunk_frontier,
    chunk_marks,
    chunk_starts,
    frontier_reads,
    layer_geometry,
    owned_first_columns,
)
from nvalchemi_models.models.chi._backends.cute.layers.stage import LayerBundle  # noqa: E402
from tests.models.chi.backends.cute.domain_decomposition._tiny_pipelines import (  # noqa: E402
    cluster_system,
    crystal_pipeline,
    crystal_system,
    dense_heads_pipeline,
)

N = 1024  # the geometry tests use the wide fixtures: a chunk's reach is then a strict subset of the rank's columns (the 512-atom fixtures are nearly all reach)
CRYSTAL, CLUSTER = (16, 8, 8), (8, 8, 16)
CHUNK = 128
DENSE_CUTOFF = 12.0


def _rank_geometry(pipe, pos, cell, pbc, *, dense=False):
    """Rank 0 of 2: its columns and geometry (list heads, or the dense heads live over the 12 A dense reach)."""
    ctx = DomainContext.build(0, 2, N)
    lc = float(pipe.layers[0].list_cutoff)
    rc = rank_columns(pos, cell, pbc, ctx, lc, DENSE_CUTOFF if dense else None)
    geo = build_rank_geometry(
        rc, pos=pos, cell=cell, pbc=pbc, sid=torch.zeros(N, dtype=torch.int32), head_mask=torch.ones(N, pipe.spec.heads),
        dense_live=torch.ones(N, dtype=torch.int32) if dense else None, list_cutoff=lc, dense_cutoff=DENSE_CUTOFF, slots=128, live_capacity=True,
    )  # fmt: skip
    return ctx, geo


def _layer_session(pipe, geo, rows, cols, dense):
    return LayerBundle(pipe.precision, pipe.spec, pipe.consts, weights=pipe.layers, arch=pipe.arch, native=pipe.native, device=pipe.device).session(
        rows=rows, packs=1, samples=1, slots=int(geo.g["nbr_dist"].shape[-1]), dense_dead=not dense, cols=cols,
    )  # fmt: skip


def test_chunk_starts_fresh_spans_partition_the_rows():
    """``chunk_starts``: chunks laid end to end; one that would straddle a cut (or run past ``nr``) is moved back to end there; the fresh spans tile the rows."""
    assert chunk_starts(512, 128) == [(0, 0), (128, 0), (256, 0), (384, 0)]
    assert chunk_starts(512, 384) == [(0, 0), (128, 256)]
    st = chunk_starts(512, 128, cuts=[200])
    assert st == [(0, 0), (72, 56), (200, 0), (328, 0), (384, 72)]
    spans = [(r0 + f, r0 + 128) for r0, f in st]
    assert (
        spans[0][0] == 0
        and spans[-1][1] == 512
        and all(a[1] == b[0] for a, b in zip(spans, spans[1:], strict=False))
    )


def test_in_place_frontier_serves_every_read_its_old_value():
    """The in-place hidden buffer (``chunk_frontier`` / ``frontier_reads``): emulate one layer on version tags -- X holds version 0, each chunk saves its frontier rows, gathers its key columns through the patched ``src`` (and its
    overlap block rows), then writes version 1 into its fresh rows. Every read must see version 0 (what the two-buffer forward reads), on a real ChunkSet with interior overlaps (cuts) and slots reused."""
    pipe = crystal_pipeline()
    pos, cell, _ = crystal_system(CRYSTAL)
    ctx, geo = _rank_geometry(pipe, pos, cell, torch.ones(3, dtype=torch.bool))
    nr = ctx.nr
    starts = chunk_starts(nr, CHUNK, cuts=[200])
    row0, above, counts = chunk_caps(geo.g, nr, CHUNK, dense=False, starts=starts)
    sess = _layer_session(pipe, geo, CHUNK, row0 + CHUNK + above, dense=False)
    g = sess.geom(geo.g)
    cs = build_chunk_set(
        g,
        nr,
        CHUNK,
        dense=False,
        dense_cutoff=DENSE_CUTOFF,
        row0=row0,
        above_cap=above,
        counts=counts,
        starts=starts,
    )
    fr = chunk_frontier(geo.g, nr, CHUNK, starts, dense=False)
    rank_row0 = int(geo.att_row0)
    ncr = int(g["att_pos"].shape[1])
    assert (
        0 < fr.nf < nr and fr.max_live == fr.nf
    )  # slots are needed and reused down to the live maximum
    ver = torch.zeros(ncr + fr.nf, dtype=torch.long)
    ver[ncr:] = -1  # an unsaved slot reads as -1
    for ci, cg in enumerate(cs.chunks):
        rows_s, slots_s = fr.saves[ci]
        ver[ncr + slots_s] = ver[rank_row0 + rows_s]
        read_pos, idx, blk = frontier_reads(cg, ci, fr, rank_row0, nr, ncr)
        src = cg.src.index_put((read_pos,), idx) if read_pos.numel() else cg.src
        lo, hi = int(cg.lo), int(cg.hi)
        keys = torch.cat([torch.arange(lo, cg.row0), torch.arange(cg.row0 + cg.rows, hi)])
        keys = keys[cg.live[keys]]
        assert bool((ver[src[keys]] == 0).all()), (
            f"chunk {ci}: a key column read a new or unsaved value"
        )
        assert bool((ver[blk] == 0).all()) and int(blk.numel()) == cg.fresh0
        assert bool((ver[rank_row0 + cg.r0 + cg.fresh0 : rank_row0 + cg.r0 + cg.rows] == 0).all())
        ver[rank_row0 + cg.r0 + cg.fresh0 : rank_row0 + cg.r0 + cg.rows] = (
            1  # this chunk writes its fresh rows in place
        )
    assert bool((ver[rank_row0 : rank_row0 + nr] == 1).all())


def test_chunk_set_columns_are_the_reach_of_the_chunk_rows():
    """The chunk layout of ``build_chunk_set``: globally ordered (a subsequence of the rank's attention layout), the chunk rows the block at a 128-aligned ``row0``, every list slot of the chunk rows names a chunk column holding the same rank
    column, dead columns far / sample -1, and the columns beyond the reach are not there (the key side is chunk-sized)."""
    pipe = crystal_pipeline()
    pos, cell, _ = crystal_system(CRYSTAL)
    ctx, geo = _rank_geometry(pipe, pos, cell, torch.ones(3, dtype=torch.bool))
    row0, above, counts = chunk_caps(geo.g, ctx.nr, CHUNK, dense=False)
    assert row0 % 128 == 0 and above % 128 == 0 and above >= 128
    g = _layer_session(pipe, geo, CHUNK, row0 + CHUNK + above, dense=False).geom(geo.g)
    cs = build_chunk_set(
        g,
        ctx.nr,
        CHUNK,
        dense=False,
        dense_cutoff=DENSE_CUTOFF,
        row0=row0,
        above_cap=above,
        counts=counts,
    )
    assert [(c.r0, c.fresh0) for c in cs.chunks] == chunk_starts(ctx.nr, CHUNK)
    a_rank = g["att_nbr_col"][0]
    ncr = int(g["att_pos"].shape[1])
    for c in cs.chunks:
        assert c.ncols == cs.cols_cap and c.row0 == row0
        assert bool((c.src[row0 : row0 + CHUNK] == geo.att_row0 + c.r0 + torch.arange(CHUNK)).all())
        cols = c.cols
        assert bool((cols[1:] > cols[:-1]).all())  # globally ordered
        assert int(cols.numel()) < ncr  # chunk-local: not the rank's whole column set
        ac = c.g["att_nbr_col"][0].long()
        assert bool(
            (c.src[ac] == a_rank[c.r0 : c.r0 + CHUNK].long()).all()
        )  # every slot names the same rank column
        assert bool((c.g["att_pos"][0][~c.live] == 1.0e6).all()) and bool(
            (c.g["att_sid"][0][~c.live] == -1).all()
        )
        assert (
            c.lo is not None
            and bool(c.live[: c.lo].logical_not().all())
            and bool(c.live[c.hi :].logical_not().all())
        )


@pytest.mark.parametrize("dense", [False, True])
def test_chunk_marks_once_give_the_same_frontier_caps_and_chunk_set(dense):
    """``chunk_marks`` (the reach marks once per step) handed to ``chunk_frontier`` / ``chunk_caps`` / ``build_chunk_set`` as ``marks=`` gives bitwise the same plan, capacities and chunk geometries as each recomputing them (list heads on the periodic
    system; dense heads live on the non-periodic cluster), with interior overlaps (cuts)."""
    if dense:
        pipe = dense_heads_pipeline()
        pos, cell, _ = cluster_system(CLUSTER)
    else:
        pipe = crystal_pipeline()
        pos, cell, _ = crystal_system(CRYSTAL)
    ctx, geo = _rank_geometry(pipe, pos, cell, torch.tensor([not dense] * 3), dense=dense)
    nr = ctx.nr
    starts = chunk_starts(nr, CHUNK, cuts=[200])
    marks = chunk_marks(geo.g, nr, CHUNK, starts, dense=dense, dense_cutoff=DENSE_CUTOFF)
    a = chunk_caps(geo.g, nr, CHUNK, dense=dense, dense_cutoff=DENSE_CUTOFF, starts=starts)
    b = chunk_caps(
        geo.g, nr, CHUNK, dense=dense, dense_cutoff=DENSE_CUTOFF, starts=starts, marks=marks
    )
    assert a == b
    fa = chunk_frontier(geo.g, nr, CHUNK, starts, dense=dense, dense_cutoff=DENSE_CUTOFF)
    fb = chunk_frontier(
        geo.g, nr, CHUNK, starts, dense=dense, dense_cutoff=DENSE_CUTOFF, marks=marks
    )
    assert fa.nf == fb.nf and fa.max_live == fb.max_live
    for x, y in ((fa.writer, fb.writer), (fa.last, fb.last), (fa.slot, fb.slot)):
        assert torch.equal(x, y)
    for (r1, s1), (r2, s2) in zip(fa.saves, fb.saves, strict=True):
        assert torch.equal(r1, r2) and torch.equal(s1, s2)
    row0, above, counts = a
    g = _layer_session(pipe, geo, CHUNK, row0 + CHUNK + above, dense=dense).geom(geo.g)
    kw = {
        "dense": dense,
        "dense_cutoff": DENSE_CUTOFF,
        "row0": row0,
        "above_cap": above,
        "counts": counts,
        "starts": starts,
    }
    ca, cb = build_chunk_set(g, nr, CHUNK, **kw), build_chunk_set(g, nr, CHUNK, **kw, marks=marks)
    for x, y in zip(ca.chunks, cb.chunks, strict=True):
        assert (
            torch.equal(x.src, y.src)
            and torch.equal(x.live, y.live)
            and (x.lo, x.hi) == (y.lo, y.hi)
        )
        assert x.g.keys() == y.g.keys()
        for k in x.g:
            assert (
                (x.g[k] == y.g[k]) if not torch.is_tensor(x.g[k]) else torch.equal(x.g[k], y.g[k])
            ), k


def test_owned_first_columns_derive_the_ids_of_the_old_remap():
    """``owned_first_columns``: the owned-first column ids a local geometry no longer stores equal the stored remap of the attention-layout ids (pad | below | owned | above -> owned | below | above), for every row slice;
    ``layer_geometry`` aliases the attention ids for the layer session."""
    g = torch.Generator().manual_seed(3)
    pad, nb, nr, na = 7, 121, 512, 90
    row0 = pad + nb
    a = torch.randint(pad, pad + nb + nr + na, (1, nr, 64), generator=g, dtype=torch.int32)
    geo = {"att_nbr_col": a, "_owned_first_map": (row0, nr, nb, pad)}
    al = a.long()
    old = torch.where(
        al >= row0 + nr,
        nr + nb + (al - row0 - nr),
        torch.where(al >= row0, al - row0, nr + (al - pad)),
    ).to(torch.int32)
    assert torch.equal(owned_first_columns(geo), old)
    assert torch.equal(owned_first_columns(geo, slice(100, 228)), old[:, 100:228])
    assert owned_first_columns(geo).dtype == torch.int32
    assert layer_geometry(geo)["nbr_col"] is a and layer_geometry({"nbr_col": old}) == {
        "nbr_col": old
    }


# ---------------------------------------------------------------------------------------------------------------------
# the chunk-key staging
# ---------------------------------------------------------------------------------------------------------------------
def _tagging_first_stage(m, wk, off):
    """A fake first layer stage storing each gathered row's tag (its first hidden value, plus 1000 x its live flag) as the key side."""

    def fake(lp, arena, weights, layer, xs, lidx, qk=None, kvg=None):
        tag = xs[:, :1].expand(m, wk) + lidx[:, None].float() * 1000
        if kvg is not None:
            kvg.copy_(tag)
            return None
        return torch.cat([torch.zeros(m, off), tag], 1)

    return fake


@pytest.mark.parametrize("window", [True, False])
def test_stage_chunk_keys_gathers_through_the_src_override_on_both_paths(monkeypatch, window):
    """``stage_chunk_keys(..., src=)``: the column-window branch (the first stage storing straight into the key buffer; the device admission patched on here) and the copy branch both gather the hidden rows through the CALLER's ``src`` --
    the in-place forward's frontier remap -- never ``cg.src`` (a read of ``cg.src`` sees overwritten rows' new values). A fake first stage stores each gathered row's tag."""
    m, d_, wk, off = 4, 8, 3, 2
    dims = SimpleNamespace(
        M=m, D=d_, H=1, DH=off, GW=0, A=torch.float32, WK=wk
    )  # the key side starts at H * DH + GW = off
    lp = SimpleNamespace(dims=dims)

    def fake_s1(lp_, arena, weights, layer, xs, lidx, qk=None, kvg=None):
        tag = xs[:, :1].expand(m, wk)
        if kvg is not None:
            kvg.copy_(tag)
            return None
        return torch.cat([torch.zeros(m, off), tag], 1)

    monkeypatch.setattr(step_module, "layer_s1", fake_s1)
    monkeypatch.setattr(step_module, "layer_s1_kvg_window", lambda plan, device: window)
    ncols, row0, rows = 40, 16, 8
    ncr = 100
    x = torch.arange(ncr, dtype=torch.float32)[:, None].expand(ncr, d_).contiguous()
    src_cg = torch.arange(ncols, dtype=torch.long) + 10
    src_override = src_cg.clone()
    src_override[[1, 5, 30, 33, 37]] = torch.tensor(
        [90, 91, 92, 93, 94]
    )  # "frontier" slots of overwritten rows
    cg = SimpleNamespace(src=src_cg, live=torch.ones(ncols, dtype=torch.bool), lo=0, hi=ncols, ncols=ncols, row0=row0, rows=rows,
                         dead_inside=torch.zeros(0, dtype=torch.long))  # fmt: skip
    kvg = torch.full((ncols, wk), -1.0)
    step_module._KVG_LIVE.clear()
    step_module.stage_chunk_keys(lp, None, None, 0, cg, x, kvg, skip_block=True, src=src_override)
    staged = torch.cat([torch.arange(0, row0), torch.arange(row0 + rows, ncols)])
    assert torch.equal(kvg[staged, 0], src_override[staged].float()), (
        "a staged key row did not come from the src override"
    )


def _per_window_indices(runs, m, src, live, direct):
    """The per-window ``sidx`` / ``lidx`` of a staging that copies per window / group (padding by repeating the last column): the oracle of ``make_key_stage_plan``."""
    long_runs = [(a, b) for a, b in runs if direct and b - a >= m]
    short = [(a, b) for a, b in runs if not (direct and b - a >= m)]
    out = [
        (s0, src[s0 : s0 + m].clone(), live[s0 : s0 + m].to(torch.int32))
        for a, b in long_runs
        for s0 in [*range(a, b - m + 1, m)] + ([b - m] if (b - a) % m else [])
    ]
    for group in step_module._groups_of(short, m):
        sidx = torch.empty(m, dtype=src.dtype)
        lidx = torch.empty(m, dtype=torch.int32)
        for a, b, o in group:
            sidx[o : o + b - a] = src[a:b]
            lidx[o : o + b - a] = live[a:b]
        n = group[-1][2] + group[-1][1] - group[-1][0]
        if n < m:
            sidx[n:] = sidx[n - 1]
            lidx[n:] = lidx[n - 1]
        out.append((None, sidx, lidx))
    return out


@pytest.mark.parametrize("direct", [True, False])
@pytest.mark.parametrize("skip_block", [True, False])
@pytest.mark.parametrize("seed", range(6))
def test_key_stage_plan_equals_the_per_window_copies(seed, skip_block, direct):
    g = torch.Generator().manual_seed(seed)
    m = int(torch.randint(2, 9, (1,), generator=g))
    ncols = int(torch.randint(10, 120, (1,), generator=g))
    lo = int(torch.randint(0, 5, (1,), generator=g))
    hi = ncols - int(torch.randint(0, 5, (1,), generator=g))
    row0 = int(torch.randint(lo, hi - 2, (1,), generator=g))
    rows = int(torch.randint(1, hi - row0, (1,), generator=g))
    src = torch.randint(0, 500, (ncols,), generator=g)
    live = torch.rand(ncols, generator=g) > 0.2
    cg = SimpleNamespace(src=src, live=live, lo=lo, hi=hi, ncols=ncols, row0=row0, rows=rows)
    lp = SimpleNamespace(dims=SimpleNamespace(M=m))
    plan = step_module.make_key_stage_plan(lp, "cpu", cg, src, skip_block, direct)
    old = _per_window_indices(step_module._chunk_key_runs(cg, skip_block), m, src, live, direct)
    assert plan.sidx.numel() == len(old) * m == plan.lidx.numel()
    assert plan.starts == [s0 for s0, _, _ in old if s0 is not None]
    for i, (_s0, sidx, lidx) in enumerate(old):
        assert torch.equal(plan.sidx[i * m : (i + 1) * m], sidx)
        assert torch.equal(plan.lidx[i * m : (i + 1) * m], lidx)


@pytest.mark.parametrize("gather_rows", [4, 12, 10_000])
def test_stage_chunk_keys_batched_gather_matches_for_any_gather_size(monkeypatch, gather_rows):
    """One index_select over several windows (``S1_GATHER_ROWS``) leaves the key buffer identical, on the direct and the copy path."""
    m, d_, wk, off = 4, 8, 3, 2
    lp = SimpleNamespace(dims=SimpleNamespace(M=m, D=d_, H=1, DH=off, GW=0, A=torch.float32, WK=wk))
    monkeypatch.setattr(step_module, "layer_s1", _tagging_first_stage(m, wk, off))
    ncols, row0, rows = 53, 20, 9
    x = torch.arange(200, dtype=torch.float32)[:, None].expand(200, d_).contiguous()
    g = torch.Generator().manual_seed(1)
    cg = SimpleNamespace(src=torch.randint(0, 200, (ncols,), generator=g), live=torch.rand(ncols, generator=g) > 0.1, lo=0, hi=ncols,
                         ncols=ncols, row0=row0, rows=rows, dead_inside=torch.zeros(0, dtype=torch.long))  # fmt: skip
    outs = []
    for window, gr in ((True, 4), (True, gather_rows), (False, gather_rows)):
        monkeypatch.setattr(step_module, "layer_s1_kvg_window", lambda plan, device, w=window: w)
        monkeypatch.setattr(step_module, "S1_GATHER_ROWS", gr)
        kvg = torch.full((ncols, wk), -1.0)
        step_module._KVG_LIVE.clear()
        step_module.stage_chunk_keys(lp, None, None, 0, cg, x, kvg, skip_block=True)
        outs.append(kvg)
    assert torch.equal(outs[0], outs[1])
    assert torch.equal(outs[0], outs[2])
