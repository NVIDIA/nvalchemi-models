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
"""Embedding of a rank's owned atoms from its COLUMN subsystem (owned atoms + halo, the same cell / pbc): the owned rows equal the full system's rows, a short halo is caught, the external-geometry path (``embedding_fwd_dag(external_geom=)``,
rows = owned atoms, local-column image lists) gives the same rows, and the owned-atom backward assembles to the full position gradient and virial. The torch-reference routes run on CPU."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from nvalchemi_models.models.chi._backends.cute.domain_decomposition.context import (  # noqa: E402
    DomainContext,
    rank_columns,
)
from nvalchemi_models.models.chi._backends.cute.domain_decomposition.geometry import (
    build_rank_geometry,  # noqa: E402
)
from nvalchemi_models.models.chi._backends.cute.embedding import stage as E  # noqa: E402
from nvalchemi_models.models.chi._backends.cute.planning.contracts import (  # noqa: E402
    EmbeddingBwdInputs,
    EmbeddingFwdInputs,
)
from tests.models.chi.backends.cute.planning.test_embedding import (  # noqa: E402
    CAPS,
    HIGH_PRECISION,
    SPEC,
    _model,
    _run_fwd,
    _weights,
)

SLOTS = (
    64  # image-list slots: at the 3.2 A spacing of these crystals a 6 A sphere holds ~26 neighbors
)


def _crystal(n_side: int, a: float = 3.2):
    g = torch.Generator().manual_seed(3)
    ax = (
        torch.arange(n_side, dtype=torch.float32) + 0.5
    ) * a  # offset: the jitter never wraps an owned atom across the cell
    pos = torch.stack(torch.meshgrid(ax, ax, ax, indexing="ij"), -1).reshape(-1, 3)
    pos = pos + 0.25 * (torch.rand(pos.shape, generator=g) - 0.5)
    cell = torch.eye(3) * (n_side * a)
    z = torch.randint(1, 8, (pos.shape[0],), generator=g)
    return pos, cell, z


def _list_group_only(model):
    """The embedding weights with the dense (long-range) group masked: the periodic list group only (the dense group is the molecules' and needs the rect moments kernels)."""
    w = dict(_weights(model))
    gm = w["dataset_embed_group_mask"].clone()
    gm[..., 1:] = 0
    w["dataset_embed_group_mask"] = gm
    return w


def _rank_geometry(rc, pos, cell, pbc, sid):
    return build_rank_geometry(
        rc, pos=pos, cell=cell, pbc=pbc, sid=sid, head_mask=torch.ones(pos.shape[0], SPEC.heads), dense_live=torch.zeros(pos.shape[0], dtype=torch.int32),
        list_cutoff=float(max(CAPS)), dense_cutoff=30.0, slots=SLOTS,
    )  # fmt: skip


def _pad_geometry(geom, pad, pp, sp):
    """The rank geometry padded with ``pad`` dead rows (release scope: rows % 16 == 0; padding rows carry sample id -1)."""
    out = {}
    for k in ("nbr_disp", "nbr_dist", "nbr_col"):
        v = geom[k]
        out[k] = torch.cat([v, torch.zeros(1, pad, *v.shape[2:], dtype=v.dtype)], 1) if pad else v
    out["amask"] = (
        torch.cat([geom["amask"], torch.zeros(1, pad, dtype=torch.bool)], 1)
        if pad
        else geom["amask"]
    )
    hm = geom["head_mask"]
    out["head_mask"] = torch.cat([hm, torch.zeros(1, pad, hm.shape[-1])], 1) if pad else hm
    out["pos"], out["sid"] = pp, sp.to(torch.int32)
    return out


@pytest.mark.parametrize(
    ("world", "reach", "ok"), [(4, None, True), (3, 1.0, False)]
)  # 1 A (+ the voxel slack ~2 A) < the 4 / 6 A groups: a short halo must be caught
def test_embedding_rows_from_column_subsystem(world, reach, ok):
    model = _model()
    pos, cell, z = _crystal(
        11
    )  # 1331 atoms at 3.2 A spacing, 35 A cell (a halo of reach 6 + the voxel slack is a strict subset of it), cutoff groups 4 / 6 A
    n = pos.shape[0]

    def run(p, zz):
        m0 = p.shape[0]
        m = -(-m0 // 16) * 16  # release scope: rows % 16 == 0; padding rows carry sample id -1
        p = torch.cat([p, torch.zeros(m - m0, 3)])
        zz = torch.cat([zz, torch.zeros(m - m0, dtype=zz.dtype)])
        b = SimpleNamespace(
            pos=p[None].clone(), cell=cell[None].clone(), pbc=torch.ones(1, 3, dtype=torch.bool), atomic_numbers=zz[None].clone(),
            sample_id=torch.where(torch.arange(m) < m0, 0, -1)[None], dataset_id=torch.zeros(1, dtype=torch.int64),
            charge=torch.zeros(1), spin=torch.zeros(1),
        )  # fmt: skip
        _, _, outs, _ = _run_fwd(model, b, slots=SLOTS)
        return outs.x0.reshape(m, -1)[:m0]

    x_ref = run(pos, z)
    pbc = torch.ones(3, dtype=torch.bool)
    worst = 0.0
    for r in range(world):
        ctx = DomainContext.build(r, world, n)
        if ctx.nr == 0:
            continue
        rc = rank_columns(pos, cell, pbc, ctx, float(max(CAPS) if reach is None else reach))
        assert rc.n_cols < n  # the halo is a strict subset: the test is not vacuous
        x_r = run(pos[rc.cols], z[rc.cols])[: ctx.nr]
        worst = max(worst, float((x_r - x_ref[ctx.row0 : ctx.row0 + ctx.nr]).abs().max()))
    assert (worst < 1e-5) == ok, worst


@pytest.mark.parametrize("world", [3])
def test_embedding_external_geometry_matches_full(world):
    """The owned-atom geometry path (``embedding_fwd_dag(external_geom=...)``, rows = owned atoms, local-column image lists) gives the full system's rows."""
    model = _model()
    w = _list_group_only(model)
    pos, cell, z = _crystal(8)
    n = pos.shape[0]
    pbc = torch.ones(3, dtype=torch.bool)
    sid = torch.zeros(n, dtype=torch.int32)
    hd = int(w["disp_basis.occ_linears.0.weight"].shape[0])

    def embed(p, zz, sidv, geom=None, nr=None):
        m0 = p.shape[0] if nr is None else nr
        m = -(-m0 // 16) * 16
        pad = m - m0
        pp = torch.cat([p[:m0], torch.zeros(pad, 3)])[None]
        zp = torch.cat([zz[:m0], torch.zeros(pad, dtype=zz.dtype)])[None]
        sp = torch.cat([sidv[:m0].to(torch.int64), torch.full((pad,), -1, dtype=torch.int64)])[None]
        inp = EmbeddingFwdInputs(
            pos=pp, cell=cell[None], pbc=pbc[None], atomic_numbers=zp, sample_id=sp, dataset_id=torch.zeros(1, dtype=torch.int64),
            charge=torch.zeros(1), spin=torch.zeros(1),
        )  # fmt: skip
        plan = E.embedding_fwd_plan(
            SPEC,
            HIGH_PRECISION,
            None,
            rows=m,
            packs=1,
            samples=1,
            slots=SLOTS,
            want_saved=False,
            readout_hidden=hd,
            rbf_count=8,
        )
        arena, outs = E.embedding_arena(plan, "cpu"), E.embedding_fwd_outputs(plan, "cpu")
        if geom is not None:
            E.embedding_fwd_dag(
                plan, inp, outs, w, arena, external_geom=_pad_geometry(geom, pad, pp, sp)
            ).run()
        else:
            E.embedding_fwd_run(plan, inp, outs, w, arena)
        return outs.x0.reshape(m, -1)[:m0].clone()

    x_ref = embed(pos, z, sid)
    worst = 0.0
    for r in range(world):
        ctx = DomainContext.build(r, world, n)
        rc = rank_columns(pos, cell, pbc, ctx, float(max(CAPS)))
        geo = _rank_geometry(rc, pos, cell, pbc, sid)
        cols = rc.cols
        x_r = embed(pos[cols], z[cols], sid[cols], geom=geo.g, nr=ctx.nr)
        worst = max(worst, float((x_r - x_ref[ctx.row0 : ctx.row0 + ctx.nr]).abs().max()))
    assert worst < 1e-5, worst


def test_embedding_external_geometry_refuses_a_live_dense_group():
    w = _weights(_model())  # both embedding groups live
    hd = int(w["disp_basis.occ_linears.0.weight"].shape[0])
    plan = E.embedding_fwd_plan(
        SPEC,
        HIGH_PRECISION,
        None,
        rows=16,
        packs=1,
        samples=1,
        slots=SLOTS,
        readout_hidden=hd,
        rbf_count=8,
    )
    arena, outs = E.embedding_arena(plan, "cpu"), E.embedding_fwd_outputs(plan, "cpu")
    inp = EmbeddingFwdInputs(
        pos=torch.zeros(1, 16, 3), cell=torch.eye(3)[None], pbc=torch.ones(1, 3, dtype=torch.bool), atomic_numbers=torch.ones(1, 16, dtype=torch.int64),
        sample_id=torch.zeros(1, 16, dtype=torch.int64), dataset_id=torch.zeros(1, dtype=torch.int64), charge=torch.zeros(1), spin=torch.zeros(1),
    )  # fmt: skip
    with pytest.raises(NotImplementedError, match="groups past 0"):
        E.embedding_fwd_dag(plan, inp, outs, w, arena, external_geom={})


@pytest.mark.parametrize("world", [3])
def test_embedding_backward_of_owned_atoms_assembles_to_the_full_dpos_and_virial(world):
    """Owned-atom embedding forward + backward (``external_geom``, ``n_cols``): each rank's ``dpos`` rows + column-sized ``dpos_col`` (scattered to the global ids) sum to the full system's ``dpos``; the per-rank virials sum to the full virial."""
    w = _list_group_only(_model())
    pos, cell, z = _crystal(7)
    n = pos.shape[0]
    pbc = torch.ones(3, dtype=torch.bool)
    sid = torch.zeros(n, dtype=torch.int32)
    hd = int(w["disp_basis.occ_linears.0.weight"].shape[0])
    g = torch.Generator().manual_seed(5)
    dx0_full = torch.randn(n, SPEC.hidden, generator=g)

    def fwd_bwd(p, zz, sidv, nr, geom=None, ncols=0, dx0=None, dnd=None):
        m = -(-nr // 16) * 16
        pad = m - nr
        pp = torch.cat([p[:nr], torch.zeros(pad, 3)])[None]
        zp = torch.cat([zz[:nr], torch.zeros(pad, dtype=zz.dtype)])[None]
        sp = torch.cat([sidv[:nr].to(torch.int64), torch.full((pad,), -1, dtype=torch.int64)])[None]
        inp = EmbeddingFwdInputs(pos=pp, cell=cell[None], pbc=pbc[None], atomic_numbers=zp, sample_id=sp, dataset_id=torch.zeros(1, dtype=torch.int64),
                                 charge=torch.zeros(1), spin=torch.zeros(1))  # fmt: skip
        plan = E.embedding_fwd_plan(
            SPEC,
            HIGH_PRECISION,
            None,
            rows=m,
            packs=1,
            samples=1,
            slots=SLOTS,
            want_saved=True,
            readout_hidden=hd,
            rbf_count=8,
        )
        arena, outs = E.embedding_arena(plan, "cpu"), E.embedding_fwd_outputs(plan, "cpu")
        if geom is None:
            E.embedding_fwd_run(plan, inp, outs, w, arena)
        else:
            E.embedding_fwd_dag(
                plan, inp, outs, w, arena, external_geom=_pad_geometry(geom, pad, pp, sp)
            ).run()
        bplan = E.embedding_bwd_plan(
            SPEC,
            HIGH_PRECISION,
            None,
            rows=m,
            packs=1,
            samples=1,
            slots=SLOTS,
            readout_hidden=hd,
            rbf_count=8,
            n_cols=ncols,
        )
        barena, bouts = E.embedding_arena(bplan, "cpu"), E.embedding_bwd_outputs(bplan, "cpu")
        d0 = torch.cat([dx0[:nr], torch.zeros(pad, SPEC.hidden)])
        acc = (
            torch.zeros(1, m, SLOTS, 3)
            if dnd is None
            else torch.cat([dnd, torch.zeros(1, pad, SLOTS, 3)], 1)
        )
        binp = EmbeddingBwdInputs(
            dx0=d0,
            d_nbr_disp_acc=acc,
            saved=outs.saved,
            geom=outs.geom,
            x0=None,
            cell=cell[None],
            dxn0=None,
        )
        E.embedding_bwd_run(bplan, binp, bouts, w, barena)
        return bouts, nr

    total = torch.zeros(n, 3)
    vir = torch.zeros(3, 3)
    halo_mass = 0.0
    draw = torch.randn(1, n, SLOTS, 3, generator=g) * 0.01
    full, _ = fwd_bwd(pos, z, sid, n, dx0=dx0_full, dnd=draw.clone())
    dpos_full, vir_full = full.dpos[0, :n], full.virial[0]
    for r in range(world):
        ctx = DomainContext.build(r, world, n)
        rc = rank_columns(pos, cell, pbc, ctx, float(max(CAPS)))
        geo = _rank_geometry(rc, pos, cell, pbc, sid)
        cols = rc.cols
        sl = slice(ctx.row0, ctx.row0 + ctx.nr)
        b, nr = fwd_bwd(
            pos[cols],
            z[cols],
            sid[cols],
            ctx.nr,
            geom=geo.g,
            ncols=rc.n_cols,
            dx0=dx0_full[sl],
            dnd=draw[:, sl].contiguous(),
        )
        halo_mass += float(b.dpos_col[nr:].abs().sum())
        total[cols[:nr]] += b.dpos[0, :nr]
        total.index_add_(0, cols, b.dpos_col)
        vir += b.virial[0]
    assert (
        halo_mass > 0
    )  # the halo columns carry cotangent (the test exercises the reverse exchange's content)
    assert float((total - dpos_full).abs().max()) < 1e-4 * max(1.0, float(dpos_full.abs().max())), (
        float((total - dpos_full).abs().max())
    )
    assert float((vir - vir_full).abs().max()) < 1e-3 * max(1.0, float(vir_full.abs().max())), (
        vir,
        vir_full,
    )
