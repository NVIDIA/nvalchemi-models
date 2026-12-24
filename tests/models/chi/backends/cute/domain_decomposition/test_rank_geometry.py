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
"""The rank geometry of the decomposition: the owned atoms' image lists against the rank's column set (a global -> local remap), the rectangular tile CSR of the dense heads, and the
attention layout (globally ordered key columns behind dead padding columns)."""

from __future__ import annotations

import pytest
import torch

from nvalchemi_models.models.chi._backends.cute.attention.stage import AttnOperands, _check_layout
from nvalchemi_models.models.chi._backends.cute.domain_decomposition.context import (
    DomainContext,
    rank_columns,
)
from nvalchemi_models.models.chi._backends.cute.domain_decomposition.geometry import (
    _attention_layout,
    build_rank_geometry,
)
from nvalchemi_models.models.chi._backends.cute.embedding.torch_stages import tile_csr_reference
from nvalchemi_models.models.chi._backends.cute.periodic_dense.step import local_rect_tile_csr
from nvalchemi_models.models.chi._geometry.tiles.boxes import morton_perm
from tests.models.chi.backends.cute.planning.test_layer import H

LIST_CUTOFF, DENSE_CUTOFF, SLOTS = 5.0, 9.0, 96


def _system(n=512, box=(70.0, 9.0, 9.0), pbc=(False, False, False), seed=0):
    g = torch.Generator().manual_seed(seed)
    cell = torch.diag(torch.tensor(box))
    pos = torch.rand(n, 3, generator=g) * torch.tensor(box)
    pos = pos[morton_perm(pos, 2.0)].contiguous()
    return pos, cell, torch.tensor(pbc), torch.zeros(n, dtype=torch.int32)


def _brute_rect(pos, live, sid, cutoff, nr, tile=128):
    nc = pos.shape[0]
    tr, tc = -(-nr // tile), -(-nc // tile)
    out = []
    for a in range(tr):
        row_atoms = [i for i in range(a * tile, min(nr, (a + 1) * tile)) if live[i]]
        row = []
        for b in range(tc):
            col_atoms = [j for j in range(b * tile, min(nc, (b + 1) * tile)) if live[j]]
            if not row_atoms or not col_atoms:
                continue
            if not set(sid[row_atoms].tolist()) & set(sid[col_atoms].tolist()):
                continue
            lo_a, hi_a = pos[row_atoms].min(0).values, pos[row_atoms].max(0).values
            lo_b, hi_b = pos[col_atoms].min(0).values, pos[col_atoms].max(0).values
            gap = torch.maximum(torch.clamp(lo_a - hi_b, min=0), torch.clamp(lo_b - hi_a, min=0))
            if float(gap.norm()) < cutoff:
                row.append(b)
        out.append(row)
    return out


@pytest.mark.parametrize("nr,nc", [(256, 640), (200, 520), (128, 128), (384, 384)])
def test_rect_tile_csr_matches_brute_force(nr, nc):
    pos, _, _, _ = _system(nc, seed=3)
    g = torch.Generator().manual_seed(1)
    live = torch.rand(nc, generator=g) > 0.2
    sid = (
        (torch.rand(nc, generator=g) * 2).long().to(torch.int32)
    )  # two samples: the sample-share test is exercised
    rowptr, cols = local_rect_tile_csr(
        pos, torch.ones(nc, dtype=torch.bool), sid, live.to(torch.int32), 6.0, nr
    )
    want = _brute_rect(pos, live, sid, 6.0, nr)
    tr, tc = -(-nr // 128), -(-nc // 128)
    assert (
        rowptr.shape == (1, tr + 1)
        and cols.shape == (1, tr * tc)
        and rowptr.dtype == cols.dtype == torch.int32
    )
    assert int(rowptr[0, 0]) == 0
    for a in range(tr):
        got = cols[0, int(rowptr[0, a]) : int(rowptr[0, a + 1])].tolist()
        assert got == want[a]  # same pairs, ascending
    assert bool((cols[0, int(rowptr[0, -1]) :] == -1).all())


def test_square_rect_csr_is_the_square_builder_bitwise():
    pos, _, _, _ = _system(512, seed=5)
    am = torch.ones(512, dtype=torch.bool)
    sid = torch.zeros(512, dtype=torch.int32)
    live = torch.ones(512, dtype=torch.int32)
    rowptr, cols = local_rect_tile_csr(pos, am, sid, live, DENSE_CUTOFF, 512)
    rowptr0, cols0 = tile_csr_reference(pos[None], am[None], sid[None], live[None], DENSE_CUTOFF)
    assert torch.equal(rowptr, rowptr0) and torch.equal(cols, cols0)


def _geometry_kwargs(n, pos, cell, pbc, sid, dense_live):
    return {
        "pos": pos,
        "cell": cell,
        "pbc": pbc,
        "sid": sid,
        "head_mask": torch.ones(n, H),
        "dense_live": dense_live,
        "list_cutoff": LIST_CUTOFF,
        "dense_cutoff": DENSE_CUTOFF,
        "slots": SLOTS,
    }


@pytest.mark.parametrize("pbc", [(False, False, False), (True, True, True)])
@pytest.mark.parametrize("world", [2, 4])
def test_rank_geometry_matches_the_square_rows(world, pbc):
    n = 512
    pos, cell, pbc_t, sid = _system(n, pbc=pbc)
    kw = _geometry_kwargs(n, pos, cell, pbc_t, sid, torch.ones(n, dtype=torch.int32))
    ref = build_rank_geometry(
        rank_columns(pos, cell, pbc_t, DomainContext.build(0, 1, n), LIST_CUTOFF), **kw
    ).g
    cols_total = 0
    for r in range(world):
        ctx = DomainContext.build(r, world, n)
        rc = rank_columns(pos, cell, pbc_t, ctx, LIST_CUTOFF, DENSE_CUTOFF)
        g = build_rank_geometry(rc, **kw).g
        cols_total += rc.n_cols
        sl = slice(ctx.row0, ctx.row0 + ctx.nr)
        # local geometry = the square rows with the column ids mapped through the rank's column set
        live = ref["nbr_dist"][0, sl] < 2 * LIST_CUTOFF - 1e-3
        assert torch.equal(ref["nbr_dist"][0, sl], g["nbr_dist"][0])
        assert torch.equal(ref["nbr_disp"][0, sl], g["nbr_disp"][0])
        back = rc.cols[g["nbr_col"][0].long()].to(torch.int32)
        assert torch.equal(torch.where(live, back, 0), torch.where(live, ref["nbr_col"][0, sl], 0))
        assert torch.equal(g["pos"][0], pos[rc.cols]) and g["amask"].shape == (1, ctx.nr)
        assert (
            g["col_amask"].shape == (1, rc.n_cols)
            and g["tile_rowptr"].shape[1] == -(-ctx.nr // 128) + 1
        )
    assert cols_total < world * n  # the halo is a proper subset somewhere (the elongated box)


def test_remap_refuses_an_incomplete_halo():
    n = 512
    pos, cell, pbc, sid = _system(n)
    rc = rank_columns(
        pos, cell, pbc, DomainContext.build(1, 4, n), 1.0
    )  # reach 1 A: far too small for a 5 A list
    with pytest.raises(RuntimeError, match="halo incomplete"):
        build_rank_geometry(
            rc, **_geometry_kwargs(n, pos, cell, pbc, sid, torch.ones(n, dtype=torch.int32))
        )


# ---------------------------------------------------------------------------------------------- attention layout (the reach backward needs ordered columns)
@pytest.mark.parametrize("dense", [False, True])
@pytest.mark.parametrize("world", [2, 4])
def test_attention_layout_is_globally_ordered_and_aligned(world, dense):
    n = 512
    pos, cell, pbc_t, sid = _system(n, pbc=(True, True, True))
    kw = _geometry_kwargs(
        n,
        pos,
        cell,
        pbc_t,
        sid,
        torch.ones(n, dtype=torch.int32) if dense else torch.zeros(n, dtype=torch.int32),
    )
    for r in range(world):
        ctx = DomainContext.build(r, world, n)
        rc = rank_columns(pos, cell, pbc_t, ctx, LIST_CUTOFF, DENSE_CUTOFF)
        geo = build_rank_geometry(rc, **kw)
        g, att_cols, pad, row0 = geo.g, geo.att_cols, geo.att_pad, geo.att_row0
        assert att_cols is not None and bool(
            (att_cols[1:] > att_cols[:-1]).all()
        )  # strictly increasing global ids
        assert (
            row0 % 128 == 0 and 0 <= pad < 128
        )  # the rect kernels' row0 contract (the forward bundle refuses anything else)
        n_below = row0 - pad
        assert torch.equal(
            att_cols[n_below : n_below + ctx.nr], torch.arange(ctx.row0, ctx.row0 + ctx.nr)
        )  # the owned atoms are one block
        assert g["att_row0"] == row0 and g["att_pos"].shape[1] == rc.n_cols + pad
        assert torch.equal(g["att_pos"][0, pad:], pos[att_cols])
        assert bool((g["att_col_amask"][0, :pad] == 0).all()) and bool(
            (g["att_sid"][0, :pad] < 0).all()
        )  # dead columns
        ncol = g["att_nbr_col"][0].long()
        live = g["nbr_dist"][0] < 2 * LIST_CUTOFF - 1e-3
        assert torch.equal(
            att_cols[ncol - pad][live], rc.cols[g["nbr_col"][0].long()][live]
        )  # same live neighbors, in the new frame
        own = (row0 + torch.arange(ctx.nr))[:, None].expand_as(ncol)
        assert torch.equal(ncol[~live], own[~live])  # dead slots name the row's own column
        tr, tc = -(-ctx.nr // 128), -(-(rc.n_cols + pad) // 128)
        assert g["att_tile_rowptr"].shape == (1, tr + 1)
        if dense:  # the rect tile CSR of the dense heads: (1, TR x TC)
            assert g["att_tile_cols"].shape == (1, tr * tc)
        else:  # dense heads dead: an empty CSR with a one-entry column list (no O(rows x cols) placeholder)
            assert g["att_tile_cols"].shape == (1, 1) and int(g["att_tile_rowptr"].abs().sum()) == 0


def test_attention_layout_guards_refuse_the_owned_first_layout():
    args = (
        torch.zeros(3, 4, dtype=torch.int64), torch.zeros(3, dtype=torch.int32), 4, torch.zeros(5, dtype=torch.int32), 1.0,
        torch.zeros(5, 3), torch.ones(5, dtype=torch.bool), torch.zeros(5, dtype=torch.int32),
    )  # fmt: skip
    with pytest.raises(RuntimeError, match="contiguous block"):
        _attention_layout({}, torch.tensor([5, 7, 6, 1, 2]), 3, *args)
    with pytest.raises(RuntimeError, match="strictly increasing"):
        _attention_layout({}, torch.tensor([5, 5, 6, 1, 2]), 3, *args)


def test_attention_refuses_a_row0_that_is_not_the_layouts():
    """A ``row0`` that is not the geometry's attention-layout ``row0`` (the owned-first ``row0`` = 0 on a layout whose owned block sits at ``att_row0``) is refused."""
    q = torch.zeros(1, 1, 4, 8)
    operands = AttnOperands(q, q, q, q, q, {"att_row0": 128}, q, 1.0, 1.0, 1.0, 0)
    with pytest.raises(RuntimeError, match="attention-layout row0"):
        _check_layout(operands)
