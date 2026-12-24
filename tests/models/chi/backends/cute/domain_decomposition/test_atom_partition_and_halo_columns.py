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
"""Host side of the decomposition: the atom partition and the spatial halo column set. The halo is checked against a brute-force neighbor search over the periodic
images: every atom that is a neighbor (distance <= reach) of an owned atom MUST be a column of the rank (completeness)."""

from __future__ import annotations

import itertools

import pytest
import torch

from nvalchemi_models.models.chi._backends.cute.domain_decomposition.context import (
    DomainContext,
    domain_order,
    halo_columns,
    partition_rows,
    rank_columns,
)
from nvalchemi_models.models.chi._geometry.tiles.boxes import morton_perm


@pytest.mark.parametrize("n,world", [(1000, 4), (1024, 8), (129, 2), (100, 4), (0, 3), (5000, 7)])
def test_partition_is_contiguous_and_tile_aligned(n, world):
    b = partition_rows(n, world)
    assert b[0] == 0 and b[-1] == n and len(b) == world + 1
    assert all(b[i] <= b[i + 1] for i in range(world))
    assert all(x % 128 == 0 for x in b[1:-1]) or all(x == n for x in b[1:])
    sizes = [b[i + 1] - b[i] for i in range(world)]
    assert (
        max(sizes) - min(sizes) <= 2 * 128
    )  # as equal as the alignment allows (the last range ends at n)


def _brute_neighbors(pos, cell, pbc, owned, reach):
    """Atoms j (any) within ``reach`` of some owned atom over the 27 periodic images (brute force)."""
    need = set()
    shifts = list(itertools.product((-1, 0, 1), repeat=3))
    for i in owned.tolist():
        for s in shifts:
            if any(s[a] != 0 and not bool(pbc[a]) for a in range(3)):
                continue
            img = pos + torch.tensor(s, dtype=pos.dtype) @ cell
            d = (img - pos[i]).norm(dim=1)
            need |= set(torch.nonzero(d <= reach).reshape(-1).tolist())
    return need


@pytest.mark.parametrize("pbc3", [(True, True, True), (True, True, False), (False, False, False)])
def test_halo_contains_every_neighbor_of_the_owned_atoms(pbc3):
    g = torch.Generator().manual_seed(0)
    side = 36.0
    cell = torch.eye(3, dtype=torch.float64) * side
    pos = torch.rand(900, 3, generator=g, dtype=torch.float64) * side
    # a coarse spatial sort: contiguous ranges are spatial domains
    key = (pos / 6).floor().long() @ torch.tensor([1, 6, 36])
    pos = pos[torch.argsort(key)]
    pbc = torch.tensor(pbc3)
    reach = 4.0
    for rank in range(3):
        ctx = DomainContext.build(rank, 3, pos.shape[0])
        rc = rank_columns(pos, cell, pbc, ctx, reach)
        owned = torch.arange(ctx.row0, ctx.row0 + ctx.nr)
        need = _brute_neighbors(pos, cell, pbc, owned, reach)
        have = set(rc.cols.tolist())
        assert need <= have, (
            f"rank {rank}: {len(need - have)} neighbors missing from the column set"
        )
        assert torch.equal(rc.cols[: ctx.nr], owned)  # owned atoms first, in order
        assert (
            rc.n_halo < pos.shape[0] - ctx.nr or rank == 0 and reach > side
        )  # a true halo, not everything
        g2l = rc.global_to_local()
        assert int((g2l >= 0).sum()) == rc.n_cols and torch.equal(
            g2l[rc.cols], torch.arange(rc.n_cols, dtype=torch.int32)
        )


def test_tiers_nest_and_list_mask_marks_the_owned_and_list_halo():
    g = torch.Generator().manual_seed(1)
    side = 30.0
    cell = torch.eye(3, dtype=torch.float64) * side
    pos = torch.rand(800, 3, generator=g, dtype=torch.float64) * side
    pos = pos[torch.argsort((pos[:, 0] / 10).floor())]
    pbc = torch.tensor([True, True, True])
    ctx = DomainContext.build(1, 3, 800)
    both = rank_columns(pos, cell, pbc, ctx, list_reach=4.0, dense_reach=9.0)
    list_only = rank_columns(pos, cell, pbc, ctx, list_reach=4.0)
    assert set(list_only.cols.tolist()) <= set(
        both.cols.tolist()
    )  # the list column set is a subset of the dense one
    assert bool(both.list_mask[: ctx.nr].all())  # owned atoms are list columns
    assert set(both.cols[both.list_mask].tolist()) == set(list_only.cols.tolist())
    assert int(both.list_mask.sum()) < both.n_cols  # the dense tier adds columns
    with pytest.raises(ValueError):
        rank_columns(pos, cell, pbc, ctx, list_reach=9.0, dense_reach=4.0)


def test_triclinic_cell_is_conservative():
    g = torch.Generator().manual_seed(2)
    cell = torch.tensor([[16.0, 0, 0], [5.0, 14.0, 0], [3.0, 2.0, 15.0]], dtype=torch.float64)
    pos = torch.rand(400, 3, generator=g, dtype=torch.float64) @ cell
    pos = pos[torch.argsort((pos @ torch.linalg.inv(cell))[:, 0])]
    pbc = torch.tensor([True, True, True])
    ctx = DomainContext.build(0, 2, 400)
    rc = rank_columns(pos, cell, pbc, ctx, 4.5)
    need = _brute_neighbors(pos, cell, pbc, torch.arange(ctx.row0, ctx.row0 + ctx.nr), 4.5)
    assert need <= set(rc.cols.tolist())


def _crystal(cells, a=4.05, seed=0):
    nx, ny, nz = cells
    base = torch.tensor(
        [[0, 0, 0], [0.5, 0.5, 0], [0.5, 0, 0.5], [0, 0.5, 0.5]], dtype=torch.float64
    )
    idx = torch.stack(
        torch.meshgrid(torch.arange(nx), torch.arange(ny), torch.arange(nz), indexing="ij"), -1
    ).reshape(-1, 1, 3)
    g = torch.Generator().manual_seed(seed)
    pos = ((idx + base[None]).reshape(-1, 3)) * a + 0.05 * torch.randn(
        nx * ny * nz * 4, 3, generator=g, dtype=torch.float64
    )
    return pos, torch.diag(torch.tensor([nx * a, ny * a, nz * a], dtype=torch.float64))


@pytest.mark.parametrize("world", [2, 4, 8])
def test_domain_order_gives_compact_rank_blocks(world):
    pos, cell = _crystal(
        (10, 12, 14)
    )  # a non-power-of-two box: plain Morton cuts it into long fractal pieces
    n = pos.shape[0]
    pbc = torch.ones(3, dtype=torch.bool)
    perm = domain_order(pos, cell, pbc, world)
    assert torch.equal(torch.sort(perm).values, torch.arange(n))  # a permutation

    def worst_ratio(p):
        b = partition_rows(n, world)
        return max(
            (
                b[r + 1]
                - b[r]
                + halo_columns(p, cell, pbc, torch.arange(b[r], b[r + 1]), 5.0).numel()
            )
            / (b[r + 1] - b[r])
            for r in range(world)
        )

    domain, morton = worst_ratio(pos[perm]), worst_ratio(pos[morton_perm(pos, 2.0)])
    assert domain <= morton + 1e-9  # never worse than Morton
    assert domain < world * 0.85  # a real halo: columns / owned is well below the whole system


@pytest.mark.parametrize("pbc3", [(True, True, True), (True, True, False), (False, False, False)])
def test_voxel_halo_is_a_conservative_superset_with_a_thin_shell(pbc3):
    g = torch.Generator().manual_seed(4)
    side = 60.0
    cell = torch.eye(3, dtype=torch.float64) * side
    pos = torch.rand(3000, 3, generator=g, dtype=torch.float64) * side
    pos = pos[torch.argsort((pos / 10).floor().long() @ torch.tensor([1, 6, 36]))]
    pbc = torch.tensor(pbc3)
    owned = torch.arange(0, 700)
    reach = 5.0
    have = set(halo_columns(pos, cell, pbc, owned, reach).tolist())
    need = _brute_neighbors(pos, cell, pbc, owned, reach) - set(owned.tolist())
    assert need <= have  # completeness
    wider = set(halo_columns(pos, cell, pbc, owned, reach + 4.0).tolist())
    assert have <= wider  # tiers nest
    assert len(have) < 2.5 * max(
        len(need), 1
    )  # a thin shell: the voxel slack is about one voxel, not a bounding box
