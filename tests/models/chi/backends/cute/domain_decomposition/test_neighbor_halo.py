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
"""The neighbor-exchange halo on CPU / gloo, with no per-total-atom state. Each rank is handed ONLY its owned atoms; its halo must contain every atom within reach
of an owned atom (brute force over the periodic images), arrive in ascending global id, and drive a working key-side exchange."""

from __future__ import annotations

import itertools

import pytest
import torch
import torch.distributed as dist

from nvalchemi_models.models.chi._backends.cute.domain_decomposition.context import (
    DomainContext,
    domain_order,
    partition_rows,
    rank_columns,
)
from nvalchemi_models.models.chi._backends.cute.domain_decomposition.partition import (
    DomainDescriptor,
    halo_exchange_of,
    neighbor_halo,
)
from tests.models.chi.backends.cute.domain_decomposition._ranks import (
    init_gloo,
    put_by_value,
    run_ranks,
)

N, W, REACH = 1024, 8, 5.0


def _system(straddle=False):
    g = torch.Generator().manual_seed(0)
    nx, ny, nz = 8, 8, 16
    ix = torch.stack(
        torch.meshgrid(torch.arange(nx), torch.arange(ny), torch.arange(nz), indexing="ij"), -1
    ).reshape(-1, 3)
    # straddle: lattice sites ON the cell boundary, rattled atoms wrap to both ends
    pos = (ix.float() + (0.0 if straddle else 0.5)) * 2.2 + 0.2 * (
        torch.rand(N, 3, generator=g) - 0.5
    )
    cell = torch.diag(torch.tensor([nx * 2.2, ny * 2.2, nz * 2.2]))
    z = torch.randint(1, 8, (N,), generator=g).to(torch.uint8)
    pbc = torch.ones(3, dtype=torch.bool)
    perm = domain_order(pos, cell, pbc, 1)
    return pos[perm], cell, pbc, z[perm]


def _brute(pos, cell, owned, reach):
    need = set()
    for i in owned.tolist():
        for s in itertools.product((-1, 0, 1), repeat=3):
            d = (pos + torch.tensor(s, dtype=pos.dtype) @ cell - pos[i]).norm(dim=1)
            need |= set(torch.nonzero(d <= reach).reshape(-1).tolist())
    return need - set(owned.tolist())


def _check_rank(rank, world, straddle):
    pos, cell, pbc, z = _system(straddle)
    perm = domain_order(pos, cell, pbc, world)
    pos, z = pos[perm], z[perm]
    ctx = DomainContext.build(rank, world, N)
    sl = slice(ctx.row0, ctx.row0 + ctx.nr)
    # ONLY the rank's atoms go in; the rest of ``pos`` is used below for checking only
    owned_pos, owned_z = pos[sl].contiguous(), z[sl].contiguous()
    desc = DomainDescriptor.from_owned(owned_pos, cell, pbc, N, rank, world)
    halo = neighbor_halo(owned_pos, owned_z, ctx, desc, REACH)
    owned = torch.arange(ctx.row0, ctx.row0 + ctx.nr)
    need = _brute(pos, cell, owned, REACH)
    have = set(halo.gid.tolist())
    ok = need <= have
    ok = ok and bool(
        (halo.gid[1:] > halo.gid[:-1]).all()
    )  # ascending gid (peers in rank order, contiguous ownership)
    ok = ok and torch.equal(halo.pos, pos[halo.gid]) and torch.equal(halo.z, z[halo.gid])
    global_halo = set(rank_columns(pos, cell, pbc, ctx, REACH).cols[ctx.nr :].tolist())
    ex = halo_exchange_of(halo, ctx)  # no gid: the send lists are already local row indices
    feat = torch.randn(N, W, generator=torch.Generator().manual_seed(1))
    out = torch.zeros(ctx.nr + ex.n_halo, W)
    ex.forward(feat[sl].contiguous(), out)
    ok = ok and torch.equal(
        out[ctx.nr :], feat[halo.gid]
    )  # the exchange built from the neighbor halo delivers the halo rows
    return (
        rank,
        ok,
        len(need),
        len(have),
        len(global_halo),
        ctx.nr,
        float((desc.box_hi - desc.box_lo).max()),
    )


def _worker(rank, world, rendezvous, queue):
    init_gloo(rank, world, rendezvous)
    put_by_value(queue, [_check_rank(rank, world, straddle) for straddle in (False, True)])
    dist.destroy_process_group()


@pytest.mark.parametrize("world", [2, 4])
def test_neighbor_halo_is_complete_ordered_and_drives_the_exchange(world):
    """Every rank's neighbor halo holds every atom within the reach of its owned atoms, in ascending gid order, and drives the exchange; the lattice sites inside the cell and ON its boundary (rattled
    atoms wrap to both ends) are both checked."""
    for per_rank in zip(*run_ranks(_worker, world, timeout=300), strict=True):
        for rank, ok, n_need, n_have, n_global, nr, _box_extent in per_rank:
            assert ok, rank
            assert (
                n_have <= n_global + nr
            )  # no larger than the global voxel halo plus slack (the box test is per-axis conservative)
            assert n_have >= n_need


def test_domain_box_unwraps_a_block_that_straddles_the_periodic_boundary():
    """Owned atoms at both ends of a wrapped axis (a rattled atom at 0.0003 -> -0.0001 wraps to 0.9999) must give a SHORT box, not the whole axis."""
    cell = torch.diag(torch.tensor([10.0, 10.0, 10.0]))
    frac = torch.tensor(
        [[0.001, 0.5, 0.5], [0.9995, 0.52, 0.51], [0.0003, 0.51, 0.5], [0.9998, 0.5, 0.52]]
    )
    pos = frac * 10.0
    desc = DomainDescriptor.from_owned(pos, cell, torch.ones(3, dtype=torch.bool), 128, 0, 1)
    extent = (desc.box_hi - desc.box_lo)[0]
    assert (
        float(extent[0]) < 0.01 and float(extent[1]) < 0.05
    )  # unwrapped around the circular mean: ~0.0015 wide, not ~0.9995
    assert (
        float(desc.box_lo[0, 0]) < 0.0 or float(desc.box_hi[0, 0]) > 1.0
    )  # the interval leaves [0, 1): the point images handle it


def test_descriptor_and_context_are_o_world_at_a_billion_atoms():
    """Nothing the descriptor / context builds scales with the atom count: at N = 1e9 on 800 ranks only O(world) numbers are held."""
    n, world = 10**9, 800
    bounds = partition_rows(n, world)
    assert len(bounds) == world + 1 and bounds[0] == 0 and bounds[-1] == n
    sizes = [b - a for a, b in zip(bounds, bounds[1:], strict=False)]
    assert max(sizes) - min(sizes) <= 128 and sum(sizes) == n
    assert all(b % 128 == 0 for b in bounds[1:-1])
    ctx = DomainContext.build(rank=world - 1, world=world, n=n)
    assert ctx.row0 + ctx.nr == n and ctx.nr < 2 * n // world
    desc = DomainDescriptor(
        cell=torch.eye(3) * 1000.0,
        pbc=torch.ones(3, dtype=torch.bool),
        n=n,
        bounds=bounds,
        box_lo=torch.zeros(world, 3, dtype=torch.float64),
        box_hi=torch.ones(world, 3, dtype=torch.float64),
    )
    assert desc.world == world
    held = [desc.box_lo, desc.box_hi, desc.cell, desc.pbc]
    assert sum(t.numel() for t in held) + len(desc.bounds) < 10 * world
