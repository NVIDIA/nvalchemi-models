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
"""The key-side halo exchange on CPU / gloo: the exchanged columns equal the global array's rows, the reverse exchange is the adjoint of the forward, the row-grouped exchange is bitwise
the one-shot exchange, and the fixed-shape point-to-point exchange equals the dynamic one."""

from __future__ import annotations

import contextlib
import copy

import pytest
import torch
import torch.distributed as dist

from nvalchemi_models.models.chi._backends.cute.domain_decomposition import (
    halo_exchange as halo_module,
)
from nvalchemi_models.models.chi._backends.cute.domain_decomposition.context import (
    DomainContext,
    rank_columns,
)
from nvalchemi_models.models.chi._backends.cute.domain_decomposition.halo_exchange import (
    HaloExchange,
    StaticHaloExchange,
)
from tests.models.chi.backends.cute.domain_decomposition._ranks import (
    init_gloo,
    put_by_value,
    run_ranks,
)

N, W = 1024, 12


def _system():
    g = torch.Generator().manual_seed(0)
    ix = torch.stack(
        torch.meshgrid(torch.arange(16), torch.arange(8), torch.arange(8), indexing="ij"), -1
    ).reshape(-1, 3)
    pos = (ix.float() + 0.5) * 2.2 + 0.2 * (torch.rand(N, 3, generator=g) - 0.5)
    return (
        pos,
        torch.diag(torch.tensor([16 * 2.2, 8 * 2.2, 8 * 2.2])),
        torch.ones(3, dtype=torch.bool),
    )


@contextlib.contextmanager
def _message_cap(elems):
    """The largest message of one exchange (elements) set to ``elems`` for the body."""
    was = halo_module.MAX_MESSAGE_ELEMS
    halo_module.MAX_MESSAGE_ELEMS = elems
    try:
        yield
    finally:
        halo_module.MAX_MESSAGE_ELEMS = was


def _worker(rank, world, rendezvous, queue):
    init_gloo(rank, world, rendezvous)
    pos, cell, pbc = _system()
    ctx = DomainContext.build(rank, world, N)
    rc = rank_columns(pos, cell, pbc, ctx, 6.0)
    ex = HaloExchange.build(ctx, rc.cols[ctx.nr :])
    full = torch.randn(N, W, generator=torch.Generator().manual_seed(1))
    out = torch.zeros(rc.n_cols, W)
    ex.forward(full[ctx.row0 : ctx.row0 + ctx.nr].contiguous(), out)
    ok = torch.equal(out, full[rc.cols])
    # adjoint: <forward(x), y> summed over ranks == <x, reverse(y)> summed over ranks
    y = torch.randn(rc.n_cols, W, generator=torch.Generator().manual_seed(10 + rank))
    grad_local = torch.zeros(ctx.nr, W)
    ex.reverse(y, grad_local)
    lhs = torch.tensor([float((out * y).sum())], dtype=torch.float64)
    rhs = torch.tensor(
        [float((full[ctx.row0 : ctx.row0 + ctx.nr] * grad_local).sum())], dtype=torch.float64
    )
    dist.all_reduce(lhs)
    dist.all_reduce(rhs)
    # the ATTENTION layout: [pad dead rows | halo below | owned | halo above] (owned block 128-aligned), adjoint with the same inner product
    eg = ex.as_global()
    og = torch.full((ctx.nr + ex.n_halo + eg.pad, W), 7.0)
    eg.forward(full[ctx.row0 : ctx.row0 + ctx.nr].contiguous(), og)
    order = torch.argsort(rc.cols)
    ok_layout = (
        bool((og[: eg.pad] == 0).all())
        and torch.equal(og[eg.pad :], full[rc.cols[order]])
        and (eg.pad + eg.n_below) % 128 == 0
    )
    yg = torch.randn(og.shape[0], W, generator=torch.Generator().manual_seed(20 + rank))
    grad_global = torch.zeros(ctx.nr, W)
    eg.reverse(yg, grad_global)
    lg = torch.tensor([float((og.double() * yg.double()).sum())], dtype=torch.float64)
    rg = torch.tensor(
        [float((full[ctx.row0 : ctx.row0 + ctx.nr].double() * grad_global.double()).sum())],
        dtype=torch.float64,
    )
    dist.all_reduce(lg)
    dist.all_reduce(rg)
    ok = ok and ok_layout and abs(float(lg) - float(rg)) < 1e-6 * max(1.0, abs(float(lg)))
    # the row-GROUPED exchange (scratch / message size, 3 groups, owned-first and attention layouts) is bitwise the one-shot exchange
    local = full[ctx.row0 : ctx.row0 + ctx.nr].contiguous()
    for layout in (ex, eg):
        extra = eg.pad if layout is eg else 0
        o1 = torch.full((ctx.nr + ex.n_halo + extra, W), 7.0)
        o2 = o1.clone()
        y2 = torch.randn(o1.shape[0], W, generator=torch.Generator().manual_seed(40 + rank))
        r1, r2 = torch.zeros(ctx.nr, W), torch.zeros(ctx.nr, W)
        layout.forward(local, o1)
        layout.reverse(y2, r1)
        grouped = copy.copy(layout)
        grouped.min_groups, grouped._plans, grouped.global_rows = 3, {}, None
        with _message_cap(
            30 * W
        ):  # small: the per-rank halo sizes differ, so ranks must agree on ONE group count (sync_extent) or they deadlock
            grouped.sync_extent()
            grouped.forward(local, o2)
            grouped.reverse(y2, r2)
        ok = ok and torch.equal(o1, o2) and torch.allclose(r1, r2, atol=1e-5)
    put_by_value(queue, (rank, ok, float(lhs), float(rhs), ex.n_halo))
    dist.destroy_process_group()


@pytest.mark.parametrize("world", [3])
def test_halo_exchange_forward_and_adjoint(world):
    rows = run_ranks(_worker, world, timeout=300)
    for rank, ok, lhs, rhs, _n_halo in rows:
        assert ok, rank
        assert abs(lhs - rhs) < 1e-6 * max(1.0, abs(lhs)), (lhs, rhs)
    assert sum(r[4] for r in rows) > 0  # a real halo


def _static_worker(rank, world, rendezvous, queue, groups=1):
    init_gloo(rank, world, rendezvous)
    pos, cell, pbc = _system()
    ctx = DomainContext.build(rank, world, N)
    rc = rank_columns(pos, cell, pbc, ctx, 6.0)
    built = HaloExchange.build(ctx, rc.cols[ctx.nr :])
    dynamic_layout = HaloExchange(
        ctx,
        built.halo,
        built.send_idx,
        built.recv_splits,
        built.send_splits,
        None,
        below_cap=512,
        above_cap=512,
    )
    dyn = dynamic_layout.as_global()
    static = StaticHaloExchange(dynamic_layout.as_global())
    static.min_groups = groups  # row-grouped fixed-shape messages: bitwise the one-shot exchange
    full = torch.randn(N, W, generator=torch.Generator().manual_seed(1))
    local = full[ctx.row0 : ctx.row0 + ctx.nr].contiguous()
    rows = dyn.pad + ctx.nr + dyn.n_halo + dyn.tail
    o1, o2 = torch.full((rows, W), 7.0), torch.full((rows, W), 7.0)
    dyn.forward(local, o1)
    static.forward(local, o2)
    ok_forward = torch.equal(o1, o2)
    y = torch.randn(rows, W, generator=torch.Generator().manual_seed(20 + rank))
    g1, g2 = torch.zeros(ctx.nr, W), torch.zeros(ctx.nr, W)
    dyn.reverse(y, g1)
    static.reverse(y, g2)
    ok_reverse = bool(torch.allclose(g1, g2, atol=1e-6))
    put_by_value(
        queue, (rank, ok_forward, ok_reverse, rows, len(static.peers), static.caps, ctx.nr)
    )
    dist.destroy_process_group()


@pytest.mark.parametrize(("world", "groups"), [(3, 1), (2, 4), (3, 3)])
def test_static_exchange_equals_the_dynamic_exchange(world, groups):
    """The fixed-shape point-to-point exchange (padded per-peer messages, no host reads per call) gives the same key columns and the same adjoint as the dynamic exchange, and the
    column buffer has the fixed ``pad + owned + above_cap`` extent."""
    rows = run_ranks(_static_worker, world, groups, timeout=600)
    for _rank, ok_forward, ok_reverse, n_rows, n_peers, caps, nr in rows:
        assert ok_forward and ok_reverse and n_peers >= 1
        assert n_rows == 512 + nr + 512 and all(c % 8 == 0 for c in caps)
