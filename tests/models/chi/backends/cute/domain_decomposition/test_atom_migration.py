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
"""The re-partition of the domain-decomposition force model on CPU / gloo: exact blocks in global key order, payload riding with its atom,
compact boxes, and the Hilbert key order."""

from __future__ import annotations

import os
import tempfile

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from nvalchemi_models.models.chi._backends.cute.domain_decomposition.context import (
    partition_rows,  # noqa: E402
)
from nvalchemi_models.models.chi._backends.cute.domain_decomposition.force_model import (  # noqa: E402
    hilbert_sort_keys,
    migrate_atoms,
)
from nvalchemi_models.models.chi._geometry.tiles.boxes import (  # noqa: E402
    hilbert_index,
    hilbert_perm,
    morton_perm,
)
from tests.models.chi.backends.cute.domain_decomposition._ranks import get_by_value, put_by_value

N = 640  # 5 row tiles: every world up to 4 leaves no rank empty


def _system():
    g = torch.Generator().manual_seed(1)
    cell = torch.diag(torch.tensor([24.0, 20.0, 28.0]))
    pos = torch.rand(N, 3, generator=g) @ cell
    z = torch.randint(1, 9, (N,), generator=g)
    vel = torch.randn(N, 3, generator=g)
    return pos, vel, z, cell


def _worker(rank, world, path, queue):
    torch.set_num_threads(max(1, min(8, (os.cpu_count() or 1) // (world + 1))))
    dist.init_process_group("gloo", init_method=f"file://{path}", rank=rank, world_size=world)
    pos, vel, z, cell = _system()
    sel = torch.arange(rank, N, world)
    p, zz, u, v = migrate_atoms(pos[sel], z[sel], sel, cell, N, world, carried=vel[sel])
    put_by_value(queue, (rank, p.clone(), v.clone(), zz.clone(), u.clone()))
    dist.destroy_process_group()


@pytest.mark.parametrize("world", [1, 4])
def test_migrate_atoms_gives_exact_blocks_in_global_key_order(world):
    ctx = mp.get_context("spawn")
    queue = ctx.Queue()
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "rdv")
        procs = [ctx.Process(target=_worker, args=(r, world, path, queue)) for r in range(world)]
        for p in procs:
            p.start()
        rows = sorted([get_by_value(queue, timeout=600) for _ in range(world)], key=lambda r: r[0])
        for p in procs:
            p.join()
    pos, vel, z, cell = _system()
    bounds = partition_rows(N, world)
    uid = torch.cat([r[4] for r in rows])
    assert [int(r[4].numel()) for r in rows] == [bounds[i + 1] - bounds[i] for i in range(world)]
    assert sorted(uid.tolist()) == list(range(N))  # nobody lost or duplicated
    for r in rows:  # payload rides with its atom (positions come back wrapped into the cell)
        inv = torch.linalg.inv(cell.double())
        frac = (pos[r[4]].double() @ inv).frac()
        got = (r[1].double() @ inv).frac()
        d = (got - frac + 0.5).frac() - 0.5
        assert float(d.abs().max()) < 1e-5
        assert torch.equal(r[2], vel[r[4]]) and torch.equal(r[3], z[r[4]])
    if (
        world > 1
    ):  # compact boxes: the ranks' bounding boxes tile the cell (a Morton range's boxes overlap and sum to several cells)
        inv = torch.linalg.inv(cell.double())
        volumes = []
        for r in rows:
            f = (r[1].double() @ inv).frac()
            volumes.append(float((f.max(0).values - f.min(0).values).prod()))
        assert sum(volumes) < 1.3, volumes


def test_hilbert_index_is_a_continuous_curve():
    """A bijection of the 2^b-cube's cells onto [0, 8^b), and consecutive indices are face-adjacent cells (no jumps)."""
    b = 3
    g = torch.stack(torch.meshgrid(*[torch.arange(1 << b)] * 3, indexing="ij"), -1).reshape(-1, 3)
    h = hilbert_index(g, b)
    assert sorted(h.tolist()) == list(range(1 << (3 * b)))
    path = g[torch.argsort(h)]
    assert bool(((path[1:] - path[:-1]).abs().sum(1) == 1).all())


def test_hilbert_index_is_injective_at_21_bits_and_beats_the_z_order():
    """At 21 bits per axis distinct cells get distinct indices; consecutive rows along the curve are spatially close (no Z-order octant jumps)."""
    g = torch.Generator().manual_seed(5)
    q = torch.unique(torch.randint(0, 1 << 21, (20000, 3), generator=g), dim=0)
    assert int(torch.unique(hilbert_index(q, 21)).numel()) == int(q.shape[0])
    pts = torch.rand(4096, 3, generator=g) * 50.0
    path = pts[hilbert_perm(pts)]
    step = (path[1:] - path[:-1]).norm(dim=1)
    zpath = pts[morton_perm(pts, 50.0 / 1024)]
    zstep = (zpath[1:] - zpath[:-1]).norm(dim=1)
    assert float(step.max()) < 0.5 * 50.0
    assert float(step.max()) < float(zstep.max())


def test_hilbert_keys_put_atoms_on_the_box_max_face_among_their_neighbors():
    """Atoms exactly ON the box's max face (x == hi: a tiled plane on a bisection cut) get the last cell, not one past the grid: they sort among
    their spatial neighbors, not after every in-box atom."""
    g = torch.Generator().manual_seed(7)
    pos = torch.rand(5000, 3, generator=g, dtype=torch.float64) * 100.0
    pos[:, 2] *= (
        2.0  # a 1:1:2 slab: in a bounding CUBE the max-x face sits at frac 0.5, in a half the curve visits last
    )
    face = torch.rand(200, 3, generator=g, dtype=torch.float64) * 100.0
    face[:, 2] *= 2.0
    face[:, 0] = 100.0 + 1e-3
    pos = torch.cat([pos, face])
    uid = torch.arange(int(pos.shape[0]))
    order = torch.argsort(hilbert_sort_keys(pos, uid, int(pos.shape[0])))
    rank_of = torch.empty_like(order)
    rank_of[order] = torch.arange(int(order.numel()))
    assert float(rank_of[5000:].float().min()) < 0.5 * float(
        pos.shape[0]
    )  # spread along the curve, not packed at its end
    path = pos[order]
    assert float((path[1:] - path[:-1]).norm(dim=1).max()) < 60.0
