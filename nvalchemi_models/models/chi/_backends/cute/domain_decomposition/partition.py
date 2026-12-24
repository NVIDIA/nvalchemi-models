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

"""Domain decomposition: NO per-total-atom state on any rank. A rank holds only its OWNED atoms ``(gid, pos, z)`` and the HALO atoms a neighbor pushes to it.

* :class:`DomainDescriptor` -- the global description every rank keeps: the cell, ``pbc``, ``N``, the gid bounds of every rank (``[bounds[r], bounds[r + 1])``,
  contiguous per rank, 128-aligned: ``context.partition_rows``) and the fractional bounding box of every rank's owned atoms. O(world), no per-atom array.
* :func:`neighbor_halo` -- the halo by NEIGHBOUR EXCHANGE: a rank sends each rank whose box is within ``reach`` of its own the owned atoms that are within ``reach`` of
  that rank's box (per-axis fractional test, periodic images included: the conservative test of ``context.halo_columns``), and receives its halo the same way.
  The halo arrives grouped by sender rank and, inside a sender, in ascending gid; because ownership is gid-contiguous per rank that IS ascending global order, which
  is the attention layout the reach backward needs (``geometry._attention_layout``). The send lists double as the :class:`HaloExchange` send lists (no gid ->
  owner request round).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
import torch.distributed as dist
from torch import Tensor

from .context import DomainContext, check_no_empty_rank, partition_rows

if TYPE_CHECKING:
    from .halo_exchange import HaloExchange

__all__ = ["DomainDescriptor", "LocalHalo", "halo_exchange_of", "neighbor_halo"]


@dataclass(frozen=True)
class DomainDescriptor:
    """The global description of a distributed system: O(world) numbers, no per-atom array."""

    cell: Tensor  # (3, 3)
    pbc: Tensor  # (3,) bool
    n: int  # total atoms
    bounds: list[int]  # world + 1 gid bounds (contiguous, 128-aligned ownership)
    box_lo: Tensor  # (world, 3) fractional lower corner of every rank's owned atoms (periodic axes wrapped into [0, 1))
    box_hi: Tensor  # (world, 3)

    @property
    def world(self) -> int:
        return len(self.bounds) - 1

    @classmethod
    def from_owned(
        cls, owned_pos: Tensor, cell: Tensor, pbc: Tensor, n: int, rank: int, world: int, group=None
    ) -> DomainDescriptor:
        """Each rank passes ONLY its owned positions; the boxes are all-gathered (``world`` x 6 numbers)."""
        check_no_empty_rank(
            n, world, "DomainDescriptor.from_owned"
        )  # every rank alike, before the all_gather (an empty block has no box)
        inv = torch.linalg.inv(cell.to(owned_pos.dtype))
        pbc = pbc.to(torch.bool).to(owned_pos.device)
        frac = (owned_pos @ inv).double()
        frac = torch.where(pbc, frac - torch.floor(frac), frac)
        # An owned block that touches the periodic boundary has atoms at both ends of the wrapped coordinate (an atom at 0.001 displaced to -0.0001 wraps to 0.9999): a
        # plain min / max would then be the WHOLE axis and every rank would be a neighbor of every other. Unwrap each periodic
        # axis around the circular mean of the block instead, so the box is a short interval (possibly with lo < 0 or hi > 1; the tests below compare against the point's images).
        ang = 2 * torch.pi * frac
        centre = torch.atan2(torch.sin(ang).mean(0), torch.cos(ang).mean(0)) / (
            2 * torch.pi
        )  # (3,) in (-0.5, 0.5]
        rel = frac - centre
        rel = rel - torch.round(rel)  # in [-0.5, 0.5]
        unwrapped = torch.where(pbc, rel + centre, frac)
        mine = torch.stack([unwrapped.min(0).values, unwrapped.max(0).values])  # (2, 3)
        boxes = [torch.empty_like(mine) for _ in range(world)]
        if world > 1:
            dist.all_gather(boxes, mine, group=group)
        else:
            boxes = [mine]
        allb = torch.stack(boxes)  # (world, 2, 3)
        del rank
        return cls(
            cell=cell,
            pbc=pbc,
            n=int(n),
            bounds=partition_rows(int(n), world),
            box_lo=allb[:, 0],
            box_hi=allb[:, 1],
        )


def _axis_gap(f: Tensor, lo: Tensor, hi: Tensor, pbc: Tensor) -> Tensor:
    """Distance (fractional units) of points ``f (M, 3)`` to the interval ``[lo, hi]`` per axis, minimised over the periodic images."""
    d0 = torch.clamp(lo - f, min=0) + torch.clamp(f - hi, min=0)
    dp = torch.clamp(lo - (f + 1), min=0) + torch.clamp((f + 1) - hi, min=0)
    dm = torch.clamp(lo - (f - 1), min=0) + torch.clamp((f - 1) - hi, min=0)
    return torch.where(pbc, torch.minimum(d0, torch.minimum(dp, dm)), d0)


def _box_gap(lo_a: Tensor, hi_a: Tensor, lo_b: Tensor, hi_b: Tensor, pbc: Tensor) -> Tensor:
    """Per-axis gap between the intervals ``[lo_a, hi_a]`` and ``[lo_b, hi_b]`` (fractional), minimised over the periodic images."""
    best = None
    for s in (-1.0, 0.0, 1.0):
        g = torch.clamp(torch.maximum(lo_b + s - hi_a, lo_a - hi_b - s), min=0)
        best = g if best is None else torch.minimum(best, g)
    g0 = torch.clamp(torch.maximum(lo_b - hi_a, lo_a - hi_b), min=0)
    return torch.where(pbc, best, g0)


@dataclass
class LocalHalo:
    """The halo of one rank, from the neighbor exchange. ``gid / pos / z`` ascending gid; ``send_idx`` = LOCAL owned rows sent to the peers in peer order."""

    gid: Tensor  # (n_halo,) int64
    pos: Tensor  # (n_halo, 3) float
    z: Tensor  # (n_halo,) uint8 / int
    send_idx: (
        Tensor  # (sum send_splits,) int64 local owned row of every sent atom, peers in rank order
    )
    send_splits: list[int]
    recv_splits: list[int]
    n_below: int | None = (
        None  # halo entries with a smaller gid than the owned block (set once per epoch: spares the per-step host read)
    )


def neighbor_halo(
    owned_pos: Tensor,
    owned_z: Tensor,
    ctx: DomainContext,
    desc: DomainDescriptor,
    reach: float,
    group=None,
) -> LocalHalo:
    """Halo of this rank by neighbor exchange. ``owned_pos (nr, 3)``, ``owned_z (nr,)`` are the rank's atoms in ascending-gid order (row ``i`` = gid ``ctx.row0 + i``)."""
    world, rank = ctx.world, ctx.rank
    dev = owned_pos.device
    cell = desc.cell.to(owned_pos.dtype)
    inv = torch.linalg.inv(cell)
    pbc = desc.pbc.to(dev)
    delta = (reach * inv.norm(dim=0)).to(torch.float64)  # fractional reach per axis
    frac = (owned_pos @ inv).double()
    frac = torch.where(pbc, frac - torch.floor(frac), frac)
    lo_me, hi_me = desc.box_lo[rank].to(dev), desc.box_hi[rank].to(dev)
    # Vectorised over the peers: ONE device test of every rank box against mine (the boxes farther apart than the reach on some axis send nothing), then the per-atom test only for the
    # near peers, a few at a time (a peer-group keeps the (rows x peers x 3) temporaries small), and ONE nonzero over the stacked (peers x rows) mask: peers in rank order, rows ascending.
    lo_all, hi_all = desc.box_lo.to(dev), desc.box_hi.to(dev)
    near = (_box_gap(lo_me[None], hi_me[None], lo_all, hi_all, pbc) <= delta).all(dim=-1)
    near[rank] = False
    peers = torch.nonzero(near).flatten()  # the one host read of the peer set
    k = int(peers.numel())
    send_all = torch.zeros(world, dtype=torch.long, device=dev)
    if k:
        masks = []
        for g0 in range(0, k, 4):
            pg = peers[g0 : g0 + 4]
            masks.append(
                (_axis_gap(frac[:, None, :], lo_all[pg][None], hi_all[pg][None], pbc) <= delta).all(
                    dim=-1
                )
            )
        mask = torch.cat(masks, dim=1)  # (nr, k)
        send_all[peers] = mask.sum(0)
        send_idx = torch.nonzero(mask.t())[
            :, 1
        ].contiguous()  # (peer position, row): peer-major, row ascending
    else:
        send_idx = torch.empty(0, dtype=torch.long, device=dev)
    send_splits = [int(c) for c in send_all.tolist()]
    counts = torch.tensor(send_splits, dtype=torch.long, device=dev)
    recv_counts = torch.empty_like(counts)
    if world > 1:
        dist.all_to_all_single(recv_counts, counts, group=group)
    else:
        recv_counts = counts.clone()
    recv_splits = [int(c) for c in recv_counts.tolist()]
    n_recv = sum(recv_splits)
    gid_o = ctx.row0 + torch.arange(
        owned_pos.shape[0], device=dev, dtype=torch.long
    )  # the REAL rows (a ragged last block is shorter than ctx.nr)
    out = []
    for src, dt in ((gid_o, torch.long), (owned_pos, owned_pos.dtype), (owned_z, owned_z.dtype)):
        send = src.index_select(0, send_idx).contiguous()
        recv = torch.empty((n_recv, *src.shape[1:]), dtype=dt, device=dev)
        if world > 1:
            dist.all_to_all_single(
                recv,
                send,
                output_split_sizes=recv_splits,
                input_split_sizes=send_splits,
                group=group,
            )
        out.append(recv)
    return LocalHalo(out[0], out[1], out[2], send_idx, send_splits, recv_splits)


def halo_exchange_of(
    halo: LocalHalo,
    ctx: DomainContext,
    group=None,
    below_cap: int | None = None,
    above_cap: int | None = None,
) -> HaloExchange:
    """The key-side :class:`HaloExchange` of a neighbor halo (no gid -> owner request round: the send lists are already local row indices)."""
    from .halo_exchange import HaloExchange

    return HaloExchange(
        ctx,
        halo.gid,
        halo.send_idx,
        halo.recv_splits,
        halo.send_splits,
        group,
        below_cap=below_cap,
        above_cap=above_cap,
    )
