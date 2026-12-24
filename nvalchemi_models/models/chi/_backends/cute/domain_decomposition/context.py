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

"""Domain decomposition, row ownership and the spatial HALO column set of a rank.

Atoms are owned in contiguous 128-aligned ranges of the spatially ordered atoms (they approximate spatial domains). The KEY COLUMN set of a rank is
its owned atoms followed by a spatial halo: every atom within the maximum reach of the rank's owned region, periodic images included. Two reaches are
supported: the list heads' (list cutoff + skin) and the dense heads' (30 A): the list column set is a subset of the dense one.

Pure torch, device-agnostic, no collectives: this module only decides WHO owns what and WHICH global atoms a rank needs as columns. The exchange and the
owned-atom geometry builders consume :class:`RankColumns`. ``partition_rows`` and ``check_no_empty_rank`` live here (not in ``partition``) because
:meth:`DomainContext.build` calls them and ``partition`` imports this module.

The halo test is conservative and exact for orthorhombic cells: an atom is a halo candidate when, along every axis (fractional coordinates, wrapped over
the periodic images), its distance to the fractional bounding interval of the owned atoms is within ``reach x |reciprocal vector|``. A true neighbor
(cartesian distance <= reach to some owned atom) always passes; for triclinic cells the test may include extra atoms (never miss one).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import Tensor

from ..planning.route_report import record_refusal
from .refusals import EmptyRankRefused

__all__ = [
    "DomainContext",
    "RankColumns",
    "attention_pad",
    "check_no_empty_rank",
    "chunk_columns",
    "domain_order",
    "halo_columns",
    "partition_rows",
    "rank_columns",
]

ROW_ALIGN = 128  # owned ranges start / end on tile boundaries (the rect kernels' row0 contract)


@dataclass(frozen=True)
class DomainContext:
    """One rank of a domain-decomposed run: ``world`` ranks over ``n`` atoms; this rank owns rows ``[row0, row0 + nr)``."""

    rank: int
    world: int
    n: int
    row0: int
    nr: int

    @classmethod
    def build(cls, rank: int, world: int, n: int, align: int = ROW_ALIGN) -> DomainContext:
        starts = partition_rows(n, world, align)
        return cls(
            rank=rank, world=world, n=n, row0=starts[rank], nr=starts[rank + 1] - starts[rank]
        )


def partition_rows(n: int, world: int, align: int = ROW_ALIGN) -> list[int]:
    """``world + 1`` row boundaries: contiguous ranges, every interior boundary a multiple of ``align``, sizes as equal as the alignment
    allows (tiles are dealt round-robin to the first ranks; the last range ends at ``n``). A rank may own zero rows when
    ``n < world * align``."""
    if world < 1 or n < 0 or align < 1:
        raise ValueError(f"partition_rows(n={n}, world={world}, align={align})")
    tiles = -(-n // align)
    base, extra = divmod(tiles, world)
    bounds = [0]
    for r in range(world):
        bounds.append(min(n, bounds[-1] + (base + (1 if r < extra else 0)) * align))
    bounds[-1] = n
    return bounds


def check_no_empty_rank(n: int, world: int, entry: str, align: int = ROW_ALIGN) -> None:
    """Raise :class:`EmptyRankRefused` (recorded first) when :func:`partition_rows` gives some rank no rows. Host arithmetic only; call it
    at a domain-decomposed entry point before its first collective."""
    bounds = partition_rows(int(n), int(world), align)
    empty = [r for r in range(int(world)) if bounds[r + 1] == bounds[r]]
    if not empty:
        return
    need = (int(world) - 1) * align + 1
    exc = EmptyRankRefused(
        f"{entry}: {n} atoms on {world} ranks leave rank(s) {empty} with no owned rows (128-row-aligned ownership needs "
        f">= {need} atoms for {world} ranks); use at most {max(1, -(-int(n) // align))} rank(s) for this system",
        entry=entry, n=int(n), world=int(world), empty_ranks=empty, need=need,
    )  # fmt: skip
    record_refusal(exc)
    raise exc


def attention_pad(n_below: int, align: int = ROW_ALIGN) -> int:
    """Dead columns prepended to the attention's key columns so the owned block starts on a tile boundary (the rect kernels' ``row0`` contract: a multiple of 128;
    the forward bundle refuses anything else): ``(-n_below) % align`` where ``n_below`` = halo columns with a smaller global id than the owned rows."""
    return (-int(n_below)) % align


@dataclass(frozen=True)
class RankColumns:
    """The key columns of one rank. ``cols`` = owned global ids (ascending, contiguous) then halo ids (ascending); ``local(g)`` maps a global id.
    ``list_mask`` marks the columns the list heads need (owned rows and the list-reach halo); the dense heads need every column."""

    ctx: DomainContext
    cols: Tensor  # (NC,) int64 global atom ids
    list_mask: Tensor  # (NC,) bool

    @property
    def n_cols(self) -> int:
        return int(self.cols.numel())

    @property
    def n_halo(self) -> int:
        return self.n_cols - self.ctx.nr

    def global_to_local(self) -> Tensor:
        """``(n,)`` int32 local column index of every global atom, -1 where the atom is not a column of this rank."""
        g2l = torch.full((self.ctx.n,), -1, dtype=torch.int32, device=self.cols.device)
        g2l[self.cols] = torch.arange(self.n_cols, dtype=torch.int32, device=self.cols.device)
        return g2l


HALO_VOXEL = 2.0  # target voxel edge (A) of the halo search grid; the dilation radius is derived from the reach, so every reach shares one grid (tiers nest)


def halo_columns(pos: Tensor, cell: Tensor, pbc: Tensor, owned: Tensor, reach: float) -> Tensor:
    """Global ids of the atoms OUTSIDE ``owned`` that lie within ``reach`` of the owned atoms (ascending, periodic images included).

    A VOXEL search instead of the owned set's axis-aligned bounding box: the owned atoms occupy voxels of a fractional-space grid (edge ~ ``HALO_VOXEL`` A
    perpendicular width), the occupied set is dilated by ``ceil(reach / edge)`` voxels per axis (circularly on the periodic axes), and every other atom in a
    marked voxel is a column. It is a conservative superset of the exact within-``reach`` set (two points within ``reach`` are at most that many voxels
    apart per axis) with a thin shell of slack of about one voxel; a bounding box of a Morton-contiguous owned range can cover a large part of the cell (up to
    every atom becoming a column), the voxel shell is O(surface x reach).

    Args:
        pos: ``(N, 3)`` cartesian positions (any wrapping).
        cell: ``(3, 3)`` lattice rows (``pos = frac @ cell``); a non-periodic system passes any invertible cell.
        pbc: ``(3,)`` bool per axis.
        owned: ``(NR,)`` int64 global ids of the owned atoms.
        reach: maximum interaction distance (cutoff + skin).
    """
    n = pos.shape[0]
    if owned.numel() == 0:
        return torch.empty(0, dtype=torch.long, device=pos.device)
    dev = pos.device
    cell = cell.to(pos.dtype)
    inv = torch.linalg.inv(cell)
    pbc = pbc.to(torch.bool).to(dev)
    recip = inv.norm(dim=0)  # |b_a|: the fractional change per unit cartesian distance along axis a
    step = (
        1 << 22
    )  # atoms per chunk: the (N, 3) fractional / voxel-index temporaries never exist for the whole system

    def frac_of(sl: slice) -> Tensor:
        f = pos[sl] @ inv
        return torch.where(pbc, f - torch.floor(f), f)  # wrap the periodic axes into [0, 1)

    lo_np = torch.full((3,), float("inf"), dtype=pos.dtype, device=dev)
    hi_np = torch.full((3,), float("-inf"), dtype=pos.dtype, device=dev)
    if not bool(pbc.all()):  # the extent of the non-periodic axes
        for a0 in range(0, n, step):
            f = frac_of(slice(a0, min(n, a0 + step)))
            lo_np, hi_np = (
                torch.minimum(lo_np, f.min(0).values),
                torch.maximum(hi_np, f.max(0).values),
            )
    dims, ks, wv, origin = [], [], [], []
    for a in range(3):
        w_target = float(HALO_VOXEL * recip[a])
        if bool(pbc[a]):
            na = max(1, int(1.0 / w_target))
            w, o = 1.0 / na, 0.0
        else:
            o, w = float(lo_np[a]), w_target
            na = int((float(hi_np[a]) - o) / w) + 2
        dims.append(na)
        wv.append(w)
        origin.append(o)
        ks.append(int(math.ceil(float(reach * recip[a]) / w)))
    lin_dtype = (
        torch.int32 if dims[0] * dims[1] * dims[2] < 2**31 else torch.long
    )  # one linear voxel id per atom (4 B), not an (N, 3) int64 array
    lin = torch.empty(n, dtype=lin_dtype, device=dev)
    for a0 in range(0, n, step):
        sl = slice(a0, min(n, a0 + step))
        f = frac_of(sl)
        ix = [
            ((f[:, a] - origin[a]) / wv[a]).floor().long().clamp(0, dims[a] - 1) for a in range(3)
        ]
        lin[sl] = ((ix[0] * dims[1] + ix[1]) * dims[2] + ix[2]).to(lin_dtype)
    grid = torch.zeros(dims, dtype=torch.bool, device=dev)
    grid.view(-1)[lin[owned].long()] = True
    for a in range(3):  # separable box dilation by +-k voxels (circular on the periodic axes)
        k = min(ks[a], dims[a]) if bool(pbc[a]) else ks[a]
        out = grid.clone()
        for sft in range(1, k + 1):
            if bool(pbc[a]):
                out |= torch.roll(grid, sft, a) | torch.roll(grid, -sft, a)
            else:
                lo_sl = [slice(None)] * 3
                hi_sl = [slice(None)] * 3
                lo_sl[a], hi_sl[a] = slice(sft, None), slice(None, -sft)
                if sft < dims[a]:
                    out[tuple(lo_sl)] |= grid[tuple(hi_sl)]
                    out[tuple(hi_sl)] |= grid[tuple(lo_sl)]
        grid = out
    keep = grid.view(-1)[lin.long()] if lin_dtype is torch.long else grid.view(-1)[lin]
    keep[owned] = False
    return torch.nonzero(keep, as_tuple=False).reshape(-1)


def domain_order(pos: Tensor, cell: Tensor, pbc: Tensor, world: int) -> Tensor:
    """Atom order whose contiguous ``partition_rows`` ranges are COMPACT 3-D blocks: orthogonal recursive bisection of the ranks (split at the median of the
    longest extent, counts fixed by the 128-aligned ``partition_rows`` bounds), then a Hilbert order inside every rank's block (``tile_csr.hilbert_perm``: compact
    128-row tiles and, without the Morton order's jumps, compact row chunks of any length). A plain Morton order of the whole system cuts a non-power-of-two box into long fractal pieces whose halo (the shell around the block) is several
    times the owned set; with this order the halo / owned ratio falls with the atoms per rank like a cube's surface / volume. Returns the permutation (``pos[perm]``)."""
    from ...._geometry.tiles.boxes import hilbert_perm

    n = int(pos.shape[0])
    bounds = partition_rows(n, world)
    cellf = cell.to(pos.dtype)
    inv = torch.linalg.inv(cellf)
    frac = pos @ inv
    pbc = pbc.to(torch.bool).to(pos.device)
    frac = torch.where(pbc, frac - torch.floor(frac), frac)
    width = 1.0 / inv.norm(dim=0)  # perpendicular width of the cell along each fractional axis (A)
    parts: list[Tensor | None] = [None] * world

    def bisect(idx: Tensor, r0: int, r1: int) -> None:
        if r1 - r0 == 1:
            parts[r0] = idx
            return
        rm = (r0 + r1) // 2
        take = bounds[rm] - bounds[r0]
        f = frac[idx]
        ext = (f.max(0).values - f.min(0).values) * width
        a = int(torch.argmax(ext))
        order = torch.argsort(f[:, a])
        bisect(idx[order[:take]], r0, rm)
        bisect(idx[order[take:]], rm, r1)

    bisect(torch.arange(n, device=pos.device), 0, world)
    out = [idx[hilbert_perm(pos[idx])] if idx.numel() > 1 else idx for idx in parts]
    return torch.cat(out)


def chunk_columns(n: int, row0: int, nr: int, device=None) -> RankColumns:
    """A row CHUNK of a single-rank system: the columns are ALL ``n`` atoms in their own order (the chunk's rows are the local columns
    ``[row0, row0 + nr)``; use ``build_rank_geometry(..., row_start=row0)``)."""
    ctx = DomainContext(rank=0, world=1, n=n, row0=row0, nr=nr)
    cols = torch.arange(n, dtype=torch.long, device=device)
    return RankColumns(ctx=ctx, cols=cols, list_mask=torch.ones(n, dtype=torch.bool, device=device))


def rank_columns(
    pos: Tensor,
    cell: Tensor,
    pbc: Tensor,
    ctx: DomainContext,
    list_reach: float,
    dense_reach: float | None = None,
) -> RankColumns:
    """The column set of ``ctx``'s rank: owned rows, then the halo within ``dense_reach`` (default: ``list_reach``); ``list_mask`` flags
    the owned rows and the halo atoms within ``list_reach``."""
    dense_reach = float(list_reach if dense_reach is None else dense_reach)
    if dense_reach < list_reach:
        raise ValueError("dense_reach must be >= list_reach")
    owned = torch.arange(ctx.row0, ctx.row0 + ctx.nr, device=pos.device)
    halo_dense = halo_columns(pos, cell, pbc, owned, dense_reach)
    halo_list = (
        halo_columns(pos, cell, pbc, owned, float(list_reach))
        if dense_reach > list_reach
        else halo_dense
    )
    cols = torch.cat([owned, halo_dense])
    in_list = torch.zeros(ctx.n, dtype=torch.bool, device=pos.device)
    in_list[owned] = True
    in_list[halo_list] = True
    return RankColumns(ctx=ctx, cols=cols, list_mask=in_list[cols])
