# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The geometry of one domain-decomposition rank: its owned atoms against the halo columns, and the row chunks of that rank.

A rank owns the global rows ``[row0, row0 + nr)`` (:class:`~.context.DomainContext`) and reads the key columns ``cols`` = owned
rows first, then the spatial halo. :func:`build_rank_geometry` (global ids known) and :func:`build_local_geometry` (owned atoms and
the neighbor-exchange halo only) build the geometry dict the rectangular layer plan reads, in LOCAL column space (column ``c`` of the
rank is ``cols[c]`` of the system):

    nbr_disp (1, NR, C, 3) / nbr_dist (1, NR, C)   the owned rows' image list against every atom the rank sees
    nbr_col  (1, NR, C) int32                      LOCAL column ids (unused slots 0)
    pos (1, NC, 3) / sid (1, NC) / col_amask (1, NC) int32   per local column
    amask (1, NR) bool / head_mask (1, NR, H)      per owned row
    tile_rowptr (1, TR + 1) / tile_cols (1, W) int32   the rectangular tile CSR (contract below)

``col_amask`` is the column-side atom mask the attention reads (``amask`` stays the rows' mask).

Rectangular tile CSR contract (the attention kernels' ``tile_rowptr`` / ``tile_cols`` for ``q`` over NR rows and ``k / v / gk`` over NC
columns): rows are tiled in 128 consecutive owned rows (``TR = ceil(NR / 128)``), columns in 128 consecutive local columns
(``TC = ceil(NC / 128)``). A pair (row tile a, column tile b) is listed iff both tiles hold a dense-live atom of a common sample and the
plain distance between the bounding boxes of those atoms is below the dense cutoff (the builder is
:func:`~.._backends.cute.periodic_dense.step.local_rect_tile_csr`).

The attention layout of a rank is ``pad dead columns | halo below | owned | halo above`` in increasing global order, with the owned block
starting on a 128 boundary: the list-attention backward of the high-precision kernel pair is exact only on globally ordered key columns.
The chunk layout (:class:`ChunkGeometry`) treats one row chunk of the rank as a virtual rank of that same form.
"""

from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace

import torch
from torch import Tensor

from ..embedding.torch_stages import cell_geometry_reference
from ..periodic_dense.step import (
    LIST_BUILD_BLOCK_ROWS,
    TILE,
    image_lists,
    image_lists_live,
    local_rect_tile_csr,
)
from ..planning.kernel_table import file_module
from .context import DomainContext, RankColumns, attention_pad

__all__ = [
    "ChunkFrontier",
    "ChunkGeometry",
    "ChunkSet",
    "RankGeometry",
    "build_chunk_set",
    "build_local_geometry",
    "build_rank_geometry",
    "chunk_caps",
    "chunk_frontier",
    "chunk_marks",
    "chunk_starts",
    "frontier_reads",
    "layer_geometry",
    "local_list_width",
    "owned_first_columns",
    "remap_columns",
    "stored_list_width",
    "with_lists",
]

# cells per dense cutoff of the chunk dense-reach grid (finer = a tighter superset: the reach is a ball of cells)
DENSE_CELL_SPLIT = 4
# the coordinate of a dead (padding) column: far from every live atom
FAR_POSITION = 1.0e6


def remap_columns(nbr_col: Tensor, nbr_cnt: Tensor, g2l: Tensor, slots: int) -> Tensor:
    """Global column ids of the live slots -> local column ids; unused slots stay 0. Raises when a live slot's column is not a column of
    the rank (the halo is incomplete). ``nbr_col (NR, C)``, ``nbr_cnt (NR,)`` true counts (slots beyond ``C`` were dropped by the builder)."""
    live = torch.arange(slots, device=nbr_col.device)[None, :] < nbr_cnt.clamp(max=slots)[:, None]
    loc = g2l[nbr_col.long()]
    if bool(((loc < 0) & live).any()):
        raise RuntimeError(
            "halo incomplete: a live neighbor slot names an atom that is not a column of this rank"
        )
    return torch.where(live, loc, torch.zeros_like(loc)).to(torch.int32)


@dataclass
class RankGeometry:
    """The rank's geometry dict ``g`` (module docstring) plus the true list counts (``(NR,)``, for the overflow check).

    ``att_row0`` / ``att_cols`` / ``att_pad``: the attention's column layout: ``att_pad`` dead columns, then the key columns in increasing
    global order (``att_cols``, the global ids of the live ones) with the owned rows the 128-aligned block ``[att_row0, att_row0 + NR)``.
    ``None`` / 0 when the rank has no halo."""

    g: dict[str, Tensor]
    nbr_cnt: Tensor
    att_row0: int | None = None
    att_cols: Tensor | None = None
    att_pad: int = 0

    @property
    def n_rows(self) -> int:
        return int(self.g["amask"].shape[1])

    @property
    def n_cols(self) -> int:
        return int(self.g["pos"].shape[1])


def _cell_tables(
    cell: Tensor, pbc: Tensor, sid: Tensor, native: bool
) -> tuple[Tensor, Tensor, Tensor]:
    """``(cell_pa, inv_pa, pbc_pa)`` of ONE sample's rows (``sid < 0`` = padding: identity / identity / no PBC): the ``cell_geometry``
    kernel when ``native``, else its torch reference."""
    if native:
        cg = file_module("cell_geometry/cell_geometry.py").cell_geometry
        _, _, cell_pa, inv_pa, pbc_pa = cg(
            cell[None].to(torch.float32).contiguous(),
            pbc[None].to(torch.bool).contiguous(),
            sid[None].to(torch.int64),
        )
    else:
        _, _, cell_pa, inv_pa, pbc_pa = cell_geometry_reference(
            cell[None].to(torch.float32), pbc[None].to(torch.bool), sid.to(torch.int32)[None]
        )
    return cell_pa[0], inv_pa[0], pbc_pa[0]


@dataclass
class ListSource:
    """A compact rank geometry's owned-row image lists: the geometry keeps the list columns and the counts only, and ``nbr_disp`` /
    ``nbr_dist`` of a row span are rebuilt on use by the same builder call over the same columns: bitwise the stored lists (a
    deterministic per-row builder; dead slots its own padding, width ``width`` <= the builder's ``slots``). Saves ``16 C`` bytes per owned
    row for one list build per span and use."""

    pos: Tensor
    cell_pa: Tensor
    inv_pa: Tensor
    pbc_pa: Tensor
    am32: Tensor
    sid: Tensor
    list_cutoff: float
    slots: int  # the builder's cap of the build that produced the stored columns
    width: int  # the stored list width C
    row0: int  # the owned rows' first local column
    native: bool

    def rows(self, r0: int, n: int) -> tuple[Tensor, Tensor]:
        """``(nbr_disp (n, C, 3), nbr_dist (n, C))`` of owned rows ``[r0, r0 + n)``."""
        nd, ndist, _, _ = image_lists(
            self.pos, self.cell_pa, self.inv_pa, self.pbc_pa, self.am32, self.sid,
            self.list_cutoff, self.slots, self.row0 + int(r0), int(n), self.native,
        )  # fmt: skip
        if self.width < self.slots:
            nd, ndist = nd[:, : self.width].contiguous(), ndist[:, : self.width].contiguous()
        return nd, ndist


def stored_list_width(g: dict) -> int:
    """The list width ``C`` of a (full or compact) rank geometry."""
    return int(g["nbr_dist"].shape[-1]) if "nbr_dist" in g else int(g["_lists"].width)


def with_lists(g: dict, r0: int, n: int) -> dict:
    """``g`` (a geometry of owned rows ``[r0, r0 + n)``, already sliced) with its ``nbr_disp`` / ``nbr_dist``: the stored ones, or a compact
    geometry's rebuilt by its :class:`ListSource`; a compact chunk geometry's list columns and per-column arrays are rebuilt the same way."""
    out = g
    if "nbr_dist" not in g:
        nd, ndist = g["_lists"].rows(r0, n)
        out = {**out, "nbr_disp": nd[None], "nbr_dist": ndist[None]}
    if "att_nbr_col" not in g and "_att_cols" in g:
        out = {**out, "att_nbr_col": g["_att_cols"].build()[None]}
    if "att_pos" not in g and "_colgeom" in g:
        out = {**out, **g["_colgeom"].build()}
    return out


def build_rank_geometry(
    rc: RankColumns,
    *,
    pos: Tensor,
    cell: Tensor,
    pbc: Tensor,
    sid: Tensor,
    head_mask: Tensor,
    dense_live: Tensor | None,
    list_cutoff: float,
    dense_cutoff: float,
    slots: int,
    native: bool = False,
    row_start: int = 0,
    live_capacity: bool = False,
) -> RankGeometry:
    """Rank ``rc``'s geometry from the FULL system (single sample; ``sid < 0`` = padding).

    Args:
        pos: ``(N, 3)`` fp32. cell: ``(3, 3)``. pbc: ``(3,)`` bool. sid: ``(N,)`` int (-1 padding).
        head_mask: ``(N, H)`` per-atom head mask (the layer's, before ``* amask``). dense_live: ``(N,)`` 1 where the atom has a live dense
            head, or ``None`` (no atom has one: no ``(N,)`` array).
        list_cutoff / dense_cutoff: the list and dense heads' reaches (the dense one is the tile CSR's box cutoff).
        row_start: the owned rows' first LOCAL column (0 for a rank; the chunk's ``row0`` when ``rc.cols`` is the full column set).
        slots: list capacity ``C`` (the builder's cap). native: the ``list_images`` kernel (CUDA) instead of the torch reference.
        live_capacity: shrink ``C`` to the live maximum rounded up to 32 (one host sync): the lists, the arenas and the kernels then carry
            the live width, not the padded one.
    """
    ctx = rc.ctx
    n, nr = ctx.n, ctx.nr
    if nr == 0:
        raise ValueError("a rank without owned rows has no layer to run")
    dev = pos.device
    sid32 = sid.to(torch.int32)
    am = sid32 >= 0
    cell_pa, inv_pa, pbc_pa = _cell_tables(cell, pbc, sid, native)
    nd, ndist, ncol, cnt, slots = image_lists_live(
        pos.to(torch.float32).contiguous(), cell_pa, inv_pa, pbc_pa, am.to(torch.int32), sid32,
        list_cutoff, slots, ctx.row0, nr, native, live_capacity,
    )  # fmt: skip
    cols = rc.cols.to(dev)
    g2l = rc.global_to_local()
    if g2l.shape[0] != n:
        raise RuntimeError(f"global_to_local has {g2l.shape[0]} rows, expected {n}")
    loc = remap_columns(ncol, cnt, g2l, slots)
    pos_l, sid_l, am_l = pos.to(torch.float32)[cols], sid32[cols], am[cols]
    dl_cols = (
        dense_live[cols]
        if dense_live is not None
        else torch.zeros(int(cols.numel()), dtype=torch.int32, device=dev)
    )
    rowptr, tcols = local_rect_tile_csr(
        pos_l, am_l, sid_l, dl_cols, float(dense_cutoff), nr, row_start=row_start
    )
    # a rank's owned rows come first (row_start 0); a row chunk of the full column set starts at its row0
    own = cols[row_start : row_start + nr]
    g = {
        "nbr_disp": nd[None],
        "nbr_dist": ndist[None],
        "nbr_col": loc[None],
        "pos": pos_l[None].contiguous(),
        "sid": sid_l[None].contiguous(),
        "col_amask": am_l.to(torch.int32)[None].contiguous(),
        "amask": am[own][None].contiguous(),
        "head_mask": head_mask[own][None].to(torch.float32).contiguous(),
        "tile_rowptr": rowptr,
        "tile_cols": tcols,
    }
    att_row0, att_cols, att_pad = None, None, 0
    if row_start == 0 and int(cols.numel()) > nr:
        att_row0, att_cols, att_pad = _attention_layout(
            g, cols, nr, loc, cnt, slots, dl_cols, float(dense_cutoff), pos_l, am_l, sid_l
        )
    return RankGeometry(g=g, nbr_cnt=cnt, att_row0=att_row0, att_cols=att_cols, att_pad=att_pad)


def _empty_tile_csr(nr: int, device: torch.device) -> tuple[Tensor, Tensor]:
    """The CSR of a rank whose dense heads are dead: every row pointer 0 and a one-entry column list (the rectangular kernels take any width
    >= 1 and never read it; a ``(1, TR * TC)`` placeholder is O(rows x columns / 128^2))."""
    tr = -(-nr // TILE)
    return (
        torch.zeros(1, tr + 1, dtype=torch.int32, device=device),
        torch.full((1, 1), -1, dtype=torch.int32, device=device),
    )


def _attention_layout(g, cols, nr, loc, cnt, slots, dense_live, dense_cutoff, pos_l, am_l, sid_l):
    """Add the attention-side layout to ``g`` (``att_*`` keys): ``pad`` DEAD columns, then the key columns in INCREASING GLOBAL ORDER with the
    owned rows the contiguous block at ``att_row0 = pad + n_below`` (a multiple of 128: the rectangular kernels' ``row0`` contract). The list
    attention's high-precision backward is exact only on globally ordered key columns (owned-first rank layouts gave rms 0.4-0.6 on every
    output, the same calls on sorted columns 1.5e-6; the forward tolerates any order). Dead columns: ``amask`` 0, ``sid`` -1, ``pos`` far, no
    list slot names them, their key rows are zero (``HaloExchange.as_global``). Returns ``(att_row0, att_cols, pad)``; ``att_cols`` = global
    ids of the live columns."""
    dev = cols.device
    perm = torch.argsort(cols)
    acols = cols[perm]
    if not bool((acols[1:] > acols[:-1]).all()):
        # duplicates or disorder would silently reproduce the owned-first failure
        raise RuntimeError(
            "attention key columns must be in strictly increasing global order (high-precision backward requirement)"
        )
    inv = torch.empty_like(perm)
    inv[perm] = torch.arange(perm.numel(), device=dev)
    n_below = int(inv[0])
    if not bool((inv[:nr] == n_below + torch.arange(nr, device=dev)).all()):
        raise RuntimeError(
            "the owned rows must be one contiguous block of the globally ordered columns"
        )
    pad = attention_pad(n_below)
    row0n = pad + n_below
    live = torch.arange(slots, device=dev)[None, :] < cnt.clamp(max=slots)[:, None]
    own = (row0n + torch.arange(nr, device=dev, dtype=torch.int32))[:, None].expand(nr, slots)
    ncol = torch.where(live, (inv + pad).to(torch.int32)[loc.long()], own).contiguous()

    def padded(x, fill):
        if pad == 0:
            return x[perm].contiguous()
        return torch.cat(
            [torch.full((pad, *x.shape[1:]), fill, dtype=x.dtype, device=dev), x[perm]]
        ).contiguous()

    dl = padded(dense_live, 0)  # ``dense_live`` = the columns' values (NC,)
    pos_a = padded(pos_l, FAR_POSITION)
    am_a, sid_a = padded(am_l.to(torch.int32), 0), padded(sid_l, -1)
    if bool((dl > 0).any()):
        rowptr, tcols = local_rect_tile_csr(
            pos_a, am_a.bool(), sid_a, dl, dense_cutoff, nr, row_start=row0n
        )
    else:
        rowptr, tcols = _empty_tile_csr(nr, dev)
    g["att_nbr_col"] = ncol[None]
    g["att_pos"] = pos_a[None]
    g["att_sid"] = sid_a[None]
    g["att_col_amask"] = am_a[None]
    g["att_tile_rowptr"], g["att_tile_cols"] = rowptr, tcols
    g["att_row0"] = row0n
    return row0n, acols, pad


def owned_first_columns(g: dict, rows: slice | None = None) -> Tensor:
    """The OWNED-FIRST column ids ``(1, R, C)`` int32 of the rows ``rows`` (the embedding's column space ``[owned | halo below | halo
    above]``): stored as ``g["nbr_col"]`` by :func:`build_rank_geometry`, derived from ``g["att_nbr_col"]`` (the attention layout ``pad |
    below | owned | above``) for the geometries of :func:`build_local_geometry` (``g["_owned_first_map"]``): above -> ``nr + nb + k``, owned
    -> ``a - row0``, below -> ``nr + (a - pad)``."""
    rows = slice(None) if rows is None else rows
    if "nbr_col" in g:
        return g["nbr_col"][:, rows]
    row0, nr, nb, pad = g["_owned_first_map"]
    a = g["att_nbr_col"][:, rows]
    out = a - row0  # owned (int32 throughout: every id < 2^31)
    above = a >= row0 + nr
    below = a < row0
    out = torch.where(above, a - (row0 + nr) + (nr + nb), out)
    return torch.where(below, a - pad + nr, out).to(torch.int32).contiguous()


def layer_geometry(g: dict) -> dict:
    """``g`` for the layer session (``LayerSession.geom`` wants a ``nbr_col``): a geometry without the stored owned-first ids gets
    ``att_nbr_col`` under that name (the attention reads the ``att_*`` keys; the layer never reads the owned-first ids)."""
    return g if "nbr_col" in g else {**g, "nbr_col": g["att_nbr_col"]}


def _local_columns(
    owned_pos, halo, ctx, cell, pbc, below_cap, above_cap, owned_sid=None, native=False
) -> SimpleNamespace:
    """The local column set of :func:`build_local_geometry` (``pad`` dead | halo below | owned | halo above | ``tail`` dead) and its
    per-column cell geometry."""
    dev = owned_pos.device
    nr = ctx.nr
    nb = (
        int(halo.n_below)
        if getattr(halo, "n_below", None) is not None
        else int((halo.gid < ctx.row0).sum())
    )
    nh = int(halo.gid.numel())
    # static capacities: ``below_cap`` rounded to a tile of dead + below columns in front, ``above_cap`` above + dead columns behind
    # (the same numbers as ``HaloExchange``)
    if below_cap is None:
        pad = attention_pad(nb)
    else:
        pad = -(-int(below_cap) // TILE) * TILE - nb
        if pad < 0:
            raise RuntimeError(
                f"halo below the owned block ({nb}) exceeds the static capacity ({below_cap})"
            )
    tail = 0 if above_cap is None else int(above_cap) - (nh - nb)
    if tail < 0:
        raise RuntimeError(
            f"halo above the owned block ({nh - nb}) exceeds the static capacity ({above_cap})"
        )
    row0n = pad + nb
    far = torch.full((pad, 3), FAR_POSITION, dtype=torch.float32, device=dev)
    far_t = torch.full((tail, 3), FAR_POSITION, dtype=torch.float32, device=dev)
    pos_c = torch.cat(
        [far, halo.pos[:nb].float(), owned_pos.float(), halo.pos[nb:].float(), far_t]
    ).contiguous()
    sid_c = torch.cat(
        [
            torch.full((pad,), -1, dtype=torch.int32, device=dev),
            torch.zeros(nb, dtype=torch.int32, device=dev),
            torch.zeros(nr, dtype=torch.int32, device=dev)
            if owned_sid is None
            else owned_sid.to(device=dev, dtype=torch.int32),
            torch.zeros(nh - nb, dtype=torch.int32, device=dev),
            torch.full((tail,), -1, dtype=torch.int32, device=dev),
        ]
    )
    am = sid_c >= 0
    cell_pa, inv_pa, pbc_pa = _cell_tables(cell, pbc, sid_c, native)  # (nc,) per column
    return SimpleNamespace(
        nr=nr, nb=nb, nh=nh, pad=pad, tail=tail, row0n=row0n, pos_c=pos_c, sid_c=sid_c, am=am,
        cell_pa=cell_pa, inv_pa=inv_pa, pbc_pa=pbc_pa,
    )  # fmt: skip


def local_list_width(
    owned_pos: Tensor,
    halo,
    ctx: DomainContext,
    *,
    cell: Tensor,
    pbc: Tensor,
    list_cutoff: float,
    slots: int,
    native: bool = False,
    below_cap: int | None = None,
    above_cap: int | None = None,
    live_margin: int = 0,
    owned_sid: Tensor | None = None,
) -> tuple[int, int]:
    """The live list width :func:`build_local_geometry` would take with ``live_capacity`` (+ ``live_margin``, rounded to 32, <= ``slots``)
    and the max true count, from a count-only pass per row block (scratch of one block; no rank-wide list). Host reads: the epoch's width."""
    lc_ = _local_columns(owned_pos, halo, ctx, cell, pbc, below_cap, above_cap, owned_sid, native)
    cmax = 0
    for b0 in range(0, lc_.nr, LIST_BUILD_BLOCK_ROWS):
        nb = min(LIST_BUILD_BLOCK_ROWS, lc_.nr - b0)
        _, _, _, bcnt = image_lists(
            lc_.pos_c, lc_.cell_pa, lc_.inv_pa, lc_.pbc_pa, lc_.am.to(torch.int32), lc_.sid_c,
            list_cutoff, slots, lc_.row0n + b0, nb, native,
        )  # fmt: skip
        cmax = max(cmax, int(bcnt.max()))
        del bcnt
    width = min(int(slots), max(32, -(-(min(cmax, int(slots)) + int(live_margin)) // 32) * 32))
    return width, cmax


def build_local_geometry(
    owned_pos: Tensor,
    halo,
    ctx: DomainContext,
    *,
    cell: Tensor,
    pbc: Tensor,
    head_mask: Tensor,
    list_cutoff: float,
    dense_cutoff: float,
    slots: int,
    native: bool = False,
    live_capacity: bool = False,
    below_cap: int | None = None,
    above_cap: int | None = None,
    dense: bool = False,
    owned_sid: Tensor | None = None,
    live_margin: int = 0,
    dense_csr: bool = True,
    compact_lists: bool = False,
) -> RankGeometry:
    """The rank geometry from LOCAL columns only: the owned atoms and the neighbor-exchange halo (``LocalHalo``): no ``(N,)`` array, no
    global-to-local map. The columns are laid out directly in the attention layout (``pad`` dead columns | halo below | owned | halo above,
    increasing gid), so the list builder's output is already the attention's local column ids. Single sample.

    ``dense``: the dense attention heads are live: every column of the sample has a live dense head and the attention layout's rectangular
    tile CSR is built instead of the empty placeholder; the halo then reaches the dense cutoff. ``live_margin``: with ``live_capacity``, slots
    of headroom above the live maximum before the round-up (an epoch's list width, reused while the atoms move). ``head_mask (NR, H)`` is
    the owned rows' mask (an expanded view is fine). ``dense_csr = False`` keeps the rank-level dense tile CSR the empty placeholder even
    when ``dense``: the row-chunked step builds a tile CSR per chunk (:func:`build_chunk_set`) and never reads the rank's.
    ``compact_lists`` (the row-chunked gradient step): no rank-wide ``nbr_disp`` / ``nbr_dist``; ``g["_lists"]`` (:class:`ListSource`)
    rebuilds them per row span (:func:`with_lists`). Returns the same :class:`RankGeometry` as :func:`build_rank_geometry`."""
    dev = owned_pos.device
    lc_ = _local_columns(owned_pos, halo, ctx, cell, pbc, below_cap, above_cap, owned_sid, native)
    nr, nb, pad, row0n = lc_.nr, lc_.nb, lc_.pad, lc_.row0n
    pos_c, sid_c, am = lc_.pos_c, lc_.sid_c, lc_.am
    cell_pa, inv_pa, pbc_pa = lc_.cell_pa, lc_.inv_pa, lc_.pbc_pa
    build_slots = int(
        slots
    )  # the builder's cap (a compact geometry's rebuilds use it; ``slots`` becomes the stored width)
    nd, ndist, ncol, cnt, slots = image_lists_live(
        pos_c, cell_pa, inv_pa, pbc_pa, am.to(torch.int32), sid_c, list_cutoff, slots, row0n, nr,
        native, live_capacity, live_margin, cols_only=compact_lists,
    )  # fmt: skip
    # dead slots name the row's own column (attention-layout ids), in place per row block: no (NR, C) int64 temporaries
    att_ncol = ncol
    sl = torch.arange(slots, device=dev, dtype=torch.int32)[None, :]
    for b0 in range(0, nr, LIST_BUILD_BLOCK_ROWS):
        b1 = min(nr, b0 + LIST_BUILD_BLOCK_ROWS)
        dead = sl >= cnt[b0:b1].clamp(max=slots).to(torch.int32)[:, None]
        own = (row0n + torch.arange(b0, b1, device=dev, dtype=torch.int32))[:, None].expand(
            b1 - b0, slots
        )
        blk = att_ncol[b0:b1]
        blk.copy_(
            torch.where(dead, own, blk)
        )  # no boolean indexing: sync-free (the step may be captured)
    del ncol
    # the embedding's (square-contract) tile CSR stays the empty placeholder: the dense embedding group is off
    rowptr, tcols = _empty_tile_csr(nr, dev)
    att_rowptr, att_tcols = rowptr, tcols
    if dense and dense_csr:
        dl = torch.where(
            am, torch.ones_like(sid_c), torch.zeros_like(sid_c)
        )  # every live column has a live dense head
        att_rowptr, att_tcols = local_rect_tile_csr(
            pos_c, am, sid_c, dl, float(dense_cutoff), nr, row_start=row0n
        )
    am32 = am.to(torch.int32)[None].contiguous()
    if compact_lists:
        lists = {
            "_lists": ListSource(
                pos_c, cell_pa, inv_pa, pbc_pa, am.to(torch.int32), sid_c, float(list_cutoff),
                build_slots, int(slots), int(row0n), bool(native),
            )
        }  # fmt: skip
    else:
        lists = {"nbr_disp": nd[None], "nbr_dist": ndist[None]}
    g = {
        **lists,
        # no owned-first "nbr_col": it is a pure function of "att_nbr_col" (:func:`owned_first_columns`), derived per embedding chunk
        "_owned_first_map": (int(row0n), int(nr), int(nb), int(pad)),
        "pos": pos_c[None],
        "sid": sid_c[None].contiguous(),
        "col_amask": am32,
        "amask": torch.ones(1, nr, dtype=torch.bool, device=dev),
        "head_mask": head_mask[None].to(torch.float32).contiguous(),
        "tile_rowptr": rowptr,
        "tile_cols": tcols,
        "att_nbr_col": att_ncol[None],
        "att_pos": pos_c[None],
        "att_sid": sid_c[None].contiguous(),
        "att_col_amask": am32,
        "att_tile_rowptr": att_rowptr,
        "att_tile_cols": att_tcols,
        "att_row0": row0n,
    }
    acols = torch.cat(
        [halo.gid[:nb], ctx.row0 + torch.arange(nr, device=dev, dtype=torch.long), halo.gid[nb:]]
    )
    return RankGeometry(g=g, nbr_cnt=cnt, att_row0=row0n, att_cols=acols, att_pad=pad)


# ================================================================================================ the chunk-local key side
@dataclass
class ChunkGeometry:
    """One row chunk of a rank as a VIRTUAL domain-decomposition rank.

    The chunk's key columns are its own rows plus the rank columns its rows reach (the list slots of its rows; with live dense heads the
    columns of the grid cells within the dense cutoff of its rows, a superset is fine), in the CHUNK layout ``[dead | below | block | above |
    dead]``: globally ordered (a subsequence of the rank's attention layout, itself globally ordered), the chunk rows the contiguous block
    ``[row0, row0 + rows)``, ``row0`` a multiple of 128 and the same for every chunk of a set (fixed-shape ``src`` / ``live``).

    ``r0`` / ``rows``: the owned-row span; ``fresh0``: the chunk's first row the previous chunk did not cover (0 = disjoint; the moved-back
    last chunk ``r0 = nr - rows`` recomputes ``[0, fresh0)``). ``src (ncols,)``: the rank-layout column of every chunk-layout column (dead ->
    0); ``live (ncols,)`` bool: a real column (dead pad / slack / dead rank columns -- also the block's padding rows -- are False).
    ``lo`` / ``hi``: the live range of the chunk layout (``None`` = the whole layout); ``dead_inside``: the dead columns inside it. ``g``:
    the chunk's NORMALIZED layer geometry (row keys sliced to the chunk, the ``att_*`` keys in the chunk layout)."""

    r0: int
    rows: int
    fresh0: int
    row0: int
    ncols: int
    src: Tensor
    live: Tensor
    lo: int | None
    hi: int | None
    g: dict
    dead_inside: Tensor | None = (
        None  # dead columns inside [lo, hi) (int64; eager sets); None = derive from ``live``
    )

    @property
    def cols(self) -> Tensor:
        """The live columns' rank-layout indices, ascending (one host sync)."""
        return self.src[self.live]


@dataclass
class ChunkSet:
    """The chunk geometries of one step: ``cols_cap`` = every chunk's column count (the layer session's ``cols``), ``row0`` = every chunk's
    block start, ``above_cap`` = the columns behind the block."""

    chunks: list
    cols_cap: int
    row0: int
    above_cap: int

    def fresh_rows(self) -> list[tuple[int, int]]:
        """The owned-row span ``[r0 + fresh0, r0 + rows)`` each chunk produces (its overlap with earlier chunks excluded), in chunk order;
        asserts that they partition the owned rows (a row's value -- and its gradient -- come from exactly one chunk)."""
        spans = [(c.r0 + c.fresh0, c.r0 + c.rows) for c in self.chunks]
        for (a0, a1), (b0, b1) in zip(spans, spans[1:], strict=False):
            if not (a0 < a1 == b0 < b1):
                raise RuntimeError(f"chunk fresh spans {spans} do not tile the owned rows")
        if spans and spans[0][0] != 0:
            raise RuntimeError(f"chunk fresh spans {spans} do not start at row 0")
        return spans


def chunk_starts(nr: int, chunk: int, cuts=()) -> list[tuple[int, int]]:
    """``(r0, fresh0)`` of the row chunks of ``nr`` owned rows, ascending ``r0``: chunks of ``chunk`` rows laid end to end; a chunk that
    would straddle a ``cut`` (a row index, multiple of 128: e.g. a jump of the row order) or run past ``nr`` is moved back to END there
    (``[cut - chunk, cut)``), overlapping its predecessor. ``fresh0`` = the chunk's first row its predecessors did not cover; the fresh
    spans ``[r0 + fresh0, r0 + chunk)`` partition ``[0, nr)``."""
    stops = sorted({int(c) for c in cuts if 0 < int(c) < nr} | {nr})
    out, covered = [], 0
    while covered < nr:
        end = min(covered + chunk, next(c for c in stops if c > covered))
        r0 = max(0, end - chunk)
        out.append((r0, covered - r0))
        covered = (
            r0 + chunk
        )  # = end unless a cut lies before the first full chunk (then it is not honoured)
    return out


def _rank_view(g: dict) -> SimpleNamespace:
    """The rank's ATTENTION-layout column view of a (raw or normalized) rank geometry: the ``att_*`` keys, or the plain ones when the rank
    has no halo (its columns are its rows, ``row0`` 0)."""
    am = g.get("att_col_amask", g.get("col_amask", g["amask"]))[0]
    return SimpleNamespace(
        A=(g["att_nbr_col"] if "att_nbr_col" in g else g["nbr_col"])[0],
        pos=g.get("att_pos", g["pos"])[0],
        sid=g.get("att_sid", g["sid"])[0],
        am=am.bool(),
        rowptr=g.get("att_tile_rowptr", g["tile_rowptr"])[0],
        tcols=g.get("att_tile_cols", g["tile_cols"])[0],
        row0=int(g.get("att_row0", 0)),
        ncr=int(am.shape[0]),
    )


def _dense_cells(v: SimpleNamespace, dense_cutoff: float) -> SimpleNamespace:
    """A uniform grid of cell size ``dense_cutoff / DENSE_CELL_SPLIT`` over the rank's live columns (plain positions: the dense group has no
    lattice sum): ``cid (ncr,)`` the cell of every column (-1 dead), ``dims`` the grid shape, ``off`` the cell offsets whose nearest points
    lie within the cutoff (a ball of cells, not a cube). Built once per step; a chunk's dense reach is then the columns of the cells within
    ``off`` of its rows' cells."""
    dev = v.am.device
    cut = float(dense_cutoff) / DENSE_CELL_SPLIT
    p = v.pos.float()
    lo = torch.where(v.am[:, None], p, torch.full_like(p, float("inf"))).amin(0)
    hi = torch.where(v.am[:, None], p, torch.full_like(p, float("-inf"))).amax(0)
    dims = ((hi - lo) / cut).floor().long().clamp_min(0) + 1
    q = ((p - lo) / cut).floor().long()
    q = torch.minimum(q.clamp_min(0), dims - 1)
    cid = (q[:, 0] * dims[1] + q[:, 1]) * dims[2] + q[:, 2]
    cid = torch.where(v.am, cid, torch.full_like(cid, -1))
    d = [int(x) for x in dims.tolist()]
    k = DENSE_CELL_SPLIT
    off = torch.stack(
        torch.meshgrid(*[torch.arange(-k - 1, k + 2, device=dev)] * 3, indexing="ij"), -1
    ).reshape(-1, 3)
    gap = (off.abs() - 1).clamp_min(
        0
    ).float() * cut  # the nearest points of two cells this offset apart, per axis
    off = off[(gap * gap).sum(1) <= float(dense_cutoff) ** 2 * (1 + 1e-6)]
    return SimpleNamespace(cid=cid, dims=d, off=off, n=d[0] * d[1] * d[2])


def _chunk_mark(
    v: SimpleNamespace, r0: int, rows: int, dense: bool, cells: SimpleNamespace | None
) -> Tensor:
    """``(ncr,)`` bool: the live rank columns outside the chunk block that the chunk's rows reach: the list slots of its rows, and with live
    dense heads every column in a grid cell (:func:`_dense_cells`) within the dense cutoff of a cell holding a live row of the chunk (a
    superset of the dense pairs; the chunk's own tile CSR then lists the pairs). Neither the rank's tile CSR (its 128-column halo tiles span
    far-apart regions) nor bounding boxes of row groups (a group of a Morton range that straddles a high-level Morton jump spans most of the
    rank) is used: both over-select columns."""
    dev = v.am.device
    m = torch.zeros(v.ncr, dtype=torch.bool, device=dev)
    m[v.A[r0 : r0 + rows].reshape(-1).long()] = True
    b0 = v.row0 + r0
    if dense:
        rc = cells.cid[b0 : b0 + rows]
        occ = torch.zeros(cells.n, dtype=torch.bool, device=dev)
        occ[rc[rc >= 0]] = True
        d0, d1, d2 = cells.dims
        oc = occ.nonzero().squeeze(1)
        ijk = torch.stack([oc // (d1 * d2), (oc // d2) % d1, oc % d2], -1)
        nb = (ijk[:, None, :] + cells.off[None]).reshape(-1, 3)
        dims = torch.tensor(cells.dims, device=dev)
        ok = ((nb >= 0) & (nb < dims)).all(1)
        nb = nb[ok]
        reach = torch.zeros(cells.n, dtype=torch.bool, device=dev)
        reach[(nb[:, 0] * d1 + nb[:, 1]) * d2 + nb[:, 2]] = True
        m |= (cells.cid >= 0) & reach[cells.cid.clamp_min(0)]
    m &= v.am
    m[b0 : b0 + rows] = False
    return m


def chunk_marks(
    g: dict, nr: int, chunk: int, starts: list, *, dense: bool, dense_cutoff: float | None = None
) -> list[Tensor]:
    """The reach marks of every row chunk of ``starts`` ONCE per step: per chunk the ascending rank-layout indices (int32) of the columns
    :func:`_chunk_mark` marks. :func:`chunk_frontier`, :func:`chunk_caps` and :func:`build_chunk_set` take them as ``marks=`` instead of
    each recomputing them (the same values: bitwise). One host read per chunk (``nonzero``)."""
    v = _rank_view(g)
    if dense and dense_cutoff is None:
        raise ValueError("chunk_marks: live dense heads need dense_cutoff")
    cells = _dense_cells(v, dense_cutoff) if dense else None
    return [
        _chunk_mark(v, r0, chunk, dense, cells).nonzero().squeeze(1).to(torch.int32)
        for r0, _ in starts
    ]


def _marks_or(
    v: SimpleNamespace, marks, ci: int, r0: int, chunk: int, dense: bool, cells
) -> Tensor:
    """Chunk ``ci``'s ``(ncr,)`` bool mark: from the precomputed :func:`chunk_marks`, or computed."""
    if marks is None:
        return _chunk_mark(v, r0, chunk, dense, cells)
    m = torch.zeros(v.ncr, dtype=torch.bool, device=v.am.device)
    m[marks[ci].long()] = True
    return m


def chunk_caps(
    g: dict,
    nr: int,
    chunk: int,
    *,
    dense: bool,
    dense_cutoff: float | None = None,
    starts: list | None = None,
    marks: list | None = None,
) -> tuple[int, int, list[tuple[int, int]]]:
    """The chunk layout's capacities from the rank geometry (eager: one host read): ``(row0, above_cap, [(n_below, n_above)] per chunk)``
    with ``row0`` the largest below count rounded up to 128 and ``above_cap`` the largest above count rounded up to 128 (>= 128: a chunk
    always has cols > rows)."""
    v = _rank_view(g)
    if dense and dense_cutoff is None:
        raise ValueError("chunk_caps: live dense heads need dense_cutoff")
    cells = _dense_cells(v, dense_cutoff) if dense and marks is None else None
    cnt = []
    for ci, (r0, _) in enumerate(starts if starts is not None else chunk_starts(nr, chunk)):
        b0 = v.row0 + r0
        if (
            marks is not None
        ):  # the marked indices exclude the block: below = before it, above = the rest
            idx = marks[ci]
            nbel = (idx < b0).sum()
            cnt.append(torch.stack([nbel, idx.numel() - nbel]))
            continue
        m = _chunk_mark(v, r0, chunk, dense, cells)
        cnt.append(torch.stack([m[:b0].sum(), m[b0 + chunk :].sum()]))
    counts = [(int(a), int(b)) for a, b in torch.stack(cnt).tolist()]
    nb = max(c[0] for c in counts)
    na = max(c[1] for c in counts)
    return -(-nb // TILE) * TILE, max(TILE, -(-na // TILE) * TILE), counts


def _chunk_dst(
    v: SimpleNamespace, m: Tensor, r0: int, row0: int, chunk: int, ncols: int, jr: Tensor
) -> Tensor:
    """Every rank column's slot in a chunk's layout (``ncols`` = the dump slot: unmarked / overflow) from the chunk's marks ``m``."""
    b0 = v.row0 + r0
    cb = torch.cumsum(m, 0)
    nb = cb[b0 - 1] if b0 > 0 else torch.zeros((), dtype=cb.dtype, device=m.device)
    pos_b = row0 - nb + cb - 1  # below: the last below column at row0 - 1
    pos_a = row0 + chunk + cb - nb - 1  # above: from row0 + chunk on
    dst = torch.where(jr < b0, pos_b, pos_a)
    return torch.where(m & (dst >= 0) & (dst < ncols), dst, torch.full_like(dst, ncols))


def _chunk_att_cols(
    v: SimpleNamespace, dst: Tensor, r0: int, row0: int, chunk: int, ncols: int
) -> Tensor:
    """The chunk rows' list columns in the chunk layout ``(chunk, C)`` int32 (a dead slot naming an unmapped column names the row's own
    column)."""
    b0 = v.row0 + r0
    blk = torch.arange(chunk, device=dst.device)
    inv = torch.where(dst < ncols, dst, torch.full_like(dst, -1))
    inv[b0 : b0 + chunk] = row0 + blk
    a = inv[v.A[r0 : r0 + chunk].long()]
    own = (row0 + blk)[:, None].expand_as(a)
    return torch.where(a >= 0, a, own).to(torch.int32).contiguous()


_BIT_WEIGHTS = (1, 2, 4, 8, 16, 32, 64, 128)


def pack_bits(m: Tensor) -> Tensor:
    """A bool vector as uint8 bit planes (8 per byte, little-endian within the byte): 1 / 8 of the bool storage."""
    n = int(m.numel())
    pad = (-n) % 8
    mm = torch.cat([m.reshape(-1), m.new_zeros(pad)]) if pad else m.reshape(-1)
    w = torch.tensor(_BIT_WEIGHTS, dtype=torch.uint8, device=m.device)
    return (mm.view(-1, 8).to(torch.uint8) * w).sum(1, dtype=torch.uint8)


def unpack_bits(p: Tensor, n: int) -> Tensor:
    """The inverse of :func:`pack_bits` (the first ``n`` bits)."""
    w = torch.tensor(_BIT_WEIGHTS, dtype=torch.uint8, device=p.device)
    return ((p[:, None] & w) != 0).reshape(-1)[:n]


@dataclass
class ChunkCols:
    """A compact chunk geometry's ``att_nbr_col``: rebuilt from the chunk's marks on use (:func:`with_lists`), bitwise the stored copy."""

    v: SimpleNamespace
    m: Tensor  # the chunk's marks bit-packed (pack_bits): 1 bit per rank column
    r0: int
    row0: int
    chunk: int
    ncols: int

    def build(self) -> Tensor:
        m = unpack_bits(self.m, self.v.ncr)
        jr = torch.arange(self.v.ncr, device=m.device)
        dst = _chunk_dst(self.v, m, self.r0, self.row0, self.chunk, self.ncols, jr)
        return _chunk_att_cols(self.v, dst, self.r0, self.row0, self.chunk, self.ncols)


@dataclass
class ChunkColGeom:
    """A compact chunk geometry's per-column arrays (``pos`` / ``sid`` / ``col_amask`` and their ``att_*`` aliases): rebuilt from the chunk's
    gather index and live mask on use (:func:`with_lists`), by the same gather as the stored copy (bitwise). ``off``: the rank-column offset
    of ``src`` (the compact buffers index ``src - col_off``; the rank view ``v`` is in the attention layout). 20 bytes per chunk column less
    (12 pos + 4 sid + 4 amask)."""

    v: SimpleNamespace
    src: Tensor
    live: Tensor
    off: int = 0

    def build(self) -> dict:
        n = int(self.src.shape[0])
        # the dump row maps past the layout: a dead column (masked below)
        idx = (self.src + self.off).clamp_(max=self.v.ncr - 1)
        pos_c = torch.where(
            self.live[:, None],
            self.v.pos.float()[idx],
            torch.full((n, 3), FAR_POSITION, device=self.src.device),
        ).contiguous()
        sid_c = torch.where(
            self.live,
            self.v.sid.to(torch.int32)[idx],
            torch.full((n,), -1, dtype=torch.int32, device=self.src.device),
        ).contiguous()
        am_c = self.live.to(torch.int32)
        return {
            "pos": pos_c[None],
            "sid": sid_c[None],
            "col_amask": am_c[None],
            "att_pos": pos_c[None],
            "att_sid": sid_c[None],
            "att_col_amask": am_c[None],
        }


_ROW_KEYS = ("nbr_disp", "nbr_dist", "nbr_col", "amask", "hm", "head_mask")


def build_chunk_set(
    g: dict,
    nr: int,
    chunk: int,
    *,
    dense: bool,
    dense_cutoff: float,
    row0: int,
    above_cap: int,
    counts: list[tuple[int, int]] | None = None,
    starts: list | None = None,
    marks: list | None = None,
) -> ChunkSet:
    """The :class:`ChunkGeometry` of every row chunk of a rank from its NORMALIZED rank geometry ``g`` (``LayerSession.geom``) and the
    capacities of :func:`chunk_caps`. Device work only, given ``counts`` (the live ranges; ``None`` = whole layouts). A compact rank
    geometry (``"_lists"`` in ``g``) gives compact chunk geometries: the chunk's list columns and per-column arrays are rebuilt on use
    (:func:`with_lists`) instead of stored per chunk."""
    v = _rank_view(g)
    if ("nbr_dist" in g and g["nbr_dist"].dtype != torch.float32) or g[
        "amask"
    ].dtype != torch.int32:
        raise ValueError("build_chunk_set needs the normalized rank geometry (LayerSession.geom)")
    dev = v.am.device
    ncols = int(row0) + int(chunk) + int(above_cap)
    cells = _dense_cells(v, dense_cutoff) if dense and marks is None else None
    jr = torch.arange(v.ncr, device=dev)
    blk = torch.arange(chunk, device=dev)
    out = []
    starts = starts if starts is not None else chunk_starts(nr, chunk)
    compact = "_lists" in g
    for ci, (r0, fresh0) in enumerate(starts):
        m = _marks_or(v, marks, ci, r0, chunk, dense, cells)
        b0 = v.row0 + r0
        dst = _chunk_dst(v, m, r0, int(row0), chunk, ncols, jr)
        src = torch.zeros(ncols + 1, dtype=torch.long, device=dev)
        src.scatter_(0, dst, jr)
        src[row0 : row0 + chunk] = b0 + blk
        live = torch.zeros(ncols + 1, dtype=torch.bool, device=dev)
        live.scatter_(0, dst, m)
        live[row0 : row0 + chunk] = v.am[b0 : b0 + chunk]
        src, live = src[:ncols].contiguous(), live[:ncols].contiguous()
        if (
            compact
        ):  # the gather / sink index as int32 (every rank column id < 2^31): -4 B per chunk column
            src = src.to(torch.int32)
        a_c = None if compact else _chunk_att_cols(v, dst, r0, int(row0), chunk, ncols)
        del dst
        pos_c = torch.where(
            live[:, None], v.pos.float()[src], torch.full((ncols, 3), FAR_POSITION, device=dev)
        ).contiguous()
        sid_c = torch.where(
            live,
            v.sid.to(torch.int32)[src],
            torch.full((ncols,), -1, dtype=torch.int32, device=dev),
        ).contiguous()
        am_c = live.to(torch.int32)
        if dense:
            rowptr, tcols = local_rect_tile_csr(
                pos_c, live, sid_c, am_c, float(dense_cutoff), chunk, row_start=int(row0)
            )
        else:
            rowptr, tcols = _empty_tile_csr(chunk, dev)
        rs = slice(r0, r0 + chunk)
        gc_ = {k: g[k][:, rs] for k in _ROW_KEYS if k in g}
        gc_["row_mask"] = g["row_mask"][rs]
        if compact:
            # the layer calls take the chunk's rows' lists rebuilt (``with_lists(cg.g, r0, chunk)``); the chunk-layout list columns come
            # from the chunk's marks, not a stored ``(chunk, C)`` int32 copy per chunk
            gc_["_lists"] = g["_lists"]
            gc_["_att_cols"] = ChunkCols(
                v, pack_bits(m), int(r0), int(row0), int(chunk), int(ncols)
            )
            gc_["_colgeom"] = ChunkColGeom(v, src, live)
        else:
            gc_["att_nbr_col"] = a_c[None]
            gc_.update(
                pos=pos_c[None],
                sid=sid_c[None],
                col_amask=am_c[None],
                att_pos=pos_c[None],
                att_sid=sid_c[None],
                att_col_amask=am_c[None],
            )
        gc_.update(
            tile_rowptr=rowptr, tile_cols=tcols, att_tile_rowptr=rowptr, att_tile_cols=tcols,
            att_row0=int(row0),
        )  # fmt: skip
        lo = hi = dead_in = None
        if counts is not None:
            lo, hi = int(row0) - counts[ci][0], int(row0) + chunk + counts[ci][1]
            dead_in = (~live[lo:hi]).nonzero().squeeze(1) + lo
        out.append(
            ChunkGeometry(r0, chunk, fresh0, int(row0), ncols, src, live, lo, hi, gc_, dead_in)
        )
    return ChunkSet(out, ncols, int(row0), int(above_cap))


@dataclass
class ChunkFrontier:
    """The in-place hidden buffer's frontier plan of one step (the chunks of :func:`chunk_starts`, in order). An owned row is written once
    per layer, by the chunk whose fresh span holds it (``writer``); the chunks after it that still read the row's OLD value (as a key column,
    or as a block row of a moved-back chunk) end at ``last``. A row with ``last > writer`` is saved into frontier ``slot`` just before its
    writer overwrites it and is read from there by the later chunks; slots are reused once a row's last reader is done (``nf`` = the slots
    needed). ``saves[c]`` = ``(rows, slots)`` the chunk ``c`` saves first (owned-row indices, int64)."""

    writer: Tensor
    last: Tensor
    slot: Tensor
    nf: int
    saves: list
    max_live: int


def chunk_frontier(
    g: dict,
    nr: int,
    chunk: int,
    starts: list,
    *,
    dense: bool,
    dense_cutoff: float | None = None,
    marks: list | None = None,
) -> ChunkFrontier:
    """The :class:`ChunkFrontier` of the row chunks ``starts`` from the (raw or normalized) rank geometry: the same reach marks as
    :func:`build_chunk_set` (``_chunk_mark``), so every owned row a chunk reads after its writer has a slot. Eager (host reads per chunk)."""
    v = _rank_view(g)
    dev = v.am.device
    if dense and dense_cutoff is None:
        raise ValueError("chunk_frontier: live dense heads need dense_cutoff")
    cells = _dense_cells(v, dense_cutoff) if dense and marks is None else None
    k = len(starts)
    writer = torch.empty(nr, dtype=torch.long, device=dev)
    last = torch.full((nr,), -1, dtype=torch.long, device=dev)
    for ci, (r0, f0) in enumerate(starts):
        writer[r0 + f0 : r0 + chunk] = ci
        if marks is not None:  # the marked owned rows (indices ascending, block excluded)
            idx = marks[ci].long()
            last[idx[(idx >= v.row0) & (idx < v.row0 + nr)] - v.row0] = ci
        else:
            m = _chunk_mark(v, r0, chunk, dense, cells)
            last[m[v.row0 : v.row0 + nr]] = ci  # chunks in order: the latest reader wins
        last[r0 : r0 + chunk] = ci  # the block rows (queries / residual)
    held = (last > writer).nonzero().squeeze(1)
    slot = torch.full((nr,), -1, dtype=torch.long, device=dev)
    w_h, l_h = writer[held], last[held]
    ow, ol = torch.argsort(w_h, stable=True), torch.argsort(l_h, stable=True)
    ks = torch.arange(k + 1, device=dev)
    sw = torch.searchsorted(w_h[ow].contiguous(), ks).tolist()
    sl = torch.searchsorted(l_h[ol].contiguous(), ks).tolist()
    pool = torch.empty(0, dtype=torch.long, device=dev)
    top, live, max_live, saves = 0, 0, 0, []
    for c in range(k):
        if c > 0:  # rows whose last reader was chunk c - 1: their slots are free again
            freed = held[ol[sl[c - 1] : sl[c]]]
            pool = torch.cat([pool, slot[freed]])
            live -= int(freed.numel())
        rows = held[ow[sw[c] : sw[c + 1]]]
        n = int(rows.numel())
        take = min(n, int(pool.numel()))
        s = torch.cat([pool[:take], torch.arange(top, top + n - take, device=dev)])
        top += n - take
        pool = pool[take:]
        slot[rows] = s
        saves.append((rows, s))
        live += n
        max_live = max(max_live, live)
    return ChunkFrontier(writer, last, slot, int(top), saves, int(max_live))


def frontier_reads(
    cg, ci: int, fr: ChunkFrontier, rank_row0: int, nr: int, ncr: int
) -> tuple[Tensor, Tensor, Tensor]:
    """Chunk ``ci``'s reads of already-overwritten owned rows: ``(pos, idx, blk)`` -- chunk-layout positions outside the block whose rank
    column is an owned row written by an earlier chunk, and their index into the combined ``[rank columns | frontier]`` buffer
    (``ncr + slot``); ``blk`` = the frontier index of the block's first ``fresh0`` rows (a moved-back chunk's overlap)."""
    src = cg.src
    r = src - rank_row0
    own = cg.live & (r >= 0) & (r < nr)
    blk = torch.zeros_like(own)
    blk[cg.row0 : cg.row0 + cg.rows] = True
    rc = r.clamp(0, max(nr - 1, 0))
    need = own & ~blk & (fr.writer[rc] < ci)
    pos = need.nonzero().squeeze(1)
    sl = fr.slot[rc[pos]]
    if bool((sl < 0).any()):
        raise RuntimeError(
            f"chunk {ci}: an overwritten owned row it reads has no frontier slot (frontier plan and chunk set disagree)"
        )
    bs = fr.slot[cg.r0 : cg.r0 + cg.fresh0]
    if bool((bs < 0).any()):
        raise RuntimeError(f"chunk {ci}: a block row of its overlap has no frontier slot")
    return pos, ncr + sl, ncr + bs
