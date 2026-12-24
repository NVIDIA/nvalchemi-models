# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Spatial hash over the 128-atom tile boxes: the O(T) replacement of ``build_tile_csr``'s ``(T, T)`` pair pass.

``build_tile_csr`` (``tile_csr.py``) lists tile pair ``(a, b)`` when both tiles hold a dense-live atom of a common
sample (their sample-id ranges overlap) and the distance between their bounding boxes is below ``cutoff``. It tests
every pair: one ``(T, T, 3)`` gap tensor per pack, ~10 T^2 bytes of temporaries -- 0.6 GB at 1M atoms (T = 7813),
60 TB at 100M. This module gives the SAME pair set in O(T x cells x occupancy):

* the tile boxes are inserted into a uniform grid of cubic cells of side ``cell`` (default ``cutoff``) over the live
  boxes' bounding region -- every tile into EVERY cell its box overlaps (a compact Morton tile, ~11 A across, covers 1-8
  cells of 30 A; a tile straddling a Morton jump covers more, and is still found exactly);
* the layout is the cell-sorted entry list (``argsort`` of the cell ids; no atomics) and a query looks up each cell's
  entry range with ``searchsorted`` on the sorted ids -- no dense per-cell table, so the grid may be huge and sparse
  (a molecule in a vacuum box) at no memory cost;
* a query tile visits the cells overlapping its box grown by ``cutoff`` (27 cells for a compact tile when ``cell =
  cutoff``), every candidate pair is reported once (it is accepted only in the LOWEST cell of the overlap between the
  query's range and the candidate's range: no sort-unique), and the exact test is ``build_tile_csr``'s, bit for bit
  (same gap formula, same ``norm``, same sample-range overlap).

Metric -- what the kernels assume today. The dense (30 A) head group computes PLAIN distances ``|pos_i - pos_j|``
, and ``build_tile_csr`` uses the plain box distance. Periodic images reach the attention
ONLY through the image list (the 6 A list group). So the hash is NON-periodic on purpose: tiles near opposite faces of
a periodic box are NOT paired (the kernels would not read those pairs), and a box smaller than 2 x cutoff gives
exactly ``build_tile_csr``'s answer (every pair of live tiles inside the box is within the cutoff, no images). If the
dense group ever becomes periodic, the kernel contract changes first and the metric here follows it.

Periodic images DO matter for the image list's candidate columns (the list group is periodic): with a windowed
image-list builder (bundle ``list_images``: local columns + a row window) a rank must hand it every column an
owned row can reach under some image. :func:`candidate_tiles_periodic` answers that with the same hash over the tile
boxes plus their shifted copies (``box + s @ cell`` for the integer shifts of :func:`shift_window`), pruned to the query
region -- tiles near opposite faces pair, and a box smaller than 2 x cutoff pairs a tile with several images of another.

Host synchronisations: one for the entry count and one per query chunk (the candidate count sizes the expansion);
per step, never per layer. The query is chunked so a chunk never materialises more than ``max_candidates`` candidate
pairs (default 2^23: ~0.4 GB of int64 temporaries).
"""

from __future__ import annotations

import dataclasses

import torch

__all__ = [
    "TileHash",
    "build_tile_hash",
    "candidate_tiles",
    "candidate_tiles_periodic",
    "shift_window",
]

_MAX_CANDIDATES = 1 << 23


@dataclasses.dataclass
class TileHash:
    """Cell-sorted tile entries of one pack. ``lo / hi (T, 3)`` fp32 box corners (+inf / -inf on tiles without a live
    atom), ``smin / smax (T,)`` int64 sample-id ranges; ``keys (E,)`` sorted cell ids of the (tile, cell) entries and
    ``tiles (E,)`` their tiles; ``c0 (T, 3)`` the first cell of every live tile's box."""

    lo: torch.Tensor
    hi: torch.Tensor
    smin: torch.Tensor
    smax: torch.Tensor
    live: torch.Tensor  # (T,) bool: the tile holds a live atom
    cell: float
    origin: torch.Tensor  # (3,) fp32
    dims: torch.Tensor  # (3,) int64 cells per axis
    c0: torch.Tensor  # (T, 3) int64
    keys: torch.Tensor  # (E,) int64, ascending
    tiles: torch.Tensor  # (E,) int64

    @property
    def n_tiles(self) -> int:
        return int(self.lo.shape[0])


def _cell_coords(
    x: torch.Tensor, origin: torch.Tensor, cell: float, dims: torch.Tensor
) -> torch.Tensor:
    """``floor((x - origin) / cell)`` clamped into the grid; non-finite inputs land on 0 (callers mask them)."""
    q = torch.floor((x - origin) / float(cell))
    q = torch.where(torch.isfinite(q), q, torch.zeros_like(q))
    lo = torch.zeros_like(dims)
    return torch.minimum(torch.maximum(q.to(torch.int64), lo), dims - 1)


def _enumerate_boxes(c0: torch.Tensor, c1: torch.Tensor, alive: torch.Tensor, dims: torch.Tensor):
    """Every (box, cell) item of the integer cell boxes ``[c0, c1]`` (``(B, 3)``) of the ``alive`` boxes: ``(owner (I,),
    cid (I,), cx / cy / cz (I,))``, box-major (each box's cells consecutive). One host sync (the item count)."""
    dev = c0.device
    ext = (c1 - c0 + 1).clamp_min(0)
    n = torch.where(alive, ext.prod(-1), torch.zeros_like(ext[:, 0]))
    total = int(n.sum().item())
    owner = torch.repeat_interleave(torch.arange(c0.shape[0], device=dev), n, output_size=total)
    k = torch.arange(total, device=dev) - (torch.cumsum(n, 0) - n)[owner]
    e = ext[owner]
    cx = c0[owner, 0] + k % e[:, 0]
    cy = c0[owner, 1] + (k // e[:, 0]) % e[:, 1]
    cz = c0[owner, 2] + k // (e[:, 0] * e[:, 1])
    cid = (cx * dims[1] + cy) * dims[2] + cz
    return owner, cid, cx, cy, cz


def build_tile_hash(
    lo: torch.Tensor, hi: torch.Tensor, smin: torch.Tensor, smax: torch.Tensor, cell: float
) -> TileHash:
    """The cell-sorted entry list of the tile boxes ``lo / hi (T, 3)`` (``tile_csr.tile_boxes``) on a grid of side
    ``cell`` (A) over the live boxes' bounding region."""
    if cell <= 0:
        raise ValueError(f"tile hash: cell size must be positive, got {cell}")
    dev = lo.device
    lo = lo.to(torch.float32)
    hi = hi.to(torch.float32)
    live = torch.isfinite(lo).all(-1) & torch.isfinite(hi).all(-1)
    inf = torch.tensor(float("inf"), device=dev)
    origin = torch.where(live[:, None], lo, inf).amin(0)
    top = torch.where(live[:, None], hi, -inf).amax(0)
    origin = torch.where(torch.isfinite(origin), origin, torch.zeros_like(origin))
    span = torch.where(torch.isfinite(top), top - origin, torch.zeros_like(top)).clamp_min(0.0)
    dims = torch.floor(span / float(cell)).to(torch.int64) + 1
    c0 = _cell_coords(lo, origin, cell, dims)
    c1 = _cell_coords(hi, origin, cell, dims)
    owner, cid, _, _, _ = _enumerate_boxes(c0, c1, live, dims)
    keys, order = torch.sort(cid, stable=True)
    return TileHash(
        lo=lo,
        hi=hi,
        smin=smin.to(torch.int64),
        smax=smax.to(torch.int64),
        live=live,
        cell=float(cell),
        origin=origin,
        dims=dims,
        c0=c0,
        keys=keys,
        tiles=owner[order],
    )


def _exact_keep(h: TileHash, q: torch.Tensor, t: torch.Tensor, cutoff: float) -> torch.Tensor:
    """``build_tile_csr``'s test for the pairs ``(q, t)``, bit for bit: the box gap ``max(lo_q - hi_t, lo_t - hi_q, 0)``
    per axis, its length (``tile_csr.box_gap_dist``) below ``cutoff``, overlapping sample-id ranges."""
    from nvalchemi_models.models.chi._geometry.tiles.boxes import box_gap_dist

    dist = box_gap_dist(h.lo[q], h.hi[q], h.lo[t], h.hi[t])
    share = (h.smin[q] <= h.smax[t]) & (h.smin[t] <= h.smax[q])
    return share & (dist < float(cutoff))


def candidate_tiles(
    h: TileHash, query_tiles: torch.Tensor, cutoff: float, *, max_candidates: int = _MAX_CANDIDATES
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per query tile (``query_tiles (Q,)`` tile ids, any order), the tiles within ``cutoff`` of it under
    ``build_tile_csr``'s test: ``(rowptr (Q + 1,), cols (nnz,))`` int64, every row's columns ascending. Tiles without a
    live atom have no pairs. ``cutoff`` must not exceed what the grid was built for only in the sense of cost: any
    cutoff is exact (a query visits every cell its grown box overlaps)."""
    dev = h.lo.device
    q_ids = query_tiles.to(device=dev, dtype=torch.int64).reshape(-1)
    n_q = int(q_ids.numel())
    rowptr = torch.zeros(n_q + 1, dtype=torch.int64, device=dev)
    if n_q == 0 or h.keys.numel() == 0:
        return rowptr, torch.zeros(0, dtype=torch.int64, device=dev)
    ql, qh = h.lo[q_ids], h.hi[q_ids]
    # grow by a hair more than the cutoff: the cell coordinates round, the exact test below decides
    reach = float(cutoff) * (1.0 + 1e-6) + 1e-3
    a0 = _cell_coords(ql - reach, h.origin, h.cell, h.dims)
    a1 = _cell_coords(qh + reach, h.origin, h.cell, h.dims)
    item_q, cid, cx, cy, cz = _enumerate_boxes(a0, a1, h.live[q_ids], h.dims)
    start = torch.searchsorted(h.keys, cid)
    cnt = torch.searchsorted(h.keys, cid, right=True) - start
    # candidates per query -> query chunks of at most ``max_candidates`` candidates (one host sync for the bounds; a
    # single query above the budget is a chunk of its own)
    per_q = torch.zeros(n_q, dtype=torch.int64, device=dev).index_add_(0, item_q, cnt)
    cum = torch.cumsum(per_q, 0)
    total = int(cum[-1].item())
    n_chunks = max(1, -(-total // int(max_candidates)))
    if n_chunks == 1:
        q_bounds, i_bounds = [0, n_q], [0, int(item_q.numel())]
    else:
        marks = torch.arange(1, n_chunks, device=dev, dtype=torch.int64) * int(max_candidates)
        cut = torch.searchsorted(cum, marks, right=True)
        items_per_q = torch.bincount(item_q, minlength=n_q)
        i_cum = torch.cat(
            [items_per_q.new_zeros(1), torch.cumsum(items_per_q, 0)]
        )  # items are query-major
        q_bounds = [0, *cut.tolist(), n_q]
        i_bounds = i_cum[torch.tensor(q_bounds, device=dev)].tolist()
    kept_q, kept_t = [], []
    for c in range(len(q_bounds) - 1):
        ia, ib = i_bounds[c], i_bounds[c + 1]
        if ib <= ia:
            continue
        c_cnt = cnt[ia:ib]
        n_cand = int(c_cnt.sum().item())
        if n_cand == 0:
            continue
        item = torch.repeat_interleave(torch.arange(ia, ib, device=dev), c_cnt, output_size=n_cand)
        k = torch.arange(n_cand, device=dev) - (torch.cumsum(c_cnt, 0) - c_cnt)[item - ia]
        t = h.tiles[start[item] + k]
        qi = item_q[item]  # index into q_ids
        # report each pair once: in the lowest cell of the overlap of the query's cell range and the tile's
        ref = torch.maximum(a0[qi], h.c0[t])
        first = (cx[item] == ref[:, 0]) & (cy[item] == ref[:, 1]) & (cz[item] == ref[:, 2])
        qi, t = qi[first], t[first]
        keep = _exact_keep(h, q_ids[qi], t, cutoff)
        kept_q.append(qi[keep])
        kept_t.append(t[keep])
    if not kept_q:
        return rowptr, torch.zeros(0, dtype=torch.int64, device=dev)
    qi = torch.cat(kept_q)
    t = torch.cat(kept_t)
    order = torch.argsort(qi * h.n_tiles + t)
    qi, t = qi[order], t[order]
    rowptr[1:] = torch.cumsum(torch.bincount(qi, minlength=n_q), 0)
    return rowptr, t


def shift_window(
    pos: torch.Tensor, live: torch.Tensor, cell: torch.Tensor, pbc: torch.Tensor, cutoff: float
) -> list[int]:
    """Per lattice axis, the largest |integer shift| an image within ``cutoff`` can need between two live atoms of ONE
    periodic system: the image-list builder's window ``min(floor(cutoff |inv[:, k]| + 0.5), 8)`` around the wrapped
    displacement, plus the spread of the atoms' fractional coordinates (unwrapped positions); 0 on non-periodic axes.
    One host sync."""
    inv = torch.linalg.inv(cell.to(torch.float64))
    f = pos[live].to(torch.float64) @ inv
    spread = (
        (f.amax(0) - f.amin(0)).ceil()
        if f.numel()
        else torch.zeros(3, dtype=torch.float64, device=pos.device)
    )
    win = torch.clamp(torch.floor(float(cutoff) * inv.norm(dim=0) + 0.5), max=8.0)
    n = (win + spread) * (pbc.to(torch.float64) > 0)
    return [int(v) for v in n.tolist()]


def candidate_tiles_periodic(
    lo: torch.Tensor,
    hi: torch.Tensor,
    smin: torch.Tensor,
    smax: torch.Tensor,
    query_tiles: torch.Tensor,
    cutoff: float,
    cell: torch.Tensor,
    n_shift: list[int],
    *,
    cell_size: float | None = None,
    max_candidates: int = _MAX_CANDIDATES,
) -> tuple[torch.Tensor, torch.Tensor]:
    """:func:`candidate_tiles` under periodic images, for the IMAGE LIST's candidate columns (the dense group is
    non-periodic and uses the plain query): per query tile, every tile ``t`` with some integer shift ``s`` (``|s_k| <=
    n_shift[k]``, :func:`shift_window`) such that the plain distance between the query's box and ``box_t + s @ cell``
    is below ``cutoff`` (sample ranges overlapping). Tiles near one face pair with tiles near the opposite face; a box
    smaller than 2 x cutoff pairs a tile with several images of another (reported once). The shifted copies are pruned
    to those within ``cutoff`` of the query tiles' bounding region, then hashed together with the unshifted boxes.
    Returns ``(rowptr (Q + 1,), cols (nnz,))`` int64, columns ascending (tile ids, not images). Conservative for the
    list (an atom pair within ``cutoff`` under some image implies its tiles' boxes are)."""
    dev = lo.device
    lo = lo.to(torch.float32)
    hi = hi.to(torch.float32)
    t_count = int(lo.shape[0])
    q_ids = query_tiles.to(device=dev, dtype=torch.int64).reshape(-1)
    live = torch.isfinite(lo).all(-1) & torch.isfinite(hi).all(-1)
    rng = [torch.arange(-k, k + 1, device=dev, dtype=torch.float32) for k in n_shift]
    shifts = torch.stack(torch.meshgrid(*rng, indexing="ij"), dim=-1).reshape(-1, 3)
    shifts = shifts[(shifts != 0).any(-1)]
    lo_all, hi_all, owner = [lo], [hi], [torch.arange(t_count, device=dev)]
    if shifts.numel() and q_ids.numel():
        q_live = live[q_ids]
        inf = torch.tensor(float("inf"), device=dev)
        r_lo = torch.where(q_live[:, None], lo[q_ids], inf).amin(0) - float(cutoff)
        r_hi = torch.where(q_live[:, None], hi[q_ids], -inf).amax(0) + float(cutoff)
        tr = shifts @ cell.to(device=dev, dtype=torch.float32)  # (S, 3) Cartesian translations
        for s in range(int(tr.shape[0])):  # few shifts (27 for a box above 2 x cutoff)
            g_lo, g_hi = lo + tr[s], hi + tr[s]
            keep = live & (g_hi >= r_lo).all(-1) & (g_lo <= r_hi).all(-1)
            idx = keep.nonzero().view(-1)
            if idx.numel():
                lo_all.append(g_lo[idx])
                hi_all.append(g_hi[idx])
                owner.append(idx)
    lo_c, hi_c, own = torch.cat(lo_all), torch.cat(hi_all), torch.cat(owner)
    h = build_tile_hash(
        lo_c, hi_c, smin.to(torch.int64)[own], smax.to(torch.int64)[own], cell_size or float(cutoff)
    )
    rp, boxes = candidate_tiles(h, q_ids, cutoff, max_candidates=max_candidates)
    qi = torch.repeat_interleave(torch.arange(q_ids.numel(), device=dev), rp[1:] - rp[:-1])
    key = torch.unique(qi * t_count + own[boxes])  # one entry per (query, tile), ascending
    qi, t = key // t_count, key % t_count
    rowptr = torch.zeros(q_ids.numel() + 1, dtype=torch.int64, device=dev)
    rowptr[1:] = torch.cumsum(torch.bincount(qi, minlength=q_ids.numel()), 0)
    return rowptr, t
