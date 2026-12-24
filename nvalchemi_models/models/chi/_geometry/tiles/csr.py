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

"""The tile CSR builders (pure torch): the dense (T, T) pair pass
and the spatial-hash path, the rectangular row windows, ``rect_tile_csr``."""

from __future__ import annotations

import torch

from nvalchemi_models.models.chi._geometry.tiles.boxes import (
    HASH_MIN_TILES,
    TILE,
    box_gap_dist,
    tile_boxes,
)

__all__ = [
    "build_tile_csr",
    "build_tile_csr_rect",
    "empty_tile_csr_rect",
    "rect_tile_csr",
]


def build_tile_csr(
    pos: torch.Tensor,
    amask: torch.Tensor,
    sid: torch.Tensor,
    dense_live: torch.Tensor,
    cutoff: float,
    tile: int = TILE,
    method: str = "auto",
) -> tuple[torch.Tensor, torch.Tensor]:
    """``(tile_rowptr (P, T + 1), tile_cols (P, T * T))`` int32 for a packed batch ``pos (P, N, 3)``, ``amask (P, N)``,
    ``sid (P, N)``, ``dense_live (P, N)`` (1 where the atom has a live dense head). ``method``: ``"dense"`` = the
    (T, T) pair pass (static shapes: CUDA-graph capturable), ``"hash"`` = the spatial hash (``tile_hash``: O(T),
    host-synchronising), ``"auto"`` = dense up to ``HASH_MIN_TILES`` tiles. Same pairs, same order either way."""
    p_, n = pos.shape[:2]
    dev = pos.device
    t_count = (n + tile - 1) // tile
    if method not in ("auto", "dense", "hash"):
        raise ValueError(f"build_tile_csr: method must be auto / dense / hash, got {method!r}")
    use_hash = method == "hash" or (method == "auto" and t_count > HASH_MIN_TILES)
    pos = pos.detach()
    rowptr = torch.zeros(p_, t_count + 1, dtype=torch.int32, device=dev)
    cols = torch.full((p_, t_count * t_count), -1, dtype=torch.int32, device=dev)
    live_all = amask.bool() & (dense_live > 0)
    for b in range(p_):
        lo, hi, smin, smax = tile_boxes(pos[b], live_all[b], sid[b], tile)
        if use_hash:
            from nvalchemi_models.models.chi._geometry.tiles.spatial_hash import (
                build_tile_hash,
                candidate_tiles,
            )

            h = build_tile_hash(lo, hi, smin, smax, float(cutoff))
            rp, cj = candidate_tiles(h, torch.arange(t_count, device=dev), float(cutoff))
            rowptr[b] = rp.to(torch.int32)
            cols[b, : cj.numel()] = cj.to(torch.int32)
            continue
        dist = box_gap_dist(
            lo[:, None, :], hi[:, None, :], lo[None, :, :], hi[None, :, :]
        )  # (T, T); inf if empty
        share = (smin[:, None] <= smax[None, :]) & (smin[None, :] <= smax[:, None])
        keep = share & (dist < float(cutoff))
        cnt = keep.sum(-1)
        rp = torch.cumsum(cnt, 0)
        rowptr[b, 1:] = rp.to(torch.int32)
        # Packed column list WITHOUT a data-dependent shape (no ``nonzero``): every pair's packed slot is its row's
        # pointer plus its rank among the kept pairs of the row; pairs not kept are routed to one dump slot past the
        # end. Static shapes throughout, so the whole builder is CUDA-graph capturable.
        start = torch.cat([rp.new_zeros(1), rp[:-1]])  # (T,)
        slot = start[:, None] + torch.cumsum(keep.to(torch.int64), dim=-1) - 1  # (T, T)
        dst = torch.where(keep, slot, torch.full_like(slot, t_count * t_count)).reshape(-1)
        cj = (
            torch.arange(t_count, device=dev, dtype=torch.int32)
            .expand(t_count, t_count)
            .reshape(-1)
        )
        packed = torch.full((t_count * t_count + 1,), -1, dtype=torch.int32, device=dev)
        packed.scatter_(0, dst, cj)
        cols[b] = packed[: t_count * t_count]
    return rowptr, cols


def empty_tile_csr_rect(p_: int, n_rows: int, device, tile: int = TILE, width: int = 4):
    """The rectangular tile CSR of rows without a live dense head anywhere: ``rowptr (P, TR + 1)`` zeros and a
    ``(P, width)`` -1 column list (a few bytes; the kernels skip the dense group on every row tile)."""
    tr = (int(n_rows) + tile - 1) // tile
    return (
        torch.zeros(p_, tr + 1, dtype=torch.int32, device=device),
        torch.full((p_, int(width)), -1, dtype=torch.int32, device=device),
    )


def build_tile_csr_rect(
    pos: torch.Tensor,
    amask: torch.Tensor,
    sid: torch.Tensor,
    dense_live: torch.Tensor,
    cutoff: float,
    row0: int,
    n_rows: int,
    tile: int = TILE,
    width_multiple: int = 4,
    cell: float | None = None,
    method: str = "auto",
) -> tuple[torch.Tensor, torch.Tensor]:
    """row0 + n_rows)`` straight from the spatial hash: the same
    pairs, in the same order, as ``rect_tile_csr(build_tile_csr(...), row0, n_rows)``, without the square builder's
    ``(T, T)`` pass or its ``(P, T * T)`` column list. ``tile_rowptr (P, TR + 1)`` int32 re-based to 0, ``tile_cols (P,
    W)`` int32 (-1 padded) naming GLOBAL column tiles, ``W`` = the largest pack's pair count rounded up to
    ``width_multiple`` (the kernel contract only needs ``tile_rowptr[:, -1] <= W``). The tile boxes still cover every
    atom (one O(N) block reduction: every atom can be a column). ``cell`` = the hash grid's cell (default ``cutoff``).
    Host-synchronising (the pair counts size the output). ``method``: ``"hash"``; ``"dense"`` = ``rect_tile_csr`` of the
    square (T, T) pass (no host sync, a few launches: faster for small T; width ``TR * T``); ``"auto"`` = dense up to
    ``HASH_MIN_TILES`` tiles (L4: 0.7 vs 3.4 ms at 100k atoms; 74 vs 13 ms at 1M for 4 ranks' rows)."""
    from nvalchemi_models.models.chi._geometry.tiles.spatial_hash import (
        build_tile_hash,
        candidate_tiles,
    )

    if row0 % tile:
        raise ValueError(f"build_tile_csr_rect: row0 {row0} is not a multiple of the tile {tile}")
    p_, n = pos.shape[:2]
    dev = pos.device
    t_count = (n + tile - 1) // tile
    t0 = row0 // tile
    tr = (row0 + n_rows + tile - 1) // tile - t0
    if tr < 1 or t0 + tr > t_count:
        raise ValueError(
            f"build_tile_csr_rect: rows [{row0}, {row0 + n_rows}) outside the {t_count} tiles"
        )
    if method not in ("auto", "dense", "hash"):
        raise ValueError(f"build_tile_csr_rect: method must be auto / dense / hash, got {method!r}")
    if method == "dense" or (method == "auto" and t_count <= HASH_MIN_TILES):
        rp, cols = build_tile_csr(pos, amask, sid, dense_live, cutoff, tile=tile, method="dense")
        return rect_tile_csr(rp, cols, row0, n_rows, tile=tile)
    live_all = amask.bool() & (dense_live > 0)
    query = torch.arange(t0, t0 + tr, device=dev)
    per_pack = []
    for b in range(p_):
        lo, hi, smin, smax = tile_boxes(pos[b], live_all[b], sid[b], tile)
        h = build_tile_hash(lo, hi, smin, smax, float(cell if cell is not None else cutoff))
        per_pack.append(candidate_tiles(h, query, float(cutoff)))
    nnz = [int(c.numel()) for _, c in per_pack]
    width = max(int(width_multiple), -(-max(nnz) // int(width_multiple)) * int(width_multiple))
    rowptr = torch.stack([rp for rp, _ in per_pack]).to(torch.int32)
    cols = torch.full((p_, width), -1, dtype=torch.int32, device=dev)
    for b, (_, cj) in enumerate(per_pack):
        cols[b, : cj.numel()] = cj.to(torch.int32)
    return rowptr, cols


def rect_tile_csr(
    tile_rowptr: torch.Tensor,
    tile_cols: torch.Tensor,
    row0: int,
    n_rows: int,
    tile: int = TILE,
    n_col_tiles: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The ROW tiles ``[row0 / tile, ``tile_rowptr (P, TR + 1)`` re-based to start at 0 and ``tile_cols (P, TR * T)`` (-1 padded) whose entries still
    name GLOBAL column tiles. ``row0`` must be a multiple of ``tile``; the square case (``row0 = 0``, all rows) is the
    identity. ``n_col_tiles`` = ``T``, the column
    tiles the entries index (default: the input's row-tile count, i.e. a square input); pass it when the input is itself
    rectangular (a row window of an owned-row CSR: the row-chunked layer checkpoint, ``row_chunked_ckpt``)."""
    p_, t1 = tile_rowptr.shape
    t_count = t1 - 1
    t_cols = t_count if n_col_tiles is None else int(n_col_tiles)
    if row0 % tile:
        raise ValueError(f"rect_tile_csr: row0 {row0} is not a multiple of the tile {tile}")
    t0 = row0 // tile
    tr = (row0 + n_rows + tile - 1) // tile - t0
    if tr < 1 or t0 + tr > t_count:
        raise ValueError(
            f"rect_tile_csr: rows [{row0}, {row0 + n_rows}) outside the {t_count} tiles"
        )
    if t0 == 0 and tr == t_count and n_col_tiles is None:
        return tile_rowptr, tile_cols
    rp = tile_rowptr.long()
    base = rp[:, t0]
    rowptr = (rp[:, t0 : t0 + tr + 1] - base[:, None]).to(torch.int32).contiguous()
    cols = torch.full((p_, tr * t_cols), -1, dtype=torch.int32, device=tile_cols.device)
    width = min(int(tile_cols.shape[1]), tr * t_cols)
    # gather every pack's [base, end) window in one shot: index base + j, masked beyond the pack's own count
    j = torch.arange(width, device=tile_cols.device)
    end = rp[:, t0 + tr]
    src = (base[:, None] + j[None, :]).clamp_max(int(tile_cols.shape[1]) - 1)
    got = tile_cols.gather(1, src)
    cols[:, :width] = torch.where(j[None, :] < (end - base)[:, None], got, torch.full_like(got, -1))
    return rowptr, cols
