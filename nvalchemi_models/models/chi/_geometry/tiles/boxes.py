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

"""Spatial-order and tile-box helpers of the tile CSR (pure torch; ``nvalchemi_models.models.chi._backends.cute.geometry.tile_csr`` re-exports every name): Morton / Hilbert keys and permutations, the bounding-box cells, the per-tile
boxes and the box gap distance."""

from __future__ import annotations

import torch

__all__ = [
    "HASH_MIN_TILES",
    "TILE",
    "box_cells",
    "box_gap_dist",
    "hilbert_index",
    "hilbert_perm",
    "morton_key",
    "morton_perm",
    "tile_boxes",
]

TILE = 128
HASH_MIN_TILES = (
    4096  # build_tile_csr: the (T, T) pair pass up to here (512k atoms), the spatial hash above
)


def _spread_bits(v: torch.Tensor) -> torch.Tensor:
    v = (v | (v << 16)) & 0x030000FF
    v = (v | (v << 8)) & 0x0300F00F
    v = (v | (v << 4)) & 0x030C30C3
    v = (v | (v << 2)) & 0x09249249
    return v


def morton_key(pos: torch.Tensor, cell_size: float = 1.0) -> torch.Tensor:
    """Morton (Z-order) code of each position on a ``cell_size`` A grid relative to the minimum corner, 10 bits per
    axis (1024 cells: 1 km at 1 A -- clamped). ``pos (..., 3)`` -> int64 ``(...)``."""
    q = (
        ((pos - pos.reshape(-1, 3).amin(0)) / float(cell_size))
        .floor()
        .clamp(0, 1023)
        .to(torch.int64)
    )
    return _spread_bits(q[..., 0]) | (_spread_bits(q[..., 1]) << 1) | (_spread_bits(q[..., 2]) << 2)


def morton_perm(pos: torch.Tensor, cell_size: float = 1.0) -> torch.Tensor:
    """Permutation that sorts the atoms of ONE system ``pos (n, 3)`` by Morton code: the kernels' 128-atom row tiles
    become spatially compact, which is what keeps the dense group's tile CSR sparse (a random atom order makes every
    tile span the whole box and every tile pair a candidate -- O(N^2) dense attention). The model is
    permutation-equivariant, so sorting the inputs and un-permuting the per-atom outputs is free. The production
    datapath does NOT sort (packs of ~350 atoms are 3 tiles; irrelevant there); large single systems must."""
    return torch.argsort(morton_key(pos, cell_size), stable=True)


def hilbert_index(q: torch.Tensor, bits: int) -> torch.Tensor:
    """3-D Hilbert index of integer cell coordinates ``q (n, 3)`` in ``[0, 2^bits)`` (Skilling, "Programming the Hilbert curve", AIP 2004: axes ->
    transpose, then the bit interleave; vectorised). Consecutive indices are face-adjacent cells: the curve has no jumps (a Morton / Z order jumps
    across an octant boundary at every level)."""
    x = [q[:, a].long().clone() for a in range(3)]
    m = 1 << (bits - 1)
    qq = m
    while qq > 1:  # inverse undo
        p = qq - 1
        for i in range(3):
            hit = (x[i] & qq) != 0
            if i == 0:
                x[0] = torch.where(hit, x[0] ^ p, x[0])
            else:
                t = (x[0] ^ x[i]) & p
                x0 = torch.where(hit, x[0] ^ p, x[0] ^ t)
                x[i] = torch.where(hit, x[i], x[i] ^ t)
                x[0] = x0
        qq >>= 1
    x[1] = x[1] ^ x[0]  # Gray encode
    x[2] = x[2] ^ x[1]
    t = torch.zeros_like(x[0])
    qq = m
    while qq > 1:
        t = torch.where((x[2] & qq) != 0, t ^ (qq - 1), t)
        qq >>= 1
    x = [xi ^ t for xi in x]
    h = torch.zeros_like(x[0])
    for b in range(bits - 1, -1, -1):
        for i in range(3):
            h = (h << 1) | ((x[i] >> b) & 1)
    return h


def hilbert_perm(pos: torch.Tensor) -> torch.Tensor:
    """Permutation that sorts the atoms of ONE system ``pos (n, 3)`` along a 3-D Hilbert curve over their bounding box (21 bits per axis, :func:`box_cells`): like
    :func:`morton_perm` the 128-atom tiles are compact, and in addition consecutive atoms never jump (a Morton order jumps across an octant boundary
    at every level), so contiguous row RANGES of any length are compact too (the graph-parallel row chunks)."""
    p = pos.reshape(-1, 3).double()
    if int(p.shape[0]) == 0:
        return torch.zeros(0, dtype=torch.long, device=pos.device)
    return torch.argsort(hilbert_index(box_cells(p, 21), 21), stable=True)


def box_cells(p: torch.Tensor, bits: int) -> torch.Tensor:
    """Integer cells ``(n, 3)`` in ``[0, 2^bits)`` of positions ``p (n, 3)`` on a grid over their bounding BOX, every axis scaled to its OWN extent, the
    max face clamped into the last cell. Not a bounding cube: an elongated box (an ORB slab, 1:1:2) inside a cube leaves empty halves, and atoms exactly
    on the box's max face (a tiled plane on the ORB cut) land at frac 0.5, in a half the curve visits last -- the 16M droplet's last row chunk scattered
    over the whole rank (2.87M key columns vs a 587k median)."""
    lo = p.amin(0)
    ext = (p.amax(0) - lo).clamp_min(1e-9)
    return ((p - lo) / ext * float(1 << bits)).long().clamp_(0, (1 << bits) - 1)


def tile_boxes(pos: torch.Tensor, live: torch.Tensor, sid: torch.Tensor, tile: int = TILE):
    """Per-tile bounding boxes and sample-id ranges over the LIVE atoms of one pack.

    ``pos (N, 3)``, ``live (N,)`` bool, ``sid (N,)``. Returns ``lo / hi (T, 3)`` (+inf / -inf for tiles without a live
    atom), ``smin / smax (T,)`` int64 (``1 << 30`` / ``-1`` when empty). Block reductions over the ``(T, tile, 3)`` view
    (tiles are contiguous rows): min / max are exact, so this equals the scatter form bit for bit."""
    n = pos.shape[0]
    t_count = (n + tile - 1) // tile
    pad = t_count * tile - n
    posf = pos.to(torch.float32)
    live = live.bool()
    s = sid.long()
    if pad:
        posf = torch.cat([posf, posf.new_zeros(pad, 3)])
        live = torch.cat([live, live.new_zeros(pad)])
        s = torch.cat([s, s.new_full((pad,), -1)])
    lv = live.view(t_count, tile, 1)
    pv = posf.view(t_count, tile, 3)
    inf = float("inf")
    lo = torch.where(lv, pv, torch.full_like(pv, inf)).amin(1)
    hi = torch.where(lv, pv, torch.full_like(pv, -inf)).amax(1)
    sv = s.view(t_count, tile)
    lv1 = lv.view(t_count, tile)
    smin = torch.where(lv1, sv, torch.full_like(sv, 1 << 30)).amin(1)
    smax = torch.where(lv1, sv, torch.full_like(sv, -1)).amax(1)
    return lo, hi, smin, smax


def box_gap_dist(
    lo_a: torch.Tensor, hi_a: torch.Tensor, lo_b: torch.Tensor, hi_b: torch.Tensor
) -> torch.Tensor:
    """The plain distance between boxes ``[lo_a, hi_a]`` and ``[lo_b, hi_b]`` (``(..., 3)`` each, broadcast): the per-axis
    gap ``max(lo_a - hi_b, lo_b - hi_a, 0)``, then ``sqrt((gx^2 + gz^2) + gy^2)`` with every square and sum its own
    elementwise op. Spelled out instead of ``gap.norm(dim=-1)`` so the rounding is IEEE-defined on every device and
    torch release -- the CuTe DSL builder (``_kernels/<arch>/tile_csr``) reproduces it bit for bit -- and the
    summation order is the one torch's CUDA ``norm`` reduction uses for a 3-vector (torch 2.12: bitwise the former
    ``gap.norm(dim=-1)`` on CUDA). ``inf`` when either box is empty (``lo = +inf``, ``hi = -inf``)."""
    gap = (lo_a - hi_b).clamp_min(0.0)
    gap = torch.maximum(gap, (lo_b - hi_a).clamp_min(0.0))
    sq = gap * gap
    return torch.sqrt((sq[..., 0] + sq[..., 2]) + sq[..., 1])
