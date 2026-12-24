# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Spatial hash over the tile boxes (``tile_hash``) == the all-pairs ``build_tile_csr`` pair set, and the rectangular builder ``build_tile_csr_rect`` == ``rect_tile_csr(build_tile_csr(...))``."""

from __future__ import annotations

import pytest
import torch

from nvalchemi_models.models.chi._geometry.tiles.boxes import morton_perm, tile_boxes
from nvalchemi_models.models.chi._geometry.tiles.csr import (
    build_tile_csr,
    build_tile_csr_rect,
    rect_tile_csr,
)
from nvalchemi_models.models.chi._geometry.tiles.spatial_hash import (
    build_tile_hash,
    candidate_tiles,
)


def _system(kind: str, n: int, seed: int, n_samples: int = 1):
    """``pos (1, N, 3)``, ``amask``, ``sid``, ``dense_live`` of one pack, Morton-sorted per sample."""
    g = torch.Generator().manual_seed(seed)
    if (
        kind == "crystal"
    ):  # periodic box at ~0.08 / A^3 (the positions are inside the cell; no images in the metric)
        side = (n / 0.08) ** (1 / 3)
        pos = torch.rand(n, 3, generator=g) * side
    elif (
        kind == "small_box"
    ):  # 12 A periodic box, far below 2 x 30 A: under a min-image metric every image matters
        pos = torch.rand(n, 3, generator=g) * 12.0
    elif kind == "molecule":  # a blob in a vacuum box, offset away from the origin
        side = (n / 0.05) ** (1 / 3)
        pos = torch.rand(n, 3, generator=g) * side + 150.0
    elif kind == "slab":  # elongated: many tiles, Morton order runs along x
        pos = torch.rand(n, 3, generator=g) * torch.tensor([400.0, 25.0, 25.0])
    elif (
        kind == "random_order"
    ):  # NOT Morton-sorted: every tile spans the box (the irregular-tile worst case)
        pos = torch.rand(n, 3, generator=g) * 80.0
    else:
        raise ValueError(kind)
    if kind != "random_order":
        pos = pos[morton_perm(pos)]
    amask = torch.ones(n, dtype=torch.bool)
    amask[-(n % 97 or 5) :] = False  # a padding tail
    sid = torch.div(torch.arange(n) * n_samples, n, rounding_mode="floor")
    sid[~amask] = -1
    dense_live = (torch.rand(n, generator=g) > 0.2).to(torch.int32)
    return pos[None], amask[None], sid[None], dense_live[None]


def _pairs_from_square(rowptr, cols, t_rows):
    return [cols[int(rowptr[t]) : int(rowptr[t + 1])].tolist() for t in t_rows]


@pytest.mark.parametrize(
    "kind,n,cutoff,n_samples",
    [
        ("crystal", 3000, 30.0, 1),
        ("crystal", 3000, 6.0, 1),
        ("small_box", 1500, 30.0, 1),
        ("molecule", 5000, 30.0, 1),
        ("molecule", 4000, 12.0, 3),  # several samples: the sample-range overlap test
        ("slab", 6000, 30.0, 1),
        ("random_order", 2000, 30.0, 1),
        ("random_order", 2000, 6.0, 2),
    ],
)
def test_hash_matches_all_pairs(kind, n, cutoff, n_samples):
    pos, amask, sid, dense_live = _system(kind, n, seed=n + int(cutoff), n_samples=n_samples)
    rp, cols = build_tile_csr(pos, amask, sid, dense_live, cutoff, method="dense")
    rp_h, cols_h = build_tile_csr(pos, amask, sid, dense_live, cutoff, method="hash")
    assert torch.equal(rp, rp_h) and torch.equal(cols, cols_h)
    # the raw query API on a subset of query tiles, out of order, with a tiny candidate budget (forces chunking)
    lo, hi, smin, smax = tile_boxes(pos[0], amask[0] & (dense_live[0] > 0), sid[0])
    h = build_tile_hash(lo, hi, smin, smax, cutoff)
    t_count = lo.shape[0]
    q = torch.randperm(t_count, generator=torch.Generator().manual_seed(1))[: max(1, t_count // 2)]
    for budget in (1 << 23, 97):
        rph, cj = candidate_tiles(h, q, cutoff, max_candidates=budget)
        got = [cj[int(rph[i]) : int(rph[i + 1])].tolist() for i in range(q.numel())]
        assert got == _pairs_from_square(rp[0], cols[0], q.tolist()), budget


def test_hash_cell_size_does_not_change_pairs():
    pos, amask, sid, dense_live = _system("molecule", 4000, seed=3)
    rp, cols = build_tile_csr(pos, amask, sid, dense_live, 30.0, method="dense")
    lo, hi, smin, smax = tile_boxes(pos[0], amask[0] & (dense_live[0] > 0), sid[0])
    for cell in (5.0, 30.0, 200.0):
        h = build_tile_hash(lo, hi, smin, smax, cell)
        rph, cj = candidate_tiles(h, torch.arange(lo.shape[0]), 30.0)
        assert torch.equal(rph, rp[0].long()) and torch.equal(cj, cols[0, : cj.numel()].long()), (
            cell
        )


def test_hash_no_live_tiles():
    pos, amask, sid, _ = _system("crystal", 1000, seed=5)
    dead = torch.zeros_like(amask, dtype=torch.int32)
    rp, cols = build_tile_csr(pos, amask, sid, dead, 30.0, method="hash")
    assert int(rp.abs().sum()) == 0 and bool((cols == -1).all())
    rp_r, cols_r = build_tile_csr_rect(pos, amask, sid, dead, 30.0, 128, 512, method="hash")
    assert rp_r.shape == (1, 5) and int(rp_r.abs().sum()) == 0 and cols_r.shape == (1, 4)


@pytest.mark.parametrize("kind", ["molecule", "slab", "crystal"])
@pytest.mark.parametrize("row0,n_rows", [(0, 1024), (1024, 1024), (2048, 1952), (896, 128)])
def test_rect_builder_matches_rect_of_square(kind, row0, n_rows):
    n = 4000
    pos, amask, sid, dense_live = _system(kind, n, seed=row0 + n_rows)
    rp, cols = build_tile_csr(pos, amask, sid, dense_live, 30.0)
    rp_s, cols_s = rect_tile_csr(rp, cols, row0, n_rows)
    rp_r, cols_r = build_tile_csr_rect(
        pos, amask, sid, dense_live, 30.0, row0, n_rows, method="hash"
    )
    assert torch.equal(rp_r, rp_s)
    rp_d, cols_d = build_tile_csr_rect(
        pos, amask, sid, dense_live, 30.0, row0, n_rows
    )  # auto: small T -> dense
    assert torch.equal(rp_d, rp_s) and torch.equal(cols_d, cols_s)
    nnz = int(rp_r[0, -1])
    assert torch.equal(cols_r[0, :nnz], cols_s[0, :nnz])
    assert bool((cols_r[0, nnz:] == -1).all())
    assert cols_r.shape[1] == max(
        4, -(-nnz // 4) * 4
    )  # compact (the pair count, not TR x T), 16-byte multiple


def _periodic_brute(lo, hi, smin, smax, q, cutoff, cell, n_shift):
    """Per query tile, every tile with SOME shift in the window within ``cutoff`` (plain box gap of the shifted box)."""
    rng = [torch.arange(-k, k + 1, dtype=torch.float32) for k in n_shift]
    shifts = torch.stack(torch.meshgrid(*rng, indexing="ij"), dim=-1).reshape(-1, 3) @ cell
    out = []
    for a in q.tolist():
        if not torch.isfinite(lo[a]).all():
            out.append([])
            continue
        glo, ghi = (
            lo[None, :, :] + shifts[:, None, :],
            hi[None, :, :] + shifts[:, None, :],
        )  # (S, T, 3)
        gap = torch.maximum((lo[a] - ghi).clamp_min(0.0), (glo - hi[a]).clamp_min(0.0))
        near = (gap.norm(dim=-1) < cutoff).any(0) & torch.isfinite(lo).all(-1)
        share = (smin[a] <= smax) & (smin <= smax[a])
        out.append(torch.nonzero(near & share).view(-1).tolist())
    return out


@pytest.mark.parametrize(
    "side,cutoff,skew",
    [(40.0, 6.0, 0.0), (12.0, 6.0, 0.0), (9.0, 12.0, 0.0), (30.0, 6.0, 0.35), (14.0, 6.0, 0.5)],
)
def test_periodic_candidates_match_brute_force(side, cutoff, skew):
    """Tiles near opposite faces pair; a box below 2 x cutoff pairs a tile with several images (reported once);
    triclinic cells; == brute force over the same shift window."""
    from nvalchemi_models.models.chi._geometry.tiles.spatial_hash import (
        candidate_tiles_periodic,
        shift_window,
    )

    g = torch.Generator().manual_seed(int(side * 10 + cutoff))
    cell = torch.tensor([[side, 0.0, 0.0], [skew * side, side, 0.0], [0.0, skew * side, side]])
    n = 1500
    frac = torch.rand(n, 3, generator=g)
    pos = frac @ cell
    pos = pos[morton_perm(pos)]
    live = torch.ones(n, dtype=torch.bool)
    sid = torch.zeros(n, dtype=torch.long)
    lo, hi, smin, smax = tile_boxes(pos, live, sid)
    n_shift = shift_window(pos, live, cell, torch.ones(3), cutoff)
    q = torch.tensor([0, 3, 5, lo.shape[0] - 1])
    rp, cols = candidate_tiles_periodic(
        lo, hi, smin, smax, q, cutoff, cell, n_shift, max_candidates=257
    )
    got = [cols[int(rp[i]) : int(rp[i + 1])].tolist() for i in range(q.numel())]
    assert got == _periodic_brute(lo, hi, smin, smax, q, cutoff, cell, n_shift)
    # the plain (non-periodic) query is a subset: images only ADD pairs
    h = build_tile_hash(lo, hi, smin, smax, cutoff)
    rp0, c0 = candidate_tiles(h, q, cutoff)
    for i in range(q.numel()):
        assert set(c0[int(rp0[i]) : int(rp0[i + 1])].tolist()) <= set(got[i])
