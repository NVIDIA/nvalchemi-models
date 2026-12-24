# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``nvalchemi_models.models.chi._geometry.tiles.csr.build_tile_csr`` == the reference's per-tile-loop builder (CPU)."""

from __future__ import annotations

import pytest
import torch

from nvalchemi_models.models.chi._backends.cute.geometry import tile_csr as tile_csr_mod
from nvalchemi_models.models.chi._geometry.tiles.csr import build_tile_csr, rect_tile_csr


def _reference(pos, amask, sid, dense_live, cutoff, tile=128):
    """The reference ``build_tile_csr`` (list_reference_r4.py), loops and all."""
    P, N = pos.shape[:2]
    dev = pos.device
    T = (N + tile - 1) // tile
    rowptr = torch.zeros(P, T + 1, dtype=torch.int32, device=dev)
    cols = torch.full((P, T * T), -1, dtype=torch.int32, device=dev)
    live = amask.bool() & (dense_live > 0)
    for b in range(P):
        lo = torch.full((T, 3), float("inf"), device=dev)
        hi = torch.full((T, 3), float("-inf"), device=dev)
        smin = torch.full((T,), 1 << 30, dtype=torch.int64, device=dev)
        smax = torch.full((T,), -1, dtype=torch.int64, device=dev)
        for t in range(T):
            m = live[b, t * tile : (t + 1) * tile]
            if bool(m.any()):
                p = pos[b, t * tile : (t + 1) * tile][m]
                lo[t], hi[t] = p.amin(0), p.amax(0)
                ss = sid[b, t * tile : (t + 1) * tile][m].long()
                smin[t], smax[t] = ss.min(), ss.max()
        gap = (lo[:, None, :] - hi[None, :, :]).clamp_min(0.0)
        gap = torch.maximum(gap, (lo[None, :, :] - hi[:, None, :]).clamp_min(0.0))
        dist = gap.norm(dim=-1)
        share = (smin[:, None] <= smax[None, :]) & (smin[None, :] <= smax[:, None])
        keep = share & (dist < float(cutoff))
        cnt = keep.sum(-1)
        rowptr[b, 1:] = torch.cumsum(cnt, 0).to(torch.int32)
        rows, cj = keep.nonzero(as_tuple=True)
        if rows.numel():
            dst = (
                rowptr[b, rows].long() + (torch.cumsum(keep.to(torch.int64), dim=-1) - 1)[rows, cj]
            )
            cols[b, dst] = cj.to(torch.int32)
    return rowptr, cols


@pytest.mark.parametrize(
    "P,N,S,seed", [(1, 350, 3, 0), (3, 1000, 4, 1), (2, 4100, 1, 2), (1, 129, 2, 3)]
)
def test_matches_reference(P, N, S, seed):
    g = torch.Generator().manual_seed(seed)
    pos = torch.rand(P, N, 3, generator=g) * 60.0
    amask = torch.rand(P, N, generator=g) > 0.05
    sid = torch.randint(0, S, (P, N), generator=g)
    sid[~amask] = -1
    dense_live = (torch.rand(P, N, generator=g) > 0.3).to(torch.int32)
    for cutoff in (6.0, 30.0):
        rp, cols = build_tile_csr(pos, amask, sid, dense_live, cutoff)
        rp_ref, cols_ref = _reference(pos, amask, sid, dense_live, cutoff)
        assert torch.equal(rp, rp_ref), cutoff
        assert torch.equal(cols, cols_ref), cutoff


def test_empty_tiles_and_no_live_atoms():
    pos = torch.rand(1, 300, 3) * 10
    amask = torch.ones(1, 300, dtype=torch.bool)
    sid = torch.zeros(1, 300, dtype=torch.long)
    rp, cols = build_tile_csr(pos, amask, sid, torch.zeros(1, 300, dtype=torch.int32), 30.0)
    assert int(rp[0, -1]) == 0 and bool((cols == -1).all())
    rp, cols = build_tile_csr(pos, amask, sid, torch.ones(1, 300, dtype=torch.int32), 30.0)
    assert int(rp[0, -1]) == 9  # 3 tiles inside a 10 A box: every pair


@pytest.mark.parametrize(
    "P,N,row0,n_rows",
    [(1, 1024, 256, 384), (2, 4100, 2048, 2052), (3, 1000, 0, 1000), (1, 1024, 896, 128)],
)
def test_rect_tile_csr(P, N, row0, n_rows):
    """The rectangular CSR = the square CSR's row tiles re-based (entries name global column tiles)."""
    g = torch.Generator().manual_seed(N)
    pos = torch.rand(P, N, 3, generator=g) * 80.0
    amask = torch.ones(P, N, dtype=torch.bool)
    sid = torch.zeros(P, N, dtype=torch.long)
    dense_live = torch.ones(P, N, dtype=torch.int32)
    rp, cols = build_tile_csr(pos, amask, sid, dense_live, 30.0)
    rp_r, cols_r = rect_tile_csr(rp, cols, row0, n_rows)
    T = (N + 127) // 128
    t0, tr = row0 // 128, (row0 + n_rows + 127) // 128 - row0 // 128
    assert rp_r.shape == (P, tr + 1) and cols_r.shape == (P, tr * T)
    if row0 == 0 and n_rows == N:
        assert rp_r is rp and cols_r is cols
        return
    for b in range(P):
        a, z = int(rp[b, t0]), int(rp[b, t0 + tr])
        assert torch.equal(rp_r[b], rp[b, t0 : t0 + tr + 1] - a)
        assert torch.equal(cols_r[b, : z - a], cols[b, a:z])
        assert (cols_r[b, z - a :] == -1).all()
        for t in range(tr):  # every row tile's column tiles are the square CSR's
            assert torch.equal(
                cols_r[b, rp_r[b, t] : rp_r[b, t + 1]], cols[b, rp[b, t0 + t] : rp[b, t0 + t + 1]]
            )
    with pytest.raises(ValueError):
        rect_tile_csr(rp, cols, 64, 128)


def test_box_gap_dist_is_the_former_norm_on_cuda():
    """``box_gap_dist`` spells out ``gap.norm(dim=-1)`` in the order torch's CUDA reduction uses for a 3-vector, so the
    explicit (device / release independent) builder is bitwise the former one on CUDA."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA")
    from nvalchemi_models.models.chi._geometry.tiles.boxes import box_gap_dist

    g = torch.Generator(device="cuda").manual_seed(0)
    lo = torch.rand(400, 3, device="cuda", generator=g) * 60.0
    hi = lo + torch.rand(400, 3, device="cuda", generator=g) * 10.0
    lo[::7], hi[::7] = float("inf"), float("-inf")
    gap = (lo[:, None] - hi[None]).clamp_min(0.0)
    gap = torch.maximum(gap, (lo[None] - hi[:, None]).clamp_min(0.0))
    assert torch.equal(box_gap_dist(lo[:, None], hi[:, None], lo[None], hi[None]), gap.norm(dim=-1))


def _cute_csr_or_skip():
    if not torch.cuda.is_available():
        pytest.skip("CUDA")
    from nvalchemi_models.models.chi._backends.cute.geometry.tile_csr import load_tile_csr_backend

    if load_tile_csr_backend() is None:
        pytest.skip("the CuTe DSL does not load here")


@pytest.mark.parametrize(
    "P,N,S,seed,scale,grid",
    [(1, 100, 1, 0, 60.0, False), (3, 1000, 4, 1, 60.0, False), (2, 4100, 1, 2, 60.0, False), (1, 129, 2, 3, 60.0, False),
     (2, 1500, 3, 4, 24.0, True), (2, 1500, 3, 5, 24.0, True), (1, 1, 1, 6, 1.0, False)],
)  # fmt: skip
def test_cute_builder_is_bitwise_the_torch_builder(P, N, S, seed, scale, grid, monkeypatch):
    """One CuTe DSL launch (``_kernels/<arch>/tile_csr``) == the torch dense pass, bit for bit -- including grid-aligned
    positions whose box gaps tie the cutoff exactly; deterministic; CUDA-graph replay == eager."""
    _cute_csr_or_skip()
    g = torch.Generator().manual_seed(seed)
    pos = torch.rand(P, N, 3, generator=g) * scale
    if grid:
        pos = (pos / 3.0).round() * 3.0
    amask = torch.rand(P, N, generator=g) > 0.05
    sid = torch.randint(0, S, (P, N), generator=g)
    sid[~amask] = -1
    dense_live = (torch.rand(P, N, generator=g) > 0.3).to(torch.int32)
    pos, amask, sid, dense_live = (
        pos.cuda(),
        amask.to(torch.int32).cuda(),
        sid.to(torch.int32).cuda(),
        dense_live.cuda(),
    )
    for cutoff in (3.0, 6.0, 30.0):
        monkeypatch.setattr(tile_csr_mod, "_FORCED_TCSR", "torch")
        ref = build_tile_csr(pos, amask, sid, dense_live, cutoff, method="dense")
        monkeypatch.setattr(tile_csr_mod, "_FORCED_TCSR", "cute")
        got = build_tile_csr(pos, amask, sid, dense_live, cutoff, method="dense")
        assert torch.equal(got[0], ref[0]) and torch.equal(got[1], ref[1]), cutoff
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        cap = build_tile_csr(pos, amask, sid, dense_live, 6.0, method="dense")
    pos.add_(0.5)  # new inputs, same buffers
    graph.replay()
    eager = build_tile_csr(pos, amask, sid, dense_live, 6.0, method="dense")
    assert torch.equal(cap[0], eager[0]) and torch.equal(cap[1], eager[1])
