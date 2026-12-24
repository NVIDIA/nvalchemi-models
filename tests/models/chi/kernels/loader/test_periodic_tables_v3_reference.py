# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Contract v3 (tile-sparse) torch reference == the v2 pair-table reference (fp64): the tile cull drops nothing, the forward / lse / gradients agree, and the FlashAttention-style backward (o + lse only) equals autograd of the tile forward."""

from __future__ import annotations

import torch

from tests.models.chi.kernels._oracles import periodic_dense as pdr
from tests.models.chi.kernels._oracles import periodic_tables as v3

RT, CT = 16, 8


def _setup(seed=0, n=90, hd=3, dh=6, c1=9.5):
    g = torch.Generator().manual_seed(seed)
    cell = torch.tensor([[48.0, 0.0, 0.0], [0.0, 6.0, 0.0], [0.0, 0.3, 6.5]], dtype=torch.float64)
    pos = torch.rand(n, 3, generator=g, dtype=torch.float64) @ cell
    pos = pos[
        torch.argsort(pos[:, 0])
    ]  # slab tiles along the long axis: the cull has something to drop
    q, k, v = (torch.randn(hd, n, dh, generator=g, dtype=torch.float64) for _ in range(3))
    prm = torch.tensor([c1, 2.0, 3.0, -23.0], dtype=torch.float64)
    shifts = pdr.shift_grid(torch.linalg.inv(cell), torch.ones(3, dtype=torch.float64), c1)
    return pos, cell, q, k, v, prm, shifts


def _v2(pos, cell, q, k, v, prm, shifts, scale, delta):
    valid = torch.ones(pos.shape[0], pos.shape[0], dtype=torch.bool)
    lB, tb, bb, _ = pdr.pair_tables(
        pos, pos, cell, shifts, valid, prm, delta, fold=False
    )  # the tiles' v2 band
    return pdr.dense_attention_periodic(q, k, v, scale, (lB, tb, bb))


def test_forward_matches_v2_and_the_cull_drops_tiles():
    pos, cell, q, k, v, prm, shifts = _setup()
    delta, scale = 0.5, 0.35
    tt = v3.build_tile_tables(pos, cell, prm, delta, shifts, rt=RT, ct=CT)
    full = -(-pos.shape[0] // RT) * -(-pos.shape[0] // CT)
    assert 0 < tt.nnz < full, "the cull must drop some tiles on this slab cell"
    assert tt.ent_t.numel() > 0, "the cell must put band images in the taper"
    o3, l3 = v3.attention_fwd(q, k, v, scale, tt)
    o2, l2 = _v2(pos, cell, q, k, v, prm, shifts, scale, delta)
    torch.testing.assert_close(o3, o2, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(l3, l2, rtol=1e-12, atol=1e-12)


def test_autograd_gradients_match_v2():
    pos, cell, q, k, v, prm, shifts = _setup(1, n=40)
    delta, scale = 0.5, 0.35
    leaves = [t.clone().requires_grad_(True) for t in (pos, cell, q, k, v)]
    w = torch.randn(40, 3, 6, dtype=torch.float64)

    def loss3(pos, cell, q, k, v):
        tt = v3.build_tile_tables(pos, cell, prm, delta, shifts, rt=RT, ct=CT)
        o, lse = v3.attention_fwd(q, k, v, scale, tt)
        return (o * w).sum() + lse.sum()

    def loss2(pos, cell, q, k, v):
        o, lse = _v2(pos, cell, q, k, v, prm, shifts, scale, delta)
        return (o * w).sum() + lse.sum()

    for a, b in zip(
        torch.autograd.grad(loss3(*leaves), leaves),
        torch.autograd.grad(loss2(*leaves), leaves),
        strict=True,
    ):
        torch.testing.assert_close(a, b, rtol=1e-9, atol=1e-9)


def test_flash_style_backward_matches_autograd():
    pos, cell, q, k, v, prm, shifts = _setup(2, n=40)
    delta, scale = 0.5, 0.35
    qd, kd, vd = (t.clone().requires_grad_(True) for t in (q, k, v))
    tt = v3.build_tile_tables(pos, cell, prm, delta, shifts, rt=RT, ct=CT)
    tt.lb.requires_grad_(False)
    lb, et, eb = (x.clone().requires_grad_(True) for x in (tt.lb, tt.ent_t, tt.ent_b))
    tt2 = v3.TileTables(tt.n, tt.rt, tt.ct, tt.rowptr, tt.cols, lb, tt.ent_off, tt.ent_pair, et, eb)
    o, lse = v3.attention_fwd(qd, kd, vd, scale, tt2)
    w = torch.randn_like(o)
    wl = torch.randn_like(lse)
    g = torch.autograd.grad((o * w).sum() + (lse * wl).sum(), (qd, kd, vd, lb, et, eb))
    dq, dk, dv, dlb, dt, db = v3.attention_bwd(q, k, v, scale, tt, o.detach(), lse.detach(), w, wl)
    fin = torch.isfinite(tt.lb)
    for a, b in zip((dq, dk, dv, dt, db), (g[0], g[1], g[2], g[4], g[5]), strict=True):
        torch.testing.assert_close(a, b, rtol=1e-9, atol=1e-9)
    torch.testing.assert_close(
        torch.where(fin, dlb, torch.zeros_like(dlb)),
        torch.where(fin, g[3], torch.zeros_like(g[3])),
        rtol=1e-9,
        atol=1e-9,
    )
