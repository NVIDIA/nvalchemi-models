# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The per-pair periodic dense score (``periodic_dense_reference``) == plain dense attention over every column copy (j, L) with the contract-v3 TEST_ONLY_FOLD_DELTA (taper t = 1 for every image inside c1: ``_copies(..., TEST_ONLY_FOLD_DELTA)``), fp64, on a small periodic cell with the dense cutoff several box lengths long: outputs, lse and their gradients in the positions, the cell and q / k / v."""

from __future__ import annotations

import pytest
import torch

from nvalchemi_models.models.chi._layers.attention import list_attention as lar
from tests.models.chi.kernels._oracles import periodic_dense as pdr


def _setup(seed=0, n=7, hd=3, dh=8, c1=9.5):
    g = torch.Generator().manual_seed(seed)
    cell = torch.tensor([[3.4, 0.0, 0.0], [0.3, 3.9, 0.0], [0.1, 0.4, 4.2]], dtype=torch.float64)
    pos = torch.rand(n, 3, generator=g, dtype=torch.float64) @ cell
    q = torch.randn(hd, n, dh, generator=g, dtype=torch.float64)
    k = torch.randn(hd, n, dh, generator=g, dtype=torch.float64)
    v = torch.randn(hd, n, dh, generator=g, dtype=torch.float64)
    prm = torch.tensor([c1, 2.0, 3.0, -23.0], dtype=torch.float64)
    return pos, cell, q, k, v, prm


TEST_ONLY_FOLD_DELTA = 1.0e-30  # a taper width of ~0: t = 1 for every image inside c1 (the contract-v3 fold), t = 0 beyond (env = 0)


def _copies(pos, cell, q, k, v, prm, delta, scale):
    """The column-copy route: every (j, L) as a column, plain _dense_tile (``delta = TEST_ONLY_FOLD_DELTA``: the fold)."""
    inv = torch.linalg.inv(cell)
    shifts = pdr.shift_grid(inv, torch.ones(3, dtype=torch.float64), float(prm[0]))
    n, s = pos.shape[0], shifts.shape[0]
    pos_c = (pos[None, :, :] + (shifts.to(cell.dtype) @ cell)[:, None, :]).reshape(
        -1, 3
    )  # (S N, 3)
    allpos = torch.cat([pos, pos_c])
    j = torch.arange(n).repeat(s)
    kk = torch.cat([k, k[:, j]], dim=1)
    vv = torch.cat([v, v[:, j]], dim=1)
    amask = torch.cat([torch.ones(n), torch.ones(n * s)]).to(torch.int32)
    sid = torch.zeros(n + n * s, dtype=torch.int32)
    rows = torch.arange(n)
    cols = torch.arange(n, n + n * s)  # the copies only: L = 0 is one of the shifts
    return lar._dense_tile(q, kk, vv, allpos, amask, sid, rows, cols, prm, scale, delta)


def _periodic(pos, cell, q, k, v, prm, delta, scale):
    inv = torch.linalg.inv(cell)
    shifts = pdr.shift_grid(inv, torch.ones(3, dtype=torch.float64), float(prm[0]))
    valid = torch.ones(pos.shape[0], pos.shape[0], dtype=torch.bool)
    logB, tb, bb, count = pdr.pair_tables(pos, pos, cell, shifts, valid, prm, delta)
    return pdr.dense_attention_periodic(q, k, v, scale, (logB, tb, bb)), count


@pytest.mark.parametrize("seed", [0, 1])
def test_pair_score_equals_column_copies(seed):
    pos, cell, q, k, v, prm = _setup(seed)
    delta, scale = 0.5, 0.35
    o_c, l_c = _copies(pos, cell, q, k, v, prm, TEST_ONLY_FOLD_DELTA, scale)
    (o_p, l_p), count = _periodic(pos, cell, q, k, v, prm, delta, scale)
    assert int(count.max()) == 0  # the fold: no band image
    o_t, _ = _copies(
        pos, cell, q, k, v, prm, delta, scale
    )  # the tapered sum: the cell has images in (c1 - delta, c1)
    assert float((o_t - o_c).abs().max()) > 1e-13, (
        "no image in the taper shell: the fold is not exercised"
    )
    torch.testing.assert_close(o_p, o_c, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(l_p, l_c, rtol=1e-12, atol=1e-12)


def test_gradients_equal_column_copies():
    pos, cell, q, k, v, prm = _setup(2, n=5)
    delta, scale = 0.5, 0.35
    leaves = [t.clone().requires_grad_(True) for t in (pos, cell, q, k, v)]
    w = torch.randn(5, 3, 8, dtype=torch.float64)

    def loss(fn):
        o, lse = (
            fn(*leaves, prm, TEST_ONLY_FOLD_DELTA, scale)
            if fn is _copies
            else fn(*leaves, prm, delta, scale)[0]
        )
        return (o * w).sum() + lse.sum()

    g_c = torch.autograd.grad(loss(_copies), leaves)
    g_p = torch.autograd.grad(loss(_periodic), leaves)
    for a, b in zip(g_p, g_c, strict=True):
        torch.testing.assert_close(a, b, rtol=1e-10, atol=1e-10)


def test_pack_tables_layout_and_units():
    pos, cell, q, k, v, prm = _setup(3, n=6)
    inv = torch.linalg.inv(cell)
    shifts = pdr.shift_grid(inv, torch.ones(3, dtype=torch.float64), float(prm[0]))
    valid = torch.ones(6, 6, dtype=torch.bool)
    lB, tb, bb, cnt = pdr.pair_tables(pos, pos, cell, shifts, valid, prm, 0.5)
    assert int(cnt.max()) == 0  # the fold: the band stays empty
    kb = 1
    P = 1
    cellpa = cell.expand(6, 3, 3)[None]
    lb, band, count = pdr.pack_tables(
        pos[None], cellpa, torch.ones(1, 6, 3, dtype=torch.float64), torch.zeros(1, 6, dtype=torch.int32),
        torch.ones(1, 6, dtype=torch.int32), prm, 0.5, kb,
    )  # fmt: skip
    assert lb.shape == (P, 6, 8) and band.shape == (P, 6, 8, kb, 2) and lb.dtype == torch.float32
    torch.testing.assert_close(lb[0, :, :6].double(), lB * pdr.LOG2E, rtol=1e-6, atol=1e-6)
    assert torch.isinf(lb[0, :, 6:]).all() and (lb[0, :, 6:] < 0).all()
    torch.testing.assert_close(band[0, :, :6, :, 0].double(), tb, rtol=1e-6, atol=1e-6)
    assert int(count.max()) == 0 and (band[..., 1] == float("-inf")).all()
