# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``lattice_pair_images(row_range=)`` with a grad-carrying ``pos``: a row window's differentiable rebuild equals the rows of the full rebuild, values and position gradients alike."""

from __future__ import annotations

import torch

from nvalchemi_models.models.chi._geometry.preprocess import (
    _regularize_cell_and_pbc,
    lattice_pair_images,
)


def _system(P=1, N=96, seed=0):
    g = torch.Generator().manual_seed(seed)
    pos = (torch.rand(P, N, 3, generator=g) * 8.0).requires_grad_(True)
    cell = (torch.eye(3) * 8.0).expand(P, 3, 3).contiguous()
    pbc = torch.ones(P, 3, dtype=torch.bool)
    amask = torch.ones(P, N, dtype=torch.bool)
    amask[:, N - 4 :] = False
    sid = torch.zeros(P, N, dtype=torch.long)
    sid[:, N - 4 :] = -1
    return pos, cell, pbc, amask, sid


def test_owned_rows_match_full_rebuild():
    pos, cell, pbc, amask, sid = _system()
    rc = _regularize_cell_and_pbc(cell, pbc)
    kw = {
        "atom_mask": amask,
        "sample_id": sid,
        "regularized_cell_pbc": rc,
        "capacity": 128,
        "cutoff": 3.0,
    }
    full = lattice_pair_images(pos, **kw)
    r0, nr = 32, 40
    rows = lattice_pair_images(pos, **kw, row_range=(r0, nr))
    for a, b in zip(full, rows):
        assert torch.equal(a[:, r0 : r0 + nr].detach(), b.detach())
    assert rows[0].requires_grad and rows[1].requires_grad
    w = torch.randn_like(full[0])
    (g_full,) = torch.autograd.grad((w[:, r0 : r0 + nr] * rows[0]).sum(), pos)
    (g_ref,) = torch.autograd.grad(
        (w * full[0]).sum()
        - (w[:, :r0] * full[0][:, :r0]).sum()
        - (w[:, r0 + nr :] * full[0][:, r0 + nr :]).sum(),
        pos,
    )
    assert torch.allclose(g_full, g_ref, atol=1e-6), (g_full - g_ref).abs().max()
