# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``lattice_neighbors(row_range=)``: a row window's image list equals the full build's rows."""

from __future__ import annotations

import pytest
import torch

from nvalchemi_models.models.chi._geometry.list_images import lattice_neighbors


def _pack(P, N, device, seed=0):
    g = torch.Generator().manual_seed(seed)
    cell = torch.eye(3) * 9.0
    pos = (torch.rand(P, N, 3, generator=g) * 9.0).to(device)
    cell_pa = cell.expand(P, N, 3, 3).contiguous().to(device)
    inv_pa = torch.linalg.inv(cell).expand(P, N, 3, 3).contiguous().to(device)
    pbc = torch.ones(P, N, 3, device=device)
    amask = torch.ones(P, N, dtype=torch.int32, device=device)
    amask[:, N - 3 :] = 0
    sid = torch.zeros(P, N, dtype=torch.int32, device=device)
    sid[:, N // 2 :] = 1
    sid[:, N - 3 :] = -1
    return pos, cell_pa, inv_pa, pbc, amask, sid


@pytest.mark.parametrize("row0,n_rows", [(0, 40), (16, 48), (96, 32), (0, 128)])
def test_row_range_matches_full(row0, n_rows):
    """Two packs; row0 = 16 / 96 is not a multiple of 128."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    P, N, C = 2, 128, 256
    args = _pack(P, N, device)
    full = lattice_neighbors(*args, capacity=C, cutoff=4.0)
    rows = lattice_neighbors(*args, capacity=C, cutoff=4.0, row_range=(row0, n_rows))
    assert tuple(rows[1].shape) == (P, n_rows, C)
    for a, b in zip(full, rows):
        assert torch.equal(a[:, row0 : row0 + n_rows], b)
    # the rows' columns are GLOBAL atom indices and the self image sits at row0 + r
    live = rows[1] < 8.0
    assert int(rows[2][live].max()) < N
    r = torch.arange(n_rows, device=device)
    self_slot = (rows[1] == 0) & (rows[2] == (row0 + r)[None, :, None])
    real = args[4][:, row0 : row0 + n_rows] == 1
    assert bool(self_slot.any(-1)[real].all())


def test_row_range_bounds():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args = _pack(1, 64, device)
    with pytest.raises(ValueError):
        lattice_neighbors(*args, capacity=64, cutoff=3.0, row_range=(32, 64))
