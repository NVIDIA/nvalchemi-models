# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``tile_csr.rect_tile_csr_native_blocked``: the (row block) x (column chunk) cut of one installed-kernel problem that is beyond the kernel's bound."""

from __future__ import annotations

import pytest
import torch

from nvalchemi_models.models.chi._backends.cute.geometry import tile_csr
from nvalchemi_models.models.chi._backends.cute.geometry.tile_csr import (
    rect_tile_csr_native_blocked,
)
from nvalchemi_models.models.chi._backends.cute.periodic_dense.step import local_rect_tile_csr


def _torch_launch(pos, amask, sid, dense_live, cutoff, n_rows, row_start=0, tile=128):
    return local_rect_tile_csr(pos, amask.bool(), sid, dense_live, cutoff, n_rows, tile, row_start)


def _inputs(nc, seed, live=0.5):
    g = torch.Generator().manual_seed(seed)
    pos = torch.rand(nc, 3, generator=g) * 30.0
    am = torch.rand(nc, generator=g) > 0.05
    sid = torch.where(
        am, torch.zeros(nc, dtype=torch.int32), torch.full((nc,), -1, dtype=torch.int32)
    )
    dl = (torch.rand(nc, generator=g) < live).to(torch.int32)
    return pos, am, sid, dl


@pytest.mark.parametrize(
    "nc,nr,rs",
    [(1000, 1000, 0), (1000, 333, 0), (2600, 900, 0), (2600, 1024, 256), (3328, 2048, 128)],
)
@pytest.mark.parametrize("max_tc,max_entries", [(6, 1 << 28), (9, 30), (4, 1 << 28)])
@pytest.mark.parametrize("cutoff", [2.5, 5.0])
def test_blocked_merge_is_the_torch_csr(nc, nr, rs, max_tc, max_entries, cutoff):
    pos, am, sid, dl = _inputs(nc, nc + nr + rs)
    ref_rp, ref_cols = local_rect_tile_csr(pos, am, sid, dl, cutoff, nr, row_start=rs)
    out = rect_tile_csr_native_blocked(
        pos, am, sid, dl, cutoff, nr, rs, 128, max_tc, max_entries, _launch=_torch_launch
    )
    assert out is not None
    assert torch.equal(out[0], ref_rp) and torch.equal(out[1], ref_cols)


def _rect_kernel_loads() -> bool:
    return torch.cuda.is_available() and tile_csr.load_tile_csr_rect_backend() is not None


@pytest.mark.cuda
@pytest.mark.exact_capability(10, 3)
@pytest.mark.skipif(
    not _rect_kernel_loads(),
    reason="needs a GPU whose rect tile-CSR kernel loads (B300 / H100 / A100)",
)
@pytest.mark.parametrize("nc,nr", [(604_800, 604_800), (1_200_000, 300_032)])
def test_native_beyond_the_kernel_bound(nc, nr, monkeypatch):
    """TC = ceil(nc / 128) > 4096: the single launch is out of bound; the blocked cut engages the installed kernel (strict: a fallback raises) and equals the torch builder."""
    monkeypatch.setattr(
        "nvalchemi_models.models.chi._backends.cute.planning.route_report.FORCE_STRICT", True
    )
    g = torch.Generator().manual_seed(3)
    box = (nc / 0.1) ** (1 / 3)  # ~0.1 atoms / A^3 (water-like density)
    dev = torch.device("cuda")
    pos = (torch.rand(nc, 3, generator=g) * box).to(dev)
    am = torch.ones(nc, dtype=torch.bool, device=dev)
    sid = torch.zeros(nc, dtype=torch.int32, device=dev)
    dl = torch.ones(nc, dtype=torch.int32, device=dev)
    # sort along x so tiles are spatially compact (the builder's real inputs are Morton ordered)
    order = pos[:, 0].argsort()
    pos, am, sid, dl = pos[order], am[order], sid[order], dl[order]
    got = local_rect_tile_csr(
        pos, am, sid, dl, 6.0, nr
    )  # strict: raises when the native kernel does not take it
    tile_csr._force_mode("torch")
    try:
        ref = local_rect_tile_csr(pos, am, sid, dl, 6.0, nr)
    finally:
        tile_csr._force_mode(None)
    # the entries bitwise; the WIDTHS differ by contract (the kernel's TR * TC, the torch row-block builder's compact width beyond
    # RECT_TCSR_BLOCK_ENTRIES), and both pad with -1
    tot = int(ref[0][0, -1])
    assert torch.equal(got[0], ref[0]) and torch.equal(got[1][:, :tot], ref[1][:, :tot])
    assert bool((got[1][:, tot:] == -1).all()) and bool((ref[1][:, tot:] == -1).all())
