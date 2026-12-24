# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A list capacity C >= 512 in a DENSE periodic box (N 2048, cutoff 12 A, ~690 neighbours; the list_images nbl route): the release list builder (``periodic_dense_step.image_lists``, the call every periodic dense path makes, incl."""

from __future__ import annotations

import pytest
import torch

EPS = 4e-6  # A: ~2 fp32 ulp of 12 A (the tie-break band) with margin


def _native():
    if not torch.cuda.is_available():
        return False
    from nvalchemi_models.models.chi._kernels._operations import kernel_usable

    return kernel_usable("list_images")  # gated on Blackwell and H100 / A100 (registry)


@pytest.mark.skipif(
    not _native(), reason="the native list_images builder does not load on this device"
)
def test_dense_periodic_list_at_c1024_matches_the_reference_up_to_the_cutoff_boundary():
    from nvalchemi_models.models.chi._backends.cute.embedding.torch_stages import (
        cell_geometry_reference,
        lattice_neighbors_reference,
    )
    from nvalchemi_models.models.chi._backends.cute.periodic_dense.step import image_lists

    dev = torch.device("cuda")
    n, cutoff, cap = 2048, 12.0, 1024
    g = torch.Generator().manual_seed(0)
    box = 27.8  # ~0.095 atoms / A^3: ~690 neighbours inside 12 A
    pos = (torch.rand(n, 3, generator=g) * box).to(dev)
    cell = (torch.eye(3) * box).to(dev)
    pbc = torch.ones(3, dtype=torch.bool, device=dev)
    sid = torch.zeros(n, dtype=torch.int32, device=dev)
    _, _, cell_pa, inv_pa, pbc_pa = cell_geometry_reference(cell[None], pbc[None], sid[None])
    cell_pa, inv_pa, pbc_pa = (
        cell_pa[0].contiguous(),
        inv_pa[0].contiguous(),
        pbc_pa[0].contiguous(),
    )
    am = torch.ones(n, dtype=torch.int32, device=dev)
    nd, ndist, ncol, cnt = image_lists(
        pos, cell_pa, inv_pa, pbc_pa, am, sid, cutoff, cap, 0, n, True
    )
    rd, rdist, rcol, rcnt = lattice_neighbors_reference(
        pos[None],
        cell_pa[None],
        inv_pa[None],
        pbc_pa[None],
        am[None].float(),
        sid[None],
        cap,
        cutoff,
    )
    assert (
        int(rcnt.max()) > 512 and int(rcnt.max()) <= cap
    )  # the dense regime (C >= 512), inside the capacity
    slot = torch.arange(cap, device=dev)[None, :]

    def inner(
        dist, count
    ):  # the pairs strictly inside the boundary band, sorted per row (others -> +inf)
        keep = (slot < count[:, None]) & (dist < cutoff - EPS)
        return torch.sort(
            torch.where(keep, dist, torch.full_like(dist, float("inf"))), dim=1
        ).values, keep.sum(1)

    got, n_got = inner(ndist, cnt)
    ref, n_ref = inner(rdist[0], rcnt[0])
    assert torch.equal(n_got.cpu(), n_ref.cpu())
    live = torch.isfinite(ref)
    assert torch.equal(torch.isfinite(got), live)
    torch.testing.assert_close(got[live], ref[live], rtol=0, atol=1e-4)
    assert (
        int((cnt - rcnt[0]).abs().max()) <= 2
    )  # whole-list counts differ by at most the boundary pairs
