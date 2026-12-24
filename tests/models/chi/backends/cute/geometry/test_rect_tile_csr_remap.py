# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The row-block permutation of ``tile_csr.rect_tile_csr_native`` (CPU emulation: the torch builder on the permuted columns stands in for the CuTe kernel): the un-permuted, re-sorted CSR is bitwise the torch builder's CSR of the original layout for row blocks starting at ``row_start > 0``."""

from __future__ import annotations

import pytest
import torch

from nvalchemi_models.models.chi._backends.cute.geometry.tile_csr import _unpermute_cols
from nvalchemi_models.models.chi._backends.cute.periodic_dense.step import local_rect_tile_csr


@pytest.mark.parametrize("nc,rs", [(1000, 128), (4096, 256), (20480, 128), (4096, 128)])
@pytest.mark.parametrize("cutoff,live", [(3.0, 1.0), (6.0, 0.05), (3.0, 0.3)])
def test_permuted_rows_unpermute_to_the_torch_csr(nc, rs, cutoff, live):
    g = torch.Generator().manual_seed(nc + rs)
    nr = min(((nc - rs) // 2 // 128) * 128, 65536)
    pos = torch.rand(nc, 3, generator=g) * 40.0
    am = torch.rand(nc, generator=g) > 0.05
    sid = torch.where(
        am, torch.zeros(nc, dtype=torch.int32), torch.full((nc,), -1, dtype=torch.int32)
    )
    dl = (torch.rand(nc, generator=g) < live).to(torch.int32)
    ref_rp, ref_cols = local_rect_tile_csr(pos, am, sid, dl, cutoff, nr, row_start=rs)
    perm = torch.cat([torch.arange(rs, rs + nr), torch.arange(0, rs), torch.arange(rs + nr, nc)])
    rp, cols = local_rect_tile_csr(
        pos[perm], am[perm], sid[perm], dl[perm], cutoff, nr, row_start=0
    )  # the kernel's stand-in
    tr, tc = -(-nr // 128), -(-nc // 128)
    out = _unpermute_cols(rp[0], cols[0], tr, tc, nr // 128, rs // 128)
    assert torch.equal(rp, ref_rp)
    assert torch.equal(out[None], ref_cols)
