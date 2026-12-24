# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The captured periodic step's wrap (``periodic_tables_glue.prep(wrap=True)``) is the eager ``wrap_positions``: the lattice shift only, so an atom inside the cell comes back bit for bit and an atom outside it within one fp32 rounding of the fp64 shift."""

from __future__ import annotations

import pytest
import torch

from nvalchemi_models.models.chi._geometry.lattice_geom import wrap_positions


def _glue():
    if not torch.cuda.is_available():
        pytest.skip("CUDA only")
    from nvalchemi_models.models.chi._backends.cute.periodic_dense import geometry as PT

    g = PT.load_glue_backend()
    if g is None:
        pytest.skip("the periodic tables glue does not load on this device")
    return g


@pytest.mark.parametrize("tilt", [False, True])
def test_glue_wrap_is_the_lattice_shift(tilt):
    glue = _glue()
    dev = torch.device("cuda")
    gen = torch.Generator().manual_seed(3)
    cell = torch.tensor([[86.4, 0.0, 0.0], [0.0, 21.6, 0.0], [0.0, 0.0, 21.6]], dtype=torch.float64)
    if tilt:
        cell[1, 0], cell[2, 1] = 3.1, -2.2
    n = 512
    frac = torch.rand(n, 3, generator=gen, dtype=torch.float64)
    frac[n // 2 :] += torch.randint(
        -2, 3, (n - n // 2, 3), generator=gen
    ).double()  # half the atoms one or two cells away
    pos = (frac @ cell).float().to(dev)
    c32, pbc = cell.float().to(dev), torch.ones(3, dtype=torch.bool, device=dev)
    sid = torch.zeros(n, dtype=torch.int32, device=dev)
    out = torch.empty(n, 3, device=dev)
    cell_pa, inv_pa = torch.empty(n, 3, 3, device=dev), torch.empty(n, 3, 3, device=dev)
    pbc_pa, am, sid_out = (
        torch.empty(n, 3, device=dev),
        torch.empty(n, dtype=torch.int32, device=dev),
        torch.empty(n, dtype=torch.int32, device=dev),
    )
    glue.prep(
        pos, c32, pbc.view(torch.uint8), sid, out, cell_pa, inv_pa, pbc_pa, am, sid_out, wrap=True
    )
    ref = wrap_positions(pos, c32, pbc)
    inside = (ref == pos).all(-1)
    assert inside[: n // 2].all()  # the eager wrap leaves the in-cell half alone
    assert torch.equal(out[inside], pos[inside])  # bit for bit
    ulp = torch.finfo(torch.float32).eps * c32.abs().sum(0).max()
    assert float((out - ref).abs().max()) <= 2 * float(ulp)
