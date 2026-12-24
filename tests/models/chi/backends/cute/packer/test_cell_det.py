# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""The closed-form cell determinant (``nvalchemi_models.models.chi._geometry.cell.det3`` / ``nonsingular``) that replaced ``torch.linalg.det`` in the singular-cell check of ``regularize_cell`` (datapath + calculator) and the release packer's batched ``regularize_cells``: the same accept / reject as the LU determinant on regular, handed, degenerate and near-degenerate cells, and the same regularised cells."""

import pytest
import torch

from nvalchemi_models.models.chi._geometry.cell import (
    SINGULAR_CELL_DET,
    det3,
    inv3,
    nonsingular,
    regularize_cell,
)


def _cells() -> torch.Tensor:
    g = torch.Generator().manual_seed(0)
    out = [
        torch.eye(3) * 5.43,
        torch.tensor([[3.0, 0.0, 0.0], [1.5, 2.6, 0.0], [0.4, 0.7, 4.9]]),  # triclinic
        torch.tensor([[0.0, 4.0, 0.0], [4.0, 0.0, 0.0], [0.0, 0.0, 4.0]]),  # left-handed (det < 0)
        torch.zeros(3, 3),  # a molecule's cell
        torch.tensor([[5.0, 0.0, 0.0], [5.0, 0.0, 0.0], [0.0, 0.0, 5.0]]),  # two equal rows
        torch.tensor(
            [[10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 0.0]]
        ),  # a slab with a zero third vector
    ]
    # near-degenerate, either side of the 1e-6 threshold (none AT it)
    out.extend(
        torch.diag(torch.tensor([10.0, 10.0, vol / 100.0]))
        for vol in (1e-2, 1e-4, 1e-5, 1e-7, 1e-9)
    )
    out += [torch.randn(3, 3, generator=g) * 4.0 for _ in range(20)]
    return torch.stack(out)


def test_det3_matches_the_lu_determinant():
    c = _cells()
    torch.testing.assert_close(
        det3(c.double()), torch.linalg.det(c.double()), rtol=1e-12, atol=1e-12
    )
    torch.testing.assert_close(det3(c), torch.linalg.det(c), rtol=1e-5, atol=1e-6)


def test_nonsingular_gives_the_same_accept_reject_as_before():
    c = _cells()
    old = torch.linalg.det(c).abs() >= SINGULAR_CELL_DET
    assert torch.equal(nonsingular(c), old)
    assert old.any() and (~old).any()  # both outcomes exercised


@pytest.mark.parametrize("i", range(len(_cells())))
def test_regularize_cell_unchanged(i):
    cell = _cells()[i]
    for pbc in (
        torch.tensor([True, True, True]),
        torch.tensor([True, True, False]),
        torch.tensor([False, False, False]),
    ):
        got = regularize_cell(cell, pbc)
        c32 = cell.reshape(1, 3, 3).float()
        p = pbc.reshape(1, 3).clone()
        if torch.linalg.det(c32).abs() < 1e-6:  # the previous rule, inline
            p = torch.zeros(1, 3, dtype=torch.bool)
        m = p.float().view(1, 3, 1)
        want = (c32 * m + torch.eye(3).unsqueeze(0) * 300.0 * (1.0 - m), p)
        assert torch.equal(got[0], want[0]) and torch.equal(got[1], want[1])


def test_batched_regularize_cells_matches_the_single_rule():
    from nvalchemi_models.models.chi._serving.packer import regularize_cells

    c = _cells()
    pbc = torch.ones(len(c), 3, dtype=torch.bool)
    cells, pbcs = regularize_cells(c, pbc)
    for k in range(len(c)):
        one = regularize_cell(c[k], pbc[k])
        assert torch.equal(cells[k], one[0][0]) and torch.equal(pbcs[k], one[1][0])


def test_inv3_matches_linalg_inv_on_nonsingular_cells():
    c = _cells().double()
    ok = det3(c).abs() > 1e-9
    torch.testing.assert_close(inv3(c[ok]), torch.linalg.inv(c[ok]), rtol=1e-9, atol=1e-9)


def test_unit_coords_match_the_lu_version():
    """spatial_sort._unit_coords (det3 / inv3 now) equals the linalg.det / linalg.inv version to fp64 rounding."""
    from nvalchemi_models.models.chi._backends.cute import spatial_sort as S

    g = torch.Generator().manual_seed(1)
    cells = _cells()[[0, 1, 2, 3, 6]]
    system = torch.repeat_interleave(torch.arange(len(cells)), 40)
    pos = torch.rand(len(system), 3, generator=g) * 8.0
    pbc = torch.tensor([[True, True, True]] * 3 + [[False, False, False], [True, True, False]])
    got = S._unit_coords(pos, system, cells, pbc)
    c = cells.double()
    det = torch.linalg.det(c)
    safe = torch.where(
        (det.abs() > 1e-9).view(-1, 1, 1), c, torch.eye(3, dtype=c.dtype).expand(len(c), 3, 3)
    )
    frac = torch.einsum("ni,nij->nj", pos.double(), torch.linalg.inv(safe)[system])
    frac = frac - torch.floor(frac)
    use = pbc[system] & (det.abs() > 1e-9)[system].view(-1, 1)
    sel = (
        use & (frac > 1e-9) & (frac < 1 - 1e-9)
    )  # away from the wrap seam, where rounding may flip floor()
    assert sel.any()
    torch.testing.assert_close(got[sel], frac[sel], rtol=0, atol=1e-12)
