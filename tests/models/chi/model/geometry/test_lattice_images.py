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

"""Lattice-invariant pair geometry (``list_images``)."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from nvalchemi_models.models.chi._geometry.list_images import (
    LatticeOverflowError,
    lattice_neighbors,
)

_DEV = "cuda" if torch.cuda.is_available() else "cpu"

# Triclinic and small enough that several images land inside a 6 A cutoff, which
# is the regime the whole design is about: a near-cubic 12 A box would put every
# pair at one image and every test below would pass vacuously.
_CELL = torch.tensor([[3.4, 0.0, 0.0], [0.3, 3.9, 0.0], [0.1, 0.4, 4.2]], dtype=torch.float64)
_RC = 6.0
_CAP = 512


def _row_columns(col, dist):
    """Each row's live column ids, sorted: the per-row column multiset of the image list."""
    return torch.sort(torch.where(dist < _RC, col, torch.iinfo(col.dtype).max), dim=-1).values


def _system(n_atoms=6, *, periodic=True, seed=0, device=_DEV, dtype=torch.float64):
    g = torch.Generator().manual_seed(seed)
    pos = (torch.rand(1, n_atoms, 3, generator=g, dtype=torch.float64) * 3.5).to(dtype)
    cell = (_CELL if periodic else torch.eye(3, dtype=torch.float64)).to(dtype)
    cell = cell.expand(1, n_atoms, 3, 3).contiguous()
    pbc = torch.full((1, n_atoms, 3), 1.0 if periodic else 0.0, dtype=dtype)
    amask = torch.ones(1, n_atoms, dtype=torch.int32)
    sid = torch.zeros(1, n_atoms, dtype=torch.int32)
    inv = torch.linalg.inv(cell)
    return [t.to(device) for t in (pos, cell, inv, pbc, amask, sid)]


def _env(d, cutoff=_RC, alpha=3.0, beta=9.0):
    """A converged disp-envelope shape: (1 - x^alpha)^beta, C^2 at x = 1."""
    x = (d / cutoff).clamp(max=1.0)
    return torch.where(d < cutoff, (1.0 - x.pow(alpha)).clamp(min=0).pow(beta), torch.zeros_like(d))


def _moments(args):
    """(occ, V) -- the l=0 and l=1 aggregates layer 0 actually consumes."""
    disp, dist, _ = lattice_neighbors(*args, capacity=_CAP, cutoff=_RC)
    w = _env(dist)
    return w.sum(-1), (disp * w.unsqueeze(-1)).sum(-2)


def test_lattice_translation_is_exactly_a_noop():
    """r_j -> r_j + T permutes the image set, so every aggregate is invariant.

    Structural, not approximate: this is the property the minimum-image form also
    has, and is NOT what was broken. It is here so a future change cannot buy
    smoothness by giving this up. The permutation is asserted exactly (every row
    keeps the same columns); the aggregates agree to the compute dtype's rounding,
    because ``fl(r_j + T)`` is not exactly ``r_j + T``.
    """
    args = _system(6)
    _, dist0, col0 = lattice_neighbors(*args, capacity=_CAP, cutoff=_RC)
    occ0, v0 = _moments(args)
    for shift in (_CELL[0], -_CELL[1], 2 * _CELL[2] + _CELL[0]):
        moved = list(args)
        moved[0] = args[0].clone()
        moved[0][0, 3] += shift.to(args[0])
        _, dist1, col1 = lattice_neighbors(*moved, capacity=_CAP, cutoff=_RC)
        assert torch.equal(_row_columns(col0, dist0), _row_columns(col1, dist1))
        occ1, v1 = _moments(moved)
        torch.testing.assert_close(occ0, occ1)
        torch.testing.assert_close(v0, v1)


def test_non_periodic_is_bit_identical_to_min_image():
    """pbc=False => one image per pair => the minimum-image geometry.

    This is what makes the change safe to land on a checkpoint trained on
    molecules: every OMol / OPoly sample keeps its geometry. Compared against the torch min-image reference
    (``preprocess._pairwise_disp_dist_dense``): the same pairs, the displacement and distance to the dtype's rounding.
    """
    from nvalchemi_models.models.chi._geometry.preprocess import (
        _pairwise_disp_dist_dense,
    )

    pos, cell, inv, pbc, amask, sid = _system(9, periodic=False)
    disp, dist, col = lattice_neighbors(pos, cell, inv, pbc, amask, sid, capacity=_CAP, cutoff=_RC)
    ref_dist, ref_disp = _pairwise_disp_dist_dense(pos, cell, inv, pbc, amask.bool(), sid)

    n = pos.shape[1]
    # The list holds exactly the in-cutoff pairs; scatter it back to dense (N, N)
    # so it can be compared against the min-image block position by position.
    keep = dist < _RC
    dense_dist = torch.full_like(ref_dist, float("inf"))
    dense_disp = torch.zeros_like(ref_disp)
    for i in range(n):
        for k in range(int(keep[0, i].sum())):
            j = int(col[0, i, k])
            dense_dist[0, i, j] = dist[0, i, k]
            dense_disp[0, i, j] = disp[0, i, k]
    inside = ref_dist < _RC
    assert int(keep.sum()) == int(inside.sum())  # one image per in-cutoff pair, no more
    torch.testing.assert_close(dense_dist[inside], ref_dist[inside])
    torch.testing.assert_close(dense_disp[inside], ref_disp[inside])


def _max_jump(fn, nstep):
    """max |d(aggregate)| along a full traverse of lattice vector a1."""
    args = _system(6)
    base = args[0].clone()
    prev, worst = None, 0.0
    for t in np.linspace(0.0, 1.0, nstep + 1):
        moved = list(args)
        moved[0] = base.clone()
        moved[0][0, 2] = base[0, 2] + float(t) * _CELL[0].to(base)
        cur = fn(moved)
        if prev is not None:
            worst = max(worst, float((cur - prev).abs().max()))
        prev = cur
    return worst


def test_lattice_sum_is_smooth_and_min_image_is_not():
    """The step-refinement discriminator; see the module docstring.

    Halving ``h`` must halve a smooth function's ``max |dE|`` and leave a
    discontinuity's alone. Asserted as a RATIO so the test does not encode the
    absolute scale of an arbitrary test system. fp64 torch references on both sides (the image list's and the
    min-image one, ``preprocess._pairwise_disp_dist_dense``).
    """
    from nvalchemi_models.models.chi._geometry.preprocess import (
        _pairwise_disp_dist_dense,
    )

    def lattice_l1(a):
        return _moments(a)[1]

    def min_image_l1(a):
        pos, cell, inv, pbc, amask, sid = a
        dist, disp = _pairwise_disp_dist_dense(pos, cell, inv, pbc, amask.bool(), sid)
        same = (sid[:, None, :] == sid[:, :, None]).to(dist.dtype)
        return (disp * (_env(dist) * same).unsqueeze(-1)).sum(-2)

    coarse, fine = 600, 2400  # 4x refinement
    lat = _max_jump(lattice_l1, coarse) / _max_jump(lattice_l1, fine)
    mim = _max_jump(min_image_l1, coarse) / _max_jump(min_image_l1, fine)

    # Smooth: max|delta| falls with h, so the ratio tracks the 4x refinement.
    assert 3.0 < lat < 5.0, (
        f"lattice sum does not scale with the step (ratio {lat:.2f}, expected ~4)"
    )
    # Discontinuous: the jump is the same size at any h, so the ratio is ~1.
    assert mim < 1.5, f"minimum-image path unexpectedly smooth (ratio {mim:.2f}, expected ~1)"


def test_capacity_overflow_raises_rather_than_truncating():
    """A dropped in-cutoff image IS the discontinuity this module removes.

    So overflow is a hard failure with the required capacity in the message, not
    a warning and not a silent truncation -- there is no useful degraded mode.
    """
    args = _system(8)
    with pytest.raises(LatticeOverflowError, match="lattice_max_neighbors"):
        lattice_neighbors(*args, capacity=8, cutoff=_RC)


def test_padding_and_cross_sample_pairs_are_never_enumerated():
    """The list is its own mask: no padding or cross-sample entry can enter it."""
    pos, cell, inv, pbc, amask, sid = _system(10)
    amask = amask.clone()
    sid = sid.clone()
    sid[0, :4] = 0
    sid[0, 4:8] = 1  # a second sample in the same pack
    amask[0, 8:] = 0  # ... and two padding slots
    sid[0, 8:] = -1

    disp, dist, col = lattice_neighbors(pos, cell, inv, pbc, amask, sid, capacity=_CAP, cutoff=_RC)
    live = dist < _RC
    for i in range(10):
        cols = col[0, i][live[0, i]]
        if not bool(amask[0, i]):
            assert cols.numel() == 0, f"padding row {i} has neighbours"
            continue
        assert torch.equal(sid[0, cols], sid[0, i].expand_as(cols)), (
            f"row {i} crossed a sample boundary"
        )


def test_deferred_overflow_check_is_synchronous_on_cpu():
    """``deferred_overflow=True`` only defers on CUDA; CPU tensors keep the immediate raise."""
    args = _system(8, device="cpu")
    with pytest.raises(LatticeOverflowError, match="lattice_max_neighbors"):
        lattice_neighbors(*args, capacity=8, cutoff=_RC, deferred_overflow=True)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_deferred_overflow_check_raises_a_step_late_on_cuda():
    from nvalchemi_models.models.chi._geometry.list_images import (
        flush_deferred_overflow_check,
    )

    args = _system(8)
    capacity = width = 8
    roomy = lattice_neighbors(*args, capacity=_CAP, cutoff=_RC)
    flush_deferred_overflow_check()
    # The overflowing call itself returns (the first C images of each overflowing row)...
    out = lattice_neighbors(*args, capacity=capacity, cutoff=_RC, deferred_overflow=True)
    assert out[1].shape[-1] == width
    for got, full in zip(out, roomy, strict=True):
        assert torch.equal(got, full[:, :, :width])
    # ...and the check surfaces on the next poll (here: the explicit flush).
    with pytest.raises(LatticeOverflowError, match="deferred check"):
        flush_deferred_overflow_check()
    # A roomy list leaves nothing pending.
    lattice_neighbors(*args, capacity=512, cutoff=_RC, deferred_overflow=True)
    flush_deferred_overflow_check()
