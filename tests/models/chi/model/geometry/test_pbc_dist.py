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

"""Correctness of the PBC minimum-image pairwise distance / displacement: forward parity vs an independent 27-image reference, padding / cross-sample masking, and gradcheck / gradgradcheck w.r.t."""

from __future__ import annotations

import pytest
import torch

from nvalchemi_models.models.chi._geometry.preprocess import (
    _pairwise_disp_dist_dense,
)


def image_offsets(dtype, device):
    """The 27 shifts ``{-1, 0, 1}^3``, n0-major."""
    rng = torch.arange(-1, 2, dtype=dtype, device=device)
    return torch.stack(torch.meshgrid(rng, rng, rng, indexing="ij"), dim=-1).reshape(-1, 3)


def fused_pbc_disp_dist(pos, cell, inv, pbc, amask, sid):
    """``(dist, disp)`` of the model's min-image geometry on per-atom tables."""
    return _pairwise_disp_dist_dense(pos, cell, inv, pbc, amask.bool(), sid)


_DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def _ref_dense(pos, cell, inv, pbc_pa, offsets, amask, sid):
    """Dense 27-image min-image reference (the original pairwise_disp_dist math).

    ``disp[i, j]`` is the displacement **to** row atom ``i`` **from** column
    atom ``j`` — the convention the model's geometry (and the image list) emits, so that the neighbour sum
    runs along the contiguous axis.
    """
    disp_raw = pos[:, :, None, :] - pos[:, None, :, :]
    frac = torch.einsum("bijd,bidk->bijk", disp_raw, inv)
    fw = frac - torch.round(frac) * pbc_pa[:, :, None, :]
    base = torch.einsum("bijk,bikd->bijd", fw, cell)
    pbc_off = offsets[None, None, :, :] * pbc_pa[:, :, None, :]  # (P,N,27,3)
    shift = torch.einsum("bisk,bikd->bisd", pbc_off, cell)  # (P,N,27,3)
    disp_all = base.unsqueeze(3) + shift.unsqueeze(2)  # (P,N,N,27,3)
    d2 = disp_all.square().sum(-1)  # (P,N,N,27)
    midx = d2.argmin(-1)
    disp = torch.gather(disp_all, 3, midx[..., None, None].expand(-1, -1, -1, 1, 3)).squeeze(3)
    sq = torch.gather(d2, -1, midx[..., None]).squeeze(-1)
    dist = sq.clamp_min(1e-12).sqrt()
    dist = torch.where(sq <= 1e-12, torch.zeros_like(dist), dist)
    valid = (
        (amask[:, None, :].bool() & amask[:, :, None].bool())
        & (sid[:, :, None] == sid[:, None, :])
        & (sid[:, :, None] >= 0)
    )
    return dist * valid.to(dist.dtype), disp * valid.unsqueeze(-1).to(disp.dtype)


def _make(P, N, *, dtype, device, pbc_on, seed=0, box=4.0):
    g = torch.Generator().manual_seed(seed)
    pos = (box * torch.rand(P, N, 3, generator=g, dtype=torch.float64)).to(
        dtype=dtype, device=device
    )
    base_cell = box * torch.eye(3, dtype=torch.float64) + 0.3 * torch.randn(
        3, 3, generator=g, dtype=torch.float64
    )
    cell = base_cell.to(dtype=dtype, device=device).expand(P, N, 3, 3).contiguous()
    pbc = torch.full((P, N, 3), 1.0 if pbc_on else 0.0, dtype=dtype, device=device)
    amask = torch.ones(P, N, dtype=torch.int32, device=device)
    sid = torch.zeros(P, N, dtype=torch.int32, device=device)
    return pos, cell, pbc, amask, sid


@pytest.mark.parametrize("device", _DEVICES)
def test_non_contiguous_inputs_match_reference(device):
    """Strided inputs give the contiguous result (a permuted view keeps the values and changes only the layout)."""
    from types import SimpleNamespace

    from nvalchemi_models.models.chi._geometry.preprocess import (
        pairwise_disp_dist,
    )

    torch.manual_seed(0)
    P, N = 2, 12
    pos = torch.randn(P, N, 3, device=device) * 2.0
    cell = torch.eye(3, device=device).expand(P, 3, 3).contiguous() * 12.0
    data = SimpleNamespace(
        pos=pos, cell=cell, pbc=torch.ones(P, 3, dtype=torch.bool, device=device)
    )
    amask = torch.ones(P, N, dtype=torch.bool, device=device)
    sid = torch.zeros(P, N, dtype=torch.long, device=device)
    ref_dist, ref_disp = pairwise_disp_dist(data, atom_mask=amask, sample_id=sid)

    # Same values, strided layout.
    pos_nc = pos.transpose(0, 1).contiguous().transpose(0, 1)
    assert not pos_nc.is_contiguous(), "test lost its non-contiguity"
    torch.testing.assert_close(pos_nc, pos, rtol=0, atol=0)
    data_nc = SimpleNamespace(pos=pos_nc, cell=cell, pbc=data.pbc)
    got_dist, got_disp = pairwise_disp_dist(data_nc, atom_mask=amask, sample_id=sid)
    torch.testing.assert_close(got_dist, ref_dist, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(got_disp, ref_disp, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("pbc_on", [True, False])
def test_forward_parity(device, pbc_on):
    pos, cell, pbc, amask, sid = _make(2, 7, dtype=torch.float32, device=device, pbc_on=pbc_on)
    inv = torch.linalg.inv(cell)
    off = image_offsets(pos.dtype, pos.device)
    dist, disp = fused_pbc_disp_dist(pos, cell, inv, pbc, amask, sid)
    rdist, rdisp = _ref_dense(pos, cell, inv, pbc, off, amask, sid)
    torch.testing.assert_close(dist, rdist, rtol=2e-4, atol=2e-5)
    torch.testing.assert_close(disp, rdisp, rtol=2e-4, atol=2e-5)


@pytest.mark.parametrize("device", _DEVICES)
def test_gradcheck_pos_and_cell(device):
    pos, cell, pbc, amask, sid = _make(
        1, 5, dtype=torch.float64, device=device, pbc_on=True, seed=2
    )
    pos = pos.requires_grad_(True)
    cell = cell.requires_grad_(True)

    def fn(p, c):
        return fused_pbc_disp_dist(p, c, torch.linalg.inv(c), pbc, amask, sid)

    assert torch.autograd.gradcheck(fn, (pos, cell), atol=1e-5, rtol=1e-3)


@pytest.mark.parametrize("device", _DEVICES)
def test_gradgradcheck_pos_and_cell(device):
    pos, cell, pbc, amask, sid = _make(
        1, 5, dtype=torch.float64, device=device, pbc_on=True, seed=3
    )
    pos = pos.requires_grad_(True)
    cell = cell.requires_grad_(True)

    def fn(p, c):
        return fused_pbc_disp_dist(p, c, torch.linalg.inv(c), pbc, amask, sid)

    assert torch.autograd.gradgradcheck(fn, (pos, cell), atol=1e-4, rtol=1e-3)


@pytest.mark.parametrize("device", _DEVICES)
def test_masks_padding_and_cross_sample_pairs(device):
    """Invalid pairs (padding, cross-sample) must be exactly zero."""
    P, N = 2, 8
    pos, cell, pbc, amask, sid = _make(
        P, N, dtype=torch.float32, device=device, pbc_on=True, seed=5
    )
    sid[:, N // 2 :] = 1  # second half is a different sample
    amask[:, -1] = 0  # last atom is padding
    sid[:, -1] = -1

    dist, disp = fused_pbc_disp_dist(pos, cell, torch.linalg.inv(cell), pbc, amask, sid)
    valid = (
        (amask[:, None, :].bool() & amask[:, :, None].bool())
        & (sid[:, :, None] == sid[:, None, :])
        & (sid[:, :, None] >= 0)
    )
    assert (dist[~valid] == 0).all()
    assert (disp[~valid] == 0).all()
    rdist, rdisp = _ref_dense(
        pos, cell, torch.linalg.inv(cell), pbc, image_offsets(pos.dtype, pos.device), amask, sid
    )
    torch.testing.assert_close(dist, rdist, rtol=2e-4, atol=2e-5)
    torch.testing.assert_close(disp, rdisp, rtol=2e-4, atol=2e-5)
