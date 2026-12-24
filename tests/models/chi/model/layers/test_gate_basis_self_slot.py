# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The torch gate basis detaches the image direction where it is undefined (the kernel contract): the self slot (disp = 0) and the padding / dead slots."""

from __future__ import annotations

import torch

import nvalchemi_models.models.chi._layers.attention.features as la
from tests.models.chi.conftest import make_tiny_atomistics
from tests.models.chi.model._lattice_fixtures import _lattice_cfg


def _case():
    torch.manual_seed(0)
    model = (
        make_tiny_atomistics(**_lattice_cfg(attn_radial_gate=4, attn_radial_gate_lmax=3))
        .double()
        .eval()
    )
    attn = model.model.layers[0].self_attn
    p, n, c = 2, 5, 8
    d = 0.5 + torch.rand(p, n, c, dtype=torch.float64) * 5.0
    u = torch.nn.functional.normalize(torch.randn(p, n, c, 3, dtype=torch.float64), dim=-1)
    disp = u * d.unsqueeze(-1)
    d[..., 0], disp[..., 0, :] = 0.0, 0.0  # the self slot
    d[..., -2:], disp[..., -2:, :] = 2.0 * attn.rad_r_max, 0.0  # padding
    return attn, d, disp


def test_self_and_padding_cotangents_are_exactly_zero():
    attn, d, disp = _case()
    disp = disp.clone().requires_grad_(True)
    w = torch.randn(*d.shape, 64, dtype=torch.float64)
    (g,) = torch.autograd.grad((la.gate_basis(attn, d, disp) * w).sum(), disp, create_graph=True)
    dead = torch.zeros(d.shape, dtype=torch.bool)
    dead[..., 0] = dead[..., -2:] = True
    assert torch.equal(g[dead], torch.zeros_like(g[dead]))
    assert torch.isfinite(g).all() and g[~dead].abs().max() > 0  # the live slots carry the gradient
    # second order
    v = torch.randn_like(disp)
    gg = torch.autograd.grad((g * v).sum(), disp, allow_unused=True)[0]
    if gg is not None:
        assert torch.equal(gg[dead], torch.zeros_like(gg[dead]))
