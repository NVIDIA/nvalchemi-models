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

"""The torch list-attention reference detaches the gate direction at the self slot and at padding (CPU, fp64)."""

from __future__ import annotations

import pytest
import torch

from nvalchemi_models.models.chi._layers.attention import list_attention as ref_mod


@pytest.fixture
def fp64_ref(monkeypatch):
    monkeypatch.setattr(ref_mod, "_ROUND_BF16", False)


def _undetached_basis(d, disp, list_cutoff, live=None):
    w = float(list_cutoff) / ref_mod._N_SHELLS
    centres = torch.tensor(
        [w / 2 + w * r for r in range(ref_mod._N_SHELLS)], dtype=d.dtype, device=d.device
    )
    z = (d.unsqueeze(-1) - centres) / (w / 2)
    shells = torch.exp(-0.5 * z * z)
    u = -disp / d.clamp_min(1e-6).unsqueeze(-1)
    return (shells.unsqueeze(-1) * ref_mod._real_sh(u).unsqueeze(-2)).reshape(
        *d.shape, ref_mod._N_SHELLS * 16
    )


def _grads(x):
    """(first, second): d loss / d nbr_disp, and the gradient of the first's squared norm (a double backward)."""
    x = dict(x)
    disp = x["nbr_disp"].detach().clone().requires_grad_(True)
    x["nbr_disp"] = disp
    o, D, _ = ref_mod.rect_list_attention_reference(*x.values(), delta=0.5)
    g = torch.Generator().manual_seed(5)
    loss = (o * torch.randn(o.shape, generator=g, dtype=o.dtype)).sum() + (
        D * torch.randn(D.shape, generator=g, dtype=D.dtype)
    ).sum()
    (g1,) = torch.autograd.grad(loss, disp, create_graph=True)
    (g2,) = torch.autograd.grad(g1.square().sum(), disp)
    return g1.detach(), g2


@pytest.mark.parametrize("system", ["crystal", "molecule"])
def test_self_and_padding_slots_have_zero_cotangents(fp64_ref, monkeypatch, system):
    from tests.models.chi._list_attn_inputs import system_inputs as _system_inputs

    x = _system_inputs(system, seed=2)
    dist = x["nbr_dist"]
    dead = (dist <= 0) | (dist >= 2.0 * float(x["list_cutoff"]))
    assert bool((dist == 0).any()), "the fixture's lists carry the self image"
    g1, g2 = _grads(x)
    assert float(g1[dead].abs().max()) == 0.0
    assert float(g2[dead].abs().max()) == 0.0
    monkeypatch.setattr(ref_mod, "_gate_basis", _undetached_basis)
    u1, u2 = _grads(x)
    live = ~dead
    assert float((g1[live] - u1[live]).abs().max()) < 1e-9
    assert float((g2[live] - u2[live]).abs().max()) <= 1e-9 * max(1.0, float(u2[live].abs().max()))
