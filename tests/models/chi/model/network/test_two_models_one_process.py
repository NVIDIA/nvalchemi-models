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

"""Two list-attention models of different configs (taper width, precision line) in ONE process: the torch model computes from its own config,
so each one's canonical forward is bitwise what it computes alone, whichever was built last and however the calls interleave."""

from __future__ import annotations

import pytest
import torch

from tests.models.chi import _kernel_fixtures as kf


def _build(**over):
    """The test-width v3 list model (direct heads, dense group on), fp32, the gate opened (seeded): the same weights for every config."""
    from nvalchemi_models.models.chi._network import ChiForAtomisticsBase
    from nvalchemi_models.models.chi._settings import ChiSettings

    cfg = kf.list_model_cfg(128, grad=False, dense_on=True)
    cfg.update(over)
    torch.manual_seed(0)
    model = ChiForAtomisticsBase(ChiSettings(**cfg)).eval()
    g = torch.Generator().manual_seed(3)
    with torch.no_grad():
        for layer in model.model.layers:
            w = layer.self_attn.rad_q.weight
            w.copy_(torch.randn(w.shape, generator=g) * 0.1)
    assert model.config.uses_list_attention()
    return model


def _batch():
    b = kf.list_model_batch(24, 128, "molecule")
    b.pos, b.cell = b.pos.float(), b.cell.float()
    return b


def _run(model, batch) -> tuple[torch.Tensor, torch.Tensor]:
    with torch.no_grad():
        out = model(batch)
    return out["energy"]["energy"].clone(), out["forces"]["forces"].clone()


def _same(a, b) -> bool:
    return all(torch.equal(x, y) for x, y in zip(a, b, strict=True))


@pytest.mark.parametrize(
    ("over_a", "over_b"),
    [
        ({"attn_cutoff_delta": 0.5}, {"attn_cutoff_delta": 1.5}),
        ({"kernel_precision": "bf16"}, {"kernel_precision": "six_term"}),
    ],
    ids=["taper_width", "precision_line"],
)
def test_two_models_compute_what_they_compute_alone(over_a, over_b):
    batch = _batch()
    alone_b = _run(_build(**over_b), batch)  # B alone: nothing else built yet
    model_a = _build(**over_a)
    alone_a = _run(model_a, batch)  # A alone: before the B below is built
    model_b = _build(**over_b)
    assert not _same(alone_a, alone_b), (
        "the two configs must compute different results on this system"
    )
    for _ in range(2):  # interleaved, B built last
        assert _same(_run(model_a, batch), alone_a)
        assert _same(_run(model_b, batch), alone_b)
    model_a2 = _build(**over_a)  # and with A built last
    assert _same(_run(model_b, batch), alone_b)
    assert _same(_run(model_a2, batch), alone_a)
