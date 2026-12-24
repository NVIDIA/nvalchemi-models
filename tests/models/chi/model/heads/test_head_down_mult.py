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
"""``model.head_down_mult``: the muP-style output multiplier of the stacked head's down projection."""

from types import SimpleNamespace

import pytest
import torch

from nvalchemi_models.models.chi._heads.stacked import BatchedHeadStack, head_down_scale


def _stack(down_mult: float, seed: int = 0) -> BatchedHeadStack:
    torch.manual_seed(seed)
    return BatchedHeadStack(
        num_slots=3,
        hidden_size=32,
        intermediate_size=64,
        output_dim=10,
        hidden_act="silu",
        down_mult=down_mult,
    )


def test_head_down_scale_formula():
    cfg = SimpleNamespace(head_down_mult=0.1, head_down_mult_ref_fan_in=4096)
    assert head_down_scale(cfg, 4096) == pytest.approx(0.1)
    assert head_down_scale(cfg, 2048) == pytest.approx(0.2)  # narrower head -> larger multiplier
    assert head_down_scale(SimpleNamespace(head_down_mult=None), 4096) == 1.0


def test_multiplier_is_a_reparametrisation_dense_and_routed():
    base = _stack(1.0)
    for p in base.parameters():
        torch.nn.init.normal_(p, std=0.05)
    s = 0.125
    scaled = _stack(s)
    with torch.no_grad():
        scaled.gate_W.copy_(base.gate_W)
        scaled.up_W.copy_(base.up_W)
        scaled.down_b.copy_(base.down_b)
        scaled.down_W.copy_(base.down_W / s)  # stored weight = W / s
    x = torch.randn(2, 7, 32)
    torch.testing.assert_close(scaled(x), base(x), rtol=1e-5, atol=1e-6)
    slot = torch.randint(0, 3, (2, 7))
    slot[0, 0] = -1  # a padding atom
    torch.testing.assert_close(scaled(x, slot), base(x, slot), rtol=1e-5, atol=1e-6)
    # Host counts per slot group in the routed sort order; padding atoms (-1) join the LAST group.
    counts = [int((slot == k).sum()) for k in range(3)]
    counts[-1] += int((slot < 0).sum())
    torch.testing.assert_close(scaled(x, slot, counts), base(x, slot, counts), rtol=1e-5, atol=1e-6)


def test_gradient_relative_step_shrinks_by_the_multiplier():
    """Adam's step is ~lr per element whatever the gradient scale, so the relative move is lr / rms(W):
    with the multiplier the stored weight is 1/s larger and the same lr is an s-times smaller
    relative change. Check the stored weight indeed carries 1/s the scale and the gradient s times."""
    base = _stack(1.0)
    for p in base.parameters():
        torch.nn.init.normal_(p, std=0.05)
    s = 0.1
    scaled = _stack(s)
    with torch.no_grad():
        scaled.gate_W.copy_(base.gate_W)
        scaled.up_W.copy_(base.up_W)
        scaled.down_b.copy_(base.down_b)
        scaled.down_W.copy_(base.down_W / s)
    x = torch.randn(2, 7, 32)
    base(x).square().sum().backward()
    scaled(x).square().sum().backward()
    assert scaled.down_W.detach().norm().item() == pytest.approx(
        base.down_W.detach().norm().item() / s, rel=1e-6
    )
    torch.testing.assert_close(scaled.down_W.grad, base.down_W.grad * s, rtol=1e-5, atol=1e-5)


def test_config_validation():
    from nvalchemi_models.models.chi._settings import ChiSettings

    assert ChiSettings(head_down_mult=None).head_down_mult is None
    assert ChiSettings(head_down_mult=0.1).head_down_mult == pytest.approx(0.1)
    with pytest.raises(ValueError):
        ChiSettings(head_down_mult=0.0)
    with pytest.raises(ValueError):
        ChiSettings(head_down_mult_ref_fan_in=0)
