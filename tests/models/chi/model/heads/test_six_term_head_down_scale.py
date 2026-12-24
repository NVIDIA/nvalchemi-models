# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``head_down_mult`` on the six_term stacked head: the scale rides the down GEMM's OUTPUT; the head matches an fp32 oracle that scales the
down WEIGHT, forward and gradients."""

from __future__ import annotations

import pytest
import torch

from nvalchemi_models.models.chi._heads.stacked import BatchedHeadStack

K, H, INTER, OUT, P, N = 3, 64, 32, 4, 1, 24


def _head(scale):
    torch.manual_seed(0)
    head = BatchedHeadStack(K, H, INTER, OUT, "silu", down_mult=scale)
    for p in head.parameters():
        torch.nn.init.normal_(p, std=0.1)
    return head


def _fp32_oracle(head, x, slot_per_atom=None, slot_row_counts=None):
    """The head as plain fp32 einsums with the scale on the down weight (``s * down_W``); routed: each atom's own slot channel only."""
    gate = torch.einsum("pnh,khi->pnki", x, head.gate_W)
    up = torch.einsum("pnh,khi->pnki", x, head.up_W)
    out = (
        torch.einsum("pnki,kio->pnko", head.act_fn(gate) * up, head.down_W * head.down_scale)
        + head.down_b
    )
    if slot_per_atom is None:
        return out
    own = torch.nn.functional.one_hot(slot_per_atom.clamp_min(0), K) * (
        slot_per_atom >= 0
    ).unsqueeze(-1)
    return out * own.unsqueeze(-1).to(out.dtype)


def _routed_args():
    slot = torch.arange(P * N).remainder(K).view(P, N)
    keys = slot.reshape(-1)
    counts = [int((keys == k).sum()) for k in range(K)]
    return slot, counts


@pytest.mark.parametrize("routed", [False, True])
@pytest.mark.parametrize("scale", [1.0, 0.125, 0.1])
def test_six_term_head_with_down_mult_matches_fp32(routed, scale):
    kw = {}
    if routed:
        slot, counts = _routed_args()
        kw = {"slot_per_atom": slot, "slot_row_counts": counts}
    outs, grads = {}, {}
    for arm in ("fp32", "six_term"):
        head = _head(scale)
        x = torch.randn(P, N, H, generator=torch.Generator().manual_seed(1)).requires_grad_(True)
        y = _fp32_oracle(head, x, **kw) if arm == "fp32" else head(x, **kw)
        y.square().sum().backward()
        outs[arm] = y.detach()
        grads[arm] = [x.grad] + [p.grad for p in head.parameters()]
    torch.testing.assert_close(outs["six_term"], outs["fp32"], rtol=1e-4, atol=1e-5)
    for a, b in zip(grads["six_term"], grads["fp32"], strict=True):
        assert a is not None and b is not None
        torch.testing.assert_close(a, b, rtol=1e-3, atol=1e-5)
