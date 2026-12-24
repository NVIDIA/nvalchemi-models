# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The routed multi-slot ``six_term`` stacked head (``head_down_mult`` set) behind a trainable "backbone" linear, under ``torch.compile``: every parameter, the backbone's included, gets its eager gradient (a compiled training step of the full model once lost the backbone's gradients, then half of them)."""

from __future__ import annotations

import pytest
import torch

from nvalchemi_models.models.chi._heads.stacked import BatchedHeadStack

K, H, INTER, OUT, P, N = 3, 256, 128, 16, 1, 192

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")


_keep: list = []


def _as_bucket_view(*mods):
    """What ``ZeroRedundancyOptimizer(parameters_as_bucket_view=True) does: every parameter becomes a view into one flat buffer
    (at an odd element offset, so none is 16-byte aligned)."""
    params = [p for m in mods for p in m.parameters()]
    flat = torch.zeros(1 + sum(p.numel() for p in params) + 7 * len(params), device="cuda")
    off = 1
    for p in params:
        n = p.numel()
        flat[off : off + n].copy_(p.detach().reshape(-1))
        p.data = flat[off : off + n].view_as(p)
        off += n + 7
    return flat


def _build(scale, bucket_view=False):
    torch.manual_seed(0)
    back = torch.nn.Linear(H, H).cuda()
    head = BatchedHeadStack(K, H, INTER, OUT, "silu", down_mult=scale).cuda()
    for p in head.parameters():
        torch.nn.init.normal_(p, std=0.05)
    if bucket_view:
        _keep.append(_as_bucket_view(back, head))
    return back, head


def _run(compiled, scale, backend, break_between, bucket_view=False):
    back, head = _build(scale, bucket_view)
    z = torch.randn(P, N, H, device="cuda", generator=torch.Generator("cuda").manual_seed(1))
    # uneven, unaligned slot groups plus unowned (-1) padding rows, which join the last group like the real collate
    g = torch.Generator().manual_seed(2)
    slot = torch.randint(-1, K, (P, N), generator=g).cuda()
    keys = torch.where(slot >= 0, slot, torch.full_like(slot, K - 1)).reshape(-1)
    counts = [int((keys == k).sum()) for k in range(K)]

    def f(z):
        x = back(z)
        if break_between:
            torch._dynamo.graph_break()
        return head(x, slot_per_atom=slot, slot_row_counts=counts)

    fn = torch.compile(f, backend=backend) if compiled else f
    out = fn(z)
    out.square().sum().backward()
    names = [n for n, _ in list(back.named_parameters()) + list(head.named_parameters())]
    grads = [p.grad for p in list(back.parameters()) + list(head.parameters())]
    return out.detach(), dict(zip(names, grads, strict=True))


@pytest.mark.parametrize("bucket_view", [False, True])
@pytest.mark.parametrize("break_between", [False, True])
@pytest.mark.parametrize("backend", ["aot_eager", "inductor"])
@pytest.mark.parametrize("scale", [1.0, 0.1])
def test_routed_head_compiled_grads_equal_eager(scale, backend, break_between, bucket_view):
    out_e, g_e = _run(False, scale, backend, break_between, bucket_view)
    out_c, g_c = _run(True, scale, backend, break_between, bucket_view)
    torch.testing.assert_close(out_c, out_e, rtol=1e-3, atol=1e-4)
    for name, ge in g_e.items():
        gc = g_c[name]
        assert gc is not None, f"{name}: no gradient under torch.compile({backend})"
        torch.testing.assert_close(gc, ge, rtol=2e-2, atol=1e-3, msg=lambda m, n=name: f"{n}: {m}")
