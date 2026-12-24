# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A ``torch.no_grad()`` block around an opaque launch inside a compiled region must not detach what follows it."""

from __future__ import annotations

import pytest
import torch


@torch.library.custom_op("chi_test::pieces", mutates_args=())
def _pieces(w: torch.Tensor) -> torch.Tensor:
    return w.clone() * 0.5


@_pieces.register_fake
def _(w):
    return torch.empty_like(w)


def _forward(p_up, w, x, *, break_in_block: bool):
    h = x * p_up  # upstream parameter
    with torch.no_grad():
        if break_in_block:
            torch._dynamo.graph_break()
        pieces = _pieces(w.detach())
    return (h @ w + pieces.sum()).square().sum()  # downstream of the block


def _grads(fn, break_in_block):
    g = torch.Generator().manual_seed(0)
    p_up = torch.randn(8, generator=g).requires_grad_(True)
    w = torch.randn(8, 4, generator=g).requires_grad_(True)
    x = torch.randn(5, 8, generator=g)
    fn(p_up, w, x, break_in_block=break_in_block).backward()
    return p_up.grad, w.grad


@pytest.mark.parametrize("break_in_block", [False, True])
def test_upstream_and_weight_grads_survive_a_no_grad_block(break_in_block):
    eager = _grads(_forward, break_in_block)
    compiled = _grads(torch.compile(_forward, backend="aot_eager"), break_in_block)
    for name, e, c in zip(("p_up", "w"), eager, compiled, strict=True):
        assert c is not None, (
            f"{name}: no gradient under torch.compile (break_in_block={break_in_block})"
        )
        torch.testing.assert_close(c, e, rtol=1e-5, atol=1e-6)
