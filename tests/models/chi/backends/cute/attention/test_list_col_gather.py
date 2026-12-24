# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The kernel package's column gather (``list_col_gather.gather_list_columns``): values, its sorted segmented-sum backward and the CuTe
segmented sum against torch."""

from __future__ import annotations

import pytest
import torch

from nvalchemi_models.models.chi._backends.cute.attention import list_column_gradient as lcg

_DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def _list(P=2, R=7, N=9, C=16, seed=0, device="cpu", dtype=torch.float64):
    g = torch.Generator().manual_seed(seed)
    col = torch.randint(0, N, (P, R, C), generator=g)
    live = torch.rand(P, R, C, generator=g) > 0.4
    col = torch.where(
        live, col, torch.zeros_like(col)
    )  # padding slots point at column 0, as the builder does
    pos = torch.randn(P, N, 3, generator=g, dtype=dtype)
    return pos.to(device), col.to(device), live.to(device)


def _reference_grad(pos, col, live, g):
    p_, n_ = pos.shape[:2]
    out = torch.zeros(p_, n_, 3, dtype=torch.float64, device=pos.device)
    flat = (col + torch.arange(p_, device=col.device).view(-1, 1, 1) * n_)[live]
    return out.view(-1, 3).index_add_(0, flat, g[live].double()).view(p_, n_, 3)


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_gather_values_and_gradient(device, dtype, monkeypatch):
    monkeypatch.setattr(lcg, "_FORCED_SEGSUM", "torch")
    pos, col, live = _list(device=device, dtype=dtype)
    pos.requires_grad_(True)
    out = lcg.gather_list_columns(pos, col, live)
    ref = torch.gather(pos.detach(), 1, col.reshape(2, -1, 1).expand(-1, -1, 3)).reshape(out.shape)
    assert torch.equal(out.detach(), ref)
    g = torch.randn(out.shape, dtype=dtype, device=device)
    (gp,) = torch.autograd.grad(out, pos, g)
    tol = 1e-12 if dtype == torch.float64 else 1e-5
    torch.testing.assert_close(gp.double(), _reference_grad(pos, col, live, g), rtol=tol, atol=tol)
    (gp2,) = torch.autograd.grad(lcg.gather_list_columns(pos, col, live), pos, g)
    assert torch.equal(gp, gp2)  # deterministic


@pytest.mark.parametrize("device", _DEVICES)
def test_gather_is_twice_differentiable(device, monkeypatch):
    monkeypatch.setattr(lcg, "_FORCED_SEGSUM", "torch")
    pos, col, live = _list(P=1, R=4, N=5, C=6, seed=3, device=device)
    pos.requires_grad_(True)

    def f(
        x,
    ):  # the consumers' contract: only the live slots enter the output (the gradient skips the rest)
        return (lcg.gather_list_columns(x, col, live) * live.unsqueeze(-1)).square().sum(-1)

    assert torch.autograd.gradcheck(f, (pos,))
    assert torch.autograd.gradgradcheck(f, (pos,))


def test_autograd_mode_is_the_plain_gather(monkeypatch):
    monkeypatch.setattr(lcg, "_FORCED_SEGSUM", "autograd")
    pos, col, live = _list()
    pos.requires_grad_(True)
    out = lcg.gather_list_columns(pos, col, live)
    names = [type(out.grad_fn).__name__] + [
        type(f).__name__ for f, _ in out.grad_fn.next_functions if f is not None
    ]
    assert "GatherBackward0" in names and not any("_Col" in n for n in names)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA")
def test_cute_segsum_matches_torch(monkeypatch):
    if lcg.load_segsum_backend() is None:
        pytest.skip("the CuTe DSL does not load here")
    pos, col, live = _list(P=3, R=200, N=300, C=128, seed=5, device="cuda", dtype=torch.float32)
    pos.requires_grad_(True)
    g = torch.randn(3, 200, 128, 3, device="cuda")
    grads = {}
    for mode in ("torch", "cute", "cute"):
        monkeypatch.setattr(lcg, "_FORCED_SEGSUM", mode)
        (
            grads.setdefault(mode, []).append(
                torch.autograd.grad(lcg.gather_list_columns(pos, col, live), pos, g)[0]
            )
        )
    assert torch.equal(grads["cute"][0], grads["cute"][1])  # deterministic
    torch.testing.assert_close(grads["cute"][0], grads["torch"][0], rtol=1e-6, atol=1e-5)
    torch.testing.assert_close(
        grads["cute"][0].double(), _reference_grad(pos, col, live, g), rtol=1e-6, atol=1e-5
    )
