# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU rows of ``model.linear_gemm_impl: bf16w``: the canonical emulate GEMMs (exact bf16 products, fp32 accumulation) on CUDA at the
trained layer shapes, forward / activation gradient and the derivative of the activation gradient against fp64."""

from __future__ import annotations

import pytest
import torch

from nvalchemi_models.models.chi._layers.linear import layer_linear as bl

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")

ROWS = 58 * 350  # 20300: MAR 19950 at 350 atoms / pack
HF_15B = [
    ("q", 2048, 3072),
    ("o", 3072, 2048),
    ("gate", 2048, 8192),
    ("down", 8192, 2048),
    ("rad", 2048, 768),
]
C_SHAPES = [("c_up", 768, 3072), ("c_down", 3072, 768)]
NSAMPLE = 384


def _sample(n: int, seed: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    idx = torch.randperm(n, generator=g)[:NSAMPLE]
    return torch.cat([torch.tensor([0, n - 1]), idx]).unique().cuda()


def _errs(y: torch.Tensor, ref: torch.Tensor) -> tuple[float, float]:
    err = y.double() - ref
    rms_row = ref.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-300)
    return float((err.abs() / rms_row).max()), float(
        err.pow(2).mean().sqrt() / ref.pow(2).mean().sqrt()
    )


def _acts(rows: int, k: int, seed: int) -> torch.Tensor:
    """Trained-magnitude activations (results 44 / 41): bulk RMS 0.25 + 4 sign-consistent massive channels 60-150x."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn(rows, k, device="cuda", generator=g) * 0.25
    ch = torch.randperm(k, generator=torch.Generator().manual_seed(seed))[:4].cuda()
    x[:, ch] = (
        torch.linspace(60, 150, 4, device="cuda")
        * 0.25
        * (1 + 0.1 * torch.randn(rows, 4, device="cuda", generator=g))
    )
    return x


@pytest.mark.parametrize("name,k,n", HF_15B + C_SHAPES)
@pytest.mark.parametrize("tf,td", [(3, 3), (3, 2)])
def test_bf16w_gemms_vs_fp64_ft_shapes(name, k, n, tf, td):
    torch.manual_seed(0)
    x = _acts(ROWS, k, 1)
    w = torch.randn(n, k, device="cuda") * 0.09
    gy = torch.randn(ROWS, n, device="cuda") * 3e-3
    wb = bl.bf16w_round_weight(w)
    y = bl._bw_fwd(x, w, wb, tf, td)
    gx = bl._bw_dgrad(gy, w, wb, tf, td)
    torch.cuda.synchronize()
    r = _sample(ROWS, 2)
    w64 = wb.double()
    mx, rr = _errs(y[r], x[r].double() @ w64.t())
    assert mx < 5e-5 and rr < 2e-6, f"{name} fwd T{tf}: row max {mx:.2e} rel RMS {rr:.2e}"
    mx, rr = _errs(gx[r], gy[r].double() @ w64)
    if td == 3:
        assert mx < 5e-5 and rr < 2e-6, f"{name} dgrad T3: row max {mx:.2e} rel RMS {rr:.2e}"
    else:  # the dropped x_ul: ~2.5e-6 relative RMS, independent of K
        assert rr < 1e-5, f"{name} dgrad T2: rel RMS {rr:.2e}"


def _mlp_double_backward(x, w1, w2, impl: str):
    """E = sum(silu(x W1^T) W2^T . c); F = dE/dx (graph); S = <F, F>; returns (E, F, dS/dx)."""
    x = x.detach().requires_grad_(True)
    c = torch.linspace(-1, 1, w2.shape[0], device=x.device, dtype=x.dtype)
    if impl == "bf16w":
        h = torch.nn.functional.silu(bl.bf16w_linear(x, w1))
        e = (bl.bf16w_linear(h, w2) * c).sum()
    else:  # fp64 reference on the rounded weights
        w1b = w1.to(torch.bfloat16).to(w1.dtype)
        w2b = w2.to(torch.bfloat16).to(w2.dtype)
        h = torch.nn.functional.silu(x @ w1b.t())
        e = ((h @ w2b.t()) * c).sum()
    (f,) = torch.autograd.grad(e, x, create_graph=True)
    s = (f * f).sum()
    (gx,) = torch.autograd.grad(s, x)
    return e.detach(), f.detach(), gx


@pytest.mark.parametrize(
    "k,inter,rows", [(2048, 8192, ROWS), (768, 3072, ROWS), (2048, 8192, 4096)]
)
def test_bf16w_double_backward_vs_fp64(k, inter, rows):
    torch.manual_seed(3)
    x = _acts(rows, k, 5)
    w1 = torch.randn(inter, k, device="cuda") * 0.09 / (k / 768) ** 0.5
    w2 = torch.randn(k, inter, device="cuda") * 0.09 / (inter / 768) ** 0.5
    e, f, gx = _mlp_double_backward(x, w1, w2, "bf16w")
    torch.cuda.synchronize()
    e6, f6, gx6 = _mlp_double_backward(x.double(), w1.double(), w2.double(), "fp64")
    for name, got, ref in (("F", f, f6), ("dS/dx", gx, gx6)):
        assert torch.isfinite(got).all(), name
        rr = float((got.double() - ref).pow(2).mean().sqrt() / ref.pow(2).mean().sqrt())
        mx = float((got.double() - ref).abs().max() / ref.abs().max())
        # fp32-class: the forces (one backward) at the GEMM floor; the second-order term chains 4-6 GEMMs over 20k rows
        bar = 5e-6 if name == "F" else 2e-5
        assert rr < bar and mx < 10 * bar, (
            f"{name}: rel RMS {rr:.2e}, max/max {mx:.2e} (bar {bar:g})"
        )
    assert abs(float(e) - float(e6)) / abs(float(e6)) < 1e-6
