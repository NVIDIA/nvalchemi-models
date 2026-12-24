# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The three_term large-M bundle (``large_m_gemm_three_term``, loaded by ``_backends.cute.gemm.mlp_down_backward_high_precision_large``) computes the canonical bf16w arithmetic:
in both orientations its product matches the fp64 product of the same operands and the model's emulate GEMM (exact bf16 products, fp32
accumulation) to fp32 class."""

from __future__ import annotations

import pytest
import torch

from nvalchemi_models.models.chi._backends.cute.gemm import (
    mlp_down_backward_high_precision_large as L,
)
from nvalchemi_models.models.chi._layers.linear import layer_linear as bl

NSAMPLE = 384


def _run_fn():
    if not torch.cuda.is_available():
        pytest.skip("needs a CUDA device")
    from nvalchemi_models.models.chi._kernels._registry import supports_capability

    if not supports_capability(torch.cuda.get_device_capability()):
        pytest.skip("no native Chi backend for this GPU")
    return L.load_run()


def _acts(rows: int, k: int, seed: int) -> torch.Tensor:
    """Trained-magnitude activations: bulk RMS 0.25 + 4 sign-consistent massive channels 60-150x."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn(rows, k, device="cuda", generator=g) * 0.25
    ch = torch.randperm(k, generator=torch.Generator().manual_seed(seed))[:4].cuda()
    x[:, ch] = (
        torch.linspace(60, 150, 4, device="cuda")
        * 0.25
        * (1 + 0.1 * torch.randn(rows, 4, device="cuda", generator=g))
    )
    return x


def _errs(y: torch.Tensor, ref: torch.Tensor) -> tuple[float, float]:
    err = y.double() - ref
    rms_row = ref.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-300)
    return float((err.abs() / rms_row).max()), float(
        err.pow(2).mean().sqrt() / ref.pow(2).mean().sqrt()
    )


@pytest.mark.parametrize(
    "wo,wi", [(6144, 2048), (3072, 768)]
)  # a wide-model shape (K 2048) and the C K 768 shape
@pytest.mark.parametrize("trans", [0, 1])
def test_bundle_is_the_emulate_arithmetic(wo, wi, trans):
    run = _run_fn()
    rows = 4096
    torch.manual_seed(11)
    w = torch.randn(wo, wi, device="cuda") * 0.09
    w[0, 0] = 1.6  # one trained-scale weight maximum
    wb = bl.bf16w_round_weight(w).contiguous()
    # trans 0: a (M, wi) @ W_b^T; trans 1: a (M, wo) @ W_b, the same (wo, wi) buffer as the (K, N) operand
    a = _acts(rows, wi, 12) if trans == 0 else torch.randn(rows, wo, device="cuda") * 3e-3
    n = wo if trans == 0 else wi
    assert L.admits(rows, n, a.shape[1]) is None
    y = torch.empty((rows, n), dtype=torch.float32, device="cuda")
    run(a.contiguous(), wb, trans, y)
    emulate = bl._bw_gemm(a, wb, 3, trans)
    torch.cuda.synchronize()
    ref = a.double() @ (wb.double().t() if trans == 0 else wb.double())
    g = torch.Generator().manual_seed(13)
    r = (
        torch.cat([torch.tensor([0, rows - 1]), torch.randperm(rows, generator=g)[:NSAMPLE]])
        .unique()
        .cuda()
    )
    for name, got in (("bundle", y), ("emulate", emulate)):
        assert torch.isfinite(got).all(), name
        mx, rr = _errs(got[r], ref[r])
        assert mx < 5e-5 and rr < 2e-6, (
            f"{name} trans {trans} ({wo}x{wi}): row max {mx:.2e} rel RMS {rr:.2e}"
        )
    mx, rr = _errs(y[r], emulate[r].double())
    assert mx < 1e-4 and rr < 4e-6, (
        f"bundle vs emulate trans {trans}: row max {mx:.2e} rel RMS {rr:.2e}"
    )
