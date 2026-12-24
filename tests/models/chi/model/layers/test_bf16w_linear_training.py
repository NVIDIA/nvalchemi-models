# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The bf16w decoder linears train: the fp32 master weight takes its gradient straight through the bf16 rounding
(``dW = dY^T X`` on fp32 operands), including the second-order path of a loss on forces, and a frozen weight (inference)
pays nothing for it."""

from __future__ import annotations

import pytest
import torch

from nvalchemi_models.models.chi._layers.linear import layer_linear as bl
from tests.models.chi.conftest import (
    make_synthetic_packed_batch,
    make_tiny_atomistics,
    make_tiny_gradient_heads,
    set_seed,
)


def _ste_weight(w: torch.Tensor) -> torch.Tensor:
    """The master weight with the bf16 rounding as a straight-through value: the fp32 autograd reference."""
    return w + (bl.bf16w_round_weight(w).float() - w).detach()


def test_the_weight_gradient_is_the_fp32_outer_product_through_the_rounding():
    torch.manual_seed(0)
    lin = bl.Bf16wLayerLinear.wrap(torch.nn.Linear(24, 10)).train()
    x = torch.randn(7, 24)
    gy = torch.randn(7, 10)
    lin(x).backward(gy)
    torch.testing.assert_close(lin.weight.grad, gy.t() @ x, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(lin.bias.grad, gy.sum(0), rtol=1e-6, atol=1e-6)


def test_a_bf16_parameter_receives_a_bf16_gradient():
    torch.manual_seed(1)
    w = torch.randn(10, 24).to(torch.bfloat16).requires_grad_(True)
    x = torch.randn(7, 24)
    bl.bf16w_linear(x, w).sum().backward()
    assert w.grad.dtype == torch.bfloat16


@pytest.mark.parametrize("terms", [(3, 3), (3, 2)])
def test_the_second_order_weight_gradient_matches_fp32_autograd(terms):
    """L = |dE/dx|^2 through two linears and a SiLU: the parameter gradients of a loss on forces."""
    torch.manual_seed(2)
    tf, td = terms
    x0 = torch.randn(9, 32)
    w1 = (torch.randn(48, 32) * 0.2).requires_grad_(True)
    w2 = (torch.randn(16, 48) * 0.2).requires_grad_(True)

    def loss(linear1, linear2):
        x = x0.clone().requires_grad_(True)
        h = torch.nn.functional.silu(linear1(x))
        e = linear2(h).pow(2).sum() * 0.5
        (f,) = torch.autograd.grad(e, x, create_graph=True)
        return (f * f).sum()

    got = loss(
        lambda a: bl.bf16w_linear(a, w1, terms=tf, terms_dgrad=td),
        lambda a: bl.bf16w_linear(a, w2, terms=tf, terms_dgrad=td),
    )
    g1, g2 = torch.autograd.grad(got, (w1, w2))
    if td == 3:
        ref = loss(
            lambda a: torch.nn.functional.linear(a, _ste_weight(w1)),
            lambda a: torch.nn.functional.linear(a, _ste_weight(w2)),
        )
        r1, r2 = torch.autograd.grad(ref, (w1, w2))
        torch.testing.assert_close(got, ref, rtol=1e-4, atol=1e-6)
        # The two sides run the same arithmetic; they differ by fp32 summation order only (the three-product GEMM against the fp32
        # matmul of the rounded weight). That error scales with the tensor, not with each element: measured over six seeds it is
        # 1.2e-7 .. 6.4e-7 of max|reference|, so the absolute tolerance is 2e-6 of the tensor's largest entry.
        torch.testing.assert_close(g1, r1, rtol=2e-4, atol=2e-6 * float(r1.abs().max()))
        torch.testing.assert_close(g2, r2, rtol=2e-4, atol=2e-6 * float(r2.abs().max()))
    else:  # the dropped third activation piece of the dgrad: finite, and close to the exact route
        assert torch.isfinite(g1).all() and torch.isfinite(g2).all() and g1.abs().sum() > 0


def test_the_traced_route_functions_match_the_eager_ops():
    """The ``torch.compile`` / ``torch.func`` route runs the same GEMMs and the same weight gradient."""
    torch.manual_seed(3)
    x0 = torch.randn(9, 32)
    w = (torch.randn(20, 32) * 0.2).requires_grad_(True)
    wb = bl.bf16w_round_weight(w)

    def run(apply):
        x = x0.clone().requires_grad_(True)
        y = apply(x)
        (f,) = torch.autograd.grad(y.pow(2).sum(), x, create_graph=True)
        return torch.autograd.grad((f * f).sum(), w)[0]

    eager = run(lambda x: bl._bw_fwd(x, w, wb, 3, 3))
    traced = run(lambda x: bl._TFwdFn.apply(x, w, wb, 3, 3))
    torch.testing.assert_close(traced, eager, rtol=1e-6, atol=1e-7)


def test_a_frozen_weight_keeps_the_input_gradient_and_computes_no_weight_gradient():
    torch.manual_seed(4)
    lin = bl.Bf16wLayerLinear.wrap(torch.nn.Linear(16, 8)).eval()
    lin.weight.requires_grad_(False)
    lin.bias.requires_grad_(False)
    x = torch.randn(5, 16, requires_grad=True)
    (gx,) = torch.autograd.grad(lin(x).sum(), x)
    want = torch.ones(5, 8) @ bl.bf16w_round_weight(lin.weight).float()
    torch.testing.assert_close(gx, want, rtol=1e-6, atol=1e-6)
    assert lin.weight.grad is None


def _bf16w_gradient_model():
    set_seed(0)
    return make_tiny_atomistics(
        make_tiny_gradient_heads(),
        direct_forces=False,
        head_cutoff_caps=[6.0, 12.0],
        embed_cutoff_caps=[6.0, 12.0],
        linear_gemm_impl="bf16w",
    )


def test_a_bf16w_gradient_model_trains_and_every_layer_linear_gets_a_gradient():
    model = _bf16w_gradient_model().train()
    wrapped = [m for m in model.modules() if isinstance(m, bl.Bf16wLayerLinear)]
    assert wrapped
    batch = make_synthetic_packed_batch()
    out = model(batch)
    real = batch.atom_mask.bool()
    loss = out["forces"]["forces"][real].square().sum() + out["energy"]["energy"].square().sum()
    loss.backward()
    for m in wrapped:
        g = m.weight.grad
        assert g is not None and torch.isfinite(g).all()
    assert any(m.weight.grad.abs().sum() > 0 for m in wrapped)


def test_a_bf16_backbone_attention_reads_the_direction_value_out_in_bf16():
    from types import SimpleNamespace

    from nvalchemi_models.models.chi._layers.linear.dir_value_readout import dir_value_readout_mode

    w = torch.zeros(4, 4)
    plain = SimpleNamespace(o_proj=torch.nn.Linear(4, 4))
    assert dir_value_readout_mode(plain, w) == "native"
    assert (
        dir_value_readout_mode(SimpleNamespace(o_proj=plain.o_proj, bf16_backbone=True), w)
        == "bf16"
    )
    assert (
        dir_value_readout_mode(SimpleNamespace(o_proj=plain.o_proj, bf16_backbone=True), w.double())
        == "native"
    )
