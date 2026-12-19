# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import copy

import pytest
import torch

from nvalchemi_models._kernels.fastf32.fp16x3 import pack_fp16x3_weights


def _max_rel(result: torch.Tensor, reference: torch.Tensor) -> float:
    return float((result.double() - reference).abs().max() / reference.abs().max())


def _reference_hidden(x, w_in, b_in):
    hidden = x.double() @ w_in.double().T
    if b_in is not None:
        hidden = hidden + b_in.double()
    value, gate = hidden.chunk(2, dim=-1)
    return value, gate.sigmoid()


def test_row_permutation_pairs_value_and_gate():
    from nvalchemi_models._kernels.fastf32.sm90.wgmma_fp16x3_swiglu import swiglu_row_permutation

    perm = swiglu_row_permutation(192)
    assert sorted(perm.tolist()) == list(range(384))
    tiles = perm.view(-1, 128)
    assert (tiles[:, 64:] == tiles[:, :64] + 192).all()
    assert (tiles[:, :64].reshape(-1) == torch.arange(192)).all()


@pytest.mark.exact_capability(9, 0)
@pytest.mark.parametrize("rows", [0, 1, 2, 300, pytest.param(777, marks=pytest.mark.slow)])
@pytest.mark.parametrize(("d_model", "d_ff"), [(384, 768), (256, 64), (96, 192)])
@pytest.mark.parametrize("save", [False, True], ids=["nosave", "save"])
@pytest.mark.parametrize("max_ctas", [None, 3])
def test_forward_output_ops(rows, d_model, d_ff, save, max_ctas):
    from nvalchemi_models._kernels.fastf32.sm90.wgmma_fp16x3_swiglu import (
        swiglu_fp16x3_wgmma,
        swiglu_row_permutation,
    )

    torch.manual_seed(0)
    x = torch.randn(rows, d_model, device="cuda")
    x *= torch.logspace(-6, 6, d_model, device="cuda").float()  # k-varying magnitudes
    w_in = torch.randn(2 * d_ff, d_model, device="cuda") / d_model**0.5
    b_in = torch.randn(2 * d_ff, device="cuda")
    perm = swiglu_row_permutation(d_ff, "cuda")
    planes = pack_fp16x3_weights(w_in[perm])
    h, s = swiglu_fp16x3_wgmma(x, *planes, b_in[perm], save, max_ctas=max_ctas)
    assert h.shape == (rows, d_ff)
    assert (s is not None) == save
    if rows == 0:
        return
    value, sig = _reference_hidden(x, w_in, b_in)
    # Errors relative to the FP32 GEMM's own scale (sum |x| |w| + |b| per
    # element) propagated through the SwiGLU, plus rounding of h and s, and
    # sigmoids below FP32's normal range (flushed to zero).
    scale_v, scale_g = (x.double().abs() @ w_in.double().abs().T + b_in.double().abs()).chunk(
        2, dim=-1
    )
    tiny = 2.0**-100
    h_bound = (scale_v + value.abs() * (1 - sig) * scale_g + value.abs()) * sig
    h_bound += value.abs() * tiny
    assert float(((h.double() - value * sig).abs() / (h_bound + 1e-300)).max()) < 2e-6
    if save:
        s_bound = sig * ((1 - sig) * scale_g + 1) + tiny
        assert float(((s.double() - sig).abs() / s_bound).max()) < 2e-6


@pytest.mark.exact_capability(9, 0)
@pytest.mark.parametrize("rows", [0, 1, 2, 300, pytest.param(777, marks=pytest.mark.slow)])
@pytest.mark.parametrize(("d_model", "d_ff"), [(384, 768), (256, 96), (64, 160)])
@pytest.mark.parametrize("max_ctas", [None, 3])
def test_grad_output_ops(rows, d_model, d_ff, max_ctas):
    from nvalchemi_models._kernels.fastf32.sm90.wgmma_fp16x3_swiglu import swiglu_grad_fp16x3_wgmma

    torch.manual_seed(1)
    dy = torch.randn(rows, d_model, device="cuda") * 1e3
    w_out = torch.randn(d_model, d_ff, device="cuda") / d_ff**0.5
    s = torch.rand(rows, d_ff, device="cuda")
    h = torch.randn(rows, d_ff, device="cuda") * s
    result = swiglu_grad_fp16x3_wgmma(dy, *pack_fp16x3_weights(w_out.T), h, s, max_ctas=max_ctas)
    assert result.shape == (rows, 2 * d_ff)
    if rows == 0:
        return
    dh = dy.double() @ w_out.double()
    scale = dy.double().abs() @ w_out.double().abs()
    s64, h64 = s.double(), h.double()
    dv, dg = result.double().chunk(2, dim=-1)
    bound = scale + dh.abs()
    assert float(((dv - dh * s64).abs() / (bound * s64 + 1e-300)).max()) < 2e-6
    dg_ref = dh * h64 * (1 - s64)
    dg_bound = bound * (h64 * (1 - s64)).abs()
    assert float(((dg - dg_ref).abs() / (dg_bound + 1e-300)).max()) < 2e-6


class _ReferenceFeedForward(torch.nn.Module):
    def __init__(self, d_model: int, d_ff: int):
        super().__init__()
        self.w_in = torch.nn.Linear(d_model, 2 * d_ff, device="cuda")
        self.w_out = torch.nn.Linear(d_ff, d_model, device="cuda")

    def forward(self, x):
        value, gate = self.w_in(x).chunk(2, dim=-1)
        return self.w_out(value * gate.sigmoid())


def _feedforward(d_model: int, d_ff: int, seed: int = 0):
    torch.manual_seed(seed)
    block = _ReferenceFeedForward(d_model, d_ff).eval().requires_grad_(False)
    with torch.no_grad():
        block.w_in.bias.normal_()
        block.w_out.bias.normal_()
    return block


@pytest.mark.exact_capability(9, 0)
@pytest.mark.parametrize(
    "compiled",
    [
        pytest.param(False, id="eager"),
        pytest.param(True, marks=pytest.mark.compile, id="compiled"),
    ],
)
@pytest.mark.parametrize(("d_model", "d_ff"), [(384, 768), (256, 512), (96, 64)])
def test_feedforward_forward_and_input_gradient(compiled, d_model, d_ff):
    from nvalchemi_models._kernels.fastf32.fp16x3.gated_feed_forward import FP16x3GatedFeedForward

    torch._dynamo.reset()  # a fresh module per case: no recompile-limit carry-over
    source = _feedforward(d_model, d_ff)
    block = FP16x3GatedFeedForward.from_linears(source.w_in, source.w_out)
    assert set(block.state_dict()) == set(source.state_dict())
    run = torch.compile(block, fullgraph=True, dynamic=True) if compiled else block
    w_in = source.w_in.weight.double()
    w_out = source.w_out.weight.double()
    for rows in (1, 5, 777):
        x = torch.randn(2, rows, d_model, device="cuda").requires_grad_(True)
        y = run(x)
        assert y.shape == x.shape
        dy = torch.randn_like(y) * 1e4
        (dx,) = torch.autograd.grad(y, x, dy)

        x64 = x.detach().double().requires_grad_(True)
        hidden = x64 @ w_in.T + source.w_in.bias.double()
        value, gate = hidden.chunk(2, dim=-1)
        y_ref = (value * gate.sigmoid()) @ w_out.T + source.w_out.bias.double()
        (dx_ref,) = torch.autograd.grad(y_ref, x64, dy.double())
        assert _max_rel(y, y_ref.detach()) < 1e-6
        assert _max_rel(dx, dx_ref) < 1e-6

        # Without grad nothing is saved and the result is the same.
        with torch.no_grad():
            torch.testing.assert_close(run(x), y, rtol=0, atol=0)


@pytest.mark.exact_capability(9, 0)
def test_matches_unfused_fp16x3_path():
    """Same FP16x3 numerics as two FP16x3Linear layers and the separate activation."""
    from nvalchemi_models._kernels.fastf32.fp16x3 import FP16x3Linear
    from nvalchemi_models._kernels.fastf32.fp16x3.gated_feed_forward import FP16x3GatedFeedForward

    source = _feedforward(384, 768)
    block = FP16x3GatedFeedForward.from_linears(source.w_in, source.w_out)
    unfused = copy.deepcopy(source)
    unfused.w_in = FP16x3Linear.from_linear(unfused.w_in)
    unfused.w_out = FP16x3Linear.from_linear(unfused.w_out)
    x = torch.randn(1000, 384, device="cuda").requires_grad_(True)
    y, y_unfused = block(x), unfused(x)
    dy = torch.randn_like(y)
    (dx,) = torch.autograd.grad(y, x, dy)
    (dx_unfused,) = torch.autograd.grad(y_unfused, x, dy)
    torch.testing.assert_close(y, y_unfused, rtol=1e-6, atol=1e-6 * float(y.abs().max()))
    torch.testing.assert_close(dx, dx_unfused, rtol=1e-6, atol=1e-6 * float(dx.abs().max()))


@pytest.mark.exact_capability(9, 0)
def test_from_linears_fails_closed_and_guards():
    from nvalchemi_models._kernels.fastf32.fp16x3.gated_feed_forward import (
        FP16x3GatedFeedForward,
        fp16x3_swiglu_unsupported_reason,
    )

    assert "d_ff=96" in fp16x3_swiglu_unsupported_reason(64, 96)
    source = _feedforward(64, 128)
    with pytest.raises((ValueError, TypeError), match="activation"):
        FP16x3GatedFeedForward.from_linears(source.w_in, source.w_out, "unsupported")
    source.train()
    with pytest.raises(RuntimeError, match="eval mode"):
        FP16x3GatedFeedForward.from_linears(source.w_in, source.w_out)
    source.eval().requires_grad_(True)
    with pytest.raises(RuntimeError, match="frozen"):
        FP16x3GatedFeedForward.from_linears(source.w_in, source.w_out)
    wrong_width = _feedforward(64, 96)
    with pytest.raises(RuntimeError, match="d_ff=96"):
        FP16x3GatedFeedForward.from_linears(wrong_width.w_in, wrong_width.w_out)

    source.requires_grad_(False)
    block = FP16x3GatedFeedForward.from_linears(source.w_in, source.w_out)
    with pytest.raises(RuntimeError, match="inference-only"):
        block.train()
    x = torch.randn(10, 64, device="cuda")
    expected = block(x)
    clone = copy.deepcopy(block)
    torch.testing.assert_close(clone(x), expected, rtol=0, atol=0)
    with torch.no_grad():
        clone.w_in.bias.add_(0.0)  # b_in is packed (permuted) too
    with pytest.raises(RuntimeError, match="changed after"):
        clone(x)
    torch.testing.assert_close(block(x), expected, rtol=0, atol=0)
    with torch.no_grad():
        source.w_out.weight.add_(0.0)
    with pytest.raises(RuntimeError, match="changed after"):
        block(x)
    with pytest.raises(RuntimeError, match="changed after"):
        copy.deepcopy(block)


@pytest.mark.exact_capability(9, 0)
def test_make_fx_traces_forward_and_gradient():
    from torch.fx.experimental.proxy_tensor import make_fx

    from nvalchemi_models._kernels.fastf32.fp16x3.gated_feed_forward import FP16x3GatedFeedForward

    source = _feedforward(128, 256)
    block = FP16x3GatedFeedForward.from_linears(source.w_in, source.w_out)

    def energy_and_grad(x):
        x = x.requires_grad_(True)
        y = block(x)
        (dx,) = torch.autograd.grad(y.sum(), x)
        return y, dx

    x = torch.randn(300, 128, device="cuda")
    graph = make_fx(energy_and_grad)(x.clone())
    targets = {str(node.target) for node in graph.graph.nodes if node.op == "call_function"}
    assert "nvalchemi_models.fp16x3_swiglu_ffn_guarded.default" in targets
    assert "nvalchemi_models.fp16x3_swiglu_ffn_backward.default" in targets
    for actual, expected in zip(graph(x.clone()), energy_and_grad(x.clone()), strict=True):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
