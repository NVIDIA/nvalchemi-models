# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A gradient-head training step runs end to end on the GPU with every training route applied: the default precision class
(bf16-backbone policy) and the high-precision class (bf16w linears with the fused fp32 kernels). Each step is a loss on forces and
energy, so it differentiates the force leg twice; the test checks that every route reports itself, the loss and every gradient are
finite, and a second step after an optimizer update runs too."""

from __future__ import annotations

import re

import pytest
import torch

from nvalchemi_models.models.chi._backends.cute.training.double_backward import DoubleBackward
from nvalchemi_models.models.chi._backends.cute.training.fused_norms import FusedNorms
from nvalchemi_models.models.chi._backends.cute.training.fused_swiglu import FusedSwiglu
from nvalchemi_models.models.chi._backends.cute.training.weight_gradient import FastWeightGradient
from nvalchemi_models.models.chi._training.bf16_backbone_modules import Bf16Backbone
from nvalchemi_models.models.chi._training.routes import prepare_for_training
from tests.models.chi.conftest import (
    make_synthetic_packed_batch,
    make_tiny_atomistics,
    make_tiny_gradient_heads,
    set_seed,
)
from tests.models.chi.model.api.test_list_fused_attention import _v3_cfg

pytestmark = pytest.mark.cuda

_NOT_ENGAGED = ("nothing changed", "left on the canonical", "fused none", "unavailable")


def _model(linear_gemm_impl: str, device: str, hidden_size: int = 64):
    """The v3 list layer (head cutoff groups, radial gate) on a gradient head: the layout both classes train on."""
    set_seed(0)
    cfg = _v3_cfg(
        head_cutoff_caps=[6.0, 12.0],
        head_group_cutoff_init=[5.0, 11.0],
        direct_forces=False,
        linear_gemm_impl=linear_gemm_impl,
        hidden_size=hidden_size,
    )
    return make_tiny_atomistics(heads=make_tiny_gradient_heads(), **cfg).to(device)


def _step(model, batch, optimizer):
    optimizer.zero_grad(set_to_none=True)
    out = model(batch)
    real = batch.atom_mask.bool()
    loss = out["forces"]["forces"][real].square().sum() + out["energy"]["energy"].square().sum()
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)
    assert torch.isfinite(loss)
    optimizer.step()
    return float(loss)


@pytest.mark.parametrize(
    ("name", "linear_gemm_impl", "routes"),
    [
        (
            "bf16_policy",
            "torch",
            lambda: [
                Bf16Backbone(),
                DoubleBackward(mode="kernel"),
            ],  # FastWeightGradient serves bf16w linears only (the next case)
        ),
        (
            "fp32_kernels",
            "bf16w",
            lambda: [
                FusedNorms(mode="kernel"),
                FusedSwiglu(mode="kernel"),
                FastWeightGradient(mode="kernel"),
                DoubleBackward(mode="kernel"),
            ],
        ),
    ],
)
def test_a_gradient_head_training_step_runs_with_every_route_applied(
    name, linear_gemm_impl, routes
):
    if not torch.cuda.is_available():
        pytest.skip("needs a GPU")
    device = "cuda"
    model = _model(
        linear_gemm_impl, device, hidden_size=128
    )  # the fused hidden norm needs a width of a multiple of 128
    batch = make_synthetic_packed_batch(device=device, pbc=True)
    lines = prepare_for_training(model, routes())
    assert len(lines) == len(routes()) and all(isinstance(line, str) and line for line in lines)
    for line in lines:  # a route that fused nothing must not pass silently
        assert not any(w in line for w in _NOT_ENGAGED), line
    for line, route in zip(lines, routes(), strict=True):  # each route reports a non-zero count
        if isinstance(route, FusedNorms):
            assert re.search(r"fused .*\b[1-9]\d* \w+ \(", line), line
        if isinstance(route, FusedSwiglu):
            assert re.search(r"\b[1-9]\d* MLP activations", line), line
    optimizer = torch.optim.SGD(model.parameters(), lr=1e-6)
    first = _step(model, batch, optimizer)
    second = _step(model, batch, optimizer)
    assert first != 0.0 and second != 0.0


def test_the_bf16_policy_trains_with_the_fused_norms_and_swiglu_on_top():
    """Bf16Backbone first, then the fused bf16 norms and SwiGLU: every norm (the hidden width 128 is inside the kernels' table) and
    every MLP activation runs on the kernels, and two training steps stay finite. The route lines are printed (run with ``-s``)."""
    if not torch.cuda.is_available():
        pytest.skip("needs a GPU")
    device = "cuda"
    model = _model("torch", device, hidden_size=128)
    batch = make_synthetic_packed_batch(device=device, pbc=True)
    routes = [
        Bf16Backbone(),
        FusedNorms(mode="kernel"),
        FusedSwiglu(mode="kernel", precision="bf16"),
        DoubleBackward(),
    ]
    lines = prepare_for_training(model, routes)
    for line in lines:
        print("ROUTE:", line)
    assert len(lines) == len(routes) and all(isinstance(line, str) and line for line in lines)
    assert "bf16" in lines[1] and "canonical" not in lines[1]
    assert "bf16-backbone" in lines[2]
    optimizer = torch.optim.SGD(model.parameters(), lr=1e-6)
    first = _step(model, batch, optimizer)
    second = _step(model, batch, optimizer)
    assert first != 0.0 and second != 0.0


def test_fused_bf16_kinds_refuse_a_model_without_the_policy():
    if not torch.cuda.is_available():
        pytest.skip("needs a GPU")
    model = _model("torch", "cuda", hidden_size=128)
    with pytest.raises(ValueError, match="Bf16Backbone"):
        FusedSwiglu(precision="bf16").apply(model)
    with pytest.raises(ValueError, match="Bf16Backbone"):
        FusedNorms(precision="bf16").apply(model)
