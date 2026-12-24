# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""LoRA on the bf16 backbone (``Bf16Backbone`` with LoRA-parametrized decoder linears): the route applies, the composed weight
``W + scale * B @ A`` is what every GEMM rounds, the weight gradients reach the adapter factors only, and the frozen base stays its
rounded start."""

from __future__ import annotations

import pytest
import torch
from torch.nn.utils import parametrize

from nvalchemi_models.models.chi._layers.lora import LoRAConfig, apply_lora, lora_modules
from nvalchemi_models.models.chi._training.bf16_backbone_modules import (
    Bf16Backbone,
    Bf16OutProjection,
    round_weights_to_bf16_,
)
from nvalchemi_models.models.chi._training.routes import prepare_for_training
from tests.models.chi.training.test_bf16_backbone import _batch_of_two, _layers, _model

LORA = LoRAConfig(rank=4, alpha=8.0)


def _lora_model(gradient: bool, *, random_b: bool):
    model = _model(gradient)
    apply_lora(model, LORA, seed=7)
    if random_b:
        g = torch.Generator().manual_seed(11)
        with torch.no_grad():
            for lw in lora_modules(model).values():
                lw.B.copy_(torch.randn(lw.B.shape, generator=g) * 0.05)
    return model


def _loss(model, batch):
    out = model(batch)
    real = batch.atom_mask.bool()
    e, f = out["energy"]["energy"], out["forces"]["forces"][real]
    return e, f, f.square().sum() + e.square().sum()


def _merged_twin(lora_model, gradient: bool):
    """The plain model whose decoder weights are the LoRA model's composed weights (the same fp32 / fp64 values)."""
    plain = _model(gradient)
    with torch.no_grad():
        for name in lora_modules(lora_model):
            plain.get_submodule(name).weight.copy_(lora_model.get_submodule(name).weight)
    return plain


def test_the_route_applies_to_a_lora_network_and_keeps_the_parametrizations():
    model = _lora_model(False, random_b=True)
    names = sorted(lora_modules(model))
    line = prepare_for_training(model, [Bf16Backbone()])[0]
    assert "bf16 backbone" in line
    assert sorted(lora_modules(model)) == names
    mods = lora_modules(model)
    for layer in _layers(model):
        o = layer.self_attn.o_proj
        assert isinstance(o, Bf16OutProjection) and parametrize.is_parametrized(o, "weight")
        lw = mods[_name(model, o)]
        assert torch.equal(o.weight, lw(o.parametrizations.weight.original))  # the composed weight


def _name(model, mod):
    return next(n for n, m in model.named_modules() if m is mod)


def test_removing_the_parametrization_leaves_a_plain_route_module():
    model = _lora_model(False, random_b=True)
    prepare_for_training(model, [Bf16Backbone()])
    o = _layers(model)[0].self_attn.o_proj
    want = o.weight.detach().clone()
    parametrize.remove_parametrizations(o, "weight", leave_parametrized=True)
    assert type(o) is Bf16OutProjection and torch.equal(o.weight, want)


@pytest.mark.parametrize("gradient", [False, True])
def test_a_zero_adapter_is_the_plain_bf16_backbone_network_bitwise(gradient):
    batch = _batch_of_two()
    lora, plain = _lora_model(gradient, random_b=False), _model(gradient)
    for m in (lora, plain):
        prepare_for_training(m, [Bf16Backbone()])
        round_weights_to_bf16_(m)
    e0, f0, _ = _loss(plain, batch)
    e1, f1, _ = _loss(lora, batch)
    assert torch.equal(e0, e1) and torch.equal(f0, f1)


@pytest.mark.parametrize("gradient", [False, True])
def test_the_lora_network_is_its_merged_twin_forward_and_backward(gradient):
    """Forward: bitwise (the same composed weight, rounded once per GEMM). Backward: the adapter gradients are the chain rule of the
    twin's composed-weight gradient, dB = s dW A^T and dA = s B^T dW, within fp32 reassociation (rel 1e-5: the CPU route is
    deterministic, same-route repeats are bitwise, so the bar is the reassociation of the two products only)."""
    batch = _batch_of_two()
    lora = _lora_model(gradient, random_b=True)
    twin = _merged_twin(lora, gradient)
    for m in (lora, twin):
        prepare_for_training(m, [Bf16Backbone()])
    e0, f0, l0 = _loss(twin, batch)
    e1, f1, l1 = _loss(lora, batch)
    assert torch.equal(e0, e1) and torch.equal(f0, f1)
    l0.backward()
    l1.backward()
    for name, lw in lora_modules(lora).items():
        dw = twin.get_submodule(name).weight.grad.float()
        want_b, want_a = lw.scale * dw @ lw.A.detach().T, lw.scale * lw.B.detach().T @ dw
        torch.testing.assert_close(
            lw.B.grad, want_b, rtol=1e-5, atol=1e-7 * float(want_b.abs().max())
        )
        torch.testing.assert_close(
            lw.A.grad, want_a, rtol=1e-5, atol=1e-7 * float(want_a.abs().max())
        )


@pytest.mark.parametrize("gradient", [False, True])
def test_the_weight_gradients_reach_the_adapter_factors_and_nothing_else(gradient):
    batch = _batch_of_two()
    model = _lora_model(gradient, random_b=True)
    for p in model.parameters():
        p.requires_grad_(False)
    for lw in lora_modules(model).values():
        lw.A.requires_grad_(True)
        lw.B.requires_grad_(True)
    prepare_for_training(model, [Bf16Backbone()])
    round_weights_to_bf16_(model)
    _loss(model, batch)[2].backward()
    got = {n for n, p in model.named_parameters() if p.grad is not None}
    want = {n for n, _ in model.named_parameters() if n.endswith((".A", ".B"))}
    assert got == want and want
    assert all(
        torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0
        for n, p in model.named_parameters()
        if n in want
    )


def test_the_frozen_base_stays_its_rounded_start_over_training_steps():
    batch = _batch_of_two()
    model = _lora_model(False, random_b=True)
    prepare_for_training(model, [Bf16Backbone()])
    n = round_weights_to_bf16_(model)
    bases = {
        n_: lin.parametrizations.weight.original.detach().clone()
        for n_, lin in _parametrized(model)
    }
    factors = {
        n_: (lw.A.detach().clone(), lw.B.detach().clone()) for n_, lw in lora_modules(model).items()
    }
    params = [p for lw in lora_modules(model).values() for p in (lw.A, lw.B)]
    opt = torch.optim.AdamW(params, lr=1e-3)
    for _ in range(3):
        opt.zero_grad()
        _loss(model, batch)[2].backward()
        opt.step()
    for n_, lin in _parametrized(model):
        assert torch.equal(lin.parametrizations.weight.original, bases[n_]), n_
    assert all(not torch.equal(lw.B, factors[n_][1]) for n_, lw in lora_modules(model).items())
    assert n > 0


def _parametrized(model):
    return [(n, m) for n, m in model.named_modules() if parametrize.is_parametrized(m, "weight")]


def test_round_weights_rounds_the_frozen_base_never_the_factors():
    model = _lora_model(False, random_b=True)
    prepare_for_training(model, [Bf16Backbone()])
    before_base = {
        n: m.parametrizations.weight.original.detach().clone() for n, m in _parametrized(model)
    }
    before_ab = {
        n: (lw.A.detach().clone(), lw.B.detach().clone()) for n, lw in lora_modules(model).items()
    }
    round_weights_to_bf16_(model)
    for n, m in _parametrized(model):
        w = before_base[n]
        assert torch.equal(m.parametrizations.weight.original, w.to(torch.bfloat16).to(w.dtype)), n
    for n, lw in lora_modules(model).items():
        assert torch.equal(lw.A, before_ab[n][0]) and torch.equal(lw.B, before_ab[n][1]), n


def test_the_route_still_refuses_another_parametrization():
    model = _model(False)

    class Scale(torch.nn.Module):
        def forward(self, w):
            return 2.0 * w

    parametrize.register_parametrization(_layers(model)[0].self_attn.q_proj, "weight", Scale())
    with pytest.raises(NotImplementedError, match="LoRA-parametrized"):
        Bf16Backbone().apply(model)
