# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""LoRA on the bf16 backbone on a GPU, with the training kernels on top (fused bf16 norms, fused SwiGLU, the kernel double
backward): the LoRA network against its merged twin (the plain network whose decoder weights are the composed fp32 weights).

Forward bars come from the same-route repeat floor, measured first in the same process (the twin run twice on the same batch):
energy / forces within 2x that floor. The forces are not bitwise run to run on the GPU, so a zero adapter is held to the same bar.
Adapter gradients are checked elementwise against the chain rule, evaluated in fp64, of the composed-weight gradient G of
the same LoRA run (captured on the parametrization output): dB = s G A^T, dA = s B^T G, within the fp32 dot-product bound
2 (K + 2) u (s |G| |A|^T) with K the reduction length and u = 2^-24. No run-to-run floor enters that check. Run with ``-s`` to print the measured numbers."""

from __future__ import annotations

import pytest
import torch

from nvalchemi_models.models.chi._backends.cute.training.double_backward import DoubleBackward
from nvalchemi_models.models.chi._backends.cute.training.fused_norms import FusedNorms
from nvalchemi_models.models.chi._backends.cute.training.fused_swiglu import FusedSwiglu
from nvalchemi_models.models.chi._layers.lora import LoRAConfig, apply_lora, lora_modules
from nvalchemi_models.models.chi._training.bf16_backbone_modules import (
    Bf16Backbone,
    round_weights_to_bf16_,
)
from nvalchemi_models.models.chi._training.routes import prepare_for_training
from tests.models.chi.conftest import make_synthetic_packed_batch
from tests.models.chi.training.test_training_recipes_end_to_end import _model

pytestmark = pytest.mark.cuda

LORA = LoRAConfig(rank=4, alpha=8.0)


def _routes():
    return [
        Bf16Backbone(),
        FusedNorms(mode="kernel"),
        FusedSwiglu(mode="kernel", precision="bf16"),
        DoubleBackward(),
    ]


def _rel(a, b):
    return float((a - b).abs().max() / b.abs().max().clamp_min(1e-30))


def _pair(random_b: bool):
    lora = _model("torch", "cuda", hidden_size=128)
    apply_lora(lora, LORA, seed=7)
    if random_b:
        g = torch.Generator(device="cuda").manual_seed(11)
        with torch.no_grad():
            for lw in lora_modules(lora).values():
                lw.B.copy_(torch.randn(lw.B.shape, generator=g, device="cuda") * 0.05)
    twin = _model("torch", "cuda", hidden_size=128)
    for m in (lora, twin):
        prepare_for_training(m, _routes())
        round_weights_to_bf16_(m)
    with (
        torch.no_grad()
    ):  # after the round: the twin's weight is the composed weight the LoRA GEMMs read
        for name in lora_modules(lora):
            twin.get_submodule(name).weight.copy_(lora.get_submodule(name).weight)
    return lora, twin


def _run(model, batch):
    model.zero_grad(set_to_none=True)
    out = model(batch)
    real = batch.atom_mask.bool()
    e, f = out["energy"]["energy"], out["forces"]["forces"][real]
    (f.square().sum() + e.square().sum()).backward()
    return e.detach().clone(), f.detach().clone()


@pytest.fixture
def gpu():
    if not torch.cuda.is_available():
        pytest.skip("needs a GPU")


def test_the_lora_network_is_its_merged_twin_on_the_training_kernels(gpu):
    batch = make_synthetic_packed_batch(device="cuda", pbc=True)
    lora, twin = _pair(random_b=True)
    names = list(lora_modules(lora))
    e0, f0 = _run(twin, batch)
    dw0 = {n: twin.get_submodule(n).weight.grad.clone() for n in names}
    e1, f1 = _run(twin, batch)
    dw1 = {n: twin.get_submodule(n).weight.grad.clone() for n in names}
    floor = {
        "energy": _rel(e1, e0),
        "forces": _rel(f1, f0),
        "dW": max(_rel(dw1[n], dw0[n]) for n in names),  # reported, not in a bar
    }
    seen = {}  # the composed-weight gradient G of THIS LoRA run, summed over every read of the parametrized weight

    def _capture(name):
        def hook(_mod, _inp, out):
            if out.requires_grad:
                out.register_hook(
                    lambda g: seen.__setitem__(name, seen.get(name, 0) + g.detach().double())
                )

        return hook

    handles = [lw.register_forward_hook(_capture(n)) for n, lw in lora_modules(lora).items()]
    el, fl = _run(lora, batch)
    for h in handles:
        h.remove()
    got = {
        "energy": _rel(el, e0),
        "forces": _rel(fl, f0),
        "G vs twin dW": max(_rel(seen[n], dw0[n].double()) for n in names),  # reported
    }
    u = 2.0**-24
    worst_a = worst_b = 0.0  # the error as a fraction of the fp32 dot-product bound (pass <= 1)
    for n, lw in lora_modules(lora).items():
        g, a, bf, sc = seen[n], lw.A.detach().double(), lw.B.detach().double(), lw.scale
        want_b, want_a = sc * g @ a.T, sc * bf.T @ g
        bound_b = 2 * (a.shape[1] + 2) * u * (sc * g.abs() @ a.abs().T)
        bound_a = 2 * (g.shape[0] + 2) * u * (sc * bf.abs().T @ g.abs())
        err_b = (lw.B.grad.double() - want_b).abs()
        err_a = (lw.A.grad.double() - want_a).abs()
        worst_b = max(worst_b, float((err_b / bound_b.clamp_min(1e-300)).max()))
        worst_a = max(worst_a, float((err_a / bound_a.clamp_min(1e-300)).max()))
    print(
        f"LORA_GPU floor {floor} | lora vs twin {got} | dA err/bound {worst_a:.3f} dB err/bound {worst_b:.3f}"
    )
    for k in ("energy", "forces"):
        assert got[k] <= 2 * floor[k], (k, got[k], floor[k])
    assert worst_a <= 1.0 and worst_b <= 1.0


def test_a_zero_adapter_is_the_plain_network_on_the_training_kernels(gpu):
    batch = make_synthetic_packed_batch(device="cuda", pbc=True)
    lora, twin = _pair(random_b=False)
    e0, f0 = _run(twin, batch)
    reps = [_run(twin, batch) for _ in range(3)]  # the floor is the worst of three repeats
    floor = (max(_rel(e, e0) for e, _ in reps), max(_rel(f, f0) for _, f in reps))
    e2, f2 = _run(lora, batch)
    got = (_rel(e2, e0), _rel(f2, f0))
    print(f"LORA_GPU_ZERO floor (E, F) {floor} | zero adapter vs plain {got}")
    assert got[0] <= 2 * floor[0] and got[1] <= 2 * floor[1]


def test_only_the_adapter_factors_get_a_gradient_and_the_base_stays_rounded(gpu):
    batch = make_synthetic_packed_batch(device="cuda", pbc=True)
    lora, _ = _pair(random_b=True)
    for p in lora.parameters():
        p.requires_grad_(False)
    params = [p for lw in lora_modules(lora).values() for p in (lw.A, lw.B)]
    for p in params:
        p.requires_grad_(True)
    base = {n: p.detach().clone() for n, p in lora.named_parameters() if not p.requires_grad}
    opt = torch.optim.AdamW(params, lr=1e-3)
    for _ in range(3):
        opt.zero_grad(set_to_none=True)
        _run(lora, batch)
        got = {n for n, p in lora.named_parameters() if p.grad is not None}
        assert got == {n for n, p in lora.named_parameters() if p.requires_grad}
        opt.step()
    for n, p in lora.named_parameters():
        if n in base:
            assert torch.equal(p, base[n]), n
