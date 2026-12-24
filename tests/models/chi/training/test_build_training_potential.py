# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A network built for training carries the requested run-time options on its modules, and the energy-only forward leaves a registered
force backward in place."""

from __future__ import annotations

import pytest
import torch

from nvalchemi_models.models.chi._layers.linear.layer_linear import Bf16wLayerLinear
from nvalchemi_models.models.chi._network import ChiForAtomisticsBase
from nvalchemi_models.models.chi._settings import ChiSettings
from nvalchemi_models.models.chi.training import (
    ChiRuntimeOptions,
    build_training_potential,
    node_representations,
    training_runtime,
    without_force_vjp,
)
from tests.models.chi.conftest import (
    _tiny_chi_config_kwargs,
    make_synthetic_packed_batch,
    make_tiny_gradient_heads,
)


def _construction():
    return ChiSettings(**_tiny_chi_config_kwargs(heads=make_tiny_gradient_heads())).construction


def _attention_modules(net):
    return [
        m
        for m in net.modules()
        if hasattr(m, "kernel_precision") and hasattr(m, "list_attn_capacity")
    ]


def test_the_default_runtime_is_the_bf16_line_on_the_torch_gemm():
    net = build_training_potential(_construction(), device="cpu")
    assert isinstance(net, ChiForAtomisticsBase) and net.training
    mods = _attention_modules(net)
    assert mods and all(m.kernel_precision == "bf16" for m in mods)
    assert not any(isinstance(m, Bf16wLayerLinear) for m in net.modules())


def test_the_high_precision_runtime_binds_the_six_term_line_and_bf16_weight_linears():
    net = build_training_potential(
        _construction(), training_runtime(high_precision=True), device="cpu"
    )
    mods = _attention_modules(net)
    assert mods and all(m.kernel_precision == "six_term" for m in mods)
    assert any(
        isinstance(m, Bf16wLayerLinear) for m in net.modules()
    )  # the modules, not the record
    assert net.config.linear_gemm_impl == "bf16w"


def test_an_explicit_option_wins_over_the_class_and_every_option_is_validated():
    runtime = training_runtime(high_precision=True, linear_gemm_impl="torch")
    assert runtime.kernel_precision == "six_term" and runtime.linear_gemm_impl == "torch"
    assert isinstance(runtime, ChiRuntimeOptions)
    with pytest.raises(ValueError):
        training_runtime(kernel_precision="bf16x6")


def test_only_a_construction_record_builds():
    with pytest.raises(TypeError):
        build_training_potential({"hidden_size": 64})


class _CountingVjp:
    def __init__(self):
        self.calls = 0

    def run_backbone(self, model, *args):
        self.calls += 1
        raise AssertionError("the force vjp must not run inside without_force_vjp")


def test_the_energy_only_forward_skips_the_registered_force_vjp_and_restores_it():
    net = build_training_potential(_construction(), device="cpu")
    vjp = _CountingVjp()
    net.set_force_vjp(vjp)
    batch = make_synthetic_packed_batch()
    reps = node_representations(net, batch)
    assert isinstance(reps, torch.Tensor) and reps.shape[0] == batch.atom_mask.shape[0]
    assert vjp.calls == 0 and net.force_vjp is vjp
    with pytest.raises(RuntimeError, match="boom"), without_force_vjp(net):
        assert net.force_vjp is None
        raise RuntimeError("boom")
    assert net.force_vjp is vjp
