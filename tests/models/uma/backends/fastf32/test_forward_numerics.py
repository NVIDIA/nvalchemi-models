# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0
"""Roundoff-sensitive forward contracts shared by the optimized UMA specs."""

from __future__ import annotations

import copy

import pytest
import torch

from nvalchemi_models.models.uma import UMAConfig, UMAModel
from nvalchemi_models.nn._o3.rotation import SO3WignerRotation
from tests.models.uma.backends.fastf32 import test_activation as activation_tests


@pytest.fixture
def fake_backend(monkeypatch):
    return activation_tests.fake_backend.__wrapped__(monkeypatch)


def test_optimized_energy_scales_after_fp64_pooling():
    config = UMAConfig(
        element_table_size=10,
        num_experts=2,
        energy_scale=(0.1,),
        self_atomic_energies=((0.125,) * 10,),
        system_energy_offset=(0.25,),
    )
    model = UMAModel(config, device="cpu")
    neural = torch.tensor([16_777_216.0, 1.0, -16_777_216.0], requires_grad=True)
    atomic, total = model._pool_optimized_energy(
        neural,
        torch.tensor([1, 1, 1], dtype=torch.int32),
        torch.tensor([0, 0, 0], dtype=torch.int32),
        torch.tensor([0, 3], dtype=torch.int32),
        torch.tensor(0, dtype=torch.int32),
    )
    scale = model.energy_head.scale[0]
    assert atomic.dtype == total.dtype == torch.float64
    torch.testing.assert_close(total[0], scale.double() + 0.625, atol=0, rtol=0)
    (gradient,) = torch.autograd.grad(total.sum(), neural)
    torch.testing.assert_close(gradient, scale.expand_as(neural), atol=0, rtol=0)


def test_optimized_cutoff_requires_original_buffers_at_preparation(fake_backend):
    model = activation_tests._model()
    model.backbone.envelope.order.fill_(3)
    with pytest.raises(ValueError, match="envelope buffers"):
        activation_tests._execution(model)


def test_optimized_cutoff_guard_survives_copy_and_rejects_mutation(fake_backend):
    bound = activation_tests._bound(activation_tests._execution())._call_model
    duplicate = copy.deepcopy(bound)
    duplicate._validate_optimized_context()
    duplicate.model.backbone.envelope.order.fill_(3)
    with pytest.raises(RuntimeError, match="envelope changed"):
        duplicate._validate_optimized_context()
    bound._validate_optimized_context()


@pytest.mark.parametrize("random_gamma", [False, True])
def test_random_wigner_roll_is_training_only(fake_backend, monkeypatch, random_gamma):
    model = (
        UMAModel(
            UMAConfig(element_table_size=10, num_experts=2, random_gamma=random_gamma), device="cpu"
        )
        .eval()
        .requires_grad_(False)
    )
    bound = activation_tests._bound(activation_tests._execution(model))
    batch = activation_tests._batch()
    rolls = []
    original_blocks = SO3WignerRotation._blocks

    def record_roll(self, vectors, gamma):
        rolls.append(gamma)
        return original_blocks(self, vectors, gamma)

    monkeypatch.setattr(SO3WignerRotation, "_blocks", record_roll)
    with torch.random.fork_rng(devices=[]):
        before = torch.get_rng_state()
        activation_tests._evaluate(model, batch)
        activation_tests._evaluate(bound, batch)
        assert rolls == [None, None]
        assert torch.equal(torch.get_rng_state(), before)

        activation_tests._evaluate(model.train(), batch)
        assert (rolls[-1] is not None) is random_gamma
