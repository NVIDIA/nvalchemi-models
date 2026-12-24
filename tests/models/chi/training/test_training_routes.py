# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The training-route seam: ``prepare_for_training`` and the weight-gradient kernel registration of the bf16w linears."""

from __future__ import annotations

from dataclasses import dataclass

import pytest
import torch

from nvalchemi_models.models.chi._layers.linear import layer_linear as bl
from nvalchemi_models.models.chi._training.routes import TrainingRoute, prepare_for_training


@dataclass(frozen=True)
class _Recorder:
    name: str
    log: list

    def apply(self, model: torch.nn.Module) -> str:
        self.log.append((self.name, model.training))
        return f"{self.name}: applied"


def test_prepare_for_training_sets_train_mode_and_applies_the_routes_in_order():
    model = torch.nn.Linear(4, 4).eval()
    log: list = []
    lines = prepare_for_training(model, [_Recorder("first", log), _Recorder("second", log)])
    assert model.training
    assert lines == ["first: applied", "second: applied"]
    assert log == [("first", True), ("second", True)]


def test_prepare_for_training_without_routes_only_sets_train_mode_and_keeps_trainability():
    model = torch.nn.Linear(4, 4).eval()
    model.weight.requires_grad_(False)
    assert prepare_for_training(model) == []
    assert model.training and not model.weight.requires_grad and model.bias.requires_grad


def test_an_object_without_apply_is_not_a_route():
    assert not isinstance(object(), TrainingRoute)
    with pytest.raises(TypeError, match="not a TrainingRoute"):
        prepare_for_training(torch.nn.Linear(2, 2), [object()])  # type: ignore[list-item]


def _grads(w, x, gy):
    out = bl.bf16w_linear(x, w)
    out.backward(gy)
    return w.grad.clone()


def test_a_registered_weight_gradient_kernel_serves_what_it_admits_and_torch_the_rest():
    torch.manual_seed(0)
    x = torch.randn(6, 16)
    gy = torch.randn(6, 8)
    w = (torch.randn(8, 16) * 0.2).requires_grad_(True)
    want = _grads(w, x, gy)
    calls = []

    def kernel(g, a):
        calls.append(tuple(g.shape))
        return g.float().t() @ a.float() * 2.0 if g.shape[0] == 6 else None

    try:
        bl.register_weight_gradient_kernel(kernel)
        w.grad = None
        got = _grads(w, x, gy)
        torch.testing.assert_close(
            got, 2.0 * want, rtol=1e-5, atol=1e-6
        )  # the kernel's result is used
        assert calls == [(6, 8)]
        w.grad = None
        x2, gy2 = torch.randn(5, 16), torch.randn(5, 8)  # not admitted: the torch route
        torch.testing.assert_close(_grads(w, x2, gy2), gy2.t() @ x2, rtol=1e-5, atol=1e-6)
    finally:
        bl.register_weight_gradient_kernel(None)
    w.grad = None
    torch.testing.assert_close(_grads(w, x, gy), want, rtol=1e-6, atol=1e-7)
