# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise a real shared-family FastF32 route through the public predictor."""

import copy
from dataclasses import replace

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from nvalchemi_models._kernels.fastf32 import linear as linear_api
from nvalchemi_models._kernels.fastf32.runtime import require_cute_runtime
from nvalchemi_models.execution import prepare_execution
from nvalchemi_models.potentials import PotentialRequest
from nvalchemi_models.runners import make_predictor
from tests.contracts.test_optimized_execution import (
    _batch,
    _BoundOwner,
    _OptimizedModel,
    _StaticOwner,
)


def _energy(linear, inputs):
    features = F.pad(inputs["edge_vectors"], (0, 125))
    return {"energy": linear(features).square().mean().reshape(1, 1)}


class _LinearFamily(_OptimizedModel):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(128, 128, bias=False)

    @property
    def device(self):
        return self.linear.weight.device

    def forward(self, inputs, *, halo=None):
        return _energy(self.linear, inputs)

    def _prepare_optimized_execution(self, *, example_inputs):
        return _LinearPacks(self)


class _LinearPacks(_StaticOwner):
    compilation = True

    def __init__(self, model, *, canonical_weight=None):
        super().__init__(model)
        if canonical_weight is None:
            # The compiled plan guards this exact registered tensor, not a
            # separate view into the native Linear parameter's storage.
            canonical_weight = model.linear.weight.detach().T.clone(
                memory_format=torch.contiguous_format
            )
        self.register_buffer("canonical_weight", canonical_weight, persistent=False)
        self.plan = linear_api.prepare_dense_linear(self.canonical_weight)

    def __deepcopy__(self, memo):
        # The complete compiler traces independently owned frozen state.
        # Rebuild the pointer-bound plan against the copied registered snapshot.
        duplicate = type(self)(
            copy.deepcopy(self.model, memo),
            canonical_weight=copy.deepcopy(self.canonical_weight, memo),
        )
        memo[id(self)] = duplicate
        return duplicate

    def _bind_optimized_execution(self, *, example_batch, request):
        return _LinearBound(self, example_batch)


class _LinearBound(_BoundOwner):
    def _prepare_optimized_batch(self, batch):
        return batch

    def _energy(self, inputs):
        return _energy(self.packs.plan, inputs)

    def _build_execution_operations(self, *, mode, state, example_inputs):
        (binding,) = super()._build_execution_operations(
            mode=mode, state=state, example_inputs=example_inputs
        )
        (operation,) = binding.alternatives
        return (replace(binding, alternatives=(replace(operation, name=self.packs.plan.backend),)),)


class _HostCapturePlan:
    """Expose the exact supplied source in FX without launching a CUDA kernel."""

    backend = "host-capture-probe"

    def __init__(self, source):
        self.source = source

    def __call__(self, features):
        return features @ self.source

    def _call_from_module(self, features, **kwargs):
        # The convenience adapter previously supplied an aliased transpose.
        return self(features)


@pytest.mark.compile
def test_complete_family_trace_owns_its_plan_source(monkeypatch):
    sources = []

    def host_plan(weight, **kwargs):
        sources.append(weight)
        return _HostCapturePlan(weight)

    monkeypatch.setattr(linear_api, "prepare_dense_linear", host_plan)
    monkeypatch.setattr(linear_api, "_require_cuda_tensor", lambda name, tensor: None)
    model = _LinearFamily().eval()
    with torch.no_grad():
        model.linear.weight.zero_()
        model.linear.weight[:, 0].fill_(0.25)
    batch = _batch()
    predictor = make_predictor(
        prepare_execution(model, mode="optimized"),
        batch,
        PotentialRequest(("energy", "forces")),
        compile_derivatives=True,
        auto_convert_inputs=True,
    )
    # Capture constructs a separate frozen plan, not an alias to the original.
    assert len(sources) == 2
    assert not torch._C._is_alias_of(*sources)
    actual = predictor(batch)
    torch.testing.assert_close(actual["energy"], torch.tensor([[0.0625]]))
    torch.testing.assert_close(
        actual["forces"], torch.tensor([[0.125, 0.0, 0.0], [-0.125, 0.0, 0.0]])
    )


@pytest.mark.compile
@pytest.mark.parametrize(
    "compile_derivatives", (False, True), ids=("compiled-forward", "compiled-derivatives")
)
@pytest.mark.parametrize(
    "architecture",
    (
        pytest.param((8, 0), marks=pytest.mark.exact_capability(8, 0)),
        pytest.param((9, 0), marks=pytest.mark.exact_capability(9, 0)),
    ),
)
def test_optimized_family_fastf32_inductor_dispatches_forward_and_adjoint(
    architecture, compile_derivatives
):
    device = torch.device("cuda", torch.cuda.current_device())
    assert torch.cuda.get_device_capability(device) == architecture
    require_cute_runtime(device)
    model = _LinearFamily().to(device).eval()
    generator = torch.Generator(device=device).manual_seed(602481)
    with torch.no_grad():
        model.linear.weight.copy_(torch.rand((128, 128), device=device, generator=generator) - 0.5)
    batch = {
        **{name: value.to(device) for name, value in _batch().items()},
        "cell": (torch.eye(3, device=device) * 3).reshape(1, 3, 3),
        "pbc": torch.ones((1, 3), device=device, dtype=torch.bool),
        "edge_shifts": torch.tensor([[1, 0, 0], [-1, 0, 0]], device=device),
    }
    request = PotentialRequest(("energy", "forces", "stress"))
    prepared = prepare_execution(model, mode="optimized")
    predictor = make_predictor(
        prepared,
        batch,
        request,
        compile_derivatives=compile_derivatives,
        auto_convert_inputs=True,
    )
    canonical = make_predictor(model, batch, request, auto_convert_inputs=True)
    assert prepared.report.selected_implementations == ()
    (backend,) = predictor.report.selected_implementations
    assert backend.startswith("bf16x6_grouped_")

    old_precision = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    try:
        for repeats in (32, 33):
            live = {
                **batch,
                "edge_index": batch["edge_index"].repeat(1, repeats).flip(1),
                "edge_shifts": batch["edge_shifts"].repeat(repeats, 1).flip(0),
            }
            expected = canonical(live)
            for name, value in predictor(live).items():
                torch.testing.assert_close(value, expected[name], rtol=2e-5, atol=5e-6)
        # A warmed replay must execute both registered CUDA ops, not match the
        # reference through a canonical fallback or an eager Python plan.
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as replay:
            predictor(live)
        kernels = {event.key for event in replay.key_averages()}
        assert "nvalchemi_models::_fastf32_grouped_linear" in kernels
        assert "nvalchemi_models::_fastf32_grouped_linear_dx" in kernels
    finally:
        torch.set_float32_matmul_precision(old_precision)
        torch.compiler.reset()
