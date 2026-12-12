# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Cached W1 ownership and compact RBF adjoints on the matched native backends."""

from __future__ import annotations

from dataclasses import replace

import pytest
import torch

from nvalchemi_models._kernels.fastf32.linear.plan import _CallCounters, _TensorGuard
from nvalchemi_models.models.uma._kernels.dual_radial_w1 import (
    DUAL_RADIAL_W1_SM80_BACKEND,
    DUAL_RADIAL_W1_SM90_BACKEND,
    PreparedUMADualRadialW1,
    prepare_uma_dual_radial_w1,
)
from nvalchemi_models.models.uma._kernels.radial_element_partials import PreparedElementPartials
from nvalchemi_models.models.uma._kernels.radial_rbf_adjoint import apply_rbf_components
from nvalchemi_models.models.uma._kernels.spec import UMA_S


def _stateless_element_module(cache):
    class ElementModule(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.source = cache.source_parameter
            self.target = cache.target_parameter

        def forward(self, rbf):
            cache.validate(cache.plan, self.source, self.target)
            return rbf + self.source.sum() * 0.0 + self.target.sum() * 0.0

    return ElementModule()


def _trace_stateless(module, *, source=None, target=None, tracing_mode="symbolic"):
    from torch.func import functional_call
    from torch.fx.experimental.proxy_tensor import make_fx

    def call(rbf, source, target):
        return functional_call(module, {"source": source, "target": target}, (rbf,))

    values = torch.randn(3, 32)
    source = module.source if source is None else source
    target = module.target if target is None else target
    graph = make_fx(call, tracing_mode=tracing_mode)(values, source, target)
    return graph, values


def assert_bf16x6_close(actual, expected):
    """Retain the donor's maximum and aggregate error budgets."""
    assert actual.shape == expected.shape
    assert bool(torch.isfinite(actual).all())
    assert bool(torch.isfinite(expected).all())
    delta = actual.detach().double() - expected.detach().double()
    relative = torch.linalg.vector_norm(delta) / torch.linalg.vector_norm(
        expected.detach().double()
    ).clamp_min(1.0e-300)
    assert float(relative) <= 2.0e-5
    assert float(delta.abs().max()) <= 5.0e-5


@pytest.fixture()
def host_cache():
    # Only ownership/version validation is exercised here. Real preparation and
    # arithmetic use the public factory in native_cache below, on each GPU.
    packed = torch.zeros(15, 128, 128, dtype=torch.bfloat16)
    canonical = torch.zeros(288, 128)
    plan = PreparedUMADualRadialW1(
        spec=UMA_S,
        _forward_big=packed,
        _forward_small=torch.zeros(30, 128, 128, dtype=torch.bfloat16),
        _backward_big=torch.zeros_like(packed),
        _backward_small=torch.zeros(30, 128, 128, dtype=torch.bfloat16),
        _bias=torch.zeros(640),
        _source_guards=(_TensorGuard.capture("canonical_weight", canonical),),
        _derived_guards=(_TensorGuard.capture("packed_weight", packed),),
        _counters=_CallCounters(),
    )
    cache = PreparedElementPartials.__new__(PreparedElementPartials)
    cache.plan = plan
    cache.source_parameter = torch.nn.Parameter(torch.zeros(4, 128), requires_grad=False)
    cache.target_parameter = torch.nn.Parameter(torch.zeros(4, 128), requires_grad=False)
    cache.embedding_guards = tuple(
        _TensorGuard.capture(name, tensor)
        for name, tensor in (
            ("source_embedding", cache.source_parameter),
            ("target_embedding", cache.target_parameter),
        )
    )
    cache.table = torch.zeros(4, 8, 640)
    cache.table_guards = (_TensorGuard.capture("element_partials", cache.table),)
    return cache, canonical


@pytest.mark.parametrize(
    "change",
    [
        "mutate_source",
        "mutate_target",
        "mutate_table",
        "mutate_canonical",
        "mutate_pack",
        "replace_source",
        "replace_target",
        "replace_plan",
    ],
)
def test_cached_w1_rejects_stale_embeddings_table_or_plan(host_cache, change):
    cache, canonical = host_cache
    plan, source, target = cache.plan, cache.source_parameter, cache.target_parameter
    cache.validate(plan, source, target)
    if change == "mutate_source":
        source.add_(1)
    elif change == "mutate_target":
        target.add_(1)
    elif change == "mutate_table":
        cache.table.add_(1)
    elif change == "mutate_canonical":
        canonical.add_(1)
    elif change == "mutate_pack":
        plan._forward_big.add_(1)
    elif change == "replace_source":
        source = source.detach().clone()
    elif change == "replace_target":
        target = target.detach().clone()
    else:
        plan = replace(plan)
    with pytest.raises(RuntimeError, match="modified after preparation|identity changed"):
        cache.validate(plan, source, target)


def test_cached_w1_rejects_embeddings_unfrozen_after_preparation(host_cache):
    cache, _ = host_cache
    cache.source_parameter.requires_grad_(True)
    with pytest.raises(ValueError, match="frozen embedding parameters"):
        cache.validate(cache.plan, cache.source_parameter, cache.target_parameter)


@pytest.mark.parametrize("tracing_mode", ("fake", "symbolic"))
def test_real_validator_accepts_original_frozen_parameters_in_stateless_symbolic_trace(
    host_cache,
    tracing_mode,
):
    cache, _ = host_cache
    module = _stateless_element_module(cache)
    graph, values = _trace_stateless(module, tracing_mode=tracing_mode)
    torch.testing.assert_close(graph(values, module.source, module.target), values)
    assert module.source is cache.source_parameter
    assert module.target is cache.target_parameter


@pytest.mark.parametrize("parameter", ("source", "target"))
@pytest.mark.parametrize("shared_storage", (False, True))
def test_stateless_symbolic_trace_rejects_replacement_parameter_identity(
    host_cache,
    parameter,
    shared_storage,
):
    cache, _ = host_cache
    module = _stateless_element_module(cache)
    replacement = getattr(module, parameter).detach()
    if not shared_storage:
        replacement = replacement.clone()
    with pytest.raises(RuntimeError, match="identity changed"):
        _trace_stateless(module, **{parameter: replacement})


@pytest.mark.parametrize("parameter", ("source", "target"))
def test_stateless_symbolic_trace_keeps_eager_embedding_version_guards(host_cache, parameter):
    cache, _ = host_cache
    module = _stateless_element_module(cache)
    getattr(module, parameter).add_(1.0)
    with pytest.raises(RuntimeError, match="modified after preparation"):
        _trace_stateless(module)


def test_mutation_after_stateless_trace_is_rejected_at_eager_prepared_boundary(host_cache):
    cache, _ = host_cache
    module = _stateless_element_module(cache)
    _trace_stateless(module)
    module.source.add_(1.0)
    with pytest.raises(RuntimeError, match="source_embedding.*modified after preparation"):
        cache.validate(cache.plan, module.source, module.target)


@pytest.mark.parametrize("tracing_mode", ("fake", "symbolic"))
def test_real_element_custom_op_and_rbf_adjoint_trace_through_stateless_module(
    host_cache,
    tracing_mode,
):
    from torch.func import functional_call
    from torch.fx.experimental.proxy_tensor import make_fx

    cache, _ = host_cache

    class ElementModule(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.source, self.target = cache.source_parameter, cache.target_parameter

        def forward(self, rbf, ids):
            return cache(
                rbf,
                ids,
                ids,
                plan=cache.plan,
                source_parameter=self.source,
                target_parameter=self.target,
            )

    module = ElementModule()

    def first_derivative(rbf, ids, source, target):
        edge, message = functional_call(module, {"source": source, "target": target}, (rbf, ids))
        gradient = torch.autograd.grad(edge.sum() + message.sum(), rbf)[0]
        return edge, message, gradient

    graph = make_fx(
        first_derivative,
        tracing_mode=tracing_mode,
        _allow_non_fake_inputs=True,
    )(
        torch.randn(3, 32, requires_grad=True),
        torch.zeros(3, dtype=torch.int64),
        module.source,
        module.target,
    )
    operations = {node.target: node for node in graph.graph.nodes if node.op == "call_function"}
    forward = operations[torch.ops.nvalchemi_models._fastf32_uma_element_w1.default]
    backward = operations[torch.ops.nvalchemi_models._fastf32_uma_rbf_w1_dx.default]
    assert tuple(value.shape for value in forward.meta["val"]) == ((3, 128), (3, 512))
    assert backward.meta["val"].shape == (3, 32)


@pytest.fixture(params=[(8, 0), (9, 0)], ids=["sm80", "sm90"])
def native_cache(request):
    if not torch.cuda.is_available():
        pytest.skip("native SM80 or SM90 CUDA device required")
    capability = torch.cuda.get_device_capability()
    if capability != request.param:
        pytest.skip(f"requires {request.param}, actual device is {capability}")
    generator = torch.Generator(device="cuda").manual_seed(20261117)
    edge_weight = torch.randn(288, 128, device="cuda", generator=generator) / 288**0.5
    message_weight = torch.randn(288, 512, device="cuda", generator=generator) / 288**0.5
    plan = prepare_uma_dual_radial_w1(
        edge_weight,
        torch.randn(128, device="cuda", generator=generator) * 0.02,
        message_weight,
        torch.randn(512, device="cuda", generator=generator) * 0.02,
    )
    source = torch.nn.Parameter(
        torch.randn(4, 128, device="cuda", generator=generator) * 0.2,
        requires_grad=False,
    )
    target = torch.nn.Parameter(
        torch.randn(4, 128, device="cuda", generator=generator) * 0.2,
        requires_grad=False,
    )
    expected_backend = (
        DUAL_RADIAL_W1_SM80_BACKEND if capability == (8, 0) else DUAL_RADIAL_W1_SM90_BACKEND
    )
    assert plan.backend == expected_backend
    return (
        plan,
        source,
        target,
        PreparedElementPartials(plan, source, target),
        generator,
    )


@pytest.mark.cuda()
def test_cached_w1_and_compact_adjoint_match_full_public_operator(native_cache):
    plan, source, target, cache, generator = native_cache
    # The same frozen table and plan serve both changing edge counts and IDs.
    for rows in (0, 1, 63, 64, 65, 129):
        rbf = (torch.randn(rows, 32, device="cuda", generator=generator) * 0.2).requires_grad_()
        ids = torch.arange(rows, device="cuda", dtype=torch.int64)
        previous = None
        for shift in (0, 1):
            source_ids, target_ids = (ids + shift) % 4, (3 - ids + 2 * shift) % 4
            source_z, target_z = source[source_ids], target[target_ids]
            full_source = torch.cat((rbf.detach(), source_z, target_z), dim=1).requires_grad_()
            full = plan(full_source)
            cached = cache(
                rbf,
                source_ids,
                target_ids,
                plan=plan,
                source_parameter=source,
                target_parameter=target,
            )
            compact = cache(
                rbf,
                source_ids.to(torch.int32),
                target_ids.to(torch.int32),
                plan=plan,
                source_parameter=source,
                target_parameter=target,
            )
            for actual, expected in zip(compact, cached, strict=True):
                torch.testing.assert_close(actual, expected, atol=0, rtol=0)
            components = apply_rbf_components(rbf, source_z, target_z, plan)
            grads = tuple(
                torch.randn(value.shape, device="cuda", generator=generator) for value in full
            )
            (full_dx,) = torch.autograd.grad(full, full_source, grads)
            (cached_dx,) = torch.autograd.grad(cached, rbf, grads)
            (compact_dx,) = torch.autograd.grad(compact, rbf, grads)
            (components_dx,) = torch.autograd.grad(components, rbf, grads)
            assert cached_dx.shape == components_dx.shape == (rows, 32)
            for actual, expected in (
                *zip(cached, full, strict=True),
                *zip(components, full, strict=True),
                (cached_dx, full_dx[:, :32]),
                (compact_dx, full_dx[:, :32]),
                (components_dx, full_dx[:, :32]),
            ):
                if rows:
                    # Existing shared budget: relL2 <= 2e-5, maxabs <= 5e-5.
                    assert_bf16x6_close(actual, expected)
                else:
                    assert actual.shape == expected.shape
                    assert actual.numel() == 0
            if rows and previous is not None:
                assert any(not torch.equal(a, b) for a, b in zip(cached, previous, strict=True))
            previous = tuple(value.detach().clone() for value in cached)


@pytest.mark.cuda()
def test_real_prepared_cache_rejects_stale_embeddings_and_plan(native_cache):
    plan, source, target, cache, _ = native_cache
    rbf = torch.zeros(1, 32, device="cuda")
    ids = torch.zeros(1, dtype=torch.int64, device="cuda")
    with pytest.raises(RuntimeError, match="identity changed"):
        cache(
            rbf,
            ids,
            ids,
            plan=plan,
            source_parameter=source.detach().clone(),
            target_parameter=target,
        )
    with pytest.raises(RuntimeError, match="identity changed"):
        cache(
            rbf,
            ids,
            ids,
            plan=replace(plan),
            source_parameter=source,
            target_parameter=target,
        )
    target.add_(1)
    with pytest.raises(RuntimeError, match="modified after preparation"):
        cache(rbf, ids, ids, plan=plan, source_parameter=source, target_parameter=target)
    plan._forward_big.add_(1)
    with pytest.raises(RuntimeError, match="packed forward weight_big.*modified"):
        cache(rbf, ids, ids, plan=plan, source_parameter=source, target_parameter=target)
