# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check analytic radial tangents and the compiler-visible CUDA reduction."""

from __future__ import annotations

from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from torch.fx.experimental.proxy_tensor import make_fx

from nvalchemi_models.models.uma._backends.fastf32 import radial_tangent
from nvalchemi_models.models.uma._backends.fastf32.radial_tangent import (
    DistanceAdjoint,
    gaussian_tangent,
    tail_pair,
)
from nvalchemi_models.models.uma._backends.fastf32.runtime import NativeCall, NativeFastF32
from nvalchemi_models.models.uma._kernels.radial_tangent import radial_tangent_dot
from nvalchemi_models.nn._radial.basis import ShiftedGaussianBasis


@pytest.mark.parametrize("affine", (True, False))
def test_analytic_radial_tangent_matches_autograd(affine):
    distance = torch.linspace(0.2, 6.1, 9, dtype=torch.float64, requires_grad=True)
    basis = ShiftedGaussianBasis(
        torch.linspace(0.0, 6.0, 8, dtype=distance.dtype),
        torch.linspace(2.0, 8.0, 8, dtype=distance.dtype),
    )
    radial = nn.Sequential(
        nn.Linear(8, 16),
        nn.LayerNorm(16, eps=0.003, elementwise_affine=affine),
        nn.SiLU(),
        nn.Linear(16, 16),
        nn.LayerNorm(16, eps=0.001, elementwise_affine=affine),
        nn.SiLU(),
    ).double()
    with torch.no_grad():
        if affine:
            for norm in (radial[1], radial[4]):
                norm.weight.normal_()
                norm.bias.normal_()
        rbf = basis(distance)
        basis_tangent = gaussian_tangent(distance, rbf, basis.centers, basis.width)
        stem_tangent = torch.nn.functional.linear(basis_tangent, radial[0].weight)
        value, tangent = tail_pair(radial, radial[0](rbf), stem_tangent)

    expected = radial(basis(distance))
    grad = torch.randn_like(expected)
    (expected_vjp,) = torch.autograd.grad(expected, distance, grad)
    torch.testing.assert_close(value, expected, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close((grad * tangent).sum(-1), expected_vjp, rtol=1e-12, atol=1e-12)


@pytest.fixture
def radial_call(monkeypatch):
    basis = ShiftedGaussianBasis.from_uniform_interval(0.0, 6.0, 8, dtype=torch.float64)
    radial = (
        nn.Sequential(
            nn.Linear(8, 16),
            nn.LayerNorm(16, eps=0.003),
            nn.SiLU(),
            nn.Linear(16, 16),
            nn.LayerNorm(16, eps=0.001),
            nn.SiLU(),
            nn.Linear(16, 16),
        )
        .double()
        .requires_grad_(False)
    )
    message = deepcopy(radial)
    backbone = SimpleNamespace(
        distance_expansion=basis,
        edge_degree_embedding=SimpleNamespace(rad_func=radial),
        blocks=(
            SimpleNamespace(
                edge_wise=SimpleNamespace(so2_conv_1=SimpleNamespace(rad_func=message))
            ),
        ),
        source_embedding=SimpleNamespace(weight=None),
        target_embedding=SimpleNamespace(weight=None),
    )
    runtime = NativeFastF32.__new__(NativeFastF32)
    runtime.radial_input_weight = torch.cat((radial[0].weight, message[0].weight))
    runtime.element_partials = lambda rbf, *args, **kwargs: (radial[0](rbf), message[0](rbf))
    runtime.stem = None
    runtime.spec = SimpleNamespace(hidden_channels=16)
    # Run the CUDA-gated branch selection with host stand-ins for the W1 kernel.
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda self: True))
    return runtime, backbone, basis, radial


def _check_radial_values_and_vjp(radial_call, *, tolerance=0):
    runtime, backbone, basis, radial = radial_call
    distance = torch.linspace(0.2, 6.1, 9, dtype=torch.float64, requires_grad=True)
    indices = torch.zeros_like(distance, dtype=torch.int64)
    expected = radial[:-1](basis(distance))
    actual, _ = runtime._radial_activations(backbone, distance, indices, indices)
    (expected_vjp,) = torch.autograd.grad(expected.square().sum(), distance)
    (actual_vjp,) = torch.autograd.grad(actual.square().sum(), distance)
    torch.testing.assert_close(actual, expected, rtol=tolerance, atol=tolerance)
    torch.testing.assert_close(actual_vjp, expected_vjp, rtol=tolerance, atol=tolerance)


@pytest.fixture
def fallback_radial_call(radial_call, monkeypatch):
    def unexpected_tangent(*args):
        pytest.fail("a hooked radial branch used the analytic tangent")

    monkeypatch.setattr(radial_tangent, "radial_tangent_dot", unexpected_tangent)
    return radial_call


def test_stock_radial_activations_keep_tangent(radial_call, monkeypatch):
    calls = []

    def dot(gradients, tangents):
        calls.append(len(tangents))
        return sum(
            (grad * tangent).sum(-1) for grad, tangent in zip(gradients, tangents, strict=True)
        )

    monkeypatch.setattr(radial_tangent, "radial_tangent_dot", dot)
    _check_radial_values_and_vjp(radial_call, tolerance=1e-12)
    assert calls == [2]


@pytest.mark.parametrize("row_scaling", (False, True))
def test_prepare_call_preserves_tangent_with_row_scale_metadata(
    radial_call, monkeypatch, row_scaling
):
    runtime, backbone, basis, radial = radial_call
    message = backbone.blocks[0].edge_wise.so2_conv_1.rad_func
    basis.float()
    radial.float()
    message.float()
    runtime.radial_input_weight = torch.cat((radial[0].weight, message[0].weight))
    runtime.row_scaling = row_scaling
    runtime.pairs = ((SimpleNamespace(route_count=1), None),)
    runtime.edge_final = lambda values: values
    calls = []

    def dot(gradients, tangents):
        calls.append(len(tangents))
        return sum(
            (grad * tangent).sum(-1) for grad, tangent in zip(gradients, tangents, strict=True)
        )

    monkeypatch.setattr(radial_tangent, "radial_tangent_dot", dot)
    distance = torch.linspace(0.2, 6.1, 9, requires_grad=True)
    indices = torch.zeros(9, dtype=torch.int64)
    call = runtime.prepare_call(
        backbone,
        distance,
        indices,
        indices,
        torch.empty(9, 35),
        torch.empty(9, 35),
        torch.stack((indices, indices)),
        torch.tensor([0, 1]),
        1,
    )
    expected = message[:-1](basis(distance))
    torch.testing.assert_close(call.radial[0], expected)
    (expected_vjp,) = torch.autograd.grad(expected.square().sum(), distance)
    (actual_vjp,) = torch.autograd.grad(call.radial[0].square().sum(), distance)
    torch.testing.assert_close(actual_vjp, expected_vjp)
    assert calls == [2]
    assert len(call.radial_scales) == int(row_scaling)
    for scale in call.radial_scales:
        assert scale.shape == distance.shape
        assert scale.dtype == torch.float32
        assert not scale.requires_grad
        assert scale.grad_fn is None
        assert torch.all(torch.isfinite(scale) & (scale > 0))
        assert torch.all(torch.frexp(scale)[0] == 0.5)


def test_native_call_passes_scale_between_fused_radial_and_conv1():
    source_scale = torch.full((3,), 4096.0)
    output_scale = torch.full((3,), 8192.0)
    source = torch.randn(3, 128)
    modes = (torch.empty(3, 768), torch.empty(3, 1024), torch.empty(3, 512))
    seen = []
    first = object()

    def radial_wigner(value, features, edges, rotation, *, source_row_scale):
        assert value is source
        assert source_row_scale is source_scale
        seen.append("radial")
        return (*modes, output_scale)

    def boundary(plan, *args, row_scale, edge_tiles, node_tiles):
        assert plan is first
        assert all(actual is expected for actual, expected in zip(args[:3], modes, strict=True))
        assert row_scale is output_scale
        assert edge_tiles is node_tiles is None
        seen.append("conv1")
        return features

    backend = SimpleNamespace(
        radial_wigner=(radial_wigner,),
        pairs=((first, SimpleNamespace(run_boundary=boundary)),),
    )
    features = torch.randn(2, 9, 128)
    call = NativeCall(
        backend,
        None,
        torch.zeros(2, 3, dtype=torch.int64),
        torch.tensor([0, 3, 3]),
        torch.empty(3, 35),
        torch.empty(3, 35),
        None,
        (source,),
        None,
        None,
        (source_scale,),
    )
    assert call.edgewise(0, features) is features
    assert seen == ["radial", "conv1"]


@pytest.mark.parametrize(
    "target,hook_kind,global_hook",
    (
        ("basis", "forward_pre", False),
        (1, "forward", False),
        (2, "forward_pre", False),
        (3, "full_backward", False),
        ("basis", "forward_pre", True),
        (4, "forward", True),
        (5, "full_backward", True),
    ),
)
def test_hooked_radial_activations_use_autograd(
    fallback_radial_call, target, hook_kind, global_hook
):
    _, _, basis, radial = fallback_radial_call
    hooked = basis if target == "basis" else radial[target]

    def hook(module, inputs, *output):
        if module is not hooked:
            return None
        if hook_kind == "forward":
            return output[0].square()
        return (inputs[0] * 2,)

    register = (
        getattr(nn.modules.module, f"register_module_{hook_kind}_hook")
        if global_hook
        else getattr(hooked, f"register_{hook_kind}_hook")
    )
    with register(hook):
        _check_radial_values_and_vjp(fallback_radial_call)


@pytest.mark.parametrize("attribute", ("forward", "_compiled_call_impl"))
def test_radial_call_override_uses_autograd(fallback_radial_call, monkeypatch, attribute):
    _, _, _, radial = fallback_radial_call
    norm = radial[1]
    original = norm.forward
    monkeypatch.setattr(norm, attribute, lambda values: original(values).square())
    _check_radial_values_and_vjp(fallback_radial_call)


def test_radial_norm_across_edges_uses_autograd(fallback_radial_call):
    _, _, _, radial = fallback_radial_call
    radial[4] = nn.LayerNorm((9, 16), elementwise_affine=False)
    _check_radial_values_and_vjp(fallback_radial_call)


def test_radial_fallback_keeps_message_before_edge_degree(radial_call):
    runtime, backbone, _, radial = radial_call
    message = backbone.blocks[0].edge_wise.so2_conv_1.rad_func
    calls = []
    distance = torch.linspace(0.2, 6.1, 9, dtype=torch.float64, requires_grad=True)
    indices = torch.zeros_like(distance, dtype=torch.int64)

    def record(module, _inputs, _output):
        calls.append(module)

    with radial[1].register_forward_hook(record), message[1].register_forward_hook(record):
        runtime._radial_activations(backbone, distance, indices, indices)
    assert calls == [message[1], radial[1]]


def test_capture_keeps_global_radial_hook_values_and_vjp(fallback_radial_call):
    runtime, backbone, basis, _ = fallback_radial_call

    def calculate(distance):
        indices = torch.zeros_like(distance, dtype=torch.int64)
        values, _ = runtime._radial_activations(backbone, distance, indices, indices)
        (gradient,) = torch.autograd.grad(values.square().sum(), distance)
        return values, gradient

    def shift_distances(module, args):
        if module is basis:
            return (args[0] + 0.25,)
        return None

    distance = torch.linspace(0.2, 6.1, 9, dtype=torch.float64, requires_grad=True)
    with nn.modules.module.register_module_forward_pre_hook(shift_distances):
        expected = calculate(distance)
        graph = make_fx(calculate, tracing_mode="symbolic", _allow_non_fake_inputs=True)(distance)
    torch.testing.assert_close(graph(distance), expected)


def test_distance_adjoint_captures_symbolic_edge_rows_and_unused_branches():
    def calculation(distance, activation, tangent):
        first, *_ = DistanceAdjoint.apply(distance, *([activation] * 5), *([tangent] * 5))
        (gradient,) = torch.autograd.grad(first.sum(), distance)
        return gradient

    activation = torch.ones(13, 128)
    graph = make_fx(calculation, tracing_mode="symbolic")(
        torch.ones(13, requires_grad=True), activation, activation.clone()
    )
    (dot,) = (
        node
        for node in graph.graph.nodes
        if node.target is torch.ops.nvalchemi_models._fastf32_uma_radial_tangent_dot.default
    )
    gradients, tangents = dot.args
    assert len(gradients) == len(tangents) == 5
    assert isinstance(dot.meta["val"].shape[0], torch.SymInt)


def test_distance_adjoint_rejects_eager_higher_order_gradients():
    distance = torch.ones(2, requires_grad=True)
    activation = torch.ones(2, 128)
    first, *_ = DistanceAdjoint.apply(distance, *([activation] * 10))
    with pytest.raises(RuntimeError, match="higher derivatives"):
        torch.autograd.grad(first.sum(), distance, create_graph=True)


@pytest.mark.parametrize("capability", ((8, 0), (9, 0)))
def test_radial_tangent_dot_compiles_offline(capability):
    pytest.importorskip("cutlass.cute")
    from nvalchemi_models.models.uma._kernels.common.radial_tangent_dot import _get_compiled

    assert _get_compiled((torch.device("cuda:0"), capability)) is not None


@pytest.mark.parametrize(
    "capability",
    (
        pytest.param((8, 0), marks=pytest.mark.exact_capability(8, 0)),
        pytest.param((9, 0), marks=pytest.mark.exact_capability(9, 0)),
    ),
)
def test_dynamic_radial_tangent_dot_on_current_stream(capability):
    assert torch.cuda.get_device_capability() == capability
    stream = torch.cuda.Stream()
    compiled = torch.compile(radial_tangent_dot, backend="eager", fullgraph=True, dynamic=True)
    for rows in (13, 0, 31):
        with torch.cuda.stream(stream):
            gradients = [torch.randn(rows, 256, device="cuda")[:, ::2] for _ in range(5)]
            tangents = [
                torch.randn(rows * 128 + 1, device="cuda")[1:].view(rows, 128) for _ in range(5)
            ]
            expected = sum(
                (grad.double() * tangent.double()).sum(-1)
                for grad, tangent in zip(gradients, tangents, strict=True)
            )
            actual = compiled(gradients, tangents)
        stream.synchronize()
        torch.testing.assert_close(actual.double(), expected, rtol=2e-6, atol=2e-5)
