# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU coverage for the adapters around upstream frozen-state validation."""

import copy
from functools import partial
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from nvalchemi_models._kernels.fastf32.fp16x3 import FP16x3Linear, gated_feed_forward
from nvalchemi_models._kernels.fastf32.fp16x3 import linear as fp16x3
from nvalchemi_models._kernels.fastf32.validation import validate_frozen_linear


@pytest.fixture
def allow_cpu_conversion(monkeypatch):
    # Exercise the real structural checks without a CUDA device.
    validate = partial(validate_frozen_linear, require_cuda_tensor=lambda name, tensor: None)
    monkeypatch.setattr(fp16x3, "validate_frozen_linear", validate)
    monkeypatch.setattr(gated_feed_forward, "validate_frozen_linear", validate)


def test_linear_conversion_starts_in_eval_mode(allow_cpu_conversion, monkeypatch):
    monkeypatch.setattr(fp16x3, "fp16x3_unsupported_reason", lambda device: None)
    source = nn.Linear(32, 32).eval().requires_grad_(False)
    converted = FP16x3Linear.from_linear(source)
    assert not converted.training
    assert converted.weight is source.weight
    assert converted.bias is source.bias


def test_linear_conversion_rejects_forward_hook():
    source = nn.Linear(32, 32).eval().requires_grad_(False)
    source.register_forward_hook(lambda module, args, output: output + 1)
    with pytest.raises(ValueError, match="module or state-dict hooks"):
        FP16x3Linear.from_linear(source)


@pytest.mark.parametrize("projection", [0, 1], ids=["input", "output"])
def test_gated_conversion_rejects_forward_hook(allow_cpu_conversion, projection):
    layers = (
        nn.Linear(32, 64).eval().requires_grad_(False),
        nn.Linear(32, 32).eval().requires_grad_(False),
    )
    layers[projection].register_forward_hook(lambda module, args, output: output + 1)
    with pytest.raises(ValueError, match="module or state-dict hooks"):
        gated_feed_forward.FP16x3GatedFeedForward.from_linears(*layers)


def test_gated_conversion_requires_common_device(allow_cpu_conversion):
    w_in = nn.Linear(32, 64).eval().requires_grad_(False)
    w_out = nn.Linear(32, 32, device="meta").eval().requires_grad_(False)
    with pytest.raises(ValueError, match="w_in and w_out must share a CUDA device"):
        gated_feed_forward.FP16x3GatedFeedForward.from_linears(w_in, w_out)


def _packed_module(kind):
    source = nn.Linear(32, 32).eval().requires_grad_(False)
    if kind == "fp16x3":
        return FP16x3Linear(source.weight, source.bias), "weight", "bias"
    # Guard initialization needs the source projections, not CUDA-packed buffers.
    module = gated_feed_forward.FP16x3GatedFeedForward.__new__(
        gated_feed_forward.FP16x3GatedFeedForward
    )
    nn.Module.__init__(module)
    module.w_in = source
    module.w_out = nn.Linear(32, 32).eval().requires_grad_(False)
    module._record_parameter_bindings()
    return module, "w_in.weight", "w_out.bias"


@pytest.mark.parametrize("kind", ["fp16x3", "gated"])
@pytest.mark.parametrize("parameter", ["weight", "bias"])
@pytest.mark.parametrize("replace", [False, True], ids=["mutate", "replace"])
def test_parameter_binding_rejects_stale_sources(kind, parameter, replace):
    module, weight_path, bias_path = _packed_module(kind)
    module._check_parameter_bindings()
    path = weight_path if parameter == "weight" else bias_path
    parent_path, _, name = path.rpartition(".")
    parent = module.get_submodule(parent_path)
    source = getattr(parent, name)
    if replace:
        setattr(parent, name, nn.Parameter(source.detach().clone(), requires_grad=False))
    else:
        with torch.no_grad():
            source.add_(0.0)
    with pytest.raises(RuntimeError, match="changed after|replaced after"):
        module._check_parameter_bindings()
    with pytest.raises(RuntimeError, match="changed after|replaced after"):
        copy.deepcopy(module)


@pytest.mark.parametrize("kind", ["fp16x3", "gated"])
def test_copied_parameter_bindings_track_the_copy(kind):
    module, weight_path, _ = _packed_module(kind)
    clone = copy.deepcopy(module)
    clone._check_parameter_bindings()
    with torch.no_grad():
        clone.get_parameter(weight_path).add_(0.0)
    with pytest.raises(RuntimeError, match="changed after"):
        clone._check_parameter_bindings()
    module._check_parameter_bindings()


def test_parameter_binding_allows_fake_tensor_tracing():
    from torch.fx.experimental.proxy_tensor import make_fx

    module, _, _ = _packed_module("fp16x3")
    graph = make_fx(module, tracing_mode="fake", _allow_non_fake_inputs=True)(torch.ones(2, 32))
    node = next(
        node
        for node in graph.graph.nodes
        if node.target is torch.ops.nvalchemi_models.fp16x3_linear_guarded.default
    )
    assert node.args[0]


@pytest.fixture
def cpu_kernels(monkeypatch):
    def gemm(x, hi, lo, inv, bias=None, *, residual=(), out=None, rows=None):
        y = nn.functional.linear(x, (hi.float() + lo.float()) * inv[:, None], bias)
        if rows is not None:
            y = torch.empty_like(out).index_copy_(0, rows.long(), y)
        if isinstance(residual, torch.Tensor):
            residual = (residual,)
        for term in residual:
            y = y + term
        return y if out is None else out.copy_(y)

    def gated(x, hi, lo, inv, bias, save, activation):
        value, gate = gemm(x, hi, lo, inv, bias).chunk(2, dim=-1)
        sig = gate.sigmoid()
        return value * sig, (value.contiguous(), sig) if save else ()

    def gated_grad(dy, hi, lo, inv, saved, activation):
        value, sig = saved
        hidden_grad = gemm(dy, hi, lo, inv)
        return torch.cat((hidden_grad * sig, hidden_grad * value * sig * (1 - sig)), dim=-1)

    kernels = SimpleNamespace(
        forward=gated,
        grad=gated_grad,
        row_permutation=lambda width, device: torch.arange(2 * width, device=device),
    )
    monkeypatch.setattr(fp16x3, "gemm_fp16x3", gemm)
    monkeypatch.setattr(
        gated_feed_forward, "backend_for", lambda device: SimpleNamespace(name="cpu")
    )
    monkeypatch.setattr(gated_feed_forward, "_loaded", lambda backend: (gemm, kernels))
    monkeypatch.setattr(gated_feed_forward, "_kernels", lambda device, backend: (gemm, kernels))


@pytest.mark.compile
@pytest.mark.parametrize("kind", ["linear", "mapped", "gated"])
@pytest.mark.parametrize("update", ["inplace", "load", "replace"])
def test_compiled_projection_rejects_stale_parameters(cpu_kernels, kind, update):
    if kind == "gated":
        w_in = nn.Linear(32, 64).eval().requires_grad_(False)
        w_out = nn.Linear(32, 32, bias=False).eval().requires_grad_(False)
        module = gated_feed_forward.FP16x3GatedFeedForward(w_in, w_out)
        parameter = "w_in.bias"
    else:
        module, parameter, _ = _packed_module("fp16x3")
    if kind == "mapped":
        rows = torch.tensor([1, 0], dtype=torch.int32)
        residual = torch.randn(2, 32)

        def forward(x):
            return module._forward_mapped(x, rows, (residual,))
    else:
        forward = module

    compiled = torch.compile(forward, backend="aot_eager", fullgraph=True)
    x = torch.randn(2, 32, requires_grad=True)
    before = compiled(x)
    expected = forward(x)
    torch.testing.assert_close(before, expected)
    torch.testing.assert_close(
        torch.autograd.grad(before.sum(), x)[0], torch.autograd.grad(expected.sum(), x)[0]
    )
    with torch.no_grad():
        source = module.get_parameter(parameter)
        if update == "inplace":
            source.add_(1)
        elif update == "load":
            module.load_state_dict({**module.state_dict(), parameter: source + 1})
        else:
            parent_path, _, name = parameter.rpartition(".")
            replacement = nn.Parameter(source.detach(), requires_grad=False)
            assert replacement._version == source._version
            setattr(module.get_submodule(parent_path), name, replacement)
    with pytest.raises(RuntimeError, match="changed after preparation; rebuild it with"):
        compiled(x)


@pytest.mark.parametrize("kind", ["linear", "mapped", "gated"])
def test_compiled_folded_projection_checks_prepared_state(cpu_kernels, monkeypatch, kind):
    from nvalchemi_models import compilation

    first = nn.Linear(32, 32).eval().requires_grad_(False)
    second = nn.Linear(32, 64 if kind == "gated" else 32).eval().requires_grad_(False)
    folded = copy.deepcopy(second)
    with torch.no_grad():
        folded.weight.copy_(second.weight @ first.weight)
        folded.bias.copy_(second.weight @ first.bias + second.bias)

    class Calculation(nn.Module):
        def __init__(self):
            super().__init__()
            if kind == "gated":
                self.output = nn.Linear(32, 32).eval().requires_grad_(False)
                self.projection = gated_feed_forward.FP16x3GatedFeedForward(folded, self.output)
            else:
                self.projection = FP16x3Linear(folded.weight, folded.bias)
            self.live = nn.Linear(32, 32).eval().requires_grad_(False)
            self.register_buffer("rows", torch.tensor([1, 0], dtype=torch.int32))

        def forward(self, batch):
            x = batch["x"]
            residual = self.live(x)
            if kind == "mapped":
                return {"y": self.projection._forward_mapped(x, self.rows, (residual,))}
            return {"y": self.projection(x) + residual}

    target = {
        "linear": torch.ops.nvalchemi_models.fp16x3_linear.default,
        "mapped": torch.ops.nvalchemi_models.fp16x3_linear_scatter.default,
        "gated": torch.ops.nvalchemi_models.fp16x3_swiglu_ffn.default,
    }[kind]

    def compile_graph(graph, **kwargs):
        # Only the managed FX graph may omit the per-projection check.
        assert any(node.target is target for node in graph.graph.nodes)
        assert all("_guarded" not in str(node.target) for node in graph.graph.nodes)
        return torch.compile(graph, backend="aot_eager", **kwargs)

    monkeypatch.setattr(compilation, "create_compiled_runner", compile_graph)
    model = Calculation()
    x = torch.randn(2, 32, requires_grad=True)
    inputs = {"x": x}
    expected = second(first(x))
    if kind == "gated":
        value, gate = expected.chunk(2, dim=-1)
        expected = model.output(value * gate.sigmoid())
    elif kind == "mapped":
        expected = expected.flip(0)
    expected = expected + model.live(x)

    run = compilation.compile_calculation(model, inputs, fullgraph=True)
    actual = run(inputs)["y"]
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(
        torch.autograd.grad(actual.sum(), x)[0], torch.autograd.grad(expected.sum(), x)[0]
    )

    with torch.no_grad():
        first.weight.add_(1)
        model.live.bias.add_(1)
    torch.testing.assert_close(run(inputs)["y"], expected + 1)

    # The folded source belongs to the packed calculation, unlike the
    # projections from which it was built.
    if kind == "gated":
        folded.load_state_dict({"bias": folded.bias + 1}, strict=False)
    else:
        with torch.no_grad():
            folded.weight.add_(1)
    with pytest.raises(RuntimeError, match="packed parameters changed after preparation"):
        run(inputs)
    with pytest.raises(RuntimeError, match="packed parameters changed after preparation"):
        run.validate_state()
    with pytest.raises(RuntimeError, match="(weight|bias) changed after preparation"):
        compilation.compile_calculation(model, inputs, fullgraph=True)
