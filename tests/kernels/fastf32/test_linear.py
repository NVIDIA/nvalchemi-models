# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import copy
from types import SimpleNamespace
from typing import Any

import pytest
import torch
from torch import nn
from torch.fx.experimental.proxy_tensor import make_fx
from torch.nn import functional as F

import nvalchemi_models._kernels.fastf32.linear as linear_api
from nvalchemi_models._kernels.fastf32.linear._validation import (
    _check_parameter_binding,
    _is_compiler_visible_tracing,
    _parameter_binding_metadata,
)


class _FakePlan:
    def __init__(
        self,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
    ) -> None:
        self.weight = weight
        self.bias = bias
        self.backend = "fake-fastf32"
        self.sources: list[torch.Tensor] = []
        self.info = SimpleNamespace(backend=self.backend, forward_calls=0)

    def __call__(self, source: torch.Tensor) -> torch.Tensor:
        self.sources.append(source)
        self.info.forward_calls += 1
        output = source @ self.weight
        return output if self.bias is None else output + self.bias

    def _call(
        self,
        source: torch.Tensor,
        row_tiles: torch.Tensor | None,
        schedule_guard: object,
        *,
        autocast_checked: bool = False,
    ) -> torch.Tensor:
        assert row_tiles is None
        assert schedule_guard is None
        assert autocast_checked
        return self(source)

    def _call_from_module(
        self,
        source: torch.Tensor,
        *,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        weight_binding_metadata: tuple[int, ...],
        bias_binding_metadata: tuple[int, ...],
    ) -> torch.Tensor:
        assert _is_compiler_visible_tracing()
        assert weight_binding_metadata
        assert bool(bias_binding_metadata) == (bias is not None)
        self.info.forward_calls += 1
        return F.linear(source, weight, bias)

    def runtime_info(self) -> SimpleNamespace:
        return self.info


@pytest.fixture
def fake_backend(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    captured: dict[str, Any] = {}

    # Structural tests run on CPU. Production validation still rejects CPU;
    # only this narrow device predicate is replaced for successful fixtures.
    monkeypatch.setattr(linear_api, "_require_cuda_tensor", lambda name, tensor: None)

    def prepare_dense_linear(
        weight: torch.Tensor,
        *,
        bias: torch.Tensor | None,
        **options: object,
    ) -> _FakePlan:
        plan = _FakePlan(weight, bias)
        captured.update(weight=weight, bias=bias, options=options, plan=plan)
        return plan

    monkeypatch.setattr(linear_api, "prepare_dense_linear", prepare_dense_linear)
    return captured


def _eligible_linear(
    in_features: int = 128,
    out_features: int = 256,
    *,
    bias: bool = True,
) -> nn.Linear:
    return nn.Linear(in_features, out_features, bias=bias).requires_grad_(False).eval()


def test_from_linear_preserves_parameters_state_keys_and_planner_orientation(
    fake_backend: dict[str, Any],
) -> None:
    source = _eligible_linear()
    original_weight = source.weight
    original_bias = source.bias

    converted = linear_api.FastF32Linear.from_linear(
        source,
        block_k=64,
        backward_block_k=32,
        scheduler_policy="balanced",
        forward_cta_cap_per_sm=2,
        backward_cta_cap_per_sm=3,
    )

    assert isinstance(converted, nn.Linear)
    assert converted is not source
    assert converted.weight is original_weight
    assert converted.bias is original_bias
    assert converted.in_features == source.in_features
    assert converted.out_features == source.out_features
    assert not converted.training
    assert tuple(converted.state_dict()) == ("weight", "bias")

    canonical = fake_backend["weight"]
    assert tuple(canonical.shape) == (128, 256)
    assert canonical.data_ptr() == source.weight.data_ptr()
    assert canonical.stride() == source.weight.transpose(0, 1).stride()
    assert fake_backend["bias"] is original_bias
    assert fake_backend["options"] == {
        "block_k": 64,
        "backward_block_k": 32,
        "scheduler_policy": "balanced",
        "forward_cta_cap_per_sm": 2,
        "backward_cta_cap_per_sm": 3,
    }


def test_forward_flattens_leading_dimensions_and_preserves_input_gradient(
    fake_backend: dict[str, Any],
) -> None:
    source = _eligible_linear()
    converted = linear_api.FastF32Linear.from_linear(source)
    inputs = torch.randn(2, 3, source.in_features, requires_grad=True)

    actual = converted(inputs)
    expected = F.linear(inputs, source.weight, source.bias)

    torch.testing.assert_close(actual, expected)
    assert actual.shape == (2, 3, source.out_features)
    plan = fake_backend["plan"]
    assert plan.sources[-1].shape == (6, source.in_features)
    assert plan.sources[-1].is_contiguous()

    actual.sum().backward()
    torch.testing.assert_close(
        inputs.grad,
        (torch.ones_like(expected).reshape(-1, source.out_features) @ source.weight).reshape_as(
            inputs
        ),
    )
    assert source.weight.grad is None
    assert source.bias is not None and source.bias.grad is None


def test_forward_accepts_vector_and_makes_noncontiguous_input_contiguous(
    fake_backend: dict[str, Any],
) -> None:
    source = _eligible_linear(bias=False)
    converted = linear_api.FastF32Linear.from_linear(source)

    vector = torch.randn(source.in_features)
    assert converted(vector).shape == (source.out_features,)

    strided = torch.randn(4, source.in_features * 2)[:, ::2]
    assert not strided.is_contiguous()
    actual = converted(strided)
    torch.testing.assert_close(actual, F.linear(strided, source.weight))
    assert fake_backend["plan"].sources[-1].is_contiguous()


def test_runtime_info_and_idempotent_conversion(fake_backend: dict[str, Any]) -> None:
    converted = linear_api.FastF32Linear.from_linear(_eligible_linear())

    assert converted.backend == "fake-fastf32"
    assert converted.runtime_info() is fake_backend["plan"].info
    assert linear_api.FastF32Linear.from_linear(converted) is converted


def test_deepcopy_of_prepared_linear_is_rejected_with_recovery_guidance(
    fake_backend: dict[str, Any],
) -> None:
    source = _eligible_linear()
    copied_source = copy.deepcopy(source)
    assert copied_source is not source

    converted = linear_api.FastF32Linear.from_linear(source)
    with pytest.raises(RuntimeError, match="deep-copy the source nn.Linear or model before"):
        copy.deepcopy(converted)


def test_deepcopy_of_parent_containing_prepared_linear_is_rejected(
    fake_backend: dict[str, Any],
) -> None:
    converted = linear_api.FastF32Linear.from_linear(_eligible_linear())
    parent = nn.Sequential(converted)

    with pytest.raises(RuntimeError, match="deep-copy the source nn.Linear or model before"):
        copy.deepcopy(parent)


def test_real_device_validation_rejects_cpu_weights() -> None:
    source = _eligible_linear()

    with pytest.raises(ValueError, match="weight must be a CUDA tensor"):
        linear_api.FastF32Linear.from_linear(source)


@pytest.mark.parametrize(
    ("prepare", "error", "message"),
    (
        (lambda module: module, RuntimeError, "eval mode"),
        (
            lambda module: module.eval(),
            RuntimeError,
            "weight must be frozen",
        ),
        (
            lambda module: module.to(dtype=torch.float64).requires_grad_(False).eval(),
            TypeError,
            "weight must have dtype torch.float32",
        ),
    ),
)
def test_conversion_rejects_training_trainable_and_non_fp32_layers(
    monkeypatch: pytest.MonkeyPatch,
    prepare: Any,
    error: type[Exception],
    message: str,
) -> None:
    monkeypatch.setattr(linear_api, "_require_cuda_tensor", lambda name, tensor: None)
    source = prepare(nn.Linear(128, 128))

    with pytest.raises(error, match=message):
        linear_api.FastF32Linear.from_linear(source)


@pytest.mark.parametrize(("in_features", "out_features"), ((127, 128), (128, 129)))
def test_conversion_rejects_widths_that_are_not_multiples_of_128(
    monkeypatch: pytest.MonkeyPatch,
    in_features: int,
    out_features: int,
) -> None:
    monkeypatch.setattr(linear_api, "_require_cuda_tensor", lambda name, tensor: None)
    source = _eligible_linear(in_features, out_features)

    with pytest.raises(ValueError, match="feature sizes must be multiples of 128"):
        linear_api.FastF32Linear.from_linear(source)


def test_conversion_rejects_trainable_bias_before_calling_planner(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(linear_api, "_require_cuda_tensor", lambda name, tensor: None)
    source = nn.Linear(128, 128).eval()
    source.weight.requires_grad_(False)
    planner_called = False

    def planner(*args: object, **kwargs: object) -> None:
        nonlocal planner_called
        planner_called = True

    monkeypatch.setattr(linear_api, "prepare_dense_linear", planner)
    with pytest.raises(RuntimeError, match="bias must be frozen"):
        linear_api.FastF32Linear.from_linear(source)

    assert not planner_called
    assert source.bias is not None and source.bias.requires_grad


def test_conversion_rejects_subclasses_hooks_and_direct_construction(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(linear_api, "_require_cuda_tensor", lambda name, tensor: None)

    class SpecializedLinear(nn.Linear):
        pass

    specialized = SpecializedLinear(128, 128).requires_grad_(False).eval()
    with pytest.raises(TypeError, match="exactly torch.nn.Linear"):
        linear_api.FastF32Linear.from_linear(specialized)

    hooked = _eligible_linear(out_features=128)
    hooked.register_forward_hook(lambda module, args, output: output)
    with pytest.raises(ValueError, match="must not have module or state-dict hooks"):
        linear_api.FastF32Linear.from_linear(hooked)

    with pytest.raises(TypeError, match="must be constructed with"):
        linear_api.FastF32Linear(128, 128)


def test_packing_failure_leaves_source_unchanged(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(linear_api, "_require_cuda_tensor", lambda name, tensor: None)
    source = _eligible_linear(out_features=128)
    weight = source.weight
    bias = source.bias

    def fail(*args: object, **kwargs: object) -> None:
        raise RuntimeError("synthetic packing failure")

    monkeypatch.setattr(linear_api, "prepare_dense_linear", fail)
    with pytest.raises(RuntimeError, match="synthetic packing failure"):
        linear_api.FastF32Linear.from_linear(source)

    assert source.weight is weight
    assert source.bias is bias
    assert not source.weight.requires_grad
    assert source.bias is not None and not source.bias.requires_grad
    assert not source.training


def test_parameter_mutation_and_replacement_fail_closed(
    fake_backend: dict[str, Any],
) -> None:
    source = _eligible_linear(out_features=128)
    converted = linear_api.FastF32Linear.from_linear(source)
    inputs = torch.randn(1, 128)

    with torch.no_grad():
        converted.weight.add_(1.0)
    with pytest.raises(RuntimeError, match="weight changed after preparation"):
        converted(inputs)

    source = _eligible_linear(out_features=128)
    converted = linear_api.FastF32Linear.from_linear(source)
    converted.weight = nn.Parameter(source.weight.detach().clone(), requires_grad=False)
    with pytest.raises(RuntimeError, match="weight was replaced after preparation"):
        converted(inputs)


def test_compiled_parameter_binding_metadata_fails_closed_on_replacement_and_rebind() -> None:
    weight = nn.Parameter(torch.randn(256, 128), requires_grad=False)
    bias = nn.Parameter(torch.randn(256), requires_grad=False)
    weight_metadata = list(_parameter_binding_metadata(weight))
    bias_metadata = list(_parameter_binding_metadata(bias))

    def check(
        current_weight: torch.Tensor | None = weight,
        current_bias: torch.Tensor | None = bias,
    ) -> None:
        _check_parameter_binding(
            current_weight,
            current_bias,
            weight_metadata,
            bias_metadata,
            input_width=128,
            output_width=256,
            device=weight.device,
        )

    check()

    # A new Parameter can deliberately alias the same storage. TensorImpl
    # identity still distinguishes it from the parameter that was packed.
    aliased_replacement = nn.Parameter(weight.detach(), requires_grad=False)
    with pytest.raises(RuntimeError, match="weight was replaced or rebound.*rebuild"):
        check(current_weight=aliased_replacement)

    bias_replacement = nn.Parameter(bias.detach().clone(), requires_grad=False)
    with pytest.raises(RuntimeError, match="bias was replaced or rebound.*rebuild"):
        check(current_bias=bias_replacement)

    # ``.data =`` does not reliably increment a version counter, so the storage
    # token is part of the binding metadata as a fail-closed lifecycle check.
    weight.data = weight.detach().clone()
    with pytest.raises(RuntimeError, match="weight was replaced or rebound.*rebuild"):
        check()


def test_compiled_parameter_binding_accepts_flat_model_weight_and_fails_closed() -> None:
    weight = nn.Parameter(torch.randn(5 * 128 * 128), requires_grad=False)
    weight_metadata = list(_parameter_binding_metadata(weight))

    def check(current_weight: torch.Tensor | None = weight) -> None:
        _check_parameter_binding(
            current_weight,
            None,
            weight_metadata,
            [],
            # These are the grouped operation widths, not the native flat
            # checkpoint parameter's shape.
            input_width=384,
            output_width=640,
            device=weight.device,
        )

    check()

    same_shape_replacement = nn.Parameter(weight.detach().clone(), requires_grad=False)
    with pytest.raises(RuntimeError, match="bound weight was replaced or rebound.*rebuild"):
        check(same_shape_replacement)

    aliased_replacement = nn.Parameter(weight.detach(), requires_grad=False)
    with pytest.raises(RuntimeError, match="bound weight was replaced or rebound.*rebuild"):
        check(aliased_replacement)

    weight.data = weight.detach().clone()
    with pytest.raises(RuntimeError, match="bound weight was replaced or rebound.*rebuild"):
        check()


def test_compiler_visible_tracing_detects_symbolic_make_fx() -> None:
    assert not _is_compiler_visible_tracing()

    def traced(source: torch.Tensor) -> torch.Tensor:
        assert _is_compiler_visible_tracing()
        return source + 1

    graph = make_fx(traced, tracing_mode="symbolic")(torch.ones(2))

    torch.testing.assert_close(graph(torch.ones(2)), torch.full((2,), 2.0))
    assert not _is_compiler_visible_tracing()


@pytest.mark.parametrize("tracing_mode", ("real", "symbolic"))
@pytest.mark.parametrize("bias", (False, True))
def test_make_fx_functional_call_exposes_live_parameters_and_input_gradient(
    fake_backend: dict[str, Any],
    tracing_mode: str,
    bias: bool,
) -> None:
    converted = linear_api.FastF32Linear.from_linear(_eligible_linear(bias=bias))
    parameters = dict(converted.named_parameters())
    inputs = torch.randn(2, 3, converted.in_features, requires_grad=True)

    def forward(parameters: dict[str, torch.Tensor], inputs: torch.Tensor) -> torch.Tensor:
        return torch.func.functional_call(converted, parameters, (inputs,))

    graph = make_fx(forward, tracing_mode=tracing_mode)(parameters, inputs)
    actual = graph(parameters, inputs)
    expected = F.linear(inputs, converted.weight, converted.bias)
    torch.testing.assert_close(actual, expected)
    actual_gradient = torch.autograd.grad(actual.sum(), inputs)[0]
    expected_gradient = torch.autograd.grad(expected.sum(), inputs)[0]
    torch.testing.assert_close(actual_gradient, expected_gradient)
    assert fake_backend["plan"].info.forward_calls == 1
    # Functional tracing must not reach the host planner path with fake tensors.
    assert fake_backend["plan"].sources == []


@pytest.mark.parametrize("shape", ((0, 128), (2, 0, 128), (0, 2, 3, 128)))
@pytest.mark.parametrize("bias", (False, True))
def test_empty_input_preserves_shape_and_input_gradient_without_plan_call(
    fake_backend: dict[str, Any],
    shape: tuple[int, ...],
    bias: bool,
) -> None:
    converted = linear_api.FastF32Linear.from_linear(_eligible_linear(bias=bias))
    inputs = torch.empty(shape, requires_grad=True)

    actual = converted(inputs)
    expected = F.linear(inputs, converted.weight, converted.bias)

    torch.testing.assert_close(actual, expected)
    assert actual.shape == (*shape[:-1], converted.out_features)
    assert actual.requires_grad
    actual.sum().backward()
    assert inputs.grad is not None
    assert inputs.grad.shape == inputs.shape
    assert converted.weight.grad is None
    assert converted.bias is None or converted.bias.grad is None
    assert fake_backend["plan"].info.forward_calls == 0
    assert fake_backend["plan"].sources == []


@pytest.mark.parametrize("shape", ((0, 128), (2, 0, 128)))
def test_make_fx_empty_functional_call_preserves_input_gradient_without_plan_call(
    fake_backend: dict[str, Any],
    shape: tuple[int, ...],
) -> None:
    converted = linear_api.FastF32Linear.from_linear(_eligible_linear())
    parameters = dict(converted.named_parameters())
    inputs = torch.empty(shape, requires_grad=True)

    def forward(parameters: dict[str, torch.Tensor], inputs: torch.Tensor) -> torch.Tensor:
        return torch.func.functional_call(converted, parameters, (inputs,))

    graph = make_fx(forward, tracing_mode="symbolic")(parameters, inputs)
    actual = graph(parameters, inputs)
    assert actual.shape == (*shape[:-1], converted.out_features)
    actual.sum().backward()
    assert inputs.grad is not None and inputs.grad.shape == inputs.shape
    assert fake_backend["plan"].info.forward_calls == 0


@pytest.mark.parametrize("shape", ((2, 128), (0, 128), (2, 0, 128)))
def test_make_fx_traces_functional_input_derivative(
    fake_backend: dict[str, Any],
    shape: tuple[int, ...],
) -> None:
    converted = linear_api.FastF32Linear.from_linear(_eligible_linear())
    parameters = dict(converted.named_parameters())
    inputs = torch.randn(shape)

    def energy(parameters: dict[str, torch.Tensor], inputs: torch.Tensor) -> torch.Tensor:
        return torch.func.functional_call(converted, parameters, (inputs,)).sum()

    graph = make_fx(torch.func.grad(energy, argnums=1), tracing_mode="symbolic")(parameters, inputs)
    expected = torch.ones(*shape[:-1], converted.out_features) @ converted.weight
    torch.testing.assert_close(graph(parameters, inputs), expected)
    assert fake_backend["plan"].info.forward_calls == int(inputs.numel() > 0)
    assert fake_backend["plan"].sources == []


@pytest.mark.parametrize("change", ("mutate", "replace", "trainable_weight", "trainable_bias"))
def test_empty_input_does_not_bypass_prepared_parameter_guards(
    fake_backend: dict[str, Any],
    change: str,
) -> None:
    converted = linear_api.FastF32Linear.from_linear(_eligible_linear())
    if change == "mutate":
        converted.weight.add_(1)
    elif change == "replace":
        converted.weight = nn.Parameter(converted.weight.clone(), requires_grad=False)
    elif change == "trainable_weight":
        converted.weight.requires_grad_(True)
    else:
        assert converted.bias is not None
        converted.bias.requires_grad_(True)

    with pytest.raises(RuntimeError, match="(weight|bias).*(changed|replaced) after preparation"):
        converted(torch.empty(0, 128))
    assert fake_backend["plan"].info.forward_calls == 0


def test_empty_input_does_not_bypass_autocast_guard(
    fake_backend: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    converted = linear_api.FastF32Linear.from_linear(_eligible_linear())
    monkeypatch.setattr(torch, "is_autocast_enabled", lambda device: device == "cuda")
    with pytest.raises(RuntimeError, match="CUDA autocast is unsupported"):
        converted(torch.empty(0, 128))
    assert fake_backend["plan"].info.forward_calls == 0


@pytest.mark.parametrize(
    ("inputs", "error", "message"),
    (
        (torch.empty(0, 128, dtype=torch.float64), TypeError, "dtype torch.float32"),
        (torch.empty(0, 64), ValueError, "final dimension"),
        (torch.empty(0, 128, device="meta"), ValueError, "must share a CUDA device"),
    ),
)
def test_empty_input_does_not_bypass_input_validation(
    fake_backend: dict[str, Any],
    inputs: torch.Tensor,
    error: type[Exception],
    message: str,
) -> None:
    converted = linear_api.FastF32Linear.from_linear(_eligible_linear())
    with pytest.raises(error, match=message):
        converted(inputs)
    assert fake_backend["plan"].info.forward_calls == 0


def test_empty_input_still_requires_cuda_and_eval_mode(
    fake_backend: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from nvalchemi_models._kernels.fastf32.linear.module import _require_cuda_tensor

    converted = linear_api.FastF32Linear.from_linear(_eligible_linear())
    monkeypatch.setattr(linear_api, "_require_cuda_tensor", _require_cuda_tensor)
    with pytest.raises(ValueError, match="input must be a CUDA tensor"):
        converted(torch.empty(0, 128))
    converted.training = True
    with pytest.raises(RuntimeError, match="must remain in eval mode"):
        converted(torch.empty(0, 128))
    assert fake_backend["plan"].info.forward_calls == 0


def test_input_and_module_lifecycle_errors_are_explicit(
    fake_backend: dict[str, Any],
) -> None:
    converted = linear_api.FastF32Linear.from_linear(_eligible_linear())

    with pytest.raises(TypeError, match="input must be a torch.Tensor"):
        converted([0.0])  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="at least one dimension"):
        converted(torch.tensor(0.0))
    with pytest.raises(ValueError, match="final dimension"):
        converted(torch.randn(2, 64))
    with pytest.raises(TypeError, match="dtype torch.float32"):
        converted(torch.randn(2, 128, dtype=torch.float64))
    with pytest.raises(RuntimeError, match="cannot enter train mode"):
        converted.train()
    with pytest.raises(RuntimeError, match="cannot be moved or converted"):
        converted.to(dtype=torch.float64)
