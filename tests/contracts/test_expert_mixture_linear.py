# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Contracts for graph-conditioned expert linear maps."""

from __future__ import annotations

import pytest
import torch
from torch.nn import functional as F
from torch.utils._python_dispatch import TorchDispatchMode

from nvalchemi_models.nn._linear import ExpertMixtureLinear
from nvalchemi_models.nn._species import SpeciesLookup


def test_unchecked_shared_components_do_not_extract_input_scalars() -> None:
    class RejectScalarExtraction(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            if func == torch.ops.aten._local_scalar_dense.default:
                raise AssertionError("unchecked component extracted a tensor scalar")
            return func(*args, **(kwargs or {}))

    lookup = SpeciesLookup((1, 8), validate_inputs=False)
    layer = ExpertMixtureLinear(3, 2, 2)
    assert layer.validate_inputs is False
    atomic_numbers = torch.tensor([1, 8], dtype=torch.int32)
    values = torch.randn(3, 3)
    coefficients = torch.full((2, 2), 0.5)
    batch_ptr = torch.tensor([0, 1, 3], dtype=torch.int32)

    with RejectScalarExtraction():
        indices = lookup(atomic_numbers)
        output = layer(values, coefficients, batch_ptr)

    assert indices.tolist() == [0, 1]
    assert output.shape == (3, 2)


@pytest.mark.compile
def test_checked_shared_components_make_fx_capture_skips_value_checks() -> None:
    from torch.fx.experimental.proxy_tensor import make_fx

    lookup = SpeciesLookup((1, 8), validate_inputs=True)
    atomic_numbers = torch.tensor([1, 8], dtype=torch.int32)
    traced_lookup = make_fx(lookup)(atomic_numbers)
    assert traced_lookup(atomic_numbers).tolist() == [0, 1]

    layer = ExpertMixtureLinear(3, 2, 2, validate_inputs=True)
    values = torch.randn(3, 3)
    coefficients = torch.full((2, 2), 0.5)
    batch_ptr = torch.tensor([0, 1, 3], dtype=torch.int32)
    traced_layer = make_fx(layer)(values, coefficients, batch_ptr)
    assert traced_layer(values, coefficients, batch_ptr).shape == (3, 2)


def test_expert_mixture_linear_matches_ragged_dense_reference_and_gradients() -> None:
    torch.manual_seed(13)
    layer = ExpertMixtureLinear(5, 3, 2, dtype=torch.float32)
    values = torch.randn(7, 5, requires_grad=True)
    coefficients = torch.tensor([[0.9, 0.1], [0.15, 0.85], [0.35, 0.65]], requires_grad=True)
    batch_ptr = torch.tensor([0, 2, 2, 7], dtype=torch.int32)

    output = layer(values, coefficients, batch_ptr)
    mixed = (coefficients @ layer.weight.reshape(2, -1)).reshape(3, 3, 5)
    expected = torch.cat(
        (
            F.linear(values[:2], mixed[0], layer.bias),
            F.linear(values[2:2], mixed[1], layer.bias),
            F.linear(values[2:], mixed[2], layer.bias),
        )
    )
    torch.testing.assert_close(output, expected)

    force = torch.randn_like(output)
    variables = (values, coefficients, layer.weight, layer.bias)
    actual_gradients = torch.autograd.grad(
        (output * force).sum(),
        variables,
        create_graph=True,
        retain_graph=True,
    )
    expected_gradients = torch.autograd.grad(
        (expected * force).sum(), variables, create_graph=True, retain_graph=True
    )
    for actual, wanted in zip(actual_gradients, expected_gradients, strict=True):
        torch.testing.assert_close(actual, wanted)

    directions = tuple(torch.randn_like(gradient) for gradient in actual_gradients)
    actual_hvp = torch.autograd.grad(
        sum(
            (gradient * direction).sum()
            for gradient, direction in zip(actual_gradients, directions, strict=True)
        ),
        variables,
        allow_unused=True,
    )
    expected_hvp = torch.autograd.grad(
        sum(
            (gradient * direction).sum()
            for gradient, direction in zip(expected_gradients, directions, strict=True)
        ),
        variables,
        allow_unused=True,
    )
    for actual, wanted in zip(actual_hvp, expected_hvp, strict=True):
        if actual is None or wanted is None:
            assert actual is wanted
        else:
            torch.testing.assert_close(actual, wanted)

    dense = layer.to_linear(coefficients[2])
    torch.testing.assert_close(dense(values[2:]), expected[2:])
    torch.testing.assert_close(dense.bias, layer.bias)


def test_expert_mixture_linear_supports_fully_empty_segments() -> None:
    layer = ExpertMixtureLinear(3, 5, 2)
    values = torch.empty((0, 3), requires_grad=True)
    coefficients = torch.tensor([[0.25, 0.75], [0.6, 0.4]], requires_grad=True)
    batch_ptr = torch.tensor([0, 0, 0], dtype=torch.int32)

    output = layer(values, coefficients, batch_ptr)
    assert output.shape == (0, 5)
    gradients = torch.autograd.grad(output.sum(), (values, coefficients, layer.weight, layer.bias))
    for gradient in gradients:
        torch.testing.assert_close(gradient, torch.zeros_like(gradient))
    _assert_compiled_zero_expert_mixture_derivatives(layer, values, coefficients, batch_ptr)


def test_expert_mixture_linear_supports_zero_groups_and_zero_rows() -> None:
    layer = ExpertMixtureLinear(3, 5, 2)
    values = torch.empty((0, 3), requires_grad=True)
    coefficients = torch.empty((0, 2), requires_grad=True)
    batch_ptr = torch.tensor([0], dtype=torch.int32)

    output = layer(values, coefficients, batch_ptr)
    assert output.shape == (0, 5)
    gradients = torch.autograd.grad(output.sum(), (values, coefficients, layer.weight, layer.bias))
    for gradient, variable in zip(
        gradients, (values, coefficients, layer.weight, layer.bias), strict=True
    ):
        torch.testing.assert_close(gradient, torch.zeros_like(variable))
    _assert_compiled_zero_expert_mixture_derivatives(layer, values, coefficients, batch_ptr)


def _expert_mixture_compiled_derivative_runner(
    layer: ExpertMixtureLinear,
    example_args: tuple[torch.Tensor, ...],
) -> object:
    from torch.func import functional_call

    from nvalchemi_models.compilation import compile_calculation

    def derivatives(
        current_layer: ExpertMixtureLinear,
        values: torch.Tensor,
        coefficients: torch.Tensor,
        batch_ptr: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor,
        force: torch.Tensor,
        direction_values: torch.Tensor,
        direction_coefficients: torch.Tensor,
        direction_weight: torch.Tensor,
        direction_bias: torch.Tensor,
    ) -> tuple[torch.Tensor, ...]:
        values = values.detach().requires_grad_()
        coefficients = coefficients.detach().requires_grad_()
        weight = weight.detach().requires_grad_()
        bias = bias.detach().requires_grad_()
        output = functional_call(
            current_layer,
            {"weight": weight, "bias": bias},
            (values, coefficients, batch_ptr),
        )
        variables = (values, coefficients, weight, bias)
        first = torch.autograd.grad(
            (output * force).sum(), variables, create_graph=True, retain_graph=True
        )
        directions = (
            direction_values,
            direction_coefficients,
            direction_weight,
            direction_bias,
        )
        directional_first = sum(
            (gradient * direction).sum()
            for gradient, direction in zip(first, directions, strict=True)
        )
        second = torch.autograd.grad(directional_first, variables, allow_unused=True)
        second = tuple(
            torch.zeros_like(variable) if gradient is None else gradient
            for variable, gradient in zip(variables, second, strict=True)
        )
        return (output, *first, *second)

    class DerivativeCalculation(torch.nn.Module):
        """Own the expert layer while compiling its complete derivative calculation."""

        def __init__(self) -> None:
            super().__init__()
            self.layer = layer

        def forward(self, batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, ...]:
            return derivatives(self.layer, **batch)

    names = (
        "values",
        "coefficients",
        "batch_ptr",
        "weight",
        "bias",
        "force",
        "direction_values",
        "direction_coefficients",
        "direction_weight",
        "direction_bias",
    )
    compiled = compile_calculation(
        DerivativeCalculation(), dict(zip(names, example_args, strict=True)), fullgraph=True
    )

    def run(*args: torch.Tensor) -> tuple[torch.Tensor, ...]:
        return compiled(dict(zip(names, args, strict=True)))

    return run


def _assert_compiled_zero_expert_mixture_derivatives(
    layer: ExpertMixtureLinear,
    values: torch.Tensor,
    coefficients: torch.Tensor,
    batch_ptr: torch.Tensor,
) -> None:
    values = values.detach().clone().requires_grad_()
    coefficients = coefficients.detach().clone().requires_grad_()
    weight = layer.weight.detach().clone().requires_grad_()
    assert layer.bias is not None
    bias = layer.bias.detach().clone().requires_grad_()
    force = torch.empty((0, layer.out_features), dtype=values.dtype, device=values.device)
    variables = (values, coefficients, weight, bias)
    directions = tuple(torch.randn_like(variable) for variable in variables)
    compiled = _expert_mixture_compiled_derivative_runner(
        layer,
        (values, coefficients, batch_ptr, weight, bias, force, *directions),
    )
    result = compiled(values, coefficients, batch_ptr, weight, bias, force, *directions)
    assert result[0].shape == (0, layer.out_features)
    for gradient, variable in zip(result[1:], (*variables, *variables), strict=True):
        torch.testing.assert_close(gradient, torch.zeros_like(variable))


def _expert_mixture_dense_reference(
    values: torch.Tensor,
    coefficients: torch.Tensor,
    boundaries: list[int],
    weight: torch.Tensor,
    bias: torch.Tensor,
) -> torch.Tensor:
    mixed = (coefficients @ weight.reshape(weight.shape[0], -1)).reshape(-1, *weight.shape[1:])
    return torch.cat(
        [
            F.linear(values[start:end], mixed[group], bias)
            for group, (start, end) in enumerate(zip(boundaries[:-1], boundaries[1:], strict=True))
        ],
        dim=0,
    )


def test_expert_mixture_linear_compiled_runner_reuses_dynamic_segments() -> None:
    torch.manual_seed(41)
    layer = ExpertMixtureLinear(5, 3, 2, validate_inputs=False)
    cases = (
        (7, [[0.9, 0.1], [0.15, 0.85], [0.35, 0.65]], [0, 2, 2, 7]),
        (5, [[0.2, 0.8], [0.65, 0.35]], [0, 1, 5]),
        (1, [[0.4, 0.6], [0.7, 0.3], [0.1, 0.9]], [0, 0, 1, 1]),
    )
    first_rows, first_coefficients, first_boundaries = cases[0]
    example_values = torch.randn(first_rows, 5, requires_grad=True)
    example_coefficients = torch.tensor(first_coefficients, requires_grad=True)
    example_pointer = torch.tensor(first_boundaries, dtype=torch.int32)
    example_weight = layer.weight.detach().clone().requires_grad_()
    example_bias = layer.bias.detach().clone().requires_grad_()
    example_force = torch.randn(first_rows, 3)
    example_directions = tuple(
        torch.randn_like(tensor)
        for tensor in (example_values, example_coefficients, example_weight, example_bias)
    )
    compiled = _expert_mixture_compiled_derivative_runner(
        layer,
        (
            example_values,
            example_coefficients,
            example_pointer,
            example_weight,
            example_bias,
            example_force,
            *example_directions,
        ),
    )

    for num_rows, coefficient_values, boundaries in cases:
        values = torch.randn(num_rows, 5)
        coefficients = torch.tensor(coefficient_values)
        batch_ptr = torch.tensor(boundaries, dtype=torch.int32)
        weight = layer.weight.detach().clone().requires_grad_()
        bias = layer.bias.detach().clone().requires_grad_()
        force = torch.randn(num_rows, 3)
        variables = (values, coefficients, weight, bias)
        directions = tuple(torch.randn_like(variable) for variable in variables)
        actual = compiled(
            values,
            coefficients,
            batch_ptr,
            weight,
            bias,
            force,
            *directions,
        )

        reference_values = values.detach().clone().requires_grad_()
        reference_coefficients = coefficients.detach().clone().requires_grad_()
        reference_weight = weight.detach().clone().requires_grad_()
        reference_bias = bias.detach().clone().requires_grad_()
        reference_variables = (
            reference_values,
            reference_coefficients,
            reference_weight,
            reference_bias,
        )
        expected = _expert_mixture_dense_reference(
            reference_values,
            reference_coefficients,
            boundaries,
            reference_weight,
            reference_bias,
        )
        expected_first = torch.autograd.grad(
            (expected * force).sum(), reference_variables, create_graph=True, retain_graph=True
        )
        expected_directional_first = sum(
            (gradient * direction).sum()
            for gradient, direction in zip(expected_first, directions, strict=True)
        )
        expected_second = torch.autograd.grad(
            expected_directional_first,
            reference_variables,
            allow_unused=True,
        )
        expected_second = tuple(
            torch.zeros_like(variable) if gradient is None else gradient
            for variable, gradient in zip(reference_variables, expected_second, strict=True)
        )
        wanted = (expected, *expected_first, *expected_second)
        for actual_value, expected_value in zip(actual, wanted, strict=True):
            torch.testing.assert_close(actual_value, expected_value)


@pytest.mark.parametrize(
    ("batch_ptr", "error", "message"),
    (
        (torch.tensor([1, 2, 2, 7], dtype=torch.int32), ValueError, "start at zero"),
        (torch.tensor([0, 2, 2, 6], dtype=torch.int32), ValueError, "end at the row count"),
        (torch.tensor([0, 3, 2, 7], dtype=torch.int32), ValueError, "nondecreasing"),
    ),
)
def test_expert_mixture_linear_validates_public_batch_pointer_contract(
    batch_ptr: torch.Tensor, error: type[Exception], message: str
) -> None:
    layer = ExpertMixtureLinear(3, 2, 2, validate_inputs=True)
    values = torch.randn(7, 3)
    coefficients = torch.full((3, 2), 0.5)
    with pytest.raises(error, match=message):
        layer(values, coefficients, batch_ptr)


@pytest.mark.parametrize("validate_inputs", (False, True))
def test_expert_mixture_linear_accepts_int64_group_boundaries(validate_inputs: bool) -> None:
    layer = ExpertMixtureLinear(3, 2, 2, validate_inputs=validate_inputs)
    values = torch.randn(7, 3, requires_grad=True)
    coefficients = torch.softmax(torch.randn(3, 2), dim=-1).detach().requires_grad_()
    int32_ptr = torch.tensor([0, 2, 2, 7], dtype=torch.int32)
    int64_ptr = int32_ptr.to(torch.int64)

    expected = layer(values, coefficients, int32_ptr)
    observed = layer(values, coefficients, int64_ptr)

    torch.testing.assert_close(observed, expected)
    probe = torch.randn_like(expected)
    variables = (values, coefficients, layer.weight, layer.bias)
    expected_gradients = torch.autograd.grad((expected * probe).sum(), variables)
    observed_gradients = torch.autograd.grad((observed * probe).sum(), variables)
    for actual, reference in zip(observed_gradients, expected_gradients, strict=True):
        torch.testing.assert_close(actual, reference)


@pytest.mark.cuda
@pytest.mark.compile
@pytest.mark.parametrize("num_groups", (2, 0))
def test_expert_mixture_linear_compiled_cuda_empty_rows_keep_autograd_connections(
    num_groups: int,
) -> None:
    layer = ExpertMixtureLinear(3, 5, 2, device="cuda", dtype=torch.float32, validate_inputs=False)
    values = torch.empty((0, 3), device="cuda", requires_grad=True)
    coefficients = torch.tensor([[0.25, 0.75], [0.6, 0.4]], device="cuda")[:num_groups]
    coefficients.requires_grad_()
    batch_ptr = torch.zeros((num_groups + 1,), dtype=torch.int32, device="cuda")

    _assert_compiled_zero_expert_mixture_derivatives(layer, values, coefficients, batch_ptr)


@pytest.mark.cuda
def test_expert_mixture_linear_cuda_ragged_reference_and_force_gradients() -> None:
    torch.manual_seed(17)
    device = torch.device("cuda")
    layer = ExpertMixtureLinear(5, 3, 2, device=device, dtype=torch.float32)
    values = torch.randn(7, 5, device=device, requires_grad=True)
    coefficients = torch.softmax(torch.randn(3, 2, device=device), dim=-1).requires_grad_()
    batch_ptr = torch.tensor([0, 2, 2, 7], dtype=torch.int32, device=device)

    output = layer(values, coefficients, batch_ptr)
    mixed = (coefficients @ layer.weight.reshape(2, -1)).reshape(3, 3, 5)
    expected = torch.cat(
        (
            F.linear(values[:2], mixed[0], layer.bias),
            F.linear(values[2:2], mixed[1], layer.bias),
            F.linear(values[2:], mixed[2], layer.bias),
        )
    )
    torch.testing.assert_close(output, expected)

    force = torch.randn_like(output)
    observed = torch.autograd.grad(
        (output * force).sum(),
        (values, coefficients, layer.weight, layer.bias),
        retain_graph=True,
    )
    reference = torch.autograd.grad(
        (expected * force).sum(), (values, coefficients, layer.weight, layer.bias)
    )
    for actual, wanted in zip(observed, reference, strict=True):
        torch.testing.assert_close(actual, wanted)


@pytest.mark.cuda
@pytest.mark.compile
def test_expert_mixture_linear_compiled_cuda_reuses_dynamic_segments_and_second_gradients() -> None:
    torch.manual_seed(43)
    device = torch.device("cuda")
    layer = ExpertMixtureLinear(5, 3, 2, device=device, dtype=torch.float32, validate_inputs=False)
    cases = (
        (7, [[0.9, 0.1], [0.15, 0.85], [0.35, 0.65]], [0, 2, 2, 7]),
        (5, [[0.2, 0.8], [0.65, 0.35]], [0, 1, 5]),
    )
    first_rows, first_coefficients, first_boundaries = cases[0]
    example_values = torch.randn(first_rows, 5, device=device, requires_grad=True)
    example_coefficients = torch.tensor(first_coefficients, device=device, requires_grad=True)
    example_pointer = torch.tensor(first_boundaries, dtype=torch.int32, device=device)
    example_weight = layer.weight.detach().clone().requires_grad_()
    example_bias = layer.bias.detach().clone().requires_grad_()
    example_force = torch.randn(first_rows, 3, device=device)
    example_directions = tuple(
        torch.randn_like(tensor)
        for tensor in (example_values, example_coefficients, example_weight, example_bias)
    )
    compiled = _expert_mixture_compiled_derivative_runner(
        layer,
        (
            example_values,
            example_coefficients,
            example_pointer,
            example_weight,
            example_bias,
            example_force,
            *example_directions,
        ),
    )

    for num_rows, coefficient_values, boundaries in cases:
        values = torch.randn(num_rows, 5, device=device)
        coefficients = torch.tensor(coefficient_values, device=device)
        batch_ptr = torch.tensor(boundaries, dtype=torch.int32, device=device)
        weight = layer.weight.detach().clone().requires_grad_()
        bias = layer.bias.detach().clone().requires_grad_()
        force = torch.randn(num_rows, 3, device=device)
        variables = (values, coefficients, weight, bias)
        directions = tuple(torch.randn_like(variable) for variable in variables)
        actual = compiled(
            values,
            coefficients,
            batch_ptr,
            weight,
            bias,
            force,
            *directions,
        )

        reference_values = values.detach().clone().requires_grad_()
        reference_coefficients = coefficients.detach().clone().requires_grad_()
        reference_weight = weight.detach().clone().requires_grad_()
        reference_bias = bias.detach().clone().requires_grad_()
        reference_variables = (
            reference_values,
            reference_coefficients,
            reference_weight,
            reference_bias,
        )
        expected = _expert_mixture_dense_reference(
            reference_values,
            reference_coefficients,
            boundaries,
            reference_weight,
            reference_bias,
        )
        expected_first = torch.autograd.grad(
            (expected * force).sum(), reference_variables, create_graph=True, retain_graph=True
        )
        expected_directional_first = sum(
            (gradient * direction).sum()
            for gradient, direction in zip(expected_first, directions, strict=True)
        )
        expected_second = torch.autograd.grad(
            expected_directional_first,
            reference_variables,
            allow_unused=True,
        )
        expected_second = tuple(
            torch.zeros_like(variable) if gradient is None else gradient
            for variable, gradient in zip(reference_variables, expected_second, strict=True)
        )
        wanted = (expected, *expected_first, *expected_second)
        for actual_value, expected_value in zip(actual, wanted, strict=True):
            torch.testing.assert_close(actual_value, expected_value)
