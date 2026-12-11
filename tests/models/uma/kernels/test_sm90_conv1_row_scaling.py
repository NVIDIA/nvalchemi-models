# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

"""H100 Conv1 producer-scale metadata, range, and stream contracts.

These fixtures cover the maintained operand range, not full-range FP32
arithmetic. Frozen weights retain their separate, checked preparation limit.
"""

import pytest
import torch

from nvalchemi_models.models.uma._backends.fastf32.runtime import _row_scale
from nvalchemi_models.models.uma._kernels.spec import UMA_S

pytestmark = pytest.mark.exact_capability(9, 0)


def _zero_inputs(rows):
    return [torch.zeros((rows, width), device="cuda") for width in UMA_S.conv1_input_widths]


def _weights():
    weights = [torch.zeros(shape, device="cuda") for shape in UMA_S.conv1_gemm_shapes]
    bias = torch.zeros(UMA_S.conv1_raw_output_widths[0], device="cuda")
    return weights, bias


def _prepare(weights, bias):
    from nvalchemi_models.models.uma._kernels.conv1 import prepare_uma_conv1

    plan = prepare_uma_conv1(weights, bias, spec=UMA_S)
    assert plan._weights.forward_big.dtype == torch.float16
    assert plan._weights.forward_small.dtype == torch.float16
    assert plan._native_forward is not None
    return plan


def _run(plan, inputs, scale):
    from nvalchemi_models.models.uma._kernels import dispatch

    return dispatch.run_conv1_forward(
        *inputs,
        plan._weights.forward_big,
        plan._weights.forward_small,
        plan._bias,
        spec=UMA_S,
        block_k=32,
        native_forward=plan._native_forward,
        row_scale=scale,
    )


def _reference_activation(projected, bias):
    real, *complex_modes = projected
    real = real + bias
    rows = real.shape[0]
    gates = real[:, : UMA_S.conv1_gate_width].reshape(rows, UMA_S.lmax, 128).sigmoid()
    values = torch.cat((real[:, UMA_S.conv1_gate_width :], *complex_modes), dim=1)
    values = values.reshape(rows, UMA_S.reduced_rows, 128)
    scalar = values[:, 0]
    output = torch.cat(
        (
            torch.nn.functional.silu(scalar),
            (values[:, 1:] * gates[:, list(UMA_S.conv1_gate_index)]).flatten(1),
        ),
        dim=1,
    )
    sigmoid = scalar.sigmoid()
    auxiliary = torch.cat((gates.flatten(1), sigmoid * (1 + scalar * (1 - sigmoid))), dim=1)
    return output, auxiliary


def _reference(inputs, weights, bias):
    return _reference_activation(
        [value @ weight.cpu().double() for value, weight in zip(inputs, weights, strict=True)],
        bias.cpu().double(),
    )


def _assert_bitwise(actual, expected):
    torch.testing.assert_close(actual.view(torch.int32), expected.view(torch.int32), atol=0, rtol=0)


def _range_problem(rows):
    weights, bias = _weights()
    weights[0][0, UMA_S.conv1_gate_width] = 1.0
    for weight in weights[1:]:
        real, imag = weight.shape[0] // 2, weight.shape[1] // 2
        weight[0, 0] = weight[real, imag] = 1.0
        weight[0, imag] = 0.5
        weight[real, 0] = -0.5
    inputs = _zero_inputs(rows)
    magnitude = 2.0 ** ((((torch.arange(rows, device="cuda") + 3) % 7) - 3) * 4)
    inputs[0][:, 0] = 512.0 * magnitude
    # Both signs exercise complex sums/differences beyond fixed-scale FP16.
    for mode, sign in ((1, 1), (2, -1)):
        inputs[mode][:, 0] = 192.0 * magnitude
        inputs[mode][:, inputs[mode].shape[1] // 2] = sign * 192.0 * magnitude
    return weights, bias, inputs


@pytest.mark.parametrize("rows", (1, 33, 129))
def test_sm90_scaled_forward_and_gate_dx_cover_large_operands_and_partial_tails(rows):
    from nvalchemi_models.models.uma._kernels import dispatch
    from nvalchemi_models.models.uma._kernels.common.conv1_gate_adjoint import (
        run_conv1_gate_adjoint_out,
    )

    weights, bias, inputs = _range_problem(rows)
    plan = _prepare(weights, bias)
    scale = _row_scale(torch.cat(inputs, dim=1))
    output, auxiliary = _run(plan, inputs, scale)
    # Preserve the original large-adjoint case where the scalar is saturated;
    # small nonlinear scalars exercise ordinary unit adjoints separately.
    incoming = torch.where(inputs[0][:, :1] < 32.0, 1.0, 1024.0).expand_as(output).contiguous()
    raw = [torch.empty((rows, width), device="cuda") for width in UMA_S.conv1_raw_output_widths]
    # Exercise the real adjoint producer, including its separate gradient scale.
    gradient_scale = torch.empty(rows, device="cuda")
    run_conv1_gate_adjoint_out(incoming, output, auxiliary, *raw, row_scale=gradient_scale)
    expected_scale = _row_scale(torch.cat(raw, dim=1))
    _assert_bitwise(gradient_scale, expected_scale)
    gradients = [torch.empty_like(value) for value in inputs]
    dispatch.run_conv1_dx_out(
        *raw,
        plan._weights.backward_big,
        plan._weights.backward_small,
        *gradients,
        spec=UMA_S,
        block_k=32,
        native_backward_big=plan._native_backward_big,
        native_backward_small=plan._native_backward_small,
        row_scale=gradient_scale,
    )
    reference_inputs = [value.cpu().double().requires_grad_() for value in inputs]
    expected, expected_auxiliary = _reference(reference_inputs, weights, bias)
    expected_gradients = torch.autograd.grad(expected, reference_inputs, incoming.cpu().double())
    for actual, reference in zip(
        (output, auxiliary, *gradients),
        (expected, expected_auxiliary, *expected_gradients),
        strict=True,
    ):
        torch.testing.assert_close(actual.cpu(), reference.float(), atol=5e-5, rtol=0)


def test_sm90_scales_remain_live_when_reusing_input_and_metadata_storage():
    weights, bias, inputs = _range_problem(129)
    plan = _prepare(weights, bias)
    safe = [value * 2.0**-12 for value in inputs]
    live = [value.clone() for value in safe]
    scale = _row_scale(torch.cat(live, dim=1))
    safe_scale = scale.clone()
    expected_safe = _run(plan, live, scale)
    for destination, source in zip(live, inputs, strict=True):
        destination.copy_(source)
    scale.copy_(_row_scale(torch.cat(live, dim=1)))
    assert not torch.equal(scale, safe_scale)
    actual_wide = _run(plan, live, scale)
    expected_wide = _run(plan, inputs, _row_scale(torch.cat(inputs, dim=1)))
    for actual, expected in zip(actual_wide, expected_wide, strict=True):
        assert torch.isfinite(actual).all()
        _assert_bitwise(actual, expected)
    for destination, source in zip(live, safe, strict=True):
        destination.copy_(source)
    scale.copy_(safe_scale)
    for actual, expected in zip(_run(plan, live, scale), expected_safe, strict=True):
        _assert_bitwise(actual, expected)


def test_sm90_producer_scales_and_outputs_are_independent_across_streams():
    weights, bias, wide = _range_problem(33)
    plan = _prepare(weights, bias)
    problems = ([value * 2.0**-12 for value in wide], wide)
    expected = [_run(plan, values, _row_scale(torch.cat(values, dim=1))) for values in problems]
    torch.cuda.synchronize()
    streams = [torch.cuda.Stream() for _ in problems]
    producer = torch.cuda.current_stream()
    actual = []
    scales = []
    for stream, values in zip(streams, problems, strict=True):
        stream.wait_stream(producer)
        with torch.cuda.stream(stream):
            scale = _row_scale(torch.cat(values, dim=1))
            scales.append(scale)
            actual.append(_run(plan, values, scale))
    for stream in streams:
        producer.wait_stream(stream)
    assert len({scale.data_ptr() for scale in scales}) == 2
    for outputs, references in zip(actual, expected, strict=True):
        for output, reference in zip(outputs, references, strict=True):
            _assert_bitwise(output, reference)


@pytest.mark.parametrize("case", ("live_small", "weight_separate_chunk", "live_low", "weight_low"))
def test_sm90_scaled_forward_preserves_selected_small_products_against_fp64(case):
    weights, bias = _weights()
    inputs = _zero_inputs(1)
    column = UMA_S.conv1_gate_width
    weights[0][0, column], weights[0][1, column] = 1.0, -1.0
    if case == "live_small":
        inputs[0][0, :3] = torch.tensor((1.0, 1.0, 3.5e-6), device="cuda")
        weights[0][2, column] = 250.0
    elif case == "weight_separate_chunk":
        inputs[0][0, :2] = 2500.0
        inputs[0][0, 32] = 2500.0
        weights[0][32, column] = 2.0e-7
    elif case == "live_low":
        inputs[0][0, :2] = torch.tensor((1.0 + 2.0**-19, 1.0), device="cuda")
        weights[0][0, column], weights[0][1, column] = 128.0, -128.0
    else:
        inputs[0][0, :2] = 2048.0
        weights[0][0, column] = 1.0 + 2.0**-23
    plan = _prepare(weights, bias)
    actual = _run(plan, inputs, _row_scale(torch.cat(inputs, dim=1)))
    expected = _reference([value.cpu().double() for value in inputs], weights, bias)
    for value, reference in zip(actual, expected, strict=True):
        torch.testing.assert_close(value.cpu(), reference.float(), atol=2.0e-6, rtol=0)


def test_sm90_large_frozen_weights_are_rejected_during_preparation():
    weights, bias = _weights()
    weights[0][0, UMA_S.conv1_gate_width] = 300.0
    with pytest.raises(ValueError, match="finite and fit"):
        _prepare(weights, bias)
