# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

"""Native Hopper BF16x6 Conv1 forward and first adjoint contracts."""

import pytest
import torch

from nvalchemi_models.models.uma._kernels.spec import UMA_S


def _reference_activation(projected, bias):
    real, *complex_modes = projected
    real = real + bias
    rows = real.shape[0]
    gates = real[:, : UMA_S.conv1_gate_width].reshape(rows, UMA_S.lmax, 128).sigmoid()
    values = torch.cat((real[:, UMA_S.conv1_gate_width :], *complex_modes), dim=1)
    values = values.reshape(rows, UMA_S.reduced_rows, 128)
    output = torch.cat(
        (
            torch.nn.functional.silu(values[:, 0]),
            (values[:, 1:] * gates[:, list(UMA_S.conv1_gate_index)]).flatten(1),
        ),
        dim=1,
    )
    return output, gates, values[:, 0]


@pytest.mark.parametrize(
    "options",
    [
        {"block_k": 64, "forward_cta_cap_per_sm": 1, "backward_cta_cap_per_sm": 1},
        {"scheduler_policy": "nvidia"},
        {"forward_cta_cap_per_sm": 1},
        {"backward_cta_cap_per_sm": 1},
    ],
)
def test_sm90_rejects_unsupported_schedule_before_weight_preparation(monkeypatch, options):
    from torch._subclasses.fake_tensor import FakeTensorMode

    from nvalchemi_models.models.uma._kernels import conv1
    from nvalchemi_models.models.uma._kernels.sm90.backend import BACKEND

    monkeypatch.setattr(conv1, "get_backend", lambda device: BACKEND)
    monkeypatch.setattr(conv1, "get_backend_name", lambda device: "sm90")

    def unexpected_preparation(*args, **kwargs):
        pytest.fail("invalid schedule reached Gaussian weight preparation")

    monkeypatch.setattr(conv1, "_gaussian_complex_components", unexpected_preparation)
    with FakeTensorMode():
        weights = [torch.empty(shape, device="cuda") for shape in UMA_S.conv1_gemm_shapes]
        bias = torch.empty(640, device="cuda")
        with pytest.raises(ValueError, match="SM90 Conv1 requires"):
            conv1.prepare_uma_conv1(weights, bias, spec=UMA_S, **options)


@pytest.mark.exact_capability(9, 0)
@pytest.mark.parametrize("guarded", (False, True), ids=("wide", "guarded"))
def test_sm90_forward_and_dx_read_live_nonzero_routes_and_match_strict_fp32(guarded):
    from nvalchemi_models.models.uma._kernels import dispatch
    from nvalchemi_models.models.uma._kernels.conv1 import prepare_uma_conv1
    from nvalchemi_models.models.uma._kernels.sm90.conv1._forward_guard import (
        LIVE_LIMIT,
        conv1_forward_eligibility,
    )

    generator = torch.Generator(device="cuda").manual_seed(10483)

    def random(shape):
        return torch.randn(shape, device="cuda", generator=generator) * 0.02

    weights = []
    for mode, (inputs, outputs) in enumerate(UMA_S.conv1_gemm_shapes):
        if mode == 0:
            weights.append(random((3, inputs, outputs)))
        else:
            a = random((3, inputs // 2, outputs // 2))
            b = random(a.shape)
            weights.append(torch.cat((torch.cat((a, b), -1), torch.cat((-b, a), -1)), -2))
    bias = random((640,))
    plan = prepare_uma_conv1(weights, bias, spec=UMA_S)
    assert plan._weights.backward_big.dtype == torch.bfloat16
    rows = 225
    inputs = [random((rows, width)) for width in UMA_S.conv1_input_widths]
    raw = [random((rows, width)) for width in UMA_S.conv1_raw_output_widths]
    gradients = [torch.empty((rows, width), device="cuda") for width in UMA_S.conv1_input_widths]
    segments = [(0, 1), (1, 63), (64, 128), (192, 33)]
    table = torch.zeros((5, 4), device="cuda", dtype=torch.int32)

    def run_forward(live_inputs, native_forward):
        return dispatch.run_conv1_forward(
            *live_inputs,
            plan._weights.forward_big,
            plan._weights.forward_small,
            plan._bias,
            spec=UMA_S,
            block_k=32,
            row_tiles=table,
            route_count=3,
            native_forward=native_forward,
        )

    native_forward = plan._native_forward if guarded else None
    if guarded:
        assert native_forward is not None
        assert conv1_forward_eligibility(*inputs).item() == 0
    previous_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        for routes in ((2, 0, 1, 2), (1, 2, 0, 1)):
            descriptors = [
                [start, length, route, 0]
                for (start, length), route in zip(segments, routes, strict=True)
            ]
            descriptors.append([0, 0, 0, 0])
            # Reuse the same storage and shape: descriptor contents remain live.
            table.copy_(torch.tensor(descriptors, device="cuda", dtype=torch.int32))
            output, auxiliary = run_forward(inputs, native_forward)
            # Canonical full matrices, sigmoid gates and PyTorch SiLU provide
            # an independent reference; no packed/Gaussian kernel math is reused.
            projected = [
                torch.cat(
                    [
                        source[start : start + length] @ weight[route]
                        for (start, length), route in zip(segments, routes, strict=True)
                    ]
                )
                for source, weight in zip(inputs, weights, strict=True)
            ]
            reference, gates, scalar = _reference_activation(projected, bias)
            with torch.enable_grad():
                scalar = scalar.detach().requires_grad_(True)
                (derivative,) = torch.autograd.grad(
                    torch.nn.functional.silu(scalar), scalar, torch.ones_like(scalar)
                )
            auxiliary_reference = torch.cat((gates.flatten(1), derivative), dim=1)
            torch.testing.assert_close(output, reference, atol=5e-5, rtol=0)
            torch.testing.assert_close(auxiliary, auxiliary_reference, atol=5e-5, rtol=0)
            for gradient in gradients:
                gradient.fill_(float("nan"))
            dispatch.run_conv1_dx_out(
                *raw,
                plan._weights.backward_big,
                plan._weights.backward_small,
                *gradients,
                spec=UMA_S,
                block_k=32,
                row_tiles=table,
                route_count=3,
            )
            for source, weight, gradient in zip(raw, weights, gradients, strict=True):
                reference = torch.cat(
                    [
                        source[start : start + length] @ weight[route].T
                        for (start, length), route in zip(segments, routes, strict=True)
                    ]
                )
                torch.testing.assert_close(gradient, reference, atol=5e-5, rtol=0)
        if guarded:
            rejected_inputs = [source.clone() for source in inputs]
            rejected_inputs[0][-1, -1] = LIVE_LIMIT
            assert conv1_forward_eligibility(*rejected_inputs).item() == 1
            selected = run_forward(rejected_inputs, native_forward)
            wide = run_forward(rejected_inputs, None)
            for actual, expected in zip(selected, wide, strict=True):
                torch.testing.assert_close(
                    actual.view(torch.int32), expected.view(torch.int32), atol=0, rtol=0
                )
    finally:
        torch.backends.cuda.matmul.allow_tf32 = previous_tf32


@pytest.mark.exact_capability(9, 0)
def test_sm90_conv1_large_real_and_complex_operands_match_fp64():
    from nvalchemi_models.models.uma._kernels.conv1 import prepare_uma_conv1

    weights = [torch.zeros(shape, device="cuda") for shape in UMA_S.conv1_gemm_shapes]
    weights[0][0, UMA_S.conv1_gate_width] = 1.0
    for weight in weights[1:]:
        real, imag = weight.shape[0] // 2, weight.shape[1] // 2
        weight[0, 0] = weight[real, imag] = 1.0
        weight[0, imag] = 0.5
        weight[real, 0] = -0.5
    bias = torch.zeros(UMA_S.conv1_raw_output_widths[0], device="cuda")
    plan = prepare_uma_conv1(weights, bias, spec=UMA_S)

    modes = [torch.zeros((1, width), device="cuda") for width in UMA_S.conv1_input_widths]
    modes[0][0, 0] = 512.0
    # Real and imaginary inputs each fit the old FP16 range. One of their
    # sum and difference exceeds it in each mode.
    for index, sign in ((1, 1), (2, -1)):
        modes[index][0, 0] = 192.0
        modes[index][0, modes[index].shape[1] // 2] = sign * 192.0
    for value in modes:
        value.requires_grad_()
    output = plan(*modes)
    incoming = torch.full_like(output, 1024.0)
    actual_gradients = torch.autograd.grad(output, modes, incoming)

    reference_modes = [value.detach().cpu().double().requires_grad_() for value in modes]
    expected, _, _ = _reference_activation(
        [
            value @ weight.cpu().double()
            for value, weight in zip(reference_modes, weights, strict=True)
        ],
        bias.cpu().double(),
    )
    expected_gradients = torch.autograd.grad(expected, reference_modes, incoming.cpu().double())
    for actual, reference in zip(
        (output, *actual_gradients), (expected, *expected_gradients), strict=True
    ):
        torch.testing.assert_close(actual.cpu(), reference.float(), atol=5e-5, rtol=0)
