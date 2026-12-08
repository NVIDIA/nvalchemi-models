# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

"""H100 acceptance coverage for guarded scaled-FP16 Conv1 forward."""

import pytest
import torch

from nvalchemi_models.models.uma._kernels.spec import UMA_S

pytestmark = pytest.mark.exact_capability(9, 0)

_LIVE_LIMIT = 4095.0
_FORWARD_ATOL = 5.0e-5


def _zero_inputs(rows: int) -> list[torch.Tensor]:
    return [
        torch.zeros((rows, width), dtype=torch.float32, device="cuda")
        for width in UMA_S.conv1_input_widths
    ]


def _random_problem(rows: int, seed: int):
    generator = torch.Generator(device="cuda").manual_seed(seed)

    def random(shape):
        return torch.randn(shape, dtype=torch.float32, device="cuda", generator=generator) * 0.02

    weights = []
    for mode, (input_width, output_width) in enumerate(UMA_S.conv1_gemm_shapes):
        if mode == 0:
            weights.append(random((input_width, output_width)))
        else:
            a = random((input_width // 2, output_width // 2))
            b = random(a.shape)
            weights.append(torch.cat((torch.cat((a, b), -1), torch.cat((-b, a), -1)), -2))
    bias = random((UMA_S.conv1_raw_output_widths[0],))
    inputs = [random((rows, width)) for width in UMA_S.conv1_input_widths]
    return weights, bias, inputs


def _prepare(weights, bias):
    from nvalchemi_models.models.uma._kernels.conv1 import prepare_uma_conv1

    plan = prepare_uma_conv1(weights, bias, spec=UMA_S)
    assert plan._weights.forward_big.dtype == torch.bfloat16
    assert plan._weights.forward_small.dtype == torch.bfloat16
    return plan


def _run(plan, inputs, *, native: bool):
    from nvalchemi_models.models.uma._kernels import dispatch

    arguments = {
        "spec": UMA_S,
        "block_k": 32,
    }
    if native:
        # Passing None has the same baseline contract as omitting the option.
        if plan._native_forward is not None:
            arguments["native_forward"] = plan._native_forward
    return dispatch.run_conv1_forward(
        *inputs,
        plan._weights.forward_big,
        plan._weights.forward_small,
        plan._bias,
        **arguments,
    )


def _reference_activation(projected, bias):
    real, *complex_modes = projected
    real = real + bias
    rows = real.shape[0]
    gates = (
        real[:, : UMA_S.conv1_gate_width].reshape(rows, UMA_S.lmax, UMA_S.hidden_channels).sigmoid()
    )
    values = torch.cat((real[:, UMA_S.conv1_gate_width :], *complex_modes), dim=1)
    values = values.reshape(rows, UMA_S.reduced_rows, UMA_S.hidden_channels)
    scalar = values[:, 0]
    output = torch.cat(
        (
            torch.nn.functional.silu(scalar),
            (values[:, 1:] * gates[:, list(UMA_S.conv1_gate_index)]).flatten(1),
        ),
        dim=1,
    )
    sigmoid = scalar.sigmoid()
    silu_derivative = sigmoid * (1.0 + scalar * (1.0 - sigmoid))
    auxiliary = torch.cat((gates.flatten(1), silu_derivative), dim=1)
    return output, auxiliary


def _strict_reference(inputs, weights, bias):
    # CPU float64 full matrices are independent of both packed paths and CuTe.
    projected = [
        source.detach().cpu().double() @ weight.detach().cpu().double()
        for source, weight in zip(inputs, weights, strict=True)
    ]
    expected, auxiliary = _reference_activation(projected, bias.detach().cpu().double())
    return expected.float(), auxiliary.float()


def _assert_bitwise(actual: torch.Tensor, expected: torch.Tensor) -> None:
    torch.testing.assert_close(actual.view(torch.int32), expected.view(torch.int32), atol=0, rtol=0)


def _eligibility(inputs) -> int:
    from nvalchemi_models.models.uma._kernels.sm90.conv1._forward_guard import (
        conv1_forward_eligibility,
    )

    flag = conv1_forward_eligibility(*inputs)
    assert flag.device == inputs[0].device
    assert flag.dtype == torch.int32
    assert tuple(flag.shape) == (1,)
    return int(flag.item())


def test_sm90_forward_guard_threshold_complex_sum_nonfinite_and_partial_tail():
    # Three rows leave partial final scan CTAs for all three matrix sizes.
    safe = _zero_inputs(3)
    safe[0][0, 0] = 4094.96875
    safe[0][1, 1] = -4094.96875
    safe[0][-1, -1] = torch.nextafter(
        torch.tensor(_LIVE_LIMIT, device="cuda"), torch.tensor(float("-inf"), device="cuda")
    )
    assert _eligibility(safe) == 0

    boundary = _zero_inputs(3)
    boundary[0][0, 0] = _LIVE_LIMIT
    boundary[0][1, 1] = -_LIVE_LIMIT
    boundary[0][-1, -1] = _LIVE_LIMIT + 0.0625
    assert _eligibility(boundary) == 1

    # Each real and imaginary component fits independently; their sum does not.
    for mode in (1, 2):
        inputs = _zero_inputs(3)
        half_width = UMA_S.conv1_input_widths[mode] // 2
        inputs[mode][-1, 0] = 2048.125
        inputs[mode][-1, half_width] = 2048.125
        assert abs(float(inputs[mode][-1, 0])) < _LIVE_LIMIT
        assert abs(float(inputs[mode][-1, half_width])) < _LIVE_LIMIT
        assert _eligibility(inputs) == 1

    nonfinite = _zero_inputs(3)
    nonfinite[0][0, 0] = float("nan")
    nonfinite[1][1, 0] = float("inf")
    nonfinite[2][2, UMA_S.conv1_input_widths[2] // 2] = float("-inf")
    assert _eligibility(nonfinite) == 1


def test_sm90_guarded_forward_accepts_safe_rows_and_matches_strict_fp32():
    weights, bias, inputs = _random_problem(33, 10483)
    plan = _prepare(weights, bias)
    assert plan._native_forward is not None
    assert plan._native_forward.dtype == torch.float16
    assert _eligibility(inputs) == 0

    actual, auxiliary = _run(plan, inputs, native=True)
    expected, expected_auxiliary = _strict_reference(inputs, weights, bias)
    torch.testing.assert_close(actual.cpu(), expected, atol=_FORWARD_ATOL, rtol=0)
    torch.testing.assert_close(auxiliary.cpu(), expected_auxiliary, atol=_FORWARD_ATOL, rtol=0)


def test_sm90_guarded_forward_cuda_graph_replays_safe_wide_safe_on_same_buffers():
    weights, bias, safe_inputs = _random_problem(129, 44102)
    plan = _prepare(weights, bias)
    assert plan._native_forward is not None

    wide_inputs = [value.clone() for value in safe_inputs]
    wide_inputs[0][-1, -1] = _LIVE_LIMIT
    assert _eligibility(safe_inputs) == 0
    assert _eligibility(wide_inputs) == 1

    # Compile and warm both guarded leaves before capture.
    _run(plan, safe_inputs, native=True)
    _run(plan, wide_inputs, native=True)
    _run(plan, safe_inputs, native=True)
    torch.cuda.synchronize()

    static_inputs = [value.clone() for value in safe_inputs]
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured, captured_auxiliary = _run(plan, static_inputs, native=True)

    graph.replay()
    first_safe = captured.clone()
    first_safe_auxiliary = captured_auxiliary.clone()

    static_inputs[0].copy_(wide_inputs[0])
    graph.replay()
    rejected = captured.clone()
    rejected_auxiliary = captured_auxiliary.clone()
    wide_reference, wide_auxiliary_reference = _run(plan, static_inputs, native=False)
    _assert_bitwise(rejected, wide_reference)
    _assert_bitwise(rejected_auxiliary, wide_auxiliary_reference)

    static_inputs[0].copy_(safe_inputs[0])
    graph.replay()
    second_safe = captured.clone()
    second_safe_auxiliary = captured_auxiliary.clone()
    _assert_bitwise(first_safe, second_safe)
    _assert_bitwise(first_safe_auxiliary, second_safe_auxiliary)


def test_sm90_guarded_forward_uses_the_live_flag_tensor(monkeypatch):
    from nvalchemi_models.models.uma._kernels.sm90.conv1 import _forward_guard

    weights, bias, inputs = _random_problem(9, 9711)
    plan = _prepare(weights, bias)
    assert plan._native_forward is not None
    live_flag = torch.ones((1,), dtype=torch.int32, device="cuda")
    calls = 0

    def return_live_flag(*_):
        nonlocal calls
        calls += 1
        return live_flag

    monkeypatch.setattr(_forward_guard, "conv1_forward_eligibility", return_live_flag)
    forced_wide, forced_wide_auxiliary = _run(plan, inputs, native=True)
    live_flag.zero_()
    forced_fast, forced_fast_auxiliary = _run(plan, inputs, native=True)
    assert calls == 2

    baseline, baseline_auxiliary = _run(plan, inputs, native=False)
    _assert_bitwise(forced_wide, baseline)
    _assert_bitwise(forced_wide_auxiliary, baseline_auxiliary)
    expected, expected_auxiliary = _strict_reference(inputs, weights, bias)
    torch.testing.assert_close(forced_fast.cpu(), expected, atol=_FORWARD_ATOL, rtol=0)
    torch.testing.assert_close(
        forced_fast_auxiliary.cpu(), expected_auxiliary, atol=_FORWARD_ATOL, rtol=0
    )


def test_sm90_guarded_forward_flags_are_independent_across_cuda_streams(monkeypatch):
    from nvalchemi_models.models.uma._kernels.sm90.conv1 import _forward_guard

    weights, bias, safe_inputs = _random_problem(9, 8237)
    plan = _prepare(weights, bias)
    assert plan._native_forward is not None
    wide_inputs = [value.clone() for value in safe_inputs]
    wide_inputs[0][-1, -1] = _LIVE_LIMIT

    real_eligibility = _forward_guard.conv1_forward_eligibility
    flag_references = []

    def record_flag(m0, m1, m2):
        flag = real_eligibility(m0, m1, m2)
        flag_references.append((m0.data_ptr(), flag))
        return flag

    monkeypatch.setattr(_forward_guard, "conv1_forward_eligibility", record_flag)

    # Warm the two different flag branches and their output shapes.
    expected_safe = _run(plan, safe_inputs, native=True)
    expected_wide = _run(plan, wide_inputs, native=True)
    torch.cuda.synchronize()
    flag_references.clear()
    streams = [torch.cuda.Stream(device="cuda") for _ in range(2)]
    producer = torch.cuda.current_stream()
    for stream in streams:
        stream.wait_stream(producer)

    with torch.cuda.stream(streams[0]):
        actual_safe = _run(plan, safe_inputs, native=True)
    with torch.cuda.stream(streams[1]):
        actual_wide = _run(plan, wide_inputs, native=True)
    for stream in streams:
        producer.wait_stream(stream)
    torch.cuda.synchronize()

    assert len(flag_references) == 2
    assert len({flag.data_ptr() for _, flag in flag_references}) == 2
    flags_by_input = {input_ptr: int(flag.item()) for input_ptr, flag in flag_references}
    assert flags_by_input == {
        safe_inputs[0].data_ptr(): 0,
        wide_inputs[0].data_ptr(): 1,
    }

    for actual, expected in zip(actual_safe, expected_safe, strict=True):
        _assert_bitwise(actual, expected)
    for actual, expected in zip(actual_wide, expected_wide, strict=True):
        _assert_bitwise(actual, expected)
    baseline, baseline_auxiliary = _run(plan, wide_inputs, native=False)
    _assert_bitwise(actual_wide[0], baseline)
    _assert_bitwise(actual_wide[1], baseline_auxiliary)


@pytest.mark.parametrize(
    "case",
    ("live_x16", "weight_x256", "weight_x256_separate_chunk", "live_x16_low", "weight_x256_low"),
)
def test_sm90_guarded_forward_preserves_subnormal_products_against_strict_fp32(case):
    weights = [
        torch.zeros(shape, dtype=torch.float32, device="cuda") for shape in UMA_S.conv1_gemm_shapes
    ]
    bias = torch.zeros((UMA_S.conv1_raw_output_widths[0],), dtype=torch.float32, device="cuda")
    inputs = _zero_inputs(1)
    value_column = UMA_S.conv1_gate_width

    # Equal large products cancel. The residual only survives if the scaled
    # live input or scaled frozen weight subnormal reaches the matrix product.
    weights[0][0, value_column] = 1.0
    weights[0][1, value_column] = -1.0
    if case == "live_x16":
        inputs[0][0, :3] = torch.tensor((1.0, 1.0, 3.5e-6), device="cuda")
        weights[0][2, value_column] = 250.0
        assert 0.0 < 3.5e-6 * 16.0 < torch.finfo(torch.float16).tiny
        assert 250.0 * 256.0 >= torch.finfo(torch.float16).tiny
    elif case in ("weight_x256", "weight_x256_separate_chunk"):
        column = 2 if case == "weight_x256" else 32
        inputs[0][0, :2] = 2500.0
        inputs[0][0, column] = 2500.0
        weights[0][column, value_column] = 2.0e-7
        assert 2500.0 < _LIVE_LIMIT
        assert 0.0 < 2.0e-7 * 256.0 < torch.finfo(torch.float16).tiny
    elif case == "live_x16_low":
        inputs[0][0, :2] = torch.tensor((1.0 + 2.0**-19, 1.0), device="cuda")
        weights[0][0, value_column] = 128.0
        weights[0][1, value_column] = -128.0
        live_low = 16.0 * (1.0 + 2.0**-19) - 16.0
        assert 0.0 < live_low < torch.finfo(torch.float16).tiny
    else:
        inputs[0][0, :2] = 2048.0
        weights[0][0, value_column] = 1.0 + 2.0**-23
        weights[0][1, value_column] = -1.0
        weight_low = 256.0 * (1.0 + 2.0**-23) - 256.0
        assert 0.0 < weight_low < torch.finfo(torch.float16).tiny

    plan = _prepare(weights, bias)
    assert plan._native_forward is not None
    assert _eligibility(inputs) == 0
    actual, auxiliary = _run(plan, inputs, native=True)
    expected, expected_auxiliary = _strict_reference(inputs, weights, bias)
    wide, wide_auxiliary = _run(plan, inputs, native=False)
    actual = actual.cpu()
    wide = wide.cpu()
    print(
        f"{case} scalar output guarded={actual[0, 0]:.12g} "
        f"wide={wide[0, 0]:.12g} strict={expected[0, 0]:.12g}; "
        f"max wide abs={float((wide - expected).abs().max()):.9g} "
        f"aux abs={float((wide_auxiliary.cpu() - expected_auxiliary).abs().max()):.9g}"
    )
    if case == "weight_x256":
        # A tiny product inside the same WGMMA reduction as the canceling
        # large terms misses the absolute strict tolerance in both leaves.
        # The separate-chunk fixture tests the same subnormal against the
        # strict oracle after the large terms have canceled.
        _assert_bitwise(actual, wide)
        _assert_bitwise(auxiliary, wide_auxiliary)
    else:
        torch.testing.assert_close(actual, expected, atol=2.0e-6, rtol=0)
        torch.testing.assert_close(auxiliary.cpu(), expected_auxiliary, atol=2.0e-6, rtol=0)


def test_sm90_forward_finite_large_weight_disables_native_pack_and_matches_wide():
    weights = [
        torch.zeros(shape, dtype=torch.float32, device="cuda") for shape in UMA_S.conv1_gemm_shapes
    ]
    weights[0][0, UMA_S.conv1_gate_width] = 300.0
    bias = torch.zeros((UMA_S.conv1_raw_output_widths[0],), dtype=torch.float32, device="cuda")
    inputs = _zero_inputs(1)
    inputs[0][0, 0] = 0.01

    plan = _prepare(weights, bias)
    assert plan._native_forward is None
    wide_output, wide_auxiliary = _run(plan, inputs, native=False)
    selected_output, selected_auxiliary = _run(plan, inputs, native=True)
    _assert_bitwise(selected_output, wide_output)
    _assert_bitwise(selected_auxiliary, wide_auxiliary)

    expected, expected_auxiliary = _strict_reference(inputs, weights, bias)
    torch.testing.assert_close(selected_output.cpu(), expected, atol=_FORWARD_ATOL, rtol=0)
    torch.testing.assert_close(
        selected_auxiliary.cpu(), expected_auxiliary, atol=_FORWARD_ATOL, rtol=0
    )
