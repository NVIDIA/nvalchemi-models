# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""GPU qualification for grouped, block-diagonal, and tuned FastF32 plans."""

from __future__ import annotations

import importlib
import math
from collections.abc import Callable, Sequence

import pytest
import torch

from nvalchemi_models._kernels.fastf32.linear import (
    GroupedLinearPath,
    PreparedGroupedLinear,
    build_route_row_schedule_device,
    prepare_block_diagonal_linear,
    prepare_dense_linear,
    prepare_grouped_linear,
)
from nvalchemi_models._kernels.fastf32.runtime import require_cute_runtime
from tests._support.fastf32_arithmetic import correction_plane_operands

_DEFAULT_PATH_WIDTH = 128
_SMALL_PATH_WIDTH = 96
_DYNAMIC_ROWS = (1, 63, 64, 65, 129, 12_288)
# Keep the established qualification cases byte-for-byte on the default width.
_PATH_WIDTH = _DEFAULT_PATH_WIDTH
_RELATIVE_L2_TOLERANCE = 2.0e-5
_MAX_ABS_TOLERANCE = 1.5e-4
_ARCHITECTURES = (
    pytest.param((8, 0), id="sm80", marks=pytest.mark.exact_capability(8, 0)),
    pytest.param((9, 0), id="sm90", marks=pytest.mark.exact_capability(9, 0)),
)

pytestmark = pytest.mark.cuda


@pytest.fixture(params=_ARCHITECTURES)
def exact_fastf32_device(
    request: pytest.FixtureRequest,
) -> torch.device:
    """Select one backend only on the exact GPU architecture it implements."""
    if not torch.cuda.is_available():
        pytest.skip("requires a usable CUDA device")

    expected = request.param
    device = torch.device("cuda", torch.cuda.current_device())
    try:
        actual = torch.cuda.get_device_capability(device)
    except RuntimeError as error:
        pytest.skip(f"CUDA capability query failed: {error}")
    if actual != expected:
        pytest.skip(
            f"requires exact sm_{expected[0]}{expected[1]}, found sm_{actual[0]}{actual[1]}"
        )
    _require_kernel_runtime(device)
    return device


def _require_kernel_runtime(device: torch.device) -> None:
    try:
        require_cute_runtime(device)
    except RuntimeError as error:
        if "CuTe DSL import failed" in str(error):
            pytest.skip(str(error))
        raise


def _strict_fp32(function: Callable[[], torch.Tensor]) -> torch.Tensor:
    """Run a CUDA GEMM reference without TF32 substitution."""
    old_allow_tf32 = torch.backends.cuda.matmul.allow_tf32
    old_precision = torch.get_float32_matmul_precision()
    try:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.set_float32_matmul_precision("highest")
        return function()
    finally:
        torch.set_float32_matmul_precision(old_precision)
        torch.backends.cuda.matmul.allow_tf32 = old_allow_tf32


def _assert_bf16x6_close(actual: torch.Tensor, expected: torch.Tensor) -> None:
    assert actual.shape == expected.shape
    assert bool(torch.isfinite(actual).all())
    assert bool(torch.isfinite(expected).all())
    delta = actual.detach().double() - expected.detach().double()
    relative_l2 = torch.linalg.vector_norm(delta) / torch.linalg.vector_norm(
        expected.detach().double()
    ).clamp_min(1.0e-300)
    assert float(relative_l2) <= _RELATIVE_L2_TOLERANCE
    assert float(delta.abs().max()) <= _MAX_ABS_TOLERANCE


@pytest.mark.parametrize("routed", (False, True), ids=("dense", "routed"))
def test_shared_grouped_plan_runs_forward_and_dx_on_two_live_streams(
    exact_fastf32_device: torch.device,
    routed: bool,
) -> None:
    """Reuse the same compiled variants while two independent launches remain queued."""
    device = exact_fastf32_device
    width, rows = _PATH_WIDTH, 513
    generator = torch.Generator(device=device).manual_seed(20261130)
    shape = (2, width, width) if routed else (width, width)
    weight = torch.randn(shape, device=device, generator=generator) / math.sqrt(width)
    plan = prepare_dense_linear(weight)
    split = 193
    if routed:
        schedule = build_route_row_schedule_device(
            torch.tensor((0, split, rows), dtype=torch.int32, device=device),
            torch.tensor((1, 0), dtype=torch.int32, device=device),
            rows=rows,
            row_capacity=rows,
            route_count=2,
        )
        assert plan.operands(schedule) is plan.operands()
        run = plan.bind_route_schedule(schedule)
    else:
        run = plan
    caller = torch.cuda.current_stream(device)
    streams = tuple(torch.cuda.Stream(device=device) for _ in range(2))
    results = []

    # Warm the exact variants first, so this checks live stream selection on
    # cache hits rather than just the stream used for compilation.
    warm = torch.zeros((rows, width), device=device, requires_grad=True)
    torch.autograd.grad(run(warm), warm, torch.ones_like(warm))
    for stream in streams:
        stream.wait_stream(caller)

    # Producer, consumer, and dX all run on the selected non-default stream.
    # Keep every input/output alive until both streams have joined the caller.
    for _ in range(3):
        for stream in streams:
            with torch.cuda.stream(stream):
                source = torch.randn(
                    (rows, width), device=device, generator=generator
                ).requires_grad_(True)
                grad = torch.randn((rows, width), device=device, generator=generator)
                output = run(source)
                (dx,) = torch.autograd.grad(output, source, grad)
                results.append((source, grad, output.clone(), dx.clone()))

    for stream in streams:
        caller.wait_stream(stream)
    assert plan.runtime_info().forward_calls == plan.runtime_info().backward_calls == 7
    for source, grad, output, dx in results:
        if routed:
            expected = _strict_fp32(
                lambda: torch.cat((source[:split] @ weight[1], source[split:] @ weight[0]))
            )
            expected_dx = _strict_fp32(
                lambda: torch.cat((grad[:split] @ weight[1].T, grad[split:] @ weight[0].T))
            )
        else:
            expected = _strict_fp32(lambda: source.detach() @ weight)
            expected_dx = _strict_fp32(lambda: grad @ weight.T)
        _assert_bf16x6_close(output, expected)
        _assert_bf16x6_close(dx, expected_dx)


@pytest.mark.parametrize(
    ("path_width", "block_k", "sm80_expected", "sm90_expected"),
    (
        (96, 32, 16_777_228.0, 16_777_228.0),
        (128, 32, 16_777_232.0, 16_777_232.0),
        (128, 64, 16_777_232.0, 16_777_224.0),
    ),
)
def test_mr32_short_partials_preserve_corrections_in_forward_and_dx(
    exact_fastf32_device: torch.device,
    path_width: int,
    block_k: int,
    sm80_expected: float,
    sm90_expected: float,
) -> None:
    """Distinguish MR32 folds from accumulating all products into the long sum.

    A 2^24 contribution precedes one (1 + 2^-10) product per K16 slice. These
    exact binary fixtures pin the intended association, including BK64 WGMMA's
    K32 folds; they are not an accuracy comparison to a differently ordered GEMM.
    """
    device = exact_fastf32_device
    leading = torch.zeros((path_width, path_width), device=device)
    correction = torch.zeros_like(leading)
    leading[0, :] = 1.0
    correction[::16, :] = 1.0
    paths = (
        GroupedLinearPath(0, 0, path_width=path_width),
        GroupedLinearPath(path_width, 0, path_width=path_width),
    )
    plan = prepare_grouped_linear(
        (leading, correction),
        paths,
        input_width=2 * path_width,
        output_width=path_width,
        block_k=block_k,
        backward_block_k=block_k,
    )
    source = torch.zeros((65, 2 * path_width), device=device)
    source[:, 0] = 16_777_216.0
    source[:, path_width::16] = 1.0 + 1.0 / 1024.0
    expected = (
        sm80_expected if torch.cuda.get_device_capability(device) == (8, 0) else sm90_expected
    )
    torch.testing.assert_close(
        plan(source),
        torch.full((65, path_width), expected, device=device),
        rtol=0,
        atol=0,
    )

    # Reverse the paths and weights so dX sees the identical ordered fan-in.
    dx_plan = prepare_grouped_linear(
        (leading.transpose(0, 1).contiguous(), correction.transpose(0, 1).contiguous()),
        (
            GroupedLinearPath(0, 0, path_width=path_width),
            GroupedLinearPath(0, path_width, path_width=path_width),
        ),
        input_width=path_width,
        output_width=2 * path_width,
        block_k=block_k,
        backward_block_k=block_k,
    )
    dx_source = torch.zeros((65, path_width), device=device, requires_grad=True)
    (actual_dx,) = torch.autograd.grad(dx_plan(dx_source), dx_source, source)
    torch.testing.assert_close(actual_dx, torch.full_like(dx_source, expected), rtol=0, atol=0)


@pytest.mark.parametrize(("path_width", "block_k"), ((96, 32), (128, 32), (128, 64)))
def test_every_bf16x6_correction_plane_reaches_forward_and_dx(
    exact_fastf32_device: torch.device,
    path_width: int,
    block_k: int,
) -> None:
    """Require all six products, including A2*B0, A1*B1 and A0*B2.

    Each output contains one nonzero scalar product, and its retained terms
    sum exactly in FP32. The discarded BF16x9 terms lie below half an ULP.
    Host tests independently prove equality with the full FP64 product and
    show that dropping any retained product or operand plane changes every
    output. This exact fixture does not tighten random-GEMM error bounds.
    """
    device = exact_fastf32_device
    source_cpu, weight_cpu = correction_plane_operands(path_width)
    expected = (source_cpu.double() @ weight_cpu.double()).float().to(device)
    source = source_cpu.to(device).requires_grad_(True)
    plan = prepare_grouped_linear(
        (weight_cpu.to(device),),
        (GroupedLinearPath(0, 0, path_width=path_width),),
        input_width=path_width,
        output_width=path_width,
        block_k=block_k,
        backward_block_k=block_k,
    )

    actual = plan(source)
    # The diagonal weight is symmetric, so the independent dX launch sees
    # the same exact operands and reference as forward.
    (actual_dx,) = torch.autograd.grad(actual, source, source.detach())
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(actual_dx, expected, rtol=0, atol=0)
    assert plan.runtime_info().forward_calls == 1
    assert plan.runtime_info().backward_calls == 1
    assert plan.runtime_info().fallback_calls == 0


def _random_weight(
    shape: tuple[int, ...],
    *,
    device: torch.device,
    generator: torch.Generator,
    fan_in: int,
) -> torch.Tensor:
    return torch.randn(shape, device=device, generator=generator) / math.sqrt(fan_in)


def _grouped_reference(
    source: torch.Tensor,
    weights: Sequence[torch.Tensor],
    paths: Sequence[GroupedLinearPath],
    *,
    output_width: int,
) -> torch.Tensor:
    output = source.new_zeros((source.shape[0], output_width))
    for weight, path in zip(weights, paths, strict=True):
        scaled_weight = weight * path.coefficient
        for component in range(path.repeat_count):
            input_offset = path.input_offset + component * path.path_width
            output_offset = path.output_offset + component * path.path_width
            output[:, output_offset : output_offset + path.path_width].add_(
                source[:, input_offset : input_offset + path.path_width] @ scaled_weight
            )
    return output


def _grouped_dx_reference(
    grad_output: torch.Tensor,
    weights: Sequence[torch.Tensor],
    paths: Sequence[GroupedLinearPath],
    *,
    input_width: int,
) -> torch.Tensor:
    grad_source = grad_output.new_zeros((grad_output.shape[0], input_width))
    for weight, path in zip(weights, paths, strict=True):
        scaled_weight = weight * path.coefficient
        for component in range(path.repeat_count):
            input_offset = path.input_offset + component * path.path_width
            output_offset = path.output_offset + component * path.path_width
            grad_source[:, input_offset : input_offset + path.path_width].add_(
                grad_output[:, output_offset : output_offset + path.path_width]
                @ scaled_weight.transpose(0, 1)
            )
    return grad_source


def _make_width96_overlap_plan(
    device: torch.device,
    *,
    generator: torch.Generator,
    route_count: int = 1,
) -> tuple[
    tuple[torch.Tensor, ...],
    tuple[GroupedLinearPath, ...],
    PreparedGroupedLinear,
]:
    """Prepare the Small-width topology used by eager, compiled, and routed tests."""
    weight_shape = (
        (_SMALL_PATH_WIDTH, _SMALL_PATH_WIDTH)
        if route_count == 1
        else (route_count, _SMALL_PATH_WIDTH, _SMALL_PATH_WIDTH)
    )
    weights = tuple(
        _random_weight(
            weight_shape,
            device=device,
            generator=generator,
            fan_in=_SMALL_PATH_WIDTH,
        )
        for _ in range(3)
    )
    paths = (
        GroupedLinearPath(0, 0, path_width=_SMALL_PATH_WIDTH),
        GroupedLinearPath(
            _SMALL_PATH_WIDTH,
            0,
            coefficient=-0.375,
            path_width=_SMALL_PATH_WIDTH,
        ),
        GroupedLinearPath(
            _SMALL_PATH_WIDTH,
            _SMALL_PATH_WIDTH,
            coefficient=0.625,
            path_width=_SMALL_PATH_WIDTH,
        ),
    )
    plan = prepare_grouped_linear(
        weights,
        paths,
        input_width=2 * _SMALL_PATH_WIDTH,
        output_width=2 * _SMALL_PATH_WIDTH,
    )
    return weights, paths, plan


def _routed_grouped_reference(
    source: torch.Tensor,
    weights: Sequence[torch.Tensor],
    paths: Sequence[GroupedLinearPath],
    *,
    row_ptr: Sequence[int],
    system_to_route: Sequence[int],
    input_width: int,
    output_width: int,
    backward: bool = False,
) -> torch.Tensor:
    """Apply one strict-FP32 grouped reference per ragged routed system."""
    pieces = []
    for begin, end, route in zip(
        row_ptr[:-1],
        row_ptr[1:],
        system_to_route,
        strict=True,
    ):
        route_weights = tuple(weight[route] for weight in weights)
        if backward:
            piece = _grouped_dx_reference(
                source[begin:end],
                route_weights,
                paths,
                input_width=input_width,
            )
        else:
            piece = _grouped_reference(
                source[begin:end],
                route_weights,
                paths,
                output_width=output_width,
            )
        pieces.append(piece)
    return torch.cat(pieces)


def test_width96_single_route_handles_dynamic_tails_and_production_rows(
    exact_fastf32_device: torch.device,
) -> None:
    """Reuse one prepared Small-width plan across tails and a 12,288-row batch."""
    device = exact_fastf32_device
    generator = torch.Generator(device=device).manual_seed(20_261_101)
    weights, paths, plan = _make_width96_overlap_plan(
        device,
        generator=generator,
    )

    for rows in _DYNAMIC_ROWS:
        source = torch.randn(
            (rows, 2 * _SMALL_PATH_WIDTH),
            device=device,
            generator=generator,
        ).requires_grad_(True)
        grad_output = torch.randn(source.shape, device=device, generator=generator)
        expected = _strict_fp32(
            lambda source=source: _grouped_reference(
                source.detach(),
                weights,
                paths,
                output_width=2 * _SMALL_PATH_WIDTH,
            )
        )
        expected_dx = _strict_fp32(
            lambda grad_output=grad_output: _grouped_dx_reference(
                grad_output,
                weights,
                paths,
                input_width=2 * _SMALL_PATH_WIDTH,
            )
        )

        actual = plan(source)
        (actual_dx,) = torch.autograd.grad(actual, source, grad_output)

        _assert_bf16x6_close(actual, expected)
        _assert_bf16x6_close(actual_dx, expected_dx)

    info = plan.runtime_info()
    assert info.path_width == _SMALL_PATH_WIDTH
    assert info.prepare_calls == 1
    assert info.forward_calls == len(_DYNAMIC_ROWS)
    assert info.backward_calls == len(_DYNAMIC_ROWS)
    assert info.fallback_calls == 0
    assert plan._forward_max_contributions == 2
    assert plan._backward_max_contributions == 2
    assert not plan.has_bias


def test_width96_routed_ragged_forward_and_dx_match_strict_fp32(
    exact_fastf32_device: torch.device,
) -> None:
    """Keep each system-local tail and route-specific Small weight bank exact."""
    device = exact_fastf32_device
    generator = torch.Generator(device=device).manual_seed(20_261_102)
    weights, paths, plan = _make_width96_overlap_plan(
        device,
        generator=generator,
        route_count=2,
    )
    system_rows = (1, 63, 64, 65, 129)
    row_ptr = (0, 1, 64, 128, 193, 322)
    system_to_route = (1, 0, 1, 0, 1)
    schedule = build_route_row_schedule_device(
        torch.tensor(row_ptr, dtype=torch.int32, device=device),
        torch.tensor(system_to_route, dtype=torch.int32, device=device),
        rows=sum(system_rows),
        row_capacity=sum(system_rows),
        route_count=2,
    )
    bound = plan.bind_route_schedule(schedule)
    source = torch.randn(
        (sum(system_rows), 2 * _SMALL_PATH_WIDTH),
        device=device,
        generator=generator,
    ).requires_grad_(True)
    grad_output = torch.randn(source.shape, device=device, generator=generator)
    expected = _strict_fp32(
        lambda: _routed_grouped_reference(
            source.detach(),
            weights,
            paths,
            row_ptr=row_ptr,
            system_to_route=system_to_route,
            input_width=2 * _SMALL_PATH_WIDTH,
            output_width=2 * _SMALL_PATH_WIDTH,
        )
    )
    expected_dx = _strict_fp32(
        lambda: _routed_grouped_reference(
            grad_output,
            weights,
            paths,
            row_ptr=row_ptr,
            system_to_route=system_to_route,
            input_width=2 * _SMALL_PATH_WIDTH,
            output_width=2 * _SMALL_PATH_WIDTH,
            backward=True,
        )
    )

    actual = bound(source)
    (actual_dx,) = torch.autograd.grad(actual, source, grad_output)

    _assert_bf16x6_close(actual, expected)
    _assert_bf16x6_close(actual_dx, expected_dx)
    info = bound.runtime_info()
    assert info.path_width == _SMALL_PATH_WIDTH
    assert info.forward_calls == 1
    assert info.backward_calls == 1
    assert info.fallback_calls == 0


@pytest.mark.compile
def test_width96_runs_eager_and_compiled_with_dynamic_rows(
    exact_fastf32_device: torch.device,
) -> None:
    """Exercise the same Small plan through eager and one dynamic compiled callable."""
    device = exact_fastf32_device
    generator = torch.Generator(device=device).manual_seed(20_261_103)
    weights, paths, plan = _make_width96_overlap_plan(
        device,
        generator=generator,
    )
    compiled = torch.compile(plan, fullgraph=True, dynamic=True)

    try:
        for rows, function in ((63, plan), (65, compiled), (129, compiled)):
            source = torch.randn(
                (rows, 2 * _SMALL_PATH_WIDTH),
                device=device,
                generator=generator,
            ).requires_grad_(True)
            grad_output = torch.randn(source.shape, device=device, generator=generator)
            expected = _strict_fp32(
                lambda source=source: _grouped_reference(
                    source.detach(),
                    weights,
                    paths,
                    output_width=2 * _SMALL_PATH_WIDTH,
                )
            )
            expected_dx = _strict_fp32(
                lambda grad_output=grad_output: _grouped_dx_reference(
                    grad_output,
                    weights,
                    paths,
                    input_width=2 * _SMALL_PATH_WIDTH,
                )
            )

            actual = function(source)
            (actual_dx,) = torch.autograd.grad(actual, source, grad_output)

            _assert_bf16x6_close(actual, expected)
            _assert_bf16x6_close(actual_dx, expected_dx)
    finally:
        torch.compiler.reset()


def test_width96_and_width128_bias_specializations_coexist_in_native_cache(
    exact_fastf32_device: torch.device,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Compile Small/no-bias and default/bias plans without aliasing cache entries."""
    device = exact_fastf32_device
    generator = torch.Generator(device=device).manual_seed(20_261_104)
    weights96, paths96, plan96 = _make_width96_overlap_plan(
        device,
        generator=generator,
    )
    weight128 = _random_weight(
        (_DEFAULT_PATH_WIDTH, _DEFAULT_PATH_WIDTH),
        device=device,
        generator=generator,
        fan_in=_DEFAULT_PATH_WIDTH,
    )
    bias128 = torch.randn((_DEFAULT_PATH_WIDTH,), device=device, generator=generator)
    plan128 = prepare_dense_linear(weight128, bias=bias128)
    source96 = torch.randn(
        (65, 2 * _SMALL_PATH_WIDTH),
        device=device,
        generator=generator,
    ).requires_grad_(True)
    grad96 = torch.randn(source96.shape, device=device, generator=generator)
    source128 = torch.randn(
        (65, _DEFAULT_PATH_WIDTH),
        device=device,
        generator=generator,
    ).requires_grad_(True)
    grad128 = torch.randn(source128.shape, device=device, generator=generator)

    major, minor = torch.cuda.get_device_capability(device)
    native = importlib.import_module(
        f"nvalchemi_models._kernels.fastf32.sm{major}{minor}.grouped_gemm"
    )
    lookup = native._get_compiled
    requested = {}

    def observe_lookup(key):
        handle = lookup(key)
        requested[key] = handle
        return handle

    monkeypatch.setattr(native, "_get_compiled", observe_lookup)

    actual96 = plan96(source96)
    (actual_dx96,) = torch.autograd.grad(actual96, source96, grad96)
    actual128 = plan128(source128)
    (actual_dx128,) = torch.autograd.grad(actual128, source128, grad128)
    expected96 = _strict_fp32(
        lambda: _grouped_reference(
            source96.detach(),
            weights96,
            paths96,
            output_width=2 * _SMALL_PATH_WIDTH,
        )
    )
    expected_dx96 = _strict_fp32(
        lambda: _grouped_dx_reference(
            grad96,
            weights96,
            paths96,
            input_width=2 * _SMALL_PATH_WIDTH,
        )
    )
    expected128 = _strict_fp32(lambda: source128.detach() @ weight128 + bias128)
    expected_dx128 = _strict_fp32(lambda: grad128 @ weight128.transpose(0, 1))

    _assert_bf16x6_close(actual96, expected96)
    _assert_bf16x6_close(actual_dx96, expected_dx96)
    _assert_bf16x6_close(actual128, expected128)
    _assert_bf16x6_close(actual_dx128, expected_dx128)
    assert not plan96.has_bias
    assert plan128.has_bias
    assert plan96.runtime_info().path_width == _SMALL_PATH_WIDTH
    assert plan128.runtime_info().path_width == _DEFAULT_PATH_WIDTH

    assert {key.path_width for key in requested} == {_SMALL_PATH_WIDTH, _DEFAULT_PATH_WIDTH}
    assert all(lookup(key) is handle for key, handle in requested.items())


def test_grouped_overlapping_destinations_reduce_in_one_forward_and_dx_launch(
    exact_fastf32_device: torch.device,
) -> None:
    """Reduce two input paths into one output block and reverse that fan-in in dX."""
    device = exact_fastf32_device
    generator = torch.Generator(device=device).manual_seed(20_260_920)
    weights = tuple(
        _random_weight(
            (_PATH_WIDTH, _PATH_WIDTH),
            device=device,
            generator=generator,
            fan_in=_PATH_WIDTH,
        )
        for _ in range(3)
    )
    paths = (
        GroupedLinearPath(0, 0),
        GroupedLinearPath(_PATH_WIDTH, 0, coefficient=-0.375),
        GroupedLinearPath(_PATH_WIDTH, _PATH_WIDTH, coefficient=0.625),
    )
    plan = prepare_grouped_linear(
        weights,
        paths,
        input_width=2 * _PATH_WIDTH,
        output_width=2 * _PATH_WIDTH,
    )
    source = torch.randn(
        (65, 2 * _PATH_WIDTH),
        device=device,
        generator=generator,
    ).requires_grad_(True)
    grad_output = torch.randn(source.shape, device=device, generator=generator)

    expected = _strict_fp32(
        lambda: _grouped_reference(
            source.detach(),
            weights,
            paths,
            output_width=2 * _PATH_WIDTH,
        )
    )
    expected_dx = _strict_fp32(
        lambda: _grouped_dx_reference(
            grad_output,
            weights,
            paths,
            input_width=2 * _PATH_WIDTH,
        )
    )
    actual = plan(source)
    (actual_dx,) = torch.autograd.grad(actual, source, grad_output)

    _assert_bf16x6_close(actual, expected)
    _assert_bf16x6_close(actual_dx, expected_dx)
    assert plan._forward_max_contributions == 2
    assert plan._backward_max_contributions == 2
    assert not plan.has_bias
    assert plan.runtime_info().forward_calls == 1
    assert plan.runtime_info().backward_calls == 1
    assert plan.runtime_info().fallback_calls == 0


def test_block_diagonal_rectangular_matrices_match_independent_linears(
    exact_fastf32_device: torch.device,
) -> None:
    """Keep two differently shaped linear blocks independent in forward and dX."""
    device = exact_fastf32_device
    generator = torch.Generator(device=device).manual_seed(20_260_921)
    first = _random_weight(
        (_PATH_WIDTH, 2 * _PATH_WIDTH),
        device=device,
        generator=generator,
        fan_in=_PATH_WIDTH,
    )
    second = _random_weight(
        (2 * _PATH_WIDTH, _PATH_WIDTH),
        device=device,
        generator=generator,
        fan_in=2 * _PATH_WIDTH,
    )
    plan = prepare_block_diagonal_linear((first, second))
    source = torch.randn(
        (63, 3 * _PATH_WIDTH),
        device=device,
        generator=generator,
    ).requires_grad_(True)
    grad_output = torch.randn(source.shape, device=device, generator=generator)

    expected = _strict_fp32(
        lambda: torch.cat(
            (
                source.detach()[:, :_PATH_WIDTH] @ first,
                source.detach()[:, _PATH_WIDTH:] @ second,
            ),
            dim=1,
        )
    )
    expected_dx = _strict_fp32(
        lambda: torch.cat(
            (
                grad_output[:, : 2 * _PATH_WIDTH] @ first.transpose(0, 1),
                grad_output[:, 2 * _PATH_WIDTH :] @ second.transpose(0, 1),
            ),
            dim=1,
        )
    )
    actual = plan(source)
    (actual_dx,) = torch.autograd.grad(actual, source, grad_output)

    _assert_bf16x6_close(actual, expected)
    _assert_bf16x6_close(actual_dx, expected_dx)
    assert plan.input_width == 3 * _PATH_WIDTH
    assert plan.output_width == 3 * _PATH_WIDTH
    assert plan.groups_per_route == 4
    assert plan.runtime_info().forward_calls == 1
    assert plan.runtime_info().backward_calls == 1


def test_wide_no_bias_block_k64_balanced_persistent_forward_and_dx(
    exact_fastf32_device: torch.device,
) -> None:
    """Exercise wider K/N, the 64-wide K tile, and explicit persistent scheduling."""
    device = exact_fastf32_device
    generator = torch.Generator(device=device).manual_seed(20_260_922)
    input_width = 3 * _PATH_WIDTH
    output_width = 2 * _PATH_WIDTH
    weight = _random_weight(
        (input_width, output_width),
        device=device,
        generator=generator,
        fan_in=input_width,
    )
    plan = prepare_dense_linear(
        weight,
        bias=None,
        block_k=64,
        backward_block_k=64,
        scheduler_policy="balanced",
        forward_cta_cap_per_sm=1,
        backward_cta_cap_per_sm=1,
    )
    source = torch.randn(
        (129, input_width),
        device=device,
        generator=generator,
    ).requires_grad_(True)
    grad_output = torch.randn(
        (source.shape[0], output_width),
        device=device,
        generator=generator,
    )

    expected = _strict_fp32(lambda: source.detach() @ weight)
    expected_dx = _strict_fp32(lambda: grad_output @ weight.transpose(0, 1))
    actual = plan(source)
    (actual_dx,) = torch.autograd.grad(actual, source, grad_output)

    _assert_bf16x6_close(actual, expected)
    _assert_bf16x6_close(actual_dx, expected_dx)
    assert not plan.has_bias
    assert plan.block_k == 64
    assert plan.backward_block_k == 64
    assert plan.scheduler_policy == "balanced"
    assert plan.runtime_info().forward_calls == 1
    assert plan.runtime_info().backward_calls == 1
    assert plan.runtime_info().fallback_calls == 0


@pytest.mark.parametrize(
    ("state", "message"),
    (
        ("source_weight", r"source weights\[0\] was modified"),
        ("source_bias", "source bias was modified"),
        ("packed_weight", "packed forward weight_big was modified"),
        ("work_table", "prepared forward work table was modified"),
    ),
)
def test_stale_prepared_state_fails_before_launch(
    exact_fastf32_device: torch.device,
    state: str,
    message: str,
) -> None:
    """Reject changed canonical and derived state instead of using stale packing."""
    device = exact_fastf32_device
    generator = torch.Generator(device=device).manual_seed(20_260_923)
    weight = _random_weight(
        (_PATH_WIDTH, _PATH_WIDTH),
        device=device,
        generator=generator,
        fan_in=_PATH_WIDTH,
    )
    bias = torch.randn((_PATH_WIDTH,), device=device, generator=generator)
    plan = prepare_dense_linear(weight, bias=bias)
    targets = {
        "source_weight": weight,
        "source_bias": bias,
        "packed_weight": plan._weights.forward_big,
        "work_table": plan._forward_work,
    }
    targets[state].add_(1)
    source = torch.randn((1, _PATH_WIDTH), device=device, generator=generator)

    with pytest.raises(RuntimeError, match=message):
        plan(source)

    assert plan.runtime_info().forward_calls == 0


def test_weight_mutation_between_forward_and_dx_fails_closed(
    exact_fastf32_device: torch.device,
) -> None:
    """Do not combine a forward made with old packing and dX made with new state."""
    device = exact_fastf32_device
    generator = torch.Generator(device=device).manual_seed(20_260_924)
    weight = _random_weight(
        (_PATH_WIDTH, _PATH_WIDTH),
        device=device,
        generator=generator,
        fan_in=_PATH_WIDTH,
    )
    plan = prepare_dense_linear(weight)
    source = torch.randn(
        (1, _PATH_WIDTH),
        device=device,
        generator=generator,
    ).requires_grad_(True)
    output = plan(source)
    weight.add_(1)

    with pytest.raises(RuntimeError, match=r"source weights\[0\] was modified"):
        torch.autograd.grad(output, source, torch.ones_like(output))

    assert plan.runtime_info().forward_calls == 1
    assert plan.runtime_info().backward_calls == 0


def test_second_derivative_is_rejected_explicitly(
    exact_fastf32_device: torch.device,
) -> None:
    """Document that the prepared operation supports source dX, not double backward."""
    device = exact_fastf32_device
    generator = torch.Generator(device=device).manual_seed(20_260_925)
    weight = _random_weight(
        (_PATH_WIDTH, _PATH_WIDTH),
        device=device,
        generator=generator,
        fan_in=_PATH_WIDTH,
    )
    plan = prepare_dense_linear(weight)
    source = torch.randn(
        (1, _PATH_WIDTH),
        device=device,
        generator=generator,
    ).requires_grad_(True)
    grad_output = torch.randn(
        source.shape,
        device=device,
        generator=generator,
        requires_grad=True,
    )
    output = plan(source)
    (first_dx,) = torch.autograd.grad(
        output,
        source,
        grad_output,
        create_graph=True,
    )

    assert first_dx.requires_grad
    with pytest.raises(RuntimeError, match="trying to differentiate twice"):
        first_dx.sum().backward()


def _ordered_fp32_contribution_fold(terms: Sequence[torch.Tensor]) -> torch.Tensor:
    """Round after each contribution, preserving the ascending group order."""
    total = torch.zeros_like(terms[0])
    for term in terms:
        total = (total.double() + term.double()).float()
    return total


def _33_contribution_correction_fixture(
    path_width: int,
) -> tuple[torch.Tensor, tuple[torch.Tensor, ...], torch.Tensor]:
    """Retain all operand planes while making long-sum association observable."""
    source, diagonal = correction_plane_operands(path_width, rows=65)
    positive = tuple(2.0**exponent for exponent in range(1, 17))
    scales = (*positive, *(-scale for scale in positive), 1.0)
    weights = tuple(diagonal * scale for scale in scales)
    # Diagonal weights give one exact scalar product per output. Each full
    # FP64 product rounded to FP32 equals its six retained BF16x6 products.
    terms = tuple((source.double() * weight.diagonal().double()).float() for weight in weights)
    expected = _ordered_fp32_contribution_fold(terms)
    # The positive prefix exceeds the precision of one FP32 accumulator.
    # Cancellation makes a single final rounding and reversed order observably
    # different; neither is the forward/dX long-sum contract being checked.
    assert bool((expected != sum(term.double() for term in terms).float()).any())
    assert bool((expected != _ordered_fp32_contribution_fold(terms[::-1])).any())
    return source, weights, expected


@pytest.mark.parametrize("exact_fastf32_device", _ARCHITECTURES[:1], indirect=True)
@pytest.mark.parametrize(("path_width", "block_k"), ((96, 32), (128, 32), (128, 64)))
def test_sm80_33_contributions_preserve_ordered_forward_and_dx(
    exact_fastf32_device: torch.device,
    path_width: int,
    block_k: int,
) -> None:
    """Pin all 33 contributions, six correction products, and the FP32 fold.

    All paths overlap at input/output zero, so both canonical work tables
    enumerate them in ascending group-index order. The 33 distinct signed
    power-of-two weight scales include a long positive prefix, cancellation,
    and a final unit contribution. CPU fixture checks independently reject
    every omitted group and each globally omitted retained product/plane.
    """
    device = exact_fastf32_device
    source_cpu, weights_cpu, expected_cpu = _33_contribution_correction_fixture(path_width)
    plan = prepare_grouped_linear(
        tuple(weight.to(device) for weight in weights_cpu),
        tuple(GroupedLinearPath(0, 0, path_width=path_width) for _ in weights_cpu),
        input_width=path_width,
        output_width=path_width,
        block_k=block_k,
        backward_block_k=block_k,
    )
    source = source_cpu.to(device).requires_grad_(True)
    actual = plan(source)
    # Symmetric diagonal weights and the same all-plane grad_output exercise
    # the identical ordered fan-in in the independent dX kernel launch.
    (actual_dx,) = torch.autograd.grad(actual, source, source.detach())
    expected = expected_cpu.to(device)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(actual_dx, expected, rtol=0, atol=0)
    assert plan.runtime_info().forward_calls == 1
    assert plan.runtime_info().backward_calls == 1
    assert plan.runtime_info().fallback_calls == 0
