# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Qualification tests for routed FastF32 linear plans."""

from __future__ import annotations

import math
from collections.abc import Callable

import pytest
import torch

from nvalchemi_models._kernels.fastf32.linear import (
    PreparedGroupedLinear,
    PreparedRouteSchedule,
    build_route_row_schedule_device,
    prepare_dense_linear,
)
from nvalchemi_models._kernels.fastf32.runtime import require_cute_runtime

_WIDTH = 128
_SYSTEM_ROWS = (63, 64, 65)
_ROW_PTR = (0, 63, 127, 192)
_SYSTEM_TO_ROUTE = (1, 0, 1)
_RELATIVE_L2_TOLERANCE = 2.0e-5
_MAX_ABS_TOLERANCE = 5.0e-5
_ARCHITECTURES = (
    pytest.param((8, 0), id="sm80", marks=pytest.mark.exact_capability(8, 0)),
    pytest.param((9, 0), id="sm90", marks=pytest.mark.exact_capability(9, 0)),
)


@pytest.fixture(params=_ARCHITECTURES)
def exact_supported_device(
    request: pytest.FixtureRequest,
) -> torch.device:
    """Select a device only when it exactly matches a shipped backend."""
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
    return device


def _make_schedule(
    device: torch.device,
    *,
    route_count: int = 2,
) -> PreparedRouteSchedule:
    row_ptr = torch.tensor(_ROW_PTR, dtype=torch.int32, device=device)
    system_to_route = torch.tensor(_SYSTEM_TO_ROUTE, dtype=torch.int32, device=device)
    return build_route_row_schedule_device(
        row_ptr,
        system_to_route,
        rows=sum(_SYSTEM_ROWS),
        row_capacity=sum(_SYSTEM_ROWS),
        route_count=route_count,
    )


def _make_routed_plan(
    device: torch.device,
    *,
    seed: int = 20_260_905,
) -> tuple[torch.Tensor, torch.Tensor, PreparedGroupedLinear]:
    generator = torch.Generator(device=device).manual_seed(seed)
    weights = torch.randn(
        (2, _WIDTH, _WIDTH),
        device=device,
        generator=generator,
    ) / math.sqrt(_WIDTH)
    bias = torch.randn((_WIDTH,), device=device, generator=generator)
    return weights, bias, prepare_dense_linear(weights, bias=bias)


def _strict_fp32(function: Callable[[], torch.Tensor]) -> torch.Tensor:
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
    delta = actual.detach().double() - expected.detach().double()
    relative_l2 = torch.linalg.vector_norm(delta) / torch.linalg.vector_norm(
        expected.detach().double()
    ).clamp_min(1.0e-300)
    assert float(relative_l2) <= _RELATIVE_L2_TOLERANCE
    assert float(delta.abs().max()) <= _MAX_ABS_TOLERANCE


def _routed_reference(
    source: torch.Tensor,
    weights: torch.Tensor,
    bias: torch.Tensor | None = None,
    *,
    transpose_weights: bool = False,
) -> torch.Tensor:
    pieces = []
    for begin, end, route in zip(
        _ROW_PTR[:-1],
        _ROW_PTR[1:],
        _SYSTEM_TO_ROUTE,
        strict=True,
    ):
        weight = weights[route]
        if transpose_weights:
            weight = weight.transpose(0, 1)
        piece = source[begin:end] @ weight
        pieces.append(piece if bias is None else piece + bias)
    return torch.cat(pieces)


@pytest.mark.cuda
def test_route_major_table_preserves_63_64_65_row_system_boundaries(
    exact_supported_device: torch.device,
) -> None:
    schedule = _make_schedule(exact_supported_device)

    expected = torch.tensor(
        (
            (63, 64, 0, 0),
            (0, 63, 1, 0),
            (127, 64, 1, 0),
            (191, 1, 1, 0),
            (0, 0, 0, 0),
        ),
        dtype=torch.int32,
        device=exact_supported_device,
    )
    torch.testing.assert_close(schedule._table, expected)
    assert schedule.rows == 192
    assert schedule.row_capacity == 192
    assert schedule.route_count == 2
    assert schedule.tile_rows == 64
    assert schedule.tile_capacity == 5


@pytest.mark.cuda
def test_two_route_forward_and_dx_respect_each_system_tail(
    exact_supported_device: torch.device,
) -> None:
    try:
        require_cute_runtime(exact_supported_device)
    except RuntimeError as error:
        if "CuTe DSL import failed" in str(error):
            pytest.skip(str(error))
        raise

    weights, bias, plan = _make_routed_plan(exact_supported_device)
    bound = plan.bind_route_schedule(_make_schedule(exact_supported_device))
    generator = torch.Generator(device=exact_supported_device).manual_seed(20_261_005)
    source = torch.randn(
        (sum(_SYSTEM_ROWS), _WIDTH),
        device=exact_supported_device,
        generator=generator,
    ).requires_grad_(True)
    grad_output = torch.randn(
        source.shape,
        device=exact_supported_device,
        generator=generator,
    )

    expected = _strict_fp32(lambda: _routed_reference(source.detach(), weights, bias))
    expected_dx = _strict_fp32(
        lambda: _routed_reference(
            grad_output,
            weights,
            transpose_weights=True,
        )
    )
    actual = bound(source)
    (actual_dx,) = torch.autograd.grad(actual, source, grad_output)

    _assert_bf16x6_close(actual, expected)
    _assert_bf16x6_close(actual_dx, expected_dx)
    assert plan.runtime_info().forward_calls == 1
    assert plan.runtime_info().backward_calls == 1
    assert plan.runtime_info().fallback_calls == 0


@pytest.mark.cuda
def test_mutated_schedule_is_rejected_before_eager_forward(
    exact_supported_device: torch.device,
) -> None:
    _, _, plan = _make_routed_plan(exact_supported_device)
    schedule = _make_schedule(exact_supported_device)
    bound = plan.bind_route_schedule(schedule)
    schedule._table[0, 3].add_(1)
    source = torch.randn((sum(_SYSTEM_ROWS), _WIDTH), device=exact_supported_device)

    with pytest.raises(RuntimeError, match="route schedule table was modified"):
        bound(source)


@pytest.mark.cuda
def test_mutation_between_eager_forward_and_backward_is_rejected(
    exact_supported_device: torch.device,
) -> None:
    try:
        require_cute_runtime(exact_supported_device)
    except RuntimeError as error:
        if "CuTe DSL import failed" in str(error):
            pytest.skip(str(error))
        raise

    _, _, plan = _make_routed_plan(exact_supported_device)
    schedule = _make_schedule(exact_supported_device)
    bound = plan.bind_route_schedule(schedule)
    source = torch.randn(
        (sum(_SYSTEM_ROWS), _WIDTH),
        device=exact_supported_device,
        requires_grad=True,
    )
    output = bound(source)
    schedule._table[0, 3].add_(1)

    with pytest.raises(RuntimeError, match="modified by an inplace operation"):
        torch.autograd.grad(output, source, torch.ones_like(output))


@pytest.mark.cuda
@pytest.mark.compile
def test_bound_route_schedule_runs_through_one_compiled_graph(
    exact_supported_device: torch.device,
) -> None:
    try:
        require_cute_runtime(exact_supported_device)
    except RuntimeError as error:
        if "CuTe DSL import failed" in str(error):
            pytest.skip(str(error))
        raise

    weights, bias, plan = _make_routed_plan(exact_supported_device, seed=20_260_906)
    bound = plan.bind_route_schedule(_make_schedule(exact_supported_device))
    generator = torch.Generator(device=exact_supported_device).manual_seed(20_261_006)
    source = torch.randn(
        (sum(_SYSTEM_ROWS), _WIDTH),
        device=exact_supported_device,
        generator=generator,
    ).requires_grad_(True)
    grad_output = torch.randn(
        source.shape,
        device=exact_supported_device,
        generator=generator,
    )
    compiled = torch.compile(bound, fullgraph=True)

    try:
        actual = compiled(source)
        (actual_dx,) = torch.autograd.grad(actual, source, grad_output)
    finally:
        torch.compiler.reset()

    expected = _strict_fp32(lambda: _routed_reference(source.detach(), weights, bias))
    expected_dx = _strict_fp32(
        lambda: _routed_reference(
            grad_output,
            weights,
            transpose_weights=True,
        )
    )
    _assert_bf16x6_close(actual, expected)
    _assert_bf16x6_close(actual_dx, expected_dx)


@pytest.mark.cuda
def test_bound_route_schedule_replays_forward_and_dx_in_cuda_graph(
    exact_supported_device: torch.device,
) -> None:
    try:
        require_cute_runtime(exact_supported_device)
    except RuntimeError as error:
        if "CuTe DSL import failed" in str(error):
            pytest.skip(str(error))
        raise

    weights, bias, plan = _make_routed_plan(exact_supported_device, seed=20_260_907)
    bound = plan.bind_route_schedule(_make_schedule(exact_supported_device))
    generator = torch.Generator(device=exact_supported_device).manual_seed(20_261_007)
    warm_source = torch.randn(
        (sum(_SYSTEM_ROWS), _WIDTH),
        device=exact_supported_device,
        generator=generator,
    ).requires_grad_(True)
    warm_grad = torch.randn(
        warm_source.shape,
        device=exact_supported_device,
        generator=generator,
    )

    # Compile both CuTe directions before graph capture.
    warm_output = bound(warm_source)
    torch.autograd.grad(warm_output, warm_source, warm_grad)
    torch.cuda.synchronize(exact_supported_device)

    static_source = torch.randn(
        warm_source.shape,
        device=exact_supported_device,
        generator=generator,
        requires_grad=True,
    )
    static_grad = torch.randn(
        warm_grad.shape,
        device=exact_supported_device,
        generator=generator,
    )

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured_output = bound(static_source)
        (captured_dx,) = torch.autograd.grad(
            captured_output,
            static_source,
            static_grad,
        )

    graph.replay()
    expected = _strict_fp32(lambda: _routed_reference(static_source.detach(), weights, bias))
    expected_dx = _strict_fp32(
        lambda: _routed_reference(
            static_grad,
            weights,
            transpose_weights=True,
        )
    )
    _assert_bf16x6_close(captured_output, expected)
    _assert_bf16x6_close(captured_dx, expected_dx)


@pytest.mark.parametrize("rows", (191, 193))
@pytest.mark.cuda
def test_bound_plan_rejects_a_different_source_row_count(
    exact_supported_device: torch.device,
    rows: int,
) -> None:
    _, _, plan = _make_routed_plan(exact_supported_device)
    bound = plan.bind_route_schedule(_make_schedule(exact_supported_device))
    source = torch.empty((rows, _WIDTH), device=exact_supported_device)

    with pytest.raises(ValueError, match="bound row count 192"):
        bound(source)


def test_prepared_schedule_cannot_be_constructed_directly() -> None:
    table = torch.empty((1, 4), dtype=torch.int32)
    sentinel = torch.empty(0, dtype=torch.uint8)

    with pytest.raises(TypeError, match="must be created with build_route_row_schedule_device"):
        PreparedRouteSchedule(
            table,
            sentinel,
            rows=1,
            row_capacity=1,
            route_count=1,
            tile_rows=64,
            token=object(),
        )


@pytest.mark.cuda
def test_binding_rejects_raw_tables_and_route_metadata_mismatch(
    exact_supported_device: torch.device,
) -> None:
    _, _, plan = _make_routed_plan(exact_supported_device)
    schedule = _make_schedule(exact_supported_device)

    with pytest.raises(TypeError, match="build_route_row_schedule_device"):
        plan.bind_route_schedule(schedule._table)

    wrong_route_count = _make_schedule(exact_supported_device, route_count=3)
    with pytest.raises(ValueError, match="route_count does not match"):
        plan.bind_route_schedule(wrong_route_count)


@pytest.mark.cuda
def test_builder_rejects_non_kernel_tile_rows(
    exact_supported_device: torch.device,
) -> None:
    row_ptr = torch.tensor(_ROW_PTR, dtype=torch.int32, device=exact_supported_device)
    system_to_route = torch.tensor(
        _SYSTEM_TO_ROUTE,
        dtype=torch.int32,
        device=exact_supported_device,
    )

    with pytest.raises(ValueError, match="kernel tile size 64"):
        build_route_row_schedule_device(
            row_ptr,
            system_to_route,
            rows=sum(_SYSTEM_ROWS),
            row_capacity=sum(_SYSTEM_ROWS),
            route_count=2,
            tile_rows=32,
        )
