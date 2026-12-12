# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Focused GPU qualification for the ready-made FastF32 linear operation."""

from __future__ import annotations

import math
from collections.abc import Callable

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from nvalchemi_models._kernels.fastf32.linear.plan import (
    GROUPED_SM80_BACKEND,
    GROUPED_SM90_BACKEND,
)
from nvalchemi_models._kernels.fastf32.runtime import require_cute_runtime
from nvalchemi_models.nn import FastF32Linear

_WIDTH = 128
_RELATIVE_L2_TOLERANCE = 2.0e-5
_MAX_ABS_TOLERANCE = 5.0e-5
_ARCHITECTURES = (
    pytest.param((8, 0), id="sm80", marks=pytest.mark.exact_capability(8, 0)),
    pytest.param((9, 0), id="sm90", marks=pytest.mark.exact_capability(9, 0)),
)
_BACKENDS = {
    (8, 0): GROUPED_SM80_BACKEND,
    (9, 0): GROUPED_SM90_BACKEND,
}

pytestmark = pytest.mark.cuda


@pytest.fixture(params=_ARCHITECTURES)
def exact_fastf32_device(
    request: pytest.FixtureRequest,
) -> tuple[torch.device, tuple[int, int]]:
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

    try:
        require_cute_runtime(device)
    except RuntimeError as error:
        if "CuTe DSL import failed" in str(error):
            pytest.skip(str(error))
        raise
    return device, expected


def _make_linear(
    device: torch.device,
    *,
    seed: int,
    bias: bool = True,
) -> tuple[nn.Linear, FastF32Linear]:
    generator = torch.Generator(device=device).manual_seed(seed)
    reference = nn.Linear(_WIDTH, _WIDTH, bias=bias, device=device, dtype=torch.float32)
    with torch.no_grad():
        reference.weight.copy_(
            torch.randn(
                reference.weight.shape,
                device=device,
                generator=generator,
            )
            / math.sqrt(_WIDTH)
        )
        if reference.bias is not None:
            reference.bias.copy_(
                torch.randn(reference.bias.shape, device=device, generator=generator)
            )
    reference.requires_grad_(False).eval()
    return reference, FastF32Linear.from_linear(reference)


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


def _assert_bf16x6_close(
    actual: torch.Tensor,
    expected: torch.Tensor,
    *,
    max_abs: float = _MAX_ABS_TOLERANCE,
) -> None:
    assert actual.shape == expected.shape
    assert bool(torch.isfinite(actual).all())
    assert bool(torch.isfinite(expected).all())
    delta = actual.detach().double() - expected.detach().double()
    relative_l2 = torch.linalg.vector_norm(delta) / torch.linalg.vector_norm(
        expected.detach().double()
    ).clamp_min(1.0e-300)
    assert float(relative_l2) <= _RELATIVE_L2_TOLERANCE
    assert float(delta.abs().max()) <= max_abs


@pytest.mark.parametrize("rows", (1, 63, 64, 65))
def test_dense_bias_forward_and_dx_cover_arbitrary_row_tails(
    exact_fastf32_device: tuple[torch.device, tuple[int, int]],
    rows: int,
) -> None:
    """Match strict FP32 for a tiny batch, both tail shapes, and a full tile."""
    device, capability = exact_fastf32_device
    reference, linear = _make_linear(device, seed=20_260_905 + rows)
    generator = torch.Generator(device=device).manual_seed(20_261_005 + rows)
    source = torch.randn(
        (rows, _WIDTH),
        device=device,
        generator=generator,
    ).requires_grad_(True)
    grad_output = torch.randn(
        (rows, _WIDTH),
        device=device,
        generator=generator,
    )

    expected = _strict_fp32(lambda: F.linear(source.detach(), reference.weight, reference.bias))
    expected_dx = _strict_fp32(lambda: grad_output @ reference.weight)
    actual = linear(source)
    (actual_dx,) = torch.autograd.grad(actual, source, grad_output)

    _assert_bf16x6_close(actual, expected)
    _assert_bf16x6_close(actual_dx, expected_dx)
    assert linear.backend == _BACKENDS[capability]
    assert linear.bias is not None
    assert linear.runtime_info().fallback_calls == 0


@pytest.mark.parametrize("entrypoint", ("adapter", "prepared_plan"))
def test_eager_cuda_autocast_rejects_forward_and_dx_before_native_dispatch(
    exact_fastf32_device: tuple[torch.device, tuple[int, int]],
    entrypoint: str,
) -> None:
    """Fail closed at both eager entry points and at the later source adjoint."""
    device, _ = exact_fastf32_device
    _, linear = _make_linear(device, seed=20_260_909)
    operation = linear if entrypoint == "adapter" else linear._fastf32_plan
    source = torch.randn((17, _WIDTH), device=device).requires_grad_(True)

    with torch.autocast("cuda", dtype=torch.float16):
        with pytest.raises(RuntimeError, match="CUDA autocast is unsupported for FastF32"):
            operation(source)
    assert linear.runtime_info().forward_calls == 0

    output = operation(source)
    with torch.autocast("cuda", dtype=torch.float16):
        with pytest.raises(RuntimeError, match="CUDA autocast is unsupported for FastF32"):
            torch.autograd.grad(output, source, torch.ones_like(output))
    assert linear.runtime_info().forward_calls == 1
    assert linear.runtime_info().backward_calls == 0


@pytest.mark.compile
def test_torch_compile_keeps_dynamic_rows_and_matched_dx(
    exact_fastf32_device: tuple[torch.device, tuple[int, int]],
) -> None:
    """Use one full graph for a complete tile and a one-row tail."""
    device, _ = exact_fastf32_device
    reference, linear = _make_linear(device, seed=20_260_910)
    generator = torch.Generator(device=device).manual_seed(20_261_010)
    compiled = torch.compile(linear, fullgraph=True, dynamic=True)

    try:
        for index, rows in enumerate((64, 65)):
            source = torch.randn(
                (rows, _WIDTH),
                device=device,
                generator=generator,
            ).requires_grad_(True)
            grad_output = torch.randn(
                (rows, _WIDTH),
                device=device,
                generator=generator,
            )
            if index == 0:
                actual = compiled(source)
                (actual_dx,) = torch.autograd.grad(actual, source, grad_output)
            else:
                with torch._dynamo.config.patch(error_on_recompile=True):
                    actual = compiled(source)
                    (actual_dx,) = torch.autograd.grad(actual, source, grad_output)

            expected = _strict_fp32(
                lambda source=source: F.linear(
                    source.detach(),
                    reference.weight,
                    reference.bias,
                )
            )
            expected_dx = _strict_fp32(
                lambda grad_output=grad_output: grad_output @ reference.weight
            )
            _assert_bf16x6_close(actual, expected)
            _assert_bf16x6_close(actual_dx, expected_dx)
    finally:
        torch.compiler.reset()


@pytest.mark.compile
def test_torch_compile_rejects_cuda_autocast_in_custom_op_forward_and_dx(
    exact_fastf32_device: tuple[torch.device, tuple[int, int]],
) -> None:
    """Keep the host-only rejection inside both runtime custom operators."""
    device, _ = exact_fastf32_device
    _, linear = _make_linear(device, seed=20_260_911)
    source = torch.randn((17, _WIDTH), device=device).requires_grad_(True)
    compiled = torch.compile(linear, backend="eager", fullgraph=True)

    try:
        output = compiled(source)
        with torch.autocast("cuda", dtype=torch.float16):
            with pytest.raises(RuntimeError, match="CUDA autocast is unsupported for FastF32"):
                compiled(source.detach())
            with pytest.raises(RuntimeError, match="CUDA autocast is unsupported for FastF32"):
                torch.autograd.grad(output, source, torch.ones_like(output))
    finally:
        torch.compiler.reset()


@pytest.mark.compile
def test_torch_compile_biasless_forward_and_dx_preserve_empty_bias_metadata(
    exact_fastf32_device: tuple[torch.device, tuple[int, int]],
) -> None:
    """Exercise a live weight binding while the optional bias metadata stays empty."""
    device, _ = exact_fastf32_device
    reference, linear = _make_linear(device, seed=20_260_912, bias=False)
    generator = torch.Generator(device=device).manual_seed(20_261_012)
    source = torch.randn(
        (17, _WIDTH),
        device=device,
        generator=generator,
    ).requires_grad_(True)
    grad_output = torch.randn(source.shape, device=device, generator=generator)
    compiled = torch.compile(linear, fullgraph=True)

    try:
        actual = compiled(source)
        (actual_dx,) = torch.autograd.grad(actual, source, grad_output)
    finally:
        torch.compiler.reset()

    expected = _strict_fp32(lambda: F.linear(source.detach(), reference.weight))
    expected_dx = _strict_fp32(lambda: grad_output @ reference.weight)
    _assert_bf16x6_close(actual, expected)
    _assert_bf16x6_close(actual_dx, expected_dx)
    assert linear.bias is None


@pytest.mark.compile
@pytest.mark.parametrize("parameter_name", ("weight", "bias"))
@pytest.mark.parametrize("replace_after_first_call", (False, True))
def test_torch_compile_rejects_same_shape_parameter_replacement(
    exact_fastf32_device: tuple[torch.device, tuple[int, int]],
    parameter_name: str,
    replace_after_first_call: bool,
) -> None:
    """Keep live Parameters visible even when Dynamo would otherwise omit them."""
    device, _ = exact_fastf32_device
    _, linear = _make_linear(device, seed=20_260_912)
    source = torch.randn((17, _WIDTH), device=device)
    compiled = torch.compile(linear, backend="eager", fullgraph=True)

    try:
        if replace_after_first_call:
            compiled(source)

        original = getattr(linear, parameter_name)
        assert isinstance(original, nn.Parameter)
        incompatible = linear.load_state_dict(
            {parameter_name: original.detach().clone()},
            strict=False,
            assign=True,
        )
        assert getattr(linear, parameter_name) is not original
        assert parameter_name not in incompatible.unexpected_keys

        with pytest.raises(
            RuntimeError,
            match=rf"FastF32 bound {parameter_name} was replaced or rebound.*rebuild",
        ):
            compiled(source)
    finally:
        torch.compiler.reset()


def _misaligned_contiguous(rows: int, width: int, device: torch.device) -> torch.Tensor:
    storage = torch.empty(rows * width + 1, dtype=torch.float32, device=device)
    result = storage[1:].view(rows, width)
    assert result.is_contiguous()
    assert result.data_ptr() % 16
    return result


def test_offset_contiguous_source_and_grad_output_fail_before_launch(
    exact_fastf32_device: tuple[torch.device, tuple[int, int]],
) -> None:
    """State the native alignment contract clearly for unusual offset views."""
    device, _ = exact_fastf32_device
    _, linear = _make_linear(device, seed=20_260_913)

    with pytest.raises(ValueError, match="source must be 16-byte aligned"):
        linear(_misaligned_contiguous(1, _WIDTH, device))

    source = torch.randn((1, _WIDTH), device=device).requires_grad_(True)
    output = linear(source)
    with pytest.raises(ValueError, match="grad_output must be 16-byte aligned"):
        torch.autograd.grad(
            output,
            source,
            _misaligned_contiguous(1, _WIDTH, device),
        )


@pytest.mark.compile
def test_compiled_offset_contiguous_source_fails_before_launch(
    exact_fastf32_device: tuple[torch.device, tuple[int, int]],
) -> None:
    """Keep the same alignment failure on the opaque compiled path."""
    device, _ = exact_fastf32_device
    _, linear = _make_linear(device, seed=20_260_914)
    compiled = torch.compile(linear, backend="eager", fullgraph=True)

    try:
        with pytest.raises(ValueError, match="source must be 16-byte aligned"):
            compiled(_misaligned_contiguous(1, _WIDTH, device))
    finally:
        torch.compiler.reset()


def test_cuda_graph_replays_forward_and_dx_with_new_inputs(
    exact_fastf32_device: tuple[torch.device, tuple[int, int]],
) -> None:
    """Capture both launches once, then replay them for new source and dY values."""
    device, _ = exact_fastf32_device
    reference, linear = _make_linear(device, seed=20_260_915)
    generator = torch.Generator(device=device).manual_seed(20_261_015)

    # Compile both CuTe directions before capture; JIT compilation itself is
    # intentionally outside the CUDA Graph.
    warm_source = torch.randn(
        (65, _WIDTH),
        device=device,
        generator=generator,
    ).requires_grad_(True)
    warm_grad = torch.randn(
        (65, _WIDTH),
        device=device,
        generator=generator,
    )
    warm_output = linear(warm_source)
    torch.autograd.grad(warm_output, warm_source, warm_grad)
    torch.cuda.synchronize(device)

    static_source = torch.empty_like(warm_source, requires_grad=True)
    static_grad = torch.empty_like(warm_grad)
    first_source = torch.randn(
        static_source.shape,
        device=device,
        generator=generator,
    )
    first_grad = torch.randn(
        static_grad.shape,
        device=device,
        generator=generator,
    )
    with torch.no_grad():
        static_source.copy_(first_source)
        static_grad.copy_(first_grad)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured_output = linear(static_source)
        (captured_dx,) = torch.autograd.grad(captured_output, static_source, static_grad)

    def replay(
        source: torch.Tensor,
        grad_output: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        with torch.no_grad():
            static_source.copy_(source)
            static_grad.copy_(grad_output)
        graph.replay()
        return captured_output.detach().clone(), captured_dx.detach().clone()

    first_output, first_dx = replay(first_source, first_grad)
    second_source = torch.randn(
        static_source.shape,
        device=device,
        generator=generator,
    )
    second_grad = torch.randn(
        static_grad.shape,
        device=device,
        generator=generator,
    )
    second_output, second_dx = replay(second_source, second_grad)

    for source, grad_output, actual, actual_dx in (
        (first_source, first_grad, first_output, first_dx),
        (second_source, second_grad, second_output, second_dx),
    ):
        expected = _strict_fp32(
            lambda source=source: F.linear(source, reference.weight, reference.bias)
        )
        expected_dx = _strict_fp32(lambda grad_output=grad_output: grad_output @ reference.weight)
        _assert_bf16x6_close(actual, expected)
        _assert_bf16x6_close(actual_dx, expected_dx)

    assert not torch.equal(first_output, second_output)
    assert not torch.equal(first_dx, second_dx)
