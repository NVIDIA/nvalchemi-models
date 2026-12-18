# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compiler-visible paired operators for the MACE exact-K64 GEMM."""

from __future__ import annotations

from typing import Any

import torch
from torch import Tensor

from nvalchemi_models._kernels.fastf32.validation import (
    check_guard_versions,
    check_parameter_binding,
    validate_cuda_autocast_disabled,
    validate_flattened_address_range,
    validate_tensor_alignment,
)

from . import shapes


def _validate_source(
    source: Tensor,
    *,
    width: int,
    output_width: int,
    name: str,
) -> None:
    if source.device.type != "cuda" or source.dtype != torch.float32:
        raise TypeError(f"{name} must be a CUDA float32 tensor")
    if source.ndim != 2 or source.shape[1] != width:
        raise ValueError(f"{name} must have shape [rows, {width}]")
    if source.shape[0] <= 0:
        raise ValueError(f"{name} must contain at least one row")
    if not source.is_contiguous():
        raise ValueError(f"{name} must be contiguous")
    validate_tensor_alignment(source, name=name)
    validate_flattened_address_range(
        rows=int(source.shape[0]),
        width=max(width, output_width),
        name=name,
    )


def _validate_planes(
    planes: tuple[Tensor, Tensor, Tensor],
    *,
    shape: tuple[int, int],
    device: torch.device,
    name: str,
) -> None:
    for index, plane in enumerate(planes):
        plane_name = f"{name} plane {index}"
        if plane.device != device or plane.dtype != torch.bfloat16:
            raise TypeError(f"{plane_name} must be a CUDA bfloat16 tensor on {device}")
        if plane.ndim != 2 or tuple(plane.shape) != shape:
            raise ValueError(f"{plane_name} must have shape {list(shape)}")
        if not plane.is_contiguous():
            raise ValueError(f"{plane_name} must be contiguous")
        if plane.requires_grad:
            raise ValueError(f"{plane_name} must be frozen")
        validate_tensor_alignment(plane, name=plane_name)


def _validate_output_width(output_width: int) -> None:
    if isinstance(output_width, bool) or not isinstance(output_width, int):
        raise TypeError("output_width must be an integer")
    if output_width not in shapes.SUPPORTED_OUTPUT_WIDTHS:
        choices = ", ".join(str(width) for width in sorted(shapes.SUPPORTED_OUTPUT_WIDTHS))
        raise ValueError(f"output_width must be one of: {choices}")


@torch.library.custom_op(
    "nvalchemi_models::mace_fastf32_exact_k64",
    mutates_args=(),
    device_types="cuda",
)
def fastf32_exact_k64(
    source: Tensor,
    forward_p0: Tensor,
    forward_p1: Tensor,
    forward_p2: Tensor,
    dx_p0: Tensor,
    dx_p1: Tensor,
    dx_p2: Tensor,
    bound_weight: Tensor | None,
    weight_binding_metadata: list[int],
    output_width: int,
    guard_tensors: list[Tensor],
    guard_sentinels: list[Tensor],
) -> Tensor:
    """Run exact-K64 BF16x6 forward and retain the matched dX planes."""
    validate_cuda_autocast_disabled()
    _validate_output_width(output_width)
    check_guard_versions(guard_tensors, guard_sentinels)
    check_parameter_binding(
        bound_weight,
        None,
        weight_binding_metadata,
        [],
        input_width=shapes.INPUT_WIDTH,
        output_width=output_width,
        device=source.device,
    )
    _validate_source(
        source,
        width=shapes.INPUT_WIDTH,
        output_width=output_width,
        name="exact-K64 source",
    )
    _validate_planes(
        (forward_p0, forward_p1, forward_p2),
        shape=(output_width, shapes.INPUT_WIDTH),
        device=source.device,
        name="exact-K64 forward weight",
    )
    _validate_planes(
        (dx_p0, dx_p1, dx_p2),
        shape=(shapes.INPUT_WIDTH, output_width),
        device=source.device,
        name="exact-K64 dX weight",
    )

    from .dispatch import (
        run_forward,
    )

    return run_forward(
        source.detach(),
        forward_p0,
        forward_p1,
        forward_p2,
    )


@fastf32_exact_k64.register_fake
def _fake_fastf32_exact_k64(
    source: Tensor,
    forward_p0: Tensor,
    forward_p1: Tensor,
    forward_p2: Tensor,
    dx_p0: Tensor,
    dx_p1: Tensor,
    dx_p2: Tensor,
    bound_weight: Tensor | None,
    weight_binding_metadata: list[int],
    output_width: int,
    guard_tensors: list[Tensor],
    guard_sentinels: list[Tensor],
) -> Tensor:
    del forward_p0, forward_p1, forward_p2, dx_p0, dx_p1, dx_p2
    del bound_weight, weight_binding_metadata, guard_tensors, guard_sentinels
    # ``output_width`` and tensor dimensions may be symbolic while Dynamo is
    # tracing.  The real implementation validates their concrete values before
    # launching the kernel; the fake implementation only propagates the shape.
    if source.ndim != 2:
        raise ValueError(f"exact-K64 source must have shape [rows, {shapes.INPUT_WIDTH}]")
    source_width = source.shape[1]
    if isinstance(source_width, int) and source_width != shapes.INPUT_WIDTH:
        raise ValueError(f"exact-K64 source must have shape [rows, {shapes.INPUT_WIDTH}]")
    return source.new_empty((source.shape[0], output_width))


@torch.library.custom_op(
    "nvalchemi_models::mace_fastf32_exact_k64_dx",
    mutates_args=(),
    device_types="cuda",
)
def fastf32_exact_k64_dx(
    grad_output: Tensor,
    dx_p0: Tensor,
    dx_p1: Tensor,
    dx_p2: Tensor,
    output_width: int,
    guard_tensors: list[Tensor],
    guard_sentinels: list[Tensor],
) -> Tensor:
    """Run the matched one-launch input adjoint for exact-K64 forward."""
    validate_cuda_autocast_disabled()
    _validate_output_width(output_width)
    grad_output = grad_output.contiguous()
    check_guard_versions(guard_tensors, guard_sentinels)
    _validate_source(
        grad_output,
        width=output_width,
        output_width=shapes.INPUT_WIDTH,
        name="exact-K64 grad_output",
    )
    _validate_planes(
        (dx_p0, dx_p1, dx_p2),
        shape=(shapes.INPUT_WIDTH, output_width),
        device=grad_output.device,
        name="exact-K64 dX weight",
    )

    from .dispatch import (
        run_dx,
    )

    return run_dx(
        grad_output.detach(),
        dx_p0,
        dx_p1,
        dx_p2,
    )


@fastf32_exact_k64_dx.register_fake
def _fake_fastf32_exact_k64_dx(
    grad_output: Tensor,
    dx_p0: Tensor,
    dx_p1: Tensor,
    dx_p2: Tensor,
    output_width: int,
    guard_tensors: list[Tensor],
    guard_sentinels: list[Tensor],
) -> Tensor:
    del dx_p0, dx_p1, dx_p2, guard_tensors, guard_sentinels
    # Concrete width validation belongs to the real implementation.  Avoid
    # converting symbolic dimensions to Python booleans during fake execution.
    if grad_output.ndim != 2:
        raise ValueError(f"exact-K64 grad_output must have shape [rows, {output_width}]")
    grad_width = grad_output.shape[1]
    if isinstance(grad_width, int) and isinstance(output_width, int) and grad_width != output_width:
        raise ValueError(f"exact-K64 grad_output must have shape [rows, {output_width}]")
    return grad_output.new_empty((grad_output.shape[0], shapes.INPUT_WIDTH))


def _exact_k64_setup_context(
    ctx: Any,
    inputs: tuple[Any, ...],
    output: Tensor,
) -> None:
    """Save only frozen dX planes and guards for the source adjoint."""
    del output
    (
        _source,
        _forward_p0,
        _forward_p1,
        _forward_p2,
        dx_p0,
        dx_p1,
        dx_p2,
        _bound_weight,
        weight_binding_metadata,
        output_width,
        guard_tensors,
        guard_sentinels,
    ) = inputs
    ctx.save_for_backward(dx_p0, dx_p1, dx_p2, *guard_tensors, *guard_sentinels)
    ctx.output_width = output_width
    ctx.guard_count = len(guard_tensors)
    ctx.weight_binding_metadata_empty = not weight_binding_metadata


def _exact_k64_backward(ctx: Any, grad_output: Tensor) -> tuple[Any, ...]:
    """Dispatch only dX; weights and prepared state are intentionally frozen."""
    saved = ctx.saved_tensors
    dx_p0, dx_p1, dx_p2 = saved[:3]
    guard_begin = 3
    guard_end = guard_begin + ctx.guard_count
    guard_tensors = list(saved[guard_begin:guard_end])
    guard_sentinels = list(saved[guard_end:])
    grad_source = fastf32_exact_k64_dx(
        grad_output,
        dx_p0,
        dx_p1,
        dx_p2,
        ctx.output_width,
        guard_tensors,
        guard_sentinels,
    )
    weight_metadata_grad = [] if ctx.weight_binding_metadata_empty else None
    return (
        grad_source,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        weight_metadata_grad,
        None,
        [None] * ctx.guard_count,
        [None] * ctx.guard_count,
    )


fastf32_exact_k64.register_autograd(
    _exact_k64_backward,
    setup_context=_exact_k64_setup_context,
)


__all__ = ["fastf32_exact_k64", "fastf32_exact_k64_dx"]
