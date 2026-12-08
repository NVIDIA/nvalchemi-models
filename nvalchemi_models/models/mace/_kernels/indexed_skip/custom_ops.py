# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compiler-visible operators for the MACE indexed BF16x6 linear.

The prepared plan owns every tensor passed here. These operators keep the
CuTe/TVM-FFI call opaque to Dynamo while exposing packed weights and bound
system state as graph inputs. Forward and source dX each dispatch exactly one
indexed CuTe GEMM kernel. A sparse dX layout requests a zeroed output for
omitted logical tiles; weight and route gradients are unsupported.
"""

from __future__ import annotations

from typing import Any

import torch
from torch import Tensor

from nvalchemi_models._kernels.fastf32.validation import (
    check_guard_versions,
    check_parameter_binding,
    validate_cuda_autocast_disabled,
    validate_flattened_address_range,
    validate_packed_group_range,
    validate_tensor_alignment,
)

_SUPPORTED_PATH_WIDTHS = frozenset({96, 128})
_TASK_FIELDS = 5


def _validate_direction_tensors(
    source: Tensor,
    weight_big: Tensor,
    weight_small: Tensor,
    permutation: Tensor,
    tasks: Tensor,
    *,
    input_width: int,
    output_width: int,
    path_width: int,
    route_count: int,
    groups_per_route: int,
) -> None:
    """Validate the host-visible portion of the private indexed ABI."""
    if source.device.type != "cuda" or source.dtype != torch.float32:
        raise TypeError("indexed BF16x6 source must be a CUDA float32 tensor")
    if source.ndim != 2 or source.shape[1] != input_width:
        raise ValueError(f"indexed BF16x6 source must have shape [rows, {input_width}]")
    if not source.is_contiguous():
        raise ValueError("indexed BF16x6 source must be contiguous")
    if weight_big.dtype != torch.bfloat16 or weight_big.ndim != 3:
        raise TypeError("indexed BF16x6 leading weights must be rank-three bfloat16")
    if weight_small.dtype != torch.bfloat16 or weight_small.ndim != 3:
        raise TypeError("indexed BF16x6 residual weights must be rank-three bfloat16")
    if path_width not in _SUPPORTED_PATH_WIDTHS:
        raise ValueError("indexed BF16x6 path_width must be 96 or 128")
    groups = route_count * groups_per_route
    expected_big = (groups, path_width, path_width)
    expected_small = (2 * groups, path_width, path_width)
    if tuple(weight_big.shape) != expected_big:
        raise ValueError(f"indexed BF16x6 leading weights must have shape {list(expected_big)}")
    if tuple(weight_small.shape) != expected_small:
        raise ValueError(f"indexed BF16x6 residual weights must have shape {list(expected_small)}")
    if permutation.dtype != torch.int32 or permutation.ndim != 1:
        raise TypeError("indexed BF16x6 permutation must be a rank-one int32 tensor")
    if permutation.shape[0] != source.shape[0] or not permutation.is_contiguous():
        raise ValueError("indexed BF16x6 permutation must be contiguous with one entry per row")
    if tasks.dtype != torch.int32 or tasks.ndim != 2:
        raise TypeError("indexed BF16x6 tasks must be a rank-two int32 tensor")
    if tasks.shape[0] <= 0 or tasks.shape[1] != _TASK_FIELDS or not tasks.is_contiguous():
        raise ValueError("indexed BF16x6 tasks must be contiguous with shape [tasks, 5]")
    tensors = (weight_big, weight_small, permutation, tasks)
    if any(tensor.device != source.device for tensor in tensors):
        raise ValueError("all indexed BF16x6 tensors must share one CUDA device")
    if weight_big.requires_grad or weight_small.requires_grad:
        raise ValueError("indexed BF16x6 packed weights must be frozen")
    if permutation.requires_grad or tasks.requires_grad:
        raise ValueError("indexed BF16x6 schedule tensors must be frozen")
    if output_width <= 0 or output_width % path_width:
        raise ValueError("indexed BF16x6 output width must be a positive multiple of path_width")
    validate_packed_group_range(
        route_count=route_count,
        groups_per_route=groups_per_route,
        path_width=path_width,
    )
    validate_tensor_alignment(source, name="indexed BF16x6 source")
    validate_flattened_address_range(
        rows=int(source.shape[0]),
        width=max(input_width, output_width),
        name="indexed BF16x6 source",
    )


@torch.library.custom_op(
    "nvalchemi_models::_mace_fastf32_indexed_skip",
    mutates_args=(),
    device_types="cuda",
)
def fastf32_indexed_linear(
    source: Tensor,
    forward_big: Tensor,
    forward_small: Tensor,
    backward_big: Tensor,
    backward_small: Tensor,
    permutation: Tensor,
    forward_tasks: Tensor,
    backward_tasks: Tensor,
    bound_weight: Tensor | None,
    weight_binding_metadata: list[int],
    block_k: int,
    backward_block_k: int,
    input_width: int,
    output_width: int,
    path_width: int,
    route_count: int,
    groups_per_route: int,
    all_tiles_full: bool,
    backward_zero_initialize_output: bool,
    guard_tensors: list[Tensor],
    guard_sentinels: list[Tensor],
) -> Tensor:
    """Execute one prepared indexed forward and retain matched dX state."""
    validate_cuda_autocast_disabled()
    check_guard_versions(guard_tensors, guard_sentinels)
    check_parameter_binding(
        bound_weight,
        None,
        weight_binding_metadata,
        [],
        input_width=input_width,
        output_width=output_width,
        device=source.device,
    )
    _validate_direction_tensors(
        source,
        forward_big,
        forward_small,
        permutation,
        forward_tasks,
        input_width=input_width,
        output_width=output_width,
        path_width=path_width,
        route_count=route_count,
        groups_per_route=groups_per_route,
    )
    del backward_big, backward_small, backward_tasks, backward_block_k
    del backward_zero_initialize_output

    from nvalchemi_models.models.mace._kernels.indexed_skip.dispatch import (
        run_direction,
    )

    return run_direction(
        source.detach(),
        forward_big,
        forward_small,
        permutation,
        forward_tasks,
        block_k=block_k,
        output_width=output_width,
        path_width=path_width,
        all_tiles_full=all_tiles_full,
        zero_initialize_output=False,
    )


@fastf32_indexed_linear.register_fake
def _fake_fastf32_indexed_linear(
    source: Tensor,
    forward_big: Tensor,
    forward_small: Tensor,
    backward_big: Tensor,
    backward_small: Tensor,
    permutation: Tensor,
    forward_tasks: Tensor,
    backward_tasks: Tensor,
    bound_weight: Tensor | None,
    weight_binding_metadata: list[int],
    block_k: int,
    backward_block_k: int,
    input_width: int,
    output_width: int,
    path_width: int,
    route_count: int,
    groups_per_route: int,
    all_tiles_full: bool,
    backward_zero_initialize_output: bool,
    guard_tensors: list[Tensor],
    guard_sentinels: list[Tensor],
) -> Tensor:
    del forward_big, forward_small, backward_big, backward_small
    del permutation, forward_tasks, backward_tasks, bound_weight
    del weight_binding_metadata, block_k, backward_block_k, all_tiles_full
    del backward_zero_initialize_output
    del guard_tensors, guard_sentinels
    if source.ndim != 2 or source.shape[1] != input_width:
        raise ValueError(f"indexed BF16x6 source must have shape [rows, {input_width}]")
    validate_packed_group_range(
        route_count=route_count,
        groups_per_route=groups_per_route,
        path_width=path_width,
    )
    return source.new_empty((source.shape[0], output_width))


@torch.library.custom_op(
    "nvalchemi_models::_mace_fastf32_indexed_skip_dx",
    mutates_args=(),
    device_types="cuda",
)
def fastf32_indexed_linear_dx(
    grad_output: Tensor,
    backward_big: Tensor,
    backward_small: Tensor,
    permutation: Tensor,
    backward_tasks: Tensor,
    block_k: int,
    input_width: int,
    output_width: int,
    path_width: int,
    route_count: int,
    groups_per_route: int,
    all_tiles_full: bool,
    zero_initialize_output: bool,
    guard_tensors: list[Tensor],
    guard_sentinels: list[Tensor],
) -> Tensor:
    """Execute the one-launch source adjoint for the indexed operation."""
    validate_cuda_autocast_disabled()
    grad_output = grad_output.contiguous()
    check_guard_versions(guard_tensors, guard_sentinels)
    _validate_direction_tensors(
        grad_output,
        backward_big,
        backward_small,
        permutation,
        backward_tasks,
        input_width=input_width,
        output_width=output_width,
        path_width=path_width,
        route_count=route_count,
        groups_per_route=groups_per_route,
    )

    from nvalchemi_models.models.mace._kernels.indexed_skip.dispatch import (
        run_direction,
    )

    return run_direction(
        grad_output.detach(),
        backward_big,
        backward_small,
        permutation,
        backward_tasks,
        block_k=block_k,
        output_width=output_width,
        path_width=path_width,
        all_tiles_full=all_tiles_full,
        zero_initialize_output=zero_initialize_output,
    )


@fastf32_indexed_linear_dx.register_fake
def _fake_fastf32_indexed_linear_dx(
    grad_output: Tensor,
    backward_big: Tensor,
    backward_small: Tensor,
    permutation: Tensor,
    backward_tasks: Tensor,
    block_k: int,
    input_width: int,
    output_width: int,
    path_width: int,
    route_count: int,
    groups_per_route: int,
    all_tiles_full: bool,
    zero_initialize_output: bool,
    guard_tensors: list[Tensor],
    guard_sentinels: list[Tensor],
) -> Tensor:
    del backward_big, backward_small, permutation, backward_tasks
    del block_k, all_tiles_full, zero_initialize_output
    del guard_tensors, guard_sentinels
    if grad_output.ndim != 2 or grad_output.shape[1] != input_width:
        raise ValueError(f"indexed BF16x6 grad_output must have shape [rows, {input_width}]")
    validate_packed_group_range(
        route_count=route_count,
        groups_per_route=groups_per_route,
        path_width=path_width,
    )
    return grad_output.new_empty((grad_output.shape[0], output_width))


def _indexed_setup_context(
    ctx: Any,
    inputs: tuple[Any, ...],
    output: Tensor,
) -> None:
    """Save only the direction-reversed state required for source dX."""
    del output
    (
        _source,
        _forward_big,
        _forward_small,
        backward_big,
        backward_small,
        permutation,
        _forward_tasks,
        backward_tasks,
        _bound_weight,
        weight_binding_metadata,
        _block_k,
        backward_block_k,
        input_width,
        output_width,
        path_width,
        route_count,
        groups_per_route,
        all_tiles_full,
        backward_zero_initialize_output,
        guard_tensors,
        guard_sentinels,
    ) = inputs
    ctx.save_for_backward(
        backward_big,
        backward_small,
        permutation,
        backward_tasks,
        *guard_tensors,
        *guard_sentinels,
    )
    ctx.backward_block_k = backward_block_k
    ctx.grad_input_width = output_width
    ctx.grad_output_width = input_width
    ctx.path_width = path_width
    ctx.route_count = route_count
    ctx.groups_per_route = groups_per_route
    ctx.all_tiles_full = all_tiles_full
    ctx.backward_zero_initialize_output = backward_zero_initialize_output
    ctx.guard_count = len(guard_tensors)
    ctx.weight_binding_metadata_empty = not weight_binding_metadata


def _indexed_backward(ctx: Any, grad_output: Tensor) -> tuple[Any, ...]:
    """Dispatch the registered source adjoint and reject every other gradient."""
    saved = ctx.saved_tensors
    backward_big, backward_small, permutation, backward_tasks = saved[:4]
    guard_begin = 4
    guard_end = guard_begin + ctx.guard_count
    guard_tensors = list(saved[guard_begin:guard_end])
    guard_sentinels = list(saved[guard_end:])
    grad_source = fastf32_indexed_linear_dx(
        grad_output,
        backward_big,
        backward_small,
        permutation,
        backward_tasks,
        ctx.backward_block_k,
        ctx.grad_input_width,
        ctx.grad_output_width,
        ctx.path_width,
        ctx.route_count,
        ctx.groups_per_route,
        ctx.all_tiles_full,
        ctx.backward_zero_initialize_output,
        guard_tensors,
        guard_sentinels,
    )
    weight_metadata_grad = [] if ctx.weight_binding_metadata_empty else None
    return (
        grad_source,  # source
        None,  # forward_big
        None,  # forward_small
        None,  # backward_big
        None,  # backward_small
        None,  # permutation
        None,  # forward_tasks
        None,  # backward_tasks
        None,  # bound_weight
        weight_metadata_grad,
        None,  # block_k
        None,  # backward_block_k
        None,  # input_width
        None,  # output_width
        None,  # path_width
        None,  # route_count
        None,  # groups_per_route
        None,  # all_tiles_full
        None,  # backward_zero_initialize_output
        [None] * ctx.guard_count,
        [None] * ctx.guard_count,
    )


fastf32_indexed_linear.register_autograd(
    _indexed_backward,
    setup_context=_indexed_setup_context,
)


__all__ = ["fastf32_indexed_linear", "fastf32_indexed_linear_dx"]
