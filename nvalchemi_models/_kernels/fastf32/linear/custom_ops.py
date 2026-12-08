# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compiler-visible PyTorch operators for opaque CuTe linear launches.

Prepared plans remain the owners of packed weights and work tables.  Their
tensor state is passed explicitly through these functional operators so
``torch.compile`` can guard devices and lifetimes without tracing TVM-FFI.
"""

from __future__ import annotations

from typing import Any

import torch
from torch import Tensor  # Runtime custom-op schemas resolve this annotation.

from nvalchemi_models._kernels.fastf32.runtime import decode_scheduler_policy
from nvalchemi_models._kernels.fastf32.validation import (
    check_guard_versions,
)
from nvalchemi_models._kernels.fastf32.validation import (
    check_parameter_binding as _check_parameter_binding,
)
from nvalchemi_models._kernels.fastf32.validation import (
    validate_cuda_autocast_disabled as _validate_cuda_autocast_disabled,
)
from nvalchemi_models._kernels.fastf32.validation import (
    validate_flattened_address_range as _validate_flattened_address_range,
)
from nvalchemi_models._kernels.fastf32.validation import (
    validate_packed_group_range as _validate_packed_group_range,
)
from nvalchemi_models._kernels.fastf32.validation import (
    validate_tensor_alignment as _validate_tensor_alignment,
)

# Keep CuTe imports lazy while registering compiler-visible operator schemas.
# ruff: noqa: PLC0415

_check_guard_versions = check_guard_versions
_decode_scheduler_policy = decode_scheduler_policy


@torch.library.custom_op(
    "nvalchemi_models::_fastf32_grouped_linear",
    mutates_args=(),
    device_types="cuda",
)
def fastf32_grouped_linear(
    source: Tensor,
    forward_big: Tensor,
    forward_small: Tensor,
    forward_work: Tensor,
    backward_big: Tensor,
    backward_small: Tensor,
    backward_work: Tensor,
    row_tiles: Tensor | None,
    bias: Tensor | None,
    bound_weight: Tensor | None,
    bound_bias: Tensor | None,
    weight_binding_metadata: list[int],
    bias_binding_metadata: list[int],
    block_k: int,
    backward_block_k: int,
    forward_max_contributions: int,
    backward_max_contributions: int,
    input_width: int,
    output_width: int,
    path_width: int,
    scheduler_policy: str,
    groups_per_route: int,
    route_count: int,
    forward_cta_cap_per_sm: int,
    backward_cta_cap_per_sm: int,
    guard_tensors: list[Tensor],
    guard_sentinels: list[Tensor],
) -> Tensor:
    """Run one prepared grouped forward while retaining explicit dX state."""
    _validate_cuda_autocast_disabled()
    _check_guard_versions(guard_tensors, guard_sentinels)
    _check_parameter_binding(
        bound_weight,
        bound_bias,
        weight_binding_metadata,
        bias_binding_metadata,
        input_width=input_width,
        output_width=output_width,
        device=source.device,
    )
    del backward_big, backward_small, backward_work
    del backward_block_k, backward_max_contributions, backward_cta_cap_per_sm
    if source.shape[1] != input_width:
        raise ValueError(f"source must have width {input_width}")
    _validate_tensor_alignment(source, name="source")
    _validate_flattened_address_range(
        rows=int(source.shape[0]),
        width=max(input_width, output_width),
        name="source",
    )
    _validate_packed_group_range(
        route_count=route_count,
        groups_per_route=groups_per_route,
        path_width=path_width,
    )

    from nvalchemi_models._kernels.fastf32.linear._dispatch import (
        _run_prepared_direction,
    )

    return _run_prepared_direction(
        source.detach(),
        forward_big,
        forward_small,
        forward_work,
        block_k=block_k,
        max_contributions=forward_max_contributions,
        output_width=output_width,
        bias=bias,
        scheduler_policy=_decode_scheduler_policy(scheduler_policy),
        cta_cap_per_sm=forward_cta_cap_per_sm,
        row_tiles=row_tiles,
        route_count=route_count,
        groups_per_route=groups_per_route,
        path_width=path_width,
    )


@fastf32_grouped_linear.register_fake
def _fake_fastf32_grouped_linear(
    source: Tensor,
    forward_big: Tensor,
    forward_small: Tensor,
    forward_work: Tensor,
    backward_big: Tensor,
    backward_small: Tensor,
    backward_work: Tensor,
    row_tiles: Tensor | None,
    bias: Tensor | None,
    bound_weight: Tensor | None,
    bound_bias: Tensor | None,
    weight_binding_metadata: list[int],
    bias_binding_metadata: list[int],
    block_k: int,
    backward_block_k: int,
    forward_max_contributions: int,
    backward_max_contributions: int,
    input_width: int,
    output_width: int,
    path_width: int,
    scheduler_policy: str,
    groups_per_route: int,
    route_count: int,
    forward_cta_cap_per_sm: int,
    backward_cta_cap_per_sm: int,
    guard_tensors: list[Tensor],
    guard_sentinels: list[Tensor],
) -> Tensor:
    del forward_big, forward_small, forward_work
    del backward_big, backward_small, backward_work, row_tiles, bias
    del bound_weight, bound_bias, weight_binding_metadata, bias_binding_metadata
    del block_k, backward_block_k
    del forward_max_contributions, backward_max_contributions
    del scheduler_policy
    del forward_cta_cap_per_sm, backward_cta_cap_per_sm
    del guard_tensors, guard_sentinels
    if isinstance(source.shape[0], int):
        _validate_flattened_address_range(
            rows=source.shape[0],
            width=max(input_width, output_width),
            name="source",
        )
    _validate_packed_group_range(
        route_count=route_count,
        groups_per_route=groups_per_route,
        path_width=path_width,
    )
    del input_width, path_width, groups_per_route, route_count
    return source.new_empty((source.shape[0], output_width))


@torch.library.custom_op(
    "nvalchemi_models::_fastf32_grouped_linear_dx",
    mutates_args=(),
    device_types="cuda",
)
def fastf32_grouped_linear_dx(
    grad_output: Tensor,
    backward_big: Tensor,
    backward_small: Tensor,
    backward_work: Tensor,
    row_tiles: Tensor | None,
    block_k: int,
    max_contributions: int,
    output_width: int,
    path_width: int,
    scheduler_policy: str,
    groups_per_route: int,
    route_count: int,
    cta_cap_per_sm: int,
    guard_tensors: list[Tensor],
    guard_sentinels: list[Tensor],
) -> Tensor:
    """Run the matched prepared source adjoint as a second opaque operator."""
    _validate_cuda_autocast_disabled()
    grad_output = grad_output.contiguous()
    _check_guard_versions(guard_tensors, guard_sentinels)
    _validate_tensor_alignment(grad_output, name="grad_output")
    _validate_flattened_address_range(
        rows=int(grad_output.shape[0]),
        width=max(int(grad_output.shape[1]), output_width),
        name="grad_output",
    )
    _validate_packed_group_range(
        route_count=route_count,
        groups_per_route=groups_per_route,
        path_width=path_width,
    )
    from nvalchemi_models._kernels.fastf32.linear._dispatch import (
        _run_prepared_direction,
    )

    return _run_prepared_direction(
        grad_output.detach(),
        backward_big,
        backward_small,
        backward_work,
        block_k=block_k,
        max_contributions=max_contributions,
        output_width=output_width,
        scheduler_policy=_decode_scheduler_policy(scheduler_policy),
        cta_cap_per_sm=cta_cap_per_sm,
        row_tiles=row_tiles,
        route_count=route_count,
        groups_per_route=groups_per_route,
        path_width=path_width,
    )


@fastf32_grouped_linear_dx.register_fake
def _fake_fastf32_grouped_linear_dx(
    grad_output: Tensor,
    backward_big: Tensor,
    backward_small: Tensor,
    backward_work: Tensor,
    row_tiles: Tensor | None,
    block_k: int,
    max_contributions: int,
    output_width: int,
    path_width: int,
    scheduler_policy: str,
    groups_per_route: int,
    route_count: int,
    cta_cap_per_sm: int,
    guard_tensors: list[Tensor],
    guard_sentinels: list[Tensor],
) -> Tensor:
    del backward_big, backward_small, backward_work, row_tiles
    del block_k, max_contributions, scheduler_policy
    del cta_cap_per_sm
    del guard_tensors, guard_sentinels
    if isinstance(grad_output.shape[0], int) and isinstance(grad_output.shape[1], int):
        _validate_flattened_address_range(
            rows=grad_output.shape[0],
            width=max(grad_output.shape[1], output_width),
            name="grad_output",
        )
    _validate_packed_group_range(
        route_count=route_count,
        groups_per_route=groups_per_route,
        path_width=path_width,
    )
    del path_width, groups_per_route, route_count
    return grad_output.new_empty((grad_output.shape[0], output_width))


def _grouped_linear_setup_context(
    ctx: Any,
    inputs: tuple[Any, ...],
    output: Tensor,
) -> None:
    del output
    (
        _source,
        _forward_big,
        _forward_small,
        _forward_work,
        backward_big,
        backward_small,
        backward_work,
        row_tiles,
        _bias,
        _bound_weight,
        _bound_bias,
        weight_binding_metadata,
        bias_binding_metadata,
        _block_k,
        backward_block_k,
        _forward_max_contributions,
        backward_max_contributions,
        input_width,
        _output_width,
        path_width,
        scheduler_policy,
        groups_per_route,
        route_count,
        _forward_cta_cap_per_sm,
        backward_cta_cap_per_sm,
        guard_tensors,
        guard_sentinels,
    ) = inputs
    saved = [backward_big, backward_small, backward_work]
    ctx.has_row_tiles = row_tiles is not None
    if row_tiles is not None:
        saved.append(row_tiles)
    ctx.save_for_backward(*saved, *guard_tensors, *guard_sentinels)
    ctx.backward_block_k = backward_block_k
    ctx.max_contributions = backward_max_contributions
    ctx.output_width = input_width
    ctx.path_width = path_width
    ctx.scheduler_policy = scheduler_policy
    ctx.groups_per_route = groups_per_route
    ctx.route_count = route_count
    ctx.cta_cap_per_sm = backward_cta_cap_per_sm
    ctx.guard_count = len(guard_tensors)
    # PyTorch treats a populated SymInt[] custom-op argument as one scalar
    # autograd leaf, but an empty list retains an empty-list TreeSpec. Remember
    # which structure each call used so backward can reproduce it exactly.
    ctx.weight_binding_metadata_empty = not weight_binding_metadata
    ctx.bias_binding_metadata_empty = not bias_binding_metadata


def _grouped_linear_backward(
    ctx: Any,
    grad_output: Tensor,
) -> tuple[Any, ...]:
    saved_tensors = ctx.saved_tensors
    backward_big, backward_small, backward_work = saved_tensors[:3]
    guard_begin = 3
    row_tiles = None
    if ctx.has_row_tiles:
        row_tiles = saved_tensors[guard_begin]
        guard_begin += 1
    guard_end = guard_begin + ctx.guard_count
    guard_tensors = list(saved_tensors[guard_begin:guard_end])
    guard_sentinels = list(saved_tensors[guard_end:])
    grad_source = fastf32_grouped_linear_dx(
        grad_output,
        backward_big,
        backward_small,
        backward_work,
        row_tiles,
        ctx.backward_block_k,
        ctx.max_contributions,
        ctx.output_width,
        ctx.path_width,
        ctx.scheduler_policy,
        ctx.groups_per_route,
        ctx.route_count,
        ctx.cta_cap_per_sm,
        guard_tensors,
        guard_sentinels,
    )
    weight_metadata_grad = [] if ctx.weight_binding_metadata_empty else None
    bias_metadata_grad = [] if ctx.bias_binding_metadata_empty else None
    return (
        grad_source,  # source
        None,  # forward_big
        None,  # forward_small
        None,  # forward_work
        None,  # backward_big
        None,  # backward_small
        None,  # backward_work
        None,  # row_tiles
        None,  # bias
        None,  # bound_weight
        None,  # bound_bias
        weight_metadata_grad,
        bias_metadata_grad,
        None,  # block_k
        None,  # backward_block_k
        None,  # forward_max_contributions
        None,  # backward_max_contributions
        None,  # input_width
        None,  # output_width
        None,  # path_width
        None,  # scheduler_policy
        None,  # groups_per_route
        None,  # route_count
        None,  # forward_cta_cap_per_sm
        None,  # backward_cta_cap_per_sm
        [None] * ctx.guard_count,
        [None] * ctx.guard_count,
    )


fastf32_grouped_linear.register_autograd(
    _grouped_linear_backward,
    setup_context=_grouped_linear_setup_context,
)


# Trusted launch helpers stay importable by prepared plans and downstream
# implementations, but raw packed/work tables are not a supported public API.
__all__ = ()
