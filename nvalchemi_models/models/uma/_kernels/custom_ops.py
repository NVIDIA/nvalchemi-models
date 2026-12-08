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

from nvalchemi_models._kernels.fastf32.runtime import (
    decode_scheduler_policy,
)

# Keep CuTe imports lazy while registering compiler-visible operator schemas.
# ruff: noqa: PLC0415
from nvalchemi_models._kernels.fastf32.validation import (
    check_guard_versions,
)


@torch.library.custom_op(
    "nvalchemi_models::_fastf32_uma_grouped_conv1",
    mutates_args=(),
    device_types="cuda",
)
def uma_grouped_conv1(
    m0: Tensor,
    m1: Tensor,
    m2: Tensor,
    forward_big: Tensor,
    forward_small: Tensor,
    backward_big: Tensor,
    backward_small: Tensor,
    row_tiles: Tensor | None,
    bias: Tensor,
    block_k: int,
    scheduler_policy: str,
    forward_cta_cap_per_sm: int,
    backward_cta_cap_per_sm: int,
    spec_key: str,
    output_width: int,
    auxiliary_width: int,
    route_count: int,
    guard_tensors: list[Tensor],
    guard_sentinels: list[Tensor],
    native_forward: Tensor | None = None,
    native_backward_big: Tensor | None = None,
    native_backward_small: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    """Run matched grouped conv1 and retain its saved adjoint data."""
    check_guard_versions(guard_tensors, guard_sentinels)
    del backward_big, backward_small, backward_cta_cap_per_sm
    del native_backward_big, native_backward_small
    from nvalchemi_models.models.uma._kernels.dispatch import run_conv1_forward
    from nvalchemi_models.models.uma._kernels.spec import get_uma_spec

    spec = get_uma_spec(spec_key)

    output, auxiliary = run_conv1_forward(
        m0.detach(),
        m1.detach(),
        m2.detach(),
        forward_big,
        forward_small,
        bias,
        spec=spec,
        block_k=block_k,
        scheduler_policy=decode_scheduler_policy(scheduler_policy),
        forward_cta_cap_per_sm=forward_cta_cap_per_sm,
        row_tiles=row_tiles,
        route_count=route_count,
        native_forward=native_forward,
    )
    if output.shape[1] != output_width or auxiliary.shape[1] != auxiliary_width:
        raise RuntimeError("conv1 custom-op metadata differs from its kernel contract")
    return output, auxiliary


@uma_grouped_conv1.register_fake
def _fake_uma_grouped_conv1(
    m0: Tensor,
    m1: Tensor,
    m2: Tensor,
    forward_big: Tensor,
    forward_small: Tensor,
    backward_big: Tensor,
    backward_small: Tensor,
    row_tiles: Tensor | None,
    bias: Tensor,
    block_k: int,
    scheduler_policy: str,
    forward_cta_cap_per_sm: int,
    backward_cta_cap_per_sm: int,
    spec_key: str,
    output_width: int,
    auxiliary_width: int,
    route_count: int,
    guard_tensors: list[Tensor],
    guard_sentinels: list[Tensor],
    native_forward: Tensor | None = None,
    native_backward_big: Tensor | None = None,
    native_backward_small: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    del m1, m2, forward_big, forward_small, backward_big, backward_small
    del row_tiles, bias
    del block_k, scheduler_policy, spec_key
    del forward_cta_cap_per_sm
    del backward_cta_cap_per_sm
    del route_count, guard_tensors, guard_sentinels
    del native_forward, native_backward_big, native_backward_small
    rows = m0.shape[0]
    return (
        m0.new_empty((rows, output_width)),
        m0.new_empty((rows, auxiliary_width)),
    )


@torch.library.custom_op(
    "nvalchemi_models::_fastf32_uma_conv1_gate_adjoint_out",
    mutates_args=("raw0", "raw1", "raw2"),
    device_types="cuda",
)
def _uma_conv1_gate_adjoint_out(
    grad_output: Tensor,
    output: Tensor,
    auxiliary: Tensor,
    raw0: Tensor,
    raw1: Tensor,
    raw2: Tensor,
    spec_key: str,
) -> None:
    """Fill compiler-owned raw gradients with GateActivation's adjoint."""
    from nvalchemi_models.models.uma._kernels.dispatch import (
        run_conv1_gate_adjoint_out,
    )
    from nvalchemi_models.models.uma._kernels.spec import get_uma_spec

    run_conv1_gate_adjoint_out(
        grad_output.detach(),
        output.detach(),
        auxiliary.detach(),
        raw0,
        raw1,
        raw2,
        spec=get_uma_spec(spec_key),
    )


@torch.library.custom_op(
    "nvalchemi_models::_fastf32_uma_grouped_conv1_dx_out",
    mutates_args=("dm0", "dm1", "dm2"),
    device_types="cuda",
)
def _uma_grouped_conv1_dx_out(
    raw0: Tensor,
    raw1: Tensor,
    raw2: Tensor,
    backward_big: Tensor,
    backward_small: Tensor,
    row_tiles: Tensor | None,
    dm0: Tensor,
    dm1: Tensor,
    dm2: Tensor,
    block_k: int,
    scheduler_policy: str,
    backward_cta_cap_per_sm: int,
    spec_key: str,
    route_count: int,
    guard_tensors: list[Tensor],
    guard_sentinels: list[Tensor],
    native_backward_big: Tensor | None = None,
    native_backward_small: Tensor | None = None,
) -> None:
    """Fill compiler-owned source gradients with persistent grouped dX."""
    check_guard_versions(guard_tensors, guard_sentinels)
    from nvalchemi_models.models.uma._kernels.dispatch import run_conv1_dx_out
    from nvalchemi_models.models.uma._kernels.spec import get_uma_spec

    run_conv1_dx_out(
        raw0,
        raw1,
        raw2,
        backward_big,
        backward_small,
        dm0,
        dm1,
        dm2,
        spec=get_uma_spec(spec_key),
        block_k=block_k,
        scheduler_policy=decode_scheduler_policy(scheduler_policy),
        backward_cta_cap_per_sm=backward_cta_cap_per_sm,
        row_tiles=row_tiles,
        route_count=route_count,
        native_backward_big=native_backward_big,
        native_backward_small=native_backward_small,
    )


def uma_grouped_conv1_dx(
    grad_output: Tensor,
    output: Tensor,
    auxiliary: Tensor,
    backward_big: Tensor,
    backward_small: Tensor,
    block_k: int,
    scheduler_policy: str,
    backward_cta_cap_per_sm: int,
    m0_width: int,
    m1_width: int,
    m2_width: int,
    guard_tensors: list[Tensor],
    guard_sentinels: list[Tensor],
    spec_key: str = "uma-s",
    row_tiles: Tensor | None = None,
    route_count: int = 1,
    native_backward_big: Tensor | None = None,
    native_backward_small: Tensor | None = None,
) -> Tensor:
    """Preserve the packed direct-call API outside compiled autograd."""
    check_guard_versions(guard_tensors, guard_sentinels)
    del m0_width, m1_width, m2_width
    from nvalchemi_models.models.uma._kernels.dispatch import run_conv1_backward
    from nvalchemi_models.models.uma._kernels.spec import get_uma_spec

    return run_conv1_backward(
        grad_output.detach().contiguous(),
        output.detach(),
        auxiliary.detach(),
        backward_big,
        backward_small,
        spec=get_uma_spec(spec_key),
        block_k=block_k,
        scheduler_policy=decode_scheduler_policy(scheduler_policy),
        backward_cta_cap_per_sm=backward_cta_cap_per_sm,
        row_tiles=row_tiles,
        route_count=route_count,
        native_backward_big=native_backward_big,
        native_backward_small=native_backward_small,
    )


def _conv1_setup_context(
    ctx: Any,
    inputs: tuple[Any, ...],
    output: tuple[Tensor, Tensor],
) -> None:
    (
        m0,
        m1,
        m2,
        _forward_big,
        _forward_small,
        backward_big,
        backward_small,
        row_tiles,
        _bias,
        block_k,
        scheduler_policy,
        _forward_cta_cap_per_sm,
        backward_cta_cap_per_sm,
        spec_key,
        _output_width,
        _auxiliary_width,
        route_count,
        guard_tensors,
        guard_sentinels,
        _native_forward,
        native_backward_big,
        native_backward_small,
    ) = inputs
    activated, auxiliary = output
    saved = [activated, auxiliary, backward_big, backward_small]
    ctx.has_row_tiles = row_tiles is not None
    if row_tiles is not None:
        saved.append(row_tiles)
    ctx.has_native_weights = native_backward_big is not None and native_backward_small is not None
    if ctx.has_native_weights:
        saved.extend((native_backward_big, native_backward_small))
    ctx.save_for_backward(*saved, *guard_tensors, *guard_sentinels)
    ctx.mark_non_differentiable(auxiliary)
    ctx.block_k = block_k
    ctx.scheduler_policy = scheduler_policy
    ctx.backward_cta_cap_per_sm = backward_cta_cap_per_sm
    ctx.spec_key = spec_key
    ctx.route_count = route_count
    ctx.input_widths = (m0.shape[1], m1.shape[1], m2.shape[1])
    ctx.guard_count = len(guard_tensors)


def _conv1_backward(
    ctx: Any,
    grad_output: Tensor,
    _grad_auxiliary: Tensor | None,
) -> tuple[Any, ...]:
    if torch.is_grad_enabled():
        raise RuntimeError("the UMA Conv1 boundary is first-derivative-only")
    saved_tensors = ctx.saved_tensors
    output, auxiliary, backward_big, backward_small = saved_tensors[:4]
    guard_begin = 4
    row_tiles = None
    if ctx.has_row_tiles:
        row_tiles = saved_tensors[guard_begin]
        guard_begin += 1
    native_backward_big = native_backward_small = None
    if ctx.has_native_weights:
        native_backward_big, native_backward_small = saved_tensors[guard_begin : guard_begin + 2]
        guard_begin += 2
    guard_end = guard_begin + ctx.guard_count
    guard_tensors = list(saved_tensors[guard_begin:guard_end])
    guard_sentinels = list(saved_tensors[guard_end:])
    m0_width, m1_width, m2_width = ctx.input_widths
    from nvalchemi_models.models.uma._kernels.spec import get_uma_spec

    spec = get_uma_spec(ctx.spec_key)
    rows = grad_output.shape[0]
    raw_widths = spec.conv1_raw_output_widths
    raw0 = grad_output.new_empty((rows, raw_widths[0]))
    raw1 = grad_output.new_empty((rows, raw_widths[1]))
    raw2 = grad_output.new_empty((rows, raw_widths[2]))
    _uma_conv1_gate_adjoint_out(
        grad_output.contiguous(),
        output,
        auxiliary,
        raw0,
        raw1,
        raw2,
        ctx.spec_key,
    )
    # The split boundary lets the compiler retire gate inputs before dX storage.
    dm0 = raw0.new_empty((rows, m0_width))
    dm1 = raw1.new_empty((rows, m1_width))
    dm2 = raw2.new_empty((rows, m2_width))
    _uma_grouped_conv1_dx_out(
        raw0,
        raw1,
        raw2,
        backward_big,
        backward_small,
        row_tiles,
        dm0,
        dm1,
        dm2,
        ctx.block_k,
        ctx.scheduler_policy,
        ctx.backward_cta_cap_per_sm,
        ctx.spec_key,
        ctx.route_count,
        guard_tensors,
        guard_sentinels,
        native_backward_big,
        native_backward_small,
    )
    return (
        (dm0, dm1, dm2)
        + (None,) * 14
        + ([None] * ctx.guard_count, [None] * ctx.guard_count)
        + (None,) * 3
    )


uma_grouped_conv1.register_autograd(
    _conv1_backward,
    setup_context=_conv1_setup_context,
)


__all__ = ["uma_grouped_conv1", "uma_grouped_conv1_dx"]
