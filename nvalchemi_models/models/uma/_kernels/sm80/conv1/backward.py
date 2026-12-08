# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Matched native SM80 Conv1 gate adjoint and source-gradient runtime."""

from __future__ import annotations

import torch

from nvalchemi_models.models.uma._kernels.common.conv1_gate_adjoint import (
    run_conv1_gate_adjoint_out as _run_shared_gate_adjoint_out,
)
from nvalchemi_models.models.uma._kernels.conv1 import (
    DEFAULT_CONV1_BACKWARD_CTA_CAP_PER_SM,
    DEFAULT_CONV1_SCHEDULER_POLICY,
    CTACapPerSM,
    SchedulerPolicy,
)
from nvalchemi_models.models.uma._kernels.sm80.conv1.common import (
    _IMPORT_ERROR,
    CUTE_AVAILABLE,
    _allocate_contiguous_row_tensors,
    _compile_key,
    _empty_row_tiles,
    _get_compiled,
    _mode_shape,
    _require_sm80,
    _tensor3,
    _unavailable_reason,
    _validate_cta_cap,
    _validate_matrix,
    _validate_row_matrices,
    _validate_runtime_options,
    _validate_weights,
    _weight_views,
)
from nvalchemi_models.models.uma._kernels.spec import UMA_S, UMASpec

if CUTE_AVAILABLE and _IMPORT_ERROR is None:
    from nvalchemi_models.models.uma._kernels.sm80.conv1.common import CUstream


def _route_rows(
    row_tiles: torch.Tensor | None,
    *,
    route_count: int,
    device: torch.device,
) -> torch.Tensor:
    if isinstance(route_count, bool) or not isinstance(route_count, int):
        raise TypeError("route_count must be an integer")
    if route_count <= 0:
        raise ValueError("route_count must be positive")
    if row_tiles is None:
        if route_count > 1:
            raise ValueError("row_tiles is required when route_count is greater than 1")
        return _empty_row_tiles(device)
    if (
        row_tiles.device != device
        or row_tiles.dtype != torch.int32
        or row_tiles.ndim != 2
        or tuple(row_tiles.shape[1:]) != (4,)
        or not row_tiles.is_contiguous()
        or (route_count > 1 and int(row_tiles.shape[0]) <= 0)
    ):
        raise ValueError("row_tiles must be contiguous CUDA int32 [tile_count, 4]")
    return row_tiles


def run_conv1_m0_dx_out(
    raw_gradient: torch.Tensor,
    backward_weight_big_gnk: torch.Tensor,
    backward_weight_small_gnk: torch.Tensor,
    source_gradient: torch.Tensor,
    row_tiles: torch.Tensor | None = None,
    *,
    route_count: int = 1,
    spec: UMASpec = UMA_S,
    cta_cap_per_sm: int = 1,
    all_tiles_full: bool = False,
) -> None:
    """Compute real-m0 Conv1 dX from the production backward weight pack."""
    shape = _mode_shape(spec, "m0")
    rows, device = _validate_matrix(
        raw_gradient,
        name="raw_gradient",
        rows=None,
        width=shape.output_width,
        device=None,
    )
    _validate_matrix(
        source_gradient,
        name="source_gradient",
        rows=rows,
        width=shape.input_width,
        device=device,
    )
    _validate_weights(
        backward_weight_big_gnk,
        backward_weight_small_gnk,
        device=device,
        spec=spec,
        route_count=route_count,
    )
    route_rows = _route_rows(row_tiles, route_count=route_count, device=device)
    _validate_cta_cap(cta_cap_per_sm)
    reason = _unavailable_reason(device)
    if reason is not None:
        raise RuntimeError(reason)

    b0, b1, b2 = _weight_views(
        backward_weight_big_gnk,
        backward_weight_small_gnk,
        block_begin=shape.weight_begin,
        block_count=shape.weight_blocks,
        spec=spec,
        route_count=route_count,
    )
    output3 = _tensor3(source_gradient)
    # The fifth argument is compile-time dead in dX.  Aliasing it with output
    # avoids a dummy allocation while keeping one architecture kernel body.
    runtime_tensors = (
        _tensor3(raw_gradient),
        b0,
        b1,
        b2,
        output3,
        output3,
        route_rows,
    )
    key = _compile_key(
        runtime_tensors,
        spec=spec,
        mode="m0",
        direction="dx",
        route_count=route_count,
        all_tiles_full=all_tiles_full,
        cta_cap_per_sm=cta_cap_per_sm,
    )
    with torch.cuda.device(device):
        compiled = _get_compiled(key)
        stream = torch.cuda.current_stream(device)
        compiled(*runtime_tensors, CUstream(stream.cuda_stream))


def run_conv1_m1_raw_dx_out(
    raw_gradient: torch.Tensor,
    backward_weight_big_gnk: torch.Tensor,
    backward_weight_small_gnk: torch.Tensor,
    source_gradient: torch.Tensor,
    row_tiles: torch.Tensor | None = None,
    *,
    route_count: int = 1,
    spec: UMASpec = UMA_S,
    cta_cap_per_sm: int = 1,
    all_tiles_full: bool = False,
) -> None:
    """Compute matched complex-m1 dX from the production backward 3M pack."""
    shape = _mode_shape(spec, "m1")
    rows, device = _validate_matrix(
        raw_gradient,
        name="raw_gradient",
        rows=None,
        width=shape.output_width,
        device=None,
    )
    _validate_matrix(
        source_gradient,
        name="source_gradient",
        rows=rows,
        width=shape.input_width,
        device=device,
    )
    _validate_weights(
        backward_weight_big_gnk,
        backward_weight_small_gnk,
        device=device,
        spec=spec,
        route_count=route_count,
    )
    route_rows = _route_rows(row_tiles, route_count=route_count, device=device)
    _validate_cta_cap(cta_cap_per_sm)
    reason = _unavailable_reason(device)
    if reason is not None:
        raise RuntimeError(reason)

    b0, b1, b2 = _weight_views(
        backward_weight_big_gnk,
        backward_weight_small_gnk,
        block_begin=shape.weight_begin,
        block_count=shape.weight_blocks,
        spec=spec,
        route_count=route_count,
    )
    output3 = _tensor3(source_gradient)
    runtime_tensors = (
        _tensor3(raw_gradient),
        b0,
        b1,
        b2,
        output3,
        output3,
        route_rows,
    )
    key = _compile_key(
        runtime_tensors,
        spec=spec,
        mode="m1",
        direction="dx",
        route_count=route_count,
        all_tiles_full=all_tiles_full,
        cta_cap_per_sm=cta_cap_per_sm,
    )
    with torch.cuda.device(device):
        compiled = _get_compiled(key)
        stream = torch.cuda.current_stream(device)
        compiled(*runtime_tensors, CUstream(stream.cuda_stream))


def run_conv1_m2_raw_dx_out(
    raw_gradient: torch.Tensor,
    backward_weight_big_gnk: torch.Tensor,
    backward_weight_small_gnk: torch.Tensor,
    source_gradient: torch.Tensor,
    row_tiles: torch.Tensor | None = None,
    *,
    route_count: int = 1,
    spec: UMASpec = UMA_S,
    cta_cap_per_sm: int = 1,
    all_tiles_full: bool = False,
) -> None:
    """Compute matched complex-m2 dX from the production backward 3M pack."""
    shape = _mode_shape(spec, "m2")
    rows, device = _validate_matrix(
        raw_gradient,
        name="raw_gradient",
        rows=None,
        width=shape.output_width,
        device=None,
    )
    _validate_matrix(
        source_gradient,
        name="source_gradient",
        rows=rows,
        width=shape.input_width,
        device=device,
    )
    _validate_weights(
        backward_weight_big_gnk,
        backward_weight_small_gnk,
        device=device,
        spec=spec,
        route_count=route_count,
    )
    route_rows = _route_rows(row_tiles, route_count=route_count, device=device)
    _validate_cta_cap(cta_cap_per_sm)
    reason = _unavailable_reason(device)
    if reason is not None:
        raise RuntimeError(reason)

    b0, b1, b2 = _weight_views(
        backward_weight_big_gnk,
        backward_weight_small_gnk,
        block_begin=shape.weight_begin,
        block_count=shape.weight_blocks,
        spec=spec,
        route_count=route_count,
    )
    output3 = _tensor3(source_gradient)
    runtime_tensors = (
        _tensor3(raw_gradient),
        b0,
        b1,
        b2,
        output3,
        output3,
        route_rows,
    )
    key = _compile_key(
        runtime_tensors,
        spec=spec,
        mode="m2",
        direction="dx",
        route_count=route_count,
        all_tiles_full=all_tiles_full,
        cta_cap_per_sm=cta_cap_per_sm,
    )
    with torch.cuda.device(device):
        compiled = _get_compiled(key)
        stream = torch.cuda.current_stream(device)
        compiled(*runtime_tensors, CUstream(stream.cuda_stream))


def run_conv1_gate_adjoint_out(
    grad_output: torch.Tensor,
    output: torch.Tensor,
    auxiliary: torch.Tensor,
    raw0: torch.Tensor,
    raw1: torch.Tensor,
    raw2: torch.Tensor,
    *,
    spec: UMASpec = UMA_S,
) -> None:
    """Fill caller-owned raw gradients with the shared CuTe gate adjoint."""
    _, device = _validate_row_matrices(
        (
            ("grad_output", grad_output, spec.conv1_activated_width),
            ("output", output, spec.conv1_activated_width),
            ("auxiliary", auxiliary, spec.conv1_auxiliary_width),
            ("raw0", raw0, spec.conv1_raw_output_widths[0]),
            ("raw1", raw1, spec.conv1_raw_output_widths[1]),
            ("raw2", raw2, spec.conv1_raw_output_widths[2]),
        )
    )
    _require_sm80(device)
    _run_shared_gate_adjoint_out(
        grad_output,
        output,
        auxiliary,
        raw0,
        raw1,
        raw2,
        spec=spec,
    )


def run_conv1_dx_out(
    raw0: torch.Tensor,
    raw1: torch.Tensor,
    raw2: torch.Tensor,
    weight_big_gnk: torch.Tensor,
    weight_small_gnk: torch.Tensor,
    dm0: torch.Tensor,
    dm1: torch.Tensor,
    dm2: torch.Tensor,
    row_tiles: torch.Tensor | None = None,
    *,
    route_count: int = 1,
    spec: UMASpec = UMA_S,
    block_k: int,
    scheduler_policy: SchedulerPolicy = DEFAULT_CONV1_SCHEDULER_POLICY,
    backward_cta_cap_per_sm: CTACapPerSM = DEFAULT_CONV1_BACKWARD_CTA_CAP_PER_SM,
    all_tiles_full: bool = False,
    native_backward_big: torch.Tensor | None = None,
    native_backward_small: torch.Tensor | None = None,
) -> None:
    """Fill caller-owned source gradients with matched SM80 dX GEMMs."""
    _, device = _validate_row_matrices(
        (
            ("raw0", raw0, spec.conv1_raw_output_widths[0]),
            ("raw1", raw1, spec.conv1_raw_output_widths[1]),
            ("raw2", raw2, spec.conv1_raw_output_widths[2]),
            ("dm0", dm0, spec.conv1_input_widths[0]),
            ("dm1", dm1, spec.conv1_input_widths[1]),
            ("dm2", dm2, spec.conv1_input_widths[2]),
        )
    )
    _validate_weights(
        weight_big_gnk,
        weight_small_gnk,
        device=device,
        spec=spec,
        route_count=route_count,
    )
    route_rows = _route_rows(row_tiles, route_count=route_count, device=device)
    _validate_runtime_options(
        block_k=block_k,
        scheduler_policy=scheduler_policy,
        cta_cap_per_sm=backward_cta_cap_per_sm,
        cta_cap_name="backward_cta_cap_per_sm",
    )
    _require_sm80(device)

    if spec == UMA_S:
        from nvalchemi_models.models.uma._kernels.sm80.conv1.backward_grouped import (  # noqa: PLC0415 - optional CuTe dependency
            run_grouped_dx_out,
        )

        # One HMMA grid shares the three UMA-S modes; the gate adjoint is unchanged.
        # Its fixed tile schedule replaces the legacy per-mode CTA-cap schedule.
        run_grouped_dx_out(
            raw0,
            raw1,
            raw2,
            weight_big_gnk,
            weight_small_gnk,
            route_rows,
            dm0,
            dm1,
            dm2,
            route_count=route_count,
            packed_big=native_backward_big,
            packed_small=native_backward_small,
        )
        return

    run_conv1_m0_dx_out(
        raw0,
        weight_big_gnk,
        weight_small_gnk,
        dm0,
        row_tiles,
        route_count=route_count,
        spec=spec,
        cta_cap_per_sm=backward_cta_cap_per_sm,
        all_tiles_full=all_tiles_full,
    )
    run_conv1_m1_raw_dx_out(
        raw1,
        weight_big_gnk,
        weight_small_gnk,
        dm1,
        row_tiles,
        route_count=route_count,
        spec=spec,
        cta_cap_per_sm=backward_cta_cap_per_sm,
        all_tiles_full=all_tiles_full,
    )
    run_conv1_m2_raw_dx_out(
        raw2,
        weight_big_gnk,
        weight_small_gnk,
        dm2,
        row_tiles,
        route_count=route_count,
        spec=spec,
        cta_cap_per_sm=backward_cta_cap_per_sm,
        all_tiles_full=all_tiles_full,
    )


def run_conv1_backward(
    grad_output: torch.Tensor,
    output: torch.Tensor,
    auxiliary: torch.Tensor,
    weight_big_gnk: torch.Tensor,
    weight_small_gnk: torch.Tensor,
    row_tiles: torch.Tensor | None = None,
    *,
    route_count: int = 1,
    spec: UMASpec = UMA_S,
    block_k: int,
    scheduler_policy: SchedulerPolicy = DEFAULT_CONV1_SCHEDULER_POLICY,
    backward_cta_cap_per_sm: CTACapPerSM = DEFAULT_CONV1_BACKWARD_CTA_CAP_PER_SM,
    all_tiles_full: bool = False,
    native_backward_big: torch.Tensor | None = None,
    native_backward_small: torch.Tensor | None = None,
) -> torch.Tensor:
    """Run the shared gate adjoint then return one packed SM80 dX tensor."""
    rows, device = _validate_row_matrices(
        (
            ("grad_output", grad_output, spec.conv1_activated_width),
            ("output", output, spec.conv1_activated_width),
            ("auxiliary", auxiliary, spec.conv1_auxiliary_width),
        )
    )
    _validate_weights(
        weight_big_gnk,
        weight_small_gnk,
        device=device,
        spec=spec,
        route_count=route_count,
    )
    _route_rows(row_tiles, route_count=route_count, device=device)
    _validate_runtime_options(
        block_k=block_k,
        scheduler_policy=scheduler_policy,
        cta_cap_per_sm=backward_cta_cap_per_sm,
        cta_cap_name="backward_cta_cap_per_sm",
    )
    _require_sm80(device)

    raw0, raw1, raw2 = _allocate_contiguous_row_tensors(
        rows,
        spec.conv1_raw_output_widths,
        device,
    )
    element_counts = tuple(rows * width for width in spec.conv1_input_widths)
    packed_gradients = torch.empty(
        (sum(element_counts),),
        dtype=torch.float32,
        device=device,
    )
    dm0_flat, dm1_flat, dm2_flat = packed_gradients.split(element_counts)
    dm0, dm1, dm2 = (
        dm0_flat.view(rows, spec.conv1_input_widths[0]),
        dm1_flat.view(rows, spec.conv1_input_widths[1]),
        dm2_flat.view(rows, spec.conv1_input_widths[2]),
    )

    run_conv1_gate_adjoint_out(
        grad_output,
        output,
        auxiliary,
        raw0,
        raw1,
        raw2,
        spec=spec,
    )
    run_conv1_dx_out(
        raw0,
        raw1,
        raw2,
        weight_big_gnk,
        weight_small_gnk,
        dm0,
        dm1,
        dm2,
        row_tiles,
        route_count=route_count,
        spec=spec,
        block_k=block_k,
        scheduler_policy=scheduler_policy,
        backward_cta_cap_per_sm=backward_cta_cap_per_sm,
        all_tiles_full=all_tiles_full,
        native_backward_big=native_backward_big,
        native_backward_small=native_backward_small,
    )
    return packed_gradients


__all__ = [
    "run_conv1_backward",
    "run_conv1_dx_out",
    "run_conv1_gate_adjoint_out",
]
