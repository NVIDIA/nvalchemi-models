# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared validation and device metadata for the SM90 Conv1 schedules."""

from __future__ import annotations

import threading

import torch

from nvalchemi_models._kernels.fastf32.sm90.grouped_gemm import (
    _ALIGNMENT,
    _unavailable_reason,
    _validate_tensor,
)
from nvalchemi_models._kernels.fastf32.sm90.grouped_gemm import (
    CUTE_AVAILABLE as CUTE_AVAILABLE,
)
from nvalchemi_models.models.uma._kernels.conv1 import (
    CONV1_PACKED_WEIGHT_BLOCKS,
    SchedulerPolicy,
)

_PATH_WIDTH = 128
_LOCK = threading.RLock()
_DEVICE_INFO = {}
_DUMMY_ROW_TILES = {}


def _device_info(device: torch.device):
    """Cache immutable hardware properties, never the current CUDA stream."""
    index = device.index
    if index is None:
        index = torch.cuda.current_device()
    with _LOCK:
        result = _DEVICE_INFO.get(index)
        if result is None:
            architecture = torch.cuda.get_device_capability(index)
            if architecture != (9, 0):
                raise RuntimeError("the SM90 Conv1 schedule requires SM90 hardware")
            sm_count = int(torch.cuda.get_device_properties(index).multi_processor_count)
            if sm_count <= 0:
                raise RuntimeError("CUDA reported no SM90 multiprocessors")
            result = (index, architecture, sm_count)
            _DEVICE_INFO[index] = result
        return result


def _wait_for_pass_table(device_index: int, pending_events: dict[int, torch.cuda.Event]) -> None:
    """Order cross-stream table use until its one-time upload completes."""
    ready = pending_events.get(device_index)
    if ready is not None:
        if ready.query():
            # Capture cannot wait on an event recorded on an uncaptured stream.
            pending_events.pop(device_index, None)
        elif torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "warm up SM90 Conv1 and complete its pass-table upload before CUDA graph capture"
            )
        else:
            torch.cuda.current_stream(device_index).wait_event(ready)


def _route_tiles_arg(
    row_tiles: torch.Tensor | None,
    *,
    device: torch.device,
    route_count: int,
) -> torch.Tensor:
    """Validate routed ownership or return a cached ignored one-route tensor."""
    if isinstance(route_count, bool) or not isinstance(route_count, int):
        raise TypeError("route_count must be an integer")
    if route_count <= 0:
        raise ValueError("route_count must be positive")
    if row_tiles is None:
        if route_count > 1:
            raise ValueError("multiple Conv1 routes require row_tiles")
        index = device.index
        if index is None:
            index = torch.cuda.current_device()
        with _LOCK:
            cached = _DUMMY_ROW_TILES.get(index)
            if cached is None:
                cached = torch.empty((0, 4), dtype=torch.int32, device=device)
                _DUMMY_ROW_TILES[index] = cached
            return cached

    _validate_tensor(row_tiles, name="row_tiles", dtype=torch.int32, ndim=2)
    _validate_alignment(row_tiles, name="row_tiles")
    if row_tiles.device != device:
        raise ValueError("row_tiles and Conv1 tensors must share a CUDA device")
    if tuple(row_tiles.shape[1:]) != (4,):
        raise ValueError("row_tiles must have shape [tile_count, 4]")
    if int(row_tiles.shape[0]) <= 0:
        raise ValueError("a supplied row schedule must contain at least one row tile")
    return row_tiles


def _allocate_contiguous_row_tensors(
    rows: int,
    widths: tuple[int, int, int],
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Allocate three aligned contiguous matrices from one backing tensor."""
    element_counts = tuple(rows * width for width in widths)
    storage = torch.empty(
        (sum(element_counts),),
        dtype=torch.float32,
        device=device,
    )
    first, second, third = storage.split(element_counts)
    return (
        first.view(rows, widths[0]),
        second.view(rows, widths[1]),
        third.view(rows, widths[2]),
    )


def _validate_alignment(tensor: torch.Tensor, *, name: str) -> None:
    """Enforce the pointer alignment promised to CuTe's fake tensors."""
    if tensor.data_ptr() % _ALIGNMENT:
        raise ValueError(f"{name} storage must be {_ALIGNMENT}-byte aligned")


def _validate_row_tensors(
    tensors: tuple[tuple[str, torch.Tensor, int], ...],
) -> tuple[int, torch.device]:
    rows = None
    device = None
    for name, tensor, width in tensors:
        _validate_tensor(tensor, name=name, dtype=torch.float32, ndim=2)
        _validate_alignment(tensor, name=name)
        if tensor.requires_grad:
            raise ValueError(f"the CuTe {name} input must be detached from autograd")
        if int(tensor.shape[1]) != width:
            raise ValueError(f"{name} must have shape [rows, {width}]")
        if rows is None:
            rows = int(tensor.shape[0])
            device = tensor.device
            if rows <= 0:
                raise ValueError(f"{name} must contain at least one row")
        elif int(tensor.shape[0]) != rows:
            raise ValueError("all conv1 runtime tensors must share a row count")
        if tensor.device != device:
            raise ValueError("all conv1 runtime tensors must share a CUDA device")

    assert rows is not None  # noqa: S101 - Nonempty validated tensor tuple establishes rows/device.
    assert device is not None  # noqa: S101 - Nonempty validated tensor tuple establishes rows/device.
    return rows, device


def _validate_common(
    tensors: tuple[tuple[str, torch.Tensor, int], ...],
    weight_big_gnk: torch.Tensor,
    weight_small_gnk: torch.Tensor,
    *,
    route_count: int = 1,
    block_k: int,
    scheduler_policy: SchedulerPolicy,
) -> None:
    _, device = _validate_row_tensors(tensors)

    for name, tensor in (
        ("weight_big_gnk", weight_big_gnk),
        ("weight_small_gnk", weight_small_gnk),
    ):
        _validate_tensor(tensor, name=name, dtype=torch.float16, ndim=3)
        _validate_alignment(tensor, name=name)
        if tensor.requires_grad:
            raise ValueError("FP16x3 packed weights must be frozen")
        if tensor.device != device:
            raise ValueError("weights and conv1 tensors must share a CUDA device")
    if isinstance(route_count, bool) or not isinstance(route_count, int):
        raise TypeError("route_count must be an integer")
    if route_count <= 0:
        raise ValueError("route_count must be positive")
    total_blocks = route_count * CONV1_PACKED_WEIGHT_BLOCKS
    expected_big_shape = (total_blocks, _PATH_WIDTH, _PATH_WIDTH)
    expected_small_shape = (
        total_blocks,
        _PATH_WIDTH,
        _PATH_WIDTH,
    )
    if tuple(weight_big_gnk.shape) != expected_big_shape:
        raise ValueError(f"weight_big_gnk must have shape [{total_blocks}, 128, 128]")
    if tuple(weight_small_gnk.shape) != expected_small_shape:
        raise ValueError(f"weight_small_gnk must have shape [{total_blocks}, 128, 128]")
    if block_k not in (32, 64):
        raise ValueError("block_k must be 32 or 64")
    if scheduler_policy not in ("nvidia", "balanced"):
        raise ValueError("scheduler_policy must be 'nvidia' or 'balanced'")
    reason = _unavailable_reason(device)
    if reason is not None:
        raise RuntimeError(reason)


def _validate_native_weight(tensor, *, name: str, device: torch.device, shape: tuple[int, ...]):
    """Validate a plan-owned native pack without consulting numerical contents."""
    _validate_tensor(tensor, name=name, dtype=torch.float16, ndim=len(shape))
    _validate_alignment(tensor, name=name)
    if tensor.device != device:
        raise ValueError(f"{name} and Conv1 tensors must share a CUDA device")
    if tensor.requires_grad:
        raise ValueError(f"{name} must be frozen")
    if tuple(tensor.shape) != shape:
        raise ValueError(f"{name} must have shape {list(shape)}")
