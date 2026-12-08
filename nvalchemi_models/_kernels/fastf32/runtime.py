# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Architecture-neutral runtime checks for the optional FastF32 backend."""

from __future__ import annotations

import importlib
import importlib.util
from functools import cache
from typing import TYPE_CHECKING

import torch

from nvalchemi_models._kernels.fastf32._compilation import (
    KernelCompileCacheInfo,
    cached_kernel,
    compile_kernel,
)
from nvalchemi_models._kernels.fastf32.validation import TENSOR_ALIGNMENT

if TYPE_CHECKING:
    from nvalchemi_models._kernels.fastf32.linear.plan import SchedulerPolicy

_TILE_M = 64
_ALIGNMENT = TENSOR_ALIGNMENT
_MAX_GRID_DIM_Z = 65_535
_INSTALL_HINT = (
    "install `nvalchemi-models[cu12]` or `nvalchemi-models[cu13]` matching your CUDA version"
)

# Discovering the top-level package does not execute CuTe. Actual imports stay
# behind ``require_cute_runtime`` or an architecture dispatch.
CUTE_AVAILABLE = importlib.util.find_spec("cutlass") is not None
_IMPORT_ERROR: Exception | None = None


@cache
def _load_cute_runtime() -> Exception | None:
    """Import CuTe once, on demand, and return its import error if any."""
    global _IMPORT_ERROR
    if not CUTE_AVAILABLE:
        _IMPORT_ERROR = ModuleNotFoundError("No module named 'cutlass'")
        return _IMPORT_ERROR
    try:
        importlib.import_module("tvm_ffi")
        importlib.import_module("cuda.bindings.driver")
        importlib.import_module("cutlass")
        importlib.import_module("cutlass.cute")
    except Exception as exc:  # pragma: no cover - optional GPU dependency
        _IMPORT_ERROR = exc
    return _IMPORT_ERROR


def resolve_scheduler_policy(
    rows: int,
    work_count: int,
    requested: SchedulerPolicy | None,
) -> SchedulerPolicy | None:
    """Select persistence only when a flat grid would exceed CUDA grid.z."""
    if requested is not None:
        return requested
    row_tiles = (rows + _TILE_M - 1) // _TILE_M
    if work_count * row_tiles > _MAX_GRID_DIM_Z:
        return "balanced"
    return None


def decode_scheduler_policy(policy: str) -> SchedulerPolicy | None:
    """Decode the scheduler string carried by compiled FastF32 operators."""
    if policy == "":
        return None
    if policy == "nvidia":
        return "nvidia"
    if policy == "balanced":
        return "balanced"
    raise ValueError("scheduler_policy must be '', 'nvidia', or 'balanced'")


def device_capability(device: torch.device) -> tuple[int, int]:
    """Read the exact CUDA capability without importing a backend."""
    if not isinstance(device, torch.device):
        device = torch.device(device)
    if device.type != "cuda":
        raise ValueError("FastF32 kernels require a CUDA device")
    index = device.index
    if index is None:
        index = torch.cuda.current_device()
    return torch.cuda.get_device_capability(index)


def current_cuda_stream_handle(device: torch.device | None) -> int:
    """Query the current thread's live stream without caching its handle.

    Explicit initialized CUDA devices may use the native integer getter. Keep
    public device resolution and lazy initialization, including bad-fork checks,
    for every other case. Errors from an available native getter propagate.
    """
    if (
        isinstance(device, torch.device)
        and device.type == "cuda"
        and device.index is not None
        and torch.cuda.is_initialized()
    ):
        native = getattr(torch._C, "_cuda_getCurrentRawStream", None)
        if callable(native):
            return native(device.index)
    return torch.cuda.current_stream(device).cuda_stream


def unavailable_reason(device: torch.device) -> str | None:
    """Report why architecture-neutral CuTe kernels cannot run on ``device``."""
    if not isinstance(device, torch.device):
        device = torch.device(device)
    if device.type != "cuda":
        return f"FastF32 requires a CUDA device, got {device.type!r}"
    import_error = _load_cute_runtime()
    if import_error is not None:
        return (
            "CuTe DSL import failed; "
            f"{_INSTALL_HINT}. "
            f"Original error: {type(import_error).__name__}: {import_error}"
        )
    if not torch.cuda.is_available():
        return "PyTorch reports that CUDA is unavailable"
    try:
        major, minor = device_capability(device)
    except Exception as exc:  # pragma: no cover - runtime dependent
        return f"CUDA capability query failed: {type(exc).__name__}: {exc}"
    if major < 8:
        return f"FastF32 requires SM80 or newer, found sm_{major}{minor}"
    return None


def require_cute_runtime(device: torch.device) -> None:
    """Raise when the optional CuTe runtime cannot execute on ``device``."""
    reason = unavailable_reason(device)
    if reason is not None:
        raise RuntimeError(reason)


def validate_cuda_tensor(
    tensor: torch.Tensor,
    *,
    name: str,
    dtype: torch.dtype,
    ndim: int,
) -> None:
    """Check a contiguous CUDA tensor's type, dtype, and rank."""
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor")
    if tensor.dtype != dtype:
        raise TypeError(f"{name} must have dtype {dtype}, got {tensor.dtype}")
    if not tensor.is_cuda:
        raise ValueError(f"{name} must be a CUDA tensor")
    if tensor.ndim != ndim:
        raise ValueError(f"{name} must be rank {ndim}, got {tensor.ndim}")
    if not tensor.is_contiguous():
        raise ValueError(f"{name} must be contiguous")


_current_cuda_stream_handle = current_cuda_stream_handle
_device_capability = device_capability
_resolve_scheduler_policy = resolve_scheduler_policy
_unavailable_reason = unavailable_reason
_validate_tensor = validate_cuda_tensor

__all__ = (
    "CUTE_AVAILABLE",
    "KernelCompileCacheInfo",
    "cached_kernel",
    "compile_kernel",
    "current_cuda_stream_handle",
    "decode_scheduler_policy",
    "device_capability",
    "require_cute_runtime",
    "resolve_scheduler_policy",
    "unavailable_reason",
    "validate_cuda_tensor",
)
