# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Architecture registry and lazy dispatch for MACE indexed BF16x6 linears."""

from __future__ import annotations

from collections.abc import Callable
from functools import cache
from typing import Any

import torch

from nvalchemi_models._kernels.fastf32.registry import SM80, import_backend_component
from nvalchemi_models.models.mace._kernels import _registry

BACKEND_SM80 = _registry.INDEXED_SKIP_SM80
BACKEND_SM90 = _registry.INDEXED_SKIP_SM90

_OPERATION = "MACE indexed BF16x6"


def _capability(device: torch.device) -> tuple[int, int]:
    """Return the exact CUDA capability or reject the device explicitly."""
    return _registry.query_capability(device, operation=_OPERATION)


def supports_device(device: torch.device) -> bool:
    """Return whether an exact, qualified indexed implementation exists."""
    try:
        capability = _capability(device)
    except (RuntimeError, ValueError):
        return False
    return _registry.supports_capability(capability)


def backend_for_device(device: torch.device) -> str:
    """Return architecture-specific telemetry for a qualified CUDA device."""
    capability = _capability(device)
    return _registry.require_backend(capability, operation=_OPERATION).indexed_skip_name


def validate_block_ks(
    device: torch.device,
    *,
    block_k: int,
    backward_block_k: int,
    path_width: int,
) -> None:
    """Reject kernel shapes not yet qualified on the selected architecture."""
    capability = _capability(device)
    if path_width not in (96, 128):
        raise ValueError("indexed BF16x6 path_width must be 96 or 128")
    if path_width % block_k or path_width % backward_block_k:
        raise ValueError("indexed BF16x6 block_k values must divide path_width")
    if capability == SM80 and (block_k != 32 or backward_block_k != 32):
        raise ValueError("SM80 indexed BF16x6 currently requires block_k=32 in both directions")
    _registry.require_backend(capability, operation=_OPERATION)


@cache
def _direction_runner(device: torch.device) -> Callable[..., torch.Tensor]:
    """Import and cache the implementation selected for one source device."""
    backend = _registry.require_backend(_capability(device), operation=_OPERATION)
    return import_backend_component(backend, "indexed_skip_module").run_direction


def run_direction(source: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
    """Dispatch one indexed direction without eagerly importing either kernel."""
    return _direction_runner(source.device)(source, *args, **kwargs)


__all__ = [
    "BACKEND_SM80",
    "BACKEND_SM90",
    "backend_for_device",
    "run_direction",
    "supports_device",
    "validate_block_ks",
]
