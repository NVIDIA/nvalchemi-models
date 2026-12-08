# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Architecture dispatch for the MACE exact-K64 BF16x6 projection."""

from __future__ import annotations

from collections.abc import Callable
from functools import cache
from typing import Any

import torch

from nvalchemi_models._kernels.fastf32.registry import import_backend_component
from nvalchemi_models.models.mace._kernels import _registry

BACKEND_SM80 = _registry.EXACT_K64_SM80
BACKEND_SM90 = _registry.EXACT_K64_SM90

_OPERATION = "MACE exact-K64 BF16x6"


def _capability(device: torch.device) -> tuple[int, int]:
    return _registry.query_capability(device, operation=_OPERATION)


def backend_for_device(device: torch.device) -> str:
    """Return telemetry for the exact architecture-specific implementation."""
    capability = _capability(device)
    return _registry.require_backend(capability, operation=_OPERATION).exact_k64_name


@cache
def _module_for_device(device: torch.device) -> Any:
    backend = _registry.require_backend(_capability(device), operation=_OPERATION)
    return import_backend_component(backend, "exact_k64_module")


def _runner(source: torch.Tensor, name: str) -> Callable[..., torch.Tensor]:
    return getattr(_module_for_device(source.device), name)


def run_forward(source: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
    """Dispatch exact-K64 forward for ``source``'s CUDA architecture."""
    return _runner(source, "run_forward")(source, *args, **kwargs)


def run_dx(source: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
    """Dispatch the matching exact-K64 input adjoint."""
    return _runner(source, "run_dx")(source, *args, **kwargs)


__all__ = (
    "BACKEND_SM80",
    "BACKEND_SM90",
    "backend_for_device",
    "run_dx",
    "run_forward",
)
