# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Lazy exact-capability registry for architecture-native FastF32 kernels."""

from __future__ import annotations

from functools import cache
from typing import TYPE_CHECKING

import torch

from nvalchemi_models._kernels.fastf32._backend_contract import GroupedGemmBackendSpec
from nvalchemi_models._kernels.fastf32.registry import (
    BACKEND_MODULES,
    SM80,
    SM90,
    load_backend_spec,
)
from nvalchemi_models._kernels.fastf32.registry import (
    import_backend_component as _import_backend_component,
)
from nvalchemi_models._kernels.fastf32.runtime import device_capability

if TYPE_CHECKING:
    from types import ModuleType

_BACKEND_MODULES = {capability: BACKEND_MODULES[capability] for capability in (SM80, SM90)}


def supports_capability(capability: tuple[int, int]) -> bool:
    """Return whether an exact native backend is registered."""
    return capability in _BACKEND_MODULES


def supported_capabilities() -> tuple[tuple[int, int], ...]:
    """Return registered compute capabilities in ascending order."""
    return tuple(sorted(_BACKEND_MODULES))


@cache
def _load_backend(capability: tuple[int, int]) -> GroupedGemmBackendSpec:
    return load_backend_spec(
        capability, _BACKEND_MODULES, GroupedGemmBackendSpec, export="GROUPED_GEMM"
    )


def get_backend_for_capability(capability: tuple[int, int]) -> GroupedGemmBackendSpec:
    """Resolve one backend from an already queried exact CUDA capability."""
    return _load_backend(capability)


def get_backend(device: torch.device) -> GroupedGemmBackendSpec:
    """Resolve one native backend without importing another architecture."""
    if not isinstance(device, torch.device):
        device = torch.device(device)
    if device.type != "cuda":
        raise ValueError("FastF32 kernels require CUDA tensors")
    return _load_backend(device_capability(device))


def get_backend_name(device: torch.device) -> str:
    """Validate CuTe and return the stable native-backend name."""
    from nvalchemi_models._kernels.fastf32.runtime import require_cute_runtime

    backend = get_backend(device)
    require_cute_runtime(device)
    return backend.name


def import_backend_component(backend: GroupedGemmBackendSpec, attribute: str) -> ModuleType:
    """Lazily import one component declared by ``backend``."""
    if not isinstance(backend, GroupedGemmBackendSpec):
        raise TypeError("backend must be a GroupedGemmBackendSpec")
    return _import_backend_component(backend, attribute)


__all__ = [
    "device_capability",
    "get_backend",
    "get_backend_for_capability",
    "get_backend_name",
    "import_backend_component",
    "supported_capabilities",
    "supports_capability",
]
