# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Lazy, exact-capability registry for architecture-native kernels."""

from __future__ import annotations

from functools import cache
from typing import TYPE_CHECKING

import torch

from nvalchemi_models._kernels.fastf32.registry import (
    import_backend_component as _import_backend_component,
)
from nvalchemi_models._kernels.fastf32.registry import (
    load_backend_spec,
)
from nvalchemi_models._kernels.fastf32.runtime import (
    device_capability,
)
from nvalchemi_models.models.uma._kernels._backend_contract import BackendSpec
from nvalchemi_models.models.uma._kernels.spec import UMASpec, canonicalize_uma_spec, get_uma_spec

if TYPE_CHECKING:
    from types import ModuleType

_BACKEND_MODULES = {
    (8, 0): "nvalchemi_models.models.uma._kernels.sm80.backend",
    (9, 0): "nvalchemi_models.models.uma._kernels.sm90.backend",
}


def supports_capability(capability: tuple[int, int]) -> bool:
    """Return whether an exact native backend is registered."""
    return capability in _BACKEND_MODULES


@cache
def _load_backend(capability: tuple[int, int]) -> BackendSpec:
    backend = load_backend_spec(capability, _BACKEND_MODULES, BackendSpec)
    module_name = _BACKEND_MODULES[capability]
    for spec_key in backend.supported_uma_spec_keys:
        try:
            get_uma_spec(spec_key)
        except (TypeError, ValueError) as exc:
            raise RuntimeError(f"{module_name} declares unknown UMA spec {spec_key!r}") from exc
    return backend


def get_backend_for_capability(capability: tuple[int, int]) -> BackendSpec:
    """Resolve one backend from an already queried exact CUDA capability."""
    return _load_backend(capability)


def get_backend(device: torch.device) -> BackendSpec:
    """Resolve one complete native backend without importing other platforms."""
    if device.type != "cuda":
        raise ValueError("FastF32 kernels require CUDA tensors")
    return _load_backend(device_capability(device))


def require_backend_uma_spec(backend: BackendSpec, spec: UMASpec) -> UMASpec:
    """Canonicalize ``spec`` and require support from one native backend."""
    if not isinstance(backend, BackendSpec):
        raise TypeError("backend must be a BackendSpec")
    canonical = canonicalize_uma_spec(spec)
    if not backend.supports_uma_spec(canonical.key):
        supported = ", ".join(backend.supported_uma_spec_keys)
        raise ValueError(
            f"{backend.name} does not support UMA spec {canonical.key!r}; "
            f"supported specs: {supported}"
        )
    return canonical


def get_backend_name(device: torch.device) -> str:
    """Validate CuTe and return the stable native-backend name."""
    # Keep CuTe optional at module import time while preserving the early
    # runtime failure that plan preparation relies on.
    from nvalchemi_models._kernels.fastf32.runtime import require_cute_runtime

    backend = get_backend(device)
    require_cute_runtime(device)
    return backend.name


def import_backend_component(backend: BackendSpec, attribute: str) -> ModuleType:
    """Lazily import one component declared by ``backend``."""
    return _import_backend_component(backend, attribute, optional=True)


__all__ = [
    "device_capability",
    "get_backend",
    "get_backend_for_capability",
    "get_backend_name",
    "import_backend_component",
    "require_backend_uma_spec",
    "supports_capability",
]
