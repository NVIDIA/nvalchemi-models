# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Lazy, exact-capability registry for architecture-native Chi backends.

A capability is supported when its backend module is installed: the map is fixed, and a package without an architecture's
backend module does not serve that architecture. One backend may serve several capabilities (sm100: 10.0 and 10.3); each
capability maps to the module of the one backend that lists it.
"""

from __future__ import annotations

import importlib
import importlib.util
from functools import cache

import torch

from nvalchemi_models._kernels.fastf32.runtime import device_capability
from nvalchemi_models.models.chi._kernels._backend_contract import BackendSpec

_BACKEND_MODULES = {
    (8, 0): "nvalchemi_models.models.chi._kernels.sm80.backend",
    (9, 0): "nvalchemi_models.models.chi._kernels.sm90.backend",
    (10, 0): "nvalchemi_models.models.chi._kernels.sm100.backend",
    (10, 3): "nvalchemi_models.models.chi._kernels.sm100.backend",
}


def _installed(module: str) -> bool:
    try:
        return importlib.util.find_spec(module) is not None
    except ModuleNotFoundError:  # the architecture's package is absent
        return False


def _installed_modules() -> dict[tuple[int, int], str]:
    return {cap: mod for cap, mod in _BACKEND_MODULES.items() if _installed(mod)}


def supports_capability(capability: tuple[int, int]) -> bool:
    """Return whether an exact native backend is installed."""
    mod = _BACKEND_MODULES.get(tuple(capability))
    return mod is not None and _installed(mod)


def supported_capabilities() -> tuple[tuple[int, int], ...]:
    """Return the installed compute capabilities in ascending order."""
    return tuple(sorted(_installed_modules()))


@cache
def _load_backend(capability: tuple[int, int]) -> BackendSpec:
    """Load the declared backend serving ``capability``, with no architecture fallback."""
    modules = _installed_modules()
    module_name = modules.get(capability)
    if module_name is None:
        major, minor = capability
        supported = ", ".join(f"sm_{m}{n}" for m, n in sorted(modules))
        raise RuntimeError(
            f"Chi has no native backend for sm_{major}{minor}; supported architectures: {supported}"
        )
    backend = getattr(importlib.import_module(module_name), "BACKEND", None)
    if not isinstance(backend, BackendSpec):
        raise RuntimeError(f"{module_name} does not export a valid BACKEND spec")
    if capability not in backend.capabilities:
        raise RuntimeError(
            f"{module_name} declares {backend.capabilities}, which does not list {capability}"
        )
    return backend


def get_backend_for_capability(capability: tuple[int, int]) -> BackendSpec:
    """Resolve one backend from an already queried exact CUDA capability."""
    return _load_backend(tuple(capability))


def get_backend(device: torch.device) -> BackendSpec:
    """Resolve the native backend of ``device`` without importing other platforms."""
    if device.type != "cuda":
        raise ValueError("Chi native kernels require a CUDA device")
    return _load_backend(device_capability(device))
