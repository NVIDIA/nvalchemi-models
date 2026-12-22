# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Lazy exact-capability registry helpers for native FastF32 kernel families."""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Protocol, TypeVar

if TYPE_CHECKING:
    from collections.abc import Mapping
    from types import ModuleType

SM80 = (8, 0)
SM90 = (9, 0)
SM120 = (12, 0)

BACKEND_MODULES = {
    SM80: "nvalchemi_models._kernels.fastf32.sm80.backend",
    SM90: "nvalchemi_models._kernels.fastf32.sm90.backend",
    SM120: "nvalchemi_models._kernels.fastf32.sm120.backend",
}


class _BackendSpec(Protocol):
    @property
    def capability(self) -> tuple[int, int]: ...


_Backend = TypeVar("_Backend", bound=_BackendSpec)


def load_backend_spec(
    capability: tuple[int, int],
    modules: Mapping[tuple[int, int], str],
    backend_type: type[_Backend],
    *,
    export: str = "BACKEND",
) -> _Backend:
    """Load a named kernel declaration, with no architecture fallback."""
    module_name = modules.get(capability)
    if module_name is None:
        major, minor = capability
        supported = ", ".join(f"sm_{m}{n}" for m, n in sorted(modules))
        raise RuntimeError(
            f"FastF32 has no native backend for sm_{major}{minor}; supported architectures: {supported}"
        )
    backend = getattr(importlib.import_module(module_name), export, None)
    if not isinstance(backend, backend_type):
        raise RuntimeError(f"{module_name} does not export a valid {export} spec")
    if backend.capability != capability:
        raise RuntimeError(f"{module_name} declares {backend.capability}, expected {capability}")
    return backend


def import_backend_component(
    backend: object, attribute: str, *, optional: bool = False
) -> ModuleType:
    """Import a declared module, reporting unsupported optional components."""
    module_name = getattr(backend, attribute, None)
    if optional and module_name is None:
        name = getattr(backend, "name", type(backend).__name__)
        raise ValueError(f"{name} does not support {attribute.removesuffix('_module')}")
    if not isinstance(module_name, str):
        raise RuntimeError(f"backend component {attribute!r} is not a module path")
    return importlib.import_module(module_name)


__all__ = (
    "BACKEND_MODULES",
    "SM80",
    "SM90",
    "SM120",
    "import_backend_component",
    "load_backend_spec",
)
