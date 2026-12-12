# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Actionable imports for the optional CuTe DSL surface."""

from __future__ import annotations

from importlib import import_module
from typing import Any

_INSTALL_HINT = (
    "install `nvalchemi-models[cu12]` or `nvalchemi-models[cu13]` matching your CUDA version"
)
_OPTIONAL_IMPORT_ROOTS = frozenset(
    {
        "cuda",
        "cuda_bindings",
        "cuda_core",
        "cutlass",
        "tvm_ffi",
    }
)


def import_cute_symbol(module_name: str, name: str) -> Any:
    """Import one CuTe symbol and clarify a missing FastF32 dependency."""
    try:
        module = import_module(module_name)
    except ModuleNotFoundError as exc:
        missing_root = exc.name.partition(".")[0] if exc.name else None
        if missing_root not in _OPTIONAL_IMPORT_ROOTS:
            raise
        raise ModuleNotFoundError(
            "FastF32 CuTe DSL support is incomplete; "
            f"{_INSTALL_HINT}. Missing import: {exc.name!r}. Original error: {exc}"
        ) from exc
    return getattr(module, name)


__all__ = ()
