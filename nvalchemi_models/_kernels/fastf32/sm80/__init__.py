# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""SM80 BF16x6 CuTe DSL building blocks."""

from __future__ import annotations

from typing import Any

from nvalchemi_models._kernels.fastf32.bf16x6._optional import import_cute_symbol

_EXPORT_MODULES = {
    "accumulate_bf16x6_tile": "nvalchemi_models._kernels.fastf32.bf16x6.mma",
    "make_bf16_smem_layout_b": "nvalchemi_models._kernels.fastf32.sm80._layouts",
    "make_bf16_tiled_mma": "nvalchemi_models._kernels.fastf32.sm80.mma",
}

__all__ = tuple(_EXPORT_MODULES)


def __getattr__(name: str) -> Any:
    """Resolve SM80 CuTe operations only when requested."""
    module_name = _EXPORT_MODULES.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = import_cute_symbol(module_name, name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    """Include lazy public names in interactive discovery."""
    return sorted((*globals(), *__all__))
