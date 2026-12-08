# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Architecture-neutral BF16x6 packing and CuTe DSL building blocks."""

from __future__ import annotations

from typing import Any

from nvalchemi_models._kernels.fastf32.bf16x6._optional import import_cute_symbol

_EXPORT_MODULES = {
    "PackedBF16x6Weights": ("nvalchemi_models._kernels.fastf32.bf16x6.packed_weights"),
    "accumulate_bf16x6_tile": "nvalchemi_models._kernels.fastf32.bf16x6.mma",
    "accumulate_bf16x6_residual": "nvalchemi_models._kernels.fastf32.bf16x6.mma",
    "pack_bf16x6_weights": "nvalchemi_models._kernels.fastf32.bf16x6.packed_weights",
    "split_fp32": "nvalchemi_models._kernels.fastf32.bf16x6.decomposition",
    "split_fp32_pair": "nvalchemi_models._kernels.fastf32.bf16x6.decomposition",
    "split_fp32_vector": "nvalchemi_models._kernels.fastf32.bf16x6.decomposition",
    "split_fp32_fragment": "nvalchemi_models._kernels.fastf32.bf16x6.decomposition",
    "split_fp32_tensor": "nvalchemi_models._kernels.fastf32.bf16x6.packed_weights",
}

__all__ = tuple(_EXPORT_MODULES)


def __getattr__(name: str) -> Any:
    """Resolve host packing or CuTe operations only when requested."""
    module_name = _EXPORT_MODULES.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    if module_name.endswith("packed_weights"):
        from importlib import import_module

        value = getattr(import_module(module_name), name)
    else:
        value = import_cute_symbol(module_name, name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    """Include lazy public names in interactive discovery."""
    return sorted((*globals(), *__all__))
