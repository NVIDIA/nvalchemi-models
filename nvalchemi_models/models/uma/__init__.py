# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Lazy public entry points for the native UMA model family.

Reimplementation of UMA, developed using FAIR Chemistry's
fairchem source as a reference: https://github.com/facebookresearch/fairchem.
Reference: Wood et al., UMA: A Family of Universal Models for Atoms (2025),
https://arxiv.org/abs/2506.23971.
See docs/model_families.md#uma-citations for checkpoint-specific references
and .licenses/Third_party_attr_source.txt for upstream source provenance and retained notices.
"""

from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from nvalchemi_models.models.uma.config import UMAConfig, UMAMergeConditioning
    from nvalchemi_models.models.uma.model import UMAModel, make_spec

__all__ = ("UMAConfig", "UMAMergeConditioning", "UMAModel", "make_spec")

_EXPORT_MODULES = {
    "UMAConfig": "nvalchemi_models.models.uma.config",
    "UMAMergeConditioning": "nvalchemi_models.models.uma.config",
    "UMAModel": "nvalchemi_models.models.uma.model",
    "make_spec": "nvalchemi_models.models.uma.model",
}


def __getattr__(name: str) -> Any:
    """Load model dependencies only when a native model export is requested."""
    if name not in _EXPORT_MODULES:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(_EXPORT_MODULES[name]), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    """Include lazy native model exports in interactive discovery."""
    return sorted(set(globals()) | set(__all__))
