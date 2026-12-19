# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Lazy public entrypoints for native model families."""

__all__ = (
    "AIMNet2Config",
    "AIMNet2Model",
    "MACEConfig",
    "MACEModel",
    "NativeModel",
    "PETConfig",
    "PETModel",
    "SevenNetConfig",
    "SevenNetModel",
    "UMAConfig",
    "UMAModel",
)

_EXPORT_MODULES = {
    "AIMNet2Config": "nvalchemi_models.models.aimnet2.config",
    "AIMNet2Model": "nvalchemi_models.models.aimnet2.model",
    "MACEConfig": "nvalchemi_models.models.mace.config",
    "MACEModel": "nvalchemi_models.models.mace.model",
    "NativeModel": "nvalchemi_models.models.protocols",
    "PETConfig": "nvalchemi_models.models.pet.config",
    "PETModel": "nvalchemi_models.models.pet.model",
    "SevenNetConfig": "nvalchemi_models.models.sevennet.config",
    "SevenNetModel": "nvalchemi_models.models.sevennet.model",
    "UMAConfig": "nvalchemi_models.models.uma.config",
    "UMAModel": "nvalchemi_models.models.uma.model",
}


def __getattr__(name: str):
    """Import one public model type only when its name is requested."""
    if name not in _EXPORT_MODULES:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

    from importlib import import_module

    module = import_module(_EXPORT_MODULES[name])
    value = getattr(module, name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted((*globals(), *__all__))
