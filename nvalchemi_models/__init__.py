# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""ALCHEMI Models: atomistic model reimplementations."""

__all__ = ("load_model", "save_model")


def __getattr__(name: str):
    """Load checkpoint helpers only when requested."""
    if name not in __all__:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

    from nvalchemi_models import registry

    value = getattr(registry, name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted((*globals(), *__all__))
