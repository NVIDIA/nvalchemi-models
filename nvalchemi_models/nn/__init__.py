# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Reusable neural-network layers."""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from nvalchemi_models._kernels.fastf32.linear.module import FastF32Linear

__all__ = ("FastF32Linear",)


def __getattr__(name: str):
    """Resolve the FastF32 layer without eagerly importing PyTorch."""
    if name not in __all__:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

    from nvalchemi_models._kernels.fastf32.linear.module import FastF32Linear

    globals()[name] = FastF32Linear
    return FastF32Linear


def __dir__() -> list[str]:
    return sorted({*globals(), *__all__})
