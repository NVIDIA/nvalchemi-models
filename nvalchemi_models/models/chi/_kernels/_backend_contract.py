# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Declaration of one architecture-native Chi backend."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

ARCH_DIRS = ("sm100", "sm90", "sm80")


@dataclass(frozen=True, slots=True)
class BackendSpec:
    """One complete native backend for one or more exact CUDA capabilities.

    Attributes
    ----------
    name : str
        Stable backend name.
    capabilities : tuple of (int, int)
        The exact ``(major, minor)`` compute capabilities served, each once (sm100 serves B200 / GB200 / B300 / GB300:
        10.0 and 10.3).
    arch_dir : {"sm100", "sm90", "sm80"}
        The ``kernel/<arch_dir>/`` folder of the CuTe bundles this backend runs.
    """

    name: str
    capabilities: tuple[tuple[int, int], ...]
    arch_dir: Literal["sm100", "sm90", "sm80"]

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name:
            raise ValueError("backend name must be a non-empty string")
        if (
            not isinstance(self.capabilities, tuple)
            or not self.capabilities
            or any(
                not isinstance(cap, tuple)
                or len(cap) != 2
                or any(type(v) is not int or v < 0 for v in cap)
                for cap in self.capabilities
            )
        ):
            raise ValueError(
                "backend capabilities must be a non-empty tuple of (major, minor) pairs of non-negative integers"
            )
        if len(set(self.capabilities)) != len(self.capabilities):
            raise ValueError("backend capabilities must list each capability once")
        if self.arch_dir not in ARCH_DIRS:
            raise ValueError(f"backend arch_dir must be one of {ARCH_DIRS}")
