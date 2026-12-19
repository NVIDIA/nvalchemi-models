# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Describe the attention configuration declared by each PET backend."""

from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class AttentionBackend:
    """Declare the runtime and attention defaults for one CUDA architecture."""

    name: str
    capability: tuple[int, int]
    module: str
    #: Supported attention arithmetic modes, with the default first.
    core_maths: tuple[str, ...]
    #: Projection mode used when there is no supported model setting or override.
    default_gemm: str
    #: Environment variable that must be ``"1"`` to enable this backend.
    opt_in: str | None = None

    @property
    def enabled(self) -> bool:
        return self.opt_in is None or os.environ.get(self.opt_in) == "1"
