# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""MACE SM80 component declarations; device modules are lazy."""

from nvalchemi_models._kernels.fastf32.registry import SM80
from nvalchemi_models.models.mace._kernels._registry import (
    EXACT_K64_SM80,
    INDEXED_SKIP_SM80,
    MACEBackend,
)

BACKEND = MACEBackend(
    capability=SM80,
    name="sm80",
    indexed_skip_name=INDEXED_SKIP_SM80,
    indexed_skip_module=f"{__package__}.indexed_skip",
    exact_k64_name=EXACT_K64_SM80,
    exact_k64_module=f"{__package__}.exact_k64",
)
