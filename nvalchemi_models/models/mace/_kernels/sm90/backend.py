# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""MACE SM90 component declarations; device modules are lazy."""

from nvalchemi_models._kernels.fastf32.registry import SM90
from nvalchemi_models.models.mace._kernels._registry import (
    EXACT_K64_SM90,
    INDEXED_SKIP_SM90,
    MACEBackend,
)

BACKEND = MACEBackend(
    capability=SM90,
    name="sm90",
    indexed_skip_name=INDEXED_SKIP_SM90,
    indexed_skip_module=f"{__package__}.indexed_skip",
    exact_k64_name=EXACT_K64_SM90,
    exact_k64_module=f"{__package__}.exact_k64",
)
