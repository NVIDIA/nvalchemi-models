# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Select PET-specific BF16x6 tuning from the architecture backends.

Untuned architectures retain FastF32's own defaults. Kernel eligibility is
checked separately by the callers.
"""

from __future__ import annotations

import torch

from nvalchemi_models.models.pet._kernels.sm80.backend import BF16X6_OPTIONS as SM80_BF16X6_OPTIONS
from nvalchemi_models.models.pet._kernels.sm90.backend import BF16X6_OPTIONS as SM90_BF16X6_OPTIONS

__all__ = ("FASTF32_DEFAULTS_BY_ARCH", "fastf32_defaults")

FASTF32_DEFAULTS_BY_ARCH: dict[tuple[int, int], dict[str, int]] = {
    (8, 0): SM80_BF16X6_OPTIONS,
    (9, 0): SM90_BF16X6_OPTIONS,
}


def fastf32_defaults(device: torch.device | str | int | None = None) -> dict[str, int]:
    """Return a copy of PET's BF16x6 tuning, or {} for an untuned architecture."""
    capability = torch.cuda.get_device_capability(device)
    return dict(FASTF32_DEFAULTS_BY_ARCH.get(capability, {}))
