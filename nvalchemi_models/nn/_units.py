# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Physical-unit conversion constants for native atomistic models.

The raw model families use angstrom for length and electronvolt for energy.
These constants convert the corresponding atomic units.
"""

from typing import Final

__all__ = ("BOHR_TO_ANGSTROM", "HARTREE_TO_EV")


BOHR_TO_ANGSTROM: Final[float] = 0.5291772105638411
"""Length of one Bohr radius in angstrom."""

HARTREE_TO_EV: Final[float] = 27.211386024367243
"""Energy of one Hartree in electronvolt."""
