# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Maintained checkout-only conversion recipes and source extractors.

The generic conversion records, validation, subprocess launcher, and driver live
in :mod:`tools.converter`. This package supplies the four maintained
recipes, their upstream workers and their qualification. Neither package is part
of the wheel, and no wheel code references them.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from tools.converter import ConversionRecipe

__all__ = ("get_recipe",)


def get_recipe(name: str) -> ConversionRecipe:
    """Return a maintained conversion recipe by its family name.

    Parameters
    ----------
    name : str
        One of ``"aimnet2"``, ``"mace"``, ``"sevennet"``, or ``"uma"``.

    Returns
    -------
    ConversionRecipe
        The family-specific fixed construction, extractor, mapper, identity and
        qualification contract.

    Raises
    ------
    ValueError
        If ``name`` is not a supported maintained family.

    Notes
    -----
    The implementation is imported at call time so importing this facade does
    not load the repository's upstream-specific or qualification modules.
    """
    from tools.conversion.recipes import get_recipe as _get_recipe

    return _get_recipe(name)
