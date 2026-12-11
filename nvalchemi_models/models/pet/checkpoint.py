# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Typed PET construction data for native model reconstruction."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, NonNegativeInt, PositiveInt

from nvalchemi_models.models.pet.config import PETConfig

__all__ = ("PETConstruction",)


class PETConstruction(BaseModel):
    """Versioned data needed to build a fresh PET model.

    Attributes
    ----------
    config : PETConfig
        Immutable architecture, numerical settings, and energy calibration.
    rotational_average_order : int or None
        Highest angular degree averaged out by evaluating the model over a
        fixed O(3) quadrature. ``None`` (the default) runs a single
        orientation. This is an inference setting, not part of the
        architecture, so it is kept out of ``config``.
    max_adaptive_neighbors : int or None
        Neighbor slots kept per atom after adaptive cutoffs, ``K'``. ``None``
        (the default) picks a size from ``config.num_neighbors_adaptive``.
        Like ``rotational_average_order``, it is an inference setting.
    adaptive_edge_budget : int or None
        Kept edges per atom, on average over a batch, after adaptive cutoffs.
        ``None`` (the default) picks a size from
        ``config.num_neighbors_adaptive``. Also an inference setting.
    adaptive_sizing : {"exact", "capped"}
        How adaptive neighbor tensors are sized (see
        :class:`~nvalchemi_models.models.pet.model.PETModel`). ``"exact"`` (the default)
        sizes ``K'`` and the packed edges per call and ignores the two limits
        above; ``"capped"`` uses them. An inference setting, stored so every
        rebuild (checkpoints, folding) keeps it.

    Notes
    -----
    This record contains no parameter or buffer tensors. Use
    :meth:`PETModel.from_construction` to initialize fresh weights and
    :func:`nvalchemi_models.load_model` to restore saved state.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    config: PETConfig
    rotational_average_order: NonNegativeInt | None = None
    max_adaptive_neighbors: PositiveInt | None = None
    adaptive_edge_budget: PositiveInt | None = None
    adaptive_sizing: Literal["exact", "capped"] = "exact"
