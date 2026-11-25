# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Typed SevenNet construction data for native model reconstruction."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict

from nvalchemi_models.models.sevennet.config import SevenNetConfig

__all__ = ("SevenNetConstruction",)


class SevenNetConstruction(BaseModel):
    """Versioned data needed to build a fresh SevenNet model.

    Attributes
    ----------
    config : SevenNetConfig
        Immutable architecture, numerical settings, and semantic defaults.

    Notes
    -----
    This record contains no parameter or buffer tensors. Use
    :meth:`SevenNetModel.from_construction` to initialize fresh weights and
    :func:`nvalchemi_models.load_model` to restore saved state.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    config: SevenNetConfig
