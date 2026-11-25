# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Typed MACE construction data for native model reconstruction."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict

from nvalchemi_models.models.mace.config import MACEConfig

__all__ = ("MACEConstruction",)


class MACEConstruction(BaseModel):
    """Versioned data needed to build a fresh MACE model.

    Attributes
    ----------
    config : MACEConfig
        Immutable architecture, numerical settings, and semantic defaults.

    Notes
    -----
    This record contains no parameter or buffer tensors. Use
    :meth:`MACEModel.from_construction` to initialize fresh weights and
    :func:`nvalchemi_models.load_model` to restore saved state.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    config: MACEConfig
