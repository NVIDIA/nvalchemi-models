# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Typed AIMNet2 construction data for native model reconstruction."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict

from nvalchemi_models.models.aimnet2.config import AIMNet2Config

__all__ = ("AIMNet2Construction",)


class AIMNet2Construction(BaseModel):
    """Versioned data needed to build a fresh AIMNet2 model.

    Attributes
    ----------
    config : AIMNet2Config
        Immutable architecture, numerical settings, and semantic defaults.

    Notes
    -----
    This record contains no parameter or buffer tensors. Use
    :meth:`AIMNet2Model.from_construction` to initialize fresh weights and
    :func:`nvalchemi_models.load_model` to restore saved state.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    config: AIMNet2Config
