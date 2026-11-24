# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Typed UMA construction data for native model reconstruction."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, model_validator

from nvalchemi_models.models.uma._conditioning import validate_merge_conditioning_config
from nvalchemi_models.models.uma.config import UMAConfig, UMAMergeConditioning

__all__ = ("UMAConstruction",)


class UMAConstruction(BaseModel):
    """Versioned data needed to build fresh unmerged or merged UMA weights.

    Attributes
    ----------
    config : UMAConfig
        Immutable architecture and semantic task/default configuration.
    representation : {"unmerged", "merged"}
        Native model representation to construct directly.
    merge_conditioning : UMAMergeConditioning or None
        Fixed composition and conditioning folded into a merged representation;
        required exactly when ``representation="merged"``.

    Notes
    -----
    This record contains no model tensors. A merged record builds the merged
    representation before checkpoint restoration; it never merges freshly
    initialized unmerged weights.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    config: UMAConfig
    representation: Literal["unmerged", "merged"] = "unmerged"
    merge_conditioning: UMAMergeConditioning | None = None

    @model_validator(mode="after")
    def validate_representation(self) -> UMAConstruction:
        """Require merged construction data to match the selected representation."""
        if (self.representation == "merged") != (self.merge_conditioning is not None):
            raise ValueError("merged construction requires merge_conditioning")
        if self.merge_conditioning is not None:
            validate_merge_conditioning_config(self.merge_conditioning, self.config)
        return self
