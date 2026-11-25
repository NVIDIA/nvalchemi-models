# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""UMA model family.

Reimplementation of UMA, developed using FAIR Chemistry's
fairchem source as a reference: https://github.com/facebookresearch/fairchem.
Reference: Wood et al., UMA: A Family of Universal Models for Atoms (2025),
https://arxiv.org/abs/2506.23971.
See docs/model_families.md#uma-citations for checkpoint-specific references
and .licenses/Third_party_attr_source.txt for upstream source provenance and retained notices.
"""

from nvalchemi_models.models.uma.config import UMAConfig, UMAMergeConditioning
from nvalchemi_models.models.uma.model import UMAModel, make_spec

__all__ = ("UMAConfig", "UMAMergeConditioning", "UMAModel", "make_spec")
