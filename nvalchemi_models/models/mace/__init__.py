# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""MACE model family.

Reimplementation of MACE, developed using ACEsuit/mace source
as a reference: https://github.com/ACEsuit/mace.
Reference: Batatia et al., MACE: Higher Order Equivariant Message Passing
Neural Networks for Fast and Accurate Force Fields (2022),
https://arxiv.org/abs/2206.07697.
See docs/model_families.md#mace-citations for checkpoint-specific references
and .licenses/Third_party_attr_source.txt for upstream source provenance and retained notices.
"""

from nvalchemi_models.models.mace.config import MACEConfig
from nvalchemi_models.models.mace.model import MACEModel, make_spec

__all__ = ("MACEConfig", "MACEModel", "make_spec")
