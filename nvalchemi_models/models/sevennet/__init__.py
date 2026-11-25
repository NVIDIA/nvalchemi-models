# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""SevenNet model family.

Reimplementation of SevenNet, developed using the upstream
source from MDIL, Seoul National University, as a reference:
https://github.com/MDIL-SNU/SevenNet.
Reference: Park et al., Scalable Parallel Algorithm for Graph Neural Network
Interatomic Potentials in Molecular Dynamics Simulations (2024),
https://doi.org/10.1021/acs.jctc.4c00190.
See docs/model_families.md#sevennet-citations for variant-specific references
and .licenses/Third_party_attr_source.txt for upstream source provenance and retained notices.
"""

from nvalchemi_models.models.sevennet.config import SevenNetConfig
from nvalchemi_models.models.sevennet.model import SevenNetModel, make_spec

__all__ = ("SevenNetConfig", "SevenNetModel", "make_spec")
