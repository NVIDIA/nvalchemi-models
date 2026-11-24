# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""AIMNet2 model family.

Reimplementation of AIMNet2 and AIMNet2-NSE, developed using
Isayev Lab's AIMNetCentral source as a reference:
https://github.com/isayevlab/aimnetcentral.
Reference: Anstine, Zubatyuk, and Isayev, AIMNet2 (2025),
https://doi.org/10.1039/D4SC08572H.
See docs/model_families.md#aimnet2-citations for variant-specific references
and .licenses/Third_party_attr_source.txt for upstream source provenance and retained notices.
"""

from nvalchemi_models.models.aimnet2.config import AIMNet2Config
from nvalchemi_models.models.aimnet2.model import AIMNet2Model, make_spec

__all__ = ("AIMNet2Config", "AIMNet2Model", "make_spec")
