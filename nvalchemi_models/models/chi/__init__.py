# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Chi model family: a graph-free transformer interatomic potential (attention over per-atom neighbour image lists with a smooth
cutoff, a direction-aware value readout, stacked energy / force / stress heads).

Importing the package registers the ``chi`` native model type (the registry imports it to load a checkpoint), as for the other
families.
"""

from nvalchemi_models.models.chi.config import ChiConfig
from nvalchemi_models.models.chi.model import ChiModel
from nvalchemi_models.models.chi.spec import make_spec

__all__ = ("ChiConfig", "ChiModel", "make_spec")
