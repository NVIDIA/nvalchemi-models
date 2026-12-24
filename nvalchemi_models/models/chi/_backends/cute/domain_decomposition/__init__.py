# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Domain-decomposed inference: one system split over the ranks of a process group, every rank holding its owned atoms and a spatial halo.

This package module exports the decomposition's data model (options, refusals, capacity budgets, ownership and halo descriptors); the step, the geometry and
the chunked gradient are imported from their own modules.
"""

from __future__ import annotations

from .capacity import CapacityLimits, auto_limits
from .context import DomainContext, RankColumns
from .options import DomainDecompositionOptions
from .partition import DomainDescriptor, LocalHalo
from .refusals import (
    ArchitectureRefused,
    AtomsPerRankRefused,
    DenseAttentionHeadsRequired,
    DenseEmbeddingGroupRefused,
    EmptyRankRefused,
    HaloCapacityExceeded,
    MemoryBudgetRefused,
)

__all__ = [
    "CapacityLimits",
    "MemoryBudgetRefused",
    "DenseAttentionHeadsRequired",
    "DenseEmbeddingGroupRefused",
    "ArchitectureRefused",
    "DomainContext",
    "DomainDecompositionOptions",
    "DomainDescriptor",
    "EmptyRankRefused",
    "LocalHalo",
    "AtomsPerRankRefused",
    "RankColumns",
    "HaloCapacityExceeded",
    "auto_limits",
]
