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
"""The public domain-decomposition module exports, by their final names, what a caller of the large-system path needs (CPU, imports only)."""

from __future__ import annotations

import importlib

import pytest

from nvalchemi_models.models.chi import domain_decomposition as public
from nvalchemi_models.models.chi._backends.cute.domain_decomposition import refusals
from nvalchemi_models.models.chi._backends.cute.planning.route_report import Refusal

REFUSALS = (
    "ArchitectureRefused",
    "AtomsPerRankRefused",
    "DenseEmbeddingGroupRefused",
    "EmptyRankRefused",
    "MemoryBudgetRefused",
    "StressRefused",
)


def test_all_names_resolve_and_are_the_private_objects() -> None:
    assert isinstance(public.__all__, tuple)
    for name in public.__all__:
        assert hasattr(public, name), name
    for name in (*REFUSALS, "HaloCapacityExceeded"):
        assert getattr(public, name) is getattr(refusals, name)


@pytest.mark.parametrize("name", REFUSALS)
def test_typed_refusals_carry_the_route_report_code(name: str) -> None:
    assert issubclass(getattr(public, name), Refusal)


def test_entry_points_are_exported() -> None:
    for name in (
        "DomainDecompositionOptions",
        "DomainPredictor",
        "DomainForceModel",
        "DomainStep",
        "load_domain_predictor",
    ):
        assert name in public.__all__
    assert importlib.import_module("nvalchemi_models.models.chi.domain_decomposition") is public
