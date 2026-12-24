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
"""The scope check of the domain-decomposed predict front end (``DomainPredictor.check_scope``): host-only, no collective, so every rank refuses alike; each refusal is typed with a stable code."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from nvalchemi_models.models.chi._backends.cute.domain_decomposition.predict import (
    DomainPredictor,  # noqa: E402
)
from nvalchemi_models.models.chi._backends.cute.domain_decomposition.refusals import (  # noqa: E402
    AtomsPerRankRefused,
    DenseAttentionHeadsRequired,
)
from tests.models.chi.backends.cute.domain_decomposition._tiny_pipelines import (
    DSPEC,
    SPEC,
    N,
    crystal_pipeline,
    options,
)  # noqa: E402

PERIODIC = torch.ones(3, dtype=torch.bool)
FREE = torch.zeros(3, dtype=torch.bool)
DATASET = torch.zeros(1, dtype=torch.int64)


def _predictor(spec, world=2, **kw):
    return DomainPredictor(
        SimpleNamespace(pipeline=crystal_pipeline(spec)), options(**kw), rank=0, world=world
    )


def test_owned_atoms_per_rank_is_the_largest_block_of_128_atom_tiles():
    assert _predictor(DSPEC, world=2).owned_atoms_per_rank(1024) == 512
    assert _predictor(DSPEC, world=3).owned_atoms_per_rank(1024) == 384


def test_gradient_step_above_the_owned_atoms_cap_is_a_typed_refusal():
    pred = _predictor(SPEC, max_atoms_per_rank_gradient=128)
    with pytest.raises(AtomsPerRankRefused) as ei:
        pred.check_scope(N, PERIODIC, DATASET)
    assert ei.value.code == "atoms_per_rank_limit" and isinstance(ei.value, NotImplementedError)
    _predictor(SPEC).check_scope(
        N, PERIODIC, DATASET
    )  # the default cap holds the owned atoms of the 512-atom system
    _predictor(DSPEC, max_atoms_per_rank_gradient=128).check_scope(
        N, PERIODIC, DATASET
    )  # direct heads have no such bound


def test_a_non_periodic_cell_without_live_dense_heads_is_a_typed_refusal():
    with pytest.raises(DenseAttentionHeadsRequired) as ei:
        _predictor(DSPEC).check_scope(N, FREE, DATASET)
    assert ei.value.code == "dense_heads_required"
