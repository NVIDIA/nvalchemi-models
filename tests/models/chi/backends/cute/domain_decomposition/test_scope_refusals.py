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
"""The scope refusals of the domain-decomposed path: what it does not serve is refused loudly, typed, BEFORE touching a collective or a kernel."""

from __future__ import annotations

import dataclasses
from types import SimpleNamespace

import pytest
import torch

from nvalchemi_models.models.chi._backends.cute.attention import list_attention as attention
from nvalchemi_models.models.chi._backends.cute.domain_decomposition.options import (
    DomainDecompositionOptions,
)
from nvalchemi_models.models.chi._backends.cute.domain_decomposition.predict import DomainPredictor
from nvalchemi_models.models.chi._backends.cute.domain_decomposition.refusals import (
    AtomsPerRankRefused,
    ColumnCapacityExceeded,
    DenseAttentionHeadsRequired,
    DenseEmbeddingGroupRefused,
)
from nvalchemi_models.models.chi._backends.cute.domain_decomposition.step import (
    DomainStep,
    check_supported_scope,
)
from nvalchemi_models.models.chi._backends.cute.planning.route_report import Refusal
from tests.models.chi.backends.cute.domain_decomposition._tiny_pipelines import (
    DSPEC,
    SPEC,
    crystal_pipeline,
    crystal_system,
    dense_heads_pipeline,
    options,
)


def _args():
    pos, cell, z = crystal_system()
    return pos, cell, torch.ones(3, dtype=torch.bool), z, torch.zeros(1, dtype=torch.int64)


def _step(pipe, **kw):
    return DomainStep(pipe, 0, 1, options=options(**kw))


def test_live_dense_heads_are_served():
    """Live dense attention heads (molecules, clusters, slabs) are part of the supported scope; a crystal with the dense group masked off reports them dead."""
    pipe = dense_heads_pipeline()
    emb = dict(pipe.embedding_w)
    ds = torch.zeros(1, dtype=torch.int64)
    hm = emb["dataset_head_mask"].clone()
    hm[:] = 1  # the dense group live
    pbc = torch.zeros(3, dtype=torch.bool)
    assert check_supported_scope(pipe.spec, emb, pbc, ds, hm, allow_long_range=True) is True
    hm[:, pipe.spec.group_heads[0] :] = 0  # list heads only
    assert check_supported_scope(pipe.spec, emb, torch.ones(3, dtype=torch.bool), ds, hm) is False


def test_live_dense_embedding_group_is_refused_for_a_crystal():
    pipe = crystal_pipeline()
    emb = dict(pipe.embedding_w)
    gm = emb["dataset_embed_group_mask"].clone()
    gm[..., 1:] = 1  # molecules / slabs: the long-range embedding group is live
    pipe.embedding_w = {**emb, "dataset_embed_group_mask": gm}
    with pytest.raises(DenseEmbeddingGroupRefused, match="dense embedding group") as ei:
        _step(pipe).run(*_args())
    assert ei.value.code == "dense_embedding_group" and isinstance(ei.value, NotImplementedError)


@pytest.mark.parametrize("pbc", [(False, False, False), (True, True, False)])
def test_non_periodic_and_slab_cells_without_dense_heads_are_refused(pbc):
    pipe = crystal_pipeline()
    pos, cell, _, z, ds = _args()
    with pytest.raises(
        DenseAttentionHeadsRequired, match="non-periodic or partially periodic"
    ) as ei:
        _step(pipe).run(pos, cell, torch.tensor(pbc), z, ds)
    assert ei.value.code == "dense_heads_required"
    assert isinstance(ei.value, Refusal) and isinstance(ei.value, NotImplementedError)


def test_stress_request_without_a_stress_output_is_refused():
    pipe = crystal_pipeline(SPEC)
    pipe.spec = dataclasses.replace(
        pipe.spec, with_stress=False
    )  # a gradient spec without a stress output
    with pytest.raises(NotImplementedError, match="stress requested"):
        _step(pipe).run_gradient(*_args(), want_stress=True)


def test_direct_pipeline_is_refused_by_run_gradient():
    with pytest.raises(ValueError, match="gradient head"):
        _step(crystal_pipeline(DSPEC)).run_gradient(*_args())


def test_dense_column_count_past_the_bound_is_refused_on_every_rank():
    """The step refuses a rank past ``list_cols_limit`` (the one source of the bound: dense-live reach forwards capped, list-only unlimited, a backward at its validated
    count) BEFORE any launch, with the all-reduced count (here world 1)."""

    def fake(precision):
        return SimpleNamespace(
            pipe=SimpleNamespace(precision=SimpleNamespace(value=precision), device="cpu"),
            world=1,
            group=None,
        )

    check = DomainStep._agree_columns
    cap = attention.LIST_ATTN_FWD_REACH_DENSE_MAX_COLS
    for precision in ("default", "high_precision"):
        with pytest.raises(ColumnCapacityExceeded, match="attention columns"):
            check(fake(precision), cap + 1, True)
        check(fake(precision), cap, True)  # at the bound: allowed
        check(
            fake(precision), cap + 1, False
        )  # list heads only: no forward limit (validated far beyond)
    backward = attention.list_cols_limit("six_term", True, False)
    with pytest.raises(ColumnCapacityExceeded, match="forward \\+ backward"):
        check(
            fake("high_precision"), backward + 1, False, will_backward=True
        )  # the gradient step: the backward's validated count


def _predictor(world, pipe=None):
    runtime = SimpleNamespace(pipeline=pipe or crystal_pipeline())
    return DomainPredictor(runtime, DomainDecompositionOptions(), 0, world)


def test_predictor_scope_refusals():
    """``DomainPredictor.check_scope``: the refusals of the front end, raised before any launch (a gradient head above ``max_atoms_per_rank_gradient`` owned atoms per rank, a
    non-periodic cell without dense heads)."""
    cap = DomainDecompositionOptions().max_atoms_per_rank_gradient
    ds = torch.zeros(1, dtype=torch.int64)
    periodic = torch.ones(3, dtype=torch.bool)
    direct = _predictor(4)
    direct.check_scope(10**9, periodic, ds)  # direct heads: no owned-atom cap here
    assert direct.owned_atoms_per_rank(1000) == 256
    with pytest.raises(DenseAttentionHeadsRequired):
        direct.check_scope(
            512, torch.zeros(3, dtype=torch.bool), ds
        )  # non-periodic, dense heads off
    gradient = _predictor(2, crystal_pipeline(SPEC))
    gradient.check_scope(2 * cap, periodic, ds)
    with pytest.raises(AtomsPerRankRefused, match="owned atoms per rank") as ei:
        gradient.check_scope(2 * cap + 128, periodic, ds)
    assert ei.value.code == "atoms_per_rank_limit" and ei.value.fields["ranks_needed"] == 3
    assert isinstance(ei.value, Refusal) and isinstance(ei.value, NotImplementedError)
