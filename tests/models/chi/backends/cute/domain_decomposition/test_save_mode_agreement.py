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
"""The gradient step's save mode is agreed over the ranks.

Each rank plans its layer session alone, and the saved-state need depends on the rank's own halo columns: with four ranks at 131,072 atoms one rank fit its
budget while the other three raised ``MemoryBudgetExceeded``, so one rank entered the exchange and the others left the call. ``DomainStep._agree_save``
resolves the mode once from the MAX need over the ranks with ``resolve_save`` (the layer planner's own rule): the same mode on every rank, or the same
typed refusal. CPU only: the all-reduce is replaced by the MAX over fake per-rank needs. The layer rule itself and the per-bucket memo of the needs are
pinned in ``backends/cute/planning/test_periodic_dense_step.py``."""

from __future__ import annotations

from types import SimpleNamespace

import torch

from nvalchemi_models.models.chi._backends.cute.domain_decomposition import (
    step as step_module,  # noqa: E402
)
from nvalchemi_models.models.chi._backends.cute.layers.stage import SaveNeeds  # noqa: E402
from nvalchemi_models.models.chi._backends.cute.planning import MemoryBudgetExceeded  # noqa: E402

DomainStep = step_module.DomainStep
GIB = 2**30


def _needs(full_gib, rc_gib=40.0, budget_gib=138.31):
    return SaveNeeds(
        full=int(full_gib * GIB),
        recompute=int(rc_gib * GIB),
        budget=int(budget_gib * GIB),
        set_bytes=1,
    )


def _ranks(fulls, asked, monkeypatch, budget_gib=138.31):
    """Run ``_agree_save`` as each of len(fulls) ranks; the all-reduce returns the element-wise MAX over the ranks' tensors."""
    world = len(fulls)
    tensors = [
        torch.tensor(
            [float(f * GIB), float(40 * GIB), -float(int(budget_gib * GIB))], dtype=torch.float64
        )
        for f in fulls
    ]
    mx = torch.stack(tensors).max(0).values

    def all_reduce(t, op=None, group=None):
        t.copy_(mx)

    monkeypatch.setattr(step_module.dist, "all_reduce", all_reduce)
    out = []
    for r, f in enumerate(fulls):
        step = SimpleNamespace(
            grad_save=asked,
            world=world,
            group=None,
            rank=r,
            grad_full_layers=0,
            pipe=SimpleNamespace(device=torch.device("cpu")),
        )
        step._save_needs = lambda bucket, f=f: _needs(f, budget_gib=budget_gib)
        try:
            out.append(DomainStep._agree_save(step, {"rows": 32768, "cols": r}))
        except MemoryBudgetExceeded:
            out.append("refused")
    return out


def test_a_straddling_save_need_resolves_the_same_on_every_rank(monkeypatch):
    fulls = [
        136.16,
        153.44,
        180.28,
        144.35,
    ]  # four ranks of a 131k-atom system on a 138.31 GiB budget: rank 0 fits, ranks 1-3 do not
    assert (
        _ranks(fulls, "full", monkeypatch) == ["refused"] * 4
    )  # the agreed refusal (not: rank 0 runs, ranks 1-3 refuse, the exchange hangs)
    assert _ranks(fulls, "auto", monkeypatch) == ["recompute"] * 4  # recompute everywhere


def test_all_ranks_fit_keeps_full(monkeypatch):
    assert _ranks([60.0, 70.0, 65.0, 61.0], "full", monkeypatch) == ["full"] * 4
    assert _ranks([60.0, 70.0, 65.0, 61.0], "auto", monkeypatch) == ["full"] * 4


def test_world_one_needs_no_collective(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("world 1 must not all-reduce")

    monkeypatch.setattr(step_module.dist, "all_reduce", boom)
    step = SimpleNamespace(
        grad_save="full",
        world=1,
        group=None,
        grad_full_layers=0,
        pipe=SimpleNamespace(device=torch.device("cpu")),
    )
    step._save_needs = lambda bucket: _needs(100)
    assert DomainStep._agree_save(step, {"rows": 1024}) == "full"
    step._save_needs = lambda bucket: (_ for _ in ()).throw(AssertionError("memoised"))
    assert DomainStep._agree_save(step, {"rows": 1024}) == "full"
