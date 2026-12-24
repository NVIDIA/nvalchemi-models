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
"""A system too small for its decomposition (the 128-atom-aligned partition leaves a rank with no owned atoms) is a typed refusal that EVERY rank raises at the same
point, before any collective. Without it, ranks with an empty block raised an ``IndexError`` while the others waited in the descriptor's ``all_gather`` until the
watchdog (256 atoms on 4 ranks)."""

from __future__ import annotations

import pytest
import torch
import torch.distributed as dist

from nvalchemi_models.models.chi._backends.cute.domain_decomposition.context import (
    check_no_empty_rank,
    partition_rows,
)
from nvalchemi_models.models.chi._backends.cute.domain_decomposition.partition import (
    DomainDescriptor,
)
from nvalchemi_models.models.chi._backends.cute.domain_decomposition.refusals import (
    EmptyRankRefused,
)
from nvalchemi_models.models.chi._backends.cute.planning.route_report import Refusal
from tests.models.chi.backends.cute.domain_decomposition._ranks import (
    init_gloo,
    put_by_value,
    run_ranks,
)


@pytest.mark.parametrize(
    ("n", "world", "empty"), [(256, 4, [2, 3]), (129, 3, [2]), (0, 1, [0]), (1, 2, [1])]
)
def test_empty_ranks_are_refused_from_n_and_world_alone(n, world, empty):
    with pytest.raises(EmptyRankRefused) as ei:
        check_no_empty_rank(n, world, "test")
    assert ei.value.code == "empty_rank" and ei.value.fields["empty_ranks"] == empty
    assert isinstance(ei.value, Refusal)
    assert isinstance(ei.value, ValueError)  # the type callers already catch for bad inputs


@pytest.mark.parametrize(("n", "world"), [(257, 3), (385, 4), (1024, 8), (1, 1), (128 * 7 + 1, 8)])
def test_every_rank_owning_atoms_passes(n, world):
    check_no_empty_rank(n, world, "test")
    b = partition_rows(n, world)
    assert all(b[r + 1] > b[r] for r in range(world))


def _worker(rank, world, rendezvous, queue, n):
    from nvalchemi_models.models.chi._backends.cute.domain_decomposition.force_model import (
        migrate_atoms,
    )

    init_gloo(rank, world, rendezvous)
    g = torch.Generator().manual_seed(rank)
    cell = torch.eye(3) * 40.0
    pbc = torch.zeros(3, dtype=torch.bool)
    b = partition_rows(n, world)
    # the rank's share (empty on ranks 2 / 3 at n = 256, world 4)
    pos = torch.rand(b[rank + 1] - b[rank], 3, generator=g) * 20.0
    got = []
    calls = (
        ("from_owned", lambda: DomainDescriptor.from_owned(pos, cell, pbc, n, rank, world)),
        (
            "migrate_atoms",
            lambda: migrate_atoms(
                pos,
                torch.ones(len(pos), dtype=torch.long),
                torch.arange(b[rank], b[rank + 1]),
                cell,
                n,
                world,
            ),
        ),
    )
    for name, call in calls:
        try:
            call()
            got.append(f"{name}:no-raise")
        except EmptyRankRefused:
            got.append(f"{name}:refused")
    dist.barrier()  # every rank is here (no rank stuck in a collective of the refused calls)
    put_by_value(queue, (rank, got))
    dist.destroy_process_group()


def test_world4_tiny_system_is_refused_on_every_rank_without_a_hang():
    rows = run_ranks(_worker, 4, 256, timeout=300)
    assert sorted(rows) == [(r, ["from_owned:refused", "migrate_atoms:refused"]) for r in range(4)]
