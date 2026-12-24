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
"""The row-chunked gradient step warns ONCE (never raises) when the owned atoms are not spatially ordered: one chunk's column window then spans ~all of the rank's columns (dense
attention cost ~N^2). A shuffled system triggers it, the Morton-ordered one does not."""

from __future__ import annotations

import logging

import torch

from nvalchemi_models.models.chi._backends.cute.domain_decomposition import (
    chunked_gradient as chunked_module,
)
from nvalchemi_models.models.chi._backends.cute.domain_decomposition.step import DomainStep
from nvalchemi_models.models.chi._geometry.tiles.boxes import morton_perm
from tests.models.chi.backends.cute.domain_decomposition._tiny_pipelines import (
    SPEC,
    A,
    crystal_pipeline,
    exact_operand_rounding,
    options,
)

_WARN_IF_UNORDERED = chunked_module.warn_if_unordered  # the real function, before any spy


def test_warn_if_unordered_condition_and_once(caplog, monkeypatch):
    monkeypatch.setattr(chunked_module, "_UNORDERED_WARNED", False)
    with caplog.at_level(logging.WARNING, logger=chunked_module.__name__):
        assert not chunked_module.warn_if_unordered(
            900, 1000, 4 * 128, 128
        )  # nr = 4 chunks: not above the 4-chunk bar
        assert not chunked_module.warn_if_unordered(500, 1000, 10 * 128, 128)  # compact window
        assert chunked_module.warn_if_unordered(950, 1000, 10 * 128, 128)
        assert chunked_module.warn_if_unordered(990, 1000, 10 * 128, 128)  # still true, logged once
    assert sum("not spatially ordered" in r.message for r in caplog.records) == 1


def _long_system():
    """An elongated periodic lattice (40 x 4 x 4 cells of A = 2.2 A, 640 atoms = 5 chunks, the fewest the warning's more-than-4-chunks bar admits, ~88 x 9 x 9 A): a 128-atom chunk of
    the Morton-ordered atoms is a slab, its window a fraction of the columns. (The stock 8 x 8 x 8 fixture is so small that every window is the whole system.)"""
    n = 640
    g = torch.Generator().manual_seed(0)
    ix = torch.stack(
        torch.meshgrid(torch.arange(40), torch.arange(4), torch.arange(4), indexing="ij"), -1
    ).reshape(-1, 3)
    pos = (ix.float() + 0.5) * A + 0.2 * (torch.rand(n, 3, generator=g) - 0.5)
    pos = pos[morton_perm(pos, 2.0)].contiguous()
    cell = torch.diag(torch.tensor([40 * A, 4 * A, 4 * A]))
    z = torch.randint(1, 8, (n,), generator=g)
    return pos, cell, z


def _run(pos, cell, z, monkeypatch):
    """One chunked gradient step; every ``warn_if_unordered`` call as ``(window, columns, warned)``."""
    seen = []

    def spy(window, cols, nr, chunk):
        warned = _WARN_IF_UNORDERED(window, cols, nr, chunk)
        seen.append((int(window), int(cols), warned))
        return warned

    monkeypatch.setattr(chunked_module, "warn_if_unordered", spy)
    with exact_operand_rounding():
        step = DomainStep(
            crystal_pipeline(SPEC),
            0,
            1,
            options=options(gradient_row_chunk_size=128, gradient_activations="recompute"),
        )
        out = step.run_gradient_local(
            pos,
            z,
            int(pos.shape[0]),
            cell,
            torch.ones(3, dtype=torch.bool),
            torch.zeros(1, dtype=torch.int64),
        )
    assert torch.isfinite(out.forces).all()
    return seen


def test_ordered_system_does_not_warn_and_a_shuffled_one_does(monkeypatch):
    pos, cell, z = _long_system()  # Morton-ordered
    monkeypatch.setattr(chunked_module, "_UNORDERED_WARNED", False)
    ordered = _run(pos, cell, z, monkeypatch)
    perm = torch.randperm(pos.shape[0], generator=torch.Generator().manual_seed(1))
    monkeypatch.setattr(chunked_module, "_UNORDERED_WARNED", False)
    shuffled = _run(pos[perm].contiguous(), cell, z[perm].contiguous(), monkeypatch)
    assert ordered and shuffled
    assert not any(warned for _, _, warned in ordered), ordered
    assert any(warned for _, _, warned in shuffled), shuffled
