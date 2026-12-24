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
"""A charged, open-shell system through the domain-decomposed routes (CPU / gloo, tiny gradient model): the 2-rank global step and the epoch step (the large-system
molecular-dynamics path: ``prepare_halo`` / ``predict_gradient``) give the single-rank pipeline's energy and forces at the SAME charge and spin, and the charge and spin
really move the result (negative control)."""

from __future__ import annotations

import dataclasses

import torch
import torch.distributed as dist

from nvalchemi_models.models.chi._backends.cute.domain_decomposition.context import partition_rows
from nvalchemi_models.models.chi._backends.cute.domain_decomposition.step import DomainStep
from tests.models.chi.backends.cute.domain_decomposition._ranks import (
    init_gloo,
    put_by_value,
    run_ranks,
)
from tests.models.chi.backends.cute.domain_decomposition._tiny_pipelines import (
    SPEC,
    N,
    crystal_pipeline,
    crystal_system,
    exact_operand_rounding,
    options,
    single_rank_inputs,
)

CHARGE, SPIN = 1.0, 3.0  # a charged triplet


def _worker(rank, world, rendezvous, queue):
    init_gloo(rank, world, rendezvous)
    with exact_operand_rounding():
        pipe = crystal_pipeline(SPEC)
        pos, cell, z = crystal_system()
        pbc = torch.ones(3, dtype=torch.bool)
        ds = torch.zeros(1, dtype=torch.int64)
        charge, spin = torch.tensor([CHARGE]), torch.tensor([SPIN])
        glob = DomainStep(pipe, rank, world, options=options()).run_gradient(
            pos, cell, pbc, z, ds, charge, spin
        )
        sl = slice(*partition_rows(N, world)[rank : rank + 2])
        p0, zz = pos[sl].contiguous(), z[sl].contiguous()
        epoch_step = DomainStep(pipe, rank, world, options=options().with_static_halo(640, 384))
        E = epoch_step.prepare_halo(p0, zz, N, cell, pbc, ds, skin=1.0)
        epoch = epoch_step.predict_gradient(E, p0, charge=charge, spin=spin)
    put_by_value(
        queue,
        (
            rank,
            glob.energy.double(),
            glob.forces,
            glob.ctx.row0,
            glob.ctx.nr,
            epoch.energy.double(),
            epoch.forces,
        ),
    )
    dist.destroy_process_group()


def _reference(charge: float, spin: float):
    with exact_operand_rounding():
        pipe = crystal_pipeline(SPEC)
        pos, cell, z = crystal_system()
        inputs = single_rank_inputs(pos, cell, z, periodic=True)
        inputs = dataclasses.replace(
            inputs, charge=torch.tensor([charge]), spin=torch.tensor([spin])
        )
        out = pipe.run(inputs, pipe.plan(N, 1, 1, 128, True, dense_dead=True))
        return out.energy.double().clone(), out.forces[0].clone()


def test_charged_open_shell_system_matches_the_single_rank_pipeline_through_the_domain_routes():
    e_ref, f_ref = _reference(CHARGE, SPIN)
    e_neutral, f_neutral = _reference(0.0, 1.0)
    # negative control: charge / spin reach the energy and the forces (a route that dropped them would give these)
    assert float((e_ref - e_neutral).abs().max() / e_ref.abs().max()) > 1e-5
    assert float((f_ref - f_neutral).norm() / f_ref.norm()) > 1e-4
    rows = run_ranks(_worker, 2, timeout=1800)
    f_global = torch.zeros_like(f_ref)
    f_epoch = torch.zeros_like(f_ref)
    for _rank, e_global, forces_global, row0, nr, e_epoch, forces_epoch in rows:
        for e in (e_global, e_epoch):
            assert float((e - e_ref).abs().max() / e_ref.abs().max()) < 1e-6
        f_global[row0 : row0 + nr] = forces_global
        f_epoch[row0 : row0 + nr] = forces_epoch
    for f in (f_global, f_epoch):
        assert float((f - f_ref).norm() / f_ref.norm()) < 1e-5
        assert (
            float((f - f_neutral).norm() / f_ref.norm()) > 1e-4
        )  # and not the closed-shell neutral answer
