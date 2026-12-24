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
"""The domain step's lattice wrap: one-shot steps wrap an internal copy of the positions; an EPOCH holds its lattice shift ``n`` fixed from ``prepare_halo`` until the next
re-halo (the epoch's neighbor lists are reused, so no atom may jump by a lattice vector between steps). CPU / gloo, 2 ranks, the periodic crystal of the tiny pipelines."""

from __future__ import annotations

import pickle

import numpy as np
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
)


def _one_ulp(x, generator):
    """``x`` moved by one ulp in a random direction (the input sensitivity of a frame)."""
    sign = torch.where(torch.rand(x.shape, generator=generator) < 0.5, -torch.inf, torch.inf)
    return torch.from_numpy(np.nextafter(x.numpy(), sign.numpy())).contiguous()


def _worker(rank, world, rendezvous, queue):
    init_gloo(rank, world, rendezvous)
    with exact_operand_rounding():
        pos, cell, z = crystal_system()
        pbc = torch.ones(3, dtype=torch.bool)
        ds = torch.zeros(1, dtype=torch.int64)
        pipe = crystal_pipeline(SPEC)
        sl = slice(*partition_rows(N, world)[rank : rank + 2])
        p0, zz = pos[sl].contiguous(), z[sl].contiguous()
        one_shot = DomainStep(pipe, rank, world, options=options())
        res = {}
        base = one_shot.run_gradient_local(p0, zz, N, cell, pbc, ds)
        res["base"] = (base.energy.double(), base.forces.clone())
        g = torch.Generator().manual_seed(3 + rank)
        c64 = cell.double()
        # every atom moved by its own lattice vector, up to n_cells cells away; compared with the SAME fp32 input translated back (exact, fp64)
        for n_cells in (1, 10):
            k = torch.randint(-n_cells, n_cells + 1, p0.shape, generator=g).double()
            far = (p0.double() + k @ c64).float().contiguous()
            home = (
                (far.double() - torch.floor(far.double() @ torch.linalg.inv(c64)) @ c64)
                .float()
                .contiguous()
            )
            keep = far.clone()
            f = []
            for x in (far, home, _one_ulp(home, g)):
                out = one_shot.run_gradient_local(x, zz, N, cell, pbc, ds)
                f.append((out.energy.double(), out.forces.detach().double().clone()))
            res[f"far{n_cells}"] = (f, bool(torch.equal(far, keep)))
        # an epoch: atoms cross the cell face (x < 0) between prepare_halo and a step; the lists are reused, the fixed lattice shift keeps the step equal to a fresh build
        epoch_step = DomainStep(pipe, rank, world, options=options().with_static_halo(N, N))
        E = epoch_step.prepare_halo(p0, zz, N, cell, pbc, ds, skin=3.0)
        moved = (
            p0 + torch.tensor([-1.3, 0.0, 0.0])
        ).contiguous()  # |dx| = 1.3 < skin / 2: no re-halo; atoms with x < 1.3 now have x < 0
        res["crossed"] = int((moved[:, 0] < 0).sum())
        a = one_shot.run_gradient_local(moved, zz, N, cell, pbc, ds)
        b = epoch_step.predict_gradient(E, moved)
        u = one_shot.run_gradient_local(
            _one_ulp(moved, g), zz, N, cell, pbc, ds
        )  # the 1-ulp input sensitivity of this frame
        res["epoch"] = (
            a.energy.double(), a.forces.clone(), b.energy.double(), b.forces.clone(), getattr(E, "rehalos", 0), u.forces.clone(),
        )  # fmt: skip
        far_e = (
            (
                moved.double()
                + torch.tensor([50.0, -50.0, 50.0], dtype=torch.float64) * torch.diag(cell).double()
            )
            .float()
            .contiguous()
        )
        # the same epoch, the atoms 50 cells away: an epoch holds n, so this is a (large) drift and re-selects the halo
        c = epoch_step.predict_gradient(E, far_e)
        d = one_shot.run_gradient_local(
            far_e, zz, N, cell, pbc, ds
        )  # the same far input, one-shot (wraps it afresh)
        uf = one_shot.run_gradient_local(_one_ulp(far_e, g), zz, N, cell, pbc, ds)
        res["epoch_far"] = (
            c.energy.double(), c.forces.clone(), getattr(E, "rehalos", 0), d.energy.double(), d.forces.clone(), uf.forces.clone(),
        )  # fmt: skip
    # by value (pickle bytes), not torch's fd-shared storages: the worker exits right after the put
    put_by_value(queue, (rank, pickle.dumps(res)))
    dist.destroy_process_group()


def _forces_close(got, ref, ulp):
    """The precision bar: rms dF < 5e-5, or <= 0.25 x the 1-ulp input sensitivity of the same frame (a fixed 1e-5 relative bar failed at 2e-5 on one CPU queue)."""
    rms = float(((got - ref) ** 2).mean().sqrt())
    sens = float(((ulp - ref) ** 2).mean().sqrt())
    assert rms < 5e-5 or rms <= 0.25 * sens, (rms, sens)


def test_domain_step_wraps_one_shot_and_holds_the_epoch_shift():
    results = run_ranks(_worker, 2, timeout=1800)
    rows = sorted(((r, pickle.loads(b)) for r, b in results), key=lambda r: r[0])  # noqa: S301  data this test queued
    assert sum(res["crossed"] for _r, res in rows) > 0  # the test moves atoms across the cell face
    for _rank, res in rows:
        for tag in ("far1", "far10"):
            (far, home, ulp), untouched = res[tag]
            assert untouched  # the caller's positions are not moved
            rms = float(((far[1] - home[1]) ** 2).mean().sqrt())
            sens = float(((ulp[1] - home[1]) ** 2).mean().sqrt())
            # the precision bar: rms < 5e-5, or <= 0.25 x the 1-ulp input sensitivity (an unwrapped step gave 0.46 eV/A max, ~1e-2 rms, already at one cell)
            assert rms < 5e-5 or rms <= 0.25 * sens, (tag, rms, sens)
            assert (
                float((far[0] - home[0]).abs().max() / home[0].abs().max()) < 1e-4
            )  # the energy: the class bar
        ea, fa, eb, fb, rehalos, fu = res["epoch"]
        assert rehalos == 0
        assert float((ea - eb).abs().max() / ea.abs().max()) < 1e-4
        _forces_close(fb, fa, fu)
        ec, fc, rehalos_far, ed, fd, fuf = res["epoch_far"]
        assert (
            rehalos_far == 1
        )  # 50 cells away = beyond skin / 2: the epoch is rebuilt (n recomputed) and serves the same input as a one-shot step does
        assert float((ec - ed).abs().max() / ed.abs().max()) < 1e-4
        _forces_close(fc, fd, fuf)
