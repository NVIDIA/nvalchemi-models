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
"""The head stage at the smallest row counts, planned AND run the way the domain-decomposition steps call it (``packs=1``, ``samples=1``, rows = the owned rows or a
chunk's rows): 16 and 32 rows are below the kernel's floor and take the reference route (finite, bitwise the reference plan's result), 48 and 64 rows take the
kernel (finite, close to the reference). Both precision classes, on the release-shaped random-weight gradient model of the release tests."""

from __future__ import annotations

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA only")

KERNEL_TOL = {
    True: 5e-3,
    False: 5e-2,
}  # high_precision / default: max |kernel - reference| over the energy and the seed, relative to the reference's largest value


def _run(plan, x, sid, z, dsid, head_w, dev):
    from nvalchemi_models.models.chi._backends.cute.output_heads.stage import (
        head_fwd_run,
        head_outputs_alloc,
        make_arena,
    )
    from nvalchemi_models.models.chi._backends.cute.planning.contracts import HeadFwdInputs

    outs = head_outputs_alloc(plan, dev)
    arena = make_arena(plan, dev) if plan.route != "reference" else None
    head_fwd_run(plan, HeadFwdInputs(x, sid, z, dsid), outs, head_w, arena)
    torch.cuda.synchronize()
    return (
        outs.energy.detach().double().flatten().cpu(),
        outs.d_energy_d_h.detach().double().flatten().cpu(),
    )


@pytest.mark.parametrize("high_precision", [True, False], ids=["high_precision", "default"])
@pytest.mark.parametrize("rows", [16, 32, 48, 64])
def test_head_plans_and_runs_at_small_row_counts(rows, high_precision):
    from nvalchemi_models.models.chi._backends.cute.output_heads.stage import head_fwd_plan
    from tests.models.chi.backends.cute.periodic_dense import test_tiles_forces_match_reference as T

    opt, _ref, _names, ds_id = T._runtimes(high_precision)
    print(
        f"HEAD_ROWS_ENV torch {torch.__version__} cuda {torch.version.cuda} gpu {torch.cuda.get_device_name()}",
        flush=True,
    )
    pos, cell, z = T.CELLS["nacl64"]()
    names = sorted(set(opt.model.config.dataset_list))
    T._predict(
        opt, pos, cell, z, names, key=int(pos.shape[0]), ds_id=ds_id
    )  # builds the pipeline and its head weights
    pipe, dev = opt.pipeline, torch.device("cuda")
    d = int(pipe.spec.hidden)

    plan = head_fwd_plan(
        pipe.spec, pipe.precision, pipe.arch, rows=rows, packs=1, samples=1, want_saved=True
    )
    plan_ref = head_fwd_plan(
        pipe.spec, pipe.precision, None, rows=rows, packs=1, samples=1, want_saved=True
    )
    assert plan_ref.route == "reference"
    if rows < 48:
        assert plan.route == "reference", (
            f"{rows} rows are below the kernel floor but the plan routes {plan.route}"
        )
    else:
        assert plan.route != "reference", (
            f"{rows} rows should take the kernel, the plan routes {plan.route}"
        )

    g = torch.Generator(device="cuda").manual_seed(1)
    x = torch.randn(rows, d, device=dev, generator=g)
    sid = torch.zeros(1, rows, dtype=torch.int64, device=dev)
    z = torch.full((1, rows), 8, dtype=torch.int64, device=dev)
    dsid = torch.full((1, 1), ds_id, dtype=torch.int64, device=dev)
    e, h = _run(plan, x, sid, z, dsid, pipe.head_w, dev)  # planned and RUN: no refusal at run time
    e_ref, h_ref = _run(plan_ref, x, sid, z, dsid, pipe.head_w, dev)
    assert torch.isfinite(e).all() and torch.isfinite(h).all()
    if rows < 48:
        assert torch.equal(e, e_ref) and torch.equal(h, h_ref), (
            "the reference route must be bitwise the reference plan's result"
        )
    else:
        scale = max(float(h_ref.abs().max()), float(e_ref.abs().max()), 1e-30)
        err = max(float((e - e_ref).abs().max()), float((h - h_ref).abs().max())) / scale
        print(
            f"HEAD_ROWS rows={rows} {'high_precision' if high_precision else 'default'} sm_{''.join(map(str, torch.cuda.get_device_capability()))} route={plan.route} rel_err_vs_reference={err:.3e}",
            flush=True,
        )
        assert err < KERNEL_TOL[high_precision], err
