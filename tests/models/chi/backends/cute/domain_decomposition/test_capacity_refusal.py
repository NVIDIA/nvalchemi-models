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
"""The capacity refusal of ``DomainStep._agree_budget``: a decomposition that does not fit a kernel bound, the device memory or the host's pinned memory is refused up front, on
every rank alike, naming the bound and the remedy. The sizes are faked on CPU / gloo (no model run)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist

from nvalchemi_models.models.chi._backends.cute.domain_decomposition.capacity import (
    CapacityLimits,
    pinned_gib_per_rank,
    predict_gpu_peak_gib,
)
from nvalchemi_models.models.chi._backends.cute.domain_decomposition.refusals import (
    ColumnCapacityExceeded,
    MemoryBudgetRefused,
)
from nvalchemi_models.models.chi._backends.cute.domain_decomposition.step import DomainStep
from nvalchemi_models.models.chi._backends.cute.planning import route_report
from tests.models.chi.backends.cute.domain_decomposition._ranks import (
    init_gloo,
    put_by_value,
    run_ranks,
)
from tests.models.chi.backends.cute.domain_decomposition._tiny_pipelines import (
    SPEC,
    crystal_pipeline,
    options,
)

# the 1.0e9-atom run's worst rank (72 ranks): 19.83 M key columns, 13 889 024 owned atoms
SPEC_1B = SimpleNamespace(head_kind="gradient", hidden=768, layers=6)
N_C_1B, NR_1B = 19_830_000, 13_889_024


def _step(rank=0, world=1, limits=None, spec=SPEC_1B, row_chunk_size=65536):
    """A step whose pipeline is a stub (the budget check reads only ``spec`` / ``device`` / ``precision``), in the calibrated gradient configuration: owned inputs offloaded to
    pinned host memory, every second layer's input kept, 65536-atom layer chunks."""
    step = DomainStep(
        crystal_pipeline(SPEC),
        rank,
        world,
        options=options(
            gradient_row_chunk_size=row_chunk_size,
            gradient_checkpoint_every_layers=2,
            gradient_inputs_owned_only=True,
            gradient_inputs_on_host=True,
        ),
    )
    step.pipe = SimpleNamespace(
        spec=spec, device=torch.device("cpu"), precision=SimpleNamespace(value="high_precision")
    )
    step._capacity_limits = CapacityLimits() if limits is None else limits
    return step


def test_prediction_reproduces_the_fitted_points():
    alloc, need = predict_gpu_peak_gib(
        SPEC_1B, N_C_1B, row_chunk_size=65536, ckpt_every=2, owned_inputs=True, offload=True
    )
    assert alloc == pytest.approx(207.8, abs=1.5) and need == pytest.approx(alloc + 3.0)
    alloc64, _ = predict_gpu_peak_gib(
        SPEC_1B, 21_800_000, row_chunk_size=65536, ckpt_every=2, owned_inputs=True, offload=True
    )
    assert alloc64 == pytest.approx(226.2, abs=1.5)  # a fitted point: 64 ranks on 1.0e9 atoms
    alloc_small, _ = predict_gpu_peak_gib(
        SPEC_1B, 1_484_269, row_chunk_size=65536, ckpt_every=2, owned_inputs=True, offload=True
    )
    assert alloc_small == pytest.approx(
        41.65, abs=1.5
    )  # the one-node leg (4M atoms), a measured peak
    assert pinned_gib_per_rank(SPEC_1B, NR_1B, 2, True) == pytest.approx(119.2, abs=0.5)
    assert pinned_gib_per_rank(SPEC_1B, NR_1B, 2, False) == 0.0


@pytest.mark.parametrize(
    "kw",
    [{"row_chunk_size": 32768}, {"ckpt_every": 0}, {"owned_inputs": False}, {"offload": False}],
)
def test_no_gpu_prediction_outside_the_calibrated_stack(kw):
    base = {"row_chunk_size": 65536, "ckpt_every": 2, "owned_inputs": True, "offload": True}
    assert predict_gpu_peak_gib(SPEC_1B, N_C_1B, **{**base, **kw}) is None
    direct = SimpleNamespace(head_kind="direct", hidden=768, layers=6)
    assert predict_gpu_peak_gib(direct, N_C_1B, **base) is None


def test_gpu_memory_refusal_names_the_bound_and_the_remedy():
    step = _step(
        limits=CapacityLimits(device_gib=200.0)
    )  # a 200 GiB device against the 211 GiB need
    with pytest.raises(MemoryBudgetRefused) as ei:
        step._agree_budget(N_C_1B - NR_1B - 1, 0, NR_1B)
    e = ei.value
    assert (
        e.bound == "gpu_memory"
        and e.need == pytest.approx(210.8, abs=2.0)
        and e.limit == pytest.approx(196.0)
    )
    assert "more ranks" in str(e) and "predicted need" in str(e)


@pytest.mark.parametrize(
    ("ranks", "ratio", "cap"),
    [(72, 1.4279, None), (64, 1.4048, None), (64, 1.4048, 239.0)],
    ids=["72", "64", "64-cap239"],
)
def test_the_1b_shapes_are_admitted(ranks, ratio, cap):
    """The 1.0e9-atom run on 72 ranks and on 64 ranks (also under a 239 GiB cap) fits a 288 GiB device: no false refusal."""
    nr = -(-1_000_001_280 // ranks // 128) * 128
    n_c = int(ratio * nr)
    _step(limits=CapacityLimits(device_gib=288.0, cap_gib=cap))._agree_budget(n_c - nr - 1, 0, nr)


def test_an_explicit_cap_is_the_tighter_limit():
    nr = -(-1_000_001_280 // 64 // 128) * 128
    step = _step(
        limits=CapacityLimits(device_gib=288.0, cap_gib=220.0)
    )  # the 64-rank need is ~229 GiB
    with pytest.raises(MemoryBudgetRefused) as ei:
        step._agree_budget(int(1.4048 * nr) - nr - 1, 0, nr)
    assert ei.value.limit == 220.0 and "explicit cap" in str(ei.value)


def test_a_chunked_step_does_not_check_rank_wide_columns():
    """The 1B run carries 19.8 M key columns per rank but its kernels see 65536-atom chunk windows: no column refusal at prepare."""
    _step(limits=CapacityLimits())._agree_budget(2**25, 0, NR_1B)


def test_a_288_gib_device_holds_the_1b_run():
    _step(limits=CapacityLimits(device_gib=288.0))._agree_budget(N_C_1B - NR_1B - 1, 0, NR_1B)


def test_column_bound_is_a_capacity_refusal():
    step = _step(
        limits=CapacityLimits(), row_chunk_size=0
    )  # unchunked: the whole rank's columns meet the kernels
    with pytest.raises(ColumnCapacityExceeded) as ei:
        step._agree_budget(
            2**25, 0, 4096
        )  # 33.6 M key columns, past every validated attention bound
    assert ei.value.code == "column_capacity" and ei.value.fields["bound"] == "columns"


def test_host_budget_counts_rss_plus_pinned_once():
    step = _step(
        limits=CapacityLimits(host_limit_gib=100.0, ranks_per_node=4)
    )  # pinned alone is 4 x 119 GiB
    with pytest.raises(MemoryBudgetRefused) as ei:
        step._agree_budget(1000, 1000, NR_1B)
    assert (
        ei.value.bound == "host_memory"
        and ei.value.need > 4 * 119.0
        and "pinned offload" in str(ei.value)
    )
    step._agree_budget(
        1000, 1000, NR_1B
    )  # checked once per step object: later RSS already holds the pinned buffers


def test_host_budget_counts_the_ranks_that_run_not_the_node_default(monkeypatch):
    """One rank on the node pins its own offload once: ``ranks_per_node`` (default 4) is capped at the world size."""
    from nvalchemi_models.models.chi._backends.cute.domain_decomposition import step as step_module

    monkeypatch.setattr(
        step_module,
        "auto_limits",
        lambda device, options: CapacityLimits(
            host_limit_gib=200.0, ranks_per_node=options.ranks_per_node
        ),
    )
    step = _step()  # world 1; pinned alone is 119 GiB: over 200 GiB only if counted four times
    step._capacity_limits = None
    step._agree_budget(1000, 1000, NR_1B)
    assert step._capacity_limits.ranks_per_node == 1


def test_refusal_is_recorded_in_the_route_report():
    step = _step(limits=CapacityLimits(device_gib=200.0))
    n0 = len(route_report.REFUSALS)
    with pytest.raises(MemoryBudgetRefused) as ei, step.route_report.active():
        step._agree_budget(N_C_1B - NR_1B - 1, 0, NR_1B)
    assert isinstance(ei.value, route_report.Refusal) and ei.value.code == "memory_budget"
    recorded = route_report.REFUSALS[n0:]
    assert (
        len(recorded) == 1
        and recorded[0]["code"] == "memory_budget"
        and recorded[0]["bound"] == "gpu_memory"
    )
    assert (
        step.route_report.refusals == recorded
        and step.route_report.summary()["refusals"] == recorded
    )
    assert step.route_report.fallback_reasons == {}  # a refusal is not a fallback


def _worker(rank, world, rendezvous, queue):
    init_gloo(rank, world, rendezvous)
    step = _step(rank, world, CapacityLimits(device_gib=200.0))
    below = N_C_1B - NR_1B - 1 if rank == 1 else 10  # ONE rank's halo is too large for the device
    try:
        step._agree_budget(below, 0, NR_1B)
        put_by_value(queue, (rank, "no-raise", None))
    except MemoryBudgetRefused as e:
        put_by_value(queue, (rank, e.bound, round(e.need, 1)))
    dist.destroy_process_group()


def test_one_ranks_oversized_halo_refuses_on_every_rank():
    rows = sorted(run_ranks(_worker, 2, timeout=300))
    assert [r[1] for r in rows] == ["gpu_memory", "gpu_memory"], rows
    assert rows[0][2] == rows[1][2]
