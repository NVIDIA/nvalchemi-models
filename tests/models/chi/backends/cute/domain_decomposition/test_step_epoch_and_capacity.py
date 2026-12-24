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
"""The static key-column layout, the decomposition epoch and the capacity agreement of ``DomainStep`` on CPU / gloo: the static layout and the epoch steps equal the dynamic step, an atom past half the skin re-selects the halo, a
per-step caller keeps one layer session, and an oversized halo or list raises on every rank alike."""

from __future__ import annotations

import gc
import weakref

import torch

from nvalchemi_models.models.chi._backends.cute.domain_decomposition.context import (  # noqa: E402
    DomainContext,
    partition_rows,
)
from nvalchemi_models.models.chi._backends.cute.domain_decomposition.refusals import (
    HaloCapacityExceeded,  # noqa: E402
)
from nvalchemi_models.models.chi._backends.cute.domain_decomposition.step import (  # noqa: E402
    EPOCH_LIST_MARGIN,
    DomainStep,
)
from nvalchemi_models.models.chi._backends.cute.periodic_dense.step import (
    ListCapacityExceeded,  # noqa: E402
)
from nvalchemi_models.models.chi._layers.attention import (
    list_attention as list_attention_module,  # noqa: E402
)
from tests.models.chi.backends.cute.domain_decomposition._ranks import (  # noqa: E402
    init_gloo,
    put_by_value,
    run_ranks,
)
from tests.models.chi.backends.cute.domain_decomposition._tiny_pipelines import (  # noqa: E402
    DSPEC,
    SPEC,
    N,
    crystal_pipeline,
    crystal_system,
    options,
)

PERIODIC = torch.ones(3, dtype=torch.bool)
DATASET = torch.zeros(1, dtype=torch.int64)
STATIC = {"halo_capacity_lower": 640, "halo_capacity_upper": 384}


def _owned(world, rank):
    pos, cell, z = crystal_system()
    lo, hi = partition_rows(N, world)[rank : rank + 2]
    return pos[lo:hi].contiguous(), z[lo:hi].contiguous(), cell


# ---------------------------------------------------------------------------------------------------------------------
# the static layout
# ---------------------------------------------------------------------------------------------------------------------
def _static_worker(rank, world, rendezvous, queue, chunks):
    init_gloo(rank, world, rendezvous)
    list_attention_module.set_operand_rounding(False)
    p0, zz, cell = _owned(world, rank)
    args = (p0, zz, N, cell, PERIODIC, DATASET)
    res = {}
    for chunk in chunks:
        for kind, spec in (("direct", DSPEC), ("gradient", SPEC)):
            pipe = crystal_pipeline(spec)
            for tag, kw in (("dynamic", {}), ("static", STATIC)):
                step = DomainStep(pipe, rank, world, options=options(row_chunk_size=chunk, **kw))
                out = (
                    step.run_gradient_local(*args) if kind == "gradient" else step.run_local(*args)
                )
                res[(chunk, kind, tag)] = (out.energy.double(), out.forces.clone(), int(out.n_halo))
    put_by_value(queue, res)


def test_static_capacity_layout_matches_the_dynamic_layout():
    """With ``halo_capacity_lower`` / ``halo_capacity_upper`` the key-column layout and every array shape are fixed (dead slack columns, a fixed-shape point-to-point exchange), and the step (direct forward AND gradient, one-shot and
    row-chunked) is unchanged: energy and forces equal the dynamic-layout step."""
    for res in run_ranks(_static_worker, 2, (0, 128)):
        for chunk in (0, 128):
            for kind in ("direct", "gradient"):
                e0, f0, nh = res[(chunk, kind, "dynamic")]
                assert 0 < nh <= 640 + 384
                e1, f1, nh1 = res[(chunk, kind, "static")]
                assert nh == nh1
                assert float((e0 - e1).abs().max() / e0.abs().max()) < 1e-6
                assert float((f0 - f1).norm() / f0.norm()) < 1e-5


# ---------------------------------------------------------------------------------------------------------------------
# the epoch: a halo selected with a skin, device-only steps inside it
# ---------------------------------------------------------------------------------------------------------------------
def _epoch_worker(rank, world, rendezvous, queue):
    init_gloo(rank, world, rendezvous)
    list_attention_module.set_operand_rounding(False)
    p0, zz, cell = _owned(world, rank)
    pipe = crystal_pipeline(SPEC)
    dyn = DomainStep(pipe, rank, world, options=options())
    st = DomainStep(pipe, rank, world, options=options(**STATIC))
    epoch = st.prepare_halo(p0, zz, N, cell, PERIODIC, DATASET, skin=1.0)
    g = torch.Generator().manual_seed(5 + rank)
    res = []
    for _ in range(
        3
    ):  # the atoms move inside the skin; every step is the device-only half of the epoch
        p = (p0 + 0.2 * (torch.rand(p0.shape, generator=g) - 0.5)).contiguous()
        a = dyn.run_gradient_local(p, zz, N, cell, PERIODIC, DATASET)
        b = st.predict_gradient(epoch, p)
        res.append(
            (a.energy.double(), b.energy.double(), a.forces, b.forces, st.halo_expired(epoch, p))
        )
    far = p0 + torch.tensor([0.0, 0.0, 0.9])  # 0.9 > skin / 2: the epoch is over
    res.append(st.halo_expired(epoch, far))
    # the epoch's list width: prepare_halo's live width + EPOCH_LIST_MARGIN (<= slots), kept by every step; a step whose live count passed it rebuilds at a new live width and still equals the dynamic step
    cmax = int(st._epoch_prepared(epoch, p).geo.nbr_cnt.max())
    w0 = int(epoch.list_width)
    epoch.list_width = cmax - 1
    a = dyn.run_gradient_local(p, zz, N, cell, PERIODIC, DATASET)
    b = st.predict_gradient(epoch, p)
    widths = {
        "cmax": cmax, "w0": w0, "w1": int(epoch.list_width), "regrows": int(getattr(epoch, "list_regrows", 0)),
        "e": (a.energy.double(), b.energy.double()), "f": (a.forces, b.forces),
    }  # fmt: skip
    put_by_value(queue, (rank, res, widths))


def test_epoch_step_matches_the_dynamic_step_inside_the_skin():
    """``prepare_halo`` (halo selected with a skin, static layout, fixed-shape exchange) + ``predict_gradient`` (device-only: halo positions by the fixed exchange, lists on the current positions) equal the dynamic
    ``run_gradient_local`` on the moved atoms, and ``halo_expired`` fires once an atom left skin / 2."""
    for _rank, res, widths in run_ranks(_epoch_worker, 2):
        *steps, far = res
        assert far is True
        for ea, eb, fa, fb, expired in steps:
            assert expired is False
            assert float((ea - eb).abs().max() / ea.abs().max()) < 1e-6
            assert float((fa - fb).norm() / fa.norm()) < 1e-5
        want = min(128, max(32, -(-(widths["cmax"] + EPOCH_LIST_MARGIN) // 32) * 32))
        assert (
            widths["w0"] % 32 == 0 and widths["cmax"] <= widths["w0"] <= 128
        )  # prepare_halo's width (epoch positions + margin) holds the moved atoms' lists
        assert (
            widths["regrows"] == 1 and widths["w1"] == want
        )  # forced below the count: rebuilt at the live width + margin
        (ea, eb), (fa, fb) = widths["e"], widths["f"]
        assert float((ea - eb).abs().max() / ea.abs().max()) < 1e-6
        assert float((fa - fb).norm() / fa.norm()) < 1e-5


def _rehalo_worker(rank, world, rendezvous, queue):
    init_gloo(rank, world, rendezvous)
    list_attention_module.set_operand_rounding(False)
    p0, zz, cell = _owned(world, rank)
    pipe = crystal_pipeline(SPEC)
    dyn = DomainStep(pipe, rank, world, options=options())
    st = DomainStep(
        pipe, rank, world, options=options(halo_capacity_lower=N, halo_capacity_upper=N)
    )
    epoch = st.prepare_halo(p0, zz, N, cell, PERIODIC, DATASET, skin=0.4)
    g = torch.Generator().manual_seed(11 + rank)
    res = {}
    p_in = (
        p0 + 0.1 * (torch.rand(p0.shape, generator=g) - 0.5)
    ).contiguous()  # inside skin / 2: no re-halo
    res["in"] = (
        dyn.run_gradient_local(p_in, zz, N, cell, PERIODIC, DATASET),
        st.predict_gradient(epoch, p_in),
        getattr(epoch, "rehalos", 0),
    )
    p_out = (
        p0 + 1.2 * (torch.rand(p0.shape, generator=g) - 0.5)
    ).contiguous()  # up to ~1 A > skin / 2: the guard re-selects the halo
    out = st.predict_gradient(epoch, p_out)
    res["out"] = (
        dyn.run_gradient_local(p_out, zz, N, cell, PERIODIC, DATASET),
        out,
        epoch.rehalos,
        bool(torch.equal(epoch.ref_pos, p_out)),
    )
    res["again"] = (
        res["out"][0],
        st.predict_gradient(epoch, p_out),
        epoch.rehalos,
    )  # the re-selected epoch serves on: no second re-halo
    put_by_value(
        queue,
        (
            rank,
            {
                k: tuple((x.energy.double(), x.forces) if hasattr(x, "forces") else x for x in v)
                for k, v in res.items()
            },
        ),
    )


def test_epoch_step_reselects_the_halo_past_half_the_skin():
    """The exactness guard of an epoch step: an atom past ``skin / 2`` since ``prepare_halo`` (the halo may miss a pair) re-selects the halo in place before the step, once, and the step then equals the dynamic step on the moved
    atoms; inside ``skin / 2`` nothing is re-selected."""
    for _rank, res in run_ranks(_rehalo_worker, 2):
        (ea, fa), (eb, fb), n_in = res["in"]
        assert n_in == 0
        (ea2, fa2), (eb2, fb2), n_out, rebased = res["out"]
        assert n_out == 1 and rebased
        (ea3, fa3), (eb3, fb3), n_again = res["again"]
        assert n_again == 1
        for e0, e1, f0, f1 in ((ea, eb, fa, fb), (ea2, eb2, fa2, fb2), (ea3, eb3, fa3, fb3)):
            assert float((e0 - e1).abs().max() / e0.abs().max()) < 1e-6
            assert (
                float((f0 - f1).norm() / f0.norm()) < 1e-4
            )  # fp32 summation order of the two halo layouts (3.5e-5 on Grace CPUs)


# ---------------------------------------------------------------------------------------------------------------------
# one layer session for a per-step caller
# ---------------------------------------------------------------------------------------------------------------------
def _session_worker(rank, world, rendezvous, queue, chunks):
    init_gloo(rank, world, rendezvous)
    pipe = crystal_pipeline()
    pos, cell, z = crystal_system(
        (16, 8, 8)
    )  # the wide crystal: in the 512-atom cell every atom is in every halo and the halo never changes
    n = int(pos.shape[0])
    c0 = DomainContext.build(rank, world, n)
    sl = slice(c0.row0, c0.row0 + c0.nr)
    records = {}
    for chunk in chunks:
        step = DomainStep(pipe, rank, world, options=options(row_chunk_size=chunk))
        g = torch.Generator().manual_seed(7)
        halos, live, freed = [], [], []
        gc.disable()  # the dropped bucket must be freed by reference counting alone (a plan <-> arena-view cycle once held it until a gen-2 collection)
        prev = None
        for k in range(
            6
        ):  # a per-step driver: the atoms move, the halo (and the layer bucket's column count) changes from call to call
            p = pos + (0.05 * k) * torch.randn(pos.shape, generator=g)
            out = step.run_local(p[sl].contiguous(), z[sl].contiguous(), n, cell, PERIODIC, DATASET)
            halos.append(out.n_halo)
            live.append(len(step.bundle._sessions))
            cur = step._live_sess["fwd"]
            if prev is not None and (prev() is None or prev() is cur.fwd_plan):
                freed.append(True)  # dropped (or the bucket did not change)
            elif prev is not None:
                freed.append(
                    False
                )  # a dropped session's plan is still alive: something cycles back to it
            prev = weakref.ref(cur.fwd_plan)
            del cur
        gc.enable()
        records[chunk] = (halos, live, freed)
        del step
    put_by_value(queue, records)


def test_per_step_calls_keep_one_layer_session():
    """A long-running per-step caller (MD driver, inference service) whose halo changes every call keeps ONE live layer session / arena: the bucket of the previous call is dropped when the column count changes (it once kept one arena per
    column count: 237 GB per rank after 20 MD steps at 262k rows). The chunked forward has a second role, its first-stage-only key-staging session (fixed rows, no columns): one live session per role."""
    for records in run_ranks(_session_worker, 2, (0, 128)):
        for chunk, (halos, live, freed) in records.items():
            assert len(set(halos)) > 1, halos  # the test moves the halo (else it proves nothing)
            assert max(live) == (2 if chunk else 1), (
                live
            )  # one per role: the chunked forward adds its fixed-size key-staging session
            assert freed and all(freed), (
                freed
            )  # every dropped bucket's plan (and its arena views) went away without the cyclic GC


# ---------------------------------------------------------------------------------------------------------------------
# capacity checks are collective
# ---------------------------------------------------------------------------------------------------------------------
def _static_capacity_worker(rank, world, rendezvous, queue):
    init_gloo(rank, world, rendezvous)
    step = DomainStep(
        crystal_pipeline(),
        rank,
        world,
        options=options(halo_capacity_lower=512, halo_capacity_upper=512),
    )
    sizes = (10, 10) if rank == 0 else (10, 9999)  # ONE rank's halo is oversized
    try:
        step._agree_capacity(*sizes)
        put_by_value(queue, (rank, "no-raise", None))
    except HaloCapacityExceeded as e:
        put_by_value(queue, (rank, "raised", (e.below, e.above)))


def test_one_ranks_oversized_halo_raises_on_every_rank():
    """The static-capacity check is collective: an oversized halo on ONE rank raises ``HaloCapacityExceeded`` on EVERY rank with the same sizes (a rank raising alone left the others waiting in the next collective: a 16-rank run
    hung in the NCCL watchdog)."""
    rows = sorted(run_ranks(_static_capacity_worker, 2, timeout=300))
    assert [r[1] for r in rows] == ["raised", "raised"], rows
    assert rows[0][2] == rows[1][2] == (10, 9999)


def _list_capacity_worker(rank, world, rendezvous, queue):
    init_gloo(rank, world, rendezvous)
    list_attention_module.set_operand_rounding(False)
    p0, zz, cell = _owned(world, rank)
    args = (p0, zz, N, cell, PERIODIC, DATASET)
    pipe = crystal_pipeline(SPEC)
    probe = DomainStep(pipe, rank, world, options=options())
    probe.run_local(*args)
    cmax = int(probe.list_cnt_max)  # all-reduced: the same on every rank
    got = {"cmax": cmax}
    small = cmax - 1
    for tag in ("run_local", "run_gradient_local", "epoch"):
        st = DomainStep(
            pipe,
            rank,
            world,
            options=options(neighbor_slots=small, **(STATIC if tag == "epoch" else {})),
        )
        try:
            if tag == "run_local":
                st.run_local(*args)
            elif tag == "run_gradient_local":
                st.run_gradient_local(*args)
            else:
                st.predict_gradient(st.prepare_halo(*args, skin=1.0), p0)
            got[tag] = "no-raise"
        except ListCapacityExceeded as e:
            got[tag] = ("raised", e.count, e.slots)
    put_by_value(queue, (rank, got))


def test_list_overflow_raises_on_every_rank_never_truncates():
    """A row with more images than ``slots`` (the builder keeps the first ``slots``) raises ``ListCapacityExceeded`` on EVERY rank (all-reduced count), on the one-shot, gradient and epoch steps: never a silently truncated list."""
    rows = sorted(run_ranks(_list_capacity_worker, 2), key=lambda r: r[0])
    cm = rows[0][1]["cmax"]
    assert rows[1][1]["cmax"] == cm > 1
    for _rank, got in rows:
        for tag in ("run_local", "run_gradient_local", "epoch"):
            assert got[tag] == ("raised", cm, cm - 1), (tag, got)
