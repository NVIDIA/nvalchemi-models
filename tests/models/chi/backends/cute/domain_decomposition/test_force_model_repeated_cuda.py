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
"""``DomainForceModel`` evaluated repeatedly on GPUs (NCCL, one GPU per rank, the native kernels, release-shaped small random-weight model, 512-atom crystal, 1024 atoms on four ranks): each call equals a fresh single-rank
evaluation of the same positions and cell.

One sequence runs per case (the ranks spawn once; each test below reads one stage of it):

1. ``first_call``: prepares the epoch;
2. ``within_skin``: atoms moved by 0.2 A (the epoch budget is ``skin / 2`` = 0.5 A): the epoch is reused, no re-halo, ``needs_atom_migration`` stays false;
3. ``strain``: a small strain of the cell (positions follow): the epoch is reused, energy, forces and (gradient heads) stress equal single rank at the new cell;
4. ``beyond_skin``: every atom moved by about a skin (a common 1 A translation plus 0.25 A jitter): the step re-selects its halo, ``needs_atom_migration`` is
   true;
5. ``migrate_atoms``: ``DomainForceModel.migrate_atoms`` migrates the atoms (Hilbert order inside the new boxes), the next call prepares a new epoch; forces
   are compared per atom id;
6. ``move_after_migrate_atoms``: a further small move on the repartitioned rows;
7. ``overflow_first_call``: a fresh model whose static halo capacities (128 / 128) are far below the real halo: the capacities regrow and the result is
   unchanged; ``overflow_move``: the call after it;
8. ``overflow_during_call``: the capacities are cut back to 128 / 128 before a call that moves past the skin: the step's re-halo overflows inside the force
   call, the model regrows, re-prepares the epoch and retries.

Every comparison prints one line with its largest absolute differences. A case with fewer GPUs than ranks is skipped, as is a GPU the step refuses."""

from __future__ import annotations

import pytest
import torch

from nvalchemi_models.models.chi._backends.cute.domain_decomposition.context import (  # noqa: E402
    partition_rows,
)
from nvalchemi_models.models.chi._backends.cute.domain_decomposition.force_model import (  # noqa: E402
    DomainForceModel,
    voigt_to_matrix,
)
from nvalchemi_models.models.chi._backends.cute.domain_decomposition.step import (
    DomainStep,  # noqa: E402
)
from nvalchemi_models.potentials import PotentialRequest  # noqa: E402
from tests.models.chi.backends.cute.domain_decomposition._cuda_pipelines import (  # noqa: E402
    build_pipeline,
    check,
    crystal_atoms,
    crystal_system,
    emit,
    measure,
    needs_gpus,
    options,
    run_cuda_ranks,
    single_rank_reference,
    tolerances,
)

pytestmark = pytest.mark.cuda

# (world, precision, head, state dtype of the caller's positions)
CASES = [
    pytest.param(
        2,
        "high_precision",
        "gradient",
        "float32",
        marks=needs_gpus(2),
        id="w2-high_precision-gradient",
    ),
    pytest.param(
        4, "default", "gradient", "float32", marks=needs_gpus(4), id="w4-default-gradient"
    ),
    pytest.param(
        4, "high_precision", "direct", "float32", marks=needs_gpus(4), id="w4-high_precision-direct"
    ),
    pytest.param(
        2,
        "high_precision",
        "gradient",
        "float64",
        marks=needs_gpus(2),
        id="w2-high_precision-gradient-fp64state",
    ),
]
TIGHT_CAP = 128  # static halo capacity far below the halo of the crystal on 2 or 4 ranks
AMPLE_CAP = 1024
SKIN_MOVE, STRAIN, BEYOND_TRANSLATION, JITTER = 0.2, 2e-3, 1.0, 0.25


# ---------------------------------------------------------------------------------------------------------------------
# the rank's side of the sequence
# ---------------------------------------------------------------------------------------------------------------------
def _unit_moves(g, amplitude, n):
    v = torch.randn(n, 3, generator=g, dtype=torch.float64)
    return v / v.norm(dim=1, keepdim=True) * amplitude


def _stage(model, out, ids, extra=None):
    """What the parent needs of one call: the model's outputs on the owned rows and the epoch bookkeeping."""
    epoch = model.epoch
    strain_f = getattr(epoch, "strain_F", None)
    eye = torch.eye(3, dtype=torch.float64, device=epoch.cell.device)
    return {
        "energy": out["energy"].detach().double().cpu().reshape(-1)[:1],
        "forces": out["forces"].detach().float().cpu(),
        "stress": None if "stress" not in out else out["stress"].detach().double().cpu().reshape(3, 3),
        "ids": ids.cpu(),
        "rehalos": int(getattr(epoch, "rehalos", 0)),
        "needs_atom_migration": bool(model.needs_atom_migration),
        "regrows": int(model.capacity_regrows),
        "sigma_min": float(getattr(epoch, "sigma_min", 1.0)),
        "strain_dev": 0.0 if strain_f is None else float((strain_f - eye).abs().max()),
        "below_cap": model.step.below_cap, "above_cap": model.step.above_cap,
        **(extra or {}),
    }  # fmt: skip


def _sequence_body(rank, world, *, head, precision, state_dtype):
    dev = torch.device("cuda", rank)
    gradient = head == "gradient"
    pipe = build_pipeline("crystal", gradient, precision, dev)
    n = crystal_atoms(world, gradient=gradient, precision=precision)
    pos0, cell0, z = crystal_system(n)
    lo, hi = partition_rows(n, world)[rank : rank + 2]
    state = getattr(torch, state_dtype)
    ds = torch.zeros(1, dtype=torch.int64, device=dev)
    pbc = torch.ones(1, 3, dtype=torch.bool, device=dev)

    # the positions of every stage, whole system, fp64 (a rank takes its rows): the same draws on every rank
    g = torch.Generator().manual_seed(7)
    d_skin, d_beyond, d_after, d_overflow = (
        _unit_moves(g, SKIN_MOVE, n), _unit_moves(g, JITTER, n), _unit_moves(g, SKIN_MOVE, n), _unit_moves(g, JITTER, n),
    )  # fmt: skip
    shift = torch.full((3,), BEYOND_TRANSLATION / 3**0.5, dtype=torch.float64)
    strain = torch.eye(3, dtype=torch.float64) + STRAIN * torch.tensor(
        [[1.0, 0.3, -0.2], [0.3, 0.7, 0.1], [-0.2, 0.1, 1.2]], dtype=torch.float64
    )
    cell1 = (cell0.double() @ strain).float()
    p0 = pos0.double()
    p1 = p0 + d_skin
    p2 = p1 @ strain
    p3 = p2 + shift + d_beyond
    p4 = p3 + d_after
    p5 = p1 + shift + d_overflow  # the overflow-during-call stage runs at the original cell

    def data(pos_rows, z_rows, cell):
        return {
            "positions": pos_rows.to(dev, state), "atomic_numbers": z_rows.to(dev),
            "batch_idx": torch.zeros(len(z_rows), dtype=torch.long, device=dev),
            "cell": cell.float().to(dev)[None], "pbc": pbc,
        }  # fmt: skip

    request = PotentialRequest(("energy", "forces", "stress") if gradient else ("energy", "forces"))

    def make_model(below, above):
        opts = options(row_chunk_size=0).with_static_halo(below, above)
        return DomainForceModel(DomainStep(pipe, rank, world, options=opts), ds, n, request=request)

    rows = slice(lo, hi)
    ids = torch.arange(lo, hi)
    stages: dict[str, dict] = {}

    model = make_model(AMPLE_CAP, AMPLE_CAP)
    stages["first_call"] = _stage(model, model(data(p0[rows], z[rows], cell0)), ids)
    stages["within_skin"] = _stage(model, model(data(p1[rows], z[rows], cell0)), ids)
    stages["strain"] = _stage(model, model(data(p2[rows], z[rows], cell1)), ids)
    stages["beyond_skin"] = _stage(model, model(data(p3[rows], z[rows], cell1)), ids)

    # migrate_atoms: the model hands back the owned rows of the new boxes (and drops its epoch); the next calls run on them
    new_pos, new_z, new_uid, _ = model.migrate_atoms(
        p3[rows].to(dev, state), z[rows].to(dev), ids.to(dev), cell1.to(dev)
    )
    stages["migrate_atoms"] = _stage_after_migrate_atoms(
        model, data, new_pos, new_z, new_uid, cell1, d_after=None, state=state
    )
    stages["move_after_migrate_atoms"] = _stage_after_migrate_atoms(
        model, data, new_pos, new_z, new_uid, cell1, d_after=d_after, state=state
    )
    model.step.close()

    # a fresh model whose static capacities are far too small: the first call grows them
    model = make_model(TIGHT_CAP, TIGHT_CAP)
    stages["overflow_first_call"] = _stage(model, model(data(p0[rows], z[rows], cell0)), ids)
    stages["overflow_move"] = _stage(model, model(data(p1[rows], z[rows], cell0)), ids)
    # the capacities cut back: the re-halo of a call that moves past the skin overflows inside the force call (the epoch's halo is re-selected in place)
    regrows_before = model.capacity_regrows
    model.step.below_cap = model.step.above_cap = TIGHT_CAP
    stages["overflow_during_call"] = _stage(
        model, model(data(p5[rows], z[rows], cell0)), ids, extra={"regrows_before": regrows_before}
    )
    model.step.close()

    row = {"stages": stages, "slot": model.slot}
    if rank == 0:
        ref_pipe = build_pipeline("crystal", gradient, precision, dev)
        ref = {}
        for name, (p, cell) in {
            "p0": (p0, cell0),
            "p1": (p1, cell0),
            "p2": (p2, cell1),
            "p3": (p3, cell1),
            "p4": (p4, cell1),
            "p5": (p5, cell0),
        }.items():
            e, f, s = single_rank_reference(
                ref_pipe, p.float(), cell, z, periodic=True, gradient=gradient, dense_dead=True
            )
            ref[name] = (
                e.reshape(-1)[model.slot : model.slot + 1],
                f if gradient else f[:, model.slot],
                voigt_to_matrix(s.double().reshape(-1, 6)[0])
                if (gradient and s is not None)
                else None,
            )
        row["ref"] = ref
    return row


def _stage_after_migrate_atoms(model, data, new_pos, new_z, new_uid, cell, *, d_after, state):
    """A call on the repartitioned rows, at the positions ``new_pos`` or (``d_after`` given) moved by the same per-atom draws as the reference's (rows are
    the atoms of ``new_uid``)."""
    pos = new_pos.double()
    if d_after is not None:
        pos = pos + d_after.to(pos.device)[new_uid]
    out = model(data(pos.cpu(), new_z.cpu(), cell))
    return _stage(model, out, new_uid)


# ---------------------------------------------------------------------------------------------------------------------
# the parent's side: one sequence per case, one stage per test
# ---------------------------------------------------------------------------------------------------------------------
_SEQUENCES: dict[tuple, object] = {}
_REFERENCE_OF = {
    "first_call": "p0", "within_skin": "p1", "strain": "p2", "beyond_skin": "p3", "migrate_atoms": "p3",
    "move_after_migrate_atoms": "p4", "overflow_first_call": "p0", "overflow_move": "p1", "overflow_during_call": "p5",
}  # fmt: skip


def _sequence(world, precision, head, state_dtype):
    """The ranks' rows of the case's sequence; run once, a failure or a skip is replayed by every stage's test (not re-run)."""
    key = (world, precision, head, state_dtype)
    if key not in _SEQUENCES:
        try:
            _SEQUENCES[key] = run_cuda_ranks(
                _sequence_body, world, head=head, precision=precision, state_dtype=state_dtype
            )
        except BaseException as exc:  # noqa: BLE001  a pytest failure / skip outcome is replayed
            _SEQUENCES[key] = exc
    got = _SEQUENCES[key]
    if isinstance(got, BaseException):
        raise got
    return got


def _diffs(rows, stage):
    ref_e, ref_f, ref_s = rows[0]["ref"][_REFERENCE_OF[stage]]
    forces = torch.zeros(ref_f.shape, dtype=torch.float32)
    covered = torch.zeros(ref_f.shape[0], dtype=torch.int64)
    for r in rows:
        s = r["stages"][stage]
        forces[s["ids"]] = s["forces"]
        covered[s["ids"]] += 1
    assert bool((covered == 1).all()), (
        f"{stage}: the owned rows of the ranks do not cover every atom exactly once"
    )
    stresses = [r["stages"][stage]["stress"] for r in rows] if ref_s is not None else None
    return measure(
        [r["stages"][stage]["energy"] for r in rows], forces, stresses, ref_e, ref_f, ref_s
    )


def _verify(case, stage, capfd, **info):
    world, precision, head, state_dtype = case
    rows = _sequence(world, precision, head, state_dtype)
    d = _diffs(rows, stage)
    flags = [r["stages"][stage] for r in rows]
    emit(
        capfd, f"force model {stage} world={world} {head} {precision} state={state_dtype}", d,
        rehalos=flags[0]["rehalos"], regrows=flags[0]["regrows"], **info,
    )  # fmt: skip
    check(stage, d, tolerances(precision, gradient=head == "gradient"))
    if head == "gradient":
        assert d.s_rel is not None, f"{stage}: the stress was not compared"
    return flags


@pytest.mark.parametrize(("world", "precision", "head", "state_dtype"), CASES)
def test_first_call_matches_the_single_rank_pipeline(world, precision, head, state_dtype, capfd):
    flags = _verify((world, precision, head, state_dtype), "first_call", capfd)
    assert all(f["rehalos"] == 0 for f in flags)


@pytest.mark.parametrize(("world", "precision", "head", "state_dtype"), CASES)
def test_a_move_within_the_skin_reuses_the_epoch(world, precision, head, state_dtype, capfd):
    """Atoms moved by 0.2 A < ``skin / 2``: the second call reuses the epoch (no re-halo, no migrate_atoms due) and equals a fresh single-rank evaluation."""
    flags = _verify((world, precision, head, state_dtype), "within_skin", capfd)
    assert all(f["rehalos"] == 0 and not f["needs_atom_migration"] for f in flags)


@pytest.mark.parametrize(("world", "precision", "head", "state_dtype"), CASES)
def test_a_cell_strain_updates_energy_forces_and_stress(world, precision, head, state_dtype, capfd):
    """The cell strained by ~2e-3 (positions follow it): the epoch is kept, its strain tracking moved (``strain_F`` off the identity, ``sigma_min`` <= 1),
    and the call equals the single-rank evaluation at the new cell, stress included for a gradient head."""
    flags = _verify((world, precision, head, state_dtype), "strain", capfd)
    assert all(f["rehalos"] == 0 for f in flags)
    assert all(f["strain_dev"] > 1e-4 and 0.9 < f["sigma_min"] <= 1.0 for f in flags)


@pytest.mark.parametrize(("world", "precision", "head", "state_dtype"), CASES)
def test_a_move_beyond_the_skin_reselects_the_halo_and_flags_a_migrate_atoms(
    world, precision, head, state_dtype, capfd
):
    """Every atom moved by about a skin: the step re-selects its halo in place (``rehalos`` >= 1 on every rank alike), the result is unchanged, and
    ``needs_atom_migration`` is true."""
    flags = _verify((world, precision, head, state_dtype), "beyond_skin", capfd)
    assert all(f["rehalos"] >= 1 and f["needs_atom_migration"] for f in flags)


@pytest.mark.parametrize(("world", "precision", "head", "state_dtype"), CASES)
def test_migrate_atoms_then_calls_match_the_single_rank_pipeline(
    world, precision, head, state_dtype, capfd
):
    """``migrate_atoms`` migrates the atoms (every atom is owned by exactly one rank afterwards, checked through the forces' ids) and drops the epoch: the
    next call prepares a new one (``needs_atom_migration`` false) and, like a further small move after it, equals single rank, compared per atom id."""
    case = (world, precision, head, state_dtype)
    flags = _verify(case, "migrate_atoms", capfd)
    assert all(f["rehalos"] == 0 and not f["needs_atom_migration"] for f in flags)
    flags = _verify(case, "move_after_migrate_atoms", capfd)
    assert all(f["rehalos"] == 0 and not f["needs_atom_migration"] for f in flags)


@pytest.mark.parametrize(("world", "precision", "head", "state_dtype"), CASES)
def test_a_static_halo_overflow_regrows_the_capacities_and_leaves_the_result_unchanged(
    world, precision, head, state_dtype, capfd
):
    """A first call with capacities of 128 (the halo is several hundred rows): the model grows them (the same on every rank), re-prepares the epoch and
    returns the single-rank result, and so does the next call. Then, with the capacities cut back, a call whose move forces a re-halo overflows INSIDE
    the force call: the model grows them again, re-prepares and retries, still equal to single rank."""
    case = (world, precision, head, state_dtype)
    flags = _verify(case, "overflow_first_call", capfd)
    assert all(f["regrows"] >= 1 for f in flags)
    assert all(f["below_cap"] > TIGHT_CAP or f["above_cap"] > TIGHT_CAP for f in flags)
    assert len({(f["below_cap"], f["above_cap"]) for f in flags}) == 1  # every rank grew alike
    flags = _verify(case, "overflow_move", capfd)
    assert all(f["rehalos"] == 0 for f in flags)
    flags = _verify(case, "overflow_during_call", capfd, caps_cut=TIGHT_CAP)
    assert all(f["regrows"] > f["regrows_before"] for f in flags)
    assert len({(f["below_cap"], f["above_cap"]) for f in flags}) == 1
