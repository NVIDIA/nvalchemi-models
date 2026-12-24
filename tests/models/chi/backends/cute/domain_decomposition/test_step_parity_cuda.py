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
"""``DomainStep`` on GPUs (NCCL, one GPU per rank, the native kernels, a release-shaped small random-weight model of 512 atoms, 1024 on four ranks): the all-reduced energy, the
owned-atom forces and the stress of a 1-, 2- and 4-rank step equal the single-rank ``OptimizedPipeline`` step on the same system, for direct and gradient
heads, unchunked and row-chunked, list heads on a periodic crystal and (direct heads) dense attention heads on a non-periodic cluster, in both precision
classes. The dense attention heads with the gradient step are not run: the model's long-range embedding group, which a molecule-mode model carries, is
served by the gradient step only through the list-math shortcut (``_refuse_long_range_cutoff``).

The CPU twins (``test_step_parity.py``, ``test_chunked_gradient.py``) run the torch-reference stages; these run the optimized kernels, the GEMM plans and the
layer / head stage signatures. Every comparison prints one line with its largest absolute differences (``pytest -s`` not needed). A world size with fewer GPUs
than ranks is skipped, as is a GPU the step refuses (``ArchitectureRefused``)."""

from __future__ import annotations

import pytest
import torch

from nvalchemi_models.models.chi._backends.cute.domain_decomposition.step import (
    DomainStep,  # noqa: E402
)
from tests.models.chi.backends.cute.domain_decomposition._cuda_pipelines import (  # noqa: E402
    PRECISIONS,
    N,
    build_pipeline,
    check,
    cluster_system,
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

WORLDS = [
    pytest.param(1, marks=needs_gpus(1)),
    pytest.param(2, marks=needs_gpus(2)),
    pytest.param(4, marks=needs_gpus(4)),
]


def _body(rank, world, *, kind, gradient, precision, option_kw, periodic, atoms=None):
    """One rank of a step on the system of ``kind`` (``crystal`` / ``dense``): its energy, owned forces, stress and halo size; rank 0 adds the
    single-rank reference computed on its own device by a second pipeline (no shared sessions with the step's)."""
    dev = torch.device("cuda", rank)
    pipe = build_pipeline(kind, gradient, precision, dev)
    if kind == "crystal":
        pos, cell, z = crystal_system(
            atoms or crystal_atoms(world, gradient=gradient, precision=precision)
        )
    else:
        pos, cell, z = cluster_system(atoms or N)
    pbc = torch.full((3,), periodic, dtype=torch.bool, device=dev)
    ds = torch.zeros(1, dtype=torch.int64, device=dev)
    step = DomainStep(pipe, rank, world, options=options(**option_kw))
    args = (pos.to(dev), cell.to(dev), pbc, z.to(dev), ds)
    if gradient:
        out = step.run_gradient(*args, want_stress=periodic)
    else:
        out = step.run(*args)
    row = {
        "energy": out.energy.detach().double().cpu(), "forces": out.forces.detach().cpu(),
        "stress": None if out.stress is None else out.stress.detach().cpu(),
        "row0": int(out.ctx.row0), "nr": int(out.ctx.nr), "n_halo": int(out.n_halo),
    }  # fmt: skip
    if rank == 0:
        ref_pipe = build_pipeline(kind, gradient, precision, dev)
        row["ref"] = single_rank_reference(
            ref_pipe,
            pos,
            cell,
            z,
            periodic=periodic,
            gradient=gradient,
            dense_dead=kind == "crystal",
        )
    return row


def _run(world, **kw):
    return run_cuda_ranks(_body, world, **kw)


def _compare(rows, *, compare_stress=True):
    ref_e, ref_f, ref_s = rows[0]["ref"]
    forces = torch.zeros(ref_f.shape, dtype=ref_f.dtype)
    covered = torch.zeros(ref_f.shape[0], dtype=torch.int64)
    for r in rows:
        forces[r["row0"] : r["row0"] + r["nr"]] = r["forces"].to(ref_f.dtype)
        covered[r["row0"] : r["row0"] + r["nr"]] += 1
    assert bool((covered == 1).all()), (
        "the owned rows of the ranks do not cover every atom exactly once"
    )
    stresses = [r["stress"] for r in rows] if compare_stress and ref_s is not None else None
    if stresses is not None:
        assert all(s is not None for s in stresses), "a rank returned no stress"
    return measure([r["energy"] for r in rows], forces, stresses, ref_e, ref_f, ref_s)


# ---------------------------------------------------------------------------------------------------------------------
# periodic crystal, list heads
# ---------------------------------------------------------------------------------------------------------------------
def test_one_rank_direct_matches_the_single_rank_pipeline_smoke(capfd):
    """The smallest GPU case (``-k smoke``): one rank, ``high_precision``, direct heads, 512 atoms: the step equals the single-rank pipeline."""
    rows = _run(
        1, kind="crystal", gradient=False, precision="high_precision", option_kw={}, periodic=True
    )
    d = _compare(rows)
    emit(capfd, "smoke direct crystal world=1 high_precision", d)
    check("smoke direct crystal", d, tolerances("high_precision", gradient=False))


@pytest.mark.parametrize("precision", PRECISIONS)
@pytest.mark.parametrize("world", WORLDS)
def test_direct_step_matches_the_single_rank_pipeline(world, precision, capfd):
    """Direct heads: energy, owned-atom forces and the head's stress of ``DomainStep.run`` equal the single-rank pipeline."""
    rows = _run(
        world, kind="crystal", gradient=False, precision=precision, option_kw={}, periodic=True
    )
    d = _compare(rows)
    emit(capfd, f"direct crystal world={world} {precision}", d, halo=[r["n_halo"] for r in rows])
    check("direct crystal", d, tolerances(precision, gradient=False))
    assert world == 1 or all(r["n_halo"] > 0 for r in rows)  # a real halo


@pytest.mark.parametrize("precision", PRECISIONS)
@pytest.mark.parametrize("world", WORLDS)
def test_gradient_step_matches_the_single_rank_pipeline(world, precision, capfd):
    """Gradient heads: energy, forces (layer backward, reverse exchange, embedding backward) and the all-reduced stress of ``DomainStep.run_gradient``
    (``want_stress=True``) equal the single-rank gradient pipeline."""
    rows = _run(
        world, kind="crystal", gradient=True, precision=precision, option_kw={}, periodic=True
    )
    d = _compare(rows)
    emit(capfd, f"gradient crystal world={world} {precision}", d, halo=[r["n_halo"] for r in rows])
    check("gradient crystal", d, tolerances(precision, gradient=True))
    assert d.s_rel is not None  # the stress was compared
    assert world == 1 or all(r["n_halo"] > 0 for r in rows)


# ---------------------------------------------------------------------------------------------------------------------
# row chunks: a chunk smaller than the rank's rows (two ranks of 256 owned atoms, chunks of 128)
# ---------------------------------------------------------------------------------------------------------------------
CHUNK_CASES = [pytest.param(2, 128, "high_precision", marks=needs_gpus(2))]
DIRECT_CHUNK_CASES = [
    pytest.param(2, 256, "high_precision", marks=needs_gpus(2))
]  # 1024 atoms, 512 owned rows, two chunks of 256 (a 128-row chunk has no hp forward MLP kernel)


@pytest.mark.parametrize(("world", "chunk", "precision"), DIRECT_CHUNK_CASES)
def test_row_chunked_direct_step_matches_the_single_rank_pipeline(world, chunk, precision, capfd):
    """``row_chunk_size`` (every chunk a virtual rank with its own column set and key buffer, the hidden rows exchanged per layer) on direct heads equals
    the single-rank pipeline."""
    rows = _run(
        world,
        kind="crystal",
        gradient=False,
        precision=precision,
        option_kw={"row_chunk_size": chunk},
        periodic=True,
        atoms=1024,
    )
    d = _compare(rows)
    emit(capfd, f"direct crystal chunk={chunk} world={world} {precision}", d)
    check("row-chunked direct crystal", d, tolerances(precision, gradient=False))


@pytest.mark.parametrize(("world", "chunk", "precision"), CHUNK_CASES)
def test_row_chunked_gradient_step_matches_the_single_rank_pipeline(world, chunk, precision, capfd):
    """``gradient_row_chunk_size`` (layer inputs recomputed chunk by chunk in the backward, the moved-back last chunk seeding zero on its overlap rows)
    equals the single-rank gradient pipeline: energy, forces and stress."""
    kw = {"gradient_row_chunk_size": chunk, "gradient_activations": "recompute"}
    rows = _run(
        world, kind="crystal", gradient=True, precision=precision, option_kw=kw, periodic=True
    )
    d = _compare(rows)
    emit(capfd, f"gradient crystal chunk={chunk} world={world} {precision}", d)
    check("row-chunked gradient crystal", d, tolerances(precision, gradient=True))


# ---------------------------------------------------------------------------------------------------------------------
# dense attention heads on a non-periodic cluster (rect attention over the dense columns, the rect tile CSR, halo reach = the dense cutoff)
# ---------------------------------------------------------------------------------------------------------------------
DENSE_CASES = [
    pytest.param(2, 0, "high_precision", marks=needs_gpus(2)),
    pytest.param(2, 256, "high_precision", marks=needs_gpus(2)),
]


@pytest.mark.parametrize(("world", "chunk", "precision"), DENSE_CASES)
def test_dense_heads_direct_step_matches_the_single_rank_pipeline(world, chunk, precision, capfd):
    """A non-periodic cluster with the dense attention heads live (``dense_dead=False`` in the reference): the multi-rank direct forward equals the
    single-rank pipeline; ``chunk`` > 0 makes the chunk columns include the dense reach."""
    rows = _run(
        world,
        kind="dense",
        gradient=False,
        precision=precision,
        option_kw={"row_chunk_size": chunk},
        periodic=False,
        atoms=1024 if chunk else None,
    )
    d = _compare(rows, compare_stress=False)
    emit(
        capfd,
        f"direct dense-heads chunk={chunk} world={world} {precision}",
        d,
        halo=[r["n_halo"] for r in rows],
    )
    check("direct dense heads", d, tolerances(precision, gradient=False))
    assert all(r["n_halo"] > 0 for r in rows)
