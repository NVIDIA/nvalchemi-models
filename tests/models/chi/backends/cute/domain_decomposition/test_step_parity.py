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
"""``DomainStep`` on CPU / gloo (torch-reference routes, tiny model): the all-reduced energy, the owned-atom forces and the stress of a 2- and 4-rank step, direct and gradient heads, row-chunked or not,
global-input or owned-atom-input, list heads on a periodic crystal and dense attention heads on a non-periodic cluster, equal the single-rank ``OptimizedPipeline`` step on the same system."""

from __future__ import annotations

import functools

import torch

from nvalchemi_models.models.chi._backends.cute.domain_decomposition.context import (  # noqa: E402
    DomainContext,
    partition_rows,
)
from nvalchemi_models.models.chi._backends.cute.domain_decomposition.step import (  # noqa: E402
    DomainStep,
    gather_forces,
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
    cluster_system,
    crystal_pipeline,
    crystal_system,
    dense_heads_pipeline,
    exact_operand_rounding,
    options,
    single_rank_inputs,
)

PERIODIC = torch.ones(3, dtype=torch.bool)
FREE = torch.zeros(3, dtype=torch.bool)
DATASET = torch.zeros(1, dtype=torch.int64)


def _owned_slice(world, rank):
    lo, hi = partition_rows(N, world)[rank : rank + 2]
    return slice(lo, hi)


def _single_rank(pipe, pos, cell, z, *, periodic, gradient, dense_dead, sample_id=None):
    """The single-rank pipeline's outputs on the system (energy, forces of every atom, stress)."""
    ref = pipe.run(
        single_rank_inputs(pos, cell, z, periodic=periodic, sample_id=sample_id),
        pipe.plan(N, 1, 1, 128, gradient, dense_dead=dense_dead),
    )
    return ref.energy.clone(), ref.forces[0].clone(), ref.stress


def _gather_forces(rows, shape):
    """The owned-atom forces of every rank (``(rank, energy, forces, row0, nr, ...)`` records) placed in one (N, ...) array."""
    out = torch.zeros(shape)
    for r in rows:
        out[r[3] : r[3] + r[4]] = r[2]
    return out


# ---------------------------------------------------------------------------------------------------------------------
# direct heads on a periodic crystal: row chunks, padding, 2 and 4 ranks
# ---------------------------------------------------------------------------------------------------------------------
def _direct_worker(rank, world, rendezvous, queue, arms):
    """One process of the ranks: the crystal and its pipeline built once, then one direct step per arm ``(chunk, npad, cuts)`` (every arm of a run shares the spawn, the import and the pipeline build)."""
    init_gloo(rank, world, rendezvous)
    list_attention_module.set_operand_rounding(False)
    pipe = crystal_pipeline()
    pos, cell, z = crystal_system()
    records = []
    for chunk, npad, cuts in arms:
        sid = None
        if npad:
            sid = torch.zeros(N, dtype=torch.int32)
            sid[N - npad :] = -1
        step = DomainStep(pipe, rank, world, options=options(row_chunk_size=chunk))
        if cuts:  # interior overlaps: chunks that must end at these rows are moved back over their predecessor
            step._chunk_cuts = lambda geo, nr, ch, cuts=cuts: list(cuts)
        out = step.run(pos, cell, PERIODIC, z, DATASET, sid=sid)
        if cuts:
            assert any(
                f0 for _r0, _rows, f0 in step.chunk_spans[:-1]
            )  # the fixture really has an interior overlap
            assert (
                step.chunk_set is None
            )  # the ChunkSet (views of the rank geometry) does not outlive the step
        records.append(
            (rank, out.energy, out.forces, out.ctx.row0, out.ctx.nr, out.n_halo, out.stress)
        )
    put_by_value(queue, records)


def _run_direct(world, *arms):
    """The records of every arm (``(chunk, npad, cuts)``), one spawn: ``[records of arm 0, ...]``, each sorted by row0."""
    per_rank = run_ranks(_direct_worker, world, list(arms))
    return [sorted((r[i] for r in per_rank), key=lambda rec: rec[3]) for i in range(len(arms))]


def _close_direct(ref, got):
    for a, b in zip(ref, got, strict=True):
        assert float((a[1] - b[1]).abs().max() / a[1].abs().max()) < 1e-5
        assert float((a[2] - b[2]).abs().max() / a[2].abs().max()) < 1e-4
        assert a[3] == b[3] and a[4] == b[4]


def test_row_chunked_step_matches_the_unchunked_step_on_one_rank():
    """``row_chunk_size`` (the chunk-local key side: every chunk a virtual rank with its own column set and key buffer, the per-layer exchange of the hidden rows;
    chunked embedding / head) equals the unchunked step; 384 does not divide the 512 owned rows, so its last chunk is moved back and recomputes rows.
    Compared in exact fp32 (operand rounding off): chunking changes the fp32 GEMM shapes (M = chunk rows), so the first-stage outputs can differ in the last bit on x86 (AVX-512
    MKL kernels block by M), and with the rounding on a last-bit difference flips a bf16 rounding of q / k / v and moves a force by ~7e-4; the comparison is about the chunk layout."""
    ref, got = _run_direct(1, (0, 0, ()), (384, 0, ()))
    _close_direct(ref, got)


def test_row_chunked_and_interior_overlapping_steps_match_the_unchunked_step_on_two_ranks():
    """Two ranks (256 owned rows each, a real halo exchange): ``row_chunk_size`` 128 splits each rank in two chunks and equals the unchunked step (same exact-fp32 comparison as the one-rank
    test). Chunks moved back over their predecessor in the INTERIOR of the rank (a cut at row 200 of the 256 owned rows, chunk 128): every row's output comes from the one chunk whose fresh span holds
    it, and the step equals the unchunked one."""
    ref, disjoint, overlap = _run_direct(2, (0, 0, ()), (128, 0, ()), (128, 0, (200,)))
    _close_direct(ref, disjoint)
    _close_direct(ref, overlap)


def test_padded_rows_ride_the_step_as_sample_minus_one():
    """A system whose atom count is not a multiple of 128 is padded (``sid = -1`` rows): the chunked / unchunked step on the padded rows equals the single-rank pipeline on the same padded input (padding
    rows: no neighbors, no energy, zero forces). Exact fp32 on both sides: the 2-rank / chunked GEMM shapes differ from the single-rank ones, and with the bf16 operand rounding on a last-bit difference flips a
    rounding of q / k / v (1.4e-4 / 5.8e-4 relative forces on a CPU BLAS, chunk 0 / 128); the test is about the padded rows' layout."""
    npad = 24
    sid = torch.zeros(N, dtype=torch.int64)
    sid[N - npad :] = -1
    with exact_operand_rounding():
        pipe = crystal_pipeline()
        pos, cell, z = crystal_system()
        e_ref, f_ref, s_ref = _single_rank(
            pipe, pos, cell, z, periodic=True, gradient=False, dense_dead=True, sample_id=sid
        )
    for rows in _run_direct(2, (0, npad, ()), (128, npad, ())):
        f_all = _gather_forces(rows, f_ref.shape)
        for r in rows:
            assert float((r[1] - e_ref).abs().max() / e_ref.abs().max()) < 1e-5
            # the head's stress (mean over the live atoms, pooled over the row chunks and the ranks) equals the single-rank pipeline's
            assert r[6] is not None and r[6].shape == s_ref.shape
            assert float((r[6] - s_ref).abs().max() / s_ref.abs().max().clamp_min(1e-12)) < 1e-4
        assert float((f_all - f_ref).abs().max() / f_ref.abs().max()) < 1e-4
        assert float(f_all[N - npad :].abs().max()) == 0.0


def test_direct_step_matches_the_single_rank_pipeline():
    """Four ranks (128 owned rows each): energy, stress and the owned-atom forces of the direct step equal the single-rank pipeline, with a real halo on every rank."""
    pipe = crystal_pipeline()
    pos, cell, z = crystal_system()
    e_ref, f_ref, s_ref = _single_rank(
        pipe, pos, cell, z, periodic=True, gradient=False, dense_dead=True
    )
    (rows,) = _run_direct(4, (0, 0, ()))
    for r in rows:
        assert float((r[1] - e_ref).abs().max() / e_ref.abs().max()) < 1e-5
        assert float((r[6] - s_ref).abs().max() / s_ref.abs().max().clamp_min(1e-12)) < 1e-4
        assert r[5] > 0  # a real halo
    assert float((_gather_forces(rows, f_ref.shape) - f_ref).abs().max() / f_ref.abs().max()) < 1e-4


# ---------------------------------------------------------------------------------------------------------------------
# gradient heads on a periodic crystal: 2 and 4 ranks, saved sets or recomputed layers
# ---------------------------------------------------------------------------------------------------------------------
def _gradient_worker(rank, world, rendezvous, queue, arms):
    """One process of the ranks: the crystal and its gradient pipeline built once, then one gradient step per arm ``(save, full_layers)``."""
    init_gloo(rank, world, rendezvous)
    pipe = crystal_pipeline(SPEC)
    pos, cell, z = crystal_system()
    records = []
    for save, full_layers in arms:
        step = DomainStep(
            pipe,
            rank,
            world,
            options=options(gradient_activations=save, gradient_layers_kept=full_layers),
        )
        out = step.run_gradient(pos, cell, PERIODIC, z, DATASET, want_stress=True)
        records.append(
            (rank, out.energy, out.forces, out.stress, out.ctx.row0, out.ctx.nr, out.n_halo)
        )
    put_by_value(queue, records)


def _run_gradient(world, *arms):
    """The records of every arm ``(save, full_layers)``, one spawn: ``[records of arm 0, ...]``, each sorted by row0."""
    per_rank = run_ranks(_gradient_worker, world, list(arms))
    return [sorted((r[i] for r in per_rank), key=lambda rec: rec[4]) for i in range(len(arms))]


def test_gradient_step_matches_the_single_rank_pipeline():
    """Energy, forces (rect layer backward + reverse exchange + owned-atom embedding backward + dpos reverse) and the all-reduced virial / stress of a 4-rank gradient-head step (real
    ``DomainStep``, gloo) equal the single-rank gradient pipeline."""
    pipe = crystal_pipeline(SPEC)
    pos, cell, z = crystal_system()
    e_ref, f_ref, s_ref = _single_rank(
        pipe, pos, cell, z, periodic=True, gradient=True, dense_dead=True
    )
    (rows,) = _run_gradient(4, ("full", 0))
    f_all = torch.zeros_like(f_ref)
    for _rank, e, f, st, row0, nr, nh in rows:
        assert float((e - e_ref).abs().max() / e_ref.abs().max()) < 1e-5
        f_all[row0 : row0 + nr] = f
        assert float((st - s_ref).abs().max() / s_ref.abs().max().clamp_min(1e-12)) < 2e-3
        assert nh > 0
    # the random-weight fp32 stack carries ~1e-3 summation-order noise against an fp64 oracle (the layer test's own bar is 2e-3); a missing halo / reverse term is O(1)
    assert float((f_all - f_ref).norm() / f_ref.norm()) < 4e-3
    assert float((f_all - f_ref).abs().max() / f_ref.abs().max()) < 1e-2


def test_recompute_gradient_step_matches_the_full_saved_sets():
    """``gradient_activations='recompute'`` (each layer's input only; the backward re-runs the layer forward with its key-side exchange; ``gradient_layers_kept`` keeps the last k layers' full sets) equals the ``full`` 2-rank gradient
    step, with none and with one layer kept."""
    ref, *recomputed = _run_gradient(2, ("full", 0), ("recompute", 0), ("recompute", 1))
    for got in recomputed:
        for a, b in zip(ref, got, strict=True):
            assert float((a[1] - b[1]).abs().max() / a[1].abs().max()) < 1e-5  # energy
            assert float((a[2] - b[2]).norm() / a[2].norm()) < 1e-4  # forces


# ---------------------------------------------------------------------------------------------------------------------
# owned-atom input (each rank holds only its own atoms; the halo arrives by neighbor exchange)
# ---------------------------------------------------------------------------------------------------------------------
def _owned_input_worker(rank, world, rendezvous, queue, chunks):
    init_gloo(rank, world, rendezvous)
    pipe = crystal_pipeline()
    pos, cell, z = crystal_system()
    records = []
    for chunk in chunks:
        ref = DomainStep(pipe, rank, world, options=options(row_chunk_size=chunk)).run(
            pos, cell, PERIODIC, z, DATASET
        )
        sl = slice(ref.ctx.row0, ref.ctx.row0 + ref.ctx.nr)
        # only the rank's own atoms are passed (the rest of ``pos`` / ``z`` is not)
        out = DomainStep(pipe, rank, world, options=options(row_chunk_size=chunk)).run_local(
            pos[sl].contiguous(), z[sl].contiguous(), N, cell, PERIODIC, DATASET
        )
        gids_ok = bool(
            torch.equal(out.gids.cpu(), torch.arange(ref.ctx.row0, ref.ctx.row0 + ref.ctx.nr))
        )
        gathered = gather_forces(out)
        if rank == 0:  # the optional gather returns every atom once, ordered by gid
            gids_ok = gids_ok and bool(torch.equal(gathered[0], torch.arange(N)))
        records.append(
            (rank, ref.energy, out.energy, ref.forces, out.forces, ref.n_halo, out.n_halo, gids_ok)
        )
    put_by_value(queue, records)


def test_owned_input_step_matches_the_global_input_step():
    """``run_local`` (owned atoms only, neighbor-exchange halo, geometry from the local columns) equals ``run`` (global positions) on 2 ranks, unchunked and with row chunks of 128."""
    for records in zip(*run_ranks(_owned_input_worker, 2, (0, 128)), strict=True):
        for _rank, e_ref, e_loc, f_ref, f_loc, nh_ref, nh_loc, gids_ok in records:
            assert (
                gids_ok
            )  # outputs carry gids; the optional gather covers every atom once, ordered
            assert float((e_ref - e_loc).abs().max() / e_ref.abs().max()) < 1e-5
            assert float((f_ref - f_loc).abs().max() / f_ref.abs().max()) < 1e-4
            assert (
                nh_loc > 0 and nh_loc <= nh_ref + 512
            )  # a real halo, no larger than the global voxel halo plus slack


def _owned_input_gradient_worker(rank, world, rendezvous, queue):
    init_gloo(rank, world, rendezvous)
    pipe = crystal_pipeline(SPEC)
    pos, cell, z = crystal_system()
    ref = DomainStep(pipe, rank, world, options=options()).run_gradient(
        pos, cell, PERIODIC, z, DATASET, want_stress=True
    )
    sl = slice(ref.ctx.row0, ref.ctx.row0 + ref.ctx.nr)
    out = DomainStep(pipe, rank, world, options=options()).run_gradient_local(
        pos[sl].contiguous(), z[sl].contiguous(), N, cell, PERIODIC, DATASET, want_stress=True
    )
    gids_ok = bool(
        torch.equal(out.gids.cpu(), torch.arange(ref.ctx.row0, ref.ctx.row0 + ref.ctx.nr))
    )
    put_by_value(
        queue,
        (rank, ref.energy, out.energy, ref.forces, out.forces, ref.stress, out.stress, gids_ok),
    )


def test_owned_input_gradient_step_matches_the_global_input_gradient_step():
    """The gradient step on owned atoms only (forces, all-reduced virial / stress) equals the global-input gradient step on 2 ranks."""
    for _rank, e_ref, e_loc, f_ref, f_loc, s_ref, s_loc, gids_ok in run_ranks(
        _owned_input_gradient_worker, 2
    ):
        assert gids_ok
        assert float((e_ref - e_loc).abs().max() / e_ref.abs().max()) < 1e-5
        assert float((f_ref - f_loc).norm() / f_ref.norm()) < 4e-3
        assert float((s_ref - s_loc).abs().max() / s_ref.abs().max().clamp_min(1e-12)) < 2e-3


def _ragged_worker(rank, world, rendezvous, queue, n_real):
    init_gloo(rank, world, rendezvous)
    list_attention_module.set_operand_rounding(False)
    pipe = crystal_pipeline()
    pos, cell, z = crystal_system()
    sid = torch.zeros(N, dtype=torch.int32)
    sid[n_real:] = -1
    ref = DomainStep(pipe, rank, world, options=options()).run(
        pos, cell, PERIODIC, z, DATASET, sid=sid
    )
    # the ragged entry: ONLY the real atoms of the rank, ``n_total`` = n_real (not a multiple of 128)
    real = DomainContext.build(rank, world, n_real)
    sl = slice(real.row0, real.row0 + real.nr)
    out = DomainStep(pipe, rank, world, options=options()).run_local(
        pos[sl].contiguous(), z[sl].contiguous(), n_real, cell, PERIODIC, DATASET
    )
    gids_ok = (
        bool(torch.equal(out.gids.cpu(), torch.arange(real.row0, real.row0 + real.nr)))
        and out.x_last.shape[0] == real.nr
    )
    put_by_value(queue, (rank, ref.energy, out.energy, ref.forces[: real.nr], out.forces, gids_ok))


def test_owned_input_step_takes_n_total_not_a_multiple_of_128():
    """``n_total % 128 != 0``: the last rank's ragged block is padded with ``sid = -1`` rows inside the step; energy and the real rows' forces equal the global-input step run on the same padded system, and the
    returned rows / gids are the real ones only."""
    for _rank, e_ref, e_loc, f_ref, f_loc, gids_ok in run_ranks(_ragged_worker, 2, N - 24):
        assert gids_ok and f_loc.shape == f_ref.shape
        assert float((e_ref - e_loc).abs().max() / e_ref.abs().max()) < 1e-5
        assert float((f_ref - f_loc).abs().max() / f_ref.abs().max()) < 1e-4


# ---------------------------------------------------------------------------------------------------------------------
# dense attention heads on a non-periodic cluster (rect attention over the dense columns, the rect tile CSR, halo reach = the dense cutoff)
# ---------------------------------------------------------------------------------------------------------------------
@functools.cache
def _dense_reference(gradient):
    """The single-rank pipeline's energy and forces on the cluster with the dense attention heads live (direct or gradient head), after the controls that the heads are live and
    contribute (a test with no signal proves nothing); cached per process, the reference is shared by the dense tests."""
    with exact_operand_rounding():
        spec = SPEC if gradient else DSPEC
        pipe = dense_heads_pipeline(spec)
        pos, cell, z = cluster_system()
        hl = pipe.spec.group_heads[0]
        assert bool(
            (pipe.embedding_w["dataset_head_mask"][0, hl:] != 0).any()
        )  # the dense heads are live
        e_off, f_off, _ = _single_rank(
            pipe, pos, cell, z, periodic=False, gradient=gradient, dense_dead=True
        )  # control: the dense heads dead
        e_ref, f_ref, _ = _single_rank(
            pipe, pos, cell, z, periodic=False, gradient=gradient, dense_dead=False
        )
        if gradient:  # the dense heads' position gradient is a real part of the force
            assert float((f_ref - f_off).norm() / f_ref.norm()) > 1e-3
        else:
            assert float((e_ref - e_off).abs().max() / e_ref.abs().max()) > 1e-4
    return e_ref, f_ref


def _dense_worker(rank, world, rendezvous, queue, arms):
    """One process of the ranks: the cluster built once, then one step per arm ``(gradient, local, chunk)``: the global-input (``run``) or the owned-input (``run_local``) step of the direct or the gradient head."""
    init_gloo(rank, world, rendezvous)
    list_attention_module.set_operand_rounding(False)
    pos, cell, z = cluster_system()
    sl = _owned_slice(world, rank)
    pipes = {}
    records = []
    for gradient, local, chunk in arms:
        if gradient not in pipes:
            pipes[gradient] = dense_heads_pipeline(SPEC if gradient else DSPEC)
        step = DomainStep(pipes[gradient], rank, world, options=options(row_chunk_size=chunk))
        if local:
            args = (pos[sl].contiguous(), z[sl].contiguous(), N, cell, FREE, DATASET)
            out = step.run_gradient_local(*args) if gradient else step.run_local(*args)
        else:
            args = (pos, cell, FREE, z, DATASET)
            out = step.run_gradient(*args) if gradient else step.run(*args)
        records.append((rank, out.energy, out.forces, out.ctx.row0, out.ctx.nr, out.n_halo))
    put_by_value(queue, records)


def _run_dense(world, *arms):
    """The records of every arm, one spawn: ``[records of arm 0, ...]``, each sorted by row0."""
    per_rank = run_ranks(_dense_worker, world, list(arms))
    return [sorted((r[i] for r in per_rank), key=lambda rec: rec[3]) for i in range(len(arms))]


def _check_dense(rows, gradient, world, *, local=False):
    e_ref, f_ref = _dense_reference(gradient=gradient)
    for r in rows:
        assert float((r[1] - e_ref).abs().max() / e_ref.abs().max()) < 1e-5
        assert r[5] > 0 or world == 1
    f_all = _gather_forces(rows, f_ref.shape)
    if gradient:
        assert float((f_all - f_ref).norm() / f_ref.norm()) < 4e-3
        assert local or float((f_all - f_ref).abs().max() / f_ref.abs().max()) < 1e-2
    else:
        assert float((f_all - f_ref).abs().max() / f_ref.abs().max()) < 1e-4


def test_dense_heads_step_matches_the_single_rank_pipeline():
    """A NON-PERIODIC cluster with the dense attention heads live (rect attention over the dense columns, the rect tile CSR, halo reach = the dense cutoff): the 2-rank direct forward equals the single-rank pipeline
    (``dense_dead = False``), with the chunk-local key side (chunk 128: the chunk columns include the dense reach, the column tiles of the rank's rect tile CSR) and as the OWNED-INPUT step (each rank holds only its
    atoms; the neighbor exchange reaches the dense cutoff; the attention-layout rect tile CSR is built on the local columns)."""
    chunked, local = _run_dense(2, (False, False, 128), (False, True, 0))
    _check_dense(chunked, False, 2)
    _check_dense(local, False, 2, local=True)


def test_dense_heads_step_on_one_rank_with_a_moved_back_chunk_matches_the_single_rank_pipeline():
    """One rank, chunk 384 of the 512 rows (the last chunk moved back): the chunk columns include the dense reach, and the direct forward equals the single-rank pipeline."""
    (rows,) = _run_dense(1, (False, False, 384))
    _check_dense(rows, False, 1)


def test_dense_heads_gradient_step_matches_the_single_rank_pipeline():
    """The GRADIENT step of a non-periodic cluster with the dense attention heads live: the dense heads' column-sized dpos travels back to the owners through the reverse exchange (the layer backward's reverse-pack /
    reverse-exchange block) and lands in the owners' position gradient: energy and forces of 2 ranks equal the single-rank gradient pipeline, with global input and with owned input only."""
    global_input, local = _run_dense(2, (True, False, 0), (True, True, 0))
    _check_dense(global_input, True, 2)
    _check_dense(local, True, 2, local=True)
