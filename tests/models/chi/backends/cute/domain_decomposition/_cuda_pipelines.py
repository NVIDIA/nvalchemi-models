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
"""Plumbing of the GPU domain-decomposition tests: NCCL ranks (one GPU per rank) that report results, skips and tracebacks to the parent, the
release-shaped small model the tests run (random weights, the fused-embedding gate's shapes: the native plans refuse anything outside it) loaded through the
optimized loader, the 512-atom systems, the single-rank reference the multi-rank step is compared with, and the difference measures every GPU test prints."""

from __future__ import annotations

import contextlib
import datetime
import os
import queue as queue_module
import tempfile
import traceback
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

import nvalchemi_models.models.chi._backends.cute.planning as R
from nvalchemi_models.models.chi._backends.cute import load_release
from nvalchemi_models.models.chi._backends.cute.domain_decomposition.options import (
    DomainDecompositionOptions,
)
from nvalchemi_models.models.chi._backends.cute.domain_decomposition.refusals import (
    ArchitectureRefused,
)
from nvalchemi_models.models.chi._backends.cute.domain_decomposition.step import arch_error
from tests.models.chi import _v3_builders as vb
from tests.models.chi.backends.cute.domain_decomposition._ranks import get_by_value, put_by_value

__all__ = [
    "N",
    "PRECISIONS",
    "Diffs",
    "Tolerances",
    "build_pipeline",
    "check",
    "cluster_system",
    "crystal_atoms",
    "crystal_system",
    "device_inputs",
    "emit",
    "measure",
    "needs_gpus",
    "options",
    "run_cuda_ranks",
    "single_rank_reference",
    "tolerances",
]

PRECISIONS = ("high_precision", "default")
# The model: the smallest shapes inside the fused-embedding gate (``_backends/cute/embedding/fused.py::_reason``): D = 256 (a multiple of 128 in [256, 4096]), the
# shipped embedding dims (G = 2 groups, NB = 128 Gaussians, HD = 512 readout hidden, a 110-element table: ``SHIPPED_EMBED_DIMS``), list slots 128 (a multiple of
# 32 in [32, 1024]), 512 atoms (a multiple of 16), the dense cutoff 30 A. 8 heads of 128 (two groups of 4: the head envelope the list kernels are compiled for).
LAYERS, HEADS = 2, 8


def model_widths(device) -> tuple[int, int]:
    """``(hidden, intermediate)`` of the test model: 256 / 1024 on Blackwell (the smallest widths its kernels serve). The Hopper and Ampere rows kernels
    validate the widths 768, 1024, 1280 and 2048 only (the shipped models' widths), so those devices get 768 / 2048."""
    major = torch.cuda.get_device_capability(device)[0]
    return (256, 1024) if major >= 10 else (768, 2048)


N = 512  # atoms of every test system
SLOTS = 128  # the list slots of every plan (``options``)
SPACING = 2.4  # A: a simple-cubic 8 x 8 x 8 lattice (19.2 A box, ~75 neighbors inside the 6.25 A list reach: inside 128 slots)


def needs_gpus(n: int):
    """A skip mark for a test that runs ``n`` ranks of one GPU each."""
    return pytest.mark.skipif(
        torch.cuda.device_count() < n,
        reason=f"needs {n} CUDA devices, found {torch.cuda.device_count()}",
    )


# ---------------------------------------------------------------------------------------------------------------------
# ranks
# ---------------------------------------------------------------------------------------------------------------------
def _rank_main(rank, world, rendezvous, results, body, kwargs):
    """One rank: bind its GPU, join the NCCL group, run ``body(rank, world, **kwargs)`` and put ``(rank, status, payload)`` on the queue (a refusal of the
    architecture is a ``skip``, any other exception an ``error`` with its traceback: the parent never waits on a rank that has already died)."""
    status, payload = "error", ""
    try:
        torch.cuda.set_device(rank)
        dist.init_process_group(
            "nccl", init_method=f"file://{rendezvous}", rank=rank, world_size=world,
            timeout=datetime.timedelta(minutes=10), device_id=torch.device("cuda", rank),
        )  # fmt: skip
        try:
            status, payload = "ok", body(rank, world, **kwargs)
        except ArchitectureRefused as exc:
            status, payload = "skip", str(exc)
    except BaseException:  # noqa: BLE001  reported to the parent, which fails the test with it
        status, payload = "error", f"rank {rank}\n{traceback.format_exc()}"
    put_by_value(results, (rank, status, payload))
    if status == "ok":
        with contextlib.suppress(Exception):
            dist.destroy_process_group()


def run_cuda_ranks(
    body: Callable[..., Any], world: int, *, timeout: float = 1500, **kwargs: Any
) -> list[Any]:
    """Spawn ``world`` NCCL ranks (rank ``r`` on GPU ``r``) running ``body(rank, world, **kwargs)`` and return their results in rank order. A rank that
    raises fails the test with its traceback (the other ranks are terminated); a rank that reports a ``ArchitectureRefused`` skips it."""
    ctx = mp.get_context("spawn")
    results = ctx.Queue()
    got: dict[int, Any] = {}
    skipped: str | None = None
    with tempfile.TemporaryDirectory() as d:
        rendezvous = os.path.join(d, "rdv")
        procs = [
            ctx.Process(target=_rank_main, args=(r, world, rendezvous, results, body, kwargs))
            for r in range(world)
        ]
        for p in procs:
            p.start()
        try:
            while len(got) < world:
                try:
                    rank, status, payload = get_by_value(results, timeout=timeout)
                except queue_module.Empty:
                    pytest.fail(
                        f"no result from {world - len(got)} of {world} ranks in {timeout:.0f} s"
                    )
                if status == "error":
                    pytest.fail(payload, pytrace=False)
                if status == "skip":
                    skipped = payload
                got[rank] = payload
        finally:
            for p in procs:
                p.join(timeout=60)
                if p.is_alive():
                    p.terminate()
                    p.join()
    if skipped is not None:
        pytest.skip(skipped)
    return [got[r] for r in range(world)]


# ---------------------------------------------------------------------------------------------------------------------
# systems, options, pipelines on a device
# ---------------------------------------------------------------------------------------------------------------------
def _system(mode: str, seed: int, n: int = N):
    args = vb.builder_args(
        n_atoms=n, n_padded=n, mode=mode, structure="lattice", spacing=SPACING, jitter=0.05, zmax=8, seed=seed,
    )  # fmt: skip
    data = vb.make_system(args, torch.device("cpu"))
    return data["positions"], data["cell"].reshape(3, 3), data["atomic_numbers"]


def crystal_atoms(world: int, *, gradient: bool, precision: str) -> int:
    """Atoms of the crystal of a test: four ranks of a ``high_precision`` direct step own 256 rows each (that forward MLP has no kernel for 128 rows at this
    width); a step needs a multiple of 128 atoms. Every other case uses the 512-atom system."""
    return 1024 if world >= 4 and not gradient and precision == "high_precision" else N


def crystal_system(n: int = N):
    """A jittered 8 x 8 x 8 simple-cubic lattice (512 atoms, periodic 19.2 A cube) in Morton order: ``(pos, cell, z)``."""
    return _system("crystal", 0, n)


def cluster_system(n: int = N):
    """The same lattice as a non-periodic cluster (a 19.2 A cube inside the dense heads' 29 A reach: every atom sees every other): ``(pos, cell, z)``."""
    return _system("molecule", 3, n)


def options(**kw) -> DomainDecompositionOptions:
    """The step options of the tests: ``SLOTS`` list slots and an unchunked direct step unless the test says otherwise."""
    return DomainDecompositionOptions(**({"neighbor_slots": SLOTS, "row_chunk_size": 0} | kw))


def _heads(gradient: bool) -> dict:
    """A 1-slot stacked energy / force / stress head with identity normalisers: direct, or the gradient head (forces and stress from the energy)."""
    stats = {"test_ds": {"mean": 0.0, "std": 1.0}}
    norm = {"transform": "linear", "default_dataset": "test_ds", "dataset_stats": stats}
    slot = {
        "energy_task": "energy", "forces_task": "forces", "stress_task": "stress", "energy_normalizer": norm,
        "forces_normalizer": None if gradient else dict(norm), "stress_normalizer": None if gradient else dict(norm),
    }  # fmt: skip
    kind = (
        "stacked_gradient_energy_force_stress" if gradient else "stacked_direct_energy_force_stress"
    )
    return {"efs_stack": {"kind": kind, "slots": [slot]}}


def build_pipeline(kind: str, gradient: bool, precision: str, device):
    """The optimized pipeline (``OptimizedPipeline``, native kernels, the weights' device) of the random-weight release-shaped model, loaded through
    ``load_release`` in the precision class ``precision``. Every call builds the same weights (seed 0).

    ``kind='crystal'``: list heads only (the dense head group and the long-range embedding group are masked off for the dataset by the config).
    ``kind='dense'``: the dense attention heads live (a molecule-mode model), the long-range embedding group masked off for the dataset (the step serves it
    only through the list-math shortcut, which a 29 A group is outside)."""
    from nvalchemi_models.models.chi._network import ChiForAtomisticsBase
    from nvalchemi_models.models.chi._settings import ChiSettings

    if kind not in ("crystal", "dense"):
        raise ValueError(kind)
    hidden, intermediate = model_widths(device)
    args = vb.builder_args(
        hidden=hidden, intermediate=intermediate, layers=LAYERS, num_heads=HEADS, n_atoms=N, n_padded=N,
        mode="crystal" if kind == "crystal" else "molecule", grad_force=gradient,
    )  # fmt: skip
    cfg = ChiSettings(
        **{
            **vb.base_cfg(), **vb.v3_cfg(args), **vb.SHIPPED_EMBED_DIMS,
            "direct_forces": not gradient, "heads": _heads(gradient),
        }
    )  # fmt: skip
    torch.manual_seed(0)
    model = ChiForAtomisticsBase(cfg).to(device).eval()
    model.requires_grad_(False)
    pipe = load_release(
        model, high_precision=precision == "high_precision", device=device, cuda_graph=False
    ).pipeline
    err = arch_error(pipe, "build_pipeline")
    if err is not None:
        raise err
    if kind == "dense":
        gm = pipe.embedding_w["dataset_embed_group_mask"].clone()
        gm[..., 1:] = 0
        pipe.embedding_w["dataset_embed_group_mask"] = gm
    return pipe


def device_inputs(pos, cell, z, *, periodic: bool, device, sample_id=None):
    """The one-sample, one-pack input of the single-rank pipeline on ``device`` (``sample_id`` (n,): -1 = padding; default every atom real)."""
    n = int(pos.shape[0])
    sid = (
        torch.zeros(1, n, dtype=torch.int64)
        if sample_id is None
        else sample_id.reshape(1, n).to(torch.int64)
    )
    return R.EmbeddingFwdInputs(
        pos=pos.float()[None].to(device), cell=cell.float()[None].to(device),
        pbc=torch.full((1, 3), periodic, dtype=torch.bool, device=device), atomic_numbers=z[None].to(device),
        sample_id=sid.to(device), dataset_id=torch.zeros(1, dtype=torch.int64, device=device),
        charge=torch.zeros(1, device=device), spin=torch.ones(1, device=device),
    )  # fmt: skip


def single_rank_reference(pipe, pos, cell, z, *, periodic, gradient, dense_dead, sample_id=None):
    """The single-rank pipeline's ``(energy (S, K) fp64, forces (N, ...), stress or None)`` on the system, copied to the host."""
    n = int(pos.shape[0])
    inputs = device_inputs(pos, cell, z, periodic=periodic, device=pipe.device, sample_id=sample_id)
    ref = pipe.run(inputs, pipe.plan(n, 1, 1, SLOTS, gradient, dense_dead=dense_dead))
    stress = None if ref.stress is None else ref.stress.detach().cpu()
    return ref.energy.detach().double().cpu(), ref.forces[0].detach().cpu(), stress


# ---------------------------------------------------------------------------------------------------------------------
# differences and tolerances
# ---------------------------------------------------------------------------------------------------------------------
@dataclass
class Diffs:
    """Largest absolute differences of a multi-rank result from the single-rank one, and the same relative to the reference's largest magnitude
    (``f_norm``: the force error norm over the force norm)."""

    e_abs: float
    e_rel: float
    f_abs: float
    f_rel: float
    f_norm: float
    s_abs: float | None
    s_rel: float | None


def measure(energies, forces, stresses, ref_energy, ref_forces, ref_stress) -> Diffs:
    """:class:`Diffs` of the per-rank energies (every rank holds the all-reduced one), the assembled forces and the per-rank stresses (``None``: not
    compared) against the reference."""
    ref_e = ref_energy.double().reshape(-1)
    e_abs = max(float((e.double().reshape(-1) - ref_e).abs().max()) for e in energies)
    df = (forces.double() - ref_forces.double()).abs()
    s_abs = s_rel = None
    if stresses is not None and ref_stress is not None:
        ref_s = ref_stress.double()
        s_abs = max(float((s.double().reshape(ref_s.shape) - ref_s).abs().max()) for s in stresses)
        s_rel = s_abs / max(float(ref_s.abs().max()), 1e-12)
    return Diffs(
        e_abs=e_abs, e_rel=e_abs / float(ref_e.abs().max()), f_abs=float(df.max()),
        f_rel=float(df.max()) / float(ref_forces.double().abs().max()),
        f_norm=float((forces.double() - ref_forces.double()).norm() / ref_forces.double().norm()),
        s_abs=s_abs, s_rel=s_rel,
    )  # fmt: skip


def emit(capfd, label: str, d: Diffs, **info: Any) -> None:
    """Print the one-line log of a comparison (max abs differences, relative ones, extra facts), to the terminal also when output capture is on."""
    s = "n/a" if d.s_abs is None else f"{d.s_abs:.3e}"
    s_rel = "n/a" if d.s_rel is None else f"{d.s_rel:.2e}"
    extra = " ".join(f"{k}={v}" for k, v in info.items())
    line = (
        f"[domain-decomposition cuda] {label}: max|dE|={d.e_abs:.3e} max|dF|={d.f_abs:.3e} max|dS|={s} "
        f"(rel E={d.e_rel:.2e} F={d.f_rel:.2e} |dF|/|F|={d.f_norm:.2e} S={s_rel}) {extra}"
    )
    with capfd.disabled():
        print(line, flush=True)


@dataclass(frozen=True)
class Tolerances:
    """Bars on :class:`Diffs`: ``e``, ``f`` (relative to the largest reference force), ``f_norm`` (error norm over force norm), ``s`` (relative)."""

    e: float
    f: float
    f_norm: float | None
    s: float


def tolerances(precision: str, gradient: bool) -> Tolerances:
    """The bars of a comparison with the single-rank pipeline.

    ``high_precision`` (fp32 attention operands) keeps the bars of the CPU parity tests (``test_step_parity.py``): direct heads 1e-5 / 1e-4 / 1e-4 (energy /
    forces / stress), gradient heads 1e-5 energy, 4e-3 force norm and 1e-2 largest force, 2e-3 stress (the random-weight fp32 backward chain carries ~1e-3
    summation-order noise against an fp64 oracle). ``default`` (the bf16 attention operands of the production class) is bounded a priori by the operand
    rounding: a different tile or rank layout flips bf16 roundings of q / k / v (relative 2^-8 each), so the bars are 5e-3 energy, 5e-2 largest force,
    2e-2 force norm, 5e-2 stress; tighten them from the first log of numbers."""
    if precision == "high_precision":
        return Tolerances(
            1e-5, 1e-2 if gradient else 1e-4, 4e-3 if gradient else None, 2e-3 if gradient else 1e-4
        )
    return Tolerances(5e-3, 5e-2, 2e-2, 5e-2)


def check(label: str, d: Diffs, tol: Tolerances) -> None:
    assert d.e_rel < tol.e, f"{label}: energy relative difference {d.e_rel:.3e} >= {tol.e:.1e}"
    assert d.f_rel < tol.f, (
        f"{label}: largest force difference {d.f_rel:.3e} >= {tol.f:.1e} (relative)"
    )
    if tol.f_norm is not None:
        assert d.f_norm < tol.f_norm, (
            f"{label}: force norm difference {d.f_norm:.3e} >= {tol.f_norm:.1e}"
        )
    if d.s_rel is not None:
        assert d.s_rel < tol.s, f"{label}: stress relative difference {d.s_rel:.3e} >= {tol.s:.1e}"
