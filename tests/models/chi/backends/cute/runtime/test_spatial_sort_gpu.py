# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU cell of the release spatial sort: a RANDOM-order input and the SAME system pre-sorted give the same internal order, hence the same outputs; forces come back in the caller's order; ``spatial_sort=False`` keeps the caller's order and agrees to rounding."""

from __future__ import annotations

import functools
import math
import sys
from pathlib import Path

import pytest
import torch

from tests.models.chi._optimized import optimized

REPO = Path(__file__).resolve().parents[6]
sys.path[:0] = [str(REPO / "src"), str(REPO)]


def _skip_reason() -> str | None:
    if not torch.cuda.is_available():
        return "CUDA needed"
    from nvalchemi_models.models.chi._backends.cute.spec import kernel_package

    return None if kernel_package()[0] is not None else "release kernel package unavailable"


pytestmark = pytest.mark.skipif(_skip_reason() is not None, reason=_skip_reason() or "")


def _cluster(n_side: int = 3, device="cuda"):
    """n_side^3 benzene molecules on an 8 A grid (324 atoms for 3): one non-periodic system above one tile."""
    r_c, r_h = 1.397, 2.481
    ang = torch.arange(6) * math.pi / 3
    mol = torch.cat(
        [
            torch.stack([r_c * ang.cos(), r_c * ang.sin(), torch.zeros(6)], 1),
            torch.stack([r_h * ang.cos(), r_h * ang.sin(), torch.zeros(6)], 1),
        ]
    )
    z = torch.tensor([6] * 6 + [1] * 6)
    grid = (
        torch.stack(torch.meshgrid(*([torch.arange(n_side)] * 3), indexing="ij"), -1).reshape(-1, 3)
        * 8.0
    )
    g = torch.Generator().manual_seed(0)
    pos = (
        mol[None] + grid[:, None] + 150.0 + 0.03 * torch.randn(grid.shape[0], 12, 3, generator=g)
    ).reshape(-1, 3)
    return pos.float(), z.repeat(grid.shape[0])


def _batch(pos, z, device="cuda"):
    from tests.models.chi._batches import stack_systems, system_data
    from tests.models.chi._release_fakes import chi_inputs

    n = pos.shape[0]
    data = system_data(
        positions=pos.to(device),
        atomic_numbers=z.to(device),
        cell=(torch.eye(3) * 300.0).unsqueeze(0).to(device),
        pbc=torch.zeros(1, 3, dtype=torch.bool).to(device),
        charge=torch.zeros(1, 1, device=device),
        energy=torch.zeros(1, 1, device=device),
        forces=torch.zeros(n, 3, device=device),
    )
    return chi_inputs(stack_systems([data], device=device))


@functools.cache
def _network():
    """A random-weight gradient model at the shipped embedding dims and a release width (one set of weights for every run)."""
    import tests.models.chi._v3_builders as vb
    from tests.models.chi._systems import builder_args

    args = builder_args(
        n_atoms=324,
        mode="molecule",
        grad_force=True,
        hidden=768,
        intermediate=3072,
        layers=2,
        num_heads=8,
    )
    args.init_params = True
    torch.manual_seed(0)
    return vb.build_shipped_model(args).eval()


def _run(pos, z, **opts):
    """Two calls of a fresh native model (kernel path, high-precision) on the same structure; ``opts`` are ``OptimizedOptions`` fields."""
    from tests.models.chi._release_fakes import _native

    w, snap = optimized(_native(_network(), device="cuda", high_precision=True))
    rt = snap._ensure_runtime(w._call_model.periodic_route)
    for k, v in opts.items():
        setattr(rt.options, k, v)
    with torch.no_grad():
        # clone: a gradient head's energy / forces are per-structure persistent buffers the next call of the same composition
        # overwrites, so an un-cloned ``out`` would alias ``out2`` and the run-to-run floor below would be 0 by construction
        out = {k: v.clone() for k, v in w(_batch(pos, z)).items()}
        out2 = {
            k: v.clone() for k, v in w(_batch(pos, z)).items()
        }  # the replay path of the same structure
    return out, out2


def test_random_order_equals_presorted_and_forces_are_unpermuted():
    from nvalchemi_models.models.chi._backends.cute.spatial_sort import (
        hilbert_system_order,
    )

    pos, z = _cluster()
    cell = (torch.eye(3) * 300.0).unsqueeze(0)
    pbc = torch.zeros(1, 3, dtype=torch.bool)
    sysid = torch.zeros(pos.shape[0], dtype=torch.long)
    order = hilbert_system_order(pos, sysid, cell, pbc)  # the internal order
    shuf = torch.randperm(pos.shape[0], generator=torch.Generator().manual_seed(7))
    rand_o, _ = _run(pos[shuf], z[shuf])
    pre_o, pre_o2 = _run(pos[order], z[order])
    assert torch.equal(
        rand_o["energy"], pre_o["energy"]
    )  # same internal order -> the same energy, bit for bit
    # forces: the caller's rows. rand_o[i] belongs to atom shuf[i]; pre_o[j] to atom order[j]
    f_rand = torch.empty_like(rand_o["forces"])
    f_rand[shuf] = rand_o["forces"]
    f_pre = torch.empty_like(pre_o["forces"])
    f_pre[order] = pre_o["forces"]
    # Same internal order -> the same kernels on the same data. The ENERGY is bitwise (deterministic forward). The forces of a gradient head come
    # from the release backward whose fp32 atomics add in a run-dependent order, so two runs of even the SAME input differ by a few ulp: the bound
    # is the run-to-run floor of the pre-sorted input itself (its second call), not zero.
    floor = (pre_o["forces"] - pre_o2["forces"]).abs().max().item()
    print(
        f"spatial_sort: run-to-run floor {floor:.3e}, random vs presorted {(f_rand - f_pre).abs().max().item():.3e} eV/A"
    )
    assert (f_rand - f_pre).abs().max().item() <= 2.0 * floor + 1e-6


def test_opt_out_keeps_the_caller_order_and_agrees_to_rounding():
    pos, z = _cluster()
    shuf = torch.randperm(pos.shape[0], generator=torch.Generator().manual_seed(9))
    on, _ = _run(pos[shuf], z[shuf])
    off, _ = _run(pos[shuf], z[shuf], spatial_sort=False)
    assert abs(float(on["energy"]) - float(off["energy"])) < 1e-3
    assert (on["forces"] - off["forces"]).abs().max().item() < 5e-3
