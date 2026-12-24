# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The tiles route (contract v3) executes its attention forward AND backward on a real export (GPU, Blackwell): one gradient step of a ~1000-atom periodic box on the release runtime with ``periodic_route="tiles"`` and strict release, so ``PeriodicTileAttn.fwd`` / ``.bwd`` (the paths the periodic dense profiling-skip branches used to guard) run, the tables backward bundle serves the table cotangents, and the forces / stress come back finite and translation invariant."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

# The native checkpoint (a model.safetensors of a gradient model) comes from the environment only (no site default: the tests
# ship): CHI_TEST_V3_EXPORT, else CHI_GATE_GRAD_EXPORT. Unset: EXPORT is not a file and the tests skip.
EXPORT = Path(
    os.path.expandvars(
        os.environ.get("CHI_TEST_V3_EXPORT")
        or os.environ.get("CHI_GATE_GRAD_EXPORT")
        or "/nonexistent/CHI_TEST_V3_EXPORT-unset"
    )
)
DATASET_ID = 22  # the OMol slot (dense heads live, periodic)


def _potential(dev):
    """The network of the native checkpoint at EXPORT: the model ``load_release`` serves."""
    from nvalchemi_models.models.chi import ChiModel

    return ChiModel.from_checkpoint(str(EXPORT), device=dev).potential


def _box(n_side: int = 10, jitter: float = 0.3):
    n = n_side**3
    a = (1.0 / 0.1) ** (1 / 3)  # the liquid density, atoms / A^3
    g = torch.Generator().manual_seed(1)
    ijk = (
        torch.stack(torch.meshgrid(*[torch.arange(n_side)] * 3, indexing="ij"), -1)
        .reshape(-1, 3)
        .double()
    )
    pos = (ijk + 0.5) * a + (torch.rand(n, 3, generator=g, dtype=torch.float64) - 0.5) * 2 * jitter
    z = torch.where(torch.arange(n) % 3 == 0, 8, 1)
    return pos, torch.eye(3, dtype=torch.float64) * (n_side * a), z


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA only")
def test_tiles_route_runs_attention_forward_and_backward_with_the_tables_bwd_bundle():
    if not EXPORT.is_file():
        pytest.skip(f"no native checkpoint at {EXPORT} (set CHI_TEST_V3_EXPORT)")
    from nvalchemi_models.models.chi._backends.cute import load_release
    from nvalchemi_models.models.chi._backends.cute.periodic_dense import route as pd
    from nvalchemi_models.models.chi._backends.cute.periodic_dense import tiles as pt
    from tests.models.chi._batches import system_data
    from tests.models.chi._systems import pack_systems

    if pt.load("tbwd") is None or pt.load("fwd") is None or pt.load("bwd") is None:
        pytest.skip(
            f"a v3 bundle did not load: {[pt.backend_error(w) for w in ('build', 'fwd', 'bwd', 'tbwd')]}"
        )
    dev = torch.device("cuda")
    pos, cell, z = _box()
    n = int(pos.shape[0])
    rt = load_release(
        _potential(dev), True, dev, dense_periodic="image_sum", periodic_route="tiles"
    )
    names = sorted(set(rt.model.config.dataset_list))
    data = system_data(
        positions=pos.to(dev, torch.float32), atomic_numbers=z.to(dev), cell=cell.reshape(1, 3, 3).to(dev, torch.float32),
        pbc=torch.ones(1, 3, dtype=torch.bool, device=dev), charge=torch.zeros(1, 1, device=dev), spin=torch.ones(1, 1, device=dev),
        energy=torch.zeros(1, 1, device=dev), forces=torch.zeros(n, 3, device=dev),
    )  # fmt: skip
    data.add_system_property(
        "dataset_id", torch.full((1, 1), DATASET_ID, dtype=torch.long, device=dev)
    )
    batch = pack_systems(data, -(-n // 128) * 128, dataset_name=names[DATASET_ID])
    batch = batch.to(dev) if hasattr(batch, "to") else batch
    before = int(pd.ROUTE_LOG.get("dense_bwd_tiles_calls", 0))
    out = rt.predict(batch, structure_key=0)
    step = rt._pd_step
    assert step._call_route == "tiles", step._call_route
    assert int(pd.ROUTE_LOG.get("dense_bwd_tiles_calls", 0)) > before, (
        "the tiles route's attention backward did not run"
    )
    assert str(pd.ROUTE_LOG.get("dense_fwd", "")).startswith("tiles"), pd.ROUTE_LOG.get("dense_fwd")
    assert "periodic_pair_tiles_build_backward" in str(pd.ROUTE_LOG.get("dense_bwd", "")), (
        pd.ROUTE_LOG.get("dense_bwd")
    )
    forces = out.forces if hasattr(out, "forces") else out["forces"]
    energy = out.energy if hasattr(out, "energy") else out["energy"]
    assert bool(torch.isfinite(forces).all()) and bool(torch.isfinite(energy).all())
    f = forces.reshape(-1, 3)[:n].double()
    assert float(f.sum(0).abs().max()) < 5e-3 * float(f.abs().max()) * (n**0.5), (
        "net force: the table cotangents lost translation invariance"
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA only")
@pytest.mark.parametrize(
    ("first", "second"),
    [
        # each case: padded rows in call order; the tables held at call 3; safe / unsafe on the pre-fix tree
        (
            10,
            12,
        ),  # 1,024 -> 1,792 -> 1,024: call 3 holds 1,792-row tables (LARGER): safe (stale slack, correct results)
        (
            12,
            10,
        ),  # 1,792 -> 1,024 -> 1,792: call 3 holds 1,024-row tables (SMALLER): unsafe (the build writes past rowptr's end)
        (
            26,
            20,
        ),  # 17,664 -> 8,064 -> 17,664: call 3 holds 8,064-row tables (SMALLER), TR 138 > 127: unsafe, crosses rowptr's 512 B block (nightly)
    ],
    ids=["held_larger", "held_smaller", "held_smaller_tr138"],
)
def test_tiles_tables_follow_the_atom_count_across_structures(first, second):
    """One runtime serving N1 -> N2 -> N1, each N2's tables allocated at N1's capacities (the failure condition: equal bucketed
    capacities): the held tile tables are dropped when they were built for another atom count (rowptr is (1, TR + 1)), counted in
    ``ROUTE_LOG["tiles_rebuilt_for_n"]``, and the third call's forces equal a fresh runtime's."""
    if torch.cuda.get_device_capability()[0] < 10 and first * first * first > 16384:
        pytest.skip(
            "H / A: the 17,664-row high-precision teacher cell is past the sm80 high-precision tiles range (16,384 rows) and the H100 teacher high-precision memory budget"
        )
    if not EXPORT.is_file():
        pytest.skip(f"no native checkpoint at {EXPORT} (set CHI_TEST_V3_EXPORT)")
    from nvalchemi_models.models.chi._backends.cute.periodic_dense import tiles as pt

    if pt.load("tbwd") is None or pt.load("fwd") is None or pt.load("bwd") is None:
        pytest.skip(
            f"a v3 bundle did not load: {[pt.backend_error(w) for w in ('build', 'fwd', 'bwd', 'tbwd')]}"
        )
    # its own process: module-level kernel
    # workspaces, inferred), which starved later tests in a shared pytest process
    repo = Path(__file__).resolve().parents[6]
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        [str(repo / "src"), str(repo), env.get("PYTHONPATH", "")]
    ).rstrip(os.pathsep)
    p = subprocess.run(  # noqa: S603  the test runs our own tool / interpreter (fixed argv)
        [sys.executable, "-m", "tests.models.chi.backends.cute.periodic_dense._tiles_stale_n_probe", str(first), str(second)],
        cwd=repo, env=env, capture_output=True, text=True, timeout=1800,
    )  # fmt: skip
    assert p.returncode == 0 and "PROBE ok" in p.stdout, (
        f"rc={p.returncode}\n{p.stdout[-3000:]}\n{p.stderr[-3000:]}"
    )


def _predict_box(rt, pos, cell, z, names):
    """Energy (fp64 sum) and forces (fp64, caller order) of one periodic box on the OMol slot."""
    from tests.models.chi._batches import system_data
    from tests.models.chi._systems import pack_systems

    dev = torch.device("cuda")
    n = int(pos.shape[0])
    data = system_data(
        positions=pos.to(dev, torch.float32), atomic_numbers=z.to(dev), cell=cell.reshape(1, 3, 3).to(dev, torch.float32),
        pbc=torch.ones(1, 3, dtype=torch.bool, device=dev), charge=torch.zeros(1, 1, device=dev), spin=torch.ones(1, 1, device=dev),
        energy=torch.zeros(1, 1, device=dev), forces=torch.zeros(n, 3, device=dev),
    )  # fmt: skip
    data.add_system_property(
        "dataset_id", torch.full((1, 1), DATASET_ID, dtype=torch.long, device=dev)
    )
    batch = pack_systems(data, -(-n // 128) * 128, dataset_name=names[DATASET_ID])
    batch = batch.to(dev) if hasattr(batch, "to") else batch
    out = rt.predict(batch, structure_key=n)
    energy = out.energy if hasattr(out, "energy") else out["energy"]
    forces = out.forces if hasattr(out, "forces") else out["forces"]
    return float(energy.double().sum()), forces.reshape(-1, 3)[:n].double()


def _replicate(pos, cell, z, k: int):
    """The k x k x k supercell, replica-major (the first n atoms are the home cell)."""
    shifts = (
        torch.stack(torch.meshgrid(*[torch.arange(k)] * 3, indexing="ij"), -1)
        .reshape(-1, 3)
        .double()
    )
    big = (pos.unsqueeze(0) + (shifts @ cell).unsqueeze(1)).reshape(-1, 3)
    return big, cell * k, z.repeat(len(shifts))


SC_BOUND_FLOORS = 2.0  # multiples of the fp32 summation floor (see the wide-box test)


def _supercell_residual(n_side: int):
    """``((E(2x2x2) - 8 E(cell)) / N in eV / atom, the max force difference of the home replica, the energy noise floor in eV / atom)``,
    high precision, image_sum. The floor is the fp32 rounding of the per-atom energies summed over the supercell: ``|E / N| 2^-24``
    (half an ulp of one atom's energy) over ``sqrt(N)`` independent atoms."""
    from nvalchemi_models.models.chi._backends.cute import load_release

    dev = torch.device("cuda")
    rt = load_release(_potential(dev), True, dev, dense_periodic="image_sum")
    names = sorted(set(rt.model.config.dataset_list))
    pos, cell, z = _box(n_side)
    e1, f1 = _predict_box(rt, pos, cell, z, names)
    big, cell2, z2 = _replicate(pos, cell, z, 2)
    e8, f8 = _predict_box(rt, big, cell2, z2, names)
    n8 = int(big.shape[0])
    floor = abs(e8 / n8) * 2.0**-24 / n8**0.5
    return (e8 - 8 * e1) / n8, float((f8[: pos.shape[0]] - f1).abs().max()), floor


def _print_supercell(de: float, df: float, floor: float) -> None:
    sm = "".join(map(str, torch.cuda.get_device_capability()))
    print(
        f"SUPERCELL sm_{sm} de={de:.6e} eV/atom floor={floor:.6e} de/floor={abs(de) / floor:.3f} bound_floors={SC_BOUND_FLOORS:g} dF={df:.3e}",
        flush=True,
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA only")
def test_periodic_dense_supercell_identity_on_a_long_range_box():
    """A 12.9 A liquid-density box (every cell width >= twice the 6 A list window: no atom has two images inside it) and its 2 x 2 x 2:
    ``|E(2x2x2) - 8 E(cell)| / N < SC_BOUND_FLOORS`` summation floors, and the home replica's forces equal to 1e-3 eV / A (high precision,
    image_sum, the periodic dense route). The residual is the fp32 rounding of the per-atom energies, which the fp64 sum does not remove:
    the floor is ``2^-24 |E / N| / sqrt(N)``, 9.9e-7 eV / atom here (E / N = -690 eV). Measured offset, 1728 atoms: GB300 5.23e-7,
    A100 6.15e-7, H100 6.36e-7 eV / atom (0.53 to 0.64 floors). The bound is 2 floors, 3x above the largest and 10x to 30x below the
    image-merge effect of a narrower cell that a regression of the image handling brings back (2e-5 to 6e-5 eV / atom)."""
    if not EXPORT.is_file():
        pytest.skip(f"no native checkpoint at {EXPORT} (set CHI_TEST_V3_EXPORT)")
    de, df, floor = _supercell_residual(6)
    _print_supercell(de, df, floor)
    assert abs(de) < SC_BOUND_FLOORS * floor, (
        f"supercell identity: {de * 1e3:.3e} meV / atom against {SC_BOUND_FLOORS:g} x the {floor * 1e3:.3e} meV / atom summation floor"
    )
    assert df < 1e-3, f"supercell forces: max |dF| {df:.3e} eV / A"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA only")
@pytest.mark.xfail(
    strict=False,
    reason="known property, not a defect of this route: the list heads' pair form merges a column atom's images inside the 6 A window "
    "(one floor on the summed image weights, one taper at the nearest image), so a cell narrower than ~12 A is not supercell-"
    "invariant at the 1e-2 meV / atom level for weights that put mass on taper-zone images; this test turns XPASS if the model's "
    "list contract changes to one entry per image",
)
def test_periodic_dense_supercell_identity_on_a_narrow_box():
    """A 6.5 A box (two images of one atom inside the 6 A list window) and its 2 x 2 x 2, the same bound as the wide box."""
    if not EXPORT.is_file():
        pytest.skip(f"no native checkpoint at {EXPORT} (set CHI_TEST_V3_EXPORT)")
    de, df, floor = _supercell_residual(3)
    _print_supercell(de, df, floor)
    assert abs(de) < SC_BOUND_FLOORS * floor, (
        f"supercell identity: {de * 1e3:.3e} meV / atom against {SC_BOUND_FLOORS:g} x the {floor * 1e3:.3e} meV / atom summation floor"
    )
    assert df < 1e-3, f"supercell forces: max |dF| {df:.3e} eV / A"
