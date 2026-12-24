# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The periodic dense tiles route's forces against the torch reference and against a finite difference of its own energy.

The other tiles-route tests compare the native-head backward with the padded 12-head one bitwise, or check that forces are finite and translation
invariant; a backward that is wrong the same way in both passes them. This test compares against an independent result, on any GPU architecture:

* ``forces``: the optimized route (``periodic_route='tiles'``) against ``release_bundles='reference'`` (the torch reference), same model object, same
  cell, on a 64-atom NaCl cell and an 81-atom water box (both pad to 128 rows) and a 216-atom NaCl cell (pads to 256 rows), each rattled so the forces
  are not zero by symmetry. Bounds (rms / max, eV / A): ``F_TOL`` below, one pair per precision class.
* ``fd`` (high precision only): the optimized forces of atom 0 and of the atom with the largest force against the central difference (step
  ``FD_H``) of the OPTIMIZED energy, bound ``FD_TOL``.

Which model: with ``CHI_TEST_V3_EXPORT`` (else ``CHI_GATE_GRAD_EXPORT``) naming a native gradient checkpoint, that checkpoint on the OMol slot; without it, a
random-weight small-shaped model (8 heads: 4 list + 4 dense, 2 layers, shipped embedding dims) built in the test, scaled (up or down) so that the reference forces are of order
``FORCE_TARGET`` eV / A. The backward under test is structural (it depends on the cell size and the head count, not on trained weights), so both models exercise it.
Needs a CUDA device.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest
import torch

EXPORT = Path(
    os.path.expandvars(
        os.environ.get("CHI_TEST_V3_EXPORT")
        or os.environ.get("CHI_GATE_GRAD_EXPORT")
        or "/nonexistent/CHI_TEST_V3_EXPORT-unset"
    )
)
NATIVE_DATASET_ID = 22  # index of the OMol dataset in the checkpoint's sorted dataset list: the slot whose dense heads are live on periodic cells
# eV / A, optimized vs reference. Bounds sit above the observed noise of each class on GB300 and H100 (high precision rms <= 1.8e-5, default rms <= 2.4e-3) and far below a wrong backward.
F_TOL = {True: (5e-4, 5e-3), False: (5e-3, 3e-2)}  # high_precision -> (rms, max)
FD_H = 5e-3  # A
FORCE_TARGET = 0.3  # eV / A: rms reference force the random-weight model is scaled to (a wrong backward gives errors of order 1 or more)
FD_TOL = 2e-2  # eV / A


def _rocksalt(k: int, a: float = 5.64, rattle: float = 0.15, seed: int = 3):
    """k x k x k conventional rocksalt cells (8 k^3 atoms), rattled; returns (pos, cell, z) in fp64."""
    base = torch.tensor(
        [[0, 0, 0], [0.5, 0.5, 0], [0.5, 0, 0.5], [0, 0.5, 0.5]], dtype=torch.float64
    )
    sites = []
    for i in range(k):
        for j in range(k):
            for m in range(k):
                shift = torch.tensor([i, j, m], dtype=torch.float64)
                for b in base:
                    sites.append(((b + shift) * a, 11))  # Na
                    sites.append(((b + shift + torch.tensor([0.5, 0.0, 0.0])) * a, 17))  # Cl
    pos = torch.stack([p for p, _ in sites])
    z = torch.tensor([q for _, q in sites])
    g = torch.Generator().manual_seed(seed)
    pos = pos + (torch.rand(pos.shape, generator=g, dtype=torch.float64) - 0.5) * 2 * rattle
    return pos, torch.eye(3, dtype=torch.float64) * (k * a), z


def _water_box(n_side: int = 3, spacing: float = 3.1, seed: int = 5):
    """n_side^3 water molecules on a grid, random orientations (3 n_side^3 atoms)."""
    g = torch.Generator().manual_seed(seed)
    hh = torch.tensor([[0.757, 0.586, 0.0], [-0.757, 0.586, 0.0]], dtype=torch.float64)
    pos, z = [], []
    for i in range(n_side):
        for j in range(n_side):
            for m in range(n_side):
                q, _ = torch.linalg.qr(torch.randn(3, 3, generator=g, dtype=torch.float64))
                o = (torch.tensor([i, j, m], dtype=torch.float64) + 0.5) * spacing
                pos += [o, *(o + hh @ q.T)]
                z += [8, 1, 1]
    return (
        torch.stack(pos),
        torch.eye(3, dtype=torch.float64) * (n_side * spacing),
        torch.tensor(z),
    )


CELLS = {
    "nacl64": lambda: _rocksalt(2),  # 64 atoms -> 128 rows
    "water81": _water_box,  # 81 atoms -> 128 rows
    "nacl216": lambda: _rocksalt(3),  # 216 atoms -> 256 rows
}


def _predict(rt, pos, cell, z, names, key, ds_id):
    """Energy (fp64 sum) and forces (fp64, caller order) of one periodic cell on the OMol slot."""
    from tests.models.chi._batches import system_data
    from tests.models.chi._systems import pack_systems

    dev = torch.device("cuda")
    n = int(pos.shape[0])
    data = system_data(
        positions=pos.to(dev, torch.float32), atomic_numbers=z.to(dev), cell=cell.reshape(1, 3, 3).to(dev, torch.float32),
        pbc=torch.ones(1, 3, dtype=torch.bool, device=dev), charge=torch.zeros(1, 1, device=dev), spin=torch.ones(1, 1, device=dev),
        energy=torch.zeros(1, 1, device=dev), forces=torch.zeros(n, 3, device=dev),
    )  # fmt: skip
    data.add_system_property("dataset_id", torch.full((1, 1), ds_id, dtype=torch.long, device=dev))
    batch = pack_systems(data, -(-n // 128) * 128, dataset_name=names[ds_id])
    batch = batch.to(dev) if hasattr(batch, "to") else batch
    out = rt.predict(batch, structure_key=key)
    energy = out.energy if hasattr(out, "energy") else out["energy"]
    forces = out.forces if hasattr(out, "forces") else out["forces"]
    return float(energy.double().sum()), forces.reshape(-1, 3)[:n].double().cpu()


def _random_model(dev):
    """The random-weight small-shaped gradient model (8 heads: 4 list + 4 dense, 2 layers) on the shipped embedding dims."""
    from tests.models.chi import _v3_builders as vb

    args = vb.builder_args(
        hidden=1024, intermediate=4096, layers=2, num_heads=8, grad_force=True, mode="crystal",
        dense_heads="on", n_padded=256,
    )  # fmt: skip
    args.init_params = True  # random weights, correctness only (the builders' opt-in)
    torch.manual_seed(0)
    model = vb.build_shipped_model(args).to(dev).eval()
    model.requires_grad_(False)
    return model


def _scale_forces(model, factor: float) -> list[str]:
    """Multiply the heads' denormalisation scale (``rmsd_table``) by ``factor``: energy and forces scale with it; returns the buffers it scaled."""
    hit = []
    with torch.no_grad():
        for name, buf in model.named_buffers():
            if name.endswith("rmsd_table"):
                buf.mul_(factor)
                hit.append(name)
    return hit


def _runtimes(high_precision: bool):
    from nvalchemi_models.models.chi._backends.cute import load_release
    from nvalchemi_models.models.chi._backends.cute.periodic_dense import tiles as pt

    if pt.load("tbwd") is None or pt.load("fwd") is None or pt.load("bwd") is None:
        pytest.skip(
            f"a tiles bundle did not load: {[pt.backend_error(w) for w in ('build', 'fwd', 'bwd', 'tbwd')]}"
        )
    dev = torch.device("cuda")
    if EXPORT.is_file():
        from nvalchemi_models.models.chi import ChiModel

        potential = ChiModel.from_checkpoint(str(EXPORT), device=dev).potential
        ds_id = NATIVE_DATASET_ID
    else:
        potential, ds_id = _random_model(dev), 0
    # the reference (path 1) reads the model's own dense_periodic; the checkpoint says plain, which refuses periodic samples
    object.__setattr__(potential.config, "dense_periodic", "image_sum")

    def build():
        opt = load_release(
            potential, high_precision, dev, dense_periodic="image_sum", periodic_route="tiles", cuda_graph=False,
        )  # fmt: skip
        ref = load_release(
            potential, high_precision, dev, dense_periodic="image_sum", release_bundles="reference"
        )
        return opt, ref, sorted(set(opt.model.config.dataset_list))

    opt, ref, names = build()
    if not EXPORT.is_file():
        pos, cell, z = CELLS["nacl64"]()
        rms = float(_predict(ref, pos, cell, z, names, key=0, ds_id=ds_id)[1].pow(2).mean().sqrt())
        hit = _scale_forces(potential, FORCE_TARGET / max(rms, 1e-12))
        print(f"FORCE_SCALE reference rms {rms:.3e} eV / A, scaled buffers {hit}", flush=True)
        if hit:
            opt, ref, names = build()
    return opt, ref, names, ds_id


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA only")
@pytest.mark.parametrize("high_precision", [True, False], ids=["high_precision", "default"])
@pytest.mark.parametrize("cell_id", list(CELLS))
def test_tiles_forces_match_the_torch_reference_and_their_own_energy(cell_id, high_precision):
    from nvalchemi_models.models.chi._backends.cute.periodic_dense import route as pd

    opt, ref, names, ds_id = _runtimes(high_precision)
    pos, cell, z = CELLS[cell_id]()
    n = int(pos.shape[0])
    e_opt, f_opt = _predict(opt, pos, cell, z, names, key=n, ds_id=ds_id)
    assert opt._pd_step._call_route == "tiles", opt._pd_step._call_route
    assert int(pd.ROUTE_LOG.get("dense_bwd_tiles_calls", 0)) > 0, "the tiles backward did not run"
    e_ref, f_ref = _predict(ref, pos, cell, z, names, key=n, ds_id=ds_id)
    assert torch.isfinite(f_opt).all() and torch.isfinite(f_ref).all()

    d = f_opt - f_ref
    rms, mx = float(d.pow(2).mean().sqrt()), float(d.abs().max())
    print(
        f"FORCE_CELL {cell_id} {'high_precision' if high_precision else 'default'} "
        f"sm_{''.join(map(str, torch.cuda.get_device_capability()))} n={n} rms={rms:.3e} max={mx:.3e} "
        f"Fref_rms={float(f_ref.pow(2).mean().sqrt()):.4f} E_opt={e_opt:.8f} E_ref={e_ref:.8f}",
        flush=True,
    )
    scale = (
        f"|F_ref| rms {float(f_ref.pow(2).mean().sqrt()):.4f} max {float(f_ref.abs().max()):.4f}"
    )
    assert rms < F_TOL[high_precision][0] and mx < F_TOL[high_precision][1], (
        f"{cell_id} ({torch.cuda.get_device_name()}, sm_{''.join(map(str, torch.cuda.get_device_capability()))}, "
        f"{'high_precision' if high_precision else 'default'}): optimized vs reference forces rms {rms:.3e} "
        f"max {mx:.3e} eV / A; {scale}; E opt {e_opt:.8f} ref {e_ref:.8f}"
    )

    if not high_precision:
        return
    # the optimized forces against a central finite difference of the optimized energy (the side that matches its own energy is right)
    atoms = sorted({0, int(f_opt.norm(dim=1).argmax())})
    worst = 0.0
    for i in atoms:
        for c in range(3):
            es = []
            for sgn in (1.0, -1.0):
                p2 = pos.clone()
                p2[i, c] += sgn * FD_H
                es.append(_predict(opt, p2, cell, z, names, key=n, ds_id=ds_id)[0])
            fd = -(es[0] - es[1]) / (2 * FD_H)
            worst = max(worst, abs(fd - float(f_opt[i, c])))
    print(f"FORCE_FD {cell_id} h={FD_H:g} atoms={atoms} max|fd-an|={worst:.3e}", flush=True)
    assert worst < FD_TOL, (
        f"{cell_id} ({torch.cuda.get_device_name()}): the optimized forces are not the gradient of the optimized energy: "
        f"max |fd - analytic| {worst:.3e} eV / A over atoms {atoms}"
    )
