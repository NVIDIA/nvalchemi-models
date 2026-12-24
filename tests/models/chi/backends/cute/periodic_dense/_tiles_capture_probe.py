# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Subprocess body of ``test_periodic_tiles_capture.py`` (one precision class per process: the kernel switches are process-global)."""

from __future__ import annotations

import sys

import torch

from tests.models.chi.backends.cute.periodic_dense.test_periodic_tiles_route import (
    DATASET_ID,
    EXPORT,
    _box,
)

E_TOL = {
    "high_precision": 0.0,
    "default": 2e-5,
}  # eV / atom; high-precision bitwise
F_ABS = {
    "high_precision": 5e-5,
    "default": 5e-2,
}  # eV / A: the default-class list backward's atomics floor reaches ~1.7e-2 max


def _potential(path, dev):
    """The network of the native checkpoint at ``path`` (``ChiModel.from_checkpoint``): the model ``load_release`` serves."""
    from nvalchemi_models.models.chi import ChiModel

    return ChiModel.from_checkpoint(str(path), device=dev).potential


def main(cls: str) -> None:
    from nvalchemi_models.models.chi._backends.cute import load_release
    from nvalchemi_models.models.chi._backends.cute.periodic_dense import tiles as pt
    from tests.models.chi._batches import system_data
    from tests.models.chi._systems import pack_systems

    assert (
        pt.load("tbwd") is not None and pt.load("fwd") is not None and pt.load("bwd") is not None
    ), [pt.backend_error(w) for w in ("build", "fwd", "bwd", "tbwd")]
    dev = torch.device("cuda")
    rt = load_release(
        _potential(EXPORT, dev),
        cls == "high_precision",
        dev,
        dense_periodic="image_sum",
        periodic_route="tiles",
        cuda_graph=True,
    )
    names = sorted(set(rt.model.config.dataset_list))
    pos0, cell0, z = _box(10)
    n = int(pos0.shape[0])

    def batch(pos, cell):
        d = system_data(
            positions=pos.to(dev, torch.float32), atomic_numbers=z.to(dev), cell=cell.reshape(1, 3, 3).to(dev, torch.float32),
            pbc=torch.ones(1, 3, dtype=torch.bool, device=dev), charge=torch.zeros(1, 1, device=dev), spin=torch.ones(1, 1, device=dev),
            energy=torch.zeros(1, 1, device=dev), forces=torch.zeros(n, 3, device=dev),
            dataset_id=torch.full((1, 1), DATASET_ID, dtype=torch.long, device=dev),
        )  # fmt: skip
        return pack_systems(d, -(-n // 128) * 128, dataset_name=names[DATASET_ID])

    def ef(out):
        e = out.energy if hasattr(out, "energy") else out["energy"]
        f = out.forces if hasattr(out, "forces") else out["forces"]
        return float(e.double().reshape(-1)[0]), f.detach().double().reshape(-1, 3)[
            :n
        ].cpu().clone()

    # the eager reference: a SECOND runtime with no CUDA graph (a fresh structure_key on the graph runtime is NOT eager: the periodic dense
    # session captures from its 2nd call whatever the key -- the first version of this probe compared replays with replays,
    rt_eager = load_release(
        _potential(EXPORT, dev),
        cls == "high_precision",
        dev,
        dense_periodic="image_sum",
        periodic_route="tiles",
        cuda_graph=False,
    )

    def eager(pos, cell):
        return ef(rt_eager.predict(batch(pos, cell), structure_key=0))

    g = torch.Generator().manual_seed(7)
    L = float(cell0[0, 0])
    moved = (
        pos0 + (torch.rand(n, 3, generator=g, dtype=torch.float64) - 0.5) * 0.1 + 0.3 * L
    )  # the whole box shifted: the wrap acts
    cases = [
        ("first_replay", pos0, cell0),
        ("moved_positions", moved, cell0),
        ("changed_cell", moved * 0.99, cell0 * 0.99),
        ("overflow_rewind", moved * 0.8, cell0 * 0.8),
    ]
    refs = {name: eager(p, c) for name, p, c in cases}
    e_rep, f_rep = eager(pos0, cell0)  # the eager repeat floor (same geometry, same eager runtime)
    se = dict(rt_eager.pd_stats)
    assert se.get("captures", 0) == 0 and se.get("replays", 0) == 0, (
        f"the eager reference runtime captured: {se}"
    )
    floor = float((f_rep - refs["first_replay"][1]).abs().max())
    ftol = max(4 * floor, F_ABS[cls])
    print(
        f"PROBE {cls} n {n} eager repeat floor dE {abs(e_rep - refs['first_replay'][0]):.3e} dF_max {floor:.3e} -> F tol {ftol:.3e}"
    )
    for _ in range(2):  # call 1 eager, call 2 captures
        rt.predict(batch(pos0, cell0), structure_key=0)
    st0 = dict(rt.pd_stats)
    bad = []
    for name, p, c in cases:
        e, f = ef(rt.predict(batch(p, c), structure_key=0))
        de, df = abs(e - refs[name][0]), float((f - refs[name][1]).abs().max())
        ok = de / n <= E_TOL[cls] and df <= ftol and bool(torch.isfinite(f).all())
        print(
            f"PROBE {cls} {name}: dE {de:.3e} eV ({de / n:.2e} / atom) dF_max {df:.3e} {'ok' if ok else 'FAIL'}",
            flush=True,
        )
        bad += [] if ok else [name]
    st1 = dict(rt.pd_stats)
    print(f"PROBE {cls} pd_stats before {st0} after {st1}")
    assert st1.get("captures", 0) >= 1, (
        "the tiles step never captured: the replay cases ran eagerly"
    )
    assert st1.get("replays", 0) - st0.get("replays", 0) >= 3, (
        "the first / moved / changed-cell cases did not replay"
    )
    assert st1.get("discarded", 0) - st0.get("discarded", 0) >= 1, (
        "the x 0.8 case did not overflow under the graph (no rewind exercised)"
    )
    assert not bad, f"captured replay vs eager out of bounds: {bad}"
    print("PROBE ok")


if __name__ == "__main__":
    main(sys.argv[1])
