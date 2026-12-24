# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The tiles route's kept-list check on the real path (GPU, Blackwell, high-precision class): with the forward's list capacity forced below the box's longest kept list (``periodic_tiles.FWD_LMAX`` patched, so the check is live at ~1.7k rows instead of past 32,768), an asked tiles route refuses the call typed (``periodic_tiles_list_overflow``) before the forward runs; with the capacity above the longest list the same call runs on the tiles."""

from __future__ import annotations

import pytest
import torch

from tests.models.chi.backends.cute.periodic_dense.test_periodic_tiles_route import (
    DATASET_ID,
    EXPORT,
    _box,
    _potential,
)


def _batch(rt, n_side):
    from tests.models.chi._batches import system_data
    from tests.models.chi._systems import pack_systems

    dev = torch.device("cuda")
    pos, cell, z = _box(n_side)
    n = int(pos.shape[0])
    names = sorted(set(rt.model.config.dataset_list))
    data = system_data(
        positions=pos.to(dev, torch.float32), atomic_numbers=z.to(dev), cell=cell.reshape(1, 3, 3).to(dev, torch.float32),
        pbc=torch.ones(1, 3, dtype=torch.bool, device=dev), charge=torch.zeros(1, 1, device=dev), spin=torch.ones(1, 1, device=dev),
        energy=torch.zeros(1, 1, device=dev), forces=torch.zeros(n, 3, device=dev),
    )  # fmt: skip
    data.add_system_property(
        "dataset_id", torch.full((1, 1), DATASET_ID, dtype=torch.long, device=dev)
    )
    b = pack_systems(data, -(-n // 128) * 128, dataset_name=names[DATASET_ID])
    return b.to(dev) if hasattr(b, "to") else b


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10,
    reason="sm100 (Blackwell) only",
)
def test_forced_list_overflow_refuses_typed_before_the_forward(monkeypatch):
    if not EXPORT.is_file():
        pytest.skip(f"no native checkpoint at {EXPORT} (set CHI_TEST_V3_EXPORT)")
    import nvalchemi_models.models.chi._backends.cute.planning as R
    from nvalchemi_models.models.chi._backends.cute import load_release
    from nvalchemi_models.models.chi._backends.cute.periodic_dense import tiles as pt

    if pt.load("fwd") is None or pt.load("bwd") is None:
        pytest.skip("the tiles bundles did not load")
    monkeypatch.setattr(
        "nvalchemi_models.models.chi._backends.cute.planning.route_report.FORCE_STRICT", True
    )
    dev = torch.device("cuda")
    n_side = 12  # 1,728 atoms, 54 column tiles: the 30 A envelope keeps every one of them
    monkeypatch.setattr(
        pt, "FWD_LMAX", 8
    )  # 32 x 8 = 256 rows < 1,792: the check is live, 54 > 8 kept tiles
    rt = load_release(
        _potential(dev), True, dev, dense_periodic="image_sum", periodic_route="tiles"
    )
    from nvalchemi_models.models.chi._backends.cute.planning.route_report import (
        PeriodicDenseRouteRefused,
    )

    with pytest.raises((R.contracts.BundleUnsupported, PeriodicDenseRouteRefused)) as exc:
        rt.predict(
            _batch(rt, n_side), structure_key=0
        )  # the runtime wraps the route's refusal (its code, the cause kept)
    assert "periodic_tiles_list_overflow" in (
        exc.value.code,
        getattr(exc.value.__cause__, "code", None),
    ), exc.value
    assert "8" in str(exc.value)
    monkeypatch.setattr(
        pt, "FWD_LMAX", 64
    )  # >= 54: the same call passes the check and runs on the tiles
    rt2 = load_release(
        _potential(dev), True, dev, dense_periodic="image_sum", periodic_route="tiles"
    )
    out = rt2.predict(_batch(rt2, n_side), structure_key=0)
    assert rt2._pd_step._call_route == "tiles"
    assert bool(torch.isfinite(out.forces if hasattr(out, "forces") else out["forces"]).all())
