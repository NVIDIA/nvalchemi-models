# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The tiles bundles never free a scratch workspace a captured graph may hold."""

from __future__ import annotations

import gc
import os

import pytest
import torch

from tests.models.chi.backends.cute.periodic_dense._bundle_ws_probe import _potential
from tests.models.chi.backends.cute.periodic_dense.test_periodic_tiles_route import (
    DATASET_ID,
    EXPORT,
    _box,
)


def _held():
    """{storage data_ptr: (nbytes, module file, in _retired)} over the loaded TILES bundle modules, found by the release's own walk
    ."""
    from nvalchemi_models.models.chi._backends.cute.planning import kernel_state as BS

    out = {}

    def take(x, mname, retired, depth=0):
        if torch.is_tensor(x):
            if x.is_cuda:
                out[x.untyped_storage().data_ptr()] = (x.untyped_storage().nbytes(), mname, retired)
        elif isinstance(x, dict) and depth < 3:
            for v in x.values():
                take(v, mname, retired, depth + 1)
        elif isinstance(x, (list, tuple)) and depth < 3:
            for v in x:
                take(v, mname, retired, depth + 1)

    for d in BS.bundle_module_dicts():
        f = str(d.get("__file__", "") or "")
        if "/periodic_dense_attention_" not in f:
            continue
        for name, v in list(d.items()):
            if isinstance(v, (dict, list)) and not name.startswith("__"):
                take(v, os.path.basename(f), name == "_retired")
    return out


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA only")
@pytest.mark.parametrize("cls", ["default", "high_precision"])
def test_tiles_workspaces_are_retired_not_freed_under_a_captured_graph(cls):
    if not EXPORT.is_file():
        pytest.skip(f"no v3 export at {EXPORT} (set CHI_TEST_V3_EXPORT)")
    from nvalchemi_models.models.chi._backends.cute import load_release
    from nvalchemi_models.models.chi._backends.cute.periodic_dense import tiles as TL
    from nvalchemi_models.models.chi._backends.cute.planning import kernel_state as BS
    from nvalchemi_models.models.chi._backends.cute.planning import kernel_state as GC
    from tests.models.chi._batches import system_data
    from tests.models.chi._systems import pack_systems

    if TL.load("fwd") is None or TL.load("bwd") is None:
        pytest.skip(
            f"the tiles bundles do not load here: {[TL.backend_error(w) for w in ('fwd', 'bwd')]}"
        )
    dev = torch.device("cuda")
    # graph_count.hold_for_process() keeps 1 for the rest of the process once any earlier test compiled a cudagraph tree (CompiledStep /
    # direct_cudagraph / the vjp backbone): the count is checked against its value before this test, not against 0
    base = GC._LIVE[0]
    rt = load_release(
        _potential(EXPORT, dev),
        cls == "high_precision",
        dev,
        dense_periodic="image_sum",
        periodic_route="tiles",
        cuda_graph=True,
    )

    def call(rt, side, key):
        pos, cell, z = _box(side)
        n = int(pos.shape[0])
        data = system_data(
            positions=pos.to(dev, torch.float32), atomic_numbers=z.to(dev), cell=cell.reshape(1, 3, 3).to(dev, torch.float32),
            pbc=torch.ones(1, 3, dtype=torch.bool, device=dev), charge=torch.zeros(1, 1, device=dev), spin=torch.ones(1, 1, device=dev),
            energy=torch.zeros(1, 1, device=dev), forces=torch.zeros(n, 3, device=dev),
        )  # fmt: skip
        data.add_system_property(
            "dataset_id", torch.full((1, 1), DATASET_ID, dtype=torch.long, device=dev)
        )
        names = sorted(set(rt.model.config.dataset_list))
        return rt.predict(
            pack_systems(data, -(-n // 128) * 128, dataset_name=names[DATASET_ID]),
            structure_key=key,
        )

    call(rt, 10, "A")
    call(rt, 10, "A")  # captured (the release captures from a structure's 2nd call)
    assert rt.pd_stats.get("captures", 0) >= 1, rt.pd_stats
    before = _held()
    if not before:  # e.g. the sm100 fp32 (high-precision) tiles backward keeps no module-level workspace: nothing to free
        pytest.skip(
            f"the tiles bundles hold no module-level workspace for {cls} on this arch (nothing can be freed)"
        )
    call(rt, 16, "B")  # eager, larger: grows the workspaces
    after = _held()
    freed = {p: v for p, v in before.items() if p not in after}
    assert not freed, (
        f"workspaces freed while A's captured graph is live: {sorted({v[1] for v in freed.values()})}"
    )
    assert GC._LIVE[0] >= base + 1
    assert BS.release_retired() == 0  # a counted graph is live: nothing is freed
    # the count goes back to 0 only when the graph objects are collected (graph_count: weakref.finalize at creation), not at reset alone
    rt.reset_periodic_dense()
    del rt
    gc.collect()
    assert GC._LIVE[0] == base, (
        GC._LIVE,
        base,
    )  # this test's graphs are gone again
    if (
        base == 0
    ):  # release_retired frees only at a zero live-graph count: checkable when nothing else in the process holds one
        BS.release_retired()
        assert not any(v[2] for v in _held().values()), (
            "retired workspaces survived release_retired() with no live graph"
        )
    torch.cuda.empty_cache()
