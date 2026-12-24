# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Subprocess body of ``test_periodic_tiles_route.py::test_tiles_tables_follow_the_atom_count_across_structures``: one cell (N1 -> N2 -> N1 on one runtime, then a fresh runtime's N1)."""

from __future__ import annotations

import gc
import sys

import torch

from tests.models.chi.backends.cute.periodic_dense.test_periodic_tiles_route import (
    DATASET_ID,
    EXPORT,
    _box,
)


def _potential(path, dev):
    """The network of the native checkpoint at ``path`` (``ChiModel.from_checkpoint``): the model ``load_release`` serves."""
    from nvalchemi_models.models.chi import ChiModel

    return ChiModel.from_checkpoint(str(path), device=dev).potential


def run_cell(first: int, second: int) -> None:
    from nvalchemi_models.models.chi._backends.cute import load_release
    from nvalchemi_models.models.chi._backends.cute.periodic_dense import route as pd
    from nvalchemi_models.models.chi._backends.cute.periodic_dense import tiles as pt
    from tests.models.chi._batches import system_data
    from tests.models.chi._systems import pack_systems

    assert (
        pt.load("tbwd") is not None and pt.load("fwd") is not None and pt.load("bwd") is not None
    ), "a v3 bundle did not load"
    dev = torch.device("cuda")

    def load():
        return load_release(
            _potential(EXPORT, dev),
            True,  # high_precision
            dev,
            dense_periodic="image_sum",
            periodic_route="tiles",
            cuda_graph=False,
        )

    def batch_of(rt, n_side):
        pos, cell, z = _box(n_side)
        n = int(pos.shape[0])
        data = system_data(
            positions=pos.to(dev, torch.float32), atomic_numbers=z.to(dev), cell=cell.reshape(1, 3, 3).to(dev, torch.float32),
            pbc=torch.ones(1, 3, dtype=torch.bool, device=dev), charge=torch.zeros(1, 1, device=dev), spin=torch.ones(1, 1, device=dev),
            energy=torch.zeros(1, 1, device=dev), forces=torch.zeros(n, 3, device=dev),
            dataset_id=torch.full((1, 1), DATASET_ID, dtype=torch.long, device=dev),
        )  # fmt: skip
        names = sorted(set(rt.model.config.dataset_list))
        return pack_systems(data, -(-n // 128) * 128, dataset_name=names[DATASET_ID]), n

    def rows(side):
        return -(-(side**3) // 128) * 128

    def release(h):
        """Drop every runtime / output the cell holds and hand the cached blocks back. ``h`` holds them, so a failing assert's traceback keeps none alive."""
        for r in (h.get("rt"), h.get("fresh")):
            if r is not None:
                r.reset_periodic_dense()
        h.clear()
        gc.collect()
        torch.cuda.synchronize()
        torch.cuda.empty_cache()

    h: dict = {}
    try:
        h["rt"] = load()
        for k, side in enumerate((first, second, first)):
            h["b"], n = batch_of(h["rt"], side)
            if (
                k == 1
            ):  # N2 at N1's capacities, in tables of its own size (as if its bucketed counts had matched)
                step = h["rt"]._pd_step
                step._tile_caps[rows(second)] = dict(step._tile_caps[rows(first)])
                step._tiles = {}
            rebuilt = int(pd.ROUTE_LOG.get("tiles_rebuilt_for_n", 0))
            h["out"] = h["rt"].predict(h["b"], structure_key=k)
            step = h["rt"]._pd_step
            for t in step._tiles.values():
                assert int(t.rowptr.shape[1]) == rows(side) // pt.RT + 1, (
                    side,
                    tuple(t.rowptr.shape),
                )
            if (
                k == 2
            ):  # N1 again, N2's tables held at equal capacities: they were dropped, not reused
                assert int(pd.ROUTE_LOG.get("tiles_rebuilt_for_n", 0)) == rebuilt + 1
            del step
        out = h["out"]
        f = (
            (out.forces if hasattr(out, "forces") else out["forces"])
            .reshape(-1, 3)[:n]
            .detach()
            .cpu()
            .clone()
        )
        del out
        release(
            h
        )  # one runtime at a time on the device (the 17k cell holds ~60 GiB of tables / workspaces)
        h["fresh"] = load()
        h["b"], n = batch_of(h["fresh"], first)
        ref = h["fresh"].predict(h["b"], structure_key=0)
        fr = (
            (ref.forces if hasattr(ref, "forces") else ref["forces"])
            .reshape(-1, 3)[:n]
            .detach()
            .cpu()
        )
        del ref
        torch.testing.assert_close(f, fr, rtol=0, atol=1e-5)
    finally:
        release(h)


if __name__ == "__main__":
    run_cell(int(sys.argv[1]), int(sys.argv[2]))
    print("PROBE ok")
