# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The fp64 lattice-translation wrap (``lattice_geom.wrap_shift`` / ``wrap_positions``): the helper's contract; and the pipeline's refusal of a periodic sample of a dense dataset."""

from __future__ import annotations

import pytest
import torch

from nvalchemi_models.models.chi._backends.cute.planning.pipeline import check_dense_not_periodic
from nvalchemi_models.models.chi._geometry.lattice_geom import wrap_positions
from tests.models.chi.backends.cute.planning.test_pipeline import (
    SPEC,
    _batch,
    _inputs,
    _pipe,
    _slots,
    _weights,
)


def _cells(triclinic: bool) -> torch.Tensor:
    c = torch.eye(3, dtype=torch.float32) * torch.tensor([7.0, 8.0, 9.0])
    if triclinic:
        c = c + torch.tensor([[0.0, 0.0, 0.0], [1.5, 0.0, 0.0], [-2.0, 1.0, 0.0]])
    return c


def test_wrap_puts_periodic_axes_in_the_home_cell_and_leaves_the_rest():
    g = torch.Generator().manual_seed(0)
    cell = torch.stack(
        [_cells(True), _cells(False), torch.zeros(3, 3)]
    )  # sample 2: singular (no cell)
    pbc = torch.tensor([[True, True, True], [True, True, False], [False, False, False]])
    sid = torch.tensor([[0, 0, 1, 1, 2, -1]])
    pos = torch.rand(1, 6, 3, generator=g) * 40 - 20
    keep = pos.clone()
    out = wrap_positions(pos, cell, pbc, sid)
    assert (
        torch.equal(pos, keep) and out.data_ptr() != pos.data_ptr()
    )  # the caller's tensor is untouched
    inv = torch.linalg.inv(cell[:2].double())
    frac = torch.einsum("pnd,nde->pne", out[:, :4].double(), inv[sid[0, :4]])
    assert (
        float(frac[0, :2].min()) >= -1e-6 and float(frac[0, :2].max()) < 1 + 1e-6
    )  # triclinic, all axes periodic
    assert (
        float(frac[0, 2:, :2].min()) >= -1e-6 and float(frac[0, 2:, :2].max()) < 1 + 1e-6
    )  # mixed: x, y periodic
    assert torch.equal(
        out[0, 3:, 2], pos[0, 3:, 2]
    )  # the non-periodic axis (sample 1, z) is untouched
    assert torch.equal(out[0, 4:], pos[0, 4:])  # singular cell + padding row: untouched
    # a lattice translation only: the difference is an integer combination of the sample's cell vectors
    n = torch.einsum("pnd,nde->pne", (pos - out)[:, :4].double(), inv[sid[0, :4]])
    assert float((n - n.round()).abs().max()) < 1e-5


def test_wrap_is_bit_for_bit_for_atoms_already_in_the_cell():
    cell = _cells(True)[None]
    pos = (
        torch.rand(1, 32, 3, generator=torch.Generator().manual_seed(1)) * 0.5 + 0.2
    ) * 7.0  # fractional (0.2, 0.7) of the shortest axis
    pos = pos @ torch.eye(3)
    out = wrap_positions(
        pos, cell, torch.ones(1, 3, dtype=torch.bool), torch.zeros(1, 32, dtype=torch.long)
    )
    inside = (
        torch.einsum("pnd,de->pne", pos.double(), torch.linalg.inv(cell[0].double())) >= 0
    ).all(-1)
    assert torch.equal(out[inside], pos[inside])


def test_check_dense_not_periodic_refuses_only_present_periodic_samples_of_dense_datasets():
    dense_live = torch.tensor([True, False])
    ds = torch.tensor([0, 1, 0])
    pbc = torch.tensor([[True, True, True], [True, True, True], [False, False, False]])
    with pytest.raises(ValueError, match="dense head group"):
        check_dense_not_periodic(dense_live, ds, pbc)  # sample 0: periodic + dense dataset
    check_dense_not_periodic(
        dense_live, ds, pbc, present=torch.tensor([False, True, True])
    )  # that sample is padding; sample 1's dataset is list-only; sample 2 is a molecule


def test_the_bare_pipeline_refuses_a_periodic_sample_of_a_dense_dataset_at_every_entry_and_caches_the_check():
    """The guard lives in the pipeline (``_find``: run / capture / compiled_step), not only in ``OptimizedRuntime``: a model that declares its dense datasets
    (``dense_live_datasets``, set by the loader) cannot be started periodic through the bare pipeline either."""
    model, w = _weights(SPEC)
    b = _batch()
    c = _slots(model, b)
    p, n = b.pos.shape[:2]
    pipe = _pipe(SPEC, w)
    plan = pipe.plan(p * n, p, 2, c, gradient=True, save="full")
    pipe.dense_live_datasets = torch.tensor([True])
    with pytest.raises(ValueError, match="periodic"):
        pipe.run(_inputs(b), plan)
    with pytest.raises(ValueError, match="periodic"):
        pipe.compiled_step(_inputs(b), plan)
    pipe.dense_live_datasets = torch.tensor(
        [False]
    )  # the dataset runs the list group only: fine, and the (plan, tensors) identity is remembered
    pipe.run(_inputs(b), plan)
    assert plan.key in pipe._dense_checked
    pipe.dense_live_datasets = None  # no dataset table (a synthetic pipeline): nothing to refuse
    pipe.run(_inputs(b), plan)


def test_a_dense_dead_plan_of_the_same_shape_does_not_serve_a_dense_live_sample():
    """``_find_plan`` matches plans by shape: after a dense-dead plan (a crystal slot) of the same shape, the bare entry given a dense-live sample must still
    refuse -- periodic: the periodic refusal; non-periodic: the dense-dead mismatch -- never serve it with the dense group off."""
    model, w = _weights(SPEC)
    b = _batch()
    c = _slots(model, b)
    p, n = b.pos.shape[:2]
    pipe = _pipe(SPEC, w)
    pipe.plan(
        p * n, p, 2, c, gradient=True, save="full", dense_dead=True
    )  # the only plan of this shape: the bare entry finds it
    pipe.dense_live_datasets = torch.tensor([True])
    with pytest.raises(ValueError, match="periodic"):
        pipe.run(_inputs(b))  # the sample is periodic (the batch's cell): the periodic refusal
    nb = _batch()
    nb.pbc = torch.zeros_like(nb.pbc)
    with pytest.raises(ValueError, match="dense_dead=True"):
        pipe.run(
            _inputs(nb)
        )  # non-periodic, dense-live: the dense-dead plan would drop its dense heads
    pipe.dense_live_datasets = torch.tensor(
        [False]
    )  # a dense-dead dataset: the dense-dead plan serves it
    pipe.run(_inputs(nb))
