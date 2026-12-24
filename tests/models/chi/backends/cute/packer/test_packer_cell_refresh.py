# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The release packer's per-call cell refresh (``InputPacker._pack``) is :func:`regularize_cells` BITWISE for every pbc pattern, with the singular test and the 300 A basis decided once per structure: molecules (nothing per call), slabs / wires (one ``addcmul``), crystals (one copy), and a cell rewritten in place between calls (a variable-cell integrator: no version bump, no repack)."""

from __future__ import annotations

import pytest
import torch

from nvalchemi_models.models.chi._inputs.tensor_batch import TensorBatch
from nvalchemi_models.models.chi._serving.packer import regularize_cells
from tests.models.chi._release_fakes import _model, _native
from tests.models.chi.data import make_batch


def _packer():
    """The native model's reference run (a ``InputPacker`` over a path-1 runtime), fed the packer's batch view directly."""
    return _native(_model())._reference_serving()


def _batch(pbc_rows, *, double=False):
    """Two systems with the given pbc rows and a random cell (``double``: float64 positions and cell); the batch view is read-only, so the
    fields are set before it is built."""
    fields = dict(make_batch((5, 6), dataset_ids=(0, 0)))
    g = torch.Generator().manual_seed(3)
    fields["cell"] = torch.diag_embed(torch.full((2, 3), 9.0)) + 0.4 * torch.rand(
        2, 3, 3, generator=g
    )
    fields["pbc"] = torch.tensor(pbc_rows, dtype=torch.bool)
    if double:
        fields["positions"] = fields["positions"].double()
        fields["cell"] = fields["cell"].double()
    return TensorBatch(fields)


@pytest.mark.parametrize(
    "pbc_rows",
    [
        [[False] * 3, [False] * 3],  # molecules: the constant 300 A box, no per-call op
        [[True, True, False], [True, False, False]],  # slab + wire: cell * mask + fill
        [[True] * 3, [True] * 3],  # crystals: the copy
        [[True] * 3, [False] * 3],  # mixed batch
    ],
    ids=["molecule", "slab_wire", "crystal", "mixed"],
)
def test_per_call_cell_is_regularize_cells_bitwise(pbc_rows):
    w = _packer()
    batch = _batch(pbc_rows)
    with torch.no_grad():
        w.run(batch, stress=False)
        want, _ = regularize_cells(batch["cell"], batch["pbc"])
        got = w._cache["packed"].cell[:2]
        assert torch.equal(got, want)
        key = w._cache["key"]
        # a variable-cell step: the caller's cell rewritten in place behind the version counter (as a variable-cell integrator does)
        batch["cell"].data.mul_(1.01)
        w.run(batch, stress=False)
        assert w._cache["key"] == key  # no repack
        want, _ = regularize_cells(batch["cell"], batch["pbc"])
        assert torch.equal(w._cache["packed"].cell[:2], want)


def test_packed_cell_and_pbc_are_the_geometry_kernels_layout_for_float64_inputs():
    """``geom_prep``'s native chain refuses a cell that is not contiguous float32 or a pbc that is not contiguous bool (code
    ``cell_layout``, no torch copy-in): the packer hands it that layout whatever the caller's dtypes (pack_batch gives the cell the
    positions' dtype)."""
    w = _packer()
    batch = _batch([[True] * 3, [True, True, False]], double=True)
    with torch.no_grad():
        packed, _key, _md = w._pack(
            batch
        )  # the pack only: the path-1 reference model does not take float64 positions
    assert packed is w._cache["packed"]
    assert packed.cell.dtype == torch.float32 and packed.cell.is_contiguous()
    assert packed.pbc.dtype == torch.bool and packed.pbc.is_contiguous()
    want, _ = regularize_cells(batch["cell"], batch["pbc"])
    assert torch.equal(packed.cell[:2], want)


def _fold_case(pbc_rows, dtype=torch.float32, contiguous=True):
    from nvalchemi_models.models.chi._backends.cute.packer import InputPacker

    g = torch.Generator().manual_seed(7)
    cell = (torch.diag_embed(torch.full((2, 3), 9.0)) + 0.4 * torch.rand(2, 3, 3, generator=g)).to(
        dtype
    )
    if not contiguous:
        cell = cell.transpose(1, 2).contiguous().transpose(1, 2)
    pbc = torch.tensor(pbc_rows, dtype=torch.bool)
    c = {
        "cell_mask": pbc.to(torch.float32).unsqueeze(-1),
        "cell_fill": torch.eye(3) * 300.0 * (1.0 - pbc.to(torch.float32).unsqueeze(-1)),
        "no_periodic": not bool(pbc.any()), "all_periodic": bool(pbc.all()),
    }  # fmt: skip
    return InputPacker._cell_fold(c, {}, {"cell": cell}, torch.zeros(3, 3)), cell, pbc


def test_cell_fold_modes_and_the_cases_that_keep_the_per_call_refresh():
    """The MD cell fold's per-call decision (``InputPacker._cell_fold``): crystals copy (mode 1), slabs / mixed mask-fill (mode 2),
    molecules need nothing (None), and a non-fp32 / non-contiguous caller cell keeps the torch refresh (None). The view aliases the
    caller's storage (read in place by the bound plan)."""
    f, cell, _ = _fold_case([[True] * 3, [True] * 3])
    assert (
        f["mode"] == 1
        and f["src_cell"].data_ptr() == cell.data_ptr()
        and f["src_cell"].shape == (2, 9)
    )
    assert not f["state"]["bound"]
    f, _, _ = _fold_case([[True, True, False], [True] * 3])
    assert f["mode"] == 2
    assert _fold_case([[False] * 3, [False] * 3])[0] is None
    assert _fold_case([[True] * 3, [True] * 3], dtype=torch.float64)[0] is None
    assert _fold_case([[True] * 3, [True] * 3], contiguous=False)[0] is None


@pytest.mark.parametrize(
    "pbc_rows",
    [[[True] * 3, [True] * 3], [[True, True, False], [True, False, False]]],
    ids=["crystal", "slab"],
)
def test_md_to_packed_refreshes_the_planning_cell_like_the_packer(pbc_rows):
    """Before a plan / capacity measurement the runtime refreshes the packed cell from the folded caller cell itself (the packer skipped
    it): bitwise :func:`regularize_cells`."""
    from types import SimpleNamespace

    from nvalchemi_models.models.chi._backends.cute.runtime import OptimizedRuntime

    f, cell, pbc = _fold_case(pbc_rows)
    want, _ = regularize_cells(cell, pbc)
    batch = SimpleNamespace(pos=torch.zeros(1, 4, 3), cell=torch.full((3, 3, 3), 7.0))
    md_io = {"f2p": torch.arange(4), "src_pos": torch.zeros(4, 3), "cell_fold": f}
    OptimizedRuntime._md_to_packed(batch, md_io)
    assert torch.equal(batch.cell[:2], want) and torch.equal(batch.cell[2], torch.full((3, 3), 7.0))
