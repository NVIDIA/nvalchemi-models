# SPDX-FileCopyrightText: Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: MIT AND Apache-2.0

"""Strain displacement for gradient forces and stress, adapted from FairChem.

Origin: FairChem release ``fairchem_core-2.22.0``,
commit ``bb0a062a9a08d8b3ad3995aca5b9765e07804990``,
``src/fairchem/core/models/escaip/utils/graph_utils.py::get_displacement_and_cell``.
Chi builds one strain leaf per sample on the packed ``(P, N)`` layout, gathers it per atom by
``sample_id`` and leaves restoring the original positions and cell to the caller. The original
FairChem portions remain MIT; NVIDIA modifications are licensed under ``Apache-2.0``. The
inherited MIT license is reproduced in ``.licenses/FairChem-MIT.txt``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from nvalchemi_models.models.chi._inputs.batch import ChiBatch


def get_displacement_and_cell(
    data: ChiBatch,
    regress_stress: bool,
    regress_forces: bool,
    direct_forces: bool,
):
    """Grad leaves for autograd-based force/stress heads; direct heads get
    ``(None, None)``.

    Makes ``data.pos`` a grad leaf (forces = -dE/dpos). When ``regress_stress``,
    additionally builds a per-SAMPLE strain leaf ``displacement (S, 3, 3)`` and
    rewrites ``data.pos`` / ``data.cell`` to their strained forms — each atom is
    strained by its own sample's displacement (gathered via ``sample_id``), so
    per-sample virials don't smear across a pack. The strain is numerically zero;
    it only threads ``displacement`` into the geometry graph so
    ``dE/d(displacement)`` is the virial. ``data_preprocess`` restores the
    original ``pos``/``cell`` once the pairwise geometry has been computed.
    """
    displacement = None
    orig_cell = None
    if direct_forces:
        return displacement, orig_cell
    if regress_stress:
        pos = data.pos
        if not pos.requires_grad:
            pos.requires_grad_(True)
        num_samples = data.cell.shape[0]
        displacement = torch.zeros(
            (num_samples, 3, 3),
            dtype=pos.dtype,
            device=pos.device,
            requires_grad=True,
        )
        symmetric_displacement = 0.5 * (displacement + displacement.transpose(-1, -2))
        # Row-vector convention: r' = r (I + eps), cell' = cell (I + eps).
        # Padding atoms (sample_id = -1) clamp to sample 0's strain — harmless,
        # they're masked out of every downstream consumer. The gather is
        # ``preprocess.broadcast_per_sample`` (``table[index]``), inlined here.
        sym_per_atom = symmetric_displacement[data.sample_id.clamp(min=0)]  # (P, N, 3, 3)
        data.pos = pos + torch.einsum("pnd,pndk->pnk", pos, sym_per_atom)
        orig_cell = data.cell
        data.cell = orig_cell + torch.matmul(orig_cell, symmetric_displacement)
    elif regress_forces and not data.pos.requires_grad:
        data.pos.requires_grad_(True)
    return displacement, orig_cell
