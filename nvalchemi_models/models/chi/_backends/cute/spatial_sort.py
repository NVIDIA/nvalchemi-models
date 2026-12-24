# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Spatial (Hilbert) atom order of the release pipeline's packed layout.

The release path plans from the order of the atoms it is given: its 128-atom tiles are compact (and its tile CSR sparse) only when consecutive atoms
are near each other. ASE / file inputs are usually not spatially ordered (a random order is 12.7x slower than a Morton order at 20k atoms and 124x at 200k,
Hilbert 4-15 % faster than Morton), so :class:`~nvalchemi_models.models.chi.model.ChiModel` places every system's atoms in the slots of its pack row
along a 3-D Hilbert curve of the system (:func:`hilbert_system_order`), once per structure (the pack cache's repack), and the existing
``flat_to_packed_index`` scatter / gather maps the caller's order in and out: positions go in, forces come out in the CALLER's order with no extra op.

The permutation is applied INSIDE each system's own slot set (:func:`resort_packing`): ``sample_id``, ``atom_mask`` and the pack shape
do not change, only the per-atom rows (``atomic_numbers``, ``pos``, ``fixed``) and ``flat_to_packed_index`` do, so plans, buckets and captured graphs are
untouched. Energy and stress are invariant. Out of scope: graph parallel / ``LargeSystem`` (own decomposition).

Drift and re-sorting: the order is computed when the structure is (re)packed. A long diffusive MD run keeps the order of its FIRST repack (the atoms
slowly leave their curve positions and the tiles loosen; nothing is wrong, only slower). To re-sort, either give the wrapper a new structure (any
change of species, system membership, pbc, charge, spin or dataset id repacks) or set ``OptimizedOptions.spatial_resort_every = N`` (a repack from the
current positions every N calls; each repack is a re-plan and a new capture, so use thousands of calls). Default 0 (release 1).
"""

from __future__ import annotations

import torch

from nvalchemi_models.models.chi._geometry.cell import det3, inv3

__all__ = ["SORT_MIN_ATOMS", "hilbert_system_order", "resort_packing", "sort_skip_reason"]

SORT_MIN_ATOMS = 128  # a system of at most one tile: the order cannot change its tile CSR
_BITS = 21


def sort_skip_reason(natoms_max: int, enabled: bool) -> str | None:
    """Why the spatial sort is not applied (``None`` = it is)."""
    if not enabled:
        return "OptimizedOptions.spatial_sort=False (the caller's atom order is used)"
    if natoms_max <= SORT_MIN_ATOMS:
        return f"largest system has {natoms_max} <= {SORT_MIN_ATOMS} atoms (one tile: the order is irrelevant)"
    return None


def _unit_coords(
    pos: torch.Tensor, system: torch.Tensor, cell: torch.Tensor, pbc: torch.Tensor
) -> torch.Tensor:
    """Per-atom coordinates in ``[0, 1)^3``: a periodic axis -> its wrapped fractional coordinate, a free axis -> its position over the system's
    bounding extent on that axis."""
    b = int(cell.shape[0])
    p = pos.double()
    c = cell.double()
    det = det3(c)  # closed form, fp64 (no cuSOLVER launch / host sync during an MD re-sort)
    safe = torch.where(
        (det.abs() > 1e-9).view(b, 1, 1),
        c,
        torch.eye(3, dtype=c.dtype, device=c.device).expand(b, 3, 3),
    )
    frac = torch.einsum(
        "ni,nij->nj", p, inv3(safe)[system]
    )  # rows of ``cell`` are the lattice vectors
    frac = frac - torch.floor(frac)
    idx = system.view(-1, 1).expand(-1, 3)
    inf = torch.full((b, 3), float("inf"), dtype=p.dtype, device=p.device)
    lo = inf.scatter_reduce(0, idx, p, "amin", include_self=True)
    hi = (-inf).scatter_reduce(0, idx, p, "amax", include_self=True)
    ext = (hi - lo).clamp_min(1e-9)
    box = (p - lo[system]) / ext[system]
    use_frac = pbc.to(p.device)[system] & (det.abs() > 1e-9)[system].view(-1, 1)
    return torch.where(use_frac, frac, box).clamp_(0.0, 1.0 - 1e-12)


def hilbert_system_order(
    pos: torch.Tensor, system: torch.Tensor, cell: torch.Tensor, pbc: torch.Tensor
) -> torch.Tensor:
    """Caller atom indices ``(T,)`` grouped by ascending system and, inside a system, along its Hilbert curve (ties by caller index).

    Args:
        pos: ``(T, 3)`` positions in the caller's order.
        system: ``(T,)`` system index of each atom.
        cell: ``(B, 3, 3)`` cells (rows = lattice vectors); ``pbc``: ``(B, 3)``.
    """
    if int(pos.shape[0]) == 0:
        return torch.zeros(0, dtype=torch.long, device=pos.device)
    q = (
        (_unit_coords(pos, system, cell, pbc) * float(1 << _BITS))
        .long()
        .clamp_(0, (1 << _BITS) - 1)
    )
    from nvalchemi_models.models.chi._geometry.tiles.boxes import (
        hilbert_index,  # the kernel seam: only a CUDA release pack sorts
    )

    by_h = torch.argsort(hilbert_index(q, _BITS), stable=True)
    return by_h[torch.argsort(system[by_h], stable=True)]


def resort_packing(packed, order: torch.Tensor, system: torch.Tensor) -> None:
    """Re-place the atoms of ``packed`` (an ``ChiBatch`` from ``adapt_input``) so that system ``s``'s ``k``-th atom along ``order`` sits in the
    ``k``-th ascending slot of the slots the system already occupies. In place; ``packed.meta["flat_to_packed_index"]`` is rewritten.

    Args:
        order: :func:`hilbert_system_order` of the same atoms. ``system``: ``(T,)`` caller-side system index.
    """
    f2p = packed.meta["flat_to_packed_index"].to(torch.int64)
    t = int(f2p.numel())
    total = int(packed.pos.shape[0]) * int(packed.pos.shape[1])
    slots = (
        torch.sort(system.to(torch.int64) * total + f2p).values
        - system.to(torch.int64).sort().values * total
    )
    # slots: every system's slot set, ascending, grouped by ascending system -- aligned with ``order`` (same per-system counts)
    new_f2p = torch.empty_like(f2p)
    new_f2p[order] = slots
    old_of_new = torch.arange(total, device=f2p.device)  # padding / untouched slots keep themselves
    old_of_new[new_f2p] = f2p[torch.arange(t, device=f2p.device)]
    for name in ("atomic_numbers", "pos", "fixed"):
        x = getattr(packed, name, None)
        if x is None:
            continue
        v = x.view(total, -1)
        v.copy_(v[old_of_new])
    packed.meta["flat_to_packed_index"] = new_f2p.to(packed.meta["flat_to_packed_index"].dtype)
