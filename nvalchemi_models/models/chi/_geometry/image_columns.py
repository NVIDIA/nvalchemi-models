# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Exact periodic dense groups by shift-carrying COLUMN COPIES (``model.dense_periodic: image_sum``).

The dense groups (the wide attention heads and the wide embedding groups) score a pair only through its distance: the key,
the value and the cutoff envelope are image-independent, so the full periodic IMAGE SUM over a pair ``(i, j)`` is plain
dense attention (or a plain moment sum) over the column multiset ``{(j, L)}`` with ``pos_j + L . cell``. This module
builds that column set once per forward:

* columns ``[0, N)`` are the home atoms, unchanged (the image list's ``nbr_col`` indices stay valid), then dead padding up
  to the next tile boundary, then the IMAGE COPIES: every ``(j, L != 0)`` of a periodic sample whose shifted position lies
  within the cutoff of the sample's home bounding box (an exact superset of the pairs inside the cutoff: every row is in
  that box). The copy block is Hilbert-sorted by shifted position, so its tiles are compact for the tile CSR.
* ``pos_ext = pos[j] + L . cell`` is built in torch from the (possibly strained, differentiable) per-atom cell, so forces
  and the stress (strain scales the shifts) come out of autograd; ``k / v`` of a copy are the home atom's (the caller
  gathers them with :attr:`ImageColumns.col_idx`), and their gradients fold back through the gather.
* rows are the home atoms ``[0, N)`` of the extended set (``LatticeGeom.row0 = 0``): the consumers' graph-parallel
  local-column path (rows = a slice of a larger column set) runs unchanged.

Self images ``(i, L != 0)`` are ordinary pairs; ``(i, L = 0)`` is the home column, handled as before. Pairs beyond the
cutoff contribute nothing either way (the smooth envelope and the hard mask beyond ``c1``), so the pruning is exact.
"""

from __future__ import annotations

import dataclasses

import torch

__all__ = [
    "IMAGE_SUM_BYTES_PER_PAIR_HEAD",
    "ImageColumns",
    "ImageSumTooLarge",
    "check_image_sum_memory",
    "image_columns",
    "image_shift_bounds",
]


# Peak memory of the torch image sum per (home row x image column x dense head): ~2.7 KB measured on the shipped models (rows x columns
# from 0.7M to 7M pairs, 4 / 8 / 12 dense heads); the canonical evaluation keeps per-pair activations of the dense heads for the
# force / stress backward, so it grows with rows x image columns, not with the atom count alone.
IMAGE_SUM_BYTES_PER_PAIR_HEAD = 2800


class ImageSumTooLarge(MemoryError):
    """The canonical (plain torch) image sum of a periodic system would not fit in device memory."""


def check_image_sum_memory(rows: int, columns: int, dense_heads: int, free_bytes: int) -> None:
    """Refuse a canonical image-sum evaluation whose estimated peak, ``rows x columns x dense_heads x``
    :data:`IMAGE_SUM_BYTES_PER_PAIR_HEAD` bytes, exceeds ``free_bytes`` (the device's free memory)."""
    need = int(rows) * int(columns) * int(dense_heads) * IMAGE_SUM_BYTES_PER_PAIR_HEAD
    if need > int(free_bytes):
        raise ImageSumTooLarge(
            f"dense_periodic=image_sum: the canonical evaluation of this periodic system needs ~{need / 2**30:.1f} GiB "
            f"({rows} atoms x {columns} image columns x {dense_heads} dense heads) and {free_bytes / 2**30:.1f} GiB are free. "
            "The canonical image sum is exact but scales with atoms x image columns; serve periodic systems of this size with "
            'the optimized execution: prepare_execution(model, mode="optimized")'
        )


@dataclasses.dataclass
class ImageColumns:
    """The extended column set of one forward (see the module docstring)."""

    lattice: object  # LatticeGeom over every column, row0 = 0 (rows = the home atoms)
    col_idx: (
        torch.Tensor
    )  # (P, N_ext) int64: the home atom of every column (padding -> 0, masked dead)
    n_home: int  # N: the rows / home columns
    n_copies: int  # copies of the largest pack


def image_shift_bounds(inv: torch.Tensor, pbc: torch.Tensor, cutoff: float) -> torch.Tensor:
    """``(..., 3)`` int64: the largest ``|n_k|`` an image within ``cutoff`` of a home-cell atom can need, for atoms
    anywhere in the home cell (fractional coordinates in ``[0, 1)``: their difference spans ``(-1, 1)``), conservative:
    ``ceil(c / w_k) + 1`` with ``w_k = 1 / |C^-1[:, k]|`` the perpendicular width. Non-periodic axes get 0."""
    n = torch.ceil(cutoff * inv.norm(dim=-2)).to(torch.int64) + 1
    return n * (pbc > 0.5).to(torch.int64)


def _shift_grid(nb: torch.Tensor) -> torch.Tensor:
    """All integer shifts ``|n_k| <= nb_k`` except 0, ``(S, 3)`` int64."""
    rng = [torch.arange(-int(b), int(b) + 1) for b in nb.tolist()]
    g = torch.stack(torch.meshgrid(*rng, indexing="ij"), dim=-1).reshape(-1, 3)
    return g[(g != 0).any(-1)]


def image_columns(
    lattice, dense_live: torch.Tensor, cutoff: float, tile: int = 128
) -> ImageColumns:
    """The extended column set for the dense groups of every periodic sample with a dense atom (``dense_live (P, N)``
    int / bool: the atoms whose dataset has a dense group live). Host-synchronising (copy counts size the output);
    the selection runs without gradient, the positions keep the cell / position graph."""
    from nvalchemi_models.models.chi._geometry.lattice_geom import LatticeGeom
    from nvalchemi_models.models.chi._geometry.tiles.boxes import hilbert_perm

    pos, cell, inv, pbc, amask, sid = (
        lattice.pos,
        lattice.cell,
        lattice.inv,
        lattice.pbc,
        lattice.amask,
        lattice.sid,
    )
    p_, n_ = int(pos.shape[0]), int(pos.shape[1])
    dev = pos.device
    n_home = -(-n_ // tile) * tile  # home block padded to the tile boundary
    live = amask.bool() & (dense_live > 0) & (sid >= 0)
    per_pack: list[tuple[torch.Tensor, torch.Tensor]] = []
    with torch.no_grad():
        for b in range(p_):
            js, shs = [], []
            for s in torch.unique(sid[b][live[b]]).tolist():
                atoms = torch.nonzero((sid[b] == s) & amask[b].bool()).flatten()
                if atoms.numel() == 0:
                    continue
                a0 = int(atoms[0])
                if not bool((pbc[b, a0] > 0.5).any()):
                    continue  # a molecule: no images
                c = cell[b, a0].detach().double()
                nb = image_shift_bounds(inv[b, a0].detach().double(), pbc[b, a0], float(cutoff))
                shifts = _shift_grid(nb.cpu()).to(dev)
                if shifts.numel() == 0:
                    continue
                p = pos[b, atoms].detach().double()
                lo, hi = p.amin(0) - cutoff, p.amax(0) + cutoff
                cand = p[None, :, :] + (shifts.double() @ c)[:, None, :]  # (S, A, 3)
                keep = ((cand >= lo) & (cand <= hi)).all(
                    -1
                )  # inside the home box grown by the cutoff
                si, ai = torch.nonzero(keep, as_tuple=True)
                js.append(atoms[ai])
                shs.append(shifts[si])
            if js:
                j = torch.cat(js)
                sh = torch.cat(shs)
                pc = pos[b, j].detach().double() + torch.einsum(
                    "ck,ckd->cd", sh.double(), cell[b, j].detach().double()
                )
                order = hilbert_perm(pc.float())
                per_pack.append((j[order], sh[order]))
            else:
                per_pack.append(
                    (
                        torch.zeros(0, dtype=torch.long, device=dev),
                        torch.zeros(0, 3, dtype=torch.long, device=dev),
                    )
                )
    n_cp = max(int(j.numel()) for j, _ in per_pack)
    n_cp = -(-n_cp // tile) * tile if n_cp else 0
    n_ext = n_home + n_cp
    col = torch.zeros((p_, n_ext), dtype=torch.long, device=dev)
    col[:, :n_] = torch.arange(n_, device=dev)
    shift = torch.zeros((p_, n_ext, 3), dtype=torch.long, device=dev)
    alive = torch.zeros((p_, n_ext), dtype=torch.bool, device=dev)
    alive[:, :n_] = True
    for b, (j, sh) in enumerate(per_pack):
        k = int(j.numel())
        col[b, n_home : n_home + k] = j
        shift[b, n_home : n_home + k] = sh
        alive[b, n_home : n_home + k] = True
    gi = col.unsqueeze(-1)
    cell_c = torch.gather(cell, 1, gi[..., None].expand(-1, -1, 3, 3))
    pos_c = torch.gather(pos, 1, gi.expand(-1, -1, 3)) + torch.einsum(
        "pck,pckd->pcd", shift.to(cell.dtype), cell_c
    )
    amask_c = torch.where(
        alive, torch.gather(amask, 1, col), torch.zeros_like(col, dtype=amask.dtype)
    )
    sid_c = torch.where(alive, torch.gather(sid, 1, col), torch.full_like(col, -1, dtype=sid.dtype))
    lat = LatticeGeom(
        pos=pos_c,
        cell=cell_c,
        inv=torch.gather(inv, 1, gi[..., None].expand(-1, -1, 3, 3)),
        pbc=torch.gather(pbc, 1, gi.expand(-1, -1, 3)),
        amask=amask_c.to(torch.int32).contiguous(),
        sid=sid_c.to(torch.int32).contiguous(),
        differentiable=bool(getattr(lattice, "differentiable", False)),
        row0=0,
    )
    return ImageColumns(lattice=lat, col_idx=col, n_home=n_, n_copies=n_cp)
