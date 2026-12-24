# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Pure-torch list-attention system builders shared by the list-attention tests: ``system_inputs`` (a small crystal / molecule pack as the 20 kernel inputs + ``row0``) and ``reference`` (the torch reference of the same inputs)."""

from __future__ import annotations

import torch

from nvalchemi_models.models.chi._layers.attention import list_attention as ref_mod

__all__ = ["reference", "system_inputs"]


def system_inputs(
    mode: str,
    seed: int = 0,
    h: int = 4,
    hl: int = 2,
    dh: int = 8,
    n_pad: int = 32,
    cap: int = 96,
    packs=None,
    beta=2.0,
):
    """Packs of small systems in fp64 (default two packs: one system, then two systems): a periodic crystal (dense heads
    masked) or a molecule (dense heads live), image lists from ``lattice_neighbors_dense`` (6 A), one 128-row tile."""
    from nvalchemi_models.models.chi._geometry.list_images import (
        lattice_neighbors_dense,
    )
    from nvalchemi_models.models.chi._geometry.tiles.csr import build_tile_csr

    g = torch.Generator().manual_seed(seed)
    periodic = mode == "crystal"
    packs = packs or [[22], [12, 14]]
    pos = torch.zeros(len(packs), n_pad, 3, dtype=torch.float64)
    cell = torch.zeros(len(packs), n_pad, 3, 3, dtype=torch.float64)
    amask = torch.zeros(len(packs), n_pad, dtype=torch.int32)
    sid = torch.full((len(packs), n_pad), -1, dtype=torch.int32)
    for p, sizes in enumerate(packs):
        a = 0
        for si, n in enumerate(sizes):
            side = (n / 0.06) ** (1.0 / 3.0)
            pts: list[torch.Tensor] = []
            while (
                len(pts) < n
            ):  # no pair closer than 1.2 A (minimum image): smooth, well-conditioned derivatives
                c = torch.rand(3, generator=g, dtype=torch.float64) * side
                d = [c - t for t in pts]
                d = [x - torch.round(x / side) * side for x in d] if periodic else d
                if all(float(x.norm()) > 1.2 for x in d):
                    pts.append(c)
            pos[p, a : a + n] = torch.stack(pts)
            cell[p, a : a + n] = torch.eye(3, dtype=torch.float64) * (side if periodic else 100.0)
            amask[p, a : a + n] = 1
            sid[p, a : a + n] = si
            a += n
    cell[amask == 0] = torch.eye(3, dtype=torch.float64)
    inv = torch.linalg.inv(cell)
    pbc = torch.full((len(packs), n_pad, 3), 1.0 if periodic else 0.0, dtype=torch.float64)
    disp, dist, col, cnt = lattice_neighbors_dense(
        pos, cell, inv, pbc, amask, sid, capacity=cap, cutoff=6.0
    )
    assert int(cnt.max()) <= cap and int(cnt.max()) > 4
    hm = amask.unsqueeze(-1).expand(len(packs), n_pad, h).to(torch.float32).clone()
    if periodic:
        hm[:, :, hl:] = 0.0
    trp, tcs = build_tile_csr(
        pos.float(), amask, sid, (hm[:, :, hl:].sum(-1) > 0).to(torch.int32), 12.0
    )
    P_ = len(packs)

    def r(*s, std=1.0):
        return (torch.randn(*s, generator=g, dtype=torch.float64) * std).requires_grad_(True)

    return {
        "q": r(P_, h, n_pad, dh),
        "k": r(P_, h, n_pad, dh),
        "v": r(P_, h, n_pad, dh),
        "nbr_disp": disp.clone().requires_grad_(True),
        "nbr_dist": dist,
        "nbr_col": col,
        "gq": r(P_, n_pad, hl, 64, std=0.3),
        "gk": r(P_, n_pad, hl, 64, std=0.3),
        "pos": pos.clone().requires_grad_(True),
        "amask": amask,
        "sid": sid,
        "params": torch.tensor(
            [[5.0, 2.0, beta, -6.0], [9.0, 2.0, 3.0, -6.0]], dtype=torch.float64
        ).requires_grad_(True),
        "head_mask": hm,
        "scale": dh**-0.5,
        "list_cutoff": 6.0,
        "dv_cubic_scale": 1.0 / 36.0,
        "tile_rowptr": trp,
        "tile_cols": tcs,
        "row0": 0,
    }


def reference(x):
    """The pure torch reference (autograd end to end): ``(o32, D, lse)`` of the same inputs, with ``m`` (params column
    3) a constant as in the kernel contract."""
    a = list(x.values())
    a[11] = torch.cat([a[11][:, :3], a[11][:, 3:].detach()], dim=1)
    return ref_mod.rect_list_attention_reference(*a, delta=0.5)
