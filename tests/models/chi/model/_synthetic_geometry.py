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

"""Synthetic FFD-style packed geometry for the CUDA-kernel tests."""

from __future__ import annotations

import math
import random

import torch

_SIZE_MIN, _SIZE_MAX = 6, 160
_DENSITY_LO, _DENSITY_HI = 0.04, 0.10
_MOL_DENSITY = 0.05
_SLAB_C, _SLAB_THICKNESS = 30.0, 5.0


def _cell_from_lengths_angles(a, b, c, alpha, beta, gamma):
    ca, cb, cg = (math.cos(math.radians(x)) for x in (alpha, beta, gamma))
    sg = math.sin(math.radians(gamma))
    cx = c * cb
    cy = c * (ca - cb * cg) / sg
    cz2 = c * c - cx * cx - cy * cy
    if cz2 <= 0.15 * c * c:
        return None
    return torch.tensor(
        [[a, 0.0, 0.0], [b * cg, b * sg, 0.0], [cx, cy, math.sqrt(cz2)]], dtype=torch.float64
    )


def _random_periodic_cell(rng, natoms, skewed, near_ortho):
    vol = natoms / rng.uniform(_DENSITY_LO, _DENSITY_HI)
    if near_ortho:
        lo, hi, stretch = 80.0, 100.0, 0.15
    elif skewed:
        lo, hi, stretch = 45.0, 135.0, 0.5
    else:
        lo, hi, stretch = 60.0, 120.0, 0.35
    while True:
        lengths = [math.exp(rng.uniform(-stretch, stretch)) for _ in range(3)]
        angles = [rng.uniform(lo, hi) for _ in range(3)]
        m = _cell_from_lengths_angles(*lengths, *angles)
        if m is None:
            continue
        det = float(torch.det(m))
        if det > 0.25 * lengths[0] * lengths[1] * lengths[2]:
            return m * (vol / det) ** (1.0 / 3.0)


def _slab_cell(rng, natoms):
    area = natoms / (0.08 * _SLAB_THICKNESS)
    gamma = math.radians(rng.uniform(60.0, 120.0))
    ratio = math.exp(rng.uniform(-0.3, 0.3))
    a = math.sqrt(area * ratio / math.sin(gamma))
    b = area / (a * math.sin(gamma))
    return torch.tensor(
        [[a, 0.0, 0.0], [b * math.cos(gamma), b * math.sin(gamma), 0.0], [0.0, 0.0, _SLAB_C]],
        dtype=torch.float64,
    )


def _groups_for(rng, kind, mode, num_groups):
    every = tuple(range(num_groups))
    if mode == 3 or kind == 2 or num_groups == 1:
        return every
    if mode == 1:
        return (0,)
    if kind == 1:
        return every[:2]
    return (0,) if rng.random() < 0.8 else every[:2]


def _plan_pack(rng, n_max, s_max, mode, num_groups, size_max=_SIZE_MAX):
    if s_max <= 1:
        kind = 2 if mode == 2 else 0
        return [(n_max, kind, _groups_for(rng, kind, mode, num_groups))]
    plan, used = [], 0
    while len(plan) < s_max:
        room = n_max - used
        if room < _SIZE_MIN:
            break
        hi = min(size_max, room) if s_max > 3 else room
        n = rng.randint(_SIZE_MIN, hi)
        if mode in (1, 3):
            kind = 0
        elif mode == 2:
            kind = 2
        else:
            r = rng.random()
            kind = 0 if r < 0.5 else (1 if r < 0.65 else 2)
        plan.append((n, kind, _groups_for(rng, kind, mode, num_groups)))
        used += n
        # Packs with a few big samples sometimes end early (extra padding, like FFD tails);
        # a large ``s_max`` asks for FULL packs of small samples (the real-crystal regime).
        if s_max <= 8 and len(plan) >= 2 and rng.random() < 0.25:
            break
    return plan


def _sample_geometry(rng, gen, n, kind, single, device):
    if kind == 2:
        box = (n / _MOL_DENSITY) ** (1.0 / 3.0)
        center = torch.tensor(
            [rng.uniform(-20.0, 20.0) for _ in range(3)], dtype=torch.float32, device=device
        )
        pos = (torch.rand(n, 3, generator=gen, device=device) - 0.5) * box + center
        return pos, torch.eye(3, dtype=torch.float64), torch.zeros(3, dtype=torch.float64)
    if kind == 1:
        cell = _slab_cell(rng, n)
        pbc = torch.tensor([1.0, 1.0, 0.0], dtype=torch.float64)
    else:
        cell = _random_periodic_cell(rng, n, skewed=rng.random() < 0.25, near_ortho=single)
        pbc = torch.ones(3, dtype=torch.float64)
    frac = torch.rand(n, 3, generator=gen, device=device)
    if kind == 1:
        frac[:, 2] = 0.4 + (_SLAB_THICKNESS / _SLAB_C) * frac[:, 2]
    return frac @ cell.to(device=device, dtype=torch.float32), cell, pbc


def synthetic_packed_geometry(
    *,
    packs: int,
    atoms: int,
    samples_per_pack: int = 3,
    mode: int = 0,
    num_groups: int = 3,
    device: torch.device | str = "cuda",
    seed: int = 0,
    size_max: int = _SIZE_MAX,
) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
    """Packed geometry + per-atom live-group table.

    Returns ``(geom, live)`` with ``geom`` = ``pos (P,N,3)``, ``cell`` / ``inv`` ``(P,N,3,3)``,
    ``pbc (P,N,3)`` (fp32), ``amask`` / ``sid`` ``(P,N)`` (int32) -- exactly the
    :class:`~nvalchemi_models.models.chi._geometry.lattice_geom.LatticeGeom` fields -- and ``live (P,N,G)`` fp32.
    ``mode``: 0 the production mixture, 1 pbe crystals only, 2 molecules only, 3 crystals
    with every group live (the full long-range lattice sum). ``size_max`` caps the atoms per
    sample (small caps -> small cells -> many lattice images, the real-crystal regime).
    """
    device = torch.device(device)
    P, N, S, G = int(packs), int(atoms), int(samples_per_pack), int(num_groups)
    rng = random.Random(seed * 1_000_003 + 17)
    gen = torch.Generator(device=device).manual_seed(int(seed))
    pos = torch.zeros(P, N, 3, dtype=torch.float32, device=device)
    cell = torch.eye(3, dtype=torch.float32, device=device).expand(P, N, 3, 3).clone()
    inv = cell.clone()
    pbc = torch.zeros(P, N, 3, dtype=torch.float32, device=device)
    amask = torch.zeros(P, N, dtype=torch.int32, device=device)
    sid = torch.full((P, N), -1, dtype=torch.int32, device=device)
    live = torch.zeros(P, N, G, dtype=torch.float32, device=device)
    for b in range(P):
        off = 0
        for s, (n, kind, groups) in enumerate(
            _plan_pack(rng, N, S, mode, G, size_max=int(size_max))
        ):
            p, c64, pb = _sample_geometry(rng, gen, n, kind, S <= 1, device)
            pos[b, off : off + n] = p
            cell[b, off : off + n] = c64.to(device=device, dtype=torch.float32)
            inv[b, off : off + n] = torch.linalg.inv(c64).to(device=device, dtype=torch.float32)
            pbc[b, off : off + n] = pb.to(device=device, dtype=torch.float32)
            amask[b, off : off + n] = 1
            sid[b, off : off + n] = s
            live[b, off : off + n, list(groups)] = 1.0
            off += n
    return {"pos": pos, "cell": cell, "inv": inv, "pbc": pbc, "amask": amask, "sid": sid}, live


def head_group_index(
    sizes: tuple[int, ...] | list[int], device: torch.device | str = "cuda"
) -> torch.Tensor:
    """``(H,)`` int32 group index of every head for contiguous groups of the given sizes."""
    return torch.tensor(
        [g for g, n in enumerate(sizes) for _ in range(int(n))], dtype=torch.int32, device=device
    )


def head_mask_from_live(live: torch.Tensor, head_group: torch.Tensor) -> torch.Tensor:
    """``(P,N,H)`` fp32 head mask from the ``(P,N,G)`` live-group table."""
    return live[:, :, head_group.long()].contiguous()


def random_group_params(
    caps: tuple[float, ...] = (6.0, 12.0, 30.0),
    *,
    m: float = -23.0,
    seed: int = 0,
    device: torch.device | str = "cuda",
) -> torch.Tensor:
    """``(G,4)`` fp32 ``[cutoff, alpha, beta, m]`` per group: cutoff in the top quarter of its cap,
    alpha / beta inside the envelope clamp range ``[3, 9]``."""
    rng = random.Random(seed)
    rows = [
        [cap * rng.uniform(0.75, 1.0), rng.uniform(3.5, 8.5), rng.uniform(3.5, 8.5), m]
        for cap in caps
    ]
    return torch.tensor(rows, dtype=torch.float32, device=device)
