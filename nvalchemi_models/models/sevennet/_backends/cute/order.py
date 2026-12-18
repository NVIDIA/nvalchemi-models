# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Spatial atom order and spatially compact atom chunks from the graph alone (no positions needed).

Positions are integrated along a BFS tree of the neighbor graph (each atom gets its parent's position
plus the connecting edge vector), so neighboring atoms get nearby coordinates except across the
periodic seam where the BFS front meets itself. Atoms are then sorted along a Morton (Z-order) curve
of those coordinates and cut into runs of `target` atoms: compact 3D blocks, so most atom pairs within
the cutoff fall inside one chunk.
"""

import torch


def component_roots(dst, src, n_atoms):
    """Whether each atom is the lowest-indexed atom of its connected component.

    Minimum-label propagation over the edges finds every component at once: the number of
    rounds (one host synchronization each) is the largest component diameter in hops, not
    the number of components, so a batch of many structures costs as much as its largest one.
    """
    ids = torch.arange(n_atoms, device=dst.device)
    label = ids
    while True:
        lower = label.scatter_reduce(0, dst, label[src], "amin")
        lower = lower.scatter_reduce(0, src, lower[dst], "amin")  # both directions per round
        if torch.equal(lower, label):
            return label == ids
        label = lower


def bfs_positions(dst, src, vec, n_atoms):
    """Positions consistent with edge vectors along BFS trees, one tree per connected component,
    all grown together from each component's lowest-indexed atom (one synchronization per level)."""
    pos = torch.zeros(n_atoms, 3, dtype=vec.dtype, device=vec.device)
    seen = component_roots(dst, src, n_atoms)
    while True:
        e = torch.nonzero(seen[src] & ~seen[dst]).squeeze(1)
        if e.numel() == 0:
            break
        d = dst[e]
        pos[d] = pos[src[e]] + vec[e]  # any parent; all are consistent locally
        seen[d] = True
    return pos


def _spread3(x):
    """Spread the low 10 bits of x so they occupy every third bit (Morton interleave)."""
    x = x & 0x3FF
    x = (x | (x << 16)) & 0x030000FF
    x = (x | (x << 8)) & 0x0300F00F
    x = (x | (x << 4)) & 0x030C30C3
    x = (x | (x << 2)) & 0x09249249
    return x


def spatial_rank(dst, src, vec, n_atoms, batch=None):
    """Rank of every atom along a Morton curve of its BFS position (a permutation of 0..n_atoms-1);
    with `batch` (structure index per atom) the structures follow one another."""
    pos = bfs_positions(dst, src, vec, n_atoms)
    lo = pos.min(0).values
    span = (pos.max(0).values - lo).clamp_min(1e-6)
    q = ((pos - lo) / span * 1023).long().clamp(0, 1023)
    code = _spread3(q[:, 0]) | (_spread3(q[:, 1]) << 1) | (_spread3(q[:, 2]) << 2)
    if batch is not None:
        code = code | (batch.long() << 30)
    rank = torch.empty(n_atoms, dtype=torch.long, device=vec.device)
    rank[torch.argsort(code, stable=True)] = torch.arange(n_atoms, device=vec.device)
    return rank


def spatial_chunks(dst, src, vec, n_atoms, target):
    """Chunk index per atom: runs of `target` atoms along a Morton curve of BFS positions."""
    return spatial_rank(dst, src, vec, n_atoms) // target
