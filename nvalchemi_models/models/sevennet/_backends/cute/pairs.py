# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Reverse-edge matching for a full (symmetric) neighbor list, on the GPU.

rev[e] = index of the edge (src[e] → dst[e]) whose vector is exactly -vec[e]. Every edge is keyed by
its atom pair and the identity of its vector among all vectors and their negations (exact values, no
rounding and no hash), the reversed keys are built from (src, dst, -vec), and two stable sorts of each
key set (vector, then pair) match them. Distinct images of one atom pair, including an atom and its
own periodic images at +v and -v, never collide.

A pair shares one radial value and one derivative between its two edges, so the two vectors must be
opposite to the last bit: a list where some edge has no distinct, exactly opposite partner returns
None, and the caller uses the per-edge kernels.
"""

import torch


def _lexsort(pair, vk):
    o = torch.argsort(vk, stable=True)
    return o[torch.argsort(pair[o], stable=True)]


def reverse_edges(dst, src, vec):
    E = dst.shape[0]
    if E == 0:
        return torch.empty(0, dtype=torch.long, device=dst.device)
    dst, src = dst.long(), src.long()  # the packed pair keys need 64 bits
    n = int(torch.maximum(dst.max(), src.max()).item()) + 1
    # one id per distinct vector value; + 0.0 gives -0.0 and 0.0 one id
    ids = torch.unique(torch.cat([vec, -vec]) + 0.0, dim=0, return_inverse=True)[1]
    p1, v1 = dst * n + src, ids[:E]
    p2, v2 = src * n + dst, ids[E:]
    o1, o2 = _lexsort(p1, v1), _lexsort(p2, v2)
    if not (torch.equal(p1[o1], p2[o2]) and torch.equal(v1[o1], v2[o2])):
        return None
    rev = torch.empty(E, dtype=torch.long, device=dst.device)
    rev[o2] = o1
    e_all = torch.arange(E, device=dst.device)
    if not (
        bool((rev != e_all).all())  # a zero-length self edge would be its own reverse
        and torch.equal(rev[rev], e_all)
        and torch.equal(dst[rev], src)
        and torch.equal(src[rev], dst)
        and bool((vec[rev] == -vec).all())
    ):
        return None
    return rev


def reverse_pairs(dst, src, vec, n_atoms):
    """``reverse_edges`` without reading anything back: (rev, ok), where ``ok`` is a 0-d bool tensor
    that is true when every edge has its distinct, exactly opposite partner (``rev`` is meaningless
    otherwise). ``n_atoms`` bounds the atom indices.

    Each edge is keyed by its unordered atom pair and its vector in the pair's orientation (from the
    lower to the higher atom; an atom's own periodic images by the sign of the first nonzero
    component), compared by exact bit patterns. One lexicographic sort puts every edge next to its
    reverse, which shares the key and has the opposite orientation.
    """
    E = dst.shape[0]
    dev = dst.device
    if E == 0 or E % 2:
        return torch.zeros(E, dtype=torch.long, device=dev), torch.tensor(E == 0, device=dev)
    dst, src = dst.long(), src.long()
    v = vec.float() + 0.0  # -0.0 and 0.0 compare as one value
    lead = torch.where(v[:, 0] != 0, v[:, 0], torch.where(v[:, 1] != 0, v[:, 1], v[:, 2]))
    flip = torch.where(dst == src, lead < 0, dst > src)
    raw = (torch.where(flip[:, None], -v, v) + 0.0).view(torch.int32)
    bits = raw.long() & 0xFFFFFFFF
    pair = torch.minimum(dst, src) * n_atoms + torch.maximum(dst, src)
    kxy = (bits[:, 0] << 32) | bits[:, 1]
    # any total order groups equal keys: z bits as signed 32-bit keys; the atom pair and z bits
    # share one 64-bit key while the pair index fits in 32 bits
    if n_atoms * n_atoms <= 2**31:
        o = torch.argsort(kxy, stable=True)
        o = o[torch.argsort(((pair << 32) | bits[:, 2])[o], stable=True)]
    else:
        o = torch.argsort(raw[:, 2], stable=True)
        o = o[torch.argsort(kxy[o], stable=True)]
        o = o[torch.argsort(pair[o], stable=True)]
    a, b = o[0::2], o[1::2]
    ok = (
        (pair[a] == pair[b])
        & (kxy[a] == kxy[b])
        & (bits[a, 2] == bits[b, 2])
        & (flip[a] != flip[b])  # also rules out an edge that is its own reverse (zero self edge)
    ).all()
    rev = torch.empty(E, dtype=torch.long, device=dev)
    rev[a] = b
    rev[b] = a
    return rev, ok
