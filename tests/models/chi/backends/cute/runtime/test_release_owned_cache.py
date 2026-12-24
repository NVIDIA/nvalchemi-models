# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``OptimizedRuntime._owned``: the cached index tensors give the same values as the per-call build, and follow an in-place edit of the batch."""

from __future__ import annotations

import types

import torch

from nvalchemi_models.models.chi._backends.cute.runtime import OptimizedRuntime


def _stub(d2s):
    stub = types.SimpleNamespace(_slot_table=lambda: d2s)
    stub._owned_index = types.MethodType(OptimizedRuntime._owned_index, stub)
    stub._owned = types.MethodType(OptimizedRuntime._owned, stub)
    return stub


def _reference(d2s, batch, energy, forces, stress, per_slot_forces):
    """The uncached implementation (the code before the cache)."""
    slot_s = d2s[batch.dataset_id.clamp(min=0)]
    s_idx = torch.arange(energy.shape[0])
    e = energy[s_idx, slot_s].double()
    mask = batch.atom_mask
    if per_slot_forces:
        p, n = mask.shape
        slot_a = slot_s[batch.sample_id.clamp(min=0)]
        pi = torch.arange(p)[:, None].expand(p, n)
        ni = torch.arange(n)[None, :].expand(p, n)
        f = forces[pi, ni, slot_a]
    else:
        f = forces
    f = f * mask.unsqueeze(-1).to(f.dtype)
    st = None
    if stress is not None:
        st = stress[slot_s, s_idx] if stress.dim() == 3 else stress.clone()
    return e, f, st


def _batch():
    # P = 2 packs of N = 4 rows, S = 3 samples; sample_id -1 = padding
    return types.SimpleNamespace(
        dataset_id=torch.tensor([0, 2, 1]),
        sample_id=torch.tensor([[0, 0, 1, -1], [2, 2, -1, -1]]),
        atom_mask=torch.tensor([[1, 1, 1, 0], [1, 1, 0, 0]], dtype=torch.bool),
    )


def test_cached_owned_equals_the_uncached_build_and_follows_in_place_edits():
    g = torch.Generator().manual_seed(0)
    k = 3
    d2s = torch.tensor([2, 0, 1, 1])
    stub, batch = _stub(d2s), _batch()
    for per_slot in (True, False):
        energy = torch.randn(3, k, generator=g, dtype=torch.float64)
        forces = (
            torch.randn(2, 4, k, 3, generator=g) if per_slot else torch.randn(2, 4, 3, generator=g)
        )
        stress = torch.randn(k, 3, 6, generator=g)
        for _ in range(2):  # build, then the cached call
            got = stub._owned(batch, energy, forces, stress, per_slot_forces=per_slot)
            want = _reference(d2s, batch, energy, forces, stress, per_slot)
            for a, b in zip(got, want, strict=True):
                torch.testing.assert_close(a, b, rtol=0, atol=0)
        key_before = stub._owned_cache[0]
        batch.dataset_id[0] = 1  # in place: the version counter changes the cache key
        got = stub._owned(batch, energy, forces, stress, per_slot_forces=per_slot)
        want = _reference(d2s, batch, energy, forces, stress, per_slot)
        assert stub._owned_cache[0] != key_before
        for a, b in zip(got, want, strict=True):
            torch.testing.assert_close(a, b, rtol=0, atol=0)
        batch.dataset_id[0] = 0
