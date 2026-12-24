# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Host-count slicing of the routed head: same rows as the device counts, same values as dense."""

from __future__ import annotations

import torch

from nvalchemi_models.models.chi._heads.stacked import (
    BatchedHeadStack,
    _sliced_slot_mlp,
    routed_slot_row_counts,
)


def _synthetic(
    seed: int, packs: int = 3, atoms: int = 16, num_slots: int = 3, num_datasets: int = 5
):
    g = torch.Generator().manual_seed(seed)
    dataset_to_slot = [0, 1, -1, 2, 1][:num_datasets]  # dataset 2 unowned
    natoms = torch.randint(1, 7, (7,), generator=g).tolist()
    dataset_ids = torch.randint(0, num_datasets, (7,), generator=g).tolist()
    # place samples greedily into packs (first fit)
    atom_mask = torch.zeros(packs, atoms, dtype=torch.bool)
    sample_id = torch.full((packs, atoms), -1, dtype=torch.long)
    fill = [0] * packs
    kept_n, kept_d = [], []
    for s, (n, d) in enumerate(zip(natoms, dataset_ids, strict=True)):
        for p in range(packs):
            if fill[p] + n <= atoms:
                atom_mask[p, fill[p] : fill[p] + n] = True
                sample_id[p, fill[p] : fill[p] + n] = s
                fill[p] += n
                kept_n.append(n)
                kept_d.append(d)
                break
    table = torch.tensor(dataset_to_slot, dtype=torch.long)
    ds = torch.tensor(dataset_ids, dtype=torch.long)
    slot_of_sample = table[ds]
    slot = slot_of_sample[sample_id.clamp(min=0)]
    slot_per_atom = torch.where(atom_mask, slot, torch.full_like(slot, -1))
    return slot_per_atom, kept_n, kept_d, dataset_to_slot


def test_host_counts_match_device_scatter_counts() -> None:
    for seed in range(5):
        slot_per_atom, kept_n, kept_d, table = _synthetic(seed)
        k = 3
        rows = slot_per_atom.numel()
        host = routed_slot_row_counts(kept_n, kept_d, table, k, rows)
        flat = slot_per_atom.reshape(-1)
        keys = torch.where(flat >= 0, flat, torch.full_like(flat, k - 1))
        device = (
            torch.zeros(k, dtype=torch.long).scatter_add_(0, keys, torch.ones_like(keys)).tolist()
        )
        assert host == device, (seed, host, device)
        assert sum(host) == rows


def test_sliced_mlp_matches_dense_on_owning_slot() -> None:
    torch.manual_seed(0)
    k, hidden, inter, out = 3, 8, 16, 4
    head = BatchedHeadStack(k, hidden, inter, out, "silu")
    with torch.no_grad():
        for p in head.parameters():
            p.normal_()
    slot_per_atom, kept_n, kept_d, table = _synthetic(3)
    packs, atoms = slot_per_atom.shape
    x = torch.randn(packs, atoms, hidden)
    dense = head(x)  # (P, N, K, out)
    counts = routed_slot_row_counts(kept_n, kept_d, table, k, packs * atoms)
    routed = head(x, slot_per_atom, counts)
    # owning-slot channel equals dense; every other channel is exactly zero
    for p in range(packs):
        for a in range(atoms):
            s = int(slot_per_atom[p, a])
            if s < 0:
                assert torch.all(routed[p, a] == 0)
                continue
            torch.testing.assert_close(routed[p, a, s], dense[p, a, s], atol=1e-5, rtol=1e-5)
            others = [j for j in range(k) if j != s]
            assert torch.all(routed[p, a, others] == 0)


def test_sliced_mlp_rejects_bad_counts() -> None:
    xs = torch.randn(10, 4)
    w = torch.randn(2, 4, 6)
    d = torch.randn(2, 6, 3)
    try:
        _sliced_slot_mlp(xs, [4, 4], w, w, d, torch.nn.functional.silu)
    except RuntimeError as exc:
        assert "rows" in str(exc)
    else:
        raise AssertionError("counts that do not cover the rows must raise")
