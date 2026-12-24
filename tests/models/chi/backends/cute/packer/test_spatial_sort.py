# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU tests of the release pipeline's spatial (Hilbert) atom order (``nvalchemi_models.models.chi._backends.cute.spatial_sort``)."""

from __future__ import annotations

from types import SimpleNamespace

import torch

from nvalchemi_models.models.chi._backends.cute.spatial_sort import (
    SORT_MIN_ATOMS,
    hilbert_system_order,
    resort_packing,
    sort_skip_reason,
)


def _systems(sizes, periodic, seed=0):
    g = torch.Generator().manual_seed(seed)
    pos, sysid, cells = [], [], []
    for s, n in enumerate(sizes):
        side = 4.0 * round(n ** (1 / 3) + 1)
        pos.append(torch.rand(n, 3, generator=g) * side)
        sysid.append(torch.full((n,), s))
        cells.append(torch.eye(3) * side if periodic else torch.eye(3) * 300.0)
    return (
        torch.cat(pos),
        torch.cat(sysid),
        torch.stack(cells),
        torch.full((len(sizes), 3), periodic, dtype=torch.bool),
    )


def _path_len(pos, order, sysid):
    tot = 0.0
    for s in sysid.unique():
        idx = order[sysid[order] == s]
        tot += float((pos[idx[1:]] - pos[idx[:-1]]).norm(dim=-1).sum())
    return tot


def test_order_is_a_system_grouped_permutation_and_much_shorter_than_random():
    for periodic in (False, True):
        pos, sysid, cell, pbc = _systems([300, 17, 500], periodic)
        order = hilbert_system_order(pos, sysid, cell, pbc)
        assert sorted(order.tolist()) == list(range(pos.shape[0]))
        assert torch.equal(sysid[order], torch.sort(sysid).values)  # grouped by ascending system
        rand = torch.cat([torch.nonzero(sysid == s).flatten() for s in sysid.unique()])
        assert _path_len(pos, order, sysid) < 0.35 * _path_len(pos, rand, sysid)


def test_order_is_invariant_to_the_input_order_up_to_ties():
    pos, sysid, cell, pbc = _systems([400, 260], True, seed=3)
    o1 = hilbert_system_order(pos, sysid, cell, pbc)
    shuf = torch.randperm(pos.shape[0], generator=torch.Generator().manual_seed(1))
    o2 = hilbert_system_order(pos[shuf], sysid[shuf], cell, pbc)
    assert torch.equal(pos[o1], pos[shuf][o2])  # the same sequence of positions


def test_periodic_wrap_makes_equivalent_positions_sort_alike():
    pos, sysid, cell, pbc = _systems([300], True)
    shifted = pos + cell[0, 0] * torch.tensor([1.0, -2.0, 3.0])  # whole lattice vectors
    o1 = hilbert_system_order(pos, sysid, cell, pbc)
    o2 = hilbert_system_order(shifted, sysid, cell, pbc)
    assert (o1 == o2).float().mean() > 0.99  # float rounding at a cell face may swap a neighbour


def _fake_packed(sizes, n_row, gen):
    """Systems laid out contiguously in pack rows of ``n_row`` slots (padding after each row's last system), like adapt_input."""
    f2p, cur_row, used = [], 0, 0
    for n in sizes:
        if used + n > n_row:
            cur_row, used = cur_row + 1, 0
        f2p.extend(range(cur_row * n_row + used, cur_row * n_row + used + n))
        used += n
    p = cur_row + 1
    t = sum(sizes)
    z = torch.zeros(p * n_row, dtype=torch.long)
    pos = torch.zeros(p * n_row, 3)
    fixed = torch.zeros(p * n_row, dtype=torch.long)
    f2p_t = torch.tensor(f2p)
    caller_z = torch.randint(1, 90, (t,), generator=gen)
    z[f2p_t] = caller_z
    fixed[f2p_t] = torch.randint(0, 2, (t,), generator=gen)
    return (
        SimpleNamespace(
            pos=pos.view(p, n_row, 3),
            atomic_numbers=z.view(p, n_row),
            fixed=fixed.view(p, n_row),
            meta={"flat_to_packed_index": f2p_t.clone()},
        ),
        caller_z,
        fixed[f2p_t].clone(),
    )


def test_resort_round_trip_keeps_slot_sets_and_every_atom_row():
    gen = torch.Generator().manual_seed(5)
    sizes = [300, 130, 200, 40]
    pos, sysid, cell, pbc = _systems(sizes, False, seed=2)
    packed, caller_z, caller_fixed = _fake_packed(sizes, 512, gen)
    old_f2p = packed.meta["flat_to_packed_index"].clone()
    order = hilbert_system_order(pos, sysid, cell, pbc)
    resort_packing(packed, order, sysid)
    new_f2p = packed.meta["flat_to_packed_index"]
    for s in range(len(sizes)):  # a system keeps its slot SET
        m = sysid == s
        assert torch.equal(torch.sort(old_f2p[m]).values, torch.sort(new_f2p[m]).values)
    # the caller's atom a is found at its (new) slot, in every per-atom field; the scatter of the caller's rows by f2p is the inverse
    assert torch.equal(packed.atomic_numbers.view(-1)[new_f2p], caller_z)
    assert torch.equal(packed.fixed.view(-1)[new_f2p], caller_fixed)
    flat = packed.pos.view(-1, 3)
    flat[new_f2p] = pos  # what every call does
    assert torch.equal(
        flat[new_f2p], pos
    )  # forces gathered by the same map come out in the caller's order
    pad = torch.ones(flat.shape[0], dtype=torch.bool)
    pad[new_f2p] = False
    assert not packed.atomic_numbers.view(-1)[pad].any()  # padding stays padding
    # consecutive slots of a system follow the curve (shorter than the caller's order)
    for s in (0, 2):
        slots = torch.sort(new_f2p[sysid == s]).values
        along = (flat[slots][1:] - flat[slots][:-1]).norm(dim=-1).sum()
        raw = (pos[sysid == s][1:] - pos[sysid == s][:-1]).norm(dim=-1).sum()
        assert along < 0.35 * raw


def test_skip_reasons():
    assert sort_skip_reason(10_000, True) is None
    assert "spatial_sort=False" in sort_skip_reason(10_000, False)
    assert str(SORT_MIN_ATOMS) in sort_skip_reason(SORT_MIN_ATOMS, True)
    assert sort_skip_reason(SORT_MIN_ATOMS + 1, True) is None
