# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``list_images.image_list_builder_fn``: None builds the image lists with ``lattice_neighbors_dense``; a set callable gets
``_build_lists``'s arguments, its tuple is returned as is, and a None return leaves the call to the dense builder."""

from __future__ import annotations

import pytest
import torch

from nvalchemi_models.models.chi._geometry import list_images


def _pack(P=2, N=24, seed=0):
    g = torch.Generator().manual_seed(seed)
    cell = torch.eye(3) * 7.0
    pos = torch.rand(P, N, 3, generator=g) * 7.0
    cell_pa = cell.expand(P, N, 3, 3).contiguous()
    inv_pa = torch.linalg.inv(cell).expand(P, N, 3, 3).contiguous()
    pbc = torch.ones(P, N, 3)
    amask = torch.ones(P, N, dtype=torch.int32)
    amask[:, N - 2 :] = 0
    sid = torch.zeros(P, N, dtype=torch.int32)
    sid[:, N - 2 :] = -1
    return pos, cell_pa, inv_pa, pbc, amask, sid


def _build(args, row_range=None):
    return list_images._build_lists(*args, 64, 4.0, row_range=row_range)


def test_unset_builds_with_the_dense_builder():
    assert list_images.image_list_builder_fn is None
    args = _pack()
    ref = list_images.lattice_neighbors_dense(*args, 64, 4.0)
    for a, b in zip(_build(args), ref):
        assert torch.equal(a, b)


@pytest.mark.parametrize("row_range", [None, (4, 12)])
def test_a_none_return_leaves_the_call_to_the_dense_builder(monkeypatch, row_range):
    args = _pack()
    calls = []

    def declines(*a, **kw):
        calls.append((a, kw))

    ref = _build(args, row_range)
    with monkeypatch.context() as m:
        m.setattr(list_images, "image_list_builder_fn", declines)
        got = _build(args, row_range)
    assert len(calls) == 1
    a, kw = calls[0]
    assert len(a) == 8 and all(t is x for t, x in zip(a[:6], args)) and a[6:] == (64, 4.0)
    assert kw == {"row_range": row_range}
    for x, y in zip(got, ref):
        assert torch.equal(x, y)
    assert list_images.image_list_builder_fn is None


def test_a_returned_tuple_is_the_list():
    args = _pack()
    sentinel = (
        torch.zeros(1),
        torch.ones(1),
        torch.zeros(1, dtype=torch.int32),
        torch.ones(1, dtype=torch.int32),
    )
    with pytest.MonkeyPatch.context() as m:
        m.setattr(list_images, "image_list_builder_fn", lambda *a, **kw: sentinel)
        got = _build(args)
    assert got is sentinel
    assert list_images.image_list_builder_fn is None
