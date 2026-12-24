# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU tests of the workspace arena: one allocation, named disjoint slices, views only, stable addresses."""

from __future__ import annotations

import pytest
import torch

from nvalchemi_models.models.chi._backends.cute.planning.arena import ALIGN, Arena, ArenaLayout


def layout():
    return ArenaLayout.from_requests({"a": 1000, "b": 4096, "c": 0, "d": 17})


def test_layout_offsets_aligned_and_disjoint():
    lo = layout()
    spans = sorted((s.offset, s.end) for s in lo)
    assert all(s.offset % ALIGN == 0 for s in lo)
    assert all(a_end <= b_start for (_, a_end), (b_start, _) in zip(spans, spans[1:]))
    assert lo.total_bytes % ALIGN == 0 and lo.total_bytes >= lo["d"].end
    assert lo.names == ("a", "b", "c", "d") and len(lo) == 4 and "a" in lo


def test_layout_rejects_bad_requests():
    with pytest.raises(ValueError, match="duplicate"):
        ArenaLayout.from_requests([("a", 1), ("a", 2)])
    with pytest.raises(ValueError, match="negative"):
        ArenaLayout.from_requests({"a": -1})
    assert ArenaLayout.from_requests({}).total_bytes == 0


def test_one_allocation_views_share_storage():
    ar = Arena(layout())
    storage = {ar.raw(n).untyped_storage().data_ptr() for n in ar.layout.names}
    assert len(storage) == 1
    t = ar.tensor("b", torch.float32, (16, 64))
    assert t.untyped_storage().data_ptr() in storage
    assert t.data_ptr() == ar.data_ptr + ar.layout["b"].offset


def test_slices_do_not_alias_and_roundtrip():
    ar = Arena(layout(), zero=True)
    a = ar.tensor("a", torch.float32, (250,))
    b = ar.tensor("b", torch.float64, (512,))
    a.fill_(1.0)
    b.fill_(2.0)
    assert torch.all(a == 1.0) and torch.all(b == 2.0)
    assert ar.raw("a").numel() == 1000 and ar.raw("c").numel() == 0


def test_tensor_bounds_checked():
    ar = Arena(layout())
    with pytest.raises(ValueError, match="needs"):
        ar.tensor("a", torch.float32, (251,))
    ar.tensor("a", torch.float32, (10, 5))  # smaller than the slice is fine
    with pytest.raises(KeyError):
        ar.tensor("nope", torch.float32, (1,))


def test_no_realloc_across_many_calls():
    ar = Arena(layout())
    ptr = ar.data_ptr
    for _ in range(100):
        ar.tensor("b", torch.float32, (1024,))
        ar.raw("a")
    assert (
        ar.data_ptr == ptr
        and ar.tensor("b", torch.float32, (1,)).data_ptr() == ptr + ar.layout["b"].offset
    )


def test_view_creation_does_not_allocate_storage():
    ar = Arena(ArenaLayout.from_requests({"big": 1 << 20}))
    base = ar.raw("big").untyped_storage().data_ptr()
    for _ in range(10):
        assert ar.tensor("big", torch.float32, (1 << 18,)).untyped_storage().data_ptr() == base


def test_release_then_use_fails():
    ar = Arena(layout())
    assert not ar.released
    ar.release()
    assert ar.released
    with pytest.raises(RuntimeError, match="released"):
        ar.raw("a")
    with pytest.raises(RuntimeError, match="released"):
        ar.tensor("a", torch.float32, (1,))


def test_overlay_groups_share_one_region():
    reqs = {"a": 100, "b": 300, "c": 500, "d": 200, "e": 50}
    plain = ArenaLayout.from_requests(reqs)
    lay = ArenaLayout.from_requests(reqs, overlay=[["b", "c"], ["d"]])
    assert (
        lay["a"].offset == 0 and lay["e"].offset >= 100
    )  # the non-overlaid slices keep the back-to-back order
    base = lay["b"].offset
    assert lay["d"].offset == base  # every group starts at the common base
    assert lay["c"].offset >= base + 300  # inside a group: back to back
    assert (
        lay.total_bytes == max(base + 300 + 500 + 256, base + 200)
        or lay.total_bytes < plain.total_bytes
    )
    assert lay.total_bytes < plain.total_bytes
    assert all(lay[n].nbytes == reqs[n] for n in reqs)


def test_overlay_rejects_unknown_or_repeated_names():
    with pytest.raises(ValueError):
        ArenaLayout.from_requests({"a": 8}, overlay=[["zz"]])
    with pytest.raises(ValueError):
        ArenaLayout.from_requests({"a": 8, "b": 8}, overlay=[["a"], ["a", "b"]])
