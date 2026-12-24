# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``FusedImageLists``: the builder hook it sets, what it declines (counted and logged once), and its refusals."""

from __future__ import annotations

import logging

import pytest
import torch

from nvalchemi_models.models.chi._backends.cute.training import fused_image_lists as fil
from nvalchemi_models.models.chi._geometry import list_images as li
from nvalchemi_models.models.chi.training import FusedImageLists, FusedImageListsRefused


@pytest.fixture(autouse=True)
def _hook(monkeypatch):
    monkeypatch.setattr(li, "image_list_builder_fn", None, raising=False)
    FusedImageLists.clear()
    yield
    FusedImageLists.clear()


def _cpu_model():
    return torch.nn.Linear(2, 2)


def _inputs(device="cpu", dtype=torch.float32):
    p, n = 1, 4
    return (
        torch.zeros(p, n, 3, dtype=dtype, device=device),
        torch.eye(3, dtype=dtype, device=device).expand(p, n, 3, 3),
        torch.eye(3, dtype=dtype, device=device).expand(p, n, 3, 3),
        torch.ones(p, n, 3, dtype=dtype, device=device),
        torch.ones(p, n, device=device),
        torch.zeros(p, n, dtype=torch.int32, device=device),
    )


def test_the_mode_is_validated():
    with pytest.raises(ValueError, match="mode"):
        FusedImageLists(mode="sometimes")


def test_on_a_cpu_model_auto_leaves_the_reference_and_kernel_refuses():
    line = FusedImageLists().apply(_cpu_model())
    assert "left on the torch reference" in line and li.image_list_builder_fn is None
    with pytest.raises(FusedImageListsRefused, match="CUDA"):
        FusedImageLists(mode="kernel").apply(_cpu_model())
    assert li.image_list_builder_fn is None


def test_a_package_without_the_hook_refuses(monkeypatch):
    monkeypatch.delattr(li, "image_list_builder_fn", raising=False)
    with pytest.raises(FusedImageListsRefused, match="no image-list builder hook"):
        FusedImageLists().apply(_cpu_model())


def test_auto_declines_what_the_kernel_does_not_serve_logs_each_reason_once_and_counts(caplog):
    with caplog.at_level(logging.WARNING, logger=fil.__name__):
        for _ in range(3):
            assert fil._build("auto", *_inputs(), 32, 6.0) is None
        assert fil._build("auto", *_inputs(), 32, 6.0, row_range=(0, 2)) is None
    counts = FusedImageLists.fallbacks()
    assert sorted(counts.values()) == [1, 3]
    assert any("CUDA" in k for k in counts) and any("row window" in k for k in counts)
    assert len([r for r in caplog.records if "stays on the torch reference" in r.getMessage()]) == 2
    FusedImageLists.fallbacks().clear()
    assert FusedImageLists.fallbacks() == counts  # a copy: changing it changes nothing


def test_kernel_mode_raises_for_a_declined_call():
    with pytest.raises(FusedImageListsRefused, match="row window"):
        fil._build("kernel", *_inputs(), 32, 6.0, row_range=(0, 2))
    with pytest.raises(FusedImageListsRefused, match="CUDA"):
        fil._build("kernel", *_inputs(), 32, 6.0)


def test_clear_restores_the_reference_and_forgets_the_counts():
    li.image_list_builder_fn = object()
    fil._build("auto", *_inputs(), 32, 6.0)
    FusedImageLists.clear()
    assert li.image_list_builder_fn is None and FusedImageLists.fallbacks() == {}


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
def test_the_hook_builds_the_lists_on_the_kernel_and_a_fp64_call_stays_on_the_reference(
    monkeypatch,
):
    from nvalchemi_models.models.chi._kernels._operations import kernel_usable

    if not kernel_usable("list_images"):
        pytest.skip("the list_images kernel does not load on this device")
    net = torch.nn.Linear(2, 2).cuda()
    line = FusedImageLists().apply(net)
    assert "process-wide" in line and callable(li.image_list_builder_fn)
    out = li.image_list_builder_fn(*_inputs("cuda"), 40, 6.0, row_range=None)
    disp, dist, col, cnt = out
    assert (
        disp.shape == (1, 4, 40, 3)
        and dist.shape == (1, 4, 40)
        and col.dtype == torch.int32
        and cnt.shape == (1, 4)
    )
    assert (
        li.image_list_builder_fn(*_inputs("cuda", torch.float64), 40, 6.0, row_range=None) is None
    )
    assert any("float64" in k for k in FusedImageLists.fallbacks())


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
@pytest.mark.parametrize("capacity", [40, 45, 64])
def test_the_list_is_what_the_torch_builder_returns_for_the_same_call_including_past_the_capacity(
    capacity,
):
    """A capacity that is not a multiple of 32, with rows that have more images than it: same width, same first slots, same true counts."""
    from nvalchemi_models.models.chi._backends.cute.embedding.torch_stages import (
        cell_geometry_reference,
    )
    from nvalchemi_models.models.chi._kernels._operations import kernel_usable

    if not kernel_usable("list_images"):
        pytest.skip("the list_images kernel does not load on this device")
    dev, n_atoms, box = torch.device("cuda"), 60, 9.0
    g = torch.Generator().manual_seed(0)
    n = 128
    pos = torch.zeros(n, 3)
    pos[:n_atoms] = torch.rand(n_atoms, 3, generator=g) * box
    sid = torch.full((n,), -1, dtype=torch.int32)
    sid[:n_atoms] = 0
    am = (sid >= 0).to(torch.int32)
    pos, sid, am = pos.to(dev), sid.to(dev), am.to(dev)
    cell, pbc = (torch.eye(3) * box).to(dev), torch.ones(3, dtype=torch.bool, device=dev)
    _, _, cpa, ipa, ppa = cell_geometry_reference(cell[None], pbc[None], sid[None])
    args = (pos[None], cpa, ipa, ppa, am[None].float(), sid[None])
    ref = li.lattice_neighbors_dense(*args, capacity, 6.0)
    got = fil._build("kernel", *args, capacity, 6.0)
    assert int(ref[3].max()) > capacity  # rows overflow: the case that used to differ
    for a, b in zip(got, ref, strict=True):
        assert a.shape == b.shape and a.dtype == b.dtype
    assert torch.equal(got[3], ref[3]) and torch.equal(got[2], ref[2])
    assert torch.equal(got[0], ref[0])
    torch.testing.assert_close(got[1], ref[1], rtol=0, atol=1e-5)
