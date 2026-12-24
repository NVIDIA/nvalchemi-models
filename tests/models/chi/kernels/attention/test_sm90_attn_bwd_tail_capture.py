# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The tailed attention ``params`` under CUDA-graph capture on H100 (sm90)."""

from __future__ import annotations

import pytest
import torch

from nvalchemi_models.models.chi._kernels._layout import KERNELS_ROOT
from tests.models.chi._arch import requires_arch

R4 = KERNELS_ROOT / "sm90/list_attention_backward/kernel.py"

pytestmark = requires_arch(
    "sm90",
    reason="the sm90 list_attention_backward r4 backward and the release tail cache under H100 graph capture",
    available=torch.cuda.is_available(),
)


@pytest.fixture
def A(monkeypatch):
    from nvalchemi_models.models.chi._backends.cute.attention import stage as _attention

    monkeypatch.setattr("nvalchemi_models.models.chi._layers.attention.cutoff._DELTA", 0.5)
    monkeypatch.setattr(_attention, "_TAILED", {})
    monkeypatch.setattr(_attention, "TAIL_CAPTURE_MISSES", [0])
    return _attention


def _expect(p, delta=0.5):
    t = torch.zeros(8, device=p.device)
    t[0] = delta
    return torch.cat((p.reshape(-1).float(), t))


def test_r4_reads_the_raw_table():
    src = R4.read_text()
    assert "CM_DELTA_IDX = 8" in src
    assert "if cute.size(mPar) > CM_DELTA_IDX:" in src, (
        "r4 must fall back to the constant taper width on the raw (2, 4) table"
    )
    assert "def _tail_params" not in src, (
        "the tail is the release driver's (_pretailed_params), not the bundle's"
    )


def test_warm_cache_capture_reuses_the_buffer(A):
    p = torch.randn(2, 4, device="cuda")
    warm = A._pretailed_params(p)  # the eager warm-up call
    torch.testing.assert_close(warm, _expect(p), rtol=0, atol=0)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        got = A._pretailed_params(p)
    assert got is warm, "a warm capture must reuse the cached buffer (no launch in the graph)"
    assert A.TAIL_CAPTURE_MISSES[0] == 0
    g.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(got, _expect(p), rtol=0, atol=0)


def test_cold_cache_capture_returns_the_raw_table_unpublished(A):
    p = torch.randn(2, 4, device="cuda")
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        got = A._pretailed_params(p)  # cold: no op, no host copy, must not raise
    g.replay()
    torch.cuda.synchronize()
    assert got is p, (
        "a cold capture hands the raw table to the bundle (which reads the tail itself)"
    )
    assert A.TAIL_CAPTURE_MISSES[0] == 1
    assert not A._TAILED, "a capture must not publish a buffer"


def test_cache_follows_in_place_updates(A):
    p = torch.randn(2, 4, device="cuda")
    first = A._pretailed_params(p)
    p.add_(1.0)
    second = A._pretailed_params(p)
    assert second is not first
    torch.testing.assert_close(second, _expect(p), rtol=0, atol=0)


def test_cache_keys_on_the_taper_width(A, monkeypatch):
    p = torch.randn(2, 4, device="cuda")
    a = A._pretailed_params(p)
    monkeypatch.setattr("nvalchemi_models.models.chi._layers.attention.cutoff._DELTA", 0.375)
    b = A._pretailed_params(p)
    assert b is not a
    torch.testing.assert_close(b, _expect(p, 0.375), rtol=0, atol=0)
