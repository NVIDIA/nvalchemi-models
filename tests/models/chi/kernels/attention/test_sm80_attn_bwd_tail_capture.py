# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""sm80 ``list_attn_bwd_bf16`` ``_params_tail``: the default backward hands the kernels the raw (2, 4) table; the 16-float tailed buffer is rebuilt on every call from the current ``params`` (a graph replay sees in-place updates), the per-(device, delta) tail is never published from inside a capture, and the process delta is read per call."""

from __future__ import annotations

import importlib.util

import pytest
import torch

from nvalchemi_models.models.chi._kernels._layout import KERNELS_ROOT
from tests.models.chi._arch import requires_arch

ENTRY = KERNELS_ROOT / "sm80/list_attention_backward/entry.py"

pytestmark = requires_arch(
    "sm80",
    reason="the sm80 list_attention_backward entry (sm80/list_attention_backward/entry.py) is the A100 path",
    available=torch.cuda.is_available(),
)


@pytest.fixture(scope="module")
def ae():
    spec = importlib.util.spec_from_file_location("entry_tail_test", ENTRY)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _expect(p, delta=0.5):
    t = torch.zeros(8, device=p.device)
    t[0] = delta
    return torch.cat((p.reshape(-1).float(), t))


def test_replay_rebuilds_from_current_params(ae):
    # the cat is not cached per params tensor: a captured call re-reads params on every replay, so an in-place update is seen
    p = torch.randn(2, 4, device="cuda")
    warm = ae._params_tail(p)  # eager: publishes the (device, delta) tail
    torch.testing.assert_close(warm, _expect(p), rtol=0, atol=0)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        got = ae._params_tail(p)
    p.mul_(2.0)
    g.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(got, _expect(p), rtol=0, atol=0)


def test_cold_tail_built_in_capture_is_unpublished(ae, monkeypatch):
    # a tail first built inside a capture is pool-bound: it must not enter the (device, delta) cache
    monkeypatch.setattr("nvalchemi_models.models.chi._layers.attention.cutoff._DELTA", 0.375)
    key = (torch.device("cuda", torch.cuda.current_device()), 0.375)
    ae._CM_TAILS.pop(key, None)
    p = torch.randn(2, 4, device="cuda")
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        got = ae._params_tail(p)
    g.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(got, _expect(p, 0.375), rtol=0, atol=0)
    assert key not in ae._CM_TAILS


def test_cache_follows_in_place_updates_and_delta(ae, monkeypatch):
    p = torch.randn(2, 4, device="cuda")
    first = ae._params_tail(p)
    p.add_(1.0)
    second = ae._params_tail(p)
    assert second is not first
    torch.testing.assert_close(second, _expect(p), rtol=0, atol=0)
    monkeypatch.setattr("nvalchemi_models.models.chi._layers.attention.cutoff._DELTA", 0.25)
    third = ae._params_tail(p)
    torch.testing.assert_close(third, _expect(p, 0.25), rtol=0, atol=0)
