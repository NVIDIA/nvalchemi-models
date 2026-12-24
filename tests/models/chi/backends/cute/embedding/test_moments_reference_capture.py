# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The release moments reference stage (sm_90 / sm_80 stopgap) under CUDA-graph capture: the env cutoffs are read on the host ONCE (the eager call) and reused, so the captured call makes no host read; a given ``cutoffs`` list is the same result as the in-function read."""

from __future__ import annotations

import pytest
import torch

from nvalchemi_models.models.chi._backends.cute.embedding import stage as E
from nvalchemi_models.models.chi._backends.cute.embedding import torch_stages as ref
from tests.models.chi.backends.cute.embedding.test_disp_moments import _system


def _args(x):
    return (
        x["nbr_disp"], x["nbr_dist"], x["pos"], x["amask"], x["sid"].long(), x["centers"], x["width"], x["eparams"],
        x["group_mask"], 6.0,
    )  # fmt: skip


@pytest.mark.parametrize("mode", ["crystal", "molecule"])
def test_given_cutoffs_equal_the_host_read(mode):
    x = _system(mode, seed=4, packs=[[11, 9]], n_pad=24, m=16)
    m0, o0 = ref.moments_reference(*_args(x))
    m1, o1 = ref.moments_reference(*_args(x), cutoffs=E._env_cutoffs(x["eparams"]))
    assert torch.equal(m0, m1) and torch.equal(o0, o1)


def test_env_cutoffs_cache_follows_the_tensor_and_its_version():
    ep = torch.tensor([[5.0, 2.5, 3.0], [9.0, 2.0, 3.0]], dtype=torch.float64)
    assert E._env_cutoffs(ep) == [5.0, 9.0]
    assert E._ENV_CUTOFFS[id(ep)][2] == [5.0, 9.0]
    ep[1, 0] = 8.0  # an in-place update bumps the version: re-read
    assert E._env_cutoffs(ep) == [5.0, 8.0]
    key = id(ep)
    del ep
    assert key not in E._ENV_CUTOFFS  # dropped with the tensor (no stale hit on a reused address)


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("mode", ["crystal", "molecule"])
def test_moments_reference_stage_captures(mode):
    x = _system(mode, seed=5, packs=[[11, 9]], n_pad=24, m=16, device="cuda")
    args = _args(x)
    ep = x["eparams"]
    eager_m, eager_o = ref.moments_reference(*args, cutoffs=E._env_cutoffs(ep))
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):  # warm-up on a side stream (the capture idiom)
        ref.moments_reference(*args, cutoffs=E._env_cutoffs(ep))
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        cm, co = ref.moments_reference(*args, cutoffs=E._env_cutoffs(ep))
    g.replay()
    torch.cuda.synchronize()
    assert torch.equal(cm, eager_m) and torch.equal(co, eager_o)


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_first_read_under_capture_is_refused():
    ep = torch.tensor([[5.0, 2.5, 3.0], [9.0, 2.0, 3.0]], dtype=torch.float64, device="cuda")
    g = torch.cuda.CUDAGraph()
    with pytest.raises(RuntimeError, match="under capture"), torch.cuda.graph(g):
        E._env_cutoffs(ep)
