# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The torch head chain pools the per-sample stress in fp64 and rounds ONCE (CPU)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from nvalchemi_models.models.chi._backends.cute.output_heads.torch_stages import (
    ChainDims,
    HeadChain,
    HeapWorkspace,
)


@pytest.mark.parametrize("transform", ["linear", "arcsinh"])
def test_stress_pooling_is_fp64_rounded_once(transform):
    m, k, s = 96, 2, 3
    g = torch.Generator().manual_seed(7)
    big = 1.0e4 * torch.randn(m // 2, k, 6, generator=g)
    raw = torch.cat([big, -big], 0) + 1.0e-3 * torch.randn(
        m, k, 6, generator=g
    )  # near-exact cancellation: the sum is ~1e-3 of the terms
    raw = raw.to(torch.float32)
    sid = torch.arange(m) % s
    valid = torch.ones(m, dtype=torch.bool)
    valid[-5:] = False
    sstd, smean = torch.rand(k, 3) + 0.5, torch.randn(k, 3)
    dsid = torch.tensor([0, 1, 2])
    dims = ChainDims(
        rows=m, hidden=8, inter=8, slots=k, out=10, samples=s, datasets=3, gradient=False
    )
    w = SimpleNamespace(s_std32=sstd, s_mean32=smean, s_transform=transform)
    chain = HeadChain(dims, HeapWorkspace("cpu"), w, None, None)
    oall = torch.zeros(m, k, 10)
    oall[..., 4:10] = raw
    chain.t("dsid", torch.int64, (s,)).copy_(dsid)
    out = torch.empty(k, s, 6)
    chain._stress(out, oall, sid, valid, ~valid, None)

    want = torch.zeros(s, k, 6, dtype=torch.float64)
    cnt = torch.zeros(s, dtype=torch.float64)
    live = raw.double() * valid.view(m, 1, 1)
    want.index_add_(0, sid, live)
    cnt.index_add_(0, sid, valid.double())
    want = (want / cnt.clamp_min(1.0).view(s, 1, 1)).permute(1, 0, 2)
    if transform == "arcsinh":
        want = want.sinh()
    want = (
        want * sstd[:, dsid].double().unsqueeze(-1) + smean[:, dsid].double().unsqueeze(-1)
    ).float()
    assert torch.equal(out, want)

    # the same pool in fp32 differs on this data (the test would not pin anything otherwise)
    p32 = torch.zeros(s, k, 6)
    p32.index_add_(0, sid, raw * valid.view(m, 1, 1))
    p32 = p32 / valid.float().new_zeros(s).index_add_(0, sid, valid.float()).clamp_min(1.0).view(
        s, 1, 1
    )
    alt = p32.permute(1, 0, 2)
    if transform == "arcsinh":
        alt = alt.sinh()
    alt = alt * sstd[:, dsid].unsqueeze(-1) + smean[:, dsid].unsqueeze(-1)
    assert not torch.equal(alt, want)
