# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The ONE bf16 backward writes EVERY cell of its outputs itself (the square multi-pack class from its kernels, every other class after a ``zero_out`` clear in ``kernel.run``): the wrapper allocates ``empty`` (no zero-fill cost) on every shape."""

from __future__ import annotations

import pytest
import torch

from nvalchemi_models.models.chi._backends.cute.attention import list_attention as lfa


def _call_forward(monkeypatch, slots: int):
    seen = {}

    class _Stub:
        def run(self, *a):
            seen["outs"] = a[
                -8:
            ]  # the kernel writes nothing: what the buffers hold is what the allocation gave
            seen["dtypes"] = [t.dtype for t in a[-8:]]

    monkeypatch.setattr(
        lfa, "kernel", lambda name, dev: seen.setdefault("bundle", name) and _Stub()
    )
    # make a garbage-holding allocator visible: torch.empty returns NaN-filled memory
    real_empty = torch.empty

    def nan_empty(*a, **kw):
        t = real_empty(*a, **kw)
        return t.fill_(float("nan")) if t.is_floating_point() else t

    monkeypatch.setattr(torch, "empty", nan_empty)
    monkeypatch.setattr(
        torch, "empty_like", lambda t, **kw: nan_empty(t.shape, dtype=t.dtype, device=t.device)
    )
    P, H, HL, DH, N = 1, 24, 12, 128, 8
    q = torch.zeros(P, H, N, DH, dtype=torch.bfloat16)
    k = torch.zeros(P, H, N, DH, dtype=torch.bfloat16)
    z = torch.zeros
    lfa._ListFusedAttentionR7Bwd.forward(
        q, k, k, z(P, N, slots, 3), z(P, N, slots), z(P, N, slots, dtype=torch.int32), z(P, N, HL, 64), z(P, N, HL, 64),
        z(P, N, 3), z(P, N, dtype=torch.int32), z(P, N, dtype=torch.int32), z(2, 3), z(P, N, H), z(P, 1), z(P, 1, dtype=torch.int32),
        z(P, N, H, DH), z(P, H, N), z(P, N, H, DH), z(P, N, HL, 24), 1.0, 9.0, 1.0, 0, 0, 0,
    )  # fmt: skip
    return seen


@pytest.mark.parametrize("slots", [2048, 64])
def test_wrapper_allocates_empty_for_the_one_backward(monkeypatch, slots):
    seen = _call_forward(monkeypatch, slots)
    assert seen["bundle"] == lfa.LIST_ATTN_BWD_BUNDLE
    finite = [bool(torch.isfinite(t.float()).all()) for t in seen["outs"]]
    assert not any(
        finite
    )  # the kernel writes every cell itself: the allocation stays ``empty`` (the stub wrote nothing: NaN)
