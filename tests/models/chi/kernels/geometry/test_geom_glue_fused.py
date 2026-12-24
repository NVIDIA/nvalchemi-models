# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Launch lever 6c on a GPU (skipped without CUDA + the CuTe DSL): the one-launch ``overflow`` (atomic OR) equals ``overflow_words_reference`` (the former flag -> pack pair), including bit 31 of a word and samples that never overflow."""

from __future__ import annotations

import pytest
import torch

from nvalchemi_models.models.chi._backends.cute.embedding.torch_stages import (
    overflow_words_reference,
)


def _mods():
    if not torch.cuda.is_available():
        pytest.skip("no CUDA device")
    from nvalchemi_models.models.chi._backends.cute.planning.kernel_table import file_module

    return file_module("geometry_prep/geom_glue.py")


@pytest.mark.parametrize("samples", [1, 31, 32, 33, 64, 100, 1000])
def test_overflow_one_launch_equals_the_flag_pack_reference(samples):
    glue = _mods()
    dev = torch.device("cuda")
    g = torch.Generator(device="cpu").manual_seed(samples)
    rows, cap = 4096, 128
    sid = torch.randint(-1, samples, (rows,), generator=g)
    cnt = torch.randint(0, 2 * cap, (rows,), generator=g)
    cnt[torch.rand(rows, generator=g) < 0.7] = 0  # most rows do not overflow
    if samples > 31:
        sid[0], cnt[0] = 31, cap + 1  # bit 31 of word 0
    sid, cnt = sid.to(dev).to(torch.int32), cnt.to(dev).to(torch.int32)
    w = (samples + 31) // 32
    words = torch.full((w,), 123, dtype=torch.int32, device=dev)
    words.zero_()  # atoms zeroes it in the release chain
    glue.overflow(cnt, sid, words, cap, samples)
    torch.cuda.synchronize()
    want = overflow_words_reference(cnt, sid, cap, samples)
    assert torch.equal(words, want.to(words.dtype))
