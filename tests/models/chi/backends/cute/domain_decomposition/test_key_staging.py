# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
"""The key staging's write helper ``step._copy16`` (16-byte element copies of row-strided views) and its group split ``step._groups_of``."""

from __future__ import annotations

import pytest
import torch

from nvalchemi_models.models.chi._backends.cute.domain_decomposition.step import _copy16, _groups_of


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_copy16_strided_key_side_slice(dtype):
    q = torch.randn(64, 3584).to(dtype)
    k = torch.zeros(100, 2304, dtype=dtype)
    _copy16(k[10:74], q[:, 1280:])
    assert torch.equal(k[10:74], q[:, 1280:])
    assert not k[:10].any() and not k[74:].any()


def test_copy16_falls_back_on_unaligned_widths():
    b = torch.randn(64, 30)
    c = torch.zeros(80, 30)
    _copy16(c[1:65], b)  # 30 % 4 != 0: the plain copy
    assert torch.equal(c[1:65], b)
    q = torch.randn(64, 3584)
    k = torch.zeros(100, 2302)
    _copy16(k[3:67], q[:, 1281:3583])  # odd column offset: the plain copy
    assert torch.equal(k[3:67], q[:, 1281:3583])


def test_groups_of_covers_the_runs_in_order():
    runs = [(5, 12), (20, 41)]
    groups = list(_groups_of(runs, 8))
    flat = [c for g in groups for a, b, _o in g for c in range(a, b)]
    assert flat == list(range(5, 12)) + list(range(20, 41))
    for g in groups:
        offset = 0
        for a, b, o in g:
            assert o == offset
            offset += b - a
        assert offset <= 8
    assert all(sum(b - a for a, b, _ in g) == 8 for g in groups[:-1])
