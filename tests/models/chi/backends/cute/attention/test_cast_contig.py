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
# limitations under the License.

"""``_cast_contig`` (one kernel for the wrappers' fp32 + contiguous casts) equals ``x.to(dtype).contiguous()`` bitwise."""

from __future__ import annotations

import pytest
import torch

from nvalchemi_models.models.chi._backends.cute.attention.list_attention import _cast_contig


def _cases():
    yield torch.randn(4, 6, 8, dtype=torch.bfloat16).transpose(1, 2)
    yield torch.randn(4, 6, 8).transpose(0, 2)
    yield torch.randn(5, 1, 8, dtype=torch.bfloat16)[:, :, ::2]
    yield torch.randn(3, 4, 8).expand(
        2, 3, 4, 8
    )  # stride 0, already fp32: ``.to`` alone would return it as is
    yield torch.randn(3, 4, 8, dtype=torch.bfloat16).expand(2, 3, 4, 8)
    yield torch.randn(2, 3, 1, 4).expand(2, 3, 5, 4).double()


@pytest.mark.parametrize("dtype", [torch.float32, torch.int32])
def test_cast_contig_matches_to_contiguous(dtype):
    for x in _cases():
        x = x if dtype == torch.float32 else x * 10
        ref, new = x.to(dtype).contiguous(), _cast_contig(x, dtype)
        assert new.is_contiguous() and new.dtype == dtype and new.stride() == ref.stride()
        assert torch.equal(ref, new)
