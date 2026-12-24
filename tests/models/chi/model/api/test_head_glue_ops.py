# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The head glue one-liner of ``_backends/cute/output_heads/stage.py`` against the two-op form it replaced (integers: bit-identical), CPU."""

from __future__ import annotations

import torch


def test_sample_id_from_the_validity_mask_matches_fill_then_masked_fill():
    sid = torch.randint(-1, 3, (1, 40), dtype=torch.int32)
    valid = torch.empty(1, 40, dtype=torch.bool)
    torch.eq(sid, 0, out=valid)
    ref = torch.empty(1, 40, dtype=torch.int32)
    ref.fill_(-1)
    ref.masked_fill_(valid, 0)
    out = torch.empty(1, 40, dtype=torch.int32)
    torch.add(valid, -1, out=out)
    assert torch.equal(out, ref)
