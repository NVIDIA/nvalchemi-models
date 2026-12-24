# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``pipeline.cell_volume`` (the release step's stress denominator, one launch fewer) against the two-op form it replaced, CPU."""

from __future__ import annotations

import torch

from nvalchemi_models.models.chi._backends.cute.planning.pipeline import cell_volume


def _old(cell):
    a, b, c = cell[:, 0], cell[:, 1], cell[:, 2]
    return (a * torch.linalg.cross(b, c)).sum(-1).abs().clamp_min_(1e-12)


def test_cell_volume_matches_abs_then_clamp():
    g = torch.Generator().manual_seed(0)
    eps = torch.tensor([1e-12])
    cell = torch.randn(64, 3, 3, generator=g) * 6.0 + 4.0 * torch.eye(3)
    cell[::2] = -cell[::2]  # left-handed cells: the sign must vanish
    torch.testing.assert_close(cell_volume(cell, eps), _old(cell), rtol=2e-6, atol=0)


def test_degenerate_cell_is_floored_not_zero():
    eps = torch.tensor([1e-12])
    cell = torch.zeros(2, 3, 3)
    cell[1, 0, 0] = 1.0  # rank 1: volume 0
    v = cell_volume(cell, eps)
    assert torch.all(v > 0) and torch.all(v < 1e-11)
