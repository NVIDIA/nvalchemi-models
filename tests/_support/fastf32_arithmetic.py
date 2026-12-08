# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exact binary operands shared by host fixture checks and GPU qualification."""

from __future__ import annotations

import torch


def correction_plane_operands(
    path_width: int,
    *,
    rows: int = 65,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return CPU FP32 operands with three nonzero BF16 planes on both sides.

    Before exact power-of-two scaling, A = 1 + 2^-9 + 2^-18 and
    B = 1 + 2^-10 + 2^-20. RNE splitting returns those three terms exactly.
    A diagonal B gives one nonzero product per output, so K reduction order
    cannot affect the answer. Varying signs/scales exercises every K16 slice,
    both packed lanes, and row tails without introducing rounding ambiguity.
    """
    column = torch.arange(path_width)
    row = torch.arange(rows).unsqueeze(1)
    source_exponent = ((row + column) % 5 - 2).to(torch.int32)
    weight_exponent = ((2 * column) % 5 - 2).to(torch.int32)
    source_sign = torch.where((row + column) % 2 == 0, 1.0, -1.0)
    weight_sign = torch.where(column % 3 == 0, -1.0, 1.0)
    source = torch.ldexp(
        source_sign * (1.0 + 2.0**-9 + 2.0**-18),
        source_exponent,
    )
    weight = torch.diag(torch.ldexp(weight_sign * (1.0 + 2.0**-10 + 2.0**-20), weight_exponent))
    return source, weight
