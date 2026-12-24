# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""First norm plus conservative runtime folded-GEMM output tile masks."""

import cutlass
import cutlass.cute as cute
from cutlass import Boolean, Float64


@cute.jit
def _support_half(
    centres: cute.Tensor,
    widths: cute.Tensor,
    env_params: cute.Tensor,
    lane,
    GROUP: cutlass.Constexpr,
    HALF: cutlass.Constexpr,
):
    support = Boolean(False)
    cutoff = Float64(env_params[GROUP, 0])
    for piece in cutlass.range_constexpr(2):
        centre = HALF * 64 + piece * 32 + lane
        c = Float64(centres[GROUP, centre])
        w = Float64(widths[GROUP, centre])
        lower = c - Float64(8.0) * w
        upper = c + Float64(8.0) * w
        support = support | ((upper > Float64(0.0)) & (lower < cutoff))
    return cute.arch.vote_any_sync(support)
