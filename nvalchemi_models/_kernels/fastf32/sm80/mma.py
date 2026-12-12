# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""SM80 warp-level BF16 MMA construction for BF16x6 kernels."""

from __future__ import annotations

from typing import Any

import cutlass
import cutlass.cute as cute


@cutlass.dsl_user_op
def make_bf16_tiled_mma(
    *,
    loc: Any = None,
    ip: Any = None,
) -> cute.TiledMma:
    """Tile four warp-level m16n8k16 BF16 MMA atoms over one CTA."""
    op = cute.nvgpu.warp.MmaF16BF16Op(
        cutlass.BFloat16,
        cutlass.Float32,
        (16, 8, 16),
    )
    return cute.make_tiled_mma(
        op,
        cute.make_layout((2, 2, 1)),
        permutation_mnk=(32, 32, 16),
        loc=loc,
        ip=ip,
    )


__all__ = ("make_bf16_tiled_mma",)
