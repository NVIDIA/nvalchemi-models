# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""SM90 register-sourced WGMMA construction for BF16x6 kernels."""

from __future__ import annotations

from typing import Any

import cutlass
import cutlass.cute as cute
from cutlass.cute.nvgpu.warpgroup import mma as warpgroup_mma


@cutlass.dsl_user_op
def make_bf16_tiled_mma(
    tile_m: int,
    tile_n: int,
    *,
    loc: Any = None,
    ip: Any = None,
) -> cute.TiledMma:
    """Build an RMEM-A, K-major BF16 WGMMA tile."""
    major = cute.nvgpu.OperandMajorMode.K
    op = warpgroup_mma.MmaF16BF16Op(
        cutlass.BFloat16,
        cutlass.Float32,
        (64, tile_n, 16),
        warpgroup_mma.OperandSource.RMEM,
        major,
        major,
    )
    return cute.make_tiled_mma(
        cute.make_mma_atom(op, loc=loc, ip=ip),
        (tile_m // 64, 1, 1),
        loc=loc,
        ip=ip,
    )


__all__ = ("make_bf16_tiled_mma",)
