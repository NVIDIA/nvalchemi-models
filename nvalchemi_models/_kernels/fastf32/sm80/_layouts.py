# SPDX-FileCopyrightText: Copyright (c) 2025 - 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause AND Apache-2.0

"""Compile-time SM80 layouts shared by the FastF32 kernel families.

The row-major layout recipe is adapted from CUTLASS v4.4.2,
commit da5e086dab31d63815acafdac9a9c5893b1c69e2,
examples/python/CuTeDSL/ampere/tensorop_gemm.py::TensorOpGemm._make_smem_layout_AB.
NVIDIA's FastF32 adaptation retains its separate swizzle and tuned base of four.
The inherited notice is reproduced in .licenses/CUTLASS-BSD-3-Clause.txt.
"""

from __future__ import annotations

import math

import cutlass
import cutlass.cute as cute


def make_bf16_smem_layout_b(
    tile_n: int, block_k: int, stages: int
) -> tuple[cute.Layout, cute.Swizzle]:
    """Build the existing staged BF16 B layout without changing its swizzle."""
    major_size = min(block_k, 64)
    swizzle_bits = int(math.log2(major_size * cutlass.BFloat16.width // 128))
    swizzle = cute.make_swizzle(min(swizzle_bits, 3), 4, 3)
    outer = cute.make_layout((8, major_size), stride=(major_size, 1))
    layout = cute.tile_to_shape(outer, (tile_n, block_k, stages), (0, 1, 2))
    return layout, swizzle


__all__ = ("make_bf16_smem_layout_b",)
