# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Warp-level m16n8k16 MMA (FP16 inputs, FP32 accumulation) on per-thread fragment registers.

The kernels hold their fragments as scalars (packed f16 pairs in ``Int32`` registers), so these
helpers keep a scalar signature: A is 4 registers, B 2, C/D 4 fp32 values in the PTX ISA fragment
layout of m16n8k16. Each call is one ``cute.gemm`` of the warp ``MmaF16BF16Op`` atom on register
fragments, which lowers to one ``mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32``.
"""

import cutlass
import cutlass.cute as cute


def _fragment(dtype, values):
    """a (V, 1, 1) register fragment (values of one atom, one tile in each other mode) holding
    ``values`` in order"""
    fragment = cute.make_rmem_tensor((len(values), 1, 1), dtype)
    for i, value in enumerate(values):
        fragment[i] = value
    return fragment


def mma16816(a0, a1, a2, a3, b0, b1, c0, c1, c2, c3):
    """D = A B + C for one m16n8k16 tile (A, B as packed f16 pairs, C and D fp32)."""
    atom = cute.make_mma_atom(
        cute.nvgpu.warp.MmaF16BF16Op(cutlass.Float16, cutlass.Float32, (16, 8, 16))
    )
    a = cute.recast_tensor(_fragment(cutlass.Int32, (a0, a1, a2, a3)), cutlass.Float16)
    b = cute.recast_tensor(_fragment(cutlass.Int32, (b0, b1)), cutlass.Float16)
    acc = _fragment(cutlass.Float32, (c0, c1, c2, c3))
    cute.gemm(atom, acc, a, b, acc)
    return [acc[i] for i in range(4)]


def mma16816_z(a0, a1, a2, a3, b0, b1):
    """mma16816 with a zero accumulator (fresh partial sum)."""
    zero = cutlass.Float32(0.0)
    return mma16816(a0, a1, a2, a3, b0, b1, zero, zero, zero, zero)
