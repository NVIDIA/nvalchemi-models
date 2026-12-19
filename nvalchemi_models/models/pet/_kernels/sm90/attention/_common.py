# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Building blocks for the PET attention core kernels (Hopper, CuTe DSL).

Fragment conventions (one warpgroup, WGMMA ``m64nNk16``):

- Accumulator (C) value ``i`` of a thread sits at row ``row0 + 8 * ((i // 2) % 2)`` and
  column ``2 * (lane % 4) + (i % 2) + 8 * (i // 4)``, where
  ``row0 = 16 * (warp % 4) + lane // 4``.
- A register A fragment for ``K = 16 * kb_count`` has value ``v + 8 * kb`` at row
  ``row0 + 8 * ((v // 2) % 2)`` and column ``16 * kb + 2 * (lane % 4) + (v % 2) + 8 * (v // 4)``.

So accumulator value ``i`` is A value ``i`` of the next product (the FlashAttention
register reuse): a ``[64, N]`` accumulator becomes a ``K = N`` A operand without
any data movement.

The WGMMA core uses BF16x6 emulation with FP32 accumulation.
"""

from __future__ import annotations

from typing import Any

TILE_M = 64
THREADS = 256
WG_THREADS = 128
LOG2E = 1.4426950408889634
ZERO_ROWS = 64  # buffer rows per slack-zeroing CTA

try:
    import cutlass
    import cutlass.cute as cute
    from cutlass.cute.nvgpu.warpgroup import mma as warpgroup_mma

    from nvalchemi_models._kernels.fastf32.bf16x6 import split_fp32_pair
    from nvalchemi_models._kernels.fastf32.sm90 import accumulate_bf16x6_tile
except Exception as exc:  # pragma: no cover - optional GPU dependency
    CUTE_AVAILABLE = False
    IMPORT_ERROR: Exception | None = exc
else:
    CUTE_AVAILABLE = True
    IMPORT_ERROR = None


if CUTE_AVAILABLE:

    class Bf16x6:
        """FastF32 BF16x6 emulation: three BF16 planes per operand, six products."""

        name = "bf16x6"
        planes = 3
        dtype = cutlass.BFloat16
        k_block = 16

        @staticmethod
        def make_mma(n: int, a_source: Any) -> Any:
            """Build a BF16 warpgroup MMA with FP32 accumulation.

            The tile shape is ``(TILE_M, n, 16)``. ``a_source`` selects where A is read from.
            """
            major = cute.nvgpu.OperandMajorMode.K
            op = warpgroup_mma.MmaF16BF16Op(
                cutlass.BFloat16, cutlass.Float32, (TILE_M, n, 16), a_source, major, major
            )
            return cute.make_tiled_mma(cute.make_mma_atom(op), (1, 1, 1))

        @staticmethod
        def split_pair(v0: Any, v1: Any) -> tuple[Any, ...]:
            """Return ``(p0[v0], p0[v1], p1[v0], p1[v1], p2[v0], p2[v1])``."""
            return split_fp32_pair(v0, v1)

        @staticmethod
        def accumulate(mma: Any, acc: Any, a: list, b: list) -> None:
            """Add six products from the three BF16 planes of A and B to ``acc``."""
            accumulate_bf16x6_tile(mma, acc, a[0], a[1], a[2], b[0], b[1], b[2])

    SCHEMES = {"bf16x6": Bf16x6}

    def split_values(source: Any, offset: int, dst: list, scheme: Any = None) -> None:
        """Split contiguous source values into the destination planes."""
        scheme = Bf16x6 if scheme is None else scheme
        for pair_idx in cutlass.range_constexpr(cute.size(dst[0]) // 2):
            i0 = pair_idx * 2
            q = scheme.split_pair(source[offset + i0], source[offset + i0 + 1])
            for p in range(scheme.planes):
                dst[p][i0] = q[2 * p]
                dst[p][i0 + 1] = q[2 * p + 1]

    def frag_row(i: int) -> int:
        """Row offset (0 or 8) of accumulator / A value ``i``."""
        return 8 * ((i // 2) % 2)

    def frag_col(i: int) -> int:
        """Column offset of accumulator value ``i`` (add ``2 * (lane % 4)``)."""
        return (i % 2) + 8 * (i // 4)

    def quad_max(value: Any) -> Any:
        """Max over the four lanes of a quad (one accumulator row)."""
        value = cute.arch.fmax(value, cute.arch.shuffle_sync_bfly(value, offset=1))
        return cute.arch.fmax(value, cute.arch.shuffle_sync_bfly(value, offset=2))

    @cute.jit
    def zero_slack_rows(mUnpack, mPack, mOut, block, tidx, width: cutlass.Constexpr):
        """Zero the buffer rows of ``block`` (after the ``N`` central rows) no slot owns."""
        atoms = mUnpack.shape[0]
        slots = mUnpack.shape[1]
        rows = mOut.shape[0]
        warp = tidx // 32
        lane = tidx % 32
        zero = cutlass.Float32(0.0)
        for i in cutlass.range(ZERO_ROWS // (THREADS // 32), unroll=1):
            r = atoms + block * ZERO_ROWS + i * (THREADS // 32) + warp
            if r < rows:
                flat = cutlass.Int32(mPack[r])
                a = flat // slots
                s = flat - a * slots
                if cutlass.Int32(mUnpack[(a, s)]) != r:
                    for c in cutlass.range_constexpr(width // 32):
                        mOut[(r, lane + 32 * c)] = zero

    @cute.jit
    def load_row_slots(mUnpack, atom, row0):
        """Buffer rows and ownership flags of this thread's slots ``row0`` and ``row0 + 8``."""
        atoms = mUnpack.shape[0]
        slots = mUnpack.shape[1]
        s0 = row0
        s1 = row0 + 8
        u0 = cutlass.Int32(mUnpack[(atom, cutlass.min(s0, slots - 1))])
        u1 = cutlass.Int32(mUnpack[(atom, cutlass.min(s1, slots - 1))])
        ok0 = (s0 < slots) & ((s0 == 0) | (u0 >= atoms))
        ok1 = (s1 < slots) & (u1 >= atoms)
        return cutlass.select_(ok0, u0, atom), cutlass.select_(ok1, u1, atom), ok0, ok1

    def quad_sum(value: Any) -> Any:
        """Sum over the four lanes of a quad (one accumulator row)."""
        value = value + cute.arch.shuffle_sync_bfly(value, offset=1)
        return value + cute.arch.shuffle_sync_bfly(value, offset=2)


__all__ = (
    "CUTE_AVAILABLE",
    "IMPORT_ERROR",
    "LOG2E",
    "THREADS",
    "ZERO_ROWS",
    "TILE_M",
    "WG_THREADS",
)
