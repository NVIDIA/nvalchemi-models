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

Emulated FP32 schemes (:data:`SCHEMES`); the kernels only touch a scheme through
its attributes and methods (``planes``, ``dtype``, ``scaled``, ``make_mma``,
``split_pair``, ``accumulate``):

- :class:`Bf16x6` splits each FP32 value into three BF16 parts and keeps the six
  products with component indices ``i + j <= 2`` (nvalchemi_models FastF32).
  BF16 has the FP32 exponent range, so no scaling is needed.
- :class:`Fp16x3` splits each value, times a power-of-two scale, into FP16
  ``hi`` and ``lo`` and keeps ``lo hi + hi lo + hi hi`` (the scheme of
  ``nvalchemi_models._kernels.fastf32.fp16x3``): two planes and three products, at the
  same tensor-core rate. FP16 needs the scale for its range. Register (A)
  operands get one scale per row (:func:`row_scales`, a quad reduction), and
  shared-memory (B) tiles one scale per ``[64, head_dim]`` tile
  (:func:`warp_max_bits`, :func:`tile_scale`), because each tile is read in two
  orientations. A tile element far below the tile maximum keeps an absolute
  error of about ``2**-39`` times that maximum (its ``lo`` part underflows),
  far below FP32 rounding of the products. The kernels divide each product
  by its row and tile scales.
"""

from __future__ import annotations

from typing import Any

TILE_M = 64
# Scaled FP16 maxima stay below 2**HI_EXP (as in nvalchemi_models._kernels.fastf32.fp16x3).
HI_EXP = 15
# Int32 slots of the per-warp tile-maximum scratch: 4 tiles x 4 warps.
TILE_MAX_SLOTS = 16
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
        scaled = False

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
        def split_pair(v0: Any, v1: Any, scale: Any = None) -> tuple[Any, ...]:
            """Return ``(p0[v0], p0[v1], p1[v0], p1[v1], p2[v0], p2[v1])`` (``scale`` unused)."""
            del scale
            return split_fp32_pair(v0, v1)

        @staticmethod
        def accumulate(mma: Any, acc: Any, a: list, b: list) -> None:
            """Add six products from the three BF16 planes of A and B to ``acc``."""
            accumulate_bf16x6_tile(mma, acc, a[0], a[1], a[2], b[0], b[1], b[2])

    class Fp16x3:
        """Power-of-two-scaled FP16 ``hi``/``lo`` planes, three products."""

        name = "fp16x3"
        planes = 2
        dtype = cutlass.Float16
        k_block = 16
        scaled = True

        @staticmethod
        def make_mma(n: int, a_source: Any) -> Any:
            """Build an FP16 warpgroup MMA with FP32 accumulation.

            The tile shape is ``(TILE_M, n, 16)``. ``a_source`` selects where A is read from.
            """
            major = cute.nvgpu.OperandMajorMode.K
            op = warpgroup_mma.MmaF16BF16Op(
                cutlass.Float16, cutlass.Float32, (TILE_M, n, 16), a_source, major, major
            )
            return cute.make_tiled_mma(cute.make_mma_atom(op), (1, 1, 1))

        @staticmethod
        def split_pair(v0: Any, v1: Any, scale: Any) -> tuple[Any, ...]:
            """Return ``(hi[v0], hi[v1], lo[v0], lo[v1])`` of ``v * scale`` (RN casts)."""
            values = cute.make_rmem_tensor(cute.make_layout((2,)), cutlass.Float32)
            values[0] = v0 * scale
            values[1] = v1 * scale
            scaled = values.load()
            hi = scaled.to(cutlass.Float16)
            lo = (scaled - hi.to(cutlass.Float32)).to(cutlass.Float16)
            return hi[0], hi[1], lo[0], lo[1]

        @staticmethod
        def accumulate(mma: Any, acc: Any, a: list, b: list) -> None:
            """Add the two FP16 cross products and the high-part product to ``acc``.

            Both operands have planes in ``[hi, lo]`` order. The result keeps their scaling.
            """
            # Smallest products first, as in the FP16x3 GEMM.
            cute.gemm(mma, acc, a[1], b[0], acc)
            cute.gemm(mma, acc, a[0], b[1], acc)
            cute.gemm(mma, acc, a[0], b[0], acc)

    SCHEMES = {"bf16x6": Bf16x6, "fp16x3": Fp16x3}

    def _abs_bits(value: Any) -> Any:
        return value.bitcast(cutlass.Int32) & cutlass.Int32(0x7FFFFFFF)

    def exponent_scale(bits: Any) -> tuple[Any, Any]:
        """``(2**e, 2**-e)`` bringing a maximum with ``|x|`` bit pattern ``bits`` below ``2**15``.

        With biased exponent ``E = bits >> 23``, ``max < 2**(E - 126)``; the
        scale is capped at ``2**126`` for tiny or zero maxima (same rule as the
        FP16x3 GEMM).
        """
        e = cutlass.min(cutlass.Int32(127 + HI_EXP + 126) - (bits >> 23), 253)
        scale = (e << 23).bitcast(cutlass.Float32)
        inverse = ((cutlass.Int32(254) - e) << 23).bitcast(cutlass.Float32)
        return scale, inverse

    def row_scales(source: Any) -> tuple[list, list]:
        """Scales and inverses of this thread's two accumulator rows (max over the quad)."""
        bits = [cutlass.Int32(0), cutlass.Int32(0)]
        for i in cutlass.range_constexpr(cute.size(source)):
            h = (i // 2) % 2
            bits[h] = cutlass.max(bits[h], _abs_bits(source[i]))
        for h in range(2):
            for offset in (1, 2):
                bits[h] = cutlass.max(bits[h], cute.arch.shuffle_sync_bfly(bits[h], offset=offset))
        pairs = [exponent_scale(b) for b in bits]
        return [pairs[0][0], pairs[1][0]], [pairs[0][1], pairs[1][1]]

    def warp_max_bits(source: Any) -> Any:
        """``|x|`` bit-pattern maximum of ``source`` over the whole warp (warp-uniform)."""
        bits = cutlass.Int32(0)
        for i in cutlass.range_constexpr(cute.size(source)):
            bits = cutlass.max(bits, _abs_bits(source[i]))
        for offset in (1, 2, 4, 8, 16):
            bits = cutlass.max(bits, cute.arch.shuffle_sync_bfly(bits, offset=offset))
        return bits

    def tile_scale(scratch: Any, slot: int) -> tuple[Any, Any]:
        """Scale and inverse of tile ``slot`` from its four per-warp maxima in ``scratch``."""
        bits = scratch[slot * 4]
        for w in range(1, 4):
            bits = cutlass.max(bits, scratch[slot * 4 + w])
        return exponent_scale(bits)

    def split_values(
        source: Any, offset: int, dst: list, scheme: Any = None, scales: Any = None
    ) -> None:
        """Split ``source[offset + i]`` into the planes ``dst[p][i]`` (all values of ``dst[0]``).

        ``scheme`` defaults to :class:`Bf16x6`. ``scales`` holds the two row
        scales of a scaled scheme (``offset`` is a multiple of 8, so value ``i``
        sits in row half ``(i // 2) % 2``), else ``None``.
        """
        scheme = Bf16x6 if scheme is None else scheme
        for pair_idx in cutlass.range_constexpr(cute.size(dst[0]) // 2):
            i0 = pair_idx * 2
            scale = None if scales is None else scales[(i0 // 2) % 2]
            q = scheme.split_pair(source[offset + i0], source[offset + i0 + 1], scale)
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
    "HI_EXP",
    "TILE_MAX_SLOTS",
    "THREADS",
    "ZERO_ROWS",
    "TILE_M",
    "WG_THREADS",
)
