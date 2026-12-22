# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# CuTe kernel shape and configuration assertions.
# ruff: noqa: S101

"""FP16x3 FP32-emulation GEMM on warp-level ``mma.sync`` tensor cores, in CuTe DSL.

Uses only Ampere-level instructions (``mma.sync``, ``ldmatrix``, ``cp.async``),
so one kernel serves sm80 and later architectures. Backends compile it per
architecture with their own options (``gpu_arch``, ``fold_k``; see
:data:`~..fp16x3._backends.BACKENDS`).

Contract: :func:`~..fp16x3._backends.gemm_fp16x3` (the
same packed weights and numerics as the ``_wgmma`` kernel):

- ``B`` (weights) comes pre-split from ``fp16x3.packed_weights.pack_fp16x3_weights``: FP16
  ``hi``/``lo`` planes ``[N, K]`` with one power-of-two scale per output
  column, applied in the output operations.
- ``A`` (FP32 activations or gradients) is split inside the kernel with one
  power-of-two scale per row and per ``fold_k``-wide block of ``K`` (64, or 32
  when ``K`` is not a multiple of 64), taken from the bit pattern of the row
  maximum so the scaled block maximum is below ``2**_HI_EXP``.
- Per block, ``lo_a hi_b``, ``hi_a lo_b`` and ``hi_a hi_b`` (smallest first in
  each 16-wide step) accumulate into a fresh accumulator, which is folded into
  the FP32 total with one round-to-nearest FMA per element
  (``total += acc * 2**-e``). This bounds the tensor cores' truncating
  accumulation to ``3 * fold_k / 16`` products per chain.

Kernel structure (CTA tile 128 x 128, 8 warps as 2 x 4, one fold block per step):

- ``A`` is split once per CTA, not once per warp (the four warps that share a
  row would otherwise each convert it): each thread owns 4-element vectors of
  four rows of a block, eight consecutive lanes per row, so a warp's 128-bit
  global loads cover whole 128-byte lines. The next block is held in
  registers while the current one's MMAs run. The row maximum takes one
  ``FMNMX`` per element and three shuffles; the FP16 ``hi``/``lo`` pieces go
  to a double-buffered, swizzled shared-memory tile with each row's inverse
  scale. Rows past ``M`` load as zeros.
- ``B_hi``/``B_lo`` block tiles stream in through a double-buffered
  ``cp.async`` ring (columns past ``N`` are zero-filled).
- Warps load both operands with ``ldmatrix`` (one ``x4`` per 16 x 16
  fragment); one CTA barrier per block. Block ``j + 1`` is split while block
  ``j``'s MMAs run: warps 0-3 split after their first 16-wide step, warps 4-7
  after their last, so of the two warps on each scheduler one converts while
  the other issues MMAs.
- The output operations's column operands (column scales, bias) are staged in shared
  memory once per CTA, then the output operations write the tile.

Output operations: the GEMM takes a :class:`~.output_ops.TileOutputOps` object at
construction and the kernel calls its ``@cute.jit`` ``apply`` once, traced
inline (one kernel per output operations, no runtime dispatch), like the ``_wgmma``
kernel; the output group's declared operands arrive as one tuple, column vectors
replaced by this tile's entries in shared memory. For composed
:class:`~.output_ops.OutputOps` steps the kernel supplies the fragment plumbing
(:meth:`MmaFP16x3Gemm.apply_steps`): full tiles with vectorized loads and
stores. The default, :data:`~.output_ops.LINEAR`, applies the column scales.
The gated (SwiGLU-family) output operations are in :mod:`.mma_fp16x3_swiglu`.

Shared memory: 2 x 32 KB ``A`` pieces + 2 x 32 KB ``B`` pieces (64-wide
blocks) per CTA, one CTA (255 registers per thread) per SM; with 32-wide
blocks it is half that. Architectures with less than about 130 KB of shared
memory per block (sm120 allows 99 KB) need ``fold_k=32``. The target
architecture is passed to each compile (``gpu_arch``, default ``sm_80``), so
importing this module changes no process-wide CuTe DSL setting such as
``CUTE_DSL_ARCH``.

With two warps per scheduler the kernel is bound by instruction issue and
latency: per warp and 64-wide block it issues 192 ``HMMA`` and about 500 other
instructions (the ``A`` split about 200, the fold 64, ``ldmatrix`` 48).

Entry point:
    gemm_fp16x3_mma(A, b_hi, b_lo, col_inv, bias=None, *, residual=None, out=None) -> C
"""

from __future__ import annotations

__all__ = ("MmaFP16x3Gemm", "gemm_fp16x3_mma")

from functools import lru_cache

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass.cute.runtime import make_fake_stream, make_fake_tensor
from cutlass.memory import SmemAllocator

from nvalchemi_models._kernels.fastf32.common.output_ops import (
    LINEAR,
    Store,
    TileOutputOps,
    apply_mapped_rows,
    linear_operands,
    linear_output_ops,
    operand_view,
    scatter_operands,
    scatter_output_ops,
    split_leading_column_steps,
)
from nvalchemi_models._kernels.fastf32.fp16x3.packed_weights import _HI_EXP

_K_MULTIPLE = 32
_N_MULTIPLE = 32
_GPU_ARCH = "sm_80"


# ----------
# The kernel
# ----------
class MmaFP16x3Gemm:
    """CTA tile 128 x 128 x ``fold_k``; 8 warps (2 x 4), ``mma.sync`` m16n8k16.

    ``output_ops`` writes the finished tile (compiled into the kernel; see
    :class:`~.output_ops.TileOutputOps`).
    """

    def __init__(self, fold_k: int = 64, output_ops: TileOutputOps = LINEAR):
        assert fold_k in (32, 64)
        assert isinstance(output_ops, TileOutputOps), output_ops
        assert output_ops.block_n in (None, 128), (
            f"the output operations need block_n={output_ops.block_n}"
        )
        self.bM, self.bN, self.bK = 128, 128, fold_k
        self.stages = 2
        self.output_ops = output_ops
        self.num_threads = 256
        self.atom_layout = (2, 4, 1)
        self.tile_mnk = (self.bM, self.bN, self.bK)
        assert self.num_threads == 2 * self.bM  # two threads per A row
        # Row-mapped steps: one slice per accumulator row of a thread (MMA row
        # block m, value bit 1: row + 8).
        mma_m = self.bM // (16 * self.atom_layout[0])
        self.row_slices = tuple(((None, h), m, None) for m in range(mma_m) for h in range(2))

    # ------------------------
    # Host-side (traced) setup
    # ------------------------
    def _smem_layout_f16(self, rows: int):
        """FP16 ``[rows, bK, stages]``, K-major, swizzled for ``ldmatrix`` and 16 B stores."""
        bits = {32: 2, 64: 3}[self.bK]
        outer = cute.make_layout((8, self.bK), stride=(self.bK, 1))
        atom = cute.make_composed_layout(cute.make_swizzle(bits, 3, 3), 0, outer)
        return cute.tile_to_shape(atom, (rows, self.bK, self.stages), (0, 1, 2))

    def _b_copy(self):
        """16-byte ``cp.async`` per thread, K fastest."""
        atom = cute.make_copy_atom(
            cute.nvgpu.cpasync.CopyG2SOp(cache_mode=cute.nvgpu.LoadCacheMode.GLOBAL),
            cutlass.Float16,
            num_bits_per_copy=128,
        )
        cols = self.bK // 8
        threads = cute.make_layout((self.num_threads // cols, cols), stride=(cols, 1))
        return cute.make_tiled_copy_tv(atom, threads, cute.make_layout((1, 8)))

    def _a_copy(self, dtype):
        """Four consecutive ``A`` elements per thread and vector; 8 lanes per row.

        A warp instruction covers four whole 128-byte row segments (rows
        ``{0, 1, 4, 5}`` plus an offset), so global loads touch four cache lines
        and the 8-byte FP16 stores into the swizzled tile are conflict-free.
        Thread ``t`` owns rows ``r(t) + 32 i`` (``i < 4``); the eight lanes that
        share a row are consecutive.
        """
        atom = cute.make_copy_atom(
            cute.nvgpu.CopyUniversalOp(), dtype, num_bits_per_copy=4 * dtype.width
        )
        threads = cute.make_layout(((2, 2, 2, 4), 8), stride=((8, 32, 16, 64), 1))
        return cute.make_tiled_copy_tv(atom, threads, cute.make_layout((1, 4)))

    @cute.jit
    def __call__(
        self,
        mA: cute.Tensor,
        mBhi: cute.Tensor,
        mBlo: cute.Tensor,
        operands: tuple,
        stream: cuda.CUstream,
    ):
        """``operands``: the output group's declared tensors, in order."""
        op = cute.nvgpu.warp.MmaF16BF16Op(cutlass.Float16, cutlass.Float32, (16, 8, 16))
        am, an, ak = self.atom_layout
        tiled_mma = cute.make_tiled_mma(
            op, cute.make_layout(self.atom_layout), permutation_mnk=(am * 16, an * 16, ak * 16)
        )
        # GEMM extents: A's rows and B's columns (the output group's outputs may differ).
        grid_m = cute.ceil_div(cute.size(mA, mode=[0]), self.bM)
        grid_n = cute.ceil_div(cute.size(mBhi, mode=[0]), self.bN)
        self.kernel(
            mA,
            mBhi,
            mBlo,
            operands,
            self._smem_layout_f16(self.bM),
            self._smem_layout_f16(self.bN),
            self._a_copy(cutlass.Float32),
            self._a_copy(cutlass.Float16),
            self._b_copy(),
            tiled_mma,
        ).launch(grid=(grid_n, grid_m, 1), block=[self.num_threads, 1, 1], stream=stream)

    # ----------
    # The kernel
    # ----------
    @cute.kernel
    def kernel(
        self,
        mA: cute.Tensor,
        mBhi: cute.Tensor,
        mBlo: cute.Tensor,
        operands: tuple,
        sA_layout: cute.ComposedLayout,
        sB_layout: cute.ComposedLayout,
        copy_a_g2r: cute.TiledCopy,
        copy_a_r2s: cute.TiledCopy,
        copy_b: cute.TiledCopy,
        tiled_mma: cute.TiledMma,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bn, bm, _ = cute.arch.block_idx()
        num_rows = cute.size(mA, mode=[0])
        num_cols = cute.size(mBhi, mode=[0])
        coord = (bm, bn, None)

        gA = cute.local_tile(mA, tiler=self.tile_mnk, coord=coord, proj=(1, None, 1))
        gBhi = cute.local_tile(mBhi, tiler=self.tile_mnk, coord=coord, proj=(None, 1, 1))
        gBlo = cute.local_tile(mBlo, tiler=self.tile_mnk, coord=coord, proj=(None, 1, 1))
        cB = cute.local_tile(
            cute.make_identity_tensor(mBhi.shape),
            tiler=self.tile_mnk,
            coord=coord,
            proj=(None, 1, 1),
        )
        num_blocks = cute.size(gA, mode=[2])

        smem = SmemAllocator()
        sAh = smem.allocate_tensor(cutlass.Float16, sA_layout, 128)
        sAl = smem.allocate_tensor(cutlass.Float16, sA_layout, 128)
        sBhi = smem.allocate_tensor(cutlass.Float16, sB_layout, 128)
        sBlo = smem.allocate_tensor(cutlass.Float16, sB_layout, 128)
        # Inverse row scales 2**-e of each A stage.
        sRowInv = smem.allocate_tensor(
            cutlass.Float32, cute.make_layout((self.bM, self.stages)), 16
        )
        # The output operations's column vectors (column scales, bias) for this tile,
        # zero past N; they replace the global vectors in ``operands``.
        columns = self._columns()
        sCols = [
            smem.allocate_tensor(cutlass.Float32, cute.make_layout(self.bN), 16) for _ in columns
        ]

        # Column vectors of this tile
        if tidx < self.bN:
            col = bn * self.bN + tidx
            for k in cutlass.range_constexpr(len(columns)):
                value = cutlass.Float32(0.0)
                if col < num_cols:
                    value = operands[columns[k]][col]
                sCols[k][tidx] = value
        tile_operands = self._tile_operands(operands, columns, sCols)

        # A: global -> registers -> split -> shared (4 rows x 4 or 8 columns per thread)
        thr_ag = copy_a_g2r.get_slice(tidx)
        tAgA = thr_ag.partition_S(gA)  # ((4, 1), 4 rows, bK / 32, BLOCKS)
        rA = cute.make_rmem_tensor_like(tAgA[None, None, None, 0], cutlass.Float32)
        rAh = cute.make_rmem_tensor_like(tAgA[None, None, None, 0], cutlass.Float16)
        rAl = cute.make_rmem_tensor_like(tAgA[None, None, None, 0], cutlass.Float16)
        thr_as = copy_a_r2s.get_slice(tidx)
        tAsAh = thr_as.partition_D(sAh)
        tAsAl = thr_as.partition_D(sAl)
        a_row = thr_ag.partition_S(cute.make_identity_tensor((self.bM, self.bK)))[0][0]
        # Rows a_row + 32 i of this tile; all four in range except in the last row tile.
        a_rows_valid = (bm * self.bM + a_row + 32 * 3) < num_rows

        # B: cp.async, predicated on columns; rows past N stay zero
        thr_b = copy_b.get_slice(tidx)
        tBgBhi = thr_b.partition_S(gBhi)
        tBgBlo = thr_b.partition_S(gBlo)
        tBsBhi = thr_b.partition_D(sBhi)
        tBsBlo = thr_b.partition_D(sBlo)
        tBcB = thr_b.partition_S(cB)
        predB = cute.make_rmem_tensor(
            cute.make_layout(
                (tBgBhi.shape[0][1], cute.size(tBgBhi, mode=[1]), cute.size(tBgBhi, mode=[2])),
                stride=(cute.size(tBgBhi, mode=[1]), 1, 0),
            ),
            cutlass.Boolean,
        )
        for v in cutlass.range_constexpr(predB.shape[0]):
            for n in cutlass.range_constexpr(predB.shape[1]):
                predB[v, n, 0] = cute.elem_less(tBcB[(0, v), n, 0, 0][0], num_cols)
        if (bn + 1) * self.bN > num_cols:
            tBsBhi.fill(0)
            tBsBlo.fill(0)
            cute.arch.sync_threads()

        # MMA partitions and ldmatrix copies
        thr_mma = tiled_mma.get_slice(tidx)
        tCrAh = tiled_mma.make_fragment_A(thr_mma.partition_A(sAh)[None, None, None, 0])
        tCrAl = tiled_mma.make_fragment_A(thr_mma.partition_A(sAl)[None, None, None, 0])
        tCrBhi = tiled_mma.make_fragment_B(thr_mma.partition_B(sBhi)[None, None, None, 0])
        tCrBlo = tiled_mma.make_fragment_B(thr_mma.partition_B(sBlo)[None, None, None, 0])
        ldm = cute.make_copy_atom(cute.nvgpu.warp.LdMatrix8x8x16bOp(False, 4), cutlass.Float16)
        ldm_a = cute.make_tiled_copy_A(ldm, tiled_mma).get_slice(tidx)
        ldm_b = cute.make_tiled_copy_B(ldm, tiled_mma).get_slice(tidx)
        sAh_ldm = ldm_a.partition_S(sAh)
        sAl_ldm = ldm_a.partition_S(sAl)
        sBhi_ldm = ldm_b.partition_S(sBhi)
        sBlo_ldm = ldm_b.partition_S(sBlo)
        rAh_ldm = ldm_a.retile(tCrAh)
        rAl_ldm = ldm_a.retile(tCrAl)
        rBhi_ldm = ldm_b.retile(tCrBhi)
        rBlo_ldm = ldm_b.retile(tCrBlo)
        tCcC = thr_mma.partition_C(
            cute.local_tile(
                cute.make_identity_tensor((num_rows, num_cols)),
                tiler=self.tile_mnk,
                coord=coord,
                proj=(1, 1, None),
            )
        )
        acc = cute.make_rmem_tensor(tCcC.shape, cutlass.Float32)
        total = cute.make_rmem_tensor(tCcC.shape, cutlass.Float32)
        total.fill(0.0)
        mma_m = cute.size(acc, mode=[1])
        # This thread's accumulator rows within the tile: half h of MMA row block m.
        tile_row0 = bm * self.bM
        rows = [[tCcC[(0, h), m, 0][0] - tile_row0 for h in range(2)] for m in range(mma_m)]

        # Prologue: B(0) in flight, A(0) split, A(1) in registers
        self._load_b(copy_b, tBgBhi, tBgBlo, tBsBhi, tBsBlo, predB, 0, 0)
        cute.arch.cp_async_commit_group()
        self._load_a(copy_a_g2r, tAgA, rA, a_rows_valid, a_row, bm, num_rows, 0)
        self._split_a(copy_a_r2s, rA, rAh, rAl, tAsAh, tAsAl, sRowInv, a_row, tidx, 0)
        if num_blocks > 1:
            self._load_a(copy_a_g2r, tAgA, rA, a_rows_valid, a_row, bm, num_rows, 1)

        # Main loop over fold blocks, unrolled by two (static stage indices)
        ctx = (
            copy_a_g2r,
            copy_a_r2s,
            copy_b,
            tAgA,
            rA,
            rAh,
            rAl,
            tAsAh,
            tAsAl,
            a_row,
            a_rows_valid,
            tBgBhi,
            tBgBlo,
            tBsBhi,
            tBsBlo,
            predB,
            sRowInv,
            tidx,
            num_blocks,
            bm,
            num_rows,
            tiled_mma,
            ldm_a,
            ldm_b,
            sAh_ldm,
            sAl_ldm,
            sBhi_ldm,
            sBlo_ldm,
            rAh_ldm,
            rAl_ldm,
            rBhi_ldm,
            rBlo_ldm,
            tCrAh,
            tCrAl,
            tCrBhi,
            tCrBlo,
            acc,
            total,
            rows,
        )
        for pair in cutlass.range(num_blocks // 2, unroll=1):
            self._block(2 * pair, 0, ctx)
            self._block(2 * pair + 1, 1, ctx)
        if num_blocks % 2 == 1:
            self._block(num_blocks - 1, 0, ctx)

        # Output operations (column steps from shared memory, then the stores)
        # Traced inline: ``self.output_ops`` fixes this code at compile time.
        self.output_ops.apply(
            self, thr_mma, thr_mma, tile_operands, coord, num_rows, num_cols, acc, total
        )

    @cute.jit
    def _block(self, blk, buf: cutlass.Constexpr, ctx):
        """Fold block ``blk`` from stage ``buf``; meanwhile load ``B(blk + 1)``, split
        ``A(blk + 1)`` into the other stage and fetch ``A(blk + 2)`` into registers.

        The split is issued after the first 16-wide MMA step, so each warp has
        ALU work while its tensor-core instructions run.
        """
        (
            copy_a_g2r,
            copy_a_r2s,
            copy_b,
            tAgA,
            rA,
            rAh,
            rAl,
            tAsAh,
            tAsAl,
            a_row,
            a_rows_valid,
            tBgBhi,
            tBgBlo,
            tBsBhi,
            tBsBlo,
            predB,
            sRowInv,
            tidx,
            num_blocks,
            bm,
            num_rows,
            tiled_mma,
            ldm_a,
            ldm_b,
            sAh_ldm,
            sAl_ldm,
            sBhi_ldm,
            sBlo_ldm,
            rAh_ldm,
            rAl_ldm,
            rBhi_ldm,
            rBlo_ldm,
            tCrAh,
            tCrAl,
            tCrBhi,
            tCrBlo,
            acc,
            total,
            rows,
        ) = ctx
        nbuf = 1 - buf
        cute.arch.cp_async_wait_group(0)
        # B(blk) landed and A(blk) is split; every warp is done with blk - 1.
        cute.arch.sync_threads()
        if blk + 1 < num_blocks:
            self._load_b(copy_b, tBgBhi, tBgBlo, tBsBhi, tBsBlo, predB, blk + 1, nbuf)
        cute.arch.cp_async_commit_group()

        acc.fill(0.0)
        num_kb = cute.size(tCrAh, mode=[2])
        for kb in cutlass.range_constexpr(num_kb):
            cute.copy(ldm_a, sAh_ldm[None, None, kb, buf], rAh_ldm[None, None, kb])
            cute.copy(ldm_a, sAl_ldm[None, None, kb, buf], rAl_ldm[None, None, kb])
            cute.copy(ldm_b, sBhi_ldm[None, None, kb, buf], rBhi_ldm[None, None, kb])
            cute.copy(ldm_b, sBlo_ldm[None, None, kb, buf], rBlo_ldm[None, None, kb])
            a_hi = tCrAh[None, None, kb]
            a_lo = tCrAl[None, None, kb]
            b_hi = tCrBhi[None, None, kb]
            b_lo = tCrBlo[None, None, kb]
            cute.gemm(tiled_mma, acc, a_lo, b_hi, acc)
            cute.gemm(tiled_mma, acc, a_hi, b_lo, acc)
            cute.gemm(tiled_mma, acc, a_hi, b_hi, acc)
            # Warps w and w + 4 share a scheduler: warps 0-3 split early, 4-7 late,
            # so one splits while the other's MMAs run.
            for when in cutlass.range_constexpr(2):
                if cutlass.const_expr(kb == (0, num_kb - 1)[when]):
                    if (tidx // 128 == when) and (blk + 1 < num_blocks):
                        self._split_a(
                            copy_a_r2s, rA, rAh, rAl, tAsAh, tAsAl, sRowInv, a_row, tidx, nbuf
                        )
                        if blk + 2 < num_blocks:
                            self._load_a(
                                copy_a_g2r, tAgA, rA, a_rows_valid, a_row, bm, num_rows, blk + 2
                            )
        mma_m = cute.size(acc, mode=[1])
        inv = [[sRowInv[rows[m][h], buf] for h in range(2)] for m in range(mma_m)]
        # acc is ((2,2), MMA_M, MMA_N): value bit 1 selects row + 8.
        for i in cutlass.range_constexpr(cute.size(acc)):
            total[i] = total[i] + acc[i] * inv[(i // 4) % mma_m][(i // 2) % 2]

    @cute.jit
    def _load_b(self, copy_b, tBgBhi, tBgBlo, tBsBhi, tBsBlo, predB, k, s):
        cute.copy(copy_b, tBgBhi[None, None, None, k], tBsBhi[None, None, None, s], pred=predB)
        cute.copy(copy_b, tBgBlo[None, None, None, k], tBsBlo[None, None, None, s], pred=predB)

    @cute.jit
    def _load_a(self, copy_a_g2r, tAgA, rA, rows_valid, row0, bm, num_rows, k):
        """This thread's four rows of block ``k`` into registers (zeros past ``M``)."""
        if rows_valid:
            cute.copy(copy_a_g2r, tAgA[None, None, None, k], rA)
        else:
            rA.fill(0.0)
            for m in cutlass.range_constexpr(cute.size(rA, mode=[1])):
                if bm * self.bM + row0 + 32 * m < num_rows:
                    cute.copy(copy_a_g2r, tAgA[None, m, None, k], rA[None, m, None])

    @cute.jit
    def _split_a(self, copy_a_r2s, rA, rAh, rAl, tAsAh, tAsAl, sRowInv, row0, tidx, s):
        """Scale this thread's four rows in ``rA`` by their rows' powers of two, split
        them into FP16 ``hi``/``lo`` in shared-memory stage ``s``, and store each
        row's ``2**-e``.

        With biased exponent ``E`` of the row maximum, ``max < 2**(E - 126)`` and
        ``2**e = 2**(141 - E)`` brings it below ``2**15``. ``e`` is capped so
        ``2**-e`` stays normal (zero or tiny rows); Inf/NaN rows (``E = 255``)
        give Inf/NaN pieces, so they propagate like the FP32 product.
        """
        num_m = cute.size(rA, mode=[1])
        scales = []
        for m in cutlass.range_constexpr(num_m):
            # Float max of |x| (one FMNMX per element). It skips NaN, but a NaN
            # element still makes its own pieces NaN, so the row stays non-finite.
            amax = cutlass.Float32(0.0)
            for i in cutlass.range_constexpr(cute.size(rA)):
                if cutlass.const_expr((i // 4) % num_m == m):
                    amax = cute.arch.fmax(amax, cute.math.absf(rA[i]))
            # Non-negative floats order like their bit patterns.
            bits = amax.bitcast(cutlass.Int32)
            # The eight consecutive lanes that share the row.
            for offset in (1, 2, 4):
                bits = cutlass.max(bits, cute.arch.shuffle_sync_bfly(bits, offset=offset))
            e = cutlass.min(cutlass.Int32(127 + _HI_EXP + 126) - (bits >> 23), 253)
            scales.append(e)
            if tidx % 8 == 0:
                inv = ((cutlass.Int32(254) - e) << 23).bitcast(cutlass.Float32)
                sRowInv[row0 + 32 * m, s] = inv
        for i in cutlass.range_constexpr(cute.size(rA)):
            rA[i] = rA[i] * (scales[(i // 4) % num_m] << 23).bitcast(cutlass.Float32)
        scaled = rA.load()
        hi = scaled.to(cutlass.Float16)
        rAh.store(hi)
        rAl.store((scaled - hi.to(cutlass.Float32)).to(cutlass.Float16))
        cute.copy(copy_a_r2s, rAh, tAsAh[None, None, None, s])
        cute.copy(copy_a_r2s, rAl, tAsAl[None, None, None, s])

    # --------------------------------------------
    # OutputOps plumbing (see :mod:`._output_ops`)
    # --------------------------------------------
    def _columns(self) -> tuple[int, ...]:
        """Positions of the output group's column operands."""
        return tuple(k for k, op in enumerate(self.output_ops.operands) if op.kind == "column")

    def _tile_operands(self, operands, columns, staged) -> tuple:
        """``operands`` with each column vector replaced by its staged tile."""
        tile = list(operands)
        for k, s in zip(columns, staged, strict=True):
            tile[k] = s
        return tuple(tile)

    def tile_part(self, thr_mma, tensor, tile_coord):
        """This thread's elements of output tile ``tile_coord`` of an ``[M, N]`` tensor."""
        return thr_mma.partition_C(
            cute.local_tile(tensor, tiler=self.tile_mnk, coord=tile_coord, proj=(1, 1, None))
        )

    @cute.jit
    def apply_column_steps(self, steps, ops, thr_mma, tile_coord, num_rows, num_cols, acc, total):
        """Column-vector ``steps`` on the whole tile from the staged vectors (zero past ``N``)."""
        tCcC = self.tile_part(thr_mma, cute.make_identity_tensor((num_rows, num_cols)), tile_coord)
        tile_col0 = tile_coord[1] * self.bN
        for i in cutlass.range_constexpr(cute.size(total)):
            c = tCcC[i][1] - tile_col0
            value = total[i]
            for step in steps:
                value = step.element(value, ops[step.operand.name][c])
            total[i] = value

    @cute.jit
    def apply_steps(self, steps, ops, thr_mma, tile_coord, num_rows, num_cols, acc, total):
        """Element-wise ``steps`` (an :class:`~.output_ops.OutputOps`) on the tile in ``total``.

        The leading column-vector steps run on the whole tile; then full tiles
        stage each per-row operand in ``acc`` (retired) with vector loads and
        write with vector stores, and ragged tiles go element by element with
        row and column predicates.
        """
        lead, rest = self._split_steps(steps)
        self.apply_column_steps(lead, ops, thr_mma, tile_coord, num_rows, num_cols, acc, total)
        parts = self._parts(rest, ops, thr_mma, tile_coord, num_rows, num_cols)
        full_tile = (tile_coord[0] + 1) * self.bM <= num_rows and (
            tile_coord[1] + 1
        ) * self.bN <= num_cols
        if full_tile:
            for step in rest:
                name = step.operand.name
                if cutlass.const_expr(isinstance(step, Store)):
                    cute.autovec_copy(total, parts[name])
                elif cutlass.const_expr(step.per_row):
                    cute.autovec_copy(parts[name], acc)
                    for i in cutlass.range_constexpr(cute.size(total)):
                        total[i] = step.element(total[i], acc[i])
                else:
                    self.apply_column_steps(
                        (step,), ops, thr_mma, tile_coord, num_rows, num_cols, acc, total
                    )
        else:
            tCcC = self.tile_part(
                thr_mma, cute.make_identity_tensor((num_rows, num_cols)), tile_coord
            )
            tile_col0 = tile_coord[1] * self.bN
            for i in cutlass.range_constexpr(cute.size(total)):
                if cute.elem_less(tCcC[i], (num_rows, num_cols)):
                    value = total[i]
                    for step in rest:
                        name = step.operand.name
                        if cutlass.const_expr(isinstance(step, Store)):
                            parts[name][i] = value
                        elif cutlass.const_expr(step.per_row):
                            value = step.element(value, parts[name][i])
                        else:
                            value = step.element(value, ops[name][tCcC[i][1] - tile_col0])

    def _split_steps(self, steps):
        """The leading column-vector steps and the rest."""
        return split_leading_column_steps(steps)

    def column_entry(self, ops, name, col, tile_coord):
        """Entry ``col`` (global column index) of column operand ``name``, staged per tile."""
        return ops[name][col - tile_coord[1] * self.bN]

    @cute.jit
    def apply_mapped_steps(self, steps, ops, thr_mma, tile_coord, num_rows, num_cols, acc, total):
        """Steps with row-mapped matrices (see :func:`~.output_ops.apply_mapped_rows`).

        The leading column-vector steps run on the whole tile from shared memory.
        """
        lead, rest = self._split_steps(steps)
        self.apply_column_steps(lead, ops, thr_mma, tile_coord, num_rows, num_cols, acc, total)
        full_cols = (tile_coord[1] + 1) * self.bN <= num_cols
        apply_mapped_rows(
            self, rest, ops, thr_mma, tile_coord, num_rows, num_cols, full_cols, acc, total
        )

    def _parts(self, steps, ops, thr_mma, tile_coord, num_rows, num_cols) -> dict:
        """This thread's part of each per-row operand of ``steps`` (row vectors broadcast)."""
        return {
            step.operand.name: self.tile_part(
                thr_mma,
                operand_view(step.operand, ops[step.operand.name], num_rows, num_cols),
                tile_coord,
            )
            for step in steps
            if step.per_row
        }


# ----------
# Host entry
# ----------
# TVM-FFI calling convention (as in :mod:`..sm90.wgmma_fp16x3`): the compiled function takes
# torch tensors directly (checked against the fake tensors' dtypes, static extents
# and alignment in C) and launches on torch's current stream of the tensors'
# device, so a call costs a few microseconds of host time instead of a
# ``from_dlpack`` wrapper per operand.
@lru_cache(maxsize=None)
def _compiled(K: int, N: int, fold_k: int, gpu_arch: str, output_ops=LINEAR):
    gemm = MmaFP16x3Gemm(fold_k, output_ops)
    # One compile serves every row count M (a runtime extent shared by A and the outputs).
    rows = cute.sym_int32()

    def fake(dtype, *shape):
        stride = (shape[1], 1) if len(shape) == 2 else (1,)
        return make_fake_tensor(dtype, shape, stride, assumed_align=16)

    f32, f16 = cutlass.Float32, cutlass.Float16
    return cute.compile(
        gemm,
        fake(f32, rows, K),
        fake(f16, N, K),
        fake(f16, N, K),
        output_ops.fake_operands(rows, N),
        make_fake_stream(use_tvm_ffi_env_stream=True),
        options=f"--enable-tvm-ffi --gpu-arch {gpu_arch}",
    )


# Compiled kernel per call signature, so the per-call path is one dict lookup.
_KERNELS: dict[tuple, object] = {}


def _kernel(output_ops, A, b_hi, b_lo, col_inv, fold_k: int | None, gpu_arch: str):
    """The compiled kernel for these operands and ``output_ops`` (an output operation object).

    The Python checks run on the first call of each signature. Every call is
    validated by the TVM-FFI wrapper against the compiled fake tensors (dtype,
    rank, static extents, row count shared by ``A`` and the row-indexed
    operands, device type, contiguity and 16-byte alignment), so they need not
    run again. The kernel takes ``(A, b_hi, b_lo, operands)`` with the
    output operations's declared operands as one tuple.
    """
    key = (output_ops, A.shape[-1], b_hi.shape[0], A.device, fold_k, gpu_arch)
    fn = _KERNELS.get(key)
    if fn is None:
        assert A.is_cuda and A.dtype == torch.float32 and A.dim() == 2, (
            "FP32 CUDA [M, K] A required"
        )
        assert b_hi.dtype == torch.float16 and b_lo.dtype == torch.float16
        K = A.shape[1]
        N = b_hi.shape[0]
        assert b_hi.shape == (N, K) and b_lo.shape == (N, K) and col_inv.shape == (N,)
        assert K % _K_MULTIPLE == 0, f"K must be a multiple of {_K_MULTIPLE}, got {K}"
        assert N % _N_MULTIPLE == 0, f"N must be a multiple of {_N_MULTIPLE}, got {N}"
        assert N % output_ops.n_multiple == 0, (
            f"N must be a multiple of {output_ops.n_multiple}, got {N}"
        )
        fold = (64 if K % 64 == 0 else 32) if fold_k is None else fold_k
        assert K % fold == 0, f"K={K} is not a multiple of fold_k={fold}"
        fn = _compiled(K, N, fold, gpu_arch, output_ops)
        _KERNELS[key] = fn
    return fn


def _operand(t: torch.Tensor) -> torch.Tensor:
    """``t`` as a contiguous tensor without autograd history (a no-op in the usual case)."""
    if t.requires_grad:
        t = t.detach()
    return t.contiguous()


def _bias_arg(bias: torch.Tensor | None, N: int, device: torch.device) -> torch.Tensor | None:
    if bias is None:
        return None
    assert bias.shape == (N,), f"bias must have shape ({N},), got {tuple(bias.shape)}"
    if bias.requires_grad:
        bias = bias.detach()
    if bias.dtype != torch.float32 or bias.device != device or not bias.is_contiguous():
        bias = bias.to(device=device, dtype=torch.float32).contiguous()
    return bias


def _pad_row(t: torch.Tensor) -> torch.Tensor:
    """Append a zero row: a size-1 dim may carry any stride."""
    return torch.cat([t, t.new_zeros(1, t.shape[1])])


def gemm_fp16x3_mma(
    A: torch.Tensor,
    b_hi: torch.Tensor,
    b_lo: torch.Tensor,
    col_inv: torch.Tensor,
    bias: torch.Tensor | None = None,
    *,
    residual: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    rows: torch.Tensor | None = None,
    fold_k: int | None = None,
    gpu_arch: str = _GPU_ARCH,
) -> torch.Tensor:
    """``C[M, N] = A[M, K] @ B (+ bias) (+ residual)`` with ``(b_hi, b_lo, col_inv) =
    pack_fp16x3_weights(B.T)``.

    ``residual``, ``out`` and ``rows`` as for :func:`~..sm90.wgmma_fp16x3.gemm_fp16x3_wgmma`.
    ``fold_k`` (the scale/fold block width) defaults to 64 when ``K`` allows
    it, else 32. ``gpu_arch`` is the compile target (``sm_80``; ``sm_120``
    needs ``fold_k=32`` to fit its shared memory).
    """
    if rows is not None:
        return _scatter(A, b_hi, b_lo, col_inv, bias, residual, out, rows, fold_k, gpu_arch)
    fn = _kernel(
        linear_output_ops(bias is not None, residual is not None),
        A,
        b_hi,
        b_lo,
        col_inv,
        fold_k,
        gpu_arch,
    )
    A = _operand(A)
    M = A.shape[0]
    N = b_hi.shape[0]
    bias = _bias_arg(bias, N, A.device)
    if residual is not None:
        residual = _operand(residual)
    if M <= 1:
        if M == 0:
            return A.new_zeros((0, N)) if out is None else out
        C = gemm_fp16x3_mma(
            _pad_row(A),
            b_hi,
            b_lo,
            col_inv,
            bias,
            residual=None if residual is None else _pad_row(residual),
            fold_k=fold_k,
            gpu_arch=gpu_arch,
        )[:1]
        return C if out is None else out.copy_(C)
    C = A.new_empty((M, N)) if out is None else out
    fn(A, b_hi, b_lo, linear_operands(col_inv, bias, residual, C))
    return C


def _scatter(A, b_hi, b_lo, col_inv, bias, residual, out, rows, fold_k, gpu_arch):
    """The row-mapped form of :func:`gemm_fp16x3_mma` (``rows`` given)."""
    if out is not None and out.shape[0] == 0:
        return out
    residual = tuple(_operand(r) for r in residual or ())
    output_ops = scatter_output_ops(bias is not None, len(residual))
    fn = _kernel(output_ops, A, b_hi, b_lo, col_inv, fold_k, gpu_arch)
    A = _operand(A)
    bias = _bias_arg(bias, b_hi.shape[0], A.device)
    if A.shape[0] <= 1:
        if A.shape[0] == 0:
            return out
        A, rows = _pad_row(A), torch.cat([rows, rows.new_full((1,), -1)])
    fn(A, b_hi, b_lo, scatter_operands(col_inv, bias, rows.contiguous(), residual, out))
    return out
