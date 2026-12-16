# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# CuTe kernel shape and configuration assertions.
# ruff: noqa: S101

"""Approximate FP32 matrix multiplication on Hopper with three FP16 products.

:func:`~..fp16x3.packed_weights.pack_fp16x3_weights` packs ``B.T`` into FP16
high and low parts and precomputes one inverse power-of-two scale per
output column. The kernel splits ``A[M, K]`` into high and low parts using one
power-of-two scale per row of ``A`` for each ``fold_k``-wide block along ``K``.

Each block computes ``A_lo @ B_hi``, ``A_hi @ B_lo``, and ``A_hi @ B_hi``.
The kernel multiplies the block accumulator by the inverse activation
scale for that row and adds it to the FP32 total. After all blocks,
:func:`~..common.output_ops.linear_output_ops` computes
``out = total * col_inv (+ bias) (+ residual)``. Both ``col_inv`` and
``bias`` are per-column vectors broadcast across rows.

The wrapper selects the output operations for the layer and passes them
to CuTe, which compiles them into the GEMM kernel. A biased linear layer
uses ``ColumnScale -> Bias -> Store``. With a residual, the sequence is
``ColumnScale -> Bias -> AddInput("residual") -> Store``.

Call flow

1. :func:`gemm_fp16x3_wgmma` takes the packed weights and selects the output
   operations. :func:`_kernel` looks up the compiled launcher and calls
   :func:`_compiled` on a cache miss.
2. :meth:`HopperFP16x3Gemm.__call__` builds the tile layouts and launches
   :meth:`HopperFP16x3Gemm.kernel`. A producer warpgroup stages the input
   tiles with TMA, and two consumer warpgroups compute the output tile.
3. Each consumer calls :meth:`HopperFP16x3Gemm._split` for the first block,
   then :meth:`HopperFP16x3Gemm._chunk` to issue WGMMA and fold the results.
   ``_chunk`` calls ``_split`` for the next block while WGMMA is in flight.
4. The kernel calls ``output_ops.apply`` on the FP32 total.
   :meth:`HopperFP16x3Gemm.apply_steps` implements the standard composed
   output steps, including weight rescaling and storing the result.
"""

from functools import lru_cache

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
import cutlass.utils.hopper_helpers as sm90_utils
import torch
from cutlass.cute.nvgpu import warpgroup
from cutlass.cute.runtime import make_fake_stream, make_fake_tensor
from cutlass.memory import SmemAllocator
from cutlass.pipeline import pipeline_init_arrive, pipeline_init_wait
from cutlass.tensor_utils import LayoutEnum

from nvalchemi_models._kernels.fastf32.common.output_ops import (
    LINEAR,
    Operand,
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
from nvalchemi_models._kernels.fastf32.fp16x3.packed_weights import (
    _HI_EXP,
)
from nvalchemi_models._kernels.fastf32.fp16x3.packed_weights import (
    pack_fp16x3_weights as pack_fp16x3_weights,
)

# Compile target, passed to each ``cute.compile``.
_GPU_ARCH = "sm_90a"
_K_MULTIPLE = 32
_PRODUCER_REGS = 24
_CONSUMER_REGS = 240
# Named barriers 2 and 3 order the two consumer warpgroups' MMA batches.
_TURN_BARRIER = 2


# ----------
# The kernel
# ----------
class HopperFP16x3Gemm:
    """Compute an FP16x3 GEMM in tiles of 128 output rows on Hopper.

    One producer warpgroup loads input tiles with TMA. Two consumer warpgroups
    each compute 64 output rows with WGMMA.

    Parameters
    ----------
    block_n : int
        Number of output columns per tile. Must match the width required by
        ``output_ops`` if it specifies one. Defaults to 128.
    block_k : int
        Number of elements along the reduction dimension in each input tile.
        Must be 32 or 64. Defaults to 64.
    fold_k : int
        Number of reduction elements that share one activation scale per row.
        After processing this block, the kernel applies the inverse scale and
        adds the block result to the FP32 total. Must be a multiple of ``block_k``.
        Defaults to 64.
    stages : int
        Number of input tile slots in the shared-memory TMA pipeline. Defaults to 3.
    unroll : int
        Number of ``fold_k`` blocks processed per main-loop iteration.
        Must be a positive even number for double buffering the fragments. Defaults to 2.
    max_ctas : int
        Maximum number of thread blocks to launch. With a positive limit, a
        block can process multiple output tiles. Defaults to 0, which launches one block per tile.
    output_ops : TileOutputOps
        Operations compiled into the kernel to finish and store each tile.
        Defaults to ``LINEAR``, which applies the inverse weight scale and stores
        the result.
    """

    def __init__(
        self,
        block_n: int = 128,
        block_k: int = 64,
        fold_k: int = 64,
        stages: int = 3,
        unroll: int = 2,
        max_ctas: int = 0,
        output_ops: TileOutputOps = LINEAR,
    ):
        assert block_k in (32, 64) and fold_k % block_k == 0
        assert unroll >= 1 and unroll % 2 == 0, "unroll must be even (fragment ping-pong)"
        assert isinstance(output_ops, TileOutputOps), output_ops
        assert output_ops.block_n in (None, block_n), (
            f"the output operations need block_n={output_ops.block_n}"
        )
        self.bM, self.bN, self.bK = 128, block_n, block_k
        self.k_tiles_per_fold = fold_k // block_k
        self.stages = stages
        self.unroll = unroll
        self.max_ctas = max_ctas
        self.output_ops = output_ops
        self.tile_mnk = (self.bM, self.bN, self.bK)
        self.num_threads = 384

    @cute.jit
    def __call__(
        self,
        mA: cute.Tensor,
        mBhi: cute.Tensor,
        mBlo: cute.Tensor,
        operands: tuple,
        stream: cuda.CUstream,
    ):
        """Build the TMA copies and WGMMA layouts, then launch the GEMM.

        Parameters
        ----------
        mA : cute.Tensor
            FP32 input matrix of shape ``[M, K]``.
        mBhi : cute.Tensor
            Packed FP16 high parts of ``B.T``, of shape ``[N, K]``.
        mBlo : cute.Tensor
            Packed FP16 low parts of ``B.T``, of shape ``[N, K]``.
        operands : tuple of cute.Tensor
            Tensors in the order declared by ``output_ops``, including the
            output buffers. The linear path includes the inverse weight scales
            and any bias or residual.
        stream : cuda.CUstream
            CUDA stream on which to launch the kernel.
        """
        # Build the shared-memory layouts
        a_layout = LayoutEnum.from_tensor(mA)
        b_layout = LayoutEnum.from_tensor(mBhi)
        tile = self.tile_mnk
        sA_layout = sm90_utils.make_smem_layout_a(a_layout, tile, cutlass.Float32, self.stages)
        sB_layout = sm90_utils.make_smem_layout_b(b_layout, tile, cutlass.Float16, self.stages)

        # Set up the WGMMA instructions and output layout.
        op = warpgroup.MmaF16BF16Op(
            cutlass.Float16,
            cutlass.Float32,
            (64, self.bN, 16),
            warpgroup.OperandSource.RMEM,
            a_layout.sm90_mma_major_mode(),
            b_layout.sm90_mma_major_mode(),
        )
        tiled_mma = cute.make_tiled_mma(cute.make_mma_atom(op), (2, 1, 1))
        tiled_mma_zero = cute.make_tiled_mma(cute.make_mma_atom(op), (2, 1, 1))
        # Match the output tile's thread layout to the leading accumulator columns.
        # The output operations can request a narrower tile through out_block_n().
        out_op = warpgroup.MmaF16BF16Op(
            cutlass.Float16,
            cutlass.Float32,
            (64, self.output_ops.out_block_n(self.bN), 16),
            warpgroup.OperandSource.RMEM,
            a_layout.sm90_mma_major_mode(),
            b_layout.sm90_mma_major_mode(),
        )
        tiled_mma_out = cute.make_tiled_mma(cute.make_mma_atom(out_op), (2, 1, 1))

        # Build the TMA copy descriptors.
        tma_op = cute.nvgpu.cpasync.CopyBulkTensorTileG2SOp()
        tma_a, gmA = cute.nvgpu.cpasync.make_tiled_tma_atom(
            tma_op, mA, cute.slice_(sA_layout, (None, None, 0)), (self.bM, self.bK)
        )
        b_stage = cute.slice_(sB_layout, (None, None, 0))
        tma_bhi, gmBhi = cute.nvgpu.cpasync.make_tiled_tma_atom(
            tma_op, mBhi, b_stage, (self.bN, self.bK)
        )
        tma_blo, gmBlo = cute.nvgpu.cpasync.make_tiled_tma_atom(
            tma_op, mBlo, b_stage, (self.bN, self.bK)
        )

        # Cap the grid at max_ctas when positive. Zero launches one block per tile.
        # When the grid is capped, each block processes tiles in grid-stride order.
        num_tiles = cute.ceil_div(cute.size(mBhi, mode=[0]), self.bN) * cute.ceil_div(
            cute.size(mA, mode=[0]), self.bM
        )
        num_ctas = num_tiles
        if cutlass.const_expr(self.max_ctas > 0):
            num_ctas = cutlass.min(num_tiles, self.max_ctas)
        self.kernel(
            tma_a,
            gmA,
            tma_bhi,
            gmBhi,
            tma_blo,
            gmBlo,
            operands,
            sA_layout,
            sB_layout,
            tiled_mma,
            tiled_mma_zero,
            tiled_mma_out,
        ).launch(grid=(num_ctas, 1, 1), block=[self.num_threads, 1, 1], stream=stream)

    @cute.kernel
    def kernel(
        self,
        tma_a: cute.CopyAtom,
        mA: cute.Tensor,
        tma_bhi: cute.CopyAtom,
        mBhi: cute.Tensor,
        tma_blo: cute.CopyAtom,
        mBlo: cute.Tensor,
        operands: tuple,
        sA_layout: cute.ComposedLayout,
        sB_layout: cute.ComposedLayout,
        tiled_mma: cute.TiledMma,
        tiled_mma_zero: cute.TiledMma,
        tiled_mma_out: cute.TiledMma,
    ):
        """Stage input tiles, accumulate the GEMM, and write the output tiles.

        Parameters
        ----------
        tma_a : cute.CopyAtom
            TMA copy for FP32 input tiles.
        mA : cute.Tensor
            TMA coordinate tensor for the input matrix, of logical shape ``[M, K]``.
        tma_bhi : cute.CopyAtom
            TMA copy for tiles of the packed FP16 high weight parts.
        mBhi : cute.Tensor
            TMA coordinate tensor for the high parts of ``B.T``, of logical shape ``[N, K]``.
        tma_blo : cute.CopyAtom
            TMA copy for tiles of the packed FP16 low weight parts.
        mBlo : cute.Tensor
            TMA coordinate tensor for the low parts of ``B.T``, of logical shape ``[N, K]``.
        operands : tuple of cute.Tensor
            Input tensors and output buffers declared by ``output_ops``.
        sA_layout : cute.ComposedLayout
            Shared-memory layout for FP32 input tiles across all pipeline stages.
        sB_layout : cute.ComposedLayout
            Shared-memory layout used for each of the two FP16 weight parts.
        tiled_mma : cute.TiledMma
            WGMMA layout and instruction that add to the current accumulator.
        tiled_mma_zero : cute.TiledMma
            WGMMA variant that overwrites the accumulator on the first product
            of a fold block.
        tiled_mma_out : cute.TiledMma
            Layout that maps the output columns produced by ``output_ops`` to threads.
        """
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        tidx, _, _ = cute.arch.thread_idx()
        bid, _, _ = cute.arch.block_idx()
        num_ctas, _, _ = cute.arch.grid_dim()
        if warp_idx == 0:
            cute.nvgpu.cpasync.prefetch_descriptor(tma_a)
            cute.nvgpu.cpasync.prefetch_descriptor(tma_bhi)
            cute.nvgpu.cpasync.prefetch_descriptor(tma_blo)

        # Static round-robin schedule over output tiles, N fastest, so the CTAs
        # sharing an A row block run together and read it from L2.
        # GEMM extents: A's rows and B's columns (the output group's outputs may differ).
        num_rows = cute.size(mA, mode=[0])
        num_cols = cute.size(mBhi, mode=[0])
        n_tiles = cute.ceil_div(num_cols, self.bN)
        num_tiles = n_tiles * cute.ceil_div(num_rows, self.bM)
        my_tiles = (num_tiles - bid + num_ctas - 1) // num_ctas

        all_tiles = (None, None, None)
        gA = cute.local_tile(mA, tiler=self.tile_mnk, coord=all_tiles, proj=(1, None, 1))
        gBhi = cute.local_tile(mBhi, tiler=self.tile_mnk, coord=all_tiles, proj=(None, 1, 1))
        gBlo = cute.local_tile(mBlo, tiler=self.tile_mnk, coord=all_tiles, proj=(None, 1, 1))
        gC0 = cute.local_tile(
            cute.make_identity_tensor((num_rows, num_cols)),
            tiler=self.tile_mnk,
            coord=(0, 0, None),
            proj=(1, 1, None),
        )
        k_tiles = cute.size(gA, mode=[3])

        @cute.struct
        class SharedStorage:
            bars: cute.struct.MemRange[cutlass.Int64, self.stages * 2]
            a: cute.struct.Align[
                cute.struct.MemRange[cutlass.Float32, cute.cosize(sA_layout)], 1024
            ]
            b_hi: cute.struct.Align[
                cute.struct.MemRange[cutlass.Float16, cute.cosize(sB_layout)], 1024
            ]
            b_lo: cute.struct.Align[
                cute.struct.MemRange[cutlass.Float16, cute.cosize(sB_layout)], 1024
            ]

        smem = SmemAllocator()
        st = SharedStorage(smem.allocate(SharedStorage.size_in_bytes(), byte_alignment=1024))

        def view(ptr, layout, dtype):
            return cute.make_tensor(cute.recast_ptr(ptr, layout.inner, dtype=dtype), layout.outer)

        sA = view(st.a.data_ptr(), sA_layout, cutlass.Float32)
        sBhi = view(st.b_hi.data_ptr(), sB_layout, cutlass.Float16)
        sBlo = view(st.b_lo.data_ptr(), sB_layout, cutlass.Float16)

        tx_bytes = cute.size_in_bytes(
            cutlass.Float32, cute.slice_(sA_layout, (None, None, 0))
        ) + 2 * cute.size_in_bytes(cutlass.Float16, cute.slice_(sB_layout, (None, None, 0)))
        pipe = pipeline.PipelineTmaAsync.create(
            barrier_storage=st.bars.data_ptr(),
            num_stages=self.stages,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 8),
            tx_count=tx_bytes,
            cta_layout_vmnk=cute.make_layout((1, 1, 1, 1)),
            defer_sync=True,
        )
        pipeline_init_arrive(cluster_shape_mn=(1, 1), is_relaxed=True)
        pipeline_init_wait(cluster_shape_mn=(1, 1))

        if warp_idx < 4:
            # ---------------------------------------------------
            # Producer warpgroup: one warp issues every TMA load.
            # ---------------------------------------------------
            cute.arch.setmaxregister_decrease(_PRODUCER_REGS)
            if warp_idx == 0:
                cta_layout = cute.make_layout(1)
                tAsA, tAgA = cute.nvgpu.cpasync.tma_partition(
                    tma_a, 0, cta_layout, cute.group_modes(sA, 0, 2), cute.group_modes(gA, 0, 2)
                )
                tBsBhi, tBgBhi = cute.nvgpu.cpasync.tma_partition(
                    tma_bhi,
                    0,
                    cta_layout,
                    cute.group_modes(sBhi, 0, 2),
                    cute.group_modes(gBhi, 0, 2),
                )
                tBsBlo, tBgBlo = cute.nvgpu.cpasync.tma_partition(
                    tma_blo,
                    0,
                    cta_layout,
                    cute.group_modes(sBlo, 0, 2),
                    cute.group_modes(gBlo, 0, 2),
                )
                prod = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.stages)
                for tile_iter in cutlass.range(my_tiles, unroll=1):
                    tile = bid + tile_iter * num_ctas
                    m = tile // n_tiles
                    n = tile - m * n_tiles
                    for k in cutlass.range(k_tiles, unroll=1):
                        pipe.producer_acquire(prod)
                        bar = pipe.producer_get_barrier(prod)
                        s = prod.index
                        cute.copy(tma_a, tAgA[(None, m, k)], tAsA[(None, s)], tma_bar_ptr=bar)
                        cute.copy(tma_bhi, tBgBhi[(None, n, k)], tBsBhi[(None, s)], tma_bar_ptr=bar)
                        cute.copy(tma_blo, tBgBlo[(None, n, k)], tBsBlo[(None, s)], tma_bar_ptr=bar)
                        pipe.producer_commit(prod)
                        prod.advance()
                pipe.producer_tail(prod)
        else:
            # ------------------------------------------------------
            # Consumer warpgroups: 64 rows each, register-sourced A.
            # ------------------------------------------------------
            cute.arch.setmaxregister_increase(_CONSUMER_REGS)
            ctidx = tidx - 128
            wg = ctidx // 128
            thr_mma = tiled_mma.get_slice(ctidx)
            thr_out = tiled_mma_out.get_slice(ctidx)
            # Fragment value i of each k16 block: bit 0 -> column + 1, bit 1 ->
            # row + 8, bit 2 -> column + 8 (the accumulator rows follow the
            # same rule), so each thread holds two rows and a row spans a quad.
            tCsA = thr_mma.partition_A(sA)  # ((2, 2, 2), 1, KB, STAGES), FP32
            tCsBhi = tiled_mma.make_fragment_B(thr_mma.partition_B(sBhi))
            tCsBlo = tiled_mma.make_fragment_B(thr_mma.partition_B(sBlo))
            a_proto = tCsA[None, None, None, 0]
            raw = cute.make_rmem_tensor_like(a_proto, cutlass.Float32)
            frags = tuple(
                tuple(
                    (tiled_mma.make_fragment_A(a_proto), tiled_mma.make_fragment_A(a_proto))
                    for _u in range(self.k_tiles_per_fold)
                )
                for _slot in range(2)
            )
            acc_shape = thr_mma.partition_C(gC0).shape
            acc = cute.make_rmem_tensor(acc_shape, cutlass.Float32)
            total = cute.make_rmem_tensor(acc_shape, cutlass.Float32)
            num_kb = cute.size(a_proto, mode=[2])
            # The first MMA of every block overwrites the accumulator (scale-d =
            # 0), so no register zeroing sits between WGMMAs.
            tiled_mma.set(warpgroup.Field.ACCUMULATE, True)
            tiled_mma_zero.set(warpgroup.Field.ACCUMULATE, False)
            mma_args = (tiled_mma, tiled_mma_zero, tCsBhi, tCsBlo, num_kb, wg)

            read = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.stages)
            rel = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.stages)
            blocks = k_tiles // self.k_tiles_per_fold
            U = self.unroll
            n_loop = (blocks - 1) // U
            n_rem = blocks - n_loop * U
            # Warpgroup 0 issues first.
            if wg == 1:
                cute.arch.barrier_arrive(barrier_id=_TURN_BARRIER, number_of_threads=256)
            # Pipeline states advance only here, at the kernel-body level, so
            # the preprocessor threads them as loop-carried values.
            for tile_iter in cutlass.range(my_tiles, unroll=1):
                tile = bid + tile_iter * num_ctas
                tile_m = tile // n_tiles
                tile_coord = (tile_m, tile - tile_m * n_tiles, None)
                total.fill(0.0)
                inv = self._split(pipe, read, tCsA, raw, frags[0])
                for _u in cutlass.range_constexpr(self.k_tiles_per_fold):
                    read.advance()
                for _c in cutlass.range(n_loop, unroll=1):
                    inv = self._chunk(
                        U, False, pipe, read, rel, mma_args, frags, acc, total, inv, tCsA, raw
                    )
                    for _u in cutlass.range_constexpr(U * self.k_tiles_per_fold):
                        rel.advance()
                        read.advance()
                inv = self._chunk(
                    n_rem, True, pipe, read, rel, mma_args, frags, acc, total, inv, tCsA, raw
                )
                for _u in cutlass.range_constexpr(n_rem * self.k_tiles_per_fold):
                    rel.advance()
                    if cutlass.const_expr(_u < (n_rem - 1) * self.k_tiles_per_fold):
                        read.advance()
                # Traced inline: ``self.output_ops`` fixes this code at compile time.
                self.output_ops.apply(
                    self,
                    thr_mma,
                    thr_out,
                    operands,
                    tile_coord,
                    num_rows,
                    num_cols,
                    acc,
                    total,
                )
            # Consume warpgroup 1's last turn hand-off.
            if wg == 0:
                cute.arch.barrier(barrier_id=_TURN_BARRIER, number_of_threads=256)

    @cute.jit
    def _chunk(
        self,
        L: cutlass.Constexpr,
        last: cutlass.Constexpr,
        pipe,
        read,
        rel,
        mma_args,
        frags,
        acc,
        total,
        inv,
        tCsA,
        raw,
    ):
        """Accumulate a chunk of fold blocks into the FP32 output tile.

        While one block's WGMMA operations run, split the next block into the
        other register buffer. Wait for each block's products before applying
        its inverse activation scales and releasing its shared-memory stages.

        Parameters
        ----------
        L : int
            Compile-time number of fold blocks in this chunk.
        last : bool
            Compile-time flag indicating that this chunk ends the output tile.
        pipe : pipeline.PipelineTmaAsync
            Pipeline used to wait for input copies and release consumed stages.
        read : pipeline.PipelineState
            Consumer state at the first stage of the next unsplit block.
        rel : pipeline.PipelineState
            Consumer state at the first stage of the current block. The caller
            advances ``read`` and ``rel`` after the chunk.
        mma_args : tuple
            The accumulating and overwriting WGMMA variants, high and low
            shared-memory weight fragments, WGMMA steps per input tile, and
            consumer warpgroup index, in that order.
        frags : tuple
            Two alternating slots for the FP16 high and low activation
            fragments. The first slot holds the chunk's first block on entry.
        acc : cute.Tensor
            FP32 register accumulator for one fold block's three products.
        total : cute.Tensor
            FP32 register accumulator for the rescaled contributions to the
            output tile. Updated in place.
        inv : tuple of cutlass.Float32
            Inverse activation scales for this thread's two rows in the first block.
        tCsA : cute.Tensor
            This thread's shared-memory view of the FP32 inputs across stages.
        raw : cute.Tensor
            FP32 register scratch space used when splitting the next input block.

        Returns
        -------
        tuple of cutlass.Float32
            The next block's inverse activation scales, or the final block's
            scales if the chunk ends the tile.
        """
        tiled_mma, tiled_mma_zero, tCsBhi, tCsBlo, num_kb, wg = mma_args
        nxt = read.clone()
        stage = rel.clone()
        inv_cur = inv
        for j in cutlass.range_constexpr(L):
            # Wait for this warpgroup's turn, issue, hand the turn over.
            cute.arch.barrier(barrier_id=_TURN_BARRIER + wg, number_of_threads=256)
            warpgroup.fence()
            # Small products first: lo_a * hi_b, hi_a * lo_b, then hi_a * hi_b.
            for p in cutlass.range_constexpr(3):
                s = stage.clone()
                for u in cutlass.range_constexpr(self.k_tiles_per_fold):
                    hi, lo = frags[j % 2][u]
                    a_op = (lo, hi, hi)[p]
                    b_op = (tCsBhi, tCsBlo, tCsBhi)[p]
                    for kb in cutlass.range_constexpr(
                        num_kb
                    ):  # 16-element K slices within this tile
                        mma = tiled_mma_zero if p == 0 and u == 0 and kb == 0 else tiled_mma
                        b_kb = b_op[None, None, kb, s.index]
                        cute.gemm(mma, acc, a_op[None, None, kb], b_kb, acc)
                    if cutlass.const_expr(u + 1 < self.k_tiles_per_fold):
                        s.advance()
            warpgroup.commit_group()
            cute.arch.barrier_arrive(barrier_id=_TURN_BARRIER + 1 - wg, number_of_threads=256)

            # Split the next fold block while the current WGMMA batch is in flight.
            inv_next = inv_cur
            if cutlass.const_expr(not (last and j == L - 1)):
                inv_next = self._split(pipe, nxt, tCsA, raw, frags[(j + 1) % 2])
                for _u in cutlass.range_constexpr(self.k_tiles_per_fold):
                    nxt.advance()
            warpgroup.wait_group(0)
            inv0, inv1 = inv_cur
            for i in cutlass.range_constexpr(cute.size(acc)):
                total[i] = total[i] + acc[i] * (inv1 if (i // 2) % 2 else inv0)
            for _u in cutlass.range_constexpr(self.k_tiles_per_fold):
                pipe.consumer_release(stage)
                stage.advance()
            inv_cur = inv_next
        return inv_cur

    @cute.jit
    def _split(self, pipe, read, tCsA, raw, frag):
        """Scale one activation fold block and split it into FP16 fragments.

        Compute one power-of-two scale per row from the row's maximum absolute
        value in the block. For a finite maximum with biased FP32 exponent ``E``,
        ``2**(141 - E)`` brings the maximum below ``2**15``. Cap the scale at
        ``2**126`` so the inverse stays normal for tiny or zero rows. When the
        block spans multiple input tiles, reuse the last tile from the maximum
        pass and reload the earlier tiles for splitting.

        Parameters
        ----------
        pipe : pipeline.PipelineTmaAsync
            Pipeline used to wait for the input tiles in this block.
        read : pipeline.PipelineState
            Consumer state at the first stage of the block. This method reads
            from a copy of the state.
        tCsA : cute.Tensor
            This thread's shared-memory view of FP32 inputs across stages.
        raw : cute.Tensor
            FP32 register scratch space for one input tile's per-thread slice.
        frag : tuple
            Destination pairs of FP16 high and low register fragments, one
            pair per input tile in the fold block.

        Returns
        -------
        tuple of cutlass.Float32
            Inverse activation scales for the two rows owned by this thread.
        """
        r = read.clone()
        stages = []
        for u in cutlass.range_constexpr(self.k_tiles_per_fold):
            pipe.consumer_wait(r)
            stages.append(r.index)
            r.advance()
        b0 = cutlass.Int32(0)
        b1 = cutlass.Int32(0)
        for u in cutlass.range_constexpr(self.k_tiles_per_fold):
            cute.autovec_copy(tCsA[None, None, None, stages[u]], raw)
            for i in cutlass.range_constexpr(cute.size(raw)):
                bits = raw[i].bitcast(cutlass.Int32) & cutlass.Int32(0x7FFFFFFF)
                if cutlass.const_expr((i // 2) % 2):
                    b1 = cutlass.max(b1, bits)
                else:
                    b0 = cutlass.max(b0, bits)
        # The four threads of a quad share both rows.
        for offset in (1, 2):
            b0 = cutlass.max(b0, cute.arch.shuffle_sync_bfly(b0, offset=offset))
            b1 = cutlass.max(b1, cute.arch.shuffle_sync_bfly(b1, offset=offset))
        e0 = cutlass.min(cutlass.Int32(127 + _HI_EXP + 126) - (b0 >> 23), 253)
        e1 = cutlass.min(cutlass.Int32(127 + _HI_EXP + 126) - (b1 >> 23), 253)
        s0 = (e0 << 23).bitcast(cutlass.Float32)
        s1 = (e1 << 23).bitcast(cutlass.Float32)
        for v in cutlass.range_constexpr(self.k_tiles_per_fold):
            u = self.k_tiles_per_fold - 1 - v  # the last k-tile is still in raw
            if cutlass.const_expr(v > 0):
                cute.autovec_copy(tCsA[None, None, None, stages[u]], raw)
            hi, lo = frag[u]
            for i in cutlass.range_constexpr(cute.size(raw)):
                raw[i] = raw[i] * (s1 if (i // 2) % 2 else s0)
            scaled = raw.load()
            h = scaled.to(cutlass.Float16)
            hi.store(h)
            lo.store((scaled - h.to(cutlass.Float32)).to(cutlass.Float16))
        inv0 = ((cutlass.Int32(254) - e0) << 23).bitcast(cutlass.Float32)
        inv1 = ((cutlass.Int32(254) - e1) << 23).bitcast(cutlass.Float32)
        return inv0, inv1

    # --------------------------------------------
    # OutputOps plumbing (see :mod:`._output_ops`)
    # --------------------------------------------
    def tile_part(self, thr_mma, tensor, tile_coord):
        """This thread's elements of output tile ``tile_coord`` of an ``[M, N]`` tensor."""
        return thr_mma.partition_C(
            cute.local_tile(tensor, tiler=self.tile_mnk, coord=tile_coord, proj=(1, 1, None))
        )

    def operand_part(self, thr_mma, operand: Operand, tensor, tile_coord, num_rows, num_cols):
        """This thread's elements of an operand (vectors broadcast), partitioned like the tile."""
        view = operand_view(operand, tensor, num_rows, num_cols)
        return self.tile_part(thr_mma, view, tile_coord)

    @cute.jit
    def apply_column_steps(self, steps, ops, thr_mma, tile_coord, num_rows, num_cols, acc, total):
        """Column-vector ``steps`` on a tile with every column in range, in registers;
        ``acc`` (retired) stages each vector."""
        for step in steps:
            op = step.operand
            cute.autovec_copy(
                self.operand_part(thr_mma, op, ops[op.name], tile_coord, num_rows, num_cols), acc
            )
            for i in cutlass.range_constexpr(cute.size(total)):
                total[i] = step.element(total[i], acc[i])

    @cute.jit
    def apply_steps(self, steps, ops, thr_mma, tile_coord, num_rows, num_cols, acc, total):
        """Apply ``steps`` (:class:`~..common.output_ops.OutputOps`) to the tile in ``total``.

        Full tiles stage each operand in ``acc`` (retired) with vector loads and
        write with vector stores, unpredicated. Ragged tiles go element by
        element: the column-vector steps before the first per-row one run for
        the columns in range, the rest only for the rows in range too.
        """
        full_tile = (tile_coord[0] + 1) * self.bM <= num_rows and (
            tile_coord[1] + 1
        ) * self.bN <= num_cols
        if full_tile:
            # Unpredicated and vectorized.
            for step in steps:
                part = self.operand_part(
                    thr_mma, step.operand, ops[step.operand.name], tile_coord, num_rows, num_cols
                )
                if cutlass.const_expr(isinstance(step, Store)):
                    cute.autovec_copy(total, part)
                else:
                    cute.autovec_copy(part, acc)
                    for i in cutlass.range_constexpr(cute.size(total)):
                        total[i] = step.element(total[i], acc[i])
        else:
            split, parts = self._ragged_parts(steps, ops, thr_mma, tile_coord, num_rows, num_cols)
            tCcC = self.tile_part(
                thr_mma, cute.make_identity_tensor((num_rows, num_cols)), tile_coord
            )
            for i in cutlass.range_constexpr(cute.size(total)):
                if cute.elem_less(tCcC[i][1], num_cols):
                    value = total[i]
                    for step in steps[:split]:
                        value = step.element(value, ops[step.operand.name][tCcC[i][1]])
                    if cute.elem_less(tCcC[i][0], num_rows):
                        for step in steps[split:]:
                            name = step.operand.name
                            if cutlass.const_expr(isinstance(step, Store)):
                                parts[name][i] = value
                            elif cutlass.const_expr(step.per_row):
                                value = step.element(value, parts[name][i])
                            else:
                                value = step.element(value, ops[name][tCcC[i][1]])

    def _ragged_parts(self, steps, ops, thr_mma, tile_coord, num_rows, num_cols):
        """Index of the first per-row step, and this thread's part of each per-row operand."""
        split = next((k for k, step in enumerate(steps) if step.per_row), len(steps))
        parts = {
            step.operand.name: self.operand_part(
                thr_mma, step.operand, ops[step.operand.name], tile_coord, num_rows, num_cols
            )
            for step in steps
            if step.per_row
        }
        return split, parts

    # Row-mapped steps: each thread holds two accumulator rows (value bit 1: row + 8).
    row_slices = tuple(((None, h, None), None, None) for h in range(2))

    def column_entry(self, ops, name, col, tile_coord):
        """Entry ``col`` of column operand ``name`` (global column index)."""
        return ops[name][col]

    @cute.jit
    def apply_mapped_steps(self, steps, ops, thr_mma, tile_coord, num_rows, num_cols, acc, total):
        """Steps with row-mapped matrices (see :func:`~..common.output_ops.apply_mapped_rows`).

        The column-vector steps before the first per-row one run on the whole tile.
        """
        lead, rest = split_leading_column_steps(steps)
        full_cols = (tile_coord[1] + 1) * self.bN <= num_cols
        if cutlass.const_expr(len(lead) > 0):
            if full_cols:
                self.apply_column_steps(
                    lead, ops, thr_mma, tile_coord, num_rows, num_cols, acc, total
                )
            else:
                tCcC = self.tile_part(
                    thr_mma, cute.make_identity_tensor((num_rows, num_cols)), tile_coord
                )
                for i in cutlass.range_constexpr(cute.size(total)):
                    if cute.elem_less(tCcC[i][1], num_cols):
                        for step in lead:
                            total[i] = step.element(total[i], ops[step.operand.name][tCcC[i][1]])
        apply_mapped_rows(
            self, rest, ops, thr_mma, tile_coord, num_rows, num_cols, full_cols, acc, total
        )


# ----------
# Host entry
# ----------
# TVM-FFI calling convention: the compiled function takes torch tensors directly
# (checked against the fake tensors' dtypes, static extents and alignment in C)
# and launches on torch's current stream of the tensors' device (environment
# stream), so a call costs a few microseconds of host time instead of a
# ``from_dlpack`` wrapper per operand.
_COMPILE_OPTIONS = f"--enable-tvm-ffi --gpu-arch {_GPU_ARCH}"


@lru_cache(maxsize=None)
def _num_sms(device: torch.device) -> int:
    return torch.cuda.get_device_properties(device).multi_processor_count


# TMA ring depth per k-tile width (as many as fit in shared memory).
_STAGES = {32: 6, 64: 3}


def default_config(K: int) -> dict:
    """Kernel options for reduction width ``K``: 64-wide fold blocks when ``K`` allows."""
    block = 64 if K % 64 == 0 else 32
    return {"block_k": block, "fold_k": block, "stages": _STAGES[block]}


@lru_cache(maxsize=None)
def _compiled(K, N, block_n, block_k, fold_k, stages, unroll, max_ctas, output_ops=LINEAR):
    gemm = HopperFP16x3Gemm(block_n, block_k, fold_k, stages, unroll, max_ctas, output_ops)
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
        options=_COMPILE_OPTIONS,
    )


def _resolve_config(K, block_k, fold_k, stages) -> dict:
    config = default_config(K)
    if fold_k is not None and K % fold_k == 0:
        config = {"fold_k": fold_k, "block_k": min(64, fold_k)}
    if block_k is not None:
        config["block_k"] = block_k
    config["stages"] = stages or config.get("stages") or _STAGES[config["block_k"]]
    assert K % config["fold_k"] == 0, f"K={K} is not a multiple of fold_k={config['fold_k']}"
    return config


def _check_operands(A, b_hi, b_lo, col_inv) -> tuple[int, int, int]:
    assert A.is_cuda and A.dtype == torch.float32 and A.dim() == 2, "FP32 CUDA [M, K] A required"
    assert b_hi.dtype == torch.float16 and b_lo.dtype == torch.float16
    M, K = A.shape
    N = b_hi.shape[0]
    assert b_hi.shape == (N, K) and b_lo.shape == (N, K) and col_inv.shape == (N,)
    assert K % _K_MULTIPLE == 0, f"K must be a multiple of {_K_MULTIPLE}, got {K}"
    assert N % 32 == 0, f"N must be a multiple of 32, got {N}"
    return M, K, N


# Compiled kernel per call signature, so the per-call path is one dict lookup.
_KERNELS: dict[tuple, object] = {}


def _kernel(output_ops, A, b_hi, b_lo, col_inv, block_n, block_k, fold_k, stages, unroll, max_ctas):
    """The compiled kernel for these operands and ``output_ops`` (an output operation object).

    The Python checks run on the first call of each signature. Every call is
    validated by the TVM-FFI wrapper against the compiled fake tensors (dtype,
    rank, static extents, row count shared by ``A`` and the row-indexed
    operands, device type, contiguity and 16-byte alignment), so they need not
    run again. The kernel takes ``(A, b_hi, b_lo, operands)`` with the
    output operations's declared operands as one tuple.
    """
    device = A.device
    key = (
        output_ops,
        A.shape[-1],
        b_hi.shape[0],
        device,
        block_n,
        block_k,
        fold_k,
        stages,
        unroll,
        max_ctas,
    )
    fn = _KERNELS.get(key)
    if fn is None:
        _, K, N = _check_operands(A, b_hi, b_lo, col_inv)
        assert N % output_ops.n_multiple == 0, (
            f"N must be a multiple of {output_ops.n_multiple}, got {N}"
        )
        config = _resolve_config(K, block_k, fold_k, stages)
        fn = _compiled(
            K,
            N,
            block_n,
            config["block_k"],
            config["fold_k"],
            config["stages"],
            unroll,
            _num_sms(device) if max_ctas is None else max_ctas,
            output_ops,
        )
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
    """Append a zero row: a size-1 dim may carry any stride, but TMA needs the row stride."""
    return torch.cat([t, t.new_zeros(1, t.shape[1])])


def gemm_fp16x3_wgmma(
    A: torch.Tensor,
    b_hi: torch.Tensor,
    b_lo: torch.Tensor,
    col_inv: torch.Tensor,
    bias: torch.Tensor | None = None,
    *,
    residual: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    rows: torch.Tensor | None = None,
    block_n: int = 128,
    block_k: int | None = None,
    fold_k: int | None = None,
    stages: int | None = None,
    unroll: int = 2,
    max_ctas: int | None = None,
) -> torch.Tensor:
    """Compute ``A @ B`` with packed FP16x3 weights and optional output additions.

    Get ``b_hi``, ``b_lo``, and ``col_inv`` from
    :func:`~..fp16x3.packed_weights.pack_fp16x3_weights` applied to ``B.T``.

    Parameters
    ----------
    A : torch.Tensor
        FP32 CUDA input matrix of shape ``[M, K]``. ``K`` must be a multiple of 32.
    b_hi : torch.Tensor
        Packed FP16 high parts of ``B.T``, of shape ``[N, K]``. ``N`` must be
        a multiple of 32.
    b_lo : torch.Tensor
        Packed FP16 low parts of ``B.T``, of shape ``[N, K]``.
    col_inv : torch.Tensor
        FP32 inverse weight scales of shape ``[N]``, one per output column.
    bias : torch.Tensor, optional
        Bias of shape ``[N]``. The output step adds it after rescaling the GEMM
        result, broadcasting across rows.
    residual : torch.Tensor or sequence of torch.Tensor, optional
        FP32 input of shape ``[M, N]`` added after the bias. With ``rows``, pass
        a sequence of FP32 inputs of shape ``[R, N]``. The kernel reads each
        residual at the mapped destination row.
    out : torch.Tensor, optional
        Contiguous, 16-byte-aligned FP32 output buffer of shape ``[M, N]``.
        With ``rows``, a buffer of shape ``[R, N]`` is required.
    rows : torch.Tensor, optional
        Int32 row map of shape ``[M]``. Write GEMM row ``m`` to ``out[rows[m]]``.
        Skip rows with negative indices.
    block_n : int, optional
        Number of output columns per tile. Defaults to 128.
    block_k : int, optional
        Reduction width of one input tile, either 32 or 64. By default, the
        wrapper selects a width from ``K`` and the resolved ``fold_k``.
    fold_k : int, optional
        Reduction width that shares one activation scale per row. If the
        requested width does not divide ``K``, use :func:`default_config`.
    stages : int, optional
        Number of input tile slots in the TMA pipeline. Defaults to the count
        from the resolved configuration.
    unroll : int, optional
        Positive even number of fold blocks per main-loop iteration. Defaults to 2.
    max_ctas : int, optional
        Limit on the number of thread blocks. Defaults to the device's SM count.
        Use zero to launch one block per output tile.

    Returns
    -------
    torch.Tensor
        The FP32 result of shape ``[M, N]``, or the supplied ``out`` buffer.
    """
    config = (block_n, block_k, fold_k, stages, unroll, max_ctas)
    if rows is not None:
        return _scatter(A, b_hi, b_lo, col_inv, bias, residual, out, rows, config)
    fn = _kernel(
        linear_output_ops(bias is not None, residual is not None),
        A,
        b_hi,
        b_lo,
        col_inv,
        block_n,
        block_k,
        fold_k,
        stages,
        unroll,
        max_ctas,
    )
    A = _operand(A)
    M, N = A.shape[0], b_hi.shape[0]
    bias = _bias_arg(bias, N, A.device)
    if residual is not None:
        residual = _operand(residual)
    if M <= 1:
        if M == 0:
            return A.new_zeros((0, N)) if out is None else out
        C = gemm_fp16x3_wgmma(
            _pad_row(A),
            b_hi,
            b_lo,
            col_inv,
            bias,
            residual=None if residual is None else _pad_row(residual),
            block_n=block_n,
            block_k=block_k,
            fold_k=fold_k,
            stages=stages,
            unroll=unroll,
            max_ctas=max_ctas,
        )[:1]
        return C if out is None else out.copy_(C)
    C = A.new_empty((M, N)) if out is None else out
    fn(A, b_hi, b_lo, linear_operands(col_inv, bias, residual, C))
    return C


def _scatter(A, b_hi, b_lo, col_inv, bias, residual, out, rows, config) -> torch.Tensor:
    """The row-mapped form of :func:`gemm_fp16x3_wgmma` (``rows`` given)."""
    if out is not None and out.shape[0] == 0:
        return out
    residual = tuple(_operand(r) for r in residual or ())
    fn = _kernel(
        scatter_output_ops(bias is not None, len(residual)), A, b_hi, b_lo, col_inv, *config
    )
    A = _operand(A)
    bias = _bias_arg(bias, b_hi.shape[0], A.device)
    if A.shape[0] <= 1:
        if A.shape[0] == 0:
            return out
        A, rows = _pad_row(A), torch.cat([rows, rows.new_full((1,), -1)])
    fn(A, b_hi, b_lo, scatter_operands(col_inv, bias, rows.contiguous(), residual, out))
    return out
