# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# CuTe kernel shape and configuration assertions.
# ruff: noqa: S101

"""Compute per-atom attention with register-tiled FP32 products on SM90.

Each score row is shared by a fixed group of eight lanes. Lane k handles key
slots k, k+8, k+16, ... and computes each full dot product over the head dimension.
With 64 key slots, each lane handles eight keys. The same group handles multiple
query rows (four by default). Shuffles reduce the softmax max and sum across keys,
not partial dot products.

This is the default FP32 path on SM90 for shapes supported by the tiled layout.

- One thread block (CTA) handles one atom and head and reads and writes packed rows.
- Each thread computes several scores or output values in registers so it can
  reuse values loaded from shared memory.
- Padding keys get negative-infinity logits. Warps skip row blocks, and score
  tiles skip key blocks, that lie entirely beyond the last real slot.

Forward pass::

    Packed QKV -> Q, K, V in shared memory
               -> score tiles and unnormalized softmax weights E in registers
               -> E in shared memory -> multiply by V
               -> divide by the softmax row sum, add V bias, and write output

Backward pass::

    Per query: recompute softmax weights P and score gradients dS -> write dQ
               and save P and dS in shared memory indexed by key, then query
    Per key:   read P and dS across queries -> write dK, dV, and dBias

Extra blocks zero unused packed rows.
"""

from __future__ import annotations

from nvalchemi_models.models.pet._kernels.common.attention.core_fp32 import (
    CUTE_AVAILABLE,
    HEADS,
    LOG2E,
    ZERO_ROWS,
)

# - Forward counts query rows per thread.
# - Grad counts query or key rows per thread, depending on the phase.
# plan() picks the first count that fits before compilation.
ROWS = {"core_fwd": (4, 5, 6, 3, 2), "core_dx": (4, 2)}


def _odd_vectors(width: int, vector: int) -> int:
    """Row stride (elements) >= ``width`` that is an odd number of ``vector``-element vectors."""
    return vector * ((width // vector) | 1) if width % vector == 0 else width


def supported(head_dim: int, slot_cap: int, rows: int) -> bool:
    """Check whether the tiled FP32 kernels support a proposed layout.

    Parameters
    ----------
    head_dim : int
        Number of features per attention head.
    slot_cap : int
        Padded slot capacity per atom.
    rows : int
        Number of query or key rows assigned to each thread.

    Returns
    -------
    bool
        Whether the head dimension, slot capacity, and rows per thread fit the layout.
    """
    cols = head_dim // 8
    # Three output columns per lane use a two-element vector and one scalar.
    wide = 2 if cols == 3 else min(4, cols)
    return (
        head_dim % 8 == 0
        and wide in (1, 2, 4)
        and cols - wide in (0, 1, 2, 4)
        and slot_cap % 8 == 0
        and slot_cap <= 64
        and slot_cap % rows == 0
        and (slot_cap // rows) % 4 == 0
    )


def plan(kind: str, head_dim: int, slots: int) -> tuple[int, int] | None:
    """Choose a layout for the tiled FP32 forward or backward kernel.

    Parameters
    ----------
    kind : str
        ``core_fwd`` for forward or ``core_dx`` for backward.
    head_dim : int
        Number of features per attention head.
    slots : int
        Slots reserved per atom, including the central atom.

    Returns
    -------
    tuple[int, int] or None
        The padded slot capacity and rows per thread, or ``None`` if no layout fits.
    """
    cap = max(8, (slots + 7) // 8 * 8)
    for r in ROWS[kind]:
        if supported(head_dim, cap, r):
            return cap, r
    return None


if CUTE_AVAILABLE:
    import cutlass
    import cutlass.cute as cute
    from cuda.bindings.driver import CUstream
    from cutlass.memory import SmemAllocator

    from nvalchemi_models.models.pet._kernels.common.attention.core_fp32 import (
        _last_real,
        _slot_tables,
        zero_slack_rows,
    )

    def _row_segment(t2d, row, width: int, index):
        """Return a view of ``width`` columns in the given row.

        ``index`` counts segments of size ``width`` from the start of the row.
        For example, ``width=4`` and ``index=2`` select columns 8 through 11.
        """
        return cute.local_tile(t2d[(row, None)], (width,), (index,))

    class _TiledBase:
        def __init__(
            self,
            d_model: int,
            head_dim: int,
            slot_cap: int,
            *,
            rows: int = 4,
        ) -> None:
            assert d_model == HEADS * head_dim and supported(head_dim, slot_cap, rows)
            self.d_model = d_model
            self.head_dim = head_dim
            self.slot_cap = slot_cap
            self.rows_per_thread = rows  # rows (queries / keys) per thread
            self.key_slots_per_thread = slot_cap // 8  # keys per thread in score tiles
            self.threads = 8 * slot_cap // rows
            self.xs = _odd_vectors(head_dim, 4)  # row stride of Q / K / V / dO tiles
            self.cols = head_dim // 8  # output columns per thread
            self.wa = 2 if self.cols == 3 else min(4, self.cols)
            self.wb = self.cols - self.wa  # Remaining columns after the first group for all lanes.

        # -----
        # Setup
        # -----
        def _allocate_shared_tiles(self, smem, count: int):
            """``count`` consecutive ``[C, xs]`` row tiles (one allocation)."""
            size = self.slot_cap * self.xs
            base = smem.allocate_tensor(cutlass.Float32, cute.make_layout(count * size), 16)
            layout = cute.make_layout((self.slot_cap, self.xs), stride=(self.xs, 1))
            return [cute.make_tensor(base.iterator + i * size, layout) for i in range(count)]

        def _launch(self, kernel, args, atoms, rows, stream):
            grid = atoms * HEADS + cute.ceil_div(rows - atoms, ZERO_ROWS)
            kernel(*args).launch(
                grid=[grid, 1, 1],
                block=[self.threads, 1, 1],
                stream=stream,
            )

        @cute.jit
        def _prepare_slots(self, mUnpack, mBias, atom, tidx, sRow, sKb, sMask):
            """Build the slot tables and return one past the last occupied slot.

            Parameters
            ----------
            mUnpack : cute.Tensor
                Map from atom slots to packed rows, shape ``(atoms, slots)``.
            mBias : cute.Tensor
                Attention score bias by key slot, shape ``(atoms, slots)``.
            atom : cutlass.Int32
                Atom index assigned to this block.
            tidx : cutlass.Int32
                Thread index within the block.
            sRow : cute.Tensor
                Shared-memory output with one packed row index per reserved slot.
                Padding slots get ``-1``.
            sKb : cute.Tensor
                Shared-memory output with one base-2 score bias per reserved slot.
                Padding slots get ``-inf``.
            sMask : cute.Tensor
                Two 32-bit masks of occupied slots. Bit ``t % 32`` in mask
                ``t // 32`` marks slot ``t`` as occupied.
            """
            log2e = cutlass.Float32(LOG2E)
            _slot_tables(mUnpack, mBias, atom, tidx, sRow, sKb, sMask, log2e, self.threads)
            cute.arch.sync_threads()
            return _last_real(sMask)

        @cute.jit
        def _stage_packed_rows(self, tiles, sRow, slot_eff, tidx):
            """Copy packed head rows to shared memory with ``cp.async``.

            Fill padding rows with zeros through the next multiple of eight slots.
            The caller commits and waits for the copies.

            Parameters
            ----------
            tiles : list of tuple
                Each ``(mSrc, sDst, col4)`` gives a packed source tensor, a
                shared-memory destination, and the starting source column in
                groups of four. Each destination gets ``self.head_dim`` columns per row.
            sRow : cute.Tensor
                Packed row index for each reserved slot, or ``-1`` for padding.
            slot_eff : cutlass.Int32
                One past the last occupied slot.
            tidx : cutlass.Int32
                Thread index within the block.
            """
            f4 = self.head_dim // 4
            threads = self.threads
            atom = cute.make_copy_atom(
                cute.nvgpu.cpasync.CopyG2SOp(cache_mode=cute.nvgpu.LoadCacheMode.GLOBAL),
                cutlass.Float32,
                num_bits_per_copy=128,
            )
            zero4 = cute.make_rmem_tensor((4,), cutlass.Float32)
            zero4.fill(0.0)
            limit = (slot_eff + 7) // 8 * 8
            for it in cutlass.range_constexpr((self.slot_cap * f4 + threads - 1) // threads):
                idx = it * threads + tidx
                t = idx // f4
                c = idx - t * f4
                if t < limit:
                    u = cutlass.Int32(-1)
                    if t < slot_eff:
                        u = sRow[t]
                    if u >= 0:
                        for mSrc, sDst, col4 in tiles:
                            cute.copy(atom, _row_segment(mSrc, u, 4, col4 + c),
                                      _row_segment(sDst, t, 4, c))  # fmt: skip
                    else:
                        for _, sDst, _ in tiles:
                            _row_segment(sDst, t, 4, c).store(zero4.load())

        @cute.jit
        def _add_q_bias(self, sQ, mQKVbias, head, slot_eff, tidx):
            """Add the query projection bias to staged rows before ``slot_eff``.

            The caller synchronizes before and after the update.
            """
            f4 = self.head_dim // 4
            for it in cutlass.range_constexpr(
                (self.slot_cap * f4 + self.threads - 1) // self.threads
            ):
                idx = it * self.threads + tidx
                t = idx // f4
                c = idx - t * f4
                if t < slot_eff:
                    v = _row_segment(sQ, t, 4, c)
                    b = cute.local_tile(mQKVbias, (4,), (head * f4 + c,))
                    v.store(v.load() + b.load())

        # -----
        # Tiles
        # -----
        def _row(self, group_idx, r):
            """Row ``r`` of group ``group_idx`` (all tiles)."""
            return (group_idx // 4) * (4 * self.rows_per_thread) + group_idx % 4 + 4 * r

        def _warp_rows(self, group_idx, slot_eff):
            """``(active, n)``: whether this warp has rows before ``slot_eff``, and how many of
            its 4-row blocks do (warp-uniform)."""
            base = (group_idx // 4) * (4 * self.rows_per_thread)
            return base < slot_eff, cutlass.min((slot_eff - base + 3) // 4, self.rows_per_thread)

        @cute.jit
        def _accumulate_row_dot_products(self, sA, sB, group_idx, lane_in_group, acc,
                                         row_feature_buffers, key_feature_buffer, slot_eff,
                                         active_row_blocks):  # fmt: skip
            """Accumulate full dot products for the active row and key blocks."""
            n_blocks = (slot_eff + 7) // 8
            for active_key_blocks in cutlass.range_constexpr(1, self.key_slots_per_thread + 1):
                if n_blocks == active_key_blocks:
                    for row_blocks in cutlass.range_constexpr(1, self.rows_per_thread + 1):
                        if active_row_blocks == row_blocks:
                            self._accumulate_dot_product_tile(sA, sB, group_idx, lane_in_group, acc,
                                                              row_feature_buffers,
                                                              key_feature_buffer, active_key_blocks,
                                                              row_blocks)  # fmt: skip

        @cute.jit
        def _accumulate_dot_product_tile(self, sA, sB, group_idx, lane_in_group, acc,
                                         row_feature_buffers, key_feature_buffer,
                                         active_key_blocks: cutlass.Constexpr,
                                         row_blocks: cutlass.Constexpr):  # fmt: skip
            """Accumulate each lane's full dot products by looping over the head dimension
            in four-feature slices, reusing query slices across keys and key slices across queries.
            """
            key_slots_per_thread = self.key_slots_per_thread
            for ii in cutlass.range(self.head_dim // 4, unroll=1):
                for r in cutlass.range_constexpr(row_blocks):
                    # Load four features from this query.
                    row_slot = self._row(group_idx, r)
                    row_feature_buffers[r].store(_row_segment(sA, row_slot, 4, ii).load())
                for c in cutlass.range_constexpr(active_key_blocks):
                    # Load four features from this key.
                    key_feature_buffer.store(_row_segment(sB, lane_in_group + 8 * c, 4, ii).load())
                    for r in cutlass.range_constexpr(row_blocks):
                        # Update this query-key score using the loaded slices.
                        x = acc[r * key_slots_per_thread + c]
                        for e in cutlass.range_constexpr(4):
                            # Accumulate across the four features.
                            x = x + row_feature_buffers[r][e] * key_feature_buffer[e]
                        acc[r * key_slots_per_thread + c] = x

        @cute.jit
        def _row_reduce(self, x, op: cutlass.Constexpr):
            """Reduce the max or sum across each eight-lane group, returning it in every lane."""
            for off in cutlass.range_constexpr(3):
                y = cute.arch.shuffle_sync_bfly(x, offset=1 << off)
                if cutlass.const_expr(op == "max"):
                    x = cute.arch.fmax(x, y)
                else:
                    x = x + y
            return x

        @cute.jit
        def _softmax(self, scores_or_weights, sKb, group_idx, lane_in_group, slot_eff,
                     scale_log2, inv_weight_sum=None):  # fmt: skip
            """Scale and bias the scores, then replace them with softmax weights.

            When ``inv_weight_sum`` is provided, leave the weights unnormalized
            and store the reciprocal row sums there.
            """
            key_slots_per_thread = self.key_slots_per_thread
            kb = [sKb[lane_in_group + 8 * c] for c in range(key_slots_per_thread)]
            for r in cutlass.range_constexpr(self.rows_per_thread):
                if self._row(group_idx, r) - group_idx % 4 < slot_eff:
                    row_max = cutlass.Float32(float("-inf"))
                    for c in cutlass.range_constexpr(key_slots_per_thread):
                        score_idx = r * key_slots_per_thread + c
                        score = scores_or_weights[score_idx] * scale_log2 + kb[c]
                        scores_or_weights[score_idx] = score
                        row_max = cute.arch.fmax(row_max, score)
                    row_max = self._row_reduce(row_max, "max")
                    weight_sum = cutlass.Float32(0.0)
                    for c in cutlass.range_constexpr(key_slots_per_thread):
                        unnormalized_weight = cute.math.exp2(
                            scores_or_weights[r * key_slots_per_thread + c] - row_max, fastmath=True
                        )
                        scores_or_weights[r * key_slots_per_thread + c] = unnormalized_weight
                        weight_sum = weight_sum + unnormalized_weight
                    inv = cutlass.Float32(1.0) / self._row_reduce(weight_sum, "sum")
                    if cutlass.const_expr(inv_weight_sum is None):
                        for c in cutlass.range_constexpr(key_slots_per_thread):
                            score_idx = r * key_slots_per_thread + c
                            scores_or_weights[score_idx] = scores_or_weights[score_idx] * inv
                    else:
                        inv_weight_sum[r] = inv

        @cute.jit
        def _load_output_columns(self, src, row, lane_in_group, va, vb):
            """``va, vb`` = lane ``lane_in_group``'s output columns of shared ``src[row]``."""
            va.store(_row_segment(src, row, self.wa, lane_in_group).load())
            if cutlass.const_expr(self.wb > 0):
                col = 8 * self.wa // self.wb + lane_in_group
                vb.store(_row_segment(src, row, self.wb, col).load())

        @cute.jit
        def _fma_row(self, acc, r, x, va, vb):
            """``acc[r, :] += x * [va | vb]``."""
            cols, wa = self.cols, self.wa
            for i in cutlass.range_constexpr(wa):
                acc[r * cols + i] = acc[r * cols + i] + x * va[i]
            for i in cutlass.range_constexpr(self.wb):
                acc[r * cols + wa + i] = acc[r * cols + wa + i] + x * vb[i]

        @cute.jit
        def _store_output_columns(
            self, dst, row, base, lane_in_group, acc, r, va, vb, mul, mQKVbias, bias_base
        ):
            """Scale and store this lane's output columns, adding projection bias if supplied."""
            cols, wa, wb = self.cols, self.wa, self.wb
            if cutlass.const_expr(mQKVbias is not None):
                bias_col = bias_base // wa + lane_in_group
                va.store(cute.local_tile(mQKVbias, (wa,), (bias_col,)).load())
                if cutlass.const_expr(wb > 0):
                    bias_col = (bias_base + 8 * wa) // wb + lane_in_group
                    vb.store(cute.local_tile(mQKVbias, (wb,), (bias_col,)).load())
            else:
                va.fill(0.0)
                if cutlass.const_expr(wb > 0):
                    vb.fill(0.0)
            for i in cutlass.range_constexpr(wa):
                va[i] = acc[r * cols + i] * mul + va[i]
            for i in cutlass.range_constexpr(wb):
                vb[i] = acc[r * cols + wa + i] * mul + vb[i]
            _row_segment(dst, row, wa, base // wa + lane_in_group).store(va.load())
            if cutlass.const_expr(wb > 0):
                _row_segment(dst, row, wb, (base + 8 * wa) // wb + lane_in_group).store(vb.load())

        @cute.jit
        def _store_rows(self, dst, sRow, slot_eff, group_idx, lane_in_group, base, acc, va, vb,
                        mul, mQKVbias, bias_base, per_row: cutlass.Constexpr = False):  # fmt: skip
            """Store real rows of ``acc`` scaled by ``mul``
            (``mul[r]`` if ``per_row``)."""
            for r in cutlass.range_constexpr(self.rows_per_thread):
                s = self._row(group_idx, r)
                if s < slot_eff:
                    u = sRow[s]
                    if u >= 0:
                        if cutlass.const_expr(per_row):
                            self._store_output_columns(dst, u, base, lane_in_group, acc, r, va, vb,
                                                       mul[r], mQKVbias, bias_base)  # fmt: skip
                        else:
                            self._store_output_columns(dst, u, base, lane_in_group, acc, r, va, vb,
                                                       mul, mQKVbias, bias_base)  # fmt: skip

    class AttentionCoreForwardTiled(_TiledBase):
        """``O = softmax(Q K^T scale + bias) V`` per (atom, head), packed rows in and out."""

        @cute.jit
        def __call__(
            self,
            mQKV: cute.Tensor,
            mQKVbias: cute.Tensor,
            mUnpack: cute.Tensor,
            mBias: cute.Tensor,
            mPack: cute.Tensor,
            mO: cute.Tensor,
            scale: cutlass.Float32,
            stream: CUstream,
        ) -> None:
            """Launch the attention forward kernel.

            Parameters
            ----------
            mQKV : cute.Tensor
                Packed QKV before projection bias, shape ``(rows, 3 * d_model)``.
            mQKVbias : cute.Tensor
                QKV projection bias, shape ``(3 * d_model,)``.
            mUnpack : cute.Tensor
                Map from atom slots to packed rows, shape ``(atoms, slots)``.
            mBias : cute.Tensor
                Bias added to attention scores, shape ``(atoms, slots)``.
            mPack : cute.Tensor
                Map from packed rows to flattened atom slots, shape ``(rows,)``.
            mO : cute.Tensor
                Preallocated packed attention output, shape ``(rows, d_model)``.
            scale : cutlass.Float32
                Multiplier for query-key dot products.
            stream : CUstream
                CUDA stream for the kernel launch.

            Returns
            -------
            None
                Write the result to ``mO``.
            """
            self._launch(
                self.kernel,
                (mQKV, mQKVbias, mUnpack, mBias, mPack, mO, scale),
                mUnpack.shape[0],
                mQKV.shape[0],
                stream,
            )

        @cute.kernel
        def kernel(
            self,
            mQKV: cute.Tensor,
            mQKVbias: cute.Tensor,
            mUnpack: cute.Tensor,
            mBias: cute.Tensor,
            mPack: cute.Tensor,
            mO: cute.Tensor,
            scale: cutlass.Float32,
        ) -> None:
            """Compute attention for one atom and head, or zero unused packed rows.

            Parameters
            ----------
            mQKV : cute.Tensor
                Packed QKV before projection bias, shape ``(rows, 3 * d_model)``.
            mQKVbias : cute.Tensor
                QKV projection bias, shape ``(3 * d_model,)``.
            mUnpack : cute.Tensor
                Map from atom slots to packed rows, shape ``(atoms, slots)``.
            mBias : cute.Tensor
                Bias added to attention scores, shape ``(atoms, slots)``.
            mPack : cute.Tensor
                Map from packed rows to flattened atom slots, shape ``(rows,)``.
            mO : cute.Tensor
                Preallocated packed attention output, shape ``(rows, d_model)``.
            scale : cutlass.Float32
                Multiplier for query-key dot products.

            Returns
            -------
            None
                Write the result to ``mO``.
            """
            tidx, _, _ = cute.arch.thread_idx()
            bidx, _, _ = cute.arch.block_idx()
            work = mUnpack.shape[0] * HEADS
            if bidx >= work:
                zero_slack_rows(mUnpack, mPack, mO, bidx - work, tidx, self.threads, self.d_model)
            else:
                self._compute_attention(mQKV, mQKVbias, mUnpack, mBias, mO, scale, bidx // HEADS,
                                        bidx % HEADS, tidx)  # fmt: skip

        @cute.jit
        def _compute_attention(self, mQKV, mQKVbias, mUnpack, mBias, mO, scale, atom, head, tidx):
            """Compute tiled FP32 attention for one atom and head and write packed output.

            Eight lanes share several query rows (four by default). Lane k computes full
            dot products for keys k, k+8, ... on each row. Shuffles reduce softmax maxima
            and sums across keys.

            Forward data flow::

                Gather Q, K, V into shared memory -> add Q bias
                -> score tiles in registers -> unnormalized softmax weights E
                -> E in shared memory -> E @ V -> normalize -> add V bias -> store

            E can reuse Q/K shared memory after scoring. K bias cancels in softmax.

            Parameters
            ----------
            mQKV : cute.Tensor
                Packed Q, K, and V before projection bias, shape ``(rows, 3 * d_model)``.
            mQKVbias : cute.Tensor
                QKV projection bias, shape ``(3 * d_model,)``.
            mUnpack : cute.Tensor
                Map from atom slots to packed rows, shape ``(atoms, slots)``.
            mBias : cute.Tensor
                Bias added to attention scores by key slot, shape ``(atoms, slots)``.
            mO : cute.Tensor
                Preallocated output, shape ``(rows, d_model)``. This block writes
                the columns for ``head`` in the query rows for ``atom``.
            scale : cutlass.Float32
                Multiplier for query-key dot products.
            atom : cutlass.Int32
                Atom index assigned to this thread block.
            head : cutlass.Int32
                Attention head index assigned to this thread block.
            tidx : cutlass.Int32
                Thread index within the block.
            """
            smem = SmemAllocator()
            sQ, sK, sV = self._allocate_shared_tiles(smem, 3)
            row_stride = _odd_vectors(self.slot_cap, 8)
            weight_layout = cute.make_layout((self.slot_cap, row_stride), stride=(row_stride, 1))
            # Reuse Q and K storage for the unnormalized weights when they fit.
            reuse_qk_storage = self.slot_cap * row_stride <= 2 * self.slot_cap * self.xs
            if cutlass.const_expr(reuse_qk_storage):
                sUnnormalizedWeights = cute.make_tensor(sQ.iterator, weight_layout)
            else:
                sUnnormalizedWeights = smem.allocate_tensor(cutlass.Float32, weight_layout, 16)
            sKb = smem.allocate_tensor(cutlass.Float32, cute.make_layout(self.slot_cap), 16)
            sRow = smem.allocate_tensor(cutlass.Int32, cute.make_layout(self.slot_cap), 16)
            sMask = smem.allocate_tensor(cutlass.Int32, cute.make_layout(2), 16)

            # Gather inputs and add Q bias
            slot_eff = self._prepare_slots(mUnpack, mBias, atom, tidx, sRow, sKb, sMask)
            q_col4 = head * self.head_dim // 4
            self._stage_packed_rows(
                [(mQKV, sQ, q_col4), (mQKV, sK, q_col4 + self.d_model // 4)], sRow, slot_eff, tidx
            )
            cute.arch.cp_async_commit_group()
            self._stage_packed_rows([(mQKV, sV, q_col4 + self.d_model // 2)], sRow, slot_eff, tidx)
            cute.arch.cp_async_commit_group()
            if tidx < self.slot_cap:
                if tidx >= slot_eff:
                    sKb[tidx] = cutlass.Float32(float("-inf"))
            cute.arch.cp_async_wait_group(1)
            cute.arch.sync_threads()
            self._add_q_bias(sQ, mQKVbias, head, slot_eff, tidx)
            cute.arch.sync_threads()

            # Assign lanes and compute attention scores
            group_idx = tidx // 8
            lane_in_group = tidx % 8
            active, active_row_blocks = self._warp_rows(group_idx, slot_eff)
            score_shape = (self.rows_per_thread * self.key_slots_per_thread,)
            scores_or_weights = cute.make_rmem_tensor(score_shape, cutlass.Float32)
            scores_or_weights.fill(0.0)
            inv_weight_sum = cute.make_rmem_tensor((self.rows_per_thread,), cutlass.Float32)
            inv_weight_sum.fill(0.0)
            row_slice_buffers = [
                cute.make_rmem_tensor((4,), cutlass.Float32) for _ in range(self.rows_per_thread)
            ]
            key_feature_buffer = cute.make_rmem_tensor((4,), cutlass.Float32)
            if active:
                self._accumulate_row_dot_products(
                    sQ,
                    sK,
                    group_idx,
                    lane_in_group,
                    scores_or_weights,
                    row_slice_buffers,
                    key_feature_buffer,
                    slot_eff,
                    active_row_blocks,
                )
                # Compute unnormalized weights and reciprocal row sums.
                # Shuffles combine softmax maxima and sums across the eight lanes.
                self._softmax(
                    scores_or_weights,
                    sKb,
                    group_idx,
                    lane_in_group,
                    slot_eff,
                    scale * cutlass.Float32(LOG2E),
                    inv_weight_sum,
                )
            # Finish all Q/K reads before overwriting their storage with weights.
            if cutlass.const_expr(reuse_qk_storage):
                cute.arch.sync_threads()
            # Write each lane's weights to shared memory for the V multiplication.
            if active:
                for r in cutlass.range_constexpr(self.rows_per_thread):
                    row_slot = self._row(group_idx, r)
                    if row_slot - group_idx % 4 < slot_eff:
                        for c in cutlass.range_constexpr(self.key_slots_per_thread):
                            key_slot = lane_in_group + 8 * c
                            score_idx = r * self.key_slots_per_thread + c
                            sUnnormalizedWeights[(row_slot, key_slot)] = scores_or_weights[
                                score_idx
                            ]
            # Wait for V and make all shared weights visible to the block.
            cute.arch.cp_async_wait_group(0)
            cute.arch.sync_threads()

            # Multiply E by V. Lanes now split output columns and visit all keys.
            # Process keys in groups of four; E and V are zero past slot_eff.
            # Normalize the accumulated output afterward to avoid rounding each E / sum(E).
            o = cute.make_rmem_tensor((self.rows_per_thread * self.cols,), cutlass.Float32)
            o.fill(0.0)
            va = cute.make_rmem_tensor((self.wa,), cutlass.Float32)
            vb = cute.make_rmem_tensor((max(self.wb, 1),), cutlass.Float32)
            if active:
                for row_blocks in cutlass.range_constexpr(1, self.rows_per_thread + 1):
                    if active_row_blocks == row_blocks:
                        for tt in cutlass.range((slot_eff + 3) // 4, unroll=1):
                            for r in cutlass.range_constexpr(row_blocks):
                                row_slot = self._row(group_idx, r)
                                row_slice_buffers[r].store(
                                    _row_segment(sUnnormalizedWeights, row_slot, 4, tt).load()
                                )
                            for e in cutlass.range_constexpr(4):
                                self._load_output_columns(sV, 4 * tt + e, lane_in_group, va, vb)
                                for r in cutlass.range_constexpr(row_blocks):
                                    self._fma_row(o, r, row_slice_buffers[r][e], va, vb)
            # Normalize by the row sum, add V projection bias, and store packed output.
            self._store_rows(mO, sRow, slot_eff, group_idx, lane_in_group, head * self.head_dim,
                             o, va, vb, inv_weight_sum, mQKVbias,
                             2 * self.d_model + head * self.head_dim, True)  # fmt: skip

    class AttentionCoreGradTiled(_TiledBase):
        """``dQKV [rows, 3d]`` and per-head ``dBias`` from ``QKV`` and ``dO`` per (atom, head)."""

        @cute.jit
        def __call__(
            self,
            mQKV: cute.Tensor,
            mQKVbias: cute.Tensor,
            mDO: cute.Tensor,
            mUnpack: cute.Tensor,
            mBias: cute.Tensor,
            mPack: cute.Tensor,
            mDQKV: cute.Tensor,
            mDB: cute.Tensor,
            scale: cutlass.Float32,
            stream: CUstream,
        ) -> None:
            """Launch the attention backward kernel.

            Parameters
            ----------
            mQKV : cute.Tensor
                Packed QKV before projection bias, shape ``(rows, 3 * d_model)``.
            mQKVbias : cute.Tensor
                QKV projection bias, shape ``(3 * d_model,)``.
            mDO : cute.Tensor
                Packed gradient of the attention output, shape ``(rows, d_model)``.
            mUnpack : cute.Tensor
                Map from atom slots to packed rows, shape ``(atoms, slots)``.
            mBias : cute.Tensor
                Bias added to attention scores, shape ``(atoms, slots)``.
            mPack : cute.Tensor
                Map from packed rows to flattened atom slots, shape ``(rows,)``.
            mDQKV : cute.Tensor
                Preallocated packed QKV gradient, shape ``(rows, 3 * d_model)``.
            mDB : cute.Tensor
                Preallocated per-head attention bias gradient, shape ``(atoms, heads, slots)``.
            scale : cutlass.Float32
                Multiplier for query-key dot products.
            stream : CUstream
                CUDA stream for the kernel launch.

            Returns
            -------
            None
                Write the results to ``mDQKV`` and ``mDB``.
            """
            self._launch(
                self.kernel,
                (mQKV, mQKVbias, mDO, mUnpack, mBias, mPack, mDQKV, mDB, scale),
                mUnpack.shape[0],
                mQKV.shape[0],
                stream,
            )

        @cute.kernel
        def kernel(
            self,
            mQKV: cute.Tensor,
            mQKVbias: cute.Tensor,
            mDO: cute.Tensor,
            mUnpack: cute.Tensor,
            mBias: cute.Tensor,
            mPack: cute.Tensor,
            mDQKV: cute.Tensor,
            mDB: cute.Tensor,
            scale: cutlass.Float32,
        ) -> None:
            """Compute gradients for one atom and head, or zero unused packed rows.

            Parameters
            ----------
            mQKV : cute.Tensor
                Packed QKV before projection bias, shape ``(rows, 3 * d_model)``.
            mQKVbias : cute.Tensor
                QKV projection bias, shape ``(3 * d_model,)``.
            mDO : cute.Tensor
                Packed gradient of the attention output, shape ``(rows, d_model)``.
            mUnpack : cute.Tensor
                Map from atom slots to packed rows, shape ``(atoms, slots)``.
            mBias : cute.Tensor
                Bias added to attention scores, shape ``(atoms, slots)``.
            mPack : cute.Tensor
                Map from packed rows to flattened atom slots, shape ``(rows,)``.
            mDQKV : cute.Tensor
                Preallocated packed QKV gradient, shape ``(rows, 3 * d_model)``.
            mDB : cute.Tensor
                Preallocated per-head attention bias gradient, shape ``(atoms, heads, slots)``.
            scale : cutlass.Float32
                Multiplier for query-key dot products.

            Returns
            -------
            None
                Write the results to ``mDQKV`` and ``mDB``.
            """
            tidx, _, _ = cute.arch.thread_idx()
            bidx, _, _ = cute.arch.block_idx()
            work = mUnpack.shape[0] * HEADS
            if bidx >= work:
                zero_slack_rows(mUnpack, mPack, mDQKV, bidx - work, tidx, self.threads,
                                3 * self.d_model)  # fmt: skip
            else:
                self._compute_attention_grad(mQKV, mQKVbias, mDO, mUnpack, mBias, mDQKV, mDB,
                                                  scale, bidx // HEADS, bidx % HEADS, tidx)  # fmt: skip

        @cute.jit
        def _compute_attention_grad(self, mQKV, mQKVbias, mDO, mUnpack, mBias, mDQKV, mDB,
                                         scale, atom, head, tidx):  # fmt: skip
            """Compute tiled FP32 attention gradients for one atom and head.

            Parameters
            ----------
            mQKV : cute.Tensor
                Packed Q, K, and V before projection bias, shape ``(rows, 3 * d_model)``.
            mQKVbias : cute.Tensor
                QKV projection bias, shape ``(3 * d_model,)``.
            mDO : cute.Tensor
                Packed gradient of the attention output, shape ``(rows, d_model)``.
            mUnpack : cute.Tensor
                Map from atom slots to packed rows, shape ``(atoms, slots)``.
            mBias : cute.Tensor
                Bias added to attention scores by key slot, shape ``(atoms, slots)``.
            mDQKV : cute.Tensor
                Preallocated packed QKV gradient, shape ``(rows, 3 * d_model)``.
                This block writes the Q, K, and V columns for ``head`` in the
                occupied rows for ``atom``.
            mDB : cute.Tensor
                Preallocated attention bias gradient, shape ``(atoms, heads, slots)``.
                This block writes the per-slot gradients for ``(atom, head)``.
            scale : cutlass.Float32
                Multiplier for query-key dot products.
            atom : cutlass.Int32
                Atom index assigned to this thread block.
            head : cutlass.Int32
                Attention head index assigned to this thread block.
            tidx : cutlass.Int32
                Thread index within the block.
            """
            rows_per_thread, key_slots_per_thread = self.rows_per_thread, self.key_slots_per_thread
            smem = SmemAllocator()
            sQ, sK, sV, sG = self._allocate_shared_tiles(smem, 4)  # sG: dO
            ts = _odd_vectors(self.slot_cap, 4)
            t_layout = cute.make_layout((self.slot_cap, ts), stride=(ts, 1))
            # P^T reuses the V tile once dP is in registers.
            reuse_v_storage = ts <= self.xs
            if cutlass.const_expr(reuse_v_storage):
                sAttentionWeightsT = cute.make_tensor(sV.iterator, t_layout)
            else:
                sAttentionWeightsT = smem.allocate_tensor(cutlass.Float32, t_layout, 16)
            sDT = smem.allocate_tensor(cutlass.Float32, t_layout, 16)
            sKb = smem.allocate_tensor(cutlass.Float32, cute.make_layout(self.slot_cap), 16)
            sRow = smem.allocate_tensor(cutlass.Int32, cute.make_layout(self.slot_cap), 16)
            sMask = smem.allocate_tensor(cutlass.Int32, cute.make_layout(2), 16)

            slots = mUnpack.shape[1]
            slot_eff = self._prepare_slots(mUnpack, mBias, atom, tidx, sRow, sKb, sMask)
            q_col4 = head * self.head_dim // 4
            self._stage_packed_rows(
                [(mQKV, sQ, q_col4), (mQKV, sK, q_col4 + self.d_model // 4)], sRow, slot_eff, tidx
            )
            cute.arch.cp_async_commit_group()
            self._stage_packed_rows(
                [(mQKV, sV, q_col4 + self.d_model // 2), (mDO, sG, q_col4)], sRow, slot_eff, tidx
            )
            cute.arch.cp_async_commit_group()
            if tidx < self.slot_cap:
                if tidx >= slot_eff:
                    sKb[tidx] = cutlass.Float32(float("-inf"))
            cute.arch.cp_async_wait_group(1)
            cute.arch.sync_threads()
            self._add_q_bias(sQ, mQKVbias, head, slot_eff, tidx)
            cute.arch.sync_threads()

            # Scores: P and dS for queries row(group_idx, r), keys lane_in_group + 8 c
            group_idx = tidx // 8
            lane_in_group = tidx % 8
            active, active_row_blocks = self._warp_rows(group_idx, slot_eff)
            score_shape = (rows_per_thread * key_slots_per_thread,)
            scores_or_weights = cute.make_rmem_tensor(score_shape, cutlass.Float32)
            scores_or_weights.fill(0.0)
            dp = cute.make_rmem_tensor(score_shape, cutlass.Float32)
            dp.fill(0.0)
            row_slice_buffers = [
                cute.make_rmem_tensor((4,), cutlass.Float32) for _ in range(rows_per_thread)
            ]
            key_feature_buffer = cute.make_rmem_tensor((4,), cutlass.Float32)
            if active:
                self._accumulate_row_dot_products(
                    sQ,
                    sK,
                    group_idx,
                    lane_in_group,
                    scores_or_weights,
                    row_slice_buffers,
                    key_feature_buffer,
                    slot_eff,
                    active_row_blocks,
                )
                self._softmax(
                    scores_or_weights,
                    sKb,
                    group_idx,
                    lane_in_group,
                    slot_eff,
                    scale * cutlass.Float32(LOG2E),
                )
            cute.arch.cp_async_wait_group(0)
            cute.arch.sync_threads()
            if active:
                self._accumulate_row_dot_products(
                    sG,
                    sV,
                    group_idx,
                    lane_in_group,
                    dp,
                    row_slice_buffers,
                    key_feature_buffer,
                    slot_eff,
                    active_row_blocks,
                )
            if cutlass.const_expr(reuse_v_storage):
                cute.arch.sync_threads()
            if active:
                for r in cutlass.range_constexpr(rows_per_thread):
                    s = self._row(group_idx, r)
                    if s - group_idx % 4 < slot_eff:
                        dsum = cutlass.Float32(0.0)
                        for c in cutlass.range_constexpr(key_slots_per_thread):
                            score_idx = r * key_slots_per_thread + c
                            dsum = dsum + scores_or_weights[score_idx] * dp[score_idx]
                        dsum = self._row_reduce(dsum, "sum")
                        for c in cutlass.range_constexpr(key_slots_per_thread):
                            if 8 * c < slot_eff:
                                t = lane_in_group + 8 * c
                                score_idx = r * key_slots_per_thread + c
                                attention_weight = scores_or_weights[score_idx]
                                sAttentionWeightsT[(t, s)] = attention_weight
                                sDT[(t, s)] = attention_weight * (dp[score_idx] - dsum)
            cute.arch.sync_threads()

            cols = self.cols
            acc = cute.make_rmem_tensor((rows_per_thread * cols,), cutlass.Float32)
            acc.fill(0.0)
            va = cute.make_rmem_tensor((self.wa,), cutlass.Float32)
            vb = cute.make_rmem_tensor((max(self.wb, 1),), cutlass.Float32)
            # Query gradient dQ = scale dS K
            # Each group reads contiguous queries with one vector load of dS^T per key.
            # Each warp owns the same rows as in the score tile.
            sv = cute.make_rmem_tensor((rows_per_thread,), cutlass.Float32)
            for t in cutlass.range(cutlass.select_(active, slot_eff, 0), unroll=2):
                sv.store(_row_segment(sDT, t, rows_per_thread, group_idx).load())
                self._load_output_columns(sK, t, lane_in_group, va, vb)
                for r in cutlass.range_constexpr(rows_per_thread):
                    self._fma_row(acc, r, sv[r], va, vb)
            for r in cutlass.range_constexpr(rows_per_thread):
                s = rows_per_thread * group_idx + r
                if s < slot_eff:
                    u = sRow[s]
                    if u >= 0:
                        self._store_output_columns(mDQKV, u, head * self.head_dim, lane_in_group,
                                                   acc, r, va, vb, scale, None, 0)  # fmt: skip

            # Gradients dK = scale dS^T Q, dV = P^T dO, and dBias = sum_s dS
            # Key rows are indexed by row(group_idx, r).
            db = cute.make_rmem_tensor((rows_per_thread,), cutlass.Float32)
            db.fill(0.0)
            acc.fill(0.0)
            acc2 = cute.make_rmem_tensor((rows_per_thread * cols,), cutlass.Float32)
            acc2.fill(0.0)
            value_grad_row_slices = [
                cute.make_rmem_tensor((4,), cutlass.Float32) for _ in range(rows_per_thread)
            ]
            va2 = cute.make_rmem_tensor((self.wa,), cutlass.Float32)
            vb2 = cute.make_rmem_tensor((max(self.wb, 1),), cutlass.Float32)
            passes = [
                (sDT, sQ, acc, row_slice_buffers, va, vb),
                (sAttentionWeightsT, sG, acc2, value_grad_row_slices, va2, vb2),
            ]
            if active:
                for row_blocks in cutlass.range_constexpr(1, rows_per_thread + 1):
                    if active_row_blocks == row_blocks:
                        for ss in cutlass.range((slot_eff + 3) // 4, unroll=1):
                            for sT, _, _, row_values, _, _ in passes:
                                for r in cutlass.range_constexpr(row_blocks):
                                    row_values[r].store(
                                        _row_segment(sT, self._row(group_idx, r), 4, ss).load()
                                    )
                            for e in cutlass.range_constexpr(4):
                                for n, grad_pass in enumerate(passes):
                                    _, sX, grad_acc, row_values, left, right = grad_pass
                                    self._load_output_columns(
                                        sX, 4 * ss + e, lane_in_group, left, right
                                    )
                                    for r in cutlass.range_constexpr(row_blocks):
                                        x = row_values[r][e]
                                        if cutlass.const_expr(n == 0):
                                            db[r] = db[r] + x
                                        self._fma_row(grad_acc, r, x, left, right)
            self._store_rows(mDQKV, sRow, slot_eff, group_idx, lane_in_group,
                             self.d_model + head * self.head_dim,
                             acc, va, vb, scale, None, 0)  # fmt: skip
            self._store_rows(mDQKV, sRow, slot_eff, group_idx, lane_in_group,
                             2 * self.d_model + head * self.head_dim,
                             acc2, va, vb, cutlass.Float32(1.0), None, 0)  # fmt: skip
            if lane_in_group == 0:
                for r in cutlass.range_constexpr(rows_per_thread):
                    t = self._row(group_idx, r)
                    if t < slots:
                        mDB[(atom, head, t)] = cutlass.select_(
                            t < slot_eff, db[r], cutlass.Float32(0.0)
                        )
