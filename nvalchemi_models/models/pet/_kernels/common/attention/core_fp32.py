# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# CuTe kernel shape and configuration assertions.
# ruff: noqa: S101

"""Compute per-atom attention with FP32 fused multiply-adds on CUDA cores.

Each query row is shared by two adjacent lanes. Both lanes loop over every key
slot, each computing half of the head dimension. A shuffle adds their partial
dot products to form each complete score. With 64 key slots, both lanes handle
all 64 keys. Each lane then computes the same softmax statistics and its own
half of the output features. In contrast, core_fp32_tiled.py uses eight lanes
to split the keys, with each lane computing full dot products for its keys.

This is the FP32 path on SM80 and SM120 and the fallback on SM90.

- One thread block (CTA) per ``(atom, head)`` reads packed QKV and writes packed output.
- Each atom has up to 64 slots. Padding keys get negative-infinity logits, and
  warps beyond the last real slot skip the attention math.

Forward pass::

    Packed QKV -> Q in registers and K, V in shared memory
               -> scores and online softmax in chunks of 8
               -> normalize the weighted sum of V and write packed output

Backward pass::

    Per query: recompute softmax weights P and score gradients dS -> write dQ
               and save P and dS in shared memory
    Per key:   read P and dS across queries -> write dK, dV, and dBias

Extra blocks zero unused packed rows.
"""

from __future__ import annotations

ZERO_ROWS = 64  # buffer rows per slack-zeroing CTA
CHUNK = 8  # keys per online-softmax step
LOG2E = 1.4426950408889634
HEADS = 8

try:
    import cutlass
    import cutlass.cute as cute
    from cuda.bindings.driver import CUstream
    from cutlass.memory import SmemAllocator
except Exception as exc:  # pragma: no cover - optional GPU dependency
    CUTE_AVAILABLE = False
    IMPORT_ERROR: Exception | None = exc
else:
    CUTE_AVAILABLE = True
    IMPORT_ERROR = None


def slot_pad(slots: int) -> int:
    """Round the reserved slot count up to a multiple of 16.

    Parameters
    ----------
    slots : int
        Slots reserved per atom, including the central atom.

    Returns
    -------
    int
        Padded capacity, with a minimum of 16 slots.
    """
    return max(16, (slots + 15) // 16 * 16)


if CUTE_AVAILABLE:

    def _row_segment(t2d, row, tile: int, index):
        """Return a view of ``tile`` columns in the given row.

        ``index`` counts segments of width ``tile`` from the start of the row.
        For example, ``tile=4`` and ``index=2`` select columns 8 through 11.
        """
        return cute.local_tile(t2d[(row, None)], (tile,), (index,))

    @cute.jit
    def zero_slack_rows(mUnpack, mPack, mOut, block, tidx, threads: cutlass.Constexpr,
                        width: cutlass.Constexpr):  # fmt: skip
        """Zero unused packed rows assigned to this thread block.

        Parameters
        ----------
        mUnpack : cute.Tensor
            Map from atom slots to packed rows, shape ``(atoms, slots)``.
        mPack : cute.Tensor
            Map from packed rows to flattened atom slots, shape ``(rows,)``.
        mOut : cute.Tensor
            Packed output buffer to update.
        block : int
            Block index within the blocks assigned to zeroing.
        tidx : int
            Thread index within the block.
        threads : int
            Number of threads in the block.
        width : int
            Number of output columns to zero per unused row.

        Returns
        -------
        None
            Unused rows are zeroed in ``mOut`` in place.
        """
        atoms = mUnpack.shape[0]
        slots = mUnpack.shape[1]
        rows = mOut.shape[0]
        warps = threads // 32
        warp = tidx // 32
        lane = tidx % 32
        zero = cutlass.Float32(0.0)
        # Round up: the CTA has 2 * slot_pad threads, so warps need not divide ZERO_ROWS
        # (3 warps at slot_pad 48), and a floor count would skip each block's last row.
        for i in cutlass.range((ZERO_ROWS + warps - 1) // warps, unroll=1):
            offset = i * warps + warp
            r = atoms + block * ZERO_ROWS + offset
            if offset < ZERO_ROWS and r < rows:
                flat = cutlass.Int32(mPack[r])
                a = flat // slots
                s = flat - a * slots
                if cutlass.Int32(mUnpack[(a, s)]) != r:
                    for c in cutlass.range_constexpr(width // 32):
                        mOut[(r, lane + 32 * c)] = zero

    @cute.jit
    def _slot_tables(mUnpack, mBias, atom, tidx, sRow, sKb, sMask, log2e,
                     threads: cutlass.Constexpr):  # fmt: skip
        """Build the packed-row map, masked biases, and masks of occupied slots.

        Padding gets row index ``-1`` and bias ``-inf``. Real biases are converted
        for the base-2 softmax. Thread ``t < 64`` handles slot ``t``. The caller
        synchronizes before reading the tables.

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
        log2e : cutlass.Float32
            Multiplier that converts score biases for the base-2 softmax.
        threads : int
            Number of threads in the block, known at compile time.
        """
        atoms = mUnpack.shape[0]
        slots = mUnpack.shape[1]
        cap = cute.size(sRow)
        neg_inf = cutlass.Float32(float("-inf"))
        if tidx < 64:
            t = tidx
            u = cutlass.Int32(mUnpack[(atom, cutlass.min(t, slots - 1))])
            real = (t < slots) & ((t == 0) | (u >= atoms))
            if t < cap:
                sRow[t] = cutlass.select_(real, u, cutlass.Int32(-1))
                b = mBias[(atom, cutlass.min(t, slots - 1))]
                sKb[t] = cutlass.select_(real, b * log2e, neg_inf)
            ballot = cute.arch.vote_ballot_sync(real)
            if tidx % 32 == 0:
                sMask[tidx // 32] = ballot
                if cutlass.const_expr(threads == 32):
                    sMask[1] = cutlass.Int32(0)

    @cute.jit
    def _last_real(sMask):
        """Return one past the last occupied slot from the two slot masks."""
        n_hi = cutlass.Int32(32) - cutlass.Int32(cute.arch.clz(sMask[1]))
        n_lo = cutlass.Int32(32) - cutlass.Int32(cute.arch.clz(sMask[0]))
        return cutlass.select_(n_hi > 0, n_hi + 32, n_lo)

    @cute.jit
    def _stage_kv(mQKV, sX, sRow, n_rows, k_col4, v_col4, tidx, head_dim: cutlass.Constexpr,
                  threads: cutlass.Constexpr):  # fmt: skip
        """Copy raw K and V rows to shared memory with ``cp.async``.

        Padding slots (``row == -1``) get zeros. 16-byte copies, consecutive threads
        on consecutive vectors of a row. The caller commits and waits.

        Parameters
        ----------
        mQKV : cute.Tensor
            Packed Q, K, and V before projection bias, shape ``(rows, 3 * d_model)``.
        sX : cute.Tensor
            Shared-memory destination with one row per reserved slot. Each row
            holds ``head_dim`` key values followed by ``head_dim`` value entries.
        sRow : cute.Tensor
            Packed row index for each reserved slot, or ``-1`` for padding.
        n_rows : cutlass.Int32
            Number of slots to stage, starting at slot zero and including padding.
        k_col4 : cutlass.Int32
            Start of this head's key columns in ``mQKV``, in groups of four columns.
        v_col4 : cutlass.Int32
            Start of this head's value columns in ``mQKV``, in groups of four columns.
        tidx : cutlass.Int32
            Thread index within the block.
        head_dim : int
            Number of features per attention head, known at compile time.
        threads : int
            Number of threads in the block, known at compile time.
        """
        f4 = 2 * head_dim // 4
        cap = cute.size(sRow)
        atom = cute.make_copy_atom(
            cute.nvgpu.cpasync.CopyG2SOp(cache_mode=cute.nvgpu.LoadCacheMode.GLOBAL),
            cutlass.Float32,
            num_bits_per_copy=128,
        )
        zero4 = cute.make_rmem_tensor((4,), cutlass.Float32)
        zero4.fill(0.0)
        for it in cutlass.range_constexpr((cap * f4 + threads - 1) // threads):
            idx = it * threads + tidx
            t = idx // f4
            c = idx - t * f4
            if t < n_rows:
                u = sRow[t]
                dst = _row_segment(sX, t, 4, c)
                if u >= 0:
                    col = cutlass.select_(c < head_dim // 4, k_col4 + c, v_col4 + c - head_dim // 4)
                    cute.copy(atom, _row_segment(mQKV, u, 4, col), dst)
                else:
                    dst.store(zero4.load())

    @cute.jit
    def _load_head_half(mSrc, mQKVbias, u, tile_index, dst, with_bias: cutlass.Constexpr):
        """Load half of a head into registers, or fill the destination with zeros for padding.

        Parameters
        ----------
        mSrc : cute.Tensor
            Packed source rows, such as QKV or attention output gradients.
        mQKVbias : cute.Tensor
            Packed query, key, and value projection biases. Read only when
            ``with_bias`` is true.
        u : cutlass.Int32
            Packed row index. A negative index marks a padding slot.
        tile_index : cutlass.Int32
            Zero-based segment index in the source row and, when enabled, the
            bias vector. Each segment contains ``cute.size(dst)`` elements.
        dst : cute.Tensor
            Register tensor that receives the half-head vector.
        with_bias : bool
            Compile-time flag that adds the matching projection bias segment.
        """
        if u >= 0:
            v = _row_segment(mSrc, u, cute.size(dst), tile_index).load()
            if cutlass.const_expr(with_bias):
                v = v + cute.local_tile(mQKVbias, (cute.size(dst),), (tile_index,)).load()
            dst.store(v)
        else:
            dst.fill(0.0)

    @cute.jit
    def _dot(a, b, init):
        """``init + sum_i a[i] b[i]`` with two interleaved chains."""
        n = cute.size(a)
        acc0 = init
        acc1 = cutlass.Float32(0.0)
        for i in cutlass.range_constexpr(n // 2):
            acc0 = acc0 + a[2 * i] * b[2 * i]
            acc1 = acc1 + a[2 * i + 1] * b[2 * i + 1]
        return acc0 + acc1

    class _CoreBase:
        """Set up the thread layout shared by the FP32 forward and backward kernels.

        Each block uses two threads per slot. The shared-memory buffer holds two
        head vectors per slot, so its row stride is ``2 * head_dim`` FP32 elements.

        Parameters
        ----------
        d_model : int
            Total feature width across all attention heads. Must equal
            ``HEADS * head_dim``.
        head_dim : int
            Number of features per head. Must be a multiple of eight.
        slot_cap : int
            Slot count per atom, including the central atom, rounded up to 16,
            32, 48, or 64. This sets the shared-memory row count and the number
            of threads per block.
        """

        def __init__(self, d_model: int, head_dim: int, slot_cap: int) -> None:
            assert head_dim % 8 == 0 and d_model == HEADS * head_dim
            self.d_model = d_model
            self.head_dim = head_dim
            self.half_head_dim = head_dim // 2
            self.slot_cap = slot_cap
            self.threads = 2 * slot_cap
            self.x_stride = 2 * head_dim

        def _load_bias_half(self, mQKVbias, part: int, head, j, dst):
            """``dst = b_qkv`` half ``j`` of ``part`` (0 q, 1 k, 2 v) for ``head``."""
            dst.store(
                cute.local_tile(mQKVbias, (self.half_head_dim,), (16 * part + 2 * head + j,)).load()
            )

    class AttentionCoreForwardMma(_CoreBase):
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
            atoms = mUnpack.shape[0]
            rows = mQKV.shape[0]
            grid = atoms * HEADS + cute.ceil_div(rows - atoms, ZERO_ROWS)
            self.kernel(mQKV, mQKVbias, mUnpack, mBias, mPack, mO, scale).launch(
                grid=[grid, 1, 1], block=[self.threads, 1, 1], stream=stream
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
            """Compute FP32 attention for one atom and head and write packed output.

            One thread block follows this data flow::

                Packed QKV -> gather by slot
                    Q -> registers, add Q projection bias
                    K, V -> shared memory

                Q and K -> FP32 dot products -> scaled logits with bias
                    -> online softmax and weighted sum of V
                    -> divide by the softmax row sum, add V projection bias
                    -> packed output

            Two threads share each query row. Each handles half of the head
            dimension, and a warp shuffle combines their partial dot products.
            Each partial dot product starts with that thread's contribution from
            the K projection bias. Padding keys get negative-infinity logits.

            The online softmax processes eight keys at a time. For each chunk,
            the threads rescale the running row sum and weighted output to the
            updated row maximum before adding the new contributions. They write
            the normalized output directly to the query's packed row.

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
            sKV = smem.allocate_tensor(
                cutlass.Float32,
                cute.make_layout((self.slot_cap, self.x_stride), stride=(self.x_stride, 1)),
                16,
            )  # holds K and V side by side
            sKb = smem.allocate_tensor(cutlass.Float32, cute.make_layout(self.slot_cap), 16)
            sRow = smem.allocate_tensor(cutlass.Int32, cute.make_layout(self.slot_cap), 16)
            sMask = smem.allocate_tensor(cutlass.Int32, cute.make_layout(2), 16)

            log2e = cutlass.Float32(LOG2E)
            scale_log2 = scale * log2e
            neg_inf = cutlass.Float32(float("-inf"))
            _slot_tables(mUnpack, mBias, atom, tidx, sRow, sKb, sMask, log2e, self.threads)
            cute.arch.sync_threads()
            slot_eff = _last_real(sMask)
            n_keys = (slot_eff + CHUNK - 1) // CHUNK * CHUNK
            k_col4 = (self.d_model + head * self.head_dim) // 4
            _stage_kv(mQKV, sKV, sRow, n_keys, k_col4, k_col4 + self.d_model // 4,
                      tidx, self.head_dim, self.threads)  # fmt: skip
            cute.arch.cp_async_commit_group()
            # Keys past slot_eff (up to the chunk end) read zero rows and a -inf logit.
            if tidx < self.slot_cap:
                if tidx >= slot_eff:
                    sKb[tidx] = neg_inf

            # Pair adjacent threads on each query row, one per half of head dimension.
            r = tidx // 2
            j = tidx % 2
            warp = tidx // 32
            q = cute.make_rmem_tensor((self.half_head_dim,), cutlass.Float32)
            o = cute.make_rmem_tensor((self.half_head_dim,), cutlass.Float32)
            k_half_buffer = cute.make_rmem_tensor((self.half_head_dim,), cutlass.Float32)
            v_half_buffer = cute.make_rmem_tensor((self.half_head_dim,), cutlass.Float32)
            u = sRow[r]

            # Skip query work when the warp starts past the last occupied slot.
            active = warp * 16 < slot_eff
            qbk = cutlass.Float32(0.0)
            if active:
                # Load the query half with its projection bias (q = x @ W_q + b_q).
                _load_head_half(mQKV, mQKVbias, u, head * 2 + j, q, True)
                # Precompute this thread's share of q @ b_k once for all key scores.
                self._load_bias_half(mQKVbias, 1, head, j, k_half_buffer)
                qbk = _dot(q, k_half_buffer, cutlass.Float32(0.0))
            cute.arch.cp_async_wait_group(0)
            cute.arch.sync_threads()
            if active:
                o.fill(0.0)
                running_max = neg_inf
                weight_sum = cutlass.Float32(0.0)
                for c in cutlass.range(n_keys // CHUNK, unroll=1):
                    t0 = c * CHUNK
                    chunk_scores = [cutlass.Float32(0.0)] * CHUNK
                    for k in cutlass.range_constexpr(CHUNK):
                        k_half_buffer.store(_row_segment(sKV, t0 + k, self.half_head_dim, j).load())
                        a = _dot(q, k_half_buffer, qbk)
                        # Fetch the adjacent partner lane (e.g., lane 0 reads lane 1, lane 1
                        # reads lane 0) so both threads add the two halves.
                        a = a + cute.arch.shuffle_sync_bfly(a, offset=1)
                        chunk_scores[k] = a * scale_log2 + sKb[t0 + k]
                    chunk_max = chunk_scores[0]
                    for k in cutlass.range_constexpr(1, CHUNK):
                        chunk_max = cute.arch.fmax(chunk_max, chunk_scores[k])
                    updated_max = cute.arch.fmax(running_max, chunk_max)
                    # Shift by the max to prevent overflow in exp2.
                    # Use zero when all scores so far are -inf to avoid -inf - (-inf).
                    softmax_shift = cutlass.select_(
                        updated_max == neg_inf, cutlass.Float32(0.0), updated_max
                    )
                    alpha = cute.math.exp2(running_max - softmax_shift, fastmath=True)
                    weight_sum = weight_sum * alpha
                    for i in cutlass.range_constexpr(self.half_head_dim):
                        o[i] = o[i] * alpha
                    for k in cutlass.range_constexpr(CHUNK):
                        unnormalized_weight = cute.math.exp2(
                            chunk_scores[k] - softmax_shift, fastmath=True
                        )
                        weight_sum = weight_sum + unnormalized_weight
                        v_half_buffer.store(
                            _row_segment(sKV, t0 + k, self.half_head_dim, 2 + j).load()
                        )
                        for i in cutlass.range_constexpr(self.half_head_dim):
                            o[i] = o[i] + unnormalized_weight * v_half_buffer[i]
                    running_max = updated_max
                if u >= 0:  # when query slot has a real row in the packed buffer
                    self._load_bias_half(mQKVbias, 2, head, j, v_half_buffer)
                    inv = cutlass.Float32(1.0) / weight_sum
                    for i in cutlass.range_constexpr(self.half_head_dim):
                        o[i] = o[i] * inv + v_half_buffer[i]
                    _row_segment(mO, u, self.half_head_dim, head * 2 + j).store(o.load())

    class AttentionCoreGradMma(_CoreBase):
        """``dQKV [rows, 3d]`` and per-head ``dBias`` from ``QKV`` and ``dO``; CTA = (atom, head)."""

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
            atoms = mUnpack.shape[0]
            rows = mQKV.shape[0]
            grid = atoms * HEADS + cute.ceil_div(rows - atoms, ZERO_ROWS)
            self.kernel(mQKV, mQKVbias, mDO, mUnpack, mBias, mPack, mDQKV, mDB, scale).launch(
                grid=[grid, 1, 1], block=[self.threads, 1, 1], stream=stream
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
            """Compute packed QKV and attention bias gradients for one atom and head.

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
            smem = SmemAllocator()
            # [K | V] rows in the query-major phase, then [Q | dO] in the key-major one.
            sX = smem.allocate_tensor(
                cutlass.Float32,
                cute.make_layout((self.slot_cap, self.x_stride), stride=(self.x_stride, 1)),
                16,
            )
            # Scratch [key][query]: logits, then P; dP, then dS.
            scratch = cute.make_layout(
                (self.slot_cap, self.slot_cap), stride=(self.slot_cap + 1, 1)
            )
            sScoresOrWeights = smem.allocate_tensor(cutlass.Float32, scratch, 16)
            sD = smem.allocate_tensor(cutlass.Float32, scratch, 16)
            sKb = smem.allocate_tensor(cutlass.Float32, cute.make_layout(self.slot_cap), 16)
            sRow = smem.allocate_tensor(cutlass.Int32, cute.make_layout(self.slot_cap), 16)
            sMask = smem.allocate_tensor(cutlass.Int32, cute.make_layout(2), 16)

            log2e = cutlass.Float32(LOG2E)
            scale_log2 = scale * log2e
            neg_inf = cutlass.Float32(float("-inf"))
            slots = mUnpack.shape[1]
            _slot_tables(mUnpack, mBias, atom, tidx, sRow, sKb, sMask, log2e, self.threads)
            cute.arch.sync_threads()
            slot_eff = _last_real(sMask)
            n_keys = (slot_eff + CHUNK - 1) // CHUNK * CHUNK
            k_col4 = (self.d_model + head * self.head_dim) // 4
            _stage_kv(mQKV, sX, sRow, n_keys, k_col4, k_col4 + self.d_model // 4,
                      tidx, self.head_dim, self.threads)  # fmt: skip
            cute.arch.cp_async_commit_group()
            if tidx < self.slot_cap:
                if tidx >= slot_eff:
                    sKb[tidx] = neg_inf

            r = tidx // 2
            j = tidx % 2
            warp = tidx // 32
            q = cute.make_rmem_tensor((self.half_head_dim,), cutlass.Float32)
            g = cute.make_rmem_tensor((self.half_head_dim,), cutlass.Float32)  # dO
            acc0 = cute.make_rmem_tensor((self.half_head_dim,), cutlass.Float32)  # dQ, then dK
            acc1 = cute.make_rmem_tensor((self.half_head_dim,), cutlass.Float32)  # dV
            k_half_buffer = cute.make_rmem_tensor((self.half_head_dim,), cutlass.Float32)
            v_half_buffer = cute.make_rmem_tensor((self.half_head_dim,), cutlass.Float32)
            u = sRow[r]
            active = warp * 16 < slot_eff
            qbk = cutlass.Float32(0.0)
            gbv = cutlass.Float32(0.0)
            if active:
                _load_head_half(mQKV, mQKVbias, u, head * 2 + j, q, True)
                _load_head_half(mDO, mQKVbias, u, head * 2 + j, g, False)
                # Reuse the bias contributions to the score and dP across all keys.
                self._load_bias_half(mQKVbias, 1, head, j, k_half_buffer)
                self._load_bias_half(mQKVbias, 2, head, j, v_half_buffer)
                qbk = _dot(q, k_half_buffer, cutlass.Float32(0.0))
                gbv = _dot(g, v_half_buffer, cutlass.Float32(0.0))
            cute.arch.cp_async_wait_group(0)
            cute.arch.sync_threads()

            # Query-major phase: thread (s = r, half j)
            if active:
                s = r
                running_max = neg_inf
                weight_sum = cutlass.Float32(0.0)
                # Logits (j = 0 stores) and dP (j = 1 stores) of every key.
                for c in cutlass.range(n_keys // CHUNK, unroll=1):
                    t0 = c * CHUNK
                    chunk_scores = [cutlass.Float32(0.0)] * CHUNK
                    for k in cutlass.range_constexpr(CHUNK):
                        t = t0 + k
                        k_half_buffer.store(_row_segment(sX, t, self.half_head_dim, j).load())
                        v_half_buffer.store(_row_segment(sX, t, self.half_head_dim, 2 + j).load())
                        a = _dot(q, k_half_buffer, qbk)
                        b = _dot(g, v_half_buffer, gbv)
                        a = a + cute.arch.shuffle_sync_bfly(a, offset=1)
                        b = b + cute.arch.shuffle_sync_bfly(b, offset=1)
                        chunk_scores[k] = a * scale_log2 + sKb[t]
                        if j == 0:
                            sScoresOrWeights[(t, s)] = chunk_scores[k]
                        else:
                            sD[(t, s)] = b
                    chunk_max = chunk_scores[0]
                    for k in cutlass.range_constexpr(1, CHUNK):
                        chunk_max = cute.arch.fmax(chunk_max, chunk_scores[k])
                    updated_max = cute.arch.fmax(running_max, chunk_max)
                    softmax_shift = cutlass.select_(
                        updated_max == neg_inf, cutlass.Float32(0.0), updated_max
                    )
                    weight_sum = weight_sum * cute.math.exp2(
                        running_max - softmax_shift, fastmath=True
                    )
                    for k in cutlass.range_constexpr(CHUNK):
                        unnormalized_weight = cute.math.exp2(
                            chunk_scores[k] - softmax_shift, fastmath=True
                        )
                        weight_sum = weight_sum + unnormalized_weight
                    running_max = updated_max
                softmax_shift = cutlass.select_(
                    running_max == neg_inf, cutlass.Float32(0.0), running_max
                )
                log_sum_exp = softmax_shift + cute.math.log2(weight_sum, fastmath=False)
                cute.arch.sync_warp()
                # P and D = sum_t P dP over this thread's key parity.
                dsum = cutlass.Float32(0.0)
                for c in cutlass.range(n_keys // 2, unroll=4):
                    t = 2 * c + j
                    attention_weight = cute.math.exp2(
                        sScoresOrWeights[(t, s)] - log_sum_exp, fastmath=True
                    )
                    sScoresOrWeights[(t, s)] = attention_weight
                    dsum = dsum + attention_weight * sD[(t, s)]
                dsum = dsum + cute.arch.shuffle_sync_bfly(dsum, offset=1)
                # dS = P (dP - D) (own parity, swapped with the partner);
                # dQ = scale dS (K + b_k) = scale (dS K + (sum_t dS) b_k).
                acc0.fill(0.0)
                ds_total = cutlass.Float32(0.0)
                for c in cutlass.range(n_keys // 2, unroll=2):
                    t = 2 * c + j
                    ds = sScoresOrWeights[(t, s)] * (sD[(t, s)] - dsum)
                    sD[(t, s)] = ds
                    other = cute.arch.shuffle_sync_bfly(ds, offset=1)
                    d_even = cutlass.select_(j == 0, ds, other)
                    d_odd = cutlass.select_(j == 0, other, ds)
                    ds_total = ds_total + ds + other
                    k_half_buffer.store(_row_segment(sX, 2 * c, self.half_head_dim, j).load())
                    for i in cutlass.range_constexpr(self.half_head_dim):
                        acc0[i] = acc0[i] + d_even * k_half_buffer[i]
                    k_half_buffer.store(_row_segment(sX, 2 * c + 1, self.half_head_dim, j).load())
                    for i in cutlass.range_constexpr(self.half_head_dim):
                        acc0[i] = acc0[i] + d_odd * k_half_buffer[i]
                if u >= 0:
                    self._load_bias_half(mQKVbias, 1, head, j, k_half_buffer)
                    for i in cutlass.range_constexpr(self.half_head_dim):
                        acc0[i] = (acc0[i] + ds_total * k_half_buffer[i]) * scale
                    _row_segment(mDQKV, u, self.half_head_dim, head * 2 + j).store(acc0.load())
            cute.arch.sync_threads()
            # Publish this row's Q (with bias) and dO halves (zeros for padding rows).
            if active:
                _row_segment(sX, r, self.half_head_dim, j).store(q.load())
                _row_segment(sX, r, self.half_head_dim, 2 + j).store(g.load())
            cute.arch.sync_threads()

            # Key-major phase: thread (t = r, half j)
            db = cutlass.Float32(0.0)
            if active:
                t = r
                acc0.fill(0.0)
                acc1.fill(0.0)
                for s in cutlass.range(slot_eff, unroll=2):
                    attention_weight = sScoresOrWeights[(t, s)]
                    ds = sD[(t, s)]
                    db = db + ds
                    k_half_buffer.store(_row_segment(sX, s, self.half_head_dim, j).load())
                    v_half_buffer.store(_row_segment(sX, s, self.half_head_dim, 2 + j).load())
                    for i in cutlass.range_constexpr(self.half_head_dim):
                        acc0[i] = acc0[i] + ds * k_half_buffer[i]
                        acc1[i] = acc1[i] + attention_weight * v_half_buffer[i]
                if u >= 0:
                    for i in cutlass.range_constexpr(self.half_head_dim):
                        acc0[i] = acc0[i] * scale
                    _row_segment(mDQKV, u, self.half_head_dim, 16 + head * 2 + j).store(acc0.load())
                    _row_segment(mDQKV, u, self.half_head_dim, 32 + head * 2 + j).store(acc1.load())
            if j == 0:
                if r < slots:
                    mDB[(atom, head, r)] = cutlass.select_(r < slot_eff, db, cutlass.Float32(0.0))
