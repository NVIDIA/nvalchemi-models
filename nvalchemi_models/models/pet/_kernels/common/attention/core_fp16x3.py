# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# CuTe kernel shape and configuration assertions.
# ruff: noqa: S101

"""Compute per-atom attention and its gradients with FP16x3 matrix products.

The kernels use warp-level ``mma.sync.m16n8k16``. The shared attention runtime
compiles them for the target GPU, such as SM80 or SM120.

Each FP32 operand is first scaled by a power of two. Its ``hi`` part is the
scaled value rounded to FP16, and its ``lo`` part is the residual rounded to
FP16. For each block of 16 terms along the reduction dimension, three matrix
instructions accumulate ``A_lo B_hi``, ``A_hi B_lo``, and ``A_hi B_hi`` in
FP32. The approximation drops ``A_lo B_lo``. Each result is multiplied by the
inverse scales of both operands.

The register operand A uses one scale per full row, based on the maximum
magnitude across all K chunks. The four lanes that share the row compute this
maximum within the warp. The shared-memory operand B uses one scale per tile,
chosen from the per-warp maxima. One scale lets the kernel read the same
stored tile in either orientation using
``ldmatrix`` or ``ldmatrix.trans``. Each FP16 plane has shape
``[slot_pad, head_dim]`` and row stride ``head_dim + 8`` in FP16 elements.

Within a warp's 16-row tile, accumulator element ``i`` in a lane belongs to
row ``lane // 4 + 8 * ((i // 2) % 2)`` and column
``2 * (lane % 4) + (i % 2) + 8 * (i // 4)``. The A fragment uses the same
mapping. Each lane can split its accumulator values for the next product
locally, with no exchange of those values between lanes.

Packed QKV has shape ``(rows, 3 * d_model)``. The central atom rows come first,
followed by neighbor edge rows and any unused buffer rows. Each row stores Q,
K, and V in that order. ``mUnpack[atom, slot]`` maps each valid slot to its
packed row, giving a logical shape of ``(atoms, slots, 3 * d_model)``. Each
block gathers its head's Q, K, and V slices directly from the packed buffer,
so the kernel never allocates the full unpacked tensor.

Each thread block handles one ``(atom, head)``. The layout reserves one slot
for the central atom and a fixed number of neighbor slots per atom. The kernel
rounds this total up to a multiple of 16 (``slot_pad``, at most 64).
Each warp handles 16 rows. If all 16 rows come after the atom's last real slot,
the warp skips the matrix products. It still helps set up shared memory and
synchronizes with the other warps.

- :class:`AttentionCoreForwardFp16x3Mma` adds the QKV projection bias, computes
  ``P = softmax(scale * Q K^T + attention_bias)`` in registers using base-2
  exponentials, and writes ``P V`` to the packed output.
- :class:`AttentionCoreGradFp16x3Mma` uses two groups of warps. The query group
  computes dQ and shares the per-query base-2 log normalizer and
  ``D = sum_key(P * dP)``. The key group uses those statistics to compute dK,
  dV, and the per-head attention bias gradient by summing score gradients over
  queries. Each group writes its own gradient rows directly, without atomics.

Extra thread blocks zero unused rows in the packed output or QKV gradient.
"""

from __future__ import annotations

from nvalchemi_models.models.pet._kernels.common.attention.core_fp32 import (
    CUTE_AVAILABLE,
    HEADS,
    LOG2E,
    ZERO_ROWS,
)

HI_EXP = 15  # scaled FP16 maxima stay below 2**HI_EXP
PAD = 8  # halves of row padding in shared-memory tiles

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

    def _make_mma():
        op = cute.nvgpu.warp.MmaF16BF16Op(cutlass.Float16, cutlass.Float32, (16, 8, 16))
        return cute.make_tiled_mma(op, cute.make_layout((1, 1, 1)))

    def _abs_bits(value):
        """Return the FP32 bit pattern of ``abs(value)``."""
        return value.bitcast(cutlass.Int32) & cutlass.Int32(0x7FFFFFFF)

    def _exponent_scale(bits):
        """Return the power-of-two scale and inverse for a maximum magnitude.

        Read the exponent from its FP32 bit pattern to scale it below ``2**HI_EXP``.
        """
        e = cutlass.min(cutlass.Int32(127 + HI_EXP + 126) - (bits >> 23), 253)
        scale = (e << 23).bitcast(cutlass.Float32)
        inverse = ((cutlass.Int32(254) - e) << 23).bitcast(cutlass.Float32)
        return scale, inverse

    def _warp_max_bits(source):
        bits = cutlass.Int32(0)
        for i in cutlass.range_constexpr(cute.size(source)):
            bits = cutlass.max(bits, _abs_bits(source[i]))
        for offset in (1, 2, 4, 8, 16):
            bits = cutlass.max(bits, cute.arch.shuffle_sync_bfly(bits, offset=offset))
        return bits

    def _tile_scale(tmax, slot, warps):
        """Scale and inverse of tile ``slot`` from its per-warp maxima."""
        bits = tmax[slot * warps]
        for w in range(1, warps):
            bits = cutlass.max(bits, tmax[slot * warps + w])
        return _exponent_scale(bits)

    def _frag_col(i):
        return (i % 2) + 8 * (i // 4)

    def _quad_max(value):
        value = cute.arch.fmax(value, cute.arch.shuffle_sync_bfly(value, offset=1))
        return cute.arch.fmax(value, cute.arch.shuffle_sync_bfly(value, offset=2))

    def _quad_sum(value):
        value = value + cute.arch.shuffle_sync_bfly(value, offset=1)
        return value + cute.arch.shuffle_sync_bfly(value, offset=2)

    def _acc(mma, n):
        return cute.make_rmem_tensor(mma.partition_shape_C((16, n)), cutlass.Float32)

    def _frag_a(mma, k):
        return [mma.make_fragment_A(mma.partition_shape_A((16, k))) for _ in range(2)]

    def _split_a(source, tA):
        """Split operand A into FP16 high and low planes using one scale per full row.

        Parameters
        ----------
        source : cute.Tensor
            This lane's FP32 fragment, with values from two rows across all K chunks.
        tA : list of cute.Tensor
            Preallocated A fragments. The function writes the high part to
            ``tA[0]`` and the low part to ``tA[1]``.

        Returns
        -------
        list of cutlass.Float32
            The two inverse scales in the same order as the lane's rows.
        """
        # Each lane holds values from two rows (e.g., rows 0 and 8) across all K chunks.
        # Four lanes share each row, with four values per lane in each K=16 chunk.
        # Find this lane's maximum magnitude for each row across all chunks.
        max_bits = [cutlass.Int32(0), cutlass.Int32(0)]
        for i in cutlass.range_constexpr(cute.size(source)):
            h = (i // 2) % 2
            max_bits[h] = cutlass.max(max_bits[h], _abs_bits(source[i]))

        # Combine the four lane-local maxima so the lanes agree on one scale per row.
        for h in range(2):
            for offset in (1, 2):
                max_bits[h] = cutlass.max(
                    max_bits[h], cute.arch.shuffle_sync_bfly(max_bits[h], offset=offset)
                )
        pairs = [_exponent_scale(b) for b in max_bits]
        scales = [pairs[0][0], pairs[1][0]]
        inverses = [pairs[0][1], pairs[1][1]]

        for j in cutlass.range_constexpr(cute.size(source) // 2):
            i0 = 2 * j
            scale = scales[j % 2]
            values = cute.make_rmem_tensor(cute.make_layout((2,)), cutlass.Float32)
            values[0] = source[i0] * scale
            values[1] = source[i0 + 1] * scale
            scaled = values.load()
            hi = scaled.to(cutlass.Float16)
            lo = (scaled - hi.to(cutlass.Float32)).to(cutlass.Float16)
            tA[0][i0] = hi[0]
            tA[0][i0 + 1] = hi[1]
            tA[1][i0] = lo[0]
            tA[1][i0 + 1] = lo[1]
        return inverses

    def _load_b(mma, lane, tiles, transpose):
        """Prepare loads for B's scaled FP16 high and low planes from shared memory.

        Parameters
        ----------
        mma : cute.TiledMma
            MMA layout that defines the B fragment for each lane.
        lane : int
            Lane index within the warp.
        tiles : list of cute.Tensor
            ``tiles[0]`` holds the scaled FP16 high part of the B block in
            shared memory. ``tiles[1]`` holds the FP16 rounding residual.
        transpose : bool
            Swap the tile axes before viewing them as ``(n, k)`` and use a
            transposed matrix load.

        Returns
        -------
        tuple
            The lane's copy operation, shared-memory sources, and register
            fragments. ``_accumulate_three_fp16_products`` uses them to load one
            ``K=16`` chunk at a time.
        """
        thr = mma.get_slice(lane)
        atom = cute.make_copy_atom(cute.nvgpu.warp.LdMatrix8x8x16bOp(transpose, 4), cutlass.Float16)
        ldm = cute.make_tiled_copy_B(atom, mma).get_slice(lane)
        views = []
        for tile in tiles:
            if transpose:
                rows, cols = tile.shape
                tile = cute.make_tensor(
                    tile.iterator, cute.make_layout((cols, rows), stride=(1, cols + PAD))
                )
            views.append(tile)
        frags = [mma.make_fragment_B(thr.partition_B(v)) for v in views]
        return ldm, [ldm.partition_S(v) for v in views], frags

    def _accumulate_three_fp16_products(mma, acc, tA, b):
        """Load B and accumulate three FP16 products for each ``K=16`` chunk.

        Parameters
        ----------
        mma : cute.TiledMma
            Warp-level MMA with FP16 inputs and FP32 accumulation.
        acc : cute.Tensor
            FP32 accumulator fragment to update in place.
        tA : list of cute.Tensor
            A's scaled FP16 register fragments in high, low order.
        b : tuple
            B's copy operation, shared-memory sources, and register fragments
            from ``_load_b``.

        Returns
        -------
        None
            Add ``A_lo B_hi + A_hi B_lo + A_hi B_hi`` to ``acc``. The caller
            applies the inverse operand scales after accumulation.
        """
        ldm, src, tB = b
        dst = [ldm.retile(t) for t in tB]
        for kb in cutlass.range_constexpr(cute.size(tA[0], mode=[2])):
            for p in range(2):
                cute.copy(ldm, src[p][(None, None, kb)], dst[p][(None, None, kb)])
            a = [t[(None, None, kb)] for t in tA]
            bb = [t[(None, None, kb)] for t in tB]
            cute.gemm(mma, acc, a[1], bb[0], acc)
            cute.gemm(mma, acc, a[0], bb[1], acc)
            cute.gemm(mma, acc, a[0], bb[0], acc)

    def _combine_inverse_scales(base, row_inverse, tile_inverse):
        """Combine A's inverse row scales with B's inverse tile scale and optional base.

        Parameters
        ----------
        base : cutlass.Float32 or None
            Extra multiplier to apply, such as the attention scale. ``None``
            uses only the inverse operand scales.
        row_inverse : list of cutlass.Float32
            Inverse scales returned by ``_split_a`` for the lane's two rows.
        tile_inverse : cutlass.Float32
            Inverse scale for the entire B tile.

        Returns
        -------
        list of cutlass.Float32
            One multiplier for each of the lane's two accumulator rows.
        """
        if base is None:
            return [row_inverse[h] * tile_inverse for h in range(2)]
        return [base * row_inverse[h] * tile_inverse for h in range(2)]

    def _store_split(tiles, raw, scale, row0, col0):
        """Scale the lane's FP32 values and store both FP16 parts in shared memory.

        Parameters
        ----------
        tiles : list of cute.Tensor
            ``tiles[0]`` receives the scaled values rounded to FP16.
            ``tiles[1]`` receives the rounding residuals rounded to FP16.
        raw : cute.Tensor
            The lane's FP32 values for rows ``row0`` and ``row0 + 8``.
        scale : cutlass.Float32
            Scale from ``_tile_scale`` shared by all values in the tile.
        row0 : int
            Index of the first of the lane's two rows in the tile.
        col0 : int
            Column index of the lane's first adjacent pair in each row.
        """
        for j in cutlass.range_constexpr(cute.size(raw) // 2):
            i0 = 2 * j
            r = row0 + 8 * (j % 2)
            c = col0 + _frag_col(i0)
            pair = cute.make_rmem_tensor(cute.make_layout((2,)), cutlass.Float32)
            pair[0] = raw[i0] * scale
            pair[1] = raw[i0 + 1] * scale
            scaled = pair.load()
            hi = scaled.to(cutlass.Float16)
            lo = (scaled - hi.to(cutlass.Float32)).to(cutlass.Float16)
            cute.local_tile(tiles[0][(r, None)], (2,), (c // 2,)).store(hi)
            cute.local_tile(tiles[1][(r, None)], (2,), (c // 2,)).store(lo)

    class _Fp16x3Base:
        """Provide tile allocation and row loading for FP16x3 attention kernels.

        Parameters
        ----------
        d_model : int
            Feature width across all attention heads.
        head_dim : int
            Feature width of one attention head.
        slot_cap : int
            Padded slot capacity per atom.
        """

        def __init__(self, d_model: int, head_dim: int, slot_cap: int) -> None:
            assert head_dim % 16 == 0 and d_model == HEADS * head_dim
            assert slot_cap % 16 == 0 and slot_cap <= 64
            self.d_model = d_model
            self.head_dim = head_dim
            self.slot_cap = slot_cap
            self.warps = slot_cap // 16

        def _alloc(self, smem, rows, cols):
            """Allocate two FP16 tiles in shared memory for the same logical tile.

            The first holds the high part and the second holds the low part.
            Each tile has shape ``(rows, cols)`` and row stride ``cols + PAD``.
            """
            layout = cute.make_layout((rows, cols), stride=(cols + PAD, 1))
            return [smem.allocate_tensor(cutlass.Float16, layout, 16) for _ in range(2)]

        @cute.jit
        def _load_rows(self, mSrc, mQKVbias, col, row_buf, row_ok, raw, lane, with_bias):
            """Load this lane's Q, K, V, or output-gradient values into FP32 registers."""
            zero = cutlass.Float32(0.0)
            col0 = 2 * (lane % 4)
            for j in cutlass.range_constexpr(cute.size(raw) // 2):
                i0 = 2 * j
                h = (i0 // 2) % 2
                c2 = (col + col0 + _frag_col(i0)) // 2
                v = cute.local_tile(mSrc[(row_buf[h], None)], (2,), (c2,)).load()
                # Add QKV projection bias when loading Q, K, or V.
                if cutlass.const_expr(with_bias):
                    v = v + cute.local_tile(mQKVbias, (2,), (c2,)).load()
                # Zero padding rows after loading from their safe fallback rows.
                raw[i0] = cutlass.select_(row_ok[h], v[0], zero)
                raw[i0 + 1] = cutlass.select_(row_ok[h], v[1], zero)

    class AttentionCoreForwardFp16x3Mma(_Fp16x3Base):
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
            mma = _make_mma()
            atoms = mUnpack.shape[0]
            rows = mQKV.shape[0]
            grid = atoms * HEADS + cute.ceil_div(rows - atoms, ZERO_ROWS)
            self.kernel(mQKV, mQKVbias, mUnpack, mBias, mPack, mO, scale, mma).launch(
                grid=[grid, 1, 1], block=[32 * self.warps, 1, 1], stream=stream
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
            mma: cute.TiledMma,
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
            mma : cute.TiledMma
                Warp-level matrix multiply-accumulate used for the FP16x3 products.

            Returns
            -------
            None
                Write the result to ``mO``.
            """
            tidx, _, _ = cute.arch.thread_idx()
            bidx, _, _ = cute.arch.block_idx()
            work = mUnpack.shape[0] * HEADS
            if bidx >= work:
                zero_slack_rows(
                    mUnpack, mPack, mO, bidx - work, tidx, 32 * self.warps, self.d_model
                )
            else:
                self._attend(mQKV, mQKVbias, mUnpack, mBias, mO, scale, mma, bidx // HEADS,
                             bidx % HEADS, tidx)  # fmt: skip

        @cute.jit
        def _attend(self, mQKV, mQKVbias, mUnpack, mBias, mO, scale, mma, atom, head, tidx):
            """Gather the atom's tokens, compute attention, and write packed head output.

            Data flow for one atom and head::

                Global memory: packed QKV
                         |
                         | Gather with the shared-memory slot map, add projection bias
                         v
                Registers: q_raw, k_raw, v_raw (FP32)
                         |
                         +-- Q -> FP16 high/low register fragments
                         |
                         +-- K, V -> FP16 high/low shared-memory tiles
                                              |
                                              v
                                     MMA register fragments

                Q + K -> Q @ K^T -> scale + attention bias -> exp2 -> E
                                                                    |
                                                             V ---->+
                                                                    v
                                                          E @ V / weight_sum(E)
                                                                    |
                                                                    v
                                                     Global memory: packed output

            E contains unnormalized softmax weights after subtracting each row's
            maximum. Normalize after multiplying by V. Both matrix products use
            three FP16 products with FP32 accumulation and undo operand scaling.
            """
            warps = self.warps
            f32 = cutlass.Float32
            smem = SmemAllocator()
            sK = self._alloc(smem, self.slot_cap, self.head_dim)
            sV = self._alloc(smem, self.slot_cap, self.head_dim)
            sKb = smem.allocate_tensor(f32, cute.make_layout(self.slot_cap), 16)
            sRow = smem.allocate_tensor(cutlass.Int32, cute.make_layout(self.slot_cap), 16)
            sMask = smem.allocate_tensor(cutlass.Int32, cute.make_layout(2), 16)
            tmax = smem.allocate_tensor(cutlass.Int32, cute.make_layout(2 * warps), 16)

            # Map slots to packed rows and mask the attention bias for padding.
            log2e = f32(LOG2E)
            _slot_tables(mUnpack, mBias, atom, tidx, sRow, sKb, sMask, log2e, 32 * warps)
            cute.arch.sync_threads()
            slot_eff = _last_real(sMask)

            warp = cute.arch.make_warp_uniform(tidx // 32)
            lane = tidx % 32
            row0 = 16 * warp + lane // 4
            col0 = 2 * (lane % 4)
            u0 = sRow[row0]
            u1 = sRow[row0 + 8]
            row_ok = [u0 >= 0, u1 >= 0]
            row_buf = [cutlass.select_(row_ok[0], u0, atom), cutlass.select_(row_ok[1], u1, atom)]
            q_raw = _acc(mma, self.head_dim)
            k_raw = _acc(mma, self.head_dim)
            v_raw = _acc(mma, self.head_dim)
            base = head * self.head_dim
            # Gather this head's Q, K, and V with projection bias.
            self._load_rows(mQKV, mQKVbias, base, row_buf, row_ok, q_raw, lane, True)
            self._load_rows(mQKV, mQKVbias, self.d_model + base, row_buf, row_ok, k_raw, lane, True)
            self._load_rows(
                mQKV, mQKVbias, 2 * self.d_model + base, row_buf, row_ok, v_raw, lane, True
            )

            # Scale K and V per tile and split them into shared memory.
            tmax[warp] = _warp_max_bits(k_raw)
            tmax[warps + warp] = _warp_max_bits(v_raw)
            cute.arch.sync_threads()
            k_scale, k_inv = _tile_scale(tmax, 0, warps)
            v_scale, v_inv = _tile_scale(tmax, 1, warps)
            _store_split(sK, k_raw, k_scale, row0, col0)
            _store_split(sV, v_raw, v_scale, row0, col0)
            cute.arch.sync_threads()

            # Warps whose rows all lie past the last real slot only stage zero rows.
            if 16 * warp < slot_eff:
                # Q K^T uses per-row Q scales and a single K tile scale.
                tAq = _frag_a(mma, self.head_dim)
                scores_or_weights = _acc(mma, self.slot_cap)
                scores_or_weights.fill(0.0)
                q_inv = _split_a(q_raw, tAq)
                tBk = _load_b(mma, lane, sK, False)
                _accumulate_three_fp16_products(mma, scores_or_weights, tAq, tBk)

                # Undo Q and K scaling, then apply the attention scale and bias in base 2.
                neg_inf = f32(float("-inf"))
                inv_scales = _combine_inverse_scales(scale * log2e, q_inv, k_inv)
                row_max = [neg_inf, neg_inf]
                for i in cutlass.range_constexpr(cute.size(scores_or_weights)):
                    h = (i // 2) % 2
                    v = scores_or_weights[i] * inv_scales[h] + sKb[col0 + _frag_col(i)]
                    scores_or_weights[i] = v
                    row_max[h] = cute.arch.fmax(row_max[h], v)
                for h in cutlass.range_constexpr(2):
                    row_max[h] = _quad_max(row_max[h])

                weight_sum = [f32(0.0), f32(0.0)]
                for i in cutlass.range_constexpr(cute.size(scores_or_weights)):
                    h = (i // 2) % 2
                    unnormalized_weight = cute.math.exp2(
                        scores_or_weights[i] - row_max[h], fastmath=True
                    )
                    scores_or_weights[i] = unnormalized_weight
                    weight_sum[h] = weight_sum[h] + unnormalized_weight
                for h in cutlass.range_constexpr(2):
                    weight_sum[h] = _quad_sum(weight_sum[h])

                # Multiply by V first so the output multiply can apply both the
                # inverse FP16 scales and the reciprocal of the softmax row sum.
                tAp = _frag_a(mma, self.slot_cap)
                acc_o = _acc(mma, self.head_dim)
                acc_o.fill(0.0)
                p_inv = _split_a(scores_or_weights, tAp)
                tBv = _load_b(mma, lane, sV, True)
                _accumulate_three_fp16_products(mma, acc_o, tAp, tBv)

                inv = [p_inv[h] * v_inv / weight_sum[h] for h in range(2)]
                for i in cutlass.range_constexpr(cute.size(acc_o)):
                    h = (i // 2) % 2
                    if row_ok[h]:
                        mO[(row_buf[h], base + col0 + _frag_col(i))] = acc_o[i] * inv[h]

    class AttentionCoreGradFp16x3Mma(_Fp16x3Base):
        """``dQKV [rows, 3d]`` and per-head ``dBias`` from ``QKV`` and ``dO``."""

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
            mma = _make_mma()
            atoms = mUnpack.shape[0]
            rows = mQKV.shape[0]
            grid = atoms * HEADS + cute.ceil_div(rows - atoms, ZERO_ROWS)
            self.kernel(mQKV, mQKVbias, mDO, mUnpack, mBias, mPack, mDQKV, mDB, scale, mma).launch(
                grid=[grid, 1, 1], block=[64 * self.warps, 1, 1], stream=stream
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
            mma: cute.TiledMma,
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
            mma : cute.TiledMma
                Warp-level matrix multiply-accumulate used for the FP16x3 products.

            Returns
            -------
            None
                Write the results to ``mDQKV`` and ``mDB``.
            """
            tidx, _, _ = cute.arch.thread_idx()
            bidx, _, _ = cute.arch.block_idx()
            work = mUnpack.shape[0] * HEADS
            if bidx >= work:
                zero_slack_rows(mUnpack, mPack, mDQKV, bidx - work, tidx, 64 * self.warps,
                                3 * self.d_model)  # fmt: skip
            else:
                self._compute_attention_grad(mQKV, mQKVbias, mDO, mUnpack, mBias, mDQKV, mDB,
                                             scale, mma, bidx // HEADS, bidx % HEADS, tidx)  # fmt: skip

        @cute.jit
        def _compute_attention_grad(self, mQKV, mQKVbias, mDO, mUnpack, mBias, mDQKV, mDB,
                                    scale, mma, atom, head, tidx):  # fmt: skip
            warps = self.warps
            threads = 64 * warps
            f32 = cutlass.Float32
            smem = SmemAllocator()
            sQ = self._alloc(smem, self.slot_cap, self.head_dim)
            sdO = self._alloc(smem, self.slot_cap, self.head_dim)
            sK = self._alloc(smem, self.slot_cap, self.head_dim)
            sV = self._alloc(smem, self.slot_cap, self.head_dim)
            sKb = smem.allocate_tensor(f32, cute.make_layout(self.slot_cap), 16)
            sRow = smem.allocate_tensor(cutlass.Int32, cute.make_layout(self.slot_cap), 16)
            sMask = smem.allocate_tensor(cutlass.Int32, cute.make_layout(2), 16)
            tmax = smem.allocate_tensor(cutlass.Int32, cute.make_layout(4 * warps), 16)
            sLogSumExp = smem.allocate_tensor(f32, cute.make_layout(self.slot_cap), 16)
            stat_d = smem.allocate_tensor(f32, cute.make_layout(self.slot_cap), 16)

            log2e = f32(LOG2E)
            scale_log2 = scale * log2e
            slots = mUnpack.shape[1]
            _slot_tables(mUnpack, mBias, atom, tidx, sRow, sKb, sMask, log2e, threads)
            cute.arch.sync_threads()
            slot_eff = _last_real(sMask)

            warp_all = cute.arch.make_warp_uniform(tidx // 32)
            group = warp_all // warps
            warp = warp_all % warps
            lane = tidx % 32
            row0 = 16 * warp + lane // 4
            col0 = 2 * (lane % 4)
            u0 = sRow[row0]
            u1 = sRow[row0 + 8]
            row_ok = [u0 >= 0, u1 >= 0]
            row_buf = [cutlass.select_(row_ok[0], u0, atom), cutlass.select_(row_ok[1], u1, atom)]
            base = head * self.head_dim

            # Group 0: a = Q, b = dO; group 1: a = K, b = V (bias added, padding rows zero).
            acc_a = _acc(mma, self.head_dim)
            acc_b = _acc(mma, self.head_dim)
            if group == 0:
                self._load_rows(mQKV, mQKVbias, base, row_buf, row_ok, acc_a, lane, True)
                self._load_rows(mDO, mQKVbias, base, row_buf, row_ok, acc_b, lane, False)
            else:
                self._load_rows(
                    mQKV, mQKVbias, self.d_model + base, row_buf, row_ok, acc_a, lane, True
                )
                self._load_rows(
                    mQKV, mQKVbias, 2 * self.d_model + base, row_buf, row_ok, acc_b, lane, True
                )
            # Tile slots: 0 Q, 1 dO, 2 K, 3 V.
            tmax[(2 * group) * warps + warp] = _warp_max_bits(acc_a)
            tmax[(2 * group + 1) * warps + warp] = _warp_max_bits(acc_b)
            cute.arch.sync_threads()
            a_scale = _tile_scale(tmax, 2 * group, warps)[0]
            b_scale = _tile_scale(tmax, 2 * group + 1, warps)[0]
            if group == 0:
                _store_split(sQ, acc_a, a_scale, row0, col0)
                _store_split(sdO, acc_b, b_scale, row0, col0)
            else:
                _store_split(sK, acc_a, a_scale, row0, col0)
                _store_split(sV, acc_b, b_scale, row0, col0)
            cute.arch.sync_threads()
            tile_inv = [_tile_scale(tmax, s, warps)[1] for s in range(4)]

            if group == 0:
                acc_dq = self._query_major(mma, sKb, sK, sV, sLogSumExp, stat_d, acc_a, acc_b,
                                           tile_inv, scale, scale_log2, row0, col0, lane,
                                           threads, slot_eff)  # fmt: skip
                for i in cutlass.range_constexpr(cute.size(acc_dq)):
                    h = (i // 2) % 2
                    if row_ok[h]:
                        mDQKV[(row_buf[h], base + col0 + _frag_col(i))] = acc_dq[i]
            else:
                acc_dv, acc_dk = self._key_major(mma, mDB, atom, head, slots, sKb, sQ, sdO,
                                                 sLogSumExp, stat_d, acc_a, acc_b, tile_inv,
                                                 scale, scale_log2, row0, col0, lane,
                                                 threads, slot_eff)  # fmt: skip
                for i in cutlass.range_constexpr(cute.size(acc_dv)):
                    h = (i // 2) % 2
                    if row_ok[h]:
                        c = base + col0 + _frag_col(i)
                        mDQKV[(row_buf[h], self.d_model + c)] = acc_dk[i]
                        mDQKV[(row_buf[h], 2 * self.d_model + c)] = acc_dv[i]

        @cute.jit
        def _query_major(self, mma, sKb, sK, sV, sLogSumExp, stat_d, acc_q, acc_do, tile_inv,
                         scale, scale_log2, row0, col0, lane, threads, slot_eff):  # fmt: skip
            """Group 0: S, P, dP, D (published), dS and dQ (scaled).

            Rows past ``slot_eff`` publish ``log_sum_exp = +inf`` (``P = 0``) and ``D = 0``.
            """
            f32 = cutlass.Float32
            neg_inf = f32(float("-inf"))
            k_inv, v_inv = tile_inv[2], tile_inv[3]
            acc_dq = _acc(mma, self.head_dim)
            acc_dq.fill(0.0)
            if 16 * (row0 // 16) < slot_eff:
                scores_or_weights = _acc(mma, self.slot_cap)
                acc_t = _acc(mma, self.slot_cap)
                tA0 = _frag_a(mma, self.head_dim)
                tA1 = _frag_a(mma, self.head_dim)
                scores_or_weights.fill(0.0)
                acc_t.fill(0.0)
                q_inv = _split_a(acc_q, tA0)
                _accumulate_three_fp16_products(
                    mma, scores_or_weights, tA0, _load_b(mma, lane, sK, False)
                )
                do_inv = _split_a(acc_do, tA1)
                _accumulate_three_fp16_products(mma, acc_t, tA1, _load_b(mma, lane, sV, False))
                inv_scales = _combine_inverse_scales(scale_log2, q_inv, k_inv)
                dp_scales = _combine_inverse_scales(None, do_inv, v_inv)
                row_max = [neg_inf, neg_inf]
                for i in cutlass.range_constexpr(cute.size(scores_or_weights)):
                    h = (i // 2) % 2
                    v = scores_or_weights[i] * inv_scales[h] + sKb[col0 + _frag_col(i)]
                    scores_or_weights[i] = v
                    row_max[h] = cute.arch.fmax(row_max[h], v)
                for h in cutlass.range_constexpr(2):
                    row_max[h] = _quad_max(row_max[h])
                weight_sum = [f32(0.0), f32(0.0)]
                for i in cutlass.range_constexpr(cute.size(scores_or_weights)):
                    h = (i // 2) % 2
                    unnormalized_weight = cute.math.exp2(
                        scores_or_weights[i] - row_max[h], fastmath=True
                    )
                    scores_or_weights[i] = unnormalized_weight
                    weight_sum[h] = weight_sum[h] + unnormalized_weight
                for h in cutlass.range_constexpr(2):
                    weight_sum[h] = _quad_sum(weight_sum[h])
                inv = [f32(1.0) / weight_sum[0], f32(1.0) / weight_sum[1]]
                dsum = [f32(0.0), f32(0.0)]
                for i in cutlass.range_constexpr(cute.size(scores_or_weights)):
                    h = (i // 2) % 2
                    attention_weight = scores_or_weights[i] * inv[h]
                    scores_or_weights[i] = attention_weight
                    acc_t[i] = acc_t[i] * dp_scales[h]
                    dsum[h] = dsum[h] + attention_weight * acc_t[i]
                for h in cutlass.range_constexpr(2):
                    dsum[h] = _quad_sum(dsum[h])
                if col0 == 0:
                    for h in cutlass.range_constexpr(2):
                        log_sum_exp = row_max[h] + cute.math.log2(weight_sum[h], fastmath=False)
                        sLogSumExp[row0 + 8 * h] = log_sum_exp
                        stat_d[row0 + 8 * h] = dsum[h]
                cute.arch.barrier_arrive(barrier_id=1, number_of_threads=threads)
                # dS = P (dP - D); dQ = scale dS K
                for i in cutlass.range_constexpr(cute.size(scores_or_weights)):
                    h = (i // 2) % 2
                    acc_t[i] = scores_or_weights[i] * (acc_t[i] - dsum[h])
                tA = _frag_a(mma, self.slot_cap)
                ds_inv = _split_a(acc_t, tA)
                _accumulate_three_fp16_products(mma, acc_dq, tA, _load_b(mma, lane, sK, True))
                dq_scales = _combine_inverse_scales(scale, ds_inv, k_inv)
                for i in cutlass.range_constexpr(cute.size(acc_dq)):
                    acc_dq[i] = acc_dq[i] * dq_scales[(i // 2) % 2]
            else:
                if col0 == 0:
                    for h in cutlass.range_constexpr(2):
                        sLogSumExp[row0 + 8 * h] = f32(float("inf"))
                        stat_d[row0 + 8 * h] = f32(0.0)
                cute.arch.barrier_arrive(barrier_id=1, number_of_threads=threads)
            return acc_dq

        @cute.jit
        def _key_major(self, mma, mDB, atom, head, slots, sKb, sQ, sdO, sLogSumExp, stat_d,
                       acc_k, acc_v, tile_inv, scale, scale_log2, row0, col0, lane,
                       threads, slot_eff):  # fmt: skip
            """Group 1: S^T, dP^T, then P^T, dS^T, dBias, dV and dK (scaled)."""
            f32 = cutlass.Float32
            q_inv, do_inv = tile_inv[0], tile_inv[1]
            acc_dv = _acc(mma, self.head_dim)
            acc_dk = _acc(mma, self.head_dim)
            acc_dv.fill(0.0)
            acc_dk.fill(0.0)
            if 16 * (row0 // 16) < slot_eff:
                acc_st = _acc(mma, self.slot_cap)
                acc_dpt = _acc(mma, self.slot_cap)
                tA0 = _frag_a(mma, self.head_dim)
                tA1 = _frag_a(mma, self.head_dim)
                acc_st.fill(0.0)
                acc_dpt.fill(0.0)
                k_inv = _split_a(acc_k, tA0)
                _accumulate_three_fp16_products(mma, acc_st, tA0, _load_b(mma, lane, sQ, False))
                v_inv = _split_a(acc_v, tA1)
                _accumulate_three_fp16_products(mma, acc_dpt, tA1, _load_b(mma, lane, sdO, False))
                row_bias = [sKb[row0], sKb[row0 + 8]]
                cute.arch.barrier(barrier_id=1, number_of_threads=threads)
                st_scales = _combine_inverse_scales(scale_log2, k_inv, q_inv)
                dpt_scales = _combine_inverse_scales(None, v_inv, do_inv)
                part = [f32(0.0), f32(0.0)]
                for i in cutlass.range_constexpr(cute.size(acc_st)):
                    h = (i // 2) % 2
                    c = col0 + _frag_col(i)
                    attention_weight = cute.math.exp2(
                        acc_st[i] * st_scales[h] + row_bias[h] - sLogSumExp[c], fastmath=True
                    )
                    acc_st[i] = attention_weight
                    ds = attention_weight * (acc_dpt[i] * dpt_scales[h] - stat_d[c])
                    acc_dpt[i] = ds
                    part[h] = part[h] + ds
                for h in cutlass.range_constexpr(2):
                    total = _quad_sum(part[h])
                    key = row0 + 8 * h
                    if (col0 == 0) & (key < slots):
                        mDB[(atom, head, key)] = total
                tA2 = _frag_a(mma, self.slot_cap)
                tA3 = _frag_a(mma, self.slot_cap)
                pt_inv = _split_a(acc_st, tA2)
                _accumulate_three_fp16_products(mma, acc_dv, tA2, _load_b(mma, lane, sdO, True))
                dst_inv = _split_a(acc_dpt, tA3)
                _accumulate_three_fp16_products(mma, acc_dk, tA3, _load_b(mma, lane, sQ, True))
                dv_scales = _combine_inverse_scales(None, pt_inv, do_inv)
                dk_scales = _combine_inverse_scales(scale, dst_inv, q_inv)
                for i in cutlass.range_constexpr(cute.size(acc_dv)):
                    h = (i // 2) % 2
                    acc_dv[i] = acc_dv[i] * dv_scales[h]
                    acc_dk[i] = acc_dk[i] * dk_scales[h]
            else:
                cute.arch.barrier(barrier_id=1, number_of_threads=threads)
                for h in cutlass.range_constexpr(2):
                    key = row0 + 8 * h
                    if (col0 == 0) & (key < slots):
                        mDB[(atom, head, key)] = f32(0.0)
            return acc_dv, acc_dk
