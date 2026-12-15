# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Per-atom attention core (no projections) for the split PET attention path (sm90).

The split path runs the two projections as dense GEMMs (FastF32 BF16x6 or
FP16x3, pre-packed in the orientation each direction consumes) and only the
per-atom softmax attention here, reading and writing packed buffer rows directly
(no index_select unpack / pack, no ``[N, H, K'+1, head_dim]`` intermediates). ``qkv``
arrives without its bias; ``b_qkv`` is added as rows are loaded.

Accumulation depth: every product sums over at most 64 (keys) or ``head_dim <= 48``
terms in one chain of at most four k16 WGMMA blocks, so no per-k-tile folding
into a separate FP32 accumulator is needed.

- :class:`AttentionCoreForwardSm90`: ``O[rows, h] = softmax(Q_h K_h^T scale + b) V_h``.
  CTA = (atom, head pair); warpgroup ``w`` owns head ``2 p + w``.
- :class:`AttentionCoreGradSm90`: ``dQKV`` from ``QKV`` and ``dO``. CTA = (atom, head);
  warpgroup 0 is query-major (``S, P, dP, D, dS, dQ``), warpgroup 1 key-major
  (``S^T, dP^T``, then ``P^T, dS^T`` from the published softmax statistics,
  ``dV, dK``) and the per-head bias gradient ``dBias[atom, head, key] = sum_q dS``.
  Each atom owns its slots' rows, so every ``dQKV`` element is
  written exactly once, without atomics; extra CTAs zero the slack rows.

Both use the fragment conventions of ``_common`` and one of its emulation schemes
(``scheme``: :class:`~._common.Bf16x6` or :class:`~._common.Fp16x3`
with two planes and three products, whose power-of-two scales each product
divides out); every
``[64, n]`` product keeps its accumulator in registers and is reused as the A
operand of the next one. All MMAs of a product (and independent products) are
issued before a single wait.
"""

from __future__ import annotations

from nvalchemi_models.models.pet._kernels.sm90.attention._common import (
    CUTE_AVAILABLE,
    LOG2E,
    THREADS,
    TILE_M,
    WG_THREADS,
    ZERO_ROWS,
)

if CUTE_AVAILABLE:
    import cutlass
    import cutlass.cute as cute
    import cutlass.utils.hopper_helpers as sm90_utils
    from cuda.bindings.driver import CUstream
    from cutlass.cute.nvgpu.warpgroup import mma as warpgroup_mma
    from cutlass.memory import SmemAllocator
    from cutlass.tensor_utils import LayoutEnum

    from nvalchemi_models.models.pet._kernels.sm90.attention._common import (
        TILE_MAX_SLOTS,
        Bf16x6,
        frag_col,
        frag_row,
        load_row_slots,
        quad_max,
        quad_sum,
        row_scales,
        split_values,
        tile_scale,
        warp_max_bits,
        zero_slack_rows,
    )

    def _acc(thr, n):
        return cute.make_rmem_tensor(
            thr.partition_C(cute.make_identity_tensor((TILE_M, n))).shape, cutlass.Float32
        )

    def _frag_a(mma, k, planes):
        return [mma.make_fragment_A(mma.partition_shape_A((TILE_M, k))) for _ in range(planes)]

    def _storage(dt, planes, buffers, extra=()):
        """Shared-storage struct: ``extra`` fields, the tile-max scratch, then one
        1024-aligned ``dt`` range per (buffer, plane), named ``f"{name}{plane}"``."""
        fields = dict(extra)
        fields["tmax"] = cute.struct.MemRange[cutlass.Int32, TILE_MAX_SLOTS]
        for name, cosize in buffers:
            for plane in range(planes):
                fields[f"{name}{plane}"] = cute.struct.Align[cute.struct.MemRange[dt, cosize], 1024]
        return cute.struct(type("SharedStorage", (), {"__annotations__": fields}))

    def _row_factors(base, row_inverse, tile_inverse):
        """Per-row-half factors ``base * row_inverse[h] * tile_inverse`` of a scaled
        product, or ``None`` for an unscaled one with ``base`` of ``None``."""
        if row_inverse is None:
            return None if base is None else [base, base]
        if base is None:
            return [row_inverse[h] * tile_inverse for h in range(2)]
        return [base * row_inverse[h] * tile_inverse for h in range(2)]

    def _publish_tile_max(scratch, slot, source, warp):
        """Store this warp's ``|x|`` maximum of ``source`` for tile ``slot``."""
        scratch[slot * 4 + warp] = warp_max_bits(source)

    def _mma_chain(accumulate, mma, acc, tA, tB, kblocks, stage=0):
        for kb in cutlass.range_constexpr(kblocks):
            accumulate(
                mma,
                acc,
                [t[(None, None, kb)] for t in tA],
                [t[(None, None, kb, stage)] for t in tB],
            )

    @cute.jit
    def _write_bias_grad(mDB, atom, head, slots, row0, col0, acc_dst):
        """``dBias[atom, head, key] = sum_q dS^T[key, q]`` (key-major rows of this thread)."""
        part = [cutlass.Float32(0.0), cutlass.Float32(0.0)]
        for i in cutlass.range_constexpr(cute.size(acc_dst)):
            h = (i // 2) % 2
            part[h] = part[h] + acc_dst[i]
        for h in cutlass.range_constexpr(2):
            total = quad_sum(part[h])
            key = row0 + 8 * h
            if (col0 == 0) & (key < slots):
                mDB[(atom, head, key)] = total

    def _split_all(scheme, source, tA, kblocks):
        """Split ``source`` into the A planes ``tA``; returns the row inverses of a
        scaled scheme (``None`` otherwise)."""
        scales, inverses = row_scales(source) if scheme.scaled else (None, None)
        for kb in cutlass.range_constexpr(kblocks):
            split_values(source, kb * 8, [t[(None, None, kb)] for t in tA], scheme, scales)
        return inverses

    class AttentionCoreForwardSm90:
        """``O = softmax(Q K^T scale + bias) V`` per (atom, head), packed rows in and out."""

        def __init__(self, d_model: int, head_dim: int, scheme=None) -> None:
            self.scheme = Bf16x6 if scheme is None else scheme
            self.d = d_model
            self.head_dim = head_dim
            self.pairs = d_model // head_dim // 2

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
            """Launch attention on ``stream`` and write the packed output to ``mO``."""
            dt = self.scheme.dtype
            k_layout = sm90_utils.make_smem_layout_b(
                LayoutEnum.ROW_MAJOR, (TILE_M, TILE_M, self.head_dim), dt, 2
            )
            vt_layout = sm90_utils.make_smem_layout_b(
                LayoutEnum.ROW_MAJOR, (TILE_M, self.head_dim, TILE_M), dt, 2
            )
            rmem = warpgroup_mma.OperandSource.RMEM
            mma_s = self.scheme.make_mma(TILE_M, rmem)
            mma_o = self.scheme.make_mma(self.head_dim, rmem)
            k_cosize = cute.cosize(k_layout)
            vt_cosize = cute.cosize(vt_layout)

            self.shared_storage = _storage(
                dt, self.scheme.planes, (("k", k_cosize), ("v", vt_cosize))
            )
            atoms = mUnpack.shape[0]
            rows = mQKV.shape[0]
            grid = atoms * self.pairs + cute.ceil_div(rows - atoms, ZERO_ROWS)
            self.kernel(
                mQKV, mQKVbias, mUnpack, mBias, mPack, mO, scale, mma_s, mma_o, k_layout, vt_layout
            ).launch(grid=[grid, 1, 1], block=[THREADS, 1, 1], cluster=(1, 1, 1), stream=stream)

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
            mma_s: cute.TiledMma,
            mma_o: cute.TiledMma,
            k_layout: cute.ComposedLayout,
            vt_layout: cute.ComposedLayout,
        ) -> None:
            """Compute attention for one atom and a pair of heads, or zero unused packed rows."""
            tidx, _, _ = cute.arch.thread_idx()
            bidx, _, _ = cute.arch.block_idx()
            work = mUnpack.shape[0] * self.pairs
            if bidx >= work:
                zero_slack_rows(mUnpack, mPack, mO, bidx - work, tidx, self.d)
            else:
                self._attend(
                    mQKV,
                    mQKVbias,
                    mUnpack,
                    mBias,
                    mO,
                    scale,
                    mma_s,
                    mma_o,
                    k_layout,
                    vt_layout,
                    bidx // self.pairs,
                    bidx % self.pairs,
                    tidx,
                )

        @cute.jit
        def _attend(
            self,
            mQKV,
            mQKVbias,
            mUnpack,
            mBias,
            mO,
            scale,
            mma_s,
            mma_o,
            k_layout,
            vt_layout,
            atom,
            pair,
            tidx,
        ):
            scheme = self.scheme
            accumulate = scheme.accumulate
            split_pair = scheme.split_pair
            planes = scheme.planes
            d = self.d
            warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
            wg = warp_idx // 4
            wg_tidx = tidx % WG_THREADS
            lane = tidx % 32
            row0 = (warp_idx % 4) * 16 + lane // 4
            col0 = (lane % 4) * 2
            slots = mUnpack.shape[1]
            head = pair * 2 + wg

            storage = SmemAllocator().allocate(self.shared_storage)
            sK = [
                getattr(storage, f"k{p}").get_tensor(k_layout.outer, swizzle=k_layout.inner)
                for p in range(planes)
            ]
            sVt = [
                getattr(storage, f"v{p}").get_tensor(vt_layout.outer, swizzle=vt_layout.inner)
                for p in range(planes)
            ]
            tmax = storage.tmax.get_tensor(cute.make_layout(TILE_MAX_SLOTS))
            thr_s = mma_s.get_slice(wg_tidx)
            thr_o = mma_o.get_slice(wg_tidx)
            tBk = [mma_s.make_fragment_B(thr_s.partition_B(sK[p])) for p in range(planes)]
            tBv = [mma_o.make_fragment_B(thr_o.partition_B(sVt[p])) for p in range(planes)]
            tAq = _frag_a(mma_s, self.head_dim, planes)
            tAp = _frag_a(mma_o, TILE_M, planes)
            acc_s = _acc(thr_s, TILE_M)
            acc_o = _acc(thr_o, self.head_dim)
            q_raw = _acc(thr_o, self.head_dim)
            k_raw = _acc(thr_o, self.head_dim)
            v_raw = _acc(thr_o, self.head_dim)
            mma_s.set(cute.nvgpu.warpgroup.Field.ACCUMULATE, True)
            mma_o.set(cute.nvgpu.warpgroup.Field.ACCUMULATE, True)

            buf0, buf1, ok0, ok1 = load_row_slots(mUnpack, atom, row0)
            row_buf = [buf0, buf1]
            row_ok = [ok0, ok1]
            zero = cutlass.Float32(0.0)
            base = head * self.head_dim + col0
            # Add the matching Q, K, or V projection bias as each fragment is loaded.
            for i in cutlass.range_constexpr(cute.size(q_raw)):
                h = (i // 2) % 2
                c = base + frag_col(i)
                q_raw[i] = cutlass.select_(row_ok[h], mQKV[(row_buf[h], c)] + mQKVbias[c], zero)
                k_raw[i] = cutlass.select_(
                    row_ok[h], mQKV[(row_buf[h], d + c)] + mQKVbias[d + c], zero
                )
                v_raw[i] = cutlass.select_(
                    row_ok[h], mQKV[(row_buf[h], 2 * d + c)] + mQKVbias[2 * d + c], zero
                )
            # One scale per K and V tile of this head (scaled schemes).
            k_scale = v_scale = k_inv = v_inv = None
            if cutlass.const_expr(scheme.scaled):
                _publish_tile_max(tmax, 2 * wg, k_raw, warp_idx % 4)
                _publish_tile_max(tmax, 2 * wg + 1, v_raw, warp_idx % 4)
                cute.arch.barrier(barrier_id=3 + wg, number_of_threads=WG_THREADS)
                k_scale, k_inv = tile_scale(tmax, 2 * wg)
                v_scale, v_inv = tile_scale(tmax, 2 * wg + 1)
            for j in cutlass.range_constexpr(cute.size(k_raw) // 2):
                i0 = 2 * j
                r = row0 + frag_row(i0)
                c = col0 + frag_col(i0)
                k = split_pair(k_raw[i0], k_raw[i0 + 1], k_scale)
                v = split_pair(v_raw[i0], v_raw[i0 + 1], v_scale)
                for p in cutlass.range_constexpr(planes):
                    sK[p][(r, c, wg)] = k[2 * p]
                    sK[p][(r, c + 1, wg)] = k[2 * p + 1]
                    sVt[p][(c, r, wg)] = v[2 * p]
                    sVt[p][(c + 1, r, wg)] = v[2 * p + 1]
            cute.arch.fence_proxy("async.shared", space="cta")
            cute.arch.barrier(barrier_id=1 + wg, number_of_threads=WG_THREADS)

            # S = Q K^T
            acc_s.fill(0.0)
            q_inv = _split_all(scheme, q_raw, tAq, self.head_dim // 16)
            cute.nvgpu.warpgroup.fence()
            _mma_chain(accumulate, mma_s, acc_s, tAq, tBk, self.head_dim // 16, wg)
            cute.nvgpu.warpgroup.commit_group()
            cute.nvgpu.warpgroup.wait_group(0)

            # masked softmax (base 2)
            neg_inf = cutlass.Float32(float("-inf"))
            log2e = cutlass.Float32(LOG2E)
            scale_log2 = scale * log2e
            s_factor = _row_factors(scale_log2, q_inv, k_inv)
            row_max = [neg_inf, neg_inf]
            for i in cutlass.range_constexpr(cute.size(acc_s)):
                jj = col0 + frag_col(i)
                b = mBias[(atom, cutlass.min(jj, slots - 1))]
                b = cutlass.select_(jj < slots, b * log2e, neg_inf)
                h = (i // 2) % 2
                v = acc_s[i] * s_factor[h] + b
                acc_s[i] = v
                row_max[h] = cute.arch.fmax(row_max[h], v)
            for h in cutlass.range_constexpr(2):
                row_max[h] = quad_max(row_max[h])
            row_sum = [cutlass.Float32(0.0), cutlass.Float32(0.0)]
            for i in cutlass.range_constexpr(cute.size(acc_s)):
                h = (i // 2) % 2
                e = cute.math.exp2(acc_s[i] - row_max[h], fastmath=True)
                acc_s[i] = e
                row_sum[h] = row_sum[h] + e
            for h in cutlass.range_constexpr(2):
                row_sum[h] = quad_sum(row_sum[h])

            # O = P V
            acc_o.fill(0.0)
            p_inv = _split_all(scheme, acc_s, tAp, TILE_M // 16)
            cute.nvgpu.warpgroup.fence()
            _mma_chain(accumulate, mma_o, acc_o, tAp, tBv, TILE_M // 16, wg)
            cute.nvgpu.warpgroup.commit_group()
            cute.nvgpu.warpgroup.wait_group(0)
            o_factor = _row_factors(cutlass.Float32(1.0), p_inv, v_inv)
            inv = [o_factor[0] / row_sum[0], o_factor[1] / row_sum[1]]
            for i in cutlass.range_constexpr(cute.size(acc_o)):
                h = (i // 2) % 2
                if row_ok[h]:
                    mO[(row_buf[h], base + frag_col(i))] = acc_o[i] * inv[h]

    # Exchange buffer slots (each 64 * head_dim elements per plane).
    _Q, _QT, _DO, _DOT, _K, _V, _KT = range(7)
    _EXCHANGE = 7

    class AttentionCoreGradSm90:
        """``dQKV [rows, 3d]`` from ``QKV [rows, 3d]`` and ``dO [rows, d]``; CTA = (atom, head)."""

        def __init__(self, d_model: int, head_dim: int, scheme=None) -> None:
            self.scheme = Bf16x6 if scheme is None else scheme
            self.d = d_model
            self.head_dim = head_dim
            self.heads = d_model // head_dim
            self.buf = TILE_M * head_dim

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
            """Launch backward on ``stream`` and write ``mDQKV`` and per-head ``mDB``."""
            dt = self.scheme.dtype
            l_rows = sm90_utils.make_smem_layout_b(
                LayoutEnum.ROW_MAJOR, (TILE_M, TILE_M, self.head_dim), dt, 1
            )
            l_cols = sm90_utils.make_smem_layout_b(
                LayoutEnum.ROW_MAJOR, (TILE_M, self.head_dim, TILE_M), dt, 1
            )
            rmem = warpgroup_mma.OperandSource.RMEM
            mma_hd = self.scheme.make_mma(self.head_dim, rmem)
            mma_s = self.scheme.make_mma(TILE_M, rmem)
            ex_cosize = _EXCHANGE * self.buf

            self.shared_storage = _storage(
                dt,
                self.scheme.planes,
                (("e", ex_cosize),),
                extra=(("stats", cute.struct.MemRange[cutlass.Float32, 2 * TILE_M]),),
            )
            atoms = mUnpack.shape[0]
            rows = mQKV.shape[0]
            grid = atoms * self.heads + cute.ceil_div(rows - atoms, ZERO_ROWS)
            self.kernel(
                mQKV,
                mQKVbias,
                mDO,
                mUnpack,
                mBias,
                mPack,
                mDQKV,
                mDB,
                scale,
                mma_hd,
                mma_s,
                l_rows,
                l_cols,
            ).launch(grid=[grid, 1, 1], block=[THREADS, 1, 1], cluster=(1, 1, 1), stream=stream)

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
            mma_hd: cute.TiledMma,
            mma_s: cute.TiledMma,
            l_rows: cute.ComposedLayout,
            l_cols: cute.ComposedLayout,
        ) -> None:
            """Compute gradients for one atom and head, or zero unused packed rows."""
            tidx, _, _ = cute.arch.thread_idx()
            bidx, _, _ = cute.arch.block_idx()
            work = mUnpack.shape[0] * self.heads
            if bidx >= work:
                zero_slack_rows(mUnpack, mPack, mDQKV, bidx - work, tidx, 3 * self.d)
            else:
                self._grad(
                    mQKV,
                    mQKVbias,
                    mDO,
                    mUnpack,
                    mBias,
                    mDQKV,
                    mDB,
                    scale,
                    mma_hd,
                    mma_s,
                    l_rows,
                    l_cols,
                    bidx // self.heads,
                    bidx % self.heads,
                    tidx,
                )

        @cute.jit
        def _grad(
            self,
            mQKV,
            mQKVbias,
            mDO,
            mUnpack,
            mBias,
            mDQKV,
            mDB,
            scale,
            mma_hd,
            mma_s,
            l_rows,
            l_cols,
            atom,
            head,
            tidx,
        ):
            dt = self.scheme.dtype
            planes = self.scheme.planes
            d = self.d
            warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
            wg = warp_idx // 4
            wg_tidx = tidx % WG_THREADS
            lane = tidx % 32
            row0 = (warp_idx % 4) * 16 + lane // 4
            col0 = (lane % 4) * 2
            slots = mUnpack.shape[1]

            storage = SmemAllocator().allocate(self.shared_storage)
            exch = [getattr(storage, f"e{p}") for p in range(planes)]
            tmax = storage.tmax.get_tensor(cute.make_layout(TILE_MAX_SLOTS))

            def ex(slot, layout):
                return [
                    cute.make_tensor(
                        cute.recast_ptr(e.data_ptr() + slot * self.buf, layout.inner, dtype=dt),
                        layout.outer,
                    )
                    for e in exch
                ]

            sQ, sQt = ex(_Q, l_rows), ex(_QT, l_cols)
            sdO, sdOt = ex(_DO, l_rows), ex(_DOT, l_cols)
            sK, sV, sKt = ex(_K, l_rows), ex(_V, l_rows), ex(_KT, l_cols)
            stat_l = storage.stats.get_tensor(cute.make_layout(TILE_M))
            stat_d = cute.make_tensor(storage.stats.data_ptr() + TILE_M, cute.make_layout(TILE_M))

            thr_hd = mma_hd.get_slice(wg_tidx)
            thr_s = mma_s.get_slice(wg_tidx)
            acc_a = _acc(thr_hd, self.head_dim)  # wg0: Q ; wg1: K
            acc_b = _acc(thr_hd, self.head_dim)  # wg0: dO; wg1: V
            acc_s = _acc(thr_s, TILE_M)
            acc_t = _acc(thr_s, TILE_M)
            acc_c = _acc(thr_hd, self.head_dim)  # wg0: dQ; wg1: dV
            acc_d = _acc(thr_hd, self.head_dim)  # wg1: dK
            tA_h0 = _frag_a(mma_s, self.head_dim, planes)
            tA_h1 = _frag_a(mma_s, self.head_dim, planes)
            tA_60 = _frag_a(mma_hd, TILE_M, planes)
            tA_61 = _frag_a(mma_hd, TILE_M, planes)

            def frag_b(mma, thr, buffers):
                return [mma.make_fragment_B(thr.partition_B(buffers[p])) for p in range(planes)]

            tB_K = frag_b(mma_s, thr_s, sK)
            tB_V = frag_b(mma_s, thr_s, sV)
            tB_Q = frag_b(mma_s, thr_s, sQ)
            tB_dO = frag_b(mma_s, thr_s, sdO)
            tB_Kt = frag_b(mma_hd, thr_hd, sKt)
            tB_Qt = frag_b(mma_hd, thr_hd, sQt)
            tB_dOt = frag_b(mma_hd, thr_hd, sdOt)
            mma_hd.set(cute.nvgpu.warpgroup.Field.ACCUMULATE, True)
            mma_s.set(cute.nvgpu.warpgroup.Field.ACCUMULATE, True)

            buf0, buf1, ok0, ok1 = load_row_slots(mUnpack, atom, row0)
            row_buf = [buf0, buf1]
            row_ok = [ok0, ok1]
            neg_inf = cutlass.Float32(float("-inf"))
            log2e = cutlass.Float32(LOG2E)
            scale_log2 = scale * log2e
            zero = cutlass.Float32(0.0)
            base = head * self.head_dim + col0

            # Load this thread's rows of [Q | dO] (wg0) or [K | V] (wg1)
            if wg == 0:
                for i in cutlass.range_constexpr(cute.size(acc_a)):
                    h = (i // 2) % 2
                    c = base + frag_col(i)
                    acc_a[i] = cutlass.select_(row_ok[h], mQKV[(row_buf[h], c)] + mQKVbias[c], zero)
                    acc_b[i] = cutlass.select_(row_ok[h], mDO[(row_buf[h], c)], zero)
            else:
                for i in cutlass.range_constexpr(cute.size(acc_a)):
                    h = (i // 2) % 2
                    c = base + frag_col(i)
                    acc_a[i] = cutlass.select_(
                        row_ok[h], mQKV[(row_buf[h], d + c)] + mQKVbias[d + c], zero
                    )
                    acc_b[i] = cutlass.select_(
                        row_ok[h], mQKV[(row_buf[h], 2 * d + c)] + mQKVbias[2 * d + c], zero
                    )
            # Attention score bias for this thread's two key rows in warpgroup 1.
            row_bias = [
                cutlass.select_(
                    row0 + 8 * h < slots,
                    mBias[(atom, cutlass.min(row0 + 8 * h, slots - 1))] * log2e,
                    neg_inf,
                )
                for h in range(2)
            ]
            self._exchange(
                wg, warp_idx % 4, row0, col0, acc_a, acc_b, sQ, sQt, sdO, sdOt, sK, sV, sKt, tmax
            )
            # Tile inverses [Q, dO, K, V] (scaled schemes), published before the exchange barrier.
            tile_inv = [None, None, None, None]
            if cutlass.const_expr(self.scheme.scaled):
                tile_inv = [tile_scale(tmax, slot)[1] for slot in range(4)]

            if wg == 0:
                self._query_major(
                    mBias,
                    atom,
                    slots,
                    col0,
                    row0,
                    scale,
                    scale_log2,
                    neg_inf,
                    acc_a,
                    acc_b,
                    acc_s,
                    acc_t,
                    acc_c,
                    tA_h0,
                    tA_h1,
                    tA_60,
                    tB_K,
                    tB_V,
                    tB_Kt,
                    mma_s,
                    mma_hd,
                    stat_l,
                    stat_d,
                    tile_inv,
                )
                for i in cutlass.range_constexpr(cute.size(acc_c)):
                    h = (i // 2) % 2
                    if row_ok[h]:
                        mDQKV[(row_buf[h], base + frag_col(i))] = acc_c[i]
            else:
                self._key_major(
                    mDB,
                    atom,
                    head,
                    slots,
                    row0,
                    row_bias,
                    col0,
                    scale,
                    scale_log2,
                    acc_a,
                    acc_b,
                    acc_s,
                    acc_t,
                    acc_c,
                    acc_d,
                    tA_h0,
                    tA_h1,
                    tA_60,
                    tA_61,
                    tB_Q,
                    tB_dO,
                    tB_dOt,
                    tB_Qt,
                    mma_s,
                    mma_hd,
                    stat_l,
                    stat_d,
                    tile_inv,
                )
                for i in cutlass.range_constexpr(cute.size(acc_c)):
                    h = (i // 2) % 2
                    if row_ok[h]:
                        c = base + frag_col(i)
                        mDQKV[(row_buf[h], d + c)] = acc_d[i]
                        mDQKV[(row_buf[h], 2 * d + c)] = acc_c[i]

        @cute.jit
        def _exchange(
            self, wg, warp, row0, col0, acc_a, acc_b, sQ, sQt, sdO, sdOt, sK, sV, sKt, tmax
        ):
            """Publish the K-major planes every product reads from shared memory.

            A scaled scheme first reduces the maxima of this warpgroup's two tiles
            (slots ``2 wg`` and ``2 wg + 1`` of ``tmax``: Q, dO for warpgroup 0;
            K, V for warpgroup 1) and splits each tile with its one scale.
            """
            scheme = self.scheme
            split_pair = scheme.split_pair
            planes = scheme.planes
            a_scale = b_scale = None
            if cutlass.const_expr(scheme.scaled):
                _publish_tile_max(tmax, 2 * wg, acc_a, warp)
                _publish_tile_max(tmax, 2 * wg + 1, acc_b, warp)
                cute.arch.barrier(barrier_id=2 + wg, number_of_threads=WG_THREADS)
                a_scale = tile_scale(tmax, 2 * wg)[0]
                b_scale = tile_scale(tmax, 2 * wg + 1)[0]
            if wg == 0:
                for j in cutlass.range_constexpr(cute.size(acc_a) // 2):
                    i0 = 2 * j
                    r = row0 + frag_row(i0)
                    c = col0 + frag_col(i0)
                    q = split_pair(acc_a[i0], acc_a[i0 + 1], a_scale)
                    g = split_pair(acc_b[i0], acc_b[i0 + 1], b_scale)
                    for p in cutlass.range_constexpr(planes):
                        sQ[p][(r, c, 0)] = q[2 * p]
                        sQ[p][(r, c + 1, 0)] = q[2 * p + 1]
                        sQt[p][(c, r, 0)] = q[2 * p]
                        sQt[p][(c + 1, r, 0)] = q[2 * p + 1]
                        sdO[p][(r, c, 0)] = g[2 * p]
                        sdO[p][(r, c + 1, 0)] = g[2 * p + 1]
                        sdOt[p][(c, r, 0)] = g[2 * p]
                        sdOt[p][(c + 1, r, 0)] = g[2 * p + 1]
            else:
                for j in cutlass.range_constexpr(cute.size(acc_a) // 2):
                    i0 = 2 * j
                    r = row0 + frag_row(i0)
                    c = col0 + frag_col(i0)
                    k = split_pair(acc_a[i0], acc_a[i0 + 1], a_scale)
                    v = split_pair(acc_b[i0], acc_b[i0 + 1], b_scale)
                    for p in cutlass.range_constexpr(planes):
                        sK[p][(r, c, 0)] = k[2 * p]
                        sK[p][(r, c + 1, 0)] = k[2 * p + 1]
                        sKt[p][(c, r, 0)] = k[2 * p]
                        sKt[p][(c + 1, r, 0)] = k[2 * p + 1]
                        sV[p][(r, c, 0)] = v[2 * p]
                        sV[p][(r, c + 1, 0)] = v[2 * p + 1]
            cute.arch.fence_proxy("async.shared", space="cta")
            cute.arch.barrier(barrier_id=1, number_of_threads=THREADS)

        @cute.jit
        def _query_major(
            self,
            mBias,
            atom,
            slots,
            col0,
            row0,
            scale,
            scale_log2,
            neg_inf,
            acc_q,
            acc_do,
            acc_s,
            acc_t,
            acc_dq,
            tA_h0,
            tA_h1,
            tA_60,
            tB_K,
            tB_V,
            tB_Kt,
            mma_s,
            mma_hd,
            stat_l,
            stat_d,
            tile_inv,
        ):
            """Warpgroup 0: S, P, dP, D (published), dS and dQ (scaled)."""
            scheme = self.scheme
            accumulate = scheme.accumulate
            log2e = cutlass.Float32(LOG2E)
            k_inv, v_inv = tile_inv[2], tile_inv[3]
            # S = Q K^T and dP = dO V^T, one batch.
            acc_s.fill(0.0)
            acc_t.fill(0.0)
            q_inv = _split_all(scheme, acc_q, tA_h0, self.head_dim // 16)
            do_inv = _split_all(scheme, acc_do, tA_h1, self.head_dim // 16)
            cute.nvgpu.warpgroup.fence()
            _mma_chain(accumulate, mma_s, acc_s, tA_h0, tB_K, self.head_dim // 16)
            _mma_chain(accumulate, mma_s, acc_t, tA_h1, tB_V, self.head_dim // 16)
            cute.nvgpu.warpgroup.commit_group()
            cute.nvgpu.warpgroup.wait_group(0)
            s_factor = _row_factors(scale_log2, q_inv, k_inv)
            dp_factor = _row_factors(None, do_inv, v_inv)
            row_max = [neg_inf, neg_inf]
            for i in cutlass.range_constexpr(cute.size(acc_s)):
                j = col0 + frag_col(i)
                b = mBias[(atom, cutlass.min(j, slots - 1))]
                b = cutlass.select_(j < slots, b * log2e, neg_inf)
                h = (i // 2) % 2
                v = acc_s[i] * s_factor[h] + b
                acc_s[i] = v
                row_max[h] = cute.arch.fmax(row_max[h], v)
            for h in cutlass.range_constexpr(2):
                row_max[h] = quad_max(row_max[h])
            row_sum = [cutlass.Float32(0.0), cutlass.Float32(0.0)]
            for i in cutlass.range_constexpr(cute.size(acc_s)):
                h = (i // 2) % 2
                e = cute.math.exp2(acc_s[i] - row_max[h], fastmath=True)
                acc_s[i] = e
                row_sum[h] = row_sum[h] + e
            for h in cutlass.range_constexpr(2):
                row_sum[h] = quad_sum(row_sum[h])
            inv = [cutlass.Float32(1.0) / row_sum[0], cutlass.Float32(1.0) / row_sum[1]]
            dsum = [cutlass.Float32(0.0), cutlass.Float32(0.0)]
            for i in cutlass.range_constexpr(cute.size(acc_s)):
                h = (i // 2) % 2
                p = acc_s[i] * inv[h]
                acc_s[i] = p
                if cutlass.const_expr(dp_factor is not None):
                    acc_t[i] = acc_t[i] * dp_factor[h]
                dsum[h] = dsum[h] + p * acc_t[i]
            for h in cutlass.range_constexpr(2):
                dsum[h] = quad_sum(dsum[h])
            if col0 == 0:
                for h in cutlass.range_constexpr(2):
                    stat_l[row0 + 8 * h] = row_max[h] + cute.math.log2(row_sum[h], fastmath=False)
                    stat_d[row0 + 8 * h] = dsum[h]
            cute.arch.barrier_arrive(barrier_id=4, number_of_threads=THREADS)
            # dS = P (dP - D); dQ = scale dS K
            for i in cutlass.range_constexpr(cute.size(acc_s)):
                h = (i // 2) % 2
                acc_t[i] = acc_s[i] * (acc_t[i] - dsum[h])
            acc_dq.fill(0.0)
            ds_inv = _split_all(scheme, acc_t, tA_60, TILE_M // 16)
            cute.nvgpu.warpgroup.fence()
            _mma_chain(accumulate, mma_hd, acc_dq, tA_60, tB_Kt, TILE_M // 16)
            cute.nvgpu.warpgroup.commit_group()
            cute.nvgpu.warpgroup.wait_group(0)
            dq_factor = _row_factors(scale, ds_inv, k_inv)
            for i in cutlass.range_constexpr(cute.size(acc_dq)):
                acc_dq[i] = acc_dq[i] * dq_factor[(i // 2) % 2]

        @cute.jit
        def _key_major(
            self,
            mDB,
            atom,
            head,
            slots,
            row0,
            row_bias,
            col0,
            scale,
            scale_log2,
            acc_k,
            acc_v,
            acc_st,
            acc_dpt,
            acc_dv,
            acc_dk,
            tA_h0,
            tA_h1,
            tA_60,
            tA_61,
            tB_Q,
            tB_dO,
            tB_dOt,
            tB_Qt,
            mma_s,
            mma_hd,
            stat_l,
            stat_d,
            tile_inv,
        ):
            """Warpgroup 1: S^T, dP^T, then P^T, dS^T, dV and dK (scaled)."""
            scheme = self.scheme
            accumulate = scheme.accumulate
            q_inv, do_inv = tile_inv[0], tile_inv[1]
            acc_st.fill(0.0)
            acc_dpt.fill(0.0)
            k_inv = _split_all(scheme, acc_k, tA_h0, self.head_dim // 16)
            v_inv = _split_all(scheme, acc_v, tA_h1, self.head_dim // 16)
            cute.nvgpu.warpgroup.fence()
            _mma_chain(accumulate, mma_s, acc_st, tA_h0, tB_Q, self.head_dim // 16)
            _mma_chain(accumulate, mma_s, acc_dpt, tA_h1, tB_dO, self.head_dim // 16)
            cute.nvgpu.warpgroup.commit_group()
            cute.nvgpu.warpgroup.wait_group(0)
            cute.arch.barrier(barrier_id=4, number_of_threads=THREADS)
            st_factor = _row_factors(scale_log2, k_inv, q_inv)
            dpt_factor = _row_factors(None, v_inv, do_inv)
            for i in cutlass.range_constexpr(cute.size(acc_st)):
                h = (i // 2) % 2
                c = col0 + frag_col(i)
                logit = acc_st[i] * st_factor[h] + row_bias[h] - stat_l[c]
                p = cute.math.exp2(logit, fastmath=True)
                acc_st[i] = p
                if cutlass.const_expr(dpt_factor is not None):
                    acc_dpt[i] = acc_dpt[i] * dpt_factor[h]
                acc_dpt[i] = p * (acc_dpt[i] - stat_d[c])
            _write_bias_grad(mDB, atom, head, slots, row0, col0, acc_dpt)
            acc_dv.fill(0.0)
            acc_dk.fill(0.0)
            pt_inv = _split_all(scheme, acc_st, tA_60, TILE_M // 16)
            dst_inv = _split_all(scheme, acc_dpt, tA_61, TILE_M // 16)
            cute.nvgpu.warpgroup.fence()
            _mma_chain(accumulate, mma_hd, acc_dv, tA_60, tB_dOt, TILE_M // 16)
            _mma_chain(accumulate, mma_hd, acc_dk, tA_61, tB_Qt, TILE_M // 16)
            cute.nvgpu.warpgroup.commit_group()
            cute.nvgpu.warpgroup.wait_group(0)
            dv_factor = _row_factors(None, pt_inv, do_inv)
            if cutlass.const_expr(dv_factor is not None):
                for i in cutlass.range_constexpr(cute.size(acc_dv)):
                    acc_dv[i] = acc_dv[i] * dv_factor[(i // 2) % 2]
            dk_factor = _row_factors(scale, dst_inv, q_inv)
            for i in cutlass.range_constexpr(cute.size(acc_dk)):
                acc_dk[i] = acc_dk[i] * dk_factor[(i // 2) % 2]


__all__ = ("CUTE_AVAILABLE",)
