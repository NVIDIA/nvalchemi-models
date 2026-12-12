# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""SM90 dense FP16x3 Conv1 dX: batched real and private N128 complex outputs.

The native adapter owns preparation and route selection. This module consumes
immutable within-K16-permuted banks and never rewrites route descriptors.
"""

from __future__ import annotations

import copy
import threading

import torch

from nvalchemi_models._kernels.fastf32._compilation import compile_kernel
from nvalchemi_models.models.uma._kernels.sm90.conv1.common import CUTE_AVAILABLE, _device_info

if CUTE_AVAILABLE:
    import cuda.bindings.driver as cuda
    import cutlass
    import cutlass.cute as cute  # noqa: PLR0402 - matches CuTe DSL examples
    import cutlass.pipeline as pipeline  # noqa: PLR0402 - matches CuTe DSL examples
    import cutlass.utils.hopper_helpers as sm90_utils
    from cutlass.cute.nvgpu import OperandMajorMode
    from cutlass.cute.nvgpu.cache_policy import CachePolicy
    from cutlass.cute.runtime import from_dlpack, make_fake_stream
    from cutlass.memory import SmemAllocator
    from cutlass.tensor_utils import LayoutEnum

    from nvalchemi_models.models.uma._kernels.common.row_scaling import row_unscale_factor

    warpgroup = cute.nvgpu.warpgroup
    cpasync = cute.nvgpu.cpasync

    def _output_evict_first_policy(*, loc=None, ip=None):
        policy = CachePolicy(
            fraction=1.0,
            primary_priority=cute.CacheEvictionPriority.EVICT_FIRST,
        )
        return cutlass.Int64(policy.ir_value())

    def _weight_evict_last_policy(*, loc=None, ip=None):
        policy = CachePolicy(
            fraction=1.0,
            primary_priority=cute.CacheEvictionPriority.EVICT_LAST,
        )
        return cutlass.Int64(policy.ir_value())

    PATH = 128
    PACKED_BLOCKS = 60

    BM = 128
    BN = 128
    BK = 32
    MMA_K = 16
    KB_PER_STEP = BK // MMA_K
    THREADS = 256
    NUM_WG = THREADS // 128

    @cute.jit
    def _load_row_scale_pair(mRowScale, row0, coords, permute_rows: cutlass.Constexpr):
        scales = None
        if cutlass.const_expr(mRowScale is not None):
            r0 = coords[0][0]
            r1 = coords[2][0]
            if cutlass.const_expr(permute_rows):
                r0 = (r0 & ~5) | ((r0 & 1) << 2) | ((r0 & 4) >> 2)
                r1 = (r1 & ~5) | ((r1 & 1) << 2) | ((r1 & 4) >> 2)
            last = mRowScale.shape[0] - 1
            i0 = cutlass.max(cutlass.Int32(0), cutlass.min(row0 + r0, last))
            i1 = cutlass.max(cutlass.Int32(0), cutlass.min(row0 + r1, last))
            scales = (mRowScale[i0], mRowScale[i1])
        return scales

    @cute.jit
    def _load_row_scale_pair_affine(mRowScale, row0, coords, permute_rows: cutlass.Constexpr):
        # Epi4/Role's fixed C fragment pairs rows r and r+8. The dense
        # bit0/bit2 swap commutes with +8. Keep both independent tail clamps.
        scales = None
        if cutlass.const_expr(mRowScale is not None):
            r0 = coords[0][0]
            if cutlass.const_expr(permute_rows):
                r0 = (r0 & ~5) | ((r0 & 1) << 2) | ((r0 & 4) >> 2)
            last = mRowScale.shape[0] - 1
            unclamped0 = row0 + r0
            i0 = cutlass.max(cutlass.Int32(0), cutlass.min(unclamped0, last))
            i1 = cutlass.max(cutlass.Int32(0), cutlass.min(unclamped0 + 8, last))
            scales = (mRowScale[i0], mRowScale[i1])
        return scales

    @cute.jit
    def _scale_a_values(values, row_scales):
        if cutlass.const_expr(row_scales is None):
            return values * cutlass.Float32(256.0)
        else:
            scaled = cute.make_rmem_tensor(values.shape, cutlass.Float32)
            for i in cutlass.range_constexpr(cute.size(scaled)):
                scaled[i] = values[i] * row_scales[(i // 2) % 2]
            return scaled.load()

    @cute.jit
    def _unscale_acc(acc, row_scales):
        if cutlass.const_expr(row_scales is None):
            acc.store(acc.load() * cutlass.Float32(1.0 / 65536.0))
        else:
            factors = (row_unscale_factor(row_scales[0]), row_unscale_factor(row_scales[1]))
            for i in cutlass.range_constexpr(cute.size(acc)):
                acc[i] = acc[i] * factors[(i // 2) % 2]

    @cute.jit
    def _complex_scale_anchor(anchor, factor0, factor1):
        # One common rounded t0 is retained for both Gaussian 3M joins.
        factors = (factor0, factor1)
        for i in cutlass.range_constexpr(cute.size(anchor)):
            anchor[i] = cute.math.mul(
                anchor[i],
                factors[(i // 2) % 2],
                rounding=cute.math.RoundingMode.NEAREST_EVEN,
                ftz=False,
            )

    @cute.jit
    def _complex_fma_join(dest, anchor, factor0, factor1, subtract: cutlass.Constexpr):
        # dest still holds its original unscaled WGMMA sum. This intentionally
        # rounds its scale-and-join once, rather than rounding the product first.
        factors = (factor0, factor1)
        for i in cutlass.range_constexpr(cute.size(dest)):
            value = dest[i]
            if cutlass.const_expr(subtract):
                value = -value
            dest[i] = cute.math.fma(
                value,
                factors[(i // 2) % 2],
                anchor[i],
                rounding=cute.math.RoundingMode.NEAREST_EVEN,
                ftz=False,
            )

    @cute.jit
    def _fused_next_scale_descriptor(
        next_job, n_tiles, job_q, job_error, n2, bidy_i, l2, gy, current_descriptor
    ):
        # The current job has already advanced q/error. Reuse that recurrence
        # for its successor instead of dividing twice to reconstruct it.
        descriptor = current_descriptor
        if next_job < n_tiles:
            descriptor = bidy_i + (next_job - job_q) * gy
            if job_error + n2 >= n_tiles:
                descriptor = l2 + job_q * (2 * gy)
        return descriptor

    class PackConv1Weights:
        """Immutable, bit-preserving rearrangement into complete BK32 B stages."""

        def __init__(self, leaf):
            self.num_d = leaf.num_d
            self.n = leaf.bn
            self.n_div = PATH // self.n if self.n < PATH else 1
            self.k_steps = leaf.k_steps
            self.sets = leaf.num_b
            self.base = leaf.base[0]
            self.set_stride = leaf.base[1] - leaf.base[0] if leaf.num_b > 1 else 0
            self.source_stride = leaf.stride_s[0]
            self.elements = self.num_d * self.k_steps * self.sets * self.n * (2 * BK)

        @cute.jit
        def __call__(
            self,
            big: cute.Tensor,
            small: cute.Tensor,
            packed: cute.Tensor,
            stream: cuda.CUstream,
        ):
            self.kernel(big, small, packed).launch(
                grid=(cute.ceil_div(self.elements, 256), 1, 1),
                block=(256, 1, 1),
                stream=stream,
            )

        @cute.kernel
        def kernel(self, big: cute.Tensor, small: cute.Tensor, packed: cute.Tensor):
            tid, _, _ = cute.arch.thread_idx()
            bid, _, _ = cute.arch.block_idx()
            element = bid * 256 + tid
            if element < self.elements:
                packed_k = element % (2 * BK)
                kk = packed_k % BK
                n = (element // (2 * BK)) % self.n
                bset = (element // (2 * BK * self.n)) % self.sets
                k_step = (element // (2 * BK * self.n * self.sets)) % self.k_steps
                d = element // (2 * BK * self.n * self.sets * self.k_steps)
                source = k_step // (PATH // BK)
                source_k = (k_step % (PATH // BK)) * BK + kk
                block = (
                    self.base
                    + bset * self.set_stride
                    + source * self.source_stride
                    + d // self.n_div
                )
                source_n = n + (d % self.n_div) * self.n
                if packed_k < BK:
                    packed[(d, k_step, bset, n, packed_k)] = big[(block, source_n, source_k)]
                else:
                    packed[(d, k_step, bset, n, packed_k)] = small[(block, source_n, source_k)]

    class Conv1DxLeaf:
        """One of the three dX leaves, fully described by compile-time constants."""

        def __init__(
            self,
            *,
            num_a,
            num_b,
            s_count,
            base,
            stride_s,
            groups,
            num_d,
            d_mult,
            num_acc,
            out_specs,
            stages,
            hold_chunks=0,
            bn=BN,
            routed=True,
            partial_sum=False,
            dedicated_producer=False,
            bm=128,
            producer_regs=24,
            consumer_regs=240,
            reuse_complex_sources=False,
        ):
            self.bm = bm
            self.num_wg = bm // 64
            self.threads = self.num_wg * 128
            self.producer_regs = producer_regs
            self.consumer_regs = consumer_regs
            self.reuse_complex_sources = reuse_complex_sources
            self.routed = routed
            self.partial_sum = partial_sum
            self.dedicated_producer = dedicated_producer
            self.num_a = num_a  # A tiles TMA'd per stage (1 real / 2 complex)
            self.num_b = num_b  # B block sets per stage (2 real / 3 complex)
            self.s_count = s_count  # source blocks along K
            self.base = base  # per-set packed-block base index
            self.stride_s = stride_s  # per-set packed-block stride over s
            self.groups = groups  # ((combo, uses), ...)
            self.num_d = num_d  # gridDim.x
            self.d_mult = d_mult  # destination block = d_mult * blockIdx.x
            self.num_acc = num_acc  # FP32 accumulators held in registers
            self.out_specs = out_specs  # ((col_delta, dest_acc, ((acc, sign),..)),..)
            self.stages = stages
            # Native WGMMA N.  dm0's two destination blocks are adjacent in the
            # packed weight array, so they fuse into one wgmma.m64n256k16 instead of
            # two m64n128k16: half the WGMMA instructions, half the wgmma.fence /
            # A-fragment register reads, and half the TMA descriptors per slab for
            # the same MAC count and the same 128 accumulator registers.
            self.bn = bn
            self.blk_div = max(1, bn // PATH)
            # Deferred-store schedule.  The epilogue's 128 KB burst is the single
            # largest non-MMA cost per m-tile (NCU: Compute(SM) 90.8 / 86.5 / 75.7 %
            # maps to one fixed ~6 kcycle serial tail per tile on all three leaves).
            # A leaf with spare registers keeps the *second* bn/2 columns of the
            # result live and dribbles them out across the first ``hold_chunks``
            # k-steps of the following m-tile, where the store queue drains under
            # the shadow of the WGMMAs instead of in front of them.
            self.hold_chunks = hold_chunks
            self.hold_n = (bn // 2) // hold_chunks if hold_chunks else 64

            self.k_steps = s_count * (PATH // BK)
            self.a_off = (0,) if num_a == 1 else (0, self.k_steps)
            self.a_slots = stages * num_a
            self.b_slots = stages * num_b
            self.buffer_align_bytes = 1024

        @cute.jit
        def _row_descriptor(self, table, descriptor: cutlass.Int32, rows: cutlass.Int32):
            row = descriptor * self.bm
            valid = cutlass.min(cutlass.Int32(self.bm), rows - row)
            route = cutlass.Int32(0)
            if cutlass.const_expr(self.routed):
                valid = cute.arch.make_warp_uniform(table[(descriptor, 1)])
                row = cutlass.Int32(0)
                if valid > 0:
                    row = cute.arch.make_warp_uniform(table[(descriptor, 0)])
                    route = cute.arch.make_warp_uniform(table[(descriptor, 2)])
            return row, valid, route

        # ------------------------------------------------------------------ host

        # ---------------------------------------------------------------- device

        @cute.jit
        def _lds_a_frag(
            self,
            dst: cute.Tensor,
            a_base: cutlass.Int32,
            stage: cutlass.Int32,
            plane: cutlass.Constexpr,
            kb: cutlass.Constexpr,
        ):
            # Raw FP32 bits travel through two public m8n8.b16.x4 loads. For
            # physical lane c=lane%4, registers now own K=[c,c+4,c+8,c+12].
            # Setup applies the same permutation to each immutable K16 B block.
            ldsm = cute.make_copy_atom(
                cute.nvgpu.warp.LdMatrix8x8x16bOp(False, 4),
                cutlass.Uint16,
            )
            stage_base = a_base + stage * (self.num_a * self.bm * BK * 4)
            tmp = cute.make_rmem_tensor((4,), cutlass.Float32)
            tmp_bits = cute.recast_tensor(tmp, cutlass.Uint16)
            for v2 in cutlass.range_constexpr(2):
                addr = (stage_base ^ (32 * v2 + 64 * kb)) + plane * (self.bm * BK * 4)
                src = cute.make_tensor(
                    cute.make_ptr(
                        cutlass.Uint16,
                        addr,
                        cutlass.AddressSpace.smem,
                        assumed_align=16,
                    ),
                    cute.make_layout(8),
                )
                cute.copy(ldsm, src, tmp_bits)
                # Matrix order is row0/K0, row8/K0, row0/K4, row8/K4.
                # Register-only renaming restores the existing row/value order.
                dst[4 * v2 + 0] = tmp[0]
                dst[4 * v2 + 1] = tmp[2]
                dst[4 * v2 + 2] = tmp[1]
                dst[4 * v2 + 3] = tmp[3]

        @cute.jit
        def _split_a_reuse(
            self,
            tCsA: cute.Tensor,
            rSrcReal: cute.Tensor,
            rSrcImag: cute.Tensor,
            rHigh: cute.Tensor,
            rLow: cute.Tensor,
            kb: cutlass.Int32,
            stage: cutlass.Int32,
            gi: cutlass.Constexpr,
            a_base: cutlass.Int32 = 0,
            manual: cutlass.Constexpr = False,
            row_scales=None,
        ):
            # Imaginary, real, then sum: retain one FP32 fragment. Dense complex1
            # caches 256*x; power-of-two scaling makes fl(256*re + 256*im) equal
            # 256*fl(re + im) bit for bit, so the t0 source is unchanged.
            if cutlass.const_expr(gi == 1):
                if cutlass.const_expr(manual):
                    self._lds_a_frag(rSrcImag, a_base, stage, 1, kb)
                    values = rSrcImag.load()
                else:
                    values = tCsA[(None, None, kb, stage * self.num_a + 1)].load()
                if cutlass.const_expr(manual):
                    values = _scale_a_values(values, row_scales)
                rSrcImag.store(values)
            elif cutlass.const_expr(gi == 2):
                if cutlass.const_expr(manual):
                    self._lds_a_frag(rSrcReal, a_base, stage, 0, kb)
                    values = _scale_a_values(rSrcReal.load(), row_scales)
                else:
                    values = tCsA[(None, None, kb, stage * self.num_a)].load()
                rSrcReal.store(values + rSrcImag.load())
            else:
                values = rSrcReal.load()
            if cutlass.const_expr(not manual):
                values = _scale_a_values(values, row_scales)
            high = values.to(cutlass.Float16)
            residual = values - high.to(cutlass.Float32)
            low = residual.to(cutlass.Float16)
            rHigh.store(high)
            rLow.store(low)

        @cute.jit
        def _produce(
            self,
            mainloop_pipeline,
            producer_state,
            tma_atom_a,
            mA,
            sA,
            tma_atom_packed,
            tPgPacked,
            tPsB,
            d: cutlass.Int32,
            mRowTiles: cute.Tensor,
            m_base: cutlass.Int32,
            gy: cutlass.Int32,
        ):
            # The slab counter is continuous over the whole persistent walk, so
            # slab j belongs to this block's (j // k_steps)-th m-tile at k = j %
            # k_steps.  ``k_steps`` is a compile-time constant, so both are a
            # multiply-shift pair.
            j = producer_state.count
            stage = producer_state.index
            tile_p = j // self.k_steps
            k_p = j - tile_p * self.k_steps
            m_p = m_base + tile_p * gy
            row_begin, _, _ = self._row_descriptor(mRowTiles, m_p, mA.shape[0])
            bar = mainloop_pipeline.producer_get_barrier(producer_state)

            # Rebase by the exact route row.  Heterogeneous route starts are not
            # necessarily self.bm-aligned, and floor-dividing would cross boundaries.
            mA_e = cute.domain_offset((row_begin, 0), mA)
            gA = cute.local_tile(mA_e, (self.bm, BK), (None, None))
            tAsA, tAgA = cpasync.tma_partition(
                tma_atom_a,
                0,
                cute.make_layout(1),
                cute.group_modes(sA, 0, 2),
                cute.group_modes(gA, 0, 2),
            )

            for ai in cutlass.range_constexpr(self.num_a):
                cute.copy(
                    tma_atom_a,
                    tAgA[(None, 0, self.a_off[ai] + k_p)],
                    tAsA[(None, stage * self.num_a + ai)],
                    tma_bar_ptr=bar,
                )
            # All immutable weight planes and B sets arrive in one rank-3 box.
            cute.copy(
                tma_atom_packed,
                tPgPacked[(None, k_p, d)],
                tPsB[(None, stage)],
                tma_bar_ptr=bar,
            )

    class Conv1DxComplex1SplitPrefetch(Conv1DxLeaf):
        """Complex1: A2/B2 rings and two-slot asynchronous output offload."""

        def __init__(self, **kwargs):
            # A64 KiB + B96 KiB + two output32 KiB slots fit SM90 shared memory.
            kwargs["stages"] = 2
            # Dense leaves publish t0-t1 under the next tile's first WGMMA group.
            self.defer_second = kwargs.pop("defer_second", False)
            self.resident_b = kwargs.pop("resident_b", False)
            self.rA_buffers = kwargs.pop("rA_buffers", 2)
            super().__init__(**kwargs)
            self.b_stages = self.k_steps if self.resident_b else 2
            self.b_slots = self.b_stages * self.num_b * 2
            self.epi_chunks = self.bn // 64

        @cute.jit
        def __call__(
            self,
            mA: cute.Tensor,
            mPacked: cute.Tensor,
            mC: cute.Tensor,
            mRowTiles: cute.Tensor,
            grid_y_cap: cutlass.Int32,
            stream: cuda.CUstream,
            mRowScale=None,
        ):
            self.packed_a = self.s_count == 2 and not self.routed
            tiled_mma = sm90_utils.make_trivial_tiled_mma(
                cutlass.Float16,
                cutlass.Float16,
                OperandMajorMode.K,
                OperandMajorMode.K,
                cutlass.Float32,
                (self.num_wg, 1, 1),
                (64, self.bn),
                warpgroup.OperandSource.RMEM,
            )

            # Same atom family, N narrowed to one deferred chunk.  Only its C
            # partition is used (WGMMA's C layout for m64nN is the m64n(N+8k) layout
            # truncated), so the held registers and their destination addresses come
            # straight out of CuTe instead of hand-rolled address arithmetic.
            tiled_mma_h = sm90_utils.make_trivial_tiled_mma(
                cutlass.Float16,
                cutlass.Float16,
                OperandMajorMode.K,
                OperandMajorMode.K,
                cutlass.Float32,
                (self.num_wg, 1, 1),
                (64, self.hold_n),
                warpgroup.OperandSource.RMEM,
            )

            a_atom = warpgroup.make_smem_layout_atom(
                warpgroup.SmemLayoutAtomKind.K_SW128, cutlass.Float32
            )
            a_smem_layout_staged = cute.tile_to_shape(
                a_atom, (self.bm, BK, self.a_slots), order=(0, 1, 2)
            )
            b_atom = warpgroup.make_smem_layout_atom(
                warpgroup.SmemLayoutAtomKind.K_SW128, cutlass.Float16
            )
            b_smem_layout_staged = cute.tile_to_shape(
                b_atom, (self.bn, 2 * BK, self.num_b, self.b_stages), order=(0, 1, 2, 3)
            )

            a_smem_layout = cute.slice_(a_smem_layout_staged, (None, None, 0))
            b_smem_layout = cute.slice_(b_smem_layout_staged, (None, None, None, 0))

            op = cpasync.CopyBulkTensorTileG2SOp()
            if cutlass.const_expr(self.packed_a):
                # Metadata-only view of the live real/imaginary channel planes.
                source_a = cute.make_tensor(
                    mA.iterator,
                    cute.make_layout(
                        (mA.shape[0], self.s_count * PATH, self.num_a),
                        stride=(mA.stride[0], 1, self.s_count * PATH),
                    ),
                )
                a_outer = cute.coalesce(a_smem_layout_staged.outer, target_profile=(1, 1, 1))
                a_tma_staged = cute.make_composed_layout(
                    a_smem_layout_staged.inner,
                    0,
                    cute.make_layout(
                        (a_outer.shape[0], a_outer.shape[1], self.num_a, self.stages),
                        stride=(
                            a_outer.stride[0],
                            a_outer.stride[1],
                            a_outer.stride[2],
                            self.num_a * a_outer.stride[2],
                        ),
                    ),
                )
                a_tma = cute.slice_(a_tma_staged, (None, None, None, 0))
                tma_atom_a, tma_tensor_a = cpasync.make_tiled_tma_atom(
                    op, source_a, a_tma, (self.bm, BK, self.num_a)
                )
            else:
                tma_atom_a, tma_tensor_a = cpasync.make_tiled_tma_atom(
                    op, mA, a_smem_layout, (self.bm, BK)
                )
            tma_atom_packed, tma_tensor_packed = cpasync.make_tiled_tma_atom(
                op, mPacked, b_smem_layout, (self.bn, 2 * BK, self.num_b)
            )

            epi_layout = sm90_utils.make_smem_layout_epi(
                cutlass.Float32,
                LayoutEnum.ROW_MAJOR,
                (self.bm, 64),
                2,
            )
            tma_atom_c = None
            tma_tensor_c = mC
            if cutlass.const_expr(not self.routed):
                e_outer = epi_layout.outer
                epi_tma_layout = cute.make_composed_layout(
                    epi_layout.inner,
                    0,
                    cute.make_layout(
                        (e_outer.shape[0], 32, 2),
                        stride=(e_outer.stride[0], 1, self.bm * 32),
                    ),
                )
                output_view = cute.make_tensor(
                    mC.iterator,
                    cute.make_layout(
                        (mC.shape[0], 32, mC.shape[1] // 32),
                        stride=(mC.stride[0], 1, 32),
                    ),
                )
                tma_atom_c, tma_tensor_c = cpasync.make_tiled_tma_atom(
                    cpasync.CopyBulkTensorTileS2GOp(),
                    output_view,
                    epi_tma_layout,
                    (self.bm, 32, 2),
                )

            @cute.struct
            class SharedStorage:
                mainloop_pipeline_array_ptr: cute.struct.MemRange[cutlass.Int64, self.stages * 2]
                b_pipeline_array_ptr: cute.struct.MemRange[cutlass.Int64, self.b_stages * 2]
                epilogue_ready: cute.struct.MemRange[cutlass.Int64, 4]
                sA: cute.struct.Align[
                    cute.struct.MemRange[cutlass.Float32, cute.cosize(a_smem_layout_staged)],
                    self.buffer_align_bytes,
                ]
                sB: cute.struct.Align[
                    cute.struct.MemRange[cutlass.Float16, cute.cosize(b_smem_layout_staged)],
                    self.buffer_align_bytes,
                ]

            self.shared_storage = SharedStorage

            # Runtime descriptor capacity remains device-resident. One route needs
            # no descriptor allocation: row ownership follows the same BM128 grid.
            descriptor_count = cute.ceil_div(mA.shape[0], self.bm)
            if cutlass.const_expr(self.routed):
                descriptor_count = mRowTiles.shape[0]
            gy = cutlass.min(descriptor_count, grid_y_cap)

            self.kernel(
                tma_atom_a,
                tma_tensor_a,
                tma_atom_packed,
                tma_tensor_packed,
                mC,
                tiled_mma,
                tiled_mma_h,
                a_smem_layout_staged,
                b_smem_layout_staged,
                mRowTiles,
                gy,
                tma_atom_c,
                tma_tensor_c,
                epi_layout,
                mRowScale,
            ).launch(
                grid=(self.num_d, gy, 1),
                block=[self.threads + (128 if self.dedicated_producer else 0), 1, 1],
                min_blocks_per_mp=1 if self.dedicated_producer else 0,
                stream=stream,
            )
            return  # noqa: PLR1711 - explicit CuTe JIT host boundary

        @cute.kernel
        def kernel(
            self,
            tma_atom_a: cute.CopyAtom,
            mA: cute.Tensor,
            tma_atom_packed: cute.CopyAtom,
            mPacked: cute.Tensor,
            mC: cute.Tensor,
            tiled_mma: cute.TiledMma,
            tiled_mma_h: cute.TiledMma,
            a_smem_layout_staged: cute.ComposedLayout,
            b_smem_layout_staged: cute.ComposedLayout,
            mRowTiles: cute.Tensor,
            gy: cutlass.Int32,
            tma_atom_c,
            tma_tensor_c: cute.Tensor,
            epi_layout: cute.ComposedLayout,
            mRowScale=None,
        ):
            warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
            bidx, bidy, _ = cute.arch.block_idx()
            tidx, _, _ = cute.arch.thread_idx()

            d = cutlass.Int32(bidx) * self.d_mult
            bidy_i = cutlass.Int32(bidy)
            active_count = cute.ceil_div(mC.shape[0], self.bm)
            if cutlass.const_expr(self.routed):
                # Native descriptors reserve column 3. Trim only the unused suffix;
                # interior zero-valid entries remain safe predicated no-store tiles.
                active_count = mRowTiles.shape[0]
                trimming = cutlass.Boolean(True)
                while trimming:
                    if active_count > 0:
                        last_valid = cute.arch.make_warp_uniform(mRowTiles[(active_count - 1, 1)])
                        if last_valid == 0:
                            active_count = active_count - 1
                        else:
                            trimming = cutlass.Boolean(False)
                    else:
                        trimming = cutlass.Boolean(False)
            # Each CTA walks the single device-resident descriptor table.  This is
            # also the batch=1 path; no host route loop or extra launch is needed.
            n_tiles = cutlass.Int32(0)
            if bidy_i < active_count:
                n_tiles = (active_count - bidy_i + gy - 1) // gy
            total_slabs = n_tiles * self.k_steps

            # Capacity-only CTAs become inert without a host sync.  Guarding the
            # complete pipeline keeps sentinel descriptors from issuing TMA/WGMMA.
            if total_slabs > 0:
                if warp_idx == 0:
                    cpasync.prefetch_descriptor(tma_atom_a)
                    cpasync.prefetch_descriptor(tma_atom_packed)

                # ---- smem ------------------------------------------------------
                a_smem_layout = cute.slice_(a_smem_layout_staged, (None, None, 0))
                b_smem_layout = cute.slice_(b_smem_layout_staged, (None, None, None, 0))
                tma_copy_bytes = self.num_a * cute.size_in_bytes(  # noqa: F841 - retain the qualified device schedule.
                    cutlass.Float32, a_smem_layout
                ) + cute.size_in_bytes(cutlass.Float16, b_smem_layout)

                smem = SmemAllocator()
                storage = smem.allocate(self.shared_storage)
                if cutlass.const_expr(not self.routed):
                    sE = smem.allocate_tensor(
                        cutlass.Float32,
                        epi_layout.outer,
                        byte_alignment=1024,
                        swizzle=epi_layout.inner,
                    )

                mainloop_pipeline = pipeline.PipelineTmaAsync.create(
                    barrier_storage=storage.mainloop_pipeline_array_ptr.data_ptr(),
                    num_stages=self.stages,
                    producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
                    consumer_group=pipeline.CooperativeGroup(
                        pipeline.Agent.Thread, self.threads // 32
                    ),
                    tx_count=self.num_a * cute.size_in_bytes(cutlass.Float32, a_smem_layout),
                    cta_layout_vmnk=cute.make_layout((1, 1, 1, 1)),
                    defer_sync=True,
                )
                b_pipeline = pipeline.PipelineTmaAsync.create(
                    barrier_storage=storage.b_pipeline_array_ptr.data_ptr(),
                    num_stages=self.b_stages,
                    producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
                    consumer_group=pipeline.CooperativeGroup(
                        pipeline.Agent.Thread, self.threads // 32
                    ),
                    tx_count=cute.size_in_bytes(cutlass.Float16, b_smem_layout),
                    cta_layout_vmnk=cute.make_layout((1, 1, 1, 1)),
                    defer_sync=True,
                )
                cute.arch.mbarrier_init_fence()
                cute.arch.sync_threads()

                sA = storage.sA.get_tensor(
                    a_smem_layout_staged.outer, swizzle=a_smem_layout_staged.inner
                )
                sB_packed = storage.sB.get_tensor(
                    b_smem_layout_staged.outer, swizzle=b_smem_layout_staged.inner
                )
                # WGMMA retains its original flattened plane/stage SLOT indexing.
                sB = cute.group_modes(sB_packed, 2, 4)
                if cutlass.const_expr(not self.routed):
                    epi_ready = pipeline.PipelineAsync.create(
                        barrier_storage=storage.epilogue_ready.data_ptr(),
                        num_stages=2,
                        producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 2),
                        consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
                    )

                # ---- gmem views -------------------------------------------------
                # A is rebased per descriptor in _produce.  Route starts can be
                # unaligned to BM128, so a single tensor-wide tile index is incorrect.
                cta_layout_1 = cute.make_layout(1)
                tPsB, tPgPacked = cpasync.tma_partition(
                    tma_atom_packed,
                    0,
                    cta_layout_1,
                    cute.group_modes(sB_packed, 0, 3),
                    cute.group_modes(mPacked, 0, 3),
                )

                # Pipeline creation above initializes all barriers before role divergence.
                producer_wg = False
                if cutlass.const_expr(self.dedicated_producer):
                    producer_wg = warp_idx < 4
                    if producer_wg:
                        cute.arch.setmaxregister_decrease(self.producer_regs)
                        if warp_idx == 0:
                            b_load_state = pipeline.make_pipeline_state(
                                pipeline.PipelineUserType.Producer, self.b_stages
                            )
                            b_load_count = total_slabs
                            if cutlass.const_expr(self.resident_b):
                                b_load_count = cutlass.Int32(self.k_steps)
                            for _slab in cutlass.range(b_load_count, unroll=1):
                                b_pipeline.producer_acquire(b_load_state)
                                self._produce_b(
                                    b_pipeline, b_load_state, tma_atom_packed, tPgPacked, tPsB, d
                                )
                                b_load_state.advance()
                            if cutlass.const_expr(not self.resident_b):
                                b_pipeline.producer_tail(b_load_state)
                        if warp_idx == 1:
                            a_load_state = pipeline.make_pipeline_state(
                                pipeline.PipelineUserType.Producer, self.stages
                            )
                            for _slab in cutlass.range(total_slabs, unroll=1):
                                mainloop_pipeline.producer_acquire(a_load_state)
                                self._produce_a(
                                    mainloop_pipeline,
                                    a_load_state,
                                    tma_atom_a,
                                    mA,
                                    sA,
                                    mRowTiles,
                                    bidy_i,
                                    gy,
                                    total_slabs,
                                )
                                a_load_state.advance()
                            mainloop_pipeline.producer_tail(a_load_state)
                        if cutlass.const_expr(not self.routed):
                            if warp_idx == 2:
                                self._offload_store(
                                    epi_ready,
                                    tma_atom_c,
                                    tma_tensor_c,
                                    sE,
                                    d,
                                    bidy_i,
                                    gy,
                                    n_tiles,
                                )

                if not producer_wg:
                    if cutlass.const_expr(self.dedicated_producer):
                        cute.arch.setmaxregister_increase(self.consumer_regs)
                        tidx = tidx - 128  # Preserve the original two-consumer fragment ownership.
                    # ---- mma partitions ---------------------------------------------
                    warp_group_idx = cute.arch.make_warp_uniform(
                        tidx // cute.arch.THREADS_PER_WARPGROUP
                    )
                    wg_thread_layout = cute.make_layout(
                        self.num_wg, stride=cute.arch.THREADS_PER_WARPGROUP
                    )
                    thr_mma_b = tiled_mma.get_slice(wg_thread_layout(warp_group_idx))
                    thr_mma_t = tiled_mma.get_slice(tidx)

                    tCsB = thr_mma_b.partition_B(sB)  # (MMA,MMA_N,MMA_K,SLOT)
                    tCrB = tiled_mma.make_fragment_B(tCsB)
                    consumer_a = sA
                    if cutlass.const_expr(not self.routed):
                        consumer_a = self._permute_m_view(sA)
                    tCsA = thr_mma_t.partition_A(consumer_a)

                    a_tmpl = tCsA[(None, None, 0, 0)]  # (MMA, MMA_M) template
                    # The RS-WGMMA A operand must sit in registers in the *canonical* value
                    # order of the atom's TV layout (value index = v0 + 2*v1 + 4*v2, i.e.
                    # compact ascending strides).  ``make_fragment_like`` would instead
                    # inherit the SMEM partition's stride order (1,4,2) and silently swap
                    # A-registers 1 and 2, mixing rows M / M+8 with columns K / K+8.
                    rA = [
                        [cute.make_rmem_tensor(a_tmpl.shape, cutlass.Float16) for _ in range(2)]
                        for _ in range(self.rA_buffers)
                    ]

                    # The (kb, group) schedule of one k-step.  ``KB_PER_STEP`` is even, so
                    # the length is even and the rA[] double buffer keeps rotating across
                    # the k-step boundary as well as inside it.
                    #
                    # Group-major: every kb of a group before moving to the next group.
                    # A group owns exactly one accumulator, so this hands the tensor pipe
                    # ``KB_PER_STEP * 6`` consecutive WGMMAs that all target the same D
                    # instead of rotating D every six, and the one-step A-fragment
                    # lookahead then prefetches the *same* sign combination it is already
                    # issuing.  Accumulators are independent of each other, so reordering
                    # whole groups inside a k-step changes no summation order: every
                    # accumulator still sees its six products in the documented order and
                    # its k-blocks ascending, bit for bit.  (Leaves with a single group --
                    # LEAF0 -- are unaffected; the sequence is identical.)
                    # Hand-addressed raw A loads (dense complex1): this thread's fragment row
                    # is 16*warp + lane/4 with row bits 0 and 2 swapped (the permuted view);
                    # its K pair starts at column 2*(lane%4).
                    a_lane = tidx % 32
                    a_grp = a_lane % 8
                    a_grp_p = (a_grp & 2) | ((a_grp & 1) << 2) | ((a_grp & 4) >> 2)
                    a_row = (tidx // 32) * 16 + a_grp_p + 8 * ((a_lane // 8) % 2)
                    a_base = (
                        storage.sA.data_ptr().toint()
                        + a_row * (BK * 4)
                        + ((16 * (a_lane // 16)) ^ (a_grp_p << 4))
                    )
                    a_manual = not self.routed
                    if cutlass.const_expr(self.reuse_complex_sources):
                        # Reuse one live real/imag FP32 pair across all 3M terms.
                        # Each term still visits its K16 blocks in ascending order.
                        a_seq = tuple((kb, gi) for kb in range(KB_PER_STEP) for gi in (1, 2, 0))
                        rSrcReal = cute.make_rmem_tensor(a_tmpl.shape, cutlass.Float32)
                        rSrcImag = cute.make_rmem_tensor(a_tmpl.shape, cutlass.Float32)
                    else:
                        a_seq = tuple(
                            (kb, gi) for gi in range(len(self.groups)) for kb in range(KB_PER_STEP)
                        )
                    n_steps = len(a_seq)

                    # ---- output templates ---------------------------------------------
                    # The C tile origin moves with the m-tile, so the destination tensors
                    # are rebuilt inside the persistent loop; only the thread-invariant
                    # pieces (accumulators, the predication coordinate tile and the store
                    # atom) are hoisted here.
                    cC = cute.make_identity_tensor((self.bm, self.bn))
                    tCcC = thr_mma_t.partition_C(cC)
                    if cutlass.const_expr(not self.routed):
                        consumer_epi = self._permute_m_view(sE)
                        epi_write = pipeline.make_pipeline_state(
                            pipeline.PipelineUserType.Producer, 2
                        )
                        epi_store = cute.make_copy_atom(
                            cute.nvgpu.CopyUniversalOp(),
                            cutlass.Float32,
                            num_bits_per_copy=64,
                        )
                        epi_barrier = pipeline.NamedBarrier(
                            barrier_id=1 + warp_group_idx,
                            num_threads=128,
                        )
                    acc = [
                        cute.make_rmem_tensor(tCcC.shape, cutlass.Float32)
                        for _ in range(self.num_acc)
                    ]
                    if cutlass.const_expr(self.partial_sum):
                        # N128: 64 partial + 64 total FP32 registers per thread.
                        if cutlass.const_expr(self.num_acc == 1):
                            partial = cute.make_rmem_tensor(tCcC.shape, cutlass.Float32)
                        else:
                            # N64 complex: three32-register totals and three32-register partials.
                            partials = [
                                cute.make_rmem_tensor(tCcC.shape, cutlass.Float32)
                                for _ in range(self.num_acc)
                            ]
                    # Pin the store width to 64 bits.  The MMA C fragment owns two
                    # N-adjacent FP32 values per thread (value mode v0 = N + 1) and a
                    # thread's base column is even (thread mode stride N + 2); every dX row
                    # stride (768 / 1024 / 512 floats) is even and every tile origin column
                    # is a multiple of 128, so the store address is always 8-byte aligned.
                    # Letting ``autovec_copy`` choose gives 4-byte stores, which touch two
                    # 32-byte sectors per 8-float row segment instead of one (NCU: 50%
                    # excessive store sectors on all three leaves).
                    # ---- 16-byte epilogue stores ---------------------------------------
                    # The WGMMA C fragment gives lane ``a = tid % 4`` the column pair
                    # ``8n + 2a, 8n + 2a + 1`` of rows ``base + 8r``, so a warp's 32 lanes
                    # cover 8 *different* dX rows and only 4 lanes share any one of them: a
                    # 64-bit store lands 4 x 8 = 32 contiguous bytes per row, i.e. one
                    # half-empty L1 wavefront per row per instruction.  64 such
                    # instructions per thread => 4096 wavefronts per m-tile, a fully
                    # exposed ~4096-cycle tail with the tensor pipe idle across it.
                    st128_atom = cute.make_copy_atom(
                        cute.nvgpu.CopyUniversalOp(), cutlass.Float32, num_bits_per_copy=128
                    )
                    # Even lane stores at its own element address (column 8n + 2a with a
                    # even, i.e. 8n or 8n+4); the odd lane stores 6 floats further on,
                    # which is column 8(n+1) + 2a - 2 = 8(n+1) or 8(n+1)+4.  Both are 16 B
                    # aligned because every dX row stride (768 / 1024 / 512) and every tile
                    # origin column used below is a multiple of 4 floats.
                    lane_odd = tidx % 2
                    lane_even = lane_odd == 0
                    lane_adj = 6 * lane_odd
                    cond2 = cute.full((2,), lane_even, cutlass.Boolean)
                    cond4 = cute.full((4,), lane_even, cutlass.Boolean)
                    e_sa = cute.make_rmem_tensor((2,), cutlass.Float32)
                    e_sb = cute.make_rmem_tensor((2,), cutlass.Float32)
                    e_ss = cute.make_rmem_tensor((2,), cutlass.Float32)
                    e_qa = cute.make_rmem_tensor((4,), cutlass.Float32)
                    e_qb = cute.make_rmem_tensor((4,), cutlass.Float32)
                    e_qo = cute.make_rmem_tensor((4,), cutlass.Float32)
                    NN_C = self.bn // 8

                    if cutlass.const_expr(self.hold_chunks > 0):
                        thr_mma_h = tiled_mma_h.get_slice(tidx)
                        tHcH = thr_mma_h.partition_C(
                            cute.make_identity_tensor((self.bm, self.hold_n))
                        )
                        hold = [
                            cute.make_rmem_tensor(tHcH.shape, cutlass.Float32)
                            for _ in range(self.hold_chunks)
                        ]
                        hn8 = self.hold_n // 8  # v2 values per chunk
                        nv2_half = self.bn // 16  # v2 values in the kept-now half
                        hsz = self.hold_n // 2  # FP32 per thread per chunk

                    # ---- pipeline states ----------------------------------------------
                    producer_state = pipeline.make_pipeline_state(
                        pipeline.PipelineUserType.Producer, self.stages
                    )
                    read_state = pipeline.make_pipeline_state(
                        pipeline.PipelineUserType.Consumer, self.stages
                    )
                    # ``wait_state`` takes the arrivals, ``read_state`` does the releases;
                    # the former runs exactly one slab ahead so that a slab's first A split
                    # can be issued before the previous slab's WGMMAs have drained.
                    wait_state = pipeline.make_pipeline_state(
                        pipeline.PipelineUserType.Consumer, self.stages
                    )
                    # ``rel_state`` trails ``read_state`` by exactly one slab.  Slab s-1's
                    # stage is released at step 0 of slab s, once ``wait_group(1)`` has
                    # retired slab s-1's last WGMMA group -- so the SMEM hand-off and the
                    # TMA issue that follows it both run with slab s's first group still in
                    # flight, instead of behind a full ``wait_group(0)`` drain.
                    rel_state = pipeline.make_pipeline_state(
                        pipeline.PipelineUserType.Consumer, self.stages
                    )
                    read_b = pipeline.make_pipeline_state(
                        pipeline.PipelineUserType.Consumer, self.b_stages
                    )
                    rel_b = pipeline.make_pipeline_state(
                        pipeline.PipelineUserType.Consumer, self.b_stages
                    )

                    if cutlass.const_expr(not self.dedicated_producer):
                        prefetch_cnt = min(self.stages, self.k_steps)
                        if warp_idx == 0:
                            for _p in cutlass.range_constexpr(prefetch_cnt):
                                mainloop_pipeline.producer_acquire(producer_state)
                                self._produce(
                                    mainloop_pipeline,
                                    producer_state,
                                    tma_atom_a,
                                    mA,
                                    sA,
                                    tma_atom_packed,
                                    tPgPacked,
                                    tPsB,
                                    d,
                                    mRowTiles,
                                    bidy_i,
                                    gy,
                                )
                                mainloop_pipeline.producer_commit(producer_state)
                                producer_state.advance()

                    row_scales = None
                    if cutlass.const_expr(mRowScale is not None):
                        first_descriptor = bidy_i
                        first_row, _, _ = self._row_descriptor(
                            mRowTiles, first_descriptor, mC.shape[0]
                        )
                        row_scales = _load_row_scale_pair(
                            mRowScale, first_row, tCcC, not self.routed
                        )
                    tiled_mma.set(warpgroup.Field.ACCUMULATE, True)

                    # Prime the A-fragment pipeline with slab 0's first split; every later
                    # split is issued one (kb, group) step ahead from inside the mainloop.
                    mainloop_pipeline.consumer_wait(wait_state)
                    pkb, pgi = a_seq[0]
                    prf = rA[0]
                    if cutlass.const_expr(self.reuse_complex_sources):
                        self._split_a_reuse(
                            tCsA,
                            rSrcReal,
                            rSrcImag,
                            prf[0],
                            prf[1],
                            pkb,
                            wait_state.index,
                            pgi,
                            a_base,
                            a_manual,
                            row_scales=row_scales,
                        )
                    else:
                        pvals = None
                        for pai, psign in self.groups[pgi][0]:
                            pv = tCsA[(None, None, pkb, wait_state.index * self.num_a + pai)].load()
                            if psign < 0:
                                pv = -pv
                            pvals = pv if pvals is None else pvals + pv
                        pvals = _scale_a_values(pvals, row_scales)
                        pa0v = pvals.to(cutlass.Float16)
                        pr1v = pvals - pa0v.to(cutlass.Float32)
                        pa1v = pr1v.to(cutlass.Float16)
                        prf[0].store(pa0v)
                        prf[1].store(pa1v)
                    wait_state.advance()

                    # ---- persistent m-tile loop ----------------------------------------
                    # The producer's slab counter runs continuously across tile boundaries,
                    # so the last ``stages`` slabs issued during tile t's k-loop already
                    # belong to tile t+1: the epilogue of tile t overlaps the TMA prologue
                    # of tile t+1 and the per-block fixed cost is paid once, not once per
                    # m-tile.
                    for _t in cutlass.range(n_tiles, unroll=1):
                        descriptor = bidy_i + _t * gy
                        row0, valid_cta, _ = self._row_descriptor(
                            mRowTiles, descriptor, mC.shape[0]
                        )
                        next_row_scales = None
                        if cutlass.const_expr(mRowScale is not None):
                            row_scales = _load_row_scale_pair(
                                mRowScale, row0, tCcC, not self.routed
                            )
                            next_descriptor = bidy_i + cutlass.min(_t + 1, n_tiles - 1) * gy
                            next_row, _, _ = self._row_descriptor(
                                mRowTiles, next_descriptor, mC.shape[0]
                            )
                            next_row_scales = _load_row_scale_pair(
                                mRowScale, next_row, tCcC, not self.routed
                            )
                        tCgC = []
                        for oi in cutlass.range_constexpr(len(self.out_specs)):
                            gC = thr_mma_t.partition_C(
                                cute.local_tile(
                                    cute.domain_offset(
                                        (row0, d * self.bn + self.out_specs[oi][0]), mC
                                    ),
                                    (self.bm, self.bn),
                                    (0, 0),
                                )
                            )
                            # ``domain_offset`` / ``partition_C`` fold the tile and thread
                            # offsets into the *pointer*, which makes the verifier fall
                            # back to the 4-byte element alignment and reject the 64-bit
                            # store atom; re-assert the 8 bytes that provably hold.
                            tCgC.append(
                                cute.make_tensor(
                                    cute.make_ptr(
                                        cutlass.Float32,
                                        gC.iterator.toint(),
                                        mem_space=cutlass.AddressSpace.gmem,
                                        assumed_align=8,
                                    ),
                                    gC.layout,
                                )
                            )
                        if cutlass.const_expr(self.hold_chunks > 0):
                            # The held upper half belongs to this CTA's previous descriptor,
                            # which may be a different route with an unaligned row start.
                            # Use the current descriptor as a harmless address on iteration
                            # zero; the deferred store is predicated on _t > 0.
                            prev_descriptor = cutlass.max(bidy_i, descriptor - gy)
                            row0_p, valid_p, _ = self._row_descriptor(
                                mRowTiles, prev_descriptor, mC.shape[0]
                            )
                            col_lo = d * self.bn + self.out_specs[0][0]
                            tHi = []
                            tLo = []
                            for c in cutlass.range_constexpr(self.hold_chunks):
                                gH = thr_mma_h.partition_C(
                                    cute.local_tile(
                                        cute.domain_offset(
                                            (
                                                row0_p,
                                                col_lo + self.bn // 2 + c * self.hold_n,
                                            ),
                                            mC,
                                        ),
                                        (self.bm, self.hold_n),
                                        (0, 0),
                                    )
                                )
                                tHi.append(
                                    cute.make_tensor(
                                        cute.make_ptr(
                                            cutlass.Float32,
                                            gH.iterator.toint(),
                                            mem_space=cutlass.AddressSpace.gmem,
                                            assumed_align=8,
                                        ),
                                        gH.layout,
                                    )
                                )
                                gL = thr_mma_h.partition_C(
                                    cute.local_tile(
                                        cute.domain_offset((row0, col_lo + c * self.hold_n), mC),
                                        (self.bm, self.hold_n),
                                        (0, 0),
                                    )
                                )
                                tLo.append(
                                    cute.make_tensor(
                                        cute.make_ptr(
                                            cutlass.Float32,
                                            gL.iterator.toint(),
                                            mem_space=cutlass.AddressSpace.gmem,
                                            assumed_align=8,
                                        ),
                                        gL.layout,
                                    )
                                )

                        if cutlass.const_expr(self.partial_sum):
                            for ai in cutlass.range_constexpr(self.num_acc):
                                acc[ai].fill(0.0)

                        if cutlass.const_expr(self.partial_sum):
                            if cutlass.const_expr(self.num_acc == 1):
                                partial.fill(0.0)
                            else:
                                for ai in cutlass.range_constexpr(self.num_acc):
                                    partials[ai].fill(0.0)

                        for _k in cutlass.range(self.k_steps, unroll=2):
                            if cutlass.const_expr(self.resident_b):
                                if _t == 0:
                                    b_pipeline.consumer_wait(read_b)
                            else:
                                b_pipeline.consumer_wait(read_b)
                            stage = read_state.index
                            bstage = read_b.index
                            if cutlass.const_expr(self.resident_b):
                                bstage = _k

                            # Steps 0 .. n_steps-2: issue the six WGMMAs of this step,
                            # then immediately stage the *next* step's A fragment.  The
                            # wait_group(1) above has just retired the group that owned
                            # rA[(idx + 1) % self.rA_buffers], so the SMEM load and the RNE split run
                            # underneath this step's WGMMAs instead of in front of them.
                            for idx in cutlass.range_constexpr(n_steps - 1):
                                kb, gi = a_seq[idx]
                                rf = rA[idx % self.rA_buffers]
                                warpgroup.fence()
                                for bset, acc_idx in self.groups[gi][1]:
                                    slot = bstage * self.num_b + bset
                                    b0 = tCrB[(None, None, kb, slot)]
                                    b1 = tCrB[(None, None, kb + KB_PER_STEP, slot)]
                                    ac = acc[acc_idx]
                                    if cutlass.const_expr(self.partial_sum):
                                        if cutlass.const_expr(self.num_acc == 1):
                                            ac = partial
                                        else:
                                            ac = partials[acc_idx]
                                    if cutlass.const_expr(not self.partial_sum and kb == 0):
                                        tiled_mma.set(warpgroup.Field.ACCUMULATE, _k > 0)
                                    else:
                                        tiled_mma.set(warpgroup.Field.ACCUMULATE, True)
                                    # documented three-product order, least significant first
                                    cute.gemm(tiled_mma, ac, rf[1], b0, ac)
                                    tiled_mma.set(warpgroup.Field.ACCUMULATE, True)
                                    cute.gemm(tiled_mma, ac, rf[0], b1, ac)
                                    cute.gemm(tiled_mma, ac, rf[0], b0, ac)
                                warpgroup.commit_group()
                                if cutlass.const_expr(
                                    idx == 0
                                    and self.defer_second
                                    and not self.routed
                                    and self.reuse_complex_sources
                                ):
                                    if _k == 0:
                                        if _t > 0:
                                            # The previous tile's t0-t1 leaves its registers before
                                            # this k-step's first t1 group overwrites them.
                                            dsec = self.out_specs[1][1]
                                            for chunk in cutlass.range_constexpr(self.epi_chunks):
                                                epi_ready.producer_acquire(epi_write)
                                                epi_thread = tiled_mma_h.get_slice(tidx)
                                                target = epi_thread.partition_C(
                                                    consumer_epi[(None, None, epi_write.index)]
                                                )
                                                source = cute.make_tensor(
                                                    acc[dsec].iterator + chunk * 32,
                                                    cute.make_layout(target.shape),
                                                )
                                                cute.copy(epi_store, source, target)
                                                cute.arch.fence_proxy("async.shared", space="cta")
                                                epi_barrier.arrive_and_wait()
                                                if tidx % 128 == 0:
                                                    epi_ready.producer_commit(epi_write)
                                                epi_write.advance()
                                warpgroup.wait_group(self.rA_buffers - 1)
                                if cutlass.const_expr(idx == 0):
                                    # ``wait_group(1)`` just retired slab s-1's final group,
                                    # so stage(s-1) is dead.  Hand it back and refill it here
                                    # -- under the shadow of the group committed two lines
                                    # up -- rather than after the old end-of-slab drain.
                                    rolling = read_state.count > 0
                                    if cutlass.const_expr(not self.routed):
                                        # Prior tile's final stage was already released
                                        # after that tile's final WGMMA drain.
                                        rolling = _k > 0
                                    if rolling:
                                        if cutlass.const_expr(
                                            self.routed or not self.reuse_complex_sources
                                        ):
                                            mainloop_pipeline.consumer_release(rel_state)
                                            rel_state.advance()
                                        if cutlass.const_expr(not self.resident_b):
                                            b_pipeline.consumer_release(rel_b)
                                            rel_b.advance()
                                    if cutlass.const_expr(not self.dedicated_producer):
                                        if (
                                            rolling
                                            and warp_idx == 0
                                            and producer_state.count < total_slabs
                                        ):
                                            mainloop_pipeline.producer_acquire(producer_state)
                                            self._produce(
                                                mainloop_pipeline,
                                                producer_state,
                                                tma_atom_a,
                                                mA,
                                                sA,
                                                tma_atom_packed,
                                                tPgPacked,
                                                tPsB,
                                                d,
                                                mRowTiles,
                                                bidy_i,
                                                gy,
                                            )
                                            mainloop_pipeline.producer_commit(producer_state)
                                            producer_state.advance()
                                nkb, ngi = a_seq[idx + 1]
                                nrf = rA[(idx + 1) % self.rA_buffers]
                                if cutlass.const_expr(self.reuse_complex_sources):
                                    self._split_a_reuse(
                                        tCsA,
                                        rSrcReal,
                                        rSrcImag,
                                        nrf[0],
                                        nrf[1],
                                        nkb,
                                        stage,
                                        ngi,
                                        a_base,
                                        a_manual,
                                        row_scales=row_scales,
                                    )
                                else:
                                    nvals = None
                                    for ai, sign in self.groups[ngi][0]:
                                        v = tCsA[(None, None, nkb, stage * self.num_a + ai)].load()
                                        if sign < 0:
                                            v = -v
                                        nvals = v if nvals is None else nvals + v
                                    nvals = _scale_a_values(nvals, row_scales)
                                    a0v = nvals.to(cutlass.Float16)
                                    r1v = nvals - a0v.to(cutlass.Float32)
                                    a1v = r1v.to(cutlass.Float16)
                                    nrf[0].store(a0v)
                                    nrf[1].store(a1v)
                                if cutlass.const_expr(
                                    not self.routed and self.reuse_complex_sources and idx == 3
                                ):
                                    # Final raw shared A read is cached in FP32/RMEM. The
                                    # remaining RS-WGMMA instructions do not read this stage.
                                    cute.arch.fence_proxy("async.shared", space="cta")
                                    cute.arch.sync_warp()
                                    mainloop_pipeline.consumer_release(rel_state)
                                    rel_state.advance()

                            # Last step of the k-step: the look-ahead crosses the slab
                            # boundary, so the next slab's arrival is consumed and its
                            # first split issued *before* the tail drain below.  n_steps
                            # is even, so rA[0] is the right buffer and the last group
                            # (which owns rA[1]) is still free to run.
                            kb, gi = a_seq[n_steps - 1]
                            rf = rA[(n_steps - 1) % self.rA_buffers]
                            warpgroup.fence()
                            for bset, acc_idx in self.groups[gi][1]:
                                slot = bstage * self.num_b + bset
                                b0 = tCrB[(None, None, kb, slot)]
                                b1 = tCrB[(None, None, kb + KB_PER_STEP, slot)]
                                ac = acc[acc_idx]
                                if cutlass.const_expr(self.partial_sum):
                                    if cutlass.const_expr(self.num_acc == 1):
                                        ac = partial
                                    else:
                                        ac = partials[acc_idx]
                                if cutlass.const_expr(not self.partial_sum and kb == 0):
                                    tiled_mma.set(warpgroup.Field.ACCUMULATE, _k > 0)
                                else:
                                    tiled_mma.set(warpgroup.Field.ACCUMULATE, True)
                                # documented three-product order, least significant first
                                cute.gemm(tiled_mma, ac, rf[1], b0, ac)
                                tiled_mma.set(warpgroup.Field.ACCUMULATE, True)
                                cute.gemm(tiled_mma, ac, rf[0], b1, ac)
                                cute.gemm(tiled_mma, ac, rf[0], b0, ac)
                            warpgroup.commit_group()
                            if cutlass.const_expr(self.hold_chunks > 0):
                                # Emit the previous tile's deferred chunk only after
                                # this k-step's final three-WGMMA group is in flight.  The
                                # store reads hold and writes the previous output tile,
                                # so it is independent of the live acc/rA/smem path.
                                if _t > 0:
                                    for c in cutlass.range_constexpr(self.hold_chunks):
                                        if _k == c:
                                            if valid_p == self.bm:
                                                _gl = tHi[c].layout
                                                _gb = tHi[c].iterator.toint()
                                                for _r in cutlass.range_constexpr(2):
                                                    for _j in cutlass.range_constexpr(hn8 // 2):
                                                        _nn = 2 * _j
                                                        _b = 4 * _nn + 2 * _r
                                                        e_sa[0] = hold[c][_b + 4]
                                                        e_sa[1] = hold[c][_b + 5]
                                                        e_sb[0] = hold[c][_b + 0]
                                                        e_sb[1] = hold[c][_b + 1]
                                                        e_ss.store(
                                                            cute.where(
                                                                cond2,
                                                                e_sa.load(),
                                                                e_sb.load(),
                                                            )
                                                        )
                                                        _c0 = cute.arch.shuffle_sync_bfly(
                                                            e_ss[0], 1
                                                        )
                                                        _c1 = cute.arch.shuffle_sync_bfly(
                                                            e_ss[1], 1
                                                        )
                                                        e_qa[0] = hold[c][_b + 0]
                                                        e_qa[1] = hold[c][_b + 1]
                                                        e_qa[2] = _c0
                                                        e_qa[3] = _c1
                                                        e_qb[0] = _c0
                                                        e_qb[1] = _c1
                                                        e_qb[2] = hold[c][_b + 4]
                                                        e_qb[3] = hold[c][_b + 5]
                                                        e_qo.store(
                                                            cute.where(
                                                                cond4,
                                                                e_qa.load(),
                                                                e_qb.load(),
                                                            )
                                                        )
                                                        _off = cute.crd2idx(
                                                            ((0, _r, _nn), 0, 0), _gl
                                                        )
                                                        cute.copy(
                                                            st128_atom,
                                                            e_qo,
                                                            cute.make_tensor(
                                                                cute.make_ptr(
                                                                    cutlass.Float32,
                                                                    _gb + 4 * (_off + lane_adj),
                                                                    mem_space=(
                                                                        cutlass.AddressSpace.gmem
                                                                    ),
                                                                    assumed_align=16,
                                                                ),
                                                                cute.make_layout(4),
                                                            ),
                                                        )
                                            else:
                                                for i in cutlass.range_constexpr(hsz):
                                                    if tHcH[i][0] < valid_p:
                                                        tHi[c][i] = hold[c][i]
                            warpgroup.wait_group(self.rA_buffers - 1)
                            # Only the arrival is conditional.  On the final slab of the
                            # walk there is no successor to wait for, so the split below
                            # simply re-reads the stage buffer that ``wait_state`` still
                            # points at (stale but quiescent -- the producer has stopped) and
                            # its result is dropped: no branch has to carry a value out.
                            if read_state.count + 1 < total_slabs:
                                mainloop_pipeline.consumer_wait(wait_state)
                            nkb, ngi = a_seq[0]
                            nrf = rA[0]
                            if cutlass.const_expr(self.reuse_complex_sources):
                                # Last BK32: retain the next-stage arrival, then
                                # rebuild these caches only after this tile's stores.
                                if _k + 1 < self.k_steps:
                                    self._split_a_reuse(
                                        tCsA,
                                        rSrcReal,
                                        rSrcImag,
                                        nrf[0],
                                        nrf[1],
                                        nkb,
                                        wait_state.index,
                                        ngi,
                                        a_base,
                                        a_manual,
                                        row_scales=row_scales,
                                    )
                                    if read_state.count + 1 < total_slabs:
                                        wait_state.advance()
                            else:
                                nvals = None
                                for ai, sign in self.groups[ngi][0]:
                                    v = tCsA[
                                        (None, None, nkb, wait_state.index * self.num_a + ai)
                                    ].load()
                                    if sign < 0:
                                        v = -v
                                    nvals = v if nvals is None else nvals + v
                                lookahead_scales = row_scales
                                if cutlass.const_expr(mRowScale is not None):
                                    ls0, ls1 = row_scales
                                    if _k + 1 >= self.k_steps:
                                        ls0, ls1 = next_row_scales
                                    lookahead_scales = (ls0, ls1)
                                nvals = _scale_a_values(nvals, lookahead_scales)
                                a0v = nvals.to(cutlass.Float16)
                                r1v = nvals - a0v.to(cutlass.Float32)
                                a1v = r1v.to(cutlass.Float16)
                                nrf[0].store(a0v)
                                nrf[1].store(a1v)
                                if read_state.count + 1 < total_slabs:
                                    wait_state.advance()

                            if cutlass.const_expr(self.partial_sum):
                                # Both K16 groups must finish before ordinary FP32
                                # reads or resets their shared WGMMA destination.
                                warpgroup.wait_group(0)
                                if cutlass.const_expr(self.num_acc == 1):
                                    for i in cutlass.range_constexpr(cute.size(partial)):
                                        acc[0][i] = cute.math.add(
                                            acc[0][i],
                                            partial[i],
                                            rounding=cute.math.RoundingMode.NEAREST_EVEN,
                                            ftz=False,
                                        )
                                    partial.fill(0.0)
                                else:
                                    for ai in cutlass.range_constexpr(self.num_acc):
                                        for i in cutlass.range_constexpr(cute.size(partials[ai])):
                                            acc[ai][i] = cute.math.add(
                                                acc[ai][i],
                                                partials[ai][i],
                                                rounding=cute.math.RoundingMode.NEAREST_EVEN,
                                                ftz=False,
                                            )
                                        partials[ai].fill(0.0)
                            # Keep the original delayed shared-stage release.
                            read_state.advance()
                            if cutlass.const_expr(self.resident_b):
                                if _t == 0:
                                    read_b.advance()
                            else:
                                read_b.advance()

                        # ---- epilogue -------------------------------------------------------
                        # The mainloop no longer drains per slab, so the accumulators are
                        # only settled here -- once per m-tile instead of once per k-step.
                        warpgroup.wait_group(0)
                        if cutlass.const_expr(not self.routed):
                            # No WGMMA or raw load of this tile remains. Refill
                            # the released stage while output chunks are stored.
                            if cutlass.const_expr(not self.reuse_complex_sources):
                                mainloop_pipeline.consumer_release(rel_state)
                                rel_state.advance()
                            if cutlass.const_expr(not self.resident_b):
                                b_pipeline.consumer_release(rel_b)
                                rel_b.advance()
                        for ai in cutlass.range_constexpr(self.num_acc):
                            _unscale_acc(acc[ai], row_scales)
                        if cutlass.const_expr(self.hold_chunks > 0):
                            # Low half out now, high half parked in ``hold``.  Staging the
                            # low half through the same registers keeps the live set at
                            # 128 (acc) + hold_n/2 * hold_chunks (hold) instead of 192.
                            dest0 = self.out_specs[0][1]
                            for c in cutlass.range_constexpr(self.hold_chunks):
                                for i in cutlass.range_constexpr(hsz):
                                    hold[c][i] = acc[dest0][i + 4 * c * hn8]
                                if valid_cta == self.bm:
                                    # 64 B per row per instruction instead of 32 B: lanes a and
                                    # Adjacent lanes own adjacent pairs. One butterfly
                                    # forms four contiguous floats per store lane.
                                    _gl = tLo[c].layout
                                    _gb = tLo[c].iterator.toint()
                                    for _r in cutlass.range_constexpr(2):
                                        for _j in cutlass.range_constexpr(hn8 // 2):
                                            _nn = 2 * _j
                                            _b = 4 * _nn + 2 * _r
                                            # Exchange the neighboring pair to form a
                                            # four-float vector in each active lane.
                                            e_sa[0] = hold[c][_b + 4]
                                            e_sa[1] = hold[c][_b + 5]
                                            e_sb[0] = hold[c][_b + 0]
                                            e_sb[1] = hold[c][_b + 1]
                                            e_ss.store(cute.where(cond2, e_sa.load(), e_sb.load()))
                                            _c0 = cute.arch.shuffle_sync_bfly(e_ss[0], 1)
                                            _c1 = cute.arch.shuffle_sync_bfly(e_ss[1], 1)
                                            e_qa[0] = hold[c][_b + 0]
                                            e_qa[1] = hold[c][_b + 1]
                                            e_qa[2] = _c0
                                            e_qa[3] = _c1
                                            e_qb[0] = _c0
                                            e_qb[1] = _c1
                                            e_qb[2] = hold[c][_b + 4]
                                            e_qb[3] = hold[c][_b + 5]
                                            e_qo.store(cute.where(cond4, e_qa.load(), e_qb.load()))
                                            _off = cute.crd2idx(((0, _r, _nn), 0, 0), _gl)
                                            cute.copy(
                                                st128_atom,
                                                e_qo,
                                                cute.make_tensor(
                                                    cute.make_ptr(
                                                        cutlass.Float32,
                                                        _gb + 4 * (_off + lane_adj),
                                                        mem_space=cutlass.AddressSpace.gmem,
                                                        assumed_align=16,
                                                    ),
                                                    cute.make_layout(4),
                                                ),
                                            )
                                else:
                                    for i in cutlass.range_constexpr(hsz):
                                        if tHcH[i][0] < valid_cta:
                                            tLo[c][i] = hold[c][i]
                            for c in cutlass.range_constexpr(self.hold_chunks):
                                for i in cutlass.range_constexpr(hsz):
                                    hold[c][i] = acc[dest0][i + 4 * (nv2_half + c * hn8)]
                        # ``cat(t0 + t2, t0 - t1)``: combine in place into the accumulator that
                        # is not needed afterwards, so no extra 64-register temporary is live.
                        epilogue_outputs = 0 if self.hold_chunks else len(self.out_specs)
                        for oi in cutlass.range_constexpr(epilogue_outputs):
                            dest = self.out_specs[oi][1]
                            srcs = self.out_specs[oi][2]
                            if cutlass.const_expr(len(srcs) > 1):
                                for i in cutlass.range_constexpr(cute.size(acc[dest])):
                                    v = acc[srcs[0][0]][i]
                                    for si, sg in srcs[1:]:
                                        if cutlass.const_expr(sg < 0):
                                            v = v - acc[si][i]
                                        else:
                                            v = v + acc[si][i]
                                    acc[dest][i] = v
                            if cutlass.const_expr(
                                not self.routed and self.reuse_complex_sources and oi == 1
                            ):
                                # The next tile's first split fills the wait for the
                                # second output's recycled shared slots.
                                nkb, ngi = a_seq[0]
                                self._split_a_reuse(
                                    tCsA,
                                    rSrcReal,
                                    rSrcImag,
                                    rA[0][0],
                                    rA[0][1],
                                    nkb,
                                    wait_state.index,
                                    ngi,
                                    a_base,
                                    a_manual,
                                    row_scales=next_row_scales,
                                )
                                if read_state.count < total_slabs:
                                    wait_state.advance()
                            if cutlass.const_expr(not self.routed):
                                # Both math warpgroups publish a complete N64 slot
                                # before its single ready arrival wakes the store warp.
                                # A deferred t0-t1 is published in the next tile instead.
                                n_now = self.epi_chunks
                                if cutlass.const_expr(
                                    self.defer_second and self.reuse_complex_sources and oi == 1
                                ):
                                    n_now = 0
                                for chunk in cutlass.range_constexpr(n_now):
                                    epi_ready.producer_acquire(epi_write)
                                    epi_thread = tiled_mma_h.get_slice(tidx)
                                    target = epi_thread.partition_C(
                                        consumer_epi[(None, None, epi_write.index)]
                                    )
                                    source = cute.make_tensor(
                                        acc[dest].iterator + chunk * 32,
                                        cute.make_layout(target.shape),
                                    )
                                    cute.copy(epi_store, source, target)
                                    cute.arch.fence_proxy("async.shared", space="cta")
                                    epi_barrier.arrive_and_wait()
                                    if tidx % 128 == 0:
                                        epi_ready.producer_commit(epi_write)
                                    epi_write.advance()
                            elif valid_cta == self.bm:
                                # 64 B per row per instruction instead of 32 B: lanes a and
                                # a ^ 1 own adjacent column pairs, so one butterfly lets each
                                # lane hold 4 consecutive columns -- half the store
                                # instructions and half the L1 wavefronts (2048 instead of
                                # 4096 per 128 KB m-tile).  64 B is the ceiling: only 4 lanes
                                # own any given row.
                                _gl = tCgC[oi].layout
                                _gb = tCgC[oi].iterator.toint()
                                for _r in cutlass.range_constexpr(2):
                                    for _j in cutlass.range_constexpr(NN_C // 2):
                                        _nn = 2 * _j
                                        _b = 4 * _nn + 2 * _r
                                        # even lane sends its (n+1) pair, odd lane its n pair;
                                        # after the butterfly each holds the partner half of
                                        # the quad it is responsible for.
                                        e_sa[0] = acc[dest][_b + 4]
                                        e_sa[1] = acc[dest][_b + 5]
                                        e_sb[0] = acc[dest][_b + 0]
                                        e_sb[1] = acc[dest][_b + 1]
                                        e_ss.store(cute.where(cond2, e_sa.load(), e_sb.load()))
                                        _c0 = cute.arch.shuffle_sync_bfly(e_ss[0], 1)
                                        _c1 = cute.arch.shuffle_sync_bfly(e_ss[1], 1)
                                        e_qa[0] = acc[dest][_b + 0]
                                        e_qa[1] = acc[dest][_b + 1]
                                        e_qa[2] = _c0
                                        e_qa[3] = _c1
                                        e_qb[0] = _c0
                                        e_qb[1] = _c1
                                        e_qb[2] = acc[dest][_b + 4]
                                        e_qb[3] = acc[dest][_b + 5]
                                        e_qo.store(cute.where(cond4, e_qa.load(), e_qb.load()))
                                        _off = cute.crd2idx(((0, _r, _nn), 0, 0), _gl)
                                        cute.copy(
                                            st128_atom,
                                            e_qo,
                                            cute.make_tensor(
                                                cute.make_ptr(
                                                    cutlass.Float32,
                                                    _gb + 4 * (_off + lane_adj),
                                                    mem_space=cutlass.AddressSpace.gmem,
                                                    assumed_align=16,
                                                ),
                                                cute.make_layout(4),
                                            ),
                                        )
                            else:
                                for i in cutlass.range_constexpr(cute.size(acc[dest])):
                                    if tCcC[i][0] < valid_cta:
                                        tCgC[oi][i] = acc[dest][i]

                        if cutlass.const_expr(self.reuse_complex_sources and self.routed):
                            # Unconditionally overwrite the old live-source caches
                            # after all current outputs are stored. On the final tile
                            # the quiescent stage is read and the result is discarded.
                            nkb, ngi = a_seq[0]
                            self._split_a_reuse(
                                tCsA,
                                rSrcReal,
                                rSrcImag,
                                rA[0][0],
                                rA[0][1],
                                nkb,
                                wait_state.index,
                                ngi,
                                a_base,
                                a_manual,
                                row_scales=next_row_scales,
                            )
                            if read_state.count < total_slabs:
                                wait_state.advance()

                    if cutlass.const_expr(self.hold_chunks > 0):
                        if n_tiles > 0:
                            last_descriptor = bidy_i + (n_tiles - 1) * gy
                            row0_l, valid_l, _ = self._row_descriptor(
                                mRowTiles, last_descriptor, mC.shape[0]
                            )
                            col_l = d * self.bn + self.out_specs[0][0] + self.bn // 2
                            for c in cutlass.range_constexpr(self.hold_chunks):
                                gF = thr_mma_h.partition_C(
                                    cute.local_tile(
                                        cute.domain_offset((row0_l, col_l + c * self.hold_n), mC),
                                        (self.bm, self.hold_n),
                                        (0, 0),
                                    )
                                )
                                tF = cute.make_tensor(
                                    cute.make_ptr(
                                        cutlass.Float32,
                                        gF.iterator.toint(),
                                        mem_space=cutlass.AddressSpace.gmem,
                                        assumed_align=8,
                                    ),
                                    gF.layout,
                                )
                                if valid_l == self.bm:
                                    # 64 B per row per instruction instead of 32 B: lanes a and
                                    # Adjacent lanes own adjacent pairs. One butterfly
                                    # forms four contiguous floats per store lane.
                                    _gl = tF.layout
                                    _gb = tF.iterator.toint()
                                    for _r in cutlass.range_constexpr(2):
                                        for _j in cutlass.range_constexpr(hn8 // 2):
                                            _nn = 2 * _j
                                            _b = 4 * _nn + 2 * _r
                                            # Exchange the neighboring pair to form a
                                            # four-float vector in each active lane.
                                            e_sa[0] = hold[c][_b + 4]
                                            e_sa[1] = hold[c][_b + 5]
                                            e_sb[0] = hold[c][_b + 0]
                                            e_sb[1] = hold[c][_b + 1]
                                            e_ss.store(cute.where(cond2, e_sa.load(), e_sb.load()))
                                            _c0 = cute.arch.shuffle_sync_bfly(e_ss[0], 1)
                                            _c1 = cute.arch.shuffle_sync_bfly(e_ss[1], 1)
                                            e_qa[0] = hold[c][_b + 0]
                                            e_qa[1] = hold[c][_b + 1]
                                            e_qa[2] = _c0
                                            e_qa[3] = _c1
                                            e_qb[0] = _c0
                                            e_qb[1] = _c1
                                            e_qb[2] = hold[c][_b + 4]
                                            e_qb[3] = hold[c][_b + 5]
                                            e_qo.store(cute.where(cond4, e_qa.load(), e_qb.load()))
                                            _off = cute.crd2idx(((0, _r, _nn), 0, 0), _gl)
                                            cute.copy(
                                                st128_atom,
                                                e_qo,
                                                cute.make_tensor(
                                                    cute.make_ptr(
                                                        cutlass.Float32,
                                                        _gb + 4 * (_off + lane_adj),
                                                        mem_space=cutlass.AddressSpace.gmem,
                                                        assumed_align=16,
                                                    ),
                                                    cute.make_layout(4),
                                                ),
                                            )
                                else:
                                    for i in cutlass.range_constexpr(hsz):
                                        if tHcH[i][0] < valid_l:
                                            tF[i] = hold[c][i]
                    if cutlass.const_expr(
                        self.defer_second and self.reuse_complex_sources and not self.routed
                    ):
                        # The final tile's t0-t1 has no successor to hide behind.
                        dsec = self.out_specs[1][1]
                        for chunk in cutlass.range_constexpr(self.epi_chunks):
                            epi_ready.producer_acquire(epi_write)
                            epi_thread = tiled_mma_h.get_slice(tidx)
                            target = epi_thread.partition_C(
                                consumer_epi[(None, None, epi_write.index)]
                            )
                            source = cute.make_tensor(
                                acc[dsec].iterator + chunk * 32,
                                cute.make_layout(target.shape),
                            )
                            cute.copy(epi_store, source, target)
                            cute.arch.fence_proxy("async.shared", space="cta")
                            epi_barrier.arrive_and_wait()
                            if tidx % 128 == 0:
                                epi_ready.producer_commit(epi_write)
                            epi_write.advance()
                    if cutlass.const_expr(not self.routed):
                        if tidx % 128 == 0:
                            epi_ready.producer_tail(epi_write)
                    if cutlass.const_expr(self.dedicated_producer and self.routed):
                        # Unrouted tiles released every final stage above.
                        warpgroup.wait_group(0)
                        mainloop_pipeline.consumer_release(rel_state)
                        b_pipeline.consumer_release(rel_b)

        @cute.jit
        def _permute_m_view(self, tensor: cute.Tensor):
            outer = cute.coalesce(tensor.layout, target_profile=(1, 1, 1))
            stride_m = outer.stride[0]
            return cute.make_tensor(
                tensor.iterator,
                cute.make_layout(
                    ((2, 2, 2, outer.shape[0] // 8), outer.shape[1], outer.shape[2]),
                    stride=(
                        (4 * stride_m, 2 * stride_m, stride_m, 8 * stride_m),
                        outer.stride[1],
                        outer.stride[2],
                    ),
                ),
            )

        @cute.jit
        def _offload_store(
            self,
            ready,
            atom: cute.CopyAtom,
            output: cute.Tensor,
            shared: cute.Tensor,
            d: cutlass.Int32,
            bidy: cutlass.Int32,
            gy: cutlass.Int32,
            tiles: cutlass.Int32,
        ):
            output_policy = _output_evict_first_policy()
            read = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 2)
            release = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 2)
            outer = shared.layout
            panels = cute.make_tensor(
                shared.iterator,
                cute.make_layout(
                    (outer.shape[0], 32, 2, 2),
                    stride=(outer.stride[0], 1, self.bm * 32, self.bm * 64),
                ),
            )
            packets = 2 * self.epi_chunks
            for chunk in cutlass.range(tiles * packets, unroll=1):
                ready.consumer_wait(read)
                tile = chunk // packets
                row = (bidy + tile * gy) * self.bm
                output_index = (chunk % packets) // self.epi_chunks
                half = chunk % self.epi_chunks
                # out_specs offsets are0 and512 for complex1; these are metadata.
                panel = d * (self.bn // 32) + output_index * (self.out_specs[1][0] // 32) + half * 2
                global_tile = cute.local_tile(
                    cute.domain_offset((row, 0, panel), output),
                    (self.bm, 32, 2),
                    (0, 0, 0),
                )
                source, target = cpasync.tma_partition(
                    atom,
                    0,
                    cute.make_layout(1),
                    cute.group_modes(panels, 0, 3),
                    cute.group_modes(global_tile, 0, 3),
                )
                cute.copy(atom, source[(None, read.index)], target, cache_policy=output_policy)
                cute.arch.cp_async_bulk_commit_group()
                if chunk > 0:
                    cute.arch.cp_async_bulk_wait_group(1, read=True)
                    cute.arch.sync_warp()
                    if cute.arch.lane_idx() == 0:
                        ready.consumer_release(release)
                    release.advance()
                read.advance()
            cute.arch.cp_async_bulk_wait_group(0, read=True)
            cute.arch.sync_warp()
            if cute.arch.lane_idx() == 0:
                ready.consumer_release(release)
            release.advance()

        @cute.jit
        def _produce_b(self, pipe, state, atom, src, dst, d):
            k = state.count % self.k_steps
            weight_policy = None
            if cutlass.const_expr(not self.routed):
                weight_policy = _weight_evict_last_policy()
            cute.copy(
                atom,
                src[(None, k, d)],
                dst[(None, state.index)],
                tma_bar_ptr=pipe.producer_get_barrier(state),
                cache_policy=weight_policy,
            )

        @cute.jit
        def _produce_a(self, pipe, state, atom, mA, sA, table, m_base, gy, total_slabs):
            j = state.count
            tile = j // self.k_steps
            k = j - tile * self.k_steps
            row, _, _ = self._row_descriptor(table, m_base + tile * gy, mA.shape[0])
            if cutlass.const_expr(self.packed_a):
                outer = cute.coalesce(sA.layout, target_profile=(1, 1, 1))
                planes = cute.make_tensor(
                    sA.iterator,
                    cute.make_layout(
                        (outer.shape[0], outer.shape[1], self.num_a, self.stages),
                        stride=(
                            outer.stride[0],
                            outer.stride[1],
                            outer.stride[2],
                            self.num_a * outer.stride[2],
                        ),
                    ),
                )
                gA = cute.local_tile(
                    cute.domain_offset((row, 0, 0), mA),
                    (self.bm, BK, self.num_a),
                    (None, None, 0),
                )
                dst, src = cpasync.tma_partition(
                    atom,
                    0,
                    cute.make_layout(1),
                    cute.group_modes(planes, 0, 3),
                    cute.group_modes(gA, 0, 3),
                )
                cute.copy(
                    atom,
                    src[(None, 0, k)],
                    dst[(None, state.index)],
                    tma_bar_ptr=pipe.producer_get_barrier(state),
                )
                jf = j + 2
                if jf < total_slabs:
                    tile_f = jf // self.k_steps
                    k_f = jf - tile_f * self.k_steps
                    row_f, _, _ = self._row_descriptor(table, m_base + tile_f * gy, mA.shape[0])
                    gA_f = cute.local_tile(
                        cute.domain_offset((row_f, 0, 0), mA),
                        (self.bm, BK, self.num_a),
                        (None, None, 0),
                    )
                    _, src_f = cpasync.tma_partition(
                        atom,
                        0,
                        cute.make_layout(1),
                        cute.group_modes(planes, 0, 3),
                        cute.group_modes(gA_f, 0, 3),
                    )
                    cute.prefetch(atom, src_f[(None, 0, k_f)])
            else:
                gA = cute.local_tile(cute.domain_offset((row, 0), mA), (self.bm, BK), (None, None))
                dst, src = cpasync.tma_partition(
                    atom,
                    0,
                    cute.make_layout(1),
                    cute.group_modes(sA, 0, 2),
                    cute.group_modes(gA, 0, 2),
                )
                for ai in cutlass.range_constexpr(self.num_a):
                    cute.copy(
                        atom,
                        src[(None, 0, self.a_off[ai] + k)],
                        dst[(None, state.index * self.num_a + ai)],
                        tma_bar_ptr=pipe.producer_get_barrier(state),
                    )
                jf = j + 2
                if jf < total_slabs:
                    tile_f = jf // self.k_steps
                    k_f = jf - tile_f * self.k_steps
                    row_f, _, _ = self._row_descriptor(table, m_base + tile_f * gy, mA.shape[0])
                    gA_f = cute.local_tile(
                        cute.domain_offset((row_f, 0), mA), (self.bm, BK), (None, None)
                    )
                    _, src_f = cpasync.tma_partition(
                        atom,
                        0,
                        cute.make_layout(1),
                        cute.group_modes(sA, 0, 2),
                        cute.group_modes(gA_f, 0, 2),
                    )
                    for ai in cutlass.range_constexpr(self.num_a):
                        cute.prefetch(atom, src_f[(None, 0, self.a_off[ai] + k_f)])

    class Conv1DxAsyncRealLeaf:
        """One of the three dX leaves, fully described by compile-time constants."""

        # ------------------------------------------------------------------ host

        # ---------------------------------------------------------------- device

        @cute.jit
        def _lds_a_frag(
            self,
            dst: cute.Tensor,
            a_base: cutlass.Int32,
            stage: cutlass.Int32,
            kb: cutlass.Constexpr,
        ):
            ldsm = cute.make_copy_atom(
                cute.nvgpu.warp.LdMatrix8x8x16bOp(False, 4),
                cutlass.Uint16,
            )
            stage_base = a_base + stage * (self.num_a * BM * BK * 4)
            tmp = cute.make_rmem_tensor((4,), cutlass.Float32)
            tmp_bits = cute.recast_tensor(tmp, cutlass.Uint16)
            for v2 in cutlass.range_constexpr(2):
                addr = stage_base ^ (32 * v2 + 64 * kb)
                src = cute.make_tensor(
                    cute.make_ptr(
                        cutlass.Uint16,
                        addr,
                        cutlass.AddressSpace.smem,
                        assumed_align=16,
                    ),
                    cute.make_layout(8),
                )
                cute.copy(ldsm, src, tmp_bits)
                dst[4 * v2 + 0] = tmp[0]
                dst[4 * v2 + 1] = tmp[2]
                dst[4 * v2 + 2] = tmp[1]
                dst[4 * v2 + 3] = tmp[3]

    class Conv1DxRealE3StartOffsetCached(Conv1DxAsyncRealLeaf):
        """Ordinary N192 RS real leaf: A3/B3/E3 and one-time half-BK32 WG offset."""

        def __init__(self):
            self.routed = False
            self.bm = BM
            self.bn = 192
            self.num_a = 1
            self.num_d = 4
            self.k_steps = 20
            self.a_stages = 3
            self.b_stages = 3
            self.defer_first = False
            self.epi_stages = 3

        @cute.jit
        def _offload_store(
            self,
            ready,
            atom: cute.CopyAtom,
            output: cute.Tensor,
            shared: cute.Tensor,
            d: cutlass.Int32,
            bidy: cutlass.Int32,
            gy: cutlass.Int32,
            tiles: cutlass.Int32,
        ):
            read = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.epi_stages)
            release = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, self.epi_stages
            )
            outer = shared.layout
            panels = cute.make_tensor(
                shared.iterator,
                cute.make_layout(
                    (outer.shape[0], 32, 2, self.epi_stages),
                    stride=(outer.stride[0], 1, BM * 32, BM * 64),
                ),
            )
            for chunk in cutlass.range(tiles * 3, unroll=1):
                ready.consumer_wait(read)
                tile = chunk // 3
                row = (bidy + tile * gy) * BM
                order = chunk % 3
                if cutlass.const_expr(self.defer_first):
                    order = order ^ 2
                panel = d * 6 + order * 2
                global_tile = cute.local_tile(
                    cute.domain_offset((row, 0, panel), output),
                    (BM, 32, 2),
                    (0, 0, 0),
                )
                source, target = cpasync.tma_partition(
                    atom,
                    0,
                    cute.make_layout(1),
                    cute.group_modes(panels, 0, 3),
                    cute.group_modes(global_tile, 0, 3),
                )
                cute.copy(
                    atom,
                    source[(None, read.index)],
                    target,
                    cache_policy=_output_evict_first_policy(),
                )
                cute.arch.cp_async_bulk_commit_group()
                if chunk > 0:
                    cute.arch.cp_async_bulk_wait_group(1, read=True)
                    cute.arch.sync_warp()
                    if cute.arch.lane_idx() == 0:
                        ready.consumer_release(release)
                    release.advance()
                read.advance()
            cute.arch.cp_async_bulk_wait_group(0, read=True)
            cute.arch.sync_warp()
            if cute.arch.lane_idx() == 0:
                ready.consumer_release(release)
            release.advance()

    class Conv1DxRealE3Batched(Conv1DxRealE3StartOffsetCached):
        """N192 RS real leaf (A3/B3/E3, one-time WG offset) with batched publication.

        Each math warp stages a tile's three N64 packets, then one async-shared
        fence and three ready arrivals; the store warp frees every slot after its
        own TMA read, so no slot waits on a later packet.
        """

        def __init__(self):
            self.routed = False
            self.bm = BM
            self.bn = 192
            self.num_a = 1
            self.num_d = 4
            self.k_steps = 20
            self.a_stages = 3
            self.b_stages = 3
            self.defer_first = False
            self.epi_stages = 3

        @cute.jit
        def __call__(
            self,
            mA: cute.Tensor,
            mPacked: cute.Tensor,
            unused: cute.Tensor,
            mC: cute.Tensor,
            rows_table: cute.Tensor,
            grid_y_cap: cutlass.Int32,
            stream: cuda.CUstream,
            mRowScale=None,
        ):
            mma = sm90_utils.make_trivial_tiled_mma(
                cutlass.Float16,
                cutlass.Float16,
                OperandMajorMode.K,
                OperandMajorMode.K,
                cutlass.Float32,
                (NUM_WG, 1, 1),
                (64, 192),
                warpgroup.OperandSource.RMEM,
            )
            epi_mma = sm90_utils.make_trivial_tiled_mma(
                cutlass.Float16,
                cutlass.Float16,
                OperandMajorMode.K,
                OperandMajorMode.K,
                cutlass.Float32,
                (NUM_WG, 1, 1),
                (64, 64),
                warpgroup.OperandSource.RMEM,
            )
            a_atom = warpgroup.make_smem_layout_atom(
                warpgroup.SmemLayoutAtomKind.K_SW128,
                cutlass.Float32,
            )
            b_atom = warpgroup.make_smem_layout_atom(
                warpgroup.SmemLayoutAtomKind.K_SW128,
                cutlass.Float16,
            )
            a_layout = cute.tile_to_shape(a_atom, (BM, BK, self.a_stages), order=(0, 1, 2))
            b_layout = cute.tile_to_shape(b_atom, (192, 2 * BK, self.b_stages), order=(0, 1, 2))
            epi_layout = sm90_utils.make_smem_layout_epi(
                cutlass.Float32,
                LayoutEnum.ROW_MAJOR,
                (BM, 64),
                self.epi_stages,
            )
            load = cpasync.CopyBulkTensorTileG2SOp()
            atom_a, tensor_a = cpasync.make_tiled_tma_atom(
                load,
                mA,
                cute.slice_(a_layout, (None, None, 0)),
                (BM, BK),
            )
            atom_b, tensor_b = cpasync.make_tiled_tma_atom(
                load,
                mPacked,
                cute.slice_(b_layout, (None, None, 0)),
                (192, 2 * BK),
            )
            eo = epi_layout.outer
            epi_tma_layout = cute.make_composed_layout(
                epi_layout.inner,
                0,
                cute.make_layout((eo.shape[0], 32, 2), stride=(eo.stride[0], 1, BM * 32)),
            )
            output_view = cute.make_tensor(
                mC.iterator,
                cute.make_layout(
                    (mC.shape[0], 32, mC.shape[1] // 32),
                    stride=(mC.stride[0], 1, 32),
                ),
            )
            atom_c, tensor_c = cpasync.make_tiled_tma_atom(
                cpasync.CopyBulkTensorTileS2GOp(),
                output_view,
                epi_tma_layout,
                (BM, 32, 2),
            )

            @cute.struct
            class SharedStorage:
                a_barriers: cute.struct.MemRange[cutlass.Int64, self.a_stages * 2]
                b_barriers: cute.struct.MemRange[cutlass.Int64, self.b_stages * 2]
                output_barriers: cute.struct.MemRange[cutlass.Int64, 2 * self.epi_stages]
                sA: cute.struct.Align[
                    cute.struct.MemRange[cutlass.Float32, cute.cosize(a_layout)],
                    1024,
                ]
                sB: cute.struct.Align[
                    cute.struct.MemRange[cutlass.Float16, cute.cosize(b_layout)],
                    1024,
                ]

            self.shared_storage = SharedStorage
            gy = cutlass.min(cute.ceil_div(mA.shape[0], BM), grid_y_cap)
            self.kernel(
                atom_a,
                tensor_a,
                atom_b,
                tensor_b,
                atom_c,
                tensor_c,
                mma,
                epi_mma,
                a_layout,
                b_layout,
                epi_layout,
                gy,
                mRowScale,
            ).launch(
                grid=(4, gy, 1),
                block=(384, 1, 1),
                min_blocks_per_mp=1,
                stream=stream,
            )

        @cute.jit
        def _offload_store(
            self,
            ready,
            atom: cute.CopyAtom,
            output: cute.Tensor,
            shared: cute.Tensor,
            d: cutlass.Int32,
            bidy: cutlass.Int32,
            gy: cutlass.Int32,
            tiles: cutlass.Int32,
        ):
            read = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.epi_stages)
            release = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, self.epi_stages
            )
            outer = shared.layout
            panels = cute.make_tensor(
                shared.iterator,
                cute.make_layout(
                    (outer.shape[0], 32, 2, self.epi_stages),
                    stride=(outer.stride[0], 1, BM * 32, BM * 64),
                ),
            )
            for chunk in cutlass.range(tiles * 3, unroll=1):
                ready.consumer_wait(read)
                tile = chunk // 3
                row = (bidy + tile * gy) * BM
                order = chunk % 3
                if cutlass.const_expr(self.defer_first):
                    order = order ^ 2
                panel = d * 6 + order * 2
                global_tile = cute.local_tile(
                    cute.domain_offset((row, 0, panel), output),
                    (BM, 32, 2),
                    (0, 0, 0),
                )
                source, target = cpasync.tma_partition(
                    atom,
                    0,
                    cute.make_layout(1),
                    cute.group_modes(panels, 0, 3),
                    cute.group_modes(global_tile, 0, 3),
                )
                cute.copy(
                    atom,
                    source[(None, read.index)],
                    target,
                    cache_policy=_output_evict_first_policy(),
                )
                cute.arch.cp_async_bulk_commit_group()
                cute.arch.cp_async_bulk_wait_group(0, read=True)
                cute.arch.sync_warp()
                if cute.arch.lane_idx() == 0:
                    ready.consumer_release(release)
                release.advance()
                read.advance()

        @cute.kernel
        def kernel(
            self,
            atom_a: cute.CopyAtom,
            mA: cute.Tensor,
            atom_b: cute.CopyAtom,
            mB: cute.Tensor,
            atom_c: cute.CopyAtom,
            mC: cute.Tensor,
            mma: cute.TiledMma,
            epi_mma: cute.TiledMma,
            a_layout: cute.ComposedLayout,
            b_layout: cute.ComposedLayout,
            epi_layout: cute.ComposedLayout,
            gy: cutlass.Int32,
            mRowScale=None,
        ):
            tid, _, _ = cute.arch.thread_idx()
            warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
            dest, row_base, _ = cute.arch.block_idx()
            descriptors = cute.ceil_div(mA.shape[0], BM)
            tiles = (descriptors - row_base + gy - 1) // gy
            slabs = tiles * self.k_steps
            smem = SmemAllocator()
            storage = smem.allocate(self.shared_storage)
            sA = storage.sA.get_tensor(a_layout.outer, swizzle=a_layout.inner)
            sB = storage.sB.get_tensor(b_layout.outer, swizzle=b_layout.inner)
            sE = smem.allocate_tensor(
                cutlass.Float32, epi_layout.outer, byte_alignment=1024, swizzle=epi_layout.inner
            )
            a_ready = pipeline.PipelineTmaAsync.create(
                barrier_storage=storage.a_barriers.data_ptr(),
                num_stages=self.a_stages,
                producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
                consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 8),
                tx_count=BM * BK * 4,
                cta_layout_vmnk=cute.make_layout((1, 1, 1, 1)),
                defer_sync=True,
            )
            b_ready = pipeline.PipelineTmaAsync.create(
                barrier_storage=storage.b_barriers.data_ptr(),
                num_stages=self.b_stages,
                producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
                consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 8),
                tx_count=192 * 2 * BK * 2,
                cta_layout_vmnk=cute.make_layout((1, 1, 1, 1)),
                defer_sync=True,
            )
            outputs = pipeline.PipelineAsync.create(
                barrier_storage=storage.output_barriers.data_ptr(),
                num_stages=self.epi_stages,
                producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 8),
                consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
                defer_sync=True,
            )
            cute.arch.mbarrier_init_fence()
            cute.arch.sync_threads()
            if warp < 4:
                cute.arch.setmaxregister_decrease(24)
                if warp == 0:
                    cpasync.prefetch_descriptor(atom_a)
                    write_a = pipeline.make_pipeline_state(
                        pipeline.PipelineUserType.Producer,
                        self.a_stages,
                    )
                    for slab in cutlass.range(slabs, unroll=1):
                        a_ready.producer_acquire(write_a)
                        tile = slab // self.k_steps
                        kk = slab % self.k_steps
                        row = (row_base + tile * gy) * BM
                        gA = cute.local_tile(
                            cute.domain_offset((row, 0), mA), (BM, BK), (None, None)
                        )
                        shared_a, global_a = cpasync.tma_partition(
                            atom_a,
                            0,
                            cute.make_layout(1),
                            cute.group_modes(sA, 0, 2),
                            cute.group_modes(gA, 0, 2),
                        )
                        cute.copy(
                            atom_a,
                            global_a[(None, 0, kk)],
                            shared_a[(None, write_a.index)],
                            tma_bar_ptr=a_ready.producer_get_barrier(write_a),
                        )
                        a_ready.producer_commit(write_a)
                        write_a.advance()
                    a_ready.producer_tail(write_a.clone())
                if warp == 2:
                    cpasync.prefetch_descriptor(atom_b)
                    gB = cute.local_tile(mB, (192, 2 * BK), (None, None))
                    shared_b, global_b = cpasync.tma_partition(
                        atom_b,
                        0,
                        cute.make_layout(1),
                        cute.group_modes(sB, 0, 2),
                        cute.group_modes(gB, 0, 2),
                    )
                    write_b = pipeline.make_pipeline_state(
                        pipeline.PipelineUserType.Producer,
                        self.b_stages,
                    )
                    for slab in cutlass.range(slabs, unroll=1):
                        b_ready.producer_acquire(write_b)
                        kk = slab % self.k_steps
                        block = (kk // 4) * 4 + dest
                        cute.copy(
                            atom_b,
                            global_b[(None, block, kk % 4)],
                            shared_b[(None, write_b.index)],
                            tma_bar_ptr=b_ready.producer_get_barrier(write_b),
                            cache_policy=_weight_evict_last_policy(),
                        )
                        b_ready.producer_commit(write_b)
                        write_b.advance()
                    b_ready.producer_tail(write_b.clone())
                if warp == 1:
                    self._offload_store(outputs, atom_c, mC, sE, dest, row_base, gy, tiles)
            else:
                cute.arch.setmaxregister_increase(240)
                math_tid = tid - 128
                wg = cute.arch.make_warp_uniform(math_tid // 128)
                mma_tid = (math_tid & ~20) | ((math_tid & 4) << 2) | ((math_tid & 16) >> 2)
                thread_mma = mma.get_slice(mma_tid)
                thread_b = mma.get_slice(wg * 128)
                thread_epi = epi_mma.get_slice(mma_tid)
                pA = thread_mma.partition_A(sA)
                rB = mma.make_fragment_B(thread_b.partition_B(sB))
                template = pA[(None, None, 0, 0)]
                rA = [
                    [cute.make_rmem_tensor(template.shape, cutlass.Float16) for _ in range(2)]
                    for _ in range(2)
                ]
                raw0 = cute.make_rmem_tensor(template.shape, cutlass.Float32)
                raw1 = cute.make_rmem_tensor(template.shape, cutlass.Float32)
                a_lane = math_tid % 32
                a_grp = a_lane % 8
                a_grp_p = (a_grp & 2) | ((a_grp & 1) << 2) | ((a_grp & 4) >> 2)
                a_row = (math_tid // 32) * 16 + a_grp_p + 8 * ((a_lane // 8) % 2)
                a_base = (
                    storage.sA.data_ptr().toint()
                    + a_row * (BK * 4)
                    + ((16 * (a_lane // 16)) ^ (a_grp_p << 4))
                )
                cc = thread_mma.partition_C(cute.make_identity_tensor((BM, 192)))
                acc = cute.make_rmem_tensor(cc.shape, cutlass.Float32)
                partial = cute.make_rmem_tensor(cc.shape, cutlass.Float32)
                copy64 = cute.make_copy_atom(
                    cute.nvgpu.CopyUniversalOp(), cutlass.Float32, num_bits_per_copy=64
                )
                # One 128-thread barrier per math warpgroup; each N64 packet slot
                # needs both warpgroups' ready arrivals before the store warp reads it.
                publish_barrier = pipeline.NamedBarrier(barrier_id=1 + wg, num_threads=128)  # noqa: F841 - retain the qualified device schedule.
                a_read = pipeline.make_pipeline_state(
                    pipeline.PipelineUserType.Consumer, self.a_stages
                )
                b_read = pipeline.make_pipeline_state(
                    pipeline.PipelineUserType.Consumer, self.b_stages
                )
                publish = pipeline.make_pipeline_state(
                    pipeline.PipelineUserType.Producer, self.epi_stages
                )
                # One-time start offset: warpgroup 1 issues its first BK32 partial only
                # after warpgroup 0's first K16 group retired, so one group's FP32 outer
                # additions overlap the other group's remaining WGMMAs.
                start_offset = pipeline.NamedBarrier(barrier_id=3, num_threads=256)
                # Prime both FP32 source caches, then release the raw A stage.
                a_ready.consumer_wait(a_read)
                self._lds_a_frag(raw0, a_base, a_read.index, 0)
                self._lds_a_frag(raw1, a_base, a_read.index, 1)
                row_scales = _load_row_scale_pair(mRowScale, row_base * BM, cc, False)
                values = _scale_a_values(raw0.load(), row_scales)
                high = values.to(cutlass.Float16)
                low = (values - high.to(cutlass.Float32)).to(cutlass.Float16)
                rA[0][0].store(high)
                rA[0][1].store(low)
                cute.arch.fence_proxy("async.shared", space="cta")
                cute.arch.sync_warp()
                a_ready.consumer_release(a_read)
                a_read.advance()
                acc.fill(0.0)
                for tile in cutlass.range(tiles, unroll=1):
                    row_scales = _load_row_scale_pair(
                        mRowScale, (row_base + tile * gy) * BM, cc, False
                    )
                    for kk in cutlass.range(self.k_steps, unroll=1):
                        b_ready.consumer_wait(b_read)
                        stage = b_read.index
                        if wg == 1:
                            if tile == 0:
                                if kk == 0:
                                    start_offset.arrive_and_wait()
                        warpgroup.fence()
                        big = rB[(None, None, 0, stage)]
                        small = rB[(None, None, 2, stage)]
                        mma.set(warpgroup.Field.ACCUMULATE, False)
                        cute.gemm(mma, partial, rA[0][1], big, partial)
                        mma.set(warpgroup.Field.ACCUMULATE, True)
                        cute.gemm(mma, partial, rA[0][0], small, partial)
                        cute.gemm(mma, partial, rA[0][0], big, partial)
                        warpgroup.commit_group()
                        values = _scale_a_values(raw1.load(), row_scales)
                        high = values.to(cutlass.Float16)
                        low = (values - high.to(cutlass.Float32)).to(cutlass.Float16)
                        rA[1][0].store(high)
                        rA[1][1].store(low)
                        warpgroup.fence()
                        big = rB[(None, None, 1, stage)]
                        small = rB[(None, None, 3, stage)]
                        cute.gemm(mma, partial, rA[1][1], big, partial)
                        cute.gemm(mma, partial, rA[1][0], small, partial)
                        cute.gemm(mma, partial, rA[1][0], big, partial)
                        warpgroup.commit_group()
                        if kk == 0:
                            if tile > 0:
                                if cutlass.const_expr(mRowScale is None):
                                    _unscale_acc(
                                        acc,
                                        _load_row_scale_pair(
                                            mRowScale, (row_base + (tile - 1) * gy) * BM, cc, False
                                        ),
                                    )
                                pend = []
                                for chunk in cutlass.range_constexpr(3):
                                    outputs.producer_acquire(publish)
                                    target = thread_epi.partition_C(sE[(None, None, publish.index)])
                                    source = cute.make_tensor(
                                        acc.iterator + chunk * 32, cute.make_layout(target.shape)
                                    )
                                    cute.copy(copy64, source, target)
                                    pend.append(publish.clone())
                                    publish.advance()
                                cute.arch.fence_proxy("async.shared", space="cta")
                                cute.arch.sync_warp()
                                if math_tid % 32 == 0:
                                    for chunk in cutlass.range_constexpr(3):
                                        outputs.producer_commit(pend[chunk])
                                acc.fill(0.0)
                        if b_read.count + 1 < slabs:
                            a_ready.consumer_wait(a_read)
                            self._lds_a_frag(raw0, a_base, a_read.index, 0)
                            self._lds_a_frag(raw1, a_base, a_read.index, 1)
                            cute.arch.fence_proxy("async.shared", space="cta")
                            cute.arch.sync_warp()
                            a_ready.consumer_release(a_read)
                            a_read.advance()
                        warpgroup.wait_group(1)
                        if wg == 0:
                            if tile == 0:
                                if kk == 0:
                                    cute.arch.barrier_arrive(
                                        barrier_id=3,
                                        number_of_threads=256,
                                        aligned=False,
                                    )
                        next_a_scales = row_scales
                        if cutlass.const_expr(mRowScale is not None):
                            ns0, ns1 = row_scales
                            if kk + 1 == self.k_steps:
                                # Only this split consumes the successor row. Avoid
                                # retaining its two factors throughout the K loop.
                                ns0, ns1 = _load_row_scale_pair(
                                    mRowScale,
                                    (row_base + cutlass.min(tile + 1, tiles - 1) * gy) * BM,
                                    cc,
                                    False,
                                )
                            next_a_scales = (ns0, ns1)
                        values = _scale_a_values(raw0.load(), next_a_scales)
                        high = values.to(cutlass.Float16)
                        low = (values - high.to(cutlass.Float32)).to(cutlass.Float16)
                        rA[0][0].store(high)
                        rA[0][1].store(low)
                        warpgroup.fence()
                        warpgroup.wait_group(0)
                        b_ready.consumer_release(b_read)
                        b_read.advance()
                        for i in cutlass.range_constexpr(cute.size(partial)):
                            acc[i] = cute.math.add(
                                acc[i],
                                partial[i],
                                rounding=cute.math.RoundingMode.NEAREST_EVEN,
                                ftz=False,
                            )
                    if cutlass.const_expr(mRowScale is not None):
                        # The final partial has retired and been folded. Unscale
                        # here while that 96-register partial is dead, before
                        # the next tile starts its first WGMMA partial.
                        _unscale_acc(acc, row_scales)
                if cutlass.const_expr(mRowScale is None):
                    _unscale_acc(
                        acc,
                        _load_row_scale_pair(
                            mRowScale, (row_base + (tiles - 1) * gy) * BM, cc, False
                        ),
                    )
                for chunk in cutlass.range_constexpr(3):
                    outputs.producer_acquire(publish)
                    target = thread_epi.partition_C(sE[(None, None, publish.index)])
                    source = cute.make_tensor(
                        acc.iterator + chunk * 32, cute.make_layout(target.shape)
                    )
                    cute.copy(copy64, source, target)
                    cute.arch.fence_proxy("async.shared", space="cta")
                    cute.arch.sync_warp()
                    if math_tid % 32 == 0:
                        outputs.producer_commit(publish)
                    publish.advance()
                if math_tid % 128 == 0:
                    outputs.producer_tail(publish.clone())

    LEAF0BATCH = Conv1DxRealE3Batched()

    _CPLX_GROUPS = (
        (((0, 1), (1, 1)), ((0, 0),)),  # split(real + imag) -> t0 -> acc0
        (((1, 1),), ((2, 2),)),  # split(imag)        -> t2 -> acc2
        (((0, 1),), ((1, 1),)),  # split(real)        -> t1 -> acc1
    )
    # out_specs: (column delta, accumulator reused for the result, (term, sign)...)

    def _cplx_out(delta):
        return ((0, 2, ((0, 1), (2, 1))), (delta, 1, ((0, 1), (1, -1))))

    LEAF1 = Conv1DxComplex1SplitPrefetch(
        defer_second=True,
        num_a=2,
        num_b=3,
        s_count=2,
        base=(30, 38, 46),
        stride_s=(4, 4, 4),
        groups=_CPLX_GROUPS,
        num_d=4,
        d_mult=1,
        num_acc=3,
        out_specs=_cplx_out(512),
        stages=3,
        reuse_complex_sources=True,
        dedicated_producer=True,
    )
    LEAF2 = Conv1DxComplex1SplitPrefetch(
        defer_second=True,
        num_a=2,
        num_b=3,
        s_count=1,
        base=(54, 56, 58),
        stride_s=(0, 0, 0),
        groups=_CPLX_GROUPS,
        num_d=2,
        d_mult=1,
        num_acc=3,
        out_specs=_cplx_out(256),
        stages=2,
        reuse_complex_sources=True,
        dedicated_producer=True,
    )

    # Dense complex2 holds all four immutable B slabs for its full persistent
    # row walk. Halving N keeps this weight payload at the original B-ring size.
    LEAF2R = Conv1DxComplex1SplitPrefetch(
        defer_second=True,
        resident_b=True,
        rA_buffers=3,
        num_a=2,
        num_b=3,
        s_count=1,
        base=(54, 56, 58),
        stride_s=(0, 0, 0),
        groups=_CPLX_GROUPS,
        num_d=4,
        d_mult=1,
        num_acc=3,
        out_specs=_cplx_out(256),
        stages=2,
        bn=64,
        reuse_complex_sources=True,
        dedicated_producer=True,
    )

    class Conv1DxComplexFused(Conv1DxComplex1SplitPrefetch):
        """Dense complex1 and complex2 tiles interleaved in one persistent grid.

        Every complex1 tile (8 BK32 slabs) and complex2 tile (4 slabs) keeps the
        unchanged per-tile RS-WGMMA schedule, continuous accumulators and Gaussian
        3M epilogue; only the tile walk and the TMA descriptors are per tile.
        """

        def __init__(self):
            super().__init__(
                defer_second=True,
                num_a=2,
                num_b=3,
                s_count=2,
                base=(30, 38, 46),
                stride_s=(4, 4, 4),
                groups=_CPLX_GROUPS,
                num_d=4,
                d_mult=1,
                num_acc=3,
                out_specs=_cplx_out(512),
                stages=3,
                reuse_complex_sources=True,
                dedicated_producer=True,
            )
            self.routed = False
            self.ks1 = 8
            self.ks2 = 4
            # Combined packed weights: 4x8 complex1 blocks, then 2x4 complex2 blocks.
            self.blk2 = 32

        @cute.jit
        def _load_a_reuse_raw(
            self,
            rSrcReal: cute.Tensor,
            rSrcImag: cute.Tensor,
            kb: cutlass.Int32,
            stage: cutlass.Int32,
            gi: cutlass.Constexpr,
            a_base: cutlass.Int32,
        ):
            # Recycle only the FP32 cache whose prior Gaussian term is complete.
            # Live WGMMA groups read the independent FP16 register fragments.
            if cutlass.const_expr(gi == 1):
                self._lds_a_frag(rSrcImag, a_base, stage, 1, kb)
            elif cutlass.const_expr(gi == 2):
                self._lds_a_frag(rSrcReal, a_base, stage, 0, kb)

        @cute.jit
        def _split_a_reuse(
            self,
            tCsA: cute.Tensor,
            rSrcReal: cute.Tensor,
            rSrcImag: cute.Tensor,
            rHigh: cute.Tensor,
            rLow: cute.Tensor,
            kb: cutlass.Int32,
            stage: cutlass.Int32,
            gi: cutlass.Constexpr,
            a_base: cutlass.Int32 = 0,
            manual: cutlass.Constexpr = False,
            raw_loaded: cutlass.Constexpr = False,
            row_scales=None,
        ):
            # Only this dense fused class has the raw-load/conversion split.
            if cutlass.const_expr(gi == 1):
                if cutlass.const_expr(manual):
                    if cutlass.const_expr(not raw_loaded):
                        self._lds_a_frag(rSrcImag, a_base, stage, 1, kb)
                    values = rSrcImag.load()
                else:
                    values = tCsA[(None, None, kb, stage * self.num_a + 1)].load()
                if cutlass.const_expr(manual):
                    values = _scale_a_values(values, row_scales)
                rSrcImag.store(values)
            elif cutlass.const_expr(gi == 2):
                if cutlass.const_expr(manual):
                    if cutlass.const_expr(not raw_loaded):
                        self._lds_a_frag(rSrcReal, a_base, stage, 0, kb)
                    values = _scale_a_values(rSrcReal.load(), row_scales)
                else:
                    values = tCsA[(None, None, kb, stage * self.num_a)].load()
                rSrcReal.store(values + rSrcImag.load())
            else:
                values = rSrcReal.load()
            if cutlass.const_expr(not manual):
                values = _scale_a_values(values, row_scales)
            high = values.to(cutlass.Float16)
            residual = values - high.to(cutlass.Float32)
            low = residual.to(cutlass.Float16)
            rHigh.store(high)
            rLow.store(low)

    class Conv1DxComplexJobRecurrence(Conv1DxComplexFused):
        """Identical interleaved job order with per-call integer phase recurrences.

        At job j, q0=floor((j*n2+j_off)/n_jobs) and error is that
        numerator modulo n_jobs. Since n2<=n_jobs, one subtraction computes
        the same next job type and preserves its original row-band phase.
        """

        @cute.jit
        def _offload_store_fused(
            self,
            ready,
            atom: cute.CopyAtom,
            output: cute.Tensor,
            atom2: cute.CopyAtom,
            output2: cute.Tensor,
            shared: cute.Tensor,
            d: cutlass.Int32,
            d2: cutlass.Int32,
            bidy: cutlass.Int32,
            gy: cutlass.Int32,
            l2: cutlass.Int32,
            n2: cutlass.Int32,
            n_jobs: cutlass.Int32,
            j_off: cutlass.Int32,
        ):
            output_policy = _output_evict_first_policy()
            read = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 2)
            release = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 2)
            outer = shared.layout
            panels = cute.make_tensor(
                shared.iterator,
                cute.make_layout(
                    (outer.shape[0], 32, 2, 2),
                    stride=(outer.stride[0], 1, self.bm * 32, self.bm * 64),
                ),
            )
            store_q = cutlass.Int32(0)
            store_error = j_off
            for job in cutlass.range(n_jobs, unroll=1):
                store_q0 = store_q
                store_error = store_error + n2
                is2 = store_error >= n_jobs
                if is2:
                    store_error = store_error - n_jobs
                    store_q = store_q + 1
                tile = bidy + (job - store_q0) * gy
                dj = d
                if is2:
                    tile = l2 + store_q0 * (2 * gy)
                    dj = d2
                row = tile * self.bm
                for c in cutlass.range_constexpr(4):
                    ready.consumer_wait(read)
                    output_index = c // 2
                    half = c % 2
                    if is2:
                        panel = dj * 4 + output_index * (2 * PATH // 32) + half * 2
                        global_tile = cute.local_tile(
                            cute.domain_offset((row, 0, panel), output2),
                            (self.bm, 32, 2),
                            (0, 0, 0),
                        )
                        source, target = cpasync.tma_partition(
                            atom2,
                            0,
                            cute.make_layout(1),
                            cute.group_modes(panels, 0, 3),
                            cute.group_modes(global_tile, 0, 3),
                        )
                        cute.copy(
                            atom2, source[(None, read.index)], target, cache_policy=output_policy
                        )
                    else:
                        panel = dj * 4 + output_index * (self.out_specs[1][0] // 32) + half * 2
                        global_tile = cute.local_tile(
                            cute.domain_offset((row, 0, panel), output),
                            (self.bm, 32, 2),
                            (0, 0, 0),
                        )
                        source, target = cpasync.tma_partition(
                            atom,
                            0,
                            cute.make_layout(1),
                            cute.group_modes(panels, 0, 3),
                            cute.group_modes(global_tile, 0, 3),
                        )
                        cute.copy(
                            atom, source[(None, read.index)], target, cache_policy=output_policy
                        )
                    cute.arch.cp_async_bulk_commit_group()
                    if job * 4 + c > 0:
                        cute.arch.cp_async_bulk_wait_group(1, read=True)
                        cute.arch.sync_warp()
                        if cute.arch.lane_idx() == 0:
                            ready.consumer_release(release)
                        release.advance()
                    read.advance()
            cute.arch.cp_async_bulk_wait_group(0, read=True)
            cute.arch.sync_warp()
            if cute.arch.lane_idx() == 0:
                ready.consumer_release(release)
            release.advance()

    class Conv1DxComplexEpi4(Conv1DxComplexJobRecurrence):
        """Job-recurrence complex grid with one private N128 output slot per WG.

        Each math warpgroup owns a contiguous 64x128 arena with the helper's
        natural N32-blocked SW128 layout. One stage-one pipeline publishes the
        complete output. K accumulation order is unchanged. Metadata-enabled
        3M joins use one RN FMA per output; boundary rounding can differ.
        """

        def __init__(self, wg_offset_steps=0, eager_release=False):
            super().__init__()
            self.wg_offset_steps = wg_offset_steps
            self.eager_release = True
            # One 64x128 private half-slot per WG keeps the 64 KiB E footprint.
            self.hold_n = 128
            self.epi_slots = 1

        @cute.jit
        def __call__(
            self,
            mA: cute.Tensor,
            mA2: cute.Tensor,
            mPacked: cute.Tensor,
            mC: cute.Tensor,
            mC2: cute.Tensor,
            mRowTiles: cute.Tensor,
            grid_y_cap: cutlass.Int32,
            stream: cuda.CUstream,
            mRowScale=None,
        ):
            self.packed_a = True
            tiled_mma = sm90_utils.make_trivial_tiled_mma(
                cutlass.Float16,
                cutlass.Float16,
                OperandMajorMode.K,
                OperandMajorMode.K,
                cutlass.Float32,
                (self.num_wg, 1, 1),
                (64, self.bn),
                warpgroup.OperandSource.RMEM,
            )
            tiled_mma_h = sm90_utils.make_trivial_tiled_mma(
                cutlass.Float16,
                cutlass.Float16,
                OperandMajorMode.K,
                OperandMajorMode.K,
                cutlass.Float32,
                (1, 1, 1),
                (64, self.hold_n),
                warpgroup.OperandSource.RMEM,
            )
            a_atom = warpgroup.make_smem_layout_atom(
                warpgroup.SmemLayoutAtomKind.K_SW128, cutlass.Float32
            )
            a_smem_layout_staged = cute.tile_to_shape(
                a_atom, (self.bm, BK, self.a_slots), order=(0, 1, 2)
            )
            b_atom = warpgroup.make_smem_layout_atom(
                warpgroup.SmemLayoutAtomKind.K_SW128, cutlass.Float16
            )
            b_smem_layout_staged = cute.tile_to_shape(
                b_atom, (self.bn, 2 * BK, self.num_b, self.b_stages), order=(0, 1, 2, 3)
            )
            b_smem_layout = cute.slice_(b_smem_layout_staged, (None, None, None, 0))
            op = cpasync.CopyBulkTensorTileG2SOp()
            a_outer = cute.coalesce(a_smem_layout_staged.outer, target_profile=(1, 1, 1))
            a_tma_staged = cute.make_composed_layout(
                a_smem_layout_staged.inner,
                0,
                cute.make_layout(
                    (a_outer.shape[0], a_outer.shape[1], self.num_a, self.stages),
                    stride=(
                        a_outer.stride[0],
                        a_outer.stride[1],
                        a_outer.stride[2],
                        self.num_a * a_outer.stride[2],
                    ),
                ),
            )
            a_tma = cute.slice_(a_tma_staged, (None, None, None, 0))
            # Metadata-only views of the live real/imaginary channel planes.
            source_a1 = cute.make_tensor(
                mA.iterator,
                cute.make_layout(
                    (mA.shape[0], 2 * PATH, self.num_a),
                    stride=(mA.stride[0], 1, 2 * PATH),
                ),
            )
            source_a2 = cute.make_tensor(
                mA2.iterator,
                cute.make_layout(
                    (mA2.shape[0], PATH, self.num_a),
                    stride=(mA2.stride[0], 1, PATH),
                ),
            )
            tma_atom_a, tma_tensor_a = cpasync.make_tiled_tma_atom(
                op, source_a1, a_tma, (self.bm, BK, self.num_a)
            )
            tma_atom_a2, tma_tensor_a2 = cpasync.make_tiled_tma_atom(
                op, source_a2, a_tma, (self.bm, BK, self.num_a)
            )
            tma_atom_packed, tma_tensor_packed = cpasync.make_tiled_tma_atom(
                op, mPacked, b_smem_layout, (self.bn, 2 * BK, self.num_b)
            )
            # The final dimension is private WG ownership, not pipeline stages.
            # Each 32 KiB arena keeps the helper's natural N32-blocked SW128
            # layout: adjacent physical rows are 128 bytes apart.
            epi_layout = sm90_utils.make_smem_layout_epi(
                cutlass.Float32,
                LayoutEnum.ROW_MAJOR,
                (64, 128),
                self.num_wg,
            )
            epi_tma_layout = cute.make_composed_layout(
                epi_layout.inner,
                0,
                cute.make_layout(
                    ((8, 8), 32, 4),
                    stride=((32, 256), 1, 64 * 32),
                ),
            )
            output_view = cute.make_tensor(
                mC.iterator,
                cute.make_layout(
                    (mC.shape[0], 32, mC.shape[1] // 32),
                    stride=(mC.stride[0], 1, 32),
                ),
            )
            output_view2 = cute.make_tensor(
                mC2.iterator,
                cute.make_layout(
                    (mC2.shape[0], 32, mC2.shape[1] // 32),
                    stride=(mC2.stride[0], 1, 32),
                ),
            )
            tma_atom_c, tma_tensor_c = cpasync.make_tiled_tma_atom(
                cpasync.CopyBulkTensorTileS2GOp(),
                output_view,
                epi_tma_layout,
                (64, 32, 4),
            )
            tma_atom_c2, tma_tensor_c2 = cpasync.make_tiled_tma_atom(
                cpasync.CopyBulkTensorTileS2GOp(),
                output_view2,
                epi_tma_layout,
                (64, 32, 4),
            )

            @cute.struct
            class SharedStorage:
                mainloop_pipeline_array_ptr: cute.struct.MemRange[cutlass.Int64, self.stages * 2]
                b_pipeline_array_ptr: cute.struct.MemRange[cutlass.Int64, self.b_stages * 2]
                epilogue_ready: cute.struct.MemRange[cutlass.Int64, 4 * self.epi_slots]
                sA: cute.struct.Align[
                    cute.struct.MemRange[cutlass.Float32, cute.cosize(a_smem_layout_staged)],
                    self.buffer_align_bytes,
                ]
                sB: cute.struct.Align[
                    cute.struct.MemRange[cutlass.Float16, cute.cosize(b_smem_layout_staged)],
                    self.buffer_align_bytes,
                ]

            self.shared_storage = SharedStorage
            gy = cutlass.min(cute.ceil_div(mA.shape[0], self.bm), grid_y_cap)
            self.kernel(
                tma_atom_a,
                tma_tensor_a,
                tma_atom_packed,
                tma_tensor_packed,
                mC,
                tiled_mma,
                tiled_mma_h,
                a_smem_layout_staged,
                b_smem_layout_staged,
                mRowTiles,
                gy,
                tma_atom_c,
                tma_tensor_c,
                epi_layout,
                tma_atom_a2,
                tma_tensor_a2,
                tma_atom_c2,
                tma_tensor_c2,
                mRowScale,
            ).launch(
                grid=(self.num_d, gy, 1),
                block=[self.threads + 128, 1, 1],
                min_blocks_per_mp=1,
                stream=stream,
            )
            return  # noqa: PLR1711 - explicit CuTe JIT host boundary

        @cute.jit
        def _store_epi_affine(self, atom, values, private_epi, tidx):
            # Fixed Epi4 m64n128 C fragment; private arena is 1024-byte aligned.
            # SW128 only changes byte-address bits4..6. Row+8 is therefore
            # exactly +1024 bytes after swizzling, and each N32 panel is +8192.
            lane = tidx % 32
            row = 16 * (tidx // 32) + lane // 4
            row = (row & ~5) | ((row & 1) << 2) | ((row & 4) >> 2)
            base = private_epi.iterator.toint() + 128 * row + 8 * (lane % 4)
            b0 = base
            b1 = base + 32
            b2 = base + 64
            b3 = base + 96
            bases = (
                b0 ^ ((b0 >> 3) & 112),
                b1 ^ ((b1 >> 3) & 112),
                b2 ^ ((b2 >> 3) & 112),
                b3 ^ ((b3 >> 3) & 112),
            )
            for n in cutlass.range_constexpr(16):
                source = cute.make_tensor(
                    values.iterator + 4 * n,
                    cute.make_layout((2, 2)),
                )
                target = cute.make_tensor(
                    cute.make_ptr(
                        cutlass.Float32,
                        bases[n % 4] + 8192 * (n // 4),
                        cutlass.AddressSpace.smem,
                        assumed_align=8,
                    ),
                    cute.make_layout((2, 2), stride=(1, 256)),
                )
                # Two original STS.64 in row0,row8 order. Express the second
                # address as an immediate offset instead of a fifth live base.
                cute.copy(atom, source, target)

        @cute.jit
        def _offload_store_wg(
            self,
            ready,
            atom: cute.CopyAtom,
            output: cute.Tensor,
            atom2: cute.CopyAtom,
            output2: cute.Tensor,
            shared: cute.Tensor,
            d: cutlass.Int32,
            d2: cutlass.Int32,
            bidy: cutlass.Int32,
            gy: cutlass.Int32,
            l2: cutlass.Int32,
            n2: cutlass.Int32,
            n_jobs: cutlass.Int32,
            j_off: cutlass.Int32,
            wg: cutlass.Constexpr,
        ):
            output_policy = _output_evict_first_policy()
            read = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.epi_slots)
            release = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, self.epi_slots
            )
            panels = cute.make_tensor(
                shared.iterator + wg * 64 * 128,
                cute.make_layout(
                    ((8, 8), 32, 4, self.epi_slots),
                    stride=((32, 256), 1, 64 * 32, 64 * 128),
                ),
            )
            store_q = cutlass.Int32(0)
            store_error = j_off
            for job in cutlass.range(n_jobs, unroll=1):
                store_q0 = store_q
                store_error = store_error + n2
                is2 = store_error >= n_jobs
                if is2:
                    store_error = store_error - n_jobs
                    store_q = store_q + 1
                tile = bidy + (job - store_q0) * gy
                dj = d
                if is2:
                    tile = l2 + store_q0 * (2 * gy)
                    dj = d2
                row = tile * self.bm + wg * 64
                for output_index in cutlass.range_constexpr(2):
                    ready.consumer_wait(read)
                    if is2:
                        panel = dj * 4 + output_index * (2 * PATH // 32)
                        global_tile = cute.local_tile(
                            cute.domain_offset((row, 0, panel), output2),
                            (64, 32, 4),
                            (0, 0, 0),
                        )
                        source, target = cpasync.tma_partition(
                            atom2,
                            0,
                            cute.make_layout(1),
                            cute.group_modes(panels, 0, 3),
                            cute.group_modes(global_tile, 0, 3),
                        )
                        cute.copy(
                            atom2, source[(None, read.index)], target, cache_policy=output_policy
                        )
                    else:
                        panel = dj * 4 + output_index * (self.out_specs[1][0] // 32)
                        global_tile = cute.local_tile(
                            cute.domain_offset((row, 0, panel), output),
                            (64, 32, 4),
                            (0, 0, 0),
                        )
                        source, target = cpasync.tma_partition(
                            atom,
                            0,
                            cute.make_layout(1),
                            cute.group_modes(panels, 0, 3),
                            cute.group_modes(global_tile, 0, 3),
                        )
                        cute.copy(
                            atom, source[(None, read.index)], target, cache_policy=output_policy
                        )
                    cute.arch.cp_async_bulk_commit_group()
                    # Stage one cannot be reused until this complete output's
                    # TMA read has retired. Global write completion is drained below.
                    cute.arch.cp_async_bulk_wait_group(0, read=True)
                    cute.arch.sync_warp()
                    if cute.arch.lane_idx() == 0:
                        ready.consumer_release(release)
                    release.advance()
                    read.advance()
            cute.arch.cp_async_bulk_wait_group(0, read=False)

        @cute.kernel
        def kernel(
            self,
            tma_atom_a: cute.CopyAtom,
            mA: cute.Tensor,
            tma_atom_packed: cute.CopyAtom,
            mPacked: cute.Tensor,
            mC: cute.Tensor,
            tiled_mma: cute.TiledMma,
            tiled_mma_h: cute.TiledMma,
            a_smem_layout_staged: cute.ComposedLayout,
            b_smem_layout_staged: cute.ComposedLayout,
            mRowTiles: cute.Tensor,
            gy: cutlass.Int32,
            tma_atom_c,
            tma_tensor_c: cute.Tensor,
            epi_layout: cute.ComposedLayout,
            tma_atom_a2: cute.CopyAtom,
            mA2: cute.Tensor,
            tma_atom_c2,
            tma_tensor_c2: cute.Tensor,
            mRowScale=None,
        ):
            warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
            bidx, bidy, _ = cute.arch.block_idx()
            tidx, _, _ = cute.arch.thread_idx()

            d = cutlass.Int32(bidx) * self.d_mult
            bidy_i = cutlass.Int32(bidy)
            active_count = cute.ceil_div(mC.shape[0], self.bm)
            if cutlass.const_expr(self.routed):
                # Native descriptors reserve column 3. Trim only the unused suffix;
                # interior zero-valid entries remain safe predicated no-store tiles.
                active_count = mRowTiles.shape[0]
                trimming = cutlass.Boolean(True)
                while trimming:
                    if active_count > 0:
                        last_valid = cute.arch.make_warp_uniform(mRowTiles[(active_count - 1, 1)])
                        if last_valid == 0:
                            active_count = active_count - 1
                        else:
                            trimming = cutlass.Boolean(False)
                    else:
                        trimming = cutlass.Boolean(False)
            # Each CTA walks the single device-resident descriptor table.  This is
            # also the batch=1 path; no host route loop or extra launch is needed.
            # complex1 lane: destination bidx over row tiles bidy, bidy+gy, ...
            # complex2 lane: destination bidx%2 over row tiles l2, l2+2gy, ...
            n1 = cutlass.Int32(0)
            if bidy_i < active_count:
                n1 = (active_count - bidy_i + gy - 1) // gy
            l2 = bidy_i * 2 + cutlass.Int32(bidx) // 2
            d2 = cutlass.Int32(bidx) % 2
            n2 = cutlass.Int32(0)
            if l2 < active_count:
                n2 = (active_count - l2 + 2 * gy - 1) // (2 * gy)
            n_tiles = n1 + n2
            # Row-band phase offset spreads the DRAM-heavy complex2 tiles in time.
            j_off = cutlass.Int32(0)
            if n_tiles > 0:
                j_off = (bidy_i * n_tiles) // gy
            total_slabs = n1 * self.ks1 + n2 * self.ks2

            # Capacity-only CTAs become inert without a host sync.  Guarding the
            # complete pipeline keeps sentinel descriptors from issuing TMA/WGMMA.
            if total_slabs > 0:
                if warp_idx == 0:
                    cpasync.prefetch_descriptor(tma_atom_a)
                    cpasync.prefetch_descriptor(tma_atom_a2)
                    cpasync.prefetch_descriptor(tma_atom_packed)

                # ---- smem ------------------------------------------------------
                a_smem_layout = cute.slice_(a_smem_layout_staged, (None, None, 0))
                b_smem_layout = cute.slice_(b_smem_layout_staged, (None, None, None, 0))
                tma_copy_bytes = self.num_a * cute.size_in_bytes(  # noqa: F841 - retain the qualified device schedule.
                    cutlass.Float32, a_smem_layout
                ) + cute.size_in_bytes(cutlass.Float16, b_smem_layout)

                smem = SmemAllocator()
                storage = smem.allocate(self.shared_storage)
                if cutlass.const_expr(not self.routed):
                    sE = smem.allocate_tensor(
                        cutlass.Float32,
                        epi_layout.outer,
                        byte_alignment=1024,
                        swizzle=epi_layout.inner,
                    )

                mainloop_pipeline = pipeline.PipelineTmaAsync.create(
                    barrier_storage=storage.mainloop_pipeline_array_ptr.data_ptr(),
                    num_stages=self.stages,
                    producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
                    consumer_group=pipeline.CooperativeGroup(
                        pipeline.Agent.Thread, self.threads // 32
                    ),
                    tx_count=self.num_a * cute.size_in_bytes(cutlass.Float32, a_smem_layout),
                    cta_layout_vmnk=cute.make_layout((1, 1, 1, 1)),
                    defer_sync=True,
                )
                b_pipeline = pipeline.PipelineTmaAsync.create(
                    barrier_storage=storage.b_pipeline_array_ptr.data_ptr(),
                    num_stages=self.b_stages,
                    producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
                    consumer_group=pipeline.CooperativeGroup(
                        pipeline.Agent.Thread, self.threads // 32
                    ),
                    tx_count=cute.size_in_bytes(cutlass.Float16, b_smem_layout),
                    cta_layout_vmnk=cute.make_layout((1, 1, 1, 1)),
                    defer_sync=True,
                )
                cute.arch.mbarrier_init_fence()
                cute.arch.sync_threads()

                sA = storage.sA.get_tensor(
                    a_smem_layout_staged.outer, swizzle=a_smem_layout_staged.inner
                )
                sB_packed = storage.sB.get_tensor(
                    b_smem_layout_staged.outer, swizzle=b_smem_layout_staged.inner
                )
                # WGMMA retains its original flattened plane/stage SLOT indexing.
                sB = cute.group_modes(sB_packed, 2, 4)
                if cutlass.const_expr(not self.routed):
                    # Warpgroup w owns rows [64w, 64w + 64) of the single N128
                    # slot and private barriers; store warp 2 + w drains it.
                    epi_ready0 = pipeline.PipelineAsync.create(
                        barrier_storage=storage.epilogue_ready.data_ptr(),
                        num_stages=self.epi_slots,
                        producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 4),
                        consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
                    )
                    epi_ready1 = pipeline.PipelineAsync.create(
                        barrier_storage=storage.epilogue_ready.data_ptr() + 2 * self.epi_slots,
                        num_stages=self.epi_slots,
                        producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 4),
                        consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
                    )

                # ---- gmem views -------------------------------------------------
                # A is rebased per descriptor in _produce.  Route starts can be
                # unaligned to BM128, so a single tensor-wide tile index is incorrect.
                cta_layout_1 = cute.make_layout(1)
                tPsB, tPgPacked = cpasync.tma_partition(
                    tma_atom_packed,
                    0,
                    cta_layout_1,
                    cute.group_modes(sB_packed, 0, 3),
                    cute.group_modes(mPacked, 0, 3),
                )

                # Pipeline creation above initializes all barriers before role divergence.
                producer_wg = False
                if cutlass.const_expr(self.dedicated_producer):
                    producer_wg = warp_idx < 4
                    if producer_wg:
                        cute.arch.setmaxregister_decrease(self.producer_regs)
                        if warp_idx == 0:
                            weight_policy = _weight_evict_last_policy()
                            b_load_state = pipeline.make_pipeline_state(
                                pipeline.PipelineUserType.Producer, self.b_stages
                            )
                            b_job_error = j_off
                            for _j in cutlass.range(n_tiles, unroll=1):
                                # B needs only the job type, not its row prefix.
                                b_job_error = b_job_error + n2
                                is2 = b_job_error >= n_tiles
                                dj = d
                                if is2:
                                    b_job_error = b_job_error - n_tiles
                                    dj = d2
                                blk = dj * self.ks1
                                ks = cutlass.Int32(self.ks1)
                                if is2:
                                    blk = self.blk2 + dj * self.ks2
                                    ks = cutlass.Int32(self.ks2)
                                for _k in cutlass.range(ks, unroll=1):
                                    b_pipeline.producer_acquire(b_load_state)
                                    cute.copy(
                                        tma_atom_packed,
                                        tPgPacked[(None, blk + _k)],
                                        tPsB[(None, b_load_state.index)],
                                        tma_bar_ptr=b_pipeline.producer_get_barrier(b_load_state),
                                        cache_policy=weight_policy,
                                    )
                                    b_load_state.advance()
                            b_pipeline.producer_tail(b_load_state)
                        if warp_idx == 1:
                            a_load_state = pipeline.make_pipeline_state(
                                pipeline.PipelineUserType.Producer, self.stages
                            )
                            a_outer = cute.coalesce(sA.layout, target_profile=(1, 1, 1))
                            planes = cute.make_tensor(
                                sA.iterator,
                                cute.make_layout(
                                    (a_outer.shape[0], a_outer.shape[1], self.num_a, self.stages),
                                    stride=(
                                        a_outer.stride[0],
                                        a_outer.stride[1],
                                        a_outer.stride[2],
                                        self.num_a * a_outer.stride[2],
                                    ),
                                ),
                            )
                            a_job_q = cutlass.Int32(0)
                            a_job_error = j_off
                            for _j in cutlass.range(n_tiles, unroll=1):
                                a_job_q0 = a_job_q
                                a_job_error = a_job_error + n2
                                is2 = a_job_error >= n_tiles
                                if is2:
                                    a_job_error = a_job_error - n_tiles
                                    a_job_q = a_job_q + 1
                                tile_j = bidy_i + (_j - a_job_q0) * gy
                                if is2:
                                    tile_j = l2 + a_job_q0 * (2 * gy)
                                row = tile_j * self.bm
                                if is2:
                                    gA = cute.local_tile(
                                        cute.domain_offset((row, 0, 0), mA2),
                                        (self.bm, BK, self.num_a),
                                        (None, None, 0),
                                    )
                                    dst, srcA = cpasync.tma_partition(
                                        tma_atom_a2,
                                        0,
                                        cute.make_layout(1),
                                        cute.group_modes(planes, 0, 3),
                                        cute.group_modes(gA, 0, 3),
                                    )
                                    for _k in cutlass.range(self.ks2, unroll=1):
                                        mainloop_pipeline.producer_acquire(a_load_state)
                                        cute.copy(
                                            tma_atom_a2,
                                            srcA[(None, 0, _k)],
                                            dst[(None, a_load_state.index)],
                                            tma_bar_ptr=mainloop_pipeline.producer_get_barrier(
                                                a_load_state
                                            ),
                                        )
                                        if _k + 2 < self.ks2:
                                            cute.prefetch(tma_atom_a2, srcA[(None, 0, _k + 2)])
                                        a_load_state.advance()
                                else:
                                    gA = cute.local_tile(
                                        cute.domain_offset((row, 0, 0), mA),
                                        (self.bm, BK, self.num_a),
                                        (None, None, 0),
                                    )
                                    dst, srcA = cpasync.tma_partition(
                                        tma_atom_a,
                                        0,
                                        cute.make_layout(1),
                                        cute.group_modes(planes, 0, 3),
                                        cute.group_modes(gA, 0, 3),
                                    )
                                    for _k in cutlass.range(self.ks1, unroll=1):
                                        mainloop_pipeline.producer_acquire(a_load_state)
                                        cute.copy(
                                            tma_atom_a,
                                            srcA[(None, 0, _k)],
                                            dst[(None, a_load_state.index)],
                                            tma_bar_ptr=mainloop_pipeline.producer_get_barrier(
                                                a_load_state
                                            ),
                                        )
                                        if _k + 2 < self.ks1:
                                            cute.prefetch(tma_atom_a, srcA[(None, 0, _k + 2)])
                                        a_load_state.advance()
                            mainloop_pipeline.producer_tail(a_load_state)
                        if cutlass.const_expr(not self.routed):
                            if warp_idx == 2:
                                self._offload_store_wg(
                                    epi_ready0,
                                    tma_atom_c,
                                    tma_tensor_c,
                                    tma_atom_c2,
                                    tma_tensor_c2,
                                    sE,
                                    d,
                                    d2,
                                    bidy_i,
                                    gy,
                                    l2,
                                    n2,
                                    n_tiles,
                                    j_off,
                                    0,
                                )
                            if warp_idx == 3:
                                self._offload_store_wg(
                                    epi_ready1,
                                    tma_atom_c,
                                    tma_tensor_c,
                                    tma_atom_c2,
                                    tma_tensor_c2,
                                    sE,
                                    d,
                                    d2,
                                    bidy_i,
                                    gy,
                                    l2,
                                    n2,
                                    n_tiles,
                                    j_off,
                                    1,
                                )

                if not producer_wg:
                    if cutlass.const_expr(self.dedicated_producer):
                        cute.arch.setmaxregister_increase(self.consumer_regs)
                        tidx = tidx - 128  # Preserve the original two-consumer fragment ownership.
                    # ---- mma partitions ---------------------------------------------
                    warp_group_idx = cute.arch.make_warp_uniform(
                        tidx // cute.arch.THREADS_PER_WARPGROUP
                    )
                    wg_thread_layout = cute.make_layout(
                        self.num_wg, stride=cute.arch.THREADS_PER_WARPGROUP
                    )
                    if cutlass.const_expr(not self.routed):
                        epi_full = epi_ready0.sync_object_full.recast_to_new_op_type(
                            epi_ready0.sync_object_full.op_type
                        )
                        epi_full.barrier_storage = (
                            epi_ready0.sync_object_full.mbarrier_base
                            + warp_group_idx * (2 * self.epi_slots)
                        )
                        epi_full.mbarrier_base = epi_full.barrier_storage
                        epi_empty = epi_ready0.sync_object_empty.recast_to_new_op_type(
                            epi_ready0.sync_object_empty.op_type
                        )
                        epi_empty.barrier_storage = (
                            epi_ready0.sync_object_empty.mbarrier_base
                            + warp_group_idx * (2 * self.epi_slots)
                        )
                        epi_empty.mbarrier_base = epi_empty.barrier_storage
                        epi_ready = pipeline.PipelineAsync(
                            epi_full, epi_empty, self.epi_slots, None, None
                        )
                        # One-time start offset: warpgroup 1 issues its first group only
                        # after warpgroup 0 retired ``wg_offset_steps`` groups.
                        wg_offset = pipeline.NamedBarrier(barrier_id=3, num_threads=256)
                    thr_mma_b = tiled_mma.get_slice(wg_thread_layout(warp_group_idx))
                    thr_mma_t = tiled_mma.get_slice(tidx)

                    tCsB = thr_mma_b.partition_B(sB)  # (MMA,MMA_N,MMA_K,SLOT)
                    tCrB = tiled_mma.make_fragment_B(tCsB)
                    consumer_a = sA
                    if cutlass.const_expr(not self.routed):
                        consumer_a = self._permute_m_view(sA)
                    tCsA = thr_mma_t.partition_A(consumer_a)

                    a_tmpl = tCsA[(None, None, 0, 0)]  # (MMA, MMA_M) template
                    # The RS-WGMMA A operand must sit in registers in the *canonical* value
                    # order of the atom's TV layout (value index = v0 + 2*v1 + 4*v2, i.e.
                    # compact ascending strides).  ``make_fragment_like`` would instead
                    # inherit the SMEM partition's stride order (1,4,2) and silently swap
                    # A-registers 1 and 2, mixing rows M / M+8 with columns K / K+8.
                    rA = [
                        [cute.make_rmem_tensor(a_tmpl.shape, cutlass.Float16) for _ in range(2)]
                        for _ in range(2)
                    ]

                    # The (kb, group) schedule of one k-step.  ``KB_PER_STEP`` is even, so
                    # the length is even and the rA[] double buffer keeps rotating across
                    # the k-step boundary as well as inside it.
                    #
                    # Group-major: every kb of a group before moving to the next group.
                    # A group owns exactly one accumulator, so this hands the tensor pipe
                    # ``KB_PER_STEP * 6`` consecutive WGMMAs that all target the same D
                    # instead of rotating D every six, and the one-step A-fragment
                    # lookahead then prefetches the *same* sign combination it is already
                    # issuing.  Accumulators are independent of each other, so reordering
                    # whole groups inside a k-step changes no summation order: every
                    # accumulator still sees its six products in the documented order and
                    # its k-blocks ascending, bit for bit.  (Leaves with a single group --
                    # LEAF0 -- are unaffected; the sequence is identical.)
                    # Hand-addressed raw A loads (dense complex1): this thread's fragment row
                    # is 16*warp + lane/4 with row bits 0 and 2 swapped (the permuted view);
                    # its K pair starts at column 2*(lane%4).
                    a_lane = tidx % 32
                    a_grp = a_lane % 8
                    a_grp_p = (a_grp & 2) | ((a_grp & 1) << 2) | ((a_grp & 4) >> 2)
                    a_row = (tidx // 32) * 16 + a_grp_p + 8 * ((a_lane // 8) % 2)
                    a_base = (
                        storage.sA.data_ptr().toint()
                        + a_row * (BK * 4)
                        + ((16 * (a_lane // 16)) ^ (a_grp_p << 4))
                    )
                    a_manual = not self.routed
                    if cutlass.const_expr(self.reuse_complex_sources):
                        # Reuse one live real/imag FP32 pair across all 3M terms.
                        # Each term still visits its K16 blocks in ascending order.
                        a_seq = tuple((kb, gi) for kb in range(KB_PER_STEP) for gi in (1, 2, 0))
                        rSrcReal = cute.make_rmem_tensor(a_tmpl.shape, cutlass.Float32)
                        rSrcImag = cute.make_rmem_tensor(a_tmpl.shape, cutlass.Float32)
                    else:
                        a_seq = tuple(
                            (kb, gi) for gi in range(len(self.groups)) for kb in range(KB_PER_STEP)
                        )
                    n_steps = len(a_seq)

                    # ---- output templates ---------------------------------------------
                    # The C tile origin moves with the m-tile, so the destination tensors
                    # are rebuilt inside the persistent loop; only the thread-invariant
                    # pieces (accumulators, the predication coordinate tile and the store
                    # atom) are hoisted here.
                    cC = cute.make_identity_tensor((self.bm, self.bn))
                    tCcC = thr_mma_t.partition_C(cC)
                    if cutlass.const_expr(not self.routed):
                        # Select a private 64-row arena before applying the RS
                        # row permutation; the MMA epilogue has one WG only.
                        private_epi = cute.local_tile(
                            sE,
                            (64, 128, 1),
                            (0, 0, warp_group_idx),
                        )
                        consumer_epi = self._permute_m_view(private_epi)  # noqa: F841 - retain the qualified device schedule.
                        epi_write = pipeline.make_pipeline_state(
                            pipeline.PipelineUserType.Producer, self.epi_slots
                        )
                        epi_store = cute.make_copy_atom(
                            cute.nvgpu.CopyUniversalOp(),
                            cutlass.Float32,
                            num_bits_per_copy=64,
                        )
                        epi_barrier = pipeline.NamedBarrier(  # noqa: F841 - retain the qualified device schedule.
                            barrier_id=1 + warp_group_idx,
                            num_threads=128,
                        )
                    acc = [
                        cute.make_rmem_tensor(tCcC.shape, cutlass.Float32)
                        for _ in range(self.num_acc)
                    ]
                    if cutlass.const_expr(self.partial_sum):
                        # N128: 64 partial + 64 total FP32 registers per thread.
                        if cutlass.const_expr(self.num_acc == 1):
                            partial = cute.make_rmem_tensor(tCcC.shape, cutlass.Float32)
                        else:
                            # N64 complex: three32-register totals and three32-register partials.
                            partials = [
                                cute.make_rmem_tensor(tCcC.shape, cutlass.Float32)
                                for _ in range(self.num_acc)
                            ]
                    # Pin the store width to 64 bits.  The MMA C fragment owns two
                    # N-adjacent FP32 values per thread (value mode v0 = N + 1) and a
                    # thread's base column is even (thread mode stride N + 2); every dX row
                    # stride (768 / 1024 / 512 floats) is even and every tile origin column
                    # is a multiple of 128, so the store address is always 8-byte aligned.
                    # Letting ``autovec_copy`` choose gives 4-byte stores, which touch two
                    # 32-byte sectors per 8-float row segment instead of one (NCU: 50%
                    # excessive store sectors on all three leaves).
                    # ---- 16-byte epilogue stores ---------------------------------------
                    # The WGMMA C fragment gives lane ``a = tid % 4`` the column pair
                    # ``8n + 2a, 8n + 2a + 1`` of rows ``base + 8r``, so a warp's 32 lanes
                    # cover 8 *different* dX rows and only 4 lanes share any one of them: a
                    # 64-bit store lands 4 x 8 = 32 contiguous bytes per row, i.e. one
                    # half-empty L1 wavefront per row per instruction.  64 such
                    # instructions per thread => 4096 wavefronts per m-tile, a fully
                    # exposed ~4096-cycle tail with the tensor pipe idle across it.
                    st128_atom = cute.make_copy_atom(
                        cute.nvgpu.CopyUniversalOp(), cutlass.Float32, num_bits_per_copy=128
                    )
                    # Even lane stores at its own element address (column 8n + 2a with a
                    # even, i.e. 8n or 8n+4); the odd lane stores 6 floats further on,
                    # which is column 8(n+1) + 2a - 2 = 8(n+1) or 8(n+1)+4.  Both are 16 B
                    # aligned because every dX row stride (768 / 1024 / 512) and every tile
                    # origin column used below is a multiple of 4 floats.
                    lane_odd = tidx % 2
                    lane_even = lane_odd == 0
                    lane_adj = 6 * lane_odd
                    cond2 = cute.full((2,), lane_even, cutlass.Boolean)
                    cond4 = cute.full((4,), lane_even, cutlass.Boolean)
                    e_sa = cute.make_rmem_tensor((2,), cutlass.Float32)
                    e_sb = cute.make_rmem_tensor((2,), cutlass.Float32)
                    e_ss = cute.make_rmem_tensor((2,), cutlass.Float32)
                    e_qa = cute.make_rmem_tensor((4,), cutlass.Float32)
                    e_qb = cute.make_rmem_tensor((4,), cutlass.Float32)
                    e_qo = cute.make_rmem_tensor((4,), cutlass.Float32)
                    NN_C = self.bn // 8

                    if cutlass.const_expr(self.hold_chunks > 0):
                        thr_mma_h = tiled_mma_h.get_slice(tidx)
                        tHcH = thr_mma_h.partition_C(
                            cute.make_identity_tensor((self.bm, self.hold_n))
                        )
                        hold = [
                            cute.make_rmem_tensor(tHcH.shape, cutlass.Float32)
                            for _ in range(self.hold_chunks)
                        ]
                        hn8 = self.hold_n // 8  # v2 values per chunk
                        nv2_half = self.bn // 16  # v2 values in the kept-now half
                        hsz = self.hold_n // 2  # FP32 per thread per chunk

                    # ---- pipeline states ----------------------------------------------
                    producer_state = pipeline.make_pipeline_state(
                        pipeline.PipelineUserType.Producer, self.stages
                    )
                    read_state = pipeline.make_pipeline_state(
                        pipeline.PipelineUserType.Consumer, self.stages
                    )
                    # ``wait_state`` takes the arrivals, ``read_state`` does the releases;
                    # the former runs exactly one slab ahead so that a slab's first A split
                    # can be issued before the previous slab's WGMMAs have drained.
                    wait_state = pipeline.make_pipeline_state(
                        pipeline.PipelineUserType.Consumer, self.stages
                    )
                    # ``rel_state`` trails ``read_state`` by exactly one slab.  Slab s-1's
                    # stage is released at step 0 of slab s, once ``wait_group(1)`` has
                    # retired slab s-1's last WGMMA group -- so the SMEM hand-off and the
                    # TMA issue that follows it both run with slab s's first group still in
                    # flight, instead of behind a full ``wait_group(0)`` drain.
                    rel_state = pipeline.make_pipeline_state(
                        pipeline.PipelineUserType.Consumer, self.stages
                    )
                    read_b = pipeline.make_pipeline_state(
                        pipeline.PipelineUserType.Consumer, self.b_stages
                    )
                    rel_b = pipeline.make_pipeline_state(
                        pipeline.PipelineUserType.Consumer, self.b_stages
                    )

                    if cutlass.const_expr(not self.dedicated_producer):
                        prefetch_cnt = min(self.stages, self.k_steps)
                        if warp_idx == 0:
                            for _p in cutlass.range_constexpr(prefetch_cnt):
                                mainloop_pipeline.producer_acquire(producer_state)
                                self._produce(
                                    mainloop_pipeline,
                                    producer_state,
                                    tma_atom_a,
                                    mA,
                                    sA,
                                    tma_atom_packed,
                                    tPgPacked,
                                    tPsB,
                                    d,
                                    mRowTiles,
                                    bidy_i,
                                    gy,
                                )
                                mainloop_pipeline.producer_commit(producer_state)
                                producer_state.advance()

                    row_scales = None
                    if cutlass.const_expr(mRowScale is not None):
                        first_descriptor = bidy_i
                        if j_off + n2 >= n_tiles:
                            first_descriptor = l2
                        first_row, _, _ = self._row_descriptor(
                            mRowTiles, first_descriptor, mC.shape[0]
                        )
                        row_scales = _load_row_scale_pair_affine(
                            mRowScale, first_row, tCcC, not self.routed
                        )
                    tiled_mma.set(warpgroup.Field.ACCUMULATE, True)

                    # Prime the A-fragment pipeline with slab 0's first split; every later
                    # split is issued one (kb, group) step ahead from inside the mainloop.
                    mainloop_pipeline.consumer_wait(wait_state)
                    pkb, pgi = a_seq[0]
                    prf = rA[0]
                    if cutlass.const_expr(self.reuse_complex_sources):
                        self._split_a_reuse(
                            tCsA,
                            rSrcReal,
                            rSrcImag,
                            prf[0],
                            prf[1],
                            pkb,
                            wait_state.index,
                            pgi,
                            a_base,
                            a_manual,
                            row_scales=row_scales,
                        )
                    else:
                        pvals = None
                        for pai, psign in self.groups[pgi][0]:
                            pv = tCsA[(None, None, pkb, wait_state.index * self.num_a + pai)].load()
                            if psign < 0:
                                pv = -pv
                            pvals = pv if pvals is None else pvals + pv
                        pvals = _scale_a_values(pvals, row_scales)
                        pa0v = pvals.to(cutlass.Float16)
                        pr1v = pvals - pa0v.to(cutlass.Float32)
                        pa1v = pr1v.to(cutlass.Float16)
                        prf[0].store(pa0v)
                        prf[1].store(pa1v)
                    wait_state.advance()

                    # ---- persistent m-tile loop ----------------------------------------
                    # The producer's slab counter runs continuously across tile boundaries,
                    # so the last ``stages`` slabs issued during tile t's k-loop already
                    # belong to tile t+1: the epilogue of tile t overlaps the TMA prologue
                    # of tile t+1 and the per-block fixed cost is paid once, not once per
                    # m-tile.
                    math_job_q = cutlass.Int32(0)
                    math_job_error = j_off
                    for _t in cutlass.range(n_tiles, unroll=1):
                        math_job_q0 = math_job_q
                        math_job_error = math_job_error + n2
                        is2_t = math_job_error >= n_tiles
                        if is2_t:
                            math_job_error = math_job_error - n_tiles
                            math_job_q = math_job_q + 1
                        tile_t = bidy_i + (_t - math_job_q0) * gy
                        if is2_t:
                            tile_t = l2 + math_job_q0 * (2 * gy)
                        ks_t = cutlass.Int32(self.ks1)
                        if is2_t:
                            ks_t = cutlass.Int32(self.ks2)
                        descriptor = tile_t
                        row0, valid_cta, _ = self._row_descriptor(
                            mRowTiles, descriptor, mC.shape[0]
                        )
                        next_row_scales = None
                        if cutlass.const_expr(mRowScale is not None):
                            if cutlass.const_expr(
                                not (
                                    self.defer_second
                                    and not self.routed
                                    and self.reuse_complex_sources
                                )
                            ):
                                row_scales = _load_row_scale_pair_affine(
                                    mRowScale, row0, tCcC, not self.routed
                                )
                            # Only non-reuse schedules need successor metadata
                            # inside the final K-step's A lookahead.
                            if cutlass.const_expr(not self.reuse_complex_sources):
                                next_descriptor = _fused_next_scale_descriptor(
                                    _t + 1,
                                    n_tiles,
                                    math_job_q,
                                    math_job_error,
                                    n2,
                                    bidy_i,
                                    l2,
                                    gy,
                                    descriptor,
                                )
                                next_row, _, _ = self._row_descriptor(
                                    mRowTiles, next_descriptor, mC.shape[0]
                                )
                                next_row_scales = _load_row_scale_pair_affine(
                                    mRowScale, next_row, tCcC, not self.routed
                                )
                        tCgC = []
                        for oi in cutlass.range_constexpr(len(self.out_specs)):
                            gC = thr_mma_t.partition_C(
                                cute.local_tile(
                                    cute.domain_offset(
                                        (row0, d * self.bn + self.out_specs[oi][0]), mC
                                    ),
                                    (self.bm, self.bn),
                                    (0, 0),
                                )
                            )
                            # ``domain_offset`` / ``partition_C`` fold the tile and thread
                            # offsets into the *pointer*, which makes the verifier fall
                            # back to the 4-byte element alignment and reject the 64-bit
                            # store atom; re-assert the 8 bytes that provably hold.
                            tCgC.append(
                                cute.make_tensor(
                                    cute.make_ptr(
                                        cutlass.Float32,
                                        gC.iterator.toint(),
                                        mem_space=cutlass.AddressSpace.gmem,
                                        assumed_align=8,
                                    ),
                                    gC.layout,
                                )
                            )
                        if cutlass.const_expr(self.hold_chunks > 0):
                            # The held upper half belongs to this CTA's previous descriptor,
                            # which may be a different route with an unaligned row start.
                            # Use the current descriptor as a harmless address on iteration
                            # zero; the deferred store is predicated on _t > 0.
                            prev_descriptor = cutlass.max(bidy_i, descriptor - gy)
                            row0_p, valid_p, _ = self._row_descriptor(
                                mRowTiles, prev_descriptor, mC.shape[0]
                            )
                            col_lo = d * self.bn + self.out_specs[0][0]
                            tHi = []
                            tLo = []
                            for c in cutlass.range_constexpr(self.hold_chunks):
                                gH = thr_mma_h.partition_C(
                                    cute.local_tile(
                                        cute.domain_offset(
                                            (
                                                row0_p,
                                                col_lo + self.bn // 2 + c * self.hold_n,
                                            ),
                                            mC,
                                        ),
                                        (self.bm, self.hold_n),
                                        (0, 0),
                                    )
                                )
                                tHi.append(
                                    cute.make_tensor(
                                        cute.make_ptr(
                                            cutlass.Float32,
                                            gH.iterator.toint(),
                                            mem_space=cutlass.AddressSpace.gmem,
                                            assumed_align=8,
                                        ),
                                        gH.layout,
                                    )
                                )
                                gL = thr_mma_h.partition_C(
                                    cute.local_tile(
                                        cute.domain_offset((row0, col_lo + c * self.hold_n), mC),
                                        (self.bm, self.hold_n),
                                        (0, 0),
                                    )
                                )
                                tLo.append(
                                    cute.make_tensor(
                                        cute.make_ptr(
                                            cutlass.Float32,
                                            gL.iterator.toint(),
                                            mem_space=cutlass.AddressSpace.gmem,
                                            assumed_align=8,
                                        ),
                                        gL.layout,
                                    )
                                )

                        if cutlass.const_expr(self.partial_sum):
                            for ai in cutlass.range_constexpr(self.num_acc):
                                acc[ai].fill(0.0)

                        if cutlass.const_expr(self.partial_sum):
                            if cutlass.const_expr(self.num_acc == 1):
                                partial.fill(0.0)
                            else:
                                for ai in cutlass.range_constexpr(self.num_acc):
                                    partials[ai].fill(0.0)

                        for _k in cutlass.range(ks_t, unroll=2):
                            b_pipeline.consumer_wait(read_b)
                            stage = read_state.index
                            bstage = read_b.index

                            # Steps 0 .. n_steps-2: issue the six WGMMAs of this step,
                            # then immediately stage the *next* step's A fragment.  The
                            # wait_group(1) above has just retired the group that owned
                            # rA[(idx + 1) % 2], so the SMEM load and the RNE split run
                            # underneath this step's WGMMAs instead of in front of them.
                            for idx in cutlass.range_constexpr(n_steps - 1):
                                kb, gi = a_seq[idx]
                                rf = rA[idx % 2]
                                if cutlass.const_expr(idx == 0 and self.wg_offset_steps > 0):
                                    if warp_group_idx == 1:
                                        if _t == 0:
                                            if _k == 0:
                                                wg_offset.arrive_and_wait()
                                warpgroup.fence()
                                for bset, acc_idx in self.groups[gi][1]:
                                    slot = bstage * self.num_b + bset
                                    b0 = tCrB[(None, None, kb, slot)]
                                    b1 = tCrB[(None, None, kb + KB_PER_STEP, slot)]
                                    ac = acc[acc_idx]
                                    if cutlass.const_expr(self.partial_sum):
                                        if cutlass.const_expr(self.num_acc == 1):
                                            ac = partial
                                        else:
                                            ac = partials[acc_idx]
                                    if cutlass.const_expr(not self.partial_sum and kb == 0):
                                        tiled_mma.set(warpgroup.Field.ACCUMULATE, _k > 0)
                                    else:
                                        tiled_mma.set(warpgroup.Field.ACCUMULATE, True)
                                    # documented three-product order, least significant first
                                    cute.gemm(tiled_mma, ac, rf[1], b0, ac)
                                    tiled_mma.set(warpgroup.Field.ACCUMULATE, True)
                                    cute.gemm(tiled_mma, ac, rf[0], b1, ac)
                                    cute.gemm(tiled_mma, ac, rf[0], b0, ac)
                                warpgroup.commit_group()
                                nkb, ngi = a_seq[idx + 1]
                                self._load_a_reuse_raw(
                                    rSrcReal,
                                    rSrcImag,
                                    nkb,
                                    stage,
                                    ngi,
                                    a_base,
                                )
                                warpgroup.wait_group(1)
                                if cutlass.const_expr(
                                    self.wg_offset_steps > 0 and idx == self.wg_offset_steps
                                ):
                                    if warp_group_idx == 0:
                                        if _t == 0:
                                            if _k == 0:
                                                cute.arch.barrier_arrive(
                                                    barrier_id=3,
                                                    number_of_threads=256,
                                                    aligned=False,
                                                )
                                if cutlass.const_expr(
                                    idx == 0
                                    and self.defer_second
                                    and not self.routed
                                    and self.reuse_complex_sources
                                ):
                                    if _k == 0:
                                        if _t > 0:
                                            # The previous tile's t0-t1 leaves its registers before
                                            # this k-step's first t1 group overwrites them.
                                            dsec = self.out_specs[1][1]
                                            epi_ready.producer_acquire(epi_write)
                                            self._store_epi_affine(
                                                epi_store, acc[dsec], private_epi, tidx % 128
                                            )
                                            cute.arch.fence_proxy("async.shared", space="cta")
                                            cute.arch.sync_warp()
                                            if tidx % 32 == 0:
                                                epi_ready.producer_commit(epi_write)
                                            epi_write.advance()
                                        # Primed rA needs no current metadata. Load it only after
                                        # the previous output has released its accumulator registers.
                                        if cutlass.const_expr(mRowScale is not None):
                                            row_scales = _load_row_scale_pair_affine(
                                                mRowScale, row0, tCcC, not self.routed
                                            )
                                if cutlass.const_expr(idx == 0):
                                    # ``wait_group(1)`` just retired slab s-1's final group,
                                    # so stage(s-1) is dead.  Hand it back and refill it here
                                    # -- under the shadow of the group committed two lines
                                    # up -- rather than after the old end-of-slab drain.
                                    rolling = read_state.count > 0
                                    if cutlass.const_expr(not self.routed):
                                        # Prior tile's final stage was already released
                                        # after that tile's final WGMMA drain.
                                        rolling = _k > 0
                                    if rolling:
                                        if cutlass.const_expr(
                                            self.routed or not self.reuse_complex_sources
                                        ):
                                            mainloop_pipeline.consumer_release(rel_state)
                                            rel_state.advance()
                                        b_pipeline.consumer_release(rel_b)
                                        rel_b.advance()
                                    if cutlass.const_expr(not self.dedicated_producer):
                                        if (
                                            rolling
                                            and warp_idx == 0
                                            and producer_state.count < total_slabs
                                        ):
                                            mainloop_pipeline.producer_acquire(producer_state)
                                            self._produce(
                                                mainloop_pipeline,
                                                producer_state,
                                                tma_atom_a,
                                                mA,
                                                sA,
                                                tma_atom_packed,
                                                tPgPacked,
                                                tPsB,
                                                d,
                                                mRowTiles,
                                                bidy_i,
                                                gy,
                                            )
                                            mainloop_pipeline.producer_commit(producer_state)
                                            producer_state.advance()
                                nkb, ngi = a_seq[idx + 1]
                                nrf = rA[(idx + 1) % 2]
                                if cutlass.const_expr(self.reuse_complex_sources):
                                    self._split_a_reuse(
                                        tCsA,
                                        rSrcReal,
                                        rSrcImag,
                                        nrf[0],
                                        nrf[1],
                                        nkb,
                                        stage,
                                        ngi,
                                        a_base,
                                        a_manual,
                                        True,
                                        row_scales=row_scales,
                                    )
                                else:
                                    nvals = None
                                    for ai, sign in self.groups[ngi][0]:
                                        v = tCsA[(None, None, nkb, stage * self.num_a + ai)].load()
                                        if sign < 0:
                                            v = -v
                                        nvals = v if nvals is None else nvals + v
                                    nvals = _scale_a_values(nvals, row_scales)
                                    a0v = nvals.to(cutlass.Float16)
                                    r1v = nvals - a0v.to(cutlass.Float32)
                                    a1v = r1v.to(cutlass.Float16)
                                    nrf[0].store(a0v)
                                    nrf[1].store(a1v)
                                if cutlass.const_expr(
                                    not self.routed and self.reuse_complex_sources and idx == 3
                                ):
                                    # Final raw shared A read is cached in FP32/RMEM. The
                                    # remaining RS-WGMMA instructions do not read this stage.
                                    cute.arch.fence_proxy("async.shared", space="cta")
                                    cute.arch.sync_warp()
                                    mainloop_pipeline.consumer_release(rel_state)
                                    rel_state.advance()

                            # Last step of the k-step: the look-ahead crosses the slab
                            # boundary, so the next slab's arrival is consumed and its
                            # first split issued *before* the tail drain below.  n_steps
                            # is even, so rA[0] is the right buffer and the last group
                            # (which owns rA[1]) is still free to run.
                            kb, gi = a_seq[n_steps - 1]
                            rf = rA[(n_steps - 1) % 2]
                            warpgroup.fence()
                            for bset, acc_idx in self.groups[gi][1]:
                                slot = bstage * self.num_b + bset
                                b0 = tCrB[(None, None, kb, slot)]
                                b1 = tCrB[(None, None, kb + KB_PER_STEP, slot)]
                                ac = acc[acc_idx]
                                if cutlass.const_expr(self.partial_sum):
                                    if cutlass.const_expr(self.num_acc == 1):
                                        ac = partial
                                    else:
                                        ac = partials[acc_idx]
                                if cutlass.const_expr(not self.partial_sum and kb == 0):
                                    tiled_mma.set(warpgroup.Field.ACCUMULATE, _k > 0)
                                else:
                                    tiled_mma.set(warpgroup.Field.ACCUMULATE, True)
                                # documented three-product order, least significant first
                                cute.gemm(tiled_mma, ac, rf[1], b0, ac)
                                tiled_mma.set(warpgroup.Field.ACCUMULATE, True)
                                cute.gemm(tiled_mma, ac, rf[0], b1, ac)
                                cute.gemm(tiled_mma, ac, rf[0], b0, ac)
                            warpgroup.commit_group()
                            if cutlass.const_expr(self.hold_chunks > 0):
                                # Emit the previous tile's deferred chunk only after
                                # this k-step's final three-WGMMA group is in flight.  The
                                # store reads hold and writes the previous output tile,
                                # so it is independent of the live acc/rA/smem path.
                                if _t > 0:
                                    for c in cutlass.range_constexpr(self.hold_chunks):
                                        if _k == c:
                                            if valid_p == self.bm:
                                                _gl = tHi[c].layout
                                                _gb = tHi[c].iterator.toint()
                                                for _r in cutlass.range_constexpr(2):
                                                    for _j in cutlass.range_constexpr(hn8 // 2):
                                                        _nn = 2 * _j
                                                        _b = 4 * _nn + 2 * _r
                                                        e_sa[0] = hold[c][_b + 4]
                                                        e_sa[1] = hold[c][_b + 5]
                                                        e_sb[0] = hold[c][_b + 0]
                                                        e_sb[1] = hold[c][_b + 1]
                                                        e_ss.store(
                                                            cute.where(
                                                                cond2,
                                                                e_sa.load(),
                                                                e_sb.load(),
                                                            )
                                                        )
                                                        _c0 = cute.arch.shuffle_sync_bfly(
                                                            e_ss[0], 1
                                                        )
                                                        _c1 = cute.arch.shuffle_sync_bfly(
                                                            e_ss[1], 1
                                                        )
                                                        e_qa[0] = hold[c][_b + 0]
                                                        e_qa[1] = hold[c][_b + 1]
                                                        e_qa[2] = _c0
                                                        e_qa[3] = _c1
                                                        e_qb[0] = _c0
                                                        e_qb[1] = _c1
                                                        e_qb[2] = hold[c][_b + 4]
                                                        e_qb[3] = hold[c][_b + 5]
                                                        e_qo.store(
                                                            cute.where(
                                                                cond4,
                                                                e_qa.load(),
                                                                e_qb.load(),
                                                            )
                                                        )
                                                        _off = cute.crd2idx(
                                                            ((0, _r, _nn), 0, 0), _gl
                                                        )
                                                        cute.copy(
                                                            st128_atom,
                                                            e_qo,
                                                            cute.make_tensor(
                                                                cute.make_ptr(
                                                                    cutlass.Float32,
                                                                    _gb + 4 * (_off + lane_adj),
                                                                    mem_space=(
                                                                        cutlass.AddressSpace.gmem
                                                                    ),
                                                                    assumed_align=16,
                                                                ),
                                                                cute.make_layout(4),
                                                            ),
                                                        )
                                            else:
                                                for i in cutlass.range_constexpr(hsz):
                                                    if tHcH[i][0] < valid_p:
                                                        tHi[c][i] = hold[c][i]
                            # Receive the successor before the wait so its raw LDSM
                            # can overlap this slab's final in-flight WGMMA group.
                            if read_state.count + 1 < total_slabs:
                                mainloop_pipeline.consumer_wait(wait_state)
                            nkb, ngi = a_seq[0]
                            if _k + 1 < ks_t:
                                self._load_a_reuse_raw(
                                    rSrcReal,
                                    rSrcImag,
                                    nkb,
                                    wait_state.index,
                                    ngi,
                                    a_base,
                                )
                            warpgroup.wait_group(1)
                            nrf = rA[0]
                            if cutlass.const_expr(self.reuse_complex_sources):
                                # Last BK32: retain the next-stage arrival, then
                                # rebuild these caches only after this tile's stores.
                                if _k + 1 < ks_t:
                                    self._split_a_reuse(
                                        tCsA,
                                        rSrcReal,
                                        rSrcImag,
                                        nrf[0],
                                        nrf[1],
                                        nkb,
                                        wait_state.index,
                                        ngi,
                                        a_base,
                                        a_manual,
                                        True,
                                        row_scales=row_scales,
                                    )
                                    if read_state.count + 1 < total_slabs:
                                        wait_state.advance()
                            else:
                                nvals = None
                                for ai, sign in self.groups[ngi][0]:
                                    v = tCsA[
                                        (None, None, nkb, wait_state.index * self.num_a + ai)
                                    ].load()
                                    if sign < 0:
                                        v = -v
                                    nvals = v if nvals is None else nvals + v
                                lookahead_scales = row_scales
                                if cutlass.const_expr(mRowScale is not None):
                                    ls0, ls1 = row_scales
                                    if _k + 1 >= ks_t:
                                        ls0, ls1 = next_row_scales
                                    lookahead_scales = (ls0, ls1)
                                nvals = _scale_a_values(nvals, lookahead_scales)
                                a0v = nvals.to(cutlass.Float16)
                                r1v = nvals - a0v.to(cutlass.Float32)
                                a1v = r1v.to(cutlass.Float16)
                                nrf[0].store(a0v)
                                nrf[1].store(a1v)
                                if read_state.count + 1 < total_slabs:
                                    wait_state.advance()

                            if cutlass.const_expr(self.partial_sum):
                                # Both K16 groups must finish before ordinary FP32
                                # reads or resets their shared WGMMA destination.
                                warpgroup.wait_group(0)
                                if cutlass.const_expr(self.num_acc == 1):
                                    for i in cutlass.range_constexpr(cute.size(partial)):
                                        acc[0][i] = cute.math.add(
                                            acc[0][i],
                                            partial[i],
                                            rounding=cute.math.RoundingMode.NEAREST_EVEN,
                                            ftz=False,
                                        )
                                    partial.fill(0.0)
                                else:
                                    for ai in cutlass.range_constexpr(self.num_acc):
                                        for i in cutlass.range_constexpr(cute.size(partials[ai])):
                                            acc[ai][i] = cute.math.add(
                                                acc[ai][i],
                                                partials[ai][i],
                                                rounding=cute.math.RoundingMode.NEAREST_EVEN,
                                                ftz=False,
                                            )
                                        partials[ai].fill(0.0)
                            # Keep the original delayed shared-stage release.
                            read_state.advance()
                            read_b.advance()

                        # ---- epilogue -------------------------------------------------------
                        # The mainloop no longer drains per slab, so the accumulators are
                        # only settled here -- once per m-tile instead of once per k-step.
                        warpgroup.wait_group(0)
                        if cutlass.const_expr(not self.routed):
                            # No WGMMA or raw load of this tile remains. Refill
                            # the released stage while output chunks are stored.
                            if cutlass.const_expr(not self.reuse_complex_sources):
                                mainloop_pipeline.consumer_release(rel_state)
                                rel_state.advance()
                            b_pipeline.consumer_release(rel_b)
                            rel_b.advance()
                        if cutlass.const_expr(mRowScale is not None and self.hold_chunks == 0):
                            join_factor0 = row_unscale_factor(row_scales[0])
                            join_factor1 = row_unscale_factor(row_scales[1])
                            _complex_scale_anchor(acc[0], join_factor0, join_factor1)
                        else:
                            for ai in cutlass.range_constexpr(self.num_acc):
                                _unscale_acc(acc[ai], row_scales)
                        if cutlass.const_expr(self.hold_chunks > 0):
                            # Low half out now, high half parked in ``hold``.  Staging the
                            # low half through the same registers keeps the live set at
                            # 128 (acc) + hold_n/2 * hold_chunks (hold) instead of 192.
                            dest0 = self.out_specs[0][1]
                            for c in cutlass.range_constexpr(self.hold_chunks):
                                for i in cutlass.range_constexpr(hsz):
                                    hold[c][i] = acc[dest0][i + 4 * c * hn8]
                                if valid_cta == self.bm:
                                    # 64 B per row per instruction instead of 32 B: lanes a and
                                    # Adjacent lanes own adjacent pairs. One butterfly
                                    # forms four contiguous floats per store lane.
                                    _gl = tLo[c].layout
                                    _gb = tLo[c].iterator.toint()
                                    for _r in cutlass.range_constexpr(2):
                                        for _j in cutlass.range_constexpr(hn8 // 2):
                                            _nn = 2 * _j
                                            _b = 4 * _nn + 2 * _r
                                            # Exchange the neighboring pair to form a
                                            # four-float vector in each active lane.
                                            e_sa[0] = hold[c][_b + 4]
                                            e_sa[1] = hold[c][_b + 5]
                                            e_sb[0] = hold[c][_b + 0]
                                            e_sb[1] = hold[c][_b + 1]
                                            e_ss.store(cute.where(cond2, e_sa.load(), e_sb.load()))
                                            _c0 = cute.arch.shuffle_sync_bfly(e_ss[0], 1)
                                            _c1 = cute.arch.shuffle_sync_bfly(e_ss[1], 1)
                                            e_qa[0] = hold[c][_b + 0]
                                            e_qa[1] = hold[c][_b + 1]
                                            e_qa[2] = _c0
                                            e_qa[3] = _c1
                                            e_qb[0] = _c0
                                            e_qb[1] = _c1
                                            e_qb[2] = hold[c][_b + 4]
                                            e_qb[3] = hold[c][_b + 5]
                                            e_qo.store(cute.where(cond4, e_qa.load(), e_qb.load()))
                                            _off = cute.crd2idx(((0, _r, _nn), 0, 0), _gl)
                                            cute.copy(
                                                st128_atom,
                                                e_qo,
                                                cute.make_tensor(
                                                    cute.make_ptr(
                                                        cutlass.Float32,
                                                        _gb + 4 * (_off + lane_adj),
                                                        mem_space=cutlass.AddressSpace.gmem,
                                                        assumed_align=16,
                                                    ),
                                                    cute.make_layout(4),
                                                ),
                                            )
                                else:
                                    for i in cutlass.range_constexpr(hsz):
                                        if tHcH[i][0] < valid_cta:
                                            tLo[c][i] = hold[c][i]
                            for c in cutlass.range_constexpr(self.hold_chunks):
                                for i in cutlass.range_constexpr(hsz):
                                    hold[c][i] = acc[dest0][i + 4 * (nv2_half + c * hn8)]
                        # ``cat(t0 + t2, t0 - t1)``: combine in place into the accumulator that
                        # is not needed afterwards, so no extra 64-register temporary is live.
                        epilogue_outputs = 0 if self.hold_chunks else len(self.out_specs)
                        for oi in cutlass.range_constexpr(epilogue_outputs):
                            dest = self.out_specs[oi][1]
                            srcs = self.out_specs[oi][2]
                            if cutlass.const_expr(mRowScale is not None and self.hold_chunks == 0):
                                _complex_fma_join(
                                    acc[dest],
                                    acc[0],
                                    join_factor0,
                                    join_factor1,
                                    oi == 1,
                                )
                            elif cutlass.const_expr(len(srcs) > 1):
                                for i in cutlass.range_constexpr(cute.size(acc[dest])):
                                    v = acc[srcs[0][0]][i]
                                    for si, sg in srcs[1:]:
                                        if cutlass.const_expr(sg < 0):
                                            v = v - acc[si][i]
                                        else:
                                            v = v + acc[si][i]
                                    acc[dest][i] = v
                            if cutlass.const_expr(
                                not self.routed and self.reuse_complex_sources and oi == 1
                            ):
                                # The next tile's first split fills the wait for the
                                # second output's recycled shared slots. Its metadata
                                # is needed only after both current 3M joins finish.
                                if cutlass.const_expr(mRowScale is not None):
                                    next_descriptor = _fused_next_scale_descriptor(
                                        _t + 1,
                                        n_tiles,
                                        math_job_q,
                                        math_job_error,
                                        n2,
                                        bidy_i,
                                        l2,
                                        gy,
                                        descriptor,
                                    )
                                    next_row, _, _ = self._row_descriptor(
                                        mRowTiles, next_descriptor, mC.shape[0]
                                    )
                                    next_row_scales = _load_row_scale_pair_affine(
                                        mRowScale, next_row, tCcC, not self.routed
                                    )
                                nkb, ngi = a_seq[0]
                                self._split_a_reuse(
                                    tCsA,
                                    rSrcReal,
                                    rSrcImag,
                                    rA[0][0],
                                    rA[0][1],
                                    nkb,
                                    wait_state.index,
                                    ngi,
                                    a_base,
                                    a_manual,
                                    row_scales=next_row_scales,
                                )
                                if read_state.count < total_slabs:
                                    wait_state.advance()
                            if cutlass.const_expr(not self.routed):
                                # Publish the complete private N128 slot once.
                                # A deferred t0-t1 is published in the next tile instead.
                                if cutlass.const_expr(
                                    not (
                                        self.defer_second and self.reuse_complex_sources and oi == 1
                                    )
                                ):
                                    epi_ready.producer_acquire(epi_write)
                                    self._store_epi_affine(
                                        epi_store, acc[dest], private_epi, tidx % 128
                                    )
                                    cute.arch.fence_proxy("async.shared", space="cta")
                                    cute.arch.sync_warp()
                                    if tidx % 32 == 0:
                                        epi_ready.producer_commit(epi_write)
                                    epi_write.advance()
                            elif valid_cta == self.bm:
                                # 64 B per row per instruction instead of 32 B: lanes a and
                                # a ^ 1 own adjacent column pairs, so one butterfly lets each
                                # lane hold 4 consecutive columns -- half the store
                                # instructions and half the L1 wavefronts (2048 instead of
                                # 4096 per 128 KB m-tile).  64 B is the ceiling: only 4 lanes
                                # own any given row.
                                _gl = tCgC[oi].layout
                                _gb = tCgC[oi].iterator.toint()
                                for _r in cutlass.range_constexpr(2):
                                    for _j in cutlass.range_constexpr(NN_C // 2):
                                        _nn = 2 * _j
                                        _b = 4 * _nn + 2 * _r
                                        # even lane sends its (n+1) pair, odd lane its n pair;
                                        # after the butterfly each holds the partner half of
                                        # the quad it is responsible for.
                                        e_sa[0] = acc[dest][_b + 4]
                                        e_sa[1] = acc[dest][_b + 5]
                                        e_sb[0] = acc[dest][_b + 0]
                                        e_sb[1] = acc[dest][_b + 1]
                                        e_ss.store(cute.where(cond2, e_sa.load(), e_sb.load()))
                                        _c0 = cute.arch.shuffle_sync_bfly(e_ss[0], 1)
                                        _c1 = cute.arch.shuffle_sync_bfly(e_ss[1], 1)
                                        e_qa[0] = acc[dest][_b + 0]
                                        e_qa[1] = acc[dest][_b + 1]
                                        e_qa[2] = _c0
                                        e_qa[3] = _c1
                                        e_qb[0] = _c0
                                        e_qb[1] = _c1
                                        e_qb[2] = acc[dest][_b + 4]
                                        e_qb[3] = acc[dest][_b + 5]
                                        e_qo.store(cute.where(cond4, e_qa.load(), e_qb.load()))
                                        _off = cute.crd2idx(((0, _r, _nn), 0, 0), _gl)
                                        cute.copy(
                                            st128_atom,
                                            e_qo,
                                            cute.make_tensor(
                                                cute.make_ptr(
                                                    cutlass.Float32,
                                                    _gb + 4 * (_off + lane_adj),
                                                    mem_space=cutlass.AddressSpace.gmem,
                                                    assumed_align=16,
                                                ),
                                                cute.make_layout(4),
                                            ),
                                        )
                            else:
                                for i in cutlass.range_constexpr(cute.size(acc[dest])):
                                    if tCcC[i][0] < valid_cta:
                                        tCgC[oi][i] = acc[dest][i]

                        if cutlass.const_expr(self.reuse_complex_sources and self.routed):
                            # Unconditionally overwrite the old live-source caches
                            # after all current outputs are stored. On the final tile
                            # the quiescent stage is read and the result is discarded.
                            # Match the same successor/terminal descriptor after stores.
                            if cutlass.const_expr(mRowScale is not None):
                                next_descriptor = _fused_next_scale_descriptor(
                                    _t + 1,
                                    n_tiles,
                                    math_job_q,
                                    math_job_error,
                                    n2,
                                    bidy_i,
                                    l2,
                                    gy,
                                    descriptor,
                                )
                                next_row, _, _ = self._row_descriptor(
                                    mRowTiles, next_descriptor, mC.shape[0]
                                )
                                next_row_scales = _load_row_scale_pair_affine(
                                    mRowScale, next_row, tCcC, not self.routed
                                )
                            nkb, ngi = a_seq[0]
                            self._split_a_reuse(
                                tCsA,
                                rSrcReal,
                                rSrcImag,
                                rA[0][0],
                                rA[0][1],
                                nkb,
                                wait_state.index,
                                ngi,
                                a_base,
                                a_manual,
                                row_scales=next_row_scales,
                            )
                            if read_state.count < total_slabs:
                                wait_state.advance()

                    if cutlass.const_expr(self.hold_chunks > 0):
                        if n_tiles > 0:
                            last_descriptor = bidy_i + (n_tiles - 1) * gy
                            row0_l, valid_l, _ = self._row_descriptor(
                                mRowTiles, last_descriptor, mC.shape[0]
                            )
                            col_l = d * self.bn + self.out_specs[0][0] + self.bn // 2
                            for c in cutlass.range_constexpr(self.hold_chunks):
                                gF = thr_mma_h.partition_C(
                                    cute.local_tile(
                                        cute.domain_offset((row0_l, col_l + c * self.hold_n), mC),
                                        (self.bm, self.hold_n),
                                        (0, 0),
                                    )
                                )
                                tF = cute.make_tensor(
                                    cute.make_ptr(
                                        cutlass.Float32,
                                        gF.iterator.toint(),
                                        mem_space=cutlass.AddressSpace.gmem,
                                        assumed_align=8,
                                    ),
                                    gF.layout,
                                )
                                if valid_l == self.bm:
                                    # 64 B per row per instruction instead of 32 B: lanes a and
                                    # Adjacent lanes own adjacent pairs. One butterfly
                                    # forms four contiguous floats per store lane.
                                    _gl = tF.layout
                                    _gb = tF.iterator.toint()
                                    for _r in cutlass.range_constexpr(2):
                                        for _j in cutlass.range_constexpr(hn8 // 2):
                                            _nn = 2 * _j
                                            _b = 4 * _nn + 2 * _r
                                            # Exchange the neighboring pair to form a
                                            # four-float vector in each active lane.
                                            e_sa[0] = hold[c][_b + 4]
                                            e_sa[1] = hold[c][_b + 5]
                                            e_sb[0] = hold[c][_b + 0]
                                            e_sb[1] = hold[c][_b + 1]
                                            e_ss.store(cute.where(cond2, e_sa.load(), e_sb.load()))
                                            _c0 = cute.arch.shuffle_sync_bfly(e_ss[0], 1)
                                            _c1 = cute.arch.shuffle_sync_bfly(e_ss[1], 1)
                                            e_qa[0] = hold[c][_b + 0]
                                            e_qa[1] = hold[c][_b + 1]
                                            e_qa[2] = _c0
                                            e_qa[3] = _c1
                                            e_qb[0] = _c0
                                            e_qb[1] = _c1
                                            e_qb[2] = hold[c][_b + 4]
                                            e_qb[3] = hold[c][_b + 5]
                                            e_qo.store(cute.where(cond4, e_qa.load(), e_qb.load()))
                                            _off = cute.crd2idx(((0, _r, _nn), 0, 0), _gl)
                                            cute.copy(
                                                st128_atom,
                                                e_qo,
                                                cute.make_tensor(
                                                    cute.make_ptr(
                                                        cutlass.Float32,
                                                        _gb + 4 * (_off + lane_adj),
                                                        mem_space=cutlass.AddressSpace.gmem,
                                                        assumed_align=16,
                                                    ),
                                                    cute.make_layout(4),
                                                ),
                                            )
                                else:
                                    for i in cutlass.range_constexpr(hsz):
                                        if tHcH[i][0] < valid_l:
                                            tF[i] = hold[c][i]
                    if cutlass.const_expr(
                        self.defer_second and self.reuse_complex_sources and not self.routed
                    ):
                        # The final tile's t0-t1 has no successor to hide behind.
                        dsec = self.out_specs[1][1]
                        epi_ready.producer_acquire(epi_write)
                        self._store_epi_affine(epi_store, acc[dsec], private_epi, tidx % 128)
                        cute.arch.fence_proxy("async.shared", space="cta")
                        cute.arch.sync_warp()
                        if tidx % 32 == 0:
                            epi_ready.producer_commit(epi_write)
                        epi_write.advance()
                    if cutlass.const_expr(not self.routed):
                        if tidx % 128 == 0:
                            epi_ready.producer_tail(epi_write)
                    if cutlass.const_expr(self.dedicated_producer and self.routed):
                        # Unrouted tiles released every final stage above.
                        warpgroup.wait_group(0)
                        mainloop_pipeline.consumer_release(rel_state)
                        b_pipeline.consumer_release(rel_b)

    LEAF12EPI4 = Conv1DxComplexEpi4()

    class Conv1DxRealE3Role(Conv1DxRealE3StartOffsetCached):
        """Dense N192 real leaf as one role of the small-call heterogeneous grid."""

        @cute.jit
        def _setup(
            self,
            mA: cute.Tensor,
            mPacked: cute.Tensor,
            unused: cute.Tensor,
            mC: cute.Tensor,
            rows_table: cute.Tensor,
            grid_y_cap: cutlass.Int32,
        ):
            mma = sm90_utils.make_trivial_tiled_mma(
                cutlass.Float16,
                cutlass.Float16,
                OperandMajorMode.K,
                OperandMajorMode.K,
                cutlass.Float32,
                (NUM_WG, 1, 1),
                (64, 192),
                warpgroup.OperandSource.RMEM,
            )
            epi_mma = sm90_utils.make_trivial_tiled_mma(
                cutlass.Float16,
                cutlass.Float16,
                OperandMajorMode.K,
                OperandMajorMode.K,
                cutlass.Float32,
                (NUM_WG, 1, 1),
                (64, 64),
                warpgroup.OperandSource.RMEM,
            )
            a_atom = warpgroup.make_smem_layout_atom(
                warpgroup.SmemLayoutAtomKind.K_SW128,
                cutlass.Float32,
            )
            b_atom = warpgroup.make_smem_layout_atom(
                warpgroup.SmemLayoutAtomKind.K_SW128,
                cutlass.Float16,
            )
            a_layout = cute.tile_to_shape(a_atom, (BM, BK, self.a_stages), order=(0, 1, 2))
            b_layout = cute.tile_to_shape(b_atom, (192, 2 * BK, self.b_stages), order=(0, 1, 2))
            epi_layout = sm90_utils.make_smem_layout_epi(
                cutlass.Float32,
                LayoutEnum.ROW_MAJOR,
                (BM, 64),
                self.epi_stages,
            )
            load = cpasync.CopyBulkTensorTileG2SOp()
            atom_a, tensor_a = cpasync.make_tiled_tma_atom(
                load,
                mA,
                cute.slice_(a_layout, (None, None, 0)),
                (BM, BK),
            )
            atom_b, tensor_b = cpasync.make_tiled_tma_atom(
                load,
                mPacked,
                cute.slice_(b_layout, (None, None, 0)),
                (192, 2 * BK),
            )
            eo = epi_layout.outer
            epi_tma_layout = cute.make_composed_layout(
                epi_layout.inner,
                0,
                cute.make_layout((eo.shape[0], 32, 2), stride=(eo.stride[0], 1, BM * 32)),
            )
            output_view = cute.make_tensor(
                mC.iterator,
                cute.make_layout(
                    (mC.shape[0], 32, mC.shape[1] // 32),
                    stride=(mC.stride[0], 1, 32),
                ),
            )
            atom_c, tensor_c = cpasync.make_tiled_tma_atom(
                cpasync.CopyBulkTensorTileS2GOp(),
                output_view,
                epi_tma_layout,
                (BM, 32, 2),
            )

            @cute.struct
            class SharedStorage:
                a_barriers: cute.struct.MemRange[cutlass.Int64, self.a_stages * 2]
                b_barriers: cute.struct.MemRange[cutlass.Int64, self.b_stages * 2]
                output_barriers: cute.struct.MemRange[cutlass.Int64, 2 * self.epi_stages]
                sA: cute.struct.Align[
                    cute.struct.MemRange[cutlass.Float32, cute.cosize(a_layout)],
                    1024,
                ]
                sB: cute.struct.Align[
                    cute.struct.MemRange[cutlass.Float16, cute.cosize(b_layout)],
                    1024,
                ]
                sE: cute.struct.Align[
                    cute.struct.MemRange[cutlass.Float32, cute.cosize(epi_layout.outer)],
                    1024,
                ]

            self.shared_storage = SharedStorage
            return (
                atom_a,
                tensor_a,
                atom_b,
                tensor_b,
                atom_c,
                tensor_c,
                mma,
                epi_mma,
                a_layout,
                b_layout,
                epi_layout,
            )

        @cute.jit
        def body(
            self,
            base_ptr,
            dest_in: cutlass.Int32,
            row_base_in: cutlass.Int32,
            atom_a: cute.CopyAtom,
            mA: cute.Tensor,
            atom_b: cute.CopyAtom,
            mB: cute.Tensor,
            atom_c: cute.CopyAtom,
            mC: cute.Tensor,
            mma: cute.TiledMma,
            epi_mma: cute.TiledMma,
            a_layout: cute.ComposedLayout,
            b_layout: cute.ComposedLayout,
            epi_layout: cute.ComposedLayout,
            gy: cutlass.Int32,
            mRowScale=None,
        ):
            tid, _, _ = cute.arch.thread_idx()
            warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
            dest = dest_in
            row_base = row_base_in
            descriptors = cute.ceil_div(mA.shape[0], BM)
            tiles = (descriptors - row_base + gy - 1) // gy
            slabs = tiles * self.k_steps
            storage = self.shared_storage(base_ptr)
            sA = storage.sA.get_tensor(a_layout.outer, swizzle=a_layout.inner)
            sB = storage.sB.get_tensor(b_layout.outer, swizzle=b_layout.inner)
            sE = storage.sE.get_tensor(epi_layout.outer, swizzle=epi_layout.inner)
            a_ready = pipeline.PipelineTmaAsync.create(
                barrier_storage=storage.a_barriers.data_ptr(),
                num_stages=self.a_stages,
                producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
                consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 8),
                tx_count=BM * BK * 4,
                cta_layout_vmnk=cute.make_layout((1, 1, 1, 1)),
                defer_sync=True,
            )
            b_ready = pipeline.PipelineTmaAsync.create(
                barrier_storage=storage.b_barriers.data_ptr(),
                num_stages=self.b_stages,
                producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
                consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 8),
                tx_count=192 * 2 * BK * 2,
                cta_layout_vmnk=cute.make_layout((1, 1, 1, 1)),
                defer_sync=True,
            )
            outputs = pipeline.PipelineAsync.create(
                barrier_storage=storage.output_barriers.data_ptr(),
                num_stages=self.epi_stages,
                producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 8),
                consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
                defer_sync=True,
            )
            cute.arch.mbarrier_init_fence()
            cute.arch.sync_threads()
            if warp < 4:
                cute.arch.setmaxregister_decrease(24)
                if warp == 0:
                    cpasync.prefetch_descriptor(atom_a)
                    write_a = pipeline.make_pipeline_state(
                        pipeline.PipelineUserType.Producer,
                        self.a_stages,
                    )
                    for slab in cutlass.range(slabs, unroll=1):
                        a_ready.producer_acquire(write_a)
                        tile = slab // self.k_steps
                        kk = slab % self.k_steps
                        row = (row_base + tile * gy) * BM
                        gA = cute.local_tile(
                            cute.domain_offset((row, 0), mA), (BM, BK), (None, None)
                        )
                        shared_a, global_a = cpasync.tma_partition(
                            atom_a,
                            0,
                            cute.make_layout(1),
                            cute.group_modes(sA, 0, 2),
                            cute.group_modes(gA, 0, 2),
                        )
                        cute.copy(
                            atom_a,
                            global_a[(None, 0, kk)],
                            shared_a[(None, write_a.index)],
                            tma_bar_ptr=a_ready.producer_get_barrier(write_a),
                        )
                        a_ready.producer_commit(write_a)
                        write_a.advance()
                    a_ready.producer_tail(write_a.clone())
                if warp == 2:
                    cpasync.prefetch_descriptor(atom_b)
                    gB = cute.local_tile(mB, (192, 2 * BK), (None, None))
                    shared_b, global_b = cpasync.tma_partition(
                        atom_b,
                        0,
                        cute.make_layout(1),
                        cute.group_modes(sB, 0, 2),
                        cute.group_modes(gB, 0, 2),
                    )
                    write_b = pipeline.make_pipeline_state(
                        pipeline.PipelineUserType.Producer,
                        self.b_stages,
                    )
                    for slab in cutlass.range(slabs, unroll=1):
                        b_ready.producer_acquire(write_b)
                        kk = slab % self.k_steps
                        block = (kk // 4) * 4 + dest
                        cute.copy(
                            atom_b,
                            global_b[(None, block, kk % 4)],
                            shared_b[(None, write_b.index)],
                            tma_bar_ptr=b_ready.producer_get_barrier(write_b),
                            cache_policy=_weight_evict_last_policy(),
                        )
                        b_ready.producer_commit(write_b)
                        write_b.advance()
                    b_ready.producer_tail(write_b.clone())
                if warp == 1:
                    self._offload_store(outputs, atom_c, mC, sE, dest, row_base, gy, tiles)
            else:
                cute.arch.setmaxregister_increase(240)
                math_tid = tid - 128
                wg = cute.arch.make_warp_uniform(math_tid // 128)
                mma_tid = (math_tid & ~20) | ((math_tid & 4) << 2) | ((math_tid & 16) >> 2)
                thread_mma = mma.get_slice(mma_tid)
                thread_b = mma.get_slice(wg * 128)
                thread_epi = epi_mma.get_slice(mma_tid)
                pA = thread_mma.partition_A(sA)
                rB = mma.make_fragment_B(thread_b.partition_B(sB))
                template = pA[(None, None, 0, 0)]
                rA = [
                    [cute.make_rmem_tensor(template.shape, cutlass.Float16) for _ in range(2)]
                    for _ in range(2)
                ]
                raw0 = cute.make_rmem_tensor(template.shape, cutlass.Float32)
                raw1 = cute.make_rmem_tensor(template.shape, cutlass.Float32)
                a_lane = math_tid % 32
                a_grp = a_lane % 8
                a_grp_p = (a_grp & 2) | ((a_grp & 1) << 2) | ((a_grp & 4) >> 2)
                a_row = (math_tid // 32) * 16 + a_grp_p + 8 * ((a_lane // 8) % 2)
                a_base = (
                    storage.sA.data_ptr().toint()
                    + a_row * (BK * 4)
                    + ((16 * (a_lane // 16)) ^ (a_grp_p << 4))
                )
                cc = thread_mma.partition_C(cute.make_identity_tensor((BM, 192)))
                acc = cute.make_rmem_tensor(cc.shape, cutlass.Float32)
                partial = cute.make_rmem_tensor(cc.shape, cutlass.Float32)
                copy64 = cute.make_copy_atom(
                    cute.nvgpu.CopyUniversalOp(), cutlass.Float32, num_bits_per_copy=64
                )
                # One 128-thread barrier per math warpgroup; each N64 packet slot
                # needs both warpgroups' ready arrivals before the store warp reads it.
                publish_barrier = pipeline.NamedBarrier(barrier_id=1 + wg, num_threads=128)  # noqa: F841 - retain the qualified device schedule.
                a_read = pipeline.make_pipeline_state(
                    pipeline.PipelineUserType.Consumer, self.a_stages
                )
                b_read = pipeline.make_pipeline_state(
                    pipeline.PipelineUserType.Consumer, self.b_stages
                )
                publish = pipeline.make_pipeline_state(
                    pipeline.PipelineUserType.Producer, self.epi_stages
                )
                # One-time start offset: warpgroup 1 issues its first BK32 partial only
                # after warpgroup 0's first K16 group retired, so one group's FP32 outer
                # additions overlap the other group's remaining WGMMAs.
                start_offset = pipeline.NamedBarrier(barrier_id=3, num_threads=256)
                # Prime both FP32 source caches, then release the raw A stage.
                a_ready.consumer_wait(a_read)
                self._lds_a_frag(raw0, a_base, a_read.index, 0)
                self._lds_a_frag(raw1, a_base, a_read.index, 1)
                row_scales = _load_row_scale_pair(mRowScale, row_base * BM, cc, False)
                values = _scale_a_values(raw0.load(), row_scales)
                high = values.to(cutlass.Float16)
                low = (values - high.to(cutlass.Float32)).to(cutlass.Float16)
                rA[0][0].store(high)
                rA[0][1].store(low)
                cute.arch.fence_proxy("async.shared", space="cta")
                cute.arch.sync_warp()
                a_ready.consumer_release(a_read)
                a_read.advance()
                acc.fill(0.0)
                for tile in cutlass.range(tiles, unroll=1):
                    row_scales = _load_row_scale_pair(
                        mRowScale, (row_base + tile * gy) * BM, cc, False
                    )
                    for kk in cutlass.range(self.k_steps, unroll=1):
                        b_ready.consumer_wait(b_read)
                        stage = b_read.index
                        if wg == 1:
                            if tile == 0:
                                if kk == 0:
                                    start_offset.arrive_and_wait()
                        warpgroup.fence()
                        big = rB[(None, None, 0, stage)]
                        small = rB[(None, None, 2, stage)]
                        mma.set(warpgroup.Field.ACCUMULATE, False)
                        cute.gemm(mma, partial, rA[0][1], big, partial)
                        mma.set(warpgroup.Field.ACCUMULATE, True)
                        cute.gemm(mma, partial, rA[0][0], small, partial)
                        cute.gemm(mma, partial, rA[0][0], big, partial)
                        warpgroup.commit_group()
                        values = _scale_a_values(raw1.load(), row_scales)
                        high = values.to(cutlass.Float16)
                        low = (values - high.to(cutlass.Float32)).to(cutlass.Float16)
                        rA[1][0].store(high)
                        rA[1][1].store(low)
                        warpgroup.fence()
                        big = rB[(None, None, 1, stage)]
                        small = rB[(None, None, 3, stage)]
                        cute.gemm(mma, partial, rA[1][1], big, partial)
                        cute.gemm(mma, partial, rA[1][0], small, partial)
                        cute.gemm(mma, partial, rA[1][0], big, partial)
                        warpgroup.commit_group()
                        if kk == 0:
                            if tile > 0:
                                if cutlass.const_expr(mRowScale is None):
                                    _unscale_acc(
                                        acc,
                                        _load_row_scale_pair(
                                            mRowScale, (row_base + (tile - 1) * gy) * BM, cc, False
                                        ),
                                    )
                                for chunk in cutlass.range_constexpr(3):
                                    outputs.producer_acquire(publish)
                                    target = thread_epi.partition_C(sE[(None, None, publish.index)])
                                    source = cute.make_tensor(
                                        acc.iterator + chunk * 32, cute.make_layout(target.shape)
                                    )
                                    cute.copy(copy64, source, target)
                                    cute.arch.fence_proxy("async.shared", space="cta")
                                    cute.arch.sync_warp()
                                    if math_tid % 32 == 0:
                                        outputs.producer_commit(publish)
                                    publish.advance()
                                acc.fill(0.0)
                        if b_read.count + 1 < slabs:
                            a_ready.consumer_wait(a_read)
                            self._lds_a_frag(raw0, a_base, a_read.index, 0)
                            self._lds_a_frag(raw1, a_base, a_read.index, 1)
                            cute.arch.fence_proxy("async.shared", space="cta")
                            cute.arch.sync_warp()
                            a_ready.consumer_release(a_read)
                            a_read.advance()
                        warpgroup.wait_group(1)
                        if wg == 0:
                            if tile == 0:
                                if kk == 0:
                                    cute.arch.barrier_arrive(
                                        barrier_id=3,
                                        number_of_threads=256,
                                        aligned=False,
                                    )
                        next_a_scales = row_scales
                        if cutlass.const_expr(mRowScale is not None):
                            ns0, ns1 = row_scales
                            if kk + 1 == self.k_steps:
                                # Only this split consumes the successor row. Avoid
                                # retaining its two factors throughout the K loop.
                                ns0, ns1 = _load_row_scale_pair(
                                    mRowScale,
                                    (row_base + cutlass.min(tile + 1, tiles - 1) * gy) * BM,
                                    cc,
                                    False,
                                )
                            next_a_scales = (ns0, ns1)
                        values = _scale_a_values(raw0.load(), next_a_scales)
                        high = values.to(cutlass.Float16)
                        low = (values - high.to(cutlass.Float32)).to(cutlass.Float16)
                        rA[0][0].store(high)
                        rA[0][1].store(low)
                        warpgroup.fence()
                        warpgroup.wait_group(0)
                        b_ready.consumer_release(b_read)
                        b_read.advance()
                        for i in cutlass.range_constexpr(cute.size(partial)):
                            acc[i] = cute.math.add(
                                acc[i],
                                partial[i],
                                rounding=cute.math.RoundingMode.NEAREST_EVEN,
                                ftz=False,
                            )
                    if cutlass.const_expr(mRowScale is not None):
                        # The final partial has retired and been folded. Unscale
                        # here while that 96-register partial is dead, before
                        # the next tile starts its first WGMMA partial.
                        _unscale_acc(acc, row_scales)
                if cutlass.const_expr(mRowScale is None):
                    _unscale_acc(
                        acc,
                        _load_row_scale_pair(
                            mRowScale, (row_base + (tiles - 1) * gy) * BM, cc, False
                        ),
                    )
                for chunk in cutlass.range_constexpr(3):
                    outputs.producer_acquire(publish)
                    target = thread_epi.partition_C(sE[(None, None, publish.index)])
                    source = cute.make_tensor(
                        acc.iterator + chunk * 32, cute.make_layout(target.shape)
                    )
                    cute.copy(copy64, source, target)
                    cute.arch.fence_proxy("async.shared", space="cta")
                    cute.arch.sync_warp()
                    if math_tid % 32 == 0:
                        outputs.producer_commit(publish)
                    publish.advance()
                if math_tid % 128 == 0:
                    outputs.producer_tail(publish.clone())

    class Conv1DxComplexRole(Conv1DxComplexJobRecurrence):
        """Dense interleaved complex leaf as one role of the small-call heterogeneous grid."""

        @cute.jit
        def _setup(
            self,
            mA: cute.Tensor,
            mA2: cute.Tensor,
            mPacked: cute.Tensor,
            mC: cute.Tensor,
            mC2: cute.Tensor,
            mRowTiles: cute.Tensor,
            grid_y_cap: cutlass.Int32,
        ):
            self.packed_a = True
            tiled_mma = sm90_utils.make_trivial_tiled_mma(
                cutlass.Float16,
                cutlass.Float16,
                OperandMajorMode.K,
                OperandMajorMode.K,
                cutlass.Float32,
                (self.num_wg, 1, 1),
                (64, self.bn),
                warpgroup.OperandSource.RMEM,
            )
            tiled_mma_h = sm90_utils.make_trivial_tiled_mma(
                cutlass.Float16,
                cutlass.Float16,
                OperandMajorMode.K,
                OperandMajorMode.K,
                cutlass.Float32,
                (self.num_wg, 1, 1),
                (64, self.hold_n),
                warpgroup.OperandSource.RMEM,
            )
            a_atom = warpgroup.make_smem_layout_atom(
                warpgroup.SmemLayoutAtomKind.K_SW128, cutlass.Float32
            )
            a_smem_layout_staged = cute.tile_to_shape(
                a_atom, (self.bm, BK, self.a_slots), order=(0, 1, 2)
            )
            b_atom = warpgroup.make_smem_layout_atom(
                warpgroup.SmemLayoutAtomKind.K_SW128, cutlass.Float16
            )
            b_smem_layout_staged = cute.tile_to_shape(
                b_atom, (self.bn, 2 * BK, self.num_b, self.b_stages), order=(0, 1, 2, 3)
            )
            b_smem_layout = cute.slice_(b_smem_layout_staged, (None, None, None, 0))
            op = cpasync.CopyBulkTensorTileG2SOp()
            a_outer = cute.coalesce(a_smem_layout_staged.outer, target_profile=(1, 1, 1))
            a_tma_staged = cute.make_composed_layout(
                a_smem_layout_staged.inner,
                0,
                cute.make_layout(
                    (a_outer.shape[0], a_outer.shape[1], self.num_a, self.stages),
                    stride=(
                        a_outer.stride[0],
                        a_outer.stride[1],
                        a_outer.stride[2],
                        self.num_a * a_outer.stride[2],
                    ),
                ),
            )
            a_tma = cute.slice_(a_tma_staged, (None, None, None, 0))
            # Metadata-only views of the live real/imaginary channel planes.
            source_a1 = cute.make_tensor(
                mA.iterator,
                cute.make_layout(
                    (mA.shape[0], 2 * PATH, self.num_a),
                    stride=(mA.stride[0], 1, 2 * PATH),
                ),
            )
            source_a2 = cute.make_tensor(
                mA2.iterator,
                cute.make_layout(
                    (mA2.shape[0], PATH, self.num_a),
                    stride=(mA2.stride[0], 1, PATH),
                ),
            )
            tma_atom_a, tma_tensor_a = cpasync.make_tiled_tma_atom(
                op, source_a1, a_tma, (self.bm, BK, self.num_a)
            )
            tma_atom_a2, tma_tensor_a2 = cpasync.make_tiled_tma_atom(
                op, source_a2, a_tma, (self.bm, BK, self.num_a)
            )
            tma_atom_packed, tma_tensor_packed = cpasync.make_tiled_tma_atom(
                op, mPacked, b_smem_layout, (self.bn, 2 * BK, self.num_b)
            )
            epi_layout = sm90_utils.make_smem_layout_epi(
                cutlass.Float32,
                LayoutEnum.ROW_MAJOR,
                (self.bm, 64),
                2,
            )
            e_outer = epi_layout.outer
            epi_tma_layout = cute.make_composed_layout(
                epi_layout.inner,
                0,
                cute.make_layout(
                    (e_outer.shape[0], 32, 2),
                    stride=(e_outer.stride[0], 1, self.bm * 32),
                ),
            )
            output_view = cute.make_tensor(
                mC.iterator,
                cute.make_layout(
                    (mC.shape[0], 32, mC.shape[1] // 32),
                    stride=(mC.stride[0], 1, 32),
                ),
            )
            output_view2 = cute.make_tensor(
                mC2.iterator,
                cute.make_layout(
                    (mC2.shape[0], 32, mC2.shape[1] // 32),
                    stride=(mC2.stride[0], 1, 32),
                ),
            )
            tma_atom_c, tma_tensor_c = cpasync.make_tiled_tma_atom(
                cpasync.CopyBulkTensorTileS2GOp(),
                output_view,
                epi_tma_layout,
                (self.bm, 32, 2),
            )
            tma_atom_c2, tma_tensor_c2 = cpasync.make_tiled_tma_atom(
                cpasync.CopyBulkTensorTileS2GOp(),
                output_view2,
                epi_tma_layout,
                (self.bm, 32, 2),
            )

            @cute.struct
            class SharedStorage:
                mainloop_pipeline_array_ptr: cute.struct.MemRange[cutlass.Int64, self.stages * 2]
                b_pipeline_array_ptr: cute.struct.MemRange[cutlass.Int64, self.b_stages * 2]
                epilogue_ready: cute.struct.MemRange[cutlass.Int64, 4]
                sA: cute.struct.Align[
                    cute.struct.MemRange[cutlass.Float32, cute.cosize(a_smem_layout_staged)],
                    self.buffer_align_bytes,
                ]
                sB: cute.struct.Align[
                    cute.struct.MemRange[cutlass.Float16, cute.cosize(b_smem_layout_staged)],
                    self.buffer_align_bytes,
                ]
                sE: cute.struct.Align[
                    cute.struct.MemRange[cutlass.Float32, cute.cosize(epi_layout.outer)],
                    self.buffer_align_bytes,
                ]

            self.shared_storage = SharedStorage
            return (
                tma_atom_a,
                tma_tensor_a,
                tma_atom_packed,
                tma_tensor_packed,
                mC,
                tiled_mma,
                tiled_mma_h,
                a_smem_layout_staged,
                b_smem_layout_staged,
                tma_atom_c,
                tma_tensor_c,
                epi_layout,
                tma_atom_a2,
                tma_tensor_a2,
                tma_atom_c2,
                tma_tensor_c2,
            )

        @cute.jit
        def body(
            self,
            base_ptr,
            bidx_in: cutlass.Int32,
            bidy_in: cutlass.Int32,
            tma_atom_a: cute.CopyAtom,
            mA: cute.Tensor,
            tma_atom_packed: cute.CopyAtom,
            mPacked: cute.Tensor,
            mC: cute.Tensor,
            tiled_mma: cute.TiledMma,
            tiled_mma_h: cute.TiledMma,
            a_smem_layout_staged: cute.ComposedLayout,
            b_smem_layout_staged: cute.ComposedLayout,
            mRowTiles: cute.Tensor,
            gy: cutlass.Int32,
            tma_atom_c,
            tma_tensor_c: cute.Tensor,
            epi_layout: cute.ComposedLayout,
            tma_atom_a2: cute.CopyAtom,
            mA2: cute.Tensor,
            tma_atom_c2,
            tma_tensor_c2: cute.Tensor,
            mRowScale=None,
        ):
            warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
            bidx = bidx_in
            bidy = bidy_in
            tidx, _, _ = cute.arch.thread_idx()

            d = cutlass.Int32(bidx) * self.d_mult
            bidy_i = cutlass.Int32(bidy)
            active_count = cute.ceil_div(mC.shape[0], self.bm)
            if cutlass.const_expr(self.routed):
                # Native descriptors reserve column 3. Trim only the unused suffix;
                # interior zero-valid entries remain safe predicated no-store tiles.
                active_count = mRowTiles.shape[0]
                trimming = cutlass.Boolean(True)
                while trimming:
                    if active_count > 0:
                        last_valid = cute.arch.make_warp_uniform(mRowTiles[(active_count - 1, 1)])
                        if last_valid == 0:
                            active_count = active_count - 1
                        else:
                            trimming = cutlass.Boolean(False)
                    else:
                        trimming = cutlass.Boolean(False)
            # Each CTA walks the single device-resident descriptor table.  This is
            # also the batch=1 path; no host route loop or extra launch is needed.
            # complex1 lane: destination bidx over row tiles bidy, bidy+gy, ...
            # complex2 lane: destination bidx%2 over row tiles l2, l2+2gy, ...
            n1 = cutlass.Int32(0)
            if bidy_i < active_count:
                n1 = (active_count - bidy_i + gy - 1) // gy
            l2 = bidy_i * 2 + cutlass.Int32(bidx) // 2
            d2 = cutlass.Int32(bidx) % 2
            n2 = cutlass.Int32(0)
            if l2 < active_count:
                n2 = (active_count - l2 + 2 * gy - 1) // (2 * gy)
            n_tiles = n1 + n2
            # Row-band phase offset spreads the DRAM-heavy complex2 tiles in time.
            j_off = cutlass.Int32(0)
            if n_tiles > 0:
                j_off = (bidy_i * n_tiles) // gy
            total_slabs = n1 * self.ks1 + n2 * self.ks2

            # Capacity-only CTAs become inert without a host sync.  Guarding the
            # complete pipeline keeps sentinel descriptors from issuing TMA/WGMMA.
            if total_slabs > 0:
                if warp_idx == 0:
                    cpasync.prefetch_descriptor(tma_atom_a)
                    cpasync.prefetch_descriptor(tma_atom_a2)
                    cpasync.prefetch_descriptor(tma_atom_packed)

                # ---- smem ------------------------------------------------------
                a_smem_layout = cute.slice_(a_smem_layout_staged, (None, None, 0))
                b_smem_layout = cute.slice_(b_smem_layout_staged, (None, None, None, 0))
                tma_copy_bytes = self.num_a * cute.size_in_bytes(  # noqa: F841 - retain the qualified device schedule.
                    cutlass.Float32, a_smem_layout
                ) + cute.size_in_bytes(cutlass.Float16, b_smem_layout)

                storage = self.shared_storage(base_ptr)
                if cutlass.const_expr(not self.routed):
                    sE = storage.sE.get_tensor(epi_layout.outer, swizzle=epi_layout.inner)

                mainloop_pipeline = pipeline.PipelineTmaAsync.create(
                    barrier_storage=storage.mainloop_pipeline_array_ptr.data_ptr(),
                    num_stages=self.stages,
                    producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
                    consumer_group=pipeline.CooperativeGroup(
                        pipeline.Agent.Thread, self.threads // 32
                    ),
                    tx_count=self.num_a * cute.size_in_bytes(cutlass.Float32, a_smem_layout),
                    cta_layout_vmnk=cute.make_layout((1, 1, 1, 1)),
                    defer_sync=True,
                )
                b_pipeline = pipeline.PipelineTmaAsync.create(
                    barrier_storage=storage.b_pipeline_array_ptr.data_ptr(),
                    num_stages=self.b_stages,
                    producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
                    consumer_group=pipeline.CooperativeGroup(
                        pipeline.Agent.Thread, self.threads // 32
                    ),
                    tx_count=cute.size_in_bytes(cutlass.Float16, b_smem_layout),
                    cta_layout_vmnk=cute.make_layout((1, 1, 1, 1)),
                    defer_sync=True,
                )
                cute.arch.mbarrier_init_fence()
                cute.arch.sync_threads()

                sA = storage.sA.get_tensor(
                    a_smem_layout_staged.outer, swizzle=a_smem_layout_staged.inner
                )
                sB_packed = storage.sB.get_tensor(
                    b_smem_layout_staged.outer, swizzle=b_smem_layout_staged.inner
                )
                # WGMMA retains its original flattened plane/stage SLOT indexing.
                sB = cute.group_modes(sB_packed, 2, 4)
                if cutlass.const_expr(not self.routed):
                    epi_ready = pipeline.PipelineAsync.create(
                        barrier_storage=storage.epilogue_ready.data_ptr(),
                        num_stages=2,
                        producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 8),
                        consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
                    )

                # ---- gmem views -------------------------------------------------
                # A is rebased per descriptor in _produce.  Route starts can be
                # unaligned to BM128, so a single tensor-wide tile index is incorrect.
                cta_layout_1 = cute.make_layout(1)
                tPsB, tPgPacked = cpasync.tma_partition(
                    tma_atom_packed,
                    0,
                    cta_layout_1,
                    cute.group_modes(sB_packed, 0, 3),
                    cute.group_modes(mPacked, 0, 3),
                )

                # Pipeline creation above initializes all barriers before role divergence.
                producer_wg = False
                if cutlass.const_expr(self.dedicated_producer):
                    producer_wg = warp_idx < 4
                    if producer_wg:
                        cute.arch.setmaxregister_decrease(self.producer_regs)
                        if warp_idx == 0:
                            weight_policy = _weight_evict_last_policy()
                            b_load_state = pipeline.make_pipeline_state(
                                pipeline.PipelineUserType.Producer, self.b_stages
                            )
                            b_job_error = j_off
                            for _j in cutlass.range(n_tiles, unroll=1):
                                b_job_error = b_job_error + n2
                                is2 = b_job_error >= n_tiles
                                dj = d
                                if is2:
                                    b_job_error = b_job_error - n_tiles
                                    dj = d2
                                blk = dj * self.ks1
                                ks = cutlass.Int32(self.ks1)
                                if is2:
                                    blk = self.blk2 + dj * self.ks2
                                    ks = cutlass.Int32(self.ks2)
                                for _k in cutlass.range(ks, unroll=1):
                                    b_pipeline.producer_acquire(b_load_state)
                                    cute.copy(
                                        tma_atom_packed,
                                        tPgPacked[(None, blk + _k)],
                                        tPsB[(None, b_load_state.index)],
                                        tma_bar_ptr=b_pipeline.producer_get_barrier(b_load_state),
                                        cache_policy=weight_policy,
                                    )
                                    b_load_state.advance()
                            b_pipeline.producer_tail(b_load_state)
                        if warp_idx == 1:
                            a_load_state = pipeline.make_pipeline_state(
                                pipeline.PipelineUserType.Producer, self.stages
                            )
                            a_outer = cute.coalesce(sA.layout, target_profile=(1, 1, 1))
                            planes = cute.make_tensor(
                                sA.iterator,
                                cute.make_layout(
                                    (a_outer.shape[0], a_outer.shape[1], self.num_a, self.stages),
                                    stride=(
                                        a_outer.stride[0],
                                        a_outer.stride[1],
                                        a_outer.stride[2],
                                        self.num_a * a_outer.stride[2],
                                    ),
                                ),
                            )
                            a_job_q = cutlass.Int32(0)
                            a_job_error = j_off
                            for _j in cutlass.range(n_tiles, unroll=1):
                                a_job_q0 = a_job_q
                                a_job_error = a_job_error + n2
                                is2 = a_job_error >= n_tiles
                                if is2:
                                    a_job_error = a_job_error - n_tiles
                                    a_job_q = a_job_q + 1
                                tile_j = bidy_i + (_j - a_job_q0) * gy
                                if is2:
                                    tile_j = l2 + a_job_q0 * (2 * gy)
                                row = tile_j * self.bm
                                if is2:
                                    gA = cute.local_tile(
                                        cute.domain_offset((row, 0, 0), mA2),
                                        (self.bm, BK, self.num_a),
                                        (None, None, 0),
                                    )
                                    dst, srcA = cpasync.tma_partition(
                                        tma_atom_a2,
                                        0,
                                        cute.make_layout(1),
                                        cute.group_modes(planes, 0, 3),
                                        cute.group_modes(gA, 0, 3),
                                    )
                                    for _k in cutlass.range(self.ks2, unroll=1):
                                        mainloop_pipeline.producer_acquire(a_load_state)
                                        cute.copy(
                                            tma_atom_a2,
                                            srcA[(None, 0, _k)],
                                            dst[(None, a_load_state.index)],
                                            tma_bar_ptr=mainloop_pipeline.producer_get_barrier(
                                                a_load_state
                                            ),
                                        )
                                        if _k + 2 < self.ks2:
                                            cute.prefetch(tma_atom_a2, srcA[(None, 0, _k + 2)])
                                        a_load_state.advance()
                                else:
                                    gA = cute.local_tile(
                                        cute.domain_offset((row, 0, 0), mA),
                                        (self.bm, BK, self.num_a),
                                        (None, None, 0),
                                    )
                                    dst, srcA = cpasync.tma_partition(
                                        tma_atom_a,
                                        0,
                                        cute.make_layout(1),
                                        cute.group_modes(planes, 0, 3),
                                        cute.group_modes(gA, 0, 3),
                                    )
                                    for _k in cutlass.range(self.ks1, unroll=1):
                                        mainloop_pipeline.producer_acquire(a_load_state)
                                        cute.copy(
                                            tma_atom_a,
                                            srcA[(None, 0, _k)],
                                            dst[(None, a_load_state.index)],
                                            tma_bar_ptr=mainloop_pipeline.producer_get_barrier(
                                                a_load_state
                                            ),
                                        )
                                        if _k + 2 < self.ks1:
                                            cute.prefetch(tma_atom_a, srcA[(None, 0, _k + 2)])
                                        a_load_state.advance()
                            mainloop_pipeline.producer_tail(a_load_state)
                        if cutlass.const_expr(not self.routed):
                            if warp_idx == 2:
                                self._offload_store_fused(
                                    epi_ready,
                                    tma_atom_c,
                                    tma_tensor_c,
                                    tma_atom_c2,
                                    tma_tensor_c2,
                                    sE,
                                    d,
                                    d2,
                                    bidy_i,
                                    gy,
                                    l2,
                                    n2,
                                    n_tiles,
                                    j_off,
                                )

                if not producer_wg:
                    if cutlass.const_expr(self.dedicated_producer):
                        cute.arch.setmaxregister_increase(self.consumer_regs)
                        tidx = tidx - 128  # Preserve the original two-consumer fragment ownership.
                    # ---- mma partitions ---------------------------------------------
                    warp_group_idx = cute.arch.make_warp_uniform(
                        tidx // cute.arch.THREADS_PER_WARPGROUP
                    )
                    wg_thread_layout = cute.make_layout(
                        self.num_wg, stride=cute.arch.THREADS_PER_WARPGROUP
                    )
                    thr_mma_b = tiled_mma.get_slice(wg_thread_layout(warp_group_idx))
                    thr_mma_t = tiled_mma.get_slice(tidx)

                    tCsB = thr_mma_b.partition_B(sB)  # (MMA,MMA_N,MMA_K,SLOT)
                    tCrB = tiled_mma.make_fragment_B(tCsB)
                    consumer_a = sA
                    if cutlass.const_expr(not self.routed):
                        consumer_a = self._permute_m_view(sA)
                    tCsA = thr_mma_t.partition_A(consumer_a)

                    a_tmpl = tCsA[(None, None, 0, 0)]  # (MMA, MMA_M) template
                    # The RS-WGMMA A operand must sit in registers in the *canonical* value
                    # order of the atom's TV layout (value index = v0 + 2*v1 + 4*v2, i.e.
                    # compact ascending strides).  ``make_fragment_like`` would instead
                    # inherit the SMEM partition's stride order (1,4,2) and silently swap
                    # A-registers 1 and 2, mixing rows M / M+8 with columns K / K+8.
                    rA = [
                        [cute.make_rmem_tensor(a_tmpl.shape, cutlass.Float16) for _ in range(2)]
                        for _ in range(2)
                    ]

                    # The (kb, group) schedule of one k-step.  ``KB_PER_STEP`` is even, so
                    # the length is even and the rA[] double buffer keeps rotating across
                    # the k-step boundary as well as inside it.
                    #
                    # Group-major: every kb of a group before moving to the next group.
                    # A group owns exactly one accumulator, so this hands the tensor pipe
                    # ``KB_PER_STEP * 6`` consecutive WGMMAs that all target the same D
                    # instead of rotating D every six, and the one-step A-fragment
                    # lookahead then prefetches the *same* sign combination it is already
                    # issuing.  Accumulators are independent of each other, so reordering
                    # whole groups inside a k-step changes no summation order: every
                    # accumulator still sees its six products in the documented order and
                    # its k-blocks ascending, bit for bit.  (Leaves with a single group --
                    # LEAF0 -- are unaffected; the sequence is identical.)
                    # Hand-addressed raw A loads (dense complex1): this thread's fragment row
                    # is 16*warp + lane/4 with row bits 0 and 2 swapped (the permuted view);
                    # its K pair starts at column 2*(lane%4).
                    a_lane = tidx % 32
                    a_grp = a_lane % 8
                    a_grp_p = (a_grp & 2) | ((a_grp & 1) << 2) | ((a_grp & 4) >> 2)
                    a_row = (tidx // 32) * 16 + a_grp_p + 8 * ((a_lane // 8) % 2)
                    a_base = (
                        storage.sA.data_ptr().toint()
                        + a_row * (BK * 4)
                        + ((16 * (a_lane // 16)) ^ (a_grp_p << 4))
                    )
                    a_manual = not self.routed
                    if cutlass.const_expr(self.reuse_complex_sources):
                        # Reuse one live real/imag FP32 pair across all 3M terms.
                        # Each term still visits its K16 blocks in ascending order.
                        a_seq = tuple((kb, gi) for kb in range(KB_PER_STEP) for gi in (1, 2, 0))
                        rSrcReal = cute.make_rmem_tensor(a_tmpl.shape, cutlass.Float32)
                        rSrcImag = cute.make_rmem_tensor(a_tmpl.shape, cutlass.Float32)
                    else:
                        a_seq = tuple(
                            (kb, gi) for gi in range(len(self.groups)) for kb in range(KB_PER_STEP)
                        )
                    n_steps = len(a_seq)

                    # ---- output templates ---------------------------------------------
                    # The C tile origin moves with the m-tile, so the destination tensors
                    # are rebuilt inside the persistent loop; only the thread-invariant
                    # pieces (accumulators, the predication coordinate tile and the store
                    # atom) are hoisted here.
                    cC = cute.make_identity_tensor((self.bm, self.bn))
                    tCcC = thr_mma_t.partition_C(cC)
                    if cutlass.const_expr(not self.routed):
                        consumer_epi = self._permute_m_view(sE)
                        epi_write = pipeline.make_pipeline_state(
                            pipeline.PipelineUserType.Producer, 2
                        )
                        epi_store = cute.make_copy_atom(
                            cute.nvgpu.CopyUniversalOp(),
                            cutlass.Float32,
                            num_bits_per_copy=64,
                        )
                        epi_barrier = pipeline.NamedBarrier(  # noqa: F841 - retain the qualified device schedule.
                            barrier_id=1 + warp_group_idx,
                            num_threads=128,
                        )
                    acc = [
                        cute.make_rmem_tensor(tCcC.shape, cutlass.Float32)
                        for _ in range(self.num_acc)
                    ]
                    if cutlass.const_expr(self.partial_sum):
                        # N128: 64 partial + 64 total FP32 registers per thread.
                        if cutlass.const_expr(self.num_acc == 1):
                            partial = cute.make_rmem_tensor(tCcC.shape, cutlass.Float32)
                        else:
                            # N64 complex: three32-register totals and three32-register partials.
                            partials = [
                                cute.make_rmem_tensor(tCcC.shape, cutlass.Float32)
                                for _ in range(self.num_acc)
                            ]
                    # Pin the store width to 64 bits.  The MMA C fragment owns two
                    # N-adjacent FP32 values per thread (value mode v0 = N + 1) and a
                    # thread's base column is even (thread mode stride N + 2); every dX row
                    # stride (768 / 1024 / 512 floats) is even and every tile origin column
                    # is a multiple of 128, so the store address is always 8-byte aligned.
                    # Letting ``autovec_copy`` choose gives 4-byte stores, which touch two
                    # 32-byte sectors per 8-float row segment instead of one (NCU: 50%
                    # excessive store sectors on all three leaves).
                    # ---- 16-byte epilogue stores ---------------------------------------
                    # The WGMMA C fragment gives lane ``a = tid % 4`` the column pair
                    # ``8n + 2a, 8n + 2a + 1`` of rows ``base + 8r``, so a warp's 32 lanes
                    # cover 8 *different* dX rows and only 4 lanes share any one of them: a
                    # 64-bit store lands 4 x 8 = 32 contiguous bytes per row, i.e. one
                    # half-empty L1 wavefront per row per instruction.  64 such
                    # instructions per thread => 4096 wavefronts per m-tile, a fully
                    # exposed ~4096-cycle tail with the tensor pipe idle across it.
                    st128_atom = cute.make_copy_atom(
                        cute.nvgpu.CopyUniversalOp(), cutlass.Float32, num_bits_per_copy=128
                    )
                    # Even lane stores at its own element address (column 8n + 2a with a
                    # even, i.e. 8n or 8n+4); the odd lane stores 6 floats further on,
                    # which is column 8(n+1) + 2a - 2 = 8(n+1) or 8(n+1)+4.  Both are 16 B
                    # aligned because every dX row stride (768 / 1024 / 512) and every tile
                    # origin column used below is a multiple of 4 floats.
                    lane_odd = tidx % 2
                    lane_even = lane_odd == 0
                    lane_adj = 6 * lane_odd
                    cond2 = cute.full((2,), lane_even, cutlass.Boolean)
                    cond4 = cute.full((4,), lane_even, cutlass.Boolean)
                    e_sa = cute.make_rmem_tensor((2,), cutlass.Float32)
                    e_sb = cute.make_rmem_tensor((2,), cutlass.Float32)
                    e_ss = cute.make_rmem_tensor((2,), cutlass.Float32)
                    e_qa = cute.make_rmem_tensor((4,), cutlass.Float32)
                    e_qb = cute.make_rmem_tensor((4,), cutlass.Float32)
                    e_qo = cute.make_rmem_tensor((4,), cutlass.Float32)
                    NN_C = self.bn // 8

                    if cutlass.const_expr(self.hold_chunks > 0):
                        thr_mma_h = tiled_mma_h.get_slice(tidx)
                        tHcH = thr_mma_h.partition_C(
                            cute.make_identity_tensor((self.bm, self.hold_n))
                        )
                        hold = [
                            cute.make_rmem_tensor(tHcH.shape, cutlass.Float32)
                            for _ in range(self.hold_chunks)
                        ]
                        hn8 = self.hold_n // 8  # v2 values per chunk
                        nv2_half = self.bn // 16  # v2 values in the kept-now half
                        hsz = self.hold_n // 2  # FP32 per thread per chunk

                    # ---- pipeline states ----------------------------------------------
                    producer_state = pipeline.make_pipeline_state(
                        pipeline.PipelineUserType.Producer, self.stages
                    )
                    read_state = pipeline.make_pipeline_state(
                        pipeline.PipelineUserType.Consumer, self.stages
                    )
                    # ``wait_state`` takes the arrivals, ``read_state`` does the releases;
                    # the former runs exactly one slab ahead so that a slab's first A split
                    # can be issued before the previous slab's WGMMAs have drained.
                    wait_state = pipeline.make_pipeline_state(
                        pipeline.PipelineUserType.Consumer, self.stages
                    )
                    # ``rel_state`` trails ``read_state`` by exactly one slab.  Slab s-1's
                    # stage is released at step 0 of slab s, once ``wait_group(1)`` has
                    # retired slab s-1's last WGMMA group -- so the SMEM hand-off and the
                    # TMA issue that follows it both run with slab s's first group still in
                    # flight, instead of behind a full ``wait_group(0)`` drain.
                    rel_state = pipeline.make_pipeline_state(
                        pipeline.PipelineUserType.Consumer, self.stages
                    )
                    read_b = pipeline.make_pipeline_state(
                        pipeline.PipelineUserType.Consumer, self.b_stages
                    )
                    rel_b = pipeline.make_pipeline_state(
                        pipeline.PipelineUserType.Consumer, self.b_stages
                    )

                    if cutlass.const_expr(not self.dedicated_producer):
                        prefetch_cnt = min(self.stages, self.k_steps)
                        if warp_idx == 0:
                            for _p in cutlass.range_constexpr(prefetch_cnt):
                                mainloop_pipeline.producer_acquire(producer_state)
                                self._produce(
                                    mainloop_pipeline,
                                    producer_state,
                                    tma_atom_a,
                                    mA,
                                    sA,
                                    tma_atom_packed,
                                    tPgPacked,
                                    tPsB,
                                    d,
                                    mRowTiles,
                                    bidy_i,
                                    gy,
                                )
                                mainloop_pipeline.producer_commit(producer_state)
                                producer_state.advance()

                    row_scales = None
                    if cutlass.const_expr(mRowScale is not None):
                        first_descriptor = bidy_i
                        if j_off + n2 >= n_tiles:
                            first_descriptor = l2
                        first_row, _, _ = self._row_descriptor(
                            mRowTiles, first_descriptor, mC.shape[0]
                        )
                        row_scales = _load_row_scale_pair_affine(
                            mRowScale, first_row, tCcC, not self.routed
                        )
                    tiled_mma.set(warpgroup.Field.ACCUMULATE, True)

                    # Prime the A-fragment pipeline with slab 0's first split; every later
                    # split is issued one (kb, group) step ahead from inside the mainloop.
                    mainloop_pipeline.consumer_wait(wait_state)
                    pkb, pgi = a_seq[0]
                    prf = rA[0]
                    if cutlass.const_expr(self.reuse_complex_sources):
                        self._split_a_reuse(
                            tCsA,
                            rSrcReal,
                            rSrcImag,
                            prf[0],
                            prf[1],
                            pkb,
                            wait_state.index,
                            pgi,
                            a_base,
                            a_manual,
                            row_scales=row_scales,
                        )
                    else:
                        pvals = None
                        for pai, psign in self.groups[pgi][0]:
                            pv = tCsA[(None, None, pkb, wait_state.index * self.num_a + pai)].load()
                            if psign < 0:
                                pv = -pv
                            pvals = pv if pvals is None else pvals + pv
                        pvals = _scale_a_values(pvals, row_scales)
                        pa0v = pvals.to(cutlass.Float16)
                        pr1v = pvals - pa0v.to(cutlass.Float32)
                        pa1v = pr1v.to(cutlass.Float16)
                        prf[0].store(pa0v)
                        prf[1].store(pa1v)
                    wait_state.advance()

                    # ---- persistent m-tile loop ----------------------------------------
                    # The producer's slab counter runs continuously across tile boundaries,
                    # so the last ``stages`` slabs issued during tile t's k-loop already
                    # belong to tile t+1: the epilogue of tile t overlaps the TMA prologue
                    # of tile t+1 and the per-block fixed cost is paid once, not once per
                    # m-tile.
                    math_job_q = cutlass.Int32(0)
                    math_job_error = j_off
                    for _t in cutlass.range(n_tiles, unroll=1):
                        math_job_q0 = math_job_q
                        math_job_error = math_job_error + n2
                        is2_t = math_job_error >= n_tiles
                        if is2_t:
                            math_job_error = math_job_error - n_tiles
                            math_job_q = math_job_q + 1
                        tile_t = bidy_i + (_t - math_job_q0) * gy
                        if is2_t:
                            tile_t = l2 + math_job_q0 * (2 * gy)
                        ks_t = cutlass.Int32(self.ks1)
                        if is2_t:
                            ks_t = cutlass.Int32(self.ks2)
                        descriptor = tile_t
                        row0, valid_cta, _ = self._row_descriptor(
                            mRowTiles, descriptor, mC.shape[0]
                        )
                        next_row_scales = None
                        if cutlass.const_expr(mRowScale is not None):
                            if cutlass.const_expr(
                                not (
                                    self.defer_second
                                    and not self.routed
                                    and self.reuse_complex_sources
                                )
                            ):
                                row_scales = _load_row_scale_pair_affine(
                                    mRowScale, row0, tCcC, not self.routed
                                )
                            # Only non-reuse schedules need successor metadata
                            # inside the final K-step's A lookahead.
                            if cutlass.const_expr(not self.reuse_complex_sources):
                                next_descriptor = _fused_next_scale_descriptor(
                                    _t + 1,
                                    n_tiles,
                                    math_job_q,
                                    math_job_error,
                                    n2,
                                    bidy_i,
                                    l2,
                                    gy,
                                    descriptor,
                                )
                                next_row, _, _ = self._row_descriptor(
                                    mRowTiles, next_descriptor, mC.shape[0]
                                )
                                next_row_scales = _load_row_scale_pair_affine(
                                    mRowScale, next_row, tCcC, not self.routed
                                )
                        tCgC = []
                        for oi in cutlass.range_constexpr(len(self.out_specs)):
                            gC = thr_mma_t.partition_C(
                                cute.local_tile(
                                    cute.domain_offset(
                                        (row0, d * self.bn + self.out_specs[oi][0]), mC
                                    ),
                                    (self.bm, self.bn),
                                    (0, 0),
                                )
                            )
                            # ``domain_offset`` / ``partition_C`` fold the tile and thread
                            # offsets into the *pointer*, which makes the verifier fall
                            # back to the 4-byte element alignment and reject the 64-bit
                            # store atom; re-assert the 8 bytes that provably hold.
                            tCgC.append(
                                cute.make_tensor(
                                    cute.make_ptr(
                                        cutlass.Float32,
                                        gC.iterator.toint(),
                                        mem_space=cutlass.AddressSpace.gmem,
                                        assumed_align=8,
                                    ),
                                    gC.layout,
                                )
                            )
                        if cutlass.const_expr(self.hold_chunks > 0):
                            # The held upper half belongs to this CTA's previous descriptor,
                            # which may be a different route with an unaligned row start.
                            # Use the current descriptor as a harmless address on iteration
                            # zero; the deferred store is predicated on _t > 0.
                            prev_descriptor = cutlass.max(bidy_i, descriptor - gy)
                            row0_p, valid_p, _ = self._row_descriptor(
                                mRowTiles, prev_descriptor, mC.shape[0]
                            )
                            col_lo = d * self.bn + self.out_specs[0][0]
                            tHi = []
                            tLo = []
                            for c in cutlass.range_constexpr(self.hold_chunks):
                                gH = thr_mma_h.partition_C(
                                    cute.local_tile(
                                        cute.domain_offset(
                                            (
                                                row0_p,
                                                col_lo + self.bn // 2 + c * self.hold_n,
                                            ),
                                            mC,
                                        ),
                                        (self.bm, self.hold_n),
                                        (0, 0),
                                    )
                                )
                                tHi.append(
                                    cute.make_tensor(
                                        cute.make_ptr(
                                            cutlass.Float32,
                                            gH.iterator.toint(),
                                            mem_space=cutlass.AddressSpace.gmem,
                                            assumed_align=8,
                                        ),
                                        gH.layout,
                                    )
                                )
                                gL = thr_mma_h.partition_C(
                                    cute.local_tile(
                                        cute.domain_offset((row0, col_lo + c * self.hold_n), mC),
                                        (self.bm, self.hold_n),
                                        (0, 0),
                                    )
                                )
                                tLo.append(
                                    cute.make_tensor(
                                        cute.make_ptr(
                                            cutlass.Float32,
                                            gL.iterator.toint(),
                                            mem_space=cutlass.AddressSpace.gmem,
                                            assumed_align=8,
                                        ),
                                        gL.layout,
                                    )
                                )

                        if cutlass.const_expr(self.partial_sum):
                            for ai in cutlass.range_constexpr(self.num_acc):
                                acc[ai].fill(0.0)

                        if cutlass.const_expr(self.partial_sum):
                            if cutlass.const_expr(self.num_acc == 1):
                                partial.fill(0.0)
                            else:
                                for ai in cutlass.range_constexpr(self.num_acc):
                                    partials[ai].fill(0.0)

                        for _k in cutlass.range(ks_t, unroll=2):
                            b_pipeline.consumer_wait(read_b)
                            stage = read_state.index
                            bstage = read_b.index

                            # Steps 0 .. n_steps-2: issue the six WGMMAs of this step,
                            # then immediately stage the *next* step's A fragment.  The
                            # wait_group(1) above has just retired the group that owned
                            # rA[(idx + 1) % 2], so the SMEM load and the RNE split run
                            # underneath this step's WGMMAs instead of in front of them.
                            for idx in cutlass.range_constexpr(n_steps - 1):
                                kb, gi = a_seq[idx]
                                rf = rA[idx % 2]
                                warpgroup.fence()
                                for bset, acc_idx in self.groups[gi][1]:
                                    slot = bstage * self.num_b + bset
                                    b0 = tCrB[(None, None, kb, slot)]
                                    b1 = tCrB[(None, None, kb + KB_PER_STEP, slot)]
                                    ac = acc[acc_idx]
                                    if cutlass.const_expr(self.partial_sum):
                                        if cutlass.const_expr(self.num_acc == 1):
                                            ac = partial
                                        else:
                                            ac = partials[acc_idx]
                                    if cutlass.const_expr(not self.partial_sum and kb == 0):
                                        tiled_mma.set(warpgroup.Field.ACCUMULATE, _k > 0)
                                    else:
                                        tiled_mma.set(warpgroup.Field.ACCUMULATE, True)
                                    # documented three-product order, least significant first
                                    cute.gemm(tiled_mma, ac, rf[1], b0, ac)
                                    tiled_mma.set(warpgroup.Field.ACCUMULATE, True)
                                    cute.gemm(tiled_mma, ac, rf[0], b1, ac)
                                    cute.gemm(tiled_mma, ac, rf[0], b0, ac)
                                warpgroup.commit_group()
                                nkb, ngi = a_seq[idx + 1]
                                self._load_a_reuse_raw(
                                    rSrcReal,
                                    rSrcImag,
                                    nkb,
                                    stage,
                                    ngi,
                                    a_base,
                                )
                                warpgroup.wait_group(1)
                                if cutlass.const_expr(
                                    idx == 0
                                    and self.defer_second
                                    and not self.routed
                                    and self.reuse_complex_sources
                                ):
                                    if _k == 0:
                                        if _t > 0:
                                            # The previous tile's t0-t1 leaves its registers before
                                            # this k-step's first t1 group overwrites them.
                                            dsec = self.out_specs[1][1]
                                            for chunk in cutlass.range_constexpr(2):
                                                epi_ready.producer_acquire(epi_write)
                                                epi_thread = tiled_mma_h.get_slice(tidx)
                                                target = epi_thread.partition_C(
                                                    consumer_epi[(None, None, epi_write.index)]
                                                )
                                                source = cute.make_tensor(
                                                    acc[dsec].iterator + chunk * 32,
                                                    cute.make_layout(target.shape),
                                                )
                                                cute.copy(epi_store, source, target)
                                                cute.arch.fence_proxy("async.shared", space="cta")
                                                cute.arch.sync_warp()
                                                if tidx % 32 == 0:
                                                    epi_ready.producer_commit(epi_write)
                                                epi_write.advance()
                                        # Primed rA needs no current metadata. Load it only after
                                        # the previous output has released its accumulator registers.
                                        if cutlass.const_expr(mRowScale is not None):
                                            row_scales = _load_row_scale_pair_affine(
                                                mRowScale, row0, tCcC, not self.routed
                                            )
                                if cutlass.const_expr(idx == 0):
                                    # ``wait_group(1)`` just retired slab s-1's final group,
                                    # so stage(s-1) is dead.  Hand it back and refill it here
                                    # -- under the shadow of the group committed two lines
                                    # up -- rather than after the old end-of-slab drain.
                                    rolling = read_state.count > 0
                                    if cutlass.const_expr(not self.routed):
                                        # Prior tile's final stage was already released
                                        # after that tile's final WGMMA drain.
                                        rolling = _k > 0
                                    if rolling:
                                        if cutlass.const_expr(
                                            self.routed or not self.reuse_complex_sources
                                        ):
                                            mainloop_pipeline.consumer_release(rel_state)
                                            rel_state.advance()
                                        b_pipeline.consumer_release(rel_b)
                                        rel_b.advance()
                                    if cutlass.const_expr(not self.dedicated_producer):
                                        if (
                                            rolling
                                            and warp_idx == 0
                                            and producer_state.count < total_slabs
                                        ):
                                            mainloop_pipeline.producer_acquire(producer_state)
                                            self._produce(
                                                mainloop_pipeline,
                                                producer_state,
                                                tma_atom_a,
                                                mA,
                                                sA,
                                                tma_atom_packed,
                                                tPgPacked,
                                                tPsB,
                                                d,
                                                mRowTiles,
                                                bidy_i,
                                                gy,
                                            )
                                            mainloop_pipeline.producer_commit(producer_state)
                                            producer_state.advance()
                                nkb, ngi = a_seq[idx + 1]
                                nrf = rA[(idx + 1) % 2]
                                if cutlass.const_expr(self.reuse_complex_sources):
                                    self._split_a_reuse(
                                        tCsA,
                                        rSrcReal,
                                        rSrcImag,
                                        nrf[0],
                                        nrf[1],
                                        nkb,
                                        stage,
                                        ngi,
                                        a_base,
                                        a_manual,
                                        True,
                                        row_scales=row_scales,
                                    )
                                else:
                                    nvals = None
                                    for ai, sign in self.groups[ngi][0]:
                                        v = tCsA[(None, None, nkb, stage * self.num_a + ai)].load()
                                        if sign < 0:
                                            v = -v
                                        nvals = v if nvals is None else nvals + v
                                    nvals = _scale_a_values(nvals, row_scales)
                                    a0v = nvals.to(cutlass.Float16)
                                    r1v = nvals - a0v.to(cutlass.Float32)
                                    a1v = r1v.to(cutlass.Float16)
                                    nrf[0].store(a0v)
                                    nrf[1].store(a1v)
                                if cutlass.const_expr(
                                    not self.routed and self.reuse_complex_sources and idx == 3
                                ):
                                    # Final raw shared A read is cached in FP32/RMEM. The
                                    # remaining RS-WGMMA instructions do not read this stage.
                                    cute.arch.fence_proxy("async.shared", space="cta")
                                    cute.arch.sync_warp()
                                    mainloop_pipeline.consumer_release(rel_state)
                                    rel_state.advance()

                            # Last step of the k-step: the look-ahead crosses the slab
                            # boundary, so the next slab's arrival is consumed and its
                            # first split issued *before* the tail drain below.  n_steps
                            # is even, so rA[0] is the right buffer and the last group
                            # (which owns rA[1]) is still free to run.
                            kb, gi = a_seq[n_steps - 1]
                            rf = rA[(n_steps - 1) % 2]
                            warpgroup.fence()
                            for bset, acc_idx in self.groups[gi][1]:
                                slot = bstage * self.num_b + bset
                                b0 = tCrB[(None, None, kb, slot)]
                                b1 = tCrB[(None, None, kb + KB_PER_STEP, slot)]
                                ac = acc[acc_idx]
                                if cutlass.const_expr(self.partial_sum):
                                    if cutlass.const_expr(self.num_acc == 1):
                                        ac = partial
                                    else:
                                        ac = partials[acc_idx]
                                if cutlass.const_expr(not self.partial_sum and kb == 0):
                                    tiled_mma.set(warpgroup.Field.ACCUMULATE, _k > 0)
                                else:
                                    tiled_mma.set(warpgroup.Field.ACCUMULATE, True)
                                # documented three-product order, least significant first
                                cute.gemm(tiled_mma, ac, rf[1], b0, ac)
                                tiled_mma.set(warpgroup.Field.ACCUMULATE, True)
                                cute.gemm(tiled_mma, ac, rf[0], b1, ac)
                                cute.gemm(tiled_mma, ac, rf[0], b0, ac)
                            warpgroup.commit_group()
                            if cutlass.const_expr(self.hold_chunks > 0):
                                # Emit the previous tile's deferred chunk only after
                                # this k-step's final three-WGMMA group is in flight.  The
                                # store reads hold and writes the previous output tile,
                                # so it is independent of the live acc/rA/smem path.
                                if _t > 0:
                                    for c in cutlass.range_constexpr(self.hold_chunks):
                                        if _k == c:
                                            if valid_p == self.bm:
                                                _gl = tHi[c].layout
                                                _gb = tHi[c].iterator.toint()
                                                for _r in cutlass.range_constexpr(2):
                                                    for _j in cutlass.range_constexpr(hn8 // 2):
                                                        _nn = 2 * _j
                                                        _b = 4 * _nn + 2 * _r
                                                        e_sa[0] = hold[c][_b + 4]
                                                        e_sa[1] = hold[c][_b + 5]
                                                        e_sb[0] = hold[c][_b + 0]
                                                        e_sb[1] = hold[c][_b + 1]
                                                        e_ss.store(
                                                            cute.where(
                                                                cond2,
                                                                e_sa.load(),
                                                                e_sb.load(),
                                                            )
                                                        )
                                                        _c0 = cute.arch.shuffle_sync_bfly(
                                                            e_ss[0], 1
                                                        )
                                                        _c1 = cute.arch.shuffle_sync_bfly(
                                                            e_ss[1], 1
                                                        )
                                                        e_qa[0] = hold[c][_b + 0]
                                                        e_qa[1] = hold[c][_b + 1]
                                                        e_qa[2] = _c0
                                                        e_qa[3] = _c1
                                                        e_qb[0] = _c0
                                                        e_qb[1] = _c1
                                                        e_qb[2] = hold[c][_b + 4]
                                                        e_qb[3] = hold[c][_b + 5]
                                                        e_qo.store(
                                                            cute.where(
                                                                cond4,
                                                                e_qa.load(),
                                                                e_qb.load(),
                                                            )
                                                        )
                                                        _off = cute.crd2idx(
                                                            ((0, _r, _nn), 0, 0), _gl
                                                        )
                                                        cute.copy(
                                                            st128_atom,
                                                            e_qo,
                                                            cute.make_tensor(
                                                                cute.make_ptr(
                                                                    cutlass.Float32,
                                                                    _gb + 4 * (_off + lane_adj),
                                                                    mem_space=(
                                                                        cutlass.AddressSpace.gmem
                                                                    ),
                                                                    assumed_align=16,
                                                                ),
                                                                cute.make_layout(4),
                                                            ),
                                                        )
                                            else:
                                                for i in cutlass.range_constexpr(hsz):
                                                    if tHcH[i][0] < valid_p:
                                                        tHi[c][i] = hold[c][i]
                            # Receive the successor before the wait so its raw LDSM
                            # can overlap this slab's final in-flight WGMMA group.
                            if read_state.count + 1 < total_slabs:
                                mainloop_pipeline.consumer_wait(wait_state)
                            nkb, ngi = a_seq[0]
                            if _k + 1 < ks_t:
                                self._load_a_reuse_raw(
                                    rSrcReal,
                                    rSrcImag,
                                    nkb,
                                    wait_state.index,
                                    ngi,
                                    a_base,
                                )
                            warpgroup.wait_group(1)
                            nrf = rA[0]
                            if cutlass.const_expr(self.reuse_complex_sources):
                                # Last BK32: retain the next-stage arrival, then
                                # rebuild these caches only after this tile's stores.
                                if _k + 1 < ks_t:
                                    self._split_a_reuse(
                                        tCsA,
                                        rSrcReal,
                                        rSrcImag,
                                        nrf[0],
                                        nrf[1],
                                        nkb,
                                        wait_state.index,
                                        ngi,
                                        a_base,
                                        a_manual,
                                        True,
                                        row_scales=row_scales,
                                    )
                                    if read_state.count + 1 < total_slabs:
                                        wait_state.advance()
                            else:
                                nvals = None
                                for ai, sign in self.groups[ngi][0]:
                                    v = tCsA[
                                        (None, None, nkb, wait_state.index * self.num_a + ai)
                                    ].load()
                                    if sign < 0:
                                        v = -v
                                    nvals = v if nvals is None else nvals + v
                                lookahead_scales = row_scales
                                if cutlass.const_expr(mRowScale is not None):
                                    ls0, ls1 = row_scales
                                    if _k + 1 >= ks_t:
                                        ls0, ls1 = next_row_scales
                                    lookahead_scales = (ls0, ls1)
                                nvals = _scale_a_values(nvals, lookahead_scales)
                                a0v = nvals.to(cutlass.Float16)
                                r1v = nvals - a0v.to(cutlass.Float32)
                                a1v = r1v.to(cutlass.Float16)
                                nrf[0].store(a0v)
                                nrf[1].store(a1v)
                                if read_state.count + 1 < total_slabs:
                                    wait_state.advance()

                            if cutlass.const_expr(self.partial_sum):
                                # Both K16 groups must finish before ordinary FP32
                                # reads or resets their shared WGMMA destination.
                                warpgroup.wait_group(0)
                                if cutlass.const_expr(self.num_acc == 1):
                                    for i in cutlass.range_constexpr(cute.size(partial)):
                                        acc[0][i] = cute.math.add(
                                            acc[0][i],
                                            partial[i],
                                            rounding=cute.math.RoundingMode.NEAREST_EVEN,
                                            ftz=False,
                                        )
                                    partial.fill(0.0)
                                else:
                                    for ai in cutlass.range_constexpr(self.num_acc):
                                        for i in cutlass.range_constexpr(cute.size(partials[ai])):
                                            acc[ai][i] = cute.math.add(
                                                acc[ai][i],
                                                partials[ai][i],
                                                rounding=cute.math.RoundingMode.NEAREST_EVEN,
                                                ftz=False,
                                            )
                                        partials[ai].fill(0.0)
                            # Keep the original delayed shared-stage release.
                            read_state.advance()
                            read_b.advance()

                        # ---- epilogue -------------------------------------------------------
                        # The mainloop no longer drains per slab, so the accumulators are
                        # only settled here -- once per m-tile instead of once per k-step.
                        warpgroup.wait_group(0)
                        if cutlass.const_expr(not self.routed):
                            # No WGMMA or raw load of this tile remains. Refill
                            # the released stage while output chunks are stored.
                            if cutlass.const_expr(not self.reuse_complex_sources):
                                mainloop_pipeline.consumer_release(rel_state)
                                rel_state.advance()
                            b_pipeline.consumer_release(rel_b)
                            rel_b.advance()
                        if cutlass.const_expr(mRowScale is not None and self.hold_chunks == 0):
                            join_factor0 = row_unscale_factor(row_scales[0])
                            join_factor1 = row_unscale_factor(row_scales[1])
                            _complex_scale_anchor(acc[0], join_factor0, join_factor1)
                        else:
                            for ai in cutlass.range_constexpr(self.num_acc):
                                _unscale_acc(acc[ai], row_scales)
                        if cutlass.const_expr(self.hold_chunks > 0):
                            # Low half out now, high half parked in ``hold``.  Staging the
                            # low half through the same registers keeps the live set at
                            # 128 (acc) + hold_n/2 * hold_chunks (hold) instead of 192.
                            dest0 = self.out_specs[0][1]
                            for c in cutlass.range_constexpr(self.hold_chunks):
                                for i in cutlass.range_constexpr(hsz):
                                    hold[c][i] = acc[dest0][i + 4 * c * hn8]
                                if valid_cta == self.bm:
                                    # 64 B per row per instruction instead of 32 B: lanes a and
                                    # Adjacent lanes own adjacent pairs. One butterfly
                                    # forms four contiguous floats per store lane.
                                    _gl = tLo[c].layout
                                    _gb = tLo[c].iterator.toint()
                                    for _r in cutlass.range_constexpr(2):
                                        for _j in cutlass.range_constexpr(hn8 // 2):
                                            _nn = 2 * _j
                                            _b = 4 * _nn + 2 * _r
                                            # Exchange the neighboring pair to form a
                                            # four-float vector in each active lane.
                                            e_sa[0] = hold[c][_b + 4]
                                            e_sa[1] = hold[c][_b + 5]
                                            e_sb[0] = hold[c][_b + 0]
                                            e_sb[1] = hold[c][_b + 1]
                                            e_ss.store(cute.where(cond2, e_sa.load(), e_sb.load()))
                                            _c0 = cute.arch.shuffle_sync_bfly(e_ss[0], 1)
                                            _c1 = cute.arch.shuffle_sync_bfly(e_ss[1], 1)
                                            e_qa[0] = hold[c][_b + 0]
                                            e_qa[1] = hold[c][_b + 1]
                                            e_qa[2] = _c0
                                            e_qa[3] = _c1
                                            e_qb[0] = _c0
                                            e_qb[1] = _c1
                                            e_qb[2] = hold[c][_b + 4]
                                            e_qb[3] = hold[c][_b + 5]
                                            e_qo.store(cute.where(cond4, e_qa.load(), e_qb.load()))
                                            _off = cute.crd2idx(((0, _r, _nn), 0, 0), _gl)
                                            cute.copy(
                                                st128_atom,
                                                e_qo,
                                                cute.make_tensor(
                                                    cute.make_ptr(
                                                        cutlass.Float32,
                                                        _gb + 4 * (_off + lane_adj),
                                                        mem_space=cutlass.AddressSpace.gmem,
                                                        assumed_align=16,
                                                    ),
                                                    cute.make_layout(4),
                                                ),
                                            )
                                else:
                                    for i in cutlass.range_constexpr(hsz):
                                        if tHcH[i][0] < valid_cta:
                                            tLo[c][i] = hold[c][i]
                            for c in cutlass.range_constexpr(self.hold_chunks):
                                for i in cutlass.range_constexpr(hsz):
                                    hold[c][i] = acc[dest0][i + 4 * (nv2_half + c * hn8)]
                        # ``cat(t0 + t2, t0 - t1)``: combine in place into the accumulator that
                        # is not needed afterwards, so no extra 64-register temporary is live.
                        epilogue_outputs = 0 if self.hold_chunks else len(self.out_specs)
                        for oi in cutlass.range_constexpr(epilogue_outputs):
                            dest = self.out_specs[oi][1]
                            srcs = self.out_specs[oi][2]
                            if cutlass.const_expr(mRowScale is not None and self.hold_chunks == 0):
                                _complex_fma_join(
                                    acc[dest],
                                    acc[0],
                                    join_factor0,
                                    join_factor1,
                                    oi == 1,
                                )
                            elif cutlass.const_expr(len(srcs) > 1):
                                for i in cutlass.range_constexpr(cute.size(acc[dest])):
                                    v = acc[srcs[0][0]][i]
                                    for si, sg in srcs[1:]:
                                        if cutlass.const_expr(sg < 0):
                                            v = v - acc[si][i]
                                        else:
                                            v = v + acc[si][i]
                                    acc[dest][i] = v
                            if cutlass.const_expr(
                                not self.routed and self.reuse_complex_sources and oi == 1
                            ):
                                # The next tile's first split fills the wait for the
                                # second output's recycled shared slots. Its metadata
                                # is needed only after both current 3M joins finish.
                                if cutlass.const_expr(mRowScale is not None):
                                    next_descriptor = _fused_next_scale_descriptor(
                                        _t + 1,
                                        n_tiles,
                                        math_job_q,
                                        math_job_error,
                                        n2,
                                        bidy_i,
                                        l2,
                                        gy,
                                        descriptor,
                                    )
                                    next_row, _, _ = self._row_descriptor(
                                        mRowTiles, next_descriptor, mC.shape[0]
                                    )
                                    next_row_scales = _load_row_scale_pair_affine(
                                        mRowScale, next_row, tCcC, not self.routed
                                    )
                                nkb, ngi = a_seq[0]
                                self._split_a_reuse(
                                    tCsA,
                                    rSrcReal,
                                    rSrcImag,
                                    rA[0][0],
                                    rA[0][1],
                                    nkb,
                                    wait_state.index,
                                    ngi,
                                    a_base,
                                    a_manual,
                                    row_scales=next_row_scales,
                                )
                                if read_state.count < total_slabs:
                                    wait_state.advance()
                            if cutlass.const_expr(not self.routed):
                                # Both math warpgroups publish a complete N64 slot
                                # before its single ready arrival wakes the store warp.
                                # A deferred t0-t1 is published in the next tile instead.
                                n_now = 2
                                if cutlass.const_expr(
                                    self.defer_second and self.reuse_complex_sources and oi == 1
                                ):
                                    n_now = 0
                                for chunk in cutlass.range_constexpr(n_now):
                                    epi_ready.producer_acquire(epi_write)
                                    epi_thread = tiled_mma_h.get_slice(tidx)
                                    target = epi_thread.partition_C(
                                        consumer_epi[(None, None, epi_write.index)]
                                    )
                                    source = cute.make_tensor(
                                        acc[dest].iterator + chunk * 32,
                                        cute.make_layout(target.shape),
                                    )
                                    cute.copy(epi_store, source, target)
                                    cute.arch.fence_proxy("async.shared", space="cta")
                                    cute.arch.sync_warp()
                                    if tidx % 32 == 0:
                                        epi_ready.producer_commit(epi_write)
                                    epi_write.advance()
                            elif valid_cta == self.bm:
                                # 64 B per row per instruction instead of 32 B: lanes a and
                                # a ^ 1 own adjacent column pairs, so one butterfly lets each
                                # lane hold 4 consecutive columns -- half the store
                                # instructions and half the L1 wavefronts (2048 instead of
                                # 4096 per 128 KB m-tile).  64 B is the ceiling: only 4 lanes
                                # own any given row.
                                _gl = tCgC[oi].layout
                                _gb = tCgC[oi].iterator.toint()
                                for _r in cutlass.range_constexpr(2):
                                    for _j in cutlass.range_constexpr(NN_C // 2):
                                        _nn = 2 * _j
                                        _b = 4 * _nn + 2 * _r
                                        # even lane sends its (n+1) pair, odd lane its n pair;
                                        # after the butterfly each holds the partner half of
                                        # the quad it is responsible for.
                                        e_sa[0] = acc[dest][_b + 4]
                                        e_sa[1] = acc[dest][_b + 5]
                                        e_sb[0] = acc[dest][_b + 0]
                                        e_sb[1] = acc[dest][_b + 1]
                                        e_ss.store(cute.where(cond2, e_sa.load(), e_sb.load()))
                                        _c0 = cute.arch.shuffle_sync_bfly(e_ss[0], 1)
                                        _c1 = cute.arch.shuffle_sync_bfly(e_ss[1], 1)
                                        e_qa[0] = acc[dest][_b + 0]
                                        e_qa[1] = acc[dest][_b + 1]
                                        e_qa[2] = _c0
                                        e_qa[3] = _c1
                                        e_qb[0] = _c0
                                        e_qb[1] = _c1
                                        e_qb[2] = acc[dest][_b + 4]
                                        e_qb[3] = acc[dest][_b + 5]
                                        e_qo.store(cute.where(cond4, e_qa.load(), e_qb.load()))
                                        _off = cute.crd2idx(((0, _r, _nn), 0, 0), _gl)
                                        cute.copy(
                                            st128_atom,
                                            e_qo,
                                            cute.make_tensor(
                                                cute.make_ptr(
                                                    cutlass.Float32,
                                                    _gb + 4 * (_off + lane_adj),
                                                    mem_space=cutlass.AddressSpace.gmem,
                                                    assumed_align=16,
                                                ),
                                                cute.make_layout(4),
                                            ),
                                        )
                            else:
                                for i in cutlass.range_constexpr(cute.size(acc[dest])):
                                    if tCcC[i][0] < valid_cta:
                                        tCgC[oi][i] = acc[dest][i]

                        if cutlass.const_expr(self.reuse_complex_sources and self.routed):
                            # Unconditionally overwrite the old live-source caches
                            # after all current outputs are stored. On the final tile
                            # the quiescent stage is read and the result is discarded.
                            # Match the same successor/terminal descriptor after stores.
                            if cutlass.const_expr(mRowScale is not None):
                                next_descriptor = _fused_next_scale_descriptor(
                                    _t + 1,
                                    n_tiles,
                                    math_job_q,
                                    math_job_error,
                                    n2,
                                    bidy_i,
                                    l2,
                                    gy,
                                    descriptor,
                                )
                                next_row, _, _ = self._row_descriptor(
                                    mRowTiles, next_descriptor, mC.shape[0]
                                )
                                next_row_scales = _load_row_scale_pair_affine(
                                    mRowScale, next_row, tCcC, not self.routed
                                )
                            nkb, ngi = a_seq[0]
                            self._split_a_reuse(
                                tCsA,
                                rSrcReal,
                                rSrcImag,
                                rA[0][0],
                                rA[0][1],
                                nkb,
                                wait_state.index,
                                ngi,
                                a_base,
                                a_manual,
                                row_scales=next_row_scales,
                            )
                            if read_state.count < total_slabs:
                                wait_state.advance()

                    if cutlass.const_expr(self.hold_chunks > 0):
                        if n_tiles > 0:
                            last_descriptor = bidy_i + (n_tiles - 1) * gy
                            row0_l, valid_l, _ = self._row_descriptor(
                                mRowTiles, last_descriptor, mC.shape[0]
                            )
                            col_l = d * self.bn + self.out_specs[0][0] + self.bn // 2
                            for c in cutlass.range_constexpr(self.hold_chunks):
                                gF = thr_mma_h.partition_C(
                                    cute.local_tile(
                                        cute.domain_offset((row0_l, col_l + c * self.hold_n), mC),
                                        (self.bm, self.hold_n),
                                        (0, 0),
                                    )
                                )
                                tF = cute.make_tensor(
                                    cute.make_ptr(
                                        cutlass.Float32,
                                        gF.iterator.toint(),
                                        mem_space=cutlass.AddressSpace.gmem,
                                        assumed_align=8,
                                    ),
                                    gF.layout,
                                )
                                if valid_l == self.bm:
                                    # 64 B per row per instruction instead of 32 B: lanes a and
                                    # Adjacent lanes own adjacent pairs. One butterfly
                                    # forms four contiguous floats per store lane.
                                    _gl = tF.layout
                                    _gb = tF.iterator.toint()
                                    for _r in cutlass.range_constexpr(2):
                                        for _j in cutlass.range_constexpr(hn8 // 2):
                                            _nn = 2 * _j
                                            _b = 4 * _nn + 2 * _r
                                            # Exchange the neighboring pair to form a
                                            # four-float vector in each active lane.
                                            e_sa[0] = hold[c][_b + 4]
                                            e_sa[1] = hold[c][_b + 5]
                                            e_sb[0] = hold[c][_b + 0]
                                            e_sb[1] = hold[c][_b + 1]
                                            e_ss.store(cute.where(cond2, e_sa.load(), e_sb.load()))
                                            _c0 = cute.arch.shuffle_sync_bfly(e_ss[0], 1)
                                            _c1 = cute.arch.shuffle_sync_bfly(e_ss[1], 1)
                                            e_qa[0] = hold[c][_b + 0]
                                            e_qa[1] = hold[c][_b + 1]
                                            e_qa[2] = _c0
                                            e_qa[3] = _c1
                                            e_qb[0] = _c0
                                            e_qb[1] = _c1
                                            e_qb[2] = hold[c][_b + 4]
                                            e_qb[3] = hold[c][_b + 5]
                                            e_qo.store(cute.where(cond4, e_qa.load(), e_qb.load()))
                                            _off = cute.crd2idx(((0, _r, _nn), 0, 0), _gl)
                                            cute.copy(
                                                st128_atom,
                                                e_qo,
                                                cute.make_tensor(
                                                    cute.make_ptr(
                                                        cutlass.Float32,
                                                        _gb + 4 * (_off + lane_adj),
                                                        mem_space=cutlass.AddressSpace.gmem,
                                                        assumed_align=16,
                                                    ),
                                                    cute.make_layout(4),
                                                ),
                                            )
                                else:
                                    for i in cutlass.range_constexpr(hsz):
                                        if tHcH[i][0] < valid_l:
                                            tF[i] = hold[c][i]
                    if cutlass.const_expr(
                        self.defer_second and self.reuse_complex_sources and not self.routed
                    ):
                        # The final tile's t0-t1 has no successor to hide behind.
                        dsec = self.out_specs[1][1]
                        for chunk in cutlass.range_constexpr(2):
                            epi_ready.producer_acquire(epi_write)
                            epi_thread = tiled_mma_h.get_slice(tidx)
                            target = epi_thread.partition_C(
                                consumer_epi[(None, None, epi_write.index)]
                            )
                            source = cute.make_tensor(
                                acc[dsec].iterator + chunk * 32,
                                cute.make_layout(target.shape),
                            )
                            cute.copy(epi_store, source, target)
                            cute.arch.fence_proxy("async.shared", space="cta")
                            cute.arch.sync_warp()
                            if tidx % 32 == 0:
                                epi_ready.producer_commit(epi_write)
                            epi_write.advance()
                    if cutlass.const_expr(not self.routed):
                        if tidx % 128 == 0:
                            epi_ready.producer_tail(epi_write)
                    if cutlass.const_expr(self.dedicated_producer and self.routed):
                        # Unrouted tiles released every final stage above.
                        warpgroup.wait_group(0)
                        mainloop_pipeline.consumer_release(rel_state)
                        b_pipeline.consumer_release(rel_b)

    class Conv1DxDenseSmallGrid:
        """Small dense calls: real and interleaved-complex CTAs share one ordinary launch.

        CTAs [0, 4*gy_r) run the unchanged N192 real schedule over row tiles
        row_base, row_base+gy_r, ...; the remaining 4*gy_c CTAs run the unchanged
        interleaved complex schedule. Both roles view one 1024-aligned shared
        buffer through their own storage struct, so the launch needs only the
        larger of the two footprints.
        """

        def __init__(self):
            self.real = Conv1DxRealE3Role()
            self.cplx = Conv1DxComplexRole()

        @cute.jit
        def __call__(
            self,
            mA0: cute.Tensor,
            mPacked0: cute.Tensor,
            mC0: cute.Tensor,
            mA1: cute.Tensor,
            mA2: cute.Tensor,
            mPacked12: cute.Tensor,
            mC1: cute.Tensor,
            mC2: cute.Tensor,
            mRowTiles: cute.Tensor,
            gy_r: cutlass.Int32,
            gy_c: cutlass.Int32,
            stream: cuda.CUstream,
            mRowScale=None,
        ):
            (
                r_atom_a,
                r_tensor_a,
                r_atom_b,
                r_tensor_b,
                r_atom_c,
                r_tensor_c,
                r_mma,
                r_epi_mma,
                r_a_layout,
                r_b_layout,
                r_epi_layout,
            ) = self.real._setup(
                mA0,
                mPacked0,
                mPacked0,
                mC0,
                mRowTiles,
                gy_r,
            )
            (
                c_atom_a,
                c_tensor_a,
                c_atom_p,
                c_tensor_p,
                c_mC,
                c_mma,
                c_mma_h,
                c_a_layout,
                c_b_layout,
                c_atom_c,
                c_tensor_c,
                c_epi_layout,
                c_atom_a2,
                c_tensor_a2,
                c_atom_c2,
                c_tensor_c2,
            ) = self.cplx._setup(
                mA1,
                mA2,
                mPacked12,
                mC1,
                mC2,
                mRowTiles,
                gy_c,
            )
            self.smem_bytes = max(
                self.real.shared_storage.__sizeof__(), self.cplx.shared_storage.__sizeof__()
            )
            self.kernel(
                r_atom_a,
                r_tensor_a,
                r_atom_b,
                r_tensor_b,
                r_atom_c,
                r_tensor_c,
                r_mma,
                r_epi_mma,
                r_a_layout,
                r_b_layout,
                r_epi_layout,
                c_atom_a,
                c_tensor_a,
                c_atom_p,
                c_tensor_p,
                c_mC,
                c_mma,
                c_mma_h,
                c_a_layout,
                c_b_layout,
                c_atom_c,
                c_tensor_c,
                c_epi_layout,
                c_atom_a2,
                c_tensor_a2,
                c_atom_c2,
                c_tensor_c2,
                mRowTiles,
                gy_r,
                gy_c,
                mRowScale,
            ).launch(
                grid=(4 * (gy_r + gy_c), 1, 1),
                block=(384, 1, 1),
                min_blocks_per_mp=1,
                stream=stream,
            )
            return  # noqa: PLR1711 - explicit CuTe JIT host boundary

        @cute.kernel
        def kernel(
            self,
            r_atom_a: cute.CopyAtom,
            r_tensor_a: cute.Tensor,
            r_atom_b: cute.CopyAtom,
            r_tensor_b: cute.Tensor,
            r_atom_c: cute.CopyAtom,
            r_tensor_c: cute.Tensor,
            r_mma: cute.TiledMma,
            r_epi_mma: cute.TiledMma,
            r_a_layout: cute.ComposedLayout,
            r_b_layout: cute.ComposedLayout,
            r_epi_layout: cute.ComposedLayout,
            c_atom_a: cute.CopyAtom,
            c_tensor_a: cute.Tensor,
            c_atom_p: cute.CopyAtom,
            c_tensor_p: cute.Tensor,
            c_mC: cute.Tensor,
            c_mma: cute.TiledMma,
            c_mma_h: cute.TiledMma,
            c_a_layout: cute.ComposedLayout,
            c_b_layout: cute.ComposedLayout,
            c_atom_c,
            c_tensor_c: cute.Tensor,
            c_epi_layout: cute.ComposedLayout,
            c_atom_a2: cute.CopyAtom,
            c_tensor_a2: cute.Tensor,
            c_atom_c2,
            c_tensor_c2: cute.Tensor,
            mRowTiles: cute.Tensor,
            gy_r: cutlass.Int32,
            gy_c: cutlass.Int32,
            mRowScale=None,
        ):
            smem = SmemAllocator()
            base_ptr = smem.allocate(self.smem_bytes, byte_alignment=1024)
            bid, _, _ = cute.arch.block_idx()
            bid_i = cutlass.Int32(bid)
            if bid_i < 4 * gy_r:
                self.real.body(
                    base_ptr,
                    bid_i % 4,
                    bid_i // 4,
                    r_atom_a,
                    r_tensor_a,
                    r_atom_b,
                    r_tensor_b,
                    r_atom_c,
                    r_tensor_c,
                    r_mma,
                    r_epi_mma,
                    r_a_layout,
                    r_b_layout,
                    r_epi_layout,
                    gy_r,
                    mRowScale,
                )
            else:
                k = bid_i - 4 * gy_r
                self.cplx.body(
                    base_ptr,
                    k % 4,
                    k // 4,
                    c_atom_a,
                    c_tensor_a,
                    c_atom_p,
                    c_tensor_p,
                    c_mC,
                    c_mma,
                    c_mma_h,
                    c_a_layout,
                    c_b_layout,
                    mRowTiles,
                    gy_c,
                    c_atom_c,
                    c_tensor_c,
                    c_epi_layout,
                    c_atom_a2,
                    c_tensor_a2,
                    c_atom_c2,
                    c_tensor_c2,
                    mRowScale,
                )

    LEAF_SMALL = Conv1DxDenseSmallGrid()

# Metadata-only dispatch retains one complete implementation for every row count.
FUSED_COMPLEX_MIN_ROWS = 4096
SMALL_GRID_MIN_ROWS = 4096
SMALL_GRID_MAX_ROWS = 32768

_COMPILE_LOCK = threading.RLock()
_COMPILED = {}
_PAIRED_REAL_COMPILED = {}
_PACK_COMPILED = {}


def _pack_paired_weight_planes(weight_big, weight_small):
    """Interleave the fixed-256 FP16 high/low weight planes per BK32 chunk.

    Row r of the result is [hi[r, 0:32], lo[r, 0:32], hi[r, 32:64], lo[r, 32:64], ...],
    so one 128-byte-row TMA box per weight set and k-step holds both planes.  The
    values are the given planes, unchanged.
    """
    big = weight_big.detach().reshape(-1, PATH)
    small = weight_small.detach().reshape(-1, PATH)
    rows = big.shape[0]
    return (
        torch.stack((big.view(rows, PATH // BK, BK), small.view(rows, PATH // BK, BK)), dim=2)
        .reshape(rows, 2 * PATH)
        .contiguous()
    )


def _prepare_packed_weights_unpermuted(weight_big, weight_small):
    """Read only immutable weights; pack every FP16 value without arithmetic."""
    device_index, architecture, _ = _device_info(weight_big.device)
    result = []
    with torch.cuda.device(device_index):
        stream = cuda.CUstream(torch.cuda.current_stream(device_index).cuda_stream)
        for leaf_index, leaf in enumerate((None, LEAF1, LEAF2, LEAF2R)):
            if leaf_index == 0:
                result.append(_pack_paired_weight_planes(weight_big, weight_small))
                continue
            packed = torch.empty(
                (leaf.num_d, leaf.k_steps, leaf.num_b, leaf.bn, 2 * BK),
                device=weight_big.device,
                dtype=torch.float16,
            )
            views = (
                from_dlpack(weight_big.detach(), assumed_align=16),
                from_dlpack(weight_small.detach(), assumed_align=16),
                from_dlpack(packed, assumed_align=16),
            )
            key = (device_index, architecture, leaf_index)
            with _COMPILE_LOCK:
                compiled = _PACK_COMPILED.get(key)
                if compiled is None:
                    compiled = compile_kernel(
                        cute.compile,
                        PackConv1Weights(leaf),
                        *views,
                        make_fake_stream(use_tvm_ffi_env_stream=False),
                    )
                    _PACK_COMPILED[key] = compiled
            compiled(*views, stream)
            # Metadata-only view: (N, K64=high32|low32, set, source-slab, destination).
            result.append(packed.permute(3, 4, 2, 1, 0))
    return tuple(result)


def prepare_dense_weights(weight_big, weight_small):
    """Cold preparation: copy the within-K16 permutation without arithmetic."""
    # P(j)=(j&8)+((j&7)//2)+4*(j&1), separately inside every K16.
    # Logical WGMMA A/B entry j carries the original entry P(j); no K16 or
    # BK32 boundary is crossed. index_select copies FP16 bits without arithmetic.
    permutation = torch.tensor(
        [(k & ~15) + (k & 8) + ((k & 7) // 2) + 4 * (k & 1) for k in range(PATH)],
        dtype=torch.int64,
        device=weight_big.device,
    )
    dense_big = weight_big.index_select(2, permutation)
    dense_small = weight_small.index_select(2, permutation)
    dense = _prepare_packed_weights_unpermuted(dense_big, dense_small)
    # Stack only the two original N128 dense packs. The resident N64 pack
    # remains available for small dense calls.
    blocks = [t.permute(4, 3, 2, 0, 1).reshape(-1, 3, BN, 2 * BK) for t in dense[1:3]]
    fused = torch.cat(blocks, dim=0).contiguous().permute(2, 3, 1, 0)
    return dense + (fused,)


def _t2d(t):
    return from_dlpack(t.detach(), assumed_align=16).mark_compact_shape_dynamic(
        mode=0, stride_order=(0, 1)
    )


def _small_grid_split(row_tiles_count, groups):
    """Shape-only CTA split between the real and complex roles (groups of four CTAs)."""
    best = None
    for gy_r in range(1, groups):
        gy_c = groups - gy_r
        if gy_r > row_tiles_count or gy_c > row_tiles_count:
            continue
        real = -(-row_tiles_count // gy_r) * 23040 / 0.88
        cplx = (
            -(-row_tiles_count // gy_c) * 18432 + -(-row_tiles_count // (2 * gy_c)) * 9216
        ) / 0.83
        cost = max(real, cplx)
        if best is None or cost < best[0]:
            best = (cost, gy_r, gy_c)
    return best[1], best[2]


def _run_dense_small(
    raw0,
    raw1,
    raw2,
    row_tiles,
    dm0,
    dm1,
    dm2,
    packed_weights,
    device_index,
    architecture,
    sm_count,
    stream,
    row_scale=None,
):
    tensors = (raw0, packed_weights[0], dm0, raw1, raw2, packed_weights[4], dm1, dm2, row_tiles)
    views = (
        _t2d(raw0),
        _t2d(packed_weights[0]),
        _t2d(dm0),
        _t2d(raw1),
        _t2d(raw2),
        from_dlpack(packed_weights[4], assumed_align=16),
        _t2d(dm1),
        _t2d(dm2),
        _t2d(row_tiles),
    )
    key = (
        device_index,
        architecture,
        "small_grid",
        row_scale is not None,
        tuple(tuple(t.stride()) for t in tensors),
    )
    with _COMPILE_LOCK:
        compiled = _COMPILED.get(key)
        if compiled is None:
            compiled = compile_kernel(
                cute.compile,
                LEAF_SMALL,
                *views,
                cutlass.Int32(1),
                cutlass.Int32(1),
                make_fake_stream(use_tvm_ffi_env_stream=False),
                from_dlpack(row_scale, assumed_align=4).mark_layout_dynamic(leading_dim=0)
                if row_scale is not None
                else None,
            )
            _COMPILED[key] = compiled
    gy_r, gy_c = _small_grid_split((int(raw0.shape[0]) + BM - 1) // BM, max(2, sm_count // 4))
    compiled(
        *views,
        cutlass.Int32(gy_r),
        cutlass.Int32(gy_c),
        stream,
        from_dlpack(row_scale, assumed_align=4).mark_layout_dynamic(leading_dim=0)
        if row_scale is not None
        else None,
    )


def run_dense_dx_out(
    raw0,
    raw1,
    raw2,
    row_tiles,
    dm0,
    dm1,
    dm2,
    *,
    packed_weights,
    row_scale=None,
):
    device_index, architecture, sm_count = _device_info(raw0.device)
    with torch.cuda.device(device_index):
        stream = cuda.CUstream(torch.cuda.current_stream(device_index).cuda_stream)
        if SMALL_GRID_MIN_ROWS <= int(raw0.shape[0]) <= SMALL_GRID_MAX_ROWS:
            # One ordinary launch: real and complex CTAs run side by side, so neither
            # leaf's last partial wave idles the other leaf's SMs.
            _run_dense_small(
                raw0,
                raw1,
                raw2,
                row_tiles,
                dm0,
                dm1,
                dm2,
                packed_weights,
                device_index,
                architecture,
                sm_count,
                stream,
                row_scale,
            )
            return
        # Current invocation only; both dense launches consume this same metadata.
        row_scale_view = (
            from_dlpack(row_scale, assumed_align=4).mark_layout_dynamic(leading_dim=0)
            if row_scale is not None
            else None
        )
        fused = int(raw0.shape[0]) >= FUSED_COMPLEX_MIN_ROWS
        for leaf_index, (leaf, src, dst) in enumerate(
            ((LEAF0BATCH, raw0, dm0), (LEAF1, raw1, dm1), (LEAF2R, raw2, dm2))
        ):
            if fused and leaf_index != 0:
                continue
            packed = packed_weights[leaf_index]
            if leaf_index == 2:
                packed = packed_weights[3]
            compiled_cache = _COMPILED
            if leaf_index == 0:
                # The isolated paired real class consumes the immutable2D
                # interleaved layout through its original five-view signature.
                tensors = (src, packed, packed, dst, row_tiles)
                views = tuple(_t2d(t) for t in tensors)
                compiled_cache = _PAIRED_REAL_COMPILED
            else:
                tensors = (src, packed, dst, row_tiles)
                views = (
                    _t2d(src),
                    from_dlpack(packed, assumed_align=16),
                    _t2d(dst),
                    _t2d(row_tiles),
                )
            key = (
                device_index,
                architecture,
                leaf_index,
                row_scale is not None,
                tuple(tuple(t.stride()) for t in tensors),
            )
            with _COMPILE_LOCK:
                compiled = compiled_cache.get(key)
                if compiled is None:
                    operation = copy.copy(leaf)
                    operation.routed = False
                    compiled = compile_kernel(
                        cute.compile,
                        operation,
                        *views,
                        cutlass.Int32(1),
                        make_fake_stream(use_tvm_ffi_env_stream=False),
                        row_scale_view,
                    )
                    compiled_cache[key] = compiled
            compiled(
                *views,
                cutlass.Int32(max(1, sm_count // leaf.num_d)),
                stream,
                row_scale_view,
            )
        if fused:
            tensors = (raw1, raw2, packed_weights[4], dm1, dm2, row_tiles)
            views = (
                _t2d(raw1),
                _t2d(raw2),
                from_dlpack(packed_weights[4], assumed_align=16),
                _t2d(dm1),
                _t2d(dm2),
                _t2d(row_tiles),
            )
            key = (
                device_index,
                architecture,
                "interleaved12_epi4",
                row_scale is not None,
                tuple(tuple(t.stride()) for t in tensors),
            )
            with _COMPILE_LOCK:
                compiled = _COMPILED.get(key)
                if compiled is None:
                    compiled = compile_kernel(
                        cute.compile,
                        LEAF12EPI4,
                        *views,
                        cutlass.Int32(1),
                        make_fake_stream(use_tvm_ffi_env_stream=False),
                        row_scale_view,
                    )
                    _COMPILED[key] = compiled
            compiled(
                *views, cutlass.Int32(max(1, sm_count // LEAF12EPI4.num_d)), stream, row_scale_view
            )
