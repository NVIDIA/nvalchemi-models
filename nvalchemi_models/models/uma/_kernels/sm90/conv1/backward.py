# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""SM90 Conv1 adjoint: shared gate VJP plus persistent scaled FP16x3 RS-WGMMA dX.

Real-degree dX uses N256 WGMMA BK32 partial sums and a separate
FP32 running sum. Complex degrees use paired immutable FP16 weight planes.
"""

from __future__ import annotations

import copy
import threading

import torch

from nvalchemi_models._kernels.fastf32._compilation import compile_kernel
from nvalchemi_models.models.uma._kernels.common.conv1_gate_adjoint import (
    run_conv1_gate_adjoint_out as _run_shared_gate_adjoint_out,
)
from nvalchemi_models.models.uma._kernels.conv1 import (
    CONV1_ACTIVATED_WIDTH,
    CONV1_ADJOINT_AUX_WIDTH,
    CONV1_GEMM_INPUT_WIDTHS,
    CONV1_GEMM_OUTPUT_WIDTHS,
    DEFAULT_CONV1_BACKWARD_CTA_CAP_PER_SM,
    DEFAULT_CONV1_SCHEDULER_POLICY,
    CTACapPerSM,
    SchedulerPolicy,
)
from nvalchemi_models.models.uma._kernels.sm90.conv1 import _dense_backward
from nvalchemi_models.models.uma._kernels.sm90.conv1.common import (
    CUTE_AVAILABLE,
    _allocate_contiguous_row_tensors,
    _device_info,
    _route_tiles_arg,
    _validate_common,
    _validate_native_weight,
)
from nvalchemi_models.models.uma._kernels.spec import UMA_S, UMASpec

if CUTE_AVAILABLE:
    import cuda.bindings.driver as cuda
    import cutlass
    import cutlass.cute as cute  # noqa: PLR0402 - matches CuTe DSL examples
    import cutlass.pipeline as pipeline  # noqa: PLR0402 - matches CuTe DSL examples
    import cutlass.utils.hopper_helpers as sm90_utils
    from cutlass.cute.nvgpu import OperandMajorMode
    from cutlass.cute.runtime import from_dlpack, make_fake_stream
    from cutlass.memory import SmemAllocator
    from cutlass.tensor_utils import LayoutEnum

    from nvalchemi_models.models.uma._kernels.common.row_scaling import row_unscale_factor

    warpgroup = cute.nvgpu.warpgroup
    cpasync = cute.nvgpu.cpasync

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
    def _load_row_scales(row_scale, row_begin, valid, coordinates):
        # C and A share their canonical two-row fragment ownership. These
        # kernels apply any dense row permutation in the MMA thread slice.
        if cutlass.const_expr(row_scale is None):
            return None
        else:
            end = row_begin + cutlass.max(valid - 1, cutlass.Int32(0))
            limit = row_scale.shape[0] - 1
            r0 = cutlass.min(cutlass.min(row_begin + coordinates[0][0], end), limit)
            r1 = cutlass.min(cutlass.min(row_begin + coordinates[2][0], end), limit)
            return (row_scale[r0], row_scale[r1])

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
    def _unscale_accumulator(acc, row_scales):
        if cutlass.const_expr(row_scales is None):
            acc.store(acc.load() * cutlass.Float32(1.0 / 65536.0))
        else:
            inverse = (row_unscale_factor(row_scales[0]), row_unscale_factor(row_scales[1]))
            for i in cutlass.range_constexpr(cute.size(acc)):
                acc[i] = acc[i] * inverse[(i // 2) % 2]

    class PackConv1Weights:
        """Immutable, bit-preserving rearrangement into complete BK32 B stages."""

        def __init__(self, leaf, route_count):
            self.num_d = leaf.num_d
            self.k_steps = leaf.k_steps
            self.sets = leaf.num_b
            self.base = leaf.base[0]
            self.set_stride = leaf.base[1] - leaf.base[0] if leaf.num_b > 1 else 0
            self.source_stride = leaf.stride_s[0]
            self.elements = route_count * self.num_d * self.k_steps * self.sets * BN * (2 * BK)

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
            element = cutlass.Int64(bid) * 256 + tid
            if element < self.elements:
                packed_k = element % (2 * BK)
                kk = packed_k % BK
                n = (element // (2 * BK)) % BN
                bset = (element // (2 * BK * BN)) % self.sets
                k_step = (element // (2 * BK * BN * self.sets)) % self.k_steps
                packed_d = element // (2 * BK * BN * self.sets * self.k_steps)
                route = packed_d // self.num_d
                d = packed_d % self.num_d
                source = k_step // (PATH // BK)
                source_k = (k_step % (PATH // BK)) * BK + kk
                block = (
                    route * PACKED_BLOCKS
                    + self.base
                    + bset * self.set_stride
                    + source * self.source_stride
                    + d
                )
                if packed_k < BK:
                    packed[(packed_d, k_step, bset, n, packed_k)] = big[(block, n, source_k)]
                else:
                    packed[(packed_d, k_step, bset, n, packed_k)] = small[(block, n, source_k)]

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
                b_atom, (self.bn, 2 * BK, self.num_b, self.stages), order=(0, 1, 2, 3)
            )

            a_smem_layout = cute.slice_(a_smem_layout_staged, (None, None, 0))
            b_smem_layout = cute.slice_(b_smem_layout_staged, (None, None, None, 0))

            op = cpasync.CopyBulkTensorTileG2SOp()
            tma_atom_a, tma_tensor_a = cpasync.make_tiled_tma_atom(
                op, mA, a_smem_layout, (self.bm, BK)
            )
            tma_atom_packed, tma_tensor_packed = cpasync.make_tiled_tma_atom(
                op, mPacked, b_smem_layout, (self.bn, 2 * BK, self.num_b)
            )

            @cute.struct
            class SharedStorage:
                mainloop_pipeline_array_ptr: cute.struct.MemRange[cutlass.Int64, self.stages * 2]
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
                mRowScale,
            ).launch(
                grid=(self.num_d, gy, 1),
                block=[self.threads + (128 if self.dedicated_producer else 0), 1, 1],
                min_blocks_per_mp=1 if self.dedicated_producer else 0,
                stream=stream,
            )
            return  # noqa: PLR1711 - explicit CuTe JIT host boundary

        # ---------------------------------------------------------------- device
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
            mRowScale,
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
                tma_copy_bytes = self.num_a * cute.size_in_bytes(
                    cutlass.Float32, a_smem_layout
                ) + cute.size_in_bytes(cutlass.Float16, b_smem_layout)

                smem = SmemAllocator()
                storage = smem.allocate(self.shared_storage)

                mainloop_pipeline = pipeline.PipelineTmaAsync.create(
                    barrier_storage=storage.mainloop_pipeline_array_ptr.data_ptr(),
                    num_stages=self.stages,
                    producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
                    # Size the consumer group in signaling lanes (one per warp,
                    # no cluster) and leave multicast signaling off.
                    consumer_group=pipeline.CooperativeGroup(
                        pipeline.Agent.Thread, self.threads // 32
                    ),
                    tx_count=tma_copy_bytes,
                    cta_layout_vmnk=cute.make_layout((1, 1, 1, 1)),
                )

                sA = storage.sA.get_tensor(
                    a_smem_layout_staged.outer, swizzle=a_smem_layout_staged.inner
                )
                sB_packed = storage.sB.get_tensor(
                    b_smem_layout_staged.outer, swizzle=b_smem_layout_staged.inner
                )
                # WGMMA retains its original flattened plane/stage SLOT indexing.
                sB = cute.group_modes(sB_packed, 2, 4)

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
                            load_state = pipeline.make_pipeline_state(
                                pipeline.PipelineUserType.Producer, self.stages
                            )
                            for _slab in cutlass.range(total_slabs, unroll=1):
                                mainloop_pipeline.producer_acquire(load_state)
                                self._produce(
                                    mainloop_pipeline,
                                    load_state,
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
                                mainloop_pipeline.producer_commit(load_state)
                                load_state.advance()
                            mainloop_pipeline.producer_tail(load_state)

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
                    mma_tidx = tidx
                    if cutlass.const_expr(not self.routed):
                        # Permute independent M rows for conflict-free SW128 A/C access.
                        # K/N lane bits0/1 stay fixed; all dot products and stores agree.
                        mma_tidx = (tidx & ~20) | ((tidx & 4) << 2) | ((tidx & 16) >> 2)
                    thr_mma_t = tiled_mma.get_slice(mma_tidx)

                    tCsB = thr_mma_b.partition_B(sB)  # (MMA,MMA_N,MMA_K,SLOT)
                    tCrB = tiled_mma.make_fragment_B(tCsB)
                    tCsA = thr_mma_t.partition_A(sA)  # (MMA,MMA_M,MMA_K,SLOT) f32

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
                        thr_mma_h = tiled_mma_h.get_slice(mma_tidx)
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

                    tiled_mma.set(warpgroup.Field.ACCUMULATE, True)

                    row_scales = None
                    if cutlass.const_expr(mRowScale is not None):
                        scale_begin, scale_valid, _ = self._row_descriptor(
                            mRowTiles, bidy_i, mC.shape[0]
                        )
                        row_scales = _load_row_scales(mRowScale, scale_begin, scale_valid, tCcC)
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
                            row_scales,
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
                        row_scales = None
                        next_row_scales = None
                        if cutlass.const_expr(mRowScale is not None):
                            row_scales = _load_row_scales(mRowScale, row0, valid_cta, tCcC)
                            next_descriptor = cutlass.min(
                                descriptor + gy, bidy_i + (n_tiles - 1) * gy
                            )
                            next_begin, next_valid, _ = self._row_descriptor(
                                mRowTiles, next_descriptor, mC.shape[0]
                            )
                            next_row_scales = _load_row_scales(
                                mRowScale, next_begin, next_valid, tCcC
                            )
                        tCgC = []
                        for oi in cutlass.range_constexpr(len(self.out_specs)):
                            gC = thr_mma_t.partition_C(
                                cute.local_tile(
                                    cute.domain_offset(
                                        (cutlass.Int64(row0), d * self.bn + self.out_specs[oi][0]),
                                        mC,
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
                                                cutlass.Int64(row0_p),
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
                                        cute.domain_offset(
                                            (cutlass.Int64(row0), col_lo + c * self.hold_n), mC
                                        ),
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

                        # Real outer sums retain explicit zeros. Complex terms
                        # are initialized by their first low-A/high-B WGMMA.
                        if cutlass.const_expr(self.partial_sum):
                            for ai in cutlass.range_constexpr(self.num_acc):
                                acc[ai].fill(0.0)

                        if cutlass.const_expr(self.partial_sum):
                            if cutlass.const_expr(self.num_acc == 1):
                                partial.fill(0.0)
                            else:
                                for ai in cutlass.range_constexpr(self.num_acc):
                                    partials[ai].fill(0.0)

                        for _k in cutlass.range(self.k_steps, unroll=1):
                            lookahead_scales = row_scales
                            if cutlass.const_expr(mRowScale is not None):
                                ls0, ls1 = row_scales
                                if _k + 1 == self.k_steps:
                                    ls0, ls1 = next_row_scales
                                lookahead_scales = (ls0, ls1)
                            stage = read_state.index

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
                                    slot = stage * self.num_b + bset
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
                                warpgroup.wait_group(1)
                                if cutlass.const_expr(idx == 0):
                                    # ``wait_group(1)`` just retired slab s-1's final group,
                                    # so stage(s-1) is dead.  Hand it back and refill it here
                                    # -- under the shadow of the group committed two lines
                                    # up -- rather than after the old end-of-slab drain.
                                    rolling = read_state.count > 0
                                    if rolling:
                                        mainloop_pipeline.consumer_release(rel_state)
                                        rel_state.advance()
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
                                        row_scales,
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

                            # Last step of the k-step: the look-ahead crosses the slab
                            # boundary, so the next slab's arrival is consumed and its
                            # first split issued *before* the tail drain below.  n_steps
                            # is even, so rA[0] is the right buffer and the last group
                            # (which owns rA[1]) is still free to run.
                            kb, gi = a_seq[n_steps - 1]
                            rf = rA[(n_steps - 1) % 2]
                            warpgroup.fence()
                            for bset, acc_idx in self.groups[gi][1]:
                                slot = stage * self.num_b + bset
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
                            warpgroup.wait_group(1)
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
                                self._split_a_reuse(
                                    tCsA,
                                    rSrcReal,
                                    rSrcImag,
                                    nrf[0],
                                    nrf[1],
                                    nkb,
                                    wait_state.index,
                                    ngi,
                                    lookahead_scales,
                                )
                            else:
                                nvals = None
                                for ai, sign in self.groups[ngi][0]:
                                    v = tCsA[
                                        (None, None, nkb, wait_state.index * self.num_a + ai)
                                    ].load()
                                    if sign < 0:
                                        v = -v
                                    nvals = v if nvals is None else nvals + v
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

                        # ---- epilogue -------------------------------------------------------
                        # The mainloop no longer drains per slab, so the accumulators are
                        # only settled here -- once per m-tile instead of once per k-step.
                        warpgroup.wait_group(0)
                        for ai in cutlass.range_constexpr(self.num_acc):
                            _unscale_accumulator(acc[ai], row_scales)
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
                            if valid_cta == self.bm:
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
                                        cute.domain_offset(
                                            (cutlass.Int64(row0_l), col_l + c * self.hold_n), mC
                                        ),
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
                    if cutlass.const_expr(self.dedicated_producer):
                        # The original inline producer needs no terminal empty signal.
                        # An independent producer tail must observe the final slab's release.
                        warpgroup.wait_group(0)
                        mainloop_pipeline.consumer_release(rel_state)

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
            row_scales,
        ):
            # Imaginary, real, then sum: retain one unscaled FP32 fragment.
            # The second source forms real+imag before either is scaled.
            if cutlass.const_expr(gi == 1):
                values = tCsA[(None, None, kb, stage * self.num_a + 1)].load()
                rSrcImag.store(values)
            elif cutlass.const_expr(gi == 2):
                values = tCsA[(None, None, kb, stage * self.num_a)].load()
                rSrcReal.store(values + rSrcImag.load())
            else:
                values = rSrcReal.load()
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
            row_begin, _, route = self._row_descriptor(mRowTiles, m_p, mA.shape[0])
            bar = mainloop_pipeline.producer_get_barrier(producer_state)

            # Rebase by the exact route row.  Heterogeneous route starts are not
            # necessarily self.bm-aligned, and floor-dividing would cross boundaries.
            mA_e = cute.domain_offset((cutlass.Int64(row_begin), 0), mA)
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
                tPgPacked[(None, k_p, cutlass.Int64(route) * self.num_d + d)],
                tPsB[(None, stage)],
                tma_bar_ptr=bar,
            )

    class Conv1DxComplexPrefetch(Conv1DxLeaf):
        """Complex1 dense A2/B2 with N64 TMA output packets; routed A3/B2."""

        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            self.mainloop_unroll = 1
            self.b_stages = 2
            self.b_slots = self.b_stages * self.num_b * 2
            self.epi_n = 32
            self.epi_stages = 4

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
                (64, self.epi_n),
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
            tma_atom_a, tma_tensor_a = cpasync.make_tiled_tma_atom(
                op, mA, a_smem_layout, (self.bm, BK)
            )
            tma_atom_packed, tma_tensor_packed = cpasync.make_tiled_tma_atom(
                op, mPacked, b_smem_layout, (self.bn, 2 * BK, self.num_b)
            )

            epi_layout = sm90_utils.make_smem_layout_epi(
                cutlass.Float32,
                LayoutEnum.ROW_MAJOR,
                (self.bm, self.epi_n),
                self.epi_stages,
            )
            tma_atom_c = None
            tma_tensor_c = mC
            if cutlass.const_expr(not self.routed):
                output_view = cute.make_tensor(
                    mC.iterator,
                    cute.make_layout(
                        (mC.shape[0], 32, mC.shape[1] // 32),
                        stride=(mC.stride[0], 1, 32),
                    ),
                )
                epi_tma_layout = cute.make_composed_layout(
                    epi_layout.inner,
                    0,
                    cute.make_layout(
                        (epi_layout.outer.shape[0], 32, self.epi_n // 32),
                        stride=(epi_layout.outer.stride[0], 1, self.bm * 32),
                    ),
                )
                tma_atom_c, tma_tensor_c = cpasync.make_tiled_tma_atom(
                    cpasync.CopyBulkTensorTileS2GOp(),
                    output_view,
                    epi_tma_layout,
                    (self.bm, 32, self.epi_n // 32),
                )

            @cute.struct
            class SharedStorage:
                mainloop_pipeline_array_ptr: cute.struct.MemRange[cutlass.Int64, self.stages * 2]
                b_pipeline_array_ptr: cute.struct.MemRange[cutlass.Int64, self.b_stages * 2]
                epilogue_ready: cute.struct.MemRange[cutlass.Int64, self.epi_stages * 2]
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
                use_pdl=not self.routed,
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
            mRowScale,
        ):
            cute.arch.griddepcontrol_launch_dependents()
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

                smem = SmemAllocator()
                storage = smem.allocate(self.shared_storage)
                if cutlass.const_expr(not self.routed):
                    sE = smem.allocate_tensor(
                        cutlass.Float32,
                        epi_layout.outer,
                        byte_alignment=1024,
                        swizzle=epi_layout.inner,
                    )
                    # Each consumer warpgroup publishes its own 64 rows of a slot.
                    epi_ready = pipeline.PipelineAsync.create(
                        barrier_storage=storage.epilogue_ready.data_ptr(),
                        num_stages=self.epi_stages,
                        producer_group=pipeline.CooperativeGroup(
                            pipeline.Agent.Thread, self.num_wg
                        ),
                        consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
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
                            for _slab in cutlass.range(total_slabs, unroll=1):
                                b_pipeline.producer_acquire(b_load_state)
                                self._produce_b(
                                    b_pipeline,
                                    b_load_state,
                                    tma_atom_packed,
                                    tPgPacked,
                                    tPsB,
                                    d,
                                    mRowTiles,
                                    bidy_i,
                                    gy,
                                    mA.shape[0],
                                )
                                b_load_state.advance()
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
                                self._offload_complex_store(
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
                    mma_tidx = tidx
                    if cutlass.const_expr(not self.routed):
                        # Permute independent M rows for conflict-free SW128 A/C access.
                        # K/N lane bits0/1 stay fixed; all dot products and stores agree.
                        mma_tidx = (tidx & ~20) | ((tidx & 4) << 2) | ((tidx & 16) >> 2)
                    thr_mma_t = tiled_mma.get_slice(mma_tidx)

                    tCsB = thr_mma_b.partition_B(sB)  # (MMA,MMA_N,MMA_K,SLOT)
                    tCrB = tiled_mma.make_fragment_B(tCsB)
                    tCsA = thr_mma_t.partition_A(sA)  # (MMA,MMA_M,MMA_K,SLOT) f32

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
                        epi_write = pipeline.make_pipeline_state(
                            pipeline.PipelineUserType.Producer,
                            self.epi_stages,
                        )
                        epi_store = cute.make_copy_atom(
                            cute.nvgpu.CopyUniversalOp(),
                            cutlass.Float32,
                            num_bits_per_copy=64,
                        )
                        epi_barrier = pipeline.NamedBarrier(
                            barrier_id=1 + warp_group_idx,
                            num_threads=cute.arch.THREADS_PER_WARPGROUP,
                        )
                        epi_thread = tiled_mma_h.get_slice(mma_tidx)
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
                        thr_mma_h = tiled_mma_h.get_slice(mma_tidx)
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

                    tiled_mma.set(warpgroup.Field.ACCUMULATE, True)

                    row_scales = None
                    if cutlass.const_expr(mRowScale is not None):
                        scale_begin, scale_valid, _ = self._row_descriptor(
                            mRowTiles, bidy_i, mC.shape[0]
                        )
                        row_scales = _load_row_scales(mRowScale, scale_begin, scale_valid, tCcC)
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
                            row_scales,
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
                        row_scales = None
                        next_row_scales = None
                        if cutlass.const_expr(mRowScale is not None):
                            row_scales = _load_row_scales(mRowScale, row0, valid_cta, tCcC)
                            next_descriptor = cutlass.min(
                                descriptor + gy, bidy_i + (n_tiles - 1) * gy
                            )
                            next_begin, next_valid, _ = self._row_descriptor(
                                mRowTiles, next_descriptor, mC.shape[0]
                            )
                            next_row_scales = _load_row_scales(
                                mRowScale, next_begin, next_valid, tCcC
                            )
                        tCgC = []
                        for oi in cutlass.range_constexpr(len(self.out_specs)):
                            gC = thr_mma_t.partition_C(
                                cute.local_tile(
                                    cute.domain_offset(
                                        (cutlass.Int64(row0), d * self.bn + self.out_specs[oi][0]),
                                        mC,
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
                                                cutlass.Int64(row0_p),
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
                                        cute.domain_offset(
                                            (cutlass.Int64(row0), col_lo + c * self.hold_n), mC
                                        ),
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

                        for _k in cutlass.range(self.k_steps, unroll=self.mainloop_unroll):
                            lookahead_scales = row_scales
                            if cutlass.const_expr(mRowScale is not None):
                                ls0, ls1 = row_scales
                                if _k + 1 == self.k_steps:
                                    ls0, ls1 = next_row_scales
                                lookahead_scales = (ls0, ls1)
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
                                warpgroup.wait_group(1)
                                if cutlass.const_expr(idx == 0):
                                    # ``wait_group(1)`` just retired slab s-1's final group,
                                    # so stage(s-1) is dead.  Hand it back and refill it here
                                    # -- under the shadow of the group committed two lines
                                    # up -- rather than after the old end-of-slab drain.
                                    rolling = read_state.count > 0
                                    if cutlass.const_expr(
                                        self.dedicated_producer and not self.routed
                                    ):
                                        # A tile's last slab was already released after its drain.
                                        rolling = rolling and _k > 0
                                    if rolling:
                                        # Dense reuse paths release raw A right after its
                                        # last shared read (below); B waits for WGMMA retirement.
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
                                        row_scales,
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
                                    # Preparing (kb=1, gi=2) consumed this slab's final raw A
                                    # shared loads; in-flight WGMMA A operands are registers.
                                    # Order the completed generic-proxy reads before the TMA
                                    # (async proxy) may overwrite the stage, then release it.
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
                            warpgroup.wait_group(1)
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
                                        lookahead_scales,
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
                        if cutlass.const_expr(self.dedicated_producer and not self.routed):
                            # Every WGMMA of this tile has retired: hand the last slab back
                            # now so the producers refill it during the epilogue.
                            if cutlass.const_expr(not self.reuse_complex_sources):
                                mainloop_pipeline.consumer_release(rel_state)
                                rel_state.advance()
                            b_pipeline.consumer_release(rel_b)
                            rel_b.advance()
                        for ai in cutlass.range_constexpr(self.num_acc):
                            _unscale_accumulator(acc[ai], row_scales)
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
                            if cutlass.const_expr(not self.routed):
                                for chunk in cutlass.range_constexpr(self.bn // self.epi_n):
                                    epi_ready.producer_acquire(epi_write)
                                    target = epi_thread.partition_C(
                                        sE[(None, None, epi_write.index)]
                                    )
                                    source = cute.make_tensor(
                                        acc[dest].iterator + chunk * (self.epi_n // 2),
                                        cute.make_layout(target.shape),
                                    )
                                    cute.copy(epi_store, source, target)
                                    cute.arch.fence_proxy("async.shared", space="cta")
                                    epi_barrier.arrive_and_wait()
                                    if tidx % cute.arch.THREADS_PER_WARPGROUP == 0:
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

                        if cutlass.const_expr(self.reuse_complex_sources):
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
                                next_row_scales,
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
                                        cute.domain_offset(
                                            (cutlass.Int64(row0_l), col_l + c * self.hold_n), mC
                                        ),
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
                    if cutlass.const_expr(not self.routed):
                        if tidx == 0:
                            epi_ready.producer_tail(epi_write)
                    if cutlass.const_expr(self.dedicated_producer and self.routed):
                        # The original inline producer needs no terminal empty signal.
                        # An independent producer tail must observe the final slab's release.
                        # (Dense tiles release their final slab in each tile epilogue.)
                        warpgroup.wait_group(0)
                        mainloop_pipeline.consumer_release(rel_state)
                        b_pipeline.consumer_release(rel_b)

            if cutlass.const_expr(not self.routed):
                # PDL-launched leaf: do not retire before the preceding leaf's grid has
                # completed and flushed, so stream-ordered work after the last leaf
                # observes all three outputs.  The predecessor has normally finished
                # long before this point, so the wait returns immediately.
                cute.arch.griddepcontrol_wait()

        @cute.jit
        def _offload_complex_store(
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
            read = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer,
                self.epi_stages,
            )
            release = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer,
                self.epi_stages,
            )
            outer = shared.layout
            panels = cute.make_tensor(
                shared.iterator,
                cute.make_layout(
                    (outer.shape[0], 32, self.epi_n // 32, self.epi_stages),
                    stride=(outer.stride[0], 1, self.bm * 32, self.bm * self.epi_n),
                ),
            )
            chunks_per_output = self.bn // self.epi_n
            chunks_per_tile = 2 * chunks_per_output
            for chunk in cutlass.range(tiles * chunks_per_tile, unroll=1):
                ready.consumer_wait(read)
                tile = chunk // chunks_per_tile
                row = (bidy + tile * gy) * self.bm
                output_index = (chunk % chunks_per_tile) // chunks_per_output
                panel = (
                    d * (self.bn // 32)
                    + (chunk % chunks_per_output) * (self.epi_n // 32)
                    + output_index * (self.out_specs[1][0] // 32)
                )
                global_tile = cute.local_tile(
                    cute.domain_offset((cutlass.Int64(row), 0, panel), output),
                    (self.bm, 32, self.epi_n // 32),
                    (0, 0, 0),
                )
                source, target = cpasync.tma_partition(
                    atom,
                    0,
                    cute.make_layout(1),
                    cute.group_modes(panels, 0, 3),
                    cute.group_modes(global_tile, 0, 3),
                )
                cute.copy(atom, source[(None, read.index)], target)
                cute.arch.cp_async_bulk_commit_group()
                # Two slots allow the previous TMA read to retire under this one.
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
        def _produce_b(self, pipe, state, atom, src, dst, d, table, m_base, gy, rows):
            tile = state.count // self.k_steps
            k = state.count % self.k_steps
            _, _, route = self._row_descriptor(table, m_base + tile * gy, rows)
            packed_d = cutlass.Int64(route) * self.num_d + d
            cute.copy(
                atom,
                src[(None, k, packed_d)],
                dst[(None, state.index)],
                tma_bar_ptr=pipe.producer_get_barrier(state),
            )

        @cute.jit
        def _produce_a(self, pipe, state, atom, mA, sA, table, m_base, gy, total_slabs):
            j = state.count
            tile = j // self.k_steps
            k = j - tile * self.k_steps
            row, _, _ = self._row_descriptor(table, m_base + tile * gy, mA.shape[0])
            gA = cute.local_tile(
                cute.domain_offset((cutlass.Int64(row), 0), mA), (self.bm, BK), (None, None)
            )
            dst, src = cpasync.tma_partition(
                atom, 0, cute.make_layout(1), cute.group_modes(sA, 0, 2), cute.group_modes(gA, 0, 2)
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
                # TMA prefetch takes signed 32-bit element coordinates; its
                # descriptor already carries the 64-bit global base address.
                gA_f = cute.local_tile(
                    cute.domain_offset((cutlass.Int32(row_f), 0), mA), (self.bm, BK), (None, None)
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

    class Conv1DxReal:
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
            wide=False,
            packed_b=False,
            kb_major_order=None,
            tma_epilogue=False,
            offload_epilogue=False,
        ):
            self.routed = routed
            self.tma_epilogue = tma_epilogue
            self.offload_epilogue = offload_epilogue
            self.kb_major_order = kb_major_order
            # Real dX with an N256 weight tile (two adjacent destination blocks) consumed
            # as two N128 halves.  The halves share the A slab and its scaled FP16 split;
            # each keeps its own BK32 partial and FP32 total.  The FP32 A fragments of
            # the next stage are loaded one WGMMA group before they are split.
            self.wide = wide
            # Weights arrive hi|lo interleaved per BK32 chunk: one 128-B-row TMA box per
            # set and stage holds both planes (K16 slices 0,1 = hi; 2,3 = lo).
            self.packed_b = packed_b
            # WGMMA / accumulator / output-tile N.
            self.cn = min(bn, PATH)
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
            self.b_slots = stages * num_b * (1 if packed_b else 2)
            self.buffer_align_bytes = 1024

        @cute.jit
        def _row_descriptor(self, table, descriptor: cutlass.Int32, rows: cutlass.Int32):
            row = descriptor * BM
            valid = cutlass.min(cutlass.Int32(BM), rows - row)
            route = cutlass.Int32(0)
            if cutlass.const_expr(self.routed):
                valid = cute.arch.make_warp_uniform(table[(descriptor, 1)])
                row = cutlass.Int32(0)
                if valid > 0:
                    row = cute.arch.make_warp_uniform(table[(descriptor, 0)])
                    route = cute.arch.make_warp_uniform(table[(descriptor, 2)])
            return row, valid, route

        # ------------------------------------------------------------------ host
        @cute.jit
        def __call__(
            self,
            mA: cute.Tensor,
            mBig: cute.Tensor,
            mSml: cute.Tensor,
            mC: cute.Tensor,
            mRowTiles: cute.Tensor,
            grid_y_cap: cutlass.Int32,
            stream: cuda.CUstream,
            mRowScale=None,
        ):
            tiled_mma = sm90_utils.make_trivial_tiled_mma(
                cutlass.Float16,
                cutlass.Float16,
                OperandMajorMode.K,
                OperandMajorMode.K,
                cutlass.Float32,
                (NUM_WG, 1, 1),
                (64, self.cn),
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
                (NUM_WG, 1, 1),
                (64, self.hold_n),
                warpgroup.OperandSource.RMEM,
            )

            a_atom = warpgroup.make_smem_layout_atom(
                warpgroup.SmemLayoutAtomKind.K_SW128, cutlass.Float32
            )
            a_smem_layout_staged = cute.tile_to_shape(
                a_atom, (BM, BK, self.a_slots), order=(0, 1, 2)
            )
            b_atom = warpgroup.make_smem_layout_atom(
                warpgroup.SmemLayoutAtomKind.K_SW128
                if self.packed_b
                else warpgroup.SmemLayoutAtomKind.K_SW64,
                cutlass.Float16,
            )
            b_bk = 2 * BK if self.packed_b else BK
            b_smem_layout_staged = cute.tile_to_shape(
                b_atom, (self.bn, b_bk, self.b_slots), order=(0, 1, 2)
            )

            a_smem_layout = cute.slice_(a_smem_layout_staged, (None, None, 0))
            b_smem_layout = cute.slice_(b_smem_layout_staged, (None, None, 0))

            op = cpasync.CopyBulkTensorTileG2SOp()
            tma_atom_a, tma_tensor_a = cpasync.make_tiled_tma_atom(op, mA, a_smem_layout, (BM, BK))
            tma_atom_big, tma_tensor_big = cpasync.make_tiled_tma_atom(
                op, mBig, b_smem_layout, (self.bn, b_bk)
            )
            tma_atom_sml, tma_tensor_sml = cpasync.make_tiled_tma_atom(
                op, mSml, b_smem_layout, (self.bn, b_bk)
            )

            # One N128 output stage is reused by the real leaf's two halves.
            # Keep the original global pointer separate from the coordinate tensor.
            epi_n = 64 if self.offload_epilogue else self.cn
            epi_stages = 2 if self.offload_epilogue else 1
            epi_layout = sm90_utils.make_smem_layout_epi(
                cutlass.Float32,
                LayoutEnum.ROW_MAJOR,
                (BM, epi_n),
                epi_stages,
            )
            tma_atom_c = None
            tma_tensor_c = mC
            if cutlass.const_expr(self.tma_epilogue and not self.routed):
                # The original SW128 output buffer is N32-fastest, M-next,
                # then four N32 panels. A rank-three descriptor covers all panels.
                e_outer = epi_layout.outer
                epi_tma_layout = cute.make_composed_layout(
                    epi_layout.inner,
                    0,
                    cute.make_layout(
                        (e_outer.shape[0], 32, epi_n // 32),
                        stride=(e_outer.stride[0], 1, BM * 32),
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
                    (BM, 32, epi_n // 32),
                )

            @cute.struct
            class SharedStorage:
                mainloop_pipeline_array_ptr: cute.struct.MemRange[cutlass.Int64, self.stages * 2]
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
            descriptor_count = cute.ceil_div(mA.shape[0], BM)
            if cutlass.const_expr(self.routed):
                descriptor_count = mRowTiles.shape[0]
            gy = cutlass.min(descriptor_count, grid_y_cap)

            self.kernel(
                tma_atom_a,
                tma_tensor_a,
                tma_atom_big,
                tma_tensor_big,
                tma_atom_sml,
                tma_tensor_sml,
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
                block=[THREADS + (128 if self.dedicated_producer else 0), 1, 1],
                min_blocks_per_mp=1 if self.dedicated_producer else 0,
                stream=stream,
            )
            return  # noqa: PLR1711 - explicit CuTe JIT host boundary

        # ---------------------------------------------------------------- device
        @cute.kernel
        def kernel(
            self,
            tma_atom_a: cute.CopyAtom,
            mA: cute.Tensor,
            tma_atom_big: cute.CopyAtom,
            mBig: cute.Tensor,
            tma_atom_sml: cute.CopyAtom,
            mSml: cute.Tensor,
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
            mRowScale,
        ):
            cute.arch.griddepcontrol_launch_dependents()
            warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
            bidx, bidy, _ = cute.arch.block_idx()
            tidx, _, _ = cute.arch.thread_idx()

            d = cutlass.Int32(bidx) * self.d_mult
            bidy_i = cutlass.Int32(bidy)
            active_count = cute.ceil_div(mC.shape[0], BM)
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
                    cpasync.prefetch_descriptor(tma_atom_big)
                    cpasync.prefetch_descriptor(tma_atom_sml)

                # ---- smem ------------------------------------------------------
                a_smem_layout = cute.slice_(a_smem_layout_staged, (None, None, 0))
                b_smem_layout = cute.slice_(b_smem_layout_staged, (None, None, 0))
                tma_copy_bytes = self.num_a * cute.size_in_bytes(cutlass.Float32, a_smem_layout) + (
                    self.num_b * (1 if self.packed_b else 2)
                ) * cute.size_in_bytes(cutlass.Float16, b_smem_layout)

                smem = SmemAllocator()
                storage = smem.allocate(self.shared_storage)
                if cutlass.const_expr(self.tma_epilogue and not self.routed):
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
                    # Size the consumer group in signaling lanes (one per warp,
                    # no cluster) and leave multicast signaling off.
                    consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, THREADS // 32),
                    tx_count=tma_copy_bytes,
                    cta_layout_vmnk=cute.make_layout((1, 1, 1, 1)),
                )

                sA = storage.sA.get_tensor(
                    a_smem_layout_staged.outer, swizzle=a_smem_layout_staged.inner
                )
                sB = storage.sB.get_tensor(
                    b_smem_layout_staged.outer, swizzle=b_smem_layout_staged.inner
                )

                if cutlass.const_expr(self.offload_epilogue and not self.routed):
                    epi_ready = pipeline.PipelineAsync.create(
                        barrier_storage=storage.epilogue_ready.data_ptr(),
                        num_stages=2,
                        producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
                        consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
                    )

                # ---- gmem views -------------------------------------------------
                # A is rebased per descriptor in _produce.  Route starts can be
                # unaligned to BM128, so a single tensor-wide tile index is incorrect.
                b_bk = 2 * BK if self.packed_b else BK
                gBig = cute.local_tile(mBig, (self.bn, b_bk), (None, None))
                gSml = cute.local_tile(mSml, (self.bn, b_bk), (None, None))

                cta_layout_1 = cute.make_layout(1)
                tBsB, tBgBig = cpasync.tma_partition(
                    tma_atom_big,
                    0,
                    cta_layout_1,
                    cute.group_modes(sB, 0, 2),
                    cute.group_modes(gBig, 0, 2),
                )
                _tBsB2, tBgSml = cpasync.tma_partition(
                    tma_atom_sml,
                    0,
                    cta_layout_1,
                    cute.group_modes(sB, 0, 2),
                    cute.group_modes(gSml, 0, 2),
                )

                # Pipeline creation above initializes all barriers before role divergence.
                producer_wg = False
                if cutlass.const_expr(self.dedicated_producer):
                    producer_wg = warp_idx < 4
                    if producer_wg:
                        cute.arch.setmaxregister_decrease(24)
                        if warp_idx == 0:
                            load_state = pipeline.make_pipeline_state(
                                pipeline.PipelineUserType.Producer, self.stages
                            )
                            for _slab in cutlass.range(total_slabs, unroll=1):
                                mainloop_pipeline.producer_acquire(load_state)
                                self._produce(
                                    mainloop_pipeline,
                                    load_state,
                                    tma_atom_a,
                                    mA,
                                    sA,
                                    tma_atom_big,
                                    tBgBig,
                                    tma_atom_sml,
                                    tBgSml,
                                    tBsB,
                                    d,
                                    mRowTiles,
                                    bidy_i,
                                    gy,
                                )
                                mainloop_pipeline.producer_commit(load_state)
                                load_state.advance()
                            mainloop_pipeline.producer_tail(load_state)
                        if cutlass.const_expr(self.offload_epilogue and not self.routed):
                            if warp_idx == 1:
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
                        cute.arch.setmaxregister_increase(240)
                        tidx = tidx - 128  # Preserve the original two-consumer fragment ownership.
                    # ---- mma partitions ---------------------------------------------
                    warp_group_idx = cute.arch.make_warp_uniform(
                        tidx // cute.arch.THREADS_PER_WARPGROUP
                    )
                    wg_thread_layout = cute.make_layout(
                        NUM_WG, stride=cute.arch.THREADS_PER_WARPGROUP
                    )
                    thr_mma_b = tiled_mma.get_slice(wg_thread_layout(warp_group_idx))
                    # Reorder independent rows inside each eight-row group.
                    # A is consumed in this order; C is stored with the same map.
                    # Column ownership and the atom's register value order are unchanged.
                    mma_tidx = tidx
                    if cutlass.const_expr(not self.routed):
                        mma_tidx = (tidx & ~20) | ((tidx & 4) << 2) | ((tidx & 16) >> 2)
                    thr_mma_t = tiled_mma.get_slice(mma_tidx)

                    tCsB = thr_mma_b.partition_B(sB)  # (MMA,MMA_N,MMA_K,SLOT)
                    tCrB = tiled_mma.make_fragment_B(tCsB)
                    tCsA = thr_mma_t.partition_A(sA)  # (MMA,MMA_M,MMA_K,SLOT) f32
                    if cutlass.const_expr(self.wide):
                        # One N128 B fragment view per half of the 256-row weight tile.
                        tCrB_w = []
                        for h in cutlass.range_constexpr(2):
                            sB_w = cute.local_tile(
                                sB, (PATH, 2 * BK if self.packed_b else BK), (h, 0, None)
                            )
                            tCrB_w.append(tiled_mma.make_fragment_B(thr_mma_b.partition_B(sB_w)))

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
                    a_seq = tuple(
                        (kb, gi) for gi in range(len(self.groups)) for kb in range(KB_PER_STEP)
                    )
                    if cutlass.const_expr(self.kb_major_order is not None):
                        a_seq = tuple(
                            (kb, gi) for kb in range(KB_PER_STEP) for gi in self.kb_major_order
                        )
                    n_steps = len(a_seq)

                    # ---- output templates ---------------------------------------------
                    # The C tile origin moves with the m-tile, so the destination tensors
                    # are rebuilt inside the persistent loop; only the thread-invariant
                    # pieces (accumulators, the predication coordinate tile and the store
                    # atom) are hoisted here.
                    cC = cute.make_identity_tensor((BM, self.cn))
                    tCcC = thr_mma_t.partition_C(cC)
                    if cutlass.const_expr(self.offload_epilogue and not self.routed):
                        epi_write = pipeline.make_pipeline_state(
                            pipeline.PipelineUserType.Producer, 2
                        )
                        epi_store = cute.make_copy_atom(
                            cute.nvgpu.CopyUniversalOp(),
                            cutlass.Float32,
                            num_bits_per_copy=64,
                        )
                        epi_barrier = pipeline.NamedBarrier(barrier_id=1, num_threads=THREADS)
                    else:
                        if cutlass.const_expr(self.tma_epilogue and not self.routed):
                            tEsE = thr_mma_t.partition_C(sE[(None, None, 0)])
                            epi_store = cute.make_copy_atom(
                                cute.nvgpu.CopyUniversalOp(),
                                cutlass.Float32,
                                num_bits_per_copy=64,
                            )
                            epi_barrier = pipeline.NamedBarrier(
                                barrier_id=1,
                                num_threads=THREADS,
                            )
                            epi_pipe = pipeline.PipelineTmaStore.create(
                                num_stages=1,
                                producer_group=pipeline.CooperativeGroup(
                                    pipeline.Agent.Thread,
                                    THREADS,
                                ),
                            )
                    acc = [
                        cute.make_rmem_tensor(tCcC.shape, cutlass.Float32)
                        for _ in range(self.num_acc)
                    ]
                    if cutlass.const_expr(self.partial_sum):
                        # N128: 64 partial + 64 total FP32 registers per thread.
                        if cutlass.const_expr(self.num_acc == 1 or self.wide):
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
                    NN_C = self.cn // 8

                    if cutlass.const_expr(self.hold_chunks > 0):
                        thr_mma_h = tiled_mma_h.get_slice(mma_tidx)
                        tHcH = thr_mma_h.partition_C(cute.make_identity_tensor((BM, self.hold_n)))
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
                                    tma_atom_big,
                                    tBgBig,
                                    tma_atom_sml,
                                    tBgSml,
                                    tBsB,
                                    d,
                                    mRowTiles,
                                    bidy_i,
                                    gy,
                                )
                                mainloop_pipeline.producer_commit(producer_state)
                                producer_state.advance()

                    tiled_mma.set(warpgroup.Field.ACCUMULATE, True)

                    row_scales = None
                    if cutlass.const_expr(mRowScale is not None):
                        scale_begin, scale_valid, _ = self._row_descriptor(
                            mRowTiles, bidy_i, mC.shape[0]
                        )
                        row_scales = _load_row_scales(mRowScale, scale_begin, scale_valid, tCcC)
                    # Prime the A-fragment pipeline with slab 0's first split; every later
                    # split is issued one (kb, group) step ahead from inside the mainloop.
                    mainloop_pipeline.consumer_wait(wait_state)
                    pkb, pgi = a_seq[0]
                    prf = rA[0]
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
                    if cutlass.const_expr(self.wide):
                        raw0 = cute.make_rmem_tensor(a_tmpl.shape, cutlass.Float32)
                        raw1 = cute.make_rmem_tensor(a_tmpl.shape, cutlass.Float32)
                        raw1.store(tCsA[(None, None, 1, wait_state.index * self.num_a)].load())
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
                        row_scales = None
                        next_row_scales = None
                        if cutlass.const_expr(mRowScale is not None):
                            row_scales = _load_row_scales(mRowScale, row0, valid_cta, tCcC)
                            next_descriptor = cutlass.min(
                                descriptor + gy, bidy_i + (n_tiles - 1) * gy
                            )
                            next_begin, next_valid, _ = self._row_descriptor(
                                mRowTiles, next_descriptor, mC.shape[0]
                            )
                            next_row_scales = _load_row_scales(
                                mRowScale, next_begin, next_valid, tCcC
                            )
                        tCgC = []
                        for oi in cutlass.range_constexpr(len(self.out_specs)):
                            gC = thr_mma_t.partition_C(
                                cute.local_tile(
                                    cute.domain_offset(
                                        (cutlass.Int64(row0), d * self.bn + self.out_specs[oi][0]),
                                        mC,
                                    ),
                                    (BM, self.cn),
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
                                                cutlass.Int64(row0_p),
                                                col_lo + self.bn // 2 + c * self.hold_n,
                                            ),
                                            mC,
                                        ),
                                        (BM, self.hold_n),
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
                                        cute.domain_offset(
                                            (cutlass.Int64(row0), col_lo + c * self.hold_n), mC
                                        ),
                                        (BM, self.hold_n),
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

                        for ai in cutlass.range_constexpr(self.num_acc):
                            acc[ai].fill(0.0)

                        if cutlass.const_expr(self.partial_sum):
                            if cutlass.const_expr(self.num_acc == 1 or self.wide):
                                partial.fill(0.0)
                            else:
                                for ai in cutlass.range_constexpr(self.num_acc):
                                    partials[ai].fill(0.0)

                        if cutlass.const_expr(self.wide):
                            # Per k-step and per N128 half: kb0 and kb1 groups into the BK32 partial, drain,
                            # add the partial to that half's FP32 total.  Both halves use the same A split.
                            for _k in cutlass.range(self.k_steps, unroll=1):
                                lookahead_scales = row_scales
                                if cutlass.const_expr(mRowScale is not None):
                                    ls0, ls1 = row_scales
                                    if _k + 1 == self.k_steps:
                                        ls0, ls1 = next_row_scales
                                    lookahead_scales = (ls0, ls1)
                                stage = read_state.index
                                slot = stage * self.num_b * 2
                                for h in cutlass.range_constexpr(2):
                                    warpgroup.fence()
                                    if cutlass.const_expr(self.packed_b):
                                        b0 = tCrB_w[h][(None, None, 0, stage * self.num_b)]
                                        b1 = tCrB_w[h][
                                            (None, None, KB_PER_STEP + 0, stage * self.num_b)
                                        ]
                                    else:
                                        b0 = tCrB_w[h][(None, None, 0, slot + 0)]
                                        b1 = tCrB_w[h][(None, None, 0, slot + 1)]
                                    tiled_mma.set(warpgroup.Field.ACCUMULATE, False)
                                    cute.gemm(tiled_mma, partial, rA[0][1], b0, partial)
                                    tiled_mma.set(warpgroup.Field.ACCUMULATE, True)
                                    cute.gemm(tiled_mma, partial, rA[0][0], b1, partial)
                                    cute.gemm(tiled_mma, partial, rA[0][0], b0, partial)
                                    warpgroup.commit_group()
                                    if cutlass.const_expr(h == 0):
                                        # The previous k-step drained: its stage and rA[1] are free.
                                        # (Dense tiles hand back their last stage before the epilogue.)
                                        if cutlass.const_expr(
                                            self.dedicated_producer and not self.routed
                                        ):
                                            if read_state.count > 0 and _k > 0:
                                                mainloop_pipeline.consumer_release(rel_state)
                                                rel_state.advance()
                                        else:
                                            if read_state.count > 0:
                                                mainloop_pipeline.consumer_release(rel_state)
                                                rel_state.advance()
                                        if cutlass.const_expr(not self.dedicated_producer):
                                            if (
                                                read_state.count > 0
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
                                                    tma_atom_big,
                                                    tBgBig,
                                                    tma_atom_sml,
                                                    tBgSml,
                                                    tBsB,
                                                    d,
                                                    mRowTiles,
                                                    bidy_i,
                                                    gy,
                                                )
                                                mainloop_pipeline.producer_commit(producer_state)
                                                producer_state.advance()
                                        nvals = _scale_a_values(raw1.load(), row_scales)
                                        a0v = nvals.to(cutlass.Float16)
                                        r1v = nvals - a0v.to(cutlass.Float32)
                                        a1v = r1v.to(cutlass.Float16)
                                        rA[1][0].store(a0v)
                                        rA[1][1].store(a1v)
                                    warpgroup.fence()
                                    if cutlass.const_expr(self.packed_b):
                                        b0 = tCrB_w[h][(None, None, 1, stage * self.num_b)]
                                        b1 = tCrB_w[h][
                                            (None, None, KB_PER_STEP + 1, stage * self.num_b)
                                        ]
                                    else:
                                        b0 = tCrB_w[h][(None, None, 1, slot + 0)]
                                        b1 = tCrB_w[h][(None, None, 1, slot + 1)]
                                    cute.gemm(tiled_mma, partial, rA[1][1], b0, partial)
                                    cute.gemm(tiled_mma, partial, rA[1][0], b1, partial)
                                    cute.gemm(tiled_mma, partial, rA[1][0], b0, partial)
                                    warpgroup.commit_group()
                                    if cutlass.const_expr(h == 1):
                                        if read_state.count + 1 < total_slabs:
                                            mainloop_pipeline.consumer_wait(wait_state)
                                        raw0.store(
                                            tCsA[
                                                (None, None, 0, wait_state.index * self.num_a)
                                            ].load()
                                        )
                                        raw1.store(
                                            tCsA[
                                                (None, None, 1, wait_state.index * self.num_a)
                                            ].load()
                                        )
                                        # Retire this half's kb0 group (the last reader of rA[0]) and
                                        # split the next slab's kb0 under the still-running kb1 group,
                                        # off the drain -> next-k-step critical path.
                                        warpgroup.wait_group(1)
                                        nvals = _scale_a_values(raw0.load(), lookahead_scales)
                                        a0v = nvals.to(cutlass.Float16)
                                        r1v = nvals - a0v.to(cutlass.Float32)
                                        a1v = r1v.to(cutlass.Float16)
                                        rA[0][0].store(a0v)
                                        rA[0][1].store(a1v)
                                    warpgroup.wait_group(0)
                                    for i in cutlass.range_constexpr(cute.size(partial)):
                                        acc[h][i] = cute.math.add(
                                            acc[h][i],
                                            partial[i],
                                            rounding=cute.math.RoundingMode.NEAREST_EVEN,
                                            ftz=False,
                                        )
                                if read_state.count + 1 < total_slabs:
                                    wait_state.advance()
                                read_state.advance()
                        else:
                            for _k in cutlass.range(self.k_steps, unroll=1):
                                lookahead_scales = row_scales
                                if cutlass.const_expr(mRowScale is not None):
                                    ls0, ls1 = row_scales
                                    if _k + 1 == self.k_steps:
                                        ls0, ls1 = next_row_scales
                                    lookahead_scales = (ls0, ls1)
                                stage = read_state.index
                                held = {}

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
                                        if cutlass.const_expr(self.packed_b):
                                            pslot = stage * self.num_b + bset
                                            b0 = tCrB[(None, None, kb, pslot)]
                                            b1 = tCrB[(None, None, KB_PER_STEP + kb, pslot)]
                                        else:
                                            slot = (stage * self.num_b + bset) * 2
                                            b0 = tCrB[(None, None, kb, slot + 0)]
                                            b1 = tCrB[(None, None, kb, slot + 1)]
                                        ac = acc[acc_idx]
                                        if cutlass.const_expr(self.partial_sum):
                                            if cutlass.const_expr(self.num_acc == 1):
                                                ac = partial
                                            else:
                                                ac = partials[acc_idx]
                                        # documented three-product order, least significant first
                                        cute.gemm(tiled_mma, ac, rf[1], b0, ac)
                                        cute.gemm(tiled_mma, ac, rf[0], b1, ac)
                                        cute.gemm(tiled_mma, ac, rf[0], b0, ac)
                                    warpgroup.commit_group()
                                    warpgroup.wait_group(1)
                                    if cutlass.const_expr(idx == 0):
                                        # ``wait_group(1)`` just retired slab s-1's final group,
                                        # so stage(s-1) is dead.  Hand it back and refill it here
                                        # -- under the shadow of the group committed two lines
                                        # up -- rather than after the old end-of-slab drain.
                                        rolling = read_state.count > 0
                                        if rolling:
                                            mainloop_pipeline.consumer_release(rel_state)
                                            rel_state.advance()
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
                                                    tma_atom_big,
                                                    tBgBig,
                                                    tma_atom_sml,
                                                    tBgSml,
                                                    tBsB,
                                                    d,
                                                    mRowTiles,
                                                    bidy_i,
                                                    gy,
                                                )
                                                mainloop_pipeline.producer_commit(producer_state)
                                                producer_state.advance()
                                    nkb, ngi = a_seq[idx + 1]
                                    nrf = rA[(idx + 1) % 2]
                                    if cutlass.const_expr(self.kb_major_order is not None):
                                        nvals = self._combo_src(tCsA, ngi, nkb, stage, held)
                                    else:
                                        nvals = None
                                        for ai, sign in self.groups[ngi][0]:
                                            v = tCsA[
                                                (None, None, nkb, stage * self.num_a + ai)
                                            ].load()
                                            if sign < 0:
                                                v = -v
                                            nvals = v if nvals is None else nvals + v
                                    nvals = _scale_a_values(nvals, row_scales)
                                    a0v = nvals.to(cutlass.Float16)
                                    r1v = nvals - a0v.to(cutlass.Float32)
                                    a1v = r1v.to(cutlass.Float16)
                                    nrf[0].store(a0v)
                                    nrf[1].store(a1v)

                                # Last step of the k-step: the look-ahead crosses the slab
                                # boundary, so the next slab's arrival is consumed and its
                                # first split issued *before* the tail drain below.  n_steps
                                # is even, so rA[0] is the right buffer and the last group
                                # (which owns rA[1]) is still free to run.
                                kb, gi = a_seq[n_steps - 1]
                                rf = rA[(n_steps - 1) % 2]
                                warpgroup.fence()
                                for bset, acc_idx in self.groups[gi][1]:
                                    if cutlass.const_expr(self.packed_b):
                                        pslot = stage * self.num_b + bset
                                        b0 = tCrB[(None, None, kb, pslot)]
                                        b1 = tCrB[(None, None, KB_PER_STEP + kb, pslot)]
                                    else:
                                        slot = (stage * self.num_b + bset) * 2
                                        b0 = tCrB[(None, None, kb, slot + 0)]
                                        b1 = tCrB[(None, None, kb, slot + 1)]
                                    ac = acc[acc_idx]
                                    if cutlass.const_expr(self.partial_sum):
                                        if cutlass.const_expr(self.num_acc == 1):
                                            ac = partial
                                        else:
                                            ac = partials[acc_idx]
                                    # documented three-product order, least significant first
                                    cute.gemm(tiled_mma, ac, rf[1], b0, ac)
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
                                                if valid_p == BM:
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
                                warpgroup.wait_group(1)
                                # Only the arrival is conditional.  On the final slab of the
                                # walk there is no successor to wait for, so the split below
                                # simply re-reads the stage buffer that ``wait_state`` still
                                # points at (stale but quiescent -- the producer has stopped) and
                                # its result is dropped: no branch has to carry a value out.
                                if read_state.count + 1 < total_slabs:
                                    mainloop_pipeline.consumer_wait(wait_state)
                                nkb, ngi = a_seq[0]
                                nrf = rA[0]
                                nvals = None
                                for ai, sign in self.groups[ngi][0]:
                                    v = tCsA[
                                        (None, None, nkb, wait_state.index * self.num_a + ai)
                                    ].load()
                                    if sign < 0:
                                        v = -v
                                    nvals = v if nvals is None else nvals + v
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
                                            for i in cutlass.range_constexpr(
                                                cute.size(partials[ai])
                                            ):
                                                acc[ai][i] = cute.math.add(
                                                    acc[ai][i],
                                                    partials[ai][i],
                                                    rounding=cute.math.RoundingMode.NEAREST_EVEN,
                                                    ftz=False,
                                                )
                                            partials[ai].fill(0.0)
                                # Keep the original delayed shared-stage release.
                                read_state.advance()

                        # ---- epilogue -------------------------------------------------------
                        # The mainloop no longer drains per slab, so the accumulators are
                        # only settled here -- once per m-tile instead of once per k-step.
                        warpgroup.wait_group(0)
                        if cutlass.const_expr(
                            self.wide and self.dedicated_producer and not self.routed
                        ):
                            # Every WGMMA of this tile has retired: hand the last stage back
                            # now so the producer refills it during the epilogue.
                            mainloop_pipeline.consumer_release(rel_state)
                            rel_state.advance()
                        for ai in cutlass.range_constexpr(self.num_acc):
                            _unscale_accumulator(acc[ai], row_scales)
                        if cutlass.const_expr(self.hold_chunks > 0):
                            # Low half out now, high half parked in ``hold``.  Staging the
                            # low half through the same registers keeps the live set at
                            # 128 (acc) + hold_n/2 * hold_chunks (hold) instead of 192.
                            dest0 = self.out_specs[0][1]
                            for c in cutlass.range_constexpr(self.hold_chunks):
                                for i in cutlass.range_constexpr(hsz):
                                    hold[c][i] = acc[dest0][i + 4 * c * hn8]
                                if valid_cta == BM:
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
                            if cutlass.const_expr(self.offload_epilogue and not self.routed):
                                for chunk in cutlass.range_constexpr(2):
                                    epi_ready.producer_acquire(epi_write)
                                    epi_thread = tiled_mma_h.get_slice(mma_tidx)
                                    target = epi_thread.partition_C(
                                        sE[(None, None, epi_write.index)]
                                    )
                                    source = cute.make_tensor(
                                        acc[dest].iterator + chunk * 32,
                                        cute.make_layout(target.shape),
                                    )
                                    cute.copy(epi_store, source, target)
                                    cute.arch.fence_proxy("async.shared", space="cta")
                                    epi_barrier.arrive_and_wait()
                                    if tidx == 0:
                                        epi_ready.producer_commit(epi_write)
                                    epi_write.advance()
                            elif cutlass.const_expr(self.tma_epilogue and not self.routed):
                                if warp_idx == 0:
                                    epi_pipe.producer_acquire()
                                epi_barrier.arrive_and_wait()
                                cute.copy(epi_store, acc[dest], tEsE)
                                cute.arch.fence_proxy("async.shared", space="cta")
                                epi_barrier.arrive_and_wait()
                                panel_epi = (d * self.bn + self.out_specs[oi][0]) // 32
                                e_outer = sE.layout
                                sE_panels = cute.make_tensor(
                                    sE.iterator,
                                    cute.make_layout(
                                        (e_outer.shape[0], 32, self.cn // 32, 1),
                                        stride=(e_outer.stride[0], 1, BM * 32, BM * self.cn),
                                    ),
                                )
                                gE = cute.local_tile(
                                    cute.domain_offset(
                                        (cutlass.Int64(row0), 0, panel_epi), tma_tensor_c
                                    ),
                                    (BM, 32, self.cn // 32),
                                    (0, 0, 0),
                                )
                                tEs, tEg = cpasync.tma_partition(
                                    tma_atom_c,
                                    0,
                                    cute.make_layout(1),
                                    cute.group_modes(sE_panels, 0, 3),
                                    cute.group_modes(gE, 0, 3),
                                )
                                if warp_idx == 0:
                                    cute.copy(tma_atom_c, tEs[(None, 0)], tEg)
                                    epi_pipe.producer_commit()
                            elif valid_cta == BM:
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
                                        cute.domain_offset(
                                            (cutlass.Int64(row0_l), col_l + c * self.hold_n), mC
                                        ),
                                        (BM, self.hold_n),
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
                                if valid_l == BM:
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
                    if cutlass.const_expr(self.offload_epilogue and not self.routed):
                        if tidx == 0:
                            epi_ready.producer_tail(epi_write)
                    elif cutlass.const_expr(self.tma_epilogue and not self.routed):
                        if warp_idx == 0:
                            epi_pipe.producer_tail()
                    if cutlass.const_expr(
                        self.dedicated_producer and not (self.wide and not self.routed)
                    ):
                        # The original inline producer needs no terminal empty signal.
                        # An independent producer tail must observe the final slab's release.
                        warpgroup.wait_group(0)
                        mainloop_pipeline.consumer_release(rel_state)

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
            read = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 2)
            release = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 2)
            outer = shared.layout
            panels = cute.make_tensor(
                shared.iterator,
                cute.make_layout(
                    (outer.shape[0], 32, 2, 2),
                    stride=(outer.stride[0], 1, BM * 32, BM * 64),
                ),
            )
            for chunk in cutlass.range(tiles * 4, unroll=1):
                ready.consumer_wait(read)
                tile = chunk // 4
                row = (bidy + tile * gy) * BM
                panel = d * 8 + (chunk % 4) * 2
                global_tile = cute.local_tile(
                    cute.domain_offset((cutlass.Int64(row), 0, panel), output),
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
                cute.copy(atom, source[(None, read.index)], target)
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

        def _combo_src(self, tCsA, gi, kb, stage, held):
            """FP32 source of one split, reusing this slab's already-loaded fragments.

            Plain trace-time helper.  ``held`` maps (kb, a_slot) to a loaded fragment
            and (kb, "sum") to the two-slot sum formed in combo order.
            """
            combo = self.groups[gi][0]
            reuse = self.kb_major_order is not None
            if len(combo) > 1:
                if reuse and (kb, "sum") in held:
                    return held.pop((kb, "sum"))
                nvals = None
                for ai, sign in combo:
                    v = (
                        held.pop((kb, ai))
                        if (reuse and (kb, ai) in held)
                        else (tCsA[(None, None, kb, stage * self.num_a + ai)].load())
                    )
                    if sign < 0:
                        v = -v
                    nvals = v if nvals is None else nvals + v
                return nvals
            ai, sign = combo[0]
            v = tCsA[(None, None, kb, stage * self.num_a + ai)].load()
            if reuse:
                held[(kb, ai)] = v
                sums = [c for c, _ in self.groups if len(c) > 1]
                if sums and all((kb, oa) in held for oa, _ in sums[0]):
                    total = None
                    for oa, osign in sums[0]:
                        w = held.pop((kb, oa))
                        if osign < 0:
                            w = -w
                        total = w if total is None else total + w
                    held[(kb, "sum")] = total
            if sign < 0:
                v = -v
            return v

        @cute.jit
        def _produce(
            self,
            mainloop_pipeline,
            producer_state,
            tma_atom_a,
            mA,
            sA,
            tma_atom_big,
            tBgBig,
            tma_atom_sml,
            tBgSml,
            tBsB,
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
            row_begin, _, route = self._row_descriptor(mRowTiles, m_p, mA.shape[0])
            # Weight tiles are indexed in native self.bn rows.  N256 therefore
            # consumes two adjacent packed 128-row blocks per tile.
            route_off = cutlass.Int64(route) * (PACKED_BLOCKS // self.blk_div)
            if cutlass.const_expr(self.bn < PATH):
                # Canonical packs remain128 rows; each N64 tile owns one half.
                route_off = cutlass.Int64(route) * PACKED_BLOCKS * (PATH // self.bn)
            s = k_p // (PATH // BK)
            kk = k_p % (PATH // BK)
            bar = mainloop_pipeline.producer_get_barrier(producer_state)

            # Rebase by the exact route row.  Heterogeneous route starts are not
            # necessarily BM-aligned, and floor-dividing would cross boundaries.
            mA_e = cute.domain_offset((cutlass.Int64(row_begin), 0), mA)
            gA = cute.local_tile(mA_e, (BM, BK), (None, None))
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
            for si in cutlass.range_constexpr(self.num_b):
                blk = self.base[si] + self.stride_s[si] * s + d + route_off
                if cutlass.const_expr(self.bn < PATH):
                    blk = (
                        (self.base[si] + self.stride_s[si] * s) * (PATH // self.bn) + d + route_off
                    )
                if cutlass.const_expr(self.packed_b):
                    cute.copy(
                        tma_atom_big,
                        tBgBig[(None, blk, kk)],
                        tBsB[(None, stage * self.num_b + si)],
                        tma_bar_ptr=bar,
                    )
                else:
                    slot = (stage * self.num_b + si) * 2
                    cute.copy(
                        tma_atom_big,
                        tBgBig[(None, blk, kk)],
                        tBsB[(None, slot + 0)],
                        tma_bar_ptr=bar,
                    )
                    cute.copy(
                        tma_atom_sml,
                        tBgSml[(None, blk, kk)],
                        tBsB[(None, slot + 1)],
                        tma_bar_ptr=bar,
                    )

    _REAL_GROUPS_N256 = ((((0, 1),), ((0, 0),)),)
    _CPLX_GROUPS = (
        (((0, 1), (1, 1)), ((0, 0),)),  # split(real + imag) -> t0 -> acc0
        (((1, 1),), ((2, 2),)),  # split(imag)        -> t2 -> acc2
        (((0, 1),), ((1, 1),)),  # split(real)        -> t1 -> acc1
    )
    # out_specs: (column delta, accumulator reused for the result, (term, sign)...)

    def _cplx_out(delta):
        return ((0, 2, ((0, 1), (2, 1))), (delta, 1, ((0, 1), (1, -1))))

    LEAF0 = Conv1DxReal(
        num_a=1,
        num_b=1,
        s_count=5,
        base=(0,),
        stride_s=(3,),
        groups=_REAL_GROUPS_N256,
        num_d=3,
        d_mult=1,
        num_acc=2,
        out_specs=((0, 0, ((0, 1),)), (PATH, 1, ((1, 1),))),
        stages=3,
        hold_chunks=0,
        bn=256,
        partial_sum=True,
        wide=True,
        packed_b=True,
        tma_epilogue=True,
        offload_epilogue=True,
        dedicated_producer=True,
    )
    LEAF1 = Conv1DxComplexPrefetch(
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
    LEAF2 = Conv1DxLeaf(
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
    )

    LEAF2W = Conv1DxComplexPrefetch(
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


def _complex_weight_views(storage: torch.Tensor, route_count: int):
    """View both complex route banks without copying or observing device data."""
    sizes = (route_count * 24 * 128 * 128 * 2, route_count * 6 * 128 * 128 * 2)
    if storage.ndim != 1 or storage.numel() != sum(sizes):
        raise ValueError("native complex Conv1 weights have an incomplete route bank")
    first, second = storage.split(sizes)
    return (
        first.view(route_count * 4, 8, 3, 128, 64).permute(3, 4, 2, 1, 0),
        second.view(route_count * 2, 4, 3, 128, 64).permute(3, 4, 2, 1, 0),
    )


# Canonical route banks remain prefixes. Dense packs follow them, preserving
# the native two-storage prepared-weight ABI and routed FP16x3 schedule.
_CANONICAL_REAL_ROWS = 60 * 128
_CANONICAL_COMPLEX_ELEMENTS = 30 * 128 * 128 * 2
_DENSE_COMPLEX_SHAPES = ((4, 8, 3, 128, 64), (2, 4, 3, 128, 64), (4, 4, 3, 64, 64))
_DENSE_COMPLEX_ELEMENTS = (786432, 196608, 196608, 983040)
_EXTENDED_COMPLEX_ELEMENTS = _CANONICAL_COMPLEX_ELEMENTS + sum(_DENSE_COMPLEX_ELEMENTS)


def _append_dense_weight_packs(paired_real, complex_storage, weight_big, weight_small):
    """Cold setup only; copy exact FP16 bits into two owning allocations."""
    packed = _dense_backward.prepare_dense_weights(weight_big, weight_small)
    dense_real = torch.cat((paired_real, packed[0]), dim=0)
    dense_complex = [t.permute(4, 3, 2, 0, 1).reshape(-1) for t in packed[1:4]]
    fused = packed[4].permute(3, 2, 0, 1).reshape(-1)
    return dense_real, torch.cat((complex_storage, *dense_complex, fused))


def _dense_weight_views(real_storage, complex_storage):
    """Metadata-only views of immutable dense packs; no warm data movement."""
    real = real_storage[_CANONICAL_REAL_ROWS:]
    banks = complex_storage[_CANONICAL_COMPLEX_ELEMENTS:].split(_DENSE_COMPLEX_ELEMENTS)
    complex_views = tuple(
        bank.view(shape).permute(3, 4, 2, 1, 0)
        for bank, shape in zip(banks[:3], _DENSE_COMPLEX_SHAPES, strict=True)
    )
    fused = banks[3].view(40, 3, 128, 64).permute(2, 3, 1, 0)
    return (real, *complex_views, fused)


def prepare_backward_weights(weight_big, weight_small):
    """Pack every immutable route once; the direct API also supports live weights."""
    device_index, architecture, _ = _device_info(weight_big.device)
    route_count = weight_big.shape[0] // PACKED_BLOCKS
    with torch.cuda.device(device_index):
        paired_real = _pack_paired_weight_planes(weight_big, weight_small)
        complex_storage = torch.empty(
            (route_count * 30 * PATH * PATH * 2,),
            device=weight_big.device,
            dtype=torch.float16,
        )
        complex_views = _complex_weight_views(complex_storage, route_count)
        stream = cuda.CUstream(torch.cuda.current_stream(device_index).cuda_stream)
        for leaf_index, (leaf, view) in enumerate(
            zip((LEAF1, LEAF2), complex_views, strict=True), 1
        ):
            packed = view.permute(4, 3, 2, 0, 1)
            views = (
                from_dlpack(weight_big.detach(), assumed_align=16),
                from_dlpack(weight_small.detach(), assumed_align=16),
                from_dlpack(packed, assumed_align=16),
            )
            key = (device_index, architecture, leaf_index, route_count)
            with _COMPILE_LOCK:
                compiled = _PACK_COMPILED.get(key)
                if compiled is None:
                    compiled = compile_kernel(
                        cute.compile,
                        PackConv1Weights(leaf, route_count),
                        *views,
                        make_fake_stream(use_tvm_ffi_env_stream=False),
                    )
                    _PACK_COMPILED[key] = compiled
            compiled(*views, stream)
        if route_count == 1:
            paired_real, complex_storage = _append_dense_weight_packs(
                paired_real,
                complex_storage,
                weight_big,
                weight_small,
            )
    return paired_real, complex_storage


def _t2d(t):
    return from_dlpack(t.detach(), assumed_align=16).mark_compact_shape_dynamic(
        mode=0, stride_order=(0, 1)
    )


def _run_dx_out_native(
    raw0,
    raw1,
    raw2,
    row_tiles,
    dm0,
    dm1,
    dm2,
    *,
    routed,
    packed_weights,
    row_scale=None,
):
    device_index, architecture, sm_count = _device_info(raw0.device)
    with torch.cuda.device(device_index):
        current_stream = torch.cuda.current_stream(device_index)
        row_scale_view = None
        if row_scale is not None:
            row_scale.record_stream(current_stream)
            row_scale_view = from_dlpack(row_scale, assumed_align=4).mark_layout_dynamic(
                leading_dim=0
            )
        # The complex views share one storage; protect both native allocations
        # if their owning plan is released before a side-stream launch finishes.
        packed_weights[0].record_stream(current_stream)
        packed_weights[1].record_stream(current_stream)
        stream = cuda.CUstream(current_stream.cuda_stream)
        for leaf_index, (leaf, src, dst) in enumerate(
            ((LEAF0, raw0, dm0), (LEAF1, raw1, dm1), (LEAF2, raw2, dm2))
        ):
            if leaf_index == 2 and not routed:
                leaf = LEAF2W
            packed = packed_weights[leaf_index]
            compiled_cache = _COMPILED
            if leaf_index == 0:
                # The real leaf consumes its immutable interleaved 2D layout.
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
                routed,
                row_scale is not None,
                tuple(tuple(t.stride()) for t in tensors),
                tuple(packed.shape) if leaf_index else (),
            )
            with _COMPILE_LOCK:
                compiled = compiled_cache.get(key)
                if compiled is None:
                    operation = copy.copy(leaf)
                    operation.routed = routed
                    if leaf_index in (1, 2) and not routed:
                        # Dense epilogue packets use the space freed by one A stage.
                        operation.stages = 2
                        operation.a_slots = 2 * operation.num_a
                        operation.mainloop_unroll = 2
                    if leaf_index == 0 and routed:
                        operation.dedicated_producer = False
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


def _require_uma_s(spec: UMASpec) -> None:
    if spec is not UMA_S:
        raise ValueError("SM90 Conv1 currently supports only UMA-S")


def run_conv1_gate_adjoint_out(
    grad_output: torch.Tensor,
    output: torch.Tensor,
    auxiliary: torch.Tensor,
    raw0: torch.Tensor,
    raw1: torch.Tensor,
    raw2: torch.Tensor,
    *,
    spec: UMASpec,
    row_scale: torch.Tensor | None = None,
) -> None:
    """Fill raw Conv1 gradients with the architecture-neutral gate adjoint."""
    _require_uma_s(spec)
    _run_shared_gate_adjoint_out(
        grad_output,
        output,
        auxiliary,
        raw0,
        raw1,
        raw2,
        row_scale=row_scale,
    )


def run_conv1_dx_out(
    raw0: torch.Tensor,
    raw1: torch.Tensor,
    raw2: torch.Tensor,
    weight_big_gnk: torch.Tensor,
    weight_small_gnk: torch.Tensor,
    dm0: torch.Tensor,
    dm1: torch.Tensor,
    dm2: torch.Tensor,
    *,
    spec: UMASpec,
    block_k: int,
    row_tiles: torch.Tensor | None = None,
    route_count: int = 1,
    scheduler_policy: SchedulerPolicy = DEFAULT_CONV1_SCHEDULER_POLICY,
    backward_cta_cap_per_sm: CTACapPerSM = DEFAULT_CONV1_BACKWARD_CTA_CAP_PER_SM,
    native_backward_big: torch.Tensor | None = None,
    native_backward_small: torch.Tensor | None = None,
    row_scale: torch.Tensor | None = None,
) -> None:
    """Fill source gradients using dense or routed FP16x3 schedules."""
    if block_k != 32 or scheduler_policy != "balanced" or backward_cta_cap_per_sm != 2:
        raise ValueError(
            "SM90 Conv1 requires block_k=32, scheduler_policy='balanced', "
            "and backward_cta_cap_per_sm=2"
        )
    _require_uma_s(spec)
    _validate_common(
        (
            ("raw0", raw0, CONV1_GEMM_OUTPUT_WIDTHS[0]),
            ("raw1", raw1, CONV1_GEMM_OUTPUT_WIDTHS[1]),
            ("raw2", raw2, CONV1_GEMM_OUTPUT_WIDTHS[2]),
            ("dm0", dm0, CONV1_GEMM_INPUT_WIDTHS[0]),
            ("dm1", dm1, CONV1_GEMM_INPUT_WIDTHS[1]),
            ("dm2", dm2, CONV1_GEMM_INPUT_WIDTHS[2]),
        ),
        weight_big_gnk,
        weight_small_gnk,
        route_count=route_count,
        block_k=block_k,
        scheduler_policy=scheduler_policy,
    )
    if row_scale is not None:
        if (
            row_scale.dtype != torch.float32
            or row_scale.device != raw0.device
            or tuple(row_scale.shape) != (int(raw0.shape[0]),)
            or not row_scale.is_contiguous()
            or row_scale.requires_grad
        ):
            raise ValueError(
                "row_scale must be frozen contiguous FP32 [rows] on the raw input device"
            )
    routed = row_tiles is not None
    row_tiles = _route_tiles_arg(row_tiles, device=raw0.device, route_count=route_count)
    if native_backward_big is None and native_backward_small is None:
        native_backward_big, native_backward_small = prepare_backward_weights(
            weight_big_gnk, weight_small_gnk
        )
    if native_backward_big is None or native_backward_small is None:
        raise ValueError("both native Conv1 backward weight packs are required")
    has_dense_pack = route_count == 1 and tuple(native_backward_big.shape) == (
        2 * _CANONICAL_REAL_ROWS,
        256,
    )
    _validate_native_weight(
        native_backward_big,
        name="native_backward_big",
        device=raw0.device,
        shape=((2 if has_dense_pack else route_count) * _CANONICAL_REAL_ROWS, 256),
    )
    _validate_native_weight(
        native_backward_small,
        name="native_backward_small",
        device=raw0.device,
        shape=(
            (
                _EXTENDED_COMPLEX_ELEMENTS
                if has_dense_pack
                else route_count * _CANONICAL_COMPLEX_ELEMENTS
            ),
        ),
    )
    if has_dense_pack and not routed:
        current_stream = torch.cuda.current_stream(raw0.device)
        native_backward_big.record_stream(current_stream)
        native_backward_small.record_stream(current_stream)
        _dense_backward.run_dense_dx_out(
            raw0,
            raw1,
            raw2,
            row_tiles,
            dm0,
            dm1,
            dm2,
            packed_weights=_dense_weight_views(native_backward_big, native_backward_small),
            row_scale=row_scale,
        )
        return
    canonical_real = native_backward_big[: route_count * _CANONICAL_REAL_ROWS]
    canonical_complex = native_backward_small[: route_count * _CANONICAL_COMPLEX_ELEMENTS]
    complex_views = _complex_weight_views(canonical_complex, route_count)
    _run_dx_out_native(
        raw0,
        raw1,
        raw2,
        row_tiles,
        dm0,
        dm1,
        dm2,
        routed=routed,
        packed_weights=(canonical_real, *complex_views),
        row_scale=row_scale,
    )


def run_conv1_backward(
    grad_output: torch.Tensor,
    output: torch.Tensor,
    auxiliary: torch.Tensor,
    weight_big_gnk: torch.Tensor,
    weight_small_gnk: torch.Tensor,
    *,
    spec: UMASpec,
    block_k: int,
    row_tiles: torch.Tensor | None = None,
    route_count: int = 1,
    scheduler_policy: SchedulerPolicy = DEFAULT_CONV1_SCHEDULER_POLICY,
    backward_cta_cap_per_sm: CTACapPerSM = DEFAULT_CONV1_BACKWARD_CTA_CAP_PER_SM,
    native_backward_big: torch.Tensor | None = None,
    native_backward_small: torch.Tensor | None = None,
    row_scale: torch.Tensor | None = None,
) -> torch.Tensor:
    """Run the gate adjoint then persistent grouped dX for eager callers."""
    if block_k != 32 or scheduler_policy != "balanced" or backward_cta_cap_per_sm != 2:
        raise ValueError(
            "SM90 Conv1 requires block_k=32, scheduler_policy='balanced', "
            "and backward_cta_cap_per_sm=2"
        )
    _require_uma_s(spec)
    _validate_common(
        (
            ("grad_output", grad_output, CONV1_ACTIVATED_WIDTH),
            ("output", output, CONV1_ACTIVATED_WIDTH),
            ("auxiliary", auxiliary, CONV1_ADJOINT_AUX_WIDTH),
        ),
        weight_big_gnk,
        weight_small_gnk,
        route_count=route_count,
        block_k=block_k,
        scheduler_policy=scheduler_policy,
    )
    rows = int(grad_output.shape[0])
    raw0, raw1, raw2 = _allocate_contiguous_row_tensors(
        rows,
        CONV1_GEMM_OUTPUT_WIDTHS,
        grad_output.device,
    )
    # Preserve the packed direct API while compiled autograd uses separate buffers.
    element_counts = tuple(rows * width for width in CONV1_GEMM_INPUT_WIDTHS)
    packed_gradients = torch.empty(
        (sum(element_counts),),
        dtype=torch.float32,
        device=grad_output.device,
    )
    dm0_flat, dm1_flat, dm2_flat = packed_gradients.split(element_counts)
    dm0, dm1, dm2 = (
        dm0_flat.view(rows, CONV1_GEMM_INPUT_WIDTHS[0]),
        dm1_flat.view(rows, CONV1_GEMM_INPUT_WIDTHS[1]),
        dm2_flat.view(rows, CONV1_GEMM_INPUT_WIDTHS[2]),
    )
    run_conv1_gate_adjoint_out(
        grad_output,
        output,
        auxiliary,
        raw0,
        raw1,
        raw2,
        spec=spec,
        row_scale=row_scale,
    )
    run_conv1_dx_out(
        raw0,
        raw1,
        raw2,
        weight_big_gnk,
        weight_small_gnk,
        dm0,
        dm1,
        dm2,
        spec=spec,
        block_k=block_k,
        row_tiles=row_tiles,
        route_count=route_count,
        scheduler_policy=scheduler_policy,
        backward_cta_cap_per_sm=backward_cta_cap_per_sm,
        native_backward_big=native_backward_big,
        native_backward_small=native_backward_small,
        row_scale=row_scale,
    )
    return packed_gradients


__all__ = [
    "prepare_backward_weights",
    "run_conv1_backward",
    "run_conv1_dx_out",
    "run_conv1_gate_adjoint_out",
]
