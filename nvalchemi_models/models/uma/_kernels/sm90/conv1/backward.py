# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""SM90 Conv1 adjoint: shared gate VJP plus persistent BF16x6 RS-WGMMA dX.

Real-degree dX uses N128 WGMMA BK32 partial sums and a separate
FP32 running sum. Complex degrees and the shared gate adjoint are unchanged.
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
from nvalchemi_models.models.uma._kernels.sm90.conv1.common import (
    CUTE_AVAILABLE,
    _allocate_contiguous_row_tensors,
    _device_info,
    _route_tiles_arg,
    _validate_common,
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
        ):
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
            self.b_slots = stages * num_b * 3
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
            p2_off: cutlass.Int32,
            grid_y_cap: cutlass.Int32,
            stream: cuda.CUstream,
        ):
            tiled_mma = sm90_utils.make_trivial_tiled_mma(
                cutlass.BFloat16,
                cutlass.BFloat16,
                OperandMajorMode.K,
                OperandMajorMode.K,
                cutlass.Float32,
                (NUM_WG, 1, 1),
                (64, self.bn),
                warpgroup.OperandSource.RMEM,
            )

            # Same atom family, N narrowed to one deferred chunk.  Only its C
            # partition is used (WGMMA's C layout for m64nN is the m64n(N+8k) layout
            # truncated), so the held registers and their destination addresses come
            # straight out of CuTe instead of hand-rolled address arithmetic.
            tiled_mma_h = sm90_utils.make_trivial_tiled_mma(
                cutlass.BFloat16,
                cutlass.BFloat16,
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
                warpgroup.SmemLayoutAtomKind.K_SW64, cutlass.BFloat16
            )
            b_smem_layout_staged = cute.tile_to_shape(
                b_atom, (self.bn, BK, self.b_slots), order=(0, 1, 2)
            )

            a_smem_layout = cute.slice_(a_smem_layout_staged, (None, None, 0))
            b_smem_layout = cute.slice_(b_smem_layout_staged, (None, None, 0))

            op = cpasync.CopyBulkTensorTileG2SOp()
            tma_atom_a, tma_tensor_a = cpasync.make_tiled_tma_atom(op, mA, a_smem_layout, (BM, BK))
            tma_atom_big, tma_tensor_big = cpasync.make_tiled_tma_atom(
                op, mBig, b_smem_layout, (self.bn, BK)
            )
            tma_atom_sml, tma_tensor_sml = cpasync.make_tiled_tma_atom(
                op, mSml, b_smem_layout, (self.bn, BK)
            )

            @cute.struct
            class SharedStorage:
                mainloop_pipeline_array_ptr: cute.struct.MemRange[cutlass.Int64, self.stages * 2]
                sA: cute.struct.Align[
                    cute.struct.MemRange[cutlass.Float32, cute.cosize(a_smem_layout_staged)],
                    self.buffer_align_bytes,
                ]
                sB: cute.struct.Align[
                    cute.struct.MemRange[cutlass.BFloat16, cute.cosize(b_smem_layout_staged)],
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
                p2_off,
                gy,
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
            p2_off: cutlass.Int32,
            gy: cutlass.Int32,
        ):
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
                    self.num_b * 3
                ) * cute.size_in_bytes(cutlass.BFloat16, b_smem_layout)

                smem = cutlass.memory.SmemAllocator()
                storage = smem.allocate(self.shared_storage)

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

                # ---- gmem views -------------------------------------------------
                # A is rebased per descriptor in _produce.  Route starts can be
                # unaligned to BM128, so a single tensor-wide tile index is incorrect.
                gBig = cute.local_tile(mBig, (self.bn, BK), (None, None))
                gSml = cute.local_tile(mSml, (self.bn, BK), (None, None))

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
                                    p2_off,
                                    bidy_i,
                                    gy,
                                )
                                mainloop_pipeline.producer_commit(load_state)
                                load_state.advance()
                            mainloop_pipeline.producer_tail(load_state)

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
                    thr_mma_t = tiled_mma.get_slice(tidx)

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
                        [cute.make_rmem_tensor(a_tmpl.shape, cutlass.BFloat16) for _ in range(3)]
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
                    n_steps = len(a_seq)

                    # ---- output templates ---------------------------------------------
                    # The C tile origin moves with the m-tile, so the destination tensors
                    # are rebuilt inside the persistent loop; only the thread-invariant
                    # pieces (accumulators, the predication coordinate tile and the store
                    # atom) are hoisted here.
                    cC = cute.make_identity_tensor((BM, self.bn))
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
                        thr_mma_h = tiled_mma_h.get_slice(tidx)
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
                                    p2_off,
                                    bidy_i,
                                    gy,
                                )
                                mainloop_pipeline.producer_commit(producer_state)
                                producer_state.advance()

                    tiled_mma.set(warpgroup.Field.ACCUMULATE, True)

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
                    pa0v = pvals.to(cutlass.BFloat16)
                    pr1v = pvals - pa0v.to(cutlass.Float32)
                    pa1v = pr1v.to(cutlass.BFloat16)
                    pr2v = pr1v - pa1v.to(cutlass.Float32)
                    pa2v = pr2v.to(cutlass.BFloat16)
                    prf[0].store(pa0v)
                    prf[1].store(pa1v)
                    prf[2].store(pa2v)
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
                        tCgC = []
                        for oi in cutlass.range_constexpr(len(self.out_specs)):
                            gC = thr_mma_t.partition_C(
                                cute.local_tile(
                                    cute.domain_offset(
                                        (row0, d * self.bn + self.out_specs[oi][0]), mC
                                    ),
                                    (BM, self.bn),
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
                                        mem_space=cute.AddressSpace.gmem,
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
                                        (BM, self.hold_n),
                                        (0, 0),
                                    )
                                )
                                tHi.append(
                                    cute.make_tensor(
                                        cute.make_ptr(
                                            cutlass.Float32,
                                            gH.iterator.toint(),
                                            mem_space=cute.AddressSpace.gmem,
                                            assumed_align=8,
                                        ),
                                        gH.layout,
                                    )
                                )
                                gL = thr_mma_h.partition_C(
                                    cute.local_tile(
                                        cute.domain_offset((row0, col_lo + c * self.hold_n), mC),
                                        (BM, self.hold_n),
                                        (0, 0),
                                    )
                                )
                                tLo.append(
                                    cute.make_tensor(
                                        cute.make_ptr(
                                            cutlass.Float32,
                                            gL.iterator.toint(),
                                            mem_space=cute.AddressSpace.gmem,
                                            assumed_align=8,
                                        ),
                                        gL.layout,
                                    )
                                )

                        for ai in cutlass.range_constexpr(self.num_acc):
                            acc[ai].fill(0.0)

                        if cutlass.const_expr(self.partial_sum):
                            if cutlass.const_expr(self.num_acc == 1):
                                partial.fill(0.0)
                            else:
                                for ai in cutlass.range_constexpr(self.num_acc):
                                    partials[ai].fill(0.0)

                        for _k in cutlass.range(self.k_steps, unroll=1):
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
                                    slot = (stage * self.num_b + bset) * 3
                                    b0 = tCrB[(None, None, kb, slot + 0)]
                                    b1 = tCrB[(None, None, kb, slot + 1)]
                                    b2 = tCrB[(None, None, kb, slot + 2)]
                                    ac = acc[acc_idx]
                                    if cutlass.const_expr(self.partial_sum):
                                        if cutlass.const_expr(self.num_acc == 1):
                                            ac = partial
                                        else:
                                            ac = partials[acc_idx]
                                    # documented six-product order, least significant first
                                    cute.gemm(tiled_mma, ac, rf[2], b0, ac)
                                    cute.gemm(tiled_mma, ac, rf[1], b1, ac)
                                    cute.gemm(tiled_mma, ac, rf[0], b2, ac)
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
                                                p2_off,
                                                bidy_i,
                                                gy,
                                            )
                                            mainloop_pipeline.producer_commit(producer_state)
                                            producer_state.advance()
                                nkb, ngi = a_seq[idx + 1]
                                nrf = rA[(idx + 1) % 2]
                                nvals = None
                                for ai, sign in self.groups[ngi][0]:
                                    v = tCsA[(None, None, nkb, stage * self.num_a + ai)].load()
                                    if sign < 0:
                                        v = -v
                                    nvals = v if nvals is None else nvals + v
                                a0v = nvals.to(cutlass.BFloat16)
                                r1v = nvals - a0v.to(cutlass.Float32)
                                a1v = r1v.to(cutlass.BFloat16)
                                r2v = r1v - a1v.to(cutlass.Float32)
                                a2v = r2v.to(cutlass.BFloat16)
                                nrf[0].store(a0v)
                                nrf[1].store(a1v)
                                nrf[2].store(a2v)

                            # Last step of the k-step: the look-ahead crosses the slab
                            # boundary, so the next slab's arrival is consumed and its
                            # first split issued *before* the tail drain below.  n_steps
                            # is even, so rA[0] is the right buffer and the last group
                            # (which owns rA[1]) is still free to run.
                            kb, gi = a_seq[n_steps - 1]
                            rf = rA[(n_steps - 1) % 2]
                            warpgroup.fence()
                            for bset, acc_idx in self.groups[gi][1]:
                                slot = (stage * self.num_b + bset) * 3
                                b0 = tCrB[(None, None, kb, slot + 0)]
                                b1 = tCrB[(None, None, kb, slot + 1)]
                                b2 = tCrB[(None, None, kb, slot + 2)]
                                ac = acc[acc_idx]
                                if cutlass.const_expr(self.partial_sum):
                                    if cutlass.const_expr(self.num_acc == 1):
                                        ac = partial
                                    else:
                                        ac = partials[acc_idx]
                                # documented six-product order, least significant first
                                cute.gemm(tiled_mma, ac, rf[2], b0, ac)
                                cute.gemm(tiled_mma, ac, rf[1], b1, ac)
                                cute.gemm(tiled_mma, ac, rf[0], b2, ac)
                                cute.gemm(tiled_mma, ac, rf[1], b0, ac)
                                cute.gemm(tiled_mma, ac, rf[0], b1, ac)
                                cute.gemm(tiled_mma, ac, rf[0], b0, ac)
                            warpgroup.commit_group()
                            if cutlass.const_expr(self.hold_chunks > 0):
                                # Emit the previous tile's deferred chunk only after
                                # this k-step's final six-WGMMA group is in flight.  The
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
                                                                        cute.AddressSpace.gmem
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
                            a0v = nvals.to(cutlass.BFloat16)
                            r1v = nvals - a0v.to(cutlass.Float32)
                            a1v = r1v.to(cutlass.BFloat16)
                            r2v = r1v - a1v.to(cutlass.Float32)
                            a2v = r2v.to(cutlass.BFloat16)
                            nrf[0].store(a0v)
                            nrf[1].store(a1v)
                            nrf[2].store(a2v)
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
                                                        mem_space=cute.AddressSpace.gmem,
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
                            if valid_cta == BM:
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
                                                    mem_space=cute.AddressSpace.gmem,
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
                                        cute.domain_offset((row0_l, col_l + c * self.hold_n), mC),
                                        (BM, self.hold_n),
                                        (0, 0),
                                    )
                                )
                                tF = cute.make_tensor(
                                    cute.make_ptr(
                                        cutlass.Float32,
                                        gF.iterator.toint(),
                                        mem_space=cute.AddressSpace.gmem,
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
                                                        mem_space=cute.AddressSpace.gmem,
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
            p2_off: cutlass.Int32,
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
            route_off = route * (PACKED_BLOCKS // self.blk_div)
            p2_tile_off = p2_off // self.blk_div
            if cutlass.const_expr(self.bn < PATH):
                # Canonical packs remain128 rows; each N64 tile owns one half.
                route_off = route * PACKED_BLOCKS * (PATH // self.bn)
                p2_tile_off = p2_off * (PATH // self.bn)
            s = k_p // (PATH // BK)
            kk = k_p % (PATH // BK)
            bar = mainloop_pipeline.producer_get_barrier(producer_state)

            # Rebase by the exact route row.  Heterogeneous route starts are not
            # necessarily BM-aligned, and floor-dividing would cross boundaries.
            mA_e = cute.domain_offset((row_begin, 0), mA)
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
                slot = (stage * self.num_b + si) * 3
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
                cute.copy(
                    tma_atom_sml,
                    tBgSml[(None, blk + p2_tile_off, kk)],
                    tBsB[(None, slot + 2)],
                    tma_bar_ptr=bar,
                )

    # ---------------------------------------------------------------------------
    # Leaf configurations
    # ---------------------------------------------------------------------------
    # groups: ((combo, uses), ...)
    #   combo = ((a_slot, sign), ...)   -> fp32 A values that get RNE-split
    #   uses  = ((b_set, acc_index), ...)
    # N256 variant: the two destination blocks are one WGMMA / one accumulator.
    _REAL_GROUPS_N256 = ((((0, 1),), ((0, 0),)),)
    _CPLX_GROUPS = (
        (((0, 1), (1, 1)), ((0, 0),)),  # split(real + imag) -> t0 -> acc0
        (((1, 1),), ((2, 2),)),  # split(imag)        -> t2 -> acc2
        (((0, 1),), ((1, 1),)),  # split(real)        -> t1 -> acc1
    )
    # out_specs: (column delta, accumulator reused for the result, (term, sign)...)

    def _cplx_out(delta):
        return ((0, 2, ((0, 1), (2, 1))), (delta, 1, ((0, 1), (1, -1))))

    LEAF0 = Conv1DxLeaf(
        num_a=1,
        num_b=1,
        s_count=5,
        # Six N128 destinations use the original packed blocks 6*s + d.
        base=(0,),
        stride_s=(6,),
        groups=_REAL_GROUPS_N256,
        num_d=6,
        d_mult=1,
        num_acc=1,
        out_specs=((0, 0, ((0, 1),)),),
        stages=3,
        hold_chunks=0,
        bn=128,
        partial_sum=True,
        dedicated_producer=True,
    )
    LEAF1 = Conv1DxLeaf(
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
        stages=2,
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
    )


_COMPILE_LOCK = threading.RLock()
_COMPILED = {}


def _t2d(t):
    return from_dlpack(t.detach(), assumed_align=16).mark_compact_shape_dynamic(
        mode=0, stride_order=(0, 1)
    )


def _run_dx_out_native(
    raw0, raw1, raw2, weight_big, weight_small, row_tiles, dm0, dm1, dm2, *, routed
):
    device_index, architecture, sm_count = _device_info(raw0.device)
    with torch.cuda.device(device_index):
        stream = cuda.CUstream(torch.cuda.current_stream(device_index).cuda_stream)
        big = weight_big.detach().view(-1, PATH)
        small = weight_small.detach().view(-1, PATH)
        total_blocks = int(weight_big.shape[0])
        for leaf_index, (leaf, src, dst) in enumerate(
            ((LEAF0, raw0, dm0), (LEAF1, raw1, dm1), (LEAF2, raw2, dm2))
        ):
            tensors = (src, big, small, dst, row_tiles)
            views = tuple(_t2d(t) for t in tensors)
            key = (
                device_index,
                architecture,
                leaf_index,
                routed,
                tuple(tuple(t.stride()) for t in tensors),
            )
            with _COMPILE_LOCK:
                compiled = _COMPILED.get(key)
                if compiled is None:
                    operation = copy.copy(leaf)
                    operation.routed = routed
                    compiled = compile_kernel(
                        cute.compile,
                        operation,
                        *views,
                        cutlass.Int32(0),
                        cutlass.Int32(1),
                        make_fake_stream(use_tvm_ffi_env_stream=False),
                    )
                    _COMPILED[key] = compiled
            compiled(
                *views,
                cutlass.Int32(total_blocks),
                cutlass.Int32(max(1, sm_count // leaf.num_d)),
                stream,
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
) -> None:
    """Fill source gradients with three persistent BF16x6 degree leaves."""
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
    if backward_cta_cap_per_sm not in (1, 2):
        raise ValueError("backward_cta_cap_per_sm must be 1 or 2")
    if block_k == 64 and backward_cta_cap_per_sm != 1:
        raise ValueError("backward_cta_cap_per_sm > 1 requires block_k=32")
    routed = row_tiles is not None
    row_tiles = _route_tiles_arg(row_tiles, device=raw0.device, route_count=route_count)
    _run_dx_out_native(
        raw0,
        raw1,
        raw2,
        weight_big_gnk,
        weight_small_gnk,
        row_tiles,
        dm0,
        dm1,
        dm2,
        routed=routed,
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
    if backward_cta_cap_per_sm not in (1, 2):
        raise ValueError("backward_cta_cap_per_sm must be 1 or 2")
    if block_k == 64 and backward_cta_cap_per_sm != 1:
        raise ValueError("backward_cta_cap_per_sm > 1 requires block_k=32")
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
    )
    return packed_gradients


__all__ = [
    "run_conv1_backward",
    "run_conv1_dx_out",
    "run_conv1_gate_adjoint_out",
]
