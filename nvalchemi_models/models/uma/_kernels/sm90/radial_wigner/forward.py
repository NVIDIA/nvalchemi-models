# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Kernel Factory source SHA256: 1ccd2d118580eaaec083877ef99e5d2c91ea0295a88139a2db9290bed9308902

"""Final fused UMA-S radial-FC3 and Wigner forward schedule for SM90a."""

# Fused UMA-S BF16x6 radial-FC3 + source/target Wigner visitor, CuTe DSL / SM90a.
#
# One CTA owns a 128-edge tile.  For each of the 12 radial groups the CTA issues
# the six mandated BF16 products per K16 block (a2*b0, a1*b1, a0*b2, a1*b0,
# a0*b1, a0*b0) on m64n128k16 WGMMA, keeps the FP32 accumulator in registers,
# stages exactly one group (128x128 FP32) through shared memory and rotates it
# straight into its mapped `m` rows.  No [E,1536] radial tensor and no full
# radial panel collection is ever materialised.

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.memory
import cutlass.pipeline as pipeline
import cutlass.tensor_utils
import cutlass.utils.hopper_helpers as sm90_utils

from nvalchemi_models._kernels.fastf32.bf16x6.decomposition import split_fp32_vector
from nvalchemi_models.models.uma._kernels.common.radial_wigner_math import radial_wigner_epilogue

from .partial_sums import add_partial

TILE_M = 128  # edges per CTA
TILE_N = 128  # radial channels per WGMMA (one group)
TILE_K = 16  # mandated K16 issue granularity
NTHREADS = 256  # two MMA warpgroups
NPAIR = 6
NGROUP = 12  # 6 pairs x (source, target)
NKC = 128 // TILE_K  # 8 k-blocks per group
NBUF = 3  # B planes (b0, b1, b2) held per pipeline stage
NSTAGE = 3  # B pipeline depth
SRAD_PITCH = 136  # row pitch == 8 mod 32 words: the R2S STS.64 half-warp
# covers 8*t1 + 2*t0 = all 32 banks exactly once
WIG = 35  # Wigner columns per edge
EPI_CHUNK = 4  # edges gathered per epilogue batch

# six products per K16 block, in the mandated issue order: (A plane, B plane)
PROD_ORDER = ((2, 0), (1, 1), (0, 2), (1, 0), (0, 1), (0, 0))

# Predecessor bias group, x-row start/count, radial group, output mode/rows,
# target-reuse schedule. Successor MMA groups are 1,2,3,6,7,4,5,8,9,10,11.
# The first MMA group and final target epilogue remain explicit below.
_OVERLAP_STAGES = (
    (0, 0, 1, 0, 0, (0,), False),
    (1, 0, 1, 0, 0, (1,), True),
    (2, 1, 3, 1, 0, (2,), False),
    (3, 1, 3, 1, 0, (3,), True),
    (6, 1, 3, 3, 1, (0, 4), False),
    (7, 1, 3, 3, 1, (1, 5), True),
    (4, 4, 5, 2, 0, (4,), False),
    (5, 4, 5, 2, 0, (5,), True),
    (8, 4, 5, 4, 1, (2, 6), False),
    (9, 4, 5, 4, 1, (3, 7), True),
    (10, 4, 5, 5, 2, (0, 2), False),
)


class RadialWignerFused:
    def __init__(self):
        self.acc_dtype = cutlass.Float32
        self.ab_dtype = cutlass.BFloat16

    # -------------------------------------------------------- plain helpers
    # (no decorator: straight-line code only, traced inline by the caller)
    def _produce(self, mp, ps, atom_big, gBig, atom_sml, gSml, tBsB):
        cnt = ps.count
        gi = cnt // NKC  # issue slot
        # x-row-clustered group order 0,1,2,3,6,7,4,5,8,9,10,11: slots
        # 4..7 swap in pairs so each L2 phase touches one x-row band.
        # Branch-free; m==1 only on 4 <= gi < 8, b picks the sign.
        q = gi >> 2
        t = q - 1
        m = 1 - t * t
        b = (gi >> 1) & 1
        g = gi + m * (2 - 4 * b)
        kk = cnt % NKC
        st = ps.index
        mp.producer_acquire(ps)
        bar = mp.producer_get_barrier(ps)
        cute.copy(atom_big, gBig[(None, (g, kk))], tBsB[(None, NBUF * st + 0)], tma_bar_ptr=bar)
        cute.copy(atom_sml, gSml[(None, (g, kk))], tBsB[(None, NBUF * st + 1)], tma_bar_ptr=bar)
        cute.copy(
            atom_sml, gSml[(None, (g + NGROUP, kk))], tBsB[(None, NBUF * st + 2)], tma_bar_ptr=bar
        )
        mp.producer_commit(ps)

    def _mma_products(self, tiled_mma, acc, tCrA, tCrB, kc, st, lo, hi):
        for idx in range(lo, hi):
            ap, bp = PROD_ORDER[idx]
            cute.gemm(
                tiled_mma,
                acc,
                tCrA[(None, None, kc, ap)],
                tCrB[(None, None, 0, NBUF * st + bp)],
                acc,
            )

    # ------------------------------------------------------------------ host
    @cute.jit
    def __call__(
        self,
        mSrc: cute.Tensor,
        mBig: cute.Tensor,
        mSml: cute.Tensor,
        mBias: cute.Tensor,
        mX: cute.Tensor,
        mEI: cute.Tensor,
        mW: cute.Tensor,
        mM0: cute.Tensor,
        mM1: cute.Tensor,
        mM2: cute.Tensor,
        n_sm: cutlass.Int32,
        stream: cuda.CUstream,
    ):
        layout_rm = cutlass.tensor_utils.LayoutEnum.ROW_MAJOR

        tiled_mma = sm90_utils.make_trivial_tiled_mma(
            self.ab_dtype,
            self.ab_dtype,
            layout_rm.sm90_mma_major_mode(),
            layout_rm.sm90_mma_major_mode(),
            self.acc_dtype,
            (2, 1, 1),
            tiler_mn=(64, TILE_N),
        )

        # A: three BF16 planes of the 128x128 edge tile (stage mode == plane)
        a_smem_layout = sm90_utils.make_smem_layout_a(
            layout_rm, (TILE_M, TILE_N, 128), self.ab_dtype, 3
        )
        # B: three plane buffers per stage, one group at a time
        b_smem_layout = sm90_utils.make_smem_layout_b(
            layout_rm, (TILE_M, TILE_N, TILE_K), self.ab_dtype, NBUF * NSTAGE
        )
        b_one = cute.slice_(b_smem_layout, (None, None, 0))

        tma_atom_big, tBig = cute.nvgpu.cpasync.make_tiled_tma_atom(
            cute.nvgpu.cpasync.CopyBulkTensorTileG2SOp(),
            mBig,
            b_one,
            (TILE_N, TILE_K),
        )
        tma_atom_sml, tSml = cute.nvgpu.cpasync.make_tiled_tma_atom(
            cute.nvgpu.cpasync.CopyBulkTensorTileG2SOp(),
            mSml,
            b_one,
            (TILE_N, TILE_K),
        )

        @cute.struct
        class SharedStorage:
            mbar: cute.struct.MemRange[cutlass.Int64, NSTAGE * 2]
            sNode: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, 2 * TILE_M], 1024]
            sRad: cute.struct.Align[
                cute.struct.MemRange[cutlass.Float32, TILE_M * SRAD_PITCH], 1024
            ]
            sWig: cute.struct.Align[cute.struct.MemRange[cutlass.Float32, TILE_M * WIG], 1024]
            sBias: cute.struct.Align[cute.struct.MemRange[cutlass.Float32, 1536], 1024]
            sA: cute.struct.Align[
                cute.struct.MemRange[self.ab_dtype, cute.cosize(a_smem_layout)], 1024
            ]
            sB: cute.struct.Align[
                cute.struct.MemRange[self.ab_dtype, cute.cosize(b_smem_layout)], 1024
            ]

        self.shared_storage = SharedStorage

        edges = mSrc.shape[0]
        nodes = mX.shape[0]

        mSrcV = cute.make_tensor(
            mSrc.iterator, cute.make_layout((edges, 32, 4), stride=(128, 4, 1))
        )
        mXV = cute.make_tensor(
            mX.iterator, cute.make_layout((nodes, 9, 32, 4), stride=(1152, 128, 4, 1))
        )
        mBiasV = cute.make_tensor(mBias.iterator, cute.make_layout(1536))
        mM0V = cute.make_tensor(
            mM0.iterator, cute.make_layout((edges, 6, 32, 4), stride=(768, 128, 4, 1))
        )
        mM1V = cute.make_tensor(
            mM1.iterator, cute.make_layout((edges, 8, 32, 4), stride=(1024, 128, 4, 1))
        )
        mM2V = cute.make_tensor(
            mM2.iterator, cute.make_layout((edges, 4, 32, 4), stride=(512, 128, 4, 1))
        )
        mWV = cute.make_tensor(mW.iterator, cute.make_layout(cutlass.Int64(edges) * WIG))
        mEIV = cute.make_tensor(
            mEI.iterator, cute.make_layout((2, edges), stride=(cutlass.Int64(edges), 1))
        )

        # One CTA per SM (only one fits: 231 KB smem).  CTAs whose tile
        # range is empty exit immediately, so no min() is needed when
        # n_tiles < n_sm.
        grid = (n_sm, 1, 1)
        self.kernel(
            tma_atom_big,
            tBig,
            tma_atom_sml,
            tSml,
            mSrcV,
            mXV,
            mBiasV,
            mEIV,
            mWV,
            mM0V,
            mM1V,
            mM2V,
            tiled_mma,
            a_smem_layout,
            b_smem_layout,
            edges,
            n_sm,
        ).launch(grid=grid, block=[NTHREADS, 1, 1], stream=stream)

    # ---------------------------------------------------------------- device
    @cute.kernel
    def kernel(
        self,
        tma_atom_big: cute.CopyAtom,
        tBig: cute.Tensor,
        tma_atom_sml: cute.CopyAtom,
        tSml: cute.Tensor,
        mSrc: cute.Tensor,
        mX: cute.Tensor,
        mBias: cute.Tensor,
        mEI: cute.Tensor,
        mW: cute.Tensor,
        mM0: cute.Tensor,
        mM1: cute.Tensor,
        mM2: cute.Tensor,
        tiled_mma: cute.TiledMma,
        a_smem_layout: cute.ComposedLayout,
        b_smem_layout: cute.ComposedLayout,
        edges: cutlass.Int32,
        n_cta: cutlass.Int32,
    ):
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        if warp_idx == 0:
            cute.nvgpu.cpasync.prefetch_descriptor(tma_atom_big)
            cute.nvgpu.cpasync.prefetch_descriptor(tma_atom_sml)

        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        n_tiles = cute.ceil_div(edges, TILE_M)
        # Balanced contiguous split: CTA b owns tiles [b*n/N, (b+1)*n/N).
        # Contiguity keeps a CTA's successive tiles adjacent in the
        # target-sorted edge list, so x_full rows stay L2-warm across tiles.
        t_lo = (bidx * n_tiles) // n_cta
        t_hi = ((bidx + 1) * n_tiles) // n_cta

        smem = cutlass.memory.SmemAllocator()
        storage = smem.allocate(self.shared_storage)

        tma_bytes = NBUF * cute.size_in_bytes(
            self.ab_dtype, cute.slice_(b_smem_layout, (None, None, 0))
        )
        mainloop_pipeline = pipeline.PipelineTmaAsync.create(
            barrier_storage=storage.mbar.data_ptr(),
            num_stages=NSTAGE,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Warp, 8),
            tx_count=tma_bytes,
            cta_layout_vmnk=cute.make_layout((1, 1, 1, 1)),
            enable_multicast_signaling=True,
        )

        sA = storage.sA.get_tensor(a_smem_layout.outer, swizzle=a_smem_layout.inner)
        sB = storage.sB.get_tensor(b_smem_layout.outer, swizzle=b_smem_layout.inner)
        sRad2 = storage.sRad.get_tensor(cute.make_layout((TILE_M, TILE_N), stride=(SRAD_PITCH, 1)))
        sRad4 = storage.sRad.get_tensor(
            cute.make_layout((TILE_M, 32, 4), stride=(SRAD_PITCH, 4, 1))
        )
        sBias1 = storage.sBias.get_tensor(cute.make_layout(1536))
        sBias4 = storage.sBias.get_tensor(cute.make_layout((12, 32, 4), stride=(128, 4, 1)))
        sWig1 = storage.sWig.get_tensor(cute.make_layout(TILE_M * WIG))
        sWig2 = storage.sWig.get_tensor(cute.make_layout((TILE_M, WIG), stride=(WIG, 1)))
        sNode = storage.sNode.get_tensor(cute.make_layout(2 * TILE_M))
        # A chunk's four edges are consecutive rows, so their source (or
        # target) node ids are four contiguous Int32 -- one broadcast LDS.128
        # instead of four scalar LDS.
        sNode4 = storage.sNode.get_tensor(  # noqa: F841 - Retain qualified traced shared-view construction.
            cute.make_layout((2 * TILE_M // 4, 4), stride=(4, 1))
        )

        # ---------------------------------------------------------- MMA setup
        wg_idx = cute.arch.make_warp_uniform(tidx // 128)
        thr_mma = tiled_mma.get_slice(wg_idx * 128)
        tCsA = thr_mma.partition_A(sA)
        tCsB = thr_mma.partition_B(sB)
        tCrA = tiled_mma.make_fragment_A(tCsA)
        tCrB = tiled_mma.make_fragment_B(tCsB)
        acc_shape = thr_mma.partition_C(cute.make_identity_tensor((TILE_M, TILE_N))).shape
        acc = cute.make_rmem_tensor(acc_shape, self.acc_dtype)
        partial = cute.make_rmem_tensor(acc_shape, self.acc_dtype)

        copy_atom_r2s = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), self.acc_dtype)
        tiled_copy_r2s = cute.make_tiled_copy_C(copy_atom_r2s, tiled_mma)
        thr_copy_r2s = tiled_copy_r2s.get_slice(tidx)
        tRS_r = thr_copy_r2s.retile(acc)
        tRS_sRad = thr_copy_r2s.partition_D(sRad2)

        # ---------------------------------------------------------- TMA setup
        gBig = cute.zipped_divide(tBig, (TILE_N, TILE_K))
        gSml = cute.zipped_divide(tSml, (TILE_N, TILE_K))
        cta_layout = cute.make_layout(1)
        tBsB, tBgBig = cute.nvgpu.cpasync.tma_partition(
            tma_atom_big, 0, cta_layout, cute.group_modes(sB, 0, 2), gBig
        )
        _, tBgSml = cute.nvgpu.cpasync.tma_partition(
            tma_atom_sml, 0, cta_layout, cute.group_modes(sB, 0, 2), gSml
        )

        # ------------------------------------------- bias / wigner / node staging
        for i in cutlass.range_constexpr(6):
            sBias1[tidx + 256 * i] = mBias[tidx + 256 * i]

        for t_idx in cutlass.range(t_lo, t_hi, 1, unroll=1):
            tile_base = t_idx * TILE_M
            # Widen only global row offsets; lane/tile arithmetic stays Int32.
            tile_base_64 = cutlass.Int64(tile_base)
            # Previous tile's readers must finish before sA/sRad/sWig/sNode
            # are overwritten.  sB is guarded by the pipeline mbarriers.
            cute.arch.sync_threads()
            # ------------------------------------------------------------ pipeline
            prod_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, NSTAGE)
            read_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, NSTAGE)
            rel_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, NSTAGE)
            n_steps = NGROUP * NKC

            if warp_idx == 0:
                for _ in cutlass.range_constexpr(NSTAGE - 1):
                    self._produce(
                        mainloop_pipeline,
                        prod_state,
                        tma_atom_big,
                        tBgBig,
                        tma_atom_sml,
                        tBgSml,
                        tBsB,
                    )
                    prod_state.advance()
            # Wigner rows for the tile, copied verbatim (contiguous 128*35 block).
            nrow_valid = edges - tile_base
            if nrow_valid > TILE_M:
                nrow_valid = TILE_M
            nw = nrow_valid * WIG
            wbase = tile_base_64 * WIG
            for i in cutlass.range_constexpr(18):
                idx = tidx + 256 * i
                if idx < nw:
                    sWig1[idx] = mW[wbase + idx]

            # Source/target node ids; out-of-range rows are pinned to node 0 so the
            # epilogue never needs a branch around its gathers.
            nrow = tidx % TILE_M
            nside = tidx // TILE_M
            ne = tile_base + nrow
            nv = cutlass.Int32(0)
            if ne < edges:
                nv = cutlass.Int32(mEI[(nside, cutlass.Int64(ne))])
            sNode[tidx] = nv

            c4 = tidx % 32
            rbase = tidx // 32
            # Four-element k-slice view of A: each lane owns k = 4*c4 .. 4*c4+3,
            # which lives inside one swizzle-atomic 8-element block, so a single
            # STS.64 per plane replaces four stride-8B STS.U16.
            sA4 = cute.zipped_divide(sA, (1, 4, 1))
            for i in cutlass.range_constexpr(16):
                row = rbase + 8 * i
                e = tile_base + row
                fa = cute.make_rmem_tensor((4,), self.acc_dtype)
                fa.fill(0.0)
                if e < edges:
                    cute.autovec_copy(mSrc[(cutlass.Int64(e), c4, None)], fa)
                p0, p1, p2 = split_fp32_vector(fa.load())
                b0 = cute.make_rmem_tensor((4,), self.ab_dtype)
                b1 = cute.make_rmem_tensor((4,), self.ab_dtype)
                b2 = cute.make_rmem_tensor((4,), self.ab_dtype)
                b0.store(p0)
                b1.store(p1)
                b2.store(p2)
                cute.autovec_copy(b0, sA4[((0, None, 0), (row, c4, 0))])
                cute.autovec_copy(b1, sA4[((0, None, 0), (row, c4, 1))])
                cute.autovec_copy(b2, sA4[((0, None, 0), (row, c4, 2))])

            # Publish every writer's shared A stores to the WGMMA async proxy.
            cute.arch.fence_proxy("async.shared", space="cta")
            cute.arch.sync_threads()
            acc_field = cute.nvgpu.warpgroup.Field.ACCUMULATE

            # Each warp owns 16 consecutive rows of the WGMMA C tile, so radial
            # staging and its epilogue stay warp-private.
            #
            # The radial for group g reaches shared memory the instant its MMA
            # drains, freeing the single accumulator at once, so group g+1's WGMMAs
            # run *underneath* group g's Wigner epilogue.  Each epilogue chunk
            # issues all of its x/radial gathers, then NKB whole k-blocks of six
            # WGMMA products execute, and only then are the gathered values
            # consumed -- enough cover for the L2-resident x gathers at 8 warps/SM.
            #
            # Every k-block body is identical because the accumulator is zeroed
            # rather than relying on a scale-D=0 first product.  That mirrors the
            # reference's own `result = zeros; result = result + ...` exactly, and
            # collapses the k-loop to a single static body.
            #
            # Releases lag one step: each k-block releases its predecessor's B
            # buffer under wait_group(1), and the per-group drain only waits.
            wrow = 16 * rbase

            # The 4.3 GB output stream is write-once and never re-read, while the
            # 27.6 MB x_full arena is re-gathered by all twelve groups.  Marking the
            # stores streaming/evict-first and the x gathers evict-last stops the
            # store traffic from evicting x out of L1 and L2.
            sto_atom = cute.make_copy_atom(
                cute.nvgpu.CopyR2GOp(),
                self.acc_dtype,
                num_bits_per_copy=128,
                l1c_evict_priority=cute.nvgpu.CacheEvictionPriority.NO_ALLOCATE,
                store_cache_mode=cute.nvgpu.StoreCacheMode.WRITE_BACK,
            )
            # Source and target gathers need opposite L1 policies.  The graph is
            # target-sorted, so a 128-edge tile touches only a handful of distinct
            # target nodes (~78 edges per node at E=468,012) and their 9 x rows are
            # re-read by every group -- those are worth keeping.  The source nodes
            # are effectively random: 128 distinct nodes per tile, each row touched
            # once per group, so their reuse distance is a whole group (~327 KB)
            # against the ~27 KB of L1 left over after 226 KB of shared memory.
            # Letting the source stream evict first is what keeps the target rows
            # resident at all.
            ldx_atom_t = cute.make_copy_atom(
                cute.nvgpu.CopyG2ROp(),
                self.acc_dtype,
                num_bits_per_copy=128,
                l1c_evict_priority=cute.nvgpu.CacheEvictionPriority.EVICT_LAST,
            )
            ldx_atom_s = cute.make_copy_atom(  # noqa: F841 - Retain qualified traced copy-atom construction.
                cute.nvgpu.CopyG2ROp(),
                self.acc_dtype,
                num_bits_per_copy=128,
                l1c_evict_priority=cute.nvgpu.CacheEvictionPriority.EVICT_FIRST,
            )

            # ---- group 0 has no predecessor to overlap with
            acc.fill(0.0)
            mainloop_pipeline.consumer_wait(read_state)
            cute.nvgpu.warpgroup.fence()
            tiled_mma.set(acc_field, False)
            self._mma_products(tiled_mma, partial, tCrA, tCrB, 0, read_state.index, 0, 1)
            tiled_mma.set(acc_field, True)
            self._mma_products(tiled_mma, partial, tCrA, tCrB, 0, read_state.index, 1, 6)
            cute.nvgpu.warpgroup.commit_group()
            read_state.advance()
            if warp_idx == 0 and prod_state.count < n_steps:
                self._produce(
                    mainloop_pipeline, prod_state, tma_atom_big, tBgBig, tma_atom_sml, tBgSml, tBsB
                )
                prod_state.advance()
            for kc in cutlass.range(1, NKC, 1, unroll=1):
                mainloop_pipeline.consumer_wait(read_state)
                cute.nvgpu.warpgroup.fence()
                tiled_mma.set(acc_field, kc % 2 != 0)
                self._mma_products(tiled_mma, partial, tCrA, tCrB, kc, read_state.index, 0, 1)
                tiled_mma.set(acc_field, True)
                self._mma_products(tiled_mma, partial, tCrA, tCrB, kc, read_state.index, 1, 6)
                cute.nvgpu.warpgroup.commit_group()
                if kc % 2 == 1:
                    cute.nvgpu.warpgroup.wait_group(0)
                    add_partial(acc, partial)
                else:
                    cute.nvgpu.warpgroup.wait_group(1)
                mainloop_pipeline.consumer_release(rel_state)
                rel_state.advance()
                read_state.advance()
                if warp_idx == 0 and prod_state.count < n_steps:
                    self._produce(
                        mainloop_pipeline,
                        prod_state,
                        tma_atom_big,
                        tBgBig,
                        tma_atom_sml,
                        tBgSml,
                        tBsB,
                    )
                    prod_state.advance()
            cute.nvgpu.warpgroup.wait_group(0)
            cute.arch.sync_warp()
            cute.copy(copy_atom_r2s, tRS_r, tRS_sRad)
            cute.arch.sync_warp()

            # Trace-time recipes retain the x-row-clustered group order. Each
            # body overlaps the next MMA group with this recipe's epilogue;
            # source gathers and target-node reuse remain distinct schedules.
            for stage_index in cutlass.range_constexpr(len(_OVERLAP_STAGES)):
                (
                    bias_group,
                    x_row_start,
                    input_rows,
                    radial_group,
                    mode,
                    output_rows,
                    target_reuse,
                ) = _OVERLAP_STAGES[stage_index]
                if cutlass.const_expr(mode == 0):
                    mOutput = mM0
                elif cutlass.const_expr(mode == 1):
                    mOutput = mM1
                else:
                    mOutput = mM2
                fb = cute.make_rmem_tensor((4,), self.acc_dtype)
                cute.autovec_copy(sBias4[(bias_group, c4, None)], fb)
                acc.fill(0.0)
                if cutlass.const_expr(not target_reuse):
                    for kb in cutlass.range(0, 8, 1, unroll=1):
                        nd = [cutlass.Int32(0)] * 2
                        for u in cutlass.range_constexpr(2):
                            nd[u] = sNode[0 * TILE_M + wrow + (2 * kb) + u]
                        fr = []
                        fx = []
                        for u in cutlass.range_constexpr(2):
                            fr.append(cute.make_rmem_tensor((4,), self.acc_dtype))
                            fu = []
                            for j in cutlass.range_constexpr(input_rows):
                                fu.append(cute.make_rmem_tensor((4,), self.acc_dtype))  # noqa: PERF401 - Preserve qualified constexpr register-tensor construction.
                            fx.append(fu)
                        for u in cutlass.range_constexpr(2):
                            cute.autovec_copy(sRad4[(wrow + (2 * kb) + u, c4, None)], fr[u])
                            for j in cutlass.range_constexpr(input_rows):
                                cute.copy(
                                    ldx_atom_t,
                                    mX[(cutlass.Int64(nd[u]), x_row_start + j, c4, None)],
                                    fx[u][j],
                                )
                        mainloop_pipeline.consumer_wait(read_state)
                        cute.nvgpu.warpgroup.fence()
                        tiled_mma.set(acc_field, kb % 2 != 0)
                        self._mma_products(
                            tiled_mma, partial, tCrA, tCrB, 1 * kb + 0, read_state.index, 0, 1
                        )
                        tiled_mma.set(acc_field, True)
                        self._mma_products(
                            tiled_mma, partial, tCrA, tCrB, 1 * kb + 0, read_state.index, 1, 6
                        )
                        cute.nvgpu.warpgroup.commit_group()
                        if kb % 2 == 1:
                            cute.nvgpu.warpgroup.wait_group(0)
                            add_partial(acc, partial)
                        else:
                            cute.nvgpu.warpgroup.wait_group(1)
                        mainloop_pipeline.consumer_release(rel_state)
                        rel_state.advance()
                        read_state.advance()
                        if warp_idx == 0 and prod_state.count < n_steps:
                            self._produce(
                                mainloop_pipeline,
                                prod_state,
                                tma_atom_big,
                                tBgBig,
                                tma_atom_sml,
                                tBgSml,
                                tBsB,
                            )
                            prod_state.advance()
                        for u in cutlass.range_constexpr(2):
                            row = wrow + (2 * kb) + u
                            outputs = radial_wigner_epilogue(
                                sWig2, row, radial_group, fx[u], fr[u], fb
                            )
                            if tile_base + row < edges:
                                for output_index in cutlass.range_constexpr(len(output_rows)):
                                    cute.copy(
                                        sto_atom,
                                        outputs[output_index],
                                        mOutput[
                                            (
                                                tile_base_64 + row,
                                                output_rows[output_index],
                                                c4,
                                                None,
                                            )
                                        ],
                                    )
                else:
                    fx = []
                    for j in cutlass.range_constexpr(input_rows):
                        fx.append(cute.make_rmem_tensor((4,), self.acc_dtype))
                    ndi = sNode[1 * TILE_M + wrow]
                    for j in cutlass.range_constexpr(input_rows):
                        cute.copy(
                            ldx_atom_t, mX[(cutlass.Int64(ndi), x_row_start + j, c4, None)], fx[j]
                        )
                    for kb in cutlass.range(0, 8, 1, unroll=1):
                        nd = [cutlass.Int32(0)] * 2
                        for u in cutlass.range_constexpr(2):
                            nd[u] = sNode[1 * TILE_M + wrow + (2 * kb) + u]
                        ndp = sNode[1 * TILE_M + wrow + (2 * kb) - 1]
                        fr = []
                        for u in cutlass.range_constexpr(2):
                            fr.append(cute.make_rmem_tensor((4,), self.acc_dtype))
                        cute.autovec_copy(sRad4[(wrow + (2 * kb) + 0, c4, None)], fr[0])
                        if nd[0] != ndp:
                            for j in cutlass.range_constexpr(input_rows):
                                cute.copy(
                                    ldx_atom_t,
                                    mX[(cutlass.Int64(nd[0]), x_row_start + j, c4, None)],
                                    fx[j],
                                )
                        mainloop_pipeline.consumer_wait(read_state)
                        cute.nvgpu.warpgroup.fence()
                        tiled_mma.set(acc_field, kb % 2 != 0)
                        self._mma_products(
                            tiled_mma, partial, tCrA, tCrB, 1 * kb + 0, read_state.index, 0, 1
                        )
                        tiled_mma.set(acc_field, True)
                        self._mma_products(
                            tiled_mma, partial, tCrA, tCrB, 1 * kb + 0, read_state.index, 1, 6
                        )
                        cute.nvgpu.warpgroup.commit_group()
                        if kb % 2 == 1:
                            cute.nvgpu.warpgroup.wait_group(0)
                            add_partial(acc, partial)
                        else:
                            cute.nvgpu.warpgroup.wait_group(1)
                        mainloop_pipeline.consumer_release(rel_state)
                        rel_state.advance()
                        read_state.advance()
                        if warp_idx == 0 and prod_state.count < n_steps:
                            self._produce(
                                mainloop_pipeline,
                                prod_state,
                                tma_atom_big,
                                tBgBig,
                                tma_atom_sml,
                                tBgSml,
                                tBsB,
                            )
                            prod_state.advance()
                        row = wrow + (2 * kb) + 0
                        outputs = radial_wigner_epilogue(sWig2, row, radial_group, fx, fr[0], fb)
                        if tile_base + row < edges:
                            for output_index in cutlass.range_constexpr(len(output_rows)):
                                cute.copy(
                                    sto_atom,
                                    outputs[output_index],
                                    mOutput[
                                        (tile_base_64 + row, output_rows[output_index], c4, None)
                                    ],
                                )
                        cute.autovec_copy(sRad4[(wrow + (2 * kb) + 1, c4, None)], fr[1])
                        if nd[1] != nd[0]:
                            for j in cutlass.range_constexpr(input_rows):
                                cute.copy(
                                    ldx_atom_t,
                                    mX[(cutlass.Int64(nd[1]), x_row_start + j, c4, None)],
                                    fx[j],
                                )
                        row = wrow + (2 * kb) + 1
                        outputs = radial_wigner_epilogue(sWig2, row, radial_group, fx, fr[1], fb)
                        if tile_base + row < edges:
                            for output_index in cutlass.range_constexpr(len(output_rows)):
                                cute.copy(
                                    sto_atom,
                                    outputs[output_index],
                                    mOutput[
                                        (tile_base_64 + row, output_rows[output_index], c4, None)
                                    ],
                                )
                cute.nvgpu.warpgroup.wait_group(0)
                cute.arch.sync_warp()
                cute.copy(copy_atom_r2s, tRS_r, tRS_sRad)
                cute.arch.sync_warp()

            # ---- trailing epilogue for the final group
            fb11g = cute.make_rmem_tensor((4,), self.acc_dtype)
            cute.autovec_copy(sBias4[(11, c4, None)], fb11g)
            fx12 = []
            for j in cutlass.range_constexpr(5):
                fx12.append(cute.make_rmem_tensor((4,), self.acc_dtype))  # noqa: PERF401 - Preserve qualified constexpr register-tensor construction.
            ndi12 = sNode[1 * TILE_M + wrow]
            for j in cutlass.range_constexpr(5):
                cute.copy(ldx_atom_t, mX[(cutlass.Int64(ndi12), 4 + j, c4, None)], fx12[j])
            for i0 in cutlass.range(0, 16, 2, unroll=1):
                nd12 = [cutlass.Int32(0)] * 2
                for u in cutlass.range_constexpr(2):
                    nd12[u] = sNode[1 * TILE_M + wrow + (i0) + u]
                ndp12 = sNode[1 * TILE_M + wrow + (i0) - 1]
                fr12 = []
                for u in cutlass.range_constexpr(2):
                    fr12.append(cute.make_rmem_tensor((4,), self.acc_dtype))  # noqa: PERF401 - Preserve qualified constexpr register-tensor construction.
                cute.autovec_copy(sRad4[(wrow + (i0) + 0, c4, None)], fr12[0])
                if nd12[0] != ndp12:
                    for j in cutlass.range_constexpr(5):
                        cute.copy(
                            ldx_atom_t, mX[(cutlass.Int64(nd12[0]), 4 + j, c4, None)], fx12[j]
                        )
                row12 = wrow + (i0) + 0
                fo12_0, fo12_1 = radial_wigner_epilogue(sWig2, row12, 5, fx12, fr12[0], fb11g)
                if tile_base + row12 < edges:
                    cute.copy(sto_atom, fo12_0, mM2[(tile_base_64 + row12, 1, c4, None)])
                    cute.copy(sto_atom, fo12_1, mM2[(tile_base_64 + row12, 3, c4, None)])
                cute.autovec_copy(sRad4[(wrow + (i0) + 1, c4, None)], fr12[1])
                if nd12[1] != nd12[0]:
                    for j in cutlass.range_constexpr(5):
                        cute.copy(
                            ldx_atom_t, mX[(cutlass.Int64(nd12[1]), 4 + j, c4, None)], fx12[j]
                        )
                row12 = wrow + (i0) + 1
                fo12_0, fo12_1 = radial_wigner_epilogue(sWig2, row12, 5, fx12, fr12[1], fb11g)
                if tile_base + row12 < edges:
                    cute.copy(sto_atom, fo12_0, mM2[(tile_base_64 + row12, 1, c4, None)])
                    cute.copy(sto_atom, fo12_1, mM2[(tile_base_64 + row12, 3, c4, None)])
            mainloop_pipeline.consumer_release(rel_state)


__all__ = ["RadialWignerFused"]
