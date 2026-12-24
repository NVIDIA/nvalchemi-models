# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
import cutlass.utils as utils
import cutlass.utils.hopper_helpers as sm90_utils
import torch
from cutlass.cute.nvgpu import OperandMajorMode, cpasync, warpgroup
from cutlass.cute.runtime import make_fake_stream, make_fake_tensor
from cutlass.pipeline import pipeline_init_arrive, pipeline_init_wait

SWIZZLE = 8


def _tile_coord(t, m_tiles, n_ctiles):
    grp = n_ctiles * SWIZZLE
    g = t // grp
    r = t - g * grp
    m0 = g * SWIZZLE
    h = cutlass.min(m_tiles - m0, cutlass.Int32(SWIZZLE))
    return m0 + r % h, r // h


@cute.jit
def _unit_work(unit, main_units, num_splits, k_blocks):
    tl = unit
    kb0 = cutlass.Int32(0)
    kb1 = k_blocks
    if unit >= main_units:
        v = unit - main_units
        q = v // num_splits
        tl = main_units + q
        split = v - q * num_splits
        kb0 = (split * k_blocks) // num_splits
        kb1 = ((split + 1) * k_blocks) // num_splits
    return tl, kb0, kb1


class ThreeTermGemm:
    def __init__(
        self,
        tile_n: int = 128,
        cluster_mn=(1, 1),
        promo_kblocks: int = 2,
        num_sms: int = 132,
        frag_slots: int = 4,
        regs=(40, 232),
        n_divisible: bool = False,
        raw2: bool = False,
    ):
        self.acc_dtype = cutlass.Float32
        self.bm, self.bn, self.bk = 128, tile_n, 64
        self.tile_shape_mnk = (self.bm, self.bn, self.bk)
        self.cluster_shape_mn = tuple(cluster_mn)
        self.promo_kblocks = promo_kblocks
        if not (promo_kblocks * self.bk <= 128):
            raise AssertionError()
        self.num_sms = num_sms
        if frag_slots not in (1, 2, 4):
            raise AssertionError()
        self.frag_slots = frag_slots
        self.raw2 = raw2
        if raw2:
            if frag_slots not in (2, 4):
                raise AssertionError()
        self.n_divisible = n_divisible or (128 % tile_n == 0)

        self.atom_layout_mnk = (2, 1, 1)
        self.num_mma_warp_groups = 2
        self.threads_per_wg = 128
        self.threads_per_cta = 3 * self.threads_per_wg
        self.load_warp_id = 0
        self.load_register_requirement, self.mma_register_requirement = regs
        self.smem_capacity = utils.get_smem_capacity_in_bytes("sm_90")
        self.buffer_align_bytes = 1024

    def _setup_attributes(self):
        bm, bn, bk = self.tile_shape_mnk
        self.tiled_mma = sm90_utils.make_trivial_tiled_mma(
            cutlass.BFloat16,
            cutlass.BFloat16,
            OperandMajorMode.K,
            self.b_layout.sm90_mma_major_mode(),
            self.acc_dtype,
            self.atom_layout_mnk,
            tiler_mn=(64, bn),
            a_source=warpgroup.OperandSource.RMEM,
        )
        self.epi_tiled_mma = sm90_utils.make_trivial_tiled_mma(
            cutlass.BFloat16,
            cutlass.BFloat16,
            OperandMajorMode.K,
            self.b_layout.sm90_mma_major_mode(),
            self.acc_dtype,
            (1, 1, 1),
            tiler_mn=(64, 32),
            a_source=warpgroup.OperandSource.RMEM,
        )
        self.cta_layout_mnk = cute.make_layout((*self.cluster_shape_mn, 1))
        self.num_mcast_ctas_a = self.cluster_shape_mn[1]
        self.num_mcast_ctas_b = self.cluster_shape_mn[0]
        self.is_a_mcast = self.num_mcast_ctas_a > 1
        self.is_b_mcast = self.num_mcast_ctas_b > 1

        a_atom = warpgroup.make_smem_layout_atom(
            sm90_utils.get_smem_layout_atom(utils.LayoutEnum.ROW_MAJOR, cutlass.Float32, bk),
            cutlass.Float32,
        )
        b_is_k_major = self.b_layout.sm90_mma_major_mode() == OperandMajorMode.K
        b_atom = warpgroup.make_smem_layout_atom(
            sm90_utils.get_smem_layout_atom(
                self.b_layout, cutlass.BFloat16, bk if b_is_k_major else bn
            ),
            cutlass.BFloat16,
        )
        self.epi_tiles = bn // 32
        self.epi_bufs = 3 if self.epi_tiles % 3 == 0 else 2
        if not (self.epi_tiles % self.epi_bufs == 0):
            raise AssertionError()
        self.epi_groups = self.epi_tiles // self.epi_bufs
        if not (self.epi_groups <= 2):
            raise AssertionError()
        epi_atom = warpgroup.make_smem_layout_atom(
            sm90_utils.get_smem_layout_atom(utils.LayoutEnum.ROW_MAJOR, cutlass.Float32, 32),
            cutlass.Float32,
        )
        self.epi_smem_layout_staged = cute.tile_to_shape(
            epi_atom, (64, 32, 2 * self.epi_bufs), order=(0, 1, 2)
        )
        epi_bytes = 2 * self.epi_bufs * 64 * 32 * 4
        ab_bytes = bm * bk * 4 + bn * bk * 2
        self.ab_stage = min(4, (self.smem_capacity - epi_bytes - 2048) // ab_bytes)

        self.a_smem_layout_staged = cute.tile_to_shape(
            a_atom, (bm, bk, self.ab_stage), order=(0, 1, 2)
        )
        self.b_smem_layout_staged = cute.tile_to_shape(
            b_atom, (bn, bk, self.ab_stage), order=(0, 1, 2) if b_is_k_major else (1, 0, 2)
        )

    @cute.jit
    def __call__(
        self,
        a: cute.Tensor,
        b: cute.Tensor,
        d: cute.Tensor,
        ws: cute.Tensor,
        main_units: cutlass.Int32,
        num_units: cutlass.Int32,
        num_splits: cutlass.Int32,
        grid_clusters: cutlass.Int32,
        stream,
    ):
        self.b_layout = utils.LayoutEnum.from_tensor(b)
        self._setup_attributes()

        bm, bn, bk = self.tile_shape_mnk
        a_op = (
            cpasync.CopyBulkTensorTileG2SMulticastOp()
            if self.is_a_mcast
            else cpasync.CopyBulkTensorTileG2SOp()
        )
        b_op = (
            cpasync.CopyBulkTensorTileG2SMulticastOp()
            if self.is_b_mcast
            else cpasync.CopyBulkTensorTileG2SOp()
        )
        tma_atom_a, tma_tensor_a = cpasync.make_tiled_tma_atom(
            a_op,
            a,
            cute.slice_(self.a_smem_layout_staged, (None, None, 0)),
            (bm, bk),
            num_multicast=self.num_mcast_ctas_a,
        )
        tma_atom_b, tma_tensor_b = cpasync.make_tiled_tma_atom(
            b_op,
            b,
            cute.slice_(self.b_smem_layout_staged, (None, None, 0)),
            (bn, bk),
            num_multicast=self.num_mcast_ctas_b,
        )
        tma_atom_d, tma_tensor_d = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileS2GOp(),
            d,
            cute.slice_(self.epi_smem_layout_staged, (None, None, 0)),
            (64, 32),
        )
        tma_atom_w, tma_tensor_w = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileS2GOp(),
            ws,
            cute.slice_(self.epi_smem_layout_staged, (None, None, 0)),
            (64, 32),
        )

        @cute.struct
        class SharedStorage:
            mainloop_pipeline_array_ptr: cute.struct.MemRange[cutlass.Int64, self.ab_stage * 2]
            sA: cute.struct.Align[
                cute.struct.MemRange[cutlass.Float32, cute.cosize(self.a_smem_layout_staged)],
                self.buffer_align_bytes,
            ]
            sB: cute.struct.Align[
                cute.struct.MemRange[cutlass.BFloat16, cute.cosize(self.b_smem_layout_staged)],
                self.buffer_align_bytes,
            ]
            sD: cute.struct.Align[
                cute.struct.MemRange[cutlass.Float32, cute.cosize(self.epi_smem_layout_staged)],
                self.buffer_align_bytes,
            ]

        self.shared_storage = SharedStorage

        m_tiles = cute.ceil_div(cute.ceil_div(cute.size(d, mode=[0]), bm), self.cluster_shape_mn[0])
        n_ctiles = cute.ceil_div(cute.size(d, mode=[1]), bn) // self.cluster_shape_mn[1]
        self.kernel(
            tma_atom_a,
            tma_tensor_a,
            tma_atom_b,
            tma_tensor_b,
            tma_atom_d,
            tma_tensor_d,
            tma_atom_w,
            tma_tensor_w,
            d,
            ws,
            self.tiled_mma,
            self.epi_tiled_mma,
            self.cta_layout_mnk,
            self.a_smem_layout_staged,
            self.b_smem_layout_staged,
            self.epi_smem_layout_staged,
            m_tiles,
            n_ctiles,
            main_units,
            num_units,
            num_splits,
        ).launch(
            grid=[self.cluster_shape_mn[0], self.cluster_shape_mn[1], grid_clusters],
            block=[self.threads_per_cta, 1, 1],
            cluster=(*self.cluster_shape_mn, 1),
            min_blocks_per_mp=1,
            stream=stream,
        )

    @staticmethod
    def _bf16_frag_to_f32(frag):
        u = cute.recast_tensor(frag, cutlass.Uint32)
        out = cute.make_rmem_tensor(frag.shape, cutlass.Float32)
        ou = cute.recast_tensor(out, cutlass.Uint32)
        for p in range(4):
            v = u[p]
            ou[2 * p] = v << cutlass.Uint32(16)
            ou[2 * p + 1] = v & cutlass.Uint32(0xFFFF0000)
        return out.load()

    def _split(self, sx, fh, fl, fu):
        x = sx.load()
        fh.store(x.to(cutlass.BFloat16))
        r = x - self._bf16_frag_to_f32(fh)
        fl.store(r.to(cutlass.BFloat16))
        fu.store((r - self._bf16_frag_to_f32(fl)).to(cutlass.BFloat16))

    def _split_slot(self, x, frags, slot):
        fu, fl, fh = frags
        self._split(x, fh[(None, 0, slot)], fl[(None, 0, slot)], fu[(None, 0, slot)])

    def _issue_group(self, mma_atom, acc, frags, tCrB, s, stage):
        slot = s % self.frag_slots
        warpgroup.fence()
        for i in range(3):
            cute.gemm(
                mma_atom, acc, frags[i][(None, None, slot)], tCrB[(None, None, s, stage)], acc
            )
            mma_atom.set(warpgroup.Field.ACCUMULATE, True)
        warpgroup.commit_group()

    @cute.jit
    def _epi_group(
        self,
        acc_main,
        tCsD,
        bSG_sD,
        bSG_gD,
        tma_atom_d,
        bSG_gW,
        tma_atom_w,
        pend,
        pm,
        pn,
        wg_off,
        wg_tidx,
        g: cutlass.Constexpr,
    ):
        eb = self.epi_bufs
        if wg_tidx == 0:
            cute.arch.cp_async_bulk_wait_group(0, read=True)
        cute.arch.barrier(barrier_id=1 + wg_off, number_of_threads=self.threads_per_wg)
        for b in cutlass.range_constexpr(eb):
            e = g * eb + b
            for h in cutlass.range_constexpr(2):
                for jj in cutlass.range_constexpr(4):
                    cute.autovec_copy(
                        acc_main[((None, h, 4 * e + jj), 0, 0)],
                        tCsD[((None, h, jj), 0, 0, wg_off * eb + b)],
                    )
            for h in cutlass.range_constexpr(2):
                for jj in cutlass.range_constexpr(4):
                    for c in cutlass.range_constexpr(2):
                        acc_main[((c, h, 4 * e + jj), 0, 0)] = cutlass.Float32(0.0)
        cute.arch.fence_proxy("async.shared", space="cta")
        cute.arch.barrier(barrier_id=1 + wg_off, number_of_threads=self.threads_per_wg)
        if wg_tidx == 0:
            if pend == 1:
                for b in cutlass.range_constexpr(eb):
                    cute.copy(
                        tma_atom_d,
                        bSG_sD[(None, wg_off * eb + b)],
                        bSG_gD[(None, 2 * pm + wg_off, pn * self.epi_tiles + g * eb + b)],
                    )
            else:
                for b in cutlass.range_constexpr(eb):
                    cute.copy(
                        tma_atom_w,
                        bSG_sD[(None, wg_off * eb + b)],
                        bSG_gW[(None, 2 * pm + wg_off, g * eb + b)],
                    )
            cute.arch.cp_async_bulk_commit_group()

    @cute.kernel
    def kernel(
        self,
        tma_atom_a: cute.CopyAtom,
        mA_mk: cute.Tensor,
        tma_atom_b: cute.CopyAtom,
        mB_nk: cute.Tensor,
        tma_atom_d: cute.CopyAtom,
        mD_tma: cute.Tensor,
        tma_atom_w: cute.CopyAtom,
        mW_tma: cute.Tensor,
        mD_mn: cute.Tensor,
        mW: cute.Tensor,
        tiled_mma: cute.TiledMma,
        epi_tiled_mma: cute.TiledMma,
        cta_layout_mnk: cute.Layout,
        a_smem_layout_staged: cute.ComposedLayout,
        b_smem_layout_staged: cute.ComposedLayout,
        epi_smem_layout_staged: cute.ComposedLayout,
        m_tiles: cutlass.Int32,
        n_ctiles: cutlass.Int32,
        main_units: cutlass.Int32,
        num_units: cutlass.Int32,
        num_splits: cutlass.Int32,
    ):
        bm, bn, bk = self.tile_shape_mnk
        cm, cn = self.cluster_shape_mn
        csz = cm * cn
        tidx, _, _ = cute.arch.thread_idx()
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        _, _, cluster_idx = cute.arch.block_idx()
        _, _, num_clusters = cute.arch.grid_dim()

        if warp_idx == 0:
            cpasync.prefetch_descriptor(tma_atom_a)
            cpasync.prefetch_descriptor(tma_atom_b)
            cpasync.prefetch_descriptor(tma_atom_d)
            cpasync.prefetch_descriptor(tma_atom_w)

        cta_rank_in_cluster = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
        cluster_coord_mnk = cta_layout_mnk.get_flat_coord(cta_rank_in_cluster)
        a_mcast_mask = cute.make_layout_image_mask(cta_layout_mnk, cluster_coord_mnk, mode=1)
        b_mcast_mask = cute.make_layout_image_mask(cta_layout_mnk, cluster_coord_mnk, mode=0)
        a_mcast_mask = a_mcast_mask if self.is_a_mcast else 0
        b_mcast_mask = b_mcast_mask if self.is_b_mcast else 0
        rank_m = cluster_coord_mnk[0]
        rank_n = cluster_coord_mnk[1]

        a_smem_layout = cute.slice_(a_smem_layout_staged, (None, None, 0))
        b_smem_layout = cute.slice_(b_smem_layout_staged, (None, None, 0))
        tma_copy_bytes = cute.size_in_bytes(cutlass.Float32, a_smem_layout) + cute.size_in_bytes(
            cutlass.BFloat16, b_smem_layout
        )

        smem = utils.SmemAllocator()
        storage = smem.allocate(self.shared_storage)

        producer_group = pipeline.CooperativeGroup(pipeline.Agent.Thread)
        mcast_size = self.num_mcast_ctas_a + self.num_mcast_ctas_b - 1
        consumer_arrive_cnt = mcast_size * self.num_mma_warp_groups * 4
        consumer_group = pipeline.CooperativeGroup(pipeline.Agent.Thread, consumer_arrive_cnt)
        mainloop_pipeline = pipeline.PipelineTmaAsync.create(
            barrier_storage=storage.mainloop_pipeline_array_ptr.data_ptr(),
            num_stages=self.ab_stage,
            producer_group=producer_group,
            consumer_group=consumer_group,
            tx_count=tma_copy_bytes,
            cta_layout_vmnk=cute.make_layout((1, *cta_layout_mnk.shape)),
            defer_sync=True,
        )
        pipeline_init_arrive(cluster_shape_mn=self.cluster_shape_mn, is_relaxed=True)

        sA = storage.sA.get_tensor(a_smem_layout_staged.outer, swizzle=a_smem_layout_staged.inner)
        sB = storage.sB.get_tensor(b_smem_layout_staged.outer, swizzle=b_smem_layout_staged.inner)
        sD = storage.sD.get_tensor(
            epi_smem_layout_staged.outer, swizzle=epi_smem_layout_staged.inner
        )

        gA_mk = cute.local_tile(mA_mk, (bm, bk), (None, None))
        gB_nk = cute.local_tile(mB_nk, (bn, bk), (None, None))
        gD_mn = cute.local_tile(mD_mn, (bm, bn), (None, None))
        gW = cute.local_tile(mW, (bm, bn), (None, None))

        a_cta_layout = cute.make_layout(cute.slice_(cta_layout_mnk, (0, None, 0)).shape)
        tAsA, tAgA = cpasync.tma_partition(
            tma_atom_a,
            cluster_coord_mnk[1],
            a_cta_layout,
            cute.group_modes(sA, 0, 2),
            cute.group_modes(gA_mk, 0, 2),
        )
        b_cta_layout = cute.make_layout(cute.slice_(cta_layout_mnk, (None, 0, 0)).shape)
        tBsB, tBgB = cpasync.tma_partition(
            tma_atom_b,
            cluster_coord_mnk[0],
            b_cta_layout,
            cute.group_modes(sB, 0, 2),
            cute.group_modes(gB_nk, 0, 2),
        )

        k_blocks = cute.size(gA_mk, mode=[3])
        warp_group_idx = cute.arch.make_warp_uniform(tidx // self.threads_per_wg)

        pipeline_init_wait(cluster_shape_mn=self.cluster_shape_mn)

        is_dma_warp_group = warp_group_idx == 0
        if is_dma_warp_group:
            cute.arch.setmaxregister_decrease(self.load_register_requirement)

        if warp_idx == self.load_warp_id:
            prod_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Producer, self.ab_stage
            )
            unit = cluster_idx
            while unit < num_units:
                tl, kb0, kb1 = _unit_work(unit, main_units, num_splits, k_blocks)
                m_c, n_c = _tile_coord(tl, m_tiles, n_ctiles)
                m_t = m_c * cm + rank_m
                n_t = n_c * cn + rank_n
                for kb in range(kb0, kb1):
                    mainloop_pipeline.producer_acquire(prod_state)
                    cute.copy(
                        tma_atom_a,
                        tAgA[(None, m_t, kb)],
                        tAsA[(None, prod_state.index)],
                        tma_bar_ptr=mainloop_pipeline.producer_get_barrier(prod_state),
                        mcast_mask=a_mcast_mask,
                    )
                    cute.copy(
                        tma_atom_b,
                        tBgB[(None, n_t, kb)],
                        tBsB[(None, prod_state.index)],
                        tma_bar_ptr=mainloop_pipeline.producer_get_barrier(prod_state),
                        mcast_mask=b_mcast_mask,
                    )
                    mainloop_pipeline.producer_commit(prod_state)
                    prod_state.advance()
                unit += num_clusters
            mainloop_pipeline.producer_tail(prod_state)

        if not is_dma_warp_group:
            cute.arch.setmaxregister_increase(self.mma_register_requirement)
            mma_tidx = tidx - self.threads_per_wg
            thr_mma = tiled_mma.get_slice(mma_tidx)

            row_perm = cute.make_layout(((4, 2), 2, bm // 16), stride=((2, 1), 8, 16))
            sA_p = cute.make_tensor(
                sA.iterator,
                cute.composition(
                    sA.layout,
                    (row_perm, cute.make_layout(bk), cute.make_layout(self.ab_stage)),
                ),
            )
            tCsA = thr_mma.partition_A(sA_p)
            tCsB = thr_mma.partition_B(sB)
            tCrB = tiled_mma.make_fragment_B(tCsB)
            a_frag_shape = thr_mma.partition_shape_A((bm, 16 * self.frag_slots))
            tCrAh = thr_mma.make_fragment_A(a_frag_shape)
            tCrAl = thr_mma.make_fragment_A(a_frag_shape)
            tCrAu = thr_mma.make_fragment_A(a_frag_shape)
            frags = (tCrAu, tCrAl, tCrAh)
            num_k16 = bk // 16
            wg_off = warp_group_idx - 1

            def _permute_rows(t):
                return cute.make_tensor(
                    t.iterator,
                    cute.composition(
                        t.layout,
                        (
                            row_perm,
                            cute.make_layout(bn),
                            cute.make_layout(cute.size(t, mode=[2])),
                            cute.make_layout(cute.size(t, mode=[3])),
                        ),
                    ),
                )

            tCgD = thr_mma.partition_C(_permute_rows(gD_mn))
            tCgW = thr_mma.partition_C(_permute_rows(gW))
            cute.size(mD_mn, mode=[0])
            cute.size(mD_mn, mode=[1])
            acc_shape = tCgD.shape[:3]
            acc_main = cute.make_rmem_tensor(acc_shape, self.acc_dtype)
            acc_part = cute.make_rmem_tensor(acc_shape, self.acc_dtype)

            wg_tidx = mma_tidx % self.threads_per_wg
            epi_thr = epi_tiled_mma.get_slice(wg_tidx)
            row_perm64 = cute.make_layout(((4, 2), 2, 4), stride=((2, 1), 8, 16))
            sD_p = cute.make_tensor(
                sD.iterator,
                cute.composition(
                    sD.layout,
                    (row_perm64, cute.make_layout(32), cute.make_layout(2 * self.epi_bufs)),
                ),
            )
            tCsD = epi_thr.partition_C(sD_p)
            gD_epi = cute.local_tile(mD_tma, (64, 32), (None, None))
            bSG_sD, bSG_gD = cpasync.tma_partition(
                tma_atom_d,
                0,
                cute.make_layout(1),
                cute.group_modes(sD, 0, 2),
                cute.group_modes(gD_epi, 0, 2),
            )
            gW_epi = cute.local_tile(mW_tma, (64, 32), (None, None))
            _, bSG_gW = cpasync.tma_partition(
                tma_atom_w,
                0,
                cute.make_layout(1),
                cute.group_modes(sD, 0, 2),
                cute.group_modes(gW_epi, 0, 2),
            )
            x_cur = cute.make_rmem_tensor(tCsA[(None, 0, 0, 0)].shape, cutlass.Float32)
            x_next = cute.make_rmem_tensor(tCsA[(None, 0, 0, 0)].shape, cutlass.Float32)

            cons_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, self.ab_stage
            )
            ws_tiles = ((num_units - main_units) // num_splits) * csz

            acc_main.fill(0.0)
            pend = cutlass.Int32(0)
            pm = cutlass.Int32(0)
            pn = cutlass.Int32(0)
            unit = cluster_idx
            while unit < num_units:
                _, kb0, kb1 = _unit_work(unit, main_units, num_splits, k_blocks)
                n_kb = kb1 - kb0
                for k_tile in range(n_kb):
                    mainloop_pipeline.consumer_wait(cons_state)
                    stage = cons_state.index
                    x_cur.store(tCsA[(None, 0, 0, stage)].load())
                    if cutlass.const_expr(self.raw2):
                        x_next.store(tCsA[(None, 0, 1, stage)].load())
                    self._split_slot(x_cur, frags, 0)
                    first_of_chunk = ((k_tile + wg_off) % self.promo_kblocks == 0) | (k_tile == 0)
                    epi_now = (pend != 0) & (k_tile == 0)
                    if first_of_chunk & (k_tile > 0):
                        warpgroup.wait_group(0)
                        acc_main.store(acc_main.load() + acc_part.load())
                    mma_atom = cute.make_mma_atom(tiled_mma.op)
                    mma_atom.set(warpgroup.Field.ACCUMULATE, ~first_of_chunk)
                    for s in cutlass.range_constexpr(num_k16):
                        self._issue_group(mma_atom, acc_part, frags, tCrB, s, stage)
                        if cutlass.const_expr(s % 2 == 0 and s // 2 < self.epi_groups):
                            if epi_now:
                                self._epi_group(
                                    acc_main,
                                    tCsD,
                                    bSG_sD,
                                    bSG_gD,
                                    tma_atom_d,
                                    bSG_gW,
                                    tma_atom_w,
                                    pend,
                                    pm,
                                    pn,
                                    wg_off,
                                    wg_tidx,
                                    s // 2,
                                )
                        if cutlass.const_expr(self.raw2):
                            if cutlass.const_expr(s + 2 < num_k16):
                                if cutlass.const_expr(s % 2 == 0):
                                    x_cur.store(tCsA[(None, 0, s + 2, stage)].load())
                                else:
                                    x_next.store(tCsA[(None, 0, s + 2, stage)].load())
                        else:
                            if cutlass.const_expr(s + 1 < num_k16):
                                x_cur.store(tCsA[(None, 0, s + 1, stage)].load())
                        warpgroup.wait_group(self.frag_slots - 1)
                        if cutlass.const_expr(s == max(self.frag_slots - 2, 0)):
                            if k_tile > 0:
                                mainloop_pipeline.consumer_release(
                                    pipeline.PipelineState(
                                        self.ab_stage,
                                        cutlass.Int32(0),
                                        (stage + (self.ab_stage - 1)) % self.ab_stage,
                                        cutlass.Int32(0),
                                    )
                                )
                        if cutlass.const_expr(s + 1 < num_k16):
                            if cutlass.const_expr(self.raw2 and (s + 1) % 2 == 1):
                                self._split_slot(x_next, frags, (s + 1) % self.frag_slots)
                            else:
                                self._split_slot(x_cur, frags, (s + 1) % self.frag_slots)
                    cons_state.advance()

                warpgroup.wait_group(0)
                acc_main.store(acc_main.load() + acc_part.load())
                mainloop_pipeline.consumer_release(
                    pipeline.PipelineState(
                        self.ab_stage,
                        cutlass.Int32(0),
                        (cons_state.index + (self.ab_stage - 1)) % self.ab_stage,
                        cutlass.Int32(0),
                    )
                )

                if unit < main_units:
                    m_c, n_c = _tile_coord(unit, m_tiles, n_ctiles)
                    pm = m_c * cm + rank_m
                    pn = n_c * cn + rank_n
                    pend = cutlass.Int32(1)
                else:
                    v = unit - main_units
                    tq = v // num_splits
                    split = v - tq * num_splits
                    pm = split * ws_tiles + tq * csz + rank_m + cm * rank_n
                    if cutlass.const_expr(bn == 128):
                        cute.autovec_copy(acc_main, tCgW[(None, None, None, pm, 0)])
                        acc_main.fill(0.0)
                        pend = cutlass.Int32(0)
                    else:
                        pend = cutlass.Int32(2)
                unit += num_clusters

            if pend != 0:
                for g in cutlass.range_constexpr(self.epi_groups):
                    self._epi_group(
                        acc_main,
                        tCsD,
                        bSG_sD,
                        bSG_gD,
                        tma_atom_d,
                        bSG_gW,
                        tma_atom_w,
                        pend,
                        pm,
                        pn,
                        wg_off,
                        wg_tidx,
                        g,
                    )

        if cutlass.const_expr(self.cluster_shape_mn[0] * self.cluster_shape_mn[1] > 1):
            cute.arch.cluster_arrive_relaxed()
            cute.arch.cluster_wait()
        if not is_dma_warp_group:
            if (tidx - self.threads_per_wg) % self.threads_per_wg == 0:
                cute.arch.cp_async_bulk_wait_group(0, read=False)


class ThreeTermSplitReduce:
    def __init__(self, tile_n: int):
        self.bm, self.bn = 128, tile_n
        self.rows_per_cta = 32
        self.threads = 256

    @cute.jit
    def __call__(
        self,
        ws: cute.Tensor,
        d: cute.Tensor,
        tile_begin: cutlass.Int32,
        num_tiles: cutlass.Int32,
        num_splits: cutlass.Int32,
        cm: cutlass.Int32,
        cn: cutlass.Int32,
        stream,
    ):
        m_tiles = cute.ceil_div(cute.ceil_div(cute.size(d, mode=[0]), self.bm), cm)
        n_ctiles = cute.ceil_div(cute.size(d, mode=[1]), self.bn) // cn
        self.kernel(ws, d, m_tiles, n_ctiles, tile_begin, num_tiles, num_splits, cm, cn).launch(
            grid=[num_tiles * cm * cn, self.bm // self.rows_per_cta, 1],
            block=[self.threads, 1, 1],
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        mW: cute.Tensor,
        mD: cute.Tensor,
        m_tiles: cutlass.Int32,
        n_ctiles: cutlass.Int32,
        tile_begin: cutlass.Int32,
        num_tiles: cutlass.Int32,
        num_splits: cutlass.Int32,
        cm: cutlass.Int32,
        cn: cutlass.Int32,
    ):
        bm, bn = self.bm, self.bn
        csz = cm * cn
        tidx, _, _ = cute.arch.thread_idx()
        tc, slab, _ = cute.arch.block_idx()
        tl = tc // csz
        rank = tc % csz
        m_c, n_c = _tile_coord(tile_begin + tl, m_tiles, n_ctiles)
        m_t = m_c * cm + rank % cm
        n_t = n_c * cn + rank // cm
        m_size = cute.size(mD, mode=[0])
        n_size = cute.size(mD, mode=[1])
        ws_tiles = num_tiles * csz
        acc = cute.make_rmem_tensor((1, 4), cutlass.Float32)
        part = cute.make_rmem_tensor((1, 4), cutlass.Float32)
        per_thread = self.rows_per_cta * (bn // 4) // self.threads
        for i in cutlass.range_constexpr(per_thread):
            f = tidx + i * self.threads
            row = slab * self.rows_per_cta + f // (bn // 4)
            c4 = f % (bn // 4)
            g_row = m_t * bm + row
            g_col = n_t * bn + 4 * c4
            if (g_row < m_size) & (g_col < n_size):
                acc.store(cute.local_tile(mW, (1, 4), (tc * bm + row, c4)).load())
                for s in range(1, num_splits):
                    part.store(
                        cute.local_tile(mW, (1, 4), ((s * ws_tiles + tc) * bm + row, c4)).load()
                    )
                    acc.store(acc.load() + part.load())
                cute.autovec_copy(acc, cute.local_tile(mD, (1, 4), (g_row, n_t * (bn // 4) + c4)))


_compiled = {}

_CONFIGS = {
    "n192c12": dict(tile_n=192, frag_slots=2, regs=(24, 240), cluster_mn=(1, 2), raw2=True),
    "n192c21": dict(tile_n=192, frag_slots=2, regs=(24, 240), cluster_mn=(2, 1), raw2=True),
    "n128": dict(tile_n=128, frag_slots=4, regs=(24, 240), raw2=True),
}


def _pick_config(n):
    tiles = -(-n // 192)
    if tiles * 192 > 1.05 * n:
        return "n128"
    return "n192c12" if tiles % 2 == 0 else "n192c21"


def _num_sms(device):
    return torch.cuda.get_device_properties(device).multi_processor_count


def _fake_inputs(trans, bn):
    m = cute.sym_int()
    k = cute.sym_int(divisibility=64)
    n = cute.sym_int(divisibility=128)
    a = make_fake_tensor(
        cutlass.Float32, (m, k), stride=(cute.sym_int64(divisibility=64), 1), assumed_align=16
    )
    if trans == 0:
        b = make_fake_tensor(
            cutlass.BFloat16,
            (n, k),
            stride=(cute.sym_int64(divisibility=64), 1),
            assumed_align=16,
        )
    else:
        b = make_fake_tensor(
            cutlass.BFloat16,
            (n, k),
            stride=(1, cute.sym_int64(divisibility=128)),
            assumed_align=16,
        )
    d = make_fake_tensor(
        cutlass.Float32, (m, n), stride=(cute.sym_int64(divisibility=128), 1), assumed_align=16
    )
    w = make_fake_tensor(
        cutlass.Float32, (cute.sym_int(divisibility=128), bn), stride=(bn, 1), assumed_align=16
    )
    return a, b, d, w


def compile_kernel(trans, num_sms=132, config="n192c12", **cfg):
    cfg = {**_CONFIGS[config], **cfg}
    gemm = ThreeTermGemm(num_sms=num_sms, **cfg)
    a, b, d, w = _fake_inputs(trans, cfg["tile_n"])
    return cute.compile(
        gemm,
        a,
        b,
        d,
        w,
        cutlass.Int32(0),
        cutlass.Int32(1),
        cutlass.Int32(1),
        cutlass.Int32(1),
        make_fake_stream(use_tvm_ffi_env_stream=True),
        options="--enable-tvm-ffi",
    )


def compile_reduce(bn):
    red = ThreeTermSplitReduce(bn)
    _, _, d, w = _fake_inputs(0, bn)
    return cute.compile(
        red,
        w,
        d,
        cutlass.Int32(0),
        cutlass.Int32(1),
        cutlass.Int32(2),
        cutlass.Int32(1),
        cutlass.Int32(1),
        make_fake_stream(use_tvm_ffi_env_stream=True),
        options="--enable-tvm-ffi",
    )


def _get(key, builder):
    fn = _compiled.get(key)
    if fn is None:
        fn = builder()
        _compiled[key] = fn
    return fn


def run(a, w, trans, y, check_only=False):
    t = int(trans)
    if t not in (0, 1):
        raise ValueError(f"trans must be 0 or 1, got {trans}")
    if a.dim() != 2 or w.dim() != 2 or y.dim() != 2:
        raise ValueError("a, w, y must be 2-D")
    if a.dtype != torch.float32 or w.dtype != torch.bfloat16 or y.dtype != torch.float32:
        raise ValueError("dtypes must be a fp32, w bf16, y fp32")
    M, K = a.shape
    WO, WI = w.shape
    if t == 0:
        if WI != K:
            raise ValueError("trans 0 needs w (N, K)")
        N = WO
    else:
        if WO != K:
            raise ValueError("trans 1 needs w (K, N)")
        N = WI
    if not (1 <= M <= 524288):
        raise ValueError(f"M {M} out of scope")
    if K % 64 != 0 or K < 256 or K > 16384:
        raise ValueError(f"K {K} out of scope")
    if N % 128 != 0 or N < 256 or N > 32768:
        raise ValueError(f"N {N} out of scope")
    if M * K >= 2**31 or M * N >= 2**31:
        raise ValueError("M*K / M*N out of scope")
    if tuple(y.shape) != (M, N):
        raise ValueError("y must be (M, N)")
    if not (a.is_contiguous() and w.is_contiguous() and y.is_contiguous()):
        raise ValueError("a, w, y must be contiguous")

    if check_only:
        return
    b = w if t == 0 else w.t()
    dev = a.device.index
    config = _pick_config(N)
    cfg = _CONFIGS[config]
    bn = cfg["tile_n"]
    cm, cn = cfg.get("cluster_mn", (1, 1))
    sms = _num_sms(a.device)
    gemm = _get((t, config, dev), lambda: compile_kernel(t, num_sms=sms, config=config))

    tiles = -(-(-(-M // 128)) // cm) * (-(-N // bn) // cn)
    slots = sms // (cm * cn)
    waves, rem = divmod(tiles, slots)
    k_blocks = K // 64
    splits = min(slots // rem, k_blocks // 4, 8) if rem else 1
    if splits <= 1:
        rem, splits = 0, 1
        main_tiles = tiles
    else:
        main_tiles = waves * slots
    ws = torch.empty(
        (max(splits * rem * cm * cn, 1) * 128, bn), dtype=torch.float32, device=a.device
    )
    units = main_tiles + rem * splits
    gemm(a, b, y, ws, main_tiles, units, splits, min(units, slots))
    if rem:
        red = _get(("reduce", bn, dev), lambda: compile_reduce(bn))
        red(ws, y, main_tiles, rem, splits, cm, cn)
