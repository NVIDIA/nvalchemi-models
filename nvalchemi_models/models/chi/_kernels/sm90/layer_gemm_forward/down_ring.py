# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Swapped Hopper GEMM with compile-time ring slot addresses."""

import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
import cutlass.utils as utils
import down_padded
from cutlass import BFloat16, Float32, Int32
from cutlass.cute.nvgpu import cpasync, warpgroup
from cutlass.pipeline import pipeline_init_arrive, pipeline_init_wait
from down_padded import PaddedEightRowSwapDirectGemm, _fake
from down_validate import _validate_gemm_inputs, _validate_matrix

_CACHE = {}


class StaticRingGemm(PaddedEightRowSwapDirectGemm):
    def __init__(self, bm, bn, bk, stages, k_tiles, n_cwg):
        super().__init__(bm=bm, bn=bn, bk=bk, stages=stages, n_acc=1)
        self.k_tiles = k_tiles
        if not 1 <= n_cwg <= bn // 64 or bn % (64 * n_cwg):
            raise ValueError("consumer warpgroups must divide the M64 atoms")
        if bm * bn // (128 * n_cwg) > 224:
            raise ValueError("accumulator exceeds the register budget")
        self.n_cwg = n_cwg
        self.producer_warp = 4 * n_cwg
        self.threads = 128 * n_cwg + 32

    @cute.jit
    def _load(self, loop, tw, tx, gw, gx, sw, sx, ki: Int32, phase: Int32, slot: cutlass.Constexpr):
        st = pipeline.PipelineState(self.stages, ki, Int32(slot), phase)
        loop.producer_acquire(st)
        bar = loop.producer_get_barrier(st)
        cute.copy(tw, gw[(None, ki)], sw[(None, slot)], tma_bar_ptr=bar)
        cute.copy(tx, gx[(None, ki)], sx[(None, slot)], tma_bar_ptr=bar)

    @cute.jit
    def _step(self, loop, mma, acc, rw, rx, phase: Int32, slot: cutlass.Constexpr):
        st = pipeline.PipelineState(self.stages, Int32(0), Int32(slot), phase)
        loop.consumer_wait(st)
        cute.gemm(mma, acc, rw[(None, None, None, slot)], rx[(None, None, None, slot)], acc)
        warpgroup.commit_group()
        warpgroup.wait_group(1)
        prev = pipeline.PipelineState(
            self.stages, Int32(0), Int32((slot - 1) % self.stages), phase ^ Int32(slot == 0)
        )
        loop.consumer_release(prev)

    @cute.kernel
    def kernel(
        self,
        tma_w,
        tW,
        tma_x,
        tX,
        mY,
        m: Int32,
        n: Int32,
        mma: cute.TiledMma,
        w_staged: cute.ComposedLayout,
        x_staged: cute.ComposedLayout,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        wi = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        ni, mi, _ = cute.arch.block_idx()
        if wi == self.producer_warp:
            cpasync.prefetch_descriptor(tma_w)
            cpasync.prefetch_descriptor(tma_x)
        alloc = utils.SmemAllocator()
        storage = alloc.allocate(self.shared_storage)
        sW = storage.sW.get_tensor(w_staged.outer, swizzle=w_staged.inner)
        sX = storage.sX.get_tensor(x_staged.outer, swizzle=x_staged.inner)
        loop = pipeline.PipelineTmaAsync.create(
            barrier_storage=storage.mbar.data_ptr(),
            num_stages=self.stages,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Warp, self.n_cwg * 4),
            tx_count=(self.bn + self.tma_bm) * self.bk * 2,
            cta_layout_vmnk=cute.make_layout((1, 1, 1, 1)),
            enable_multicast_signaling=True,
            defer_sync=True,
        )
        pipeline_init_arrive(cluster_shape_mn=(1, 1), is_relaxed=True)
        gW = cute.local_tile(tW, (self.bn, self.bk), (ni, None))
        gX = cute.local_tile(
            cute.domain_offset((mi * self.bm, 0), tX), (self.tma_bm, self.bk), (0, None)
        )
        sw, gw = cpasync.tma_partition(
            tma_w, 0, cute.make_layout(1), cute.group_modes(sW, 0, 2), cute.group_modes(gW, 0, 2)
        )
        sx, gx = cpasync.tma_partition(
            tma_x, 0, cute.make_layout(1), cute.group_modes(sX, 0, 2), cute.group_modes(gX, 0, 2)
        )
        pipeline_init_wait(cluster_shape_mn=(1, 1))
        if wi == self.producer_warp:
            for cycle in cutlass.range(self.k_tiles // self.stages, unroll=1):
                for j in cutlass.range_constexpr(self.stages):
                    self._load(
                        loop,
                        tma_w,
                        tma_x,
                        gw,
                        gx,
                        sw,
                        sx,
                        cycle * self.stages + j,
                        Int32(1) ^ (cycle & 1),
                        j,
                    )
            for j in cutlass.range_constexpr(self.k_tiles % self.stages):
                self._load(
                    loop,
                    tma_w,
                    tma_x,
                    gw,
                    gx,
                    sw,
                    sx,
                    Int32(self.k_tiles // self.stages * self.stages + j),
                    Int32(1 ^ ((self.k_tiles // self.stages) & 1)),
                    j,
                )
            tail = pipeline.PipelineState(
                self.stages,
                Int32(self.k_tiles),
                Int32(self.k_tiles % self.stages),
                Int32(1 ^ ((self.k_tiles // self.stages) & 1)),
            )
            loop.producer_tail(tail)
        elif wi < self.producer_warp:
            wg = cute.arch.make_warp_uniform(tidx // 128)
            thr = mma.get_slice(wg * 128)
            rw = mma.make_fragment_A(thr.partition_A(sW))
            mma_x = cute.local_tile(sX, (self.bm, self.bk, self.stages), (0, 0, 0))
            rx = mma.make_fragment_B(thr.partition_B(mma_x))
            cc = cute.make_identity_tensor((self.bn, self.bm))
            acc = cute.make_rmem_tensor(thr.partition_C(cc).shape, Float32)
            st0 = pipeline.PipelineState(self.stages, Int32(0), Int32(0), Int32(0))
            loop.consumer_wait(st0)
            warpgroup.fence()
            for kb in cutlass.range_constexpr(cute.size(rw, mode=[2])):
                mma.set(warpgroup.Field.ACCUMULATE, kb != 0)
                cute.gemm(mma, acc, rw[(None, None, kb, 0)], rx[(None, None, kb, 0)], acc)
            mma.set(warpgroup.Field.ACCUMULATE, True)
            warpgroup.commit_group()
            for j in cutlass.range_constexpr(1, self.stages):
                self._step(loop, mma, acc, rw, rx, Int32(0), j)
            for cycle in cutlass.range(1, self.k_tiles // self.stages, unroll=1):
                for j in cutlass.range_constexpr(self.stages):
                    self._step(loop, mma, acc, rw, rx, cycle & 1, j)
            for j in cutlass.range_constexpr(self.k_tiles % self.stages):
                self._step(loop, mma, acc, rw, rx, Int32((self.k_tiles // self.stages) & 1), j)
            warpgroup.wait_group(0)
            last = pipeline.PipelineState(
                self.stages,
                Int32(self.k_tiles - 1),
                Int32((self.k_tiles - 1) % self.stages),
                Int32(((self.k_tiles - 1) // self.stages) & 1),
            )
            loop.consumer_release(last)
            out = cute.make_tensor(mY.iterator, cute.make_layout((n, m), stride=(1, n)))
            tile = cute.local_tile(out, (self.bn, self.bm), (ni, mi))
            part = mma.get_slice(tidx).partition_C(tile)
            if ((ni + 1) * self.bn <= n) & ((mi + 1) * self.bm <= m):
                cute.autovec_copy(acc, part)
            else:
                coord = mma.get_slice(tidx).partition_C(cc)
                for ei in cutlass.range_constexpr(cute.size(acc)):
                    if (ni * self.bn + coord[ei][0] < n) & (mi * self.bm + coord[ei][1] < m):
                        part[ei] = acc[ei]


def run_config(h, w, y, *, bm=168, bn=64, bk=64, stages=7, n_cwg=None):
    m, n, k = _validate_gemm_inputs(h, w)
    _validate_matrix(y, m, n, "down output")
    if k % bk or k // bk < stages:
        down_padded.run_config(h, w, y, bm=bm, bn=bn, bk=bk, stages=stages, n_acc=1)
        return
    key = bm, bn, bk, stages, k // bk, bn // 64 if n_cwg is None else n_cwg
    fn = _CACHE.get(key)
    if fn is None:
        fn = cute.compile(
            StaticRingGemm(*key),
            _fake(BFloat16, 8),
            _fake(BFloat16, 8),
            _fake(Float32, 4),
            cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
            options="--enable-tvm-ffi",
        )
        _CACHE[key] = fn
    fn(h, w, y)
