# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""One-launch Ampere GEMM with independent one-warp operand pipelines."""

import math

import cutlass
import cutlass.cute as cute
import cutlass.utils
from cutlass import BFloat16, Float32
from cutlass.cute.runtime import make_fake_stream, make_fake_tensor


class WarpPipelineGemm:
    """One warp per K group; BK is the private per-group stage width."""

    def __init__(
        self, bm, bn, bk, stages, wm, wn, wk, span=128, full_m=False, rotate=False, full_n=False
    ):
        if not (wm == 1 and wn == 1):
            raise AssertionError("assertion failed: wm == 1 and wn == 1")
        if not (bm % 16 == 0 and bn % 16 == 0):
            raise AssertionError("assertion failed: bm % 16 == 0 and bn % 16 == 0")
        if not (wk in (1, 2, 4, 8) and bk in (32, 64, 128, 256)):
            raise AssertionError(
                "assertion failed: wk in (1, 2, 4, 8) and bk in (32, 64, 128, 256)"
            )
        if not (2 <= stages <= 8):
            raise AssertionError("assertion failed: 2 <= stages <= 8")
        if not (span == 0 or (span > 0 and span % 16 == 0 and (span % bk == 0 or bk % span == 0))):
            raise AssertionError(
                "assertion failed: span == 0 or (span > 0 and span % 16 == 0 and (span % bk == 0 or bk % span == 0))"
            )
        self.bm, self.bn, self.bk = bm, bn, bk
        self.stages = stages
        self.wm, self.wn, self.wk = wm, wn, wk
        self.group_threads = 32
        self.nthreads = self.group_threads * wk
        self.span = span
        self.full_m = full_m
        self.rotate = rotate
        self.full_n = full_n
        if not (32 <= self.nthreads <= 1024):
            raise AssertionError("assertion failed: 32 <= self.nthreads <= 1024")
        if not (bm % 8 == 0 and bn % 8 == 0):
            raise AssertionError("assertion failed: bm % 8 == 0 and bn % 8 == 0")

    def _smem_layout(self, rows):
        major = min(self.bk, 64)
        swizzle = cute.make_swizzle(min(int(math.log2(major // 8)), 3), 4, 3)
        atom = cute.make_layout((8, major), stride=(major, 1))
        layout = cute.tile_to_shape(atom, (rows, self.bk, self.stages, self.wk), (0, 1, 2, 3))
        return layout, swizzle

    def _g2s_copy(self, rows):
        values = 8
        cols = self.bk // values
        assert cols <= 32 and 32 % cols == 0 and rows % (32 // cols) == 0  # noqa: S101
        atom = cute.make_copy_atom(
            cute.nvgpu.cpasync.CopyG2SOp(cache_mode=cute.nvgpu.LoadCacheMode.GLOBAL),
            BFloat16,
            num_bits_per_copy=128,
        )
        return cute.make_tiled_copy_tv(
            atom,
            cute.make_layout((32 // cols, cols), stride=(cols, 1)),
            cute.make_layout((1, values)),
        )

    @cute.jit
    def __call__(self, a: cute.Tensor, b: cute.Tensor, out: cute.Tensor, stream):
        sa_layout, sa_swizzle = self._smem_layout(self.bm)
        sb_layout, sb_swizzle = self._smem_layout(self.bn)
        copy_a = self._g2s_copy(self.bm)
        copy_b = self._g2s_copy(self.bn)
        mma = cute.make_tiled_mma(
            cute.nvgpu.warp.MmaF16BF16Op(BFloat16, Float32, (16, 8, 16)),
            cute.make_layout((1, 1, 1)),
            permutation_mnk=(16, 16, 16),
        )
        self.kernel(
            a, b, out, sa_layout, sa_swizzle, sb_layout, sb_swizzle, copy_a, copy_b, mma
        ).launch(
            grid=[cute.ceil_div(a.shape[0], self.bm), cute.ceil_div(b.shape[0], self.bn), 1],
            block=[self.nthreads, 1, 1],
            stream=stream,
            preferred_smem_carveout=100,
        )

    @cute.kernel
    def kernel(
        self,
        a: cute.Tensor,
        b: cute.Tensor,
        out: cute.Tensor,
        sa_layout: cute.Layout,
        sa_swizzle: cute.Swizzle,
        sb_layout: cute.Layout,
        sb_swizzle: cute.Swizzle,
        copy_a: cute.TiledCopy,
        copy_b: cute.TiledCopy,
        mma: cute.TiledMma,
    ):
        bm, bn, bk = self.bm, self.bn, self.bk
        tid, _, _ = cute.arch.thread_idx()
        mt, nt, _ = cute.arch.block_idx()
        m = a.shape[0]
        all_ktiles = a.shape[1] // bk
        kg = tid // 32
        gt = tid % 32
        tiles_per_group = cute.ceil_div(all_ktiles, self.wk)
        first_kt = kg * tiles_per_group
        if cutlass.const_expr(all_ktiles % self.wk == 0):
            ktiles = all_ktiles // self.wk
        else:
            ktiles = all_ktiles - first_kt
            if ktiles > tiles_per_group:
                ktiles = tiles_per_group
            if ktiles < 0:
                ktiles = 0
        rotation = cutlass.Int32(0)
        if cutlass.const_expr(self.rotate):
            if ktiles > 0:
                rotation = (mt + nt + kg) % ktiles

        sc_ld = bn + 8
        sc_plane = bm * sc_ld
        sc_layout = cute.make_layout((bm, bn), stride=(sc_ld, 1))

        @cute.struct
        class SharedAB:
            a: cute.struct.Align[cute.struct.MemRange[BFloat16, cute.cosize(sa_layout)], 128]
            b: cute.struct.Align[cute.struct.MemRange[BFloat16, cute.cosize(sb_layout)], 128]

        @cute.struct
        class SharedC:
            c: cute.struct.Align[cute.struct.MemRange[Float32, self.wk * sc_plane], 128]

        allocator = cutlass.utils.SmemAllocator()
        storage = allocator.allocate(
            max(SharedAB.size_in_bytes(), SharedC.size_in_bytes()), byte_alignment=128
        )
        sa_all = SharedAB(storage).a.get_tensor(sa_layout, swizzle=sa_swizzle)
        sb_all = SharedAB(storage).b.get_tensor(sb_layout, swizzle=sb_swizzle)
        sa = sa_all[None, None, None, kg]
        sb = sb_all[None, None, None, kg]
        sc_base = SharedC(storage).c.get_tensor(sc_layout)
        sc = cute.make_tensor(sc_base.iterator + kg * sc_plane, sc_layout)

        ga = cute.local_tile(a, (bm, bk), (mt, None))
        gb = cute.local_tile(b, (bn, bk), (nt, None))
        tca = copy_a.get_slice(gt)
        tcb = copy_b.get_slice(gt)
        ag = tca.partition_S(ga)
        ash = tca.partition_D(sa)
        bg = tcb.partition_S(gb)
        bsh = tcb.partition_D(sb)
        if cutlass.const_expr(not self.full_m):
            ca = cute.local_tile(cute.make_identity_tensor(a.shape), (bm, bk), (mt, None))
            ac = tca.partition_S(ca)
            ap = cute.make_rmem_tensor(
                cute.make_layout(
                    (ag.shape[0][1], cute.size(ag, mode=[1]), cute.size(ag, mode=[2])),
                    stride=(cute.size(ag, mode=[1]), 1, 0),
                ),
                cutlass.Boolean,
            )
            for v in range(ap.shape[0]):
                for r in range(ap.shape[1]):
                    ap[v, r, 0] = cute.elem_less(ac[(0, v), r, 0, 0][0], m)
            ash.fill(0)
            cute.arch.sync_warp()
        if cutlass.const_expr(not self.full_n):
            cb = cute.local_tile(cute.make_identity_tensor(b.shape), (bn, bk), (nt, None))
            bc = tcb.partition_S(cb)
            bp = cute.make_rmem_tensor(
                cute.make_layout(
                    (bg.shape[0][1], cute.size(bg, mode=[1]), cute.size(bg, mode=[2])),
                    stride=(cute.size(bg, mode=[1]), 1, 0),
                ),
                cutlass.Boolean,
            )
            for v in range(bp.shape[0]):
                for r in range(bp.shape[1]):
                    bp[v, r, 0] = cute.elem_less(bc[(0, v), r, 0, 0][0], b.shape[0])
            if (nt + 1) * bn > b.shape[0]:
                bsh.fill(0)
                cute.arch.sync_warp()

        for stage in cutlass.range_constexpr(self.stages - 1):
            if stage < ktiles:
                global_stage = stage + rotation
                if global_stage >= ktiles:
                    global_stage = global_stage - ktiles
                global_stage = global_stage + first_kt
                if cutlass.const_expr(self.full_m):
                    cute.copy(
                        copy_a, ag[None, None, None, global_stage], ash[None, None, None, stage]
                    )
                else:
                    cute.copy(
                        copy_a,
                        ag[None, None, None, global_stage],
                        ash[None, None, None, stage],
                        pred=ap,
                    )
                if cutlass.const_expr(self.full_n):
                    cute.copy(
                        copy_b, bg[None, None, None, global_stage], bsh[None, None, None, stage]
                    )
                else:
                    cute.copy(
                        copy_b,
                        bg[None, None, None, global_stage],
                        bsh[None, None, None, stage],
                        pred=bp,
                    )
            cute.arch.cp_async_commit_group()

        tmma = mma.get_slice(gt)
        csh = tmma.partition_C(sc)
        pair_a = cute.local_tile(sa, (bm, 32, self.stages), (0, 0, 0))
        pair_b = cute.local_tile(sb, (bn, 32, self.stages), (0, 0, 0))
        ra = mma.make_fragment_A(tmma.partition_A(pair_a)[None, None, None, 0])
        rb = mma.make_fragment_B(tmma.partition_B(pair_b)[None, None, None, 0])
        accum = mma.make_fragment_C(csh)
        accum.fill(0.0)
        if cutlass.const_expr(self.span > 0):
            total = mma.make_fragment_C(csh)
            total.fill(0.0)

        ld_atom = cute.make_copy_atom(cute.nvgpu.warp.LdMatrix8x8x16bOp(False, 4), BFloat16)
        ld_a = cute.make_tiled_copy_A(ld_atom, mma)
        ld_b = cute.make_tiled_copy_B(ld_atom, mma)
        lda_thread = ld_a.get_slice(gt)
        ldb_thread = ld_b.get_slice(gt)
        sash = lda_thread.partition_S(sa)
        sbsh = ldb_thread.partition_S(sb)
        rar = lda_thread.retile(ra)
        rbr = ldb_thread.retile(rb)
        blocks = bk // 16

        cute.arch.cp_async_wait_group(self.stages - 2)
        cute.arch.sync_warp()
        if ktiles > 0:
            cute.copy(ld_a, sash[None, None, 0, 0], rar[None, None, 0])
            cute.copy(ld_b, sbsh[None, None, 0, 0], rbr[None, None, 0])
        cycles = cute.ceil_div(ktiles, self.stages)
        for cycle in range(cycles):
            for stage in cutlass.range_constexpr(self.stages):
                kt = cycle * self.stages + stage
                if kt < ktiles:
                    next_stage = (stage + 1) % self.stages
                    write_stage = (stage + self.stages - 1) % self.stages
                    for kb in cutlass.range_constexpr(blocks):
                        if cutlass.const_expr(self.span > 0 and bk >= self.span):
                            if kb % (self.span // 16) == 0:
                                accum.fill(0.0)
                        if kb == blocks - 1:
                            cute.arch.cp_async_wait_group(self.stages - 2)
                            cute.arch.sync_warp()
                            if kt + 1 < ktiles:
                                cute.copy(
                                    ld_a,
                                    sash[None, None, 0, next_stage],
                                    rar[None, None, (kb + 1) % 2],
                                )
                                cute.copy(
                                    ld_b,
                                    sbsh[None, None, 0, next_stage],
                                    rbr[None, None, (kb + 1) % 2],
                                )
                        else:
                            cute.copy(
                                ld_a, sash[None, None, kb + 1, stage], rar[None, None, (kb + 1) % 2]
                            )
                            cute.copy(
                                ld_b, sbsh[None, None, kb + 1, stage], rbr[None, None, (kb + 1) % 2]
                            )
                        if kb == 0:
                            next_kt = kt + self.stages - 1
                            if next_kt < ktiles:
                                global_kt = next_kt + rotation
                                if global_kt >= ktiles:
                                    global_kt = global_kt - ktiles
                                global_kt = global_kt + first_kt
                                if cutlass.const_expr(self.full_m):
                                    cute.copy(
                                        copy_a,
                                        ag[None, None, None, global_kt],
                                        ash[None, None, None, write_stage],
                                    )
                                else:
                                    cute.copy(
                                        copy_a,
                                        ag[None, None, None, global_kt],
                                        ash[None, None, None, write_stage],
                                        pred=ap,
                                    )
                                if cutlass.const_expr(self.full_n):
                                    cute.copy(
                                        copy_b,
                                        bg[None, None, None, global_kt],
                                        bsh[None, None, None, write_stage],
                                    )
                                else:
                                    cute.copy(
                                        copy_b,
                                        bg[None, None, None, global_kt],
                                        bsh[None, None, None, write_stage],
                                        pred=bp,
                                    )
                            cute.arch.cp_async_commit_group()
                        cute.gemm(mma, accum, ra[None, None, kb % 2], rb[None, None, kb % 2], accum)
                        if cutlass.const_expr(self.span > 0 and bk >= self.span):
                            if (kb + 1) % (self.span // 16) == 0:
                                total.store(total.load() + accum.load())
                    if cutlass.const_expr(self.span > 0 and bk < self.span):
                        if (kt + 1) % (self.span // bk) == 0 or kt + 1 == ktiles:
                            total.store(total.load() + accum.load())
                            accum.fill(0.0)
        if cutlass.const_expr(self.span > 0):
            accum.store(total.load())

        cute.arch.cp_async_wait_group(0)
        cute.arch.sync_threads()
        cute.autovec_copy(accum, csh)
        cute.arch.sync_threads()
        vectors_per_row = bn // 4
        for p in cutlass.range_constexpr(cute.ceil_div(bm * vectors_per_row, self.nthreads)):
            index = tid + p * self.nthreads
            row = index // vectors_per_row
            col = (index % vectors_per_row) * 4
            valid = index < bm * vectors_per_row
            if cutlass.const_expr(not self.full_m):
                valid = valid and mt * bm + row < m
            if cutlass.const_expr(not self.full_n):
                valid = valid and nt * bn + col < out.shape[1]
            if valid:
                offset = row * sc_ld + col
                values = cute.make_tensor(
                    (sc_base.iterator + offset).align(16), cute.make_layout((4,))
                ).load()
                for group in cutlass.range_constexpr(1, self.wk):
                    partial = cute.make_tensor(
                        (sc_base.iterator + group * sc_plane + offset).align(16),
                        cute.make_layout((4,)),
                    ).load()
                    values = values + partial
                dst = cute.make_tensor(
                    (out.iterator + (mt * bm + row) * out.stride[0] + nt * bn + col).align(16),
                    cute.make_layout((4,)),
                )
                dst.store(values)


_compiled = {}


def _choose_config(m, n, k):
    """Teacher-first warp-local configs; every in-scope shape has a path."""
    if n >= 2048 and k >= 8192 and m <= 128:
        if m <= 64:
            return (64, 32, 32, 3, 1, 1, 8, 0, True)
        return (64, 48, 32, 4, 1, 1, 4, 0, True)
    bm = 16 if m < 32 else (32 if m <= 64 else 64)
    return (bm, 32, 32, 4, 1, 1, 4, 128, True)


def launch_down(h, w, y, cfg):
    """cfg=(BM,BN,BK_PER_GROUP,stages,1,1,WK,span[,rotate])."""
    if len(h.shape) != 2 or len(w.shape) != 2 or len(y.shape) != 2:
        raise ValueError("down expects rank-two tensors")
    m, k = h.shape
    n, kw = w.shape
    if (
        m % 16
        or not 16 <= m <= 131072
        or k % 64
        or not 64 <= k <= 16384
        or n % 128
        or not 128 <= n <= 32768
        or kw != k
        or tuple(y.shape) != (m, n)
        or m * max(k, n) > 2**31
    ):
        raise ValueError("down shape outside contract scope")
    if len(cfg) not in (8, 9):
        raise ValueError("expected an eight- or nine-element tile config")
    bm, bn, bk, stages, wm, wn, wk, span = cfg[:8]
    rotate = bool(cfg[8]) if len(cfg) == 9 else False
    if k % bk:
        raise ValueError("tile does not divide K")
    shared_bytes = max(wk * (bm + bn) * bk * stages * 2, bm * (bn + 8) * wk * 4)
    if shared_bytes > 163 * 1024:
        raise ValueError("tile exceeds Ampere shared-memory capacity")
    full_m = m % bm == 0
    full_n = n % bn == 0
    key = (tuple(cfg), n, k, full_m, full_n)
    fn = _compiled.get(key)
    if fn is None:
        op = WarpPipelineGemm(*cfg[:8], full_m=full_m, full_n=full_n, rotate=rotate)
        fa = make_fake_tensor(BFloat16, (cute.sym_int(), k), stride=(k, 1), assumed_align=16)
        fb = make_fake_tensor(BFloat16, (n, k), stride=(k, 1), assumed_align=16)
        fo = make_fake_tensor(Float32, (cute.sym_int(), n), stride=(n, 1), assumed_align=16)
        fn = cute.compile(
            op,
            fa,
            fb,
            fo,
            make_fake_stream(use_tvm_ffi_env_stream=True),
            options="--enable-tvm-ffi",
        )
        _compiled[key] = fn
    fn(h, w, y)


def run_down(h, w, y, *, pdl=False):
    launch_down(h, w, y, _choose_config(h.shape[0], w.shape[0], h.shape[1]))
