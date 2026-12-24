# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Single-launch Ampere BF16 GEMM, with full tiles kept in registers."""

import math

import cutlass
import cutlass.cute as cute
import cutlass.utils
from cutlass import BFloat16, Float32
from cutlass.cute.runtime import make_fake_stream, make_fake_tensor


class LargeGemm:
    def __init__(self, bm, bn, bk, stages, wm, wn, group_m=1, mma_first=False, full_m=False):
        if not (bm % (16 * wm) == 0):
            raise AssertionError("assertion failed: bm % (16 * wm) == 0")
        if not (bn % (16 * wn) == 0):
            raise AssertionError("assertion failed: bn % (16 * wn) == 0")
        if not (bk % 32 == 0 and stages >= 2):
            raise AssertionError("assertion failed: bk % 32 == 0 and stages >= 2")
        if not (group_m >= 1):
            raise AssertionError("assertion failed: group_m >= 1")
        self.bm, self.bn, self.bk = bm, bn, bk
        self.stages, self.wm, self.wn = stages, wm, wn
        self.nt = wm * wn * 32
        self.group_m = group_m
        self.mma_first = mma_first
        self.full_m = full_m

    def _smem_layout(self, rows):
        major = min(self.bk, 64)
        swizzle = cute.make_swizzle(min(int(math.log2(major // 8)), 3), 4, 3)
        layout = cute.tile_to_shape(
            cute.make_layout((8, major), stride=(major, 1)), (rows, self.bk, self.stages), (0, 1, 2)
        )
        return layout, swizzle

    def _copy(self):
        cols = self.bk // 8
        atom = cute.make_copy_atom(
            cute.nvgpu.cpasync.CopyG2SOp(cache_mode=cute.nvgpu.LoadCacheMode.GLOBAL),
            BFloat16,
            num_bits_per_copy=128,
        )
        return cute.make_tiled_copy_tv(
            atom,
            cute.make_layout((self.nt // cols, cols), stride=(cols, 1)),
            cute.make_layout((1, 8)),
        )

    @cute.jit
    def __call__(self, a: cute.Tensor, b: cute.Tensor, out: cute.Tensor, stream):
        sa_layout, sa_swizzle = self._smem_layout(self.bm)
        sb_layout, sb_swizzle = self._smem_layout(self.bn)
        cp = self._copy()
        mma = cute.make_tiled_mma(
            cute.nvgpu.warp.MmaF16BF16Op(BFloat16, Float32, (16, 8, 16)),
            cute.make_layout((self.wm, self.wn, 1)),
            permutation_mnk=(16 * self.wm, 16 * self.wn, 16),
        )
        nmt = cute.ceil_div(a.shape[0], self.bm)
        nnt = b.shape[0] // self.bn
        self.kernel(a, b, out, sa_layout, sa_swizzle, sb_layout, sb_swizzle, cp, mma).launch(
            grid=[nmt * nnt, 1, 1], block=[self.nt, 1, 1], stream=stream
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
        cp: cute.TiledCopy,
        mma: cute.TiledMma,
    ):
        bm, bn, bk = self.bm, self.bn, self.bk
        stages = self.stages
        tid, _, _ = cute.arch.thread_idx()
        pid, _, _ = cute.arch.block_idx()
        m = a.shape[0]
        ktiles = a.shape[1] // bk
        nmt = cute.ceil_div(m, bm)
        nnt = b.shape[0] // bn
        if cutlass.const_expr(self.group_m == 1):
            mt = pid // nnt
            nt = pid % nnt
        else:
            group = pid // (self.group_m * nnt)
            first_mt = group * self.group_m
            active_m = cutlass.Int32(self.group_m)
            if first_mt + active_m > nmt:
                active_m = nmt - first_mt
            local = pid % (self.group_m * nnt)
            mt = first_mt + local % active_m
            nt = local // active_m

        @cute.struct
        class SharedAB:
            a: cute.struct.Align[cute.struct.MemRange[BFloat16, cute.cosize(sa_layout)], 128]
            b: cute.struct.Align[cute.struct.MemRange[BFloat16, cute.cosize(sb_layout)], 128]

        sc_layout = cute.make_layout((bm, bn), stride=(bn + 8, 1))

        @cute.struct
        class SharedC:
            c: cute.struct.Align[cute.struct.MemRange[Float32, cute.cosize(sc_layout)], 128]

        allocator = cutlass.utils.SmemAllocator()
        if cutlass.const_expr(self.full_m):
            storage = allocator.allocate(SharedAB.size_in_bytes(), byte_alignment=128)
        else:
            storage = allocator.allocate(
                max(SharedAB.size_in_bytes(), SharedC.size_in_bytes()), byte_alignment=128
            )
        sa = SharedAB(storage).a.get_tensor(sa_layout, swizzle=sa_swizzle)
        sb = SharedAB(storage).b.get_tensor(sb_layout, swizzle=sb_swizzle)
        ga = cute.local_tile(a, (bm, bk), (mt, None))
        gb = cute.local_tile(b, (bn, bk), (nt, None))
        cpa = cp.get_slice(tid)
        ag = cpa.partition_S(ga)
        ash = cpa.partition_D(sa)
        bg = cpa.partition_S(gb)
        bsh = cpa.partition_D(sb)
        if cutlass.const_expr(not self.full_m):
            ca = cute.local_tile(cute.make_identity_tensor(a.shape), (bm, bk), (mt, None))
            ac = cpa.partition_S(ca)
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
            cute.arch.sync_threads()

        for s in cutlass.range_constexpr(stages - 1):
            if s < ktiles:
                if cutlass.const_expr(self.full_m):
                    cute.copy(cp, ag[None, None, None, s], ash[None, None, None, s])
                else:
                    cute.copy(cp, ag[None, None, None, s], ash[None, None, None, s], pred=ap)
                cute.copy(cp, bg[None, None, None, s], bsh[None, None, None, s])
            cute.arch.cp_async_commit_group()

        tmma = mma.get_slice(tid)
        gout = cute.make_tensor(
            (out.iterator + mt * bm * out.stride[0] + nt * bn).align(16),
            cute.make_layout((bm, bn), stride=(out.stride[0], 1)),
        )
        cg = tmma.partition_C(gout)
        accum = mma.make_fragment_C(cg)
        accum.fill(0.0)
        sma = tmma.partition_A(sa)
        smb = tmma.partition_B(sb)
        ra = mma.make_fragment_A(sma[None, None, None, 0])
        rb = mma.make_fragment_B(smb[None, None, None, 0])
        atom_ld = cute.make_copy_atom(cute.nvgpu.warp.LdMatrix8x8x16bOp(False, 4), BFloat16)
        lda = cute.make_tiled_copy_A(atom_ld, mma)
        ldb = cute.make_tiled_copy_B(atom_ld, mma)
        tlda = lda.get_slice(tid)
        tldb = ldb.get_slice(tid)
        asrc = tlda.partition_S(sa)
        bsrc = tldb.partition_S(sb)
        adst = tlda.retile(ra)
        bdst = tldb.retile(rb)
        blocks = cute.size(ra, mode=[2])
        read_stage = 0
        write_stage = stages - 1
        apipe = asrc[None, None, None, read_stage]
        bpipe = bsrc[None, None, None, read_stage]
        cute.arch.cp_async_wait_group(stages - 2)
        cute.arch.sync_threads()
        cute.copy(lda, apipe[None, None, 0], adst[None, None, 0])
        cute.copy(ldb, bpipe[None, None, 0], bdst[None, None, 0])
        next_kt = stages - 1
        for kt in range(ktiles):
            for kb in cutlass.range_constexpr(blocks):
                if kb == blocks - 1:
                    apipe = asrc[None, None, None, read_stage]
                    bpipe = bsrc[None, None, None, read_stage]
                    cute.arch.cp_async_wait_group(stages - 2)
                    cute.arch.sync_threads()
                kb_next = (kb + 1) % blocks
                if cutlass.const_expr(kb == blocks - 1):
                    if kt + 1 < ktiles:
                        cute.copy(lda, apipe[None, None, kb_next], adst[None, None, kb_next])
                        cute.copy(ldb, bpipe[None, None, kb_next], bdst[None, None, kb_next])
                else:
                    cute.copy(lda, apipe[None, None, kb_next], adst[None, None, kb_next])
                    cute.copy(ldb, bpipe[None, None, kb_next], bdst[None, None, kb_next])
                if cutlass.const_expr(self.mma_first):
                    cute.gemm(mma, accum, ra[None, None, kb], rb[None, None, kb], accum)
                if kb == 0:
                    if next_kt < ktiles:
                        if cutlass.const_expr(self.full_m):
                            cute.copy(
                                cp,
                                ag[None, None, None, next_kt],
                                ash[None, None, None, write_stage],
                            )
                        else:
                            cute.copy(
                                cp,
                                ag[None, None, None, next_kt],
                                ash[None, None, None, write_stage],
                                pred=ap,
                            )
                        cute.copy(
                            cp, bg[None, None, None, next_kt], bsh[None, None, None, write_stage]
                        )
                    next_kt = next_kt + 1
                    cute.arch.cp_async_commit_group()
                    write_stage = read_stage
                    read_stage = read_stage + 1
                    if read_stage == stages:
                        read_stage = 0
                if cutlass.const_expr(not self.mma_first):
                    cute.gemm(mma, accum, ra[None, None, kb], rb[None, None, kb], accum)

        if cutlass.const_expr(self.full_m):
            cute.autovec_copy(accum, cg)
        else:
            cute.arch.cp_async_wait_group(0)
            cute.arch.sync_threads()
            sc = SharedC(storage).c.get_tensor(sc_layout)
            cute.autovec_copy(accum, tmma.partition_C(sc))
            cute.arch.sync_threads()
            for p in cutlass.range_constexpr(cute.ceil_div(bm * (bn // 4), self.nt)):
                index = tid + p * self.nt
                row = index // (bn // 4)
                col = (index % (bn // 4)) * 4
                if index < bm * (bn // 4) and mt * bm + row < m:
                    values = cute.make_tensor(
                        (sc.iterator + row * (bn + 8) + col).align(16), cute.make_layout((4,))
                    ).load()
                    dst = cute.make_tensor(
                        (out.iterator + (mt * bm + row) * out.stride[0] + nt * bn + col).align(16),
                        cute.make_layout((4,)),
                    )
                    dst.store(values)


_compiled = {}


def launch_down(h, w, y, cfg):
    """cfg=(BM,BN,BK,stages,warps-M,warps-N[,group-M[,mma-first]])."""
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
        or m * k > 2**31
        or m * n > 2**31
    ):
        raise ValueError("down shape out of scope")
    cfg = tuple(cfg)
    if len(cfg) == 6:
        cfg += (1,)
    if len(cfg) not in (7, 8):
        raise ValueError("large GEMM config needs seven or eight entries")
    bm, bn, bk, stages, wm, wn, group_m = cfg[:7]
    mma_first = bool(cfg[7]) if len(cfg) == 8 else False
    if n % bn or k % bk:
        raise ValueError("GEMM tile does not divide N/K")
    full_m = m % bm == 0
    key = (n, k, cfg, full_m)
    fn = _compiled.get(key)
    if fn is None:
        kernel = LargeGemm(bm, bn, bk, stages, wm, wn, group_m, mma_first, full_m=full_m)
        fa = make_fake_tensor(BFloat16, (cute.sym_int(), k), stride=(k, 1), assumed_align=16)
        fb = make_fake_tensor(BFloat16, (n, k), stride=(k, 1), assumed_align=16)
        fy = make_fake_tensor(Float32, (cute.sym_int(), n), stride=(n, 1), assumed_align=16)
        stream = make_fake_stream(use_tvm_ffi_env_stream=True)
        fn = cute.compile(kernel, fa, fb, fy, stream, options="--enable-tvm-ffi")
        _compiled[key] = fn
    fn(h, w, y)
