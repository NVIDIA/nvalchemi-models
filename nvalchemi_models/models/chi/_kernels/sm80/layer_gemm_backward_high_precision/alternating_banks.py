# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""SM80 three_term GEMM with two alternating K32 partial banks."""

import cutlass
import cutlass.cute as cute
from entry import BF16, F32, _X3Gemm


class _X3GemmAlternating(_X3Gemm):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if not (self.gk == 32 and self.promo_k in (32, 64)):
            raise AssertionError("assertion failed: self.gk == 32 and self.promo_k in (32, 64)")
        self.pb = self.promo_k // 32

    @cute.jit
    def body(self, ma, mb, mc, sa, sb, tm, tn, ks, kt0, kt_count, tc_a, tc_b, tiled_mma):
        bm, bn, bk, st = self.bm, self.BN, self.BK, self.stages
        tidx, _, _ = cute.arch.thread_idx()
        group = tidx // self.mma_threads
        mtid = tidx % self.mma_threads
        m = ma.shape[0]
        n = mb.shape[0]
        ga = cute.local_tile(ma, (bm, bk), (tm, None))
        gb = cute.local_tile(mb, (bn, bk), (tn, None))
        gc = cute.local_tile(mc[None, None, ks], (bm, bn), (tm, tn))
        ca = cute.local_tile(cute.make_identity_tensor(ma.shape), (bm, bk), (tm, None))
        cb = cute.local_tile(cute.make_identity_tensor(mb.shape), (bn, bk), (tn, None))
        cc = cute.local_tile(cute.make_identity_tensor((m, n)), (bm, bn), (tm, tn))

        thr_a = tc_a.get_slice(tidx)
        if cutlass.const_expr(self.b_threads == self.threads):
            thr_b = tc_b.get_slice(tidx)
            b_act = True
        else:
            thr_b = tc_b.get_slice(tidx % self.b_threads)
            b_act = tidx < self.b_threads
        t_ag = thr_a.partition_S(ga)
        t_as = thr_a.partition_D(sa)
        t_ac = thr_a.partition_S(ca)
        t_bg = thr_b.partition_S(gb)
        t_bs = thr_b.partition_D(sb)
        t_bc = thr_b.partition_S(cb)

        p_a = cute.make_rmem_tensor(
            cute.make_layout(
                (t_ag.shape[0][1], cute.size(t_ag, mode=[1]), cute.size(t_ag, mode=[2])),
                stride=(cute.size(t_ag, mode=[1]), 1, 0),
            ),
            cutlass.Boolean,
        )
        p_b = cute.make_rmem_tensor(
            cute.make_layout(
                (t_bs.shape[0][1], cute.size(t_bs, mode=[1]), cute.size(t_bs, mode=[2])),
                stride=(cute.size(t_bs, mode=[1]), 1, 0),
            ),
            cutlass.Boolean,
        )
        if cutlass.const_expr(not self.full_m):
            for rv in range(p_a.shape[0]):
                for i in range(p_a.shape[1]):
                    p_a[rv, i, 0] = cute.elem_less(t_ac[(0, rv), i, 0, 0][0], m)
        if cutlass.const_expr(not self.full_n):
            for rv in range(p_b.shape[0]):
                for i in range(p_b.shape[1]):
                    p_b[rv, i, 0] = cute.elem_less(t_bc[(0, rv), i, 0, 0][0], n)

        k_index = kt0
        for s in range(st - 1):
            if s < kt_count:
                self.copy_a(tc_a, t_ag[None, None, None, k_index], t_as[None, None, None, s], p_a)
                self.copy_b(
                    tc_b, t_bg[None, None, None, k_index], t_bs[None, None, None, s], p_b, b_act
                )
            k_index = k_index + 1
            cute.arch.cp_async_commit_group()

        thr_mma = tiled_mma.get_slice(mtid)
        sa_g = cute.local_tile(sa, (bm, self.gk, st), (0, group, 0))
        sb_g = cute.local_tile(sb, (bn, self.gk, st), (0, group, 0))
        t_csa = thr_mma.partition_A(sa_g)
        t_csb = thr_mma.partition_B(sb_g)
        t_cgc = thr_mma.partition_C(gc)
        t_ccc = thr_mma.partition_C(cc)
        r_ah = tiled_mma.make_fragment_A(t_csa[None, None, None, 0])
        r_al = tiled_mma.make_fragment_A(t_csa[None, None, None, 0])
        r_au = tiled_mma.make_fragment_A(t_csa[None, None, None, 0])
        r_a32 = cute.make_rmem_tensor(r_ah.layout, F32)
        r_b = tiled_mma.make_fragment_B(t_csb[None, None, None, 0])
        acc_p = tiled_mma.make_fragment_C(t_cgc)
        acc_q = tiled_mma.make_fragment_C(t_cgc)
        acc_m = tiled_mma.make_fragment_C(t_cgc)
        acc_p.fill(0.0)
        acc_q.fill(0.0)
        acc_m.fill(0.0)

        s2r_b = cute.make_tiled_copy_B(
            cute.make_copy_atom(cute.nvgpu.warp.LdMatrix8x8x16bOp(True, 4), BF16), tiled_mma
        )
        thr_s2r_b = s2r_b.get_slice(mtid)
        t_csb_v = thr_s2r_b.partition_S(sb_g)
        r_b_v = thr_s2r_b.retile(r_b)

        pipe_read = cutlass.Int32(0)
        pipe_write = cutlass.Int32(st - 1)
        num_kb = cute.size(r_b, mode=[2])

        cute.arch.cp_async_wait_group(st - 2)
        cute.arch.sync_threads()
        t_csa_p = t_csa[None, None, None, pipe_read]
        t_csb_p = t_csb_v[None, None, None, pipe_read]
        cute.autovec_copy(t_csa_p[None, None, 0], r_a32[None, None, 0])
        cute.copy(s2r_b, t_csb_p[None, None, 0], r_b_v[None, None, 0])
        self.split(r_a32, r_ah, r_al, r_au, 0)

        pb = self.pb
        if cutlass.const_expr(pb == 1):
            k_index, pipe_read, pipe_write, t_csa_p, t_csb_p = self.ktile(
                0,
                kt_count,
                k_index,
                pipe_read,
                pipe_write,
                t_csa_p,
                t_csb_p,
                t_csa,
                t_csb_v,
                t_ag,
                t_as,
                t_bg,
                t_bs,
                p_a,
                p_b,
                tc_a,
                tc_b,
                s2r_b,
                r_a32,
                r_b_v,
                r_ah,
                r_al,
                r_au,
                r_b,
                acc_p,
                tiled_mma,
                b_act,
                num_kb,
            )
            for pair in range((kt_count - 1) // 2):
                k_index, pipe_read, pipe_write, t_csa_p, t_csb_p = self.ktile(
                    2 * pair + 1,
                    kt_count,
                    k_index,
                    pipe_read,
                    pipe_write,
                    t_csa_p,
                    t_csb_p,
                    t_csa,
                    t_csb_v,
                    t_ag,
                    t_as,
                    t_bg,
                    t_bs,
                    p_a,
                    p_b,
                    tc_a,
                    tc_b,
                    s2r_b,
                    r_a32,
                    r_b_v,
                    r_ah,
                    r_al,
                    r_au,
                    r_b,
                    acc_q,
                    tiled_mma,
                    b_act,
                    num_kb,
                )
                acc_m.store(acc_m.load() + acc_p.load())
                acc_p.fill(0.0)
                k_index, pipe_read, pipe_write, t_csa_p, t_csb_p = self.ktile(
                    2 * pair + 2,
                    kt_count,
                    k_index,
                    pipe_read,
                    pipe_write,
                    t_csa_p,
                    t_csb_p,
                    t_csa,
                    t_csb_v,
                    t_ag,
                    t_as,
                    t_bg,
                    t_bs,
                    p_a,
                    p_b,
                    tc_a,
                    tc_b,
                    s2r_b,
                    r_a32,
                    r_b_v,
                    r_ah,
                    r_al,
                    r_au,
                    r_b,
                    acc_p,
                    tiled_mma,
                    b_act,
                    num_kb,
                )
                acc_m.store(acc_m.load() + acc_q.load())
                acc_q.fill(0.0)
            if kt_count % 2 == 0:
                k_index, pipe_read, pipe_write, t_csa_p, t_csb_p = self.ktile(
                    kt_count - 1,
                    kt_count,
                    k_index,
                    pipe_read,
                    pipe_write,
                    t_csa_p,
                    t_csb_p,
                    t_csa,
                    t_csb_v,
                    t_ag,
                    t_as,
                    t_bg,
                    t_bs,
                    p_a,
                    p_b,
                    tc_a,
                    tc_b,
                    s2r_b,
                    r_a32,
                    r_b_v,
                    r_ah,
                    r_al,
                    r_au,
                    r_b,
                    acc_q,
                    tiled_mma,
                    b_act,
                    num_kb,
                )
                acc_m.store(acc_m.load() + acc_p.load())
                acc_m.store(acc_m.load() + acc_q.load())
            else:
                acc_m.store(acc_m.load() + acc_p.load())
            if cutlass.const_expr(not self.no_tail):
                acc_p.fill(0.0)
                acc_m.store(acc_m.load() + acc_p.load())
        else:
            p_first = cutlass.min(kt_count, pb)
            for kt in range(p_first):
                k_index, pipe_read, pipe_write, t_csa_p, t_csb_p = self.ktile(
                    kt,
                    kt_count,
                    k_index,
                    pipe_read,
                    pipe_write,
                    t_csa_p,
                    t_csb_p,
                    t_csa,
                    t_csb_v,
                    t_ag,
                    t_as,
                    t_bg,
                    t_bs,
                    p_a,
                    p_b,
                    tc_a,
                    tc_b,
                    s2r_b,
                    r_a32,
                    r_b_v,
                    r_ah,
                    r_al,
                    r_au,
                    r_b,
                    acc_p,
                    tiled_mma,
                    b_act,
                    num_kb,
                )
            n_pairs = (kt_count - p_first) // (2 * pb)
            for pair in range(n_pairs):
                base = pb + 2 * pb * pair
                for j in cutlass.range_constexpr(pb):
                    k_index, pipe_read, pipe_write, t_csa_p, t_csb_p = self.ktile(
                        base + j,
                        kt_count,
                        k_index,
                        pipe_read,
                        pipe_write,
                        t_csa_p,
                        t_csb_p,
                        t_csa,
                        t_csb_v,
                        t_ag,
                        t_as,
                        t_bg,
                        t_bs,
                        p_a,
                        p_b,
                        tc_a,
                        tc_b,
                        s2r_b,
                        r_a32,
                        r_b_v,
                        r_ah,
                        r_al,
                        r_au,
                        r_b,
                        acc_q,
                        tiled_mma,
                        b_act,
                        num_kb,
                    )
                acc_m.store(acc_m.load() + acc_p.load())
                acc_p.fill(0.0)
                for j in cutlass.range_constexpr(pb):
                    k_index, pipe_read, pipe_write, t_csa_p, t_csb_p = self.ktile(
                        base + pb + j,
                        kt_count,
                        k_index,
                        pipe_read,
                        pipe_write,
                        t_csa_p,
                        t_csb_p,
                        t_csa,
                        t_csb_v,
                        t_ag,
                        t_as,
                        t_bg,
                        t_bs,
                        p_a,
                        p_b,
                        tc_a,
                        tc_b,
                        s2r_b,
                        r_a32,
                        r_b_v,
                        r_ah,
                        r_al,
                        r_au,
                        r_b,
                        acc_p,
                        tiled_mma,
                        b_act,
                        num_kb,
                    )
                acc_m.store(acc_m.load() + acc_q.load())
                acc_q.fill(0.0)
            r0 = p_first + 2 * pb * n_pairs
            r_q = cutlass.min(kt_count - r0, pb)
            for kt in range(r0, r0 + r_q):
                k_index, pipe_read, pipe_write, t_csa_p, t_csb_p = self.ktile(
                    kt,
                    kt_count,
                    k_index,
                    pipe_read,
                    pipe_write,
                    t_csa_p,
                    t_csb_p,
                    t_csa,
                    t_csb_v,
                    t_ag,
                    t_as,
                    t_bg,
                    t_bs,
                    p_a,
                    p_b,
                    tc_a,
                    tc_b,
                    s2r_b,
                    r_a32,
                    r_b_v,
                    r_ah,
                    r_al,
                    r_au,
                    r_b,
                    acc_q,
                    tiled_mma,
                    b_act,
                    num_kb,
                )
            acc_m.store(acc_m.load() + acc_p.load())
            acc_p.fill(0.0)
            for kt in range(r0 + r_q, kt_count):
                k_index, pipe_read, pipe_write, t_csa_p, t_csb_p = self.ktile(
                    kt,
                    kt_count,
                    k_index,
                    pipe_read,
                    pipe_write,
                    t_csa_p,
                    t_csb_p,
                    t_csa,
                    t_csb_v,
                    t_ag,
                    t_as,
                    t_bg,
                    t_bs,
                    p_a,
                    p_b,
                    tc_a,
                    tc_b,
                    s2r_b,
                    r_a32,
                    r_b_v,
                    r_ah,
                    r_al,
                    r_au,
                    r_b,
                    acc_p,
                    tiled_mma,
                    b_act,
                    num_kb,
                )
            acc_m.store(acc_m.load() + acc_q.load())
            acc_m.store(acc_m.load() + acc_p.load())

        cute.arch.cp_async_wait_group(0)
        if cutlass.const_expr(self.kg == 1):
            self.store(acc_m, t_cgc, t_ccc, m, n, 0, cute.size(acc_m, mode=[2]))
        else:
            nacc = cute.size(acc_m)
            nper = cute.size(acc_m, mode=[2]) // self.kg
            scr = cute.make_tensor(
                cute.recast_ptr(sa.iterator, dtype=F32),
                cute.make_layout(
                    (self.mma_threads, nacc, self.kg),
                    stride=(1, self.mma_threads, self.mma_threads * nacc),
                ),
            )
            cute.arch.sync_threads()
            for gw in cutlass.range_constexpr(self.kg):
                if group == gw:
                    for i in cutlass.range_constexpr(nacc):
                        if cutlass.const_expr(i // (4 * nper) != gw):
                            scr[mtid, i, gw] = acc_m[i]
            cute.arch.sync_threads()
            for g0 in cutlass.range_constexpr(self.kg):
                if group == g0:
                    for i in cutlass.range_constexpr(4 * g0 * nper, 4 * (g0 + 1) * nper):
                        if cutlass.const_expr(g0 == 0):
                            t = acc_m[i]
                        else:
                            t = scr[mtid, i, 0]
                        for g in cutlass.range_constexpr(1, self.kg):
                            if cutlass.const_expr(g == g0):
                                t = t + acc_m[i]
                            else:
                                t = t + scr[mtid, i, g]
                        acc_p[i] = t
                    self.store(acc_p, t_cgc, t_ccc, m, n, g0 * nper, (g0 + 1) * nper)
