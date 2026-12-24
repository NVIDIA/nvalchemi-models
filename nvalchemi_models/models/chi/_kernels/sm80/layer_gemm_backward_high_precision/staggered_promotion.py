# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""SM80 three_term GEMM with K128 bounded partials whose two N halves are promoted at staggered points: the first half is promoted after the last K32 tile of its group, the second at the first MMA of the next group, so each promotion overlaps MMAs of the other half (same 128-k ranges and fp32 add order as a single-bank K128 promotion)."""

import cutlass
import cutlass.cute as cute
from entry import BF16, F32, _X3Gemm


class _X3GemmNHalf128(_X3Gemm):
    """Stagger the two N halves' K128 promotions without another C bank."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if not (self.BN % 16 == 0 and self.gk == 32 and self.promo_k in (32, 64, 128)):
            raise AssertionError(
                "assertion failed: self.BN % 16 == 0 and self.gk == 32 and (self.promo_k in (32, 64, 128))"
            )
        if not (
            self.kg == 1 and self.no_tail and not self.two and not self.early_cp and not self.sk
        ):
            raise AssertionError(
                "assertion failed: self.kg == 1 and self.no_tail and (not self.two) and (not self.early_cp) and (not self.sk)"
            )

    @cute.jit
    def ktile_half(
        self,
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
        acc_m,
        tiled_mma,
        b_act,
        start_of_promotion: cutlass.Constexpr,
        end_of_promotion: cutlass.Constexpr,
    ):
        st = self.stages
        half_slots = cute.size(acc_p, mode=[2]) // 2
        assert cute.size(r_b, mode=[1]) == 2 * half_slots  # noqa: S101
        p_n = cute.logical_divide(acc_p, (None, None, half_slots))
        m_n = cute.logical_divide(acc_m, (None, None, half_slots))
        b_n = cute.logical_divide(r_b, (None, half_slots, None))
        p0 = p_n[None, None, (None, 0)]
        p1 = p_n[None, None, (None, 1)]
        m0 = m_n[None, None, (None, 0)]
        m1 = m_n[None, None, (None, 1)]

        if kt + st - 1 < kt_count:
            self.copy_a(
                tc_a, t_ag[None, None, None, k_index], t_as[None, None, None, pipe_write], p_a
            )
            self.copy_b(
                tc_b,
                t_bg[None, None, None, k_index],
                t_bs[None, None, None, pipe_write],
                p_b,
                b_act,
            )
        k_index = k_index + 1
        cute.arch.cp_async_commit_group()
        pipe_write = pipe_read
        pipe_read = pipe_read + 1
        if pipe_read == st:
            pipe_read = 0

        cute.gemm(tiled_mma, p0, r_ah[None, None, 0], b_n[None, (None, 0), 0], p0)
        if cutlass.const_expr(start_of_promotion):
            if kt > 0:
                m1.store(m1.load() + p1.load())
            p1.fill(0.0)
        cute.gemm(tiled_mma, p0, r_al[None, None, 0], b_n[None, (None, 0), 0], p0)
        cute.gemm(tiled_mma, p0, r_au[None, None, 0], b_n[None, (None, 0), 0], p0)
        self.split(r_a32, r_ah, r_al, r_au, 1)
        cute.gemm(tiled_mma, p0, r_ah[None, None, 1], b_n[None, (None, 0), 1], p0)
        cute.gemm(tiled_mma, p0, r_al[None, None, 1], b_n[None, (None, 0), 1], p0)
        cute.gemm(tiled_mma, p0, r_au[None, None, 1], b_n[None, (None, 0), 1], p0)

        t_csa_p = t_csa[None, None, None, pipe_read]
        t_csb_p = t_csb_v[None, None, None, pipe_read]
        cute.arch.cp_async_wait_group(st - 2)
        cute.arch.sync_threads()

        cute.gemm(tiled_mma, p1, r_ah[None, None, 0], b_n[None, (None, 1), 0], p1)
        if cutlass.const_expr(end_of_promotion):
            m0.store(m0.load() + p0.load())
            p0.fill(0.0)
        cute.gemm(tiled_mma, p1, r_al[None, None, 0], b_n[None, (None, 1), 0], p1)
        cute.gemm(tiled_mma, p1, r_au[None, None, 0], b_n[None, (None, 1), 0], p1)
        if kt + 1 < kt_count:
            cute.autovec_copy(t_csa_p[None, None, 0], r_a32[None, None, 0])
            cute.copy(s2r_b, t_csb_p[None, None, 0], r_b_v[None, None, 0])

        cute.gemm(tiled_mma, p1, r_ah[None, None, 1], b_n[None, (None, 1), 1], p1)
        if kt + 1 < kt_count:
            self.split(r_a32, r_ah, r_al, r_au, 0)
        cute.gemm(tiled_mma, p1, r_al[None, None, 1], b_n[None, (None, 1), 1], p1)
        cute.gemm(tiled_mma, p1, r_au[None, None, 1], b_n[None, (None, 1), 1], p1)
        if kt + 1 < kt_count:
            cute.autovec_copy(t_csa_p[None, None, 1], r_a32[None, None, 1])
            cute.copy(s2r_b, t_csb_p[None, None, 1], r_b_v[None, None, 1])
        return k_index, pipe_read, pipe_write, t_csa_p, t_csb_p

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
        acc_m = tiled_mma.make_fragment_C(t_cgc)
        acc_p.fill(0.0)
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
        assert num_kb == 2  # noqa: S101
        cute.autovec_copy(t_csa_p[None, None, 0], r_a32[None, None, 0])
        cute.copy(s2r_b, t_csb_p[None, None, 0], r_b_v[None, None, 0])
        cute.autovec_copy(t_csa_p[None, None, 1], r_a32[None, None, 1])
        cute.copy(s2r_b, t_csb_p[None, None, 1], r_b_v[None, None, 1])
        self.split(r_a32, r_ah, r_al, r_au, 0)

        per_promo = self.promo_k // self.gk
        n_grp = kt_count // per_promo
        for grp in range(n_grp):
            for kk in cutlass.range_constexpr(per_promo):
                k_index, pipe_read, pipe_write, t_csa_p, t_csb_p = self.ktile_half(
                    grp * per_promo + kk,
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
                    acc_m,
                    tiled_mma,
                    b_act,
                    kk == 0,
                    kk == per_promo - 1,
                )
        half_slots = cute.size(acc_p, mode=[2]) // 2
        p_n = cute.logical_divide(acc_p, (None, None, half_slots))
        m_n = cute.logical_divide(acc_m, (None, None, half_slots))
        _p0 = p_n[None, None, (None, 0)]
        p1 = p_n[None, None, (None, 1)]
        _m0 = m_n[None, None, (None, 0)]
        m1 = m_n[None, None, (None, 1)]
        m1.store(m1.load() + p1.load())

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
