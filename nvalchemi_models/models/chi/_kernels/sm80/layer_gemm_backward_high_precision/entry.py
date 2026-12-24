# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CuTe DSL (sm_80) named entries of the high-precision (three-term) layer backward GEMMs (``layer_gemm_backward_high_precision``), called through the op's entry table."""

import sys
import types

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass.cute.runtime import make_fake_stream, make_fake_tensor

try:
    from nvalchemi_models.models.chi._backends.cute.planning.contracts import BundleUnsupported
except ImportError:  # pragma: no cover

    class BundleUnsupported(Exception):
        def __init__(self, reason, code="unsupported"):
            super().__init__(reason)
            self.reason, self.code = reason, code


DH = 128
F32 = cutlass.Float32
BF16 = cutlass.BFloat16
NUM_SMS = torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count
_LIM = 1 << 31


def _v4(t, row, c):
    """(4,) view of row `row`, columns [4c, 4c + 4) of a row-major 2-D tensor."""
    return cute.local_tile(t[row, None], (4,), (c,))


def _g4(t, c):
    return cute.local_tile(t, (4,), (c,))


class _QkvRows:
    """One warp per (row, 128-column unit of P = [q | gq | k | v | gk]); q / k units: the per-head RMSNorm backward inv (wg - x inv^2 mean(wg x)), wg = d g; the rest passed through."""

    def __init__(self, warps=4):
        self.warps = warps

    @cute.jit
    def __call__(self, dq, dk, dv, dgq, dgk, qk, gq, gk, p, eps: F32, stream: cuda.CUstream):
        m = qk.shape[0]
        units = p.shape[1] // 128
        self.kernel(
            eps,
            m,
            dq.shape[0],
            dgq.shape[1],
            dq.iterator,
            dk.iterator,
            dv.iterator,
            dgq.iterator,
            dgk.iterator,
            qk.iterator,
            gq.iterator,
            gk.iterator,
            p.iterator,
        ).launch(
            grid=[m, (units + self.warps - 1) // self.warps, 1],
            block=[32 * self.warps, 1, 1],
            stream=stream,
        )

    @cute.jit
    def head(self, d3, g, qk, row, h, col0, lane, out, eps: F32):
        atom = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), F32, num_bits_per_copy=128)
        fx = cute.make_rmem_tensor((4,), F32)
        fd = cute.make_rmem_tensor((4,), F32)
        fg = cute.make_rmem_tensor((4,), F32)
        cute.copy(atom, _v4(qk, row, col0 // 4 + lane), fx)
        cute.copy(atom, cute.local_tile(d3[h, row, None], (4,), (lane,)), fd)
        cute.copy(atom, _g4(g, lane), fg)
        x = fx.load()
        wg = fd.load() * fg.load()
        sxx = cute.arch.warp_reduction_sum((x * x).reduce(cute.ReductionOp.ADD, F32(0.0), 0))
        swx = cute.arch.warp_reduction_sum((wg * x).reduce(cute.ReductionOp.ADD, F32(0.0), 0))
        inv = cute.rsqrt(sxx / F32(128.0) + eps)
        mw = inv * inv * (swx / F32(128.0))
        out.store(inv * (wg - x * mw))

    @cute.kernel
    def kernel(
        self,
        eps: F32,
        m: cutlass.Int32,
        hq: cutlass.Int32,
        gwc: cutlass.Int32,
        p_dq: cute.Pointer,
        p_dk: cute.Pointer,
        p_dv: cute.Pointer,
        p_dgq: cute.Pointer,
        p_dgk: cute.Pointer,
        p_qk: cute.Pointer,
        p_gq: cute.Pointer,
        p_gk: cute.Pointer,
        p_p: cute.Pointer,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        row, bidy, _ = cute.arch.block_idx()
        warp = tidx // 32
        lane = tidx % 32
        u = bidy * self.warps + warp
        gwc = cute.assume(gwc, divby=128)
        gw = gwc // 128
        wqk = cute.assume(hq * 2 * DH, divby=128)
        wp = cute.assume(hq * 3 * DH + 2 * gwc, divby=128)
        hl = cute.make_layout((hq, m, DH), stride=(cute.assume(m * DH, divby=128), DH, 1))
        dq = cute.make_tensor(p_dq, hl)
        dk = cute.make_tensor(p_dk, hl)
        dv = cute.make_tensor(p_dv, hl)
        dgq = cute.make_tensor(p_dgq, cute.make_layout((m, gwc), stride=(gwc, 1)))
        dgk = cute.make_tensor(p_dgk, cute.make_layout((m, gwc), stride=(gwc, 1)))
        qk = cute.make_tensor(p_qk, cute.make_layout((m, wqk), stride=(wqk, 1)))
        gq = cute.make_tensor(p_gq, cute.make_layout((DH,)))
        gk = cute.make_tensor(p_gk, cute.make_layout((DH,)))
        p = cute.make_tensor(p_p, cute.make_layout((m, wp), stride=(wp, 1)))
        units = 3 * hq + 2 * gw
        atom = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), F32, num_bits_per_copy=128)
        if u < units:
            out = cute.make_rmem_tensor((4,), F32)
            if u < hq:
                self.head(dq, gq, qk, row, u, u * 128, lane, out, eps)
            elif u < hq + gw:
                cute.copy(atom, _v4(dgq, row, (u - hq) * 32 + lane), out)
            elif u < 2 * hq + gw:
                self.head(dk, gk, qk, row, u - hq - gw, (u - gw) * 128, lane, out, eps)
            elif u < 3 * hq + gw:
                cute.copy(atom, cute.local_tile(dv[u - 2 * hq - gw, row, None], (4,), (lane,)), out)
            else:
                cute.copy(atom, _v4(dgk, row, (u - 3 * hq - gw) * 32 + lane), out)
            cute.copy(atom, out, _v4(p, row, u * 32 + lane))


class _SwigluRows:
    """One warp per (row, 128-wide block b): P[:, 256b + j] = t u s (1 + g (1 - s)), P[:, 256b + 128 + j] = t g s."""

    def __init__(self, warps=4, in_dtype=F32):
        self.warps = warps
        self.idt = in_dtype

    @cute.jit
    def __call__(self, dh, gu, p, stream: cuda.CUstream):
        m = dh.shape[0]
        nb = dh.shape[1] // 128
        self.kernel(m, dh.shape[1], dh.iterator, gu.iterator, p.iterator).launch(
            grid=[m, (nb + self.warps - 1) // self.warps, 1],
            block=[32 * self.warps, 1, 1],
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        m: cutlass.Int32,
        wi: cutlass.Int32,
        p_dh: cute.Pointer,
        p_gu: cute.Pointer,
        p_p: cute.Pointer,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        row, bidy, _ = cute.arch.block_idx()
        warp = tidx // 32
        lane = tidx % 32
        b = bidy * self.warps + warp
        wi = cute.assume(wi, divby=128)
        w2 = cute.assume(wi * 2, divby=256)
        dh = cute.make_tensor(p_dh, cute.make_layout((m, wi), stride=(wi, 1)))
        gu = cute.make_tensor(p_gu, cute.make_layout((m, w2), stride=(w2, 1)))
        p = cute.make_tensor(p_p, cute.make_layout((m, w2), stride=(w2, 1)))
        nb = wi // 128
        atom = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), F32, num_bits_per_copy=128)
        atom_in = cute.make_copy_atom(
            cute.nvgpu.CopyUniversalOp(), self.idt, num_bits_per_copy=4 * self.idt.width
        )
        if b < nb:
            ft = cute.make_rmem_tensor((4,), self.idt)
            fg = cute.make_rmem_tensor((4,), self.idt)
            fu = cute.make_rmem_tensor((4,), self.idt)
            cute.copy(atom_in, _v4(dh, row, b * 32 + lane), ft)
            cute.copy(atom_in, _v4(gu, row, b * 64 + lane), fg)
            cute.copy(atom_in, _v4(gu, row, b * 64 + 32 + lane), fu)
            t = ft.load().to(F32)
            g = fg.load().to(F32)
            s = cute.rcp(1.0 + cute.math.exp(-g, fastmath=True), approx=True, ftz=True)
            og = cute.make_rmem_tensor((4,), F32)
            ou = cute.make_rmem_tensor((4,), F32)
            ou.store(t * fu.load().to(F32) * s * (1.0 + g * (1.0 - s)))
            og.store(t * g * s)
            cute.copy(atom, ou, _v4(p, row, b * 64 + lane))
            cute.copy(atom, og, _v4(p, row, b * 64 + 32 + lane))


class _X3SwiGemm:
    """C[s] (M, D) = P[:, kslice(s)] @ W_gu[kslice(s), :] with the SwiGLU-backward operand P built in registers from the saved state (never written to memory): for the 256-row block b of W_gu (gate rows 256 b + j, up rows 256 b + 128 + j, j < 128) P_gate = t u s (1 + g (1 - s)) and P_up = t g s, with g = gu[:, 256 b + j], u = gu[:, 256 b + 128 + j], t = dh[:, 128 b + j], s = sigmoid(g)."""

    APAD = 8

    def __init__(self, bm, kg, stages, bn, promo):
        self.bm = bm
        self.wm = bm // 16
        self.kg = kg
        self.H = 16 * kg
        self.stages = stages
        self.BN = bn
        self.promo = promo
        self.mma_threads = self.wm * 32
        self.threads = self.mma_threads * kg
        nb8 = bn // 8
        tk = 1
        while nb8 * tk * 2 <= self.threads and self.H % (tk * 2) == 0:
            tk *= 2
        self.b_threads = nb8 * tk
        self.a_cols = min(self.H // 4, 8)
        self.share_b = bn >= 128
        if not (bn % 16 == 0 and nb8 % kg == 0 and self.threads % self.a_cols == 0):
            raise AssertionError(
                "assertion failed: bn % 16 == 0 and nb8 % kg == 0 and (self.threads % self.a_cols == 0)"
            )
        if not (bn * kg <= (self.H + self.APAD) * 3 * stages):
            raise AssertionError("assertion failed: bn * kg <= (self.H + self.APAD) * 3 * stages")

    @cute.jit
    def __call__(self, gu, dh, w, c, kt_per: cutlass.Int32, stream: cuda.CUstream):
        bm, bn, h, st = self.bm, self.BN, self.H, self.stages
        sa_layout = cute.make_layout(
            (bm, h, 3 * st), stride=(h + self.APAD, 1, bm * (h + self.APAD))
        )
        if cutlass.const_expr(bn % 64 == 0):
            sb_layout = cute.tile_to_shape(
                cute.make_layout((64, 8), stride=(1, 64)), (bn, 2 * h, st), (0, 1, 2)
            )
        else:
            sb_layout = cute.make_layout((bn, 2 * h, st), stride=(1, bn + 8, 2 * h * (bn + 8)))
        sb_swizzle = cute.make_swizzle(3, 4, 3)
        atom_a = cute.make_copy_atom(
            cute.nvgpu.cpasync.CopyG2SOp(cache_mode=cute.nvgpu.LoadCacheMode.GLOBAL),
            F32,
            num_bits_per_copy=128,
        )
        atom_b = cute.make_copy_atom(
            cute.nvgpu.cpasync.CopyG2SOp(cache_mode=cute.nvgpu.LoadCacheMode.GLOBAL),
            BF16,
            num_bits_per_copy=128,
        )
        tc_a = cute.make_tiled_copy_tv(
            atom_a,
            cute.make_layout((self.threads // self.a_cols, self.a_cols), stride=(self.a_cols, 1)),
            cute.make_layout((1, 4)),
        )
        tc_b = cute.make_tiled_copy_tv(
            atom_b,
            cute.make_layout((bn // 8, self.b_threads // (bn // 8)), stride=(1, bn // 8)),
            cute.make_layout((8, 1)),
        )
        op = cute.nvgpu.warp.MmaF16BF16Op(BF16, F32, (16, 8, 16))
        tiled_mma = cute.make_tiled_mma(
            op, cute.make_layout((self.wm, 1, 1)), permutation_mnk=(self.wm * 16, 16, 16)
        )
        m = gu.shape[0]
        n = w.shape[1]
        self.kernel(
            m,
            gu.shape[1],
            n,
            c.stride[1],
            kt_per,
            gu.iterator,
            dh.iterator,
            w.iterator,
            c.iterator,
            sa_layout,
            sb_layout,
            sb_swizzle,
            tc_a,
            tc_b,
            tiled_mma,
        ).launch(
            grid=[(m + bm - 1) // bm, (n + bn - 1) // bn, c.shape[0]],
            block=[self.threads, 1, 1],
            stream=stream,
        )

    @cute.jit
    def load_stage(
        self,
        kt,
        stage,
        t_gu,
        t_dh,
        t_sg,
        t_su,
        t_st,
        t_bw,
        t_sbg,
        t_sbu,
        p_a,
        p_b,
        tc_a,
        tc_b,
        b_act,
    ):
        """cp.async of fused k-tile kt (block b = kt // q, slot s): g / u tiles 2 q b + s / 2 q b + q + s of gu, t tile kt of dh, the gate / up W slabs at the g / u tiles' rows."""
        q = 128 // self.H
        b = kt // q
        ig = b * (2 * q) + (kt - b * q)
        iu = ig + q
        cute.copy(tc_a, t_gu[None, None, None, ig], t_sg[None, None, None, stage], pred=p_a)
        cute.copy(tc_a, t_gu[None, None, None, iu], t_su[None, None, None, stage], pred=p_a)
        cute.copy(tc_a, t_dh[None, None, None, kt], t_st[None, None, None, stage], pred=p_a)
        if b_act:
            cute.copy(tc_b, t_bw[None, None, None, ig], t_sbg[None, None, None, stage], pred=p_b)
            cute.copy(tc_b, t_bw[None, None, None, iu], t_sbu[None, None, None, stage], pred=p_b)

    @cute.jit
    def split(self, x, f_h, f_l, f_u):
        """Exact 3-term RNE split of an fp32 fragment, x = h + l + ul (each residual exact in fp32)."""
        r = cute.make_rmem_tensor(x.layout, F32)
        s = cute.make_rmem_tensor(x.layout, F32)
        f_h.store(x.load().to(BF16))
        p_h = cute.recast_tensor(f_h, cutlass.Int32)
        for i in cutlass.range_constexpr(cute.size(p_h)):
            w = p_h[i]
            r[2 * i] = x[2 * i] - (w << 16).bitcast(F32)
            r[2 * i + 1] = x[2 * i + 1] - (w & cutlass.Int32(-65536)).bitcast(F32)
        f_l.store(r.load().to(BF16))
        p_l = cute.recast_tensor(f_l, cutlass.Int32)
        for i in cutlass.range_constexpr(cute.size(p_l)):
            w = p_l[i]
            s[2 * i] = r[2 * i] - (w << 16).bitcast(F32)
            s[2 * i + 1] = r[2 * i + 1] - (w & cutlass.Int32(-65536)).bitcast(F32)
        f_u.store(s.load().to(BF16))

    @cute.jit
    def store(self, acc, t_cgc, t_ccc, m, n, n_lo: cutlass.Constexpr, n_hi: cutlass.Constexpr):
        atom = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), F32, num_bits_per_copy=64)
        for mi in cutlass.range_constexpr(cute.size(t_cgc, mode=[1])):
            for ni in cutlass.range_constexpr(n_lo, n_hi):
                for r in cutlass.range_constexpr(2):
                    if cute.elem_less(t_ccc[(0, r), mi, ni], (m, n)):
                        cute.copy(atom, acc[(None, r), mi, ni], t_cgc[(None, r), mi, ni])

    @cute.kernel
    def kernel(
        self,
        m: cutlass.Int32,
        kr: cutlass.Int32,
        n: cutlass.Int32,
        ldc: cutlass.Int32,
        kt_per: cutlass.Int32,
        p_gu: cute.Pointer,
        p_dh: cute.Pointer,
        p_w: cute.Pointer,
        p_c: cute.Pointer,
        sa_layout: cute.Layout,
        sb_layout: cute.Layout,
        sb_swizzle: cute.Swizzle,
        tc_a: cute.TiledCopy,
        tc_b: cute.TiledCopy,
        tiled_mma: cute.TiledMma,
    ):
        bm, bn, h, st, kg = self.bm, self.BN, self.H, self.stages, self.kg
        tidx, _, _ = cute.arch.thread_idx()
        tm, tn, ks = cute.arch.block_idx()
        _, _, ns = cute.arch.grid_dim()
        group = tidx // self.mma_threads
        mtid = tidx % self.mma_threads
        kr = cute.assume(kr, divby=256)
        n = cute.assume(n, divby=32)
        ldc = cute.assume(ldc, divby=32)
        ki = cute.assume(kr // 2, divby=128)
        mgu = cute.make_tensor(p_gu, cute.make_layout((m, kr), stride=(kr, 1)))
        mdh = cute.make_tensor(p_dh, cute.make_layout((m, ki), stride=(ki, 1)))
        mb = cute.make_tensor(p_w, cute.make_layout((n, kr), stride=(1, n)))
        mc = cute.make_tensor(p_c, cute.make_layout((m, n, ns), stride=(ldc, 1, m * ldc)))

        smem = cutlass.utils.SmemAllocator()
        sa = smem.allocate_tensor(F32, sa_layout, byte_alignment=128)
        if cutlass.const_expr(bn % 64 == 0):
            sb = smem.allocate_tensor(BF16, sb_layout, byte_alignment=128, swizzle=sb_swizzle)
        else:
            sb = smem.allocate_tensor(BF16, sb_layout, byte_alignment=128)
        sa_g = cute.local_tile(sa, (bm, h, st), (0, 0, 0))
        sa_u = cute.local_tile(sa, (bm, h, st), (0, 0, 1))
        sa_t = cute.local_tile(sa, (bm, h, st), (0, 0, 2))
        sb_g = cute.local_tile(sb, (bn, h, st), (0, 0, 0))
        sb_u = cute.local_tile(sb, (bn, h, st), (0, 1, 0))

        g_gu = cute.local_tile(mgu, (bm, h), (tm, None))
        g_dh = cute.local_tile(mdh, (bm, h), (tm, None))
        g_bw = cute.local_tile(mb, (bn, h), (tn, None))
        gc = cute.local_tile(mc[None, None, ks], (bm, bn), (tm, tn))
        ca = cute.local_tile(cute.make_identity_tensor((m, kr)), (bm, h), (tm, None))
        cb = cute.local_tile(cute.make_identity_tensor((n, kr)), (bn, h), (tn, None))
        cc = cute.local_tile(cute.make_identity_tensor((m, n)), (bm, bn), (tm, tn))

        thr_a = tc_a.get_slice(tidx)
        if cutlass.const_expr(self.b_threads == self.threads):
            thr_b = tc_b.get_slice(tidx)
            b_act = True
        else:
            thr_b = tc_b.get_slice(tidx % self.b_threads)
            b_act = tidx < self.b_threads
        t_gu = thr_a.partition_S(g_gu)
        t_dh = thr_a.partition_S(g_dh)
        t_sg = thr_a.partition_D(sa_g)
        t_su = thr_a.partition_D(sa_u)
        t_st = thr_a.partition_D(sa_t)
        t_ac = thr_a.partition_S(ca)
        t_bw = thr_b.partition_S(g_bw)
        t_sbg = thr_b.partition_D(sb_g)
        t_sbu = thr_b.partition_D(sb_u)
        t_bc = thr_b.partition_S(cb)

        p_a = cute.make_rmem_tensor(
            cute.make_layout(
                (t_gu.shape[0][1], cute.size(t_gu, mode=[1]), cute.size(t_gu, mode=[2])),
                stride=(cute.size(t_gu, mode=[1]), 1, 0),
            ),
            cutlass.Boolean,
        )
        p_b = cute.make_rmem_tensor(
            cute.make_layout(
                (t_sbg.shape[0][1], cute.size(t_sbg, mode=[1]), cute.size(t_sbg, mode=[2])),
                stride=(cute.size(t_sbg, mode=[1]), 1, 0),
            ),
            cutlass.Boolean,
        )
        for rv in range(p_a.shape[0]):
            for i in range(p_a.shape[1]):
                p_a[rv, i, 0] = cute.elem_less(t_ac[(0, rv), i, 0, 0][0], m)
        for rv in range(p_b.shape[0]):
            for i in range(p_b.shape[1]):
                p_b[rv, i, 0] = cute.elem_less(t_bc[(0, rv), i, 0, 0][0], n)

        kt_total = kr // (2 * h)
        kt0 = ks * kt_per
        kt_count = cutlass.min(kt_per, kt_total - kt0)
        for s in range(st - 1):
            if s < kt_count:
                self.load_stage(
                    kt0 + s,
                    s,
                    t_gu,
                    t_dh,
                    t_sg,
                    t_su,
                    t_st,
                    t_bw,
                    t_sbg,
                    t_sbu,
                    p_a,
                    p_b,
                    tc_a,
                    tc_b,
                    b_act,
                )
            cute.arch.cp_async_commit_group()

        thr_mma = tiled_mma.get_slice(mtid)
        t_cg = thr_mma.partition_A(cute.local_tile(sa_g, (bm, 16, st), (0, group, 0)))
        t_cu = thr_mma.partition_A(cute.local_tile(sa_u, (bm, 16, st), (0, group, 0)))
        t_ct = thr_mma.partition_A(cute.local_tile(sa_t, (bm, 16, st), (0, group, 0)))
        sbg_grp = cute.local_tile(sb_g, (bn, 16, st), (0, group, 0))
        sbu_grp = cute.local_tile(sb_u, (bn, 16, st), (0, group, 0))
        t_cgc = thr_mma.partition_C(gc)
        t_ccc = thr_mma.partition_C(cc)
        r_s = [tiled_mma.make_fragment_A(t_cg[None, None, None, 0]) for _ in range(6)]
        r_g32 = cute.make_rmem_tensor(r_s[0].layout, F32)
        r_u32 = cute.make_rmem_tensor(r_s[0].layout, F32)
        r_t32 = cute.make_rmem_tensor(r_s[0].layout, F32)
        r_pg = cute.make_rmem_tensor(r_s[0].layout, F32)
        r_pu = cute.make_rmem_tensor(r_s[0].layout, F32)
        r_bg = tiled_mma.make_fragment_B(thr_mma.partition_B(sbg_grp)[None, None, None, 0])
        r_bu = tiled_mma.make_fragment_B(thr_mma.partition_B(sbu_grp)[None, None, None, 0])
        acc_p = tiled_mma.make_fragment_C(t_cgc)
        acc_m = tiled_mma.make_fragment_C(t_cgc)
        acc_p.fill(0.0)
        acc_m.fill(0.0)
        s2r_b = cute.make_tiled_copy_B(
            cute.make_copy_atom(cute.nvgpu.warp.LdMatrix8x8x16bOp(True, 4), BF16), tiled_mma
        )
        thr_s2r_b = s2r_b.get_slice(mtid)
        t_vbg = thr_s2r_b.partition_S(sbg_grp)
        t_vbu = thr_s2r_b.partition_S(sbu_grp)
        r_bg_v = thr_s2r_b.retile(r_bg)
        r_bu_v = thr_s2r_b.retile(r_bu)

        cute.arch.cp_async_wait_group(st - 2)
        cute.arch.sync_threads()
        self.build(0, t_cg, t_cu, t_ct, t_vbg, r_g32, r_u32, r_t32, r_pg, r_pu, r_bg_v, s2r_b, True)
        self.split(r_pg, r_s[0], r_s[1], r_s[2])
        pipe = cutlass.Int32(0)
        n_grp = kt_count // self.promo
        for grp in range(n_grp):
            for kk in cutlass.range_constexpr(self.promo):
                pipe = self.mma_tile(
                    grp * self.promo + kk,
                    kt0,
                    kt_count,
                    pipe,
                    t_gu,
                    t_dh,
                    t_sg,
                    t_su,
                    t_st,
                    t_bw,
                    t_sbg,
                    t_sbu,
                    p_a,
                    p_b,
                    tc_a,
                    tc_b,
                    b_act,
                    t_cg,
                    t_cu,
                    t_ct,
                    t_vbg,
                    t_vbu,
                    r_g32,
                    r_u32,
                    r_t32,
                    r_pg,
                    r_pu,
                    r_s,
                    r_bg,
                    r_bu,
                    r_bg_v,
                    r_bu_v,
                    s2r_b,
                    tiled_mma,
                    acc_p,
                )
            acc_m.store(acc_m.load() + acc_p.load())
            acc_p.fill(0.0)
        for kt in range(n_grp * self.promo, kt_count):
            pipe = self.mma_tile(
                kt,
                kt0,
                kt_count,
                pipe,
                t_gu,
                t_dh,
                t_sg,
                t_su,
                t_st,
                t_bw,
                t_sbg,
                t_sbu,
                p_a,
                p_b,
                tc_a,
                tc_b,
                b_act,
                t_cg,
                t_cu,
                t_ct,
                t_vbg,
                t_vbu,
                r_g32,
                r_u32,
                r_t32,
                r_pg,
                r_pu,
                r_s,
                r_bg,
                r_bu,
                r_bg_v,
                r_bu_v,
                s2r_b,
                tiled_mma,
                acc_p,
            )
        acc_m.store(acc_m.load() + acc_p.load())
        cute.arch.cp_async_wait_group(0)

        if cutlass.const_expr(kg == 1):
            self.store(acc_m, t_cgc, t_ccc, m, n, 0, cute.size(acc_m, mode=[2]))
        else:
            nacc = cute.size(acc_m)
            nper = cute.size(acc_m, mode=[2]) // kg
            scr = cute.make_tensor(
                cute.recast_ptr(sa.iterator, dtype=F32),
                cute.make_layout(
                    (self.mma_threads, nacc, kg),
                    stride=(1, self.mma_threads, self.mma_threads * nacc),
                ),
            )
            cute.arch.sync_threads()
            for gw in cutlass.range_constexpr(kg):
                if group == gw:
                    for i in cutlass.range_constexpr(nacc):
                        if cutlass.const_expr(i // (4 * nper) != gw):
                            scr[mtid, i, gw] = acc_m[i]
            cute.arch.sync_threads()
            for g0 in cutlass.range_constexpr(kg):
                if group == g0:
                    for i in cutlass.range_constexpr(4 * g0 * nper, 4 * (g0 + 1) * nper):
                        if cutlass.const_expr(g0 == 0):
                            t = acc_m[i]
                        else:
                            t = scr[mtid, i, 0]
                        for g in cutlass.range_constexpr(1, kg):
                            if cutlass.const_expr(g == g0):
                                t = t + acc_m[i]
                            else:
                                t = t + scr[mtid, i, g]
                        acc_p[i] = t
                    self.store(acc_p, t_cgc, t_ccc, m, n, g0 * nper, (g0 + 1) * nper)

    @cute.jit
    def build(
        self,
        pipe,
        t_cg,
        t_cu,
        t_ct,
        t_vbg,
        r_g32,
        r_u32,
        r_t32,
        r_pg,
        r_pu,
        r_bg_v,
        s2r_b,
        with_b: cutlass.Constexpr,
    ):
        """g / u / t fragments of a stage -> P_gate, P_up (fp32, registers); optionally the stage's gate-W fragment."""
        cute.autovec_copy(t_cg[None, None, None, pipe], r_g32)
        cute.autovec_copy(t_cu[None, None, None, pipe], r_u32)
        cute.autovec_copy(t_ct[None, None, None, pipe], r_t32)
        if cutlass.const_expr(with_b):
            cute.copy(s2r_b, t_vbg[None, None, None, pipe], r_bg_v)
        g = r_g32.load()
        t = r_t32.load()
        sg = cute.rcp(
            1.0 + cute.math.exp2(g * cutlass.Float32(-1.4426950408889634), fastmath=True),
            approx=True,
            ftz=True,
        )
        gs = g * sg
        r_pg.store((t * r_u32.load()) * (sg + (gs - gs * sg)))
        r_pu.store(t * gs)

    @cute.jit
    def mma_tile(
        self,
        kt,
        kt0,
        kt_count,
        pipe,
        t_gu,
        t_dh,
        t_sg,
        t_su,
        t_st,
        t_bw,
        t_sbg,
        t_sbu,
        p_a,
        p_b,
        tc_a,
        tc_b,
        b_act,
        t_cg,
        t_cu,
        t_ct,
        t_vbg,
        t_vbu,
        r_g32,
        r_u32,
        r_t32,
        r_pg,
        r_pu,
        r_s,
        r_bg,
        r_bu,
        r_bg_v,
        r_bu_v,
        s2r_b,
        tiled_mma,
        acc_p,
    ):
        """One k-tile of one warp, entered with the gate split terms, P_up and the gate-W fragment of kt in registers: gate block (3 MMAs) while P_up is split, stage switch, then the up block (3 MMAs) while the next k-tile's operands are built and its gate block split."""
        st = self.stages
        nxt = pipe + 1
        if nxt == st:
            nxt = 0
        wr = pipe - 1
        if wr < 0:
            wr = st - 1
        if cutlass.const_expr(not self.share_b):
            cute.copy(s2r_b, t_vbu[None, None, None, pipe], r_bu_v)
        if kt + st - 1 < kt_count:
            self.load_stage(
                kt0 + kt + st - 1,
                wr,
                t_gu,
                t_dh,
                t_sg,
                t_su,
                t_st,
                t_bw,
                t_sbg,
                t_sbu,
                p_a,
                p_b,
                tc_a,
                tc_b,
                b_act,
            )
        cute.arch.cp_async_commit_group()
        cute.gemm(tiled_mma, acc_p, r_s[0], r_bg, acc_p)
        cute.gemm(tiled_mma, acc_p, r_s[1], r_bg, acc_p)
        cute.gemm(tiled_mma, acc_p, r_s[2], r_bg, acc_p)
        if cutlass.const_expr(self.share_b):
            cute.copy(s2r_b, t_vbu[None, None, None, pipe], r_bg_v)
        self.split(r_pu, r_s[3], r_s[4], r_s[5])
        cute.arch.cp_async_wait_group(st - 2)
        cute.arch.sync_threads()
        if cutlass.const_expr(self.share_b):
            if kt + 1 < kt_count:
                self.build(
                    nxt,
                    t_cg,
                    t_cu,
                    t_ct,
                    t_vbg,
                    r_g32,
                    r_u32,
                    r_t32,
                    r_pg,
                    r_pu,
                    r_bg_v,
                    s2r_b,
                    False,
                )
            cute.gemm(tiled_mma, acc_p, r_s[3], r_bg, acc_p)
            cute.gemm(tiled_mma, acc_p, r_s[4], r_bg, acc_p)
            cute.gemm(tiled_mma, acc_p, r_s[5], r_bg, acc_p)
            if kt + 1 < kt_count:
                cute.copy(s2r_b, t_vbg[None, None, None, nxt], r_bg_v)
                self.split(r_pg, r_s[0], r_s[1], r_s[2])
        else:
            if kt + 1 < kt_count:
                self.build(
                    nxt,
                    t_cg,
                    t_cu,
                    t_ct,
                    t_vbg,
                    r_g32,
                    r_u32,
                    r_t32,
                    r_pg,
                    r_pu,
                    r_bg_v,
                    s2r_b,
                    True,
                )
            cute.gemm(tiled_mma, acc_p, r_s[3], r_bu, acc_p)
            cute.gemm(tiled_mma, acc_p, r_s[4], r_bu, acc_p)
            cute.gemm(tiled_mma, acc_p, r_s[5], r_bu, acc_p)
            if kt + 1 < kt_count:
                self.split(r_pg, r_s[0], r_s[1], r_s[2])
        return nxt


class _Reduce:
    """y[m, c] (c < n0) / y2[m, c - n0] = sum_s ws[s, m, c] in split order s = 0, 1, ... Base pointers + dims only (contiguous workspace and outputs)."""

    def __init__(self, two, nsplit):
        self.two = two
        self.nsplit = nsplit

    @cute.jit
    def __call__(self, ws, y, y2, n0: cutlass.Int32, stream: cuda.CUstream):
        total = ws.shape[1] * (ws.shape[2] // 4)
        self.kernel(ws.shape[1], ws.shape[2], n0, ws.iterator, y.iterator, y2.iterator).launch(
            grid=[(total + 255) // 256, 1, 1], block=[256, 1, 1], stream=stream
        )

    @cute.kernel
    def kernel(
        self,
        m: cutlass.Int32,
        wt: cutlass.Int32,
        n0: cutlass.Int32,
        p_ws: cute.Pointer,
        p_y: cute.Pointer,
        p_y2: cute.Pointer,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        wt = cute.assume(wt, divby=32)
        n0 = cute.assume(n0, divby=32)
        n1 = cute.assume(wt - n0, divby=32)
        ws = cute.make_tensor(p_ws, cute.make_layout((self.nsplit, m, wt), stride=(m * wt, wt, 1)))
        w4 = wt // 4
        idx = bidx * 256 + tidx
        atom = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), F32, num_bits_per_copy=128)
        if idx < m * w4:
            row = idx // w4
            c = idx - row * w4
            vals = cute.make_rmem_tensor((4, self.nsplit), F32)
            acc = cute.make_rmem_tensor((4,), F32)
            for s in cutlass.range_constexpr(self.nsplit):
                cute.copy(atom, cute.local_tile(ws[s, row, None], (4,), (c,)), vals[None, s])
            acc.store(vals[None, 0].load())
            for s in cutlass.range_constexpr(1, self.nsplit):
                acc.store(acc.load() + vals[None, s].load())
            if cutlass.const_expr(self.two):
                y = cute.make_tensor(p_y, cute.make_layout((m, n0), stride=(n0, 1)))
                y2 = cute.make_tensor(p_y2, cute.make_layout((m, n1), stride=(n1, 1)))
                if c * 4 < n0:
                    cute.copy(atom, acc, _v4(y, row, c))
                else:
                    cute.copy(atom, acc, _v4(y2, row, c - n0 // 4))
            else:
                y = cute.make_tensor(p_y, cute.make_layout((m, wt), stride=(wt, 1)))
                cute.copy(atom, acc, _v4(y, row, c))


class _ReduceSK:
    """Fixed-order stream-K fixup."""

    def __init__(self, two, bm, bn):
        self.two = two
        self.bm = bm
        self.bn = bn

    @cute.jit
    def __call__(
        self,
        ws,
        y,
        y2,
        n0: cutlass.Int32,
        su: cutlass.Int32,
        chunks: cutlass.Int32,
        stream: cuda.CUstream,
    ):
        total = ws.shape[1] * (ws.shape[2] // 4)
        self.kernel(
            ws.shape[0],
            ws.shape[1],
            ws.shape[2],
            n0,
            su,
            chunks,
            ws.iterator,
            y.iterator,
            y2.iterator,
        ).launch(grid=[(total + 255) // 256, 1, 1], block=[256, 1, 1], stream=stream)

    @cute.kernel
    def kernel(
        self,
        ns: cutlass.Int32,
        m: cutlass.Int32,
        wt: cutlass.Int32,
        n0: cutlass.Int32,
        su: cutlass.Int32,
        chunks: cutlass.Int32,
        p_ws: cute.Pointer,
        p_y: cute.Pointer,
        p_y2: cute.Pointer,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        wt = cute.assume(wt, divby=32)
        n0 = cute.assume(n0, divby=32)
        n1 = cute.assume(wt - n0, divby=32)
        ws = cute.make_tensor(p_ws, cute.make_layout((ns, m, wt), stride=(m * wt, wt, 1)))
        w4 = wt // 4
        idx = bidx * 256 + tidx
        atom = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), F32, num_bits_per_copy=128)
        if idx < m * w4:
            row = idx // w4
            c = idx - row * w4
            col = c * 4
            mt = (m + self.bm - 1) // self.bm
            tn = col // self.bn
            if cutlass.const_expr(self.two):
                if col >= n0:
                    tn = (n0 + self.bn - 1) // self.bn + (col - n0) // self.bn
            tile = tn * mt + row // self.bm
            nseg = ((tile + 1) * chunks - 1) // su - (tile * chunks) // su + 1
            acc = cute.make_rmem_tensor((4,), F32)
            nxt = cute.make_rmem_tensor((4,), F32)
            cute.copy(atom, cute.local_tile(ws[0, row, None], (4,), (c,)), acc)
            for s in range(1, nseg):
                cute.copy(atom, cute.local_tile(ws[s, row, None], (4,), (c,)), nxt)
                acc.store(acc.load() + nxt.load())
            if cutlass.const_expr(self.two):
                y = cute.make_tensor(p_y, cute.make_layout((m, n0), stride=(n0, 1)))
                y2 = cute.make_tensor(p_y2, cute.make_layout((m, n1), stride=(n1, 1)))
                if col < n0:
                    cute.copy(atom, acc, _v4(y, row, c))
                else:
                    cute.copy(atom, acc, _v4(y2, row, c - n0 // 4))
            else:
                y = cute.make_tensor(p_y, cute.make_layout((m, wt), stride=(wt, 1)))
                cute.copy(atom, acc, _v4(y, row, c))


@cute.jit
def _gemm_views(m, kr, n, ldc, ns, p_a, p_w, p_c):
    """Global views of one GEMM from base pointers (A (M, K_red) and W (K_red, N) row-major and contiguous, C (M, N) rows ldc apart, split s at s * M * ldc): A (M, K_red), B = W read N-major as given (N, K_red), C (M, N, S)."""
    kr = cute.assume(kr, divby=128)
    n = cute.assume(n, divby=32)
    ldc = cute.assume(ldc, divby=32)
    ma = cute.make_tensor(p_a, cute.make_layout((m, kr), stride=(kr, 1)))
    mb = cute.make_tensor(p_w, cute.make_layout((n, kr), stride=(1, n)))
    mc = cute.make_tensor(p_c, cute.make_layout((m, n, ns), stride=(ldc, 1, m * ldc)))
    return ma, mb, mc


class _X3Gemm:
    """C[s] (M, N) = A[:, kslice(s)] (M, K_red) fp32 @ W[kslice(s), :] (K_red, N) bf16 (W row-major, N contiguous)."""

    APAD = 8

    def __init__(
        self,
        bm,
        warps_m,
        kgroups,
        stages,
        two,
        no_tail,
        gk=32,
        bn=128,
        kt_static=0,
        early_cp=False,
        promo_k=32,
        full_m=False,
        full_n=False,
        sk=False,
    ):
        self.sk = sk
        self.BN = bn
        self.bm = bm
        self.wm = warps_m
        self.wn = 1
        self.kg = kgroups
        self.gk = gk
        self.BK = gk * kgroups
        self.stages = stages
        self.two = two
        self.no_tail = no_tail
        self.kt_static = kt_static
        self.early_cp = early_cp
        self.promo_k = promo_k
        self.full_m = full_m
        self.full_n = full_n
        self.mma_threads = self.wm * self.wn * 32
        self.threads = self.mma_threads * kgroups
        nb8 = bn // 8
        tk = 1
        while nb8 * tk * 2 <= self.threads and self.BK % (tk * 2) == 0:
            tk *= 2
        self.b_threads = nb8 * tk
        if not (bn % 16 == 0 and (bn // 8) % kgroups == 0 and self.BK % tk == 0):
            raise AssertionError(
                "assertion failed: bn % 16 == 0 and bn // 8 % kgroups == 0 and (self.BK % tk == 0)"
            )
        if not (kgroups == 1 or bn * kgroups <= (self.BK + self.APAD) * stages):
            raise AssertionError(
                "assertion failed: kgroups == 1 or bn * kgroups <= (self.BK + self.APAD) * stages"
            )

    @cute.jit
    def __call__(
        self,
        ma,
        mw0,
        mc0,
        mw1,
        mc1,
        nt0: cutlass.Int32,
        kt_per: cutlass.Int32,
        su: cutlass.Int32,
        ncta: cutlass.Int32,
        stream: cuda.CUstream,
    ):
        bm, bn, bk, st = self.bm, self.BN, self.BK, self.stages
        sa_layout = cute.make_layout(
            (bm, bk, st), stride=(bk + self.APAD, 1, bm * (bk + self.APAD))
        )
        if cutlass.const_expr(bn % 64 == 0):
            sb_atom = cute.make_layout((64, 8), stride=(1, 64))
            sb_layout = cute.tile_to_shape(sb_atom, (bn, bk, st), (0, 1, 2))
        else:
            sb_layout = cute.make_layout((bn, bk, st), stride=(1, bn + 8, bk * (bn + 8)))
        sb_swizzle = cute.make_swizzle(3, 4, 3)

        atom_a = cute.make_copy_atom(
            cute.nvgpu.cpasync.CopyG2SOp(cache_mode=cute.nvgpu.LoadCacheMode.GLOBAL),
            F32,
            num_bits_per_copy=128,
        )
        atom_b = cute.make_copy_atom(
            cute.nvgpu.cpasync.CopyG2SOp(cache_mode=cute.nvgpu.LoadCacheMode.GLOBAL),
            BF16,
            num_bits_per_copy=128,
        )
        tc_a = cute.make_tiled_copy_tv(
            atom_a,
            cute.make_layout((self.threads // 8, 8), stride=(8, 1)),
            cute.make_layout((1, 4)),
        )
        tc_b = cute.make_tiled_copy_tv(
            atom_b,
            cute.make_layout((bn // 8, self.b_threads // (bn // 8)), stride=(1, bn // 8)),
            cute.make_layout((8, 1)),
        )
        op = cute.nvgpu.warp.MmaF16BF16Op(BF16, F32, (16, 8, 16))
        tiled_mma = cute.make_tiled_mma(
            op,
            cute.make_layout((self.wm, self.wn, 1)),
            permutation_mnk=(self.wm * 16, self.wn * 16, 16),
        )
        m = ma.shape[0]
        nt = nt0
        if cutlass.const_expr(self.two):
            nt = nt0 + (mw1.shape[1] + bn - 1) // bn
        grid = [(m + bm - 1) // bm, nt, mc0.shape[0]]
        if cutlass.const_expr(self.sk):
            grid = [ncta, 1, 1]
        self.kernel(
            m,
            ma.shape[1],
            mw0.shape[1],
            mw1.shape[1],
            mc0.stride[1],
            mc1.stride[1],
            nt0,
            kt_per,
            su,
            mc0.shape[0],
            ma.iterator,
            mw0.iterator,
            mc0.iterator,
            mw1.iterator,
            mc1.iterator,
            sa_layout,
            sb_layout,
            sb_swizzle,
            tc_a,
            tc_b,
            tiled_mma,
        ).launch(grid=grid, block=[self.threads, 1, 1], stream=stream)

    @cute.kernel
    def kernel(
        self,
        m: cutlass.Int32,
        kr: cutlass.Int32,
        n0: cutlass.Int32,
        n1: cutlass.Int32,
        ldc0: cutlass.Int32,
        ldc1: cutlass.Int32,
        nt0: cutlass.Int32,
        kt_per: cutlass.Int32,
        su: cutlass.Int32,
        ns: cutlass.Int32,
        p_a: cute.Pointer,
        p_w0: cute.Pointer,
        p_c0: cute.Pointer,
        p_w1: cute.Pointer,
        p_c1: cute.Pointer,
        sa_layout: cute.Layout,
        sb_layout: cute.Layout,
        sb_swizzle: cute.Swizzle,
        tc_a: cute.TiledCopy,
        tc_b: cute.TiledCopy,
        tiled_mma: cute.TiledMma,
    ):
        bidx, bidy, bidz = cute.arch.block_idx()
        ma, mb0, mc0 = _gemm_views(m, kr, n0, ldc0, ns, p_a, p_w0, p_c0)
        _, mb1, mc1 = _gemm_views(m, kr, n1, ldc1, ns, p_a, p_w1, p_c1)
        smem = cutlass.utils.SmemAllocator()
        sa = smem.allocate_tensor(F32, sa_layout, byte_alignment=128)
        if cutlass.const_expr(self.BN % 64 == 0):
            sb = smem.allocate_tensor(BF16, sb_layout, byte_alignment=128, swizzle=sb_swizzle)
        else:
            sb = smem.allocate_tensor(BF16, sb_layout, byte_alignment=128)
        if cutlass.const_expr(self.sk):
            mt = (m + self.bm - 1) // self.bm
            chunks = kr // 128
            nt = nt0
            if cutlass.const_expr(self.two):
                nt = nt0 + (n1 + self.BN - 1) // self.BN
            total = mt * nt * chunks
            start = bidx * su
            end = cutlass.min(start + su, total)
            tile_first = start // chunks
            nseg = (end - 1) // chunks - tile_first + 1
            kpc = 128 // self.BK
            for sg in range(nseg):
                tile = tile_first + sg
                lo = cutlass.max(start, tile * chunks) - tile * chunks
                hi = cutlass.min(end, (tile + 1) * chunks) - tile * chunks
                slot = bidx - (tile * chunks) // su
                tm = tile % mt
                tn = tile // mt
                if cutlass.const_expr(self.two):
                    if tn < nt0:
                        self.body(
                            ma,
                            mb0,
                            mc0,
                            sa,
                            sb,
                            tm,
                            tn,
                            slot,
                            lo * kpc,
                            (hi - lo) * kpc,
                            tc_a,
                            tc_b,
                            tiled_mma,
                        )
                    else:
                        self.body(
                            ma,
                            mb1,
                            mc1,
                            sa,
                            sb,
                            tm,
                            tn - nt0,
                            slot,
                            lo * kpc,
                            (hi - lo) * kpc,
                            tc_a,
                            tc_b,
                            tiled_mma,
                        )
                else:
                    self.body(
                        ma,
                        mb0,
                        mc0,
                        sa,
                        sb,
                        tm,
                        tn,
                        slot,
                        lo * kpc,
                        (hi - lo) * kpc,
                        tc_a,
                        tc_b,
                        tiled_mma,
                    )
                cute.arch.sync_threads()
        else:
            if cutlass.const_expr(self.kt_static > 0):
                kt0 = bidz * self.kt_static
                kt_count = self.kt_static
            else:
                kt_total = kr // self.BK
                kt0 = bidz * kt_per
                kt_count = cutlass.min(kt_per, kt_total - kt0)
            if cutlass.const_expr(self.two):
                if bidy < nt0:
                    self.body(
                        ma, mb0, mc0, sa, sb, bidx, bidy, bidz, kt0, kt_count, tc_a, tc_b, tiled_mma
                    )
                else:
                    self.body(
                        ma,
                        mb1,
                        mc1,
                        sa,
                        sb,
                        bidx,
                        bidy - nt0,
                        bidz,
                        kt0,
                        kt_count,
                        tc_a,
                        tc_b,
                        tiled_mma,
                    )
            else:
                self.body(
                    ma, mb0, mc0, sa, sb, bidx, bidy, bidz, kt0, kt_count, tc_a, tc_b, tiled_mma
                )

    @cute.jit
    def store(self, acc, t_cgc, t_ccc, m, n, n_lo: cutlass.Constexpr, n_hi: cutlass.Constexpr):
        """Predicated 64-bit stores of the accumulator's (row, 2 adjacent columns) pairs (N is even), n8 tiles [n_lo, n_hi)."""
        atom = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), F32, num_bits_per_copy=64)
        for mi in cutlass.range_constexpr(cute.size(t_cgc, mode=[1])):
            for ni in cutlass.range_constexpr(n_lo, n_hi):
                for r in cutlass.range_constexpr(2):
                    if cutlass.const_expr(self.full_m and self.full_n):
                        cute.copy(atom, acc[(None, r), mi, ni], t_cgc[(None, r), mi, ni])
                    else:
                        if cute.elem_less(t_ccc[(0, r), mi, ni], (m, n)):
                            cute.copy(atom, acc[(None, r), mi, ni], t_cgc[(None, r), mi, ni])

    @cute.jit
    def split(self, r_a32, r_ah, r_al, r_au, kb):
        """Exact 3-term split of an fp32 fragment (RNE): x = h + l + ul, every residual exact in fp32."""
        x = r_a32[None, None, kb]
        r = cute.make_rmem_tensor(x.layout, F32)
        s = cute.make_rmem_tensor(x.layout, F32)
        f_h = r_ah[None, None, kb]
        f_l = r_al[None, None, kb]
        f_h.store(x.load().to(BF16))
        p_h = cute.recast_tensor(f_h, cutlass.Int32)
        for i in cutlass.range_constexpr(cute.size(p_h)):
            w = p_h[i]
            r[2 * i] = x[2 * i] - (w << 16).bitcast(F32)
            r[2 * i + 1] = x[2 * i + 1] - (w & cutlass.Int32(-65536)).bitcast(F32)
        f_l.store(r.load().to(BF16))
        p_l = cute.recast_tensor(f_l, cutlass.Int32)
        for i in cutlass.range_constexpr(cute.size(p_l)):
            w = p_l[i]
            s[2 * i] = r[2 * i] - (w << 16).bitcast(F32)
            s[2 * i + 1] = r[2 * i + 1] - (w & cutlass.Int32(-65536)).bitcast(F32)
        r_au[None, None, kb].store(s.load().to(BF16))

    @cute.jit
    def copy_a(self, tc_a, src, dst, p_a):
        if cutlass.const_expr(self.full_m):
            cute.copy(tc_a, src, dst)
        else:
            cute.copy(tc_a, src, dst, pred=p_a)

    @cute.jit
    def copy_b(self, tc_b, src, dst, p_b, b_act):
        if cutlass.const_expr(self.b_threads == self.threads):
            if cutlass.const_expr(self.full_n):
                cute.copy(tc_b, src, dst)
            else:
                cute.copy(tc_b, src, dst, pred=p_b)
        else:
            if b_act:
                if cutlass.const_expr(self.full_n):
                    cute.copy(tc_b, src, dst)
                else:
                    cute.copy(tc_b, src, dst, pred=p_b)

    @cute.jit
    def ktile(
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
        tiled_mma,
        b_act,
        num_kb: cutlass.Constexpr,
    ):
        """One k-tile: per k-block, prefetch + split the next k-block's fragments while the three MMAs run; the next stage's cp.async is issued at the first k-block, the stage switch (wait + barrier) at the last."""
        st = self.stages
        for kb in cutlass.range_constexpr(num_kb):
            if cutlass.const_expr(kb == num_kb - 1):
                t_csa_p = t_csa[None, None, None, pipe_read]
                t_csb_p = t_csb_v[None, None, None, pipe_read]
                cute.arch.cp_async_wait_group(st - 2)
                cute.arch.sync_threads()
            if cutlass.const_expr(kb == 0 and self.early_cp):
                if kt + st - 1 < kt_count:
                    self.copy_a(
                        tc_a,
                        t_ag[None, None, None, k_index],
                        t_as[None, None, None, pipe_write],
                        p_a,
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
            kb_next = (kb + 1) % num_kb
            cute.autovec_copy(t_csa_p[None, None, kb_next], r_a32[None, None, kb_next])
            cute.copy(s2r_b, t_csb_p[None, None, kb_next], r_b_v[None, None, kb_next])
            if cutlass.const_expr(kb == 0 and not self.early_cp):
                if kt + st - 1 < kt_count:
                    self.copy_a(
                        tc_a,
                        t_ag[None, None, None, k_index],
                        t_as[None, None, None, pipe_write],
                        p_a,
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
            cute.gemm(tiled_mma, acc_p, r_ah[None, None, kb], r_b[None, None, kb], acc_p)
            cute.gemm(tiled_mma, acc_p, r_al[None, None, kb], r_b[None, None, kb], acc_p)
            cute.gemm(tiled_mma, acc_p, r_au[None, None, kb], r_b[None, None, kb], acc_p)
            self.split(r_a32, r_ah, r_al, r_au, kb_next)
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
        cute.autovec_copy(t_csa_p[None, None, 0], r_a32[None, None, 0])
        cute.copy(s2r_b, t_csb_p[None, None, 0], r_b_v[None, None, 0])
        self.split(r_a32, r_ah, r_al, r_au, 0)

        per_promo = self.promo_k // self.gk
        n_grp = kt_count // per_promo
        for grp in range(n_grp):
            for kk in cutlass.range_constexpr(per_promo):
                k_index, pipe_read, pipe_write, t_csa_p, t_csb_p = self.ktile(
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
                    tiled_mma,
                    b_act,
                    num_kb,
                )
            acc_m.store(acc_m.load() + acc_p.load())
            acc_p.fill(0.0)
        if cutlass.const_expr(not self.no_tail):
            for kt in range(n_grp * per_promo, kt_count):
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


_KERNELS = {}


def _sym(div=1):
    return cute.sym_int(divisibility=div)


def _fake2(dtype, div_cols, div_ld):
    return make_fake_tensor(dtype, (_sym(), _sym(div_cols)), (_sym(div_ld), 1), assumed_align=16)


def _fake1(dtype, div=1):
    return make_fake_tensor(dtype, (_sym(div),), (1,), assumed_align=16)


def _fake3(dtype, div_cols, div_ld):
    return make_fake_tensor(
        dtype, (_sym(), _sym(), _sym(div_cols)), (_sym(div_ld), _sym(div_ld), 1), assumed_align=16
    )


def _stream():
    return cuda.CUstream(torch.cuda.current_stream().cuda_stream)


def _compiled(key, build):
    fn = _KERNELS.get(key)
    if fn is None:
        fn = build()
        _KERNELS[key] = fn
    return fn


_CFGS = (
    (32, 64, 2, 32, 3, 3, 7.16, 0.2718),
    (32, 64, 2, 32, 4, 2, 7.16, 0.2610),
    (32, 64, 4, 32, 3, 1, 8.94, 0.2797),
    (32, 128, 2, 64, 3, 1, 10.18, 0.4886),
    (64, 64, 1, 64, 3, 2, 6.24, 0.4964),
    (64, 128, 2, 32, 4, 1, 10.66, 0.8670),
    (128, 64, 1, 64, 3, 1, 8.30, 0.9623),
    (128, 128, 1, 64, 3, 1, 11.61, 1.7098),
)
_RED_FIXED_US, _RED_US_PER_MB, _GAP_US, _WAVE_US = 3.18, 0.5, 1.3, 3.0

_SPLIT_OVERRIDES = {
    (64, 7168, 1280, 0): (64, 128, 1, 32, 4, 6, 10),
    (64, 2048, 768, 0): (32, 64, 4, 32, 3, 4, 4),
    (64, 8192, 1024, 0): (64, 128, 1, 32, 4, 5, 13),
    (128, 6144, 768, 0): (64, 128, 1, 32, 4, 6, 8),
    (128, 3584, 1024, 0): (64, 128, 1, 32, 4, 5, 6),
    (128, 3584, 768, 0): (16, 64, 4, 32, 4, 28, 1),
    (128, 2048, 1024, 0): (64, 128, 1, 32, 4, 3, 6),
    (256, 3584, 768, 0): (64, 128, 1, 32, 4, 7, 4),
    (256, 2048, 1024, 0): (32, 80, 2, 32, 4, 16, 1),
    (256, 2048, 768, 0): (32, 64, 4, 32, 3, 16, 1),
    (384, 2048, 768, 0): (64, 128, 2, 32, 4, 6, 3),
    (256, 768, 1024, 96): (64, 48, 2, 32, 4, 6, 1),
    (256, 1024, 1024, 96): (64, 48, 2, 32, 4, 8, 1),
    (64, 768, 1024, 96): (16, 64, 4, 32, 3, 6, 1),
    (64, 1024, 1024, 96): (16, 64, 4, 32, 3, 8, 1),
    (64, 10752, 2048, 0): (64, 80, 2, 32, 4, 21, 4),
    (128, 1280, 2048, 192): (32, 96, 4, 32, 3, 10, 1),
    (256, 1280, 2048, 192): (64, 96, 2, 32, 4, 10, 1),
    (128, 2048, 3072, 288): (32, 128, 2, 32, 4, 16, 1),
    (128, 10752, 2048, 0): (128, 80, 1, 32, 3, 21, 4),
    (128, 7168, 1280, 0): (32, 64, 2, 32, 3, 14, 4),
    (128, 10240, 1280, 0): (64, 128, 1, 32, 3, 8, 10),
    (128, 768, 3072, 0): (64, 64, 2, 32, 3, 6, 1),
    (256, 768, 3072, 0): (64, 128, 1, 32, 4, 6, 1),
    (384, 768, 3072, 0): (128, 96, 1, 64, 3, 6, 1),
    (64, 1024, 4096, 0): (32, 80, 2, 32, 4, 8, 1),
    (128, 1024, 4096, 0): (64, 80, 2, 32, 4, 8, 1),
    (256, 1024, 4096, 0): (128, 80, 1, 64, 3, 8, 1),
    (64, 1280, 5120, 0): (32, 96, 2, 32, 4, 10, 1),
    (128, 1280, 5120, 0): (64, 96, 2, 32, 4, 10, 1),
    (256, 1280, 5120, 0): (128, 96, 1, 64, 3, 10, 1),
    (384, 1280, 5120, 0): (64, 96, 2, 32, 4, 10, 1),
    (64, 2048, 8192, 0): (64, 80, 2, 32, 4, 16, 1),
    (128, 2048, 8192, 0): (128, 80, 1, 32, 3, 16, 1),
    (256, 2048, 8192, 0): (128, 80, 1, 32, 4, 16, 1),
    (384, 2048, 3072, 288): (128, 96, 1, 64, 3, 16, 1),
    (256, 8192, 1024, 0): (128, 128, 1, 32, 3, 11, 6),
    (512, 3584, 768, 0): (128, 128, 1, 64, 3, 7, 4),
    (640, 768, 3072, 0): (64, 96, 2, 32, 4, 6, 1),
    (384, 3584, 1024, 0): (128, 128, 1, 64, 3, 7, 4),
    (256, 6144, 768, 0): (128, 128, 1, 64, 3, 6, 8),
    (256, 7168, 1280, 0): (128, 128, 1, 64, 3, 12, 5),
    (64, 16384, 2048, 0): (64, 128, 1, 32, 4, 10, 13),
    (64, 10240, 1280, 0): (64, 128, 1, 32, 4, 8, 10),
}


_ALT_ROUTES = {
    (128, 10752, 2048, 0): 32,
    (128, 2048, 8192, 0): 32,
    (64, 2048, 3072, 288): 32,
    (64, 1280, 5120, 0): 32,
    (64, 1024, 4096, 0): 32,
    (64, 1280, 2048, 192): 32,
    (128, 1024, 1024, 96): 32,
    (128, 768, 1024, 96): 32,
    (128, 3584, 768, 0): 32,
    (256, 2048, 1024, 0): 32,
    (128, 768, 3072, 0): 32,
    (640, 768, 1024, 96): 32,
    (128, 1280, 5120, 0): 32,
    (256, 1280, 2048, 192): 32,
    (384, 768, 3072, 0): 32,
    (640, 768, 3072, 0): 32,
    (64, 3584, 1024, 0): 32,
    (384, 2048, 1024, 0): 32,
    (512, 2048, 768, 0): 32,
    (256, 1024, 4096, 0): 32,
}


def _plan(m, kr, n0, n1):
    """Pick the tile config and the 128-k aligned reduction split minimising the calibrated cost model."""
    chunks = kr // 128
    best = None
    for cfg in _CFGS:
        bm, bn, kg, gk, st, occ, t_0, t_k = cfg
        tiles = -(-m // bm) * (-(-n0 // bn) + -(-n1 // bn))
        for per in range(1, chunks + 1):
            nsplit = -(-chunks // per)
            if per > 1 and -(-chunks // (per - 1)) == nsplit:
                continue
            if nsplit > 1 and nsplit * m * (n0 + n1) > _LIM:
                continue
            ctas = tiles * nsplit
            t = (
                t_0
                + 4 * per * t_k * -(-ctas // NUM_SMS)
                + _WAVE_US * (-(-ctas // (NUM_SMS * occ)) - 1)
            )
            if nsplit > 1:
                t += (
                    _RED_FIXED_US
                    + _GAP_US
                    + (nsplit + 1) * m * (n0 + n1) * 4 / 1e6 * _RED_US_PER_MB
                )
            if best is None or t < best[0]:
                best = (t, cfg, per, nsplit)
    return best[1], best[2], best[3]


def _gemm(a, w0, y0, w1=None, y1=None):
    """y0 = a @ w0 (and y1 = a @ w1); a (M, K_red) fp32, w (K_red, N) bf16, y (M, N) fp32."""
    m, kr = a.shape
    n0 = w0.shape[1]
    n1 = 0 if w1 is None else w1.shape[1]
    two = w1 is not None
    strided_output = not y0.is_contiguous() or (two and not y1.is_contiguous())
    if strided_output:

        def aligned_rows(t):
            return (
                t.stride(1) == 1
                and t.stride(0) >= t.shape[1]
                and t.stride(0) % 32 == 0
                and t.storage_offset() % 4 == 0
                and m * t.stride(0) < _LIM
            )

        direct_rows = (
            aligned_rows(y0)
            and (not two or aligned_rows(y1))
            and (m, kr, n0, n1) != (128, 16384, 2048, 0)
        )
        if not direct_rows:
            raise BundleUnsupported(
                f"small_m_gemm_three_term_bwd sm80: no route for this strided output (m={m} k={kr} n={n0}+{n1}; "
                "the release layer passes aligned outputs)",
                "small_m_three_term_bwd_sm80_strided_copy",
            )
        _contiguous(a, w0, w1)
    else:
        _contiguous(a, w0, y0, w1, y1)
    sk_configs = {
        (128, 16384, 2048, 0): (128, 128, 1, 32, 3, 19),
    }
    sk = (m, kr, n0, n1) in sk_configs
    if sk:
        bm, bn, kg, gk, st, per = sk_configs[(m, kr, n0, n1)]
        chunks = kr // 128
        tiles = -(-m // bm) * -(-n0 // bn)
        ncta = -(-(tiles * chunks) // per)
        nsplit = -(-chunks // per) + 1
        override = None
    else:
        ncta = 0
        override = _SPLIT_OVERRIDES.get((m, kr, n0, n1))
    if not sk and override is None:
        (bm, bn, kg, gk, st, _, _, _), per, nsplit = _plan(m, kr, n0, n1)
        if (bm, bn, kg) == (64, 64, 1) and -(-m // bm) * (
            -(-n0 // bn) + -(-n1 // bn)
        ) * nsplit <= NUM_SMS:
            kg, gk, st = 2, 32, 4
    elif not sk:
        bm, bn, kg, gk, st, per, nsplit = override
    gk = 32
    if (m, kr, n0, n1) == (256, 2048, 768, 0) and (bm, bn, kg) != (32, 64, 4):
        kg = 1
    if kg > 1:
        min_stages = -(-(bn * kg) // (gk * kg + _X3Gemm.APAD))
        st = max(st, min_stages)
    tail_chunks = (kr // 128) % per
    if tail_chunks == 0:
        tail_chunks = per
    no_tail = per % kg == 0 and tail_chunks % kg == 0
    kt_per = per * (128 // (gk * kg))
    kt_static = (
        kt_per
        if (
            not sk
            and (kr // 128) % per == 0
            and (
                kt_per <= 20
                or (
                    kr == 2048
                    and n0 >= 3072
                    and nsplit == 1
                    and kt_per == 32
                    and not (bm == 64 and bn == 128 and kg == 2)
                )
            )
        )
        else 0
    )
    nt0 = -(-n0 // bn)
    early_cp = (m, kr, n0, n1) in ((128, 1024, 4096, 0), (256, 1024, 4096, 0))
    promo_k = 32
    if m == 64 and (kr, n0, n1) == (2048, 8192, 0):
        promo_k = 64
    elif m in (128, 256) and (kr, n0, n1) == (2048, 8192, 0):
        promo_k = 128
    elif m == 128 and (kr, n0, n1) == (16384, 2048, 0):
        promo_k = 64
    elif m in (128, 256) and (kr, n0, n1) == (7168, 1280, 0):
        promo_k = 64
    elif m in (256, 384) and (kr, n0, n1) == (10240, 1280, 0):
        promo_k = 64
    elif m == 256 and (kr, n0, n1) == (1280, 5120, 0):
        promo_k = 128
    if strided_output and nsplit > 1 and not sk:
        raise BundleUnsupported(
            f"small_m_gemm_three_term_bwd sm80: no split-K reduce into a row-strided output (m={m} k={kr} n={n0}+{n1}; "
            "the release layer passes contiguous outputs)",
            "small_m_three_term_bwd_sm80_strided_splitk",
        )
    if nsplit == 1:
        c0 = y0.view(1, m, n0)
        c1 = y1.view(1, m, n1) if two else c0
    else:
        ws = torch.empty((nsplit, m, n0 + n1), dtype=torch.float32, device=a.device)
        c0 = ws[:, :, :n0]
        c1 = ws[:, :, n0:] if two else c0
    full_fast = (m, kr, n0, n1) in (
        (64, 10752, 2048, 0),
        (128, 10752, 2048, 0),
        (128, 16384, 2048, 0),
        (128, 2048, 8192, 0),
        (128, 1024, 4096, 0),
        (128, 6144, 768, 0),
        (256, 2048, 768, 0),
        (256, 7168, 1280, 0),
        (256, 10240, 1280, 0),
        (384, 10240, 1280, 0),
    )
    full_m = full_fast and m % bm == 0
    full_n = full_fast and n0 % bn == 0 and (not two or n1 % bn == 0)
    nhalf128 = (
        (m, kr, n0, n1) in ((128, 2048, 8192, 0), (256, 2048, 8192, 0), (256, 1280, 5120, 0))
        and kg == 1
        and no_tail
        and not two
        and promo_k in (32, 64, 128)
    )
    alt = (m, kr, n0, n1) in _ALT_ROUTES and not nhalf128
    if alt:
        promo_k = _ALT_ROUTES[(m, kr, n0, n1)]
    key = (
        "gemm",
        alt,
        nhalf128,
        bm,
        bn,
        kg,
        gk,
        st,
        two,
        no_tail,
        kt_static,
        early_cp,
        promo_k,
        full_m,
        full_n,
        sk,
    )

    def build_gemm():
        args = (
            _fake2(F32, 128, 4),
            _fake2(BF16, 8, 8),
            _fake3(F32, 4, 4),
            _fake2(BF16, 8, 8),
            _fake3(F32, 4, 4),
            cutlass.Int32(1),
            cutlass.Int32(4),
        )
        gemm_cls = _X3Gemm
        if alt:
            gemm_cls = _X3GemmAlternating
        elif nhalf128:
            gemm_cls = _X3GemmNHalf128
        return cute.compile(
            gemm_cls(
                bm,
                bm // 16,
                kg,
                st,
                two,
                no_tail,
                gk,
                bn,
                kt_static,
                early_cp,
                promo_k,
                full_m,
                full_n,
                sk,
            ),
            *args,
            cutlass.Int32(1),
            cutlass.Int32(1),
            make_fake_stream(),
            options="--enable-tvm-ffi",
        )

    fn = _compiled(key, build_gemm)
    stream = _stream()
    fn(a, w0, c0, w1 if two else w0, c1, nt0, kt_per, per, max(ncta, 1), stream)
    if sk:
        rkey = ("reduce_sk", two, bm, bn)
        rfn = _compiled(
            rkey,
            lambda: cute.compile(
                _ReduceSK(two, bm, bn),
                _fake3(F32, 4, 4),
                _fake2(F32, 4, 4),
                _fake2(F32, 4, 4),
                cutlass.Int32(0),
                cutlass.Int32(1),
                cutlass.Int32(1),
                make_fake_stream(),
                options="--enable-tvm-ffi",
            ),
        )
        rfn(ws, y0, y1 if two else y0, n0, per, kr // 128, stream)
    elif nsplit > 1:
        if not two and m * n0 <= NUM_SMS * 2048:
            rkey = ("reduce_flat_scalar", nsplit)
            rfn = _compiled(
                rkey,
                lambda: cute.compile(
                    _ReduceFlatScalar(nsplit),
                    _fake3(F32, 4, 4),
                    _fake2(F32, 4, 4),
                    _fake2(F32, 4, 4),
                    cutlass.Int32(0),
                    make_fake_stream(),
                    options="--enable-tvm-ffi",
                ),
            )
        else:
            rkey = ("reduce", two, nsplit)
            rfn = _compiled(
                rkey,
                lambda: cute.compile(
                    _Reduce(two, nsplit),
                    _fake3(F32, 4, 4),
                    _fake2(F32, 4, 4),
                    _fake2(F32, 4, 4),
                    cutlass.Int32(0),
                    make_fake_stream(),
                    options="--enable-tvm-ffi",
                ),
            )
        rfn(ws, y0, y1 if two else y0, n0, stream)


def _check(cond, msg):
    if not cond:
        raise ValueError(msg)


def _p3_operand(p3, m, d, device):
    eps, dn, x_v, y_br, g_a, g_b, scalar, dx_res, mask, dt_out = p3
    _check(128 <= d <= 4096 and d % 128 == 0, f"P3 width {d} out of scope")
    _check(
        tuple(dn.shape) == (m, d) and tuple(x_v.shape) == (m, d) and tuple(y_br.shape) == (m, d),
        "P3 row/saved-state shape mismatch",
    )
    _check(tuple(g_a.shape) == (d,) and tuple(g_b.shape) == (d,), "P3 gain shape mismatch")
    _check(
        tuple(mask.shape) == (m,) and tuple(dt_out.shape) == (m, d), "P3 mask/output shape mismatch"
    )
    _check(scalar is None or tuple(scalar.shape) == (1,), "P3 scalar shape mismatch")
    _check(dx_res is None or tuple(dx_res.shape) == (m, d), "P3 residual shape mismatch")
    _contiguous(dn, x_v, y_br, g_a, g_b, scalar, dx_res, mask, dt_out)
    has_sc = scalar is not None
    has_dxr = dx_res is not None
    target_threads = d // (8 if d >= 1280 else 4)
    threads = min(((target_threads + 31) // 32) * 32, 512)
    nchunks = (d + 4 * threads - 1) // (4 * threads)
    a = torch.empty((m, d), dtype=torch.float32, device=device)
    key = ("p3_cached_arithmetic", has_sc, has_dxr, threads, nchunks, d)
    fn = _compiled(
        key,
        lambda: cute.compile(
            _P3RowsCachedArithmetic(has_sc, has_dxr, threads, nchunks, d),
            _fake2(F32, 128, 4),
            _fake2(F32, 128, 4),
            _fake2(F32, 128, 4),
            _fake1(F32, 128),
            _fake1(F32, 128),
            _fake1(F32),
            _fake2(F32, 128, 4),
            _fake1(cutlass.Int32),
            _fake2(F32, 128, 4),
            _fake2(F32, 128, 4),
            F32(1e-6),
            make_fake_stream(),
            options="--enable-tvm-ffi",
        ),
    )
    fn(
        dn,
        x_v,
        y_br,
        g_a,
        g_b,
        scalar if has_sc else g_a,
        dx_res if has_dxr else dn,
        mask,
        dt_out,
        a,
        float(eps),
        _stream(),
    )
    return a


def _contiguous(*ts):
    """The kernels address every tensor from its base pointer with row-major contiguous strides."""
    _check(all(t is None or t.is_contiguous() for t in ts), "non-contiguous tensor")


def _check_common(m, n, k):
    _check(16 <= m <= 131072 and m % 16 == 0, f"M {m} out of scope")
    _check(128 <= n <= 32768 and n % 128 == 0, f"N {n} out of scope")
    _check(64 <= k <= 16384 and k % 64 == 0, f"K {k} out of scope")
    _check(m * max(n, k) <= _LIM, "activation-side tensor exceeds 2^31 elements")


def run_qkv_norm_bwd(dq, dk, dv, dgq, dgk, qk, w, g_q, g_k, hq, eps, dx, *, pdl=False):
    m, hq = qk.shape[0], int(hq)
    n, k = w.shape
    gw = dgq.shape[1]
    _check_common(m, n, k)
    _check(4 <= hq <= 32 and hq % 4 == 0, f"hq {hq} out of scope")
    _check(
        256 <= gw <= 1024 and gw % 256 == 0 and n == 3 * hq * DH + 2 * gw,
        "qkv_norm_bwd: head geometry out of scope",
    )
    _check(
        tuple(dq.shape) == (hq, m, DH)
        and tuple(dk.shape) == (hq, m, DH)
        and tuple(dv.shape) == (hq, m, DH),
        "qkv head-cotangent shape mismatch",
    )
    _check(
        tuple(dgq.shape) == (m, gw) and tuple(dgk.shape) == (m, gw),
        "qkv group-cotangent shape mismatch",
    )
    _check(tuple(qk.shape) == (m, 2 * hq * DH), "qkv saved-state shape mismatch")
    _check(tuple(g_q.shape) == (DH,) and tuple(g_k.shape) == (DH,), "qkv gain shape mismatch")
    _check(tuple(dx.shape) == (m, k), "qkv output shape mismatch")
    _check(3 * hq * m * DH <= _LIM, "qkv cotangents exceed 2^31 elements")
    _contiguous(dq, dk, dv, dgq, dgk, qk, g_q, g_k)
    p = torch.empty((m, n), dtype=torch.float32, device=dx.device)
    row_warps = 8
    fn = _compiled(
        ("qkv", row_warps),
        lambda: cute.compile(
            _QkvRows(row_warps),
            _fake3(F32, 128, 4),
            _fake3(F32, 128, 4),
            _fake3(F32, 128, 4),
            _fake2(F32, 128, 4),
            _fake2(F32, 128, 4),
            _fake2(F32, 128, 4),
            _fake1(F32, 128),
            _fake1(F32, 128),
            _fake2(F32, 128, 4),
            F32(1e-6),
            make_fake_stream(),
            options="--enable-tvm-ffi",
        ),
    )
    fn(dq, dk, dv, dgq, dgk, qk, g_q, g_k, p, float(eps), _stream())
    _gemm(p, w, dx)


_SWI_ROWS_ROUTE = {
    (64, 16384, 2048),
    (128, 16384, 2048),
    (256, 10240, 1280),
    (384, 10240, 1280),
}


_SWI_OVERRIDES = {
    (64, 10240, 1280): (64, 128, 2, 32, 3, 8, 10),
    (128, 10240, 1280): (64, 128, 2, 32, 3, 16, 5),
    (128, 6144, 768): (64, 128, 2, 32, 3, 6, 8),
    (64, 6144, 768): (64, 128, 2, 32, 3, 3, 16),
    (64, 8192, 1024): (64, 128, 2, 32, 3, 5, 13),
    (128, 8192, 1024): (64, 128, 2, 32, 3, 10, 7),
    (256, 8192, 1024): (64, 128, 2, 32, 3, 22, 3),
    (256, 6144, 768): (64, 128, 2, 32, 3, 12, 4),
}


def _swiglu_cfg(m, kr, n):
    """(bm, bn, k groups, stages, fused k-tiles per split, splits) of the fused gate_up_bwd GEMM: the dense GEMM's planned tile / split with each 128-k chunk mapped to 4 / kg fused k-tiles (32 kg k each)."""
    override = _SWI_OVERRIDES.get((m, kr, n), _SPLIT_OVERRIDES.get((m, kr, n, 0)))
    if override is None:
        (bm, bn, kg, _, _, _, _, _), per, nsplit = _plan(m, kr, n, 0)
        if (bm, bn, kg) == (64, 64, 1) and -(-m // bm) * -(-n // bn) * nsplit <= NUM_SMS:
            kg = 2
    else:
        bm, bn, kg, _, _, per, nsplit = override
    st = 3
    while st > 2 and st * (3 * bm * (16 * kg + 8) * 4 + bn * 32 * kg * 2) > 160 * 1024:
        st -= 1
    kt_per = 4 * per // kg
    nsplit = -(-(kr // (32 * kg)) // kt_per)
    return bm, bn, kg, st, kt_per, nsplit


def run_gate_up_bwd(dh, gu, w, dx, *, pdl=False):
    m = gu.shape[0]
    n, k = w.shape
    _check_common(m, n, k)
    _check(n % 256 == 0 and tuple(gu.shape) == (m, n), "gate_up_bwd: reduction shape out of scope")
    _check(
        tuple(dh.shape) == (m, n // 2) and tuple(dx.shape) == (m, k),
        "gate_up_bwd: tensor shape mismatch",
    )
    _contiguous(dh, gu, w, dx)
    bm, bn, kg, st, kt_per, nsplit = _swiglu_cfg(m, n, k)
    bf = gu.dtype == torch.bfloat16
    _check(bf or gu.dtype == torch.float32, "gate_up_bwd: gu / dh must be fp32 or bf16")
    _check(dh.dtype == gu.dtype, "gate_up_bwd: gu and dh must share a dtype")
    if bf or bn > 128 or (m, n, k) in _SWI_ROWS_ROUTE:
        p = torch.empty((m, n), dtype=torch.float32, device=dx.device)
        row_warps = 8 if (n, k) in ((8192, 1024), (10240, 1280)) else 4
        idt, dv = (BF16, 8) if bf else (F32, 4)
        fn = _compiled(
            ("swiglu", row_warps, bf),
            lambda: cute.compile(
                _SwigluRows(row_warps, idt),
                _fake2(idt, 128, dv),
                _fake2(idt, 128, dv),
                _fake2(F32, 128, 4),
                make_fake_stream(),
                options="--enable-tvm-ffi",
            ),
        )
        fn(dh, gu, p, _stream())
        _gemm(p, w, dx)
        return
    _check(
        nsplit == 1 or nsplit * m * k <= _LIM, "gate_up_bwd: split workspace exceeds 2^31 elements"
    )
    promo = 1
    if nsplit == 1:
        c = dx.view(1, m, k)
    else:
        c = torch.empty((nsplit, m, k), dtype=torch.float32, device=dx.device)
    fn = _compiled(
        ("swigemm", bm, bn, kg, st, promo),
        lambda: cute.compile(
            _X3SwiGemm(bm, kg, st, bn, promo),
            _fake2(F32, 256, 4),
            _fake2(F32, 128, 4),
            _fake2(BF16, 8, 8),
            _fake3(F32, 4, 4),
            cutlass.Int32(1),
            make_fake_stream(),
            options="--enable-tvm-ffi",
        ),
    )
    stream = _stream()
    fn(gu, dh, w, c, kt_per, stream)
    if nsplit > 1:
        if dx.is_contiguous() and m * k <= NUM_SMS * 2048:
            rfn = _compiled(
                ("reduce_flat_scalar", nsplit),
                lambda: cute.compile(
                    _ReduceFlatScalar(nsplit),
                    _fake3(F32, 4, 4),
                    _fake2(F32, 4, 4),
                    _fake2(F32, 4, 4),
                    cutlass.Int32(0),
                    make_fake_stream(),
                    options="--enable-tvm-ffi",
                ),
            )
        else:
            rfn = _compiled(
                ("reduce", False, nsplit),
                lambda: cute.compile(
                    _Reduce(False, nsplit),
                    _fake3(F32, 4, 4),
                    _fake2(F32, 4, 4),
                    _fake2(F32, 4, 4),
                    cutlass.Int32(0),
                    make_fake_stream(),
                    options="--enable-tvm-ffi",
                ),
            )
        rfn(c, dx, dx, k, stream)


def run_o_dv_bwd(dy, w_o, w_dv, go, gd, *, pdl=False, p3=None):
    m = go.shape[0]
    n, k = w_o.shape
    _check_common(m, n, k)
    k2 = w_dv.shape[1]
    _check(512 <= k <= 4096 and k % 512 == 0, "o_dv_bwd: head geometry out of scope")
    _check(96 <= k2 <= 384 and k2 % 96 == 0 and w_dv.shape[0] == n, "o_dv_bwd: K2DV out of scope")
    _check(tuple(go.shape) == (m, k) and tuple(gd.shape) == (m, k2), "o_dv output shape mismatch")
    _check(
        (p3 is None and dy is not None and tuple(dy.shape) == (m, n))
        or (p3 is not None and dy is None),
        "o_dv operand/P3 mismatch",
    )
    a = _p3_operand(p3, m, n, go.device) if p3 is not None else dy
    _gemm(a, w_o, go, w_dv, gd)


def run_down_bwd(dy, w, dh, *, pdl=False, p3=None):
    m = dh.shape[0]
    n, k = w.shape
    _check_common(m, n, k)
    _check(tuple(dh.shape) == (m, k), "down output shape mismatch")
    _check(
        (p3 is None and dy is not None and tuple(dy.shape) == (m, n))
        or (p3 is not None and dy is None),
        "down operand/P3 mismatch",
    )
    a = _p3_operand(p3, m, n, dh.device) if p3 is not None else dy
    _gemm(a, w, dh)


if __name__ != "entry":
    _alias = types.ModuleType("entry")
    _alias.__dict__.update(globals())
    sys.modules.setdefault("entry", _alias)
import input_norm_bwd_rows as P  # noqa: E402, F401
from alternating_banks import _X3GemmAlternating  # noqa: E402
from prologue_rows_cached import _P3RowsCachedArithmetic  # noqa: E402
from reduce_flat_scalar import _ReduceFlatScalar  # noqa: E402
from staggered_promotion import _X3GemmNHalf128  # noqa: E402
