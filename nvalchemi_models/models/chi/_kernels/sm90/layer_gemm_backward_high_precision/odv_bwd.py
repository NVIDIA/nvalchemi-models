# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""o_dv_bwd (attention_output_backward / attention_output_backward_direction_value) on H100 in CuTe DSL, three_term high-precision class."""

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
import cutlass.utils as utils
import cutlass.utils.hopper_helpers as sm90_utils
import torch
from cutlass import BFloat16, Float32, Float64, Int32, Uint32
from cutlass.cute.nvgpu import cpasync, warpgroup
from cutlass.cute.runtime import from_dlpack

_LIM = 1 << 31
_CARVE = 100
_PROMO_K = 64


_RN = cute.math.RoundingMode.NEAREST_EVEN


def _add(a, b):
    """fp32 add.rn (explicit rounding: never contracted / reassociated)."""
    return cute.math.add(a, b, rounding=_RN)


def _mul(a, b):
    return cute.math.mul(a, b, rounding=_RN)


def _div(a, b):
    return cute.math.div(a, b, rounding=_RN)


def _two_sum(a, b):
    """Knuth TwoSum: s + e == a + b exactly."""
    s = _add(a, b)
    bp = _add(s, -a)
    e = _add(_add(a, -_add(s, -bp)), _add(b, -bp))
    return s, e


@cute.jit
def _widen(pk: cute.Tensor):
    """Exact fp32 values of a packed bf16x2 register (2-element bf16 rmem view): low half << 16, high half masked."""
    w = cute.recast_tensor(pk, Uint32)[0]
    t = cute.make_rmem_tensor(cute.make_layout(2), Uint32)
    t[0] = w << Uint32(16)
    t[1] = w & Uint32(0xFFFF0000)
    return cute.recast_tensor(t, Float32).load()


def _acc_prod(acc, x, y):
    """FMA-local product accumulation for the selected wide-row fp32 P3 path."""
    return cute.math.fma(x, y, acc)


class _P3Rows:
    """dt = ([dx_res +] rmsbwd(x_v, g_b, dn)) [* scalar]; A = rmsbwd(y_br, g_a, dt); masked rows exact zeros."""

    def __init__(self, d, sc, dr, nt=128):
        self.d, self.sc, self.dr = d, sc, dr
        self.nt = nt
        self.nw = self.nt // 32
        e = d // self.nt
        self.vec = 4 if e % 4 == 0 else (2 if e % 2 == 0 else 1)
        self.nv = e // self.vec
        self.early = e <= 16

    @cute.jit
    def __call__(
        self,
        dn: cute.Tensor,
        xv: cute.Tensor,
        yb: cute.Tensor,
        dxr: cute.Tensor,
        ga: cute.Tensor,
        gb: cute.Tensor,
        sc: cute.Tensor,
        mask: cute.Tensor,
        eps: Float32,
        dt: cute.Tensor,
        a: cute.Tensor,
        stream: cuda.CUstream,
    ):
        m = mask.shape[0]
        self.kernel(dn, xv, yb, dxr, ga, gb, sc, mask, eps, dt, a).launch(
            grid=[m, 1, 1], block=[self.nt, 1, 1], preferred_smem_carveout=_CARVE, stream=stream
        )

    @cute.jit
    def _row(self, t: cute.Tensor, row: Int32):
        m = t.shape[0]
        full = cute.make_tensor(t.iterator, cute.make_layout((m, self.d), stride=(self.d, 1)))
        return full[row, None]

    @cute.jit
    def _vec(self, t: cute.Tensor, i: cutlass.Constexpr, tidx: Int32):
        return cute.local_tile(t, (self.vec,), (i * self.nt + tidx,))

    @cute.jit
    def _block_sum(self, red: cute.Tensor, vals, slot: cutlass.Constexpr, warp: Int32, lane: Int32):
        """Fixed-order pairwise block sums for the FMA-local statistics."""
        out = []
        for j in cutlass.range_constexpr(len(vals)):
            s = vals[j]
            for o in cutlass.range_constexpr(5):
                s2 = cute.arch.shuffle_sync_bfly(s, offset=16 >> o)
                s = _add(s, s2)
            out.append(s)
        if lane == 0:
            for j in cutlass.range_constexpr(len(vals)):
                red[slot + 2 * j, warp] = out[j]
        cute.arch.sync_threads()
        res = []
        for j in cutlass.range_constexpr(len(vals)):
            s = red[slot + 2 * j, 0]
            for w in cutlass.range_constexpr(1, self.nw):
                s = _add(s, red[slot + 2 * j, w])
            res.append(s)
        return res

    @cute.jit
    def _mean(self, t: Float32):
        """Correctly rounded t / D without the IEEE division routine on the selected 128-thread rows."""
        pow2 = self.d & (self.d - 1) == 0
        if cutlass.const_expr(pow2 and self.d <= 1024):
            return _mul(t, Float32(1.0 / self.d))
        if cutlass.const_expr(not (pow2 and self.nt == 256)):
            r = Float32(1.0 / self.d)
            q = _mul(t, r)
            return cute.math.fma(cute.math.fma(-q, Float32(self.d), t), r, q)
        return _div(t, Float32(self.d))

    @cute.jit
    def _rsqrt(self, x: Float32):
        """rsqrt with one compensated Newton step (fast rsqrt seed)."""
        r0 = cute.math.rsqrt(x, fastmath=True)
        p = _mul(x, r0)
        pl = cute.math.fma(x, r0, -p)
        e = cute.math.fma(-p, r0, Float32(1.0))
        e = cute.math.fma(-pl, r0, e)
        return cute.math.fma(_mul(r0, Float32(0.5)), e, r0)

    @cute.jit
    def _rmsbwd(self, r: Float32, k: Float32, g: Float32, t: Float32, v: Float32):
        """r (g t) - k v with error-free products (one rounding of the cancelling difference + one of the tail)."""
        q = _mul(g, t)
        qe = cute.math.fma(g, t, -q)
        kv = _mul(k, v)
        kve = cute.math.fma(k, v, -kv)
        return _add(cute.math.fma(r, q, -kv), cute.math.fma(r, qe, -kve))

    @cute.kernel
    def kernel(
        self,
        dn: cute.Tensor,
        xv: cute.Tensor,
        yb: cute.Tensor,
        dxr: cute.Tensor,
        ga: cute.Tensor,
        gb: cute.Tensor,
        sc: cute.Tensor,
        mask: cute.Tensor,
        eps: Float32,
        dt: cute.Tensor,
        a: cute.Tensor,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        row, _, _ = cute.arch.block_idx()
        cute.arch.griddepcontrol_launch_dependents()
        warp = tidx // 32
        lane = tidx % 32
        smem = cutlass.utils.SmemAllocator()
        red = smem.allocate_tensor(Float32, cute.make_layout((8, self.nw), stride=(self.nw, 1)), 16)

        V, NV = self.vec, self.nv
        _cnt = Float32(self.d)
        gdn, gxv, gyb = self._row(dn, row), self._row(xv, row), self._row(yb, row)
        gdt, ga_out = self._row(dt, row), self._row(a, row)
        rx = cute.make_rmem_tensor(cute.make_layout((V, NV)), Float32)
        rd = cute.make_rmem_tensor(cute.make_layout((V, NV)), Float32)
        ry = cute.make_rmem_tensor(cute.make_layout((V, NV)), Float32)
        rg = cute.make_rmem_tensor(cute.make_layout((V, NV)), Float32)
        rr = cute.make_rmem_tensor(cute.make_layout((V, NV)), Float32)
        rga = cute.make_rmem_tensor(cute.make_layout((V, NV)), Float32)
        for i in cutlass.range_constexpr(NV):
            cute.autovec_copy(self._vec(gxv, i, tidx), rx[None, i])
            cute.autovec_copy(self._vec(gdn, i, tidx), rd[None, i])
            cute.autovec_copy(self._vec(gyb, i, tidx), ry[None, i])
            cute.autovec_copy(self._vec(gb, i, tidx), rg[None, i])
        if cutlass.const_expr(self.early):
            for i in cutlass.range_constexpr(NV):
                cute.autovec_copy(self._vec(ga, i, tidx), rga[None, i])
                if cutlass.const_expr(self.dr):
                    cute.autovec_copy(self._vec(self._row(dxr, row), i, tidx), rr[None, i])
        if cutlass.const_expr(self.d in (768, 1024, 1280)):
            chains = [[Float32(0.0) for _ in range(V)] for _ in range(3)]
            for i in cutlass.range_constexpr(NV):
                for k in cutlass.range_constexpr(V):
                    x = rx[k, i]
                    y = ry[k, i]
                    chains[0][k] = _acc_prod(chains[0][k], x, x)
                    chains[1][k] = _acc_prod(chains[1][k], x, _mul(rg[k, i], rd[k, i]))
                    chains[2][k] = _acc_prod(chains[2][k], y, y)
            if cutlass.const_expr(V == 4):
                acc = [
                    _add(_add(chains[j][0], chains[j][1]), _add(chains[j][2], chains[j][3]))
                    for j in range(3)
                ]
            elif cutlass.const_expr(V == 2):
                acc = [_add(chains[j][0], chains[j][1]) for j in range(3)]
            else:
                acc = [chains[j][0] for j in range(3)]
        else:
            acc = [Float32(0.0), Float32(0.0), Float32(0.0)]
            for i in cutlass.range_constexpr(NV):
                for k in cutlass.range_constexpr(V):
                    x = rx[k, i]
                    y = ry[k, i]
                    acc[0] = _acc_prod(acc[0], x, x)
                    acc[1] = _acc_prod(acc[1], x, _mul(rg[k, i], rd[k, i]))
                    acc[2] = _acc_prod(acc[2], y, y)
        t_xx, t_xgd, t_yy = self._block_sum(red, acc, 0, warp, lane)
        r_b = self._rsqrt(_add(self._mean(t_xx), eps))
        c_b = _mul(r_b, self._mean(t_xgd))
        k_b = _mul(_mul(r_b, r_b), c_b)
        r_a = self._rsqrt(_add(self._mean(t_yy), eps))
        scale = Float32(1.0)
        if cutlass.const_expr(self.sc):
            scale = sc[0]
        live = mask[row] != 0

        if cutlass.const_expr(self.dr and not self.early):
            grr = self._row(dxr, row)
            for i in cutlass.range_constexpr(NV):
                cute.autovec_copy(self._vec(grr, i, tidx), rr[None, i])
        for i in cutlass.range_constexpr(NV):
            for k in cutlass.range_constexpr(V):
                v = self._rmsbwd(r_b, k_b, rg[k, i], rd[k, i], rx[k, i])
                if cutlass.const_expr(self.dr):
                    v = _add(v, rr[k, i])
                if cutlass.const_expr(self.sc):
                    v = _mul(v, scale)
                rd[k, i] = v
        if cutlass.const_expr(self.early):
            rg = rga
        else:
            for i in cutlass.range_constexpr(NV):
                cute.autovec_copy(self._vec(ga, i, tidx), rg[None, i])
        acc2 = [Float32(0.0)]
        for i in cutlass.range_constexpr(NV):
            for k in cutlass.range_constexpr(V):
                q = _mul(rg[k, i], rd[k, i])
                acc2[0] = _acc_prod(acc2[0], ry[k, i], q)
        (t_ygt,) = self._block_sum(red, acc2, 6, warp, lane)
        c_a = _mul(r_a, self._mean(t_ygt))
        k_a = _mul(_mul(r_a, r_a), c_a)
        for i in cutlass.range_constexpr(NV):
            for k in cutlass.range_constexpr(V):
                rx[k, i] = self._rmsbwd(r_a, k_a, rg[k, i], rd[k, i], ry[k, i])
        if live:
            for i in cutlass.range_constexpr(NV):
                cute.autovec_copy(rd[None, i], self._vec(gdt, i, tidx))
                cute.autovec_copy(rx[None, i], self._vec(ga_out, i, tidx))
        else:
            rx.fill(0.0)
            for i in cutlass.range_constexpr(NV):
                cute.autovec_copy(rx[None, i], self._vec(gdt, i, tidx))
                cute.autovec_copy(rx[None, i], self._vec(ga_out, i, tidx))


def _fma64(a, b, c):
    return cute.math.fma(a, b, c)


class _P3Rows64:
    """One-pass fp64 P3 rows kernel with one fixed-order reduction round for every required statistic."""

    def __init__(self, d, sc, dr, nt, nv):
        self.d, self.sc, self.dr = d, sc, dr
        self.nt, self.nv = nt, nv
        self.nw = nt // 32
        self.ns = 6 if dr else 5
        self.scatter = d <= 1024
        if not (nt * nv * 4 == d):
            raise AssertionError("assertion failed: nt * nv * 4 == d")

    @cute.jit
    def __call__(
        self,
        dn: cute.Tensor,
        xv: cute.Tensor,
        yb: cute.Tensor,
        dxr: cute.Tensor,
        ga: cute.Tensor,
        gb: cute.Tensor,
        sc: cute.Tensor,
        mask: cute.Tensor,
        eps: Float32,
        dt: cute.Tensor,
        a: cute.Tensor,
        stream: cuda.CUstream,
    ):
        m = mask.shape[0]
        self.kernel(dn, xv, yb, dxr, ga, gb, sc, mask, eps, dt, a).launch(
            grid=[m, 1, 1], block=[self.nt, 1, 1], preferred_smem_carveout=_CARVE, stream=stream
        )

    @cute.jit
    def _row(self, t: cute.Tensor, row: Int32):
        m = t.shape[0]
        full = cute.make_tensor(t.iterator, cute.make_layout((m, self.d), stride=(self.d, 1)))
        return full[row, None]

    @cute.jit
    def _vec(self, t: cute.Tensor, i: cutlass.Constexpr, tidx: Int32):
        return cute.local_tile(t, (4,), (i * self.nt + tidx,))

    @cute.jit
    def _rsqrt(self, v: Float64):
        r = cute.math.rsqrt(v.to(Float32), fastmath=True).to(Float64)
        for _ in cutlass.range_constexpr(2):
            r = r * _fma64(Float64(-0.5) * v, r * r, Float64(1.5))
        return r

    @cute.kernel
    def kernel(
        self,
        dn: cute.Tensor,
        xv: cute.Tensor,
        yb: cute.Tensor,
        dxr: cute.Tensor,
        ga: cute.Tensor,
        gb: cute.Tensor,
        sc: cute.Tensor,
        mask: cute.Tensor,
        eps: Float32,
        dt: cute.Tensor,
        a: cute.Tensor,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        row, _, _ = cute.arch.block_idx()
        cute.arch.griddepcontrol_launch_dependents()
        warp = tidx // 32
        lane = tidx % 32
        smem = cutlass.utils.SmemAllocator()
        red = smem.allocate_tensor(
            Float64, cute.make_layout((self.ns, self.nw), stride=(self.nw, 1)), 16
        )

        NV, NS = self.nv, self.ns
        gdn, gxv, gyb = self._row(dn, row), self._row(xv, row), self._row(yb, row)
        gdt, ga_out = self._row(dt, row), self._row(a, row)
        rx = cute.make_rmem_tensor(cute.make_layout((4, NV)), Float32)
        rd = cute.make_rmem_tensor(cute.make_layout((4, NV)), Float32)
        ry = cute.make_rmem_tensor(cute.make_layout((4, NV)), Float32)
        rgb = cute.make_rmem_tensor(cute.make_layout((4, NV)), Float32)
        rga = cute.make_rmem_tensor(cute.make_layout((4, NV)), Float32)
        rr = cute.make_rmem_tensor(cute.make_layout((4, NV)), Float32)
        for i in cutlass.range_constexpr(NV):
            cute.autovec_copy(self._vec(gxv, i, tidx), rx[None, i])
            cute.autovec_copy(self._vec(gdn, i, tidx), rd[None, i])
            cute.autovec_copy(self._vec(gyb, i, tidx), ry[None, i])
            cute.autovec_copy(self._vec(gb, i, tidx), rgb[None, i])
            cute.autovec_copy(self._vec(ga, i, tidx), rga[None, i])
            if cutlass.const_expr(self.dr):
                cute.autovec_copy(self._vec(self._row(dxr, row), i, tidx), rr[None, i])
        live = mask[row] != 0
        scale = Float64(1.0)
        if cutlass.const_expr(self.sc):
            scale = sc[0].to(Float64)

        q = cute.make_rmem_tensor(cute.make_layout((4, NV)), Float64)
        sums = [Float64(0.0) for _ in range(NS)]
        for i in cutlass.range_constexpr(NV):
            for k in cutlass.range_constexpr(4):
                x = rx[k, i].to(Float64)
                y = ry[k, i].to(Float64)
                qq = rgb[k, i].to(Float64) * rd[k, i].to(Float64)
                q[k, i] = qq
                yg = y * rga[k, i].to(Float64)
                sums[0] = _fma64(x, x, sums[0])
                sums[1] = _fma64(x, qq, sums[1])
                sums[2] = _fma64(y, y, sums[2])
                sums[3] = _fma64(yg, qq, sums[3])
                sums[4] = _fma64(yg, x, sums[4])
                if cutlass.const_expr(self.dr):
                    sums[5] = _fma64(yg, rr[k, i].to(Float64), sums[5])
        totals = []
        if cutlass.const_expr(self.scatter):
            v = sums + [Float64(0.0) for _ in range(8 - NS)]
            for o in cutlass.range_constexpr(3):
                half = len(v) // 2
                upper = (lane >> (4 - o)) & 1
                nxt = []
                for i in cutlass.range_constexpr(half):
                    keep = v[i]
                    send = v[half + i]
                    if upper != 0:
                        keep = v[half + i]
                        send = v[i]
                    nxt.append(keep + cute.arch.shuffle_sync_bfly(send, offset=16 >> o))
                v = nxt
            w_tot = v[0]
            for o in cutlass.range_constexpr(2):
                w_tot = w_tot + cute.arch.shuffle_sync_bfly(w_tot, offset=2 >> o)
            if lane % 4 == 0 and lane < 4 * NS:
                red[lane // 4, warp] = w_tot
            cute.arch.sync_threads()
            total = Float64(0.0)
            if lane < NS:
                total = red[lane, 0]
                for w in cutlass.range_constexpr(1, self.nw):
                    total = total + red[lane, w]
            totals = [cute.arch.shuffle_sync(total, j) for j in range(NS)]
        else:
            for j in cutlass.range_constexpr(NS):
                v = sums[j]
                for o in cutlass.range_constexpr(5):
                    v = v + cute.arch.shuffle_sync_bfly(v, offset=16 >> o)
                sums[j] = v
            if lane == 0:
                for j in cutlass.range_constexpr(NS):
                    red[j, warp] = sums[j]
            cute.arch.sync_threads()
            for j in cutlass.range_constexpr(NS):
                v = red[j, 0]
                for w in cutlass.range_constexpr(1, self.nw):
                    v = v + red[j, w]
                totals.append(v)

        inv_d = Float64(1.0 / self.d)
        e64 = eps.to(Float64)
        r_b = self._rsqrt(_fma64(totals[0], inv_d, e64))
        k_b = r_b * r_b * (r_b * (totals[1] * inv_d))
        r_a = self._rsqrt(_fma64(totals[2], inv_d, e64))
        sy = r_b * totals[3] - k_b * totals[4]
        if cutlass.const_expr(self.dr):
            sy = sy + totals[5]
        if cutlass.const_expr(self.sc):
            sy = sy * scale
        k_a = r_a * r_a * (r_a * (sy * inv_d))

        for i in cutlass.range_constexpr(NV):
            for k in cutlass.range_constexpr(4):
                v = r_b * q[k, i] - k_b * rx[k, i].to(Float64)
                if cutlass.const_expr(self.dr):
                    v = v + rr[k, i].to(Float64)
                if cutlass.const_expr(self.sc):
                    v = v * scale
                av = r_a * (rga[k, i].to(Float64) * v) - k_a * ry[k, i].to(Float64)
                rd[k, i] = v.to(Float32)
                rx[k, i] = av.to(Float32)
        if live:
            for i in cutlass.range_constexpr(NV):
                cute.autovec_copy(rd[None, i], self._vec(gdt, i, tidx))
                cute.autovec_copy(rx[None, i], self._vec(ga_out, i, tidx))
        else:
            rx.fill(0.0)
            for i in cutlass.range_constexpr(NV):
                cute.autovec_copy(rx[None, i], self._vec(gdt, i, tidx))
                cute.autovec_copy(rx[None, i], self._vec(ga_out, i, tidx))


class _X3Gemm:
    """go = A @ W_o, gd = A @ W_dv (fp32 A split on chip, bf16 weights N-major as given, fp32 out), one launch."""

    def __init__(self, wg_m, wg_n, bn_wg, bk, stages, split, mailbox_extra, kx, pre_b, has_dv, pdl):
        self.wg_m, self.wg_n = wg_m, wg_n
        self.n_wg = wg_m * wg_n
        self.kx = kx
        self.n_cons = self.n_wg * kx
        if not (kx == 1 or (self.n_wg == 1 and stages >= 4 and stages % 2 == 0)):
            raise AssertionError(
                "assertion failed: kx == 1 or (self.n_wg == 1 and stages >= 4 and (stages % 2 == 0))"
            )
        self.bm, self.bn_wg, self.bn = 64 * wg_m, bn_wg, bn_wg * wg_n
        self.bk, self.rk, self.stages, self.split = bk, 32, stages, split
        self.has_dv, self.pdl = has_dv, pdl
        self.promo = _PROMO_K // bk
        if not (self.promo % 2 == 0 or (self.promo == 1 and bk == 64)):
            raise AssertionError(
                "assertion failed: self.promo % 2 == 0 or (self.promo == 1 and bk == 64)"
            )
        if not (self.bk % self.rk == 0):
            raise AssertionError("assertion failed: self.bk % self.rk == 0")
        self.threads = 128 * (1 + self.n_cons)
        self.max_ntid = 384
        self.push = self.n_wg == 2 and split > 1 and not mailbox_extra
        self.spush = (self.n_wg == 1 and split > 1) or mailbox_extra
        self.share = (self.bm * (self.bn // 4) + split - 1) // split
        self.regs_producer, self.regs_consumer = 40, 232
        self.a_warp = self.n_wg == 1 or split > 1
        self.pre_b = pre_b
        self.rstride = self.bn + 4
        if not (not self.push or (self.bm // split) * (self.bn // 4) % (128 * self.n_cons) == 0):
            raise AssertionError(
                "assertion failed: not self.push or self.bm // split * (self.bn // 4) % (128 * self.n_cons) == 0"
            )

    @cute.jit
    def __call__(
        self,
        a: cute.Tensor,
        bo: cute.Tensor,
        bd: cute.Tensor,
        go: cute.Tensor,
        gd: cute.Tensor,
        stream: cuda.CUstream,
    ):
        bm, bn, bk, st = self.bm, self.bn, self.bk, self.stages
        b_enum = utils.LayoutEnum.from_tensor(bo)
        tiled_mma = sm90_utils.make_trivial_tiled_mma(
            BFloat16,
            BFloat16,
            cute.nvgpu.OperandMajorMode.K,
            b_enum.sm90_mma_major_mode(),
            Float32,
            (self.wg_m, self.wg_n, 1),
            tiler_mn=(64, self.bn_wg),
            a_source=warpgroup.OperandSource.RMEM,
        )
        a_atom = warpgroup.make_smem_layout_atom(
            sm90_utils.get_smem_layout_atom(utils.LayoutEnum.ROW_MAJOR, Float32, bk), Float32
        )
        a_layout = cute.tile_to_shape(a_atom, (bm, bk, st), order=(0, 1, 2))
        b_atom = warpgroup.make_smem_layout_atom(
            sm90_utils.get_smem_layout_atom(b_enum, BFloat16, bn), BFloat16
        )
        b_layout = cute.tile_to_shape(b_atom, (bn, bk, st), order=(1, 0, 2))
        op = cpasync.CopyBulkTensorTileG2SOp()
        tma_a, ta = cpasync.make_tiled_tma_atom(
            op, a, cute.slice_(a_layout, (None, None, 0)), (bm, bk)
        )
        tma_bo, tbo = cpasync.make_tiled_tma_atom(
            op, bo, cute.slice_(b_layout, (None, None, 0)), (bn, bk)
        )
        tma_bd, tbd = tma_bo, tbo
        n_d = Int32(0)
        if cutlass.const_expr(self.has_dv):
            tma_bd, tbd = cpasync.make_tiled_tma_atom(
                op, bd, cute.slice_(b_layout, (None, None, 0)), (bn, bk)
            )
            n_d = cute.ceil_div(gd.shape[1], bn)
        n_o = cute.ceil_div(go.shape[1], bn)
        n_m = cute.ceil_div(a.shape[0], bm)

        @cute.struct
        class Storage:
            bars: cute.struct.MemRange[cutlass.Int64, st * 2]
            sA: cute.struct.Align[cute.struct.MemRange[Float32, cute.cosize(a_layout)], 1024]
            sB: cute.struct.Align[cute.struct.MemRange[BFloat16, cute.cosize(b_layout)], 1024]
            recv: cute.struct.Align[
                cute.struct.MemRange[Float32, bm * bn if self.push else 4], 1024
            ]
            srecv: cute.struct.Align[
                cute.struct.MemRange[
                    Float32, self.share * 4 * (self.split - 1) if self.spush else 4
                ],
                1024,
            ]
            rbar: cute.struct.MemRange[cutlass.Int64, 2]

        self.storage = Storage
        assert (  # noqa: S101
            cute.cosize(a_layout) * 4 + cute.cosize(b_layout) * 2 >= self.kx * bm * self.rstride * 4
        )  # noqa: S101
        self.tx_bytes = cute.size_in_bytes(
            Float32, cute.slice_(a_layout, (None, None, 0))
        ) + cute.size_in_bytes(BFloat16, cute.slice_(b_layout, (None, None, 0)))
        self.kernel(
            tiled_mma, tma_a, ta, tma_bo, tbo, tma_bd, tbd, go, gd, a_layout, b_layout, n_o
        ).launch(
            grid=[(n_o + n_d) * self.split, n_m, 1],
            block=[self.threads, 1, 1],
            cluster=[self.split, 1, 1],
            max_number_threads=[self.max_ntid, 1, 1],
            stream=stream,
            use_pdl=self.pdl,
        )

    @cute.jit
    def _load_split(self, s2r, tSsA_stage, rA32, tSrA32, rAh, rAl, rAu):
        """smem fp32 A fragment -> three exact bf16 terms (RNE): h = bf16(x), l = bf16(x - h), ul = bf16(x - h - l)."""
        cute.copy(s2r, tSsA_stage, tSrA32)
        for p in cutlass.range_constexpr(cute.size(rA32) // 2):
            v = cute.make_tensor(rA32.iterator + 2 * p, cute.make_layout(2)).load()
            ph = cute.make_tensor(rAh.iterator + 2 * p, cute.make_layout(2))
            pl = cute.make_tensor(rAl.iterator + 2 * p, cute.make_layout(2))
            pu = cute.make_tensor(rAu.iterator + 2 * p, cute.make_layout(2))
            ph.store(v.to(BFloat16))
            r = v - _widen(ph)
            pl.store(r.to(BFloat16))
            pu.store((r - _widen(pl)).to(BFloat16))

    @cute.jit
    def _mma(self, tiled_mma, accp, rAh, rAl, rAu, tCrB_stage, fresh: cutlass.Constexpr):
        """Three register-sourced wgmma per k16 (ul, l, h terms) into the truncating partial; `fresh` starts a new partial (the first product overwrites the accumulator: scale-d = 0)."""
        acc_atom = cute.make_mma_atom(tiled_mma.op)
        acc_atom.set(warpgroup.Field.ACCUMULATE, True)
        new_atom = cute.make_mma_atom(tiled_mma.op)
        new_atom.set(warpgroup.Field.ACCUMULATE, False)
        warpgroup.fence()
        for kb in cutlass.range_constexpr(self.rk // 16):
            bsl = tCrB_stage[(None, None, kb)]
            if cutlass.const_expr(fresh and kb == 0):
                cute.gemm(new_atom, accp, rAu[(None, None, kb)], bsl, accp)
            else:
                cute.gemm(acc_atom, accp, rAu[(None, None, kb)], bsl, accp)
            cute.gemm(acc_atom, accp, rAl[(None, None, kb)], bsl, accp)
            cute.gemm(acc_atom, accp, rAh[(None, None, kb)], bsl, accp)
        warpgroup.commit_group()

    @cute.jit
    def _promote(self, acc, accp):
        """acc += accp (round-to-nearest fp32 add); the next partial starts with a fresh (scale-d = 0) wgmma."""
        for i in cutlass.range_constexpr(cute.size(acc)):
            acc[i] = acc[i] + accp[i]

    @cute.jit
    def _push(self, sR, recv, rank, ctid: Int32):
        """Send the rows owned by every other cluster rank q into q's receive slot `rank` (coalesced DSMEM stores)."""
        S, rows, nc4, nthr = self.split, self.bm // self.split, self.bn // 4, 128 * self.n_cons
        rv = cute.make_rmem_tensor(cute.make_layout((1, 4)), Float32)
        for q in cutlass.range_constexpr(S):
            if q != rank:
                dst = cute.make_tensor(cute.arch.map_dsmem_ptr(recv.iterator, q), recv.layout)
                for it in cutlass.range_constexpr(rows * nc4 // nthr):
                    v = it * nthr + ctid
                    r = v // nc4
                    c4 = v % nc4
                    cute.autovec_copy(cute.local_tile(sR, (1, 4), (q * rows + r, c4)), rv)
                    cute.autovec_copy(rv, cute.local_tile(dst[(None, None, rank)], (1, 4), (r, c4)))

    @cute.jit
    def _store_tile_push(self, sR, recv, rank, mC: cute.Tensor, tm: Int32, tn: Int32, ctid: Int32):
        """Rows [rank * bm / split, ...) of the tile: the cluster's partial tiles summed in rank order (this CTA's own partial read from its local tile), one coalesced float4 store per vector."""
        S, rows, nc4, nthr = self.split, self.bm // self.split, self.bn // 4, 128 * self.n_cons
        m_lim, n_lim = mC.shape
        ldc = cute.assume(mC.stride[0], divby=4)
        gC = cute.make_tensor(mC.iterator, cute.make_layout(mC.shape, stride=(ldc, 1)))
        rv = cute.make_rmem_tensor(cute.make_layout((1, 4)), Float32)
        rt = cute.make_rmem_tensor(cute.make_layout((1, 4)), Float32)
        for it in cutlass.range_constexpr(rows * nc4 // nthr):
            v = it * nthr + ctid
            r = v // nc4
            c4 = v % nc4
            for q in cutlass.range_constexpr(S):
                if q == rank:
                    cute.autovec_copy(cute.local_tile(sR, (1, 4), (rank * rows + r, c4)), rt)
                else:
                    cute.autovec_copy(cute.local_tile(recv[(None, None, q)], (1, 4), (r, c4)), rt)
                if cutlass.const_expr(q == 0):
                    for e in cutlass.range_constexpr(4):
                        rv[0, e] = rt[0, e]
                else:
                    for e in cutlass.range_constexpr(4):
                        rv[0, e] = rv[0, e] + rt[0, e]
            gr = tm * self.bm + rank * rows + r
            gc4 = tn * nc4 + c4
            if gr < m_lim and gc4 * 4 < n_lim:
                cute.autovec_copy(rv, cute.local_tile(gC, (1, 4), (gr, gc4)))

    @cute.jit
    def _ld_sum(self, sR, sR2, r, c4, dst: cute.Tensor):
        """Load WG0's partial, then add WG1's partial in fixed order for K-sharing routes."""
        cute.autovec_copy(cute.local_tile(sR, (1, 4), (r, c4)), dst)
        if cutlass.const_expr(sR2 is not None):
            t2 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
            cute.autovec_copy(cute.local_tile(sR2, (1, 4), (r, c4)), t2)
            for e in cutlass.range_constexpr(4):
                dst[e] = dst[e] + t2[e]

    @cute.jit
    def _send_shares(self, sR, sR2, recv, rbar, rank, ctid: Int32):
        """Every other rank q gets its even share of this CTA's float4 vectors, written straight into q's receive slot (rank - q - 1) mod S by st.async; completion is counted on q's receive barrier."""
        S, nc4, nthr = self.split, self.bn // 4, 128 * self.n_cons
        nvec = self.bm * nc4
        per = (nvec + S - 1) // S
        nit = (per + nthr - 1) // nthr
        atom = cute.make_copy_atom(cpasync.CopyDsmemStoreOp(), Float32, num_bits_per_copy=128)
        rv = cute.make_rmem_tensor(cute.make_layout(4), Float32)
        for q in cutlass.range_constexpr(S):
            cnt = min(per, nvec - q * per)
            if q != rank:
                dst = cute.make_tensor(cute.arch.map_dsmem_ptr(recv.iterator, q), recv.layout)
                dslot = dst[(None, (rank - q - 1 + S) % S)]
                qbar = cute.arch.map_dsmem_ptr(rbar, q)
                for it in cutlass.range_constexpr(nit):
                    v = it * nthr + ctid
                    if v < cnt:
                        g = q * per + v
                        self._ld_sum(sR, sR2, g // nc4, g % nc4, rv)
                        cute.copy(atom, rv, cute.local_tile(dslot, (4,), (v,)), mbar_ptr=qbar)

    @cute.jit
    def _preload_local_share(self, sR, sR2, rank, ctid: Int32):
        """Load this rank's owned local float4s while peer DSMEM stores are still in flight."""
        S, nc4, nthr = self.split, self.bn // 4, 128 * self.n_cons
        nvec = self.bm * nc4
        per = (nvec + S - 1) // S
        nit = (per + nthr - 1) // nthr
        lo = rank * per
        local = cute.make_rmem_tensor(cute.make_layout((nit, 4), stride=(4, 1)), Float32)
        for it in cutlass.range_constexpr(nit):
            vl = it * nthr + ctid
            v = cutlass.min(lo + vl, nvec - 1)
            self._ld_sum(sR, sR2, v // nc4, v % nc4, local[it, None])
        return local

    @cute.jit
    def _store_tile(
        self, sR, sR2, recv, rank, mC: cute.Tensor, tm: Int32, tn: Int32, ctid: Int32, local=None
    ):
        """This rank's even share of the tile's float4 vectors: the cluster's partials summed in rank order (own one from the local tile, the others from the receive slots), one coalesced float4 store per vector."""
        S, nc4, nthr = self.split, self.bn // 4, 128 * self.n_cons
        nvec = self.bm * nc4
        per = (nvec + S - 1) // S
        nit = (per + nthr - 1) // nthr
        lo = rank * per
        hi = cutlass.min(lo + per, nvec)
        m_lim, n_lim = mC.shape
        ldc = cute.assume(mC.stride[0], divby=4)
        gC = cute.make_tensor(mC.iterator, cute.make_layout(mC.shape, stride=(ldc, 1)))
        rv = cute.make_rmem_tensor(cute.make_layout((1, 4)), Float32)
        rt = cute.make_rmem_tensor(cute.make_layout((1, 4)), Float32)
        for it in cutlass.range_constexpr(nit):
            vl = it * nthr + ctid
            v = cutlass.min(lo + vl, nvec - 1)
            for q in cutlass.range_constexpr(S):
                if q == rank:
                    if cutlass.const_expr(local is None):
                        self._ld_sum(sR, sR2, v // nc4, v % nc4, rt[(0, None)])
                    else:
                        cute.autovec_copy(local[it, None], rt[(0, None)])
                else:
                    slot = recv[(None, (q - rank - 1 + S) % S)]
                    cute.autovec_copy(
                        cute.local_tile(slot, (4,), (cutlass.min(vl, hi - lo - 1),)), rt[(0, None)]
                    )
                if cutlass.const_expr(q == 0):
                    for e in cutlass.range_constexpr(4):
                        rv[0, e] = rt[0, e]
                else:
                    for e in cutlass.range_constexpr(4):
                        rv[0, e] = rv[0, e] + rt[0, e]
            gr = tm * self.bm + v // nc4
            gc4 = tn * nc4 + v % nc4
            if lo + vl < hi and gr < m_lim and gc4 * 4 < n_lim:
                cute.autovec_copy(rv, cute.local_tile(gC, (1, 4), (gr, gc4)))

    @cute.kernel
    def kernel(
        self,
        tiled_mma: cute.TiledMma,
        tma_a: cute.CopyAtom,
        mA: cute.Tensor,
        tma_bo: cute.CopyAtom,
        mBo: cute.Tensor,
        tma_bd: cute.CopyAtom,
        mBd: cute.Tensor,
        mGo: cute.Tensor,
        mGd: cute.Tensor,
        a_layout: cute.ComposedLayout,
        b_layout: cute.ComposedLayout,
        n_o: Int32,
    ):
        bm, bn, bk, st, S = self.bm, self.bn, self.bk, self.stages, self.split
        tidx, _, _ = cute.arch.thread_idx()
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        bidx, bidy, _ = cute.arch.block_idx()
        if warp_idx == 0:
            cpasync.prefetch_descriptor(tma_a)
            cpasync.prefetch_descriptor(tma_bo)
            if cutlass.const_expr(self.has_dv):
                cpasync.prefetch_descriptor(tma_bd)

        smem = cutlass.utils.SmemAllocator()
        storage = smem.allocate(self.storage)
        pipe = pipeline.PipelineTmaAsync.create(
            barrier_storage=storage.bars.data_ptr(),
            num_stages=st,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, self.n_wg * 4),
            tx_count=self.tx_bytes,
            cta_layout_vmnk=cute.make_layout((1, 1, 1, 1)),
        )
        sA = storage.sA.get_tensor(a_layout.outer, swizzle=a_layout.inner)
        sB = storage.sB.get_tensor(b_layout.outer, swizzle=b_layout.inner)
        sR_all = cute.make_tensor(
            storage.sA.data_ptr(),
            cute.make_layout((bm, bn, self.kx), stride=(self.rstride, 1, bm * self.rstride)),
        )
        sR = sR_all[None, None, 0]
        sR2 = None
        if cutlass.const_expr(self.kx == 2):
            sR2 = sR_all[None, None, 1]
        recv = cute.make_tensor(
            storage.recv.data_ptr(),
            cute.make_layout((bm // S, bn, S), stride=(bn, 1, (bm // S) * bn)),
        )
        srecv = cute.make_tensor(
            storage.srecv.data_ptr(),
            cute.make_layout((self.share * 4, max(S - 1, 1)), stride=(1, self.share * 4)),
        )
        rbar = storage.rbar.data_ptr()
        pm = ((4, 2, bm // 8), (2, 1, 8))
        sA_p = cute.composition(sA, cute.make_layout((pm[0], bk, st), stride=(pm[1], bm, bm * bk)))
        sR_p = cute.composition(sR, cute.make_layout((pm[0], bn), stride=(pm[1], bm)))
        sR2_p = sR_p
        if cutlass.const_expr(self.kx == 2):
            sR2_p = cute.composition(sR2, cute.make_layout((pm[0], bn), stride=(pm[1], bm)))

        if cutlass.const_expr(self.spush):
            if tidx == 0:
                mine = cutlass.min(
                    Int32(self.share), Int32(bm * (bn // 4)) - (bidx % S) * self.share
                )
                cute.arch.mbarrier_init(rbar, 1)
                cute.arch.mbarrier_init_fence()
                cute.arch.mbarrier_arrive_and_expect_tx(rbar, mine * (16 * (S - 1)))
        if cutlass.const_expr(self.push or self.spush):
            cute.arch.cluster_arrive_relaxed()
        rank = bidx % S
        tile_n = bidx // S
        is_dv = tile_n >= n_o
        ln = tile_n
        if is_dv:
            ln = tile_n - n_o

        gA = cute.local_tile(mA, (bm, bk), (bidy, None))
        nkt_all = cute.size(gA, mode=[2])
        kpc = (nkt_all + (S - 1)) // S
        kt0 = rank * kpc
        nkt = cutlass.max(cutlass.min(kpc, nkt_all - kt0), 0)

        if warp_idx < 4:
            cute.arch.setmaxregister_decrease(self.regs_producer)
            tAsA, tAgA = cpasync.tma_partition(
                tma_a,
                0,
                cute.make_layout(1),
                cute.group_modes(sA, 0, 2),
                cute.group_modes(gA, 0, 2),
            )
            n_pre = cutlass.min(nkt, self.pre_b)
            if warp_idx == 0:
                gBo = cute.local_tile(mBo, (bn, bk), (ln, None))
                tBsB, tBgBo = cpasync.tma_partition(
                    tma_bo,
                    0,
                    cute.make_layout(1),
                    cute.group_modes(sB, 0, 2),
                    cute.group_modes(gBo, 0, 2),
                )
                tBgBd = tBgBo
                if cutlass.const_expr(self.has_dv):
                    gBd = cute.local_tile(mBd, (bn, bk), (ln, None))
                    _, tBgBd = cpasync.tma_partition(
                        tma_bd,
                        0,
                        cute.make_layout(1),
                        cute.group_modes(sB, 0, 2),
                        cute.group_modes(gBd, 0, 2),
                    )
                pst = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, st)
                for kt in cutlass.range(n_pre, unroll=1):
                    pipe.producer_acquire(pst)
                    bar = pipe.producer_get_barrier(pst)
                    if cutlass.const_expr(self.has_dv):
                        if is_dv:
                            cute.copy(
                                tma_bd,
                                tBgBd[(None, kt0 + kt)],
                                tBsB[(None, pst.index)],
                                tma_bar_ptr=bar,
                            )
                        else:
                            cute.copy(
                                tma_bo,
                                tBgBo[(None, kt0 + kt)],
                                tBsB[(None, pst.index)],
                                tma_bar_ptr=bar,
                            )
                    else:
                        cute.copy(
                            tma_bo,
                            tBgBo[(None, kt0 + kt)],
                            tBsB[(None, pst.index)],
                            tma_bar_ptr=bar,
                        )
                    pst.advance()
                cute.arch.griddepcontrol_wait()
                if cutlass.const_expr(not self.a_warp):
                    ast = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, st)
                    for kt in cutlass.range(n_pre, unroll=1):
                        cute.copy(
                            tma_a,
                            tAgA[(None, kt0 + kt)],
                            tAsA[(None, ast.index)],
                            tma_bar_ptr=pipe.producer_get_barrier(ast),
                        )
                        ast.advance()
                for kt in cutlass.range(n_pre, nkt, unroll=1):
                    pipe.producer_acquire(pst)
                    bar = pipe.producer_get_barrier(pst)
                    if cutlass.const_expr(self.has_dv):
                        if is_dv:
                            cute.copy(
                                tma_bd,
                                tBgBd[(None, kt0 + kt)],
                                tBsB[(None, pst.index)],
                                tma_bar_ptr=bar,
                            )
                        else:
                            cute.copy(
                                tma_bo,
                                tBgBo[(None, kt0 + kt)],
                                tBsB[(None, pst.index)],
                                tma_bar_ptr=bar,
                            )
                    else:
                        cute.copy(
                            tma_bo,
                            tBgBo[(None, kt0 + kt)],
                            tBsB[(None, pst.index)],
                            tma_bar_ptr=bar,
                        )
                    cute.copy(
                        tma_a, tAgA[(None, kt0 + kt)], tAsA[(None, pst.index)], tma_bar_ptr=bar
                    )
                    pst.advance()
                pipe.producer_tail(pst)
            elif warp_idx == 1:
                cute.arch.griddepcontrol_wait()
                if cutlass.const_expr(self.a_warp):
                    ast = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, st)
                    for kt in cutlass.range(n_pre, unroll=1):
                        cute.copy(
                            tma_a,
                            tAgA[(None, kt0 + kt)],
                            tAsA[(None, ast.index)],
                            tma_bar_ptr=pipe.producer_get_barrier(ast),
                        )
                        ast.advance()
            else:
                cute.arch.griddepcontrol_wait()
            if cutlass.const_expr(self.push):
                cute.arch.cluster_wait()
                if cutlass.const_expr(self.bk != 64):
                    cute.arch.cluster_arrive()
                    cute.arch.cluster_wait()
            elif cutlass.const_expr(self.spush):
                cute.arch.cluster_wait()
        else:
            cute.arch.setmaxregister_increase(self.regs_consumer)
            cute.arch.griddepcontrol_wait()
            ctid = tidx - 128
            cwg = 0
            mtid = ctid
            nown = nkt
            if cutlass.const_expr(self.kx == 2):
                cwg = warp_idx // 4 - 1
                mtid = ctid - 128 * cwg
                nown = (nkt + 1 - cwg) // 2
            thr_mma = tiled_mma.get_slice(mtid)
            tiled_mma.set(warpgroup.Field.ACCUMULATE, True)
            tCrB = tiled_mma.make_fragment_B(thr_mma.partition_B(sB))
            a_shape = thr_mma.partition_shape_A((bm, self.rk))
            rAh0 = thr_mma.make_fragment_A(a_shape)
            rAl0 = thr_mma.make_fragment_A(a_shape)
            rAu0 = thr_mma.make_fragment_A(a_shape)
            rAh1 = thr_mma.make_fragment_A(a_shape)
            rAl1 = thr_mma.make_fragment_A(a_shape)
            rAu1 = thr_mma.make_fragment_A(a_shape)
            s2r = cute.make_tiled_copy_A(
                cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), Float32, num_bits_per_copy=64),
                tiled_mma,
            )
            thr_s2r = s2r.get_slice(mtid)
            tSsA = thr_s2r.partition_S(sA_p)
            tSsA_h = cute.logical_divide(tSsA, (None, None, self.bk // self.rk, None))
            tCrB_h = cute.logical_divide(tCrB, (None, None, self.bk // self.rk, None))
            rA32 = cute.make_rmem_tensor(a_shape, Float32)
            tSrA32 = thr_s2r.retile(rA32)
            acc_shape = thr_mma.partition_shape_C((bm, bn))
            acc = cute.make_rmem_tensor(acc_shape, Float32)
            accp = cute.make_rmem_tensor(acc_shape, Float32)
            acc.fill(0.0)
            accp.fill(0.0)
            rst = pipeline.PipelineState(st, Int32(0), Int32(cwg), Int32(0))
            fst = pipeline.PipelineState(st, Int32(0), Int32(cwg), Int32(0))
            mst = pipeline.PipelineState(st, Int32(0), Int32(cwg), Int32(0))
            if nown > 0:
                pipe.consumer_wait(rst)
                if cutlass.const_expr(self.promo == 1):
                    self._load_split(
                        s2r,
                        tSsA_h[(None, None, (None, 0), rst.index)],
                        rA32,
                        tSrA32,
                        rAh0,
                        rAl0,
                        rAu0,
                    )
                else:
                    self._load_split(
                        s2r, tSsA[(None, None, None, rst.index)], rA32, tSrA32, rAh0, rAl0, rAu0
                    )
                rst.advance()
                if cutlass.const_expr(self.kx == 2):
                    rst.advance()
            if cutlass.const_expr(self.promo == 1):
                for j in cutlass.range(nown, unroll=1):
                    tile = fst.index
                    self._mma(
                        tiled_mma,
                        accp,
                        rAh0,
                        rAl0,
                        rAu0,
                        tCrB_h[(None, None, (None, 0), tile)],
                        True,
                    )
                    self._load_split(
                        s2r, tSsA_h[(None, None, (None, 1), tile)], rA32, tSrA32, rAh1, rAl1, rAu1
                    )
                    self._mma(
                        tiled_mma,
                        accp,
                        rAh1,
                        rAl1,
                        rAu1,
                        tCrB_h[(None, None, (None, 1), tile)],
                        False,
                    )
                    warpgroup.wait_group(1)
                    if j + 1 < nown:
                        pipe.consumer_wait(rst)
                        self._load_split(
                            s2r,
                            tSsA_h[(None, None, (None, 0), rst.index)],
                            rA32,
                            tSrA32,
                            rAh0,
                            rAl0,
                            rAu0,
                        )
                        rst.advance()
                        if cutlass.const_expr(self.kx == 2):
                            rst.advance()
                    warpgroup.wait_group(0)
                    pipe.consumer_release(fst)
                    fst.advance()
                    if cutlass.const_expr(self.kx == 2):
                        fst.advance()
                    self._promote(acc, accp)
            else:
                for j in cutlass.range(0, nown, self.promo, unroll=1):
                    for t in cutlass.range_constexpr(self.promo):
                        if j + t < nown:
                            if cutlass.const_expr(t % 2 == 0):
                                self._mma(
                                    tiled_mma,
                                    accp,
                                    rAh0,
                                    rAl0,
                                    rAu0,
                                    tCrB[(None, None, None, mst.index)],
                                    t == 0,
                                )
                            else:
                                self._mma(
                                    tiled_mma,
                                    accp,
                                    rAh1,
                                    rAl1,
                                    rAu1,
                                    tCrB[(None, None, None, mst.index)],
                                    False,
                                )
                            mst.advance()
                            if cutlass.const_expr(self.kx == 2):
                                mst.advance()
                            if cutlass.const_expr(t > 0):
                                warpgroup.wait_group(1)
                                pipe.consumer_release(fst)
                                fst.advance()
                                if cutlass.const_expr(self.kx == 2):
                                    fst.advance()
                            if j + t + 1 < nown:
                                pipe.consumer_wait(rst)
                                if cutlass.const_expr(t % 2 == 0):
                                    self._load_split(
                                        s2r,
                                        tSsA[(None, None, None, rst.index)],
                                        rA32,
                                        tSrA32,
                                        rAh1,
                                        rAl1,
                                        rAu1,
                                    )
                                else:
                                    self._load_split(
                                        s2r,
                                        tSsA[(None, None, None, rst.index)],
                                        rA32,
                                        tSrA32,
                                        rAh0,
                                        rAl0,
                                        rAu0,
                                    )
                                rst.advance()
                                if cutlass.const_expr(self.kx == 2):
                                    rst.advance()
                    warpgroup.wait_group(0)
                    pipe.consumer_release(fst)
                    fst.advance()
                    if cutlass.const_expr(self.kx == 2):
                        fst.advance()
                    self._promote(acc, accp)
            cute.arch.barrier(barrier_id=1, number_of_threads=128 * self.n_cons)
            tCsR = thr_mma.partition_C(sR_p)
            if cutlass.const_expr(self.kx == 2):
                tCsR2 = thr_mma.partition_C(sR2_p)
                if cwg == 1:
                    for i in cutlass.range_constexpr(cute.size(acc)):
                        tCsR2[i] = acc[i]
                else:
                    for i in cutlass.range_constexpr(cute.size(acc)):
                        tCsR[i] = acc[i]
            else:
                for i in cutlass.range_constexpr(cute.size(acc)):
                    tCsR[i] = acc[i]
            cute.arch.barrier(barrier_id=1, number_of_threads=128 * self.n_cons)
            if cutlass.const_expr(self.push):
                cute.arch.cluster_wait()
                self._push(sR, recv, rank, ctid)
                cute.arch.cluster_arrive()
                cute.arch.cluster_wait()
                if cutlass.const_expr(self.has_dv):
                    if is_dv:
                        self._store_tile_push(sR, recv, rank, mGd, bidy, ln, ctid)
                    else:
                        self._store_tile_push(sR, recv, rank, mGo, bidy, ln, ctid)
                else:
                    self._store_tile_push(sR, recv, rank, mGo, bidy, ln, ctid)
            else:
                local = None
                if cutlass.const_expr(self.spush):
                    cute.arch.cluster_wait()
                    self._send_shares(sR, sR2, srecv, rbar, rank, ctid)
                    local = self._preload_local_share(sR, sR2, rank, ctid)
                    cute.arch.fence_acq_rel_cta()
                    cute.arch.mbarrier_wait(rbar, 0)
                if cutlass.const_expr(self.has_dv):
                    if is_dv:
                        self._store_tile(sR, sR2, srecv, rank, mGd, bidy, ln, ctid, local)
                    else:
                        self._store_tile(sR, sR2, srecv, rank, mGo, bidy, ln, ctid, local)
                else:
                    self._store_tile(sR, sR2, srecv, rank, mGo, bidy, ln, ctid, local)


_CACHE = {}


def _stream():
    return cuda.CUstream(torch.cuda.current_stream().cuda_stream)


def _dyn(t, lead):
    return from_dlpack(t, assumed_align=16, use_32bit_stride=True).mark_layout_dynamic(
        leading_dim=lead
    )


def _dyn64(t, lead):
    return from_dlpack(t, assumed_align=16, use_32bit_stride=False).mark_layout_dynamic(
        leading_dim=lead
    )


_SMS = 132
_KX, _PRE = 2, 4


_MAX_CLUSTERS = {2: 66, 3: 39, 4: 30, 5: 22, 6: 17, 7: 15, 8: 15}


_BNS = (128, 112, 96, 80)
_NARROWER = 1.08


def _split_for(tiles, nkt, pow2):
    """Cluster split (<= 8) that keeps the grid in one wave (CTAs and co-resident clusters) with every CTA >= 2 k tiles and minimizes the k tiles per CTA (the smallest such split; powers of two only for the push exchange, whose rank slices are whole row ranges)."""
    best = 1
    for s in (2, 4, 8) if pow2 else range(2, 9):
        if (
            tiles * s <= _SMS
            and tiles <= _MAX_CLUSTERS[s]
            and nkt >= 2 * s
            and -(-nkt // s) < -(-nkt // best)
        ):
            best = s
    return best


_SMEM = 227 * 1024 - 2048


def _fit_stages(cfg):
    """Fewest-stage fallback so every in-scope shape fits the 227 KB per-CTA shared memory."""
    wg_m, wg_n, bn_wg, bk, stages, split, mailbox, kx, pre = cfg
    bm, bn = 64 * wg_m, bn_wg * wg_n
    push = wg_m * wg_n == 2 and split > 1 and not mailbox
    spush = (wg_m * wg_n == 1 and split > 1) or mailbox
    extra = (bm * bn * 4 if push else 0) + (
        (-(-bm * bn // 4 // split)) * 16 * (split - 1) if spush else 0
    )
    while stages > 3 and stages * (bm * bk * 4 + bn * bk * 2) + extra > _SMEM:
        stages -= 1
    if kx == 2:
        stages = stages // 2 * 2
    return wg_m, wg_n, bn_wg, bk, stages, split, mailbox, kx, min(pre, stages)


def _gemm_cfg(m, n, ko, k2):
    return _fit_stages(_gemm_cfg_raw(m, n, ko, k2))


def _gemm_cfg_raw(m, n, ko, k2):
    """Single-consumer 64 x 128 CTA tiles (small register / smem footprint: the CTA fits beside a CTA of the rows launch, so its weight stream overlaps that launch) for small M or short per-CTA reductions; two consumer warpgroups on 128 x 128 tiles (half the weight-tile traffic, better MMA overlap) for long ones."""
    if m == 512 and n in (768, 1024) and ko == 1024 and k2 == 96:
        return 1, 1, 80, 64, 5, 1, False, 2, 1
    if m == 384 and n in (768, 1024) and ko == 1024 and k2 == 96:
        return 1, 1, 64, 64, 5, 1, False, 2, 1
    if m == 128 and n == 768 and ko == 1024 and k2 == 96:
        return 1, 1, 48, 64, 5, 2, False, 2, 3
    if m == 128 and n == 1024 and ko == 1024 and k2 == 96:
        return 1, 1, 48, 64, 5, 2, False, 2, 3
    if m == 64 and n in (768, 1024) and ko == 1024 and k2 == 96:
        return 1, 1, 40, 64, 5, 4, False, 2, 2
    if m == 64 and n == 1280 and ko == 2048 and k2 == 192:
        return 1, 1, 80, 64, 5, 4, False, 2, 4
    if m == 128 and n == 1280 and ko == 2048 and k2 == 192:
        return 1, 1, 80, 64, 5, 2, False, 2, 2
    if m == 256 and n == 1280 and ko == 2048 and k2 == 192:
        return 1, 1, 80, 64, 5, 1, False, 2, 1
    if m == 64 and n == 2048 and ko == 3072 and k2 == 288:
        return 1, 1, 128, 64, 4, 4, False, 2, 4
    if m == 384 and n == 1280 and ko == 2048 and k2 == 192:
        return 1, 1, 112, 64, 5, 1, False, 2, 1
    if m == 128 and n == 2048 and ko == 3072 and k2 == 288:
        return 1, 1, 112, 64, 5, 2, False, 2, 3
    if m == 128 and n == 3072 and ko == 2048 and k2 == 288:
        return 1, 1, 80, 64, 5, 2, False, 2, 2
    if m == 256 and n == 2048 and ko == 3072 and k2 == 288:
        return 1, 1, 112, 64, 5, 1, False, 2, 1
    nkt = -(-n // 32)
    best1 = None
    for bn in _BNS:
        tiles1 = -(-m // 64) * (-(-ko // bn) + -(-k2 // bn))
        split1 = min(_split_for(tiles1, nkt, False), 4)
        ctas = tiles1 * split1 if tiles1 * split1 <= _SMS else 0
        if best1 is None or ctas > best1[0] * _NARROWER:
            best1 = (ctas, bn, split1)
    _, bn1, split1 = best1
    if m <= 128 or (m <= 384 and -(-nkt // split1) <= 32):
        if n % 64 == 0 and (n // 64) % split1 == 0:
            return 1, 1, bn1, 64, 5, split1, False, _KX, 2
        return 1, 1, bn1, 32, 10, split1, False, _KX, _PRE
    best = None
    for bn in _BNS:
        tiles2 = -(-m // 128) * (-(-ko // bn) + -(-k2 // bn))
        split2 = _split_for(tiles2, nkt, True)
        ctas = tiles2 * split2 if tiles2 * split2 <= _SMS else 0
        if (best is None or ctas > best[0] * _NARROWER) and (128 // split2) * (bn // 4) % 256 == 0:
            best = (ctas, bn, split2)
    _, bn, split2 = best
    mailbox_extra = split2 > 1 and m == 512 and n == 1024 and ko == 1024 and k2 == 96
    stages2 = 7 if split2 > 1 and -(-nkt // split2) == 20 else (6 if split2 > 1 else 8)
    if n % 64 == 0 and (n // 64) % split2 == 0:
        return 2, 1, bn, 64, 4, split2, split2 > 1, 1, 2
    return 2, 1, bn, 32, stages2, split2, mailbox_extra, 1, 2


def _gemm(a, w_o, w_dv, go, gd, pdl):
    m, n = a.shape
    has_dv = gd.shape[1] > 0
    cfg = _gemm_cfg(m, n, go.shape[1], gd.shape[1])
    wide_go = go.stride(0) != go.shape[1]
    key = ("gemm",) + cfg + (has_dv, bool(pdl), wide_go)
    go_arg = _dyn64(go, 1) if wide_go else _dyn(go, 1)
    args = [
        _dyn(a, 1),
        _dyn(w_o.t(), 0),
        _dyn(w_dv.t(), 0) if has_dv else _dyn(w_o.t(), 0),
        go_arg,
        _dyn(gd, 1) if has_dv else go_arg,
        _stream(),
    ]
    fn = _CACHE.get(key)
    if fn is None:
        fn = cute.compile(_X3Gemm(*cfg, has_dv, bool(pdl)), *args)
        _CACHE[key] = fn
    fn(*args)


def _rows_geom(d):
    """Choose at most 256 threads with an integral number of float4 values per thread."""
    p = d // 128
    for nv in range(1, p + 1):
        if p % nv == 0 and d // (4 * nv) <= 256:
            return d // (4 * nv), nv
    return 32, p


def _rows(eps, dn, x_v, y_br, g_a, g_b, scalar, dx_res, mask, dt_out, a):
    m, d = dn.shape
    sc, dr = scalar is not None, dx_res is not None
    use_fp32 = m >= 64
    if use_fp32 and d >= 768 and d % 128 == 0:
        nt = 192 if d == 768 else (160 if d == 1280 else 128)
        key = ("rows32", d, sc, dr, nt)
        args = [
            _dyn(dn, 1),
            _dyn(x_v, 1),
            _dyn(y_br, 1),
            _dyn(dx_res if dr else dn, 1),
            _dyn(g_a, 0),
            _dyn(g_b, 0),
            _dyn(scalar if sc else g_a, 0),
            _dyn(mask, 0),
            Float32(float(eps)),
            _dyn(dt_out, 1),
            _dyn(a, 1),
            _stream(),
        ]
        fn = _CACHE.get(key)
        if fn is None:
            fn = cute.compile(_P3Rows(d, sc, dr, nt), *args)
            _CACHE[key] = fn
        fn(*args)
        return
    nt, nv = _rows_geom(d)
    key = ("rows64", d, sc, dr, nt, nv)
    args = [
        _dyn(dn, 1),
        _dyn(x_v, 1),
        _dyn(y_br, 1),
        _dyn(dx_res if dr else dn, 1),
        _dyn(g_a, 0),
        _dyn(g_b, 0),
        _dyn(scalar if sc else g_a, 0),
        _dyn(mask, 0),
        Float32(float(eps)),
        _dyn(dt_out, 1),
        _dyn(a, 1),
        _stream(),
    ]
    fn = _CACHE.get(key)
    if fn is None:
        fn = cute.compile(_P3Rows64(d, sc, dr, nt, nv), *args)
        _CACHE[key] = fn
    fn(*args)


def _check_mat(t, name, dtype, rows=None, cols=None, contiguous=True):
    if (
        t is None
        or not isinstance(t, torch.Tensor)
        or t.dim() != 2
        or t.dtype != dtype
        or not t.is_cuda
    ):
        raise ValueError(f"{name}: expected a 2-D {dtype} CUDA tensor")
    if rows is not None and t.shape[0] != rows:
        raise ValueError(f"{name}: {t.shape[0]} rows, expected {rows}")
    if cols is not None and t.shape[1] != cols:
        raise ValueError(f"{name}: {t.shape[1]} columns, expected {cols}")
    if t.shape[1] > 0 and (t.stride(1) != 1 or (contiguous and t.stride(0) != t.shape[1])):
        raise ValueError(f"{name}: unsupported layout {tuple(t.stride())}")
    if t.data_ptr() % 16 or (t.stride(0) * t.element_size()) % 16:
        raise ValueError(f"{name}: needs 16-byte aligned rows")
    if t.shape[0] * max(t.shape[1], 1) >= _LIM:
        raise ValueError(f"{name}: {t.shape[0]} x {t.shape[1]} reaches 2^31 elements")


def _check_vec(t, name, n, dtype=torch.float32):
    if (
        t is None
        or t.dim() != 1
        or t.shape[0] != n
        or t.dtype != dtype
        or not t.is_contiguous()
        or not t.is_cuda
    ):
        raise ValueError(f"{name}: expected a contiguous ({n},) {dtype} CUDA tensor")
    if t.data_ptr() % 16:
        raise ValueError(f"{name}: needs a 16-byte aligned base")


def run_o_dv_bwd(dy, w_o, w_dv, go, gd, *, pdl=False, p3=None):
    """go (M, HQ DH) = A @ w_o, gd (M, K2DV) = A @ w_dv; A = dy, or the P3 prologue's cotangent when p3 is given (p3 = (eps, dn, x_v, y_br, g_a, g_b, scalar, dx_res, mask, dt_out), dy None)."""
    if w_o is None or w_o.dim() != 2:
        raise ValueError("w_o: expected (D, HQ DH)")
    n, ko = w_o.shape
    _check_mat(w_o, "w_o", torch.bfloat16)
    _check_mat(w_dv, "w_dv", torch.bfloat16, rows=n)
    k2 = w_dv.shape[1]
    if n < 64 or n % 64 or ko < 64 or ko % 64 or k2 % 8:
        raise ValueError(f"unsupported GEMM shape D={n}, K={ko}, K2={k2}")
    if p3 is not None:
        if dy is not None:
            raise ValueError("P3: dy must be None")
        if len(p3) != 10:
            raise ValueError("p3 = (eps, dn, x_v, y_br, g_a, g_b, scalar, dx_res, mask, dt_out)")
        eps, dn, x_v, y_br, g_a, g_b, scalar, dx_res, mask, dt_out = p3
        m = dn.shape[0] if isinstance(dn, torch.Tensor) and dn.dim() == 2 else -1
        if m < 1 or n % 128 or n > 4096:
            raise ValueError(f"P3 scope: D a multiple of 128 up to 4096 (got D={n})")
        for t, name in ((dn, "dn"), (x_v, "x_v"), (y_br, "y_br"), (dt_out, "dt_out")):
            _check_mat(t, name, torch.float32, rows=m, cols=n)
        if dx_res is not None:
            _check_mat(dx_res, "dx_res", torch.float32, rows=m, cols=n)
        _check_vec(g_a, "g_a", n)
        _check_vec(g_b, "g_b", n)
        if scalar is not None:
            _check_vec(scalar, "scalar", 1)
        _check_vec(mask, "mask", m, torch.int32)
        if any(dt_out.data_ptr() == t.data_ptr() for t in (dn, x_v, y_br, g_a, g_b, mask)) or (
            dx_res is not None and dt_out.data_ptr() == dx_res.data_ptr()
        ):
            raise ValueError("dt_out must not alias an input")
    else:
        _check_mat(dy, "dy", torch.float32, cols=n)
        m = dy.shape[0]
    _check_mat(go, "go", torch.float32, rows=m, cols=ko, contiguous=False)
    _check_mat(gd, "gd", torch.float32, rows=m, cols=k2)
    if m == 0:
        return
    if p3 is not None:
        a = torch.empty((m, n), dtype=torch.float32, device=dn.device)
        _rows(eps, dn, x_v, y_br, g_a, g_b, scalar, dx_res, mask, dt_out, a)
        _gemm(a, w_o, w_dv, go, gd, True)
    else:
        _gemm(dy, w_o, w_dv, go, gd, pdl)


def run_qkv_norm_bwd(dq, dk, dv, dgq, dgk, qk, w, g_q, g_k, hq, eps, dx, *, pdl=False):
    raise ValueError("qkv_norm_bwd is out of scope of this problem (o_dv_bwd only)")


def run_gate_up_bwd(dh, gu, w, dx, *, pdl=False):
    raise ValueError("gate_up_bwd is out of scope of this problem (o_dv_bwd only)")


def run_down_bwd(dy, w, dh, *, pdl=False, p3=None):
    raise ValueError("down_bwd is out of scope of this problem (o_dv_bwd only)")
