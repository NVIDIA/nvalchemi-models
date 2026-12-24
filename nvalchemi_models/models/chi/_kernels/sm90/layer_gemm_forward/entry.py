# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CuTe DSL (sm_90a) named entries of the default (bf16) layer forward GEMMs (``layer_gemm_forward``), called through the op's entry table."""

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
import cutlass.utils as utils
import cutlass.utils.hopper_helpers as sm90_utils
import down_multicast
import down_padded
import down_ring
import down_swap
import layer_fwd_down_wide
import odv_persistent_pair as _persist_impl
import torch
from cutlass import BFloat16, Float32, Int32
from cutlass.cute.nvgpu import cpasync, warp, warpgroup
from cutlass.pipeline import pipeline_init_arrive, pipeline_init_wait
from odv_shared import (
    _MAX_CTAS,
    _SMEM_BUDGET,
    DH,
    EPI_F32,
    EPI_GU,
    EPI_QKV,
    _check_activation,
    _fake,
    _feasible,
    _ld4,
    _plan,
    _Slot,
    _sms,
    _stream,
    _validate_gemm_inputs,
    _validate_matrix,
)

NB = 64

_SMEM_BUDGET_P2 = 176 * 1024
_TAIL_RESIDENT_BYTES = 24 * 1024


_CACHE = {}


def _validate_eps(eps):
    value = float(eps)
    if value not in tuple(10.0 ** (-float(power)) for power in range(1, 13)):
        raise ValueError("eps is outside the declared 10^-1 through 10^-12 scope")


def _validate_p2(p2, m, k):
    if not isinstance(p2, tuple) or len(p2) != 9:
        raise ValueError("p2 must use the fixed nine-element contract tuple")
    pro, eps, x_res, y_br, g_a, g_b, scalar, mask, v_out = p2
    _validate_eps(eps)
    if pro not in (1, 2, 3) or k > 4096 or k % 128:
        raise ValueError("P2 mode or D dimension is outside scope")
    _validate_matrix(x_res, m, k, "x_res")
    if g_b is None or len(g_b.shape) != 1 or int(g_b.shape[0]) != k:
        raise ValueError("g_b has an out-of-scope shape")
    if mask is None or len(mask.shape) != 1 or int(mask.shape[0]) != m:
        raise ValueError("mask has an out-of-scope shape")
    if pro == 1:
        if y_br is not None or g_a is not None or scalar is not None or v_out is not None:
            raise ValueError("PRO 1 received PRO 2/3-only operands")
    else:
        _validate_matrix(y_br, m, k, "y_br")
        _validate_matrix(v_out, m, k, "v_out")
        if g_a is None or len(g_a.shape) != 1 or int(g_a.shape[0]) != k:
            raise ValueError("g_a has an out-of-scope shape")
        if pro == 2 and scalar is not None:
            raise ValueError("PRO 2 must not carry a scalar")
        if pro == 3 and (scalar is None or len(scalar.shape) != 1 or int(scalar.shape[0]) != 1):
            raise ValueError("PRO 3 scalar has an out-of-scope shape")


class _RowsP2:
    """One CTA per row, D / 4 threads (one 16-byte chunk each; D a multiple of 128, <= 4096): the P2 in fp32."""

    def __init__(self, pro, use_pdl):
        self.pro = pro
        self.use_pdl = use_pdl

    @cute.jit
    def __call__(self, mX, mY, mGa, mGb, mS, mMask, mV, mA, eps: Float32, stream: cuda.CUstream):
        m = mX.shape[0]
        k = mX.shape[1]
        self.kernel(mX, mY, mGa, mGb, mS, mMask, mV, mA, eps).launch(
            grid=[m, 1, 1],
            block=[k // 4, 1, 1],
            max_number_threads=[1024, 1, 1],
            stream=stream,
            use_pdl=self.use_pdl,
            preferred_smem_carveout=100,
        )

    @cute.jit
    def _block_sum(
        self, val: Float32, red, base: Int32, nw: Int32, warp: Int32, lane: Int32
    ) -> Float32:
        ws = cute.arch.warp_reduction_sum(val)
        if lane == 0:
            red[base + warp] = ws
        cute.arch.barrier()
        tot = Float32(0.0)
        for w in cutlass.range(nw, unroll=1):
            tot = tot + red[base + w]
        return tot

    @cute.kernel
    def kernel(self, mX, mY, mGa, mGb, mS, mMask, mV, mA, eps: Float32):
        tidx, _, _ = cute.arch.thread_idx()
        row, _, _ = cute.arch.block_idx()
        warp = tidx // 32
        lane = tidx % 32
        K = mX.shape[1]
        nw = K // 128
        kf = Float32(K)

        smem = utils.SmemAllocator()
        red = smem.allocate_tensor(Float32, cute.make_layout(64), byte_alignment=16)

        cute.arch.griddepcontrol_wait()
        cute.arch.griddepcontrol_launch_dependents()

        dead = mMask[row] == 0
        x4 = cute.local_tile(mX, (1, 4), (row, tidx)).load()
        gb4 = cute.local_tile(mGb, (1, 4), (0, tidx)).load()
        vr = cute.make_rmem_tensor((1, 4), Float32)
        vr.store(x4)
        if cutlass.const_expr(self.pro >= 2):
            y4 = cute.local_tile(mY, (1, 4), (row, tidx)).load()
            ga4 = cute.local_tile(mGa, (1, 4), (0, tidx)).load()
            sc = Float32(1.0)
            if cutlass.const_expr(self.pro == 3):
                sc = mS[0, 0]
            yr = cute.make_rmem_tensor((1, 4), Float32)
            yr.store(y4)
            ss = Float32(0.0)
            for e in cutlass.range_constexpr(4):
                ss = ss + yr[0, e] * yr[0, e]
            tot = self._block_sum(ss, red, 0, nw, warp, lane)
            r1 = cute.math.rsqrt(tot / kf + eps, fastmath=True)
            v = x4 + y4 * r1 * ga4
            if cutlass.const_expr(self.pro == 3):
                v = v * sc
            vr.store(v)
            if dead:
                vr.fill(0.0)
            cute.local_tile(mV, (1, 4), (row, tidx)).store(vr.load())
        ss2 = Float32(0.0)
        for e in cutlass.range_constexpr(4):
            ss2 = ss2 + vr[0, e] * vr[0, e]
        tot2 = self._block_sum(ss2, red, 32, nw, warp, lane)
        r2 = cute.math.rsqrt(tot2 / kf + eps, fastmath=True)
        ar = cute.make_rmem_tensor((1, 4), Float32)
        ar.store(vr.load() * r2 * gb4)
        if dead:
            ar.fill(0.0)
        cute.local_tile(mA, (1, 4), (row, tidx)).store(ar.load().to(BFloat16))


class _RowsP2W:
    """One warp per row for D <= 1280 (D = 128 cpl): lane l holds the 16-byte chunks l, l + 32, .. of x / y and of the gains, all loaded up front."""

    def __init__(self, pro, cpl, rpc):
        self.pro, self.cpl = pro, cpl
        self.RPC = rpc

    @cute.jit
    def __call__(self, mX, mY, mGa, mGb, mS, mMask, mV, mA, eps: Float32, stream: cuda.CUstream):
        m = mX.shape[0]
        self.kernel(mX, mY, mGa, mGb, mS, mMask, mV, mA, eps).launch(
            grid=[(m + self.RPC - 1) // self.RPC, 1, 1],
            block=[32 * self.RPC, 1, 1],
            stream=stream,
            use_pdl=False,
            preferred_smem_carveout=100,
        )

    @cute.kernel
    def kernel(self, mX, mY, mGa, mGb, mS, mMask, mV, mA, eps: Float32):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        warp = cute.arch.make_warp_uniform(tidx // 32)
        lane = tidx % 32
        row = bidx * self.RPC + warp
        m = mX.shape[0]
        kf = Float32(mX.shape[1])
        CPL = self.cpl
        cute.arch.griddepcontrol_wait()
        cute.arch.griddepcontrol_launch_dependents()
        if row < m:
            dead = mMask[row] == 0
            sc = Float32(1.0)
            if cutlass.const_expr(self.pro == 3):
                sc = mS[0, 0]
            xs, ys, gas, gbs = [], [], [], []
            for j in cutlass.range_constexpr(CPL):
                c = lane + 32 * j
                xt = cute.make_rmem_tensor((1, 4), Float32)
                xt.store(cute.local_tile(mX, (1, 4), (row, c)).load())
                xs.append(xt)
                gbt = cute.make_rmem_tensor((1, 4), Float32)
                gbt.store(cute.local_tile(mGb, (1, 4), (0, c)).load())
                gbs.append(gbt)
                if cutlass.const_expr(self.pro >= 2):
                    yt = cute.make_rmem_tensor((1, 4), Float32)
                    yt.store(cute.local_tile(mY, (1, 4), (row, c)).load())
                    ys.append(yt)
                    gat = cute.make_rmem_tensor((1, 4), Float32)
                    gat.store(cute.local_tile(mGa, (1, 4), (0, c)).load())
                    gas.append(gat)
            if cutlass.const_expr(self.pro >= 2):
                ss = Float32(0.0)
                for j in cutlass.range_constexpr(CPL):
                    for e in cutlass.range_constexpr(4):
                        ss = ss + ys[j][0, e] * ys[j][0, e]
                ss = cute.arch.warp_reduction_sum(ss)
                r1 = cute.math.rsqrt(ss / kf + eps, fastmath=True)
                for j in cutlass.range_constexpr(CPL):
                    v = xs[j].load() + ys[j].load() * r1 * gas[j].load()
                    if cutlass.const_expr(self.pro == 3):
                        v = v * sc
                    xs[j].store(v)
                    if dead:
                        xs[j].fill(0.0)
                    cute.local_tile(mV, (1, 4), (row, lane + 32 * j)).store(xs[j].load())
            else:
                if dead:
                    for j in cutlass.range_constexpr(CPL):
                        xs[j].fill(0.0)
            ss2 = Float32(0.0)
            for j in cutlass.range_constexpr(CPL):
                for e in cutlass.range_constexpr(4):
                    ss2 = ss2 + xs[j][0, e] * xs[j][0, e]
            ss2 = cute.arch.warp_reduction_sum(ss2)
            r2 = cute.math.rsqrt(ss2 / kf + eps, fastmath=True)
            for j in cutlass.range_constexpr(CPL):
                ar = cute.make_rmem_tensor((1, 4), Float32)
                ar.store(xs[j].load() * r2 * gbs[j].load())
                if dead:
                    ar.fill(0.0)
                cute.local_tile(mA, (1, 4), (row, lane + 32 * j)).store(ar.load().to(BFloat16))


class _RowsP2W2:
    """Two warps per K=2048 row."""

    def __init__(self, pro, rpc):
        self.pro = pro
        self.RPC = rpc

    @cute.jit
    def __call__(self, mX, mY, mGa, mGb, mS, mMask, mV, mA, eps: Float32, stream: cuda.CUstream):
        m = mX.shape[0]
        self.kernel(mX, mY, mGa, mGb, mS, mMask, mV, mA, eps).launch(
            grid=[m // self.RPC, 1, 1],
            block=[64 * self.RPC, 1, 1],
            stream=stream,
            use_pdl=False,
            preferred_smem_carveout=100,
        )

    @cute.kernel
    def kernel(self, mX, mY, mGa, mGb, mS, mMask, mV, mA, eps: Float32):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        row_in_cta = tidx // 64
        row = bidx * self.RPC + row_in_cta
        warp = (tidx // 32) % 2
        lane = tidx % 32
        kf = Float32(2048.0)
        cpl = 8
        smem = utils.SmemAllocator()
        red = smem.allocate_tensor(Float32, cute.make_layout(4 * self.RPC), byte_alignment=16)
        rb = row_in_cta * 4

        cute.arch.griddepcontrol_wait()
        cute.arch.griddepcontrol_launch_dependents()

        dead = mMask[row] == 0
        sc = Float32(1.0)
        if cutlass.const_expr(self.pro == 3):
            sc = mS[0, 0]
        xs, ys, gas, gbs = [], [], [], []
        for j in cutlass.range_constexpr(cpl):
            c = lane + 32 * (j + warp * cpl)
            xt = cute.make_rmem_tensor((1, 4), Float32)
            xt.store(cute.local_tile(mX, (1, 4), (row, c)).load())
            xs.append(xt)
            gbt = cute.make_rmem_tensor((1, 4), Float32)
            gbt.store(cute.local_tile(mGb, (1, 4), (0, c)).load())
            gbs.append(gbt)
            if cutlass.const_expr(self.pro >= 2):
                yt = cute.make_rmem_tensor((1, 4), Float32)
                yt.store(cute.local_tile(mY, (1, 4), (row, c)).load())
                ys.append(yt)
                gat = cute.make_rmem_tensor((1, 4), Float32)
                gat.store(cute.local_tile(mGa, (1, 4), (0, c)).load())
                gas.append(gat)

        if cutlass.const_expr(self.pro >= 2):
            ss = Float32(0.0)
            for j in cutlass.range_constexpr(cpl):
                for e in cutlass.range_constexpr(4):
                    ss = ss + ys[j][0, e] * ys[j][0, e]
            ss = cute.arch.warp_reduction_sum(ss)
            if lane == 0:
                red[rb + warp] = ss
            cute.arch.barrier()
            r1 = cute.math.rsqrt((red[rb] + red[rb + 1]) / kf + eps, fastmath=True)
            for j in cutlass.range_constexpr(cpl):
                c = lane + 32 * (j + warp * cpl)
                v = xs[j].load() + ys[j].load() * r1 * gas[j].load()
                if cutlass.const_expr(self.pro == 3):
                    v = v * sc
                xs[j].store(v)
                if dead:
                    xs[j].fill(0.0)
                cute.local_tile(mV, (1, 4), (row, c)).store(xs[j].load())
        else:
            if dead:
                for j in cutlass.range_constexpr(cpl):
                    xs[j].fill(0.0)

        ss2 = Float32(0.0)
        for j in cutlass.range_constexpr(cpl):
            for e in cutlass.range_constexpr(4):
                ss2 = ss2 + xs[j][0, e] * xs[j][0, e]
        ss2 = cute.arch.warp_reduction_sum(ss2)
        if lane == 0:
            red[rb + 2 + warp] = ss2
        cute.arch.barrier()
        r2 = cute.math.rsqrt((red[rb + 2] + red[rb + 3]) / kf + eps, fastmath=True)
        for j in cutlass.range_constexpr(cpl):
            c = lane + 32 * (j + warp * cpl)
            ar = cute.make_rmem_tensor((1, 4), Float32)
            ar.store(xs[j].load() * r2 * gbs[j].load())
            if dead:
                ar.fill(0.0)
            cute.local_tile(mA, (1, 4), (row, c)).store(ar.load().to(BFloat16))


class _Gemm:
    """C tile (bm x bn) per CTA; cluster (1, mc, split): mc N tiles share the A tile by TMA multicast, the K range is split over `split` ranks."""

    def __init__(
        self,
        bm,
        bn,
        epi,
        scatter,
        save,
        tail,
        split,
        use_pdl,
        mc=1,
        wn=1,
        budget=_SMEM_BUDGET,
        pre=16,
        kt2=0,
        tail_ws=False,
        swap_grid=False,
        mm=1,
        wide_qkv=False,
        compact_tail=False,
        single_chain=False,
        packed_tail=False,
        bonly_tail=False,
        warp_tail=False,
        useful_main_kt=0,
        ring_cap=0,
        first_lap_elide=False,
        tok_ring=False,
        main_bk=64,
        intra_cta_k=1,
        lline=False,
        force_wg_release=False,
    ):
        self.bm, self.bn, self.bk = bm, bn, main_bk
        self.intra_cta_k = intra_cta_k
        if intra_cta_k not in (1, 2):
            raise AssertionError("assertion failed: intra_cta_k in (1, 2)")
        if not (
            intra_cta_k == 1
            or (
                bm == 64
                and bn in (32, 48, 64, 96)
                and main_bk == 128
                and split == 1
                and epi == EPI_F32
                and tail
                and bonly_tail
                and mc == mm == wn == 1
                and not use_pdl
                and not tail_ws
                and not compact_tail
                and not single_chain
                and not packed_tail
                and not warp_tail
                and not useful_main_kt
                and not ring_cap
                and not first_lap_elide
                and not tok_ring
            )
        ):
            raise AssertionError(
                "assertion failed: intra_cta_k == 1 or (bm == 64 and bn in (32, 48, 64, 96) and (main_bk == 128) and (split == 1) and (epi == EPI_F32) and tail and bonly_tail and (mc == mm == wn == 1) and (not use_pdl) and (not tail_ws) and (not compact_tail) and (not single_chain) and (not packed_tail) and (not warp_tail) and (not useful_main_kt) and (not ring_cap) and (not first_lap_elide) and (not tok_ring))"
            )
        if main_bk not in (64, 128):
            raise AssertionError("assertion failed: main_bk in (64, 128)")
        if not (
            main_bk == 64
            or (
                tail
                and bonly_tail
                and not tail_ws
                and not packed_tail
                and not warp_tail
                and not useful_main_kt
            )
        ):
            raise AssertionError(
                "assertion failed: main_bk == 64 or (tail and bonly_tail and (not tail_ws) and (not packed_tail) and (not warp_tail) and (not useful_main_kt))"
            )
        self.single_chain = single_chain
        self.tok_ring = tok_ring
        if not (not (tok_ring and first_lap_elide)):
            raise AssertionError("assertion failed: not (tok_ring and first_lap_elide)")
        self.lline = lline
        if not (not lline or not (tok_ring or intra_cta_k > 1)):
            raise AssertionError("assertion failed: not lline or not (tok_ring or intra_cta_k > 1)")
        if not (not force_wg_release or lline):
            raise AssertionError("assertion failed: not force_wg_release or lline")
        self.flat_cvt = lline
        self.first_lap_elide = first_lap_elide
        if not (
            not first_lap_elide
            or lline
            or (
                epi == EPI_F32
                and tail
                and split > 1
                and not use_pdl
                and mc == mm == wn == 1
                and not tail_ws
                and not compact_tail
                and not single_chain
                and not packed_tail
                and not warp_tail
                and not useful_main_kt
                and not ring_cap
            )
        ):
            raise AssertionError(
                "assertion failed: not first_lap_elide or lline or (epi == EPI_F32 and tail and (split > 1) and (not use_pdl) and (mc == mm == wn == 1) and (not tail_ws) and (not compact_tail) and (not single_chain) and (not packed_tail) and (not warp_tail) and (not useful_main_kt) and (not ring_cap))"
            )
        self.useful_main_kt = useful_main_kt
        self.ring_cap = ring_cap
        if not (
            not useful_main_kt
            or (
                bm == 64
                and split in (2, 3, 4)
                and tail
                and not tail_ws
                and epi == EPI_F32
                and not single_chain
                and not use_pdl
                and mc == mm == wn == 1
                and (tok_ring or not compact_tail or (lline and split in (3, 4) and kt2 <= 3))
                and not packed_tail
                and not warp_tail
                and split <= useful_main_kt <= 16
            )
        ):
            raise AssertionError(
                "assertion failed: not useful_main_kt or (bm == 64 and split in (2, 3, 4) and tail and (not tail_ws) and (epi == EPI_F32) and (not single_chain) and (not use_pdl) and (mc == mm == wn == 1) and (tok_ring or not compact_tail or (lline and split in (3, 4) and (kt2 <= 3))) and (not packed_tail) and (not warp_tail) and (split <= useful_main_kt <= 16))"
            )
        if not (
            not ring_cap
            or (
                useful_main_kt
                and ring_cap == 8
                and bn == 32
                and split in (2, 3)
                and kt2 <= (3 if tok_ring or lline else 2)
            )
        ):
            raise AssertionError(
                "assertion failed: not ring_cap or (useful_main_kt and ring_cap == 8 and (bn == 32) and (split in (2, 3)) and (kt2 <= (3 if tok_ring or lline else 2)))"
            )
        self.warp_tail = warp_tail
        if not (
            not warp_tail
            or (
                bm == 64
                and bn == 64
                and split == 1
                and tail
                and not tail_ws
                and compact_tail
                and not single_chain
                and not packed_tail
                and epi == EPI_F32
            )
        ):
            raise AssertionError(
                "assertion failed: not warp_tail or (bm == 64 and bn == 64 and (split == 1) and tail and (not tail_ws) and compact_tail and (not single_chain) and (not packed_tail) and (epi == EPI_F32))"
            )
        self.packed_tail = packed_tail
        self.bonly_tail = bonly_tail
        self.alias_tail = single_chain and tail and not tail_ws and split == 1 and bm == 192
        self.swap_grid = swap_grid
        self.mm = mm
        if not (not swap_grid or (mc == 1 and mm == 1)):
            raise AssertionError("assertion failed: not swap_grid or (mc == 1 and mm == 1)")
        if not (mm == 1 or (epi == EPI_F32 and not tail and mc == 1)):
            raise AssertionError(
                "assertion failed: mm == 1 or (epi == EPI_F32 and (not tail) and (mc == 1))"
            )
        self.kt2 = kt2 if tail else 0
        self.tail_ws = tail_ws
        self.wg_release = (
            tail
            and not tail_ws
            and mc == mm == 1
            and epi == EPI_F32
            and not tok_ring
            and (force_wg_release or not lline)
        )
        self.tail32 = compact_tail and tail and not tail_ws and (split == 1 or tok_ring or lline)
        self.bk2 = 32 if self.tail32 else 64
        if not (not self.tail32 or not use_pdl):
            raise AssertionError("assertion failed: not self.tail32 or not use_pdl")
        if not (
            not packed_tail
            or (
                self.tail32
                and bm == 128
                and bn == 96
                and not single_chain
                and wn == 1
                and mc == mm == 1
                and epi == EPI_F32
            )
        ):
            raise AssertionError(
                "assertion failed: not packed_tail or (self.tail32 and bm == 128 and (bn == 96) and (not single_chain) and (wn == 1) and (mc == mm == 1) and (epi == EPI_F32))"
            )
        self.tslots = 0 if tail_ws else (self.kt2 + split - 1) // split
        self.pre = pre if use_pdl else 0
        self.mc = mc
        if not (mc == 1 or not tail):
            raise AssertionError("assertion failed: mc == 1 or not tail")
        if not (mm * mc * split <= 8):
            raise AssertionError("assertion failed: mm * mc * split <= 8")
        self.epi, self.scatter, self.save, self.tail = epi, scatter, save, tail
        self.dual = epi == EPI_GU
        self.bh = bn // 2 if self.dual else bn
        self.split = split
        self.use_pdl = use_pdl
        self.epi_wn = wn
        self.mma_wn = 1 if epi in (EPI_QKV, EPI_GU) and wn == 2 and wide_qkv else wn
        self.n_cwg = (bm // 64) * self.mma_wn * self.intra_cta_k
        self.n_epi_wg = (bm // 64) * self.epi_wn * self.intra_cta_k
        self.threads = 128 * (1 + self.n_epi_wg)
        per_stage = (bm + bn) * self.bk * 2
        self.ldc = bn + 8
        self.rmax = (bm + split - 1) // split
        self.rsize = split * self.rmax * self.ldc if split > 1 else 4
        warp_tail_bytes = (bn * self.tslots * self.bk2 * 2 + bm * self.ldc * 4) if warp_tail else 0
        self.stages = max(
            2,
            min(
                16,
                (budget - 2048 - self.rsize * 4 - bm * self.tslots * self.bk2 * 2 - warp_tail_bytes)
                // per_stage,
            ),
        )
        self.no_stage_reuse = False
        if useful_main_kt:
            max_groups = max(
                ((rank + 1) * useful_main_kt) // split
                - (rank * useful_main_kt) // split
                + max(0, (self.kt2 - rank + split - 1) // split)
                for rank in range(split)
            )
            if max_groups <= self.stages:
                self.stages = max(2, max_groups)
            if ring_cap:
                self.stages = min(self.stages, ring_cap)
            self.no_stage_reuse = max_groups <= self.stages
        ring_bytes = self.stages * per_stage
        tail_bytes = bm * self.tslots * self.bk2 * 2
        c_bytes = bm * self.ldc * 4 * self.intra_cta_k
        if (
            single_chain
            and tail
            and not tail_ws
            and split == 1
            and ring_bytes < c_bytes <= tail_bytes + ring_bytes
        ):
            self.alias_tail = True
        c_alias_bytes = ring_bytes + (tail_bytes if self.alias_tail else 0)
        if not (c_alias_bytes >= c_bytes):
            raise AssertionError("assertion failed: c_alias_bytes >= c_bytes")
        self.tpr = bn // 4 if epi == EPI_F32 else (self.bh // 4 if self.dual else 32)

    @cute.jit
    def _release(self, mainloop, state, ctid: Int32):
        if cutlass.const_expr(not self.no_stage_reuse):
            if cutlass.const_expr(self.wg_release):
                if ctid % 128 == 0:
                    cute.arch.mbarrier_arrive(mainloop.consumer_get_barrier(state))
            else:
                mainloop.consumer_release(state)

    @cute.jit
    def __call__(
        self, mA, mB, mA2, mB2, mY16, mY32, mGq, mGk, hq: Int32, eps: Float32, stream: cuda.CUstream
    ):
        bm, bn, bk, bh = self.bm, self.bn, self.bk, self.bh
        a_layout = utils.LayoutEnum.from_tensor(mA)
        b_layout = utils.LayoutEnum.from_tensor(mB)
        tiled_mma = sm90_utils.make_trivial_tiled_mma(
            BFloat16,
            BFloat16,
            a_layout.sm90_mma_major_mode(),
            b_layout.sm90_mma_major_mode(),
            Float32,
            (bm // 64, self.mma_wn, self.intra_cta_k),
            tiler_mn=(64, bn // self.mma_wn),
        )
        tile_mnk = (bm, bn, bk)
        a_smem_staged = sm90_utils.make_smem_layout_a(a_layout, tile_mnk, BFloat16, self.stages)
        b_smem_staged = sm90_utils.make_smem_layout_b(b_layout, tile_mnk, BFloat16, self.stages)
        a_smem = cute.slice_(a_smem_staged, (None, None, 0))
        b_smem = cute.slice_(b_smem_staged, (None, None, 0))
        op = cpasync.CopyBulkTensorTileG2SOp()
        if cutlass.const_expr(self.mc > 1):
            tma_a, tA = cpasync.make_tiled_tma_atom(
                cpasync.CopyBulkTensorTileG2SMulticastOp(),
                mA,
                a_smem,
                (bm, bk),
                num_multicast=self.mc,
            )
        else:
            tma_a, tA = cpasync.make_tiled_tma_atom(op, mA, a_smem, (bm, bk))
        b_box = b_smem
        if cutlass.const_expr(self.dual):
            b_box = cute.slice_(
                sm90_utils.make_smem_layout_b(b_layout, (bm, bh, bk), BFloat16, 1), (None, None, 0)
            )
        if cutlass.const_expr(self.mm > 1):
            tma_b, tB = cpasync.make_tiled_tma_atom(
                cpasync.CopyBulkTensorTileG2SMulticastOp(),
                mB,
                b_box,
                (bh, bk),
                num_multicast=self.mm,
            )
        else:
            tma_b, tB = cpasync.make_tiled_tma_atom(op, mB, b_box, (bh, bk))
        tma_b2, tB2, tma_a2, tA2 = None, None, None, None
        tail_tile = (bm, bn, self.bk2)
        a2_smem = sm90_utils.make_smem_layout_a(a_layout, tail_tile, BFloat16, max(self.tslots, 1))
        b2_smem_staged = b_smem_staged
        b2_smem = b_smem
        if cutlass.const_expr(self.bk2 != bk):
            b2_one = sm90_utils.make_smem_layout_b(b_layout, tail_tile, BFloat16, 1)
            b2_smem = cute.slice_(b2_one, (None, None, 0))
            if cutlass.const_expr(self.packed_tail):
                b2_outer = cute.make_layout(
                    cute.append(cute.append(b2_smem.outer.shape, 2), self.stages),
                    stride=cute.append(
                        cute.append(b2_smem.outer.stride, cute.cosize(b2_smem)), cute.cosize(b_smem)
                    ),
                )
            else:
                b2_outer = cute.make_layout(
                    cute.append(b2_smem.outer.shape, self.stages),
                    stride=cute.append(b2_smem.outer.stride, cute.cosize(b_smem)),
                )
            b2_smem_staged = cute.make_composed_layout(b2_smem.inner, 0, b2_outer)
        if cutlass.const_expr(self.warp_tail):
            b2_smem_staged = sm90_utils.make_smem_layout_b(
                b_layout, tail_tile, BFloat16, self.tslots
            )
        if cutlass.const_expr(self.tail):
            tma_b2, tB2 = cpasync.make_tiled_tma_atom(op, mB2, b2_smem, (bn, self.bk2))
            if cutlass.const_expr(self.tail_ws):
                tma_a2, tA2 = cpasync.make_tiled_tma_atom(op, mA2, a_smem, (bm, bk))

        @cute.struct
        class SharedStorage:
            mbar: cute.struct.MemRange[cutlass.Int64, self.stages * 2]
            rbar: cute.struct.MemRange[cutlass.Int64, 1]
            a2bar: cute.struct.MemRange[cutlass.Int64, 1]
            sR: cute.struct.Align[cute.struct.MemRange[Float32, self.rsize], 128]
            sA2: cute.struct.Align[
                cute.struct.MemRange[BFloat16, cute.cosize(a2_smem) if self.tslots else 8], 1024
            ]
            sA: cute.struct.Align[cute.struct.MemRange[BFloat16, cute.cosize(a_smem_staged)], 1024]
            sB: cute.struct.Align[cute.struct.MemRange[BFloat16, cute.cosize(b_smem_staged)], 1024]

        if cutlass.const_expr(self.warp_tail):

            @cute.struct
            class WarpTailStorage:
                mbar: cute.struct.MemRange[cutlass.Int64, self.stages * 2]
                rbar: cute.struct.MemRange[cutlass.Int64, 1]
                a2bar: cute.struct.MemRange[cutlass.Int64, 1]
                b2bar: cute.struct.MemRange[cutlass.Int64, 1]
                sR: cute.struct.Align[cute.struct.MemRange[Float32, self.rsize], 128]
                sA2: cute.struct.Align[cute.struct.MemRange[BFloat16, cute.cosize(a2_smem)], 1024]
                sB2: cute.struct.Align[
                    cute.struct.MemRange[BFloat16, cute.cosize(b2_smem_staged)], 1024
                ]
                sTail: cute.struct.Align[cute.struct.MemRange[Float32, bm * self.ldc], 128]
                sA: cute.struct.Align[
                    cute.struct.MemRange[BFloat16, cute.cosize(a_smem_staged)], 1024
                ]
                sB: cute.struct.Align[
                    cute.struct.MemRange[BFloat16, cute.cosize(b_smem_staged)], 1024
                ]

            self.shared_storage = WarpTailStorage
        else:
            self.shared_storage = SharedStorage
        m = mA.shape[0]
        n = mB.shape[0]
        mt = (m + bm - 1) // bm
        mt = ((mt + self.mm - 1) // self.mm) * self.mm
        nt = (n + bn - 1) // bn if self.tail and bn in (48, 80, 96, 112, 160, 192) else n // bn
        if cutlass.const_expr(self.swap_grid):
            grid = [nt, (m + bm - 1) // bm, self.split]
        else:
            grid = [mt, nt, self.split]
        self.kernel(
            tma_a,
            tA,
            tma_b,
            tB,
            mA2,
            tma_a2,
            tA2,
            tma_b2,
            tB2,
            mY16,
            mY32,
            mGq,
            mGk,
            hq,
            eps,
            m,
            n,
            tiled_mma,
            a_smem_staged,
            b_smem_staged,
            a2_smem,
            b2_smem_staged,
        ).launch(
            grid=grid,
            block=[self.threads, 1, 1],
            cluster=[self.mm, self.mc, self.split] if self.mm * self.mc * self.split > 1 else None,
            stream=stream,
            use_pdl=self.use_pdl,
            preferred_smem_carveout=100,
        )

    @cute.jit
    def _qkv_epilogue(
        self,
        peers,
        gvec,
        mY16,
        mY32,
        hq: Int32,
        eps: Float32,
        m: Int32,
        n: Int32,
        m_tile: Int32,
        n_tile: Int32,
        r0: Int32,
        rows_per: cutlass.Constexpr,
        rows_me: Int32,
        rows_conc: cutlass.Constexpr,
        lr: Int32,
        lc: Int32,
    ):
        """qkv_norm epilogue: bn = 128 = one head of q / k, or a 128-column slice of gq / v / gk; one warp per row, the warp's rows in phases (loads, then the per-row butterflies interleaved, then the stores) so the rows' reduction latencies overlap."""
        S, bn = self.split, self.bn
        nit = (rows_per + rows_conc - 1) // rows_conc
        ql = hq * DH
        gw = (n - 3 * ql) // 2
        col0 = n_tile * bn
        is_q = col0 < ql
        is_k = (col0 >= ql + gw) & (col0 < 2 * ql + gw)
        shift = Int32(0)
        if cutlass.const_expr(self.scatter):
            if col0 >= 3 * ql + gw:
                shift = 3 * ql
            elif col0 >= 2 * ql + gw:
                shift = 2 * ql
            elif col0 >= ql:
                shift = ql
        dst0 = col0 + shift
        vrs = []
        for it in cutlass.range_constexpr(nit):
            rr = it * rows_conc + lr
            vr = cute.make_rmem_tensor((1, 4), Float32)
            vr.fill(0.0)
            valid = rr < rows_per
            if cutlass.const_expr(S in (3, 6)):
                valid = rr < rows_me
            if valid:
                v = _ld4(peers[0], rr, lc)
                for s in cutlass.range_constexpr(1, S):
                    v = v + _ld4(peers[s], rr, lc)
                vr.store(v)
            vrs.append(vr)
        if cutlass.const_expr(self.save):
            if is_q | is_k:
                scol = col0 // 4 + lc
                if is_k:
                    scol = (col0 - gw) // 4 + lc
                for it in cutlass.range_constexpr(nit):
                    rr = it * rows_conc + lr
                    grow = m_tile * self.bm + r0 + rr
                    valid = rr < rows_per
                    if cutlass.const_expr(S in (3, 6)):
                        valid = rr < rows_me
                    if valid & (grow < m):
                        cute.local_tile(mY32, (1, 4), (grow, scol)).store(vrs[it].load())
        ssr = cute.make_rmem_tensor((nit,), Float32)
        if is_q | is_k:
            for it in cutlass.range_constexpr(nit):
                ss = Float32(0.0)
                for e in cutlass.range_constexpr(4):
                    ss = ss + vrs[it][0, e] * vrs[it][0, e]
                ssr[it] = ss
            for off in (16, 8, 4, 2, 1):
                for it in cutlass.range_constexpr(nit):
                    ssr[it] = ssr[it] + cute.arch.shuffle_sync_bfly(ssr[it], offset=off)
        for it in cutlass.range_constexpr(nit):
            rr = it * rows_conc + lr
            grow = m_tile * self.bm + r0 + rr
            valid = rr < rows_per
            if cutlass.const_expr(S in (3, 6)):
                valid = rr < rows_me
            if valid & (grow < m):
                if is_q | is_k:
                    rinv = cute.math.rsqrt(ssr[it] * Float32(1.0 / DH) + eps, fastmath=True)
                    vrs[it].store(vrs[it].load() * rinv * gvec.load())
                cute.local_tile(mY16, (1, 4), (grow, dst0 // 4 + lc)).store(
                    vrs[it].load().to(BFloat16)
                )

    @cute.jit
    def _qkv_zero_cols(
        self,
        mY16,
        hq: Int32,
        m: Int32,
        n: Int32,
        m_tile: Int32,
        n_tile: Int32,
        r0: Int32,
        rows_per: cutlass.Constexpr,
        rows_me: Int32,
        rows_conc: cutlass.Constexpr,
        lr: Int32,
        lc: Int32,
    ):
        """Scatter layout: the dead-head columns (dst0 + hq DH ..) of a q / k / v tile's rows are exact zeros; they do not depend on the accumulator, so they are stored while the split-K slots are still arriving."""
        nit = (rows_per + rows_conc - 1) // rows_conc
        ql = hq * DH
        gw = (n - 3 * ql) // 2
        col0 = n_tile * self.bn
        shift = Int32(0)
        if col0 >= 3 * ql + gw:
            shift = 3 * ql
        elif col0 >= 2 * ql + gw:
            shift = 2 * ql
        elif col0 >= ql:
            shift = ql
        dst0 = col0 + shift
        is_qkv = (col0 < ql) | ((col0 >= ql + gw) & (col0 < 3 * ql + gw))
        if is_qkv:
            z = cute.make_rmem_tensor((1, 4), BFloat16)
            z.fill(0.0)
            for it in cutlass.range_constexpr(nit):
                rr = it * rows_conc + lr
                grow = m_tile * self.bm + r0 + rr
                if (rr < rows_me) & (grow < m):
                    cute.local_tile(mY16, (1, 4), (grow, (dst0 + ql) // 4 + lc)).store(z.load())

    @cute.jit
    def _gu_epilogue(
        self,
        peers,
        mY16,
        mY32,
        m: Int32,
        m_tile: Int32,
        n_tile: Int32,
        r0: Int32,
        rows_per: cutlass.Constexpr,
        rows_me: Int32,
        rows_conc: cutlass.Constexpr,
        lr: Int32,
        lc: Int32,
    ):
        """gate_up epilogue: staged cols [0, bh) gate, [bh, 2 bh) up; h col 128 j + bh q, gu cols 256 j + bh q (gate) / + 128 (up)."""
        S, bh = self.split, self.bh
        nit = (rows_per + rows_conc - 1) // rows_conc
        nq = 128 // bh
        hcol4 = ((n_tile // nq) * 128 + (n_tile % nq) * bh) // 4
        gcol4 = ((n_tile // nq) * 256 + (n_tile % nq) * bh) // 4
        gs = []
        us = []
        for it in cutlass.range_constexpr(nit):
            rr = it * rows_conc + lr
            gt = cute.make_rmem_tensor((1, 4), Float32)
            ut = cute.make_rmem_tensor((1, 4), Float32)
            gt.fill(0.0)
            ut.fill(0.0)
            valid = rr < rows_per
            if cutlass.const_expr(S in (3, 6)):
                valid = rr < rows_me
            if valid:
                g = _ld4(peers[0], rr, lc)
                u = _ld4(peers[0], rr, bh // 4 + lc)
                for s in cutlass.range_constexpr(1, S):
                    g = g + _ld4(peers[s], rr, lc)
                    u = u + _ld4(peers[s], rr, bh // 4 + lc)
                gt.store(g)
                ut.store(u)
            gs.append(gt)
            us.append(ut)
        hs = []
        for it in cutlass.range_constexpr(nit):
            ex = cute.math.exp(-gs[it].load(), fastmath=True)
            et = cute.make_rmem_tensor((1, 4), Float32)
            et.store(ex)
            ht = cute.make_rmem_tensor((1, 4), Float32)
            for e in cutlass.range_constexpr(4):
                ht[0, e] = (
                    gs[it][0, e] * cute.arch.rcp_approx(et[0, e] + Float32(1.0)) * us[it][0, e]
                )
            hs.append(ht)
        for it in cutlass.range_constexpr(nit):
            rr = it * rows_conc + lr
            grow = m_tile * self.bm + r0 + rr
            valid = rr < rows_per
            if cutlass.const_expr(S in (3, 6)):
                valid = rr < rows_me
            if valid & (grow < m):
                cute.local_tile(mY16, (1, 4), (grow, hcol4 + lc)).store(hs[it].load().to(BFloat16))
                if cutlass.const_expr(self.save):
                    cute.local_tile(mY32, (1, 4), (grow, gcol4 + lc)).store(
                        gs[it].load().to(BFloat16)
                    )
                    cute.local_tile(mY32, (1, 4), (grow, gcol4 + 32 + lc)).store(
                        us[it].load().to(BFloat16)
                    )

    @cute.jit
    def _convert_tail(self, mA2, sA2, m: Int32, m_tile: Int32, kz: Int32, t: Int32):
        """o_dv: this rank's dmom tail tiles kz, kz + split, .. (fp32, K2 columns) of the m tile rounded once (RNE) to bf16 into the resident swizzled slots, zeros past K2 and past M; 96 threads, 8 channels each, every load in flight before the stores; then the async-proxy fence."""
        bm, S, ns = self.bm, self.split, self.tslots
        k2 = mA2.shape[1]
        chunks_per_tile = self.bk2 // 8
        cpr = ns * chunks_per_tile
        per = (bm * cpr + 95) // 96
        slot_major = self.flat_cvt and self.tail32 and bm == 128
        teacher_m128_tail = (
            bm == 64 and self.bn == 64 and S == 2 and self.kt2 == 5 and self.bk2 == 64
        )
        if cutlass.const_expr(self.tok_ring):
            bs = min(per, 4) if self.tail32 and S == 1 else min(per, 16)
        else:
            bs = (
                min(per, 8) if teacher_m128_tail else (min(per, 4) if self.tail32 else min(per, 16))
            )
        vr = cute.make_rmem_tensor((bs, 8), Float32)
        vb = cute.make_rmem_tensor((1, 8), BFloat16)
        for b in cutlass.range_constexpr((per + bs - 1) // bs):
            for j in cutlass.range_constexpr(bs):
                ci = (b * bs + j) * 96 + t
                if cutlass.const_expr(slot_major):
                    slot = ci // (bm * chunks_per_tile)
                    r = (ci // chunks_per_tile) % bm
                    q = slot * chunks_per_tile + ci % chunks_per_tile
                else:
                    r = ci // cpr
                    q = ci - r * cpr
                c8 = (kz + (q // chunks_per_tile) * S) * chunks_per_tile + q % chunks_per_tile
                vt = cute.local_tile(vr, (1, 8), (j, 0))
                vt.fill(0.0)
                grow = m_tile * bm + r
                if cutlass.const_expr(self.flat_cvt):
                    if (ci < bm * cpr) & (grow < m) & (c8 * 8 < k2):
                        vt.store(cute.local_tile(mA2, (1, 8), (grow, c8)).load())
                else:
                    if (b * bs + j < per) & (r < bm) & (grow < m) & (c8 * 8 < k2):
                        vt.store(cute.local_tile(mA2, (1, 8), (grow, c8)).load())
            for j in cutlass.range_constexpr(bs):
                ci = (b * bs + j) * 96 + t
                if cutlass.const_expr(slot_major):
                    slot = ci // (bm * chunks_per_tile)
                    r = (ci // chunks_per_tile) % bm
                    q = slot * chunks_per_tile + ci % chunks_per_tile
                else:
                    r = ci // cpr
                    q = ci - r * cpr
                if cutlass.const_expr(self.flat_cvt):
                    if ci < bm * cpr:
                        vb.store(cute.local_tile(vr, (1, 8), (j, 0)).load().to(BFloat16))
                        cute.local_tile(
                            sA2[(None, None, q // chunks_per_tile)],
                            (1, 8),
                            (r, q % chunks_per_tile),
                        ).store(vb.load())
                else:
                    if (b * bs + j < per) & (r < bm):
                        vb.store(cute.local_tile(vr, (1, 8), (j, 0)).load().to(BFloat16))
                        cute.local_tile(
                            sA2[(None, None, q // chunks_per_tile)],
                            (1, 8),
                            (r, q % chunks_per_tile),
                        ).store(vb.load())
        cute.arch.fence_view_async_shared()

    @cute.jit
    def _warp_tail_gemm(self, sA2, sB2, sTail, tail_warp: Int32, lane: Int32):
        wm = cute.make_tiled_mma(warp.MmaF16BF16Op(BFloat16, Float32, (16, 8, 16)))
        tm = wm.get_slice(lane)
        la = cute.make_tiled_copy_A(
            cute.make_copy_atom(warp.LdMatrix8x8x16bOp(transpose=False, num_matrices=4), BFloat16),
            wm,
        )
        lb = cute.make_tiled_copy_B(
            cute.make_copy_atom(warp.LdMatrix8x8x16bOp(transpose=False, num_matrices=2), BFloat16),
            wm,
        )
        ca = la.get_slice(lane)
        cb = lb.get_slice(lane)
        for band in cutlass.range(tail_warp, self.bm // 16, 3, unroll=1):
            cband = cute.local_tile(sTail, (16, self.bn), (band, 0))
            rc = cute.make_rmem_tensor(tm.partition_C(cband).shape, Float32)
            rc.fill(0.0)
            for slot in cutlass.range_constexpr(self.tslots):
                aband = cute.local_tile(sA2[(None, None, slot)], (16, self.bk2), (band, 0))
                bband = sB2[(None, None, slot)]
                ra = wm.make_fragment_A(tm.partition_A(aband))
                rb = wm.make_fragment_B(tm.partition_B(bband))
                sa, sb = ca.partition_S(aband), cb.partition_S(bband)
                da, db = ca.retile(ra), cb.retile(rb)
                for kb in cutlass.range_constexpr(self.bk2 // 16):
                    cute.copy(la, sa[(None, None, kb)], da[(None, None, kb)])
                    cute.copy(lb, sb[(None, None, kb)], db[(None, None, kb)])
                    cute.gemm(wm, rc, ra[(None, None, kb)], rb[(None, None, kb)], rc)
            cute.autovec_copy(rc, tm.partition_C(cband))

    @cute.jit
    def _load_gains(self, gvec, mGq, mGk, hq: Int32, n_tile: Int32, tidx: Int32):
        if cutlass.const_expr(self.epi == EPI_QKV):
            lc = tidx % self.tpr
            if n_tile * self.bn < hq * DH:
                gvec.store(cute.local_tile(mGq, (1, 4), (0, lc)).load())
            else:
                gvec.store(cute.local_tile(mGk, (1, 4), (0, lc)).load())

    @cute.kernel
    def kernel(
        self,
        tma_a,
        tA,
        tma_b,
        tB,
        mA2,
        tma_a2,
        tA2,
        tma_b2,
        tB2,
        mY16,
        mY32,
        mGq,
        mGk,
        hq: Int32,
        eps: Float32,
        m: Int32,
        n: Int32,
        tiled_mma: cute.TiledMma,
        a_smem_staged: cute.ComposedLayout,
        b_smem_staged: cute.ComposedLayout,
        a2_smem: cute.ComposedLayout,
        b2_smem_staged: cute.ComposedLayout,
    ):
        bm, bn, bk, S, bh = self.bm, self.bn, self.bk, self.split, self.bh
        tidx, _, _ = cute.arch.thread_idx()
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        bx, by, kz = cute.arch.block_idx()
        if cutlass.const_expr(self.swap_grid):
            m_tile, n_tile = by, bx
        else:
            m_tile, n_tile = bx, by

        if warp_idx == 0:
            cpasync.prefetch_descriptor(tma_a)
            cpasync.prefetch_descriptor(tma_b)
            if cutlass.const_expr(self.tail):
                cpasync.prefetch_descriptor(tma_b2)
                if cutlass.const_expr(self.tail_ws):
                    cpasync.prefetch_descriptor(tma_a2)

        smem = utils.SmemAllocator()
        storage = smem.allocate(self.shared_storage)
        a_smem = cute.slice_(a_smem_staged, (None, None, 0))
        b_smem = cute.slice_(b_smem_staged, (None, None, 0))
        tx_bytes = cute.size_in_bytes(BFloat16, a_smem) + cute.size_in_bytes(BFloat16, b_smem)
        mc, mm = self.mc, self.mm
        cta_layout_mnk = cute.make_layout((mm, mc, S))
        cluster_coord = cta_layout_mnk.get_flat_coord(
            cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
        )
        a_mcast_mask = (
            cute.make_layout_image_mask(cta_layout_mnk, cluster_coord, mode=1) if mc > 1 else 0
        )
        b_mcast_mask = (
            cute.make_layout_image_mask(cta_layout_mnk, cluster_coord, mode=0) if mm > 1 else 0
        )
        mainloop = pipeline.PipelineTmaAsync.create(
            barrier_storage=storage.mbar.data_ptr(),
            num_stages=self.stages,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=(
                pipeline.CooperativeGroup(pipeline.Agent.Thread, self.n_cwg)
                if self.wg_release
                else pipeline.CooperativeGroup(pipeline.Agent.Warp, self.n_cwg * 4)
            ),
            tx_count=tx_bytes,
            cta_layout_vmnk=cute.make_layout((1, mm, mc, S)),
            enable_multicast_signaling=not self.wg_release,
            defer_sync=True,
        )
        rows_per = self.rmax
        r_lo = kz * rows_per
        rows_me = Int32(rows_per)
        if cutlass.const_expr(S in (3, 6)):
            r_lo = (kz * bm) // S
            rows_me = ((kz + 1) * bm) // S - r_lo
        rbar = storage.rbar.data_ptr()
        sR = cute.make_tensor(
            storage.sR.data_ptr(), cute.make_layout((S * rows_per, bn), stride=(self.ldc, 1))
        )
        if cutlass.const_expr(S > 1):
            if tidx == 0:
                cute.arch.mbarrier_init(rbar, 1)
                cute.arch.mbarrier_init_fence()
                receive_rows = Int32(rows_per)
                if cutlass.const_expr(S in (3, 6)):
                    receive_rows = rows_me
                cute.arch.mbarrier_arrive_and_expect_tx(rbar, (S - 1) * receive_rows * bn * 4)
        if cutlass.const_expr(self.tail and not self.tail_ws):
            if tidx == 0:
                cute.arch.mbarrier_init(storage.a2bar.data_ptr(), 96)
                if cutlass.const_expr(self.warp_tail):
                    cute.arch.mbarrier_init(storage.b2bar.data_ptr(), 1)
                cute.arch.mbarrier_init_fence()
        pipeline_init_arrive(cluster_shape_mn=(mm, S * mc), is_relaxed=True)

        sA = storage.sA.get_tensor(a_smem_staged.outer, swizzle=a_smem_staged.inner)
        sB = storage.sB.get_tensor(b_smem_staged.outer, swizzle=b_smem_staged.inner)
        if cutlass.const_expr(self.warp_tail):
            sB2 = storage.sB2.get_tensor(b2_smem_staged.outer, swizzle=b2_smem_staged.inner)
            sTail = cute.make_tensor(
                storage.sTail.data_ptr(), cute.make_layout((bm, bn), stride=(self.ldc, 1))
            )
        else:
            sB2 = storage.sB.get_tensor(b2_smem_staged.outer, swizzle=b2_smem_staged.inner)
        if cutlass.const_expr(self.alias_tail):
            sC = cute.make_tensor(
                cute.recast_ptr(storage.sA2.data_ptr(), dtype=Float32),
                cute.make_layout((bm, bn), stride=(self.ldc, 1)),
            )
        else:
            sC = cute.make_tensor(
                cute.recast_ptr(storage.sA.data_ptr(), dtype=Float32),
                cute.make_layout((bm, bn), stride=(self.ldc, 1)),
            )

        if cutlass.const_expr(self.intra_cta_k > 1):
            sC1 = cute.make_tensor(
                sC.iterator + bm * self.ldc, cute.make_layout((bm, bn), stride=(self.ldc, 1))
            )

        gA = cute.local_tile(tA, (bm, bk), (m_tile, None))
        nb_g = n_tile
        tUsU, tUgU = None, None
        if cutlass.const_expr(self.dual):
            nq = 128 // bh
            nb_g = (n_tile // nq) * (2 * nq) + n_tile % nq
            gU = cute.local_tile(tB, (bh, bk), (nb_g + nq, None))
            sBu = cute.local_tile(sB, (bh, bk, self.stages), (1, 0, 0))
            tUsU, tUgU = cpasync.tma_partition(
                tma_b,
                cluster_coord[0],
                cute.make_layout(mm),
                cute.group_modes(sBu, 0, 2),
                cute.group_modes(gU, 0, 2),
            )
        gB = cute.local_tile(tB, (bh, bk), (nb_g, None))
        tAsA, tAgA = cpasync.tma_partition(
            tma_a,
            cluster_coord[1],
            cute.make_layout(mc),
            cute.group_modes(sA, 0, 2),
            cute.group_modes(gA, 0, 2),
        )
        sBg = sB
        if cutlass.const_expr(self.dual):
            sBg = cute.local_tile(sB, (bh, bk, self.stages), (0, 0, 0))
        tBsB, tBgB = cpasync.tma_partition(
            tma_b,
            cluster_coord[0],
            cute.make_layout(mm),
            cute.group_modes(sBg, 0, 2),
            cute.group_modes(gB, 0, 2),
        )
        kt1 = cute.size(gA, mode=[2])
        kt_total = kt1
        tBgB2, tAgA2, tBsB2 = None, None, None
        a2bar = storage.a2bar.data_ptr()
        if cutlass.const_expr(self.tail_ws):
            gA2 = cute.local_tile(tA2, (bm, bk), (m_tile, None))
            _, tAgA2 = cpasync.tma_partition(
                tma_a2,
                0,
                cute.make_layout(1),
                cute.group_modes(sA, 0, 2),
                cute.group_modes(gA2, 0, 2),
            )
            kt_total = kt1 + cute.size(gA2, mode=[2])
        k_begin = (kz * kt_total) // S
        k_end = ((kz + 1) * kt_total) // S
        nk = k_end - k_begin
        n2 = Int32(0)
        n2_tiles = Int32(0)
        if cutlass.const_expr(self.tail):
            gB2 = cute.local_tile(tB2, (bn, self.bk2), (n_tile, None))
            tBsB2, tBgB2 = cpasync.tma_partition(
                tma_b2,
                0,
                cute.make_layout(1),
                cute.group_modes(sB2, 0, 2),
                cute.group_modes(gB2, 0, 2),
            )
            if cutlass.const_expr(not self.tail_ws):
                kt2r = (mA2.shape[1] + self.bk2 - 1) // self.bk2
                n2 = (kt2r - kz + S - 1) // S
                if kz >= kt2r:
                    n2 = Int32(0)
                n2_tiles = n2
                if cutlass.const_expr(self.packed_tail):
                    n2 = (n2_tiles + 1) // 2
                nk = nk + n2

        pipeline_init_wait(cluster_shape_mn=(mm, S * mc))

        wg = cute.arch.make_warp_uniform(tidx // 128)
        gvec = cute.make_rmem_tensor((1, 4), Float32)
        if wg == 0:
            if warp_idx == 0:
                if cutlass.const_expr(self.warp_tail):
                    if cutlass.const_expr(self.use_pdl or not self.lline):
                        cute.arch.griddepcontrol_wait()
                    bbar = storage.b2bar.data_ptr()
                    with cute.arch.elect_one():
                        cute.arch.mbarrier_arrive_and_expect_tx(
                            bbar, self.tslots * bn * self.bk2 * 2
                        )
                    for slot in cutlass.range_constexpr(self.tslots):
                        cute.copy(
                            tma_b2, tBgB2[(None, slot)], tBsB2[(None, slot)], tma_bar_ptr=bbar
                        )
                    st = pipeline.make_pipeline_state(
                        pipeline.PipelineUserType.Producer, self.stages
                    )
                    for i in cutlass.range(nk - n2, unroll=1):
                        if cutlass.const_expr(self.tok_ring):
                            mainloop.producer_acquire(st, i < self.stages)
                        else:
                            mainloop.producer_acquire(st)
                        bar = mainloop.producer_get_barrier(st)
                        cute.copy(
                            tma_a,
                            tAgA[(None, k_begin + i)],
                            tAsA[(None, st.index)],
                            tma_bar_ptr=bar,
                        )
                        cute.copy(
                            tma_b,
                            tBgB[(None, k_begin + i)],
                            tBsB[(None, st.index)],
                            tma_bar_ptr=bar,
                        )
                        st.advance()
                    if cutlass.const_expr(not self.no_stage_reuse):
                        mainloop.producer_tail(st)
                elif cutlass.const_expr(self.packed_tail):
                    st = pipeline.make_pipeline_state(
                        pipeline.PipelineUserType.Producer, self.stages
                    )
                    if cutlass.const_expr(self.use_pdl or not self.lline):
                        cute.arch.griddepcontrol_wait()
                    for i in cutlass.range(nk, unroll=1):
                        kt = k_begin + i
                        tile = (i - (nk - n2)) * 2
                        if i < nk - n2:
                            mainloop.producer_acquire(st)
                        else:
                            cute.arch.mbarrier_wait(mainloop.consumer_get_barrier(st), st.phase)
                            tiles = Int32(1)
                            if tile + 1 < n2_tiles:
                                tiles = Int32(2)
                            with cute.arch.elect_one():
                                cute.arch.mbarrier_arrive_and_expect_tx(
                                    mainloop.producer_get_barrier(st), tiles * bn * self.bk2 * 2
                                )
                        bar = mainloop.producer_get_barrier(st)
                        if i < nk - n2:
                            cute.copy(
                                tma_a, tAgA[(None, kt)], tAsA[(None, st.index)], tma_bar_ptr=bar
                            )
                            cute.copy(
                                tma_b, tBgB[(None, kt)], tBsB[(None, st.index)], tma_bar_ptr=bar
                            )
                        else:
                            cute.copy(
                                tma_b2,
                                tBgB2[(None, kz + tile * S)],
                                tBsB2[(None, 0, st.index)],
                                tma_bar_ptr=bar,
                            )
                            if tile + 1 < n2_tiles:
                                cute.copy(
                                    tma_b2,
                                    tBgB2[(None, kz + (tile + 1) * S)],
                                    tBsB2[(None, 1, st.index)],
                                    tma_bar_ptr=bar,
                                )
                        st.advance()
                    if cutlass.const_expr(not self.no_stage_reuse):
                        mainloop.producer_tail(st)
                else:
                    st = pipeline.make_pipeline_state(
                        pipeline.PipelineUserType.Producer, self.stages
                    )
                    npre = cutlass.min(cutlass.min(self.stages, self.pre), nk)
                    for i in cutlass.range(npre, unroll=1):
                        kt = k_begin + i
                        mainloop.producer_acquire(st)
                        bar = mainloop.producer_get_barrier(st)
                        if cutlass.const_expr(self.tail_ws):
                            if kt < kt1:
                                cute.copy(
                                    tma_b,
                                    tBgB[(None, kt)],
                                    tBsB[(None, st.index)],
                                    tma_bar_ptr=bar,
                                    mcast_mask=b_mcast_mask,
                                )
                            else:
                                cute.copy(
                                    tma_b2,
                                    tBgB2[(None, kt - kt1)],
                                    tBsB2[(None, st.index)],
                                    tma_bar_ptr=bar,
                                )
                        elif cutlass.const_expr(self.tail):
                            if i < nk - n2:
                                cute.copy(
                                    tma_b,
                                    tBgB[(None, kt)],
                                    tBsB[(None, st.index)],
                                    tma_bar_ptr=bar,
                                    mcast_mask=b_mcast_mask,
                                )
                            else:
                                cute.copy(
                                    tma_b2,
                                    tBgB2[(None, kz + (i - (nk - n2)) * S)],
                                    tBsB2[(None, st.index)],
                                    tma_bar_ptr=bar,
                                )
                        else:
                            cute.copy(
                                tma_b,
                                tBgB[(None, kt)],
                                tBsB[(None, st.index)],
                                tma_bar_ptr=bar,
                                mcast_mask=b_mcast_mask,
                            )
                            if cutlass.const_expr(self.dual):
                                cute.copy(
                                    tma_b,
                                    tUgU[(None, kt)],
                                    tUsU[(None, st.index)],
                                    tma_bar_ptr=bar,
                                    mcast_mask=b_mcast_mask,
                                )
                        st.advance()
                    if cutlass.const_expr(self.use_pdl or not self.lline):
                        cute.arch.griddepcontrol_wait()
                    st2 = pipeline.make_pipeline_state(
                        pipeline.PipelineUserType.Producer, self.stages
                    )
                    for i in cutlass.range(npre, unroll=1):
                        kt = k_begin + i
                        bar = mainloop.producer_get_barrier(st2)
                        if cutlass.const_expr(self.tail_ws):
                            if kt < kt1:
                                cute.copy(
                                    tma_a,
                                    tAgA[(None, kt)],
                                    tAsA[(None, st2.index)],
                                    tma_bar_ptr=bar,
                                    mcast_mask=a_mcast_mask,
                                )
                            else:
                                cute.copy(
                                    tma_a2,
                                    tAgA2[(None, kt - kt1)],
                                    tAsA[(None, st2.index)],
                                    tma_bar_ptr=bar,
                                )
                        elif cutlass.const_expr(self.tail):
                            if i < nk - n2:
                                cute.copy(
                                    tma_a,
                                    tAgA[(None, kt)],
                                    tAsA[(None, st2.index)],
                                    tma_bar_ptr=bar,
                                    mcast_mask=a_mcast_mask,
                                )
                            else:
                                cute.copy(
                                    tma_a, tAgA[(None, 0)], tAsA[(None, st2.index)], tma_bar_ptr=bar
                                )
                        else:
                            cute.copy(
                                tma_a,
                                tAgA[(None, kt)],
                                tAsA[(None, st2.index)],
                                tma_bar_ptr=bar,
                                mcast_mask=a_mcast_mask,
                            )
                        st2.advance()
                    for i in cutlass.range(npre, nk, unroll=1):
                        kt = k_begin + i
                        if cutlass.const_expr(self.tail32 or self.bonly_tail):
                            if i < nk - n2:
                                if cutlass.const_expr(self.tok_ring):
                                    mainloop.producer_acquire(st, i < self.stages)
                                elif cutlass.const_expr(self.first_lap_elide):
                                    mainloop.producer_acquire(
                                        st, try_acquire_token=cutlass.Boolean(i < self.stages)
                                    )
                                else:
                                    mainloop.producer_acquire(st)
                            else:
                                if cutlass.const_expr(
                                    self.tok_ring or (self.first_lap_elide and self.tail32)
                                ):
                                    if i >= self.stages:
                                        cute.arch.mbarrier_wait(
                                            mainloop.consumer_get_barrier(st), st.phase
                                        )
                                else:
                                    cute.arch.mbarrier_wait(
                                        mainloop.consumer_get_barrier(st), st.phase
                                    )
                                with cute.arch.elect_one():
                                    cute.arch.mbarrier_arrive_and_expect_tx(
                                        mainloop.producer_get_barrier(st), bn * self.bk2 * 2
                                    )
                        else:
                            if cutlass.const_expr(self.tok_ring):
                                mainloop.producer_acquire(st, i < self.stages)
                            elif cutlass.const_expr(self.first_lap_elide):
                                mainloop.producer_acquire(
                                    st, try_acquire_token=cutlass.Boolean(i < self.stages)
                                )
                            else:
                                mainloop.producer_acquire(st)
                        bar = mainloop.producer_get_barrier(st)
                        if cutlass.const_expr(self.tail_ws):
                            if kt < kt1:
                                cute.copy(
                                    tma_a,
                                    tAgA[(None, kt)],
                                    tAsA[(None, st.index)],
                                    tma_bar_ptr=bar,
                                    mcast_mask=a_mcast_mask,
                                )
                                cute.copy(
                                    tma_b,
                                    tBgB[(None, kt)],
                                    tBsB[(None, st.index)],
                                    tma_bar_ptr=bar,
                                    mcast_mask=b_mcast_mask,
                                )
                            else:
                                cute.copy(
                                    tma_a2,
                                    tAgA2[(None, kt - kt1)],
                                    tAsA[(None, st.index)],
                                    tma_bar_ptr=bar,
                                )
                                cute.copy(
                                    tma_b2,
                                    tBgB2[(None, kt - kt1)],
                                    tBsB2[(None, st.index)],
                                    tma_bar_ptr=bar,
                                )
                        elif cutlass.const_expr(self.tail):
                            if i < nk - n2:
                                cute.copy(
                                    tma_a,
                                    tAgA[(None, kt)],
                                    tAsA[(None, st.index)],
                                    tma_bar_ptr=bar,
                                    mcast_mask=a_mcast_mask,
                                )
                                cute.copy(
                                    tma_b,
                                    tBgB[(None, kt)],
                                    tBsB[(None, st.index)],
                                    tma_bar_ptr=bar,
                                    mcast_mask=b_mcast_mask,
                                )
                            else:
                                if cutlass.const_expr(not (self.tail32 or self.bonly_tail)):
                                    cute.copy(
                                        tma_a,
                                        tAgA[(None, 0)],
                                        tAsA[(None, st.index)],
                                        tma_bar_ptr=bar,
                                    )
                                cute.copy(
                                    tma_b2,
                                    tBgB2[(None, kz + (i - (nk - n2)) * S)],
                                    tBsB2[(None, st.index)],
                                    tma_bar_ptr=bar,
                                )
                        else:
                            cute.copy(
                                tma_a,
                                tAgA[(None, kt)],
                                tAsA[(None, st.index)],
                                tma_bar_ptr=bar,
                                mcast_mask=a_mcast_mask,
                            )
                            cute.copy(
                                tma_b,
                                tBgB[(None, kt)],
                                tBsB[(None, st.index)],
                                tma_bar_ptr=bar,
                                mcast_mask=b_mcast_mask,
                            )
                            if cutlass.const_expr(self.dual):
                                cute.copy(
                                    tma_b,
                                    tUgU[(None, kt)],
                                    tUsU[(None, st.index)],
                                    tma_bar_ptr=bar,
                                    mcast_mask=b_mcast_mask,
                                )
                        st.advance()
                    if cutlass.const_expr(not self.no_stage_reuse):
                        mainloop.producer_tail(st)
            if cutlass.const_expr(self.use_pdl or not self.lline):
                cute.arch.griddepcontrol_wait()
            self._load_gains(gvec, mGq, mGk, hq, n_tile, tidx)
            if cutlass.const_expr(self.tail and not self.tail_ws):
                if warp_idx > 0:
                    if n2 > 0:
                        sA2 = storage.sA2.get_tensor(a2_smem.outer, swizzle=a2_smem.inner)
                        self._convert_tail(mA2, sA2, m, m_tile, kz, tidx - 32)
                    cute.arch.mbarrier_arrive(a2bar)
                    if cutlass.const_expr(self.warp_tail):
                        cute.arch.mbarrier_wait(a2bar, 0)
                        cute.arch.mbarrier_wait(storage.b2bar.data_ptr(), 0)
                        cute.arch.fence_view_async_shared()
                        sA2_tail = storage.sA2.get_tensor(a2_smem.outer, swizzle=a2_smem.inner)
                        self._warp_tail_gemm(sA2_tail, sB2, sTail, warp_idx - 1, tidx % 32)
        elif wg <= self.n_cwg:
            if cutlass.const_expr(self.use_pdl or not self.lline):
                cute.arch.griddepcontrol_wait()
            self._load_gains(gvec, mGq, mGk, hq, n_tile, tidx)
            ctid = tidx - 128
            thr_wg = tiled_mma.get_slice((wg - 1) * 128)
            tCsA = thr_wg.partition_A(sA)
            tCsB = thr_wg.partition_B(sB)
            tCrA = tiled_mma.make_fragment_A(tCsA)
            tCrB = tiled_mma.make_fragment_B(tCsB)
            cC = cute.make_identity_tensor((bm, bn))
            acc = cute.make_rmem_tensor(thr_wg.partition_C(cC).shape, Float32)

            rd = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.stages)
            rl = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.stages)
            n1 = nk - n2
            if cutlass.const_expr(self.warp_tail):
                mainloop.consumer_wait(rd)
                warpgroup.fence()
                for kb in cutlass.range_constexpr(cute.size(tCrA, mode=[2])):
                    tiled_mma.set(warpgroup.Field.ACCUMULATE, kb != 0)
                    cute.gemm(
                        tiled_mma,
                        acc,
                        tCrA[(None, None, kb, rd.index)],
                        tCrB[(None, None, kb, rd.index)],
                        acc,
                    )
                tiled_mma.set(warpgroup.Field.ACCUMULATE, True)
                warpgroup.commit_group()
                rd.advance()
                for kt in cutlass.range(1, n1, unroll=1):
                    mainloop.consumer_wait(rd)
                    cute.gemm(
                        tiled_mma,
                        acc,
                        tCrA[(None, None, None, rd.index)],
                        tCrB[(None, None, None, rd.index)],
                        acc,
                    )
                    warpgroup.commit_group()
                    warpgroup.wait_group(1)
                    self._release(mainloop, rl, ctid)
                    rl.advance()
                    rd.advance()
                warpgroup.wait_group(0)
                self._release(mainloop, rl, ctid)
            elif cutlass.const_expr(self.tail and not self.tail_ws and not self.single_chain):
                tail_acc = cute.make_rmem_tensor(acc.shape, Float32)
                mainloop.consumer_wait(rd)
                warpgroup.fence()
                for kb in cutlass.range_constexpr(cute.size(tCrA, mode=[2])):
                    tiled_mma.set(warpgroup.Field.ACCUMULATE, kb != 0)
                    cute.gemm(
                        tiled_mma,
                        acc,
                        tCrA[(None, None, kb, rd.index)],
                        tCrB[(None, None, kb, rd.index)],
                        acc,
                    )
                tiled_mma.set(warpgroup.Field.ACCUMULATE, True)
                warpgroup.commit_group()
                rd.advance()
                for kt in cutlass.range(1, n1, unroll=1):
                    mainloop.consumer_wait(rd)
                    cute.gemm(
                        tiled_mma,
                        acc,
                        tCrA[(None, None, None, rd.index)],
                        tCrB[(None, None, None, rd.index)],
                        acc,
                    )
                    warpgroup.commit_group()
                    warpgroup.wait_group(1)
                    self._release(mainloop, rl, ctid)
                    rl.advance()
                    rd.advance()
                if n2 > 0:
                    sA2 = storage.sA2.get_tensor(a2_smem.outer, swizzle=a2_smem.inner)
                    tCrA2 = tiled_mma.make_fragment_A(thr_wg.partition_A(sA2))
                    tCrB2 = tiled_mma.make_fragment_B(thr_wg.partition_B(sB2))
                    cute.arch.mbarrier_wait(a2bar, 0)
                    cute.arch.fence_view_async_shared()
                    if cutlass.const_expr(self.packed_tail):
                        mainloop.consumer_wait(rd)
                        warpgroup.fence()
                        for kb in cutlass.range_constexpr(cute.size(tCrA2, mode=[2])):
                            tiled_mma.set(warpgroup.Field.ACCUMULATE, kb != 0)
                            cute.gemm(
                                tiled_mma,
                                tail_acc,
                                tCrA2[(None, None, kb, 0)],
                                tCrB2[(None, None, kb, 0, rd.index)],
                                tail_acc,
                            )
                        tiled_mma.set(warpgroup.Field.ACCUMULATE, True)
                        if n2_tiles > 1:
                            cute.gemm(
                                tiled_mma,
                                tail_acc,
                                tCrA2[(None, None, None, 1)],
                                tCrB2[(None, None, None, 1, rd.index)],
                                tail_acc,
                            )
                        warpgroup.commit_group()
                        warpgroup.wait_group(1)
                        self._release(mainloop, rl, ctid)
                        rl.advance()
                        rd.advance()
                        for kt in cutlass.range(1, n2, unroll=1):
                            mainloop.consumer_wait(rd)
                            tile = kt * 2
                            cute.gemm(
                                tiled_mma,
                                tail_acc,
                                tCrA2[(None, None, None, tile)],
                                tCrB2[(None, None, None, 0, rd.index)],
                                tail_acc,
                            )
                            if tile + 1 < n2_tiles:
                                cute.gemm(
                                    tiled_mma,
                                    tail_acc,
                                    tCrA2[(None, None, None, tile + 1)],
                                    tCrB2[(None, None, None, 1, rd.index)],
                                    tail_acc,
                                )
                            warpgroup.commit_group()
                            warpgroup.wait_group(1)
                            self._release(mainloop, rl, ctid)
                            rl.advance()
                            rd.advance()
                        warpgroup.wait_group(0)
                        self._release(mainloop, rl, ctid)
                    else:
                        mainloop.consumer_wait(rd)
                        warpgroup.fence()
                        for kb in cutlass.range_constexpr(cute.size(tCrA2, mode=[2])):
                            tiled_mma.set(warpgroup.Field.ACCUMULATE, kb != 0)
                            cute.gemm(
                                tiled_mma,
                                tail_acc,
                                tCrA2[(None, None, kb, 0)],
                                tCrB2[(None, None, kb, rd.index)],
                                tail_acc,
                            )
                        tiled_mma.set(warpgroup.Field.ACCUMULATE, True)
                        warpgroup.commit_group()
                        warpgroup.wait_group(1)
                        self._release(mainloop, rl, ctid)
                        rl.advance()
                        rd.advance()
                        for kt in cutlass.range(1, n2, unroll=1):
                            mainloop.consumer_wait(rd)
                            cute.gemm(
                                tiled_mma,
                                tail_acc,
                                tCrA2[(None, None, None, kt)],
                                tCrB2[(None, None, None, rd.index)],
                                tail_acc,
                            )
                            warpgroup.commit_group()
                            warpgroup.wait_group(1)
                            self._release(mainloop, rl, ctid)
                            rl.advance()
                            rd.advance()
                        warpgroup.wait_group(0)
                        self._release(mainloop, rl, ctid)
                    acc.store(acc.load() + tail_acc.load())
                else:
                    warpgroup.wait_group(0)
                    self._release(mainloop, rl, ctid)
            elif cutlass.const_expr(self.tail and not self.tail_ws and self.single_chain):
                mainloop.consumer_wait(rd)
                warpgroup.fence()
                for kb in cutlass.range_constexpr(cute.size(tCrA, mode=[2])):
                    tiled_mma.set(warpgroup.Field.ACCUMULATE, kb != 0)
                    cute.gemm(
                        tiled_mma,
                        acc,
                        tCrA[(None, None, kb, rd.index)],
                        tCrB[(None, None, kb, rd.index)],
                        acc,
                    )
                tiled_mma.set(warpgroup.Field.ACCUMULATE, True)
                warpgroup.commit_group()
                rd.advance()
                for kt in cutlass.range(1, n1, unroll=1):
                    mainloop.consumer_wait(rd)
                    cute.gemm(
                        tiled_mma,
                        acc,
                        tCrA[(None, None, None, rd.index)],
                        tCrB[(None, None, None, rd.index)],
                        acc,
                    )
                    warpgroup.commit_group()
                    warpgroup.wait_group(1)
                    self._release(mainloop, rl, ctid)
                    rl.advance()
                    rd.advance()
                if n2 > 0:
                    sA2 = storage.sA2.get_tensor(a2_smem.outer, swizzle=a2_smem.inner)
                    tCrA2 = tiled_mma.make_fragment_A(thr_wg.partition_A(sA2))
                    tCrB2 = tiled_mma.make_fragment_B(thr_wg.partition_B(sB2))
                    cute.arch.mbarrier_wait(a2bar, 0)
                    cute.arch.fence_view_async_shared()
                    if cutlass.const_expr(self.packed_tail):
                        for kt in cutlass.range(n2, unroll=1):
                            tile = kt * 2
                            mainloop.consumer_wait(rd)
                            cute.gemm(
                                tiled_mma,
                                acc,
                                tCrA2[(None, None, None, tile)],
                                tCrB2[(None, None, None, 0, rd.index)],
                                acc,
                            )
                            if tile + 1 < n2_tiles:
                                cute.gemm(
                                    tiled_mma,
                                    acc,
                                    tCrA2[(None, None, None, tile + 1)],
                                    tCrB2[(None, None, None, 1, rd.index)],
                                    acc,
                                )
                            warpgroup.commit_group()
                            warpgroup.wait_group(1)
                            self._release(mainloop, rl, ctid)
                            rl.advance()
                            rd.advance()
                    else:
                        for kt in cutlass.range(n2, unroll=1):
                            mainloop.consumer_wait(rd)
                            cute.gemm(
                                tiled_mma,
                                acc,
                                tCrA2[(None, None, None, kt)],
                                tCrB2[(None, None, None, rd.index)],
                                acc,
                            )
                            warpgroup.commit_group()
                            warpgroup.wait_group(1)
                            self._release(mainloop, rl, ctid)
                            rl.advance()
                            rd.advance()
                warpgroup.wait_group(0)
                self._release(mainloop, rl, ctid)
            else:
                mainloop.consumer_wait(rd)
                warpgroup.fence()
                for kb in cutlass.range_constexpr(cute.size(tCrA, mode=[2])):
                    tiled_mma.set(warpgroup.Field.ACCUMULATE, kb != 0)
                    cute.gemm(
                        tiled_mma,
                        acc,
                        tCrA[(None, None, kb, rd.index)],
                        tCrB[(None, None, kb, rd.index)],
                        acc,
                    )
                tiled_mma.set(warpgroup.Field.ACCUMULATE, True)
                warpgroup.commit_group()
                rd.advance()
                for kt in cutlass.range(1, n1, unroll=1):
                    mainloop.consumer_wait(rd)
                    cute.gemm(
                        tiled_mma,
                        acc,
                        tCrA[(None, None, None, rd.index)],
                        tCrB[(None, None, None, rd.index)],
                        acc,
                    )
                    warpgroup.commit_group()
                    warpgroup.wait_group(1)
                    self._release(mainloop, rl, ctid)
                    rl.advance()
                    rd.advance()
                warpgroup.wait_group(0)
                self._release(mainloop, rl, ctid)
                if cutlass.const_expr(self.tail and not self.tail_ws):
                    rl.advance()
                    if n2 > 0:
                        sA2 = storage.sA2.get_tensor(a2_smem.outer, swizzle=a2_smem.inner)
                        tCrA2 = tiled_mma.make_fragment_A(thr_wg.partition_A(sA2))
                        tCrB2 = tiled_mma.make_fragment_B(thr_wg.partition_B(sB2))
                        cute.arch.mbarrier_wait(a2bar, 0)
                        cute.arch.fence_view_async_shared()
                        mainloop.consumer_wait(rd)
                        warpgroup.fence()
                        cute.gemm(
                            tiled_mma,
                            acc,
                            tCrA2[(None, None, None, 0)],
                            tCrB2[(None, None, None, rd.index)],
                            acc,
                        )
                        warpgroup.commit_group()
                        rd.advance()
                        for kt in cutlass.range(1, n2, unroll=1):
                            mainloop.consumer_wait(rd)
                            cute.gemm(
                                tiled_mma,
                                acc,
                                tCrA2[(None, None, None, kt)],
                                tCrB2[(None, None, None, rd.index)],
                                acc,
                            )
                            warpgroup.commit_group()
                            warpgroup.wait_group(1)
                            self._release(mainloop, rl, ctid)
                            rl.advance()
                            rd.advance()
                        warpgroup.wait_group(0)
                        self._release(mainloop, rl, ctid)
            if cutlass.const_expr(self.n_cwg > 1):
                cute.arch.barrier(barrier_id=1, number_of_threads=self.n_cwg * 128)
            if cutlass.const_expr(self.intra_cta_k > 1):
                sCown = cute.make_tensor(
                    sC.iterator + (wg - 1) * bm * self.ldc,
                    cute.make_layout((bm, bn), stride=(self.ldc, 1)),
                )
                cute.autovec_copy(acc, tiled_mma.get_slice(ctid).partition_C(sCown))
            else:
                cute.autovec_copy(acc, tiled_mma.get_slice(ctid).partition_C(sC))
        else:
            if cutlass.const_expr(self.use_pdl or not self.lline):
                cute.arch.griddepcontrol_wait()
            self._load_gains(gvec, mGq, mGk, hq, n_tile, tidx)

        cute.arch.barrier()
        if cutlass.const_expr(S > 1):
            dsm = cute.make_copy_atom(cpasync.CopyDsmemStoreOp(), Float32, num_bits_per_copy=128)
            bn4 = bn // 4
            nrv = self.rsize // 4
            for d in cutlass.range_constexpr(1, S):
                owner = (kz + d) % S
                o_lo = owner * rows_per
                o_rows = Int32(rows_per)
                if cutlass.const_expr(S in (3, 6)):
                    o_lo = (owner * bm) // S
                    o_rows = ((owner + 1) * bm) // S - o_lo
                peer = cluster_coord[0] + mm * (cluster_coord[1] + owner * mc)
                rR = cute.make_tensor(
                    cute.arch.map_dsmem_ptr(sR.iterator, peer),
                    cute.make_layout((4, nrv), stride=(1, 4)),
                )
                pbar = cute.arch.map_dsmem_ptr(rbar, peer)
                for it in cutlass.range_constexpr(
                    (rows_per * bn4 + self.threads - 1) // self.threads
                ):
                    ci = it * self.threads + tidx
                    r = ci // bn4
                    c4 = ci - r * bn4
                    if r < o_rows:
                        v4 = cute.make_rmem_tensor((4,), Float32)
                        v4.store(cute.local_tile(sC[(o_lo + r, None)], (4,), (c4,)).load())
                        cute.copy(
                            dsm,
                            v4,
                            rR[(None, (kz * rows_per + r) * (self.ldc // 4) + c4)],
                            mbar_ptr=pbar,
                        )
            cute.arch.fence_acq_rel_cta()
            if cutlass.const_expr(self.epi == EPI_QKV and self.scatter):
                self._qkv_zero_cols(
                    mY16,
                    hq,
                    m,
                    n,
                    m_tile,
                    n_tile,
                    r_lo,
                    rows_per,
                    rows_me,
                    self.threads // self.tpr,
                    tidx // self.tpr,
                    tidx % self.tpr,
                )
            cute.arch.mbarrier_wait(rbar, 0)
            cute.arch.barrier()
        elif cutlass.const_expr(self.epi == EPI_QKV and self.scatter):
            self._qkv_zero_cols(
                mY16,
                hq,
                m,
                n,
                m_tile,
                n_tile,
                r_lo,
                rows_per,
                rows_me,
                self.threads // self.tpr,
                tidx // self.tpr,
                tidx % self.tpr,
            )
        tpr = self.tpr
        rows_conc = self.threads // tpr
        lr = tidx // tpr
        lc = tidx % tpr
        r0 = r_lo
        peers = [sC]
        if cutlass.const_expr(S > 1):
            peers = [
                _Slot(
                    sC,
                    cute.make_tensor(
                        sR.iterator + s * rows_per * self.ldc,
                        cute.make_layout((rows_per, bn), stride=(self.ldc, 1)),
                    ),
                    s,
                    kz,
                    r0,
                )
                for s in range(S)
            ]
        if cutlass.const_expr(self.epi == EPI_QKV):
            self._qkv_epilogue(
                peers,
                gvec,
                mY16,
                mY32,
                hq,
                eps,
                m,
                n,
                m_tile,
                n_tile,
                r0,
                rows_per,
                rows_me,
                rows_conc,
                lr,
                lc,
            )
        if cutlass.const_expr(self.epi == EPI_GU):
            self._gu_epilogue(
                peers, mY16, mY32, m, m_tile, n_tile, r0, rows_per, rows_me, rows_conc, lr, lc
            )
        if cutlass.const_expr(self.epi == EPI_F32):
            for it in cutlass.range_constexpr((rows_per + rows_conc - 1) // rows_conc):
                rr = it * rows_conc + lr
                grow = m_tile * bm + r0 + rr
                valid = (rr < rows_per) & (tidx < rows_conc * tpr)
                if cutlass.const_expr(S in (3, 6)):
                    valid = (rr < rows_me) & (tidx < rows_conc * tpr)
                if valid:
                    v = _ld4(peers[0], rr, lc)
                    if cutlass.const_expr(self.intra_cta_k > 1):
                        v = v + _ld4(sC1, rr, lc)
                    if cutlass.const_expr(self.warp_tail):
                        v = v + _ld4(sTail, rr, lc)
                    for s in cutlass.range_constexpr(1, S):
                        v = v + _ld4(peers[s], rr, lc)
                    if grow < m:
                        if cutlass.const_expr(self.tail and bn in (48, 80, 96, 112, 160, 192)):
                            if n_tile * bn + lc * 4 < n:
                                cute.local_tile(
                                    mY32, (1, 4), (grow, n_tile * (bn // 4) + lc)
                                ).store(v)
                        else:
                            cute.local_tile(mY32, (1, 4), (grow, n_tile * (bn // 4) + lc)).store(v)

        if cutlass.const_expr(mm * mc * S > 1 and not (S > 1 and mm * mc == 1)):
            cute.arch.cluster_arrive_relaxed()
            cute.arch.cluster_wait()


class _SwapAB(_Gemm):
    """Logical128x64 o_dv via physical64x128 WGMMA of W times O.T."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if not (
            self.bm == 128
            and self.bn == 64
            and self.split == 2
            and self.epi == EPI_F32
            and self.tail
            and not self.tail_ws
            and not self.use_pdl
            and self.mc == self.mm == self.epi_wn == 1
            and not self.single_chain
            and not self.tail32
            and not self.packed_tail
            and not self.warp_tail
            and not self.useful_main_kt
        ):
            raise AssertionError(
                "assertion failed: self.bm == 128 and self.bn == 64 and (self.split == 2) and (self.epi == EPI_F32) and self.tail and (not self.tail_ws) and (not self.use_pdl) and (self.mc == self.mm == self.epi_wn == 1) and (not self.single_chain) and (not self.tail32) and (not self.packed_tail) and (not self.warp_tail) and (not self.useful_main_kt)"
            )
        self.n_cwg = 1
        self.threads = 256
        self.flat_cvt = True
        if not (self.stages * self.bn * self.bk * 2 >= self.bm * self.ldc * 4):
            raise AssertionError(
                "assertion failed: self.stages * self.bn * self.bk * 2 >= self.bm * self.ldc * 4"
            )

    @cute.jit
    def __call__(
        self, mA, mB, mA2, mB2, mY16, mY32, mGq, mGk, hq: Int32, eps: Float32, stream: cuda.CUstream
    ):
        bm, bn, bk = self.bm, self.bn, self.bk
        wa = utils.LayoutEnum.from_tensor(mB)
        xb = utils.LayoutEnum.from_tensor(mA)
        physical_tile = (bn, bm, bk)
        tiled_mma = sm90_utils.make_trivial_tiled_mma(
            BFloat16,
            BFloat16,
            wa.sm90_mma_major_mode(),
            xb.sm90_mma_major_mode(),
            Float32,
            (1, 1, 1),
            tiler_mn=(bn, bm),
        )
        w_smem = sm90_utils.make_smem_layout_a(wa, physical_tile, BFloat16, self.stages)
        x_smem = sm90_utils.make_smem_layout_b(xb, physical_tile, BFloat16, self.stages)
        x2_smem = sm90_utils.make_smem_layout_b(xb, physical_tile, BFloat16, self.tslots)
        one_w = cute.slice_(w_smem, (None, None, 0))
        one_x = cute.slice_(x_smem, (None, None, 0))
        op = cpasync.CopyBulkTensorTileG2SOp()
        tma_w, tW = cpasync.make_tiled_tma_atom(op, mB, one_w, (bn, bk))
        tma_x, tX = cpasync.make_tiled_tma_atom(op, mA, one_x, (bm, bk))
        tma_w2, tW2 = cpasync.make_tiled_tma_atom(op, mB2, one_w, (bn, bk))

        @cute.struct
        class SwapStorage:
            mbar: cute.struct.MemRange[cutlass.Int64, self.stages * 2]
            rbar: cute.struct.MemRange[cutlass.Int64, 1]
            a2bar: cute.struct.MemRange[cutlass.Int64, 1]
            sR: cute.struct.Align[cute.struct.MemRange[Float32, self.rsize], 128]
            sA2: cute.struct.Align[cute.struct.MemRange[BFloat16, cute.cosize(x2_smem)], 1024]
            sA: cute.struct.Align[cute.struct.MemRange[BFloat16, cute.cosize(w_smem)], 1024]
            sB: cute.struct.Align[cute.struct.MemRange[BFloat16, cute.cosize(x_smem)], 1024]

        self.shared_storage = SwapStorage
        m, n = mA.shape[0], mB.shape[0]
        self.kernel(
            tma_w, tW, tma_x, tX, mA2, tma_w2, tW2, mY32, m, n, tiled_mma, w_smem, x_smem, x2_smem
        ).launch(
            grid=[(m + bm - 1) // bm, n // bn, self.split],
            block=[self.threads, 1, 1],
            cluster=[1, 1, self.split],
            stream=stream,
            use_pdl=False,
            preferred_smem_carveout=100,
        )

    @cute.kernel
    def kernel(
        self,
        tma_w,
        tW,
        tma_x,
        tX,
        mA2,
        tma_w2,
        tW2,
        mY32,
        m: Int32,
        n: Int32,
        tiled_mma: cute.TiledMma,
        w_smem: cute.ComposedLayout,
        x_smem: cute.ComposedLayout,
        x2_smem: cute.ComposedLayout,
    ):
        bm, bn, bk, S = self.bm, self.bn, self.bk, self.split
        tidx, _, _ = cute.arch.thread_idx()
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        m_tile, n_tile, kz = cute.arch.block_idx()
        if warp_idx == 0:
            cpasync.prefetch_descriptor(tma_w)
            cpasync.prefetch_descriptor(tma_x)
            cpasync.prefetch_descriptor(tma_w2)
        smem = utils.SmemAllocator()
        storage = smem.allocate(self.shared_storage)
        sW = storage.sA.get_tensor(w_smem.outer, swizzle=w_smem.inner)
        sX = storage.sB.get_tensor(x_smem.outer, swizzle=x_smem.inner)
        sX2 = storage.sA2.get_tensor(x2_smem.outer, swizzle=x2_smem.inner)
        sC = cute.make_tensor(
            cute.recast_ptr(storage.sA.data_ptr(), dtype=Float32),
            cute.make_layout((bm, bn), stride=(self.ldc, 1)),
        )
        sCT = cute.make_tensor(sC.iterator, cute.make_layout((bn, bm), stride=(1, self.ldc)))
        mainloop = pipeline.PipelineTmaAsync.create(
            barrier_storage=storage.mbar.data_ptr(),
            num_stages=self.stages,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Warp, 4),
            tx_count=(bm + bn) * bk * 2,
            cta_layout_vmnk=cute.make_layout((1, 1, 1, S)),
            enable_multicast_signaling=True,
            defer_sync=True,
        )
        rows_per = self.rmax
        r_lo = kz * rows_per
        rows_me = Int32(rows_per)
        rbar, a2bar = storage.rbar.data_ptr(), storage.a2bar.data_ptr()
        sR = cute.make_tensor(
            storage.sR.data_ptr(), cute.make_layout((S * rows_per, bn), stride=(self.ldc, 1))
        )
        if tidx == 0:
            cute.arch.mbarrier_init(rbar, 1)
            cute.arch.mbarrier_init(a2bar, 96)
            cute.arch.mbarrier_init_fence()
            cute.arch.mbarrier_arrive_and_expect_tx(rbar, (S - 1) * rows_per * bn * 4)
        pipeline_init_arrive(cluster_shape_mn=(1, S), is_relaxed=True)
        gW = cute.local_tile(tW, (bn, bk), (n_tile, None))
        gX = cute.local_tile(tX, (bm, bk), (m_tile, None))
        gW2 = cute.local_tile(tW2, (bn, bk), (n_tile, None))
        tWsW, tWgW = cpasync.tma_partition(
            tma_w, 0, cute.make_layout(1), cute.group_modes(sW, 0, 2), cute.group_modes(gW, 0, 2)
        )
        tXsX, tXgX = cpasync.tma_partition(
            tma_x, 0, cute.make_layout(1), cute.group_modes(sX, 0, 2), cute.group_modes(gX, 0, 2)
        )
        _, tWgW2 = cpasync.tma_partition(
            tma_w2, 0, cute.make_layout(1), cute.group_modes(sW, 0, 2), cute.group_modes(gW2, 0, 2)
        )
        kt1 = cute.size(gW, mode=[2])
        k_begin, k_end = (kz * kt1) // S, ((kz + 1) * kt1) // S
        n1 = k_end - k_begin
        kt2 = (mA2.shape[1] + bk - 1) // bk
        n2 = (kt2 - kz + S - 1) // S
        if kz >= kt2:
            n2 = Int32(0)
        pipeline_init_wait(cluster_shape_mn=(1, S))
        if cutlass.const_expr(self.use_pdl or not self.lline):
            cute.arch.griddepcontrol_wait()
        if warp_idx < 4:
            if warp_idx == 0:
                st = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.stages)
                for i in cutlass.range(n1 + n2, unroll=1):
                    if cutlass.const_expr(self.lline):
                        if i < n1:
                            mainloop.producer_acquire(st)
                        else:
                            cute.arch.mbarrier_wait(mainloop.consumer_get_barrier(st), st.phase)
                            with cute.arch.elect_one():
                                cute.arch.mbarrier_arrive_and_expect_tx(
                                    mainloop.producer_get_barrier(st), bn * bk * 2
                                )
                    else:
                        mainloop.producer_acquire(st)
                    bar = mainloop.producer_get_barrier(st)
                    if i < n1:
                        cute.copy(
                            tma_w,
                            tWgW[(None, k_begin + i)],
                            tWsW[(None, st.index)],
                            tma_bar_ptr=bar,
                        )
                        cute.copy(
                            tma_x,
                            tXgX[(None, k_begin + i)],
                            tXsX[(None, st.index)],
                            tma_bar_ptr=bar,
                        )
                    else:
                        cute.copy(
                            tma_w2,
                            tWgW2[(None, kz + (i - n1) * S)],
                            tWsW[(None, st.index)],
                            tma_bar_ptr=bar,
                        )
                        if cutlass.const_expr(not self.lline):
                            cute.copy(
                                tma_x, tXgX[(None, 0)], tXsX[(None, st.index)], tma_bar_ptr=bar
                            )
                    st.advance()
                mainloop.producer_tail(st)
            else:
                if n2 > 0:
                    self._convert_tail(mA2, sX2, m, m_tile, kz, tidx - 32)
                cute.arch.mbarrier_arrive(a2bar)
        else:
            ctid = tidx - 128
            thr_wg = tiled_mma.get_slice(0)
            tCrW = tiled_mma.make_fragment_A(thr_wg.partition_A(sW))
            tCrX = tiled_mma.make_fragment_B(thr_wg.partition_B(sX))
            cC = cute.make_identity_tensor((bn, bm))
            acc = cute.make_rmem_tensor(thr_wg.partition_C(cC).shape, Float32)
            rd = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.stages)
            rl = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.stages)
            mainloop.consumer_wait(rd)
            warpgroup.fence()
            for kb in cutlass.range_constexpr(cute.size(tCrW, mode=[2])):
                tiled_mma.set(warpgroup.Field.ACCUMULATE, kb != 0)
                cute.gemm(
                    tiled_mma,
                    acc,
                    tCrW[(None, None, kb, rd.index)],
                    tCrX[(None, None, kb, rd.index)],
                    acc,
                )
            tiled_mma.set(warpgroup.Field.ACCUMULATE, True)
            warpgroup.commit_group()
            rd.advance()
            for i in cutlass.range(1, n1, unroll=1):
                mainloop.consumer_wait(rd)
                cute.gemm(
                    tiled_mma,
                    acc,
                    tCrW[(None, None, None, rd.index)],
                    tCrX[(None, None, None, rd.index)],
                    acc,
                )
                warpgroup.commit_group()
                warpgroup.wait_group(1)
                mainloop.consumer_release(rl)
                rl.advance()
                rd.advance()
            if n2 > 0:
                tail_acc = cute.make_rmem_tensor(acc.shape, Float32)
                tCrX2 = tiled_mma.make_fragment_B(thr_wg.partition_B(sX2))
                cute.arch.mbarrier_wait(a2bar, 0)
                cute.arch.fence_view_async_shared()
                mainloop.consumer_wait(rd)
                warpgroup.fence()
                for kb in cutlass.range_constexpr(cute.size(tCrW, mode=[2])):
                    tiled_mma.set(warpgroup.Field.ACCUMULATE, kb != 0)
                    cute.gemm(
                        tiled_mma,
                        tail_acc,
                        tCrW[(None, None, kb, rd.index)],
                        tCrX2[(None, None, kb, 0)],
                        tail_acc,
                    )
                tiled_mma.set(warpgroup.Field.ACCUMULATE, True)
                warpgroup.commit_group()
                warpgroup.wait_group(1)
                mainloop.consumer_release(rl)
                rl.advance()
                rd.advance()
                for j in cutlass.range(1, n2, unroll=1):
                    mainloop.consumer_wait(rd)
                    cute.gemm(
                        tiled_mma,
                        tail_acc,
                        tCrW[(None, None, None, rd.index)],
                        tCrX2[(None, None, None, j)],
                        tail_acc,
                    )
                    warpgroup.commit_group()
                    warpgroup.wait_group(1)
                    mainloop.consumer_release(rl)
                    rl.advance()
                    rd.advance()
                warpgroup.wait_group(0)
                mainloop.consumer_release(rl)
                acc.store(acc.load() + tail_acc.load())
            else:
                warpgroup.wait_group(0)
                mainloop.consumer_release(rl)
            cute.autovec_copy(acc, tiled_mma.get_slice(ctid).partition_C(sCT))
        cute.arch.barrier()

        dsm = cute.make_copy_atom(cpasync.CopyDsmemStoreOp(), Float32, num_bits_per_copy=128)
        bn4 = bn // 4
        nrv = self.rsize // 4
        for d in cutlass.range_constexpr(1, S):
            owner = (kz + d) % S
            o_lo = owner * rows_per
            o_rows = Int32(rows_per)
            if cutlass.const_expr(S == 3):
                o_lo = (owner * bm) // S
                o_rows = ((owner + 1) * bm) // S - o_lo
            rR = cute.make_tensor(
                cute.arch.map_dsmem_ptr(sR.iterator, owner),
                cute.make_layout((4, nrv), stride=(1, 4)),
            )
            pbar = cute.arch.map_dsmem_ptr(rbar, owner)
            for it in cutlass.range_constexpr((rows_per * bn4 + self.threads - 1) // self.threads):
                ci = it * self.threads + tidx
                r, c4 = ci // bn4, ci % bn4
                if r < o_rows:
                    v4 = cute.make_rmem_tensor((4,), Float32)
                    v4.store(cute.local_tile(sC[(o_lo + r, None)], (4,), (c4,)).load())
                    cute.copy(
                        dsm,
                        v4,
                        rR[(None, (kz * rows_per + r) * (self.ldc // 4) + c4)],
                        mbar_ptr=pbar,
                    )
        cute.arch.fence_acq_rel_cta()
        cute.arch.mbarrier_wait(rbar, 0)
        cute.arch.barrier()
        tpr = bn // 4
        rows_conc = self.threads // tpr
        lr, lc = tidx // tpr, tidx % tpr
        peers = [
            _Slot(
                sC,
                cute.make_tensor(
                    sR.iterator + s * rows_per * self.ldc,
                    cute.make_layout((rows_per, bn), stride=(self.ldc, 1)),
                ),
                s,
                kz,
                r_lo,
            )
            for s in range(S)
        ]
        for it in cutlass.range_constexpr((rows_per + rows_conc - 1) // rows_conc):
            rr = it * rows_conc + lr
            grow = m_tile * bm + r_lo + rr
            if (rr < rows_me) & (grow < m):
                v = _ld4(peers[0], rr, lc)
                for s in cutlass.range_constexpr(1, S):
                    v = v + _ld4(peers[s], rr, lc)
                cute.local_tile(mY32, (1, 4), (grow, n_tile * (bn // 4) + lc)).store(v)


class _ResidentLong(_Gemm):
    """Single-use full barriers preserve the original two-warpgroup overlap."""

    def __init__(self, *args, **kwargs):
        if not (not kwargs):
            raise AssertionError("assertion failed: not kwargs")
        cfg = list(args)
        useful_main_kt = cfg[_ARG_UMK]
        cfg[_ARG_UMK], cfg[_ARG_UMK + 1] = 0, 0
        super().__init__(*cfg)
        self.useful_main_kt = useful_main_kt
        if not (
            self.bm == self.bn == 64
            and self.split == 4
            and self.epi == EPI_F32
            and self.tail
            and not self.tail_ws
            and not self.use_pdl
            and self.mc == self.mm == self.epi_wn == 1
            and not self.single_chain
            and not self.tail32
            and not self.packed_tail
            and not self.warp_tail
            and 16 < useful_main_kt <= 32
        ):
            raise AssertionError(
                "assertion failed: self.bm == self.bn == 64 and self.split == 4 and (self.epi == EPI_F32) and self.tail and (not self.tail_ws) and (not self.use_pdl) and (self.mc == self.mm == self.epi_wn == 1) and (not self.single_chain) and (not self.tail32) and (not self.packed_tail) and (not self.warp_tail) and (16 < useful_main_kt <= 32)"
            )
        self.stages = max(
            2,
            max(
                ((rank + 1) * useful_main_kt) // self.split
                - (rank * useful_main_kt) // self.split
                + max(0, (self.kt2 - rank + self.split - 1) // self.split)
                for rank in range(self.split)
            ),
        )
        required = (
            2048
            + self.rsize * 4
            + self.bm * self.tslots * self.bk * 2
            + self.stages * (self.bm + self.bn) * self.bk * 2
        )
        if not (required <= cfg[10]):
            raise AssertionError("assertion failed: required <= cfg[10]")
        self.no_stage_reuse = True
        self.threads = 256

    @cute.kernel
    def kernel(
        self,
        tma_a,
        tA,
        tma_b,
        tB,
        mA2,
        tma_a2,
        tA2,
        tma_b2,
        tB2,
        mY16,
        mY32,
        mGq,
        mGk,
        hq: Int32,
        eps: Float32,
        m: Int32,
        n: Int32,
        tiled_mma: cute.TiledMma,
        a_smem_staged: cute.ComposedLayout,
        b_smem_staged: cute.ComposedLayout,
        a2_smem: cute.ComposedLayout,
        b2_smem_staged: cute.ComposedLayout,
    ):
        bm, bn, bk, S = self.bm, self.bn, self.bk, self.split
        tidx, _, _ = cute.arch.thread_idx()
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        bx, by, kz = cute.arch.block_idx()
        if cutlass.const_expr(self.swap_grid):
            m_tile, n_tile = by, bx
        else:
            m_tile, n_tile = bx, by
        if warp_idx == 0:
            cpasync.prefetch_descriptor(tma_a)
            cpasync.prefetch_descriptor(tma_b)
            cpasync.prefetch_descriptor(tma_b2)

        smem = utils.SmemAllocator()
        storage = smem.allocate(self.shared_storage)
        full = storage.mbar.data_ptr()
        rbar = storage.rbar.data_ptr()
        a2bar = storage.a2bar.data_ptr()
        rows_per = self.rmax
        r_lo = kz * rows_per
        rows_me = Int32(rows_per)
        if cutlass.const_expr(S == 3):
            r_lo = (kz * bm) // S
            rows_me = ((kz + 1) * bm) // S - r_lo
        if tidx == 0:
            for stage in cutlass.range_constexpr(self.stages):
                cute.arch.mbarrier_init(full + stage, 1)
            cute.arch.mbarrier_init(rbar, 1)
            cute.arch.mbarrier_init(a2bar, 96)
            cute.arch.mbarrier_init_fence()
            cute.arch.mbarrier_arrive_and_expect_tx(rbar, (S - 1) * rows_me * bn * 4)
        pipeline_init_arrive(cluster_shape_mn=(1, S), is_relaxed=True)

        sA = storage.sA.get_tensor(a_smem_staged.outer, swizzle=a_smem_staged.inner)
        sB = storage.sB.get_tensor(b_smem_staged.outer, swizzle=b_smem_staged.inner)
        sA2 = storage.sA2.get_tensor(a2_smem.outer, swizzle=a2_smem.inner)
        sB2 = storage.sB.get_tensor(b2_smem_staged.outer, swizzle=b2_smem_staged.inner)
        sC = cute.make_tensor(
            cute.recast_ptr(storage.sA.data_ptr(), dtype=Float32),
            cute.make_layout((bm, bn), stride=(self.ldc, 1)),
        )
        sR = cute.make_tensor(
            storage.sR.data_ptr(), cute.make_layout((S * rows_per, bn), stride=(self.ldc, 1))
        )
        a_smem = cute.slice_(a_smem_staged, (None, None, 0))
        b_smem = cute.slice_(b_smem_staged, (None, None, 0))
        tx_bytes = cute.size_in_bytes(BFloat16, a_smem) + cute.size_in_bytes(BFloat16, b_smem)
        gA = cute.local_tile(tA, (bm, bk), (m_tile, None))
        gB = cute.local_tile(tB, (bn, bk), (n_tile, None))
        gB2 = cute.local_tile(tB2, (bn, self.bk2), (n_tile, None))
        tAsA, tAgA = cpasync.tma_partition(
            tma_a, 0, cute.make_layout(1), cute.group_modes(sA, 0, 2), cute.group_modes(gA, 0, 2)
        )
        tBsB, tBgB = cpasync.tma_partition(
            tma_b, 0, cute.make_layout(1), cute.group_modes(sB, 0, 2), cute.group_modes(gB, 0, 2)
        )
        tBsB2, tBgB2 = cpasync.tma_partition(
            tma_b2, 0, cute.make_layout(1), cute.group_modes(sB2, 0, 2), cute.group_modes(gB2, 0, 2)
        )
        kt1 = cute.size(gA, mode=[2])
        k_begin = (kz * kt1) // S
        k_end = ((kz + 1) * kt1) // S
        n1 = k_end - k_begin
        kt2r = (mA2.shape[1] + self.bk2 - 1) // self.bk2
        n2 = (kt2r - kz + S - 1) // S
        if kz >= kt2r:
            n2 = Int32(0)
        pipeline_init_wait(cluster_shape_mn=(1, S))
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()

        if warp_idx == 0:
            for i in cutlass.range(n1, unroll=1):
                bar = full + i
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive_and_expect_tx(bar, tx_bytes)
                cute.copy(tma_a, tAgA[(None, k_begin + i)], tAsA[(None, i)], tma_bar_ptr=bar)
                cute.copy(tma_b, tBgB[(None, k_begin + i)], tBsB[(None, i)], tma_bar_ptr=bar)
            for j in cutlass.range(n2, unroll=1):
                stage = n1 + j
                bar = full + stage
                with cute.arch.elect_one():
                    if cutlass.const_expr(self.bonly_tail):
                        cute.arch.mbarrier_arrive_and_expect_tx(bar, bn * self.bk2 * 2)
                    else:
                        cute.arch.mbarrier_arrive_and_expect_tx(bar, tx_bytes)
                if cutlass.const_expr(not self.bonly_tail):
                    cute.copy(tma_a, tAgA[(None, 0)], tAsA[(None, stage)], tma_bar_ptr=bar)
                cute.copy(tma_b2, tBgB2[(None, kz + j * S)], tBsB2[(None, stage)], tma_bar_ptr=bar)
        elif warp_idx < 4:
            if n2 > 0:
                self._convert_tail(mA2, sA2, m, m_tile, kz, tidx - 32)
            cute.arch.mbarrier_arrive(a2bar)
        else:
            thr_wg = tiled_mma.get_slice(0)
            tCrA = tiled_mma.make_fragment_A(thr_wg.partition_A(sA))
            tCrB = tiled_mma.make_fragment_B(thr_wg.partition_B(sB))
            cC = cute.make_identity_tensor((bm, bn))
            acc = cute.make_rmem_tensor(thr_wg.partition_C(cC).shape, Float32)
            cute.arch.mbarrier_wait(full, 0)
            warpgroup.fence()
            for kb in cutlass.range_constexpr(cute.size(tCrA, mode=[2])):
                tiled_mma.set(warpgroup.Field.ACCUMULATE, kb != 0)
                cute.gemm(tiled_mma, acc, tCrA[(None, None, kb, 0)], tCrB[(None, None, kb, 0)], acc)
            tiled_mma.set(warpgroup.Field.ACCUMULATE, True)
            warpgroup.commit_group()
            for i in cutlass.range(1, n1, unroll=1):
                cute.arch.mbarrier_wait(full + i, 0)
                cute.gemm(
                    tiled_mma, acc, tCrA[(None, None, None, i)], tCrB[(None, None, None, i)], acc
                )
                warpgroup.commit_group()
                warpgroup.wait_group(1)
            if n2 > 0:
                tail_acc = cute.make_rmem_tensor(acc.shape, Float32)
                tCrA2 = tiled_mma.make_fragment_A(thr_wg.partition_A(sA2))
                tCrB2 = tiled_mma.make_fragment_B(thr_wg.partition_B(sB2))
                cute.arch.mbarrier_wait(a2bar, 0)
                cute.arch.fence_view_async_shared()
                cute.arch.mbarrier_wait(full + n1, 0)
                warpgroup.fence()
                for kb in cutlass.range_constexpr(cute.size(tCrA2, mode=[2])):
                    tiled_mma.set(warpgroup.Field.ACCUMULATE, kb != 0)
                    cute.gemm(
                        tiled_mma,
                        tail_acc,
                        tCrA2[(None, None, kb, 0)],
                        tCrB2[(None, None, kb, n1)],
                        tail_acc,
                    )
                tiled_mma.set(warpgroup.Field.ACCUMULATE, True)
                warpgroup.commit_group()
                warpgroup.wait_group(1)
                for j in cutlass.range(1, n2, unroll=1):
                    cute.arch.mbarrier_wait(full + n1 + j, 0)
                    cute.gemm(
                        tiled_mma,
                        tail_acc,
                        tCrA2[(None, None, None, j)],
                        tCrB2[(None, None, None, n1 + j)],
                        tail_acc,
                    )
                    warpgroup.commit_group()
                    warpgroup.wait_group(1)
                warpgroup.wait_group(0)
                acc.store(acc.load() + tail_acc.load())
            else:
                warpgroup.wait_group(0)
            cute.autovec_copy(acc, tiled_mma.get_slice(tidx - 128).partition_C(sC))
        cute.arch.barrier()

        dsm = cute.make_copy_atom(cpasync.CopyDsmemStoreOp(), Float32, num_bits_per_copy=128)
        bn4 = bn // 4
        nrv = self.rsize // 4
        for d in cutlass.range_constexpr(1, S):
            owner = (kz + d) % S
            o_lo = owner * rows_per
            o_rows = Int32(rows_per)
            if cutlass.const_expr(S == 3):
                o_lo = (owner * bm) // S
                o_rows = ((owner + 1) * bm) // S - o_lo
            rR = cute.make_tensor(
                cute.arch.map_dsmem_ptr(sR.iterator, owner),
                cute.make_layout((4, nrv), stride=(1, 4)),
            )
            pbar = cute.arch.map_dsmem_ptr(rbar, owner)
            for it in cutlass.range_constexpr((rows_per * bn4 + self.threads - 1) // self.threads):
                ci = it * self.threads + tidx
                r = ci // bn4
                c4 = ci - r * bn4
                if r < o_rows:
                    v4 = cute.make_rmem_tensor((4,), Float32)
                    v4.store(cute.local_tile(sC[(o_lo + r, None)], (4,), (c4,)).load())
                    cute.copy(
                        dsm,
                        v4,
                        rR[(None, (kz * rows_per + r) * (self.ldc // 4) + c4)],
                        mbar_ptr=pbar,
                    )
        cute.arch.fence_acq_rel_cta()
        cute.arch.mbarrier_wait(rbar, 0)
        cute.arch.barrier()
        peers = [
            _Slot(
                sC,
                cute.make_tensor(
                    sR.iterator + s * rows_per * self.ldc,
                    cute.make_layout((rows_per, bn), stride=(self.ldc, 1)),
                ),
                s,
                kz,
                r_lo,
            )
            for s in range(S)
        ]
        tpr = self.tpr
        rows_conc = self.threads // tpr
        lr, lc = tidx // tpr, tidx % tpr
        for it in cutlass.range_constexpr((rows_per + rows_conc - 1) // rows_conc):
            rr = it * rows_conc + lr
            grow = m_tile * bm + r_lo + rr
            if rr < rows_me:
                v = _ld4(peers[0], rr, lc)
                for s in cutlass.range_constexpr(1, S):
                    v = v + _ld4(peers[s], rr, lc)
                if grow < m:
                    cute.local_tile(mY32, (1, 4), (grow, n_tile * (bn // 4) + lc)).store(v)


class _ResidentShort(_ResidentLong):
    """Compact single-use rings use only full-barrier initialization/state."""

    def __init__(self, *args, **kwargs):
        _Gemm.__init__(self, *args, **kwargs)
        if not (
            self.bm == 64
            and self.bn == 32
            and self.split in (3, 4)
            and self.epi == EPI_F32
            and self.tail
            and not self.tail_ws
            and not self.use_pdl
            and self.mc == self.mm == self.epi_wn == 1
            and not self.single_chain
            and self.tail32
            and not self.packed_tail
            and not self.warp_tail
            and self.no_stage_reuse
            and self.kt2 <= 3
            and 0 < self.useful_main_kt <= 16
        ):
            raise AssertionError(
                "assertion failed: self.bm == 64 and self.bn == 32 and (self.split in (3, 4)) and (self.epi == EPI_F32) and self.tail and (not self.tail_ws) and (not self.use_pdl) and (self.mc == self.mm == self.epi_wn == 1) and (not self.single_chain) and self.tail32 and (not self.packed_tail) and (not self.warp_tail) and self.no_stage_reuse and (self.kt2 <= 3) and (0 < self.useful_main_kt <= 16)"
            )
        self.bonly_tail = True


class _ResidentLongGroupAll(_ResidentLong):
    """One committed WGMMA group spans the unreused resident main stages."""

    @cute.kernel
    def kernel(
        self,
        tma_a,
        tA,
        tma_b,
        tB,
        mA2,
        tma_a2,
        tA2,
        tma_b2,
        tB2,
        mY16,
        mY32,
        mGq,
        mGk,
        hq: Int32,
        eps: Float32,
        m: Int32,
        n: Int32,
        tiled_mma: cute.TiledMma,
        a_smem_staged: cute.ComposedLayout,
        b_smem_staged: cute.ComposedLayout,
        a2_smem: cute.ComposedLayout,
        b2_smem_staged: cute.ComposedLayout,
    ):
        bm, bn, bk, S = self.bm, self.bn, self.bk, self.split
        tidx, _, _ = cute.arch.thread_idx()
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        bx, by, kz = cute.arch.block_idx()
        if cutlass.const_expr(self.swap_grid):
            m_tile, n_tile = by, bx
        else:
            m_tile, n_tile = bx, by
        if warp_idx == 0:
            cpasync.prefetch_descriptor(tma_a)
            cpasync.prefetch_descriptor(tma_b)
            cpasync.prefetch_descriptor(tma_b2)

        smem = utils.SmemAllocator()
        storage = smem.allocate(self.shared_storage)
        full = storage.mbar.data_ptr()
        rbar = storage.rbar.data_ptr()
        a2bar = storage.a2bar.data_ptr()
        rows_per = self.rmax
        r_lo = kz * rows_per
        rows_me = Int32(rows_per)
        if cutlass.const_expr(S == 3):
            r_lo = (kz * bm) // S
            rows_me = ((kz + 1) * bm) // S - r_lo
        if tidx == 0:
            for stage in cutlass.range_constexpr(self.stages):
                cute.arch.mbarrier_init(full + stage, 1)
            cute.arch.mbarrier_init(rbar, 1)
            cute.arch.mbarrier_init(a2bar, 96)
            cute.arch.mbarrier_init_fence()
            cute.arch.mbarrier_arrive_and_expect_tx(rbar, (S - 1) * rows_me * bn * 4)
        pipeline_init_arrive(cluster_shape_mn=(1, S), is_relaxed=True)

        sA = storage.sA.get_tensor(a_smem_staged.outer, swizzle=a_smem_staged.inner)
        sB = storage.sB.get_tensor(b_smem_staged.outer, swizzle=b_smem_staged.inner)
        sA2 = storage.sA2.get_tensor(a2_smem.outer, swizzle=a2_smem.inner)
        sB2 = storage.sB.get_tensor(b2_smem_staged.outer, swizzle=b2_smem_staged.inner)
        sC = cute.make_tensor(
            cute.recast_ptr(storage.sA.data_ptr(), dtype=Float32),
            cute.make_layout((bm, bn), stride=(self.ldc, 1)),
        )
        sR = cute.make_tensor(
            storage.sR.data_ptr(), cute.make_layout((S * rows_per, bn), stride=(self.ldc, 1))
        )
        a_smem = cute.slice_(a_smem_staged, (None, None, 0))
        b_smem = cute.slice_(b_smem_staged, (None, None, 0))
        tx_bytes = cute.size_in_bytes(BFloat16, a_smem) + cute.size_in_bytes(BFloat16, b_smem)
        gA = cute.local_tile(tA, (bm, bk), (m_tile, None))
        gB = cute.local_tile(tB, (bn, bk), (n_tile, None))
        gB2 = cute.local_tile(tB2, (bn, self.bk2), (n_tile, None))
        tAsA, tAgA = cpasync.tma_partition(
            tma_a, 0, cute.make_layout(1), cute.group_modes(sA, 0, 2), cute.group_modes(gA, 0, 2)
        )
        tBsB, tBgB = cpasync.tma_partition(
            tma_b, 0, cute.make_layout(1), cute.group_modes(sB, 0, 2), cute.group_modes(gB, 0, 2)
        )
        tBsB2, tBgB2 = cpasync.tma_partition(
            tma_b2, 0, cute.make_layout(1), cute.group_modes(sB2, 0, 2), cute.group_modes(gB2, 0, 2)
        )
        kt1 = cute.size(gA, mode=[2])
        k_begin = (kz * kt1) // S
        k_end = ((kz + 1) * kt1) // S
        n1 = k_end - k_begin
        kt2r = (mA2.shape[1] + self.bk2 - 1) // self.bk2
        n2 = (kt2r - kz + S - 1) // S
        if kz >= kt2r:
            n2 = Int32(0)
        pipeline_init_wait(cluster_shape_mn=(1, S))
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()

        if warp_idx == 0:
            for i in cutlass.range(n1, unroll=1):
                bar = full + i
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive_and_expect_tx(bar, tx_bytes)
                cute.copy(tma_a, tAgA[(None, k_begin + i)], tAsA[(None, i)], tma_bar_ptr=bar)
                cute.copy(tma_b, tBgB[(None, k_begin + i)], tBsB[(None, i)], tma_bar_ptr=bar)
            for j in cutlass.range(n2, unroll=1):
                stage = n1 + j
                bar = full + stage
                with cute.arch.elect_one():
                    if cutlass.const_expr(self.bonly_tail):
                        cute.arch.mbarrier_arrive_and_expect_tx(bar, bn * self.bk2 * 2)
                    else:
                        cute.arch.mbarrier_arrive_and_expect_tx(bar, tx_bytes)
                if cutlass.const_expr(not self.bonly_tail):
                    cute.copy(tma_a, tAgA[(None, 0)], tAsA[(None, stage)], tma_bar_ptr=bar)
                cute.copy(tma_b2, tBgB2[(None, kz + j * S)], tBsB2[(None, stage)], tma_bar_ptr=bar)
        elif warp_idx < 4:
            if n2 > 0:
                self._convert_tail(mA2, sA2, m, m_tile, kz, tidx - 32)
            cute.arch.mbarrier_arrive(a2bar)
        else:
            thr_wg = tiled_mma.get_slice(0)
            tCrA = tiled_mma.make_fragment_A(thr_wg.partition_A(sA))
            tCrB = tiled_mma.make_fragment_B(thr_wg.partition_B(sB))
            cC = cute.make_identity_tensor((bm, bn))
            acc = cute.make_rmem_tensor(thr_wg.partition_C(cC).shape, Float32)
            cute.arch.mbarrier_wait(full, 0)
            warpgroup.fence()
            for kb in cutlass.range_constexpr(cute.size(tCrA, mode=[2])):
                tiled_mma.set(warpgroup.Field.ACCUMULATE, kb != 0)
                cute.gemm(tiled_mma, acc, tCrA[(None, None, kb, 0)], tCrB[(None, None, kb, 0)], acc)
            tiled_mma.set(warpgroup.Field.ACCUMULATE, True)
            for i in cutlass.range(1, n1, unroll=1):
                cute.arch.mbarrier_wait(full + i, 0)
                cute.gemm(
                    tiled_mma, acc, tCrA[(None, None, None, i)], tCrB[(None, None, None, i)], acc
                )
            warpgroup.commit_group()
            if n2 > 0:
                tail_acc = cute.make_rmem_tensor(acc.shape, Float32)
                tCrA2 = tiled_mma.make_fragment_A(thr_wg.partition_A(sA2))
                tCrB2 = tiled_mma.make_fragment_B(thr_wg.partition_B(sB2))
                cute.arch.mbarrier_wait(a2bar, 0)
                cute.arch.fence_view_async_shared()
                cute.arch.mbarrier_wait(full + n1, 0)
                warpgroup.fence()
                for kb in cutlass.range_constexpr(cute.size(tCrA2, mode=[2])):
                    tiled_mma.set(warpgroup.Field.ACCUMULATE, kb != 0)
                    cute.gemm(
                        tiled_mma,
                        tail_acc,
                        tCrA2[(None, None, kb, 0)],
                        tCrB2[(None, None, kb, n1)],
                        tail_acc,
                    )
                tiled_mma.set(warpgroup.Field.ACCUMULATE, True)
                warpgroup.commit_group()
                warpgroup.wait_group(1)
                for j in cutlass.range(1, n2, unroll=1):
                    cute.arch.mbarrier_wait(full + n1 + j, 0)
                    cute.gemm(
                        tiled_mma,
                        tail_acc,
                        tCrA2[(None, None, None, j)],
                        tCrB2[(None, None, None, n1 + j)],
                        tail_acc,
                    )
                    warpgroup.commit_group()
                    warpgroup.wait_group(1)
                warpgroup.wait_group(0)
                acc.store(acc.load() + tail_acc.load())
            else:
                warpgroup.wait_group(0)
            cute.autovec_copy(acc, tiled_mma.get_slice(tidx - 128).partition_C(sC))
        cute.arch.barrier()

        dsm = cute.make_copy_atom(cpasync.CopyDsmemStoreOp(), Float32, num_bits_per_copy=128)
        bn4 = bn // 4
        nrv = self.rsize // 4
        for d in cutlass.range_constexpr(1, S):
            owner = (kz + d) % S
            o_lo = owner * rows_per
            o_rows = Int32(rows_per)
            if cutlass.const_expr(S == 3):
                o_lo = (owner * bm) // S
                o_rows = ((owner + 1) * bm) // S - o_lo
            rR = cute.make_tensor(
                cute.arch.map_dsmem_ptr(sR.iterator, owner),
                cute.make_layout((4, nrv), stride=(1, 4)),
            )
            pbar = cute.arch.map_dsmem_ptr(rbar, owner)
            for it in cutlass.range_constexpr((rows_per * bn4 + self.threads - 1) // self.threads):
                ci = it * self.threads + tidx
                r = ci // bn4
                c4 = ci - r * bn4
                if r < o_rows:
                    v4 = cute.make_rmem_tensor((4,), Float32)
                    v4.store(cute.local_tile(sC[(o_lo + r, None)], (4,), (c4,)).load())
                    cute.copy(
                        dsm,
                        v4,
                        rR[(None, (kz * rows_per + r) * (self.ldc // 4) + c4)],
                        mbar_ptr=pbar,
                    )
        cute.arch.fence_acq_rel_cta()
        cute.arch.mbarrier_wait(rbar, 0)
        cute.arch.barrier()
        peers = [
            _Slot(
                sC,
                cute.make_tensor(
                    sR.iterator + s * rows_per * self.ldc,
                    cute.make_layout((rows_per, bn), stride=(self.ldc, 1)),
                ),
                s,
                kz,
                r_lo,
            )
            for s in range(S)
        ]
        tpr = self.tpr
        rows_conc = self.threads // tpr
        lr, lc = tidx // tpr, tidx % tpr
        for it in cutlass.range_constexpr((rows_per + rows_conc - 1) // rows_conc):
            rr = it * rows_conc + lr
            grow = m_tile * bm + r_lo + rr
            if rr < rows_me:
                v = _ld4(peers[0], rr, lc)
                for s in cutlass.range_constexpr(1, S):
                    v = v + _ld4(peers[s], rr, lc)
                if grow < m:
                    cute.local_tile(mY32, (1, 4), (grow, n_tile * (bn // 4) + lc)).store(v)


class _ResidentShortGroupAll(_ResidentLongGroupAll):
    """Compact single-use rings share one committed main WGMMA group."""

    def __init__(self, *args, **kwargs):
        _ResidentShort.__init__(self, *args, **kwargs)


_ARG_UMK = _Gemm.__init__.__code__.co_varnames.index("useful_main_kt") - 1
_SUBCLASSES = {
    "": _Gemm,
    "swap_ab": _SwapAB,
    "resident_long": _ResidentLong,
    "resident_long_all": _ResidentLongGroupAll,
    "resident_short_all": _ResidentShortGroupAll,
}


_ROWS_W_KMAX = 1280


def _rows_p2(pro, use_pdl, m, k):
    cpl = k // 128 if k <= _ROWS_W_KMAX and m >= 128 else 0
    w2 = k == 2048
    w2rpc = 2 if w2 and m >= 128 else (1 if w2 else 0)
    rpc = 1
    while rpc < 8 and rpc * 128 <= m:
        rpc *= 2
    rpc = rpc if cpl else 0
    key = ("p2", pro, use_pdl, cpl, rpc, w2, w2rpc)
    fn = _CACHE.get(key)
    if fn is None:
        f32 = Float32
        x = _fake(f32, 2, 4)
        y = _fake(f32, 2, 4) if pro >= 2 else None
        ga = _fake(f32, 2, 4) if pro >= 2 else None
        gb = _fake(f32, 2, 4)
        sc = _fake(f32, 2, 1) if pro == 3 else None
        mk = _fake(Int32, 1, 1)
        v = _fake(f32, 2, 4) if pro >= 2 else None
        a = _fake(BFloat16, 2, 8)
        kern = (
            _RowsP2W2(pro, w2rpc)
            if w2
            else (_RowsP2W(pro, cpl, rpc) if cpl else _RowsP2(pro, use_pdl))
        )
        fn = cute.compile(
            kern, x, y, ga, gb, sc, mk, v, a, Float32(1e-6), _stream(), options="--enable-tvm-ffi"
        )
        _CACHE[key] = fn
    return fn


def _gemm(
    bm,
    bn,
    epi,
    scatter,
    save,
    tail,
    split,
    use_pdl,
    mc=1,
    wn=1,
    budget=_SMEM_BUDGET,
    pre=16,
    kt2=0,
    tail_ws=False,
    swap_grid=False,
    mm=1,
    wide_qkv=False,
    compact_tail=False,
    single_chain=False,
    packed_tail=False,
    bonly_tail=False,
    warp_tail=False,
    useful_main_kt=0,
    ring_cap=0,
    first_lap_elide=False,
    tok_ring=False,
    main_bk=64,
    intra_cta_k=1,
    lline=False,
    force_wg_release=False,
    sub="",
):
    pre = pre if use_pdl else 0
    key = (
        "gemm",
        bm,
        bn,
        epi,
        scatter,
        save,
        tail,
        split,
        use_pdl,
        mc,
        wn,
        budget,
        pre,
        kt2,
        tail_ws,
        swap_grid,
        mm,
        wide_qkv,
        compact_tail,
        single_chain,
        packed_tail,
        bonly_tail,
        warp_tail,
        useful_main_kt,
        ring_cap,
        first_lap_elide,
        tok_ring,
        main_bk,
        intra_cta_k,
        lline,
        force_wg_release,
        sub,
    )
    fn = _CACHE.get(key)
    if fn is None:
        b16 = BFloat16
        a = _fake(b16, 2, 8)
        w = _fake(b16, 2, 8)
        a2 = (_fake(b16, 2, 8) if tail_ws else _fake(Float32, 2, 4)) if tail else None
        w2 = _fake(b16, 2, 8) if tail else None
        y16 = _fake(b16, 2, 8) if epi in (EPI_QKV, EPI_GU) else None
        if epi == EPI_F32:
            y32 = _fake(Float32, 2, 4)
        elif save:
            y32 = _fake(Float32, 2, 4) if epi == EPI_QKV else _fake(b16, 2, 8)
        else:
            y32 = None
        gq = _fake(Float32, 2, 4) if epi == EPI_QKV else None
        gk = _fake(Float32, 2, 4) if epi == EPI_QKV else None
        cls = _SUBCLASSES[sub]
        fn = cute.compile(
            cls(
                bm,
                bn,
                epi,
                scatter,
                save,
                tail,
                split,
                use_pdl,
                mc,
                wn,
                budget,
                pre,
                kt2,
                tail_ws,
                swap_grid,
                mm,
                wide_qkv,
                compact_tail,
                single_chain,
                packed_tail,
                bonly_tail,
                warp_tail,
                useful_main_kt,
                ring_cap,
                first_lap_elide,
                tok_ring,
                main_bk,
                intra_cta_k,
                lline,
                force_wg_release,
            ),
            a,
            w,
            a2,
            w2,
            y16,
            y32,
            gq,
            gk,
            Int32(0),
            Float32(1e-6),
            _stream(),
            options="--enable-tvm-ffi",
        )
        _CACHE[key] = fn
    return fn


def _p2_operand(p2, pdl):
    """Launch the rows kernel: returns the bf16 A workspace (M, K) (and writes v_out for PRO >= 2)."""
    pro, eps, x_res, y_br, g_a, g_b, scalar, mask, v_out = p2
    pro = int(pro)
    m, k = x_res.shape
    a = torch.empty((m, k), dtype=torch.bfloat16, device=x_res.device)
    fn = _rows_p2(pro, False, m, k)
    fn(
        x_res,
        y_br if pro >= 2 else None,
        g_a.view(1, k) if pro >= 2 else None,
        g_b.view(1, k),
        scalar.view(1, 1) if pro == 3 else None,
        mask,
        v_out if pro >= 2 else None,
        a,
        float(eps),
    )
    return a


def run_qkv_norm(x, w, g_q, g_k, hq, eps, y, *, pdl=False, scatter=False, save=None, p2=None):
    if p2 is not None and (not isinstance(p2, tuple) or len(p2) != 9):
        raise ValueError("p2 must use the fixed nine-element contract tuple")
    source = p2[2] if p2 is not None else x
    m, n, k = _validate_gemm_inputs(source, w)
    _validate_eps(eps)
    if p2 is not None:
        _validate_p2(p2, m, k)
    if (
        g_q is None
        or g_k is None
        or len(g_q.shape) != 1
        or len(g_k.shape) != 1
        or int(g_q.shape[0]) != DH
        or int(g_k.shape[0]) != DH
    ):
        raise ValueError("q/k norm gains must have DH elements")
    hq = int(hq)
    if hq % 4 or hq < 4 or hq > 32:
        raise ValueError(f"hq {hq} out of scope")
    qdim = hq * DH
    rem = n - 3 * qdim
    if rem <= 0 or rem % 128:
        raise ValueError("qkv_norm: head geometry out of scope")
    gw = rem // 2
    hl = gw // NB
    if gw % NB or hl < 4 or hl > 16 or hl % 4:
        raise ValueError("qkv_norm: list-head geometry out of scope")
    if hq not in (hl, 2 * hl) or (scatter and hq != hl):
        raise ValueError("qkv_norm: projected-head geometry out of scope")
    ycols = n + 3 * qdim if scatter else n
    _validate_matrix(y, m, ycols, "qkv output")
    if save is not None:
        _validate_matrix(save, m, 2 * qdim, "qkv save")
    if p2 is not None:
        a = _p2_operand(p2, pdl)
        gpdl = bool(pdl)
    else:
        a = x
        gpdl = False
    qkv_splits = (1, 2, 3, 4, 8) if scatter and m == 128 and k <= 1024 else (1, 2, 4, 8)
    bm, bn, split, mc, wn = _plan(EPI_QKV, m, n, k // 64, qkv_splits)
    budget = _SMEM_BUDGET_P2 if p2 is not None and k <= 1024 else _SMEM_BUDGET
    pre = 5 if p2 is not None and not scatter and m == 256 and k <= 1024 else 3
    wide_qkv = (m <= 128 and not (scatter and k >= 2048)) or (
        m == 256 and not scatter and k <= 1024
    )
    fn = _gemm(
        bm,
        bn,
        EPI_QKV,
        bool(scatter),
        save is not None,
        False,
        split,
        gpdl,
        mc,
        wn,
        budget,
        pre,
        wide_qkv=wide_qkv,
    )
    fn(a, w, None, None, y, save, g_q.view(1, -1), g_k.view(1, -1), hq, float(eps))


def _compact_tail(k2, split):
    """K32 tail tiles when K2 is not a whole number of K64 tiles: unsplit, or split when the busiest rank's tail columns shrink."""
    if k2 % 64 == 0:
        return False
    if split == 1:
        return True
    t32, t64 = -(-(-(-k2 // 32)) // split), -(-(-(-k2 // 64)) // split)
    return t32 * 32 < t64 * 64 and t32 <= t64


def _run_o_dv_c0ea(o, dmom, w_o, w_dv, y, *, pdl=False):
    """The c0ea o_dv route planner (its exact-shape rows in `run_o_dv`): the tok_ring line of `_Gemm`."""
    m, n, k = _validate_gemm_inputs(o, w_o)
    if dmom is None or w_dv is None or len(dmom.shape) != 2 or len(w_dv.shape) != 2:
        raise ValueError("o_dv tail operands must be rank-2")
    k2 = int(dmom.shape[1])
    if tuple(dmom.shape) != (m, k2) or tuple(w_dv.shape) != (n, k2):
        raise ValueError("o_dv tail shapes are inconsistent")
    if k2 not in (96, 192, 288, 384):
        raise ValueError("K2DV is outside the declared head geometry")
    if k % DH:
        raise ValueError("o_dv K must encode an integral head geometry")
    hq, hl = k // DH, k2 // 24
    if hl not in (4, 8, 12, 16) or hq not in (hl, 2 * hl):
        raise ValueError("o_dv head geometry is outside scope")
    _check_activation(dmom, "dmom")
    _validate_matrix(y, m, n, "o_dv output")
    kt2 = (k2 + 63) // 64
    bm, bn, split, mc, wn = _plan(EPI_F32, m, n, k // 64 + kt2, max_tile=(128, 128))
    if bm == 128 and bn == 128 and split == 1:
        mt = (m + bm - 1) // bm
        waves128 = (mt * (n // 128) + _sms() - 1) // _sms()
        waves96 = (mt * ((n + 95) // 96) + _sms() - 1) // _sms()
        if waves96 * 96 < waves128 * 128:
            bn = 96
    if bm == 128 and bn == 128 and split == 2:
        bn, split = 64, 1
    if (
        bm == 64
        and bn == 64
        and split == 2
        and ((m + 63) // 64) * ((n + 31) // 32) * split <= _MAX_CTAS[split]
    ):
        bn = 32
    if (
        bm in (64, 128)
        and bn == 64
        and split == 2
        and k >= 2048
        and ((m + bm - 1) // bm) * ((n + 47) // 48) * split <= _MAX_CTAS[split]
        and _feasible(bm, 48, split)
    ):
        bn = 48
    budget = _SMEM_BUDGET
    if k <= 1024 and kt2 <= 2 and bm == 64:
        mt = (m + bm - 1) // bm
        if (
            m <= bm
            and bn == 32
            and split == 2
            and mt * ((n + 31) // 32) * 3 <= _MAX_CTAS[3]
            and k // 64 >= 2 * 3
        ):
            split, budget = 3, _SMEM_BUDGET_P2
        elif (
            bm < m <= 2 * bm
            and bn == 64
            and split == 4
            and mt * ((n + 31) // 32) * 2 <= _MAX_CTAS[2]
        ):
            bn, split, budget = 32, 2, _SMEM_BUDGET_P2
    ctas64 = ((m + 63) // 64) * (n // 64)
    sms = _sms()
    if k <= 1024 and kt2 <= 2 and bm == 128 and bn == 128 and split > 1 and sms < ctas64 <= 2 * sms:
        bm, bn, split, wn, budget = 64, 64, 1, 1, 112 * 1024
    compact_tail = _compact_tail(k2, split) and (split == 1 or bm == 64)
    if compact_tail:
        kt2 = (k2 + 31) // 32
    single_chain = (
        m >= 768 and k >= 3072 and n % 256 == 0 and ((m + 127) // 128) * (n // 256) >= _sms()
    )
    if single_chain:
        bm, bn, split, wn = 128, 256, 1, 1
    elif m >= 768 and k >= 3072 and bm == 128 and split == 1:
        mt = (m + 127) // 128
        waves_old = (mt * ((n + bn - 1) // bn) + sms - 1) // sms
        best = (waves_old, waves_old * bn, bn)
        for cand_bn in (160, 192):
            cand_waves = (mt * ((n + cand_bn - 1) // cand_bn) + sms - 1) // sms
            cand = (cand_waves, cand_waves * cand_bn, cand_bn)
            if cand_waves < waves_old and cand_waves * cand_bn <= waves_old * bn and cand < best:
                best = cand
        if best[2] != bn:
            bn, wn, single_chain = best[2], 1, True
    ctas192 = ((m + 191) // 192) * (n // 128)
    old_ctas = ((m + bm - 1) // bm) * ((n + bn - 1) // bn)
    if (
        k <= 1024
        and k2 <= 96
        and split == 1
        and ctas192 >= sms
        and (ctas192 + sms - 1) // sms < (old_ctas + sms - 1) // sms
    ):
        bm, bn, split, wn, single_chain = 192, 128, 1, 1, True
    compact_tail = _compact_tail(k2, split) and (split == 1 or bm == 64)
    kt2 = (k2 + 31) // 32 if compact_tail else (k2 + 63) // 64
    if split == 1 and not single_chain and (bm, bn) == (128, 64):
        old_ctas = ((m + 127) // 128) * (n // 64)
        new_ctas = ((m + 63) // 64) * (n // 128)
        old_waves = (old_ctas + sms - 1) // sms
        new_waves = (new_ctas + sms - 1) // sms
        if new_waves <= old_waves and min(new_ctas, sms) >= min(old_ctas, sms):
            bm, bn, wn = 64, 128, 1
    compact96_ctas = ((m + 63) // 64) * ((n + 95) // 96)
    if (
        k <= 1024
        and m >= 512
        and split == 1
        and not single_chain
        and (bm, bn) == (64, 128)
        and sms // 2 < compact96_ctas <= sms
    ):
        bn, wn, compact_tail, budget = 96, 1, True, _SMEM_BUDGET
        kt2 = (k2 + 31) // 32
    if k >= 2048 and bm == 128 and split == 1 and not single_chain and bn in (96, 128):
        mt = (m + bm - 1) // bm
        old_ctas = mt * ((n + bn - 1) // bn)
        if old_ctas <= sms:
            for cand_bn in (80, 112):
                cand_ctas = mt * ((n + cand_bn - 1) // cand_bn)
                if cand_bn < bn and old_ctas <= cand_ctas <= sms:
                    bn, wn = cand_bn, 1
                    break
    if (m, k, n) == (4096, 2048, 1280) and split == 1:
        bn, wn, single_chain = 160, 1, True
    if (m, k, n) == (4096, 1024, 1024) and split == 1:
        bn, wn, single_chain = 256, 1, True
    if (m, k, n) == (4096, 1024, 768) and split == 1:
        bm, bn, wn, single_chain = 128, 192, 1, True
    wide64 = {
        (768, 3072, 2048): 192,
        (1024, 3072, 2048): 256,
        (1024, 2048, 1280): 160,
        (1536, 2048, 1280): 256,
        (1536, 1024, 768): 192,
    }
    if (m, k, n) in wide64 and bm == 128 and split == 1 and 2 * bn == wide64[(m, k, n)]:
        bm, bn, wn = 64, wide64[(m, k, n)], 1
    if (m, k, n) == (1280, 1024, 1024) and (bm, bn, split) == (128, 96, 1):
        bn = 80
    if (m, k, n) == (1536, 1024, 768) and (bm, bn, split) == (64, 192, 1):
        bn = 160
    if (m, k, n) == (64, 2048, 1280) and (bm, bn, split) == (64, 64, 4):
        bn = 48
    if (m, k, n) == (256, 2048, 1280) and (bm, bn, split) == (128, 48, 2):
        bm, bn, wn = 64, 80, 1
    if (m, k, n) == (512, 2048, 1280) and (bm, bn, split) == (128, 96, 2):
        bm, bn, split, wn = 64, 80, 1, 1
        compact_tail = _compact_tail(k2, 1)
        kt2 = (k2 + 31) // 32 if compact_tail else (k2 + 63) // 64
    if m >= 256 and k <= 2048 and split == 1:
        single_chain = True
    packed_tail = (
        compact_tail
        and bm == 128
        and bn == 96
        and split == 1
        and wn == 1
        and k >= 3072
        and not single_chain
        and ((m + bm - 1) // bm) * ((n + bn - 1) // bn) <= sms
    )
    warp_tail = bm == 64 and bn == 64 and split == 1 and k2 == 96
    single_chain = single_chain or (split == 1 and not packed_tail)
    if warp_tail:
        single_chain = False
    swap_grid = m == 384 and k == 3072 and n == 2048
    bonly_tail = (
        (m, k, n) in ((64, 2048, 1280), (1024, 2048, 1280), (128, 3072, 2048), (256, 2048, 1280))
        or (bm == 64 and bn == 64 and split == 2 and k2 >= 256)
        or (n == 1024 and bm == 64 and bn == 32 and split == 3 and k2 <= 96)
    )
    useful_main_kt = (
        k // 64
        if bm == 64
        and split in (2, 3, 4)
        and k <= 1024
        and not single_chain
        and not packed_tail
        and not warp_tail
        and wn == 1
        else 0
    )
    ring_cap = 0
    if useful_main_kt and bn == 32 and split in (2, 3) and k2 <= 96:
        ring_cap = 8
    fn = _gemm(
        bm,
        bn,
        EPI_F32,
        False,
        False,
        True,
        split,
        False,
        1,
        wn,
        budget,
        0,
        kt2,
        swap_grid=swap_grid,
        compact_tail=compact_tail,
        single_chain=single_chain,
        packed_tail=packed_tail,
        bonly_tail=bonly_tail,
        warp_tail=warp_tail,
        useful_main_kt=useful_main_kt,
        ring_cap=ring_cap,
        tok_ring=True,
    )
    fn(o, w_o, dmom, w_dv, None, y, None, None, 0, 0.0)


def _run_o_dv_intra_cta(o, dmom, w_o, w_dv, y):
    """The folded intra_cta route (4 exact-shape rows): one CTA, two K-tiled consumer WGs (K16 blocks alternate: each WG takes 64 of main K128 and 32 of tail K64), both release each stage jointly"""
    m, n, k = _validate_gemm_inputs(o, w_o)
    if dmom is None or w_dv is None or len(dmom.shape) != 2 or len(w_dv.shape) != 2:
        raise ValueError("o_dv tail operands must be rank-2")
    k2 = int(dmom.shape[1])
    if tuple(dmom.shape) != (m, k2) or tuple(w_dv.shape) != (n, k2):
        raise ValueError("o_dv tail shapes are inconsistent")
    if k2 not in (96, 192, 288, 384) or k % DH:
        raise ValueError("o_dv dimensions are outside the declared head geometry")
    hq, hl = k // DH, k2 // 24
    if hl not in (4, 8, 12, 16) or hq not in (hl, 2 * hl):
        raise ValueError("o_dv head geometry is outside scope")
    _check_activation(dmom, "dmom")
    _validate_matrix(y, m, n, "o_dv output")
    bn = 96 if (m, k, n, k2) == (384, 3072, 2048, 288) else 48
    fn = _gemm(
        64,
        bn,
        EPI_F32,
        False,
        False,
        True,
        1,
        False,
        kt2=(k2 + 63) // 64,
        bonly_tail=True,
        main_bk=128,
        intra_cta_k=2,
    )
    fn(o, w_o, dmom, w_dv, None, y, None, None, 0, 0.0)


def _run_o_dv_swapab(o, dmom, w_o, w_dv, y):
    """The folded d0d route (its one exact-shape row, teacher M256): the logical 128x64 split-2 tile its planner picks there, as the physical 64x128 swap-AB WGMMA (_SwapAB)"""
    m, n, k = _validate_gemm_inputs(o, w_o)
    if dmom is None or w_dv is None or len(dmom.shape) != 2 or len(w_dv.shape) != 2:
        raise ValueError("o_dv tail operands must be rank-2")
    k2 = int(dmom.shape[1])
    if tuple(dmom.shape) != (m, k2) or tuple(w_dv.shape) != (n, k2):
        raise ValueError("o_dv tail shapes are inconsistent")
    _check_activation(dmom, "dmom")
    _validate_matrix(y, m, n, "o_dv output")
    fn = _gemm(
        128,
        64,
        EPI_F32,
        False,
        False,
        True,
        2,
        False,
        1,
        1,
        _SMEM_BUDGET,
        0,
        (k2 + 63) // 64,
        sub="swap_ab",
    )
    fn(o, w_o, dmom, w_dv, None, y, None, None, 0, 0.0)


_CT = dict(compact_tail=True)
_SC = dict(compact_tail=True, single_chain=True)
_LLINE_ROWS = {
    (64, 2048, 1280, 192): (
        64,
        64,
        4,
        3,
        _SMEM_BUDGET,
        dict(bonly_tail=True, useful_main_kt=32, sub="resident_long"),
    ),
    (384, 2048, 1280, 192): (128, 64, 2, 3, _SMEM_BUDGET, dict(sub="swap_ab")),
    (512, 1024, 1024, 96): (64, 64, 1, 3, _SMEM_BUDGET, dict(_CT, warp_tail=True)),
    (768, 1024, 1024, 96): (64, 96, 1, 3, _SMEM_BUDGET, _SC),
    (1280, 1024, 1024, 96): (128, 80, 1, 3, _SMEM_BUDGET, _SC),
    (1536, 1024, 1024, 96): (128, 96, 1, 3, _SMEM_BUDGET, _SC),
    (1024, 1024, 768, 96): (64, 96, 1, 3, _SMEM_BUDGET, _SC),
    (512, 3072, 2048, 288): (64, 128, 1, 9, _SMEM_BUDGET, _SC),
    (768, 3072, 2048, 288): (64, 192, 1, 9, _SMEM_BUDGET, dict(_SC, force_wg_release=True)),
    (1024, 3072, 2048, 288): (64, 256, 1, 9, _SMEM_BUDGET, _SC),
    (1280, 3072, 2048, 288): (128, 160, 1, 9, _SMEM_BUDGET, _SC),
    (1536, 3072, 2048, 288): (128, 192, 1, 9, _SMEM_BUDGET, _SC),
    (64, 1024, 1024, 96): (
        64,
        32,
        3,
        3,
        _SMEM_BUDGET_P2,
        dict(
            _CT,
            bonly_tail=True,
            useful_main_kt=16,
            ring_cap=8,
            first_lap_elide=True,
            sub="resident_short_all",
        ),
    ),
}


def _run_o_dv_lline(o, dmom, w_o, w_dv, y):
    """The folded leader565 / final_tuned route (the _LLINE_ROWS exact-shape rows)"""
    m, n, k = _validate_gemm_inputs(o, w_o)
    if dmom is None or w_dv is None or len(dmom.shape) != 2 or len(w_dv.shape) != 2:
        raise ValueError("o_dv tail operands must be rank-2")
    k2 = int(dmom.shape[1])
    if tuple(dmom.shape) != (m, k2) or tuple(w_dv.shape) != (n, k2):
        raise ValueError("o_dv tail shapes are inconsistent")
    _check_activation(dmom, "dmom")
    _validate_matrix(y, m, n, "o_dv output")
    bm, bn, split, kt2, budget, kw = _LLINE_ROWS[(m, k, n, k2)]
    fn = _gemm(
        bm, bn, EPI_F32, False, False, True, split, False, 1, 1, budget, 0, kt2, lline=True, **kw
    )
    fn(o, w_o, dmom, w_dv, None, y, None, None, 0, 0.0)


def run_o_dv(o, dmom, w_o, w_dv, y, *, pdl=False):
    if (
        len(o.shape) == 2
        and len(w_o.shape) == 2
        and len(dmom.shape) == 2
        and (int(o.shape[0]), int(o.shape[1]), int(w_o.shape[0]), int(dmom.shape[1]))
        in {
            (256, 2048, 1280, 192),
            (384, 3072, 2048, 288),
            (384, 1024, 1024, 96),
            (512, 1024, 768, 96),
        }
    ):
        _run_o_dv_intra_cta(o, dmom, w_o, w_dv, y)
        return
    if (
        len(o.shape) == 2
        and len(w_o.shape) == 2
        and len(dmom.shape) == 2
        and (int(o.shape[0]), int(o.shape[1]), int(w_o.shape[0]), int(dmom.shape[1]))
        in {
            (4096, 2048, 1280, 192),
            (4096, 3072, 2048, 288),
        }
    ):
        _persist_impl.run_o_dv(o, dmom, w_o, w_dv, y, pdl=pdl)
        return
    if (
        len(o.shape) == 2
        and len(w_o.shape) == 2
        and len(dmom.shape) == 2
        and (int(o.shape[0]), int(o.shape[1]), int(w_o.shape[0]), int(dmom.shape[1])) in _LLINE_ROWS
    ):
        _run_o_dv_lline(o, dmom, w_o, w_dv, y)
        return
    if (
        len(o.shape) == 2
        and len(w_o.shape) == 2
        and len(dmom.shape) == 2
        and (int(o.shape[0]), int(o.shape[1]), int(w_o.shape[0]), int(dmom.shape[1]))
        in {
            (512, 2048, 1280, 192),
            (1024, 2048, 1280, 192),
            (1536, 2048, 1280, 192),
            (64, 1024, 768, 96),
            (1536, 1024, 768, 96),
        }
    ):
        _run_o_dv_c0ea(o, dmom, w_o, w_dv, y, pdl=pdl)
        return
    if (
        len(o.shape) == 2
        and len(w_o.shape) == 2
        and len(dmom.shape) == 2
        and (int(o.shape[0]), int(o.shape[1]), int(w_o.shape[0]), int(dmom.shape[1]))
        == (256, 3072, 2048, 288)
    ):
        _run_o_dv_swapab(o, dmom, w_o, w_dv, y)
        return
    m, n, k = _validate_gemm_inputs(o, w_o)
    if dmom is None or w_dv is None or len(dmom.shape) != 2 or len(w_dv.shape) != 2:
        raise ValueError("o_dv tail operands must be rank-2")
    k2 = int(dmom.shape[1])
    if tuple(dmom.shape) != (m, k2) or tuple(w_dv.shape) != (n, k2):
        raise ValueError("o_dv tail shapes are inconsistent")
    if k2 not in (96, 192, 288, 384):
        raise ValueError("K2DV is outside the declared head geometry")
    if k % DH:
        raise ValueError("o_dv K must encode an integral head geometry")
    hq, hl = k // DH, k2 // 24
    if hl not in (4, 8, 12, 16) or hq not in (hl, 2 * hl):
        raise ValueError("o_dv head geometry is outside scope")
    _check_activation(dmom, "dmom")
    _validate_matrix(y, m, n, "o_dv output")
    kt2 = (k2 + 63) // 64
    bm, bn, split, mc, wn = _plan(EPI_F32, m, n, k // 64 + kt2, max_tile=(128, 128))
    if bm == 128 and bn == 128 and split == 1:
        mt = (m + bm - 1) // bm
        waves128 = (mt * (n // 128) + _sms() - 1) // _sms()
        waves96 = (mt * ((n + 95) // 96) + _sms() - 1) // _sms()
        if waves96 * 96 < waves128 * 128:
            bn = 96
    if bm == 128 and bn == 128 and split == 2:
        bn, split = 64, 1
    if (
        bm == 64
        and bn == 64
        and split == 2
        and ((m + 63) // 64) * ((n + 31) // 32) * split <= _MAX_CTAS[split]
    ):
        bn = 32
    if (
        bm in (64, 128)
        and bn == 64
        and split == 2
        and k >= 2048
        and ((m + bm - 1) // bm) * ((n + 47) // 48) * split <= _MAX_CTAS[split]
        and _feasible(bm, 48, split)
    ):
        bn = 48
    budget = _SMEM_BUDGET
    if k <= 1024 and kt2 <= 2 and bm == 64:
        mt = (m + bm - 1) // bm
        if (
            m <= bm
            and bn == 32
            and split == 2
            and mt * ((n + 31) // 32) * 3 <= _MAX_CTAS[3]
            and k // 64 >= 2 * 3
        ):
            split, budget = 3, _SMEM_BUDGET_P2
        elif (
            bm < m <= 2 * bm
            and bn == 64
            and split == 4
            and mt * ((n + 31) // 32) * 2 <= _MAX_CTAS[2]
        ):
            bn, split, budget = 32, 2, _SMEM_BUDGET_P2
    ctas64 = ((m + 63) // 64) * (n // 64)
    sms = _sms()
    if k <= 1024 and kt2 <= 2 and bm == 128 and bn == 128 and split > 1 and sms < ctas64 <= 2 * sms:
        bm, bn, split, wn, budget = 64, 64, 1, 1, 112 * 1024
    compact_tail = split == 1 and k2 % 64 != 0
    if compact_tail:
        kt2 = (k2 + 31) // 32
    single_chain = (
        m >= 768 and k >= 3072 and n % 256 == 0 and ((m + 127) // 128) * (n // 256) >= _sms()
    )
    if single_chain:
        bm, bn, split, wn = 128, 256, 1, 1
    elif m >= 768 and k >= 3072 and bm == 128 and split == 1:
        mt = (m + 127) // 128
        waves_old = (mt * ((n + bn - 1) // bn) + sms - 1) // sms
        best = (waves_old, waves_old * bn, bn)
        for cand_bn in (160, 192):
            cand_waves = (mt * ((n + cand_bn - 1) // cand_bn) + sms - 1) // sms
            cand = (cand_waves, cand_waves * cand_bn, cand_bn)
            if cand_waves < waves_old and cand_waves * cand_bn <= waves_old * bn and cand < best:
                best = cand
        if best[2] != bn:
            bn, wn, single_chain = best[2], 1, True
    ctas192 = ((m + 191) // 192) * (n // 128)
    old_ctas = ((m + bm - 1) // bm) * ((n + bn - 1) // bn)
    if (
        k <= 1024
        and k2 <= 96
        and split == 1
        and ctas192 >= sms
        and (ctas192 + sms - 1) // sms < (old_ctas + sms - 1) // sms
    ):
        bm, bn, split, wn, single_chain = 192, 128, 1, 1, True
    compact_tail = split == 1 and k2 % 64 != 0
    kt2 = (k2 + 31) // 32 if compact_tail else (k2 + 63) // 64
    if split == 1 and not single_chain and (bm, bn) == (128, 64):
        old_ctas = ((m + 127) // 128) * (n // 64)
        new_ctas = ((m + 63) // 64) * (n // 128)
        old_waves = (old_ctas + sms - 1) // sms
        new_waves = (new_ctas + sms - 1) // sms
        if new_waves <= old_waves and min(new_ctas, sms) >= min(old_ctas, sms):
            bm, bn, wn = 64, 128, 1
    compact96_ctas = ((m + 63) // 64) * ((n + 95) // 96)
    if (
        k <= 1024
        and m >= 512
        and split == 1
        and not single_chain
        and (bm, bn) == (64, 128)
        and sms // 2 < compact96_ctas <= sms
    ):
        bn, wn, compact_tail, budget = 96, 1, True, _SMEM_BUDGET
        kt2 = (k2 + 31) // 32
    if k >= 2048 and bm == 128 and split == 1 and not single_chain and bn in (96, 128):
        mt = (m + bm - 1) // bm
        old_ctas = mt * ((n + bn - 1) // bn)
        if old_ctas <= sms:
            for cand_bn in (80, 112):
                cand_ctas = mt * ((n + cand_bn - 1) // cand_bn)
                if cand_bn < bn and old_ctas <= cand_ctas <= sms:
                    bn, wn = cand_bn, 1
                    break
    if (m, k, n) == (4096, 2048, 1280) and split == 1:
        bn, wn, single_chain = 160, 1, True
    if (m, k, n) == (4096, 1024, 1024) and split == 1:
        bn, wn, single_chain = 256, 1, True
    if (m, k, n) == (4096, 1024, 768) and split == 1:
        bm, bn, wn, single_chain = 128, 192, 1, True
    if (m, k, n) == (768, 3072, 2048) and split == 1:
        bm, bn, wn = 64, 192, 1
    if m >= 256 and k <= 2048 and split == 1:
        single_chain = True
    packed_tail = (
        compact_tail
        and bm == 128
        and bn == 96
        and split == 1
        and wn == 1
        and k >= 3072
        and not single_chain
        and ((m + bm - 1) // bm) * ((n + bn - 1) // bn) <= sms
    )
    warp_tail = bm == 64 and bn == 64 and split == 1 and k2 == 96
    single_chain = single_chain or (split == 1 and not packed_tail)
    if warp_tail:
        single_chain = False
    swap_grid = m == 384 and k == 3072 and n == 2048
    bonly_tail = (
        (m, k, n) in ((64, 2048, 1280), (768, 2048, 1280), (1024, 2048, 1280), (128, 3072, 2048))
        or (bm == 64 and bn == 64 and split == 2 and k2 >= 256)
        or (n == 1024 and bm == 64 and bn == 32 and split == 3 and k2 <= 96)
    )
    useful_main_kt = (
        k // 64
        if bm == 64
        and split in (2, 3, 4)
        and k <= 1024
        and not compact_tail
        and not single_chain
        and not packed_tail
        and not warp_tail
        and wn == 1
        else 0
    )
    ring_cap = 0
    if useful_main_kt and bn == 32 and split in (2, 3) and k2 <= 96:
        ring_cap = 8
    if (m, k, n, k2) == (128, 1024, 1024, 96):
        ring_cap = 0
    first_lap_elide = (m, k, n, k2) in (
        (128, 2048, 1280, 192),
        (128, 3072, 2048, 288),
    )
    fn = _gemm(
        bm,
        bn,
        EPI_F32,
        False,
        False,
        True,
        split,
        False,
        1,
        wn,
        budget,
        0,
        kt2,
        swap_grid=swap_grid,
        compact_tail=compact_tail,
        single_chain=single_chain,
        packed_tail=packed_tail,
        bonly_tail=bonly_tail,
        warp_tail=warp_tail,
        useful_main_kt=useful_main_kt,
        ring_cap=ring_cap,
        first_lap_elide=first_lap_elide,
    )
    fn(o, w_o, dmom, w_dv, None, y, None, None, 0, 0.0)


def run_gate_up(x, w, h, *, pdl=False, save=None, p2=None):
    if p2 is not None and (not isinstance(p2, tuple) or len(p2) != 9):
        raise ValueError("p2 must use the fixed nine-element contract tuple")
    source = p2[2] if p2 is not None else x
    m, n, k = _validate_gemm_inputs(source, w, n_multiple=256)
    if p2 is not None:
        _validate_p2(p2, m, k)
    _validate_matrix(h, m, n // 2, "gate output")
    if save is not None:
        _validate_matrix(save, m, n, "gate save")
    if p2 is not None:
        a = _p2_operand(p2, pdl)
        gpdl = bool(pdl)
    else:
        a = x
        gpdl = False
    bm, bn, split, mc, wn = _plan(EPI_GU, m, n, k // 64)
    budget = _SMEM_BUDGET_P2 if p2 is not None and k <= 1024 else _SMEM_BUDGET
    pre = (
        1
        if p2 is not None and k >= 2048 and m >= 256
        else (4 if m <= 64 else (3 if m <= 128 else 2))
    )
    fn = _gemm(
        bm,
        bn,
        EPI_GU,
        False,
        save is not None,
        False,
        split,
        gpdl,
        mc,
        wn,
        budget,
        pre,
        wide_qkv=(m == 256 and k <= 1024),
    )
    fn(a, w, None, None, h, save, None, None, 0, 0.0)


_DOWN_ROUTES = {
    (64, 4096, 1024): (
        "mcast",
        {"bm": 64, "bn": 48, "bk": 128, "stages": 7, "split": 4, "mm": 1, "n_acc": 1},
    ),
    (64, 5120, 1280): (
        "mcast",
        {"bm": 64, "bn": 48, "bk": 128, "stages": 7, "split": 4, "mm": 1, "n_acc": 1},
    ),
    (64, 8192, 2048): (
        "mcast",
        {"bm": 64, "bn": 32, "bk": 128, "stages": 8, "split": 2, "mm": 1, "n_acc": 2},
    ),
    (128, 8192, 2048): (
        "mcast",
        {"bm": 64, "bn": 80, "stages": 11, "split": 2, "mm": 2, "mc": 2, "n_acc": 2},
    ),
    (256, 4096, 1024): (
        "mcast",
        {"bm": 64, "bn": 80, "stages": 11, "split": 2, "mm": 4, "n_acc": 2},
    ),
    (256, 5120, 1280): (
        "mcast",
        {"bm": 64, "bn": 96, "stages": 9, "split": 2, "mm": 4, "n_acc": 2},
    ),
    (256, 8192, 2048): (
        "mcast",
        {"bm": 64, "bn": 144, "stages": 7, "split": 2, "mm": 4, "n_acc": 2},
    ),
    (768, 8192, 2048): (
        "pad8",
        {
            "bm": 96,
            "bn": 128,
            "bk": 64,
            "stages": 8,
            "mm": 2,
            "mc": 1,
            "n_acc": 1,
            "producer_warps": 1,
        },
    ),
    (1024, 3072, 768): ("flex", {"bm": 64, "bn": 128, "bk": 64, "stages": 9, "n_acc": 1}),
    (1280, 3072, 768): ("flex", {"bm": 64, "bn": 128, "bk": 64, "stages": 9, "n_acc": 1}),
    (1280, 4096, 1024): ("flex", {"bm": 80, "bn": 128, "bk": 64, "stages": 8, "n_acc": 1}),
    (1280, 5120, 1280): (
        "pad8",
        {"bm": 104, "bn": 128, "bk": 64, "stages": 7, "n_acc": 1, "balanced": True},
    ),
    (1280, 8192, 2048): ("flex", {"bm": 160, "bn": 128, "bk": 64, "stages": 5, "n_acc": 1}),
    (1344, 3072, 768): ("ring", {"bm": 64, "bn": 128, "bk": 64, "stages": 9, "n_cwg": 2}),
    (1344, 4096, 1024): ("ring", {"bm": 168, "bn": 64, "bk": 64, "stages": 7}),
    (1344, 5120, 1280): ("ring", {"bm": 104, "bn": 128, "bk": 64, "stages": 7, "n_cwg": 2}),
    (1344, 8192, 2048): (
        "pad8",
        {"bm": 168, "bn": 128, "bk": 64, "stages": 5, "n_acc": 1, "mm": 2},
    ),
    (1536, 3072, 768): (
        "pad8",
        {"bm": 72, "bn": 128, "bk": 64, "stages": 8, "n_acc": 1, "balanced": True},
    ),
    (1536, 4096, 1024): ("flex", {"bm": 96, "bn": 128, "bk": 64, "stages": 7, "n_acc": 1}),
    (1536, 5120, 1280): (
        "pad8",
        {"bm": 120, "bn": 128, "bk": 64, "stages": 7, "n_acc": 1, "balanced": True},
    ),
    (1536, 8192, 2048): ("flex", {"bm": 192, "bn": 128, "bk": 64, "stages": 5, "n_acc": 1}),
    (2624, 3072, 768): ("ring", {"bm": 240, "bn": 64, "bk": 64, "stages": 5, "n_cwg": 1}),
    (2624, 4096, 1024): ("ring", {"bm": 80, "bn": 256, "bk": 64, "stages": 5, "n_cwg": 2}),
    (2624, 5120, 1280): ("flex", {"bm": 208, "bn": 128, "bk": 64, "stages": 5, "n_acc": 1}),
    (2624, 8192, 2048): ("wide2", {"h0": 168, "h1": 160, "bn": 128, "stages": 3}),
    (3072, 3072, 768): ("wide2", {"h0": 144, "h1": 136, "bn": 64, "stages": 4}),
    (3072, 4096, 1024): ("ring", {"bm": 192, "bn": 128, "bk": 64, "stages": 5, "n_cwg": 2}),
    (3072, 5120, 1280): ("flex", {"bm": 240, "bn": 128, "bk": 64, "stages": 4, "n_acc": 1}),
    (3072, 8192, 2048): ("wide2", {"h0": 192, "h1": 192, "bn": 128, "stages": 3}),
}


_DOWN_LAUNCH = {
    "wide2": layer_fwd_down_wide.launch,
    "flex": down_swap.run_config,
    "mcast": down_multicast.run_config,
    "ring": down_ring.run_config,
    "pad8": down_padded.run_config,
}


def run_down(h, w, y, *, pdl=False):
    m, n, k = _validate_gemm_inputs(h, w)
    _validate_matrix(y, m, n, "down output")
    route = _DOWN_ROUTES.get((m, k, n))
    if route is not None:
        kind, kw = route
        _DOWN_LAUNCH[kind](h, w, y, **kw)
        return
    splits = (1, 2, 4, 6, 8) if (m, k, n) == (128, 4096, 1024) else (1, 2, 4, 8)
    bm, bn, split, mc, wn = _plan(EPI_F32, m, n, k // 64, splits)
    if (m, k, n) == (128, 4096, 1024) and split != 6:
        bm, bn, mc, wn = 64, 128, 1, 1
    mt = (m + bm - 1) // bm
    ctas = mt * (n // bn) * split
    fits_pair = (
        mt >= 2
        and mt % 2 == 0
        and mc == 1
        and 2 * split <= 8
        and ctas <= _MAX_CTAS[2 * split]
        and (k // 64) // split >= 12
        and (m, k, n) != (128, 4096, 1024)
    )
    mm = 2 if fits_pair else 1
    swap_grid = mm == 1 and (m, k, n) in (
        (512, 3072, 768),
        (256, 4096, 1024),
        (512, 4096, 1024),
        (512, 8192, 2048),
    )
    fn = _gemm(
        bm, bn, EPI_F32, False, False, False, split, False, mc, wn, swap_grid=swap_grid, mm=mm
    )
    fn(h, w, None, None, None, y, None, None, 0, 0.0)
