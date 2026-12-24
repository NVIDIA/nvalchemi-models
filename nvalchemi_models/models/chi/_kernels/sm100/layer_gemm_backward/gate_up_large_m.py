# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
import cutlass.utils as utils
import cutlass.utils.blackwell_helpers as sm100_utils
import torch
from cutlass import BFloat16, Float32, Int32, const_expr
from cutlass.cute.nvgpu import OperandMajorMode, cpasync, tcgen05

DH = 128
BM = 128
BK = 64
RED_THREADS = 256
SMEM_BUDGET = 224 * 1024
USE_PDL = True


def _epi_dst(thr_mma, thr_copy, mOut, tiler, coord, epi_tiler):
    gC = cute.local_tile(mOut, tiler, (coord[0], coord[1], None), proj=(1, 1, None))
    return thr_copy.partition_D(cute.zipped_divide(thr_mma.partition_C(gC), epi_tiler))


def _vec4(t):
    return cute.zipped_divide(t, (1, 4))


def _flat8(t):
    return cute.zipped_divide(cute.make_tensor(t.iterator, cute.make_layout(cute.size(t))), (8,))


@cute.jit
def _norm8(x, t, g, eps):
    wg = t * g
    a = cute.arch.mul_packed_f32x2((x[0], x[1]), (x[0], x[1]))
    b = cute.arch.mul_packed_f32x2((wg[0], wg[1]), (x[0], x[1]))
    for i in cutlass.range_constexpr(1, 4):
        a = cute.arch.fma_packed_f32x2((x[2 * i], x[2 * i + 1]), (x[2 * i], x[2 * i + 1]), a)
        b = cute.arch.fma_packed_f32x2((wg[2 * i], wg[2 * i + 1]), (x[2 * i], x[2 * i + 1]), b)
    ss = cute.arch.warp_reduction_sum(a[0] + a[1], threads_in_group=16)
    sd = cute.arch.warp_reduction_sum(b[0] + b[1], threads_in_group=16)
    inv = cute.math.rsqrt(ss * Float32(1.0 / DH) + eps, fastmath=True)
    c = inv * inv * (sd * Float32(1.0 / DH))
    return inv * (wg - x * c)


@cute.jit
def _norm8_sh5(x, t, g, eps):
    wg = t * g
    a = cute.arch.mul_packed_f32x2((x[0], x[1]), (x[0], x[1]))
    b = cute.arch.mul_packed_f32x2((wg[0], wg[1]), (x[0], x[1]))
    for i in cutlass.range_constexpr(1, 4):
        a = cute.arch.fma_packed_f32x2((x[2 * i], x[2 * i + 1]), (x[2 * i], x[2 * i + 1]), a)
        b = cute.arch.fma_packed_f32x2((wg[2 * i], wg[2 * i + 1]), (x[2 * i], x[2 * i + 1]), b)
    sa = a[0] + a[1]
    sb = b[0] + b[1]
    hi = (cute.arch.lane_idx() & 8) != 0
    z = Float32(cutlass.select_(hi, sb, sa)) + cute.arch.shuffle_sync_bfly(
        Float32(cutlass.select_(hi, sa, sb)), offset=8
    )
    z = z + cute.arch.shuffle_sync_bfly(z, offset=4)
    z = z + cute.arch.shuffle_sync_bfly(z, offset=2)
    z = z + cute.arch.shuffle_sync_bfly(z, offset=1)
    other = cute.arch.shuffle_sync_bfly(z, offset=8)
    ss = Float32(cutlass.select_(hi, other, z))
    sd = Float32(cutlass.select_(hi, z, other))
    inv = cute.math.rsqrt(ss * Float32(1.0 / DH) + eps, fastmath=True)
    c = inv * inv * (sd * Float32(1.0 / DH))
    return inv * (wg - x * c)


@cute.kernel
def _reduce_kernel_flat(
    mWS: cute.Tensor,
    mY16: cute.Tensor,
    mY32: cute.Tensor,
    nsplit: Int32,
    M: Int32,
    nc4: Int32,
    k16_4: Int32,
    mode: cutlass.Constexpr,
    flat_threads: cutlass.Constexpr,
):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    idx = bidx * flat_threads + tidx
    cute.arch.griddepcontrol_wait()
    if idx < M * nc4:
        m = idx // nc4
        c4 = idx - m * nc4
        gWS = _vec4(mWS)
        src0 = gWS[None, (m, c4)]
        acc = cute.make_fragment_like(src0)
        acc.store(src0.load())
        for s in cutlass.range(1, nsplit, unroll=8):
            acc.store(acc.load() + gWS[None, (s * M + m, c4)].load())
        v = acc.load()
        if const_expr(mode == 0):
            _vec4(mY32)[None, (m, c4)].store(v)
        elif const_expr(mode == 1):
            _vec4(mY16)[None, (m, c4)].store(v.to(BFloat16))
        elif c4 < k16_4:
            _vec4(mY16)[None, (m, c4)].store(v.to(BFloat16))
        else:
            _vec4(mY32)[None, (m, c4 - k16_4)].store(v)


@cute.kernel
def _reduce_kernel_flat_static(
    mWS: cute.Tensor,
    mY16: cute.Tensor,
    mY32: cute.Tensor,
    M: Int32,
    nc4: Int32,
    k16_4: Int32,
    mode: cutlass.Constexpr,
    nsplit: cutlass.Constexpr,
    flat_threads: cutlass.Constexpr,
):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    idx = bidx * flat_threads + tidx
    cute.arch.griddepcontrol_wait()
    if idx < M * nc4:
        m = idx // nc4
        c4 = idx - m * nc4
        gWS = _vec4(mWS)
        src0 = gWS[None, (m, c4)]
        acc = cute.make_fragment_like(src0)
        acc.store(src0.load())
        for s in cutlass.range_constexpr(1, nsplit):
            acc.store(acc.load() + gWS[None, (s * M + m, c4)].load())
        v = acc.load()
        if const_expr(mode == 0):
            _vec4(mY32)[None, (m, c4)].store(v)
        elif const_expr(mode == 1):
            _vec4(mY16)[None, (m, c4)].store(v.to(BFloat16))
        elif c4 < k16_4:
            _vec4(mY16)[None, (m, c4)].store(v.to(BFloat16))
        else:
            _vec4(mY32)[None, (m, c4 - k16_4)].store(v)


RED_SLICES = RED_THREADS // 32


@cute.kernel
def _reduce_kernel_sliced(
    mWS: cute.Tensor,
    mY16: cute.Tensor,
    mY32: cute.Tensor,
    nsplit: Int32,
    M: Int32,
    nc4: Int32,
    k16_4: Int32,
    mode: cutlass.Constexpr,
):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    lane = tidx % 32
    w = cute.arch.make_warp_uniform(cute.arch.warp_idx())
    smem = utils.SmemAllocator()
    red = smem.allocate_tensor(
        Float32, cute.make_layout((RED_SLICES, 32, 4), stride=(128, 4, 1)), byte_alignment=16
    )
    cute.arch.griddepcontrol_wait()
    c = bidx * 32 + lane
    valid = c < M * nc4
    m = c // nc4
    c4 = c - m * nc4
    gWS = _vec4(mWS)
    acc = cute.make_fragment_like(gWS[None, (0, 0)])
    for i in cutlass.range_constexpr(4):
        acc[i] = Float32(0.0)
    if valid:
        for s in cutlass.range(w, nsplit, RED_SLICES, unroll=8):
            acc.store(acc.load() + gWS[None, (s * M + m, c4)].load())
    for i in cutlass.range_constexpr(4):
        red[w, lane, i] = acc[i]
    cute.arch.barrier()
    if w == 0:
        if valid:
            out = cute.make_fragment_like(gWS[None, (0, 0)])
            for i in cutlass.range_constexpr(4):
                t = red[0, lane, i]
                for j in cutlass.range_constexpr(1, RED_SLICES):
                    t = t + red[j, lane, i]
                out[i] = t
            v = out.load()
            if const_expr(mode == 0):
                _vec4(mY32)[None, (m, c4)].store(v)
            elif const_expr(mode == 1):
                _vec4(mY16)[None, (m, c4)].store(v.to(BFloat16))
            elif c4 < k16_4:
                _vec4(mY16)[None, (m, c4)].store(v.to(BFloat16))
            else:
                _vec4(mY32)[None, (m, c4 - k16_4)].store(v)


def _launch_reduce(
    ws,
    y16,
    y32,
    M,
    nc4,
    k16_4,
    mode,
    stream,
    sliced=False,
    nsplit_static=0,
    flat_threads=RED_THREADS,
):
    nsplit = ws.shape[0]
    total = M * nc4
    mWS = cute.make_tensor(
        ws.iterator,
        cute.make_layout((ws.shape[0] * ws.shape[1], ws.shape[2]), stride=(ws.layout.stride[1], 1)),
    )
    if const_expr(sliced):
        _reduce_kernel_sliced(mWS, y16, y32, nsplit, M, nc4, k16_4, mode).launch(
            grid=[(total + 31) // 32, 1, 1],
            block=[RED_THREADS, 1, 1],
            stream=stream,
            use_pdl=USE_PDL,
        )
    elif const_expr(nsplit_static > 0):
        _reduce_kernel_flat_static(
            mWS, y16, y32, M, nc4, k16_4, mode, nsplit_static, flat_threads
        ).launch(
            grid=[(total + flat_threads - 1) // flat_threads, 1, 1],
            block=[flat_threads, 1, 1],
            stream=stream,
            use_pdl=USE_PDL,
        )
    else:
        _reduce_kernel_flat(mWS, y16, y32, nsplit, M, nc4, k16_4, mode, flat_threads).launch(
            grid=[(total + flat_threads - 1) // flat_threads, 1, 1],
            block=[flat_threads, 1, 1],
            stream=stream,
            use_pdl=USE_PDL,
        )


def _wview(w):
    return cute.make_tensor(w.iterator, cute.select(w.layout, mode=[1, 0]))


def _wsview(ws):
    return cute.make_tensor(ws.iterator, cute.select(ws.layout, mode=[2, 1, 0]))


V_CAST = 0
V_GU = 1
V_QKV = 2


def _p_chunk(slot, r, c8, tn: int):
    return slot * (tn * BK // 8) + r // 8 * 64 + r % 8 * 8 + (c8 ^ r % 8)


MID_TN = 256
MID_NCW = 8
MID_CT = 32 * MID_NCW
MID_TN_V = {0: 128, 1: 256, 2: 256, 3: 256}


class _Mid:
    def __init__(
        self,
        variant: int,
        kg: int,
        kind: int,
        tn: int = MID_TN,
        mc: int = 1,
        ncw: int = MID_NCW,
        smem: int = SMEM_BUDGET,
        cast_tma: bool = True,
        split: bool = False,
        odd: bool = False,
        uf: int = 1,
        pfd: int = 0,
        pst: int = 0,
        rawtma=False,
        tanh_sig: bool = False,
        perm: bool = False,
        cls: int = 0,
        gu2: bool = False,
        regpad: bool = False,
        pk: bool = False,
        sh5: bool = False,
        v8: bool = False,
        gw: int = 0,
        cat=False,
        rs: int = 0,
        la2=False,
    ):
        self.variant = variant
        self.cat = cat and variant == V_CAST and kind == 2
        self.ngq = gw // DH
        self.v8 = v8 and variant == V_QKV and not rawtma
        self.fill = tn not in (64, 128, 256)
        self.cls = cls
        if not (cls == 0 or (split and kind == 0)):
            raise AssertionError("assertion failed: cls == 0 or (split and kind == 0)")
        self.perm = perm if variant == V_QKV else 0
        self.sh5 = sh5 and variant == V_QKV
        self.tanh_sig = tanh_sig and variant == V_GU
        self.uf = uf if variant == V_QKV else 1
        self.gu2 = gu2 and variant == V_GU and not split
        self.la2 = la2 and variant == V_GU and not self.gu2
        self.regpad = regpad and variant == V_GU
        self.pk = pk and variant == V_GU and tanh_sig
        self.rawtma = int(rawtma) if variant == V_QKV else 0
        if self.rawtma:
            smem = 232448 + 2048
        self.pfd = pfd if variant == V_QKV else 0
        self.split = split
        if not (not split or (kind == 0 and variant != V_CAST)):
            raise AssertionError("assertion failed: not split or (kind == 0 and variant != V_CAST)")
        self.cast_tma = variant == V_CAST and cast_tma
        if not (variant in (V_CAST, V_QKV) or ncw == MID_NCW):
            raise AssertionError("assertion failed: variant in (V_CAST, V_QKV) or ncw == MID_NCW")
        self.ncw = ncw
        self.ct = 32 * ncw
        self.threads = 32 * (
            ncw + (4 if self.regpad else (3 if self.cast_tma or self.rawtma else 2))
        )
        self.wfine = mc >= 10 and kg > 1
        self.wt = mc // 10
        mc = mc % 10
        self.mc = mc
        self.kg = kg
        self.kind = kind
        self.tn = tn
        self.rows = tn // 2
        self.a_bytes = BM * BK * 2
        self.b_bytes = self.rows * BK * 2
        self.rs = (rs or MID_CAST_RS) if self.cast_tma else 0
        self.raw_bytes = self.rs * self.rows * BK * 4
        self.rrows = min(self.rows, 128 >> self.rawtma) if self.rawtma else self.rows
        self.nslot = 2 * (64 // self.rrows) if self.rawtma else 2
        self.rowtma = self.rawtma == 4
        if self.rowtma:
            self.rrows = self.rows // 2
            self.nslot = 2
        self.hs = self.rows // self.rrows
        if self.rawtma:
            self.raw_bytes = self.nslot * self.rrows * DH * 6
        if pst > 0:
            st = min(8, (smem - 4096 - self.raw_bytes - pst * self.b_bytes) // (kg * self.a_bytes))
        else:
            st = min(8, (smem - 4096 - self.raw_bytes) // (kg * self.a_bytes + self.b_bytes))
            if variant != V_CAST and not odd:
                st -= st % 2
            pst = st
        if self.wfine:
            st = 0
        self.stages = st
        self.pst = pst
        self.w_tiles = self.wt if self.wfine else st * kg
        self.accs = tn
        self.esub = 16 if tn % 32 else 32
        if self.fill:
            self.accs = (tn + 31) // 32 * 32
        self.tmem_cols = 32
        while self.tmem_cols < kg * self.accs:
            self.tmem_cols *= 2
        self.cl_rounds = 1
        if cls > 1:
            nsl = (kg * (tn // 32) + cls - 1) // cls
            ring = self.w_tiles * self.a_bytes + self.pst * self.b_bytes
            if self.rawtma:
                ring += self.raw_bytes
            if 2 * (cls - 1) * nsl * BM * 32 * 4 > ring:
                self.cl_rounds = kg
                nsl = ((tn // 32) + cls - 1) // cls
                if not (3 * (cls - 1) * nsl * BM * 32 * 4 <= ring):
                    raise AssertionError(
                        "assertion failed: 3 * (cls - 1) * nsl * BM * 32 * 4 <= ring"
                    )
        self.mma_tiler = (2 * BM, tn, BK)
        self.us = 1 if variant == V_CAST else 2
        if variant == V_QKV:
            self.nq = self.rrows * 16 // self.ct
        else:
            self.nq = (self.rows * 8 + self.ct - 1) // self.ct
        self.lim = self.rows * 8

    def launch(
        self,
        mA1,
        mA2,
        cg_split,
        ins,
        mY16,
        mY32,
        ncg,
        M,
        N,
        K1,
        K2,
        hq,
        eps,
        mGq,
        mGk,
        stream,
        nsplit=1,
        pf=None,
        m_off=None,
        ml=None,
    ):
        if const_expr(ml is None):
            ml = M
            m_off = Int32(0)
        op = tcgen05.MmaF16BF16Op(
            BFloat16,
            Float32,
            (2 * BM, self.tn, 16),
            tcgen05.CtaGroup.TWO,
            tcgen05.OperandSource.SMEM,
            OperandMajorMode.MN,
            OperandMajorMode.K,
        )
        tiled_mma = cute.make_tiled_mma(op)
        a_smem = sm100_utils.make_smem_layout_a(tiled_mma, self.mma_tiler, BFloat16, self.w_tiles)
        b_smem = sm100_utils.make_smem_layout_b(tiled_mma, self.mma_tiler, BFloat16, self.pst)
        a_one = cute.slice_(a_smem, (None, None, None, 0))
        cl_vmnk1 = cute.tiled_divide(cute.make_layout((2, self.mc, 1)), (tiled_mma.thr_id.shape,))
        cl_vmnk = cl_vmnk1
        if const_expr(self.cls > 1):
            cl_vmnk = cute.tiled_divide(
                cute.make_layout((2, self.mc, self.cls)), (tiled_mma.thr_id.shape,)
            )
        a_op = sm100_utils.cluster_shape_to_tma_atom_A((2, self.mc), tiled_mma.thr_id)
        tma_a1, tA1 = cute.nvgpu.make_tiled_tma_atom_A(
            a_op, mA1, a_one, self.mma_tiler, tiled_mma, cl_vmnk1.shape
        )
        tma_a2, tA2 = cute.nvgpu.make_tiled_tma_atom_A(
            a_op, mA2, a_one, self.mma_tiler, tiled_mma, cl_vmnk1.shape
        )
        r = list(ins)
        tma_r = tma_a1
        if const_expr(self.variant == V_CAST and (not self.cast_tma)):
            r[0] = _flat8(ins[0])
        if const_expr(self.cast_tma):
            tma_r, r[0] = cpasync.make_tiled_tma_atom(
                cpasync.CopyBulkTensorTileG2SOp(),
                ins[0],
                cute.make_layout((self.rows, BK), stride=(BK, 1)),
                (self.rows, BK),
            )
        while len(r) < 6:
            r.append(r[0])
        pfa = [tma_a1, tA1] * 6
        if const_expr(self.pfd > 0 or self.rawtma):
            pfa = []
            for t in pf:
                pa, pt = cpasync.make_tiled_tma_atom(
                    cpasync.CopyBulkTensorTileG2SOp(),
                    t,
                    cute.make_layout((self.rrows, DH), stride=(DH, 1)),
                    (self.rrows, DH),
                )
                pfa.append(pa)
                pfa.append(pt)
        self.kernel(
            tiled_mma,
            tma_a1,
            tA1,
            tma_a2,
            tA2,
            a_smem,
            b_smem,
            cl_vmnk,
            tma_r,
            r[0],
            r[1],
            r[2],
            r[3],
            r[4],
            r[5],
            mGq,
            mGk,
            mY16,
            mY32,
            cg_split,
            M,
            N,
            K1,
            K2,
            hq,
            eps,
            pfa[0],
            pfa[1],
            pfa[2],
            pfa[3],
            pfa[4],
            pfa[5],
            pfa[6],
            pfa[7],
            pfa[8],
            pfa[9],
            pfa[10],
            pfa[11],
            m_off,
        ).launch(
            grid=[2 * ncg, (ml + self.tn - 1) // self.tn, nsplit],
            block=[self.threads, 1, 1],
            cluster=[2, self.mc, self.cls if const_expr(self.cls > 1) else 1],
            stream=stream,
        )

    @cute.jit
    def _cl_epilogue(
        self,
        tiled_mma,
        thr_mma,
        tCtAcc,
        tmem_ptr,
        acc_consumer,
        sA,
        cbar,
        mY32,
        warp_idx,
        tidx,
        s_idx,
        kt0,
        ntile,
        mt,
    ):
        """Fixed-order in-cluster reduction of the cls splits: per round (all kg accumulator tiles at once, or one tile per round when the exchange does not fit the dead ring smem), sub-tile q (128 lanes x 32 columns, the epilogue's unit) belongs to split q % cls."""
        kg = self.kg
        S = self.cls
        R = self.cl_rounds
        jr = kg // R
        e = tidx // BM
        lane = tidx % BM
        epi_tiler = ((BM, 32),)
        tmem_atom = cute.make_copy_atom(tcgen05.Ld32x32bOp(tcgen05.Repetition.x32), Float32)
        nsub = self.tn // 32
        nq = jr * nsub
        nown = (nq + S - 1) // S
        sub = BM * 32
        seg = nown * sub
        nsb = 2 if const_expr(R > 1) else 1
        pR = cute.recast_ptr(sA.iterator, None, dtype=Float32)
        buf4 = cute.zipped_divide(
            cute.make_tensor(pR, cute.make_layout((nsb + 1) * (S - 1) * seg)), (4,)
        )
        rank = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
        rstep = 2 * self.mc
        if warp_idx < self.ncw:
            acc_full = acc_consumer.wait_and_advance()
            with cute.arch.elect_one():
                acc_full.release()
        for r in cutlass.range_constexpr(R):
            sb = (r % 2) * (S - 1) * seg
            rb = nsb * (S - 1) * seg
            if warp_idx < self.ncw:
                for jj in cutlass.range_constexpr(jr):
                    j = r * jr + jj
                    tAcc = cute.make_tensor(tmem_ptr + j * self.accs, tCtAcc.layout)
                    tAcc_epi = cute.zipped_divide(tAcc, epi_tiler)
                    tmem_copy = tcgen05.make_tmem_copy(tmem_atom, tAcc_epi[None, 0])
                    thr_copy = tmem_copy.get_slice(lane)
                    tTtC = thr_copy.partition_S(tAcc_epi)
                    tTgS = _epi_dst(
                        thr_mma, thr_copy, mY32, self.mma_tiler, (kt0 + j, mt), epi_tiler
                    )
                    tTrC = cute.make_rmem_tensor(tTgS[None, None, 0].shape, Float32)
                    f4 = cute.zipped_divide(
                        cute.make_tensor(tTrC.iterator, cute.make_layout(32)), (4,)
                    )
                    for i in cutlass.range_constexpr(nsub):
                        q = jj * nsub + i
                        if q // (nq // (self.ncw // 4)) == e:
                            own = q % S
                            if own != s_idx:
                                cute.copy(tmem_copy, tTtC[None, None, i], tTrC)
                                slot = Int32(own)
                                if own > s_idx:
                                    slot = own - 1
                                base = (sb + slot * seg + (q // S) * sub) // 4 + lane * 8
                                for c in cutlass.range_constexpr(8):
                                    buf4[None, base + (c ^ (lane % 8))].store(f4[None, c].load())
                cute.arch.fence_proxy("async.shared", space="cta", use_intrinsic=True)
                if tidx == 0:
                    cute.arch.mbarrier_arrive_and_expect_tx(
                        cbar, (S - 1) * ((nq - s_idx + S - 1) // S) * (sub * 4)
                    )
            cute.arch.cluster_arrive()
            cute.arch.cluster_wait()
            if warp_idx < self.ncw:
                if tidx == 0:
                    s2s = cute.make_copy_atom(cpasync.CopyBulkS2SOp(), Float32)
                    for o in cutlass.range_constexpr(S):
                        if o != s_idx:
                            slot = Int32(o)
                            if o > s_idx:
                                slot = o - 1
                            rslot = s_idx
                            if s_idx > o:
                                rslot = s_idx - 1
                            prank = rank + (o - s_idx) * rstep
                            peer_bar = cute.make_ptr(
                                cutlass.Int64,
                                cute.arch.map_dsmem_ptr(cbar, prank).toint(),
                                cute.AddressSpace.smem,
                                assumed_align=8,
                            )
                            cnt = ((nq - o + S - 1) // S) * sub
                            src = cute.make_tensor(pR + sb + slot * seg, cute.make_layout(cnt))
                            dst = cute.make_tensor(pR + rb + rslot * seg, cute.make_layout(cnt))
                            cute.copy(s2s, src, dst, mbar_ptr=peer_bar, cta_rank=prank)
                cute.arch.mbarrier_wait(cbar, r % 2)
                for jj in cutlass.range_constexpr(jr):
                    j = r * jr + jj
                    tAcc = cute.make_tensor(tmem_ptr + j * self.accs, tCtAcc.layout)
                    tAcc_epi = cute.zipped_divide(tAcc, epi_tiler)
                    tmem_copy = tcgen05.make_tmem_copy(tmem_atom, tAcc_epi[None, 0])
                    thr_copy = tmem_copy.get_slice(lane)
                    tTtC = thr_copy.partition_S(tAcc_epi)
                    if kt0 + j < ntile:
                        tTgC = _epi_dst(
                            thr_mma, thr_copy, mY32, self.mma_tiler, (kt0 + j, mt), epi_tiler
                        )
                        tTrC = cute.make_rmem_tensor(tTgC[None, None, 0].shape, Float32)
                        tTrS = cute.make_rmem_tensor(tTgC[None, None, 0].shape, Float32)
                        f4 = cute.zipped_divide(
                            cute.make_tensor(tTrC.iterator, cute.make_layout(32)), (4,)
                        )
                        g4 = cute.zipped_divide(
                            cute.make_tensor(tTrS.iterator, cute.make_layout(32)), (4,)
                        )
                        for i in cutlass.range_constexpr(nsub):
                            q = jj * nsub + i
                            if q // (nq // (self.ncw // 4)) == e:
                                if q % S == s_idx:
                                    cute.copy(tmem_copy, tTtC[None, None, i], tTrC)
                                    tTrS.fill(0.0)
                                    for o in cutlass.range_constexpr(S):
                                        if o == s_idx:
                                            for c in cutlass.range_constexpr(8):
                                                g4[None, c].store(
                                                    g4[None, c].load() + f4[None, c].load()
                                                )
                                        else:
                                            rslot = Int32(o)
                                            if o > s_idx:
                                                rslot = o - 1
                                            base = (
                                                rb + rslot * seg + (q // S) * sub
                                            ) // 4 + lane * 8
                                            for c in cutlass.range_constexpr(8):
                                                g4[None, c].store(
                                                    g4[None, c].load()
                                                    + buf4[None, base + (c ^ (lane % 8))].load()
                                                )
                                    cute.autovec_copy(tTrS, tTgC[None, None, i])
        cute.arch.cluster_arrive_relaxed()
        cute.arch.cluster_wait()

    @cute.jit
    def _guc(self, buf, q: cutlass.Constexpr, sP8, ia, ib, rr, c8):
        if const_expr(self.pk):
            _gu_chunk_pk(buf, q, sP8, ia, ib, rr, c8, self.rows)
        else:
            _gu_chunk(buf, q, sP8, ia, ib, rr, c8, self.rows, self.tanh_sig)

    @cute.jit
    def _mma_loop(
        self,
        tiled_mma,
        w_pipe,
        p_pipe,
        tCrA,
        tCrB,
        tCtAcc,
        tmem_ptr,
        b0,
        b1,
        nacc: cutlass.Constexpr,
    ):
        if const_expr(self.wfine):
            self._mma_loop_fine(
                tiled_mma, w_pipe, p_pipe, tCrA, tCrB, tCtAcc, tmem_ptr, b0, b1, nacc
            )
        else:
            self._mma_loop_blk(
                tiled_mma, w_pipe, p_pipe, tCrA, tCrB, tCtAcc, tmem_ptr, b0, b1, nacc
            )

    @cute.jit
    def _mma_loop_fine(
        self,
        tiled_mma,
        w_pipe,
        p_pipe,
        tCrA,
        tCrB,
        tCtAcc,
        tmem_ptr,
        b0,
        b1,
        nacc: cutlass.Constexpr,
    ):
        cs = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.w_tiles)
        cp = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.pst)
        for i in cutlass.range(b0, b1, unroll=1):
            p_pipe.consumer_wait(cp)
            for j in cutlass.range_constexpr(self.kg):
                w_pipe.consumer_wait(cs)
                if const_expr(j < nacc):
                    tAcc = cute.make_tensor(tmem_ptr + j * self.accs, tCtAcc.layout)
                    for kb in cutlass.range_constexpr(BK // 16):
                        if const_expr(kb == 0):
                            tiled_mma.set(tcgen05.Field.ACCUMULATE, i != b0)
                        else:
                            tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                        cute.gemm(
                            tiled_mma,
                            tAcc,
                            tCrA[None, None, kb, cs.index],
                            tCrB[None, None, kb, cp.index],
                            tAcc,
                        )
                w_pipe.consumer_release(cs)
                cs.advance()
            p_pipe.consumer_release(cp)
            cp.advance()

    @cute.jit
    def _mma_loop_blk(
        self,
        tiled_mma,
        w_pipe,
        p_pipe,
        tCrA,
        tCrB,
        tCtAcc,
        tmem_ptr,
        b0,
        b1,
        nacc: cutlass.Constexpr,
    ):
        cs = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.stages)
        cp = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.pst)
        for i in cutlass.range(b0, b1, unroll=1):
            w_pipe.consumer_wait(cs)
            p_pipe.consumer_wait(cp)
            for j in cutlass.range_constexpr(nacc):
                tAcc = cute.make_tensor(tmem_ptr + j * self.accs, tCtAcc.layout)
                for kb in cutlass.range_constexpr(BK // 16):
                    if const_expr(kb == 0):
                        tiled_mma.set(tcgen05.Field.ACCUMULATE, i != b0)
                    else:
                        tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                    cute.gemm(
                        tiled_mma,
                        tAcc,
                        tCrA[None, None, kb, cs.index * self.kg + j],
                        tCrB[None, None, kb, cp.index],
                        tAcc,
                    )
            w_pipe.consumer_release(cs)
            p_pipe.consumer_release(cp)
            cs.advance()
            cp.advance()

    @cute.kernel
    def kernel(
        self,
        tiled_mma: cute.TiledMma,
        tma_a1: cute.CopyAtom,
        mA1: cute.Tensor,
        tma_a2: cute.CopyAtom,
        mA2: cute.Tensor,
        a_smem: cute.ComposedLayout,
        b_smem: cute.ComposedLayout,
        cl_vmnk: cute.Layout,
        tma_r: cute.CopyAtom,
        r0: cute.Tensor,
        r1: cute.Tensor,
        r2: cute.Tensor,
        r3: cute.Tensor,
        r4: cute.Tensor,
        r5: cute.Tensor,
        mGq: cute.Tensor,
        mGk: cute.Tensor,
        mY16: cute.Tensor,
        mY32: cute.Tensor,
        cg_split: Int32,
        M: Int32,
        N: Int32,
        K1: Int32,
        K2: Int32,
        hq: Int32,
        eps: Float32,
        pa0: cute.CopyAtom,
        pt0: cute.Tensor,
        pa1: cute.CopyAtom,
        pt1: cute.Tensor,
        pa2: cute.CopyAtom,
        pt2: cute.Tensor,
        pa3: cute.CopyAtom,
        pt3: cute.Tensor,
        pa4: cute.CopyAtom,
        pt4: cute.Tensor,
        pa5: cute.CopyAtom,
        pt5: cute.Tensor,
        m_off: Int32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        bx, mt, _ = cute.arch.block_idx()
        v = bx % 2
        cg = bx // 2
        is_leader = v == 0
        cl_rank = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
        cl_coord = cl_vmnk.get_flat_coord(cl_rank)
        kg = self.kg
        stages = self.stages
        variant = self.variant
        if warp_idx == self.ncw:
            cpasync.prefetch_descriptor(tma_a1)
            cpasync.prefetch_descriptor(tma_a2)
        smem = utils.SmemAllocator()
        sA = smem.allocate_tensor(
            element_type=BFloat16, layout=a_smem.outer, byte_alignment=1024, swizzle=a_smem.inner
        )
        sB = smem.allocate_tensor(
            element_type=BFloat16, layout=b_smem.outer, byte_alignment=1024, swizzle=b_smem.inner
        )
        pst = self.pst
        sP8 = cute.zipped_divide(
            cute.make_tensor(
                cute.recast_ptr(sB.iterator, None, dtype=BFloat16),
                cute.make_layout(pst * self.rows * BK),
            ),
            (8,),
        )
        rs = self.rs
        if const_expr(self.rawtma):
            sRx = smem.allocate_tensor(
                Float32,
                cute.make_layout((self.rrows, DH, self.nslot), stride=(DH, 1, self.rrows * DH)),
                byte_alignment=128,
            )
            sRt = smem.allocate_tensor(
                BFloat16,
                cute.make_layout((self.rrows, DH, self.nslot), stride=(DH, 1, self.rrows * DH)),
                byte_alignment=128,
            )
            qbar = smem.allocate_array(cutlass.Int64, 2 * self.nslot, byte_alignment=8)
            q_full = qbar
            q_empty = qbar + self.nslot
            if tidx == 0:
                for i in cutlass.range_constexpr(self.nslot):
                    cute.arch.mbarrier_init(q_full + i, 1)
                    cute.arch.mbarrier_init(q_empty + i, self.ncw)
                cute.arch.mbarrier_init_fence()
        if const_expr(self.cast_tma):
            sR = smem.allocate_tensor(
                Float32,
                cute.make_layout((self.rows, BK, rs), stride=(BK, 1, self.rows * BK)),
                byte_alignment=128,
            )
            rbar = smem.allocate_array(cutlass.Int64, 2 * rs, byte_alignment=8)
            raw_full = rbar
            raw_empty = rbar + rs
            if tidx == 0:
                for i in cutlass.range_constexpr(rs):
                    cute.arch.mbarrier_init(raw_full + i, 1)
                    cute.arch.mbarrier_init(raw_empty + i, self.ncw)
                cute.arch.mbarrier_init_fence()
        cbar = None
        if const_expr(self.cls > 1):
            cbar = smem.allocate_array(cutlass.Int64, 1, byte_alignment=8)
            if tidx == 0:
                cute.arch.mbarrier_init(cbar, 1)
                cute.arch.mbarrier_init_fence()
        tmem_alloc_barrier = pipeline.NamedBarrier(barrier_id=1, num_threads=self.threads)
        tmem = utils.TmemAllocator(barrier_for_retrieve=tmem_alloc_barrier, is_two_cta=True)
        w_stages = self.w_tiles if const_expr(self.wfine) else stages
        w_tx = 2 * self.a_bytes if const_expr(self.wfine) else 2 * kg * self.a_bytes
        w_pipe = pipeline.PipelineTmaUmma.create(
            num_stages=w_stages,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, self.mc),
            tx_count=w_tx,
            cta_layout_vmnk=cl_vmnk,
            defer_sync=True,
        )
        p_pipe = pipeline.PipelineAsyncUmma.create(
            num_stages=pst,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 2 * self.ncw),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),
            cta_layout_vmnk=cl_vmnk,
            defer_sync=True,
        )
        acc_producer, acc_consumer = pipeline.PipelineUmmaAsync.create(
            num_stages=1,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 2 * self.ncw),
            cta_layout_vmnk=cl_vmnk,
            defer_sync=True,
        ).make_participants()
        pipeline.pipeline_init_arrive(cluster_shape_mn=cl_vmnk, is_relaxed=True)
        gA1 = cute.local_tile(mA1, self.mma_tiler, (None, 0, None), proj=(1, None, 1))
        gA2 = cute.local_tile(mA2, self.mma_tiler, (None, 0, None), proj=(1, None, 1))
        thr_mma = tiled_mma.get_slice(v)
        tCgA1 = thr_mma.partition_A(gA1)
        tCgA2 = thr_mma.partition_A(gA2)
        tCrA = tiled_mma.make_fragment_A(sA)
        tCrB = tiled_mma.make_fragment_B(sB)
        acc_shape = tiled_mma.partition_shape_C(self.mma_tiler[:2])
        tCtAcc = tiled_mma.make_fragment_C(acc_shape)
        a_cl = cute.make_layout(cute.slice_(cl_vmnk, (0, 0, None, 0)).shape)
        tAsA, tAgA1 = cpasync.tma_partition(
            tma_a1, cl_coord[2], a_cl, cute.group_modes(sA, 0, 3), cute.group_modes(tCgA1, 0, 3)
        )
        _, tAgA2 = cpasync.tma_partition(
            tma_a2, cl_coord[2], a_cl, cute.group_modes(sA, 0, 3), cute.group_modes(tCgA2, 0, 3)
        )
        a_mask = None
        if const_expr(self.mc > 1):
            a_mask = cpasync.create_tma_multicast_mask(cl_vmnk, cl_coord, mcast_mode=2)
        pipeline.pipeline_init_wait(cluster_shape_mn=cl_vmnk)
        if const_expr(self.regpad):
            if warp_idx < self.ncw:
                cute.arch.setmaxregister_increase(224)
            else:
                cute.arch.setmaxregister_decrease(24)
        tmem.allocate(self.tmem_cols)
        tmem.wait_for_alloc()
        tmem_ptr = tmem.retrieve_ptr(Float32)
        nblk = N // BK
        s_idx = Int32(0)
        u0 = Int32(0)
        u1 = nblk // self.us
        if const_expr(self.split):
            s_idx = cute.arch.block_idx()[2]
            nspl = cute.arch.grid_dim()[2]
            nunit_all = nblk // self.us
            if const_expr(self.uf > 1):
                u0 = self.uf * (s_idx * (nunit_all // self.uf) // nspl)
                u1 = self.uf * ((s_idx + 1) * (nunit_all // self.uf) // nspl)
            else:
                u0 = s_idx * nunit_all // nspl
                u1 = (s_idx + 1) * nunit_all // nspl
            if const_expr(self.cls < 2):
                cute.arch.griddepcontrol_launch_dependents()
        b0 = u0 * self.us
        b1 = u1 * self.us
        is1 = cg < cg_split
        kt0 = cg * kg
        ntile = (K1 + 2 * BM - 1) // (2 * BM)
        if const_expr(self.cat):
            ntile = cg_split + (K2 + 2 * BM - 1) // (2 * BM)
        else:
            if not is1:
                kt0 = (cg - cg_split) * kg
                ntile = (K2 + 2 * BM - 1) // (2 * BM)
        if warp_idx == self.ncw:
            ws = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, w_stages)
            for i in cutlass.range(b0, b1, unroll=1):
                blk = i
                if const_expr(variant == V_QKV and self.perm):
                    blk = 2 * _qkv_perm(i // 2, hq, self.ngq, self.perm, s_idx, u0) + i % 2
                if const_expr(variant == V_GU):
                    u = i // 2
                    blk = 4 * (u // 2) + u % 2 + 2 * (i % 2)
                if const_expr(self.cat):
                    for j in cutlass.range_constexpr(kg):
                        jt = cutlass.min(kt0 + j, ntile - 1)
                        w_pipe.producer_acquire(ws)
                        if jt < cg_split:
                            cute.copy(
                                tma_a1,
                                tAgA1[None, jt, blk],
                                tAsA[None, ws.index],
                                tma_bar_ptr=w_pipe.producer_get_barrier(ws),
                                mcast_mask=a_mask,
                            )
                        else:
                            cute.copy(
                                tma_a2,
                                tAgA2[None, jt - cg_split, blk],
                                tAsA[None, ws.index],
                                tma_bar_ptr=w_pipe.producer_get_barrier(ws),
                                mcast_mask=a_mask,
                            )
                        ws.advance()
                elif const_expr(self.wfine):
                    for j in cutlass.range_constexpr(kg):
                        jt = cutlass.min(kt0 + j, ntile - 1)
                        w_pipe.producer_acquire(ws)
                        if is1:
                            cute.copy(
                                tma_a1,
                                tAgA1[None, jt, blk],
                                tAsA[None, ws.index],
                                tma_bar_ptr=w_pipe.producer_get_barrier(ws),
                                mcast_mask=a_mask,
                            )
                        else:
                            cute.copy(
                                tma_a2,
                                tAgA2[None, jt, blk],
                                tAsA[None, ws.index],
                                tma_bar_ptr=w_pipe.producer_get_barrier(ws),
                                mcast_mask=a_mask,
                            )
                        ws.advance()
                else:
                    w_pipe.producer_acquire(ws)
                    for j in cutlass.range_constexpr(kg):
                        jt = cutlass.min(kt0 + j, ntile - 1)
                        if is1:
                            cute.copy(
                                tma_a1,
                                tAgA1[None, jt, blk],
                                tAsA[None, ws.index * kg + j],
                                tma_bar_ptr=w_pipe.producer_get_barrier(ws),
                                mcast_mask=a_mask,
                            )
                        else:
                            cute.copy(
                                tma_a2,
                                tAgA2[None, jt, blk],
                                tAsA[None, ws.index * kg + j],
                                tma_bar_ptr=w_pipe.producer_get_barrier(ws),
                                mcast_mask=a_mask,
                            )
                    ws.advance()
            w_pipe.producer_tail(ws)
        if const_expr(self.rawtma):
            if warp_idx == self.ncw + 2:
                rows = self.rrows
                hs = self.hs
                rt0 = (m_off + mt * self.tn + v * self.rows) // rows
                mrt = M // rows
                gl = []
                for pa, pt, sd in (
                    (pa0, pt0, sRx),
                    (pa1, pt1, sRt),
                    (pa2, pt2, sRt),
                    (pa3, pt3, sRt),
                    (pa4, pt4, sRx),
                    (pa5, pt5, sRx),
                ):
                    cpasync.prefetch_descriptor(pa)
                    if const_expr(not self.rowtma):
                        gt = cute.local_tile(pt, (rows, DH), (None, None))
                        ts, tg = cpasync.tma_partition(
                            pa,
                            0,
                            cute.make_layout(1),
                            cute.group_modes(sd, 0, 2),
                            cute.group_modes(gt, 0, 2),
                        )
                        gl.append((ts, tg))
                nq6 = self.ngq
                for us_ in cutlass.range(u0, u1, unroll=1):
                    u = (
                        _qkv_perm(us_, hq, self.ngq, self.perm, s_idx, u0)
                        if const_expr(self.perm)
                        else us_
                    )
                    for h in cutlass.range_constexpr(hs):
                        it = (us_ - u0) * hs + h
                        slot = it % self.nslot
                        rt = rt0 + h
                        cute.arch.mbarrier_wait(q_empty + slot, it // self.nslot & 1 ^ 1)
                        nb = rows * DH * 4
                        if u < hq or (u >= hq + nq6 and u < 2 * hq + nq6):
                            nb = rows * DH * 6
                        elif u >= hq + nq6 and u < 3 * hq + nq6:
                            nb = rows * DH * 2
                        with cute.arch.elect_one():
                            cute.arch.mbarrier_arrive_and_expect_tx(q_full + slot, nb)
                        bar = q_full + slot
                        if const_expr(self.rowtma):
                            r = m_off + mt * self.tn + v * self.rows + h * rows
                            if u < hq:
                                _tma_rows(pa0, pt0, sRx, r, u, slot, rows, bar)
                                _tma_rows(pa1, pt1, sRt, u * M + r, 0, slot, rows, bar)
                            elif u < hq + nq6:
                                _tma_rows(pa4, pt4, sRx, r, u - hq, slot, rows, bar)
                            elif u < 2 * hq + nq6:
                                _tma_rows(pa0, pt0, sRx, r, u - nq6, slot, rows, bar)
                                _tma_rows(pa2, pt2, sRt, (u - hq - nq6) * M + r, 0, slot, rows, bar)
                            elif u < 3 * hq + nq6:
                                _tma_rows(
                                    pa3, pt3, sRt, (u - 2 * hq - nq6) * M + r, 0, slot, rows, bar
                                )
                            else:
                                _tma_rows(pa5, pt5, sRx, r, u - 3 * hq - nq6, slot, rows, bar)
                        elif u < hq:
                            cute.copy(
                                pa0, gl[0][1][None, rt, u], gl[0][0][None, slot], tma_bar_ptr=bar
                            )
                            cute.copy(
                                pa1,
                                gl[1][1][None, u * mrt + rt, 0],
                                gl[1][0][None, slot],
                                tma_bar_ptr=bar,
                            )
                        elif u < hq + nq6:
                            cute.copy(
                                pa4,
                                gl[4][1][None, rt, u - hq],
                                gl[4][0][None, slot],
                                tma_bar_ptr=bar,
                            )
                        elif u < 2 * hq + nq6:
                            cute.copy(
                                pa0,
                                gl[0][1][None, rt, u - nq6],
                                gl[0][0][None, slot],
                                tma_bar_ptr=bar,
                            )
                            cute.copy(
                                pa2,
                                gl[2][1][None, (u - hq - nq6) * mrt + rt, 0],
                                gl[2][0][None, slot],
                                tma_bar_ptr=bar,
                            )
                        elif u < 3 * hq + nq6:
                            cute.copy(
                                pa3,
                                gl[3][1][None, (u - 2 * hq - nq6) * mrt + rt, 0],
                                gl[3][0][None, slot],
                                tma_bar_ptr=bar,
                            )
                        else:
                            cute.copy(
                                pa5,
                                gl[5][1][None, rt, u - 3 * hq - nq6],
                                gl[5][0][None, slot],
                                tma_bar_ptr=bar,
                            )
        if const_expr(self.cast_tma):
            if warp_idx == self.ncw + 2:
                cpasync.prefetch_descriptor(tma_r)
                gR = cute.local_tile(r0, (self.rows, BK), (mt * 2 + v, None))
                tRs, tRg = cpasync.tma_partition(
                    tma_r,
                    0,
                    cute.make_layout(1),
                    cute.group_modes(sR, 0, 2),
                    cute.group_modes(gR, 0, 2),
                )
                for i in cutlass.range(nblk, unroll=1):
                    slot = i % rs
                    cute.arch.mbarrier_wait(raw_empty + slot, i // rs & 1 ^ 1)
                    with cute.arch.elect_one():
                        cute.arch.mbarrier_arrive_and_expect_tx(raw_full + slot, self.rows * BK * 4)
                    cute.copy(tma_r, tRg[None, i], tRs[None, slot], tma_bar_ptr=raw_full + slot)
        if warp_idx == self.ncw + 1:
            if is_leader:
                acc_h = acc_producer.acquire_and_advance()
                if kt0 + kg <= ntile:
                    self._mma_loop(
                        tiled_mma, w_pipe, p_pipe, tCrA, tCrB, tCtAcc, tmem_ptr, b0, b1, kg
                    )
                elif const_expr(kg > 2):
                    if kt0 + 2 <= ntile:
                        self._mma_loop(
                            tiled_mma, w_pipe, p_pipe, tCrA, tCrB, tCtAcc, tmem_ptr, b0, b1, 2
                        )
                    else:
                        self._mma_loop(
                            tiled_mma, w_pipe, p_pipe, tCrA, tCrB, tCtAcc, tmem_ptr, b0, b1, 1
                        )
                else:
                    self._mma_loop(
                        tiled_mma, w_pipe, p_pipe, tCrA, tCrB, tCtAcc, tmem_ptr, b0, b1, 1
                    )
                acc_h.commit()
        if warp_idx < self.ncw:
            m0 = m_off + mt * self.tn + v * self.rows
            _nunit = nblk // self.us
            psa = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, pst)
            psb = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, pst)
            psb.advance()
            if const_expr(variant == V_GU):
                nq = self.nq
                n8 = N // 8
                h8 = N // 16
                bufA = _ibuf(3 * nq)
                bufB = _ibuf(3 * nq)
                _mid_gu_load(r0, r1, bufA, tidx, m0, n8, h8, u0, nq, M, self.lim, self.fill)
                if const_expr(self.gu2):
                    for u2 in cutlass.range(u0, u1, 2, unroll=1):
                        for sb in cutlass.range_constexpr(2):
                            u = u2 + sb
                            bc, bn = (bufA, bufB) if sb == 0 else (bufB, bufA)
                            _mid_gu_load(
                                r0,
                                r1,
                                bn,
                                tidx,
                                m0,
                                n8,
                                h8,
                                cutlass.min(u + 1, u1 - 1),
                                nq,
                                M,
                                self.lim,
                                self.fill,
                            )
                            p_pipe.producer_acquire(psa)
                            p_pipe.producer_acquire(psb)
                            for q in cutlass.range_constexpr(nq):
                                c = tidx + q * MID_CT
                                rr = c // 8
                                c8 = c - rr * 8
                                if const_expr((q + 1) * MID_CT <= self.lim):
                                    self._guc(bc, q, sP8, psa.index, psb.index, rr, c8)
                                else:
                                    if c < self.lim:
                                        self._guc(bc, q, sP8, psa.index, psb.index, rr, c8)
                            cute.arch.fence_proxy("async.shared", space="cta", use_intrinsic=True)
                            cute.arch.sync_warp()
                            with cute.arch.elect_one():
                                p_pipe.producer_commit(psa)
                                p_pipe.producer_commit(psb)
                            psa.advance()
                            psa.advance()
                            psb.advance()
                            psb.advance()
                ut = u0
                if const_expr(self.la2):
                    bufC = _ibuf(3 * nq)
                    _mid_gu_load(
                        r0,
                        r1,
                        bufB,
                        tidx,
                        m0,
                        n8,
                        h8,
                        cutlass.min(u0 + 1, u1 - 1),
                        nq,
                        M,
                        self.lim,
                        self.fill,
                    )
                    ut = u0 + 3 * ((u1 - u0) // 3)
                    for u3 in cutlass.range(u0, ut, 3, unroll=1):
                        for sb in cutlass.range_constexpr(3):
                            bc = bufA if sb == 0 else (bufB if sb == 1 else bufC)
                            bn = bufC if sb == 0 else (bufA if sb == 1 else bufB)
                            _mid_gu_load(
                                r0,
                                r1,
                                bn,
                                tidx,
                                m0,
                                n8,
                                h8,
                                cutlass.min(u3 + sb + 2, u1 - 1),
                                nq,
                                M,
                                self.lim,
                                self.fill,
                            )
                            p_pipe.producer_acquire(psa)
                            p_pipe.producer_acquire(psb)
                            for q in cutlass.range_constexpr(nq):
                                c = tidx + q * MID_CT
                                rr = c // 8
                                c8 = c - rr * 8
                                if const_expr((q + 1) * MID_CT <= self.lim):
                                    self._guc(bc, q, sP8, psa.index, psb.index, rr, c8)
                                else:
                                    if c < self.lim:
                                        self._guc(bc, q, sP8, psa.index, psb.index, rr, c8)
                            cute.arch.fence_proxy("async.shared", space="cta", use_intrinsic=True)
                            cute.arch.sync_warp()
                            with cute.arch.elect_one():
                                p_pipe.producer_commit(psa)
                                p_pipe.producer_commit(psb)
                            psa.advance()
                            psa.advance()
                            psb.advance()
                            psb.advance()
                for u in cutlass.range(ut, u1 if const_expr(not self.gu2) else u0, unroll=1):
                    _mid_gu_load(
                        r0,
                        r1,
                        bufB,
                        tidx,
                        m0,
                        n8,
                        h8,
                        cutlass.min(u + 1, u1 - 1),
                        nq,
                        M,
                        self.lim,
                        self.fill,
                    )
                    p_pipe.producer_acquire(psa)
                    p_pipe.producer_acquire(psb)
                    for q in cutlass.range_constexpr(nq):
                        c = tidx + q * MID_CT
                        rr = c // 8
                        c8 = c - rr * 8
                        if const_expr((q + 1) * MID_CT <= self.lim):
                            self._guc(bufA, q, sP8, psa.index, psb.index, rr, c8)
                        else:
                            if c < self.lim:
                                self._guc(bufA, q, sP8, psa.index, psb.index, rr, c8)
                    cute.arch.fence_proxy("async.shared", space="cta", use_intrinsic=True)
                    cute.arch.sync_warp()
                    with cute.arch.elect_one():
                        p_pipe.producer_commit(psa)
                        p_pipe.producer_commit(psb)
                    psa.advance()
                    psa.advance()
                    psb.advance()
                    psb.advance()
                    bufA.store(bufB.load())
                p_pipe.producer_tail(psa)
            elif const_expr(self.cast_tma):
                nq = self.nq
                for i in cutlass.range(nblk, unroll=1):
                    slot = i % rs
                    cute.arch.mbarrier_wait(raw_full + slot, i // rs & 1)
                    gx = cute.zipped_divide(sR[None, None, slot], (1, 8))
                    vals = []
                    for q in cutlass.range_constexpr(nq):
                        c = tidx + q * self.ct
                        rr = c // 8
                        vals.append(gx[None, (rr, c - rr * 8)].load())
                    p_pipe.producer_acquire(psa)
                    for q in cutlass.range_constexpr(nq):
                        c = tidx + q * self.ct
                        rr = c // 8
                        sP8[None, _p_chunk(psa.index, rr, c - rr * 8, self.rows)].store(
                            vals[q].to(BFloat16)
                        )
                    cute.arch.fence_proxy("async.shared", space="cta", use_intrinsic=True)
                    cute.arch.sync_warp()
                    with cute.arch.elect_one():
                        p_pipe.producer_commit(psa)
                        cute.arch.mbarrier_arrive(raw_empty + slot)
                    psa.advance()
                p_pipe.producer_tail(psa)
            elif const_expr(variant == V_CAST):
                nq = self.nq
                n8 = N // 8
                bufA = _rbuf(nq, Float32)
                bufB = _rbuf(nq, Float32)
                _mid_cast_load(r0, bufA, tidx, m0, n8, Int32(0), nq, self.ct)
                for i in cutlass.range(nblk, unroll=1):
                    _mid_cast_load(
                        r0, bufB, tidx, m0, n8, cutlass.min(i + 1, nblk - 1), nq, self.ct
                    )
                    p_pipe.producer_acquire(psa)
                    for q in cutlass.range_constexpr(nq):
                        c = tidx + q * self.ct
                        rr = c // 8
                        sP8[None, _p_chunk(psa.index, rr, c - rr * 8, self.rows)].store(
                            bufA[None, q].load().to(BFloat16)
                        )
                    cute.arch.fence_proxy("async.shared", space="cta", use_intrinsic=True)
                    cute.arch.sync_warp()
                    with cute.arch.elect_one():
                        p_pipe.producer_commit(psa)
                    psa.advance()
                    bufA.store(bufB.load())
                p_pipe.producer_tail(psa)
            else:
                hw = tidx // 16
                l16 = tidx % 16
                c8 = l16 % 8
                nr = self.nq
                qk16 = hq * 32
                gq = None
                gk = None
                if const_expr(self.uf == 1 and not self.rawtma):
                    gq = mGq[None, l16].load()
                    gk = mGk[None, l16].load()
                xA = _rbuf(nr, Float32)
                xB = _rbuf(nr, Float32)
                tA = _rbuf(nr, BFloat16)
                tB = _rbuf(nr, BFloat16)
                if const_expr(self.rawtma and self.hs > 1):
                    sx8 = cute.zipped_divide(
                        cute.make_tensor(
                            sRx.iterator, cute.make_layout(self.nslot * self.rrows * DH)
                        ),
                        (8,),
                    )
                    st8 = cute.zipped_divide(
                        cute.make_tensor(
                            sRt.iterator, cute.make_layout(self.nslot * self.rrows * DH)
                        ),
                        (8,),
                    )
                    hs = self.hs
                    rs = self.ct // 16
                    pv = _rbuf(nr * hs, BFloat16)
                    for us_ in cutlass.range(u0, u1, unroll=1):
                        u = (
                            _qkv_perm(us_, hq, self.ngq, self.perm, s_idx, u0)
                            if const_expr(self.perm)
                            else us_
                        )
                        for h in cutlass.range_constexpr(hs):
                            it = (us_ - u0) * hs + h
                            slot = it % self.nslot
                            cute.arch.mbarrier_wait(q_full + slot, it // self.nslot & 1)
                            _qkv_lds(
                                sx8,
                                st8,
                                xA,
                                tA,
                                u,
                                slot,
                                hw,
                                l16,
                                hq,
                                self.ngq,
                                self.rrows,
                                nr,
                                self.ct,
                            )
                            cute.arch.fence_proxy("async.shared", space="cta", use_intrinsic=True)
                            cute.arch.sync_warp()
                            with cute.arch.elect_one():
                                cute.arch.mbarrier_arrive(q_empty + slot)
                            _qkv_pv(
                                xA,
                                tA,
                                pv,
                                h * nr,
                                u,
                                hq,
                                self.ngq,
                                eps,
                                nr,
                                mGq,
                                mGk,
                                l16,
                                self.hs > 1,
                            )
                        for ph in cutlass.range_constexpr(2):
                            pstate = psa if ph == 0 else psb
                            p_pipe.producer_acquire(pstate)
                            if l16 // 8 == ph:
                                for k in cutlass.range_constexpr(nr * hs):
                                    sP8[
                                        None,
                                        _p_chunk(
                                            pstate.index,
                                            (k // nr) * self.rrows + hw + rs * (k % nr),
                                            c8,
                                            self.rows,
                                        ),
                                    ].store(pv[None, k].load())
                            cute.arch.fence_proxy("async.shared", space="cta", use_intrinsic=True)
                            cute.arch.sync_warp()
                            with cute.arch.elect_one():
                                p_pipe.producer_commit(pstate)
                        psa.advance()
                        psa.advance()
                        psb.advance()
                        psb.advance()
                elif const_expr(self.rawtma):
                    sx8 = cute.zipped_divide(
                        cute.make_tensor(
                            sRx.iterator, cute.make_layout(self.nslot * self.rows * DH)
                        ),
                        (8,),
                    )
                    st8 = cute.zipped_divide(
                        cute.make_tensor(
                            sRt.iterator, cute.make_layout(self.nslot * self.rows * DH)
                        ),
                        (8,),
                    )
                    for us_ in cutlass.range(u0, u1, unroll=1):
                        u = (
                            _qkv_perm(us_, hq, self.ngq, self.perm, s_idx, u0)
                            if const_expr(self.perm)
                            else us_
                        )
                        slot = (us_ - u0) % self.nslot
                        cute.arch.mbarrier_wait(q_full + slot, (us_ - u0) // self.nslot & 1)
                        _qkv_lds(
                            sx8, st8, xA, tA, u, slot, hw, l16, hq, self.ngq, self.rows, nr, self.ct
                        )
                        p_pipe.producer_acquire(psa)
                        cute.arch.fence_proxy("async.shared", space="cta", use_intrinsic=True)
                        cute.arch.sync_warp()
                        with cute.arch.elect_one():
                            cute.arch.mbarrier_arrive(q_empty + slot)
                        p_pipe.producer_acquire(psb)
                        _mid_qkv_conv(
                            xA,
                            tA,
                            None,
                            None,
                            sP8,
                            (psa.index + l16 // 8) % pst,
                            c8,
                            hw,
                            u,
                            hq,
                            self.ngq,
                            eps,
                            self.rows,
                            nr,
                            self.ct,
                            (mGq, mGk, l16),
                            self.sh5,
                        )
                        cute.arch.fence_proxy("async.shared", space="cta", use_intrinsic=True)
                        cute.arch.sync_warp()
                        with cute.arch.elect_one():
                            p_pipe.producer_commit(psa)
                            p_pipe.producer_commit(psb)
                        psa.advance()
                        psa.advance()
                        psb.advance()
                        psb.advance()
                if const_expr(not self.rawtma):
                    pfd = self.pfd
                    if const_expr(pfd > 0):
                        s32 = cute.make_tensor(
                            cute.recast_ptr(sB.iterator, None, dtype=Float32),
                            cute.make_layout((self.rows, DH), stride=(DH, 1)),
                        )
                        s16 = cute.make_tensor(
                            cute.recast_ptr(sB.iterator, None, dtype=BFloat16),
                            cute.make_layout((self.rows, DH), stride=(DH, 1)),
                        )
                        pg = []
                        for pa, pt, sd in (
                            (pa0, pt0, s32),
                            (pa1, pt1, s16),
                            (pa2, pt2, s16),
                            (pa3, pt3, s16),
                            (pa4, pt4, s32),
                            (pa5, pt5, s32),
                        ):
                            gt = cute.local_tile(pt, (self.rows, DH), (None, None))
                            _, tg = cpasync.tma_partition(
                                pa,
                                0,
                                cute.make_layout(1),
                                cute.group_modes(sd, 0, 2),
                                cute.group_modes(gt, 0, 2),
                            )
                            pg.append(tg)
                        rt = m0 // self.rows
                        mrt = M // self.rows
                        if warp_idx == 0:
                            with cute.arch.elect_one():
                                for pu in cutlass.range_constexpr(pfd):
                                    _qkv_prefetch(
                                        pa0,
                                        pg[0],
                                        pa1,
                                        pg[1],
                                        pa2,
                                        pg[2],
                                        pa3,
                                        pg[3],
                                        pa4,
                                        pg[4],
                                        pa5,
                                        pg[5],
                                        cutlass.min(u0 + pu, u1 - 1),
                                        rt,
                                        mrt,
                                        hq,
                                        self.ngq,
                                    )
                    ufirst = (
                        _qkv_perm(u0, hq, self.ngq, self.perm, s_idx, u0)
                        if const_expr(self.perm and self.uf == 1)
                        else u0
                    )
                    _mid_qkv_load(
                        r0,
                        r1,
                        r2,
                        r3,
                        r4,
                        r5,
                        xA,
                        tA,
                        ufirst,
                        hw,
                        l16,
                        m0,
                        M,
                        hq,
                        self.ngq,
                        qk16,
                        nr,
                        self.ct,
                        self.fill,
                        self.v8,
                    )
                    if const_expr(self.uf == 2):
                        for u2 in cutlass.range(u0, u1, 2, unroll=1):
                            for sb in cutlass.range_constexpr(2):
                                u = u2 + sb
                                xc, tcur, xn, tnx = (
                                    (xA, tA, xB, tB) if sb == 0 else (xB, tB, xA, tA)
                                )
                                if const_expr(pfd > 0):
                                    if warp_idx == 0:
                                        with cute.arch.elect_one():
                                            _qkv_prefetch(
                                                pa0,
                                                pg[0],
                                                pa1,
                                                pg[1],
                                                pa2,
                                                pg[2],
                                                pa3,
                                                pg[3],
                                                pa4,
                                                pg[4],
                                                pa5,
                                                pg[5],
                                                cutlass.min(u + pfd, u1 - 1),
                                                rt,
                                                mrt,
                                                hq,
                                                self.ngq,
                                            )
                                _mid_qkv_load(
                                    r0,
                                    r1,
                                    r2,
                                    r3,
                                    r4,
                                    r5,
                                    xn,
                                    tnx,
                                    cutlass.min(u + 1, u1 - 1),
                                    hw,
                                    l16,
                                    m0,
                                    M,
                                    hq,
                                    self.ngq,
                                    qk16,
                                    nr,
                                    self.ct,
                                    self.fill,
                                    self.v8,
                                )
                                p_pipe.producer_acquire(psa)
                                p_pipe.producer_acquire(psb)
                                _mid_qkv_conv(
                                    xc,
                                    tcur,
                                    None,
                                    None,
                                    sP8,
                                    (psa.index + l16 // 8) % pst,
                                    c8,
                                    hw,
                                    u,
                                    hq,
                                    self.ngq,
                                    eps,
                                    self.rows,
                                    nr,
                                    self.ct,
                                    (mGq, mGk, l16),
                                    self.sh5,
                                )
                                cute.arch.fence_proxy(
                                    "async.shared", space="cta", use_intrinsic=True
                                )
                                cute.arch.sync_warp()
                                with cute.arch.elect_one():
                                    p_pipe.producer_commit(psa)
                                    p_pipe.producer_commit(psb)
                                psa.advance()
                                psa.advance()
                                psb.advance()
                                psb.advance()
                    if const_expr(self.uf == 1):
                        for us_ in cutlass.range(u0, u1, unroll=1):
                            u = (
                                _qkv_perm(us_, hq, self.ngq, self.perm, s_idx, u0)
                                if const_expr(self.perm)
                                else us_
                            )
                            un = cutlass.min(us_ + 1, u1 - 1)
                            if const_expr(self.perm):
                                un = _qkv_perm(un, hq, self.ngq, self.perm, s_idx, u0)
                            if const_expr(pfd > 0):
                                if warp_idx == 0:
                                    with cute.arch.elect_one():
                                        _qkv_prefetch(
                                            pa0,
                                            pg[0],
                                            pa1,
                                            pg[1],
                                            pa2,
                                            pg[2],
                                            pa3,
                                            pg[3],
                                            pa4,
                                            pg[4],
                                            pa5,
                                            pg[5],
                                            cutlass.min(u + pfd, u1 - 1),
                                            rt,
                                            mrt,
                                            hq,
                                            self.ngq,
                                        )
                            _mid_qkv_load(
                                r0,
                                r1,
                                r2,
                                r3,
                                r4,
                                r5,
                                xB,
                                tB,
                                un,
                                hw,
                                l16,
                                m0,
                                M,
                                hq,
                                self.ngq,
                                qk16,
                                nr,
                                self.ct,
                                self.fill,
                                self.v8,
                            )
                            p_pipe.producer_acquire(psa)
                            p_pipe.producer_acquire(psb)
                            _mid_qkv_conv(
                                xA,
                                tA,
                                gq,
                                gk,
                                sP8,
                                (psa.index + l16 // 8) % pst,
                                c8,
                                hw,
                                u,
                                hq,
                                self.ngq,
                                eps,
                                self.rows,
                                nr,
                                self.ct,
                                None,
                                self.sh5,
                            )
                            cute.arch.fence_proxy("async.shared", space="cta", use_intrinsic=True)
                            cute.arch.sync_warp()
                            with cute.arch.elect_one():
                                p_pipe.producer_commit(psa)
                                p_pipe.producer_commit(psb)
                            psa.advance()
                            psa.advance()
                            psb.advance()
                            psb.advance()
                            xA.store(xB.load())
                            tA.store(tB.load())
                p_pipe.producer_tail(psa)
        tmem.relinquish_alloc_permit()
        if const_expr(self.cls > 1):
            self._cl_epilogue(
                tiled_mma,
                thr_mma,
                tCtAcc,
                tmem_ptr,
                acc_consumer,
                sA,
                cbar,
                mY32,
                warp_idx,
                tidx,
                s_idx,
                kt0,
                ntile,
                mt,
            )
        epi_ncw = self.ncw if const_expr(self.cls < 2) else 0
        if warp_idx < epi_ncw:
            acc_full = acc_consumer.wait_and_advance()
            e = tidx // BM
            lane = tidx % BM
            epi_tiler = ((BM, self.esub),)
            tmem_atom = cute.make_copy_atom(
                tcgen05.Ld32x32bOp(
                    tcgen05.Repetition.x32 if self.esub == 32 else tcgen05.Repetition.x16
                ),
                Float32,
            )
            for j in cutlass.range_constexpr(kg):
                tAcc = cute.make_tensor(tmem_ptr + j * self.accs, tCtAcc.layout)
                tAcc_epi = cute.zipped_divide(tAcc, epi_tiler)
                tmem_copy = tcgen05.make_tmem_copy(tmem_atom, tAcc_epi[None, 0])
                thr_copy = tmem_copy.get_slice(lane)
                tTtC = thr_copy.partition_S(tAcc_epi)
                nsub = cute.size(tTtC, mode=[2])
                live = kt0 + j < ntile
                if live:
                    if const_expr(self.kind == 0):
                        mOut = mY32
                        if const_expr(self.split and self.cls < 2):
                            mOut = mY32[None, None, s_idx]
                        tTgC = _epi_dst(
                            thr_mma, thr_copy, mOut, self.mma_tiler, (kt0 + j, mt), epi_tiler
                        )
                        tTrC = cute.make_rmem_tensor(tTgC[None, None, 0].shape, Float32)
                        for i in cutlass.range_constexpr(nsub):
                            if const_expr(not self.fill or self.split):
                                if (j * nsub + i) // (kg * nsub // (self.ncw // 4)) == e:
                                    cute.copy(tmem_copy, tTtC[None, None, i], tTrC)
                                    cute.autovec_copy(tTrC, tTgC[None, None, i])
                            else:
                                if (j * nsub + i) % (self.ncw // 4) == e:
                                    if mt * self.tn + i * self.esub < cute.size(mOut, mode=[1]):
                                        cute.copy(tmem_copy, tTtC[None, None, i], tTrC)
                                        cute.autovec_copy(tTrC, tTgC[None, None, i])
                    elif const_expr(self.kind == 1):
                        tTgC = _epi_dst(
                            thr_mma, thr_copy, mY16, self.mma_tiler, (kt0 + j, mt), epi_tiler
                        )
                        tTrC = cute.make_rmem_tensor(tTgC[None, None, 0].shape, Float32)
                        tTrH = cute.make_rmem_tensor(tTgC[None, None, 0].shape, BFloat16)
                        for i in cutlass.range_constexpr(nsub):
                            if (j * nsub + i) // (kg * nsub // (self.ncw // 4)) == e:
                                cute.copy(tmem_copy, tTtC[None, None, i], tTrC)
                                tTrH.store(tTrC.load().to(BFloat16))
                                cute.autovec_copy(tTrH, tTgC[None, None, i])
                    elif const_expr(self.cat):
                        t = kt0 + j
                        if t < cg_split:
                            tTgC = _epi_dst(
                                thr_mma, thr_copy, mY16, self.mma_tiler, (t, mt), epi_tiler
                            )
                            tTrC = cute.make_rmem_tensor(tTgC[None, None, 0].shape, Float32)
                            tTrH = cute.make_rmem_tensor(tTgC[None, None, 0].shape, BFloat16)
                            for i in cutlass.range_constexpr(nsub):
                                if (j * nsub + i) // (kg * nsub // (self.ncw // 4)) == e:
                                    cute.copy(tmem_copy, tTtC[None, None, i], tTrC)
                                    tTrH.store(tTrC.load().to(BFloat16))
                                    cute.autovec_copy(tTrH, tTgC[None, None, i])
                        else:
                            tTgD = _epi_dst(
                                thr_mma,
                                thr_copy,
                                mY32,
                                self.mma_tiler,
                                (t - cg_split, mt),
                                epi_tiler,
                            )
                            tTrD = cute.make_rmem_tensor(tTgD[None, None, 0].shape, Float32)
                            row_ok = (t - cg_split) * 2 * BM + v * BM + lane < K2
                            for i in cutlass.range_constexpr(nsub):
                                if (j * nsub + i) // (kg * nsub // (self.ncw // 4)) == e:
                                    cute.copy(tmem_copy, tTtC[None, None, i], tTrD)
                                    if row_ok:
                                        cute.autovec_copy(tTrD, tTgD[None, None, i])
                    elif is1:
                        tTgC = _epi_dst(
                            thr_mma, thr_copy, mY16, self.mma_tiler, (kt0 + j, mt), epi_tiler
                        )
                        tTrC = cute.make_rmem_tensor(tTgC[None, None, 0].shape, Float32)
                        tTrH = cute.make_rmem_tensor(tTgC[None, None, 0].shape, BFloat16)
                        for i in cutlass.range_constexpr(nsub):
                            if (j * nsub + i) // (kg * nsub // (self.ncw // 4)) == e:
                                cute.copy(tmem_copy, tTtC[None, None, i], tTrC)
                                tTrH.store(tTrC.load().to(BFloat16))
                                cute.autovec_copy(tTrH, tTgC[None, None, i])
                    else:
                        tTgD = _epi_dst(
                            thr_mma, thr_copy, mY32, self.mma_tiler, (kt0 + j, mt), epi_tiler
                        )
                        tTrD = cute.make_rmem_tensor(tTgD[None, None, 0].shape, Float32)
                        row_ok = (kt0 + j) * 2 * BM + v * BM + lane < K2
                        for i in cutlass.range_constexpr(nsub):
                            if (j * nsub + i) // (kg * nsub // (self.ncw // 4)) == e:
                                cute.copy(tmem_copy, tTtC[None, None, i], tTrD)
                                if row_ok:
                                    cute.autovec_copy(tTrD, tTgD[None, None, i])
            with cute.arch.elect_one():
                acc_full.release()
        pipeline.sync(barrier_id=1)
        tmem.free(tmem_ptr)


def _rbuf(n, dtype):
    if const_expr(dtype == BFloat16):
        return cute.zipped_divide(
            cute.recast_tensor(cute.make_rmem_tensor((4 * n,), Int32), BFloat16), (8,)
        )
    return cute.zipped_divide(cute.make_rmem_tensor((8 * n,), dtype), (8,))


def _ibuf(n):
    return cute.zipped_divide(cute.make_rmem_tensor((4 * n,), Int32), (4,))


def _flat4i(t):
    p = cute.recast_ptr(t.iterator, dtype=Int32)
    return cute.zipped_divide(cute.make_tensor(p, cute.make_layout(cute.size(t) // 2)), (4,))


@cute.jit
def _mid_cast_load(r0, buf, tidx, m0, n8, blk, nq: cutlass.Constexpr, ct: cutlass.Constexpr):
    for q in cutlass.range_constexpr(nq):
        c = tidx + q * ct
        rr = c // 8
        buf[None, q].store(r0[None, (m0 + rr) * n8 + blk * 8 + (c - rr * 8)].load())


@cute.jit
def _bf16x8_f32(iv):
    w = cute.make_fragment_like(cute.recast_tensor(iv, BFloat16), Int32)
    for i in cutlass.range_constexpr(4):
        v = iv[i]
        w[2 * i] = v << 16
        w[2 * i + 1] = v & Int32(-65536)
    return cute.recast_tensor(w, Float32).load()


@cute.jit
def _gu_chunk(
    bufA,
    q: cutlass.Constexpr,
    sP8,
    ia,
    ib,
    rr,
    c8,
    rows: cutlass.Constexpr,
    tanh_sig: cutlass.Constexpr,
):
    g = _bf16x8_f32(bufA[None, 3 * q])
    uu = _bf16x8_f32(bufA[None, 3 * q + 1])
    t = _bf16x8_f32(bufA[None, 3 * q + 2])
    sf = cute.make_fragment_like(cute.recast_tensor(bufA[None, 0], BFloat16), Float32)
    if const_expr(tanh_sig):
        sf.store(cute.tanh(g * Float32(0.5), fastmath=True) * Float32(0.5) + Float32(0.5))
    else:
        sf.store(1.0 + cute.math.exp2(g * Float32(-1.4426950408889634), fastmath=True))
        for k8 in cutlass.range_constexpr(8):
            sf[k8] = cute.arch.rcp_approx(sf[k8])
    sg = sf.load()
    gs = g * sg
    dg = (t * uu) * ((gs - gs * sg) + sg)
    du = t * gs
    sP8[None, _p_chunk(ia, rr, c8, rows)].store(dg.to(BFloat16))
    sP8[None, _p_chunk(ib, rr, c8, rows)].store(du.to(BFloat16))


@cute.jit
def _gu_chunk_pk(bufA, q: cutlass.Constexpr, sP8, ia, ib, rr, c8, rows: cutlass.Constexpr):
    g = _bf16x8_f32(bufA[None, 3 * q])
    uu = _bf16x8_f32(bufA[None, 3 * q + 1])
    t = _bf16x8_f32(bufA[None, 3 * q + 2])
    th = cute.tanh(g * Float32(0.5), fastmath=True)
    df = cute.make_fragment_like(cute.recast_tensor(bufA[None, 0], BFloat16), Float32)
    uf = cute.make_fragment_like(cute.recast_tensor(bufA[None, 0], BFloat16), Float32)
    h = (Float32(0.5), Float32(0.5))
    for i in cutlass.range_constexpr(4):
        gp = (g[2 * i], g[2 * i + 1])
        tp = (th[2 * i], th[2 * i + 1])
        sg = cute.arch.fma_packed_f32x2(tp, h, h)
        oms = cute.arch.fma_packed_f32x2(tp, (Float32(-0.5), Float32(-0.5)), h)
        a = cute.arch.mul_packed_f32x2((t[2 * i], t[2 * i + 1]), sg)
        du = cute.arch.mul_packed_f32x2(a, gp)
        y = cute.arch.mul_packed_f32x2(gp, oms)
        z = cute.arch.fma_packed_f32x2(a, y, a)
        dg = cute.arch.mul_packed_f32x2(z, (uu[2 * i], uu[2 * i + 1]))
        df[2 * i] = dg[0]
        df[2 * i + 1] = dg[1]
        uf[2 * i] = du[0]
        uf[2 * i + 1] = du[1]
    sP8[None, _p_chunk(ia, rr, c8, rows)].store(df.load().to(BFloat16))
    sP8[None, _p_chunk(ib, rr, c8, rows)].store(uf.load().to(BFloat16))


@cute.jit
def _mid_gu_load(
    r0,
    r1,
    buf,
    tidx,
    m0,
    n8,
    h8,
    u,
    nq: cutlass.Constexpr,
    M,
    lim: cutlass.Constexpr,
    fill: cutlass.Constexpr,
):
    jb = u // 2
    hh = u - 2 * jb
    gc = 32 * jb + 8 * hh
    tc = 16 * jb + 8 * hh
    for q in cutlass.range_constexpr(nq):
        c = tidx + q * MID_CT
        if const_expr((q + 1) * MID_CT <= lim):
            rr = c // 8
            c8 = c - rr * 8
            m = m0 + rr
            if const_expr(fill):
                m = cutlass.min(m, M - 1)
            buf[None, 3 * q].store(r0[None, m * n8 + gc + c8].load())
            buf[None, 3 * q + 1].store(r0[None, m * n8 + gc + 16 + c8].load())
            buf[None, 3 * q + 2].store(r1[None, m * h8 + tc + c8].load())
        else:
            if c < lim:
                rr = c // 8
                c8 = c - rr * 8
                m = m0 + rr
                if const_expr(fill):
                    m = cutlass.min(m, M - 1)
                buf[None, 3 * q].store(r0[None, m * n8 + gc + c8].load())
                buf[None, 3 * q + 1].store(r0[None, m * n8 + gc + 16 + c8].load())
                buf[None, 3 * q + 2].store(r1[None, m * h8 + tc + c8].load())


@cute.jit
def _ld8(src, dst, v8: cutlass.Constexpr):
    if const_expr(v8):
        cute.copy(
            cute.make_copy_atom(cute.nvgpu.CopyG2ROp(), Float32, num_bits_per_copy=256), src, dst
        )
    else:
        dst.store(src.load())


@cute.jit
def _qrow(m, M, fill: cutlass.Constexpr):
    if const_expr(fill):
        m = cutlass.min(m, M - 1)
    return m


@cute.jit
def _mid_qkv_load(
    r0,
    r1,
    r2,
    r3,
    r4,
    r5,
    xb,
    tb,
    u,
    hw,
    l16,
    m0,
    M,
    hq,
    nq: cutlass.Constexpr,
    qk16,
    nr: cutlass.Constexpr,
    ct: cutlass.Constexpr = MID_CT,
    fill: cutlass.Constexpr = False,
    v8: cutlass.Constexpr = False,
):
    if u < hq:
        for i in cutlass.range_constexpr(nr):
            m = _qrow(m0 + hw + ct // 16 * i, M, fill)
            _ld8(r0[None, m * qk16 + u * 16 + l16], xb[None, i], v8)
            tb[None, i].store(r1[None, (u * M + m) * 16 + l16].load())
    elif u < hq + nq:
        for i in cutlass.range_constexpr(nr):
            m = _qrow(m0 + hw + ct // 16 * i, M, fill)
            _ld8(r4[None, m * (nq * 16) + (u - hq) * 16 + l16], xb[None, i], v8)
    elif u < 2 * hq + nq:
        hk = u - hq - nq
        for i in cutlass.range_constexpr(nr):
            m = _qrow(m0 + hw + ct // 16 * i, M, fill)
            _ld8(r0[None, m * qk16 + (hq + hk) * 16 + l16], xb[None, i], v8)
            tb[None, i].store(r2[None, (hk * M + m) * 16 + l16].load())
    elif u < 3 * hq + nq:
        hv = u - 2 * hq - nq
        for i in cutlass.range_constexpr(nr):
            m = _qrow(m0 + hw + ct // 16 * i, M, fill)
            tb[None, i].store(r3[None, (hv * M + m) * 16 + l16].load())
    else:
        for i in cutlass.range_constexpr(nr):
            m = _qrow(m0 + hw + ct // 16 * i, M, fill)
            _ld8(r5[None, m * (nq * 16) + (u - 3 * hq - nq) * 16 + l16], xb[None, i], v8)


@cute.jit
def _qkv_perm_simple(s, hq, nq: cutlass.Constexpr):
    u = s
    if s < 3 * hq:
        h = s // 3
        r = s - 3 * h
        u = h
        if r == 1:
            u = hq + nq + h
        elif r == 2:
            u = 2 * hq + nq + h
    else:
        g = s - 3 * hq
        u = hq + g
        if g >= nq:
            u = 3 * hq + g
    return u


@cute.jit
def _qkv_perm_balanced(s, hq, nq: cutlass.Constexpr, nspl: cutlass.Constexpr, group, u0):
    hp = hq // nspl
    gp = (2 * nq) // nspl
    p = s - u0
    u = Int32(0)
    if p < 3 * hp:
        h = group * hp + p // 3
        r = p % 3
        u = 2 * hq + nq + h
        if r == 1:
            u = h
        elif r == 2:
            u = hq + nq + h
    else:
        g = group * gp + p - 3 * hp
        u = hq + g
        if g >= nq:
            u = 3 * hq + g
    return u


@cute.jit
def _qkv_perm(s, hq, nq: cutlass.Constexpr, perm: cutlass.Constexpr, group, u0):
    if const_expr(perm >= 10):
        return _qkv_perm_balanced(s, hq, nq, perm - 10, group, u0)
    return _qkv_perm_simple(s, hq, nq)


@cute.jit
def _qkv_prefetch(
    pa0,
    pg0,
    pa1,
    pg1,
    pa2,
    pg2,
    pa3,
    pg3,
    pa4,
    pg4,
    pa5,
    pg5,
    u,
    rt,
    mrt,
    hq,
    nq: cutlass.Constexpr,
):
    if u < hq:
        cute.prefetch(pa0, pg0[None, rt, u])
        cute.prefetch(pa1, pg1[None, u * mrt + rt, 0])
    elif u < hq + nq:
        cute.prefetch(pa4, pg4[None, rt, u - hq])
    elif u < 2 * hq + nq:
        hk = u - hq - nq
        cute.prefetch(pa0, pg0[None, rt, hq + hk])
        cute.prefetch(pa2, pg2[None, hk * mrt + rt, 0])
    elif u < 3 * hq + nq:
        cute.prefetch(pa3, pg3[None, (u - 2 * hq - nq) * mrt + rt, 0])
    else:
        cute.prefetch(pa5, pg5[None, rt, u - 3 * hq - nq])


@cute.jit
def _tma_rows(pa, pt, sd, r, ct, slot, rows: cutlass.Constexpr, bar):
    gt = cute.local_tile(cute.domain_offset((r, 0), pt), (rows, DH), (0, None))
    ts, tg = cpasync.tma_partition(
        pa, 0, cute.make_layout(1), cute.group_modes(sd, 0, 2), cute.group_modes(gt, 0, 2)
    )
    cute.copy(pa, tg[None, ct], ts[None, slot], tma_bar_ptr=bar)


@cute.jit
def _qkv_lds(
    sx8,
    st8,
    xb,
    tb,
    u,
    slot,
    hw,
    l16,
    hq,
    nq: cutlass.Constexpr,
    rows: cutlass.Constexpr,
    nr: cutlass.Constexpr,
    ct: cutlass.Constexpr,
):
    o = slot * rows * 16
    rs = ct // 16
    if u < 2 * hq + nq or u >= 3 * hq + nq:
        for i in cutlass.range_constexpr(nr):
            xb[None, i].store(sx8[None, o + (hw + rs * i) * 16 + l16].load())
    if u < hq or (u >= hq + nq and u < 3 * hq + nq):
        for i in cutlass.range_constexpr(nr):
            tb[None, i].store(st8[None, o + (hw + rs * i) * 16 + l16].load())


@cute.jit
def _norm_rows(
    xb,
    tb,
    g,
    sP8,
    slot,
    c8,
    hw,
    eps,
    rows: cutlass.Constexpr,
    nr: cutlass.Constexpr,
    rs: cutlass.Constexpr,
):
    for i in cutlass.range_constexpr(nr):
        p = _norm8(xb[None, i].load(), tb[None, i].load().to(Float32), g, eps)
        sP8[None, _p_chunk(slot, hw + rs * i, c8, rows)].store(p.to(BFloat16))


@cute.jit
def _mid_qkv_conv(
    xb,
    tb,
    gq,
    gk,
    sP8,
    slot,
    c8,
    hw,
    u,
    hq,
    nq: cutlass.Constexpr,
    eps,
    rows: cutlass.Constexpr,
    nr: cutlass.Constexpr,
    ct: cutlass.Constexpr = MID_CT,
    mg=None,
    sh5: cutlass.Constexpr = False,
):
    rs = ct // 16
    if u < hq:
        gg = mg[0][None, mg[2]].load() if const_expr(mg is not None) else gq
        if const_expr(sh5):
            for i in cutlass.range_constexpr(nr):
                p = _norm8_sh5(xb[None, i].load(), tb[None, i].load().to(Float32), gg, eps)
                sP8[None, _p_chunk(slot, hw + rs * i, c8, rows)].store(p.to(BFloat16))
        else:
            _norm_rows(xb, tb, gg, sP8, slot, c8, hw, eps, rows, nr, rs)
    elif u < hq + nq:
        for i in cutlass.range_constexpr(nr):
            sP8[None, _p_chunk(slot, hw + rs * i, c8, rows)].store(xb[None, i].load().to(BFloat16))
    elif u < 2 * hq + nq:
        gg = mg[1][None, mg[2]].load() if const_expr(mg is not None) else gk
        if const_expr(sh5):
            for i in cutlass.range_constexpr(nr):
                p = _norm8_sh5(xb[None, i].load(), tb[None, i].load().to(Float32), gg, eps)
                sP8[None, _p_chunk(slot, hw + rs * i, c8, rows)].store(p.to(BFloat16))
        else:
            _norm_rows(xb, tb, gg, sP8, slot, c8, hw, eps, rows, nr, rs)
    elif u < 3 * hq + nq:
        for i in cutlass.range_constexpr(nr):
            sP8[None, _p_chunk(slot, hw + rs * i, c8, rows)].store(tb[None, i].load())
    else:
        for i in cutlass.range_constexpr(nr):
            sP8[None, _p_chunk(slot, hw + rs * i, c8, rows)].store(xb[None, i].load().to(BFloat16))


@cute.jit
def _qkv_pv(
    xb,
    tb,
    pv,
    k0,
    u,
    hq,
    nq: cutlass.Constexpr,
    eps,
    nr: cutlass.Constexpr,
    mGq,
    mGk,
    l16,
    sh5: cutlass.Constexpr,
):
    if u < hq:
        g = mGq[None, l16].load()
        for i in cutlass.range_constexpr(nr):
            if const_expr(sh5):
                pv[None, k0 + i].store(
                    _norm8_sh5(xb[None, i].load(), tb[None, i].load().to(Float32), g, eps).to(
                        BFloat16
                    )
                )
            else:
                pv[None, k0 + i].store(
                    _norm8(xb[None, i].load(), tb[None, i].load().to(Float32), g, eps).to(BFloat16)
                )
    elif u < hq + nq:
        for i in cutlass.range_constexpr(nr):
            pv[None, k0 + i].store(xb[None, i].load().to(BFloat16))
    elif u < 2 * hq + nq:
        g = mGk[None, l16].load()
        for i in cutlass.range_constexpr(nr):
            if const_expr(sh5):
                pv[None, k0 + i].store(
                    _norm8_sh5(xb[None, i].load(), tb[None, i].load().to(Float32), g, eps).to(
                        BFloat16
                    )
                )
            else:
                pv[None, k0 + i].store(
                    _norm8(xb[None, i].load(), tb[None, i].load().to(Float32), g, eps).to(BFloat16)
                )
    elif u < 3 * hq + nq:
        for i in cutlass.range_constexpr(nr):
            pv[None, k0 + i].store(tb[None, i].load())
    else:
        for i in cutlass.range_constexpr(nr):
            pv[None, k0 + i].store(xb[None, i].load().to(BFloat16))


class _MidQkv:
    def __init__(
        self,
        kg,
        mc=1,
        tn=MID_TN_V[0],
        split=False,
        odd=False,
        uf=1,
        pfd=0,
        ncw=MID_NCW,
        pst=0,
        rawtma=False,
        perm=False,
        cls=0,
        sh5=False,
        v8=False,
        gw=0,
    ):
        self.kg = kg
        self.split = split
        self.cls = cls
        self.eng = _Mid(
            V_QKV,
            kg,
            0,
            tn,
            mc,
            ncw=ncw,
            split=split,
            odd=odd,
            uf=uf,
            pfd=pfd,
            pst=pst,
            rawtma=rawtma,
            perm=perm,
            cls=cls,
            sh5=sh5,
            v8=v8,
            gw=gw,
        )

    @cute.jit
    def __call__(
        self,
        dq,
        dk,
        dv,
        dgq,
        dgk,
        qk,
        g_q,
        g_k,
        w,
        ws,
        y32,
        hq: Int32,
        eps: Float32,
        stream,
        m_off: Int32,
        ml: Int32,
    ):
        """Rows [m_off, m_off + ml) of the qkv backward; y32 / ws are those rows only."""
        M = qk.shape[0]
        N = w.shape[0]
        K = w.shape[1]
        mA = _wview(w)
        nt = (K + 2 * BM - 1) // (2 * BM)
        ncg = (nt + self.kg - 1) // self.kg
        ins = (_flat8(qk), _flat8(dq), _flat8(dk), _flat8(dv), _flat8(dgq), _flat8(dgk))
        pf = (qk, dq, dk, dv, dgq, dgk)
        if const_expr(self.cls > 1):
            self.eng.launch(
                mA,
                mA,
                ncg,
                ins,
                _wview(y32),
                _wview(y32),
                ncg,
                M,
                N,
                K,
                K,
                hq,
                eps,
                _flat8(g_q),
                _flat8(g_k),
                stream,
                self.cls,
                pf,
                m_off,
                ml,
            )
        elif const_expr(self.split):
            self.eng.launch(
                mA,
                mA,
                ncg,
                ins,
                _wsview(ws),
                _wsview(ws),
                ncg,
                M,
                N,
                K,
                K,
                hq,
                eps,
                _flat8(g_q),
                _flat8(g_k),
                stream,
                ws.shape[0],
                pf,
                m_off,
                ml,
            )
            _launch_reduce(ws, y32, y32, ml, K // 4, Int32(0), 0, stream)
        else:
            self.eng.launch(
                mA,
                mA,
                ncg,
                ins,
                _wview(y32),
                _wview(y32),
                ncg,
                M,
                N,
                K,
                K,
                hq,
                eps,
                _flat8(g_q),
                _flat8(g_k),
                stream,
                1,
                pf,
                m_off,
                ml,
            )


class _MidGU:
    def __init__(
        self,
        kg,
        mc=1,
        tn=MID_TN_V[2],
        split=False,
        pst=0,
        tanh_sig=False,
        cls=0,
        gu2=False,
        regpad=False,
        pk=False,
        la2=False,
    ):
        self.kg = kg
        self.split = split
        self.cls = cls
        self.eng = _Mid(
            V_GU,
            kg,
            0,
            tn,
            mc,
            split=split,
            pst=pst,
            tanh_sig=tanh_sig,
            cls=cls,
            gu2=gu2,
            regpad=regpad,
            pk=pk,
            la2=la2,
        )

    @cute.jit
    def __call__(self, dh, gu, w, ws, y32, g_dummy, stream, m_off: Int32, ml: Int32):
        """Rows [m_off, m_off + ml) of the gate_up backward; y32 / ws are those rows only."""
        M = gu.shape[0]
        N = w.shape[0]
        K = w.shape[1]
        mA = _wview(w)
        nt = (K + 2 * BM - 1) // (2 * BM)
        ncg = (nt + self.kg - 1) // self.kg
        ins = (_flat4i(gu), _flat4i(dh))
        if const_expr(self.cls > 1):
            self.eng.launch(
                mA,
                mA,
                ncg,
                ins,
                _wview(y32),
                _wview(y32),
                ncg,
                M,
                N,
                K,
                K,
                Int32(0),
                Float32(0.0),
                _flat8(g_dummy),
                _flat8(g_dummy),
                stream,
                self.cls,
                None,
                m_off,
                ml,
            )
        elif const_expr(self.split):
            self.eng.launch(
                mA,
                mA,
                ncg,
                ins,
                _wsview(ws),
                _wsview(ws),
                ncg,
                M,
                N,
                K,
                K,
                Int32(0),
                Float32(0.0),
                _flat8(g_dummy),
                _flat8(g_dummy),
                stream,
                ws.shape[0],
                None,
                m_off,
                ml,
            )
            _launch_reduce(ws, y32, y32, ml, K // 4, Int32(0), 0, stream)
        else:
            self.eng.launch(
                mA,
                mA,
                ncg,
                ins,
                _wview(y32),
                _wview(y32),
                ncg,
                M,
                N,
                K,
                K,
                Int32(0),
                Float32(0.0),
                _flat8(g_dummy),
                _flat8(g_dummy),
                stream,
                1,
                None,
                m_off,
                ml,
            )


def run_qkv_gen(
    dq,
    dk,
    dv,
    dgq,
    dgk,
    qk,
    w,
    g_q,
    g_k,
    hq,
    eps,
    dx,
    kg,
    mc,
    tn,
    splits,
    odd,
    uf=1,
    pfd=0,
    ncw=MID_NCW,
    pst=0,
    rawtma=False,
    perm=False,
    cls=0,
    sh5=False,
    m_off=0,
    ml=None,
):
    """Fused qkv backward of rows [m_off, m_off + ml) (default: all rows), kg 256-column tiles per pair."""
    h = int(hq)
    m = qk.shape[0]
    n, k = w.shape
    if ml is None:
        ml = m - m_off
    v8 = V8_QKV and not rawtma and _a32(dgq, dgk, qk)
    f32x = _f32a if v8 else _f32
    gw = dgq.shape[1]
    fn = _get(
        ("genQkv", kg, mc, tn, splits > 1, odd, uf, pfd, ncw, pst, rawtma, perm, cls, sh5, v8, gw),
        lambda: cute.compile(
            _MidQkv(kg, mc, tn, splits > 1, odd, uf, pfd, ncw, pst, rawtma, perm, cls, sh5, v8, gw),
            _f16(),
            _f16(),
            _f16(),
            f32x(),
            f32x(),
            f32x(),
            _gain(),
            _gain(),
            _f16(),
            _f32(3),
            _f32(),
            Int32(24),
            Float32(1e-6),
            _stream(),
            Int32(0),
            Int32(1),
            options="--enable-tvm-ffi",
        ),
    )
    if splits > 1 and not cls:
        ws = torch.empty((splits, ml, k), dtype=torch.float32, device=w.device)
    else:
        ws = torch.empty((1, 1, 4), dtype=torch.float32, device=w.device)
    fn(
        dq.reshape(h * m, DH),
        dk.reshape(h * m, DH),
        dv.reshape(h * m, DH),
        dgq,
        dgk,
        qk,
        g_q,
        g_k,
        w,
        ws,
        dx[m_off : m_off + ml],
        h,
        float(eps),
        m_off,
        ml,
    )


def run_qkv_ht(dq, dk, dv, dgq, dgk, qk, w, g_q, g_k, hq, eps, dx, head, tail, waves=1):
    """Full waves of direct pair tiles, then a split tail; waves=0 takes every full wave that fits."""
    m = qk.shape[0]
    mw = (torch.cuda.get_device_properties(dx.device).multi_processor_count // 2) * head[2]
    if waves == 0:
        waves = max(1, m // mw)
    mh = waves * mw
    if mh >= m:
        run_qkv_gen(dq, dk, dv, dgq, dgk, qk, w, g_q, g_k, hq, eps, dx, *head)
        return
    run_qkv_gen(dq, dk, dv, dgq, dgk, qk, w, g_q, g_k, hq, eps, dx, *head, m_off=0, ml=mh)
    run_qkv_gen(dq, dk, dv, dgq, dgk, qk, w, g_q, g_k, hq, eps, dx, *tail, m_off=mh, ml=m - mh)


GATE_KNOBS = {(4096, 16384): (False, True, False)}
GATE_PK = True


def run_gate_direct(dh, gu, w, dx):
    m, _ = gu.shape
    _, k = w.shape
    kg = 1 if k == 512 and m == 8192 else 2
    mc = 2 if k == 2048 and m in (4096, 8192, 12288, 16384) else 1
    tanh_sig = k in (512, 2048, 4096)
    gu2, regpad, pk = GATE_KNOBS.get((k, m), (False, False, GATE_PK))
    fn = _get(
        ("directGate", kg, mc, tanh_sig, gu2, regpad, pk),
        lambda: cute.compile(
            _MidGU(kg, mc, 256, False, tanh_sig=tanh_sig, gu2=gu2, regpad=regpad, pk=pk),
            _f16(),
            _f16(),
            _f16(),
            _f32(3),
            _f32(),
            _gain(),
            _stream(),
            Int32(0),
            Int32(1),
            options="--enable-tvm-ffi",
        ),
    )
    ws = torch.empty((1, 1, 4), dtype=torch.float32, device=dh.device)
    fn(dh, gu, w, ws, dx, _fdummy(dh.device), 0, dh.shape[0])


MID_CAST_RS = 2
_compiled = {}


def _fake(dtype, ndim, div):
    shape = tuple(cute.sym_int() for _ in range(ndim))
    stride = tuple(cute.sym_int64(divisibility=div) for _ in range(ndim - 1)) + (1,)
    return cute.runtime.make_fake_tensor(dtype, shape, stride=stride, assumed_align=16)


def _f16(ndim=2):
    return _fake(BFloat16, ndim, 8)


def _f32(ndim=2):
    return _fake(Float32, ndim, 4)


def _f32a(ndim=2):
    shape = tuple(cute.sym_int() for _ in range(ndim))
    stride = tuple(cute.sym_int64(divisibility=8) for _ in range(ndim - 1)) + (1,)
    return cute.runtime.make_fake_tensor(Float32, shape, stride=stride, assumed_align=32)


def _a32(*ts):
    return all(t.data_ptr() % 32 == 0 and t.stride(0) % 8 == 0 for t in ts)


V8_QKV = True


def _gain():
    return cute.runtime.make_fake_tensor(Float32, (DH,), stride=(1,), assumed_align=16)


def _stream():
    return cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)


def _get(key, builder):
    fn = _compiled.get(key)
    if fn is None:
        fn = builder()
        _compiled[key] = fn
    return fn


def _fdummy(dev):
    return torch.empty((DH,), dtype=torch.float32, device=dev)
