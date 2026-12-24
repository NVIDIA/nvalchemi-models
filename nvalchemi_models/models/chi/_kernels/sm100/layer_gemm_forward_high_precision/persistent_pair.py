# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""three_term GEMM phases, PERSISTENT 2-CTA engine: CTA pairs (cluster 2) issue cta_group::2 tcgen05 MMAs on 256 x 256 pair tiles with the epilogue overlapped on the next tile's mainloop."""

import cutlass
import cutlass.cute as cute
import cutlass.utils.blackwell_helpers as sm100_utils
import layer_fwd_three_term_persistent as _p
import stream_k_fixup as _skfix
import torch
import wide_tile as _x3w
from cutlass.cute.nvgpu import OperandMajorMode, cpasync, tcgen05
from cutlass.cute.runtime import make_fake_stream, make_fake_tensor
from three_term_split import gate_blocks, split_row_p2, zero_dead_rows


@cute.jit
def _mwait(ptr, phase):
    while not cute.arch.mbarrier_try_wait(ptr, phase):
        pass


F32 = cutlass.Float32
BF16 = cutlass.BFloat16
I32 = cutlass.Int32
U32 = cutlass.Uint32

DH = 128
KW = 64
GM = 8
BN = 256
CH = 8
NCW = 8
NSPL = 4
WARP_W = 12
WARP_MMA = 13
WARP_A = 14
WARP_Z = 15
NTHR = 32 * 16
KA = 32
A_ST = 128 * KA * 4
W_HB = 64 * KW * 2
W_ST = 2 * W_HB
BOX = 32 * 32 * 4
A_COL = 256
PARK_COL = 448
TERMS = (2, 1, 0)
MOVE_LO = 1
REG_ACC = 184
REG_SPL = 88
REG_OTHER = 56
REG_SPL_FUSE = 96
REG_OTHER_FUSE = 48


@cute.jit
def _store_box4(
    v32: cute.Tensor,
    cnt: cute.Tensor,
    stgh,
    lane,
    q,
    half,
    tma: cute.CopyAtom,
    mT: cute.Tensor,
    c0: I32,
    st_layout: cute.ComposedLayout,
    mt,
    cb,
    Mrows,
    NSTG: cutlass.Constexpr,
):
    """The four accumulator warps of a TMEM half stage their 32-row slices (warp q: rows 32 q ..) of one 128 x 32 output box and warp 0 of the half TMA-stores it (one bulk store per 128 rows instead of four)."""
    b = cnt[0] % NSTG
    sb_addr = stgh + b * (4 * BOX)
    for j in cutlass.range_constexpr(8):
        lp = cute.make_ptr(
            F32,
            sb_addr + q * BOX + lane * 128 + (((lane % 8) ^ j) * 16),
            cute.AddressSpace.smem,
            assumed_align=16,
        )
        cute.autovec_copy(
            cute.local_tile(v32, (4,), (j,)), cute.make_tensor(lp, cute.make_layout(4))
        )
    cute.arch.fence_view_async_shared()
    if q == 0:
        if cnt[0] >= NSTG - 1:
            cute.arch.cp_async_bulk_wait_group(NSTG - 2, read=True)
    cute.arch.barrier(barrier_id=2 + half, number_of_threads=128)
    if q == 0:
        if mt * 128 < Mrows:
            if cb >= c0:
                sb = cute.make_tensor(
                    cute.recast_ptr(
                        cute.make_ptr(
                            cutlass.Uint8, sb_addr, cute.AddressSpace.smem, assumed_align=1024
                        ),
                        st_layout.inner,
                        dtype=F32,
                    ),
                    st_layout.outer,
                )
                gT = cute.local_tile(mT, (128, 32), (mt, cb - c0))
                ts, tg = cpasync.tma_partition(
                    tma,
                    0,
                    cute.make_layout(1),
                    cute.group_modes(sb, 0, 2),
                    cute.group_modes(gT, 0, 2),
                )
                cute.copy(tma, ts, tg)
            cute.arch.cp_async_bulk_commit_group()
    cnt[0] = cnt[0] + 1


@cute.jit
def _epi_ws(
    racc: cute.Tensor,
    v32: cute.Tensor,
    cnt: cute.Tensor,
    stgh,
    lane,
    q,
    half,
    rt,
    tma: cute.CopyAtom,
    mT: cute.Tensor,
    st_layout: cute.ComposedLayout,
    NSTG: cutlass.Constexpr,
):
    """Stream-K piece epilogue: this half's raw fp32 accumulator (TMEM-half column order, four 128 x 32 boxes) to rows 128 rt .. of the piece workspace, columns 128 half .."""
    for c in cutlass.range_constexpr(4):
        for i in cutlass.range_constexpr(32):
            v32[i] = racc[i % 16, 2 * c + i // 16]
        _store_box4(
            v32,
            cnt,
            stgh,
            lane,
            q,
            half,
            tma,
            mT,
            I32(0),
            st_layout,
            rt,
            half * 4 + c,
            (rt + 1) * 128,
            NSTG,
        )


@cute.jit
def _park_box(
    v32: cute.Tensor,
    pk: cute.Tensor,
    pk4: cute.Tensor,
    tst4: cute.TiledCopy,
    dpark: cute.Tensor,
    mt,
    cb,
    which,
):
    """Park this warp's last output box (``which`` 0: y, 1: save) in its spare TMEM columns (stored later by ``_flush_park``): the register accumulator is free before the box's staging slot drains."""
    for c in cutlass.range_constexpr(8):
        for i in cutlass.range_constexpr(4):
            pk4[i] = v32[4 * c + i]
        cute.copy(tst4, pk4, dpark[None, None, c])
    cute.arch.fence_view_async_tmem_store()
    pk[0] = 1
    pk[1] = mt
    pk[2] = cb
    pk[3] = which


@cute.jit
def _flush_park(
    pk: cute.Tensor,
    v32: cute.Tensor,
    vt: cute.Tensor,
    tld: cute.TiledCopy,
    tpark: cute.Tensor,
    cnt: cute.Tensor,
    stgh,
    lane,
    q,
    half,
    Mrows,
    tma_y: cute.CopyAtom,
    mTY: cute.Tensor,
    yc0: I32,
    tma_s: cute.CopyAtom,
    mTS: cute.Tensor,
    st_layout: cute.ComposedLayout,
    NSTG: cutlass.Constexpr,
):
    """TMA-store the parked box (if any; the four warps of a half park and flush together)."""
    if pk[0] != 0:
        for h in cutlass.range_constexpr(2):
            cute.copy(tld, tpark[None, None, h], vt)
            for e in cutlass.range_constexpr(16):
                v32[16 * h + e] = vt[e]
        cute.arch.fence_view_async_tmem_load()
        if pk[3] == 0:
            _store_box4(
                v32, cnt, stgh, lane, q, half, tma_y, mTY, yc0, st_layout, pk[1], pk[2], Mrows, NSTG
            )
        else:
            _store_box4(
                v32,
                cnt,
                stgh,
                lane,
                q,
                half,
                tma_s,
                mTS,
                I32(0),
                st_layout,
                pk[1],
                pk[2],
                Mrows,
                NSTG,
            )
        pk[0] = 0


@cute.jit
def _epilogue2(
    racc: cute.Tensor,
    v32: cute.Tensor,
    cnt: cute.Tensor,
    stgh,
    gbase,
    lane,
    wi,
    mt,
    nb,
    Mrows,
    eps: F32,
    tma_y: cute.CopyAtom,
    mTY: cute.Tensor,
    yc0: I32,
    tma_s: cute.CopyAtom,
    mTS: cute.Tensor,
    st_layout: cute.ComposedLayout,
    NSTG: cutlass.Constexpr,
    MODE: cutlass.Constexpr,
    pk: cute.Tensor,
    pk4: cute.Tensor,
    tst4: cute.TiledCopy,
    dpark: cute.Tensor,
    GWB: cutlass.Constexpr,
    FLAGS: cutlass.Constexpr,
    HQ: cutlass.Constexpr,
):
    half = wi // 4
    wq = wi % 4
    rb = mt
    if cutlass.const_expr(True):
        do_save = (FLAGS >> 1) & 1
        if cutlass.const_expr(MODE == 2):
            for c in cutlass.range_constexpr(2):
                if cutlass.const_expr(do_save == 1):
                    for q in cutlass.range_constexpr(2):
                        for i in cutlass.range_constexpr(32):
                            v32[i] = racc[i % 16, 4 * q + 2 * c + i // 16]
                        _store_box4(
                            v32,
                            cnt,
                            stgh,
                            lane,
                            wq,
                            half,
                            tma_s,
                            mTS,
                            I32(0),
                            st_layout,
                            rb,
                            nb * 8 + q * 4 + half * 2 + c,
                            Mrows,
                            NSTG,
                        )
                for i in cutlass.range_constexpr(32):
                    gt = racc[i % 16, 2 * c + i // 16]
                    racc[i % 16, 2 * c + i // 16] = (
                        gt
                        * cute.arch.rcp_approx(F32(1.0) + cute.math.exp(-gt, fastmath=True))
                        * racc[i % 16, 4 + 2 * c + i // 16]
                    )
                if cutlass.const_expr(do_save == 0):
                    for i in cutlass.range_constexpr(32):
                        v32[i] = racc[i % 16, 2 * c + i // 16]
                    if cutlass.const_expr(c == 1):
                        _park_box(v32, pk, pk4, tst4, dpark, rb, nb * 4 + half * 2 + c, 0)
                    else:
                        _store_box4(
                            v32,
                            cnt,
                            stgh,
                            lane,
                            wq,
                            half,
                            tma_y,
                            mTY,
                            yc0,
                            st_layout,
                            rb,
                            nb * 4 + half * 2 + c,
                            Mrows,
                            NSTG,
                        )
            if cutlass.const_expr(do_save == 1):
                for c in cutlass.range_constexpr(2):
                    for i in cutlass.range_constexpr(32):
                        v32[i] = racc[i % 16, 2 * c + i // 16]
                    if cutlass.const_expr(c == 1):
                        _park_box(v32, pk, pk4, tst4, dpark, rb, nb * 4 + half * 2 + c, 0)
                    else:
                        _store_box4(
                            v32,
                            cnt,
                            stgh,
                            lane,
                            wq,
                            half,
                            tma_y,
                            mTY,
                            yc0,
                            st_layout,
                            rb,
                            nb * 4 + half * 2 + c,
                            Mrows,
                            NSTG,
                        )
        elif cutlass.const_expr(MODE == 1):
            blk = 2 * nb + half
            nflag = I32(0)
            goff = I32(0)
            if blk < HQ:
                nflag = I32(1)
            if (blk >= HQ + GWB) and (blk < 2 * HQ + GWB):
                nflag = I32(1)
                goff = I32(DH)
            ycol = blk
            if cutlass.const_expr((FLAGS & 1) == 1):
                if blk >= HQ:
                    ycol = ycol + HQ
                if blk >= 2 * HQ + GWB:
                    ycol = ycol + HQ
                if blk >= 3 * HQ + GWB:
                    ycol = ycol + HQ
            if nflag == 1:
                if cutlass.const_expr(do_save == 1):
                    scol = blk
                    if blk >= HQ:
                        scol = blk - GWB
                    for c in cutlass.range_constexpr(4):
                        for i in cutlass.range_constexpr(32):
                            v32[i] = racc[i % 16, 2 * c + i // 16]
                        _store_box4(
                            v32,
                            cnt,
                            stgh,
                            lane,
                            wq,
                            half,
                            tma_s,
                            mTS,
                            I32(0),
                            st_layout,
                            rb,
                            scol * 4 + c,
                            Mrows,
                            NSTG,
                        )
                rfl = cute.make_tensor(racc.iterator, cute.make_layout(16 * CH))
                sq = cute.make_rmem_tensor(cute.make_layout(4), F32)
                sq.fill(0.0)
                for j4 in cutlass.range_constexpr(4 * CH):
                    r4 = cute.local_tile(rfl, (4,), (j4,)).load()
                    sq.store(sq.load() + r4 * r4)
                ss = (sq[0] + sq[1]) + (sq[2] + sq[3])
                rs = cute.math.rsqrt(ss * F32(1.0 / DH) + eps, fastmath=True)
                for c in cutlass.range_constexpr(4):
                    gv = cute.make_rmem_tensor(cute.make_layout(32), F32)
                    cute.autovec_copy(
                        cute.make_tensor(
                            cute.make_ptr(
                                F32,
                                gbase + (goff + 32 * c) * 4,
                                cute.AddressSpace.smem,
                                assumed_align=16,
                            ),
                            cute.make_layout(32),
                        ),
                        gv,
                    )
                    gv.store(gv.load() * rs)
                    v32.store(cute.local_tile(rfl, (32,), (c,)).load() * gv.load())
                    if cutlass.const_expr(c == 3):
                        _park_box(v32, pk, pk4, tst4, dpark, rb, ycol * 4 + c, 0)
                    else:
                        _store_box4(
                            v32,
                            cnt,
                            stgh,
                            lane,
                            wq,
                            half,
                            tma_y,
                            mTY,
                            yc0,
                            st_layout,
                            rb,
                            ycol * 4 + c,
                            Mrows,
                            NSTG,
                        )
            else:
                for c in cutlass.range_constexpr(4):
                    for i in cutlass.range_constexpr(32):
                        v32[i] = racc[i % 16, 2 * c + i // 16]
                    if cutlass.const_expr(c == 3):
                        _park_box(v32, pk, pk4, tst4, dpark, rb, ycol * 4 + c, 0)
                    else:
                        _store_box4(
                            v32,
                            cnt,
                            stgh,
                            lane,
                            wq,
                            half,
                            tma_y,
                            mTY,
                            yc0,
                            st_layout,
                            rb,
                            ycol * 4 + c,
                            Mrows,
                            NSTG,
                        )
        else:
            for c in cutlass.range_constexpr(4):
                for i in cutlass.range_constexpr(32):
                    v32[i] = racc[i % 16, 2 * c + i // 16]
                if cutlass.const_expr(c == 3):
                    _park_box(v32, pk, pk4, tst4, dpark, rb, nb * 8 + half * 4 + c, 0)
                else:
                    _store_box4(
                        v32,
                        cnt,
                        stgh,
                        lane,
                        wq,
                        half,
                        tma_y,
                        mTY,
                        yc0,
                        st_layout,
                        rb,
                        nb * 8 + half * 4 + c,
                        Mrows,
                        NSTG,
                    )


@cute.jit
def _st_box(v32: cute.Tensor, addr, lane):
    """This thread's row (``lane``) of a 32 x 32 fp32 box into the 128B-swizzled staging slice at ``addr``."""
    for j in cutlass.range_constexpr(8):
        lp = cute.make_ptr(
            F32,
            addr + lane * 128 + (((lane % 8) ^ j) * 16),
            cute.AddressSpace.smem,
            assumed_align=16,
        )
        cute.autovec_copy(
            cute.local_tile(v32, (4,), (j,)), cute.make_tensor(lp, cute.make_layout(4))
        )


@cute.jit
def _acq(q, half, n: cutlass.Constexpr):
    """Slot acquire of a TMEM half's four accumulator warps: the half's issuer (warp q = 0) waits until at most ``n`` of its bulk store groups are still reading smem (groups complete in order), then the half's named barrier."""
    if q == 0:
        cute.arch.cp_async_bulk_wait_group(n, read=True)
    cute.arch.barrier(barrier_id=2 + half, number_of_threads=128)


@cute.jit
def _rel(half):
    """The four warps' slices of the slots just written are visible to the TMA (async proxy) before the issue."""
    cute.arch.fence_view_async_shared()
    cute.arch.barrier(barrier_id=2 + half, number_of_threads=128)


@cute.jit
def _issue4(
    addr,
    q,
    tma: cute.CopyAtom,
    mT: cute.Tensor,
    c0: I32,
    st_layout: cute.ComposedLayout,
    mt,
    cb,
    Mrows,
):
    """Warp q = 0 of the half TMA-stores the staged 128 x 32 box (four 32-row slices at ``addr``) to box (mt, cb) as one bulk group (empty when the tile is past M, so the group count stays uniform)."""
    if q == 0:
        if mt * 128 < Mrows:
            if cb >= c0:
                sb = cute.make_tensor(
                    cute.recast_ptr(
                        cute.make_ptr(
                            cutlass.Uint8, addr, cute.AddressSpace.smem, assumed_align=1024
                        ),
                        st_layout.inner,
                        dtype=F32,
                    ),
                    st_layout.outer,
                )
                gT = cute.local_tile(mT, (128, 32), (mt, cb - c0))
                ts, tg = cpasync.tma_partition(
                    tma,
                    0,
                    cute.make_layout(1),
                    cute.group_modes(sb, 0, 2),
                    cute.group_modes(gT, 0, 2),
                )
                cute.copy(tma, ts, tg)
        cute.arch.cp_async_bulk_commit_group()


@cute.jit
def _qkv_map(nb, half, GWB: cutlass.Constexpr, FLAGS: cutlass.Constexpr, HQ: cutlass.Constexpr):
    """(normed q / k block, gain offset, y column block, save column block) of 128-column block 2 nb + half."""
    blk = 2 * nb + half
    nflag = I32(0)
    goff = I32(0)
    if blk < HQ:
        nflag = I32(1)
    if (blk >= HQ + GWB) and (blk < 2 * HQ + GWB):
        nflag = I32(1)
        goff = I32(DH)
    ycol = blk
    if cutlass.const_expr((FLAGS & 1) == 1):
        if blk >= HQ:
            ycol = ycol + HQ
        if blk >= 2 * HQ + GWB:
            ycol = ycol + HQ
        if blk >= 3 * HQ + GWB:
            ycol = ycol + HQ
    scol = blk
    if blk >= HQ:
        scol = blk - GWB
    return nflag, goff, ycol, scol


@cute.jit
def _epi_stage(
    racc: cute.Tensor,
    v32: cute.Tensor,
    pk: cute.Tensor,
    pr: cute.Tensor,
    pk4: cute.Tensor,
    tst4: cute.TiledCopy,
    dpark: cute.Tensor,
    stgh,
    lane,
    q,
    half,
    mt,
    nb,
    Mrows,
    eps: F32,
    tma_y: cute.CopyAtom,
    mTY: cute.Tensor,
    yc0: I32,
    tma_s: cute.CopyAtom,
    mTS: cute.Tensor,
    st_layout: cute.ComposedLayout,
    MODE: cutlass.Constexpr,
    GWB: cutlass.Constexpr,
    FLAGS: cutlass.Constexpr,
    HQ: cutlass.Constexpr,
):
    """Epilogue phase A (right after the tile's last promotion, on the MMA's critical path): the raw fp32 tile rows leave the register accumulator -- boxes 0 .. 2 (columns 32 b .. of the half) into the half's staging slots 0 .. 2, box 3 into the warp's spare TMEM columns -- and the qkv row statistic is taken from the registers."""
    _do_save = (FLAGS >> 1) & 1
    _acq(q, half, 0)
    nflag = I32(0)
    ycol = I32(0)
    scol = I32(0)
    if cutlass.const_expr(MODE == 1):
        nflag, _goff, ycol, scol = _qkv_map(nb, half, GWB, FLAGS, HQ)
        rs = F32(0.0)
        if nflag == 1:
            rfl = cute.make_tensor(racc.iterator, cute.make_layout(16 * CH))
            sq = cute.make_rmem_tensor(cute.make_layout(4), F32)
            sq.fill(0.0)
            for j4 in cutlass.range_constexpr(4 * CH):
                r4 = cute.local_tile(rfl, (4,), (j4,)).load()
                sq.store(sq.load() + r4 * r4)
            ss = (sq[0] + sq[1]) + (sq[2] + sq[3])
            rs = cute.math.rsqrt(ss * F32(1.0 / DH) + eps, fastmath=True)
        pr[0] = rs
    for b in cutlass.range_constexpr(3):
        for i in cutlass.range_constexpr(32):
            v32[i] = racc[i % 16, 2 * b + i // 16]
        _st_box(v32, stgh + b * (4 * BOX) + q * BOX, lane)
    for c in cutlass.range_constexpr(8):
        for i in cutlass.range_constexpr(4):
            pk4[i] = racc[(4 * c + i) % 16, 6 + (4 * c + i) // 16]
        cute.copy(tst4, pk4, dpark[None, None, c])
    cute.arch.fence_view_async_tmem_store()
    _rel(half)
    pk[0] = 1
    pk[1] = mt
    pk[2] = nb


@cute.jit
def _load_park(v32: cute.Tensor, vt: cute.Tensor, tld: cute.TiledCopy, tpark: cute.Tensor):
    for h in cutlass.range_constexpr(2):
        cute.copy(tld, tpark[None, None, h], vt)
        for e in cutlass.range_constexpr(16):
            v32[16 * h + e] = vt[e]
    cute.arch.fence_view_async_tmem_load()


@cute.jit
def _y_inplace(
    stgh, gbase, goff, rs, b: cutlass.Constexpr, q, lane, x4: cute.Tensor, gv: cute.Tensor
):
    """qkv y box b in place over its raw box in slot b: raw (g rs), the gains of columns 32 b .. of the head."""
    for j in cutlass.range_constexpr(8):
        lp = cute.make_ptr(
            F32,
            stgh + b * (4 * BOX) + q * BOX + lane * 128 + (((lane % 8) ^ j) * 16),
            cute.AddressSpace.smem,
            assumed_align=16,
        )
        sl = cute.make_tensor(lp, cute.make_layout(4))
        cute.autovec_copy(sl, x4)
        cute.autovec_copy(
            cute.make_tensor(
                cute.make_ptr(
                    F32,
                    gbase + (goff + 32 * b + 4 * j) * 4,
                    cute.AddressSpace.smem,
                    assumed_align=16,
                ),
                cute.make_layout(4),
            ),
            gv,
        )
        gv.store(gv.load() * rs)
        x4.store(x4.load() * gv.load())
        cute.autovec_copy(x4, sl)


@cute.jit
def _h_inplace(
    stgh, c: cutlass.Constexpr, q, lane, x4: cute.Tensor, u4: cute.Tensor, v32: cute.Tensor
):
    """gate_up h box c in place over gate box c (slot c): silu(gate) up, up from slot 2 (c = 0) or ``v32`` (c = 1)."""
    for j in cutlass.range_constexpr(8):
        sw16 = q * BOX + lane * 128 + (((lane % 8) ^ j) * 16)
        sl = cute.make_tensor(
            cute.make_ptr(
                F32, stgh + c * (4 * BOX) + sw16, cute.AddressSpace.smem, assumed_align=16
            ),
            cute.make_layout(4),
        )
        cute.autovec_copy(sl, x4)
        if cutlass.const_expr(c == 0):
            cute.autovec_copy(
                cute.make_tensor(
                    cute.make_ptr(
                        F32, stgh + 2 * (4 * BOX) + sw16, cute.AddressSpace.smem, assumed_align=16
                    ),
                    cute.make_layout(4),
                ),
                u4,
            )
        else:
            for e in cutlass.range_constexpr(4):
                u4[e] = v32[4 * j + e]
        for e in cutlass.range_constexpr(4):
            gt = x4[e]
            x4[e] = gt * cute.arch.rcp_approx(F32(1.0) + cute.math.exp(-gt, fastmath=True)) * u4[e]
        cute.autovec_copy(x4, sl)


@cute.jit
def _epi_defer(
    pk: cute.Tensor,
    pr: cute.Tensor,
    v32: cute.Tensor,
    vt: cute.Tensor,
    tld: cute.TiledCopy,
    tpark: cute.Tensor,
    stgh,
    gbase,
    lane,
    q,
    half,
    Mrows,
    tma_y: cute.CopyAtom,
    mTY: cute.Tensor,
    yc0: I32,
    tma_s: cute.CopyAtom,
    mTS: cute.Tensor,
    st_layout: cute.ComposedLayout,
    MODE: cutlass.Constexpr,
    GWB: cutlass.Constexpr,
    FLAGS: cutlass.Constexpr,
    HQ: cutlass.Constexpr,
):
    """Step ``pk[0]`` (0: nothing staged) of the staged tile's epilogue phase B: ONE 128 x 32 box store per step (the output stream spread over the next tile's mainloop)."""
    do_save = (FLAGS >> 1) & 1
    st = pk[0]
    if st != 0:
        mt = pk[1]
        nb = pk[2]
        x4 = cute.make_rmem_tensor(cute.make_layout(4), F32)
        nflag = I32(0)
        goff = I32(0)
        ycol = nb * 8 + half * 4
        scol = I32(0)
        if cutlass.const_expr(MODE == 1):
            nflag, goff, yblk, sblk = _qkv_map(nb, half, GWB, FLAGS, HQ)
            ycol = yblk * 4
            scol = sblk * 4
        nxt = st + 1
        if cutlass.const_expr(MODE == 2):
            u4 = cute.make_rmem_tensor(cute.make_layout(4), F32)
            hcol = nb * 4 + half * 2
            scol2 = nb * 8 + half * 2
            if cutlass.const_expr(do_save == 1):
                if st <= 3:
                    sb = st - 1
                    _issue4(
                        stgh + sb * (4 * BOX),
                        q,
                        tma_s,
                        mTS,
                        I32(0),
                        st_layout,
                        mt,
                        scol2 + (sb // 2) * 4 + (sb % 2),
                        Mrows,
                    )
                elif st == 4:
                    _acq(q, half, 0)
                    _h_inplace(stgh, 0, q, lane, x4, u4, v32)
                    _rel(half)
                    _issue4(stgh, q, tma_y, mTY, yc0, st_layout, mt, hcol, Mrows)
                elif st == 5:
                    _load_park(v32, vt, tld, tpark)
                    _acq(q, half, 2)
                    _h_inplace(stgh, 1, q, lane, x4, u4, v32)
                    _rel(half)
                    _issue4(stgh + 4 * BOX, q, tma_y, mTY, yc0, st_layout, mt, hcol + 1, Mrows)
                else:
                    _load_park(v32, vt, tld, tpark)
                    _acq(q, half, 2)
                    _st_box(v32, stgh + 2 * (4 * BOX) + q * BOX, lane)
                    _rel(half)
                    _issue4(
                        stgh + 2 * (4 * BOX), q, tma_s, mTS, I32(0), st_layout, mt, scol2 + 5, Mrows
                    )
                    nxt = I32(0)
            else:
                if st == 1:
                    _h_inplace(stgh, 0, q, lane, x4, u4, v32)
                    _rel(half)
                    _issue4(stgh, q, tma_y, mTY, yc0, st_layout, mt, hcol, Mrows)
                else:
                    _load_park(v32, vt, tld, tpark)
                    _h_inplace(stgh, 1, q, lane, x4, u4, v32)
                    _rel(half)
                    _issue4(stgh + 4 * BOX, q, tma_y, mTY, yc0, st_layout, mt, hcol + 1, Mrows)
                    nxt = I32(0)
        else:
            if nflag == 0:
                if st <= 3:
                    _issue4(
                        stgh + (st - 1) * (4 * BOX),
                        q,
                        tma_y,
                        mTY,
                        yc0,
                        st_layout,
                        mt,
                        ycol + st - 1,
                        Mrows,
                    )
                else:
                    _load_park(v32, vt, tld, tpark)
                    _acq(q, half, 2)
                    _st_box(v32, stgh + q * BOX, lane)
                    _rel(half)
                    _issue4(stgh, q, tma_y, mTY, yc0, st_layout, mt, ycol + 3, Mrows)
                    nxt = I32(0)
            else:
                rs = pr[0]
                gv = cute.make_rmem_tensor(cute.make_layout(4), F32)
                k = st
                if cutlass.const_expr(do_save == 1):
                    if st <= 3:
                        _issue4(
                            stgh + (st - 1) * (4 * BOX),
                            q,
                            tma_s,
                            mTS,
                            I32(0),
                            st_layout,
                            mt,
                            scol + st - 1,
                            Mrows,
                        )
                    k = st - 3
                if k >= 1:
                    if k <= 3:
                        if cutlass.const_expr(do_save == 1):
                            _acq(q, half, 2)
                        if k == 1:
                            _y_inplace(stgh, gbase, goff, rs, 0, q, lane, x4, gv)
                        elif k == 2:
                            _y_inplace(stgh, gbase, goff, rs, 1, q, lane, x4, gv)
                        else:
                            _y_inplace(stgh, gbase, goff, rs, 2, q, lane, x4, gv)
                        _rel(half)
                        _issue4(
                            stgh + (k - 1) * (4 * BOX),
                            q,
                            tma_y,
                            mTY,
                            yc0,
                            st_layout,
                            mt,
                            ycol + k - 1,
                            Mrows,
                        )
                    else:
                        if cutlass.const_expr(do_save == 1):
                            _load_park(v32, vt, tld, tpark)
                            if k == 4:
                                _acq(q, half, 2)
                                _st_box(v32, stgh + q * BOX, lane)
                                _rel(half)
                                _issue4(stgh, q, tma_s, mTS, I32(0), st_layout, mt, scol + 3, Mrows)
                            else:
                                for j in cutlass.range_constexpr(8):
                                    cute.autovec_copy(
                                        cute.make_tensor(
                                            cute.make_ptr(
                                                F32,
                                                gbase + (goff + 96 + 4 * j) * 4,
                                                cute.AddressSpace.smem,
                                                assumed_align=16,
                                            ),
                                            cute.make_layout(4),
                                        ),
                                        gv,
                                    )
                                    gv.store(gv.load() * rs)
                                    x4.store(cute.local_tile(v32, (4,), (j,)).load() * gv.load())
                                    cute.autovec_copy(x4, cute.local_tile(v32, (4,), (j,)))
                                _acq(q, half, 2)
                                _st_box(v32, stgh + 4 * BOX + q * BOX, lane)
                                _rel(half)
                                _issue4(
                                    stgh + 4 * BOX,
                                    q,
                                    tma_y,
                                    mTY,
                                    yc0,
                                    st_layout,
                                    mt,
                                    ycol + 3,
                                    Mrows,
                                )
                                nxt = I32(0)
                        else:
                            _load_park(v32, vt, tld, tpark)
                            for j in cutlass.range_constexpr(8):
                                cute.autovec_copy(
                                    cute.make_tensor(
                                        cute.make_ptr(
                                            F32,
                                            gbase + (goff + 96 + 4 * j) * 4,
                                            cute.AddressSpace.smem,
                                            assumed_align=16,
                                        ),
                                        cute.make_layout(4),
                                    ),
                                    gv,
                                )
                                gv.store(gv.load() * rs)
                                x4.store(cute.local_tile(v32, (4,), (j,)).load() * gv.load())
                                cute.autovec_copy(x4, cute.local_tile(v32, (4,), (j,)))
                            _acq(q, half, 2)
                            _st_box(v32, stgh + q * BOX, lane)
                            _rel(half)
                            _issue4(stgh, q, tma_y, mTY, yc0, st_layout, mt, ycol + 3, Mrows)
                            nxt = I32(0)
        pk[0] = nxt


@cute.jit
def _promote2(
    racc: cute.Tensor,
    vt: cute.Tensor,
    v32: cute.Tensor,
    tld: cute.TiledCopy,
    tsrc: cute.Tensor,
    mb,
    ACC_FULL,
    ACC_EMPTY,
    gp,
    plive,
    half,
    lane,
    ASSIGN: cutlass.Constexpr,
    SC: cutlass.Constexpr,
):
    """Fold ``SC`` x one TMEM partial (slot ``half``; SC 2: the mirrored chain's X1, -1: its X2) into the fp32 register accumulator (exact scaling, round-to-nearest adds); release it to the leader."""
    _mwait(mb + ACC_FULL + half, gp % 2)
    if plive:
        vpipe = cute.make_tensor(
            v32.iterator,
            cute.append(cute.make_layout(vt.shape), cute.make_layout(2, stride=cute.size(vt))),
        )
        cute.copy(tld, tsrc[None, None, half * CH], vpipe[None, None, 0])
        for ch in cutlass.range_constexpr(CH):
            if cutlass.const_expr(ch + 1 < CH):
                cute.copy(
                    tld, tsrc[None, None, half * CH + ch + 1], vpipe[None, None, (ch + 1) % 2]
                )
            if cutlass.const_expr(ch == CH - 2):
                cute.arch.fence_view_async_tmem_load()
                cute.arch.sync_warp()
                if lane == 0:
                    cute.arch.mbarrier_arrive(mb + ACC_EMPTY + half, 0)
            cur = vpipe[None, None, ch % 2]
            for e in cutlass.range_constexpr(0, cute.size(vt), 2):
                if cutlass.const_expr(ASSIGN):
                    racc[e, ch], racc[e + 1, ch] = cute.arch.mul_packed_f32x2(
                        (cur[e], cur[e + 1]), (F32(SC), F32(SC))
                    )
                else:
                    racc[e, ch], racc[e + 1, ch] = cute.arch.fma_packed_f32x2(
                        (cur[e], cur[e + 1]), (F32(SC), F32(SC)), (racc[e, ch], racc[e + 1, ch])
                    )
    else:
        cute.arch.sync_warp()
        if lane == 0:
            cute.arch.mbarrier_arrive(mb + ACC_EMPTY + half, 0)


@cute.jit
def _promote_odd(
    racc: cute.Tensor,
    vt: cute.Tensor,
    v32: cute.Tensor,
    tld: cute.TiledCopy,
    tsrc: cute.Tensor,
    mb,
    ACC_FULL,
    ACC_EMPTY,
    gp,
    plive,
    half,
    lane,
    ASSIGN: cutlass.Constexpr,
):
    """Promote one independent 16-k x3 partial with round-to-odd."""
    _mwait(mb + ACC_FULL + half, gp % 2)
    if plive:
        vpipe = cute.make_tensor(
            v32.iterator,
            cute.append(cute.make_layout(vt.shape), cute.make_layout(2, stride=cute.size(vt))),
        )
        cute.copy(tld, tsrc[None, None, half * CH], vpipe[None, None, 0])
        for ch in cutlass.range_constexpr(CH):
            if cutlass.const_expr(ch + 1 < CH):
                cute.copy(
                    tld, tsrc[None, None, half * CH + ch + 1], vpipe[None, None, (ch + 1) % 2]
                )
            if cutlass.const_expr(ch == CH - 2):
                cute.arch.fence_view_async_tmem_load()
                cute.arch.sync_warp()
                if lane == 0:
                    cute.arch.mbarrier_arrive(mb + ACC_EMPTY + half, 0)
            cur = vpipe[None, None, ch % 2]
            for e in cutlass.range_constexpr(0, cute.size(vt), 2):
                if cutlass.const_expr(ASSIGN):
                    racc[e, ch], racc[e + 1, ch] = cute.arch.add_packed_f32x2(
                        (F32(0.0), F32(0.0)), (cur[e], cur[e + 1]), ftz=True
                    )
                else:
                    racc[e, ch], racc[e + 1, ch] = cute.arch.add_packed_f32x2(
                        (racc[e, ch], racc[e + 1, ch]), (cur[e], cur[e + 1]), ftz=True
                    )
    else:
        cute.arch.sync_warp()
        if lane == 0:
            cute.arch.mbarrier_arrive(mb + ACC_EMPTY + half, 0)


@cute.jit
def _promote_checker(
    racc: cute.Tensor,
    vt: cute.Tensor,
    v32: cute.Tensor,
    tld: cute.TiledCopy,
    tsrc: cute.Tensor,
    mb,
    ACC_FULL,
    ACC_EMPTY,
    gp,
    plive,
    half,
    lane,
    c0,
    c1,
    ASSIGN: cutlass.Constexpr,
    FLIP: cutlass.Constexpr,
):
    """Promote a K32 x3 partial with fixed checkerboard directed rounding."""
    _mwait(mb + ACC_FULL + half, gp % 2)
    if plive:
        vpipe = cute.make_tensor(
            v32.iterator,
            cute.append(cute.make_layout(vt.shape), cute.make_layout(2, stride=cute.size(vt))),
        )
        cute.copy(tld, tsrc[None, None, half * CH], vpipe[None, None, 0])
        for ch in cutlass.range_constexpr(CH):
            if cutlass.const_expr(ch + 1 < CH):
                cute.copy(
                    tld, tsrc[None, None, half * CH + ch + 1], vpipe[None, None, (ch + 1) % 2]
                )
            if cutlass.const_expr(ch == CH - 2):
                cute.arch.fence_view_async_tmem_load()
                cute.arch.sync_warp()
                if lane == 0:
                    cute.arch.mbarrier_arrive(mb + ACC_EMPTY + half, 0)
            cur = vpipe[None, None, ch % 2]
            cm = (c1, c0) if cutlass.const_expr(FLIP) else (c0, c1)
            for e in cutlass.range_constexpr(0, cute.size(vt), 2):
                if cutlass.const_expr(ASSIGN):
                    racc[e, ch], racc[e + 1, ch] = cute.arch.fma_packed_f32x2(
                        (cur[e], cur[e + 1]), cm, (cur[e], cur[e + 1]), ftz=True
                    )
                else:
                    t0, t1 = cute.arch.fma_packed_f32x2(
                        (cur[e], cur[e + 1]), cm, (cur[e], cur[e + 1]), ftz=True
                    )
                    racc[e, ch], racc[e + 1, ch] = cute.arch.add_packed_f32x2(
                        (racc[e, ch], racc[e + 1, ch]), (t0, t1), ftz=True
                    )
    else:
        cute.arch.sync_warp()
        if lane == 0:
            cute.arch.mbarrier_arrive(mb + ACC_EMPTY + half, 0)


@cute.jit
def _tile(
    ti,
    pid,
    NP,
    NT: cutlass.Constexpr,
    MT: cutlass.Constexpr,
    GMr: cutlass.Constexpr,
    Rf,
    hx,
    hsel,
    nu,
    PU,
    PPT,
    HALF: cutlass.Constexpr,
    SK: cutlass.Constexpr,
):
    """Pair m tile, n tile, column half (-1: full tile), first 64-k unit and unit count of this pair's item ``ti`` (HALF: item Rf is the 128-column half ``hsel`` of remainder pair tile ``hx``; SK: item Rf is k piece pid % PPT -- units PU (pid % PPT) .. -- of remainder pair tile Rf NP + pid // PPT)."""
    t = pid + ti * NP
    hs = I32(-1)
    ku0 = I32(0)
    nuk = nu
    if cutlass.const_expr(HALF):
        if ti == Rf:
            t = hx
            hs = hsel
    if cutlass.const_expr(SK):
        if ti >= Rf:
            q = pid + (ti - Rf) * NP
            t = Rf * NP + q // PPT
            ku0 = (q % PPT) * PU
            nuk = nu - ku0
            if nuk > PU:
                nuk = PU
    if cutlass.const_expr(GMr >= MT):
        mp = t % MT
        nbt = t // MT
    else:
        gsz = GMr * NT
        g = t // gsz
        u = t - g * gsz
        if cutlass.const_expr(MT % GMr == 0):
            mp = g * GMr + u % GMr
            nbt = u // GMr
        else:
            mp = g * GMr + u % GMr
            nbt = u // GMr
            if g >= MT // GMr:
                mp = g * GMr + u % (MT % GMr)
                nbt = u // (MT % GMr)
    return mp, nbt, hs, ku0, nuk


@cute.jit
def _load_w(
    tma_w: cute.CopyAtom,
    mTW: cute.Tensor,
    tma_v: cute.CopyAtom,
    mTV: cute.Tensor,
    wflat: cute.ComposedLayout,
    region,
    bar,
    ku,
    nu1,
    nbt,
    sw,
    rank,
    hs,
    SW: cutlass.Constexpr,
    MODE: cutlass.Constexpr,
):
    """This CTA's two 64-row weight boxes of unit ``ku`` (TMEM half hh: 64-row block j of the weight); ``hs`` >= 0: a half tile, only TMEM half ``hs``."""
    for hh in cutlass.range_constexpr(2):
        j = 4 * nbt + 2 * hh + rank
        if cutlass.const_expr(MODE == 2):
            j = 4 * nbt + 2 * rank + hh
        dst = cute.make_tensor(
            cute.recast_ptr(region + hh * SW * W_HB + sw * W_HB, wflat.inner, dtype=BF16),
            wflat.outer,
        )
        if hs < 0 or hs == hh:
            if ku < nu1:
                ws, wg = cpasync.tma_partition(
                    tma_w,
                    0,
                    cute.make_layout(1),
                    cute.group_modes(dst, 0, 2),
                    cute.group_modes(cute.local_tile(mTW, (64, KW), (j, None)), 0, 2),
                )
                cute.copy(tma_w, wg[None, ku], ws, tma_bar_ptr=bar)
            else:
                vs, vg = cpasync.tma_partition(
                    tma_v,
                    0,
                    cute.make_layout(1),
                    cute.group_modes(dst, 0, 2),
                    cute.group_modes(cute.local_tile(mTV, (64, KW), (j, None)), 0, 2),
                )
                cute.copy(tma_v, vg[None, ku - nu1], vs, tma_bar_ptr=bar)


@cute.kernel
def x3p2_kernel(
    tiled_mma: cute.TiledMma,
    tiled_mma_w: cute.TiledMma,
    tma_w: cute.CopyAtom,
    mTW: cute.Tensor,
    tma_v: cute.CopyAtom,
    mTV: cute.Tensor,
    tma_a: cute.CopyAtom,
    mTA: cute.Tensor,
    tma_a2: cute.CopyAtom,
    mTA2: cute.Tensor,
    tma_g: cute.CopyAtom,
    mTG: cute.Tensor,
    tma_y: cute.CopyAtom,
    mTY: cute.Tensor,
    yc0: I32,
    tma_s: cute.CopyAtom,
    mTS: cute.Tensor,
    tma_ws: cute.CopyAtom,
    mTWS: cute.Tensor,
    mGq: cute.Tensor,
    mGk: cute.Tensor,
    mYr: cute.Tensor,
    mRs: cute.Tensor,
    uB_layout: cute.ComposedLayout,
    wflat: cute.ComposedLayout,
    aT_layout: cute.ComposedLayout,
    fA_layout: cute.ComposedLayout,
    st_layout: cute.ComposedLayout,
    Mrows: I32,
    nu1: I32,
    nu: I32,
    ntp2: I32,
    NT: I32,
    NP: I32,
    gmr: I32,
    flags: I32,
    hq: I32,
    eps: F32,
    Rf: I32,
    NH: I32,
    PU: I32,
    PPT: I32,
    NPC: I32,
    SW: cutlass.Constexpr,
    SA: cutlass.Constexpr,
    NSTG: cutlass.Constexpr,
    PDL: cutlass.Constexpr,
    MODE: cutlass.Constexpr,
    HALF: cutlass.Constexpr,
    GWB: cutlass.Constexpr,
    FLAGS: cutlass.Constexpr,
    HQ: cutlass.Constexpr,
    DZ: cutlass.Constexpr,
    FUSE: cutlass.Constexpr,
    SK: cutlass.Constexpr,
    RASTER: cutlass.Constexpr,
    PLAN: cutlass.Constexpr = None,
    CHK: cutlass.Constexpr = False,
):
    if cutlass.const_expr(CHK and SK):
        nu1 = PLAN[0]
        nu = PLAN[1]
        NP = PLAN[2]
        ntp2 = PLAN[3]
        Rf = PLAN[4]
        NH = PLAN[5]
        PU = PLAN[6]
        PPT = PLAN[7]
        NPC = PLAN[8]
    tid, _, _ = cute.arch.thread_idx()
    wi = cute.arch.make_warp_uniform(cute.arch.warp_idx())
    lane = cute.arch.lane_idx()
    bid, _, _ = cute.arch.block_idx()
    rank = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
    pid = bid // 2
    T = (ntp2 - pid + NP - 1) // NP
    hx = Rf * NP + pid // 2
    hsel = pid % 2
    _MT = ntp2 // NT
    total = T * nu
    if cutlass.const_expr(HALF):
        T = Rf
        if pid < NH:
            T = Rf + 1
        total = T * nu
    elif cutlass.const_expr(SK):
        T = Rf
        total = Rf * nu
        q = pid
        while q < NPC:
            T = T + 1
            pk0 = (q % PPT) * PU
            pnu = nu - pk0
            if pnu > PU:
                pnu = PU
            total = total + pnu
            q = q + NP
    else:
        if Rf > 0:
            T = Rf
            total = T * nu

    smem = cutlass.utils.SmemAllocator()
    region = smem.allocate(SW * W_ST + SA * A_ST + NCW * NSTG * BOX, byte_alignment=1024)
    s_g = smem.allocate_tensor(F32, cute.make_layout(2 * DH), byte_alignment=16)
    gsb = I32(0)
    if cutlass.const_expr(FUSE):
        s_gs = smem.allocate_tensor(
            F32, cute.make_layout((1, KA, SA), stride=(KA, 1, KA)), byte_alignment=128
        )
        gsb = s_gs.iterator.toint()
    NBAR = 2 * SW + 4 + 2 * SA + 1
    s_mb = smem.allocate_tensor(cutlass.Int64, cute.make_layout(NBAR), byte_alignment=16)
    s_tm = smem.allocate_tensor(I32, cute.make_layout(4), byte_alignment=16)
    READY = 0
    DONE = SW
    ACC_FULL = 2 * SW
    ACC_EMPTY = ACC_FULL + 2
    F_FULL = ACC_EMPTY + 2
    F_EMPTY = F_FULL + SA
    DEALLOC = F_EMPTY + SA
    mb = s_mb.iterator
    fA = cute.make_tensor(
        cute.recast_ptr(region + SW * W_ST, fA_layout.inner, dtype=F32), fA_layout.outer
    )
    w_t0 = cute.make_tensor(cute.recast_ptr(region, uB_layout.inner, dtype=BF16), uB_layout.outer)
    w_t1 = cute.make_tensor(
        cute.recast_ptr(region + SW * W_HB, uB_layout.inner, dtype=BF16), uB_layout.outer
    )

    if wi == 0:
        for ib in cutlass.range_constexpr((NBAR + 31) // 32):
            slot = lane + 32 * ib
            if slot < NBAR:
                init_count = I32(1)
                if slot >= READY and slot < DONE:
                    init_count = I32(1 + 2 * NSPL)
                if slot >= ACC_EMPTY and slot < F_FULL:
                    init_count = I32(NCW)
                if slot >= F_EMPTY and slot < DEALLOC:
                    init_count = I32(NSPL)
                cute.arch.mbarrier_init(mb + slot, init_count)
    cute.arch.mbarrier_init_fence()
    if wi == WARP_W:
        cpasync.prefetch_descriptor(tma_w)
        cpasync.prefetch_descriptor(tma_v)
    if wi == WARP_A:
        cpasync.prefetch_descriptor(tma_a)
        cpasync.prefetch_descriptor(tma_a2)
    cute.arch.cluster_arrive_relaxed()
    cute.arch.cluster_wait()
    if wi == 0:
        cute.arch.alloc_tmem(512, s_tm.iterator, is_two_cta=True)
    cute.arch.barrier()
    tmem_ptr = cute.arch.retrieve_tmem_ptr(F32, 16, s_tm.iterator)
    if wi == 0:
        cute.arch.relinquish_tmem_alloc_permit(is_two_cta=True)
    if cutlass.const_expr(SK):
        cute.arch.griddepcontrol_launch_dependents()

    acc_w = tiled_mma_w.make_fragment_C(tiled_mma_w.partition_shape_C((128, BN)))
    tAcc0 = cute.make_tensor(tmem_ptr, acc_w.layout)
    epi_tiler = ((cute.size(tAcc0, mode=[0, 0]), 16),)
    ld_atom = cute.make_copy_atom(tcgen05.Ld32x32bOp(tcgen05.Repetition.x16), F32)
    tld = tcgen05.make_tmem_copy(ld_atom, cute.zipped_divide(tAcc0, epi_tiler)[None, 0])
    thr_ld = tld.get_slice(tid % 128)
    tiler4 = ((cute.size(tAcc0, mode=[0, 0]), 4),)
    st4_atom = cute.make_copy_atom(tcgen05.St32x32bOp(tcgen05.Repetition.x4), F32)
    tst4 = tcgen05.make_tmem_copy(st4_atom, cute.zipped_divide(tAcc0, tiler4)[None, 0])
    thr_st4 = tst4.get_slice(tid % 128)
    cC_epi = cute.zipped_divide(
        tiled_mma_w.get_slice(0).partition_C(cute.make_identity_tensor((128, BN))), epi_tiler
    )
    tLd_c = thr_ld.partition_D(cC_epi)
    cC_4 = cute.zipped_divide(
        tiled_mma_w.get_slice(0).partition_C(cute.make_identity_tensor((128, BN))), tiler4
    )
    tSt4_c = thr_st4.partition_S(cC_4)
    wsrc = tSt4_c[None, None, 0]
    row = tLd_c[None, None, 0][0][0]

    if wi >= WARP_W:
        cute.arch.setmaxregister_decrease(REG_OTHER)
        if wi == WARP_W:
            pro = I32(SW)
            if pro > total:
                pro = total
            ku = I32(0)
            ti = I32(0)
            _mpw, nbt, hs, ku0, nuk = _tile(
                ti, pid, NP, RASTER[0], RASTER[1], RASTER[2], Rf, hx, hsel, nu, PU, PPT, HALF, SK
            )
            for g in cutlass.range(pro):
                nbytes = I32(2 * W_ST)
                if hs >= 0:
                    nbytes = I32(2 * W_HB)
                if rank == 0:
                    with cute.arch.elect_one():
                        cute.arch.mbarrier_arrive_and_expect_tx(mb + READY + g, nbytes)
                _load_w(
                    tma_w,
                    mTW,
                    tma_v,
                    mTV,
                    wflat,
                    region,
                    mb + READY + g,
                    ku0 + ku,
                    nu1,
                    nbt,
                    g,
                    rank,
                    hs,
                    SW,
                    MODE,
                )
                ku = ku + 1
                if ku == nuk:
                    ku = 0
                    ti = ti + 1
                    _mpw, nbt, hs, ku0, nuk = _tile(
                        ti,
                        pid,
                        NP,
                        RASTER[0],
                        RASTER[1],
                        RASTER[2],
                        Rf,
                        hx,
                        hsel,
                        nu,
                        PU,
                        PPT,
                        HALF,
                        SK,
                    )
            if cutlass.const_expr(PDL):
                cute.arch.griddepcontrol_wait()
            for g in cutlass.range(pro, total):
                sw = g % SW
                _mwait(mb + DONE + sw, ((g // SW) + 1) % 2)
                nbytes = I32(2 * W_ST)
                if hs >= 0:
                    nbytes = I32(2 * W_HB)
                if rank == 0:
                    with cute.arch.elect_one():
                        cute.arch.mbarrier_arrive_and_expect_tx(mb + READY + sw, nbytes)
                _load_w(
                    tma_w,
                    mTW,
                    tma_v,
                    mTV,
                    wflat,
                    region,
                    mb + READY + sw,
                    ku0 + ku,
                    nu1,
                    nbt,
                    sw,
                    rank,
                    hs,
                    SW,
                    MODE,
                )
                ku = ku + 1
                if ku == nuk:
                    ku = 0
                    ti = ti + 1
                    _mpw, nbt, hs, ku0, nuk = _tile(
                        ti,
                        pid,
                        NP,
                        RASTER[0],
                        RASTER[1],
                        RASTER[2],
                        Rf,
                        hx,
                        hsel,
                        nu,
                        PU,
                        PPT,
                        HALF,
                        SK,
                    )
        else:
            if cutlass.const_expr(PDL):
                cute.arch.griddepcontrol_wait()
            if wi == WARP_A:
                u = I32(0)
                ti = I32(0)
                mp, _nba, _hsa, ku0, nuk = _tile(
                    ti,
                    pid,
                    NP,
                    RASTER[0],
                    RASTER[1],
                    RASTER[2],
                    Rf,
                    hx,
                    hsel,
                    nu,
                    PU,
                    PPT,
                    HALF,
                    SK,
                )
                for j in cutlass.range(2 * total):
                    kc = 2 * (ku0 + u) + (j % 2)
                    sf = j % SA
                    if j >= SA:
                        _mwait(mb + F_EMPTY + sf, ((j // SA) - 1) % 2)
                    with cute.arch.elect_one():
                        cute.arch.mbarrier_arrive_and_expect_tx(mb + F_FULL + sf, A_ST)
                    mtt = 2 * mp + rank
                    if kc < 2 * nu1:
                        gA = cute.local_tile(mTA, (128, KA), (mtt, None))
                        tAs, tAg = cpasync.tma_partition(
                            tma_a,
                            0,
                            cute.make_layout(1),
                            cute.group_modes(fA[None, None, sf], 0, 2),
                            cute.group_modes(gA[None, None, kc], 0, 2),
                        )
                        cute.copy(tma_a, tAg, tAs, tma_bar_ptr=mb + F_FULL + sf)
                        if cutlass.const_expr(FUSE):
                            gG = cute.local_tile(mTG, (1, KA), (kc, 0))
                            tGs, tGg = cpasync.tma_partition(
                                tma_g,
                                0,
                                cute.make_layout(1),
                                cute.group_modes(s_gs[None, None, sf], 0, 2),
                                cute.group_modes(gG, 0, 2),
                            )
                            cute.copy(tma_g, tGg, tGs, tma_bar_ptr=mb + F_FULL + sf)
                    else:
                        gA2 = cute.local_tile(mTA2, (128, KA), (mtt, None))
                        tAs2, tAg2 = cpasync.tma_partition(
                            tma_a2,
                            0,
                            cute.make_layout(1),
                            cute.group_modes(fA[None, None, sf], 0, 2),
                            cute.group_modes(gA2[None, None, kc - 2 * nu1], 0, 2),
                        )
                        cute.copy(tma_a2, tAg2, tAs2, tma_bar_ptr=mb + F_FULL + sf)
                    if (j % 2) == 1:
                        u = u + 1
                        if u == nuk:
                            u = 0
                            ti = ti + 1
                            mp, _nba, _hsa, ku0, nuk = _tile(
                                ti,
                                pid,
                                NP,
                                RASTER[0],
                                RASTER[1],
                                RASTER[2],
                                Rf,
                                hx,
                                hsel,
                                nu,
                                PU,
                                PPT,
                                HALF,
                                SK,
                            )
            elif wi == WARP_Z:
                if cutlass.const_expr(DZ):
                    zero_dead_rows(mYr, bid, 2 * NP, Mrows, HQ, GWB, lane)
            elif wi == WARP_MMA:
                if rank == 0:
                    acc_fake = tiled_mma.make_fragment_C(tiled_mma.partition_shape_C((256, 128)))
                    uW0 = tiled_mma.make_fragment_B(w_t0)
                    uW1 = tiled_mma.make_fragment_B(w_t1)
                    fA_fake = tiled_mma.make_fragment_A(aT_layout.outer.shape)
                    u = I32(0)
                    gp = I32(0)
                    ti = I32(0)
                    _mpm, _nbm, hs, _k0m, nuk = _tile(
                        ti,
                        pid,
                        NP,
                        RASTER[0],
                        RASTER[1],
                        RASTER[2],
                        Rf,
                        hx,
                        hsel,
                        nu,
                        PU,
                        PPT,
                        HALF,
                        SK,
                    )
                    for g in cutlass.range(total):
                        sw = g % SW
                        _mwait(mb + READY + sw, (g // SW) % 2)
                        sa = g % 2
                        tA = []
                        for p in cutlass.range_constexpr(3):
                            tA.append(  # noqa: PERF401
                                cute.make_tensor(
                                    cute.recast_ptr(
                                        tmem_ptr + (A_COL + sa * 96 + p * 32),  # noqa: PERF401
                                        dtype=fA_fake.element_type,
                                    ),
                                    fA_fake.layout,
                                )
                            )
                        for kq in cutlass.range_constexpr(1 if CHK else KW // 32):
                            for hh in cutlass.range_constexpr(2):
                                if hs < 0 or hs == hh:
                                    if gp >= 1:
                                        _mwait(mb + ACC_EMPTY + hh, (gp - 1) % 2)
                                    acc = cute.make_tensor(tmem_ptr + hh * 128, acc_fake.layout)
                                    for t in cutlass.range_constexpr(3):
                                        ia = TERMS[t]
                                        for ki in cutlass.range_constexpr(KW // 16 if CHK else 2):
                                            kb = ki if CHK else 2 * kq + ki
                                            tiled_mma.set(
                                                tcgen05.Field.ACCUMULATE, not (t == 0 and ki == 0)
                                            )
                                            if cutlass.const_expr(hh == 0):
                                                cute.gemm(
                                                    tiled_mma,
                                                    acc,
                                                    tA[ia][None, None, kb, 0],
                                                    uW0[None, None, kb, sw],
                                                    acc,
                                                )
                                            else:
                                                cute.gemm(
                                                    tiled_mma,
                                                    acc,
                                                    tA[ia][None, None, kb, 0],
                                                    uW1[None, None, kb, sw],
                                                    acc,
                                                )
                                    with cute.arch.elect_one():
                                        tcgen05.commit(mb + ACC_FULL + hh, 3, tcgen05.CtaGroup.TWO)
                            gp = gp + 1
                        with cute.arch.elect_one():
                            tcgen05.commit(mb + DONE + sw, 3, tcgen05.CtaGroup.TWO)
                        u = u + 1
                        if u == nuk:
                            u = 0
                            ti = ti + 1
                            _mpm, _nbm, hs, _k0m, nuk = _tile(
                                ti,
                                pid,
                                NP,
                                RASTER[0],
                                RASTER[1],
                                RASTER[2],
                                Rf,
                                hx,
                                hsel,
                                nu,
                                PU,
                                PPT,
                                HALF,
                                SK,
                            )
    elif wi >= NCW:
        cute.arch.setmaxregister_decrease(REG_SPL)
        if cutlass.const_expr(PDL):
            cute.arch.griddepcontrol_wait()
        x8 = cute.make_rmem_tensor(cute.make_layout(8), F32)
        r8 = cute.make_rmem_tensor(cute.make_layout(8), F32)
        xa = cute.make_rmem_tensor(cute.make_layout(4), F32)
        xb = cute.make_rmem_tensor(cute.make_layout(4), F32)
        tu = cute.make_rmem_tensor(cute.make_layout(4), cutlass.Uint32)
        tv = cute.make_rmem_tensor(cute.make_layout(4), cutlass.Uint32)
        ph = cute.make_rmem_tensor(wsrc.shape, F32)
        pm = cute.make_rmem_tensor(wsrc.shape, F32)
        pl = cute.make_rmem_tensor(wsrc.shape, F32)
        fbase0 = cute.recast_ptr(region + SW * W_ST, dtype=F32).toint()
        u = I32(0)
        ti = I32(0)
        mp, _nbs, _hss, _k0s, nuk = _tile(
            ti, pid, NP, RASTER[0], RASTER[1], RASTER[2], Rf, hx, hsel, nu, PU, PPT, HALF, SK
        )
        ps = cute.make_rmem_tensor(cute.make_layout(1), F32)
        ps.fill(0.0)
        for g in cutlass.range(total):
            if cutlass.const_expr(FUSE):
                if u == 0:
                    grow = (2 * mp + rank) * 128 + row
                    ps[0] = F32(0.0)
                    if grow < Mrows:
                        ps[0] = mRs[grow]
            sa = g % 2
            if g >= 2:
                done_g = g - 2
                _mwait(mb + DONE + (done_g % SW), (done_g // SW) % 2)
            live = ((2 * mp + rank) * 128 + 32 * (wi % 4)) < Mrows
            dh = thr_st4.partition_D(
                cute.zipped_divide(
                    cute.make_tensor(tmem_ptr + (A_COL + sa * 96), acc_w.layout), tiler4
                )
            )
            dm = thr_st4.partition_D(
                cute.zipped_divide(
                    cute.make_tensor(tmem_ptr + (A_COL + sa * 96 + 32), acc_w.layout), tiler4
                )
            )
            dl = thr_st4.partition_D(
                cute.zipped_divide(
                    cute.make_tensor(tmem_ptr + (A_COL + sa * 96 + 64), acc_w.layout), tiler4
                )
            )
            for hb in cutlass.range_constexpr(2):
                j = 2 * g + hb
                sf = j % SA
                _mwait(mb + F_FULL + sf, (j // SA) % 2)
                if live:
                    gsrc = x8
                    if cutlass.const_expr(FUSE):
                        gsrc = cute.make_tensor(
                            cute.make_ptr(
                                F32, gsb + sf * (KA * 4), cute.AddressSpace.smem, assumed_align=16
                            ),
                            cute.make_layout(KA),
                        )
                    split_row_p2(
                        fbase0 + sf * A_ST,
                        row,
                        x8,
                        xa,
                        xb,
                        r8,
                        tu,
                        tv,
                        ph,
                        pm,
                        pl,
                        tst4,
                        dh,
                        dm,
                        dl,
                        hb,
                        ps[0],
                        gsrc,
                        FUSE,
                        False,
                    )
                cute.arch.sync_warp()
                if lane == 0:
                    cute.arch.mbarrier_arrive(mb + F_EMPTY + sf)
            if live:
                cute.arch.fence_view_async_tmem_store()
            cute.arch.sync_warp()
            if lane == 0:
                cute.arch.mbarrier_arrive(mb + READY + (g % SW), 0)
            u = u + 1
            if u == nuk:
                u = 0
                ti = ti + 1
                mp, _nbs, _hss, _k0s, nuk = _tile(
                    ti,
                    pid,
                    NP,
                    RASTER[0],
                    RASTER[1],
                    RASTER[2],
                    Rf,
                    hx,
                    hsel,
                    nu,
                    PU,
                    PPT,
                    HALF,
                    SK,
                )
    else:
        cute.arch.setmaxregister_increase(REG_ACC)
        if cutlass.const_expr(PDL):
            cute.arch.griddepcontrol_wait()
        half = wi // 4
        vt = cute.make_rmem_tensor(tLd_c[None, None, 0].shape, F32)
        racc = cute.make_rmem_tensor((cute.size(vt), CH), F32)
        racc.fill(0.0)
        v32 = cute.make_rmem_tensor(cute.make_layout(32), F32)
        pr = cute.make_rmem_tensor(cute.make_layout(1), F32)
        pr.fill(0.0)
        cnt = cute.make_rmem_tensor(cute.make_layout(1), I32)
        cnt.fill(0)
        pkd = cute.make_rmem_tensor(cute.make_layout(4), I32)
        pkd.fill(0)
        gbase = s_g.iterator.toint()
        if cutlass.const_expr(MODE == 1):
            if tid < DH:
                s_g[tid] = mGq[tid]
            else:
                s_g[tid] = mGk[tid - DH]
            cute.arch.barrier(barrier_id=1, number_of_threads=NCW * 32)
        stgh = (region + SW * W_ST + SA * A_ST).toint() + half * (NSTG * 4 * BOX)
        qw = wi % 4
        tsrc = thr_ld.partition_S(
            cute.zipped_divide(cute.make_tensor(tmem_ptr, acc_w.layout), epi_tiler)
        )
        dpark = thr_st4.partition_D(
            cute.zipped_divide(
                cute.make_tensor(tmem_ptr + (PARK_COL + 32 * half), acc_w.layout), tiler4
            )
        )
        tpark = thr_ld.partition_S(
            cute.zipped_divide(
                cute.make_tensor(tmem_ptr + (PARK_COL + 32 * half), acc_w.layout), epi_tiler
            )
        )
        pk = cute.make_rmem_tensor(cute.make_layout(4), I32)
        pk.fill(0)
        pk4 = cute.make_rmem_tensor(wsrc.shape, F32)
        u = I32(0)
        ti = I32(0)
        mp, nbt, hs, _k0c, nuk = _tile(
            ti, pid, NP, RASTER[0], RASTER[1], RASTER[2], Rf, hx, hsel, nu, PU, PPT, HALF, SK
        )
        gp = I32(0)
        if cutlass.const_expr(CHK):
            c0 = F32(2.0**-24)
            c1 = F32(0.0)
            if lane % 2 == 1:
                c0 = F32(0.0)
                c1 = F32(2.0**-24)
        ctotal = total
        if cutlass.const_expr(HALF):
            if pid < NH and hsel != half:
                ctotal = total - nu
        for g in cutlass.range(ctotal):
            if True:
                plive = (((2 * mp + rank) * 128 + 32 * (wi % 4)) < Mrows) and (hs < 0 or hs == half)
                if hs < 0 or hs == half:
                    if cutlass.const_expr(CHK):
                        if u == 0:
                            _promote_checker(
                                racc,
                                vt,
                                v32,
                                tld,
                                tsrc,
                                mb,
                                ACC_FULL,
                                ACC_EMPTY,
                                gp,
                                plive,
                                half,
                                lane,
                                c0,
                                c1,
                                True,
                                False,
                            )
                        else:
                            _promote_checker(
                                racc,
                                vt,
                                v32,
                                tld,
                                tsrc,
                                mb,
                                ACC_FULL,
                                ACC_EMPTY,
                                gp,
                                plive,
                                half,
                                lane,
                                c0,
                                c1,
                                False,
                                False,
                            )
                    else:
                        if u == 0:
                            _promote_odd(
                                racc,
                                vt,
                                v32,
                                tld,
                                tsrc,
                                mb,
                                ACC_FULL,
                                ACC_EMPTY,
                                gp,
                                plive,
                                half,
                                lane,
                                True,
                            )
                        else:
                            _promote_odd(
                                racc,
                                vt,
                                v32,
                                tld,
                                tsrc,
                                mb,
                                ACC_FULL,
                                ACC_EMPTY,
                                gp,
                                plive,
                                half,
                                lane,
                                False,
                            )
                        _promote_odd(
                            racc,
                            vt,
                            v32,
                            tld,
                            tsrc,
                            mb,
                            ACC_FULL,
                            ACC_EMPTY,
                            gp + 1,
                            plive,
                            half,
                            lane,
                            False,
                        )
                if cutlass.const_expr(CHK):
                    gp = gp + 1
                else:
                    gp = gp + KW // 32
                _epi_defer(
                    pk,
                    pr,
                    v32,
                    vt,
                    tld,
                    tpark,
                    stgh,
                    gbase,
                    lane,
                    qw,
                    half,
                    Mrows,
                    tma_y,
                    mTY,
                    yc0,
                    tma_s,
                    mTS,
                    st_layout,
                    MODE,
                    GWB,
                    FLAGS,
                    HQ,
                )
                if cutlass.const_expr((FLAGS & 8) == 0):
                    _flush_park(
                        pkd,
                        v32,
                        vt,
                        tld,
                        tpark,
                        cnt,
                        stgh,
                        lane,
                        qw,
                        half,
                        Mrows,
                        tma_y,
                        mTY,
                        yc0,
                        tma_s,
                        mTS,
                        st_layout,
                        NSTG,
                    )
                if u == nuk - 1:
                    while pk[0] != 0:
                        _epi_defer(
                            pk,
                            pr,
                            v32,
                            vt,
                            tld,
                            tpark,
                            stgh,
                            gbase,
                            lane,
                            qw,
                            half,
                            Mrows,
                            tma_y,
                            mTY,
                            yc0,
                            tma_s,
                            mTS,
                            st_layout,
                            MODE,
                            GWB,
                            FLAGS,
                            HQ,
                        )
                    skp = I32(0)
                    if cutlass.const_expr(SK):
                        if ti >= Rf:
                            skp = I32(1)
                    if skp == 1:
                        _acq(qw, half, 0)
                        cnt[0] = 0
                        _epi_ws(
                            racc,
                            v32,
                            cnt,
                            stgh,
                            lane,
                            qw,
                            half,
                            2 * (pid + (ti - Rf) * NP) + rank,
                            tma_ws,
                            mTWS,
                            st_layout,
                            NSTG,
                        )
                    elif hs < 0 or hs == half:
                        if ti == T - 1 or cutlass.const_expr((FLAGS & 4) == 0):
                            _acq(qw, half, 0)
                            cnt[0] = 0
                            _epilogue2(
                                racc,
                                v32,
                                cnt,
                                stgh,
                                gbase,
                                lane,
                                wi,
                                2 * mp + rank,
                                nbt,
                                Mrows,
                                eps,
                                tma_y,
                                mTY,
                                yc0,
                                tma_s,
                                mTS,
                                st_layout,
                                NSTG,
                                MODE,
                                pkd,
                                pk4,
                                tst4,
                                dpark,
                                GWB,
                                FLAGS,
                                HQ,
                            )
                        else:
                            _epi_stage(
                                racc,
                                v32,
                                pk,
                                pr,
                                pk4,
                                tst4,
                                dpark,
                                stgh,
                                lane,
                                qw,
                                half,
                                2 * mp + rank,
                                nbt,
                                Mrows,
                                eps,
                                tma_y,
                                mTY,
                                yc0,
                                tma_s,
                                mTS,
                                st_layout,
                                MODE,
                                GWB,
                                FLAGS,
                                HQ,
                            )
            u = u + 1
            if u == nuk:
                u = 0
                ti = ti + 1
                mp, nbt, hs, _k0c, nuk = _tile(
                    ti,
                    pid,
                    NP,
                    RASTER[0],
                    RASTER[1],
                    RASTER[2],
                    Rf,
                    hx,
                    hsel,
                    nu,
                    PU,
                    PPT,
                    HALF,
                    SK,
                )
        while pk[0] != 0:
            _epi_defer(
                pk,
                pr,
                v32,
                vt,
                tld,
                tpark,
                stgh,
                gbase,
                lane,
                qw,
                half,
                Mrows,
                tma_y,
                mTY,
                yc0,
                tma_s,
                mTS,
                st_layout,
                MODE,
                GWB,
                FLAGS,
                HQ,
            )
        _flush_park(
            pkd,
            v32,
            vt,
            tld,
            tpark,
            cnt,
            stgh,
            lane,
            qw,
            half,
            Mrows,
            tma_y,
            mTY,
            yc0,
            tma_s,
            mTS,
            st_layout,
            NSTG,
        )
        cute.arch.cp_async_bulk_wait_group(0, read=True)
    if wi < NCW or wi == WARP_MMA:
        cute.arch.barrier(barrier_id=4, number_of_threads=(NCW + 1) * 32)
    if wi == 0:
        if lane == 0:
            cute.arch.mbarrier_arrive(mb + DEALLOC, rank ^ 1)
        _mwait(mb + DEALLOC, 0)
        cute.arch.dealloc_tmem(tmem_ptr, 512, is_two_cta=True)
    cute.arch.griddepcontrol_wait()


@cute.jit
def x3p2_host(
    mA: cute.Tensor,
    mW: cute.Tensor,
    mA2: cute.Tensor,
    mV: cute.Tensor,
    mY: cute.Tensor,
    mYs: cute.Tensor,
    mGq: cute.Tensor,
    mGk: cute.Tensor,
    mRs: cute.Tensor,
    mGb: cute.Tensor,
    mWS: cute.Tensor,
    nu1: I32,
    nu: I32,
    NP: I32,
    flags: I32,
    hq: I32,
    eps: F32,
    ntp2: I32,
    Rf: I32,
    NH: I32,
    gmr: I32,
    PU: I32,
    PPT: I32,
    NPC: I32,
    ycol0: I32,
    stream,
    SW: cutlass.Constexpr,
    SA: cutlass.Constexpr,
    NSTG: cutlass.Constexpr,
    PDL: cutlass.Constexpr,
    MODE: cutlass.Constexpr,
    HALF: cutlass.Constexpr,
    GWB: cutlass.Constexpr,
    FLAGS: cutlass.Constexpr,
    HQ: cutlass.Constexpr,
    DZ: cutlass.Constexpr,
    FUSE: cutlass.Constexpr,
    SK: cutlass.Constexpr,
    RASTER: cutlass.Constexpr,
    YW: cutlass.Constexpr = False,
    PLAN: cutlass.Constexpr = None,
    CHK: cutlass.Constexpr = False,
):
    tiled_mma = sm100_utils.make_trivial_tiled_mma(
        BF16,
        BF16,
        OperandMajorMode.K,
        OperandMajorMode.K,
        F32,
        tcgen05.CtaGroup.TWO,
        (256, 128),
        tcgen05.OperandSource.TMEM,
    )
    tiled_mma_w = sm100_utils.make_trivial_tiled_mma(
        BF16,
        BF16,
        OperandMajorMode.K,
        OperandMajorMode.K,
        F32,
        tcgen05.CtaGroup.ONE,
        (128, BN),
        tcgen05.OperandSource.TMEM,
    )
    uB_layout = sm100_utils.make_smem_layout_b(tiled_mma, (256, 128, KW), BF16, SW)
    uB_one = cute.slice_(uB_layout, (None, None, None, 0))
    wflat = cute.make_composed_layout(uB_one.inner, 0, cute.make_layout((64, KW), stride=(KW, 1)))
    aT_layout = sm100_utils.make_smem_layout_a(tiled_mma, (256, 128, KW), BF16, 1)
    fA_layout = _p._f32_layout(SA)
    st_layout = _p._f32_rows(128)
    op = cpasync.CopyBulkTensorTileG2SOp()
    op2 = cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.TWO)
    ops = cpasync.CopyBulkTensorTileS2GOp()
    tma_a, mTA = cpasync.make_tiled_tma_atom(op, mA, _p._f32_rows(128), (128, KA))
    tma_a2, mTA2 = cpasync.make_tiled_tma_atom(op, mA2, _p._f32_rows(128), (128, KA))
    tma_g, mTG = tma_a, mTA
    if cutlass.const_expr(FUSE):
        tma_g, mTG = cpasync.make_tiled_tma_atom(
            op, mGb, cute.make_layout((1, KA), stride=(KA, 1)), (1, KA)
        )
    tma_w, mTW = cpasync.make_tiled_tma_atom(op2, mW, wflat, (64, KW))
    tma_v, mTV = cpasync.make_tiled_tma_atom(op2, mV, wflat, (64, KW))
    tma_y, mTY = cpasync.make_tiled_tma_atom(ops, mY, st_layout, (128, 32))
    tma_s, mTS = cpasync.make_tiled_tma_atom(ops, mYs, st_layout, (128, 32))
    tma_ws, mTWS = cpasync.make_tiled_tma_atom(ops, mWS, st_layout, (128, 32))
    M = mA.shape[0]
    N = mW.shape[0]
    NT = N // BN
    yc0 = ycol0
    x3p2_kernel(
        tiled_mma,
        tiled_mma_w,
        tma_w,
        mTW,
        tma_v,
        mTV,
        tma_a,
        mTA,
        tma_a2,
        mTA2,
        tma_g,
        mTG,
        tma_y,
        mTY,
        yc0,
        tma_s,
        mTS,
        tma_ws,
        mTWS,
        mGq,
        mGk,
        mY,
        mRs,
        uB_layout,
        wflat,
        aT_layout,
        fA_layout,
        st_layout,
        I32(M),
        nu1,
        nu,
        ntp2,
        I32(NT),
        NP,
        gmr,
        flags,
        hq,
        eps,
        Rf,
        NH,
        PU,
        PPT,
        NPC,
        SW,
        SA,
        NSTG,
        PDL,
        MODE,
        HALF,
        GWB,
        FLAGS,
        HQ,
        DZ,
        FUSE,
        SK,
        RASTER,
        PLAN,
        CHK,
    ).launch(
        grid=(2 * NP, 1, 1),
        block=(NTHR, 1, 1),
        cluster=(2, 1, 1),
        stream=stream,
        min_blocks_per_mp=1,
        use_pdl=PDL,
    )


_CACHE = {}


def _compile(
    SW: int,
    SA: int,
    NSTG: int,
    PDL: bool,
    MODE: int,
    HALF: bool,
    GWB: int,
    FLAGS: int,
    HQ: int,
    DZ: bool = False,
    FUSE: bool = False,
    SK: bool = False,
    YW: bool = False,
    RASTER=(1, 1, 1),
    PLAN=None,
    CHK: bool = False,
):
    m = cute.sym_int64(symbol="M")
    k = cute.sym_int64(divisibility=64, symbol="K")
    k2 = cute.sym_int64(divisibility=32, symbol="K2")
    n = cute.sym_int64(divisibility=256, symbol="N")
    ny = cute.sym_int64(divisibility=128, symbol="NY")
    lda = cute.sym_int64(divisibility=64)
    ldw = cute.sym_int64(divisibility=64)
    lda2 = cute.sym_int64(divisibility=32)
    ldv = cute.sym_int64(divisibility=32)
    ldy = cute.sym_int64(divisibility=128)
    nys = cute.sym_int64(divisibility=128, symbol="NYS")
    ldys = cute.sym_int64(divisibility=128)
    ng = cute.sym_int64(symbol="NG")
    fa = make_fake_tensor(F32, (m, k), stride=(lda, 1), assumed_align=16)
    fw = make_fake_tensor(BF16, (n, k), stride=(ldw, 1), assumed_align=16)
    fa2 = make_fake_tensor(F32, (m, k2), stride=(lda2, 1), assumed_align=16)
    fv = make_fake_tensor(BF16, (n, k2), stride=(ldv, 1), assumed_align=16)
    fy = make_fake_tensor(F32, (m, ny), stride=(ldy, 1), assumed_align=16)
    fys = make_fake_tensor(F32, (m, nys), stride=(ldys, 1), assumed_align=16)
    fg = [make_fake_tensor(F32, (ng,), stride=(1,), assumed_align=4) for _ in range(2)]
    frs = make_fake_tensor(F32, (cute.sym_int64(),), stride=(1,), assumed_align=4)
    fgb = make_fake_tensor(F32, (cute.sym_int64(), KA), stride=(KA, 1), assumed_align=16)
    fws = make_fake_tensor(
        F32,
        (cute.sym_int64(), cute.sym_int64()),
        stride=(cute.sym_int64(divisibility=4), 1),
        assumed_align=16,
    )
    stream = make_fake_stream(use_tvm_ffi_env_stream=True)
    return cute.compile(
        x3p2_host,
        fa,
        fw,
        fa2,
        fv,
        fy,
        fys,
        *fg,
        frs,
        fgb,
        fws,
        I32(1),
        I32(1),
        I32(1),
        I32(0),
        I32(24),
        F32(1e-6),
        I32(1),
        I32(0),
        I32(0),
        I32(1),
        I32(2),
        I32(1),
        I32(0),
        I32(0),
        stream,
        SW,
        SA,
        NSTG,
        PDL,
        MODE,
        HALF,
        GWB,
        FLAGS,
        HQ,
        DZ,
        FUSE,
        SK,
        RASTER,
        YW,
        PLAN,
        CHK,
        options="--enable-tvm-ffi",
    )


PIPE_CFG = {0: (3, 5, 3), 1: (3, 5, 3), 2: (3, 5, 3)}


def plan(M, N, nu, nsm):
    """(pair tiles, pairs, full pair tiles per pair, half-tile items, HALF): a partial last round of r <= npair / 2 pair tiles runs as 2 r 128-column half tiles on all pairs (short k, or few rounds: a half round of long-k half tiles saves little over a balanced grid); otherwise the balanced pair grid (the fewest pairs that keep the round count)."""
    ntp2 = ((M + 255) // 256) * (N // BN)
    npair = nsm // 2
    R, r = divmod(ntp2, npair)
    if R >= 1 and 0 < r and 2 * r <= npair and (nu <= 20 or R <= 12):
        return ntp2, npair, R, 2 * r, True
    rounds = (ntp2 + npair - 1) // npair
    return ntp2, (ntp2 + rounds - 1) // rounds, 0, 0, False


def _sk_plan(ntp2, nu, nsm, HALF, MODE=0):
    npair = nsm // 2
    R, r = divmod(ntp2, npair)
    if nu >= (32 if MODE == 2 else 16) and R >= 1 and r > 0 and npair // r >= 2:
        S = min(npair // r, 16)
        PU = -(-nu // S)
        return True, PU, -(-nu // PU)
    if nu >= 32 and r > 0 and not HALF:
        best = None
        for S in range(2, 9):
            pu = -(-nu // S)
            ppt = -(-nu // pu)
            cost = R * nu + (-(-(r * ppt) // npair)) * pu + 0.05 * r * ppt + 3
            if best is None or cost < best[0]:
                best = (cost, pu, ppt)
        if best[0] < (R + 1) * nu - 2:
            return True, best[1], best[2]
    return False, 2, 1


def uses_sk(M, K, K2, N, nsm):
    nu = K // KW + (K2 + KW - 1) // KW
    ntp2, _NP, _Rf, _NH, HALF = plan(M, N, nu, nsm)
    return _sk_plan(ntp2, nu, nsm, HALF)[0]


def _gemm(
    variant,
    a,
    w,
    a2,
    v,
    g_q,
    g_k,
    hq,
    eps,
    y,
    ys,
    pdl=False,
    scatter=False,
    zero_dead=False,
    p2f=None,
    ycol0=0,
    chk=False,
):
    M, K = a.shape
    N = w.shape[0]
    K2 = 0 if a2 is None else a2.shape[1]
    dev = a.device
    nsm = _p._NSM.get(dev.index)
    if nsm is None:
        nsm = torch.cuda.get_device_properties(dev).multi_processor_count
        _p._NSM[dev.index] = nsm
    nu1 = K // KW
    nu = nu1 + (K2 + KW - 1) // KW
    ntp2, NP, Rf, NH, HALF = plan(M, N, nu, nsm)
    MODE = 1 if variant == 0 else (2 if variant == 2 else 0)
    SK, PU, PPT = _sk_plan(ntp2, nu, nsm, HALF, MODE)
    NPC = 0
    if SK:
        npair = nsm // 2
        R, r = divmod(ntp2, npair)
        HALF, NP, Rf, NH, NPC = False, npair, R, 0, r * PPT
    if K2 == 0:
        a2, v = a, w
    flags = (1 if scatter else 0) + (2 if ys is not None else 0)
    ys_out = ys
    if ys is None:
        ys = y
    SW, SA, NSTG = PIPE_CFG[MODE]
    if MODE == 1 and M >= 16384 and K >= 4096:
        SW, SA = 5, 3
    if MODE == 1 and M >= 4096 and K <= 512:
        SW, SA = 4, 4
    elif MODE == 1 and K + K2 <= 768 and M < 4096:
        SW, SA, NSTG = 3, 3, 4
    elif MODE == 1 and 2048 <= K <= 4096 and M < 16384:
        SW, SA = 4, 4
    elif MODE == 0 and 2048 <= K + K2 <= 4096 and M < 16384:
        SW, SA = 4, 4
    elif MODE == 2 and 2048 <= K <= 4096 and M < 16384:
        SW, SA = 4, 4
    GWB = gate_blocks(variant, w.shape[0], hq) if MODE == 1 else 0
    DZ = bool(zero_dead and scatter and MODE == 1)
    wb = N * (K + K2) * 2
    if MODE == 1:
        gmr = GM if wb > (90 if scatter else (32 if M < 16384 else 48)) * 2**20 else 1
    else:
        gmr = GM if wb > 60 * 2**20 and K + K2 <= 4096 else 1
    tail = 0
    if (
        HALF
        and not SK
        and not scatter
        and K2 == 0
        and nu >= 32
        and M % 256 == 0
        and gmr >= M // 256
    ):
        St = _p._tail_split(NH, nu, nsm)
        if St >= (4 if nu >= 48 else 8):
            tail, HALF, NH = St, False, 0
    YW = ycol0 != 0
    if YW and (
        MODE != 1 or scatter or SK or tail or K2 != 0 or ycol0 % 128 or y.shape[1] != N - ycol0
    ):
        raise ValueError(
            "y column window: unscattered qkv_norm on a single-launch plan, y_col0 % 128 == 0, y width N - y_col0"
        )
    fuse = p2f is not None
    if fuse and (tail or K2 != 0):
        raise ValueError("the fused P2 prologue needs an in-launch whole-k plan")
    if nu >= 16 or ntp2 >= 4 * NP or MODE == 2:
        flags = flags | 4
        if M <= 2048:
            flags = flags | 8
    if fuse and SK:
        raise ValueError("the fused P2 prologue needs a plan without stream-K pieces")
    raster = (N // BN, ntp2 // (N // BN), gmr)
    key = (
        SW,
        SA,
        NSTG,
        bool(pdl),
        MODE,
        HALF,
        GWB,
        flags,
        int(hq),
        DZ,
        fuse,
        SK,
        dev.index,
        raster,
    ) + ((True,) if YW else ())
    plan_key = None
    if chk:
        plan_key = (nu1, nu, NP, ntp2, Rf, NH, PU, PPT, NPC) if SK else (1, 1, 1, 1, 0, 0, 2, 1, 0)
        key = key + ("chk", plan_key)
    fn = _CACHE.get(key)
    if fn is None:
        if chk:
            fn = _compile(
                SW,
                SA,
                NSTG,
                bool(pdl),
                MODE,
                HALF,
                GWB,
                flags,
                int(hq),
                DZ,
                fuse,
                SK,
                YW,
                raster,
                plan_key,
                True,
            )
        else:
            fn = _compile(
                SW, SA, NSTG, bool(pdl), MODE, HALF, GWB, flags, int(hq), DZ, fuse, SK, YW, raster
            )
        _CACHE[key] = fn
    ws = torch.empty((NPC * 256, 256), dtype=torch.float32, device=dev) if SK else y
    rs, gb = p2f if fuse else (g_q, g_k)
    gb = gb.view(-1, KA)
    fn(
        a,
        w,
        a2,
        v,
        y,
        ys,
        g_q,
        g_k,
        rs,
        gb,
        ws,
        nu1,
        nu,
        NP,
        flags,
        int(hq),
        float(eps),
        ntp2,
        Rf,
        NH,
        gmr,
        PU,
        PPT,
        NPC,
        int(ycol0) // 32,
    )
    if SK:
        _skfix.run(
            ws,
            y,
            ys_out,
            g_q,
            g_k,
            M,
            Rf * NP,
            PPT,
            N // BN,
            ntp2 // (N // BN),
            gmr,
            r,
            eps,
            MODE,
            GWB,
            int(hq),
            True,
            scatter,
        )
    if tail:
        _x3w._gemm(
            variant,
            a,
            w,
            None,
            None,
            g_q,
            g_k,
            hq,
            eps,
            y,
            None if (flags & 2) == 0 else ys,
            pdl,
            False,
            cfg=tail,
            t0=2 * Rf * NP,
            ncta=2 * (ntp2 - Rf * NP),
            mfast=True,
        )


def run_qkv_norm(
    x,
    w,
    g_q,
    g_k,
    hq,
    eps,
    y,
    *,
    pdl=False,
    scatter=False,
    save=None,
    zero_dead=False,
    p2f=None,
    y_col0=0,
):
    """``y_col0`` > 0: ``y`` holds only the output columns ``[y_col0, N)`` (the key side ``[k | v | gk]`` straight into a key buffer)."""
    _gemm(
        0, x, w, None, None, g_q, g_k, hq, eps, y, save, pdl, scatter, zero_dead, p2f, ycol0=y_col0
    )


def window_ok(M, K, N, nsm):
    """Whether ``run_qkv_norm(y_col0=)`` runs on this shape (unscattered): one launch, no stream-K pieces, no split-K tail (the conditions of ``_gemm`` at MODE 1, K2 0)."""
    nu = K // KW
    ntp2, NP, Rf, NH, HALF = plan(M, N, nu, nsm)
    if _sk_plan(ntp2, nu, nsm, HALF)[0]:
        return False
    wb = N * K * 2
    gmr = GM if wb > (32 if M < 16384 else 48) * 2**20 else 1
    if (
        HALF
        and nu >= 32
        and M % 256 == 0
        and gmr >= M // 256
        and _p._tail_split(NH, nu, nsm) >= (4 if nu >= 48 else 8)
    ):
        return False
    return True


def run_o_dv(o, dmom, w_o, w_dv, y, *, pdl=False):
    g = o.as_strided((o.numel(),), (1,), o.storage_offset())
    _gemm(1, o, w_o, dmom, w_dv, g, g, 24, 1e-6, y, None, pdl, False)


def run_gate_up(x, w, h, *, pdl=False, save=None, p2f=None):
    g = x.view(-1)
    _gemm(2, x, w, None, None, g, g, 24, 1e-6, h, save, pdl, False, p2f=p2f)


def run_down(h, w, y, *, pdl=False):
    g = h.view(-1)
    _gemm(3, h, w, None, None, g, g, 24, 1e-6, y, None, pdl, False)
