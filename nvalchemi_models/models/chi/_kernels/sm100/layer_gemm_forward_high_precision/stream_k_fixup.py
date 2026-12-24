# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Stream-K fix-up of the 2-CTA engine (``persistent_pair`` SK plans): every remainder pair tile was computed as ``PPT`` k pieces on different pairs, each piece's raw fp32 accumulator stored to the per-call workspace (rows ``128 (2 piece + rank) + row``, columns ``128 half + c`` in TMEM-half column order)."""

import cutlass
import cutlass.cute as cute
from cutlass.cute.runtime import make_fake_stream, make_fake_tensor

F32 = cutlass.Float32
I32 = cutlass.Int32
DH = 128
PB = 4


@cute.kernel
def _fix_kernel(
    mWS: cute.Tensor,
    mY: cute.Tensor,
    mS: cute.Tensor,
    mGq: cute.Tensor,
    mGk: cute.Tensor,
    Mrows: I32,
    R0: cutlass.Constexpr,
    PPT: cutlass.Constexpr,
    NT: cutlass.Constexpr,
    MT: cutlass.Constexpr,
    GMr: cutlass.Constexpr,
    eps: F32,
    MODE: cutlass.Constexpr,
    SAVE: cutlass.Constexpr,
    GWB: cutlass.Constexpr,
    HQ: cutlass.Constexpr,
    PDL: cutlass.Constexpr,
    SCAT: cutlass.Constexpr,
):
    if cutlass.const_expr(PDL):
        cute.arch.griddepcontrol_wait()
    tid, _, _ = cute.arch.thread_idx()
    bid, _, _ = cute.arch.block_idx()
    wq = tid // 32
    lane = tid % 32
    rg = bid % 32
    rest = bid // 32
    half = rest % 2
    rest = rest // 2
    rank = rest % 2
    i = rest // 2
    row = rg * 4 + wq
    t = R0 + i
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
    grow = (2 * mp + rank) * 128 + row
    blk = 2 * nbt + half
    nflag = I32(0)
    gk = I32(0)
    if blk < HQ:
        nflag = I32(1)
    if (blk >= HQ + GWB) and (blk < 2 * HQ + GWB):
        nflag = I32(1)
        gk = I32(1)
    g4 = cute.make_rmem_tensor(cute.make_layout(4), F32)
    g4.fill(0.0)
    if cutlass.const_expr(MODE == 1):
        if nflag == 1:
            if gk == 1:
                cute.autovec_copy(cute.local_tile(mGk, (4,), (lane,)), g4)
            else:
                cute.autovec_copy(cute.local_tile(mGq, (4,), (lane,)), g4)
    ycol = blk
    if cutlass.const_expr(SCAT):
        if blk >= HQ:
            ycol = ycol + HQ
        if blk >= 2 * HQ + GWB:
            ycol = ycol + HQ
        if blk >= 3 * HQ + GWB:
            ycol = ycol + HQ
    if grow < Mrows:
        acc = cute.make_rmem_tensor(cute.make_layout(4), F32)
        acc.fill(0.0)
        x4 = cute.make_rmem_tensor(cute.make_layout(4), F32)
        xb = cute.make_rmem_tensor(cute.make_layout((4, PB)), F32)
        for p0 in cutlass.range_constexpr(0, PPT, PB):
            for b in cutlass.range_constexpr(PB):
                if p0 + b < PPT:
                    wrow = ((i * PPT + p0 + b) * 2 + rank) * 128 + row
                    cute.autovec_copy(
                        cute.local_tile(mWS[wrow, None], (4,), (half * 32 + lane,)), xb[None, b]
                    )
            for b in cutlass.range_constexpr(PB):
                if p0 + b < PPT:
                    acc.store(acc.load() + xb[None, b].load())
        yrow = mY[grow, None]
        if cutlass.const_expr(MODE == 1):
            if nflag == 1:
                if cutlass.const_expr(SAVE):
                    scol = blk
                    if blk >= HQ:
                        scol = blk - GWB
                    cute.autovec_copy(
                        acc, cute.local_tile(mS[grow, None], (4,), (scol * 32 + lane,))
                    )
                ss = (acc[0] * acc[0] + acc[1] * acc[1]) + (acc[2] * acc[2] + acc[3] * acc[3])
                ss = cute.arch.warp_reduction_sum(ss)
                rs = cute.math.rsqrt(ss * F32(1.0 / DH) + eps, fastmath=True)
                g4.store(g4.load() * rs)
                x4.store(acc.load() * g4.load())
                cute.autovec_copy(x4, cute.local_tile(yrow, (4,), (ycol * 32 + lane,)))
            else:
                cute.autovec_copy(acc, cute.local_tile(yrow, (4,), (ycol * 32 + lane,)))
        elif cutlass.const_expr(MODE == 2):
            if cutlass.const_expr(SAVE):
                sc4 = nbt * 64 + half * 16 + lane
                if lane >= 16:
                    sc4 = nbt * 64 + 32 + half * 16 + (lane - 16)
                cute.autovec_copy(acc, cute.local_tile(mS[grow, None], (4,), (sc4,)))
            up = cute.make_rmem_tensor(cute.make_layout(4), F32)
            for e in cutlass.range_constexpr(4):
                up[e] = cute.arch.shuffle_sync_down(acc[e], 16)
            if lane < 16:
                for e in cutlass.range_constexpr(4):
                    gt = acc[e]
                    x4[e] = (
                        gt
                        * cute.arch.rcp_approx(F32(1.0) + cute.math.exp(-gt, fastmath=True))
                        * up[e]
                    )
                cute.autovec_copy(x4, cute.local_tile(yrow, (4,), (nbt * 32 + half * 16 + lane,)))
        else:
            cute.autovec_copy(acc, cute.local_tile(yrow, (4,), (nbt * 64 + half * 32 + lane,)))
    cute.arch.griddepcontrol_wait()


@cute.kernel
def _fix_gatefull_kernel(
    mWS: cute.Tensor,
    mY: cute.Tensor,
    mS: cute.Tensor,
    Mrows: I32,
    R0: cutlass.Constexpr,
    PPT: cutlass.Constexpr,
    NT: cutlass.Constexpr,
    MT: cutlass.Constexpr,
    GMr: cutlass.Constexpr,
    SAVE: cutlass.Constexpr,
    PDL: cutlass.Constexpr,
):
    """One warp owns a complete gate/up row: every lane has four gate and four matching up values."""
    tid, _, _ = cute.arch.thread_idx()
    bid, _, _ = cute.arch.block_idx()
    wq = tid // 32
    lane = tid % 32
    rg = bid % 32
    rest = bid // 32
    rank = rest % 2
    i = rest // 2
    row = rg * 4 + wq
    t = R0 + i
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
    grow = (2 * mp + rank) * 128 + row
    raw_g = (lane // 16) * 32 + lane % 16
    if cutlass.const_expr(PDL):
        cute.arch.griddepcontrol_wait()
    if grow < Mrows:
        acc = cute.make_rmem_tensor(cute.make_layout((4, 2), stride=(1, 4)), F32)
        acc.fill(0.0)
        xb = cute.make_rmem_tensor(cute.make_layout((4, 2, PB), stride=(1, 4, 8)), F32)
        x4 = cute.make_rmem_tensor(cute.make_layout(4), F32)
        for p0 in cutlass.range_constexpr(0, PPT, PB):
            for b in cutlass.range_constexpr(PB):
                if p0 + b < PPT:
                    wrow = ((i * PPT + p0 + b) * 2 + rank) * 128 + row
                    cute.autovec_copy(
                        cute.local_tile(mWS[wrow, None], (4,), (raw_g,)), xb[None, 0, b]
                    )
                    cute.autovec_copy(
                        cute.local_tile(mWS[wrow, None], (4,), (raw_g + 16,)), xb[None, 1, b]
                    )
            for b in cutlass.range_constexpr(PB):
                if p0 + b < PPT:
                    for gu in cutlass.range_constexpr(2):
                        acc[None, gu].store(acc[None, gu].load() + xb[None, gu, b].load())
        if cutlass.const_expr(SAVE):
            cute.autovec_copy(
                acc[None, 0], cute.local_tile(mS[grow, None], (4,), (nbt * 64 + lane,))
            )
            cute.autovec_copy(
                acc[None, 1], cute.local_tile(mS[grow, None], (4,), (nbt * 64 + 32 + lane,))
            )
        for e in cutlass.range_constexpr(4):
            gt = acc[e, 0]
            x4[e] = (
                gt * cute.arch.rcp_approx(F32(1.0) + cute.math.exp(-gt, fastmath=True)) * acc[e, 1]
            )
        cute.autovec_copy(x4, cute.local_tile(mY[grow, None], (4,), (nbt * 32 + lane,)))
    cute.arch.griddepcontrol_wait()


@cute.jit
def _fix_host(
    mWS: cute.Tensor,
    mY: cute.Tensor,
    mS: cute.Tensor,
    mGq: cute.Tensor,
    mGk: cute.Tensor,
    Mrows: I32,
    R0: cutlass.Constexpr,
    PPT: cutlass.Constexpr,
    NT: cutlass.Constexpr,
    MT: cutlass.Constexpr,
    GMr: cutlass.Constexpr,
    ntile: I32,
    eps: F32,
    stream,
    MODE: cutlass.Constexpr,
    SAVE: cutlass.Constexpr,
    GWB: cutlass.Constexpr,
    HQ: cutlass.Constexpr,
    PDL: cutlass.Constexpr,
    SCAT: cutlass.Constexpr,
):
    if cutlass.const_expr(MODE == 2):
        _fix_gatefull_kernel(mWS, mY, mS, Mrows, R0, PPT, NT, MT, GMr, SAVE, PDL).launch(
            grid=(ntile * 64, 1, 1),
            block=(128, 1, 1),
            stream=stream,
            min_blocks_per_mp=8,
            use_pdl=PDL,
        )
    else:
        _fix_kernel(
            mWS, mY, mS, mGq, mGk, Mrows, R0, PPT, NT, MT, GMr, eps, MODE, SAVE, GWB, HQ, PDL, SCAT
        ).launch(
            grid=(ntile * 128, 1, 1),
            block=(128, 1, 1),
            stream=stream,
            min_blocks_per_mp=12,
            use_pdl=PDL,
        )


_CACHE = {}


def run(
    ws, y, ys, g_q, g_k, M, R0, PPT, NT, MT, gmr, ntile, eps, MODE, GWB, HQ, pdl, scatter=False
):
    """Sum the ``PPT`` pieces of remainder pair tiles ``R0 .. R0 + ntile - 1`` and store their epilogue outputs."""
    SAVE = ys is not None
    if ys is None:
        ys = y
    R0, PPT, NT, MT, gmr = map(int, (R0, PPT, NT, MT, gmr))
    key = (MODE, SAVE, GWB, HQ, R0, PPT, NT, MT, gmr, bool(pdl), bool(scatter), y.device.index)
    fn = _CACHE.get(key)
    if fn is None:
        m = cute.sym_int64(symbol="M")
        fws = make_fake_tensor(F32, (cute.sym_int64(), 256), stride=(256, 1), assumed_align=16)
        fy = make_fake_tensor(
            F32, (m, cute.sym_int64()), stride=(cute.sym_int64(divisibility=4), 1), assumed_align=16
        )
        fs = make_fake_tensor(
            F32, (m, cute.sym_int64()), stride=(cute.sym_int64(divisibility=4), 1), assumed_align=16
        )
        fg = [
            make_fake_tensor(F32, (cute.sym_int64(),), stride=(1,), assumed_align=16)
            for _ in range(2)
        ]
        stream = make_fake_stream(use_tvm_ffi_env_stream=True)
        fn = cute.compile(
            _fix_host,
            fws,
            fy,
            fs,
            *fg,
            I32(16),
            R0,
            PPT,
            NT,
            MT,
            gmr,
            I32(1),
            F32(1e-6),
            stream,
            MODE,
            SAVE,
            GWB,
            HQ,
            bool(pdl),
            bool(scatter),
            options="--enable-tvm-ffi",
        )
        _CACHE[key] = fn
    fn(ws, y, ys, g_q, g_k, int(M), int(ntile), float(eps))
