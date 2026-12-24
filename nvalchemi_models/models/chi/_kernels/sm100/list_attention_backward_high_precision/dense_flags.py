# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import cutlass
import cutlass.cute as cute
import torch  # noqa: F401
from cutlass import Float32, Int32, Int64
from dense_common import key_match64, ld, mask_span64, st, warp_or

BK = 64
BQ = 64
CSR_TILE = 128
DFLG_NW = 8


@cute.kernel
def k_dflg(
    mHm: cute.Tensor,
    mAmask: cute.Tensor,
    mSid: cute.Tensor,
    mFlg: cute.Tensor,
    N: Int32,
    NR: Int32,
    row0: Int32,
    TR: Int32,
    HL: cutlass.Constexpr[int],
    WAIT_LAST: cutlass.Constexpr[bool] = False,
    WORDS_ONLY: cutlass.Constexpr[bool] = False,
    EARLY_RELEASE: cutlass.Constexpr[bool] = False,
):
    if cutlass.const_expr(not WAIT_LAST):
        cute.arch.griddepcontrol_wait()
    tidx, _, _ = cute.arch.thread_idx()
    lane = cute.arch.lane_idx()
    wi = cute.arch.warp_idx()
    kb, p, _ = cute.arch.block_idx()
    H = 2 * HL
    p64 = Int64(p)
    N64 = Int64(N)
    NR64 = Int64(NR)
    NKB = (N + BK - 1) // BK
    smem = cutlass.utils.SmemAllocator()
    s_ksd = smem.allocate_tensor(Int32, cute.make_layout(BK), byte_alignment=16)
    s_w = smem.allocate_tensor(Int32, cute.make_layout(DFLG_NW * HL), byte_alignment=16)
    if tidx < BK:
        jg = kb * BK + tidx
        ksd = Int32(-2)
        if jg < N:
            rowc = p64 * N64 + Int64(jg)
            if ld(mAmask, rowc) != 0:
                sd = ld(mSid, rowc)
                if sd >= 0:
                    ksd = sd
        s_ksd[tidx] = ksd
    cute.arch.barrier()
    rst = kb % TR
    words = cute.make_rmem_tensor(cute.make_layout(HL), Int32)
    words.fill(0)
    if cutlass.const_expr(not WORDS_ONLY):
        _, gyd, _ = cute.arch.grid_dim()
        sbase = Int64(gyd) * Int64(HL) * Int64(NKB) + (
            p64 * Int64(HL) * Int64(NKB) + Int64(kb)
        ) * Int64(2 * TR)
    for jst in cutlass.range(wi, 2 * TR, DFLG_NW):
        rb = jst % 2
        rt = jst // 2 + rst
        if rt >= TR:
            rt = rt - TR
        r0 = rt * CSR_TILE + rb * BQ + lane
        r1 = r0 + 32
        ok0 = False
        ok1 = False
        m0a = Int32(0)
        m0b = Int32(0)
        m1a = Int32(0)
        m1b = Int32(0)
        if r0 < NR:
            rowc0 = p64 * N64 + Int64(row0 + r0)
            sd0 = ld(mSid, rowc0)
            m0a, m0b = key_match64(s_ksd, sd0)
            ok0 = ld(mAmask, rowc0) != 0 and m0a | m0b != 0
        if r1 < NR:
            rowc1 = p64 * N64 + Int64(row0 + r1)
            sd1 = ld(mSid, rowc1)
            m1a, m1b = key_match64(s_ksd, sd1)
            ok1 = ld(mAmask, rowc1) != 0 and m1a | m1b != 0
        for hd in cutlass.range_constexpr(HL):
            hit0 = False
            hit1 = False
            if ok0:
                hit0 = ld(mHm, (p64 * NR64 + Int64(r0)) * Int64(H) + Int64(hd + HL)) != Float32(0.0)
            if ok1:
                hit1 = ld(mHm, (p64 * NR64 + Int64(r1)) * Int64(H) + Int64(hd + HL)) != Float32(0.0)
            rm0 = cute.arch.vote_ballot_sync(hit0)
            rm1 = cute.arch.vote_ballot_sync(hit1)
            if rm0 | rm1 != 0:
                if jst < 31:
                    words[hd] = words[hd] | Int32(1) << jst
            if cutlass.const_expr(not WORDS_ONLY):
                ka = Int32(0)
                kbw = Int32(0)
                if hit0:
                    ka = ka | m0a
                    kbw = kbw | m0b
                if hit1:
                    ka = ka | m1a
                    kbw = kbw | m1b
                ka = warp_or(ka)
                kbw = warp_or(kbw)
                r_lo, r_hi = mask_span64(rm0, rm1)
                c_lo, c_hi = mask_span64(ka, kbw)
                if lane == 0:
                    st(
                        mFlg,
                        sbase + Int64(hd) * Int64(NKB) * Int64(2 * TR) + Int64(jst),
                        r_lo | r_hi << 8 | c_lo << 16 | c_hi << 24,
                    )
    if lane < HL:
        s_w[wi * HL + lane] = words[lane]
    cute.arch.barrier()
    if tidx < HL:
        wd = Int32(0)
        for wq in cutlass.range_constexpr(DFLG_NW):
            wd = wd | s_w[wq * HL + tidx]
        if 2 * TR > 31:
            wd = wd | Int32(1) << 31
        st(mFlg, (p64 * Int64(HL) + Int64(tidx)) * Int64(NKB) + Int64(kb), wd)
    if cutlass.const_expr(EARLY_RELEASE):
        cute.arch.griddepcontrol_launch_dependents()
    if cutlass.const_expr(WAIT_LAST):
        cute.arch.griddepcontrol_wait()
