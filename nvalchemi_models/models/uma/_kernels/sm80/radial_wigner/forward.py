# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Size-general SM80 BF16x6 radial/Wigner with 96x96 tiles and shared visitors.
The two step kinds visit radial pairs (0,1,3) and (2,4,5), gathering each needed
x row once for three 32-channel radial segments. Three 32-row parked partitions
are owned by three visitor warps, beside four MMA warps and one cp.async producer.
Each partition has its own 160-thread handoff. Each visitor stages its 32 rows of
Wigner coefficients with coalesced cp.async copies at the tile boundary. The refill
uses eight compact row batches and overlaps the MMA prologue without a register
table for the next tile. Visitors read broadcast 128-bit shared vectors.
The tiles of the last partial wave are split into
short step ranges so the tail spreads over every SM.  No global radial allocation.
"""

from __future__ import annotations

import cuda.bindings.driver as cuda  # noqa: TCH002 - CuTe evaluates launch annotations.
import cutlass
import cutlass.cute as cute
import cutlass.memory
from cutlass.cute.nvgpu import cpasync, warp
from cutlass.experimental import primitives as prims

from nvalchemi_models._kernels.fastf32.bf16x6.decomposition import split_fp32_vector
from nvalchemi_models._kernels.fastf32.bf16x6.mma import accumulate_bf16x6_tile
from nvalchemi_models.models.uma._kernels.common.radial_wigner_math import ordered_dot

from ._barriers import barrier_arrive, barrier_sync
from .forward_common import (
    ACC_PITCH,
    BAR_FREE_A,
    BAR_FREE_B,
    BAR_FREE_C,
    BAR_FULL_A,
    BAR_FULL_B,
    BAR_FULL_C,
    BAR_MMA,
    BAR_NODE,
    BAR_RING,
    BM,
    BN,
    CH,
    EP_STEPS,
    G2S_THREADS,
    GROUPS,
    K_STEPS,
    KINDS,
    META,
    META_F,
    MMA_THREADS,
    NODE_THREADS,
    NSLOT,
    NSTEPS,
    PAIRS,
    PASS_THREADS,
    RING_THREADS,
    THREADS,
    WB_ROWBLK,
    WIG_W,
    X_ROWS,
    XWIN,
    _make_smem_layout,
    ld_global_cg_v4,
    st_global_cs_v4_pred,
)

STAGES = 2  # two K32 copy stages, consumed in ordered K16 slices
K_CHUNKS = CH // 32
WIG_PITCH = 36  # fp32 row pitch of the staged Wigner coefficients (35 + 1 pad, 16-byte rows)

# Per source/target pair: (first x row, number of x rows, [(out tensor, out row, wigner start), ...])
# Three radial pairs share one 32-channel gather window in each step.
COEF = ((0, 2), (10, 4))
# Interleave heavier five-row and lighter four-row visitors.


def _item_map(item, full_items, tail_ipt, tail_spp):
    """Work item -> (tile, first step, end step).  Items below `full_items` are whole tiles; the rest
    split each remaining tile into `tail_ipt` items of `tail_spp` consecutive steps."""
    kf = cutlass.max(item - full_items, 0)
    is_tail = cutlass.min(cutlass.max(item - full_items + 1, 0), 1)
    tt = kf // tail_ipt
    part = kf - tt * tail_ipt
    tile = item + is_tail * (full_items + tt - item)
    s_begin = is_tail * part * tail_spp
    s_end = s_begin + NSTEPS + is_tail * (tail_spp - NSTEPS)
    return tile, s_begin, s_end


def _issue_k32(tiled_g2s, thr_g2s, mWb2d, mWs2d, tBsB, rb, k32, slot):
    """cp.async the K32 chunk `k32` of all three planes of row block `rb` into `slot`."""
    t0 = cute.local_tile(mWb2d, (32, 32), (rb, k32))
    t1 = cute.local_tile(mWs2d, (32, 32), (rb, k32))
    t2 = cute.local_tile(mWs2d, (32, 32), (rb + WB_ROWBLK, k32))
    cute.copy(tiled_g2s, thr_g2s.partition_S(t0), tBsB[None, None, None, 3 * slot + 0])
    cute.copy(tiled_g2s, thr_g2s.partition_S(t1), tBsB[None, None, None, 3 * slot + 1])
    cute.copy(tiled_g2s, thr_g2s.partition_S(t2), tBsB[None, None, None, 3 * slot + 2])


def _ep_load(kind, sNode, mX4, tile_base, n_rows, ep_q, ep_r0, side, i, ca4, fX, fR):
    xr0, T = XWIN[kind]
    r = 4 * i + ep_r0
    fR[0] = r
    r_c = cutlass.min(r, n_rows - 1)
    node = cutlass.Int64(sNode[(side, r_c)])
    for j in range(T):
        v = ld_global_cg_v4(mX4[(node, xr0 + j, (None, ca4 + ep_q))].iterator)
        for q in range(4):
            fX[(j, q)] = v[q]


def _ep_compute(
    kind,
    sAcc4,
    sWig4,
    mM0v,
    mM1v,
    mM2v,
    tile_base,
    n_rows,
    ep_q,
    side,
    ca4,
    fX,
    fAcc,
    fR,
    biases,
    release_bar,
):
    xr0, _ = XWIN[kind]
    r = fR[0]
    e = cutlass.Int64(tile_base) + r
    flag = n_rows - r
    for seg in range(3):
        fAcc[(seg, None)].store(sAcc4[(r, (None, ep_q + 8 * seg))].load())
    if release_bar is not None:
        barrier_arrive(barrier_id=release_bar, number_of_threads=PASS_THREADS)
    needed = []
    for pair in KINDS[kind]:
        _, T, outs = PAIRS[pair]
        for _, _, w0 in outs:
            for j in range(T):
                if w0 + j not in needed:
                    needed.append(w0 + j)
    chunks = sorted({c // 4 for c in needed})  # noqa: C401 - Preserve CuTe staging.
    cvec = {}
    for c in chunks:
        cvec[c] = sWig4[(r, (None, c))].load()  # broadcast to the 8 lanes sharing the row
    coef = {}
    for c in needed:
        coef[c] = cvec[c // 4][c % 4]
    cq = ca4 + ep_q
    for seg, pair in enumerate(KINDS[kind]):
        first_x, T, outs = PAIRS[pair]
        rad = fAcc[(seg, None)].load() + biases[seg]
        for out_id, out_row, w0 in outs:
            rot = ordered_dot(
                tuple(fX[(first_x - xr0 + j, None)].load() for j in range(T)),
                tuple(coef[w0 + j] for j in range(T)),
                T,
            )
            val = rad * rot
            if out_id == 0:
                dst = mM0v[(e, out_row, side, (None, cq))]
            elif out_id == 1:
                dst = mM1v[(e, out_row, side, (None, cq))]
            else:
                dst = mM2v[(e, out_row, side, (None, cq))]
            st_global_cs_v4_pred(dst.iterator, val[0], val[1], val[2], val[3], flag)


def _ep_step(
    kind,
    sNode,
    sAcc4,
    sWig4,
    mX4,
    mM0v,
    mM1v,
    mM2v,
    tile_base,
    n_rows,
    ep_q,
    ep_r0,
    side,
    ca4,
    fXs,
    fAccs,
    fRs,
    biases,
):
    ns = NSLOT[kind]
    for i in range(ns - 1):
        _ep_load(
            kind,
            sNode,
            mX4,
            tile_base,
            n_rows,
            ep_q,
            ep_r0,
            side,
            i,
            ca4,
            fXs[i % ns],
            fRs[i % ns],
        )
    part = cute.arch.make_warp_uniform(ep_r0 // 32)
    barrier_sync(barrier_id=BAR_FULL_A + 2 * part, number_of_threads=PASS_THREADS)
    for i in range(EP_STEPS):
        ip = i + ns - 1
        if ip < EP_STEPS:
            _ep_load(
                kind,
                sNode,
                mX4,
                tile_base,
                n_rows,
                ep_q,
                ep_r0,
                side,
                ip,
                ca4,
                fXs[ip % ns],
                fRs[ip % ns],
            )
        release_bar = BAR_FREE_A + 2 * part if i == EP_STEPS - 1 else None
        _ep_compute(
            kind,
            sAcc4,
            sWig4,
            mM0v,
            mM1v,
            mM2v,
            tile_base,
            n_rows,
            ep_q,
            side,
            ca4,
            fXs[i % ns],
            fAccs[i % ns],
            fRs[i % ns],
            biases,
            release_bar,
        )


@cute.kernel
def fused_kernel(
    mSrc: cute.Tensor,  # (E, 128) f32
    mWb: cute.Tensor,  # (12*128*128,) bf16 flat view of weight_big
    mWs: cute.Tensor,  # (24*128*128,) bf16 flat view of weight_small
    mBias: cute.Tensor,  # (1536,) f32
    mX: cute.Tensor,  # (nodes, 9, 128) f32
    mEI: cute.Tensor,  # (2, E) i64
    mWig: cute.Tensor,  # (E, 35) f32
    mM0: cute.Tensor,  # (E, 768) f32
    mM1: cute.Tensor,  # (E, 1024) f32
    mM2: cute.Tensor,  # (E, 512) f32
    sA_layout: cute.Layout,
    sA_swz: cute.Swizzle,
    sB_layout: cute.Layout,
    sB_swz: cute.Swizzle,
    tiled_g2r: cute.TiledCopy,
    tiled_r2s: cute.TiledCopy,
    tiled_g2s: cute.TiledCopy,
    tiled_mma: cute.TiledMma,
    full_items: cutlass.Int32,
    tail_ipt: cutlass.Int32,
    tail_spp: cutlass.Int32,
):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    gdim, _, _ = cute.arch.grid_dim()
    E = mSrc.shape[0]
    nodes = mX.shape[0]
    num_tiles = (E + BM - 1) // BM
    # Work items: the first `full_items` items are whole tiles (16 steps); the tiles of the last partial
    # wave are split into `tail_ipt` items of `tail_spp` steps so the tail spreads over every SM.
    num_items = full_items + (num_tiles - full_items) * tail_ipt

    # ------------------------------------------------------------------ smem
    smem = cutlass.memory.SmemAllocator()
    sA0 = smem.allocate_tensor(cutlass.BFloat16, sA_layout, byte_alignment=1024, swizzle=sA_swz)
    sA1 = smem.allocate_tensor(cutlass.BFloat16, sA_layout, byte_alignment=1024, swizzle=sA_swz)
    sA2 = smem.allocate_tensor(cutlass.BFloat16, sA_layout, byte_alignment=1024, swizzle=sA_swz)
    sB = smem.allocate_tensor(cutlass.BFloat16, sB_layout, byte_alignment=1024, swizzle=sB_swz)
    sAcc = smem.allocate_tensor(
        cutlass.Float32,
        cute.make_layout((BM * ACC_PITCH,), stride=(1,)),
        byte_alignment=16,
    )
    sNodeAll = smem.allocate_tensor(
        cutlass.Int32,
        cute.make_layout((2, 2, BM), stride=(2 * BM, BM, 1)),
        byte_alignment=16,
    )
    sMeta = smem.allocate_tensor(
        cutlass.Int32,
        cute.make_layout((NSTEPS + 1, META_F), stride=(META_F, 1)),
        byte_alignment=16,
    )
    sWig = smem.allocate_tensor(
        cutlass.Float32,
        cute.make_layout((BM * WIG_PITCH,), stride=(1,)),
        byte_alignment=16,
    )
    sWig4 = cute.make_tensor(
        sWig.iterator,
        cute.make_layout((BM, (4, WIG_PITCH // 4)), stride=(WIG_PITCH, (1, 4))),
    )
    sAcc2 = cute.make_tensor(
        sAcc.iterator, cute.make_layout((BM, (2, BN // 2)), stride=(ACC_PITCH, (1, 2)))
    )
    sAcc4 = cute.make_tensor(
        sAcc.iterator, cute.make_layout((BM, (4, BN // 4)), stride=(ACC_PITCH, (1, 4)))
    )

    # step table (tile invariant, compile-time constants); row NSTEPS duplicates row 0 for lookahead
    if tidx == 0:
        for i in cutlass.range_constexpr(NSTEPS + 1):
            for f in cutlass.range_constexpr(META_F):
                sMeta[(i, f)] = cutlass.Int32(META[i % NSTEPS][f])
    cute.arch.barrier(barrier_id=0, number_of_threads=THREADS)

    # ------------------------------------------------ weight views for cp.async
    mWb2d = cute.make_tensor(mWb.iterator, cute.make_layout((GROUPS * CH, CH), stride=(CH, 1)))
    mWs2d = cute.make_tensor(mWs.iterator, cute.make_layout((2 * GROUPS * CH, CH), stride=(CH, 1)))

    # ------------------------------------------------ epilogue operand views
    mX4 = cute.make_tensor(
        mX.iterator,
        cute.make_layout((nodes, X_ROWS, (4, CH // 4)), stride=(X_ROWS * CH, CH, (1, 4))),
    )
    mBias4 = cute.make_tensor(
        mBias.iterator, cute.make_layout((GROUPS, (4, CH // 4)), stride=(CH, (1, 4)))
    )
    mM0v = cute.make_tensor(
        mM0.iterator,
        cute.make_layout((E, 3, 2, (4, CH // 4)), stride=(3 * 2 * CH, 2 * CH, CH, (1, 4))),
    )
    mM1v = cute.make_tensor(
        mM1.iterator,
        cute.make_layout((E, 4, 2, (4, CH // 4)), stride=(4 * 2 * CH, 2 * CH, CH, (1, 4))),
    )
    mM2v = cute.make_tensor(
        mM2.iterator,
        cute.make_layout((E, 2, 2, (4, CH // 4)), stride=(2 * 2 * CH, 2 * CH, CH, (1, 4))),
    )

    if tidx < MMA_THREADS:
        # =============================== MMA warps ===============================
        thr_g2r = tiled_g2r.get_slice(tidx)
        thr_r2s = tiled_r2s.get_slice(tidx)
        thr_mma = tiled_mma.get_slice(tidx)
        tCsA0 = thr_mma.partition_A(sA0)  # (MMA, MMA_M, MMA_K)
        tCsB = thr_mma.partition_B(sB)  # (MMA, MMA_N, MMA_K, 3*STAGES)
        a_sh = tCsA0[(None, None, 0)].shape
        b_sh = tCsB[(None, None, 0, 0)].shape
        # Retain each K16's fragments through every N slice, then reload in place.
        # No next-B0 bank is needed after the current K16's final product.
        fragA = [tiled_mma.make_fragment_A((a_sh[0], a_sh[1], 1)) for _ in range(3)]
        fragB = [tiled_mma.make_fragment_B((b_sh[0], b_sh[1], 1)) for _ in range(3)]

        cC = thr_mma.partition_C(
            cute.make_identity_tensor((BM, BN))
        )  # ((2,2), MMA_M, MMA_N) coords
        acc = cute.make_rmem_tensor(cC.shape, cutlass.Float32)
        MMA_M = cute.size(cC, mode=[1])
        MMA_N = cute.size(cC, mode=[2])
        partial = cute.make_rmem_tensor_like(cute.append_ones(acc[(None, None, 0)]))

        atom_ld = cute.make_copy_atom(warp.LdMatrix8x8x16bOp(False, 4), cutlass.BFloat16)
        tiled_ldA = cute.make_tiled_copy_A(atom_ld, tiled_mma)
        tiled_ldB = cute.make_tiled_copy_B(atom_ld, tiled_mma)
        thr_ldA = tiled_ldA.get_slice(tidx)
        thr_ldB = tiled_ldB.get_slice(tidx)
        sA_v = [
            thr_ldA.partition_S(sA0),
            thr_ldA.partition_S(sA1),
            thr_ldA.partition_S(sA2),
        ]  # (CPY, CPY_M, CPY_K)
        sB_v = thr_ldB.partition_S(sB)  # (CPY, CPY_N, CPY_K, 3*STAGES)
        fragA_v = [thr_ldA.retile(fragA[p]) for p in range(3)]
        fragB_v = [thr_ldB.retile(fragB[p]) for p in range(3)]

        # C-fragment coordinates (static structure, dynamic values) for parking the accumulator
        frag_row = []
        frag_cp = []
        for i in cutlass.range_constexpr(MMA_M):
            for hr in cutlass.range_constexpr(2):
                frag_row.append(cC[((0, hr), i, 0)][0])  # noqa: PERF401 - CuTe constexpr loop.
        for jn in cutlass.range_constexpr(MMA_N):
            frag_cp.append(cC[((0, 0), 0, jn)][1] // 2)  # noqa: PERF401 - CuTe constexpr loop.

        # B fragments of K16 0 of the very first step (slot 0 is the oldest pending group)
        barrier_sync(barrier_id=BAR_RING, number_of_threads=RING_THREADS)
        for p in cutlass.range_constexpr(3):
            cute.copy(tiled_ldB, sB_v[None, None, 0, p], fragB_v[p][None, None, 0])

        tcount = cutlass.Int32(0)
        for item in cutlass.range(bidx, num_items, gdim):
            n_item = item + gdim
            tile, s_begin, s_end = _item_map(item, full_items, tail_ipt, tail_spp)
            _, ns_begin, _ = _item_map(n_item, full_items, tail_ipt, tail_spp)
            tile_base = tile * BM
            n_rows = E - tile_base
            nbuf = tcount % 2
            sNode = sNodeAll[(nbuf, None, None)]
            has_more = n_item < num_items
            # ---- per-tile prologue (overlaps the epilogue warps' drain of the previous tile) ----
            barrier_sync(barrier_id=BAR_MMA, number_of_threads=MMA_THREADS)
            if (tidx < BM) & (tidx < n_rows):
                edge = cutlass.Int64(tile_base) + tidx
                sNode[(0, tidx)] = mEI[(0, edge)].to(cutlass.Int32)
                sNode[(1, tidx)] = mEI[(1, edge)].to(cutlass.Int32)
            # Match the two node buffers: nonblocking arrivals must not overtake one barrier phase.
            barrier_arrive(barrier_id=BAR_NODE + 2 * (tcount % 2), number_of_threads=NODE_THREADS)
            # issue all three source chunks first so the tile pays one DRAM latency, not three
            fSrcs = []
            for hh in cutlass.range_constexpr(3):
                gSrc = cute.local_tile(mSrc, (BM // 3, CH), (3 * cutlass.Int64(tile) + hh, 0))
                cSrc = cute.local_tile(
                    cute.make_identity_tensor(mSrc.shape),
                    (BM // 3, CH),
                    (3 * tile + hh, 0),
                )
                tSgS = thr_g2r.partition_S(gSrc)
                tScS = thr_g2r.partition_S(cSrc)
                fSrc = cute.make_fragment_like(tSgS)
                pred = cute.make_rmem_tensor(
                    cute.make_layout(
                        (
                            tSgS.shape[0][1],
                            cute.size(tSgS, mode=[1]),
                            cute.size(tSgS, mode=[2]),
                        ),
                        stride=(cute.size(tSgS, mode=[1]), 1, 0),
                    ),
                    cutlass.Boolean,
                )
                for rv in cutlass.range_constexpr(pred.shape[0]):
                    for m in cutlass.range_constexpr(pred.shape[1]):
                        pred[rv, m, 0] = cute.elem_less(tScS[((0, rv), m, 0)][0], E)
                fSrc.fill(0.0)
                cute.copy(tiled_g2r, tSgS, fSrc, pred=pred)
                fSrcs.append(fSrc)
            for hh in cutlass.range_constexpr(3):
                sA0h = cute.local_tile(sA0, (BM // 3, CH), (hh, 0))
                sA1h = cute.local_tile(sA1, (BM // 3, CH), (hh, 0))
                sA2h = cute.local_tile(sA2, (BM // 3, CH), (hh, 0))
                tA0s = thr_r2s.partition_D(sA0h)
                tA1s = thr_r2s.partition_D(sA1h)
                tA2s = thr_r2s.partition_D(sA2h)
                fA0 = cute.make_fragment_like(tA0s)
                fA1 = cute.make_fragment_like(tA1s)
                fA2 = cute.make_fragment_like(tA2s)
                vs = fSrcs[hh].load()
                p0, p1, p2 = split_fp32_vector(vs)
                cute.make_tensor(fA0.iterator, cute.make_layout(fSrcs[hh].shape)).store(p0)
                cute.make_tensor(fA1.iterator, cute.make_layout(fSrcs[hh].shape)).store(p1)
                cute.make_tensor(fA2.iterator, cute.make_layout(fSrcs[hh].shape)).store(p2)
                cute.copy(tiled_r2s, fA0, tA0s)
                cute.copy(tiled_r2s, fA1, tA1s)
                cute.copy(tiled_r2s, fA2, tA2s)
            barrier_sync(barrier_id=BAR_MMA, number_of_threads=MMA_THREADS)
            # A fragments of K16 step 0 of this tile (fragment set 0)
            for p in cutlass.range_constexpr(3):
                cute.copy(tiled_ldA, sA_v[p][None, None, 0], fragA_v[p][None, None, 0])

            for _si in cutlass.range(s_begin, s_end):
                acc.fill(0.0)
                for j in cutlass.range_constexpr(K_STEPS):
                    kn = (j + 1) % K_STEPS
                    bn_k = (j + 1) % 2
                    sn = 3 * (((j + 1) // 2) % STAGES)
                    # Same ring retirement: both halves of this K32 slot are in registers.
                    if cutlass.const_expr(j % 2 == 1):
                        barrier_sync(barrier_id=BAR_RING, number_of_threads=RING_THREADS)
                    # One 12-value N slice retains three independent M chains.
                    for n_repeat in cutlass.range_constexpr(MMA_N):
                        partial.fill(0.0)
                        accumulate_bf16x6_tile(
                            tiled_mma,
                            partial,
                            fragA[0][None, None, 0],
                            fragA[1][None, None, 0],
                            fragA[2][None, None, 0],
                            cute.append_ones(fragB[0][None, n_repeat, 0]),
                            cute.append_ones(fragB[1][None, n_repeat, 0]),
                            cute.append_ones(fragB[2][None, n_repeat, 0]),
                        )
                        total = cute.append_ones(acc[(None, None, n_repeat)])
                        for value_idx in cutlass.range_constexpr(cute.size(partial)):
                            coord = cute.idx2crd(value_idx, partial.shape)
                            total[coord] = cute.math.add(
                                total[coord],
                                partial[coord],
                                rounding=cute.math.RoundingMode.NEAREST_EVEN,
                                ftz=False,
                            )
                    # All current-K16 uses are complete. The next shared slice is
                    # ready by the unchanged ring handshake; B0 can be reused in place.
                    cute.copy(tiled_ldA, sA_v[2][None, None, kn], fragA_v[2][None, None, 0])
                    cute.copy(
                        tiled_ldB,
                        sB_v[None, None, bn_k, sn + 0],
                        fragB_v[0][None, None, 0],
                    )
                    cute.copy(
                        tiled_ldB,
                        sB_v[None, None, bn_k, sn + 2],
                        fragB_v[2][None, None, 0],
                    )
                    cute.copy(tiled_ldA, sA_v[1][None, None, kn], fragA_v[1][None, None, 0])
                    cute.copy(
                        tiled_ldB,
                        sB_v[None, None, bn_k, sn + 1],
                        fragB_v[1][None, None, 0],
                    )
                    cute.copy(tiled_ldA, sA_v[0][None, None, kn], fragA_v[0][None, None, 0])
                # One M repetition spans 32 edge rows across both M warp coordinates.
                for third in cutlass.range_constexpr(3):
                    barrier_sync(
                        barrier_id=(BAR_FREE_A, BAR_FREE_B, BAR_FREE_C)[third],
                        number_of_threads=PASS_THREADS,
                    )
                    for hr in cutlass.range_constexpr(2):
                        for jn in cutlass.range_constexpr(MMA_N):
                            sAcc2[(frag_row[2 * third + hr], (None, frag_cp[jn]))].store(
                                acc[((None, hr), third, jn)].load()
                            )
                    barrier_arrive(
                        barrier_id=(BAR_FULL_A, BAR_FULL_B, BAR_FULL_C)[third],
                        number_of_threads=PASS_THREADS,
                    )
            tcount = tcount + 1
    elif tidx < RING_THREADS:
        # A single producer moves all three segments while MMA consumes registers.
        thr_g2s = tiled_g2s.get_slice(tidx - MMA_THREADS)
        tBs = [
            thr_g2s.partition_D(cute.local_tile(sB, (32, 32, 3 * STAGES), (seg, 0, 0)))
            for seg in range(3)
        ]
        _, first, _ = _item_map(bidx, full_items, tail_ipt, tail_spp)
        rbs = [sMeta[(first, seg)] for seg in range(3)]
        for st in cutlass.range_constexpr(STAGES):
            for seg in cutlass.range_constexpr(3):
                _issue_k32(tiled_g2s, thr_g2s, mWb2d, mWs2d, tBs[seg], rbs[seg], st, st)
            cute.arch.cp_async_commit_group()
        cute.arch.cp_async_wait_group(1)  # chunk 0 complete; chunk 1 may still be in flight
        barrier_sync(barrier_id=BAR_RING, number_of_threads=RING_THREADS)
        for item in cutlass.range(bidx, num_items, gdim):
            n_item = item + gdim
            _, s_begin, s_end = _item_map(item, full_items, tail_ipt, tail_spp)
            _, ns_begin, _ = _item_map(
                n_item, full_items, tail_ipt, tail_spp
            )  # first step of this CTA's next item
            has_more = n_item < num_items
            for si in cutlass.range(s_begin, s_end):
                rbs = [sMeta[(si, seg)] for seg in range(3)]
                more_here = cutlass.min(s_end - (si + 1), 1)
                nsi = ns_begin + more_here * (si + 1 - ns_begin)
                nrbs = [sMeta[(nsi, seg)] for seg in range(3)]
                do_next = (si + 1 < s_end) | has_more
                for chunk in cutlass.range_constexpr(K_CHUNKS):
                    # Publish the following chunk and wait until MMA has copied both
                    # K16 halves of this chunk before recycling its shared slot.
                    cute.arch.cp_async_wait_group(0)
                    barrier_sync(barrier_id=BAR_RING, number_of_threads=RING_THREADS)
                    if cutlass.const_expr(chunk + STAGES < K_CHUNKS):
                        for seg in cutlass.range_constexpr(3):
                            _issue_k32(
                                tiled_g2s,
                                thr_g2s,
                                mWb2d,
                                mWs2d,
                                tBs[seg],
                                rbs[seg],
                                chunk + STAGES,
                                chunk % STAGES,
                            )
                    else:
                        if do_next:
                            for seg in cutlass.range_constexpr(3):
                                _issue_k32(
                                    tiled_g2s,
                                    thr_g2s,
                                    mWb2d,
                                    mWs2d,
                                    tBs[seg],
                                    nrbs[seg],
                                    chunk + STAGES - K_CHUNKS,
                                    chunk % STAGES,
                                )
                    cute.arch.cp_async_commit_group()
        cute.arch.cp_async_wait_group(0)
    else:
        # ============================= epilogue warps =============================
        et = tidx - RING_THREADS
        ep_q = et % 8  # quad within a 32-channel segment (lanes 8k..8k+7 share a row)
        lane = et % 32
        ep_part = cute.arch.make_warp_uniform(et // 32)
        ep_r0 = 32 * ep_part + lane // 8
        fXs = [cute.make_rmem_tensor((5, 4), cutlass.Float32) for _ in range(3)]
        fAccs = [cute.make_rmem_tensor((3, 4), cutlass.Float32) for _ in range(3)]
        fRs = [cute.make_rmem_tensor((1,), cutlass.Int32) for _ in range(3)]

        barrier_arrive(barrier_id=BAR_FREE_A + 2 * ep_part, number_of_threads=PASS_THREADS)
        tcount = cutlass.Int32(0)
        for item in cutlass.range(bidx, num_items, gdim):
            tile, s_begin, s_end = _item_map(item, full_items, tail_ipt, tail_spp)
            tile_base = tile * BM
            n_rows = E - tile_base
            sNode = sNodeAll[(tcount % 2, None, None)]
            # Consecutive lanes copy consecutive coefficients, without retaining a
            # next-tile register table across the Wigner arithmetic.
            for rg in cutlass.range(8, unroll=1):
                wr = 32 * ep_part + 4 * rg + lane // 8
                we = cutlass.min(tile_base + wr, E - 1)
                for k in cutlass.range_constexpr(5):
                    wc = 8 * k + ep_q
                    if wc < WIG_W:
                        prims.cp_async_shared_global(
                            (sWig.iterator + wr * WIG_PITCH + wc).llvm_ptr,
                            (mWig.iterator + cutlass.Int64(we) * WIG_W + wc).llvm_ptr,
                            4,
                            "ca",
                        )
            cute.arch.cp_async_commit_group()
            barrier_sync(barrier_id=BAR_NODE + 2 * (tcount % 2), number_of_threads=NODE_THREADS)
            cute.arch.cp_async_wait_group(0)
            cute.arch.sync_warp()
            for si in cutlass.range(s_begin, s_end):
                ga = sMeta[(si, 3)]
                gb = sMeta[(si, 4)]
                gc = sMeta[(si, 5)]
                ca4 = sMeta[(si, 6)]
                kind = sMeta[(si, 7)]
                side = sMeta[(si, 8)]
                biases = (
                    mBias4[(ga, (None, ca4 + ep_q))].load(),
                    mBias4[(gb, (None, ca4 + ep_q))].load(),
                    mBias4[(gc, (None, ca4 + ep_q))].load(),
                )
                if kind == 0:
                    _ep_step(
                        0,
                        sNode,
                        sAcc4,
                        sWig4,
                        mX4,
                        mM0v,
                        mM1v,
                        mM2v,
                        tile_base,
                        n_rows,
                        ep_q,
                        ep_r0,
                        side,
                        ca4,
                        fXs,
                        fAccs,
                        fRs,
                        biases,
                    )
                if kind == 1:
                    _ep_step(
                        1,
                        sNode,
                        sAcc4,
                        sWig4,
                        mX4,
                        mM0v,
                        mM1v,
                        mM2v,
                        tile_base,
                        n_rows,
                        ep_q,
                        ep_r0,
                        side,
                        ca4,
                        fXs,
                        fAccs,
                        fRs,
                        biases,
                    )
            # All lanes finished reading this partition before the next refill.
            cute.arch.sync_warp()
            tcount = tcount + 1


@cute.jit
def fused_fwd(
    mSrc: cute.Tensor,
    mWb: cute.Tensor,
    mWs: cute.Tensor,
    mBias: cute.Tensor,
    mX: cute.Tensor,
    mEI: cute.Tensor,
    mWig: cute.Tensor,
    mM0: cute.Tensor,
    mM1: cute.Tensor,
    mM2: cute.Tensor,
    num_ctas: cutlass.Int32,
    full_items: cutlass.Int32,
    tail_ipt: cutlass.Int32,
    tail_spp: cutlass.Int32,
    stream: cuda.CUstream,
):
    E = mSrc.shape[0]
    nodes = mX.shape[0]

    # Rebuild views with static inner extents (only E / nodes are dynamic).
    vSrc = cute.make_tensor(mSrc.iterator, cute.make_layout((E, CH), stride=(CH, 1)))
    vWb = cute.make_tensor(mWb.iterator, cute.make_layout((GROUPS * CH * CH,), stride=(1,)))
    vWs = cute.make_tensor(mWs.iterator, cute.make_layout((2 * GROUPS * CH * CH,), stride=(1,)))
    vBias = cute.make_tensor(mBias.iterator, cute.make_layout((GROUPS * CH,), stride=(1,)))
    vX = cute.make_tensor(
        mX.iterator, cute.make_layout((nodes, X_ROWS, CH), stride=(X_ROWS * CH, CH, 1))
    )
    vEI = cute.make_tensor(mEI.iterator, cute.make_layout((2, E), stride=(E, 1)))
    vWig = cute.make_tensor(mWig.iterator, cute.make_layout((E, WIG_W), stride=(WIG_W, 1)))
    vM0 = cute.make_tensor(mM0.iterator, cute.make_layout((E, 3 * 2 * CH), stride=(3 * 2 * CH, 1)))
    vM1 = cute.make_tensor(mM1.iterator, cute.make_layout((E, 4 * 2 * CH), stride=(4 * 2 * CH, 1)))
    vM2 = cute.make_tensor(mM2.iterator, cute.make_layout((E, 2 * 2 * CH), stride=(2 * 2 * CH, 1)))

    sA_layout, sA_swz = _make_smem_layout(BM, CH)
    sB_layout, sB_swz = _make_smem_layout(BN, 32, 3 * STAGES)

    # fp32 source tile gmem->rmem (128-bit), bf16 planes rmem->smem (128-bit): same TV layout.
    thr_a = cute.make_layout((MMA_THREADS // 16, 16), stride=(16, 1))
    val_a = cute.make_layout((1, 8), stride=(8, 1))
    atom_g2r = cute.make_copy_atom(
        cute.nvgpu.CopyUniversalOp(), cutlass.Float32, num_bits_per_copy=128
    )
    atom_r2s = cute.make_copy_atom(
        cute.nvgpu.CopyUniversalOp(), cutlass.BFloat16, num_bits_per_copy=128
    )
    tiled_g2r = cute.make_tiled_copy_tv(atom_g2r, thr_a, val_a)
    tiled_r2s = cute.make_tiled_copy_tv(atom_r2s, thr_a, val_a)

    # weights gmem->smem via cp.async: each 32-thread producer warp covers one 32x16 segment
    atom_g2s = cute.make_copy_atom(
        cpasync.CopyG2SOp(cache_mode=cute.nvgpu.LoadCacheMode.GLOBAL),
        cutlass.BFloat16,
        num_bits_per_copy=128,
    )
    thr_b = cute.make_layout((G2S_THREADS // 4, 4), stride=(4, 1))
    val_b = cute.make_layout((1, 8), stride=(8, 1))
    tiled_g2s = cute.make_tiled_copy_tv(atom_g2s, thr_b, val_b)

    op = warp.MmaF16BF16Op(cutlass.BFloat16, cutlass.Float32, (16, 8, 16))
    tiled_mma = cute.make_tiled_mma(op, cute.make_layout((2, 2, 1)), permutation_mnk=(32, 32, 16))

    num_tiles = (E + BM - 1) // BM
    # The same visitor splits incomplete waves, including batches smaller than
    # one SM wave; global addressing is wide for every system size.
    num_items = full_items + (num_tiles - full_items) * tail_ipt
    grid = cutlass.min(num_items, num_ctas)
    fused_kernel(
        vSrc,
        vWb,
        vWs,
        vBias,
        vX,
        vEI,
        vWig,
        vM0,
        vM1,
        vM2,
        sA_layout,
        sA_swz,
        sB_layout,
        sB_swz,
        tiled_g2r,
        tiled_r2s,
        tiled_g2s,
        tiled_mma,
        full_items,
        tail_ipt,
        tail_spp,
    ).launch(grid=(grid, 1, 1), block=(THREADS, 1, 1), stream=stream)


def _tail_schedule(num_tiles, grid):
    """Split the tiles of the last partial wave into step ranges: pick the steps-per-item that minimises
    the modelled tail time (per-item prologue ~0.5 step).  Schedule-only decision from shapes."""
    rem = num_tiles % grid
    full_items = num_tiles - rem
    if rem == 0:
        return full_items, 1, NSTEPS
    best = None
    for spp in (1, 2, 4, 8, 16):
        ipt = NSTEPS // spp
        rounds = -(-(rem * ipt) // grid)
        cost = rounds * (spp + 0.5)
        if best is None or cost < best[0] - 1e-9:
            best = (cost, ipt, spp)
    return full_items, best[1], best[2]
