# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""SM90 persistent Conv1: BF16x6 RS-WGMMA, TMA, and fused gate epilogue.

SM90 Conv1 uses FP32 outer sums. The m=2 complex passes fold each K16, and m=0/1 fold each BK32.
Both complex 3M degrees park T0 in existing output slots.
"""

from __future__ import annotations

import threading

import torch

from nvalchemi_models._kernels.fastf32._compilation import compile_kernel
from nvalchemi_models.models.uma._kernels.conv1 import (
    CONV1_ACTIVATED_WIDTH,
    CONV1_ADJOINT_AUX_WIDTH,
    CONV1_GEMM_INPUT_WIDTHS,
    DEFAULT_CONV1_FORWARD_CTA_CAP_PER_SM,
    DEFAULT_CONV1_SCHEDULER_POLICY,
    CTACapPerSM,
    SchedulerPolicy,
)
from nvalchemi_models.models.uma._kernels.sm90.conv1.common import (
    CUTE_AVAILABLE,
    _device_info,
    _route_tiles_arg,
    _validate_alignment,
    _validate_common,
    _validate_tensor,
    _wait_for_pass_table,
)
from nvalchemi_models.models.uma._kernels.spec import UMA_S, UMASpec

if CUTE_AVAILABLE:
    import cutlass
    import cutlass.cute as cute
    from cuda.bindings.driver import CUstream
    from cutlass import BFloat16, Boolean, Float32, Int32, Int64
    from cutlass.cute.nvgpu import OperandMajorMode, cpasync, warpgroup
    from cutlass.cute.nvgpu.cache_policy import CachePolicy
    from cutlass.cute.nvgpu.warpgroup import OperandSource
    from cutlass.cute.runtime import from_dlpack, make_fake_stream
    from cutlass.experimental import primitives as prims
    from cutlass.memory import SmemAllocator

    PATH = 128
    BM = 128
    BK = 32
    KSTEPS = BK // 16  # k16 steps per stage (2)
    CH_PER_KB = PATH // BK  # stages per 128-wide K block (4)
    BSTAGES = 3  # weight ring depth (256 x 32 x 3 planes = 48 KB per stage)
    ASLOTS = 4  # activation ring: 4 single-box slots (128 x 32 FP32 = 16 KB each)
    NPLANE = 3
    BOX_BYTES = PATH * BK * 2  # 8192 (one 128-row half of one plane)
    A_BOX_BYTES = PATH * BK * 4  # 16384
    THREADS = 384
    PACKED = 60
    LD_OUT = 1152
    LD_AUX = 384
    GMEM = cutlass.AddressSpace.gmem
    CLUSTER = 2
    MCAST = True  # 2-CTA cluster multicast of the weight planes
    REGS_PRODUCER = 24
    REGS_CONSUMER = 240
    FIRST_SINGLE_PASS = 5  # Preserve original complex-pass IDs.
    NPASS = 14
    TF = 24  # ints per pass-table row

    # pass table columns
    F_SRC, F_COL0, F_COL1, F_NKB, F_WB0, F_WB1, F_NH = 0, 1, 2, 3, 4, 5, 6
    F_OP0 = 8  # per half h: op, out_col, aux_col, bias_col, gate_col, t0_col (6 ints)
    OP_GATE, OP_SILU, OP_GATED, OP_PARK, OP_SUB, OP_ADD = 0, 1, 2, 3, 4, 5

    def _pass_table():
        rows = []

        def half(op, outc=-1, auxc=-1, biasc=-1, gatec=-1, t0c=-1):
            return [op, outc, auxc, biasc, gatec, t0c]

        def row(src, col0, col1, nkb, wb0, wb1, nh, h0, h1=None):
            r = (
                [src, col0, col1, nkb, wb0, wb1, nh, 0]
                + h0
                + (h1 if h1 is not None else half(OP_PARK))
            )
            return r + [0] * (TF - len(r))

        # ---- five two-block descriptors, split into N128 passes below
        rows.append(
            row(
                0,
                0,
                -1,
                6,
                0,
                6,
                2,
                half(OP_GATE, auxc=0, biasc=0),
                half(OP_GATE, auxc=128, biasc=128),
            )
        )
        rows.append(
            row(
                0,
                0,
                -1,
                6,
                12,
                18,
                2,
                half(OP_SILU, outc=0, auxc=256, biasc=256),
                half(OP_GATED, outc=128, biasc=384, gatec=0),
            )
        )
        rows.append(row(1, 0, 512, 4, 30, 34, 2, half(OP_PARK, t0c=640), half(OP_PARK, t0c=768)))
        rows.append(
            row(
                1,
                512,
                -1,
                4,
                38,
                42,
                2,
                half(OP_SUB, outc=384, gatec=0, t0c=640),
                half(OP_SUB, outc=512, gatec=128, t0c=768),
            )
        )
        rows.append(
            row(
                1,
                0,
                -1,
                4,
                46,
                50,
                2,
                half(OP_ADD, outc=640, gatec=0, t0c=640),
                half(OP_ADD, outc=768, gatec=128, t0c=768),
            )
        )
        # ---- four descriptors that remain single-block N128 passes
        rows.append(row(0, 0, -1, 6, 24, -1, 1, half(OP_GATED, outc=256, biasc=512, gatec=128)))
        rows.append(row(2, 0, 256, 2, 54, -1, 1, half(OP_PARK, t0c=1024)))
        rows.append(row(2, 256, -1, 2, 56, -1, 1, half(OP_SUB, outc=896, gatec=128, t0c=1024)))
        rows.append(row(2, 0, -1, 2, 58, -1, 1, half(OP_ADD, outc=1024, gatec=128, t0c=1024)))
        # N128 passes reuse lower C for a partial and upper C for its total.
        for index in (0, 1, 2, 3, 4):
            second = rows[index].copy()
            second[F_WB0] = second[F_WB1]
            second[F_WB1], second[F_NH] = -1, 1
            second[F_OP0 : F_OP0 + 6] = second[F_OP0 + 6 : F_OP0 + 12]
            second[F_OP0 + 6 : F_OP0 + 12] = half(OP_PARK)
            rows[index][F_WB1], rows[index][F_NH] = -1, 1
            rows[index][F_OP0 + 6 : F_OP0 + 12] = half(OP_PARK)
            rows.append(second)
        assert len(rows) == NPASS  # noqa: S101 - Internal static schedule dimensions must agree.
        return rows

    TILE_STAGES = sum(
        r[F_NKB] * CH_PER_KB for r in _pass_table()
    )  # 240: split real and raw1 halves repeat A loads.

    def _sequences():
        """Per-cluster pass orders. Passes 0,9 (gates) come first; afterwards the groups {1,10,5} (raw0),
        {2,11,3,12,4,13} (raw1 halves) and {6,7,8} (raw2) are independent. Both complex groups park T0 in output slots.
        Different clusters run different orders so that their pass-boundary epilogue bursts and their
        two-box (real+imag) activation streams are spread in time instead of hitting L2/HBM simultaneously."""
        import itertools

        seqs = []
        for g1 in ([1, 10, 5], [5, 1, 10]):
            seqs.extend(
                [0, 9] + sum(perm, [])
                for perm in itertools.permutations((g1, [2, 11, 3, 12, 4, 13], [6, 7, 8]))
            )
        return seqs

    SEQS = _sequences()
    NSEQ = len(SEQS)  # 12
    SEQ_ROW0 = NPASS  # table rows NPASS .. NPASS+NSEQ-1 hold the sequences
    EPI_LOOK = 2  # epilogue register lookahead depth (chunks of gate / parked-T0 loads in flight)
    EPI_PFX = 1  # L1 line prefetch this many chunks beyond the register lookahead (0 = none)

    def _full_table():
        rows = _pass_table()
        for s in SEQS:
            rows.append(list(s) + [0] * (TF - NPASS))
        return rows

    # ----------------------------------------------------------------------------- scalar helpers
    def cvt_pack_bf16x2(hi, lo):
        """RNE pack: bits[31:16] = bf16(hi), bits[15:0] = bf16(lo)."""
        # prims.convert takes the high source first; saturation stays disabled.
        pair = cute.make_rmem_tensor(cute.make_layout((2,)), Float32)
        pair[0] = Float32(hi)
        pair[1] = Float32(lo)
        return prims.convert(pair.load(), BFloat16, rnd="rn").bitcast(Int32)[0]

    def bits_to_f32(i):
        return Int32(i).bitcast(Float32)

    def f32_view(base, elem_off, shape, stride):
        ptr = cute.make_ptr(Float32, base + Int64(elem_off) * 4, GMEM, assumed_align=8)
        return cute.make_tensor(ptr, cute.make_layout(shape, stride=stride))

    def s32_view(base, elem_off, shape, stride):
        ptr = cute.make_ptr(
            Float32, base + elem_off * 4, cutlass.AddressSpace.smem, assumed_align=8
        )
        return cute.make_tensor(ptr, cute.make_layout(shape, stride=stride))

    NBIAS = 640
    NTROWS = NPASS + NSEQ  # pass-table rows (14 passes + 12 sequences) mirrored into SMEM

    def ldg_v4h(addr, T, off, pol):
        """One-use epilogue loads retire at first L1 priority; retain the L2 policy."""
        ptr = cute.make_ptr(Float32, Int64(addr), GMEM, assumed_align=16)
        v = prims.load_ext(ptr, count=4, evict=prims.L1EvictKind.FIRST, l2_cache_hint=pol)
        for i in range(4):
            T[off + i] = v[i]

    def prefetch_l1(addr):
        """Pull the 128 B line at byte address addr into L1 (no registers held)."""
        prims.prefetch_l1(cute.make_ptr(Float32, Int64(addr), GMEM))

    def ex2_approx(x):
        return cute.math.exp2(Float32(x), approx=True, ftz=True)

    def rcp_approx(x):
        return cute.arch.rcp_approx(Float32(x))

    def lds_v4(addr, T, off):
        """T[off..off+3] = 16 B shared load at 32-bit shared byte address addr."""
        ptr = cute.make_ptr(Float32, Int32(addr), cutlass.AddressSpace.smem, assumed_align=16)
        v = prims.load_ext(ptr, count=4)
        for i in range(4):
            T[off + i] = v[i]

    def stg_v4h(addr, T, off, pol):
        """16 B global store (L2 cache-policy hint) of T[off..off+3] at byte address addr."""
        ptr = cute.make_ptr(Float32, Int64(addr), GMEM, assumed_align=16)
        values = cute.make_tensor(T.iterator + off, cute.make_layout((4,))).load()
        prims.store_ext(values, ptr, evict=prims.L1EvictKind.NOALLOCATE, l2_cache_hint=pol)

    def make_policy(kind: str):
        """Native 64-bit L2 eviction policy, kind in {evict_first, evict_last, evict_normal}."""
        priority = {
            "evict_first": cute.CacheEvictionPriority.EVICT_FIRST,
            "evict_last": cute.CacheEvictionPriority.EVICT_LAST,
            "evict_normal": cute.CacheEvictionPriority.EVICT_NORMAL,
        }[kind]
        policy = CachePolicy(fraction=1.0, primary_priority=priority)
        return Int64(policy.ir_value())

    @cute.jit
    def lds8(sA, r0: Int32, klane: Int32, box, F):
        """This thread's 8 FP32 A values of one k16 step via the swizzled SMEM tensor:
        rows (r0, r0+8) x cols (klane, klane+1, klane+8, klane+9) of box `box`, as four 8 B vectors."""
        sbox = sA[(None, None, box)]
        fl = cute.make_layout((1, 2), stride=(2, 1))
        for i in cutlass.range_constexpr(4):
            rr = r0 + 8 * (i % 2)
            kk = klane + 8 * (i // 2)
            tile = cute.local_tile(sbox, (1, 2), (rr, kk // 2))
            cute.autovec_copy(tile, cute.make_tensor(F.iterator + 2 * i, fl))

    @cute.jit
    def split8(F, Fb, has2: cutlass.Constexpr, Q0, Q1, Q2):
        """Three-piece RNE BF16 decomposition x = p0 + p1 + p2 of 8 FP32 values (plus imag partner)."""
        for q in cutlass.range_constexpr(4):
            x0 = F[2 * q]
            x1 = F[2 * q + 1]
            if cutlass.const_expr(has2):
                x0 = x0 + Fb[2 * q]
                x1 = x1 + Fb[2 * q + 1]
            p0 = cvt_pack_bf16x2(x1, x0)
            r0 = x0 - bits_to_f32(p0 << 16)
            r1 = x1 - bits_to_f32(p0 & Int32(-65536))
            p1 = cvt_pack_bf16x2(r1, r0)
            s0 = r0 - bits_to_f32(p1 << 16)
            s1 = r1 - bits_to_f32(p1 & Int32(-65536))
            p2 = cvt_pack_bf16x2(s1, s0)
            Q0[q] = p0
            Q1[q] = p1
            Q2[q] = p2

    @cute.jit
    def sigmoid(v):
        """1 / (1 + e^-v) with one ex2.approx and one rcp.approx (no range-scaling guard: the argument is >= 1)."""
        return rcp_approx(1.0 + ex2_approx(v * (-1.4426950408889634)))

    class Conv1:
        def __init__(self, routed: bool, mcast: bool = True):
            self.routed = routed
            self.mcast = (not routed) and mcast  # 2-CTA clusters with multicast weight loads

        # ------------------------------------------------------------------------------ host
        @cute.jit
        def __call__(
            self,
            m0,
            m1,
            m2,
            wb2,
            ws2,
            bias,
            tiles,
            output,
            aux,
            tbl,
            rows: Int32,
            ntiles: Int32,
            nb: Int32,
            grid_x: Int32,
            stream: CUstream,
            eligibility=None,
        ):
            mcast = self.mcast
            # Sigma row permutation of the packed weight blocks folded into the TMA descriptor: logical row
            # 16m + 8h + 2t + e of a block reads physical row 16m + 4t + 2h + e (modes e, t, h, m; K contiguous).
            # No per-call re-layout kernels and no temporary weight copies.
            sigma_big = cute.make_layout(
                ((2, 4, 2, 8 * nb), PATH),
                stride=((PATH, 4 * PATH, 2 * PATH, 16 * PATH), 1),
            )
            sigma_small = cute.make_layout(
                ((2, 4, 2, 16 * nb), PATH),
                stride=((PATH, 4 * PATH, 2 * PATH, 16 * PATH), 1),
            )
            wb2 = cute.make_tensor(wb2.iterator, sigma_big)
            ws2 = cute.make_tensor(ws2.iterator, sigma_small)
            atom = warpgroup.make_smem_layout_atom(warpgroup.SmemLayoutAtomKind.K_SW64, BFloat16)
            sb_layout = cute.tile_to_shape(
                atom, (PATH, BK, 2 * NPLANE * BSTAGES), order=(0, 1, 2)
            )  # TMA boxes
            sb256_layout = cute.tile_to_shape(
                atom, (2 * PATH, BK, NPLANE * BSTAGES), order=(0, 1, 2)
            )  # MMA view
            box_layout = cute.slice_(sb_layout, (None, None, 0))
            tma_op = (
                cpasync.CopyBulkTensorTileG2SMulticastOp()
                if mcast
                else cpasync.CopyBulkTensorTileG2SOp()
            )
            nmc = CLUSTER if mcast else 1
            tma_big, tt_big = cpasync.make_tiled_tma_atom(
                tma_op, wb2, box_layout, (PATH, BK), num_multicast=nmc
            )
            tma_small, tt_small = cpasync.make_tiled_tma_atom(
                tma_op, ws2, box_layout, (PATH, BK), num_multicast=nmc
            )
            a_atom = warpgroup.make_smem_layout_atom(warpgroup.SmemLayoutAtomKind.K_SW128, Float32)
            sa_layout = cute.tile_to_shape(a_atom, (PATH, BK, ASLOTS), order=(0, 1, 2))
            a_box = cute.slice_(sa_layout, (None, None, 0))
            tma_a0, tt_a0 = cpasync.make_tiled_tma_atom(
                cpasync.CopyBulkTensorTileG2SOp(), m0, a_box, (PATH, BK)
            )
            tma_a1, tt_a1 = cpasync.make_tiled_tma_atom(
                cpasync.CopyBulkTensorTileG2SOp(), m1, a_box, (PATH, BK)
            )
            tma_a2, tt_a2 = cpasync.make_tiled_tma_atom(
                cpasync.CopyBulkTensorTileG2SOp(), m2, a_box, (PATH, BK)
            )
            op256 = warpgroup.MmaF16BF16Op(
                BFloat16,
                Float32,
                (64, 2 * PATH, 16),
                OperandSource.RMEM,
                OperandMajorMode.K,
                OperandMajorMode.K,
            )
            op128 = warpgroup.MmaF16BF16Op(
                BFloat16,
                Float32,
                (64, PATH, 16),
                OperandSource.RMEM,
                OperandMajorMode.K,
                OperandMajorMode.K,
            )
            mma256 = cute.make_tiled_mma(op256, (1, 1, 1))
            mma128 = cute.make_tiled_mma(op128, (1, 1, 1))
            self.kernel(
                tma_big,
                tt_big,
                tma_small,
                tt_small,
                tma_a0,
                tt_a0,
                tma_a1,
                tt_a1,
                tma_a2,
                tt_a2,
                mma256,
                mma128,
                sb_layout,
                sb256_layout,
                sa_layout,
                bias,
                tiles,
                output,
                aux,
                tbl,
                rows,
                ntiles,
                nb,
                grid_x,
                eligibility,
            ).launch(
                grid=(grid_x, 1, 1),
                block=(THREADS, 1, 1),
                cluster=((CLUSTER if mcast else 1), 1, 1),
                min_blocks_per_mp=1,
                stream=stream,
            )

        # ------------------------------------------------------------------------------ MMA step
        @cute.jit
        def mma6(
            self,
            mma,
            acc,
            P0,
            P1,
            P2,
            bfrag,
            kk: cutlass.Constexpr,
            b0,
            stride: cutlass.Constexpr,
            accum,
        ):
            """Six retained products of one k16 step, least-significant band first.  Plane p of the
            current stage is fragment index b0 + p * stride."""
            atom = cute.make_mma_atom(mma.op)
            atom.set(warpgroup.Field.ACCUMULATE, accum)
            cute.gemm(atom, acc, P2[(None, None, 0)], bfrag[(None, None, kk, b0)], acc)  # a2*b0
            atom.set(warpgroup.Field.ACCUMULATE, True)
            cute.gemm(
                atom,
                acc,
                P1[(None, None, 0)],
                bfrag[(None, None, kk, b0 + stride)],
                acc,
            )  # a1*b1
            cute.gemm(
                atom,
                acc,
                P0[(None, None, 0)],
                bfrag[(None, None, kk, b0 + 2 * stride)],
                acc,
            )  # a0*b2
            cute.gemm(atom, acc, P1[(None, None, 0)], bfrag[(None, None, kk, b0)], acc)  # a1*b0
            cute.gemm(
                atom,
                acc,
                P0[(None, None, 0)],
                bfrag[(None, None, kk, b0 + stride)],
                acc,
            )  # a0*b1
            cute.gemm(atom, acc, P0[(None, None, 0)], bfrag[(None, None, kk, b0)], acc)  # a0*b0

        # ------------------------------------------------------------------------------ producers
        @cute.jit
        def producer_b(
            self,
            tma_big,
            tma_small,
            gbig,
            gsmall,
            sb_part,
            fullB,
            emptyB,
            mask,
            tbl,
            tiles,
            rows: Int32,
            ntiles: Int32,
            nb: Int32,
            grid_x: Int32,
            bid: Int32,
            rank: Int32,
            seq: Int32,
        ):
            """Warp 0: weight planes (three BF16 planes, one or two 128-column blocks) into the B ring."""
            mcast = self.mcast
            pol_b = make_policy("evict_last")  # weight planes are shared by every CTA
            g = Int32(0)  # global B stage counter (slot g % BSTAGES)
            if cutlass.const_expr(mcast):
                unit = bid // CLUSTER
                nunits = grid_x // CLUSTER
            else:
                unit = Int32(bid)
                nunits = grid_x
            nwork = (ntiles + CLUSTER - 1) // CLUSTER if mcast else ntiles
            while unit < nwork:
                valid = Int32(BM)
                route = Int32(0)
                if cutlass.const_expr(mcast):
                    tile = unit * CLUSTER + rank
                else:
                    tile = unit
                if cutlass.const_expr(self.routed):
                    valid = tiles[tile, 1]
                    route = tiles[tile, 2]
                if cutlass.const_expr(mcast) or valid > 0:
                    rb = route * PACKED
                    for i in cutlass.range(NPASS, unroll=1):
                        q = tbl[SEQ_ROW0 + seq, i]
                        nst = tbl[q, F_NKB] * CH_PER_KB
                        b_base0 = rb + tbl[q, F_WB0]
                        b_base1 = rb + tbl[q, F_WB1]
                        two = tbl[q, F_NH] == 2
                        txB = Int32(NPLANE * BOX_BYTES)
                        if two:
                            txB = Int32(2 * NPLANE * BOX_BYTES)
                        for st in cutlass.range(nst, unroll=1):
                            slotB = g % BSTAGES
                            cute.arch.mbarrier_wait(emptyB + slotB, ((g // BSTAGES) & 1) ^ 1)
                            with cute.arch.elect_one():
                                cute.arch.mbarrier_arrive_and_expect_tx(fullB + slotB, txB)
                            kb = st // CH_PER_KB
                            kk = st % CH_PER_KB
                            b0 = b_base0 + kb
                            box = slotB * (2 * NPLANE)  # [h0p0 h1p0 h0p1 h1p1 h0p2 h1p2]
                            cute.copy(
                                tma_big,
                                gbig[(None, b0, kk)],
                                sb_part[(None, box)],
                                tma_bar_ptr=fullB + slotB,
                                mcast_mask=mask,
                                cache_policy=pol_b,
                            )
                            cute.copy(
                                tma_small,
                                gsmall[(None, b0, kk)],
                                sb_part[(None, box + 2)],
                                tma_bar_ptr=fullB + slotB,
                                mcast_mask=mask,
                                cache_policy=pol_b,
                            )
                            cute.copy(
                                tma_small,
                                gsmall[(None, nb + b0, kk)],
                                sb_part[(None, box + 4)],
                                tma_bar_ptr=fullB + slotB,
                                mcast_mask=mask,
                                cache_policy=pol_b,
                            )
                            if two:
                                b1 = b_base1 + kb
                                cute.copy(
                                    tma_big,
                                    gbig[(None, b1, kk)],
                                    sb_part[(None, box + 1)],
                                    tma_bar_ptr=fullB + slotB,
                                    mcast_mask=mask,
                                    cache_policy=pol_b,
                                )
                                cute.copy(
                                    tma_small,
                                    gsmall[(None, b1, kk)],
                                    sb_part[(None, box + 3)],
                                    tma_bar_ptr=fullB + slotB,
                                    mcast_mask=mask,
                                    cache_policy=pol_b,
                                )
                                cute.copy(
                                    tma_small,
                                    gsmall[(None, nb + b1, kk)],
                                    sb_part[(None, box + 5)],
                                    tma_bar_ptr=fullB + slotB,
                                    mcast_mask=mask,
                                    cache_policy=pol_b,
                                )
                            g = g + 1
                unit = unit + nunits

        @cute.jit
        def _copy_routed_a(
            self, tma, coordinate_tensor, shared, row_begin, kc, slot, barrier, policy
        ):
            # TMA consumes element coordinates. Construct this local view inside
            # the helper so a loop never reassigns an existing CuTe tensor layout.
            tile = cute.local_tile(
                cute.domain_offset((row_begin, 0), coordinate_tensor),
                (PATH, BK),
                (None, None),
            )
            destination, source = cpasync.tma_partition(
                tma,
                0,
                cute.make_layout(1),
                cute.group_modes(shared, 0, 2),
                cute.group_modes(tile, 0, 2),
            )
            cute.copy(
                tma,
                source[(None, 0, kc)],
                destination[(None, slot)],
                tma_bar_ptr=barrier,
                cache_policy=policy,
            )

        @cute.jit
        def producer_a(
            self,
            tma_a0,
            tma_a1,
            tma_a2,
            ga0,
            ga1,
            ga2,
            sa_part,
            sA,
            tt_a0,
            tt_a1,
            tt_a2,
            fullA,
            emptyA,
            tbl,
            tiles,
            rows: Int32,
            ntiles: Int32,
            grid_x: Int32,
            bid: Int32,
            rank: Int32,
            seq: Int32,
        ):
            """Warp 1: FP32 activation boxes (128 x 32) into the A ring, one barrier per box, running
            independently of the weight ring (up to ASLOTS boxes ahead)."""
            mcast = self.mcast
            pol_a = make_policy("evict_first")  # activations stream through L2
            a = Int32(0)  # global A box counter (slot a % ASLOTS)
            if cutlass.const_expr(mcast):
                unit = bid // CLUSTER
                nunits = grid_x // CLUSTER
            else:
                unit = Int32(bid)
                nunits = grid_x
            nwork = (ntiles + CLUSTER - 1) // CLUSTER if mcast else ntiles
            while unit < nwork:
                valid = Int32(BM)
                if cutlass.const_expr(mcast):
                    tile = unit * CLUSTER + rank
                    row_begin = Int32(0)
                    if tile < ntiles:
                        row_begin = tile * BM
                else:
                    tile = unit
                    row_begin = tile * BM
                if cutlass.const_expr(self.routed):
                    row_begin = tiles[tile, 0]
                    valid = tiles[tile, 1]
                if cutlass.const_expr(mcast) or valid > 0:
                    arow = row_begin // BM
                    for i in cutlass.range(NPASS, unroll=1):
                        q = tbl[SEQ_ROW0 + seq, i]
                        src = tbl[q, F_SRC]
                        col0 = tbl[q, F_COL0]
                        col1 = tbl[q, F_COL1]
                        nst = tbl[q, F_NKB] * CH_PER_KB
                        has2 = col1 >= 0
                        kc0 = col0 // BK
                        kc1 = col1 // BK
                        nbox = Int32(1)
                        if has2:
                            nbox = Int32(2)
                        for st in cutlass.range(nst, unroll=1):
                            for bx in cutlass.range(nbox, unroll=1):
                                slot = a % ASLOTS
                                cute.arch.mbarrier_wait(emptyA + slot, ((a // ASLOTS) & 1) ^ 1)
                                with cute.arch.elect_one():
                                    cute.arch.mbarrier_arrive_and_expect_tx(
                                        fullA + slot, A_BOX_BYTES
                                    )
                                kc = kc0 + st
                                if bx == 1:
                                    kc = kc1 + st
                                if cutlass.const_expr(self.routed):
                                    if src == 0:
                                        self._copy_routed_a(
                                            tma_a0,
                                            tt_a0,
                                            sA,
                                            row_begin,
                                            kc,
                                            slot,
                                            fullA + slot,
                                            pol_a,
                                        )
                                    elif src == 1:
                                        self._copy_routed_a(
                                            tma_a1,
                                            tt_a1,
                                            sA,
                                            row_begin,
                                            kc,
                                            slot,
                                            fullA + slot,
                                            pol_a,
                                        )
                                    else:
                                        self._copy_routed_a(
                                            tma_a2,
                                            tt_a2,
                                            sA,
                                            row_begin,
                                            kc,
                                            slot,
                                            fullA + slot,
                                            pol_a,
                                        )
                                else:
                                    if src == 0:
                                        cute.copy(
                                            tma_a0,
                                            ga0[(None, arow, kc)],
                                            sa_part[(None, slot)],
                                            tma_bar_ptr=fullA + slot,
                                            cache_policy=pol_a,
                                        )
                                    elif src == 1:
                                        cute.copy(
                                            tma_a1,
                                            ga1[(None, arow, kc)],
                                            sa_part[(None, slot)],
                                            tma_bar_ptr=fullA + slot,
                                            cache_policy=pol_a,
                                        )
                                    else:
                                        cute.copy(
                                            tma_a2,
                                            ga2[(None, arow, kc)],
                                            sa_part[(None, slot)],
                                            tma_bar_ptr=fullA + slot,
                                            cache_policy=pol_a,
                                        )
                                a = a + 1
                unit = unit + nunits

        # ------------------------------------------------------------------------------ epilogue
        @cute.jit
        def epi_pass(
            self,
            acc,
            wide: cutlass.Constexpr,
            k0: cutlass.Constexpr,
            k1: cutlass.Constexpr,
            g,
            tq,
            peer,
            emptyB,
            outc0,
            auxc0,
            biasc0,
            gatec0,
            t0c0,
            outc1,
            auxc1,
            biasc1,
            gatec1,
            t0c1,
            klane,
            row0,
            rowc0,
            rowc1,
            row_end,
            obase,
            abase,
            bbase,
            pol_keep,
            pol_stream,
            cache_t0: cutlass.Constexpr,
            tcache,
        ):
            """Fused epilogue of one pass as ONE software pipeline over all its column chunks
            (16 chunks for m64n256, 8 for m64n128; chunk = 8 columns of one row fragment of one 128-column
            half).  With the sigma row permutation of the weight blocks, accumulator element 4j+2rs+kp
            (j = 4q + 2p + i//2, kp = i%2) is output column 32q + 16p + 4t + i, so every gate / T0 / bias
            load and every output store is one 16-byte vector.  Gate / parked-T0 loads run EPI_LOOK chunks
            ahead in registers (their lines L1-prefetched EPI_PFX chunks earlier); the first EPI_LOOK chunks
            are issued before the accumulator drain."""
            nch = 16 if wide else 8
            nb = (
                EPI_LOOK + 1
            )  # register buffers: EPI_LOOK chunks in flight + the one being consumed
            pfd = (
                EPI_LOOK + EPI_PFX
            )  # L1 prefetch distance (chunks); its footprint must fit the ~20 KB of L1
            rows = (row0, row0 + 8)
            rowc = (rowc0, rowc1)
            kinds = (k0, k1)
            outc = (outc0, outc1)
            auxc = (auxc0, auxc1)
            biasc = (biasc0, biasc1)
            gatec = (gatec0, gatec1)
            t0c = (t0c0, t0c1)
            ecol = (
                2 * klane
            )  # = 4t: first of this thread's 4 contiguous columns per 16-column group
            gb = cute.make_rmem_tensor((max(nb, 1) * 8,), Float32)
            tb = cute.make_rmem_tensor((max(nb, 1) * 8,), Float32)
            bb = cute.make_rmem_tensor((8,), Float32)

            def chunk(c):
                return c // 8, (c // 4) % 2, c % 4  # half, row fragment, column quad

            def need(kind):
                return (
                    kind in (OP_GATED, OP_SUB, OP_ADD),
                    kind in (OP_SUB, OP_ADD) and not cache_t0,
                    kind in (OP_GATE, OP_SILU, OP_GATED),
                )

            def gaddr_of(c):
                h, rs, q = chunk(c)
                return abase + Int64(rowc[rs] * LD_AUX + gatec[h] + 32 * q + ecol) * 4

            def taddr_of(c):
                h, rs, q = chunk(c)
                return obase + Int64(rowc[rs] * LD_OUT + t0c[h] + 32 * q + ecol) * 4

            def pf_l1(c):
                # the thread's two 16 B pieces of a chunk sit in ONE 128 B line (row base, gate/T0 column base
                # and 32q*4 are all multiples of 128 B): one prefetch per chunk per operand
                h, rs, q = chunk(c)
                ng, nt, _ = need(kinds[h])
                if cutlass.const_expr(ng):
                    prefetch_l1(gaddr_of(c))
                if cutlass.const_expr(nt):
                    prefetch_l1(taddr_of(c))

            def load(c):
                h, rs, q = chunk(c)
                kind = kinds[h]
                ng, nt, _ = need(kind)
                slot = (c % nb) * 8
                if cutlass.const_expr(ng):
                    gaddr = gaddr_of(c)
                    ldg_v4h(gaddr, gb, slot, pol_keep)
                    ldg_v4h(gaddr + 64, gb, slot + 4, pol_keep)
                if cutlass.const_expr(nt):
                    taddr = taddr_of(c)
                    # SUB is the first re-read of T0 (keep it), ADD the last one (let it stream out)
                    tpol = pol_keep if kind == OP_SUB else pol_stream
                    ldg_v4h(taddr, tb, slot, tpol)
                    ldg_v4h(taddr + 64, tb, slot + 4, tpol)

            if cutlass.const_expr(EPI_PFX > 0):
                for c in cutlass.range_constexpr(min(pfd, nch)):
                    pf_l1(c)
            for c in cutlass.range_constexpr(min(EPI_LOOK, nch)):
                load(c)
            warpgroup.wait_group(0)
            # Snapshot the completed FP32 total after the original epilogue drain.
            completed_acc = acc.load()
            if tq == 0:
                cute.arch.mbarrier_arrive(emptyB + ((g - 1) % BSTAGES))
                if cutlass.const_expr(self.mcast):
                    cute.arch.mbarrier_arrive(
                        emptyB + ((g - 1) % BSTAGES), peer_cta_rank_in_cluster=peer
                    )
            for c in cutlass.range_constexpr(nch):
                if cutlass.const_expr(EPI_PFX > 0 and c + pfd < nch):
                    pf_l1(c + pfd)
                if cutlass.const_expr(c + EPI_LOOK < nch):
                    load(c + EPI_LOOK)
                h, rs, q = chunk(c)
                kind = kinds[h]
                hoff = 64 * h
                ng, nt, nbias = need(kind)
                slot = (c % nb) * 8
                if cutlass.const_expr(nbias):
                    baddr = bbase + (biasc[h] + 32 * q + ecol) * 4
                    lds_v4(baddr, bb, 0)
                    lds_v4(baddr + 64, bb, 4)
                o1 = cute.make_rmem_tensor((8,), Float32)
                o2 = cute.make_rmem_tensor((8,), Float32)
                for p in cutlass.range_constexpr(2):  # 16 B piece: j = 4q + 2p + i // 2, kp = i % 2
                    for i in cutlass.range_constexpr(4):
                        j = 4 * q + 2 * p + i // 2
                        kp = i % 2
                        fi = (
                            4 * j + 2 * rs + kp
                        )  # fragment-order index (also used by the optional T0 cache mode)
                        a = completed_acc[hoff + fi]
                        e = 4 * p + i
                        if cutlass.const_expr(kind == OP_GATE):
                            o1[e] = sigmoid(a + bb[e])
                        elif cutlass.const_expr(kind == OP_SILU):
                            v0 = a + bb[e]
                            sg = sigmoid(v0)
                            o1[e] = v0 * sg
                            o2[e] = sg * (1.0 + v0 * (1.0 - sg))
                        elif cutlass.const_expr(kind == OP_GATED):
                            o1[e] = (a + bb[e]) * gb[slot + e]
                        elif cutlass.const_expr(kind == OP_PARK):
                            if cutlass.const_expr(cache_t0):
                                tcache[fi] = (
                                    a  # optional cache mode; active passes use output-slot T0
                                )
                            else:
                                o1[e] = a
                        elif cutlass.const_expr(kind == OP_SUB):
                            if cutlass.const_expr(cache_t0):
                                o1[e] = (tcache[fi] - a) * gb[slot + e]
                            else:
                                o1[e] = (tb[slot + e] - a) * gb[slot + e]
                        else:
                            if cutlass.const_expr(cache_t0):
                                o1[e] = (tcache[fi] + a) * gb[slot + e]
                            else:
                                o1[e] = (tb[slot + e] + a) * gb[slot + e]
                if cutlass.const_expr(kind == OP_PARK and cache_t0):
                    pass
                elif rows[rs] < row_end:
                    row = rows[rs]
                    if cutlass.const_expr(kind == OP_GATE):
                        addr = abase + Int64(row * LD_AUX + auxc[h] + 32 * q + ecol) * 4
                        stg_v4h(addr, o1, 0, pol_keep)
                        stg_v4h(addr + 64, o1, 4, pol_keep)
                    elif cutlass.const_expr(kind == OP_SILU):
                        addr = obase + Int64(row * LD_OUT + outc[h] + 32 * q + ecol) * 4
                        addr2 = abase + Int64(row * LD_AUX + auxc[h] + 32 * q + ecol) * 4
                        stg_v4h(addr, o1, 0, pol_stream)
                        stg_v4h(addr + 64, o1, 4, pol_stream)
                        stg_v4h(addr2, o2, 0, pol_stream)
                        stg_v4h(addr2 + 64, o2, 4, pol_stream)
                    elif cutlass.const_expr(kind == OP_PARK):
                        addr = obase + Int64(row * LD_OUT + t0c[h] + 32 * q + ecol) * 4
                        stg_v4h(addr, o1, 0, pol_keep)
                        stg_v4h(addr + 64, o1, 4, pol_keep)
                    else:
                        addr = obase + Int64(row * LD_OUT + outc[h] + 32 * q + ecol) * 4
                        stg_v4h(addr, o1, 0, pol_stream)
                        stg_v4h(addr + 64, o1, 4, pol_stream)

        @cute.jit
        def epilogue(
            self,
            acc,
            wide: cutlass.Constexpr,
            q,
            g,
            tq,
            peer,
            emptyB,
            tbl,
            klane,
            row0,
            rowc0,
            rowc1,
            row_end,
            obase,
            abase,
            bbase,
            pol_keep,
            pol_stream,
            tcache,
        ):
            """Uniform dispatch on the pass index: one static pipeline body per distinct epilogue kind."""
            p = (
                tbl[q, F_OP0 + 1],
                tbl[q, F_OP0 + 2],
                tbl[q, F_OP0 + 3],
                tbl[q, F_OP0 + 4],
                tbl[q, F_OP0 + 5],
                tbl[q, F_OP0 + 7],
                tbl[q, F_OP0 + 8],
                tbl[q, F_OP0 + 9],
                tbl[q, F_OP0 + 10],
                tbl[q, F_OP0 + 11],
            )
            ctx = (
                klane,
                row0,
                rowc0,
                rowc1,
                row_end,
                obase,
                abase,
                bbase,
                pol_keep,
                pol_stream,
            )
            if cutlass.const_expr(wide):
                if q == 0:
                    self.epi_pass(
                        acc,
                        True,
                        OP_GATE,
                        OP_GATE,
                        g,
                        tq,
                        peer,
                        emptyB,
                        *p,
                        *ctx,
                        False,
                        tcache,
                    )
                elif q == 1:
                    self.epi_pass(
                        acc,
                        True,
                        OP_SILU,
                        OP_GATED,
                        g,
                        tq,
                        peer,
                        emptyB,
                        *p,
                        *ctx,
                        False,
                        tcache,
                    )
                elif q == 2:
                    self.epi_pass(
                        acc,
                        True,
                        OP_PARK,
                        OP_PARK,
                        g,
                        tq,
                        peer,
                        emptyB,
                        *p,
                        *ctx,
                        False,
                        tcache,
                    )
                elif q == 3:
                    self.epi_pass(
                        acc,
                        True,
                        OP_SUB,
                        OP_SUB,
                        g,
                        tq,
                        peer,
                        emptyB,
                        *p,
                        *ctx,
                        False,
                        tcache,
                    )
                else:
                    self.epi_pass(
                        acc,
                        True,
                        OP_ADD,
                        OP_ADD,
                        g,
                        tq,
                        peer,
                        emptyB,
                        *p,
                        *ctx,
                        False,
                        tcache,
                    )
            else:
                if q == 0 or q == 9:
                    self.epi_pass(
                        acc,
                        False,
                        OP_GATE,
                        OP_GATE,
                        g,
                        tq,
                        peer,
                        emptyB,
                        *p,
                        *ctx,
                        False,
                        tcache,
                    )
                elif q == 1:
                    self.epi_pass(
                        acc,
                        False,
                        OP_SILU,
                        OP_SILU,
                        g,
                        tq,
                        peer,
                        emptyB,
                        *p,
                        *ctx,
                        False,
                        tcache,
                    )
                elif q == FIRST_SINGLE_PASS or q == 10:
                    self.epi_pass(
                        acc,
                        False,
                        OP_GATED,
                        OP_GATED,
                        g,
                        tq,
                        peer,
                        emptyB,
                        *p,
                        *ctx,
                        False,
                        tcache,
                    )
                elif q == 2 or q == 11:
                    self.epi_pass(
                        acc,
                        False,
                        OP_PARK,
                        OP_PARK,
                        g,
                        tq,
                        peer,
                        emptyB,
                        *p,
                        *ctx,
                        False,
                        tcache,
                    )
                elif q == 3 or q == 12:
                    self.epi_pass(
                        acc,
                        False,
                        OP_SUB,
                        OP_SUB,
                        g,
                        tq,
                        peer,
                        emptyB,
                        *p,
                        *ctx,
                        False,
                        tcache,
                    )
                elif q == 4 or q == 13:
                    self.epi_pass(
                        acc,
                        False,
                        OP_ADD,
                        OP_ADD,
                        g,
                        tq,
                        peer,
                        emptyB,
                        *p,
                        *ctx,
                        False,
                        tcache,
                    )
                elif q == FIRST_SINGLE_PASS + 1:
                    self.epi_pass(
                        acc,
                        False,
                        OP_PARK,
                        OP_PARK,
                        g,
                        tq,
                        peer,
                        emptyB,
                        *p,
                        *ctx,
                        False,
                        tcache,
                    )
                elif q == FIRST_SINGLE_PASS + 2:
                    self.epi_pass(
                        acc,
                        False,
                        OP_SUB,
                        OP_SUB,
                        g,
                        tq,
                        peer,
                        emptyB,
                        *p,
                        *ctx,
                        False,
                        tcache,
                    )
                else:
                    self.epi_pass(
                        acc,
                        False,
                        OP_ADD,
                        OP_ADD,
                        g,
                        tq,
                        peer,
                        emptyB,
                        *p,
                        *ctx,
                        False,
                        tcache,
                    )

        # ------------------------------------------------------------------------------ one pass
        @cute.jit
        def run_pass(
            self,
            mma,
            wide: cutlass.Constexpr,
            partial_sum: cutlass.Constexpr,
            acc,
            bfrag,
            fullB,
            emptyB,
            fullA,
            emptyA,
            g,
            a,
            q,
            qn,
            tbl,
            tq,
            peer,
            Q00,
            Q01,
            Q02,
            Q10,
            Q11,
            Q12,
            P00,
            P01,
            P02,
            P10,
            P11,
            P12,
            F,
            Fb,
            sA,
            r_in,
            klane,
            row0,
            rowc0,
            rowc1,
            row_end,
            obase,
            abase,
            bbase,
            last_pass,
            pol_keep,
            pol_stream,
            wg,
            skew,
            tcache,
        ):
            """Mainloop and epilogue of pass q. Only m=2 folds after the first K16.
            The retained wide mode uses stage*3+p; N128 uses 2*(stage*3+p). Invariant at step t:
            fragment set t%2 holds the BF16x3 split of step t. Returns the advanced stage counter.
            Partial mode sends its total directly to the epilogue without writing back acc."""
            Q = ((Q00, Q01, Q02), (Q10, Q11, Q12))
            P = ((P00, P01, P02), (P10, P11, P12))
            mma_acc = acc
            total = acc
            if cutlass.const_expr(partial_sum):
                # Retain the original pass-boundary drain. Keep the output,
                # ordinary FP32 total and async partial as distinct allocations.
                warpgroup.wait_group(0)
                total = cute.make_rmem_tensor(acc.layout, Float32)
                total.fill(0.0)
            split_k16 = tbl[q, F_SRC] == 2
            nst = tbl[q, F_NKB] * CH_PER_KB
            has2 = tbl[q, F_COL1] >= 0
            n_has2 = Boolean(False)
            if not last_pass:
                n_has2 = tbl[qn, F_COL1] >= 0
            fstride = 1 if wide else 2
            nbox = Int32(1)
            if has2:
                nbox = Int32(2)
            for st in cutlass.range(nst, unroll=1):
                if cutlass.const_expr(partial_sum):
                    # Reuse the async writer for both K16 groups in this stage.
                    mma_acc = cute.make_rmem_tensor(acc.layout, Float32)
                slotB = g % BSTAGES
                slotA = a % ASLOTS  # first box of this stage
                slotA2 = (a + 1) % ASLOTS  # second box (has2 only)
                cute.arch.mbarrier_wait(fullB + slotB, (g // BSTAGES) & 1)
                b0 = slotB * NPLANE if wide else slotB * (2 * NPLANE)
                in_pass = (st + 1) < nst
                for j in cutlass.range_constexpr(KSTEPS):
                    cur = j
                    nxb = 1 - j
                    if cutlass.const_expr(j == 0):
                        # one-time skew: consumer WG1 starts two stages behind WG0 so that pass epilogues of
                        # the two warpgroups never coincide (WG0 releases WG1 at stage 2 of its first pass)
                        if skew == 1:
                            if st == 2:
                                if wg == 0:
                                    cute.arch.barrier_arrive(barrier_id=1, number_of_threads=256)
                    warpgroup.fence()
                    if cutlass.const_expr(j == 0):
                        self.mma6(
                            mma,
                            mma_acc,
                            P[cur][0],
                            P[cur][1],
                            P[cur][2],
                            bfrag,
                            j,
                            b0,
                            fstride,
                            False if partial_sum else st != 0,
                        )
                    else:
                        self.mma6(
                            mma,
                            mma_acc,
                            P[cur][0],
                            P[cur][1],
                            P[cur][2],
                            bfrag,
                            j,
                            b0,
                            fstride,
                            (not split_k16) if partial_sum else True,
                        )
                    warpgroup.commit_group()
                    # ---- FP32 A of step t+1 -> registers (needs the A ring)
                    if cutlass.const_expr(j == 0):
                        lds8(sA, r_in, klane + 16, slotA, F)  # k16 #1 of this stage
                        if has2:
                            lds8(sA, r_in, klane + 16, slotA2, Fb)
                    else:
                        if in_pass or (not last_pass):
                            a1 = a + nbox  # first box of the next stage
                            slotA1 = a1 % ASLOTS
                            cute.arch.mbarrier_wait(fullA + slotA1, (a1 // ASLOTS) & 1)
                            lds8(sA, r_in, klane, slotA1, F)
                            h2n = has2 if in_pass else n_has2
                            if h2n:
                                a2 = a1 + 1
                                slotA3 = a2 % ASLOTS
                                cute.arch.mbarrier_wait(fullA + slotA3, (a2 // ASLOTS) & 1)
                                lds8(sA, r_in, klane, slotA3, Fb)
                    # The next A bank is free once the older group has retired.
                    # Every subtotal read below still drains the async writer.
                    warpgroup.wait_group(1)
                    if cutlass.const_expr(j == 0):
                        if st > 0:
                            if tq == 0:
                                cute.arch.mbarrier_arrive(emptyB + ((g - 1) % BSTAGES))
                                if cutlass.const_expr(self.mcast):
                                    cute.arch.mbarrier_arrive(
                                        emptyB + ((g - 1) % BSTAGES),
                                        peer_cta_rank_in_cluster=peer,
                                    )
                    # ---- split step t+1 into fragment set nxb
                    if cutlass.const_expr(j == 0):
                        if has2:
                            split8(F, Fb, True, Q[nxb][0], Q[nxb][1], Q[nxb][2])
                        else:
                            split8(F, Fb, False, Q[nxb][0], Q[nxb][1], Q[nxb][2])
                        # Every consumer warp must finish its shared A reads.
                        # A WGMMA wait does not make the other three warps'
                        # ordinary LDS reads complete before a single arrival.
                        cute.arch.sync_warp()
                        if tq % 32 == 0:
                            cute.arch.mbarrier_arrive(emptyA + slotA)
                            if has2:
                                cute.arch.mbarrier_arrive(emptyA + slotA2)
                    else:
                        if in_pass or (not last_pass):
                            h2 = has2 if in_pass else n_has2
                            if h2:
                                split8(F, Fb, True, Q[nxb][0], Q[nxb][1], Q[nxb][2])
                            else:
                                split8(F, Fb, False, Q[nxb][0], Q[nxb][1], Q[nxb][2])
                    if cutlass.const_expr(partial_sum and j == 0):
                        if split_k16:
                            warpgroup.wait_group(0)
                            first_half = mma_acc.load()
                            previous = total.load()
                            for i in cutlass.range_constexpr(64):
                                total[i] = cute.math.add(
                                    previous[i],
                                    first_half[i],
                                    rounding=cute.math.RoundingMode.NEAREST_EVEN,
                                    ftz=False,
                                )
                if cutlass.const_expr(partial_sum):
                    # Retire the final subtotal for this stage.
                    warpgroup.wait_group(0)
                    previous_total = total.load()
                    completed_partial = mma_acc.load()
                    for i in cutlass.range_constexpr(64):
                        total[i] = cute.math.add(
                            previous_total[i],
                            completed_partial[i],
                            rounding=cute.math.RoundingMode.NEAREST_EVEN,
                            ftz=False,
                        )
                g = g + 1
                a = a + nbox
            # ---- fused epilogue (drains the accumulator inside, after issuing its first prefetches).  Both
            # warpgroups run their epilogues concurrently: the 3-stage weight ring cannot absorb a serialized
            # epilogue of this length, so alternating them only adds ring stalls to the leading warpgroup.
            self.epilogue(
                total,
                wide,
                q,
                g,
                tq,
                peer,
                emptyB,
                tbl,
                klane,
                row0,
                rowc0,
                rowc1,
                row_end,
                obase,
                abase,
                bbase,
                pol_keep,
                pol_stream,
                tcache,
            )
            return g, a

        # ------------------------------------------------------------------------------ consumer
        @cute.jit
        def consumer(
            self,
            mma256,
            mma128,
            sB128,
            sB256,
            sA,
            tiles,
            bias,
            output,
            aux,
            tbl,
            fullB,
            emptyB,
            fullA,
            emptyA,
            rows: Int32,
            ntiles: Int32,
            grid_x: Int32,
            bid: Int32,
            tid: Int32,
            warp: Int32,
            lane: Int32,
            wgi: Int32,
            rank: Int32,
            peer: Int32,
            seq: Int32,
        ):
            wg = wgi - 1
            tq = tid % 128
            wq = warp % 4
            bfrag256 = mma256.make_fragment_B(  # noqa: F841 - Retain qualified traced fragment construction.
                mma256.get_slice(0).partition_B(sB256)
            )  # (V, 1, 2, 9)
            bfrag128 = mma128.make_fragment_B(
                mma128.get_slice(0).partition_B(sB128)
            )  # (V, 1, 2, 18)
            acc256 = cute.make_rmem_tensor(mma256.partition_shape_C((64, 2 * PATH)), Float32)
            # Layout view for N128 dispatch; partials and totals use separate fragments.
            acc128 = cute.make_tensor(
                acc256.iterator,
                cute.make_layout(((2, 2, 16), 1, 1), stride=((1, 2, 4), 0, 0)),
            )
            # Scratch for the retained T0-cache epilogue; partial totals live separately.
            tcache = cute.make_tensor(acc256.iterator + 64, cute.make_layout(64))
            alay = cute.make_layout(((2, 2, 2), 1, 1), stride=((1, 2, 4), 0, 0))
            # Native MMA fragments own the two A banks; packed Int32 tensors are writer views only.
            P00 = cute.make_rmem_tensor(alay, BFloat16)
            P01 = cute.make_rmem_tensor(alay, BFloat16)
            P02 = cute.make_rmem_tensor(alay, BFloat16)
            P10 = cute.make_rmem_tensor(alay, BFloat16)
            P11 = cute.make_rmem_tensor(alay, BFloat16)
            P12 = cute.make_rmem_tensor(alay, BFloat16)
            Q00 = cute.make_tensor(
                cute.recast_ptr(P00.iterator, dtype=Int32), cute.make_layout((4,))
            )
            Q01 = cute.make_tensor(
                cute.recast_ptr(P01.iterator, dtype=Int32), cute.make_layout((4,))
            )
            Q02 = cute.make_tensor(
                cute.recast_ptr(P02.iterator, dtype=Int32), cute.make_layout((4,))
            )
            Q10 = cute.make_tensor(
                cute.recast_ptr(P10.iterator, dtype=Int32), cute.make_layout((4,))
            )
            Q11 = cute.make_tensor(
                cute.recast_ptr(P11.iterator, dtype=Int32), cute.make_layout((4,))
            )
            Q12 = cute.make_tensor(
                cute.recast_ptr(P12.iterator, dtype=Int32), cute.make_layout((4,))
            )
            F = cute.make_rmem_tensor((8,), Float32)
            Fb = cute.make_rmem_tensor((8,), Float32)

            # this thread's first row inside the tile.  The eight fragment rows of a warp are permuted
            # (lane//4 rotated so one half-warp reads rows 0,2,4,6, SW128 128-byte rows) so that the four rows of one half-warp LDS.64 land on
            # disjoint shared-memory banks; the epilogue writes the very same rows, so results are identical.
            li = lane // 4
            r_in = wg * 64 + wq * 16 + ((li & 3) << 1) + (li >> 2)
            klane = (lane % 4) * 2
            pol_keep = make_policy(
                "evict_normal"
            )  # gates / parked T0: re-read within the tile (normal priority:
            # the evict_last class is reserved for the 5.8 MB of weights)
            pol_stream = make_policy("evict_first")  # final outputs: never re-read
            skew = Int32(1)
            obase = output.iterator.toint()
            abase = aux.iterator.toint()
            bbase = bias.iterator.toint()  # SMEM-resident bias copy

            mcast = self.mcast
            g = Int32(0)
            a = Int32(0)
            if cutlass.const_expr(mcast):
                unit = bid // CLUSTER
                nunits = grid_x // CLUSTER
            else:
                unit = Int32(bid)
                nunits = grid_x
            nwork = (ntiles + CLUSTER - 1) // CLUSTER if mcast else ntiles
            while unit < nwork:
                if cutlass.const_expr(mcast):
                    tile = unit * CLUSTER + rank
                    row_begin = Int32(0)
                    valid = Int32(0)
                    if tile < ntiles:
                        row_begin = tile * BM
                        valid = cutlass.min(Int32(BM), rows - row_begin)
                else:
                    tile = unit
                    row_begin = tile * BM
                    valid = cutlass.min(Int32(BM), rows - row_begin)
                if cutlass.const_expr(self.routed):
                    row_begin = tiles[tile, 0]
                    valid = tiles[tile, 1]
                if cutlass.const_expr(mcast) or valid > 0:
                    vmax = cutlass.max(valid - 1, Int32(0))
                    rc0 = cutlass.min(r_in, vmax)
                    rc1 = cutlass.min(r_in + 8, vmax)
                    row0 = row_begin + r_in
                    rowc0 = row_begin + rc0
                    rowc1 = row_begin + rc1
                    row_end = row_begin + valid
                    if skew == 1:
                        if wg == 1:
                            cute.arch.barrier(barrier_id=1, number_of_threads=256)
                    # prologue: pass 0 step 0 (m0, real only) from the tile's first A box
                    slotA0 = a % ASLOTS
                    cute.arch.mbarrier_wait(fullA + slotA0, (a // ASLOTS) & 1)
                    lds8(sA, r_in, klane, slotA0, F)
                    split8(F, Fb, False, Q00, Q01, Q02)
                    for i in cutlass.range(NPASS, unroll=1):
                        q = tbl[SEQ_ROW0 + seq, i]
                        qn = tbl[
                            SEQ_ROW0 + seq, i + 1
                        ]  # (padding 0 after the last pass; unused then)
                        last = i == NPASS - 1
                        g, a = self.run_pass(
                            mma128,
                            False,
                            True,
                            acc128,
                            bfrag128,
                            fullB,
                            emptyB,
                            fullA,
                            emptyA,
                            g,
                            a,
                            q,
                            qn,
                            tbl,
                            tq,
                            peer,
                            Q00,
                            Q01,
                            Q02,
                            Q10,
                            Q11,
                            Q12,
                            P00,
                            P01,
                            P02,
                            P10,
                            P11,
                            P12,
                            F,
                            Fb,
                            sA,
                            r_in,
                            klane,
                            row0,
                            rowc0,
                            rowc1,
                            row_end,
                            obase,
                            abase,
                            bbase,
                            last,
                            pol_keep,
                            pol_stream,
                            wg,
                            skew,
                            tcache,
                        )
                        skew = Int32(0)
                unit = unit + nunits

        # -------------------------------------------------------------------------- kernel body
        @cute.jit
        def _kernel_body(
            self,
            tma_big,
            tt_big,
            tma_small,
            tt_small,
            tma_a0,
            tt_a0,
            tma_a1,
            tt_a1,
            tma_a2,
            tt_a2,
            mma256,
            mma128,
            sb_layout,
            sb256_layout,
            sa_layout,
            bias,
            tiles,
            output,
            aux,
            tbl,
            rows: Int32,
            ntiles: Int32,
            nb: Int32,
            grid_x: Int32,
        ):
            tid, _, _ = cute.arch.thread_idx()
            bid, _, _ = cute.arch.block_idx()
            warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
            lane = cute.arch.lane_idx()
            wgi = cute.arch.make_warp_uniform(tid // 128)
            mcast = self.mcast
            rank = Int32(0)
            if cutlass.const_expr(mcast):
                rank = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
            peer = rank ^ 1
            mask = cutlass.Int16((1 << CLUSTER) - 1) if mcast else cutlass.Int16(0)
            if cutlass.const_expr(mcast):
                seq = cute.arch.make_warp_uniform(
                    (bid // CLUSTER) % NSEQ
                )  # both CTAs of a cluster share B
            else:
                seq = cute.arch.make_warp_uniform(bid % NSEQ)

            smem = SmemAllocator()
            fullB = smem.allocate_array(Int64, BSTAGES, byte_alignment=8)
            emptyB = smem.allocate_array(Int64, BSTAGES, byte_alignment=8)
            fullA = smem.allocate_array(Int64, ASLOTS, byte_alignment=8)
            emptyA = smem.allocate_array(Int64, ASLOTS, byte_alignment=8)
            sB_ptr = smem.allocate_array(
                BFloat16, 2 * PATH * BK * NPLANE * BSTAGES, byte_alignment=1024
            )
            sB128 = cute.make_tensor(
                cute.recast_ptr(sB_ptr, sb_layout.inner, dtype=BFloat16),
                sb_layout.outer,
            )
            sB256 = cute.make_tensor(
                cute.recast_ptr(sB_ptr, sb256_layout.inner, dtype=BFloat16),
                sb256_layout.outer,
            )
            sA = smem.allocate_tensor(
                Float32, sa_layout.outer, byte_alignment=1024, swizzle=sa_layout.inner
            )
            sBias = smem.allocate_tensor(Float32, cute.make_layout((NBIAS,)), byte_alignment=128)
            # SMEM mirror of the constant pass-schedule table: every per-pass parameter read (pass id, stage
            # count, column / weight-block bases, epilogue kinds and offsets) then costs one LDS instead of a
            # dependent chain of global round trips on the exposed pass-boundary path.
            sTbl = smem.allocate_tensor(
                Int32, cute.make_layout((NTROWS, TF), stride=(TF, 1)), byte_alignment=16
            )

            if warp == 0:
                with cute.arch.elect_one():
                    for i in cutlass.range_constexpr(BSTAGES):
                        cute.arch.mbarrier_init(fullB + i, 1)
                        cute.arch.mbarrier_init(emptyB + i, 2 * (CLUSTER if mcast else 1))
                    for i in cutlass.range_constexpr(ASLOTS):
                        cute.arch.mbarrier_init(fullA + i, 1)
                        cute.arch.mbarrier_init(emptyA + i, 8)
                cpasync.prefetch_descriptor(tma_big)
                cpasync.prefetch_descriptor(tma_small)
                cpasync.prefetch_descriptor(tma_a0)
                cpasync.prefetch_descriptor(tma_a1)
                cpasync.prefetch_descriptor(tma_a2)
            if wgi > 0:
                for i in cutlass.range(tid - 128, NBIAS, 256, unroll=1):
                    sBias[i] = bias[i]
            for i in cutlass.range(tid, NTROWS * TF, THREADS, unroll=1):
                sTbl[i // TF, i % TF] = tbl[i // TF, i % TF]
            cute.arch.mbarrier_init_fence()
            cute.arch.barrier()  # publish the SMEM bias copy to every consumer thread
            if cutlass.const_expr(mcast):
                cute.arch.cluster_arrive_relaxed()
                cute.arch.cluster_wait()
            else:
                cute.arch.barrier()

            gb = cute.local_tile(tt_big, (PATH, BK), (None, None))  # (128, BK, nb, CH_PER_KB)
            gs = cute.local_tile(tt_small, (PATH, BK), (None, None))
            one = cute.make_layout(1)
            cta_layout = cute.make_layout(CLUSTER if mcast else 1)
            sb_part, gbig = cpasync.tma_partition(
                tma_big,
                rank,
                cta_layout,
                cute.group_modes(sB128, 0, 2),
                cute.group_modes(gb, 0, 2),
            )
            _, gsmall = cpasync.tma_partition(
                tma_small,
                rank,
                cta_layout,
                cute.group_modes(sB128, 0, 2),
                cute.group_modes(gs, 0, 2),
            )
            gA0 = cute.local_tile(tt_a0, (PATH, BK), (None, None))
            gA1 = cute.local_tile(tt_a1, (PATH, BK), (None, None))
            gA2 = cute.local_tile(tt_a2, (PATH, BK), (None, None))
            sa_part, ga0 = cpasync.tma_partition(
                tma_a0, 0, one, cute.group_modes(sA, 0, 2), cute.group_modes(gA0, 0, 2)
            )
            _, ga1 = cpasync.tma_partition(
                tma_a1, 0, one, cute.group_modes(sA, 0, 2), cute.group_modes(gA1, 0, 2)
            )
            _, ga2 = cpasync.tma_partition(
                tma_a2, 0, one, cute.group_modes(sA, 0, 2), cute.group_modes(gA2, 0, 2)
            )

            if wgi == 0:
                cute.arch.setmaxregister_decrease(REGS_PRODUCER)
                if warp == 0:
                    self.producer_b(
                        tma_big,
                        tma_small,
                        gbig,
                        gsmall,
                        sb_part,
                        fullB,
                        emptyB,
                        mask,
                        sTbl,
                        tiles,
                        rows,
                        ntiles,
                        nb,
                        grid_x,
                        bid,
                        rank,
                        seq,
                    )
                elif warp == 1:
                    self.producer_a(
                        tma_a0,
                        tma_a1,
                        tma_a2,
                        ga0,
                        ga1,
                        ga2,
                        sa_part,
                        sA,
                        tt_a0,
                        tt_a1,
                        tt_a2,
                        fullA,
                        emptyA,
                        sTbl,
                        tiles,
                        rows,
                        ntiles,
                        grid_x,
                        bid,
                        rank,
                        seq,
                    )
            else:
                cute.arch.setmaxregister_increase(REGS_CONSUMER)
                self.consumer(
                    mma256,
                    mma128,
                    sB128,
                    sB256,
                    sA,
                    tiles,
                    sBias,
                    output,
                    aux,
                    sTbl,
                    fullB,
                    emptyB,
                    fullA,
                    emptyA,
                    rows,
                    ntiles,
                    grid_x,
                    bid,
                    tid,
                    warp,
                    lane,
                    wgi,
                    rank,
                    peer,
                    seq,
                )
            if cutlass.const_expr(mcast):
                cute.arch.cluster_arrive_relaxed()
                cute.arch.cluster_wait()

        # ------------------------------------------------------------------------------ kernel
        @cute.kernel
        def kernel(
            self,
            tma_big,
            tt_big,
            tma_small,
            tt_small,
            tma_a0,
            tt_a0,
            tma_a1,
            tt_a1,
            tma_a2,
            tt_a2,
            mma256,
            mma128,
            sb_layout,
            sb256_layout,
            sa_layout,
            bias,
            tiles,
            output,
            aux,
            tbl,
            rows: Int32,
            ntiles: Int32,
            nb: Int32,
            grid_x: Int32,
            eligibility=None,
        ):
            # The flag is invocation-wide, so this condition is uniform across
            # all CTAs and cluster peers. `None` folds to a direct body call.
            if cutlass.const_expr(eligibility is None) or eligibility[0] != 0:
                self._kernel_body(
                    tma_big,
                    tt_big,
                    tma_small,
                    tt_small,
                    tma_a0,
                    tt_a0,
                    tma_a1,
                    tt_a1,
                    tma_a2,
                    tt_a2,
                    mma256,
                    mma128,
                    sb_layout,
                    sb256_layout,
                    sa_layout,
                    bias,
                    tiles,
                    output,
                    aux,
                    tbl,
                    rows,
                    ntiles,
                    nb,
                    grid_x,
                )


_LOCK = threading.RLock()
_COMPILED = {}
_TABLES = {}
_TABLE_EVENTS = {}


def _table(device_index):
    table = _TABLES.get(device_index)
    if table is None:
        with _LOCK:
            table = _TABLES.get(device_index)
            if table is None:
                if torch.cuda.is_current_stream_capturing():
                    raise RuntimeError("warm up SM90 Conv1 before CUDA graph capture")
                table = torch.tensor(
                    _full_table(),
                    dtype=torch.int32,
                    device=torch.device("cuda", device_index),
                )
                ready = torch.cuda.Event()
                ready.record(torch.cuda.current_stream(device_index))
                _TABLE_EVENTS[device_index] = ready
                _TABLES[device_index] = table
    _wait_for_pass_table(device_index, _TABLE_EVENTS)
    return table


def _cute_2d(t):
    return from_dlpack(t.detach(), assumed_align=16, enable_tvm_ffi=True).mark_layout_dynamic(
        leading_dim=1
    )


def _cute_1d(t):
    return from_dlpack(t.detach(), assumed_align=16, enable_tvm_ffi=True).mark_layout_dynamic(
        leading_dim=0
    )


def _run_forward_out(
    m0,
    m1,
    m2,
    weight_big,
    weight_small,
    bias,
    row_tiles,
    output,
    auxiliary,
    *,
    routed,
    eligibility=None,
):
    rows = int(m0.shape[0])
    nb = int(weight_big.shape[0])
    if eligibility is not None:
        _validate_tensor(eligibility, name="eligibility", dtype=torch.int32, ndim=1)
        _validate_alignment(eligibility, name="eligibility")
        if tuple(eligibility.shape) != (1,):
            raise ValueError("eligibility must have shape [1]")
        if eligibility.device != m0.device:
            raise ValueError("eligibility and Conv1 tensors must share a CUDA device")
    if rows <= 0:
        return
    device_index, architecture, sm_count = _device_info(m0.device)
    with torch.cuda.device(device_index):
        ntiles = int(row_tiles.shape[0]) if routed else (rows + BM - 1) // BM
        if routed:
            grid_x = max(1, min(ntiles, sm_count))
        else:
            npairs = (ntiles + CLUSTER - 1) // CLUSTER
            grid_x = CLUSTER * max(1, min(npairs, sm_count // CLUSTER))
        wb2 = weight_big.view(nb * PATH, PATH)
        ws2 = weight_small.view(2 * nb * PATH, PATH)
        tbl = _table(device_index)
        tensors = tuple(
            t.detach() for t in (m0, m1, m2, wb2, ws2, bias, row_tiles, output, auxiliary, tbl)
        )
        eligibility_tensor = eligibility.detach() if eligibility is not None else None
        key = (
            device_index,
            architecture,
            routed,
            tuple(tuple(t.stride()) for t in tensors),
            eligibility_tensor is not None,
        )
        fn = _COMPILED.get(key)
        if fn is None:
            with _LOCK:
                fn = _COMPILED.get(key)
                if fn is None:
                    args = (
                        *(_cute_2d(t) for t in tensors[:5]),
                        _cute_1d(tensors[5]),
                        *(_cute_2d(t) for t in tensors[6:]),
                        Int32(rows),
                        Int32(ntiles),
                        Int32(nb),
                        Int32(grid_x),
                        make_fake_stream(use_tvm_ffi_env_stream=False),
                    )
                    if eligibility_tensor is not None:
                        args = args + (
                            from_dlpack(
                                eligibility_tensor,
                                assumed_align=16,
                                enable_tvm_ffi=True,
                            ),
                        )
                    fn = compile_kernel(
                        cute.compile, Conv1(routed, MCAST), *args, options="--enable-tvm-ffi"
                    )
                    _COMPILED[key] = fn
        stream = CUstream(torch.cuda.current_stream(device_index).cuda_stream)
        if eligibility_tensor is None:
            fn(*tensors, rows, ntiles, nb, grid_x, stream)
        else:
            fn(*tensors, rows, ntiles, nb, grid_x, stream, eligibility_tensor)


def run_conv1_forward(
    m0: torch.Tensor,
    m1: torch.Tensor,
    m2: torch.Tensor,
    weight_big_gnk: torch.Tensor,
    weight_small_gnk: torch.Tensor,
    bias: torch.Tensor,
    *,
    spec: UMASpec,
    block_k: int,
    row_tiles: torch.Tensor | None = None,
    route_count: int = 1,
    scheduler_policy: SchedulerPolicy = DEFAULT_CONV1_SCHEDULER_POLICY,
    forward_cta_cap_per_sm: CTACapPerSM = DEFAULT_CONV1_FORWARD_CTA_CAP_PER_SM,
    native_forward: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run the persistent Conv1 and select scaled FP16 on the device when safe."""
    if block_k != 32 or scheduler_policy != "balanced" or forward_cta_cap_per_sm != 2:
        raise ValueError(
            "SM90 Conv1 requires block_k=32, scheduler_policy='balanced', "
            "and forward_cta_cap_per_sm=2"
        )
    if spec is not UMA_S:
        raise ValueError("SM90 Conv1 currently supports only UMA-S")
    _validate_common(
        (
            ("m0", m0, CONV1_GEMM_INPUT_WIDTHS[0]),
            ("m1", m1, CONV1_GEMM_INPUT_WIDTHS[1]),
            ("m2", m2, CONV1_GEMM_INPUT_WIDTHS[2]),
        ),
        weight_big_gnk,
        weight_small_gnk,
        route_count=route_count,
        block_k=block_k,
        scheduler_policy=scheduler_policy,
    )
    _validate_tensor(bias, name="bias", dtype=torch.float32, ndim=1)
    _validate_alignment(bias, name="bias")
    if tuple(bias.shape) != (640,):
        raise ValueError("bias must have shape [640]")
    if bias.requires_grad:
        raise ValueError("bias must be frozen")
    if bias.device != m0.device:
        raise ValueError("bias and conv1 tensors must share a CUDA device")
    if forward_cta_cap_per_sm not in (1, 2, 3):
        raise ValueError("forward_cta_cap_per_sm must be 1, 2, or 3")
    if block_k == 64 and forward_cta_cap_per_sm != 1:
        raise ValueError("forward_cta_cap_per_sm > 1 requires block_k=32")

    rows = int(m0.shape[0])
    routed = row_tiles is not None
    row_tiles = _route_tiles_arg(
        row_tiles,
        device=m0.device,
        route_count=route_count,
    )
    output = torch.empty(
        (rows, CONV1_ACTIVATED_WIDTH),
        dtype=torch.float32,
        device=m0.device,
    )
    auxiliary = torch.empty(
        (rows, CONV1_ADJOINT_AUX_WIDTH),
        dtype=torch.float32,
        device=m0.device,
    )
    eligibility = None
    if native_forward is not None and rows > 0:
        from ._forward_fp16 import _run_forward_out as run_scaled_forward_out  # noqa: PLC0415
        from ._forward_guard import conv1_forward_eligibility  # noqa: PLC0415

        _validate_tensor(native_forward, name="native_forward", dtype=torch.float16, ndim=1)
        _validate_alignment(native_forward, name="native_forward")
        if native_forward.device != m0.device:
            raise ValueError("native_forward and Conv1 tensors must share a CUDA device")
        if native_forward.requires_grad or native_forward.numel() != 2 * weight_big_gnk.numel():
            raise ValueError("native_forward must be the frozen two-plane Conv1 pack")
        # Each branch sees the same completed scan and is the sole writer of
        # these buffers when selected. Later work on the stream needs no flag.
        eligibility = conv1_forward_eligibility(m0, m1, m2)
        run_scaled_forward_out(
            m0,
            m1,
            m2,
            native_forward,
            bias,
            row_tiles,
            output,
            auxiliary,
            routed=routed,
            eligibility=eligibility,
        )
    _run_forward_out(
        m0,
        m1,
        m2,
        weight_big_gnk,
        weight_small_gnk,
        bias,
        row_tiles,
        output,
        auxiliary,
        routed=routed,
        eligibility=eligibility,
    )
    return output, auxiliary


__all__ = ["run_conv1_forward"]
