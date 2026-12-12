# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""SM90 persistent Conv1: scaled FP16x3 RS-WGMMA, TMA, and fused gate epilogue.

Real and complex paths use N56/N72 BK32 partial sums and an FP32 outer sum.
Cross-tile activation lookahead retains live route descriptors and masked tails.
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
    _validate_native_weight,
    _validate_tensor,
    _wait_for_pass_table,
)
from nvalchemi_models.models.uma._kernels.spec import UMA_S, UMASpec

if CUTE_AVAILABLE:
    import cutlass
    import cutlass.cute as cute
    from cuda.bindings.driver import CUstream
    from cutlass import Boolean, Float16, Float32, Int16, Int32, Int64, Uint16
    from cutlass.cute.nvgpu import OperandMajorMode, cpasync, warpgroup
    from cutlass.cute.nvgpu.cache_policy import CachePolicy
    from cutlass.cute.nvgpu.warpgroup import OperandSource
    from cutlass.cute.runtime import from_dlpack, make_fake_stream
    from cutlass.experimental import primitives as prims
    from cutlass.memory import SmemAllocator

    from nvalchemi_models.models.uma._kernels.common.row_scaling import row_unscale_factor

    PATH = 128
    BM = 128
    HROWS = 64  # Each consumer warpgroup owns a private 64-row activation ring.
    BK = 32
    KSTEPS = BK // 16  # k16 steps per stage (2)
    CH_PER_KB = PATH // BK  # stages per 128-wide K block (4)
    BSTAGES = (
        2  # weight ring depth (256 x 32 x 2 planes = 32 KB per stage); every pass has a multiple of
    )
    # 8 stages, so each pass starts at slot 0 and the unrolled stage loop uses compile-time slots
    ASLOTS = 4  # Four64x32 FP32 boxes per private consumer ring.
    AGROUPS = ASLOTS // 2  # One full/empty barrier per atomic two-box TMA pair.
    NPLANE = 2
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
    FIRST_SINGLE_PASS = 5  # Passes 0-4 cover two 128-column blocks, 5-8 one block.
    NPASS = 9
    TF = 17  # Seventeen live pass fields; the global schedule table remains Int32.

    # pass table columns
    F_SRC, F_COL0, F_COL1, F_NKB, F_WB0, F_WB1, F_NH = 0, 1, 2, 3, 4, 5, 6
    F_OP0 = (
        7  # per half h: out_col, aux_col, bias_col, gate_col, t0_col (5 ints; op kinds are static)
    )
    OP_GATE, OP_SILU, OP_GATED, OP_PARK, OP_SUB, OP_ADD = 0, 1, 2, 3, 4, 5

    def _pass_table():
        rows = []

        def half(op, outc=-1, auxc=-1, biasc=-1, gatec=-1, t0c=-1):
            return [outc, auxc, biasc, gatec, t0c]

        def row(src, col0, col1, nkb, wb0, wb1, nh, h0, h1=None):
            r = (
                [src, col0, col1, nkb, wb0, wb1, nh]
                + h0
                + (h1 if h1 is not None else half(OP_PARK))
            )
            return r + [0] * (TF - len(r))

        # ---- five two-block descriptors. Each gate block shares its pass with the raw0 value block
        # it gates (gate 0 -> value 1, gate 1 -> value 2), so that product uses the gate in registers.
        rows.append(
            row(
                0,
                0,
                -1,
                6,
                0,
                18,
                2,
                half(OP_GATE, auxc=0, biasc=0),
                half(OP_GATED, outc=128, biasc=384, gatec=0),
            )
        )
        rows.append(
            row(
                0,
                0,
                -1,
                6,
                6,
                24,
                2,
                half(OP_GATE, auxc=128, biasc=128),
                half(OP_GATED, outc=256, biasc=512, gatec=128),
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
        rows.append(row(0, 0, -1, 6, 12, -1, 1, half(OP_SILU, outc=0, auxc=256, biasc=256)))
        rows.append(row(2, 0, 256, 2, 54, -1, 1, half(OP_PARK, t0c=1024)))
        rows.append(row(2, 256, -1, 2, 56, -1, 1, half(OP_SUB, outc=896, gatec=128, t0c=1024)))
        rows.append(row(2, 0, -1, 2, 58, -1, 1, half(OP_ADD, outc=1024, gatec=128, t0c=1024)))
        # Two-block passes keep one FP32 total per 128-column block and cycle a single
        # N128 BK32 partial through both blocks, so each activation stage feeds both.
        assert all(len(r) == TF for r in rows)  # noqa: S101
        assert len(rows) == NPASS  # noqa: S101 - Internal static schedule dimensions must agree.
        return rows

    def _sequences():
        """Per-cluster pass orders. Passes 0 and 1 (gate blocks with their in-register gated value blocks) come
        first; afterwards {5} (SiLU), {2,3,4} (raw1) and {6,7,8} (raw2) are independent. Both complex groups
        park T0 in output slots.
        Different clusters run different orders so that their pass-boundary epilogue bursts and their
        two-box (real+imag) activation streams are spread in time instead of hitting L2/HBM simultaneously."""
        import itertools

        seqs = []
        for first in ([0, 1], [1, 0]):
            seqs.extend(
                first + sum(perm, [])
                for perm in itertools.permutations(([5], [2, 3, 4], [6, 7, 8]))
            )
        return seqs

    SEQS = _sequences()
    NSEQ = len(SEQS)  # 12
    SEQ_ROW0 = NPASS  # table rows NPASS .. NPASS+NSEQ-1 hold the sequences
    EPI_LOOK = 4  # epilogue register lookahead depth (chunks of gate / parked-T0 loads in flight)
    EPI_PFX = 1  # L1 line prefetch this many chunks beyond the register lookahead (0 = none)

    def _full_table():
        rows = _pass_table()
        for s in SEQS:
            rows.append(list(s) + [0] * (TF - NPASS))
        return rows

    # ----------------------------------------------------------------------------- scalar helpers
    def pack_f16x2(hi, lo):
        high = Int32(hi.bitcast(Uint16)) << 16
        low = Int32(lo.bitcast(Uint16))
        return high | low

    def f32_view(base, elem_off, shape, stride):
        ptr = cute.make_ptr(Float32, base + Int64(elem_off) * 4, GMEM, assumed_align=8)
        return cute.make_tensor(ptr, cute.make_layout(shape, stride=stride))

    def s32_view(base, elem_off, shape, stride):
        ptr = cute.make_ptr(
            Float32, base + elem_off * 4, cutlass.AddressSpace.smem, assumed_align=8
        )
        return cute.make_tensor(ptr, cute.make_layout(shape, stride=stride))

    NBIAS = 640
    NTROWS = NPASS + 1  # Nine pass rows plus this CTA's selected sequence.

    @cute.jit
    def table_get(table, row, column):
        # Compact shared metadata widens before any arithmetic or tensor indexing.
        return Int32(table[row, column])

    def ldg_v4h(addr, T, off, pol):
        """One-use epilogue loads retire at first L1 priority; retain the L2 policy."""
        ptr = cute.make_ptr(Float32, Int64(addr), GMEM, assumed_align=16)
        v = prims.load_ext(ptr, count=4, evict=prims.L1EvictKind.FIRST, l2_cache_hint=pol)
        for i in range(4):
            T[off + i] = v[i]

    @cute.jit
    def prefetch_l1(addr):
        """One quad leader prefetches the shared128-byte line with the original public hint."""
        if (cute.arch.lane_idx() & 3) == 0:
            prims.prefetch_l1(cute.make_ptr(Float32, Int64(addr), GMEM))

    def ex2_approx(x):
        return cute.math.exp2(Float32(x), approx=True, ftz=True)

    def rcp_approx(x):
        return cute.arch.rcp_approx(Float32(x))

    def lds_v4(addr, T, off):
        """Read a public shared 128-bit vector from the per-CTA FP32 bias cache."""
        ptr = cute.make_ptr(Float32, Int32(addr), cutlass.AddressSpace.smem, assumed_align=16)
        v = prims.load_ext(ptr, count=4, shared_space=prims.SharedSpace.shared_cta)
        for i in range(4):
            T[off + i] = v[i]

    def stg_v4h(addr, T, off, pol):
        """16 B global store (L2 cache-policy hint) of T[off..off+3] at byte address addr."""
        ptr = cute.make_ptr(Float32, Int64(addr), GMEM, assumed_align=16)
        values = cute.make_tensor(T.iterator + off, cute.make_layout((4,))).load()
        prims.store_ext(values, ptr, evict=prims.L1EvictKind.NOALLOCATE, l2_cache_hint=pol)

    def load_t0_quad(tcache, fi, target, off):
        quad = 2 * (fi // 8) + (fi // 2) % 2
        ptr = tcache.iterator + 32 * quad
        values = prims.load_ext(ptr, count=4, shared_space=prims.SharedSpace.shared_cta)
        for i in range(4):
            target[off + i] = values[i]

    def store_t0_quad(tcache, fi, source, off):
        quad = 2 * (fi // 8) + (fi // 2) % 2
        ptr = tcache.iterator + 32 * quad
        values = cute.make_tensor(source.iterator + off, cute.make_layout((4,))).load()
        prims.store_ext(values, ptr, shared_space=prims.SharedSpace.shared_cta)

    def make_policy(kind: str):
        """Public CuTe equivalent of the winner's fractional L2 policy."""
        priority = {
            "evict_first": cute.CacheEvictionPriority.EVICT_FIRST,
            "evict_first_half": cute.CacheEvictionPriority.EVICT_FIRST,
            "evict_last": cute.CacheEvictionPriority.EVICT_LAST,
            "evict_normal": cute.CacheEvictionPriority.EVICT_NORMAL,
        }[kind]
        policy = CachePolicy(
            fraction=0.5 if kind == "evict_first_half" else 1.0,
            primary_priority=priority,
        )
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
    def split8(F, Fb, has2: cutlass.Constexpr, Q0, Q1, row_scales):
        # Public packed RNE converters directly provide each MMA writer's Int32 pair.
        # prims.convert reverses its two source lanes: feed high-lane-first so
        # the returned low/high FP16 lanes are (x0, x1), matching Q's native view.
        x = F.load()
        if cutlass.const_expr(has2):
            x = x + Fb.load()
        if cutlass.const_expr(row_scales is None):
            x = x * Float32(256.0)
        for q in cutlass.range_constexpr(4):
            x0 = x[2 * q]
            x1 = x[2 * q + 1]
            if cutlass.const_expr(row_scales is not None):
                x0 = x0 * row_scales[q % 2]
                x1 = x1 * row_scales[q % 2]
            high = prims.convert(
                cutlass.Vector.from_elements((x1, x0), Float32),
                Float16,
                rnd=prims.FPRoundingMode.RN,
            )
            residual0 = x0 - high[0].to(Float32)
            residual1 = x1 - high[1].to(Float32)
            low = prims.convert(
                cutlass.Vector.from_elements((residual1, residual0), Float32),
                Float16,
                rnd=prims.FPRoundingMode.RN,
            )
            Q0[q] = high.bitcast(Int32)[0]
            Q1[q] = low.bitcast(Int32)[0]

    @cute.jit
    def sigmoid(v):
        """1 / (1 + e^-v) with one ex2.approx and one rcp.approx (no range-scaling guard: the argument is >= 1)."""
        return rcp_approx(1.0 + ex2_approx(v * (-1.4426950408889634)))

    @cute.kernel
    def _pack_combined_planes_kernel(big, small, packed):
        """Setup-only exact bit copy into [block,BK32,plane,sigma-N,K32]."""
        tid, _, _ = cute.arch.thread_idx()
        bid, _, _ = cute.arch.block_idx()
        index = (Int64(bid) * 256 + tid) * 8
        if index < big.shape[0]:
            block = index // (PATH * PATH)
            bk = (index // (PATH * BK)) % CH_PER_KB
            n = (index // BK) % PATH
            k = index % BK
            sigma_n = (n // 16) * 16 + ((n // 2) % 4) * 4 + ((n // 8) % 2) * 2 + n % 2
            source = block * PATH * PATH + sigma_n * PATH + bk * BK + k
            pair_base = (index // (PATH * BK)) * (NPLANE * PATH * BK)
            high_index = pair_base + index % (PATH * BK)
            vl = cute.make_layout((8,))
            src_high = cute.make_tensor(
                (cute.recast_ptr(big.iterator, dtype=Uint16) + source).align(16), vl
            )
            src_low = cute.make_tensor(
                (cute.recast_ptr(small.iterator, dtype=Uint16) + source).align(16), vl
            )
            dst_high = cute.make_tensor(
                (cute.recast_ptr(packed.iterator, dtype=Uint16) + high_index).align(16), vl
            )
            dst_low = cute.make_tensor(
                (cute.recast_ptr(packed.iterator, dtype=Uint16) + high_index + PATH * BK).align(16),
                vl,
            )
            high_bits = cute.make_rmem_tensor(vl, Uint16)
            low_bits = cute.make_rmem_tensor(vl, Uint16)
            cute.autovec_copy(src_high, high_bits)
            cute.autovec_copy(src_low, low_bits)
            cute.autovec_copy(high_bits, dst_high)
            cute.autovec_copy(low_bits, dst_low)

    @cute.jit
    def _launch_combined_pack(big, small, packed, stream: CUstream):
        _pack_combined_planes_kernel(big, small, packed).launch(
            grid=(cute.ceil_div(big.shape[0], 256 * 8), 1, 1), block=(256, 1, 1), stream=stream
        )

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
            packed_weights,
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
            row_scale,
        ):
            mcast = self.mcast
            # Setup preapplies sigma-N and places both FP16 planes adjacent
            # in each BK32 block. The third coordinate is plane+2*blockSlice.
            combined_layout = cute.make_layout(
                (PATH, BK, NPLANE * nb * CH_PER_KB),
                stride=(BK, 1, PATH * BK),
            )
            weights = cute.make_tensor(packed_weights.iterator, combined_layout)
            atom = warpgroup.make_smem_layout_atom(warpgroup.SmemLayoutAtomKind.K_SW64, Float16)
            sb_layout = cute.tile_to_shape(
                atom, (PATH, BK, 2 * NPLANE * BSTAGES), order=(0, 1, 2)
            )  # TMA boxes
            # Two asymmetric MMA views share every original N128 TMA box.
            # Their box stride stays N128*BK; the N72 view starts at row56.
            sb56_layout = cute.make_composed_layout(
                sb_layout.inner,
                0,
                cute.make_layout((56, BK, 2 * NPLANE * BSTAGES), stride=(BK, 1, PATH * BK)),
            )
            sb72_layout = cute.make_composed_layout(
                sb_layout.inner,
                0,
                cute.make_layout((72, BK, 2 * NPLANE * BSTAGES), stride=(BK, 1, PATH * BK)),
            )
            sb_copy_layout = cute.tile_to_shape(
                atom, (PATH, BK, NPLANE, 2 * BSTAGES), order=(0, 1, 2, 3)
            )
            box_layout = cute.slice_(sb_copy_layout, (None, None, None, 0))
            tma_op = (
                cpasync.CopyBulkTensorTileG2SMulticastOp()
                if mcast
                else cpasync.CopyBulkTensorTileG2SOp()
            )
            nmc = CLUSTER if mcast else 1
            tma_b, tt_b = cpasync.make_tiled_tma_atom(
                tma_op, weights, box_layout, (PATH, BK, NPLANE), num_multicast=nmc
            )
            a_atom = warpgroup.make_smem_layout_atom(warpgroup.SmemLayoutAtomKind.K_SW128, Float32)
            # Per-warpgroup activation rings: ASLOTS 64x32 FP32 boxes for each consumer warpgroup.
            sa_layout = cute.tile_to_shape(a_atom, (HROWS, BK, ASLOTS, 2), order=(0, 1, 2, 3))
            sa_pair_layout = cute.tile_to_shape(
                a_atom, (HROWS, BK, 2, ASLOTS // 2, 2), order=(0, 1, 2, 3, 4)
            )
            a_pair_box = cute.slice_(sa_pair_layout, (None, None, None, 0, 0))
            # Ordinary source: two consecutive K32 chunks in one 3D TMA.
            m0_blocks = cute.make_tensor(
                m0.iterator, cute.make_layout((m0.shape[0], BK, 768 // BK), stride=(768, 1, BK))
            )
            m1_blocks = cute.make_tensor(
                m1.iterator, cute.make_layout((m1.shape[0], BK, 1024 // BK), stride=(1024, 1, BK))
            )
            m2_blocks = cute.make_tensor(
                m2.iterator, cute.make_layout((m2.shape[0], BK, 512 // BK), stride=(512, 1, BK))
            )
            tma_a0, tt_a0 = cpasync.make_tiled_tma_atom(
                cpasync.CopyBulkTensorTileG2SOp(), m0_blocks, a_pair_box, (HROWS, BK, 2)
            )
            tma_a1, tt_a1 = cpasync.make_tiled_tma_atom(
                cpasync.CopyBulkTensorTileG2SOp(), m1_blocks, a_pair_box, (HROWS, BK, 2)
            )
            tma_a2, tt_a2 = cpasync.make_tiled_tma_atom(
                cpasync.CopyBulkTensorTileG2SOp(), m2_blocks, a_pair_box, (HROWS, BK, 2)
            )
            # Sum source: real/imaginary K32 components in the same two shared boxes.
            m1_pair = cute.make_tensor(
                m1.iterator, cute.make_layout((m1.shape[0], 512, 2), stride=(1024, 1, 512))
            )
            m2_pair = cute.make_tensor(
                m2.iterator, cute.make_layout((m2.shape[0], 256, 2), stride=(512, 1, 256))
            )
            tma_ap1, tt_ap1 = cpasync.make_tiled_tma_atom(
                cpasync.CopyBulkTensorTileG2SOp(), m1_pair, a_pair_box, (HROWS, BK, 2)
            )
            tma_ap2, tt_ap2 = cpasync.make_tiled_tma_atom(
                cpasync.CopyBulkTensorTileG2SOp(), m2_pair, a_pair_box, (HROWS, BK, 2)
            )
            op56 = warpgroup.MmaF16BF16Op(
                Float16,
                Float32,
                (64, 56, 16),
                OperandSource.RMEM,
                OperandMajorMode.K,
                OperandMajorMode.K,
            )
            op72 = warpgroup.MmaF16BF16Op(
                Float16,
                Float32,
                (64, 72, 16),
                OperandSource.RMEM,
                OperandMajorMode.K,
                OperandMajorMode.K,
            )
            mma56 = cute.make_tiled_mma(op56, (1, 1, 1))
            mma72 = cute.make_tiled_mma(op72, (1, 1, 1))
            self.kernel(
                tma_b,
                tt_b,
                tma_a0,
                tt_a0,
                tma_a1,
                tt_a1,
                tma_a2,
                tt_a2,
                tma_ap1,
                tt_ap1,
                tma_ap2,
                tt_ap2,
                mma56,
                mma72,
                sb_layout,
                sb56_layout,
                sb72_layout,
                sb_copy_layout,
                sa_layout,
                sa_pair_layout,
                bias,
                tiles,
                output,
                aux,
                tbl,
                rows,
                ntiles,
                nb,
                grid_x,
                row_scale,
            ).launch(
                grid=(grid_x, 1, 1),
                block=(THREADS, 1, 1),
                cluster=((CLUSTER if mcast else 1), 1, 1),
                min_blocks_per_mp=1,
                stream=stream,
            )

        # ------------------------------------------------------------------------------ MMA step
        @cute.jit
        def mma3(
            self,
            mma,
            acc,
            P0,
            P1,
            bfrag,
            kk: cutlass.Constexpr,
            b0,
            stride: cutlass.Constexpr,
            accum,
        ):
            # Plane p is fragment index b0 + p * stride for this stage.
            atom = cute.make_mma_atom(mma.op)
            atom.set(warpgroup.Field.ACCUMULATE, accum)
            cute.gemm(atom, acc, P1[(None, None, 0)], bfrag[(None, None, kk, b0)], acc)  # a1*b0
            atom.set(warpgroup.Field.ACCUMULATE, True)
            cute.gemm(
                atom,
                acc,
                P0[(None, None, 0)],
                bfrag[(None, None, kk, b0 + stride)],
                acc,
            )  # a0*b1
            cute.gemm(atom, acc, P0[(None, None, 0)], bfrag[(None, None, kk, b0)], acc)  # a0*b0

        @cute.jit
        def mma_bk32(self, mma, part, P, bfrag, b0, plane_stride: cutlass.Constexpr):
            # Fresh BK32 partial, with an explicit descriptor index and plane stride.
            # Both asymmetric views use one descriptor per original N128 plane box.
            self.mma3(mma, part, P[0][0], P[0][1], bfrag, 0, b0, plane_stride, False)
            self.mma3(mma, part, P[1][0], P[1][1], bfrag, 1, b0, plane_stride, True)

        # ------------------------------------------------------------------------------ producers
        @cute.jit
        def producer_b(
            self,
            tma_b,
            gpacked,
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
            """Warp0: one3D TMA copy per N128 block brings both FP16 planes."""
            mcast = self.mcast
            pol_b = make_policy("evict_last")  # weight planes are shared by every CTA
            g = Int32(0)  # global B stage counter (slot g & (BSTAGES - 1))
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
                        q = table_get(tbl, SEQ_ROW0, i)
                        nst = table_get(tbl, q, F_NKB) * CH_PER_KB
                        b_base0 = rb + table_get(tbl, q, F_WB0)
                        b_base1 = rb + table_get(tbl, q, F_WB1)
                        two = table_get(tbl, q, F_NH) == 2
                        txB = Int32(NPLANE * BOX_BYTES)
                        if two:
                            txB = Int32(2 * NPLANE * BOX_BYTES)
                        for st in cutlass.range(nst, unroll=1):
                            slotB = g & (BSTAGES - 1)
                            cute.arch.mbarrier_wait(emptyB + slotB, ((g >> 1) & 1) ^ 1)
                            with cute.arch.elect_one():
                                cute.arch.mbarrier_arrive_and_expect_tx(fullB + slotB, txB)
                            kb = st // CH_PER_KB
                            kk = st % CH_PER_KB
                            b0 = b_base0 + kb
                            pair_slot = slotB * 2  # [h0hi,h0lo], then[h1hi,h1lo]
                            cute.copy(
                                tma_b,
                                gpacked[(None, 0, 0, b0 * CH_PER_KB + kk)],
                                sb_part[(None, pair_slot)],
                                tma_bar_ptr=fullB + slotB,
                                mcast_mask=mask,
                                cache_policy=pol_b,
                            )
                            if two:
                                b1 = b_base1 + kb
                                cute.copy(
                                    tma_b,
                                    gpacked[(None, 0, 0, b1 * CH_PER_KB + kk)],
                                    sb_part[(None, pair_slot + 1)],
                                    tma_bar_ptr=fullB + slotB,
                                    mcast_mask=mask,
                                    cache_policy=pol_b,
                                )
                            g = g + 1
                unit = unit + nunits

        @cute.jit
        def _copy_routed_a(
            self, tma, coordinate_tensor, shared, row_begin, kc, slot, wsel, barrier, policy
        ):
            # TMA consumes element coordinates. Construct this local view inside
            # the helper so a loop never reassigns an existing CuTe tensor layout.
            tile = cute.local_tile(
                cute.domain_offset((row_begin, 0, 0), coordinate_tensor),
                (HROWS, BK, 2),
                (None, None, None),
            )
            destination, source = cpasync.tma_partition(
                tma,
                0,
                cute.make_layout(1),
                cute.group_modes(shared, 0, 3),
                cute.group_modes(tile, 0, 3),
            )
            cute.copy(
                tma,
                source[(None, 0, 0, kc >> 1)],
                destination[(None, slot, wsel)],
                tma_bar_ptr=barrier,
                cache_policy=policy,
            )

        @cute.jit
        def _copy_routed_a_pair(
            self, tma, coordinate_tensor, shared, row_begin, kc, slot, wsel, barrier, policy
        ):
            tile = cute.local_tile(
                cute.domain_offset((row_begin, 0, 0), coordinate_tensor),
                (HROWS, BK, 2),
                (None, None, None),
            )
            destination, source = cpasync.tma_partition(
                tma,
                0,
                cute.make_layout(1),
                cute.group_modes(shared, 0, 3),
                cute.group_modes(tile, 0, 3),
            )
            cute.copy(
                tma,
                source[(None, 0, kc, 0)],
                destination[(None, slot, wsel)],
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
            tma_ap1,
            tma_ap2,
            gap1,
            gap2,
            sa_pair_part,
            sAPair,
            tt_ap1,
            tt_ap2,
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
            wsel: Int32,
        ):
            """Warps 1 and 2: FP32 activation boxes (64 x 32) for consumer warpgroup wsel into that
            warpgroup's private A ring, one barrier per box group, running independently of the
            weight ring and of the other warpgroup (up to ASLOTS boxes ahead)."""
            mcast = self.mcast
            pol_a_stream = make_policy("evict_first")
            pol_a_reuse = make_policy("evict_normal")
            pol_a_sum_half = make_policy("evict_first_half")
            a = Int32(0)  # global A box counter (slot a & (ASLOTS - 1))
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
                    arow = row_begin // HROWS + wsel
                    half_begin = row_begin + HROWS * wsel
                    for i in cutlass.range(NPASS, unroll=1):
                        q = table_get(tbl, SEQ_ROW0, i)
                        pol_a = pol_a_stream
                        if q < 2:
                            pol_a = pol_a_reuse  # early m0 reads are followed by another m0 read
                        elif q == 2 or q == 6:
                            pol_a = pol_a_sum_half  # Gaussian sum reads: half first,half unchanged
                        src = table_get(tbl, q, F_SRC)
                        col0 = table_get(tbl, q, F_COL0)
                        col1 = table_get(tbl, q, F_COL1)
                        nst = table_get(tbl, q, F_NKB) * CH_PER_KB
                        has2 = col1 >= 0
                        kc0 = col0 // BK
                        kc1 = col1 // BK  # noqa: F841 - retain the qualified device schedule.
                        iterations = nst
                        if not has2:
                            iterations = nst >> 1
                        for it in cutlass.range(iterations, unroll=1):
                            slot = a & (ASLOTS - 1)
                            # Pair ordinal is a>>1: group=(a>>1)%AGROUPS and
                            # phase=((a>>1)//AGROUPS)&1, here (a>>2)&1.
                            phase = ((a >> 2) & 1) ^ 1
                            pair_slot = slot >> 1
                            cute.arch.mbarrier_wait(emptyA + pair_slot, phase)
                            with cute.arch.elect_one():
                                cute.arch.mbarrier_arrive_and_expect_tx(
                                    fullA + pair_slot, A_BOX_BYTES
                                )
                            if has2:
                                kc = kc0 + it
                                if cutlass.const_expr(self.routed):
                                    if src == 1:
                                        self._copy_routed_a_pair(
                                            tma_ap1,
                                            tt_ap1,
                                            sAPair,
                                            half_begin,
                                            kc,
                                            pair_slot,
                                            wsel,
                                            fullA + pair_slot,
                                            pol_a,
                                        )
                                    else:
                                        self._copy_routed_a_pair(
                                            tma_ap2,
                                            tt_ap2,
                                            sAPair,
                                            half_begin,
                                            kc,
                                            pair_slot,
                                            wsel,
                                            fullA + pair_slot,
                                            pol_a,
                                        )
                                else:
                                    if src == 1:
                                        cute.copy(
                                            tma_ap1,
                                            gap1[(None, arow, kc, 0)],
                                            sa_pair_part[(None, pair_slot, wsel)],
                                            tma_bar_ptr=fullA + pair_slot,
                                            cache_policy=pol_a,
                                        )
                                    else:
                                        cute.copy(
                                            tma_ap2,
                                            gap2[(None, arow, kc, 0)],
                                            sa_pair_part[(None, pair_slot, wsel)],
                                            tma_bar_ptr=fullA + pair_slot,
                                            cache_policy=pol_a,
                                        )
                            else:
                                kc = kc0 + 2 * it
                                if cutlass.const_expr(self.routed):
                                    if src == 0:
                                        self._copy_routed_a(
                                            tma_a0,
                                            tt_a0,
                                            sAPair,
                                            half_begin,
                                            kc,
                                            pair_slot,
                                            wsel,
                                            fullA + pair_slot,
                                            pol_a,
                                        )
                                    elif src == 1:
                                        self._copy_routed_a(
                                            tma_a1,
                                            tt_a1,
                                            sAPair,
                                            half_begin,
                                            kc,
                                            pair_slot,
                                            wsel,
                                            fullA + pair_slot,
                                            pol_a,
                                        )
                                    else:
                                        self._copy_routed_a(
                                            tma_a2,
                                            tt_a2,
                                            sAPair,
                                            half_begin,
                                            kc,
                                            pair_slot,
                                            wsel,
                                            fullA + pair_slot,
                                            pol_a,
                                        )
                                else:
                                    if src == 0:
                                        cute.copy(
                                            tma_a0,
                                            ga0[(None, arow, 0, kc >> 1)],
                                            sa_part[(None, pair_slot, wsel)],
                                            tma_bar_ptr=fullA + pair_slot,
                                            cache_policy=pol_a,
                                        )
                                    elif src == 1:
                                        cute.copy(
                                            tma_a1,
                                            ga1[(None, arow, 0, kc >> 1)],
                                            sa_part[(None, pair_slot, wsel)],
                                            tma_bar_ptr=fullA + pair_slot,
                                            cache_policy=pol_a,
                                        )
                                    else:
                                        cute.copy(
                                            tma_a2,
                                            ga2[(None, arow, 0, kc >> 1)],
                                            sa_part[(None, pair_slot, wsel)],
                                            tma_bar_ptr=fullA + pair_slot,
                                            cache_policy=pol_a,
                                        )
                            a = a + 2
                unit = unit + nunits
            # Complete one speculative terminal A pair. All shared boxes of an
            # active CTA have already been initialized by real TMAs. Its stale
            # values are converted only after the last output pass and discarded.
            pair_slot = (a & (ASLOTS - 1)) >> 1
            cute.arch.mbarrier_wait(emptyA + pair_slot, ((a >> 2) & 1) ^ 1)
            with cute.arch.elect_one():
                cute.arch.mbarrier_arrive(fullA + pair_slot)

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
            cache_gate: cutlass.Constexpr,
            tcache,
            row_scales,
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
            bias_bufs = (cute.make_rmem_tensor((8,), Float32), cute.make_rmem_tensor((8,), Float32))

            def chunk(c):
                return c // 8, c % 2, (c // 2) % 4  # half, row fragment, column quad (quad-major)

            def need(kind, h, q):
                return (
                    (kind in (OP_GATED, OP_SUB, OP_ADD) and not (cache_gate and q < 2))
                    or (cache_gate and kind == OP_PARK and q < 2),
                    kind in (OP_SUB, OP_ADD) and not (cache_t0 and (h == 0 or q < 2)),
                    kind in (OP_GATE, OP_SILU, OP_GATED),
                )

            def gaddr_of(c):
                h, rs, q = chunk(c)
                # Raw2 PARK stages the first64 gate1 columns into the same
                # owner's unused T0 suffix; its descriptor has no gate operand.
                gate_column = 128 if cache_gate and kinds[h] == OP_PARK else gatec[h]
                return abase + Int64(rowc[rs] * LD_AUX + gate_column + 32 * q + ecol) * 4

            def taddr_of(c):
                h, rs, q = chunk(c)
                return obase + Int64(rowc[rs] * LD_OUT + t0c[h] + 32 * q + ecol) * 4

            def pf_l1(c):
                # the thread's two 16 B pieces of a chunk sit in ONE 128 B line (row base, gate/T0 column base
                # and 32q*4 are all multiples of 128 B): one prefetch per chunk per operand
                h, rs, q = chunk(c)
                ng, nt, _ = need(kinds[h], h, q)
                if cutlass.const_expr(ng):
                    addr = gaddr_of(c)
                    if rows[rs] < row_end:
                        prefetch_l1(addr)
                if cutlass.const_expr(nt):
                    addr = taddr_of(c)
                    if rows[rs] < row_end:
                        prefetch_l1(addr)

            def load(c, gate_buffer, term_buffer):
                h, rs, q = chunk(c)
                kind = kinds[h]
                ng, nt, _ = need(kind, h, q)
                slot = (c % nb) * 8
                if cutlass.const_expr(cache_gate and kind in (OP_SUB, OP_ADD) and q < 2):
                    # T0 owns entries0..63; gate1 prefix occupies entries64..95.
                    for p in cutlass.range_constexpr(2):
                        fi = 64 + 16 * q + 8 * p + 2 * rs
                        load_t0_quad(tcache, fi, gate_buffer, slot + 4 * p)
                elif cutlass.const_expr(ng):
                    gaddr = gaddr_of(c)
                    if rows[rs] < row_end:
                        ldg_v4h(gaddr, gate_buffer, slot, pol_keep)
                        ldg_v4h(gaddr + 64, gate_buffer, slot + 4, pol_keep)
                    else:
                        for z in cutlass.range_constexpr(8):
                            gate_buffer[slot + z] = Float32(0.0)
                if cutlass.const_expr(nt):
                    taddr = taddr_of(c)
                    if rows[rs] < row_end:
                        tpol = pol_keep if kind == OP_SUB else pol_stream
                        ldg_v4h(taddr, term_buffer, slot, tpol)
                        ldg_v4h(taddr + 64, term_buffer, slot + 4, tpol)
                    else:
                        for z in cutlass.range_constexpr(8):
                            term_buffer[slot + z] = Float32(0.0)

            def load_bias(c):
                h, _, q = chunk(c)
                if cutlass.const_expr(need(kinds[h], h, q)[2]):
                    baddr = bbase + (biasc[h] + 32 * q + ecol) * 4
                    lds_v4(baddr, bias_bufs[(c // 2) % 2], 0)
                    lds_v4(baddr + 64, bias_bufs[(c // 2) % 2], 4)

            if cutlass.const_expr(EPI_PFX > 0):
                for c in cutlass.range_constexpr(min(pfd, nch)):
                    pf_l1(c)
            load_bias(0)
            for c in cutlass.range_constexpr(min(EPI_LOOK, nch)):
                load(c, gb, tb)
            # Only the compile-time selected64/128 entries are consumed below;
            # dead entries have no unscale instructions in the generated kernel.
            completed_acc = acc.load()
            row_unscale = None
            if cutlass.const_expr(row_scales is None):
                completed_acc = completed_acc * Float32(1.0 / 65536.0)
            else:
                row_unscale = (row_unscale_factor(row_scales[0]), row_unscale_factor(row_scales[1]))
            for c in cutlass.range_constexpr(nch):
                if cutlass.const_expr(EPI_PFX > 0 and c + pfd < nch):
                    pf_l1(c + pfd)
                if cutlass.const_expr(c + EPI_LOOK < nch):
                    load(c + EPI_LOOK, gb, tb)
                h, rs, q = chunk(c)
                kind = kinds[h]
                hoff = 64 * h
                ng, nt, nbias = need(kind, h, q)
                slot = (c % nb) * 8
                if cutlass.const_expr(rs == 0 and c + 2 < nch):
                    load_bias(c + 2)
                bb = bias_bufs[(c // 2) % 2]
                o1 = cute.make_rmem_tensor((8,), Float32)
                o2 = cute.make_rmem_tensor((8,), Float32)
                tc = cute.make_rmem_tensor((4,), Float32)
                for p in cutlass.range_constexpr(2):  # 16 B piece: j = 4q + 2p + i // 2, kp = i % 2
                    for i in cutlass.range_constexpr(4):
                        j = 4 * q + 2 * p + i // 2
                        kp = i % 2
                        fi = (
                            4 * j + 2 * rs + kp
                        )  # fragment-order index (also used by the optional T0 cache mode)
                        # Narrow N72 lives at offset92, sharing paired block1's
                        # final bank. T0 and output indexing retain logical fi.
                        if cutlass.const_expr(wide or fi < 28):
                            a = completed_acc[hoff + fi]
                        else:
                            a = completed_acc[fi + 64]
                        if cutlass.const_expr(row_scales is not None):
                            a = a * row_unscale[rs]
                        e = 4 * p + i
                        if cutlass.const_expr(
                            cache_t0 and (h == 0 or q < 2) and kind in (OP_SUB, OP_ADD) and i == 0
                        ):
                            load_t0_quad(tcache, 64 * h + fi, tc, 0)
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
                            if cutlass.const_expr(cache_t0 and (h == 0 or q < 2)):
                                o1[e] = a
                                if cutlass.const_expr(i == 3):
                                    store_t0_quad(tcache, 64 * h + fi - 5, o1, e - 3)
                            else:
                                o1[e] = a
                            if cutlass.const_expr(cache_gate and q < 2 and i == 3):
                                # This timed PARK initializes every cached entry,
                                # including zeroed lanes outside owned tail rows.
                                store_t0_quad(tcache, 64 + fi - 5, gb, slot + e - 3)
                        elif cutlass.const_expr(kind == OP_SUB):
                            if cutlass.const_expr(cache_t0 and (h == 0 or q < 2)):
                                o1[e] = (tc[i] - a) * gb[slot + e]
                            else:
                                o1[e] = (tb[slot + e] - a) * gb[slot + e]
                        else:
                            if cutlass.const_expr(cache_t0 and (h == 0 or q < 2)):
                                o1[e] = (tc[i] + a) * gb[slot + e]
                            else:
                                o1[e] = (tb[slot + e] + a) * gb[slot + e]
                if cutlass.const_expr(kind == OP_PARK and cache_t0 and (h == 0 or q < 2)):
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
        def epi_gate_pair(
            self,
            acc,
            auxc0,
            biasc0,
            outc1,
            biasc1,
            klane,
            row0,
            row_end,
            obase,
            abase,
            bbase,
            pol_keep,
            pol_stream,
            row_scales,
        ):
            """Epilogue of a pass whose block 0 is a gate block and block 1 the raw0 value block it gates.
            Each chunk computes the gate g = sigmoid(raw + bias), stores it to the auxiliary output, and
            multiplies the same register value into (raw + bias) of block 1: identical arithmetic to the
            GATE / GATED pair without re-reading the stored gate."""
            rows = (row0, row0 + 8)
            ecol = 2 * klane
            # Bias depends only on the column quad: both row fragments of a quad share one load,
            # and the next quad's bias is requested one quad ahead of its use.
            bias_bufs = (
                (cute.make_rmem_tensor((8,), Float32), cute.make_rmem_tensor((8,), Float32)),
                (cute.make_rmem_tensor((8,), Float32), cute.make_rmem_tensor((8,), Float32)),
            )

            def load_bias(q):
                b0, b1 = bias_bufs[q % 2]
                baddr0 = bbase + (biasc0 + 32 * q + ecol) * 4
                baddr1 = bbase + (biasc1 + 32 * q + ecol) * 4
                lds_v4(baddr0, b0, 0)
                lds_v4(baddr0 + 64, b0, 4)
                lds_v4(baddr1, b1, 0)
                lds_v4(baddr1 + 64, b1, 4)

            load_bias(0)
            completed_acc = acc.load()
            row_unscale = None
            if cutlass.const_expr(row_scales is None):
                completed_acc = completed_acc * Float32(1.0 / 65536.0)
            else:
                row_unscale = (row_unscale_factor(row_scales[0]), row_unscale_factor(row_scales[1]))
            for c in cutlass.range_constexpr(8):
                q = c // 2
                rs = c % 2
                if cutlass.const_expr(rs == 0 and q + 1 < 4):
                    load_bias(q + 1)
                bb0, bb1 = bias_bufs[q % 2]
                gt = cute.make_rmem_tensor((8,), Float32)
                o1 = cute.make_rmem_tensor((8,), Float32)
                for p in cutlass.range_constexpr(2):  # 16 B piece: j = 4q + 2p + i // 2, kp = i % 2
                    for i in cutlass.range_constexpr(4):
                        j = 4 * q + 2 * p + i // 2
                        fi = 4 * j + 2 * rs + i % 2
                        e = 4 * p + i
                        gate_value = completed_acc[fi]
                        output_value = completed_acc[64 + fi]
                        if cutlass.const_expr(row_scales is not None):
                            gate_value = gate_value * row_unscale[rs]
                            output_value = output_value * row_unscale[rs]
                        gt[e] = sigmoid(gate_value + bb0[e])
                        o1[e] = (output_value + bb1[e]) * gt[e]
                if rows[rs] < row_end:
                    row = rows[rs]
                    addr = abase + Int64(row * LD_AUX + auxc0 + 32 * q + ecol) * 4
                    stg_v4h(addr, gt, 0, pol_keep)
                    stg_v4h(addr + 64, gt, 4, pol_keep)
                    addr2 = obase + Int64(row * LD_OUT + outc1 + 32 * q + ecol) * 4
                    stg_v4h(addr2, o1, 0, pol_stream)
                    stg_v4h(addr2 + 64, o1, 4, pol_stream)

        @cute.jit
        def epilogue(
            self,
            acc,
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
            row_scales,
        ):
            """Uniform dispatch on the pass index: one static pipeline body per distinct epilogue kind."""
            p = (
                table_get(tbl, q, F_OP0 + 0),
                table_get(tbl, q, F_OP0 + 1),
                table_get(tbl, q, F_OP0 + 2),
                table_get(tbl, q, F_OP0 + 3),
                table_get(tbl, q, F_OP0 + 4),
                table_get(tbl, q, F_OP0 + 5),
                table_get(tbl, q, F_OP0 + 6),
                table_get(tbl, q, F_OP0 + 7),
                table_get(tbl, q, F_OP0 + 8),
                table_get(tbl, q, F_OP0 + 9),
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
            if q < 2:
                self.epi_gate_pair(
                    acc,
                    p[1],
                    p[2],
                    p[5],
                    p[7],
                    klane,
                    row0,
                    row_end,
                    obase,
                    abase,
                    bbase,
                    pol_keep,
                    pol_stream,
                    row_scales,
                )
            kinds = (
                (2, True, OP_PARK, OP_PARK),
                (3, True, OP_SUB, OP_SUB),
                (4, True, OP_ADD, OP_ADD),
                (FIRST_SINGLE_PASS, False, OP_SILU, OP_SILU),
                (FIRST_SINGLE_PASS + 1, False, OP_PARK, OP_PARK),
                (FIRST_SINGLE_PASS + 2, False, OP_SUB, OP_SUB),
                (FIRST_SINGLE_PASS + 3, False, OP_ADD, OP_ADD),
            )
            for kind_index in cutlass.range_constexpr(len(kinds)):
                qi, two, k0, k1 = kinds[kind_index]
                if q == qi:
                    self.epi_pass(
                        acc,
                        two,
                        k0,
                        k1,
                        g,
                        tq,
                        peer,
                        emptyB,
                        *p,
                        *ctx,
                        qi in (2, 3, 4, 6, 7, 8),
                        qi in (6, 7, 8),
                        tcache,
                        row_scales,
                    )

        @cute.jit
        def add_partial(self, total, part, base: cutlass.Constexpr):
            # Ordered outer FP32 fold of one completed asymmetric BK32 partial.
            # Paired N56/N72 slices start at64h and64h+28; a narrow N72
            # slice shares paired block1's offset92 and is remapped by its epilogue.
            previous_total = total.load()
            completed_partial = part.load()
            for i in cutlass.range_constexpr(cute.size(part)):
                total[base + i] = cute.math.add(
                    previous_total[base + i],
                    completed_partial[i],
                    rounding=cute.math.RoundingMode.NEAREST_EVEN,
                    ftz=False,
                )

        @cute.jit
        def load_split_stage(self, sA, r_in, klane, slot0, slot1, h2, F, Fb, Q, row_scales):
            # Scale both K16 steps of one BK32 stage into FP16 hi/lo fragment sets 0 and 1.
            for j in cutlass.range_constexpr(KSTEPS):
                lds8(sA, r_in, klane + 16 * j, slot0, F)
                if h2:
                    lds8(sA, r_in, klane + 16 * j, slot1, Fb)
                    split8(F, Fb, True, Q[j][0], Q[j][1], row_scales)
                else:
                    split8(F, Fb, False, Q[j][0], Q[j][1], row_scales)

        # ------------------------------------------------------------------------------ one pass
        @cute.jit
        def run_pass(
            self,
            mma56,
            mma72,
            bfrag56,
            bfrag72,
            fullB,
            emptyB,
            fullA,
            emptyA,
            g,
            a,
            q,
            qn,
            tbl,
            sCtx,
            tq,
            peer,
            Q00,
            Q01,
            Q10,
            Q11,
            P00,
            P01,
            P10,
            P11,
            F,
            Fb,
            sA,
            r_loc,
            klane,
            last_pass,
            pol_keep,
            pol_stream,
            wg,
            skew,
            sCache,
            output,
            aux,
            bias,
            row_scales,
            next_row_context,
            row_scale,
        ):
            """Mainloop + epilogue of pass q (one or two 128-column blocks). On entry fragment sets 0 and 1 hold
            the FP16x3 split with the selected row scales for both K16 steps of the first stage. Each block owns an FP32 total; one
            N56/N72 partial restarts from zero for every BK32 stage of every block (low-high, high-low,
            high-high per K16), is drained, and is added to that block's total in K order. Returns the counters."""
            Q = ((Q00, Q01), (Q10, Q11))
            P = ((P00, P01), (P10, P11))
            total = cute.make_rmem_tensor((2 * 64,), Float32)
            total.fill(0.0)
            nst = table_get(tbl, q, F_NKB) * CH_PER_KB
            has2 = table_get(tbl, q, F_COL1) >= 0
            two = table_get(tbl, q, F_NH) == 2
            n_has2 = Boolean(False)
            if not last_pass:
                n_has2 = table_get(tbl, qn, F_COL1) >= 0
            nbox = Int32(1)
            if has2:
                nbox = Int32(2)
            for st4 in cutlass.range(nst // BSTAGES, unroll=1):
                for u in cutlass.range_constexpr(BSTAGES):
                    st = st4 * BSTAGES + u
                    slotB = (
                        u  # g & (BSTAGES - 1) == u: passes start at a multiple of BSTAGES stages
                    )
                    cute.arch.mbarrier_wait(fullB + slotB, (g >> 1) & 1)
                    b0 = slotB * (2 * NPLANE)
                    in_pass = True if u < BSTAGES - 1 else ((st4 + 1) < nst // BSTAGES)
                    # one-time skew: consumer WG1 starts one stage behind WG0 so that pass epilogues of
                    # the two warpgroups never coincide (WG0 releases WG1 at stage 1 of its first pass)
                    if skew == 1:
                        if st == 1:
                            if wg == 0:
                                prims.barrier_cta_arrive(1, 256)
                    partA = cute.make_rmem_tensor(
                        cute.make_layout(((2, 2, 7), 1, 1), stride=((1, 2, 4), 0, 0)), Float32
                    )
                    partB = cute.make_rmem_tensor(
                        cute.make_layout(((2, 2, 9), 1, 1), stride=((1, 2, 4), 0, 0)), Float32
                    )
                    have_next = True  # next pass/tile, or the discarded terminal pair
                    h2n = has2 if in_pass else n_has2
                    a1 = a + nbox  # first box of the next stage
                    slotA1 = a1 & (ASLOTS - 1)
                    slotA3 = (a1 + 1) & (ASLOTS - 1)
                    lookahead_scales = row_scales
                    if cutlass.const_expr(row_scales is not None):
                        ls0, ls1 = row_scales
                        if last_pass and not in_pass:
                            # The successor is immutable during this launch. Load its
                            # scales here, before their first lookahead split.
                            next_begin, next_end = next_row_context
                            next_row = next_begin + wg * HROWS + r_loc
                            scale_limit = row_scale.shape[0] - 1
                            nr0 = cutlass.min(cutlass.min(next_row, next_end), scale_limit)
                            nr1 = cutlass.min(cutlass.min(next_row + 8, next_end), scale_limit)
                            ls0, ls1 = row_scale[nr0], row_scale[nr1]
                        lookahead_scales = (ls0, ls1)
                    # ---- N56/N72 ping-pong partials (fresh BK32, K16 #0 then #1).
                    # One group stays queued while the other partial is added; the last slice's K16 steps are
                    # separate groups so the next stage's K16 #0 split overlaps its K16 #1 products.
                    warpgroup.fence()
                    self.mma_bk32(mma56, partA, P, bfrag56, b0, 1)
                    warpgroup.commit_group()
                    if two:
                        self.mma_bk32(mma72, partB, P, bfrag72, b0, 1)
                        warpgroup.commit_group()
                        warpgroup.wait_group(1)
                        self.add_partial(total, partA, 0)
                        warpgroup.fence()
                        self.mma_bk32(mma56, partA, P, bfrag56, b0 + 2, 1)
                        warpgroup.commit_group()
                        warpgroup.wait_group(1)
                        self.add_partial(total, partB, 28)
                        warpgroup.fence()
                        self.mma3(mma72, partB, P[0][0], P[0][1], bfrag72, 0, b0 + 2, 1, False)
                        warpgroup.commit_group()
                        self.mma3(mma72, partB, P[1][0], P[1][1], bfrag72, 1, b0 + 2, 1, True)
                        warpgroup.commit_group()
                        warpgroup.wait_group(2)
                        self.add_partial(total, partA, 64)
                    else:
                        self.mma3(mma72, partB, P[0][0], P[0][1], bfrag72, 0, b0, 1, False)
                        warpgroup.commit_group()
                        self.mma3(mma72, partB, P[1][0], P[1][1], bfrag72, 1, b0, 1, True)
                        warpgroup.commit_group()
                        warpgroup.wait_group(2)
                        self.add_partial(total, partA, 0)
                    if have_next:
                        cute.arch.mbarrier_wait(fullA + (slotA1 >> 1), (a1 >> 2) & 1)
                    # Only the last slice's K16 #1 group remains: K16 #0 fragments are free.
                    warpgroup.wait_group(1)
                    if have_next:
                        lds8(sA, r_loc, klane, slotA1, F)
                        if h2n:
                            lds8(sA, r_loc, klane, slotA3, Fb)
                            split8(F, Fb, True, Q[0][0], Q[0][1], lookahead_scales)
                        else:
                            split8(F, Fb, False, Q[0][0], Q[0][1], lookahead_scales)
                    warpgroup.wait_group(0)
                    if have_next:
                        lds8(sA, r_loc, klane + 16, slotA1, F)
                        if h2n:
                            lds8(sA, r_loc, klane + 16, slotA3, Fb)
                    # All this warp's asynchronous B reads have retired. Return
                    # its credit before the private FP32 outer fold so the next
                    # TMA stage can progress through the short two-slot ring.
                    if tq % 32 == 0:
                        cute.arch.mbarrier_arrive(emptyB + slotB)
                        if cutlass.const_expr(self.mcast):
                            cute.arch.mbarrier_arrive(emptyB + slotB, peer_cta_rank_in_cluster=peer)
                    # Keep the final N72 bank at the same physical total offset
                    # in both pass widths, avoiding a predicated pair of outer folds.
                    self.add_partial(total, partB, 92)
                    if have_next:
                        if h2n:
                            split8(F, Fb, True, Q[1][0], Q[1][1], lookahead_scales)
                        else:
                            split8(F, Fb, False, Q[1][0], Q[1][1], lookahead_scales)
                        # Every consumer warp must finish its shared A reads before one arrival per warp.
                        # Order generic shared reads before returning credits for
                        # the producer's next async-proxy TMA overwrite.
                        cute.arch.fence_view_async_shared()
                        cute.arch.sync_warp()
                        if h2n or ((a1 & 1) == 1):
                            # Sum consumes both components; ordinary input consumes a group at its odd stage.
                            group_slot = slotA1 >> 1
                            if tq % 32 == 0:
                                cute.arch.mbarrier_arrive(emptyA + group_slot)
                    g = g + 1
                    a = a + nbox
            # Each consumer WG owns two aligned shared Int32 fields.
            # Volatile public loads retain the shared-memory handoff rather
            # than forwarding a tile's row context through the BK32 loop.
            context = sCtx.iterator + 2 * wg
            row_begin = Int32(
                prims.load_ext(
                    context,
                    order=prims.MemOrder.VOLATILE,
                    shared_space=prims.SharedSpace.shared_cta,
                )
            )
            valid = Int32(
                prims.load_ext(
                    context + 1,
                    order=prims.MemOrder.VOLATILE,
                    shared_space=prims.SharedSpace.shared_cta,
                )
            )
            r_in = wg * 64 + r_loc
            vmax = cutlass.max(valid - 1, Int32(0))
            row0 = row_begin + r_in
            rowc0 = row_begin + cutlass.min(r_in, vmax)
            rowc1 = row_begin + cutlass.min(r_in + 8, vmax)
            row_end = row_begin + valid
            obase = output.iterator.toint()
            abase = aux.iterator.toint()
            bbase = bias.iterator.toint()
            owner = wg * 128 + tq
            tcache = cute.make_tensor(
                (sCache.iterator + 4 * (owner % 8) + 768 * (owner // 8)).align(16),
                cute.make_layout(((4, 24),), stride=((1, 32),)),
            )
            self.epilogue(
                total,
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
                row_scales,
            )
            return g, a

        # ------------------------------------------------------------------------------ consumer
        @cute.jit
        def consumer(
            self,
            mma56,
            mma72,
            sB56,
            sB72,
            sA,
            sCache,
            tiles,
            bias,
            output,
            aux,
            tbl,
            sCtx,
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
            row_scale,
        ):
            wg = wgi - 1
            tq = tid % 128
            wq = warp % 4
            bfrag56 = mma56.make_fragment_B(mma56.get_slice(0).partition_B(sB56))
            bfrag72 = mma72.make_fragment_B(mma72.get_slice(0).partition_B(sB72))
            alay = cute.make_layout(((2, 2, 2), 1, 1), stride=((1, 2, 4), 0, 0))
            # Native MMA fragments own the two A banks; packed Int32 tensors are writer views only.
            P00 = cute.make_rmem_tensor(alay, Float16)
            P01 = cute.make_rmem_tensor(alay, Float16)
            P10 = cute.make_rmem_tensor(alay, Float16)
            P11 = cute.make_rmem_tensor(alay, Float16)
            Q00 = cute.make_tensor(
                cute.recast_ptr(P00.iterator, dtype=Int32), cute.make_layout((4,))
            )
            Q01 = cute.make_tensor(
                cute.recast_ptr(P01.iterator, dtype=Int32), cute.make_layout((4,))
            )
            Q10 = cute.make_tensor(
                cute.recast_ptr(P10.iterator, dtype=Int32), cute.make_layout((4,))
            )
            Q11 = cute.make_tensor(
                cute.recast_ptr(P11.iterator, dtype=Int32), cute.make_layout((4,))
            )
            F = cute.make_rmem_tensor((8,), Float32)
            Fb = cute.make_rmem_tensor((8,), Float32)

            # this thread's first row inside the tile.  The eight fragment rows of a warp are permuted
            # (lane//4 rotated so one half-warp reads rows 0,2,4,6, SW128 128-byte rows) so that the four rows of one half-warp LDS.64 land on
            # disjoint shared-memory banks; the epilogue writes the very same rows, so results are identical.
            li = lane // 4
            r_loc = wq * 16 + ((li & 3) << 1) + (li >> 2)  # row inside this warpgroup's A boxes
            sAw = sA[(None, None, None, wg)]  # this warpgroup's private activation ring
            fullA = fullA + wg * AGROUPS
            emptyA = emptyA + wg * AGROUPS
            klane = (lane % 4) * 2
            pol_keep = make_policy(
                "evict_normal"
            )  # gates / parked T0: re-read within the tile (normal priority:
            # the evict_last class is reserved for the 5.8 MB of weights)
            pol_stream = make_policy("evict_first")  # final outputs: never re-read
            skew = Int32(1)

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
            first_tile = Boolean(True)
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
                    row_scales = None
                    next_row_context = None
                    if cutlass.const_expr(row_scale is not None):
                        scale_row = row_begin + wg * HROWS + r_loc
                        scale_end = row_begin + cutlass.max(valid - 1, Int32(0))
                        scale_limit = row_scale.shape[0] - 1
                        sr0 = cutlass.min(cutlass.min(scale_row, scale_end), scale_limit)
                        sr1 = cutlass.min(cutlass.min(scale_row + 8, scale_end), scale_limit)
                        row_scales = (row_scale[sr0], row_scale[sr1])
                        next_begin, next_valid = row_begin, valid
                        next_unit = unit + nunits
                        if cutlass.const_expr(self.routed):
                            found_next = Boolean(False)
                            while next_unit < nwork and not found_next:
                                nv = tiles[next_unit, 1]
                                if nv > 0:
                                    next_begin = tiles[next_unit, 0]
                                    next_valid = nv
                                    found_next = Boolean(True)
                                next_unit = next_unit + nunits
                        else:
                            if next_unit < nwork:
                                next_tile = next_unit * CLUSTER + rank if mcast else next_unit
                                next_begin = Int32(0)
                                next_valid = Int32(0)
                                if next_tile < ntiles:
                                    next_begin = next_tile * BM
                                    next_valid = cutlass.min(Int32(BM), rows - next_begin)
                        next_end = next_begin + cutlass.max(next_valid - 1, Int32(0))
                        # These warp-uniform bounds replace two long-lived scale values.
                        next_row_context = (next_begin, next_end)
                    if tq == 0:
                        sCtx[2 * wg] = row_begin
                        sCtx[2 * wg + 1] = valid
                    prims.barrier_cta_sync(2 + wg, thread_count=128)
                    if skew == 1:
                        if wg == 1:
                            prims.barrier_cta_sync(1, thread_count=256)
                    if first_tile:
                        # prologue: both K16 steps of pass 0 stage 0 (m0, real only) from the tile's first A box
                        slotA0 = a & (ASLOTS - 1)
                        cute.arch.mbarrier_wait(fullA + (slotA0 >> 1), (a >> 2) & 1)
                        self.load_split_stage(
                            sAw,
                            r_loc,
                            klane,
                            slotA0,
                            slotA0,
                            Boolean(False),
                            F,
                            Fb,
                            ((Q00, Q01), (Q10, Q11)),
                            row_scales,
                        )
                        cute.arch.fence_view_async_shared()
                        cute.arch.sync_warp()
                        # First K32 half only: retain this A group until the lookahead converts its odd half.
                        first_tile = Boolean(False)
                    for i in cutlass.range(NPASS, unroll=1):
                        q = table_get(tbl, SEQ_ROW0, i)
                        qn = table_get(
                            tbl, SEQ_ROW0, i + 1
                        )  # (padding 0 after the last pass; unused then)
                        last = i == NPASS - 1
                        g, a = self.run_pass(
                            mma56,
                            mma72,
                            bfrag56,
                            bfrag72,
                            fullB,
                            emptyB,
                            fullA,
                            emptyA,
                            g,
                            a,
                            q,
                            qn,
                            tbl,
                            sCtx,
                            tq,
                            peer,
                            Q00,
                            Q01,
                            Q10,
                            Q11,
                            P00,
                            P01,
                            P10,
                            P11,
                            F,
                            Fb,
                            sAw,
                            r_loc,
                            klane,
                            last,
                            pol_keep,
                            pol_stream,
                            wg,
                            skew,
                            sCache,
                            output,
                            aux,
                            bias,
                            row_scales,
                            next_row_context,
                            row_scale,
                        )
                        skew = Int32(0)
                    # A faster warp may not overwrite its WG's row context
                    # until every warp has finished the tile's final read.
                    prims.barrier_cta_sync(2 + wg, thread_count=128)
                unit = unit + nunits

        # ------------------------------------------------------------------------------ kernel
        @cute.kernel
        def kernel(
            self,
            tma_b,
            tt_b,
            tma_a0,
            tt_a0,
            tma_a1,
            tt_a1,
            tma_a2,
            tt_a2,
            tma_ap1,
            tt_ap1,
            tma_ap2,
            tt_ap2,
            mma56,
            mma72,
            sb_layout,
            sb56_layout,
            sb72_layout,
            sb_copy_layout,
            sa_layout,
            sa_pair_layout,
            bias,
            tiles,
            output,
            aux,
            tbl,
            rows: Int32,
            ntiles: Int32,
            nb: Int32,
            grid_x: Int32,
            row_scale,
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
            sB_ptr = smem.allocate_array(
                Float16, 2 * PATH * BK * NPLANE * BSTAGES, byte_alignment=1024
            )
            sB56 = cute.make_tensor(
                cute.recast_ptr(sB_ptr, sb56_layout.inner, dtype=Float16),
                sb56_layout.outer,
            )
            # Row56 is1792 FP16 elements (3584bytes) from the original box
            # base, a multiple of the K_SW64 swizzle period.
            sB72 = cute.make_tensor(
                cute.recast_ptr(sB_ptr + 56 * BK, sb72_layout.inner, dtype=Float16),
                sb72_layout.outer,
            )
            sBcopy = cute.make_tensor(
                cute.recast_ptr(sB_ptr, sb_copy_layout.inner, dtype=Float16),
                sb_copy_layout.outer,
            )
            sA = smem.allocate_tensor(
                Float32, sa_layout.outer, byte_alignment=1024, swizzle=sa_layout.inner
            )
            sAPair = cute.make_tensor(sA.iterator, sa_pair_layout.outer)
            # Nine pass rows and one selected sequence use 400 bytes as signed Int16.
            sTbl = smem.allocate_tensor(
                Int16, cute.make_layout((NTROWS, TF), stride=(TF, 1)), byte_alignment=16
            )
            fullB = smem.allocate_array(Int64, BSTAGES, byte_alignment=8)
            emptyB = smem.allocate_array(Int64, BSTAGES, byte_alignment=8)
            fullA = smem.allocate_array(Int64, 2 * AGROUPS, byte_alignment=8)
            emptyA = smem.allocate_array(Int64, 2 * AGROUPS, byte_alignment=8)
            # Four Int32 fields fit in the existing alignment gap before
            # the128-byte-aligned T0 slab, without increasing dynamic SMEM.
            sCtx = smem.allocate_tensor(Int32, cute.make_layout((4,)), byte_alignment=16)
            sCache = smem.allocate_tensor(
                Float32, cute.make_layout((96, 256), stride=(256, 1)), byte_alignment=128
            )
            sBias = smem.allocate_tensor(Float32, cute.make_layout((NBIAS,)), byte_alignment=128)

            if warp == 0:
                with cute.arch.elect_one():
                    for i in cutlass.range_constexpr(BSTAGES):
                        cute.arch.mbarrier_init(fullB + i, 1)
                        cute.arch.mbarrier_init(emptyB + i, 8 * (CLUSTER if mcast else 1))
                    for i in cutlass.range_constexpr(2 * AGROUPS):
                        cute.arch.mbarrier_init(fullA + i, 1)
                        cute.arch.mbarrier_init(emptyA + i, 4)
                cpasync.prefetch_descriptor(tma_b)
                cpasync.prefetch_descriptor(tma_a0)
                cpasync.prefetch_descriptor(tma_a1)
                cpasync.prefetch_descriptor(tma_a2)
                cpasync.prefetch_descriptor(tma_ap1)
                cpasync.prefetch_descriptor(tma_ap2)
            # Initialize all speculative/tail A bytes in this timed launch.
            # Generic zeros are published before any async TMA can overwrite A.
            initialized_a = cute.make_tensor(
                sA.iterator, cute.make_layout((2 * HROWS * BK * ASLOTS,))
            )
            zero_quad = cutlass.Vector.from_elements(
                (Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)), Float32
            )
            for i in cutlass.range(4 * tid, 2 * HROWS * BK * ASLOTS, 4 * THREADS, unroll=1):
                prims.store_ext(
                    zero_quad,
                    (initialized_a.iterator + i).align(16),
                    shared_space=prims.SharedSpace.shared_cta,
                )
            cute.arch.fence_view_async_shared()
            if wgi > 0:
                for i in cutlass.range(tid - 128, NBIAS, 256, unroll=1):
                    sBias[i] = bias[i]
            for i in cutlass.range(tid, NTROWS * TF, THREADS, unroll=1):
                shared_row = i // TF
                source_row = shared_row if shared_row < NPASS else SEQ_ROW0 + seq
                sTbl[shared_row, i % TF] = Int16(table_get(tbl, source_row, i % TF))
            cute.arch.mbarrier_init_fence()
            cute.arch.barrier()  # publish the immutable table and initialized barriers
            if cutlass.const_expr(mcast):
                cute.arch.cluster_arrive_relaxed()
                cute.arch.cluster_wait()
            else:
                cute.arch.barrier()

            gb = cute.local_tile(tt_b, (PATH, BK, NPLANE), (None, None, None))
            one = cute.make_layout(1)
            cta_layout = cute.make_layout(CLUSTER if mcast else 1)
            sb_part, gpacked = cpasync.tma_partition(
                tma_b,
                rank,
                cta_layout,
                cute.group_modes(sBcopy, 0, 3),
                cute.group_modes(gb, 0, 3),
            )
            gA0 = cute.local_tile(tt_a0, (HROWS, BK, 2), (None, None, None))
            gA1 = cute.local_tile(tt_a1, (HROWS, BK, 2), (None, None, None))
            gA2 = cute.local_tile(tt_a2, (HROWS, BK, 2), (None, None, None))
            sa_part, ga0 = cpasync.tma_partition(
                tma_a0, 0, one, cute.group_modes(sAPair, 0, 3), cute.group_modes(gA0, 0, 3)
            )
            _, ga1 = cpasync.tma_partition(
                tma_a1, 0, one, cute.group_modes(sAPair, 0, 3), cute.group_modes(gA1, 0, 3)
            )
            _, ga2 = cpasync.tma_partition(
                tma_a2, 0, one, cute.group_modes(sAPair, 0, 3), cute.group_modes(gA2, 0, 3)
            )

            gAP1 = cute.local_tile(tt_ap1, (HROWS, BK, 2), (None, None, None))
            gAP2 = cute.local_tile(tt_ap2, (HROWS, BK, 2), (None, None, None))
            sa_pair_part, gap1 = cpasync.tma_partition(
                tma_ap1, 0, one, cute.group_modes(sAPair, 0, 3), cute.group_modes(gAP1, 0, 3)
            )
            _, gap2 = cpasync.tma_partition(
                tma_ap2, 0, one, cute.group_modes(sAPair, 0, 3), cute.group_modes(gAP2, 0, 3)
            )

            if wgi == 0:
                cute.arch.setmaxregister_decrease(REGS_PRODUCER)
                if warp == 0:
                    self.producer_b(
                        tma_b,
                        gpacked,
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
                elif warp == 1 or warp == 2:
                    # Warp 1 feeds consumer warpgroup 0, warp 2 feeds consumer warpgroup 1.
                    wsel = cute.arch.make_warp_uniform(warp - 1)
                    self.producer_a(
                        tma_a0,
                        tma_a1,
                        tma_a2,
                        ga0,
                        ga1,
                        ga2,
                        tma_ap1,
                        tma_ap2,
                        gap1,
                        gap2,
                        sa_pair_part,
                        sAPair,
                        tt_ap1,
                        tt_ap2,
                        sa_part,
                        sA,
                        tt_a0,
                        tt_a1,
                        tt_a2,
                        fullA + wsel * AGROUPS,
                        emptyA + wsel * AGROUPS,
                        sTbl,
                        tiles,
                        rows,
                        ntiles,
                        grid_x,
                        bid,
                        rank,
                        seq,
                        wsel,
                    )
            else:
                cute.arch.setmaxregister_increase(REGS_CONSUMER)
                self.consumer(
                    mma56,
                    mma72,
                    sB56,
                    sB72,
                    sA,
                    sCache,
                    tiles,
                    sBias,
                    output,
                    aux,
                    sTbl,
                    sCtx,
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
                    row_scale,
                )
            if cutlass.const_expr(mcast):
                cute.arch.cluster_arrive_relaxed()
                cute.arch.cluster_wait()


_LOCK = threading.RLock()
_COMPILED = {}
_COMBINED_PACK_COMPILED = {}
_TABLES = {}
_TABLE_EVENTS = {}


def _table(device_index):
    table = _TABLES.get(device_index)
    if table is None:
        with _LOCK:
            table = _TABLES.get(device_index)
            if table is None:
                table = torch.tensor(
                    _full_table(),
                    dtype=torch.int32,
                    device=torch.device("cuda", device_index),
                )
                ready = torch.cuda.Event()
                ready.record(torch.cuda.current_stream(device_index))
                _TABLE_EVENTS[device_index] = ready
                _TABLES[device_index] = table
    # A cached immutable table may be consumed first from another stream.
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


def prepare_forward_weights(weight_big, weight_small):
    """Rearrange immutable FP16 planes once into the native TMA layout."""
    device_index, architecture, _ = _device_info(weight_big.device)
    with torch.cuda.device(device_index):
        packed = torch.empty(
            (2 * weight_big.numel(),), dtype=torch.float16, device=weight_big.device
        )
        tensors = tuple(t.detach().view(-1) for t in (weight_big, weight_small, packed))
        key = (device_index, architecture)
        fn = _COMBINED_PACK_COMPILED.get(key)
        if fn is None:
            with _LOCK:
                fn = _COMBINED_PACK_COMPILED.get(key)
                if fn is None:
                    fn = compile_kernel(
                        cute.compile,
                        _launch_combined_pack,
                        *(_cute_1d(t) for t in tensors),
                        make_fake_stream(use_tvm_ffi_env_stream=False),
                        options="--enable-tvm-ffi remarks{ptx}",
                    )
                    _COMBINED_PACK_COMPILED[key] = fn
        stream = CUstream(torch.cuda.current_stream(device_index).cuda_stream)
        fn(*tensors, stream)
    return packed


def _run_forward_out(
    m0, m1, m2, packed_weights, bias, row_tiles, output, auxiliary, *, routed, row_scale=None
):
    rows = int(m0.shape[0])
    nb = int(packed_weights.numel() // (NPLANE * PATH * PATH))
    if rows <= 0:
        return
    device_index, architecture, sm_count = _device_info(m0.device)
    with torch.cuda.device(device_index):
        torch_stream = torch.cuda.current_stream(device_index)
        packed_weights.record_stream(torch_stream)
        if row_scale is not None:
            row_scale.record_stream(torch_stream)
        ntiles = int(row_tiles.shape[0]) if routed else (rows + BM - 1) // BM
        if routed:
            grid_x = max(1, min(ntiles, sm_count))
        else:
            npairs = (ntiles + CLUSTER - 1) // CLUSTER
            grid_x = CLUSTER * max(1, min(npairs, sm_count // CLUSTER))
        packed2 = packed_weights.view(nb * CH_PER_KB * NPLANE * PATH, BK)
        tbl = _table(device_index)
        tensors = tuple(
            t.detach() for t in (m0, m1, m2, packed2, bias, row_tiles, output, auxiliary, tbl)
        )
        key = (
            device_index,
            architecture,
            routed,
            row_scale is not None,
            tuple(tuple(t.stride()) for t in tensors),
        )
        fn = _COMPILED.get(key)
        if fn is None:
            with _LOCK:
                fn = _COMPILED.get(key)
                if fn is None:
                    args = (
                        *(_cute_2d(t) for t in tensors[:4]),
                        _cute_1d(tensors[4]),
                        *(_cute_2d(t) for t in tensors[5:]),
                        Int32(rows),
                        Int32(ntiles),
                        Int32(nb),
                        Int32(grid_x),
                        make_fake_stream(use_tvm_ffi_env_stream=False),
                        from_dlpack(
                            row_scale, assumed_align=4, enable_tvm_ffi=True
                        ).mark_layout_dynamic(leading_dim=0)
                        if row_scale is not None
                        else None,
                    )
                    fn = compile_kernel(
                        cute.compile,
                        Conv1(routed, MCAST),
                        *args,
                        options="--enable-tvm-ffi remarks{ptx}",
                    )
                    _COMPILED[key] = fn
        stream = CUstream(torch_stream.cuda_stream)
        fn(*tensors, rows, ntiles, nb, grid_x, stream, row_scale)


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
    row_scale: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run the persistent scaled FP16x3 Conv1 with its fused bias/gate epilogue."""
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

    rows = int(m0.shape[0])
    if row_scale is not None:
        if (
            row_scale.dtype != torch.float32
            or row_scale.device != m0.device
            or tuple(row_scale.shape) != (rows,)
            or not row_scale.is_contiguous()
            or row_scale.requires_grad
        ):
            raise ValueError("row_scale must be frozen contiguous FP32 [rows] on the input device")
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
    if native_forward is None:
        native_forward = prepare_forward_weights(weight_big_gnk, weight_small_gnk)
    _validate_native_weight(
        native_forward,
        name="native_forward",
        device=m0.device,
        shape=(2 * weight_big_gnk.numel(),),
    )
    _run_forward_out(
        m0,
        m1,
        m2,
        native_forward,
        bias,
        row_tiles,
        output,
        auxiliary,
        routed=routed,
        row_scale=row_scale,
    )
    return output, auxiliary


__all__ = ["prepare_forward_weights", "run_conv1_forward"]
