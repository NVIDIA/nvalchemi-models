# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Register-high/shared-low A, three K64 B stages, target-A8 visitor.

Aligned quads, pairs and scalars cover only each visitor's live coefficient
set. Blocks load on first use and retain only the existing per-step CSE
lifetime; no full-tile register cache or coefficient shuffle is introduced.
"""

# Fused UMA-S scaled FP16x3 radial-FC3 + source/target Wigner visitor, CuTe DSL / SM90a.
#
# One CTA owns a 128-edge tile.  The 1536 radial columns are computed as twelve
# 128-column "virtual groups" (VGs).  A VG gathers, for one channel slice, every
# radial group that shares one node-feature row band on one side:
#
#   VG 0..3  : source groups 0,4,8,10  x channels [32cs, 32cs+32)  (x rows 0,4..8)
#   VG 4..7  : target groups 1,5,9,11  x channels [32cs, 32cs+32)
#   VG 8..9  : source groups 2,6       x channels [64h, 64h+64)    (x rows 1..3)
#   VG 10..11: target groups 3,7       x channels [64h, 64h+64)
#
# Each output column keeps exactly its own K order: for each consecutive K16 the
# three products a1*b0, a0*b1, a0*b0 run on m64n128k16 shared/shared and register/shared products into fresh K32 FP32
# partial, which is added to the FP32 total (RNE, no FTZ).  Only the column
# grouping changes, so every node-feature row of an edge is gathered once per
# side instead of once per radial group.  The B planes arrive as four 32-row
# Native grouped TMA copies cover each physical K64 stage.
#
# Warp roles (four warpgroups, setmaxnreg-rebalanced):
#   WG0/WG1  MMA: register-high/shared-low A, N128 partials and totals,
#            memory; warp 0 also streams B with TMA (continuously across tiles).
#   WG2/WG3  Wigner epilogue: gathers, bias, ordered rotation, radial scaling,
#            output stores.  Warp e owns tile rows 16e..16e+15.
# Each MMA warp hands its own 16 staged rows to the matching epilogue warp
# through a per-pair FULL/EMPTY mbarrier, so VG v+1's MMA runs underneath VG
# v's epilogue and no warp waits for the whole CTA at a handoff.  No [E,1536]
# radial tensor is materialised.

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
import cutlass.utils.hopper_helpers as sm90_utils
from cutlass.experimental import primitives as prims
from cutlass.memory import SmemAllocator
from cutlass.tensor_utils import LayoutEnum

from nvalchemi_models.models.uma._kernels.common.radial_wigner_math import ordered_dot
from nvalchemi_models.models.uma._kernels.common.row_scaling import (
    row_scale_from_amax,
    row_unscale_factor,
)

from ._cache_policy import make_l2_policy as _l2_policy
from .partial_sums import (
    PRODUCT_UNSCALE,
    add_partial,
    merge_owned_row_max_bits,
    rescale_rows,
    split_scaled_fp16,
)

TILE_M = 128  # edges per CTA
TILE_N = 128  # radial columns per virtual group
TILE_K = 16  # mandated K16 issue granularity
STAGE_K = 64  # each physical B stage serves two independent K32 partials
BOX_N = 32  # B rows per TMA box
NBOX = TILE_N // BOX_N  # TMA boxes per plane per stage
NMMA_THREADS = 256  # two MMA warpgroups
NEPI_THREADS = 256  # two epilogue warpgroups
NTHREADS = NMMA_THREADS + NEPI_THREADS
MMA_REGS = 168  # 160 persistent numerical registers plus descriptor/address headroom
EPI_REGS = 88  # target bank48; source/B bank24; measured pressure required
NVG = 12
NVG_A = 8  # VGs 0..7 are type A (32-channel slices, four groups)
NKC = 128 // TILE_K  # 8 k-blocks per VG
NCHUNK = 128 // 32  # four mandated K32 numerical partials per VG
BSTAGE_PER_VG = 128 // STAGE_K
STEPS_PER_TILE = NVG * BSTAGE_PER_VG  # 24 physical K64 stages per tile
NBUF = 2  # B planes (b0, b1) held per pipeline stage
NSTAGE = 3  # register-leading A funds a third native K64 B stage
PREFILL = NSTAGE  # prime all three K64 buffers before the first virtual group
SRAD_PITCH = 136  # row pitch == 8 mod 32 words: conflict-free R2S STS.64
WIG = 35  # Wigner columns per edge
WIG_PITCH = 36  # padded shared row: 16-byte aligned rows give LDS.128 coefficient loads
BAR_MMA = 1  # named barrier: the 256 MMA threads
BAR_EPI = 3  # named barrier: the 256 epilogue threads
NPAIR = NMMA_THREADS // 32  # MMA warp e and epilogue warp e share tile rows 16e..16e+15
BAR_FULL0 = 4
BAR_EMPTY0 = 8
HANDOFF_THREADS = 128

# three products per K16 block, in the mandated issue order: (A plane, B plane)
PROD_ORDER = ((1, 0), (0, 1), (0, 0))

# Radial groups per VG slot (source side; target side adds one).
GROUPS_A = (0, 4, 8, 10)
GROUPS_B = (2, 6)
# (output mode, output row, Wigner offset, first x register, rows, slot)
OUTPUTS_A = (
    (0, 0, 0, 0, 1, 0),
    (0, 2, 20, 1, 5, 1),
    (1, 1, 25, 1, 5, 2),
    (1, 3, 15, 1, 5, 2),
    (2, 0, 30, 1, 5, 3),
    (2, 1, 10, 1, 5, 3),
)
OUTPUTS_B = (
    (0, 1, 4, 0, 3, 0),
    (1, 0, 7, 0, 3, 1),
    (1, 2, 1, 0, 3, 1),
)

# Target type-A: two groups x64 channels; source keeps four groups x32.
KINDS_A = (
    ((4, 8), (4, 5, 6, 7, 8), ((0, 2, 20, 0, 5, 0), (1, 1, 25, 0, 5, 1), (1, 3, 15, 0, 5, 1))),
    ((0, 10), (0, 4, 5, 6, 7, 8), ((0, 0, 0, 0, 1, 0), (2, 0, 30, 1, 5, 1), (2, 1, 10, 1, 5, 1))),
)

NSTEP_B = 4  # four edges per warp step

# Keep global coefficient loads in their original contiguous order. Shared
# columns0..24 hold original10..34;25 holds0;26 is padding;27..35 hold1..9.
# Slot0 needs only the final pair,limiting early live coefficients to one.
WIGNER_PACKED_COLUMNS = (25,) + tuple(range(27, 36)) + tuple(range(25))
COEF_BLOCKS_A = tuple(
    (4 * (p // 4), 2 if 24 <= p < 26 else 4, p % 4) for p in WIGNER_PACKED_COLUMNS
)
COEF_BLOCKS_B = tuple(
    (27, 1, 0) if p == 27 else (4 * (p // 4), 4, p % 4) for p in WIGNER_PACKED_COLUMNS[:10]
)


class RadialWignerFused:
    def __init__(
        self, use_perm: bool = False, emit_row_scale: bool = False, scale_source: bool = False
    ):
        self.acc_dtype = cutlass.Float32
        self.ab_dtype = cutlass.Float16
        # Tiles walk the edge permutation written by split.EdgeSplit (tile row r
        # is edge perm[tile_base + r]); otherwise row r is edge tile_base + r.
        self.use_perm = use_perm
        self.emit_row_scale = emit_row_scale
        self.scale_source = scale_source

    # -------------------------------------------------------- plain helpers
    # (no decorator: straight-line code only, traced inline by the caller)
    @cute.jit
    def _produce(self, mp, ps, atom_big, gBig, atom_sml, gSml, tBsB):
        # B does not depend on the edge tile: step s of any tile is
        # VG=(s%24)//2 and K64=s%2; the stream wraps across tiles.
        cnt = ps.count % STEPS_PER_TILE
        v = cnt // BSTAGE_PER_VG
        # Map visit order target-A, source-A, target-B, source-B to physical VG.
        v = v ^ (4 - 2 * ((v >> 3) & 1))
        kk = cnt % BSTAGE_PER_VG
        # Branch-free VG decode: type A (v < 8) side = v/4, slice = v%4;
        # type B (v >= 8) side = (v-8)/2, half = (v-8)%2.
        is_b = (v >> 3) & 1  # noqa: F841 - Retain the validated device schedule.
        side_a = (v >> 2) & 1
        cs = v & 3
        w = v - 8
        side_b = (w >> 1) & 1
        hb = w & 1
        st = ps.index
        mp.producer_acquire(ps)
        bar = mp.producer_get_barrier(ps)
        if v < NVG_A // 2:
            # Source side: the GO axis is group // 4, so one rank-five box copies
            # the equally spaced first three groups directly into shared rows0..95.
            cute.copy(
                atom_big[1],
                gBig[1][(None, (0, kk, cs, side_a, 0))],
                tBsB[1][(None, NBUF * st)],
                tma_bar_ptr=bar,
            )
            cute.copy(
                atom_sml[1],
                gSml[1][(None, (0, kk, cs, side_a, 0))],
                tBsB[1][(None, NBUF * st + 1)],
                tma_bar_ptr=bar,
            )
            rt = 4 * (GROUPS_A[3] + side_a) + cs
            cute.copy(
                atom_big[0],
                gBig[0][(None, (rt, kk))],
                tBsB[0][(None, NBUF * st * NBOX + 3)],
                tma_bar_ptr=bar,
            )
            cute.copy(
                atom_sml[0],
                gSml[0][(None, (rt, kk))],
                tBsB[0][(None, (NBUF * st + 1) * NBOX + 3)],
                tma_bar_ptr=bar,
            )
        elif v < NVG_A:
            # Target side: cs = 2*half + kind.  Kind 0 holds groups 4/8, kind 1 groups 0/10;
            # each contributes both 32-row quarters of its 64-channel half in
            # N order (slot, quarter), matching the visitor's radial columns.
            kind = cs & 1
            ha = cs >> 1
            g0 = 4 - 4 * kind + side_a
            g1 = 8 + 2 * kind + side_a
            for q in cutlass.range_constexpr(2):
                rt0 = 4 * g0 + 2 * ha + q
                rt1 = 4 * g1 + 2 * ha + q
                cute.copy(
                    atom_big[0],
                    gBig[0][(None, (rt0, kk))],
                    tBsB[0][(None, NBUF * st * NBOX + q)],
                    tma_bar_ptr=bar,
                )
                cute.copy(
                    atom_big[0],
                    gBig[0][(None, (rt1, kk))],
                    tBsB[0][(None, NBUF * st * NBOX + 2 + q)],
                    tma_bar_ptr=bar,
                )
                cute.copy(
                    atom_sml[0],
                    gSml[0][(None, (rt0, kk))],
                    tBsB[0][(None, (NBUF * st + 1) * NBOX + q)],
                    tma_bar_ptr=bar,
                )
                cute.copy(
                    atom_sml[0],
                    gSml[0][(None, (rt1, kk))],
                    tBsB[0][(None, (NBUF * st + 1) * NBOX + 2 + q)],
                    tma_bar_ptr=bar,
                )
        else:
            # Q2 x GO2 is both64-channel quarters of groups2/6 or3/7,
            # already in the exact N128 virtual-group order consumed by MMA.
            cute.copy(
                atom_big[2],
                gBig[2][(None, (0, kk, hb, 2 + side_b, 0))],
                tBsB[2][(None, NBUF * st + 0)],
                tma_bar_ptr=bar,
            )
            cute.copy(
                atom_sml[2],
                gSml[2][(None, (0, kk, hb, 2 + side_b, 0))],
                tBsB[2][(None, NBUF * st + 1)],
                tma_bar_ptr=bar,
            )
        mp.producer_commit(ps)

    @cute.jit
    def _issue_k32(
        self, tiled_ss, tiled_rs, partial, tCrLow, rHi, tCrB, chunk: cutlass.Constexpr, stage
    ):
        """One full N128 partial, with required SS-low/RS-high product order."""
        acc_field = cute.nvgpu.warpgroup.Field.ACCUMULATE
        cute.nvgpu.warpgroup.fence()
        tiled_rs.set(acc_field, True)
        for half in cutlass.range_constexpr(2):
            kb = 2 * chunk + half
            kh = 2 * (chunk % 2) + half
            st = stage
            tiled_ss.set(acc_field, half != 0)
            cute.gemm(
                tiled_ss,
                partial,
                tCrLow[(None, None, kb, 0)],
                tCrB[(None, None, kh, NBUF * st)],
                partial,
            )
            cute.gemm(
                tiled_rs,
                partial,
                rHi[(None, None, kb)],
                tCrB[(None, None, kh, NBUF * st + 1)],
                partial,
            )
            cute.gemm(
                tiled_rs,
                partial,
                rHi[(None, None, kb)],
                tCrB[(None, None, kh, NBUF * st)],
                partial,
            )
        cute.nvgpu.warpgroup.commit_group()
        return tiled_ss, tiled_rs

    @cute.jit
    def _mma_row_barrier(self, wg_idx):
        if wg_idx == 0:
            prims.barrier_cta_sync(1, thread_count=128)
        else:
            prims.barrier_cta_sync(2, thread_count=128)

    @cute.jit
    def _source_row_scale(self, metadata, perm, tile, edges, row):
        scale = self.acc_dtype(256.0)
        if cutlass.const_expr(self.scale_source):
            edge = tile * TILE_M + row
            if edge < edges:
                if cutlass.const_expr(self.use_perm):
                    edge = perm[edge]
                scale = metadata[cutlass.Int64(edge)]
        return scale

    @cute.jit
    def _load_high_low(
        self,
        rHi,
        sLow,
        t_idx,
        n_tiles,
        edges,
        row,
        cp,
        mSrcP,
        mPerm,
        src_policy,
        source_scale0,
        source_scale1,
    ):
        """Keep leading A in public RS fragment order and stage only residual A.

        Each thread owns two rows and64 FP16 values of each plane. Source
        pairs are loaded in the documented m64nNk16 register-A coordinates.
        """
        fsrc = cute.make_rmem_tensor((2, 2, 2 * NKC), self.acc_dtype)
        fsrc.fill(0.0)
        src_atom = cute.make_copy_atom(cute.nvgpu.CopyG2ROp(), self.acc_dtype, num_bits_per_copy=64)
        valid_tile = t_idx < n_tiles
        for h in cutlass.range_constexpr(2):
            e = t_idx * TILE_M + row + 8 * h
            if valid_tile and e < edges:
                pe = e
                if cutlass.const_expr(self.use_perm):
                    pe = mPerm[e]
                for j in cutlass.range_constexpr(2 * NKC):
                    cute.copy(
                        src_atom,
                        mSrcP[(cutlass.Int64(pe), cp + 4 * j, None)],
                        fsrc[(None, h, j)],
                        cache_policy=src_policy,
                    )
        sLow2 = cute.zipped_divide(sLow, (1, 2, 1))
        for h in cutlass.range_constexpr(2):
            for j in cutlass.range_constexpr(2 * NKC):
                scale = source_scale0 if h == 0 else source_scale1
                p0, p1 = split_scaled_fp16(fsrc[(None, h, j)].load(), scale)
                rHi[((None, h, j % 2), 0, j // 2)].store(p0)
                residual = cute.make_rmem_tensor((2,), self.ab_dtype)
                residual.store(p1)
                cute.autovec_copy(
                    residual,
                    sLow2[((0, None, 0), (row + 8 * h, cp + 4 * j, 0))],
                )

    @cute.jit
    def _copy_wigner(self, mW: cute.Tensor, sWig: cute.Tensor, dst, src):
        atom = cute.make_copy_atom(
            cute.nvgpu.cpasync.CopyG2SOp(), self.acc_dtype, num_bits_per_copy=32
        )
        source = cute.make_tensor(mW.iterator + src, cute.make_layout(1))
        target = cute.make_tensor(sWig.iterator + dst, cute.make_layout(1))
        cute.copy(atom, source, target)

    @cute.jit
    def _gather_a(self, node, c4, mX, ldx_atom, fx, x_policy):
        cute.copy(ldx_atom, mX[(node, 0, c4, None)], fx[0], cache_policy=x_policy)
        for j in cutlass.range_constexpr(5):
            cute.copy(ldx_atom, mX[(node, 4 + j, c4, None)], fx[1 + j], cache_policy=x_policy)

    @cute.jit
    def _gather_b(self, node, c4, u: cutlass.Constexpr, mX, ldx_atom, fx, x_policy):
        for j in cutlass.range_constexpr(3):
            cute.copy(
                ldx_atom,
                mX[(node, 1 + j, c4, None)],
                fx[3 * u + j],
                cache_policy=x_policy,
            )

    @cute.jit
    def _epi_load_t8(
        self,
        kind: cutlass.Constexpr,
        ha: cutlass.Int32,
        step: cutlass.Int32,
        first: cutlass.Constexpr,
        lane: cutlass.Int32,
        wrow: cutlass.Int32,
        sNode: cute.Tensor,
        mX: cute.Tensor,
        ldx_atom: cute.CopyAtom,
        fxa,
        fxb,
        x_policy: cutlass.Int64,
    ):
        """Target-side 64-channel step: sixteen lanes each emit one quad.

        The single feature bank is refilled only when this lane's target node
        differs from its previous step's (same channels, two rows earlier).
        """
        rows = KINDS_A[kind][1]
        row = wrow + 2 * step + lane // 16
        c4 = 16 * ha + lane % 16
        node = cutlass.Int64(sNode[TILE_M + row])
        if cutlass.const_expr(first):
            for j in cutlass.range_constexpr(len(rows)):
                cute.copy(ldx_atom, mX[(node, rows[j], c4, None)], fxa[j], cache_policy=x_policy)
        else:
            previous_node = cutlass.Int64(sNode[TILE_M + row - 2])
            if node != previous_node:
                for j in cutlass.range_constexpr(len(rows)):
                    cute.copy(
                        ldx_atom, mX[(node, rows[j], c4, None)], fxa[j], cache_policy=x_policy
                    )

    @cute.jit
    def _epi_store_t8(
        self,
        kind: cutlass.Constexpr,
        ha: cutlass.Int32,
        step: cutlass.Int32,
        lane: cutlass.Int32,
        wrow: cutlass.Int32,
        tile_base: cutlass.Int32,
        tile_base_64: cutlass.Int64,
        edges: cutlass.Int32,
        sRad4: cute.Tensor,
        sBias4: cute.Tensor,
        sWig2: cute.Tensor,
        fxa,
        fxb,
        sto_atom: cute.CopyAtom,
        mM0: cute.Tensor,
        mM1: cute.Tensor,
        mM2: cute.Tensor,
        out_policy: cutlass.Int64,
        check: cutlass.Constexpr,
        sEdge: cute.Tensor,
        rMax: cute.Tensor,
    ):
        """A sixteen-lane subgroup stores a complete 256-byte half-row."""
        groups = KINDS_A[kind][0]
        outputs = KINDS_A[kind][2]
        q = lane % 16
        c4 = 16 * ha + q
        row = wrow + 2 * step + lane // 16
        valid = tile_base + row < edges
        if cutlass.const_expr(self.use_perm):
            e64 = cutlass.Int64(sEdge[row])
        else:
            e64 = tile_base_64 + row
        m_rows = (
            cute.make_tensor(
                mM0[(e64, 1, c4, None)].iterator, cute.make_layout((3, 4), stride=(256, 1))
            ),
            cute.make_tensor(
                mM1[(e64, 1, c4, None)].iterator, cute.make_layout((4, 4), stride=(256, 1))
            ),
            cute.make_tensor(
                mM2[(e64, 1, c4, None)].iterator, cute.make_layout((2, 4), stride=(256, 1))
            ),
        )
        max_bits = cutlass.Int32(0)
        wvec = {}
        for slot in cutlass.range_constexpr(2):
            fr = cute.make_rmem_tensor((4,), self.acc_dtype)
            fb = cute.make_rmem_tensor((4,), self.acc_dtype)
            cute.autovec_copy(sRad4[(row, 16 * slot + q, None)], fr)
            cute.autovec_copy(sBias4[(groups[slot] + 1, c4, None)], fb)
            radial_bias = cute.make_rmem_tensor((4,), self.acc_dtype)
            for channel in cutlass.range_constexpr(4):
                radial_bias[channel] = fr[channel] + fb[channel]
            for term in cutlass.range_constexpr(len(outputs)):
                mode, out_row, first, x0, nrows, out_slot = outputs[term]
                if cutlass.const_expr(out_slot == slot):
                    coefficients_list = []
                    for j in cutlass.range_constexpr(nrows):
                        coefficient_col = first + j
                        block_start, block_width, block_offset = COEF_BLOCKS_A[coefficient_col]
                        if cutlass.const_expr(block_start not in wvec):
                            frag = cute.make_rmem_tensor((block_width,), self.acc_dtype)
                            source = cute.make_tensor(
                                sWig2.iterator + row * WIG_PITCH + block_start,
                                cute.make_layout(block_width),
                            )
                            cute.autovec_copy(source, frag)
                            wvec[block_start] = frag
                        coefficients_list.append(wvec[block_start][block_offset])
                    coefficients = tuple(coefficients_list)
                    output = cute.make_rmem_tensor((4,), self.acc_dtype)
                    for channel in cutlass.range_constexpr(4):
                        values = tuple(fxa[x0 + j][channel] for j in range(nrows))
                        output[channel] = ordered_dot(coefficients, values, nrows)
                    for channel in cutlass.range_constexpr(4):
                        output[channel] = radial_bias[channel] * output[channel]
                        if cutlass.const_expr(self.emit_row_scale):
                            magnitude = output[channel].bitcast(cutlass.Int32) & cutlass.Int32(
                                0x7FFFFFFF
                            )
                            max_bits = cutlass.max(max_bits, magnitude)
                    if cutlass.const_expr(check):
                        if valid:
                            cute.copy(
                                sto_atom,
                                output,
                                m_rows[mode][(out_row, None)],
                                cache_policy=out_policy,
                            )
                    else:
                        cute.copy(
                            sto_atom, output, m_rows[mode][(out_row, None)], cache_policy=out_policy
                        )
        if cutlass.const_expr(self.emit_row_scale):
            merge_owned_row_max_bits(rMax, row, max_bits, lane, 16)

    @cute.jit
    def _epi_load(
        self,
        is_b: cutlass.Constexpr,
        side: cutlass.Int32,
        sl: cutlass.Int32,
        step: cutlass.Int32,
        can_reuse: cutlass.Constexpr,
        lane: cutlass.Int32,
        wrow: cutlass.Int32,
        sNode: cute.Tensor,
        sEdge: cute.Tensor,
        mX: cute.Tensor,
        ldx_atom: cute.CopyAtom,
        fx,
        x_policy: cutlass.Int64,
        lds_atom: cute.CopyAtom,
        previous_node: cutlass.Int32,
    ):
        """Issue the node-feature gathers of one epilogue step.

        Source rows have no L1 reuse and use the no-allocate atom; target
        rows keep L1 evict-last for neighbouring warps of the same node.
        """
        # Both A and B8 use this same row. Carry its metadata beside the
        # feature bank so reuse compares and output addresses need no reread.
        row = wrow + 4 * step + lane // 8
        node_id = cutlass.Int32(sNode[side * TILE_M + row])
        node = cutlass.Int64(node_id)
        edge_id = cutlass.Int32(0)
        if cutlass.const_expr(self.use_perm):
            edge_id = cutlass.Int32(sEdge[row])
        if cutlass.const_expr(not is_b):
            c4 = 8 * sl + lane % 8
            # Source steps always gather; the warp-uniform side branch keeps
            # the per-lane target reuse copies out of their instruction stream.
            if cutlass.const_expr(can_reuse):
                if side == 0:
                    self._gather_a(node, c4, mX, lds_atom, fx, x_policy)
                else:
                    if node_id != previous_node:
                        self._gather_a(node, c4, mX, ldx_atom, fx, x_policy)
            else:
                if side == 0:
                    self._gather_a(node, c4, mX, lds_atom, fx, x_policy)
                else:
                    self._gather_a(node, c4, mX, ldx_atom, fx, x_policy)
        else:
            c4 = 16 * sl + lane % 8
            if cutlass.const_expr(can_reuse):
                if side == 0:
                    for quad in cutlass.range_constexpr(2):
                        self._gather_b(node, c4 + 8 * quad, quad, mX, lds_atom, fx, x_policy)
                else:
                    if node_id != previous_node:
                        for quad in cutlass.range_constexpr(2):
                            self._gather_b(node, c4 + 8 * quad, quad, mX, ldx_atom, fx, x_policy)
            else:
                if side == 0:
                    for quad in cutlass.range_constexpr(2):
                        self._gather_b(node, c4 + 8 * quad, quad, mX, lds_atom, fx, x_policy)
                else:
                    for quad in cutlass.range_constexpr(2):
                        self._gather_b(node, c4 + 8 * quad, quad, mX, ldx_atom, fx, x_policy)

        return node_id, edge_id

    @cute.jit
    def _epi_store(
        self,
        is_b: cutlass.Constexpr,
        side: cutlass.Int32,
        sl: cutlass.Int32,
        step: cutlass.Int32,
        lane: cutlass.Int32,
        wrow: cutlass.Int32,
        tile_base: cutlass.Int32,
        tile_base_64: cutlass.Int64,
        edges: cutlass.Int32,
        sRad4: cute.Tensor,
        sBias4: cute.Tensor,
        sWig2: cute.Tensor,
        fx,
        sto_atom: cute.CopyAtom,
        mM0: cute.Tensor,
        mM1: cute.Tensor,
        mM2: cute.Tensor,
        out_policy: cutlass.Int64,
        check: cutlass.Constexpr,
        sEdge: cute.Tensor,
        rMax: cute.Tensor,
        edge_id: cutlass.Int32,
        reverse: cutlass.Constexpr = False,
    ):
        """Bias, ordered Wigner rotation and radial scaling for one epilogue step.

        Full tiles (check=False) store unconditionally, so a row's output
        addresses come from one base per tensor; only the tile holding the edge
        tail predicates its rows.
        """
        if cutlass.const_expr(not is_b):
            rows_per_lane = 1
            vector_width = 4
            groups = GROUPS_A
            outputs = OUTPUTS_A
            coefficient_blocks = COEF_BLOCKS_A
            q = lane % 8
            c4 = 8 * sl + q
            slot_c4 = 8
        else:
            rows_per_lane = 1
            vector_width = 8
            groups = GROUPS_B
            outputs = OUTPUTS_B
            coefficient_blocks = COEF_BLOCKS_B
            q = lane % 8
            c4 = 16 * sl + q
            slot_c4 = 16
        for u in cutlass.range_constexpr(rows_per_lane):
            if cutlass.const_expr(not is_b):
                row = wrow + 4 * step + lane // 8
                xbase = 0
            else:
                row = wrow + 4 * step + lane // 8
                xbase = 0
            valid = tile_base + row < edges
            # One base pointer per output tensor for this (edge, side, channel
            # quad); each output row is then a compile-time offset from it.
            if cutlass.const_expr(self.use_perm):
                e64 = cutlass.Int64(edge_id)
            else:
                e64 = tile_base_64 + row
            m_rows = (
                cute.make_tensor(
                    mM0[(e64, side, c4, None)].iterator,
                    cute.make_layout((3, vector_width), stride=(256, 1)),
                ),
                cute.make_tensor(
                    mM1[(e64, side, c4, None)].iterator,
                    cute.make_layout((4, vector_width), stride=(256, 1)),
                ),
                cute.make_tensor(
                    mM2[(e64, side, c4, None)].iterator,
                    cute.make_layout((2, vector_width), stride=(256, 1)),
                ),
            )
            # This row's coefficient vectors, each loaded before its first use.
            max_bits = cutlass.Int32(0)
            wvec = {}
            for visit in cutlass.range_constexpr(len(groups)):
                if cutlass.const_expr(reverse):
                    slot = len(groups) - 1 - visit
                else:
                    slot = visit
                fr = cute.make_rmem_tensor((vector_width,), self.acc_dtype)
                fb = cute.make_rmem_tensor((vector_width,), self.acc_dtype)
                if cutlass.const_expr(not is_b):
                    cute.autovec_copy(sRad4[(row, slot_c4 * slot + q, None)], fr)
                    cute.autovec_copy(sBias4[(groups[slot] + side, c4, None)], fb)
                else:
                    # The two logical quads are32 channels apart. Each
                    # 128-bit instruction remains coalesced across8 lanes.
                    for quad in cutlass.range_constexpr(2):
                        radial_target = cute.make_tensor(
                            fr.iterator + 4 * quad, cute.make_layout(4)
                        )
                        bias_target = cute.make_tensor(fb.iterator + 4 * quad, cute.make_layout(4))
                        cute.autovec_copy(
                            sRad4[(row, slot_c4 * slot + q + 8 * quad, None)],
                            radial_target,
                        )
                        cute.autovec_copy(
                            sBias4[(groups[slot] + side, c4 + 8 * quad, None)],
                            bias_target,
                        )
                radial_bias = cute.make_rmem_tensor((vector_width,), self.acc_dtype)
                for channel in cutlass.range_constexpr(vector_width):
                    radial_bias[channel] = fr[channel] + fb[channel]
                for term in cutlass.range_constexpr(len(outputs)):
                    mode, out_row, first, x0, nrows, out_slot = outputs[term]
                    if cutlass.const_expr(out_slot == slot):
                        coefficients_list = []
                        for j in cutlass.range_constexpr(nrows):
                            coefficient_col = first + j
                            block_start, block_width, block_offset = coefficient_blocks[
                                coefficient_col
                            ]
                            if cutlass.const_expr(block_start not in wvec):
                                frag = cute.make_rmem_tensor((block_width,), self.acc_dtype)
                                source = cute.make_tensor(
                                    sWig2.iterator + row * WIG_PITCH + block_start,
                                    cute.make_layout(block_width),
                                )
                                cute.autovec_copy(source, frag)
                                wvec[block_start] = frag
                            coefficients_list.append(wvec[block_start][block_offset])
                        coefficients = tuple(coefficients_list)
                        output = cute.make_rmem_tensor((vector_width,), self.acc_dtype)
                        for channel in cutlass.range_constexpr(vector_width):
                            if cutlass.const_expr(not is_b):
                                values = tuple(fx[xbase + x0 + j][channel] for j in range(nrows))
                            else:
                                values = tuple(
                                    fx[3 * (channel // 4) + x0 + j][channel % 4]
                                    for j in range(nrows)
                                )
                            output[channel] = ordered_dot(coefficients, values, nrows)
                        for channel in cutlass.range_constexpr(vector_width):
                            output[channel] = radial_bias[channel] * output[channel]
                            if cutlass.const_expr(self.emit_row_scale):
                                magnitude = output[channel].bitcast(cutlass.Int32) & cutlass.Int32(
                                    0x7FFFFFFF
                                )
                                max_bits = cutlass.max(max_bits, magnitude)
                        if cutlass.const_expr(check):
                            if valid:
                                if cutlass.const_expr(not is_b):
                                    cute.copy(
                                        sto_atom,
                                        output,
                                        m_rows[mode][(out_row, None)],
                                        cache_policy=out_policy,
                                    )
                                else:
                                    for quad in cutlass.range_constexpr(2):
                                        source_quad = cute.make_tensor(
                                            output.iterator + 4 * quad,
                                            cute.make_layout(4),
                                        )
                                        target_quad = cute.make_tensor(
                                            m_rows[mode].iterator + out_row * 256 + 32 * quad,
                                            cute.make_layout(4),
                                        )
                                        cute.copy(
                                            sto_atom,
                                            source_quad,
                                            target_quad,
                                            cache_policy=out_policy,
                                        )
                        else:
                            if cutlass.const_expr(not is_b):
                                cute.copy(
                                    sto_atom,
                                    output,
                                    m_rows[mode][(out_row, None)],
                                    cache_policy=out_policy,
                                )
                            else:
                                for quad in cutlass.range_constexpr(2):
                                    source_quad = cute.make_tensor(
                                        output.iterator + 4 * quad,
                                        cute.make_layout(4),
                                    )
                                    target_quad = cute.make_tensor(
                                        m_rows[mode].iterator + out_row * 256 + 32 * quad,
                                        cute.make_layout(4),
                                    )
                                    cute.copy(
                                        sto_atom,
                                        source_quad,
                                        target_quad,
                                        cache_policy=out_policy,
                                    )
            if cutlass.const_expr(self.emit_row_scale):
                merge_owned_row_max_bits(rMax, row, max_bits, lane, 8)

    @cute.jit
    def _epi_vg_plain(
        self,
        is_b: cutlass.Constexpr,
        side: cutlass.Int32,
        sl: cutlass.Int32,
        lane: cutlass.Int32,
        wrow: cutlass.Int32,
        tile_base: cutlass.Int32,
        tile_base_64: cutlass.Int64,
        edges: cutlass.Int32,
        sNode: cute.Tensor,
        mX: cute.Tensor,
        ldx_atom: cute.CopyAtom,
        sRad4: cute.Tensor,
        sBias4: cute.Tensor,
        sWig2: cute.Tensor,
        fx,
        sto_atom: cute.CopyAtom,
        mM0: cute.Tensor,
        mM1: cute.Tensor,
        mM2: cute.Tensor,
        full_bar: cutlass.Int32,
        empty_bar: cutlass.Int32,
        phase: cutlass.Int32,
        x_policy: cutlass.Int64,
        out_policy: cutlass.Int64,
        check: cutlass.Constexpr,
        sEdge: cute.Tensor,
        rMax: cute.Tensor,
        t_policy: cutlass.Int64,
        lds_atom: cute.CopyAtom,
    ):
        """Onebankretains theproven sequential gather/store schedule."""
        if side != 0:
            x_policy = t_policy
        node_id, edge_id = self._epi_load(
            is_b,
            side,
            sl,
            cutlass.Int32(0),
            False,
            lane,
            wrow,
            sNode,
            sEdge,
            mX,
            ldx_atom,
            fx,
            x_policy,
            lds_atom,
            cutlass.Int32(0),
        )
        prims.barrier_cta_sync(full_bar, thread_count=HANDOFF_THREADS)
        self._epi_store(
            is_b,
            side,
            sl,
            cutlass.Int32(0),
            lane,
            wrow,
            tile_base,
            tile_base_64,
            edges,
            sRad4,
            sBias4,
            sWig2,
            fx,
            sto_atom,
            mM0,
            mM1,
            mM2,
            out_policy,
            check,
            sEdge,
            rMax,
            edge_id,
        )
        for step in cutlass.range(1, NCHUNK, 1, unroll=1):
            node_id, edge_id = self._epi_load(
                is_b,
                side,
                sl,
                step,
                True,
                lane,
                wrow,
                sNode,
                sEdge,
                mX,
                ldx_atom,
                fx,
                x_policy,
                lds_atom,
                node_id,
            )
            self._epi_store(
                is_b,
                side,
                sl,
                step,
                lane,
                wrow,
                tile_base,
                tile_base_64,
                edges,
                sRad4,
                sBias4,
                sWig2,
                fx,
                sto_atom,
                mM0,
                mM1,
                mM2,
                out_policy,
                check,
                sEdge,
                rMax,
                edge_id,
            )
        prims.barrier_cta_arrive(empty_bar, HANDOFF_THREADS)

    @cute.jit
    def _epi_load_b16(
        self,
        is_b: cutlass.Constexpr,
        side: cutlass.Int32,
        sl: cutlass.Int32,
        step: cutlass.Int32,
        can_reuse: cutlass.Constexpr,
        lane: cutlass.Int32,
        wrow: cutlass.Int32,
        sNode: cute.Tensor,
        sEdge: cute.Tensor,
        mX: cute.Tensor,
        ldx_atom: cute.CopyAtom,
        fx,
        x_policy: cutlass.Int64,
        lds_atom: cute.CopyAtom,
        previous_node: cutlass.Int32,
    ):
        """Three float4 feature rows, sixteen lanes per B edge."""
        row = wrow + 2 * step + lane // 16
        node_id = cutlass.Int32(sNode[side * TILE_M + row])
        node = cutlass.Int64(node_id)
        edge_id = cutlass.Int32(0)
        if cutlass.const_expr(self.use_perm):
            edge_id = cutlass.Int32(sEdge[row])
        c4 = 16 * sl + lane % 16
        if side == 0:
            self._gather_b(node, c4, 0, mX, lds_atom, fx, x_policy)
        else:
            if cutlass.const_expr(can_reuse):
                if node_id != previous_node:
                    self._gather_b(node, c4, 0, mX, ldx_atom, fx, x_policy)
            else:
                self._gather_b(node, c4, 0, mX, ldx_atom, fx, x_policy)

        return node_id, edge_id

    @cute.jit
    def _epi_store_b16(
        self,
        is_b: cutlass.Constexpr,
        side: cutlass.Int32,
        sl: cutlass.Int32,
        step: cutlass.Int32,
        lane: cutlass.Int32,
        wrow: cutlass.Int32,
        tile_base: cutlass.Int32,
        tile_base_64: cutlass.Int64,
        edges: cutlass.Int32,
        sRad4: cute.Tensor,
        sBias4: cute.Tensor,
        sWig2: cute.Tensor,
        fx,
        sto_atom: cute.CopyAtom,
        mM0: cute.Tensor,
        mM1: cute.Tensor,
        mM2: cute.Tensor,
        out_policy: cutlass.Int64,
        check: cutlass.Constexpr,
        sEdge: cute.Tensor,
        rMax: cute.Tensor,
        edge_id: cutlass.Int32,
        reverse: cutlass.Constexpr = False,
    ):
        """A sixteen-lane subgroup stores a complete 256-byte half-row."""
        groups = GROUPS_B
        outputs = OUTPUTS_B
        q = lane % 16
        c4 = 16 * sl + q
        row = wrow + 2 * step + lane // 16
        valid = tile_base + row < edges
        if cutlass.const_expr(self.use_perm):
            e64 = cutlass.Int64(edge_id)
        else:
            e64 = tile_base_64 + row
        m_rows = (
            cute.make_tensor(
                mM0[(e64, side, c4, None)].iterator, cute.make_layout((3, 4), stride=(256, 1))
            ),
            cute.make_tensor(
                mM1[(e64, side, c4, None)].iterator, cute.make_layout((4, 4), stride=(256, 1))
            ),
            cute.make_tensor(
                mM2[(e64, side, c4, None)].iterator, cute.make_layout((2, 4), stride=(256, 1))
            ),
        )
        max_bits = cutlass.Int32(0)
        wvec = {}
        for slot in cutlass.range_constexpr(2):
            fr = cute.make_rmem_tensor((4,), self.acc_dtype)
            fb = cute.make_rmem_tensor((4,), self.acc_dtype)
            cute.autovec_copy(sRad4[(row, 16 * slot + q, None)], fr)
            cute.autovec_copy(sBias4[(groups[slot] + side, c4, None)], fb)
            radial_bias = cute.make_rmem_tensor((4,), self.acc_dtype)
            for channel in cutlass.range_constexpr(4):
                radial_bias[channel] = fr[channel] + fb[channel]
            for term in cutlass.range_constexpr(len(outputs)):
                mode, out_row, first, x0, nrows, out_slot = outputs[term]
                if cutlass.const_expr(out_slot == slot):
                    coefficients_list = []
                    for j in cutlass.range_constexpr(nrows):
                        coefficient_col = first + j
                        block_start, block_width, block_offset = COEF_BLOCKS_B[coefficient_col]
                        if cutlass.const_expr(block_start not in wvec):
                            frag = cute.make_rmem_tensor((block_width,), self.acc_dtype)
                            source = cute.make_tensor(
                                sWig2.iterator + row * WIG_PITCH + block_start,
                                cute.make_layout(block_width),
                            )
                            cute.autovec_copy(source, frag)
                            wvec[block_start] = frag
                        coefficients_list.append(wvec[block_start][block_offset])
                    coefficients = tuple(coefficients_list)
                    output = cute.make_rmem_tensor((4,), self.acc_dtype)
                    for channel in cutlass.range_constexpr(4):
                        values = tuple(fx[x0 + j][channel] for j in range(nrows))
                        output[channel] = ordered_dot(coefficients, values, nrows)
                    for channel in cutlass.range_constexpr(4):
                        output[channel] = radial_bias[channel] * output[channel]
                        if cutlass.const_expr(self.emit_row_scale):
                            magnitude = output[channel].bitcast(cutlass.Int32) & cutlass.Int32(
                                0x7FFFFFFF
                            )
                            max_bits = cutlass.max(max_bits, magnitude)
                    if cutlass.const_expr(check):
                        if valid:
                            cute.copy(
                                sto_atom,
                                output,
                                m_rows[mode][(out_row, None)],
                                cache_policy=out_policy,
                            )
                    else:
                        cute.copy(
                            sto_atom, output, m_rows[mode][(out_row, None)], cache_policy=out_policy
                        )
        if cutlass.const_expr(self.emit_row_scale):
            merge_owned_row_max_bits(rMax, row, max_bits, lane, 16)

    @cute.jit
    def _epi_vg_b16(
        self,
        is_b: cutlass.Constexpr,
        side: cutlass.Int32,
        sl: cutlass.Int32,
        lane: cutlass.Int32,
        wrow: cutlass.Int32,
        tile_base: cutlass.Int32,
        tile_base_64: cutlass.Int64,
        edges: cutlass.Int32,
        sNode: cute.Tensor,
        mX: cute.Tensor,
        ldx_atom: cute.CopyAtom,
        sRad4: cute.Tensor,
        sBias4: cute.Tensor,
        sWig2: cute.Tensor,
        fx,
        sto_atom: cute.CopyAtom,
        mM0: cute.Tensor,
        mM1: cute.Tensor,
        mM2: cute.Tensor,
        full_bar: cutlass.Int32,
        empty_bar: cutlass.Int32,
        phase: cutlass.Int32,
        x_policy: cutlass.Int64,
        out_policy: cutlass.Int64,
        check: cutlass.Constexpr,
        sEdge: cute.Tensor,
        rMax: cute.Tensor,
        t_policy: cutlass.Int64,
        lds_atom: cute.CopyAtom,
    ):
        """Two12-value banks overlap the next gather with current stores.

        Each bank compares against its own cached node, two edge steps back.
        Both first loads initialize their bank, even if their nodes coincide.
        The final step drains before any later virtual group reuses fx.
        """
        if side != 0:
            x_policy = t_policy
        fx0 = (fx[0], fx[1], fx[2])
        fx1 = (fx[3], fx[4], fx[5])
        node0, edge0 = self._epi_load_b16(
            is_b,
            side,
            sl,
            cutlass.Int32(0),
            False,
            lane,
            wrow,
            sNode,
            sEdge,
            mX,
            ldx_atom,
            fx0,
            x_policy,
            lds_atom,
            cutlass.Int32(0),
        )
        prims.barrier_cta_sync(full_bar, thread_count=HANDOFF_THREADS)
        node1, edge1 = self._epi_load_b16(
            is_b,
            side,
            sl,
            cutlass.Int32(1),
            False,
            lane,
            wrow,
            sNode,
            sEdge,
            mX,
            ldx_atom,
            fx1,
            x_policy,
            lds_atom,
            cutlass.Int32(0),
        )
        self._epi_store_b16(
            is_b,
            side,
            sl,
            cutlass.Int32(0),
            lane,
            wrow,
            tile_base,
            tile_base_64,
            edges,
            sRad4,
            sBias4,
            sWig2,
            fx0,
            sto_atom,
            mM0,
            mM1,
            mM2,
            out_policy,
            check,
            sEdge,
            rMax,
            edge0,
        )
        for step in cutlass.range(2, 8, 2, unroll=1):
            node0, edge0 = self._epi_load_b16(
                is_b,
                side,
                sl,
                step,
                True,
                lane,
                wrow,
                sNode,
                sEdge,
                mX,
                ldx_atom,
                fx0,
                x_policy,
                lds_atom,
                node0,
            )
            self._epi_store_b16(
                is_b,
                side,
                sl,
                step - 1,
                lane,
                wrow,
                tile_base,
                tile_base_64,
                edges,
                sRad4,
                sBias4,
                sWig2,
                fx1,
                sto_atom,
                mM0,
                mM1,
                mM2,
                out_policy,
                check,
                sEdge,
                rMax,
                edge1,
            )
            node1, edge1 = self._epi_load_b16(
                is_b,
                side,
                sl,
                step + 1,
                True,
                lane,
                wrow,
                sNode,
                sEdge,
                mX,
                ldx_atom,
                fx1,
                x_policy,
                lds_atom,
                node1,
            )
            self._epi_store_b16(
                is_b,
                side,
                sl,
                step,
                lane,
                wrow,
                tile_base,
                tile_base_64,
                edges,
                sRad4,
                sBias4,
                sWig2,
                fx0,
                sto_atom,
                mM0,
                mM1,
                mM2,
                out_policy,
                check,
                sEdge,
                rMax,
                edge0,
            )
        self._epi_store_b16(
            is_b,
            side,
            sl,
            cutlass.Int32(7),
            lane,
            wrow,
            tile_base,
            tile_base_64,
            edges,
            sRad4,
            sBias4,
            sWig2,
            fx1,
            sto_atom,
            mM0,
            mM1,
            mM2,
            out_policy,
            check,
            sEdge,
            rMax,
            edge1,
        )
        prims.barrier_cta_arrive(empty_bar, HANDOFF_THREADS)

    @cute.jit
    def _epi_vg(
        self,
        kind: cutlass.Constexpr,
        is_b: cutlass.Constexpr,
        side: cutlass.Int32,
        sl: cutlass.Int32,
        lane: cutlass.Int32,
        wrow: cutlass.Int32,
        tile_base: cutlass.Int32,
        tile_base_64: cutlass.Int64,
        edges: cutlass.Int32,
        sNode: cute.Tensor,
        mX: cute.Tensor,
        ldx_atom: cute.CopyAtom,
        sRad4: cute.Tensor,
        sBias4: cute.Tensor,
        sWig2: cute.Tensor,
        fxa,
        fxb,
        sto_atom: cute.CopyAtom,
        mM0: cute.Tensor,
        mM1: cute.Tensor,
        mM2: cute.Tensor,
        full_bar: cutlass.Int32,
        empty_bar: cutlass.Int32,
        phase: cutlass.Int32,
        x_policy: cutlass.Int64,
        out_policy: cutlass.Int64,
        check: cutlass.Constexpr,
        sEdge: cute.Tensor,
        rMax: cute.Tensor,
        t_policy: cutlass.Int64,
        lds_atom: cute.CopyAtom,
    ):
        """Every path uses one24-value feature bank."""
        # Only source rows (the current bucket's node range) are kept in the
        # L2 evict-last class; streamed target rows use the normal class so
        # they do not displace the bucket's source rows.
        if side != 0:
            x_policy = t_policy
        if cutlass.const_expr(kind < 0):
            if cutlass.const_expr(is_b):
                self._epi_vg_b16(
                    is_b,
                    side,
                    sl,
                    lane,
                    wrow,
                    tile_base,
                    tile_base_64,
                    edges,
                    sNode,
                    mX,
                    ldx_atom,
                    sRad4,
                    sBias4,
                    sWig2,
                    fxa,
                    sto_atom,
                    mM0,
                    mM1,
                    mM2,
                    full_bar,
                    empty_bar,
                    phase,
                    x_policy,
                    out_policy,
                    check,
                    sEdge,
                    rMax,
                    t_policy,
                    lds_atom,
                )
            else:
                self._epi_vg_plain(
                    is_b,
                    side,
                    sl,
                    lane,
                    wrow,
                    tile_base,
                    tile_base_64,
                    edges,
                    sNode,
                    mX,
                    ldx_atom,
                    sRad4,
                    sBias4,
                    sWig2,
                    fxa,
                    sto_atom,
                    mM0,
                    mM1,
                    mM2,
                    full_bar,
                    empty_bar,
                    phase,
                    x_policy,
                    out_policy,
                    check,
                    sEdge,
                    rMax,
                    t_policy,
                    lds_atom,
                )
        else:
            # Target-side 64-channel kinds: sixteen lanes per edge emit one
            # quad each; eight steps cover this warp's same16-row band.
            self._epi_load_t8(
                kind,
                sl,
                cutlass.Int32(0),
                True,
                lane,
                wrow,
                sNode,
                mX,
                ldx_atom,
                fxa,
                fxb,
                x_policy,
            )
            prims.barrier_cta_sync(full_bar, thread_count=HANDOFF_THREADS)
            self._epi_store_t8(
                kind,
                sl,
                cutlass.Int32(0),
                lane,
                wrow,
                tile_base,
                tile_base_64,
                edges,
                sRad4,
                sBias4,
                sWig2,
                fxa,
                fxb,
                sto_atom,
                mM0,
                mM1,
                mM2,
                out_policy,
                check,
                sEdge,
                rMax,
            )
            for step in cutlass.range(1, 8, 1, unroll=1):
                self._epi_load_t8(
                    kind,
                    sl,
                    step,
                    False,
                    lane,
                    wrow,
                    sNode,
                    mX,
                    ldx_atom,
                    fxa,
                    fxb,
                    x_policy,
                )
                self._epi_store_t8(
                    kind,
                    sl,
                    step,
                    lane,
                    wrow,
                    tile_base,
                    tile_base_64,
                    edges,
                    sRad4,
                    sBias4,
                    sWig2,
                    fxa,
                    fxb,
                    sto_atom,
                    mM0,
                    mM1,
                    mM2,
                    out_policy,
                    check,
                    sEdge,
                    rMax,
                )
            prims.barrier_cta_arrive(empty_bar, HANDOFF_THREADS)

    @cute.jit
    def _epi_tile(
        self,
        lane: cutlass.Int32,
        wrow: cutlass.Int32,
        tile_base: cutlass.Int32,
        tile_base_64: cutlass.Int64,
        edges: cutlass.Int32,
        sNode: cute.Tensor,
        mX: cute.Tensor,
        ldx_atom: cute.CopyAtom,
        sRad4: cute.Tensor,
        sBias4: cute.Tensor,
        sWig2: cute.Tensor,
        fxa,
        fxb,
        sto_atom: cute.CopyAtom,
        mM0: cute.Tensor,
        mM1: cute.Tensor,
        mM2: cute.Tensor,
        full_bar: cutlass.Int32,
        empty_bar: cutlass.Int32,
        vg_phase: cutlass.Int32,
        x_policy: cutlass.Int64,
        out_policy: cutlass.Int64,
        check: cutlass.Constexpr,
        sEdge: cute.Tensor,
        rMax: cute.Tensor,
        t_policy: cutlass.Int64,
        lds_atom: cute.CopyAtom,
    ) -> cutlass.Int32:
        """The twelve staged VGs of one tile, in MMA order; returns the next parity."""
        # Type-A visit order per side (target first): kind0/half0, kind1/half0,
        # kind0/half1, kind1/half1, matching the producer's cs = 2*half + kind.
        # Target rows repeat across neighbouring edges, so their 64-channel
        # kinds re-read rows 4..8 almost for free and store 256-byte chunks.
        for vp in cutlass.range(0, 2, 1, unroll=1):
            for kind in cutlass.range_constexpr(2):
                self._epi_vg(
                    kind,
                    False,
                    cutlass.Int32(1),
                    vp,
                    lane,
                    wrow,
                    tile_base,
                    tile_base_64,
                    edges,
                    sNode,
                    mX,
                    ldx_atom,
                    sRad4,
                    sBias4,
                    sWig2,
                    fxa,
                    fxb,
                    sto_atom,
                    mM0,
                    mM1,
                    mM2,
                    full_bar,
                    empty_bar,
                    vg_phase,
                    x_policy,
                    out_policy,
                    check,
                    sEdge,
                    rMax,
                    t_policy,
                    lds_atom,
                )
                vg_phase = vg_phase ^ 1
        # Source rows are gathered once in four 32-channel slices.
        for va in cutlass.range(0, NVG_A // 2, 1, unroll=1):
            self._epi_vg(
                -1,
                False,
                cutlass.Int32(0),
                va,
                lane,
                wrow,
                tile_base,
                tile_base_64,
                edges,
                sNode,
                mX,
                ldx_atom,
                sRad4,
                sBias4,
                sWig2,
                fxa,
                fxb,
                sto_atom,
                mM0,
                mM1,
                mM2,
                full_bar,
                empty_bar,
                vg_phase,
                x_policy,
                out_policy,
                check,
                sEdge,
                rMax,
                t_policy,
                lds_atom,
            )
            vg_phase = vg_phase ^ 1
        for vb in cutlass.range(0, NVG - NVG_A, 1, unroll=1):
            self._epi_vg(
                -1,
                True,
                (vb >> 1) ^ 1,
                vb & 1,
                lane,
                wrow,
                tile_base,
                tile_base_64,
                edges,
                sNode,
                mX,
                ldx_atom,
                sRad4,
                sBias4,
                sWig2,
                fxa,
                fxb,
                sto_atom,
                mM0,
                mM1,
                mM2,
                full_bar,
                empty_bar,
                vg_phase,
                x_policy,
                out_policy,
                check,
                sEdge,
                rMax,
                t_policy,
                lds_atom,
            )
            vg_phase = vg_phase ^ 1
        return vg_phase

    # ------------------------------------------------------------------ host
    @cute.jit
    def __call__(
        self,
        mSrc: cute.Tensor,
        mBig: cute.Tensor,
        mSml: cute.Tensor,
        mBias: cute.Tensor,
        mX: cute.Tensor,
        mEI: cute.Tensor,
        mW: cute.Tensor,
        mPerm: cute.Tensor,
        mM0: cute.Tensor,
        mM1: cute.Tensor,
        mM2: cute.Tensor,
        n_sm: cutlass.Int32,
        stream: cuda.CUstream,
        mRowScale=None,
        mSourceScale=None,
    ):
        layout_rm = LayoutEnum.ROW_MAJOR

        tiled_mma = sm90_utils.make_trivial_tiled_mma(
            self.ab_dtype,
            self.ab_dtype,
            layout_rm.sm90_mma_major_mode(),
            layout_rm.sm90_mma_major_mode(),
            self.acc_dtype,
            (2, 1, 1),
            tiler_mn=(64, TILE_N),
        )

        # All C staging and SS/RS compute use the same full N128 geometry.
        tiled_ss = sm90_utils.make_trivial_tiled_mma(
            self.ab_dtype,
            self.ab_dtype,
            layout_rm.sm90_mma_major_mode(),
            layout_rm.sm90_mma_major_mode(),
            self.acc_dtype,
            (2, 1, 1),
            tiler_mn=(64, TILE_N),
        )
        tiled_rs = sm90_utils.make_trivial_tiled_mma(
            self.ab_dtype,
            self.ab_dtype,
            layout_rm.sm90_mma_major_mode(),
            layout_rm.sm90_mma_major_mode(),
            self.acc_dtype,
            (2, 1, 1),
            tiler_mn=(64, TILE_N),
            a_source=cute.nvgpu.warpgroup.OperandSource.RMEM,
        )

        # Only the residual A plane is shared; leading A stays in registers.
        a_smem_layout = sm90_utils.make_smem_layout_a(
            layout_rm, (TILE_M, TILE_N, 128), self.ab_dtype, 1
        )
        # B: two plane buffers per stage, one VG at a time (MMA view) ...
        b_smem_layout = sm90_utils.make_smem_layout_b(
            layout_rm, (TILE_M, TILE_N, STAGE_K), self.ab_dtype, NBUF * NSTAGE
        )
        # ... and the same bytes as 32-row TMA boxes (K-major SW32 atoms stack along N).
        b_box_layout = sm90_utils.make_smem_layout_b(
            layout_rm, (TILE_M, BOX_N, STAGE_K), self.ab_dtype, NBOX * NBUF * NSTAGE
        )
        b_box_one = cute.slice_(b_box_layout, (None, None, 0))

        tma_atom_big, tBig = cute.nvgpu.cpasync.make_tiled_tma_atom(
            cute.nvgpu.cpasync.CopyBulkTensorTileG2SOp(),
            mBig,
            b_box_one,
            (BOX_N, STAGE_K),
        )
        tma_atom_sml, tSml = cute.nvgpu.cpasync.make_tiled_tma_atom(
            cute.nvgpu.cpasync.CopyBulkTensorTileG2SOp(),
            mSml,
            b_box_one,
            (BOX_N, STAGE_K),
        )

        # Expose channel quarters and physical-group axes without repacking.
        # GO selects groups four apart: GR + 4*GO. A virtual groups copy
        # GO=0,1,2 (96 rows), then retain one ordinary box for group10/11.
        # B virtual groups copy two adjacent quarters of GO=0,1 (128 rows).
        native_layout = cute.make_layout((32, 128, 4, 4, 3), stride=(128, 1, 4096, 16384, 65536))
        mBigNative = cute.make_tensor(mBig.iterator, native_layout)
        mSmlNative = cute.make_tensor(mSml.iterator, native_layout)
        b_a_outer = cute.make_layout(
            ((8, 4), STAGE_K, 1, 1, 3, NBUF * NSTAGE),
            stride=((STAGE_K, 8 * STAGE_K), 1, 0, 0, BOX_N * STAGE_K, TILE_N * STAGE_K),
        )
        b_b_outer = cute.make_layout(
            ((8, 4), STAGE_K, 2, 1, 2, NBUF * NSTAGE),
            stride=(
                (STAGE_K, 8 * STAGE_K),
                1,
                BOX_N * STAGE_K,
                0,
                2 * BOX_N * STAGE_K,
                TILE_N * STAGE_K,
            ),
        )
        b_a_layout = cute.make_composed_layout(b_box_one.inner, 0, b_a_outer)
        b_b_layout = cute.make_composed_layout(b_box_one.inner, 0, b_b_outer)
        b_a_one = cute.slice_(b_a_layout, (None, None, None, None, None, 0))
        b_b_one = cute.slice_(b_b_layout, (None, None, None, None, None, 0))
        tma_big_a, tBigA = cute.nvgpu.cpasync.make_tiled_tma_atom(
            cute.nvgpu.cpasync.CopyBulkTensorTileG2SOp(),
            mBigNative,
            b_a_one,
            (32, STAGE_K, 1, 1, 3),
        )
        tma_sml_a, tSmlA = cute.nvgpu.cpasync.make_tiled_tma_atom(
            cute.nvgpu.cpasync.CopyBulkTensorTileG2SOp(),
            mSmlNative,
            b_a_one,
            (32, STAGE_K, 1, 1, 3),
        )
        tma_big_b, tBigB = cute.nvgpu.cpasync.make_tiled_tma_atom(
            cute.nvgpu.cpasync.CopyBulkTensorTileG2SOp(),
            mBigNative,
            b_b_one,
            (32, STAGE_K, 2, 1, 2),
        )
        tma_sml_b, tSmlB = cute.nvgpu.cpasync.make_tiled_tma_atom(
            cute.nvgpu.cpasync.CopyBulkTensorTileG2SOp(),
            mSmlNative,
            b_b_one,
            (32, STAGE_K, 2, 1, 2),
        )

        @cute.struct
        class SharedStorage:
            sA: cute.struct.Align[
                cute.struct.MemRange[self.ab_dtype, cute.cosize(a_smem_layout)], 1024
            ]
            sB: cute.struct.Align[
                cute.struct.MemRange[self.ab_dtype, cute.cosize(b_smem_layout)], 1024
            ]
            sRad: cute.struct.Align[cute.struct.MemRange[cutlass.Float32, TILE_M * SRAD_PITCH], 128]
            sWig: cute.struct.Align[cute.struct.MemRange[cutlass.Float32, TILE_M * WIG_PITCH], 16]
            sBias: cute.struct.Align[cute.struct.MemRange[cutlass.Float32, 1536], 16]
            sNode: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, 2 * TILE_M], 16]
            sEdge: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, TILE_M], 16]
            mbar: cute.struct.MemRange[cutlass.Int64, NSTAGE * 2]
            hbar: cute.struct.MemRange[cutlass.Int64, 2 * NPAIR]

        self.shared_storage = SharedStorage

        edges = mSrc.shape[0]
        nodes = mX.shape[0]

        mSrcV = cute.make_tensor(
            mSrc.iterator, cute.make_layout((edges, 64, 2), stride=(128, 2, 1))
        )
        mXV = cute.make_tensor(
            mX.iterator, cute.make_layout((nodes, 9, 32, 4), stride=(1152, 128, 4, 1))
        )
        mBiasV = cute.make_tensor(mBias.iterator, cute.make_layout(1536))
        mM0V = cute.make_tensor(
            mM0.iterator, cute.make_layout((edges, 6, 32, 4), stride=(768, 128, 4, 1))
        )
        mM1V = cute.make_tensor(
            mM1.iterator, cute.make_layout((edges, 8, 32, 4), stride=(1024, 128, 4, 1))
        )
        mM2V = cute.make_tensor(
            mM2.iterator, cute.make_layout((edges, 4, 32, 4), stride=(512, 128, 4, 1))
        )
        mWV = cute.make_tensor(mW.iterator, cute.make_layout(cutlass.Int64(edges) * WIG))
        mEIV = cute.make_tensor(
            mEI.iterator, cute.make_layout((2, edges), stride=(cutlass.Int64(edges), 1))
        )
        mPermV = cute.make_tensor(mPerm.iterator, cute.make_layout(mPerm.shape[0]))

        # One CTA per SM (persistent).  CTAs whose tile range is empty exit at once.
        grid = (n_sm, 1, 1)
        self.kernel(
            tma_atom_big,
            tBig,
            tma_atom_sml,
            tSml,
            tma_big_a,
            tBigA,
            tma_sml_a,
            tSmlA,
            tma_big_b,
            tBigB,
            tma_sml_b,
            tSmlB,
            mSrcV,
            mXV,
            mBiasV,
            mEIV,
            mWV,
            mPermV,
            mM0V,
            mM1V,
            mM2V,
            mRowScale,
            mSourceScale,
            tiled_mma,
            tiled_ss,
            tiled_rs,
            a_smem_layout,
            b_smem_layout,
            b_box_layout,
            b_a_layout,
            b_b_layout,
            edges,
            n_sm,
        ).launch(grid=grid, block=[NTHREADS, 1, 1], stream=stream, use_pdl=self.use_perm)

    # ---------------------------------------------------------------- device
    @cute.kernel
    def kernel(
        self,
        tma_atom_big: cute.CopyAtom,
        tBig: cute.Tensor,
        tma_atom_sml: cute.CopyAtom,
        tSml: cute.Tensor,
        tma_big_a: cute.CopyAtom,
        tBigA: cute.Tensor,
        tma_sml_a: cute.CopyAtom,
        tSmlA: cute.Tensor,
        tma_big_b: cute.CopyAtom,
        tBigB: cute.Tensor,
        tma_sml_b: cute.CopyAtom,
        tSmlB: cute.Tensor,
        mSrc: cute.Tensor,
        mX: cute.Tensor,
        mBias: cute.Tensor,
        mEI: cute.Tensor,
        mW: cute.Tensor,
        mPerm: cute.Tensor,
        mM0: cute.Tensor,
        mM1: cute.Tensor,
        mM2: cute.Tensor,
        mRowScale,
        mSourceScale,
        tiled_mma: cute.TiledMma,
        tiled_ss: cute.TiledMma,
        tiled_rs: cute.TiledMma,
        a_smem_layout: cute.ComposedLayout,
        b_smem_layout: cute.ComposedLayout,
        b_box_layout: cute.ComposedLayout,
        b_a_layout: cute.ComposedLayout,
        b_b_layout: cute.ComposedLayout,
        edges: cutlass.Int32,
        n_cta: cutlass.Int32,
    ):
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        if warp_idx == 0:
            cute.nvgpu.cpasync.prefetch_descriptor(tma_atom_big)
            cute.nvgpu.cpasync.prefetch_descriptor(tma_atom_sml)
            cute.nvgpu.cpasync.prefetch_descriptor(tma_big_a)
            cute.nvgpu.cpasync.prefetch_descriptor(tma_sml_a)
            cute.nvgpu.cpasync.prefetch_descriptor(tma_big_b)
            cute.nvgpu.cpasync.prefetch_descriptor(tma_sml_b)

        tidx, _, _ = cute.arch.thread_idx()

        smem = SmemAllocator()
        storage = smem.allocate(self.shared_storage)

        tma_bytes = (
            NBUF
            * NBOX
            * cute.size_in_bytes(self.ab_dtype, cute.slice_(b_box_layout, (None, None, 0)))
        )
        # Per-pair staging handoff: FULL[e] (MMA warp e arrives, 32 threads) and
        # EMPTY[e] (epilogue warp e arrives, 32 threads).
        hbar = storage.hbar.data_ptr()
        if tidx == 0:
            for e in cutlass.range_constexpr(2 * NPAIR):
                cute.arch.mbarrier_init(hbar + e, 32)
        # Creation initialises the barriers, fences mbarrier init and
        # synchronises the whole CTA.
        # Only the eight MMA warps consume (and release) B stages.
        mainloop_pipeline = pipeline.PipelineTmaAsync.create(
            barrier_storage=storage.mbar.data_ptr(),
            num_stages=NSTAGE,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Warp, NMMA_THREADS // 32),
            tx_count=tma_bytes,
            cta_layout_vmnk=cute.make_layout((1, 1, 1, 1)),
            enable_multicast_signaling=True,
        )

        sA = storage.sA.get_tensor(a_smem_layout.outer, swizzle=a_smem_layout.inner)
        sB = storage.sB.get_tensor(b_smem_layout.outer, swizzle=b_smem_layout.inner)
        sBbox = storage.sB.get_tensor(b_box_layout.outer, swizzle=b_box_layout.inner)
        sBA = storage.sB.get_tensor(b_a_layout.outer, swizzle=b_a_layout.inner)
        sBB = storage.sB.get_tensor(b_b_layout.outer, swizzle=b_b_layout.inner)
        sRad2 = storage.sRad.get_tensor(cute.make_layout((TILE_M, TILE_N), stride=(SRAD_PITCH, 1)))
        sRad4 = storage.sRad.get_tensor(
            cute.make_layout((TILE_M, 32, 4), stride=(SRAD_PITCH, 4, 1))
        )
        sBias1 = storage.sBias.get_tensor(cute.make_layout(1536))
        sBias4 = storage.sBias.get_tensor(cute.make_layout((12, 32, 4), stride=(128, 4, 1)))
        sWig1 = storage.sWig.get_tensor(cute.make_layout(TILE_M * WIG_PITCH))
        # Coefficient vectors: row r, group of four q -> sWig[r * 36 + 4q .. 4q+3].
        sWig2 = storage.sWig.get_tensor(
            cute.make_layout((TILE_M, WIG_PITCH // 2, 2), stride=(WIG_PITCH, 2, 1))
        )
        sNode = storage.sNode.get_tensor(cute.make_layout(2 * TILE_M))
        sEdge = storage.sEdge.get_tensor(cute.make_layout(TILE_M))
        if cutlass.const_expr(self.emit_row_scale):
            rMax = cute.make_rmem_tensor((1,), cutlass.Int32)
        else:
            # Unused alias keeps the disabled specialization allocation-free.
            rMax = sEdge

        if warp_idx < NMMA_THREADS // 32:
            # =============================================== MMA warpgroups
            cute.arch.setmaxregister_increase(MMA_REGS)
            # Balanced contiguous split: CTA b owns tiles [b*n/N, (b+1)*n/N).
            # Contiguity keeps a CTA's successive tiles adjacent in the
            # target-sorted edge list, so x_full rows stay L2-warm across tiles.
            # Computed after setmaxnreg so nothing is spilled across it.
            bidx, _, _ = cute.arch.block_idx()
            n_tiles = cute.ceil_div(edges, TILE_M)
            t_lo = (bidx * n_tiles) // n_cta  # noqa: F841 - Retain the validated device schedule.
            t_hi = ((bidx + 1) * n_tiles) // n_cta  # noqa: F841 - Retain the validated device schedule.
            wg_idx = cute.arch.make_warp_uniform(tidx // 128)
            thr_mma = tiled_mma.get_slice(wg_idx * 128)
            thr_ss = tiled_ss.get_slice(wg_idx * 128)
            tCrLow = tiled_ss.make_fragment_A(thr_ss.partition_A(sA))
            tCrB = tiled_ss.make_fragment_B(thr_ss.partition_B(sB))
            acc_shape = thr_mma.partition_C(cute.make_identity_tensor((TILE_M, TILE_N))).shape
            partial_shape = thr_ss.partition_C(cute.make_identity_tensor((TILE_M, TILE_N))).shape
            acc = cute.make_rmem_tensor(acc_shape, self.acc_dtype)
            partial = cute.make_rmem_tensor(partial_shape, self.acc_dtype)
            assert cute.size(acc) == 64 and cute.size(partial) == 64  # noqa: S101 - Compile-time fragment geometry.
            # 64 FP16 leading-A values/thread occupy32 packed32-bit registers.
            rHi = cute.make_rmem_tensor(((2, 2, 2), 1, NKC), self.ab_dtype)

            copy_atom_r2s = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), self.acc_dtype)
            tiled_copy_r2s = cute.make_tiled_copy_C(copy_atom_r2s, tiled_mma)
            thr_copy_r2s = tiled_copy_r2s.get_slice(tidx)
            tRS_r = thr_copy_r2s.retile(acc)
            tRS_sRad = thr_copy_r2s.partition_D(sRad2)

            gBig = cute.zipped_divide(tBig, (BOX_N, STAGE_K))
            gSml = cute.zipped_divide(tSml, (BOX_N, STAGE_K))
            cta_layout = cute.make_layout(1)
            tBsB, tBgBig = cute.nvgpu.cpasync.tma_partition(
                tma_atom_big, 0, cta_layout, cute.group_modes(sBbox, 0, 2), gBig
            )
            _, tBgSml = cute.nvgpu.cpasync.tma_partition(
                tma_atom_sml, 0, cta_layout, cute.group_modes(sBbox, 0, 2), gSml
            )

            gBigA = cute.zipped_divide(tBigA, (32, STAGE_K, 1, 1, 3))
            gSmlA = cute.zipped_divide(tSmlA, (32, STAGE_K, 1, 1, 3))
            tBsBA, tBgBigA = cute.nvgpu.cpasync.tma_partition(
                tma_big_a, 0, cta_layout, cute.group_modes(sBA, 0, 5), gBigA
            )
            _, tBgSmlA = cute.nvgpu.cpasync.tma_partition(
                tma_sml_a, 0, cta_layout, cute.group_modes(sBA, 0, 5), gSmlA
            )
            gBigB = cute.zipped_divide(tBigB, (32, STAGE_K, 2, 1, 2))
            gSmlB = cute.zipped_divide(tSmlB, (32, STAGE_K, 2, 1, 2))
            tBsBB, tBgBigB = cute.nvgpu.cpasync.tma_partition(
                tma_big_b, 0, cta_layout, cute.group_modes(sBB, 0, 5), gBigB
            )
            _, tBgSmlB = cute.nvgpu.cpasync.tma_partition(
                tma_sml_b, 0, cta_layout, cute.group_modes(sBB, 0, 5), gSmlB
            )
            producer_big = (tma_atom_big, tma_big_a, tma_big_b)
            producer_sml = (tma_atom_sml, tma_sml_a, tma_sml_b)
            producer_gbig = (tBgBig, tBgBigA, tBgBigB)
            producer_gsml = (tBgSml, tBgSmlA, tBgSmlB)
            producer_smem = (tBsB, tBsBA, tBsBB)

            # Pipeline states run continuously across tiles.
            prod_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, NSTAGE)
            # Explicit consumer index/phase continue across every VG and tile.
            # Each physical K64 slot is leased by two consecutive K32 readers.
            b_index = cutlass.Int32(0)
            b_phase = cutlass.Int32(0)
            b_count = cutlass.Int32(0)
            total_steps = ((n_tiles - bidx + n_cta - 1) // n_cta) * STEPS_PER_TILE
            if warp_idx == 0:
                for _ in cutlass.range(0, PREFILL, 1, unroll=1):
                    if prod_state.count < total_steps:
                        self._produce(
                            mainloop_pipeline,
                            prod_state,
                            producer_big,
                            producer_gbig,
                            producer_sml,
                            producer_gsml,
                            producer_smem,
                        )
                        prod_state.advance()

            if cutlass.const_expr(self.use_perm):
                # The permutation is written by the preceding scatter grid.
                cute.arch.griddepcontrol_wait()
            stage_row = 16 * warp_idx + (tidx % 32) // 4
            stage_cp = tidx % 4
            src_policy = _l2_policy("evict_first")
            full_bar = BAR_FULL0 + (warp_idx >> 1)
            empty_bar = BAR_EMPTY0 + (warp_idx >> 1)
            # The staging rows start empty: the first EMPTY wait (parity 1) passes.
            vg_phase = cutlass.Int32(1)

            for t_idx in cutlass.range(bidx, n_tiles, n_cta, unroll=1):
                tile_base = t_idx * TILE_M
                # Retire the prior tile's low-A readers before replacing it.
                self._mma_row_barrier(wg_idx)
                source_scale0 = self._source_row_scale(mSourceScale, mPerm, t_idx, edges, stage_row)
                source_scale1 = self._source_row_scale(
                    mSourceScale, mPerm, t_idx, edges, stage_row + 8
                )
                source_factor0 = row_unscale_factor(source_scale0)
                source_factor1 = row_unscale_factor(source_scale1)
                self._load_high_low(
                    rHi,
                    sA,
                    t_idx,
                    n_tiles,
                    edges,
                    stage_row,
                    stage_cp,
                    mSrc,
                    mPerm,
                    src_policy,
                    source_scale0,
                    source_scale1,
                )
                cute.arch.fence_proxy("async.shared", space="cta")
                self._mma_row_barrier(wg_idx)

                for _v in cutlass.range(0, NVG, 1, unroll=1):
                    acc.fill(0.0)
                    for chunk in cutlass.range_constexpr(NCHUNK):
                        kb_state = pipeline.PipelineState(
                            NSTAGE,
                            cutlass.Int32(b_count),
                            b_index,
                            b_phase,
                        )
                        if cutlass.const_expr(chunk % 2 == 0):
                            mainloop_pipeline.consumer_wait(kb_state)
                        tiled_ss, tiled_rs = self._issue_k32(
                            tiled_ss, tiled_rs, partial, tCrLow, rHi, tCrB, chunk, b_index
                        )
                        cute.nvgpu.warpgroup.wait_group(0)
                        add_partial(acc, partial)
                        # Release only after the full N128 final K32 reader.
                        if cutlass.const_expr(chunk % 2 == 1):
                            mainloop_pipeline.consumer_release(kb_state)
                            if warp_idx == 0 and prod_state.count < total_steps:
                                self._produce(
                                    mainloop_pipeline,
                                    prod_state,
                                    producer_big,
                                    producer_gbig,
                                    producer_sml,
                                    producer_gsml,
                                    producer_smem,
                                )
                                prod_state.advance()
                            # Advance only after both K32 readers have retired.
                            # Three slots rotate independently of two-slot VGs.
                            b_count = b_count + 1
                            b_index = b_index + 1
                            if b_index == NSTAGE:
                                b_index = cutlass.Int32(0)
                                b_phase = b_phase ^ 1
                    if cutlass.const_expr(self.scale_source):
                        rescale_rows(acc, source_factor0, source_factor1)
                    else:
                        acc.store(acc.load() * self.acc_dtype(PRODUCT_UNSCALE))
                    prims.barrier_cta_sync(empty_bar, thread_count=HANDOFF_THREADS)
                    cute.copy(copy_atom_r2s, tRS_r, tRS_sRad)
                    prims.barrier_cta_arrive(full_bar, HANDOFF_THREADS)
                    vg_phase = vg_phase ^ 1
            # DrainlastEPILOGUEEMPTYarrival(oritsinitialemptyarrival).
            prims.barrier_cta_sync(empty_bar, thread_count=HANDOFF_THREADS)
        else:
            # ============================================ epilogue warpgroups
            cute.arch.setmaxregister_decrease(EPI_REGS)
            # Balanced contiguous split: CTA b owns tiles [b*n/N, (b+1)*n/N).
            # Contiguity keeps a CTA's successive tiles adjacent in the
            # target-sorted edge list, so x_full rows stay L2-warm across tiles.
            # Computed after setmaxnreg so nothing is spilled across it.
            bidx, _, _ = cute.arch.block_idx()
            n_tiles = cute.ceil_div(edges, TILE_M)
            t_lo = (bidx * n_tiles) // n_cta  # noqa: F841 - Retain the validated device schedule.
            t_hi = ((bidx + 1) * n_tiles) // n_cta  # noqa: F841 - Retain the validated device schedule.
            etid = tidx & (NEPI_THREADS - 1)
            lane = tidx & 31
            # Warp e owns tile rows 16e..16e+15.
            wrow = (tidx & 224) >> 1

            # The 4.3 GB output stream is write-once and never re-read, while the
            # x_full arena is re-gathered by every tile.  Stores skip L1; x gathers
            # are kept (evict-last) so target-node rows are reused across edges.
            sto_atom = cute.make_copy_atom(
                cute.nvgpu.CopyR2GOp(),
                self.acc_dtype,
                num_bits_per_copy=128,
                l1c_evict_priority=cute.nvgpu.CacheEvictionPriority.NO_ALLOCATE,
                store_cache_mode=cute.nvgpu.StoreCacheMode.WRITE_BACK,
            )
            # Each 128 B gather also pulls its 256 B-aligned neighbour line into
            # L2, which the next channel-slice VG of the same rows reads.
            ldx_atom = cute.make_copy_atom(
                cute.nvgpu.CopyG2ROp(),
                self.acc_dtype,
                num_bits_per_copy=128,
                l2_prefetch_size=cute.nvgpu.L2PrefetchSize.SIZE_256B,
                l1c_evict_priority=cute.nvgpu.CacheEvictionPriority.EVICT_LAST,
            )

            for i in cutlass.range_constexpr(6):
                sBias1[etid + 256 * i] = mBias[etid + 256 * i]
            # Bias is written across all eight visitor warps, so publish it
            # once before any warp may read another warp's bias columns.
            prims.barrier_cta_sync(BAR_EPI, thread_count=NEPI_THREADS)

            lds_atom = cute.make_copy_atom(
                cute.nvgpu.CopyG2ROp(),
                self.acc_dtype,
                num_bits_per_copy=128,
                l2_prefetch_size=cute.nvgpu.L2PrefetchSize.SIZE_256B,
                l1c_evict_priority=cute.nvgpu.CacheEvictionPriority.NO_ALLOCATE,
            )
            # These are one48-value target bank. Source/B use only fxa, and
            # each target VG's first load overwrites both halves before use.
            fxa = [cute.make_rmem_tensor((4,), self.acc_dtype) for _ in range(6)]
            fxb = [cute.make_rmem_tensor((4,), self.acc_dtype) for _ in range(6)]

            epi_warp = (tidx >> 5) & (NPAIR - 1)
            full_bar = BAR_FULL0 + (epi_warp >> 1)
            empty_bar = BAR_EMPTY0 + (epi_warp >> 1)
            # The radial rows start empty: one initial EMPTY arrive.
            prims.barrier_cta_arrive(empty_bar, HANDOFF_THREADS)
            vg_phase = cutlass.Int32(0)
            # Keep the re-gathered x_full arena resident in L2 ahead of the
            # write-once output stream.
            x_policy = _l2_policy("evict_last")
            ldw_atom = cute.make_copy_atom(
                cute.nvgpu.CopyG2ROp(), self.acc_dtype, num_bits_per_copy=32
            )
            out_policy = _l2_policy("evict_first")
            t_policy = _l2_policy("evict_normal")

            if cutlass.const_expr(self.use_perm):
                # The permutation is written by the preceding scatter grid.
                cute.arch.griddepcontrol_wait()
            for t_idx in cutlass.range(bidx, n_tiles, n_cta, unroll=1):
                tile_base = t_idx * TILE_M
                # Widen only global row offsets; lane/tile arithmetic stays Int32.
                tile_base_64 = cutlass.Int64(tile_base)
                # This warp alone reads/writes its16Wigner and endpoint rows.
                # Finish its previous tile before overwriting that private band.
                cute.arch.sync_warp()
                if cutlass.const_expr(self.emit_row_scale):
                    rMax[0] = cutlass.Int32(0)
                for panel in cutlass.range_constexpr(2):
                    # Four lanes share a live edge; each lane handles nine
                    # coefficient positions including the explicit pad word.
                    wr = wrow + 8 * panel + lane // 4
                    ne = tile_base + wr
                    valid = ne < edges
                    pe = cutlass.Int32(0)
                    if valid:
                        pe = ne
                        if cutlass.const_expr(self.use_perm):
                            pe = mPerm[ne]
                    wsrc_base = cutlass.Int64(pe) * WIG
                    for j in cutlass.range_constexpr(9):
                        wc = lane % 4 + 4 * j
                        packed_col = wc - 10
                        if cutlass.const_expr(j == 0):
                            packed_col = wc + 26
                            if lane % 4 == 0:
                                packed_col = cutlass.Int32(25)
                        elif cutlass.const_expr(j == 1):
                            packed_col = wc + 26
                        elif cutlass.const_expr(j == 2):
                            if lane % 4 < 2:
                                packed_col = wc + 26
                        dst = wr * WIG_PITCH + packed_col
                        if wc < WIG:
                            wval = self.acc_dtype(0.0)
                            if valid:
                                # Coefficients are read once: L2 evict-first.
                                wreg = cute.make_rmem_tensor((1,), self.acc_dtype)
                                cute.copy(
                                    ldw_atom,
                                    cute.make_tensor(
                                        mW.iterator + (wsrc_base + wc), cute.make_layout(1)
                                    ),
                                    wreg,
                                    cache_policy=out_policy,
                                )
                                wval = wreg[0]
                            sWig1[dst] = wval
                        else:
                            sWig1[wr * WIG_PITCH + 26] = self.acc_dtype(0.0)
                cute.arch.cp_async_commit_group()

                # Every warp stages exactly its16source and16target node IDs.
                # Source-side lanes also publish its16live output edge IDs.
                nrow = wrow + lane % 16
                nside = lane // 16
                ne = tile_base + nrow
                nv = cutlass.Int32(0)
                pe = cutlass.Int32(0)
                if ne < edges:
                    pe = ne
                    if cutlass.const_expr(self.use_perm):
                        pe = mPerm[ne]
                    nv = cutlass.Int32(mEI[(nside, cutlass.Int64(pe))])
                sNode[nside * TILE_M + nrow] = nv
                if cutlass.const_expr(self.use_perm):
                    if nside == 0:
                        sEdge[nrow] = pe
                # cp.async completion is per issuing thread; the rendezvous
                # publishes all32lanes' owned coefficients and metadata to
                # every reader in this same warp.
                cute.arch.cp_async_wait_group(0)
                cute.arch.sync_warp()

                if tile_base <= edges - TILE_M:
                    vg_phase = self._epi_tile(
                        lane,
                        wrow,
                        tile_base,
                        tile_base_64,
                        edges,
                        sNode,
                        mX,
                        ldx_atom,
                        sRad4,
                        sBias4,
                        sWig2,
                        fxa,
                        fxb,
                        sto_atom,
                        mM0,
                        mM1,
                        mM2,
                        full_bar,
                        empty_bar,
                        vg_phase,
                        x_policy,
                        out_policy,
                        False,
                        sEdge,
                        rMax,
                        t_policy,
                        lds_atom,
                    )
                else:
                    vg_phase = self._epi_tile(
                        lane,
                        wrow,
                        tile_base,
                        tile_base_64,
                        edges,
                        sNode,
                        mX,
                        ldx_atom,
                        sRad4,
                        sBias4,
                        sWig2,
                        fxa,
                        fxb,
                        sto_atom,
                        mM0,
                        mM1,
                        mM2,
                        full_bar,
                        empty_bar,
                        vg_phase,
                        x_policy,
                        out_policy,
                        True,
                        sEdge,
                        rMax,
                        t_policy,
                        lds_atom,
                    )
                if cutlass.const_expr(self.emit_row_scale):
                    # All VGs for these sixteen rows are owned by this warp.
                    # No full-output reread or cross-CTA reduction is needed.
                    cute.arch.sync_warp()
                    if lane < 16:
                        row = wrow + lane
                        if tile_base + row < edges:
                            edge = cutlass.Int64(tile_base) + row
                            if cutlass.const_expr(self.use_perm):
                                edge = cutlass.Int64(sEdge[row])
                            magnitude = rMax[0].bitcast(cutlass.Float32)
                            mRowScale[edge] = row_scale_from_amax(magnitude)


__all__ = ["RadialWignerFused"]
