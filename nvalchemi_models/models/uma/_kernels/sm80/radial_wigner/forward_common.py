# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared geometry and copy primitives for the SM80 fused forward schedules."""

from __future__ import annotations

import cutlass
import cutlass.cute as cute
from cutlass.cutlass_dsl import dsl_user_op
from cutlass.experimental import primitives as prims

from nvalchemi_models.models.uma._kernels.common.radial_wigner_math import (
    PAIRS as PAIRS,  # noqa: PLC0414 - Re-exported for the fused forward schedules.
)

CH = 128  # channels (path)
GROUPS = 12
X_ROWS = 9
WIG_W = 35
BM = 96  # edges per CTA tile
BN = 96  # output channels per step (three 32-channel segments)
THREADS = 256  # 4 MMA warps + 1 copy warp + 3 epilogue warps
PASS_THREADS = 160  # Four MMA warps hand each partition to one visitor warp.
NODE_THREADS = 224  # Four MMA warps and all three visitor warps.
RING_THREADS = 160  # MMA and producer weight handoff
BAR_MMA = 9
MMA_THREADS = 128
G2S_THREADS = 32  # threads that cp.async one 32x16 bf16 segment tile
BAR_RING = 1  # named barrier: MMA warps, weight ring
BAR_FREE_A = 2  # epilogue released parked rows 0..31
BAR_FULL_A = 3  # MMA warps parked rows 0..31
BAR_FREE_B = 4  # epilogue released parked rows 32..63
BAR_FULL_B = 5
BAR_FREE_C = 6
BAR_FULL_C = 7
BAR_NODE = 8  # node indices ready, independent of radial accumulation
K_STEPS = CH // 16  # 8
ACC_PITCH = BN + 8  # padded fp32 row pitch of the parked accumulator tile
NSTEPS = 16
EP_STEPS = 8  # Each visitor warp owns 32 rows, four rows per iteration.
META_F = 9
WB_ROWBLK = 48  # 1536 / 32: row-block offset of the p2 plane inside weight_small

KINDS = ((0, 1, 3), (2, 4, 5))
XWIN = ((0, 4), (4, 5))
NSLOT = (3, 3)
ORDER = ((1, 0), (0, 0), (1, 1), (0, 1), (1, 2), (0, 2), (1, 3), (0, 3))


def _step_meta(si):
    side = si // 8
    kind, pos = ORDER[si % 8]
    groups = tuple(2 * pair + side for pair in KINDS[kind])
    row_blocks = tuple(4 * g + pos for g in groups)
    return row_blocks + groups + (8 * pos, kind, side)


META = tuple(_step_meta(i) for i in range(NSTEPS))


@dsl_user_op
def st_global_cs_v4_pred(ptr, v0, v1, v2, v3, flag, *, loc=None, ip=None):
    """Streaming (evict-first) 128-bit global store of four fp32 values, executed iff flag > 0."""
    values = cute.make_rmem_tensor((4,), cutlass.Float32)
    for i, value in enumerate((v0, v1, v2, v3)):
        values[i] = cutlass.Float32(value)
    mask = cute.make_rmem_tensor((1, 1), cutlass.Boolean)
    mask[0, 0] = cutlass.Int32(flag) > 0
    copy_layout = cute.make_layout(((4, 1), 1))
    destination = cute.make_tensor(ptr, copy_layout)
    atom = cute.make_copy_atom(
        cute.nvgpu.CopyR2GOp(),
        cutlass.Float32,
        num_bits_per_copy=128,
        store_cache_mode=cute.nvgpu.StoreCacheMode.STREAMING,
    )
    cute.copy(
        atom,
        cute.make_tensor(values.iterator, copy_layout),
        destination,
        pred=mask,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def ld_global_cg_v4(ptr, *, loc=None, ip=None):
    """128-bit global load cached at L2 only (no L1 allocation)."""
    values = prims.load_ext(
        ptr.llvm_ptr,
        dtype=cutlass.Float32,
        count=4,
        cache_modifier="cg",
        loc=loc,
        ip=ip,
    )
    return tuple(values[i] for i in range(4))


def _make_smem_layout(rows, cols, stages=None):
    """K-major BF16 smem layout with a 128-bit-chunk byte swizzle (ldmatrix conflict free)."""
    major = min(cols, 64)
    row_bytes = major * 2
    swizzle_bits = min({32: 1, 64: 2, 128: 3}[row_bytes], 3)
    swz = cute.make_swizzle(swizzle_bits, 4, 3)
    atom = cute.make_layout((8, major), stride=(major, 1))
    if stages is None:
        layout = cute.tile_to_shape(atom, (rows, cols), (0, 1))
    else:
        layout = cute.tile_to_shape(atom, (rows, cols, stages), (0, 1, 2))
    return layout, swz
