# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Double-buffered public CuTe Hopper GEMM with rank-3 bf16-plane loads."""

import cutlass
import cutlass.cute as cute
import cutlass.utils.hopper_helpers as hopper
from cutlass import BFloat16, Boolean, Float16, Float32, Float64, Int32, Int64
from cutlass.cute.nvgpu import OperandMajorMode, cpasync, warpgroup
from cutlass.utils import LayoutEnum, SmemAllocator


@cute.jit
def _dsilu(v: Float32):
    e = cute.exp2(-v * Float32(1.4426950408889634), approx=True)
    s = cute.rcp(Float32(1.0) + e, approx=True)
    return s * (Float32(1.0) + v * (Float32(1.0) - s))


@cute.jit
def _pow2_f32(e):
    """2**e as fp32 for e in [-126, 127] (exact)."""
    return (Int32(e + 127) << 23).bitcast(Float32)


@cute.jit
def _pow2_f64(e):
    """2**e as fp64, built from its exponent bits (exact for |e| <= 1022)."""
    return (Int64(e + 1023) << 52).bitcast(Float64)


@cute.jit
def _unscale_fragment(
    result: cute.Tensor,
    cc: cute.Tensor,
    ER: cute.Tensor,
    EC: cute.Tensor,
    bm,
    bn,
    M: cutlass.Constexpr,
    N: cutlass.Constexpr,
    TILE_N: cutlass.Constexpr,
    tid,
):
    """Multiply the accumulator by 2**-(ER[row] + EC[col]) (exact, fp64)."""
    if cutlass.const_expr(M % 64 == 0 and N % TILE_N == 0):
        frag_mma = cute.make_tiled_mma(
            warpgroup.MmaF16BF16Op(
                Float16,
                Float32,
                (64, TILE_N, 16),
                warpgroup.OperandSource.SMEM,
                OperandMajorMode.K,
                OperandMajorMode.MN,
            )
        )
        frag_thr = frag_mma.get_slice(tid)
        rows = cute.make_tensor(
            ER.iterator + bm * 64, cute.make_layout((64, TILE_N), stride=(1, 0))
        )
        cols = cute.make_tensor(
            EC.iterator + bn * TILE_N, cute.make_layout((64, TILE_N), stride=(0, 1))
        )
        er = cute.make_rmem_tensor(result.shape, Int32)
        ec = cute.make_rmem_tensor(result.shape, Int32)
        cute.autovec_copy(frag_thr.partition_C(rows), er)
        cute.autovec_copy(frag_thr.partition_C(cols), ec)
        for i in cutlass.range_constexpr(cute.size(result)):
            result[i] = Float32(Float64(result[i]) * _pow2_f64(-(er[i] + ec[i])))
    else:
        for i in cutlass.range_constexpr(cute.size(result)):
            r = bm * 64 + cc[i][0]
            n = bn * TILE_N + cc[i][1]
            if r < M and n < N:
                result[i] = Float32(Float64(result[i]) * _pow2_f64(-(ER[r] + EC[n])))


@cute.jit
def _unscale_columns(
    result: cute.Tensor,
    cc: cute.Tensor,
    EC: cute.Tensor,
    bn,
    N: cutlass.Constexpr,
    TILE_N: cutlass.Constexpr,
):
    """Multiply the accumulator by its column's 2**-EC[col] as two exact fp32 power-of-two factors (|EC| <= 252)."""
    for i in cutlass.range_constexpr(cute.size(result)):
        n = bn * TILE_N + cc[i][1]
        if cutlass.const_expr(N % TILE_N == 0):
            e = EC[n]
            h1 = (-e) >> 1
            result[i] = (result[i] * _pow2_f32(h1)) * _pow2_f32(-e - h1)
        else:
            if n < N:
                e = EC[n]
                h1 = (-e) >> 1
                result[i] = (result[i] * _pow2_f32(h1)) * _pow2_f32(-e - h1)


@cute.jit
def _ws_four_products(
    corr: cute.Tensor,
    af: cute.Tensor,
    bf: cute.Tensor,
    TILE_N: cutlass.Constexpr,
    INITIALIZE: cutlass.Constexpr,
):
    """fp16 hi/lo planes: all four products (small terms first), fp32 accumulation."""
    mma = cute.make_tiled_mma(
        warpgroup.MmaF16BF16Op(
            Float16,
            Float32,
            (64, TILE_N, 16),
            warpgroup.OperandSource.SMEM,
            OperandMajorMode.K,
            OperandMajorMode.MN,
        )
    )
    if cutlass.const_expr(INITIALIZE):
        warpgroup.fence()
    for ki in cutlass.range_constexpr(2):
        mma.set(warpgroup.Field.ACCUMULATE, ki != 0 or not INITIALIZE)
        cute.gemm(mma, corr, af[None, None, ki, 1], bf[None, None, ki, 1], corr)
    mma.set(warpgroup.Field.ACCUMULATE, True)
    cute.gemm(mma, corr, af[None, None, None, 1], bf[None, None, None, 0], corr)
    cute.gemm(mma, corr, af[None, None, None, 0], bf[None, None, None, 1], corr)
    cute.gemm(mma, corr, af[None, None, None, 0], bf[None, None, None, 0], corr)
    warpgroup.commit_group()
    warpgroup.wait_group(0)


@cute.jit
def _issue_four_products(
    corr: cute.Tensor,
    af: cute.Tensor,
    bf: cute.Tensor,
    TILE_N: cutlass.Constexpr,
    INITIALIZE: cutlass.Constexpr,
):
    mma = cute.make_tiled_mma(
        warpgroup.MmaF16BF16Op(
            Float16,
            Float32,
            (64, TILE_N, 16),
            warpgroup.OperandSource.SMEM,
            OperandMajorMode.K,
            OperandMajorMode.MN,
        )
    )
    if cutlass.const_expr(INITIALIZE):
        warpgroup.fence()
    for ki in cutlass.range_constexpr(2):
        mma.set(warpgroup.Field.ACCUMULATE, ki != 0 or not INITIALIZE)
        cute.gemm(mma, corr, af[None, None, ki, 1], bf[None, None, ki, 1], corr)
    mma.set(warpgroup.Field.ACCUMULATE, True)
    cute.gemm(mma, corr, af[None, None, None, 1], bf[None, None, None, 0], corr)
    cute.gemm(mma, corr, af[None, None, None, 0], bf[None, None, None, 1], corr)
    cute.gemm(mma, corr, af[None, None, None, 0], bf[None, None, None, 0], corr)


@cute.jit
def _issue_four_products_k64(
    corr: cute.Tensor, af: cute.Tensor, bf: cute.Tensor, TILE_N: cutlass.Constexpr
):
    """One K64 correction; preserve the original two K32 halves' product order."""
    mma = cute.make_tiled_mma(
        warpgroup.MmaF16BF16Op(
            Float16,
            Float32,
            (64, TILE_N, 16),
            warpgroup.OperandSource.SMEM,
            OperandMajorMode.K,
            OperandMajorMode.MN,
        )
    )
    warpgroup.fence()
    for half in cutlass.range_constexpr(2):
        for ki in cutlass.range_constexpr(2):
            kk = half * 2 + ki
            mma.set(warpgroup.Field.ACCUMULATE, half != 0 or ki != 0)
            cute.gemm(mma, corr, af[None, None, kk, 1], bf[None, None, kk, 1], corr)
        mma.set(warpgroup.Field.ACCUMULATE, True)
        for ki in cutlass.range_constexpr(2):
            kk = half * 2 + ki
            cute.gemm(mma, corr, af[None, None, kk, 1], bf[None, None, kk, 0], corr)
        for ki in cutlass.range_constexpr(2):
            kk = half * 2 + ki
            cute.gemm(mma, corr, af[None, None, kk, 0], bf[None, None, kk, 1], corr)
        for ki in cutlass.range_constexpr(2):
            kk = half * 2 + ki
            cute.gemm(mma, corr, af[None, None, kk, 0], bf[None, None, kk, 0], corr)


@cute.jit
def _make_plane_tma(
    A: cute.Tensor,
    B: cute.Tensor,
    tile_live: cute.Tensor,
    TILE_N: cutlass.Constexpr,
    PLANES: cutlass.Constexpr = 3,
    TILE_K: cutlass.Constexpr = 32,
):
    ga = cute.make_tensor(
        A.iterator,
        cute.make_layout(
            (A.shape[1], A.shape[2], A.shape[0]), stride=(A.shape[2], 1, A.shape[1] * A.shape[2])
        ),
    )
    gb = cute.make_tensor(
        B.iterator,
        cute.make_layout(
            (B.shape[2], B.shape[1], B.shape[0]), stride=(1, B.shape[2], B.shape[1] * B.shape[2])
        ),
    )
    la = hopper.make_smem_layout_a(
        LayoutEnum.ROW_MAJOR, (64, TILE_N, TILE_K), A.element_type, PLANES
    )
    lb = hopper.make_smem_layout_b(
        LayoutEnum.COL_MAJOR, (64, TILE_N, TILE_K), B.element_type, PLANES
    )
    aa, ta = cpasync.make_tiled_tma_atom(
        cpasync.CopyBulkTensorTileG2SOp(), ga, la, (64, TILE_K, PLANES)
    )
    ab, tb = cpasync.make_tiled_tma_atom(
        cpasync.CopyBulkTensorTileG2SOp(), gb, lb, (TILE_N, TILE_K, PLANES)
    )
    return aa, ta, ab, tb


@cute.jit
def _ws_six_products(
    corr: cute.Tensor,
    af: cute.Tensor,
    bf: cute.Tensor,
    TILE_N: cutlass.Constexpr,
    INITIALIZE: cutlass.Constexpr,
):
    mma = cute.make_tiled_mma(
        warpgroup.MmaF16BF16Op(
            BFloat16,
            Float32,
            (64, TILE_N, 16),
            warpgroup.OperandSource.SMEM,
            OperandMajorMode.K,
            OperandMajorMode.MN,
        )
    )
    if cutlass.const_expr(INITIALIZE):
        warpgroup.fence()
    for ki in cutlass.range_constexpr(2):
        mma.set(warpgroup.Field.ACCUMULATE, ki != 0 or not INITIALIZE)
        cute.gemm(mma, corr, af[None, None, ki, 2], bf[None, None, ki, 0], corr)
    mma.set(warpgroup.Field.ACCUMULATE, True)
    cute.gemm(mma, corr, af[None, None, None, 1], bf[None, None, None, 1], corr)
    cute.gemm(mma, corr, af[None, None, None, 0], bf[None, None, None, 2], corr)
    cute.gemm(mma, corr, af[None, None, None, 1], bf[None, None, None, 0], corr)
    cute.gemm(mma, corr, af[None, None, None, 0], bf[None, None, None, 1], corr)
    for ki in cutlass.range_constexpr(2):
        cute.gemm(mma, corr, af[None, None, ki, 0], bf[None, None, ki, 0], corr)
    mma.set(warpgroup.Field.ACCUMULATE, True)
    warpgroup.commit_group()
    warpgroup.wait_group(0)


def _self_ring(K, SPLIT, TILE_N, RESIDENT, F16, SELF_OK, K64_OK):
    nt = ((K + 31) // 32 + SPLIT - 1) // SPLIT
    ring = not (RESIDENT and nt > 2)
    wide = TILE_N == 128
    fallback = TILE_N == 64 and not RESIDENT and not K64_OK
    return int(SELF_OK and F16 and ring and nt >= 2 and (wide or fallback))


@cute.jit
def _tile_active(
    packed,
    bn,
    N: cutlass.Constexpr,
    TILE_N: cutlass.Constexpr,
    M: cutlass.Constexpr,
    PRUNE_FOLD: cutlass.Constexpr,
):
    tile_active = Boolean(True)
    if cutlass.const_expr(PRUNE_FOLD):
        group = (bn * TILE_N) // (N // 2)
        if cutlass.const_expr(TILE_N >= N // 8):
            tile_active = ((packed >> (1 + group * 2)) & 3) != 0
        else:
            half = ((bn * TILE_N) % (N // 8)) // ((N // 8) // 2)
            tile_active = ((packed >> (1 + group * 2 + half)) & 1) != 0
    elif cutlass.const_expr(M > 64):
        tile_active = packed != 0
    return tile_active


@cute.jit
def _issue_six_products(
    corr: cute.Tensor,
    af: cute.Tensor,
    bf: cute.Tensor,
    TILE_N: cutlass.Constexpr,
    INITIALIZE: cutlass.Constexpr,
):
    """Issue the verified six products without closing the WGMMA group."""
    mma = cute.make_tiled_mma(
        warpgroup.MmaF16BF16Op(
            BFloat16,
            Float32,
            (64, TILE_N, 16),
            warpgroup.OperandSource.SMEM,
            OperandMajorMode.K,
            OperandMajorMode.MN,
        )
    )
    if cutlass.const_expr(INITIALIZE):
        warpgroup.fence()
    for ki in cutlass.range_constexpr(2):
        mma.set(warpgroup.Field.ACCUMULATE, ki != 0 or not INITIALIZE)
        cute.gemm(mma, corr, af[None, None, ki, 2], bf[None, None, ki, 0], corr)
    mma.set(warpgroup.Field.ACCUMULATE, True)
    cute.gemm(mma, corr, af[None, None, None, 1], bf[None, None, None, 1], corr)
    cute.gemm(mma, corr, af[None, None, None, 0], bf[None, None, None, 2], corr)
    cute.gemm(mma, corr, af[None, None, None, 1], bf[None, None, None, 0], corr)
    cute.gemm(mma, corr, af[None, None, None, 0], bf[None, None, None, 1], corr)
    for ki in cutlass.range_constexpr(2):
        cute.gemm(mma, corr, af[None, None, ki, 0], bf[None, None, ki, 0], corr)


@cute.jit
def _wgmma_bothplanes_tile(
    A: cute.Tensor,
    B: cute.Tensor,
    tile_live: cute.Tensor,
    atom_a: cute.CopyAtom,
    tma_a: cute.Tensor,
    atom_b: cute.CopyAtom,
    tma_b: cute.Tensor,
    K: cutlass.Constexpr,
    N: cutlass.Constexpr,
    OFFSET: cutlass.Constexpr,
    SPLIT: cutlass.Constexpr,
    TILE_N: cutlass.Constexpr,
    UNROLL: cutlass.Constexpr,
    bm,
    bn,
    split,
    tid,
    PRUNE_FOLD: cutlass.Constexpr = False,
    RESIDENT: cutlass.Constexpr = 0,
    F16: cutlass.Constexpr = False,
    K64_OK: cutlass.Constexpr = False,
    SELF: cutlass.Constexpr = 0,
    extra: Boolean = Boolean(True),
    APPLY_EXTRA: cutlass.Constexpr = False,
):
    PLANES = 2 if F16 else 3
    NT32 = ((K + 31) // 32 + SPLIT - 1) // SPLIT
    USE_K64 = not SELF and K64_OK and F16 and not RESIDENT and NT32 % 2 == 0
    TILE_K = 64 if USE_K64 else 32
    DT = Float16 if F16 else BFloat16
    cute.arch.griddepcontrol_wait()
    packed = Int32(1)
    if cutlass.const_expr(PRUNE_FOLD or A.shape[1] > 64):
        packed = tile_live[bm]
    mma = cute.make_tiled_mma(
        warpgroup.MmaF16BF16Op(
            DT,
            Float32,
            (64, TILE_N, 16),
            warpgroup.OperandSource.SMEM,
            OperandMajorMode.K,
            OperandMajorMode.MN,
        )
    )
    thr = mma.get_slice(tid % 128)
    cc = thr.partition_C(cute.make_identity_tensor((64, TILE_N)))
    result = cute.make_rmem_tensor(cc.shape, Float32)
    result.fill(Float32(0.0))
    NT = ((K + TILE_K - 1) // TILE_K + SPLIT - 1) // SPLIT
    BYTES = (64 + TILE_N) * TILE_K * PLANES * 2
    la = hopper.make_smem_layout_a(LayoutEnum.ROW_MAJOR, (64, TILE_N, TILE_K), DT, PLANES)
    lb = hopper.make_smem_layout_b(LayoutEnum.COL_MAJOR, (64, TILE_N, TILE_K), DT, PLANES)
    smem = SmemAllocator()
    if cutlass.const_expr(RESIDENT and NT > 2):
        sas = [
            smem.allocate_tensor(DT, la.outer, byte_alignment=1024, swizzle=la.inner)
            for _ in range(NT)
        ]
        sbs = [
            smem.allocate_tensor(DT, lb.outer, byte_alignment=1024, swizzle=lb.inner)
            for _ in range(NT)
        ]
        rbar = smem.allocate_tensor(Int64, cute.make_layout(NT), byte_alignment=8)
        rb = rbar.iterator
        if tid == 0:
            for stage in cutlass.range_constexpr(NT):
                cute.arch.mbarrier_init(rb + stage, 1)
        cute.arch.mbarrier_init_fence()
        cute.arch.sync_threads()
        ga = cute.local_tile(tma_a, (64, 32, PLANES), (bm, None, 0))
        gb = cute.local_tile(
            cute.domain_offset((OFFSET, 0, 0), tma_b), (TILE_N, 32, PLANES), (bn, None, 0)
        )
        warp = cute.arch.warp_idx()
        if warp == 4:
            for stage in cutlass.range_constexpr(NT):
                tas, tag = cpasync.tma_partition(
                    atom_a,
                    0,
                    cute.make_layout(1),
                    cute.group_modes(sas[stage], 0, 3),
                    cute.group_modes(ga, 0, 3),
                )
                tbs, tbg = cpasync.tma_partition(
                    atom_b,
                    0,
                    cute.make_layout(1),
                    cute.group_modes(sbs[stage], 0, 3),
                    cute.group_modes(gb, 0, 3),
                )
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive_and_expect_tx(rb + stage, BYTES)
                cute.copy(atom_b, tbg[None, split * NT + stage], tbs, tma_bar_ptr=rb + stage)
                cute.copy(atom_a, tag[None, split * NT + stage], tas, tma_bar_ptr=rb + stage)
        tile_active = _tile_active(packed, bn, N, TILE_N, A.shape[1], PRUNE_FOLD)
        if cutlass.const_expr(APPLY_EXTRA):
            tile_active = tile_active & extra
        if tile_active:
            if tid < 128:
                if cutlass.const_expr(RESIDENT == 2):
                    corrs = [cute.make_rmem_tensor_like(result), cute.make_rmem_tensor_like(result)]
                    PAIRS = (NT + 1) // 2
                    for stage in cutlass.range_constexpr(NT):
                        pair = stage // 2
                        af = mma.make_fragment_A(thr.partition_A(sas[stage]))
                        bf = mma.make_fragment_B(thr.partition_B(sbs[stage]))
                        cute.arch.mbarrier_wait(rb + stage, 0)
                        if cutlass.const_expr(F16):
                            _issue_four_products(corrs[pair % 2], af, bf, TILE_N, stage % 2 == 0)
                        else:
                            _issue_six_products(corrs[pair % 2], af, bf, TILE_N, stage % 2 == 0)
                        if cutlass.const_expr(stage % 2 == 1 or stage == NT - 1):
                            warpgroup.commit_group()
                            if cutlass.const_expr(pair >= 1):
                                warpgroup.wait_group(1)
                                result.store(result.load() + corrs[(pair - 1) % 2].load())
                    warpgroup.wait_group(0)
                    result.store(result.load() + corrs[(PAIRS - 1) % 2].load())
                else:
                    corr = cute.make_rmem_tensor_like(result)
                    for stage in cutlass.range_constexpr(NT):
                        af = mma.make_fragment_A(thr.partition_A(sas[stage]))
                        bf = mma.make_fragment_B(thr.partition_B(sbs[stage]))
                        cute.arch.mbarrier_wait(rb + stage, 0)
                        if cutlass.const_expr(F16):
                            _ws_four_products(corr, af, bf, TILE_N, stage % 2 == 0)
                        else:
                            _ws_six_products(corr, af, bf, TILE_N, stage % 2 == 0)
                        if cutlass.const_expr(stage % 2 == 1 or stage == NT - 1):
                            result.store(result.load() + corr.load())
        else:
            if warp == 4:
                for stage in cutlass.range_constexpr(NT):
                    cute.arch.mbarrier_wait(rb + stage, 0)
    elif cutlass.const_expr(SELF):
        sa0 = smem.allocate_tensor(DT, la.outer, byte_alignment=1024, swizzle=la.inner)
        sb0 = smem.allocate_tensor(DT, lb.outer, byte_alignment=1024, swizzle=lb.inner)
        sa1 = smem.allocate_tensor(DT, la.outer, byte_alignment=1024, swizzle=la.inner)
        sb1 = smem.allocate_tensor(DT, lb.outer, byte_alignment=1024, swizzle=lb.inner)
        barrier = smem.allocate_tensor(Int64, cute.make_layout(2), byte_alignment=8)
        bar = barrier.iterator
        if tid == 0:
            cute.arch.mbarrier_init(bar, 1)
            cute.arch.mbarrier_init(bar + 1, 1)
        cute.arch.mbarrier_init_fence()
        cute.arch.sync_threads()
        ga = cute.local_tile(tma_a, (64, 32, PLANES), (bm, None, 0))
        gb = cute.local_tile(
            cute.domain_offset((OFFSET, 0, 0), tma_b), (TILE_N, 32, PLANES), (bn, None, 0)
        )
        tas0, tag0 = cpasync.tma_partition(
            atom_a, 0, cute.make_layout(1), cute.group_modes(sa0, 0, 3), cute.group_modes(ga, 0, 3)
        )
        tbs0, tbg0 = cpasync.tma_partition(
            atom_b, 0, cute.make_layout(1), cute.group_modes(sb0, 0, 3), cute.group_modes(gb, 0, 3)
        )
        tas1, tag1 = cpasync.tma_partition(
            atom_a, 0, cute.make_layout(1), cute.group_modes(sa1, 0, 3), cute.group_modes(ga, 0, 3)
        )
        tbs1, tbg1 = cpasync.tma_partition(
            atom_b, 0, cute.make_layout(1), cute.group_modes(sb1, 0, 3), cute.group_modes(gb, 0, 3)
        )
        warp = cute.arch.warp_idx()
        if warp == 0:
            with cute.arch.elect_one():
                cute.arch.mbarrier_arrive_and_expect_tx(bar, BYTES)
            cute.copy(atom_b, tbg0[None, split * NT], tbs0, tma_bar_ptr=bar)
            cute.copy(atom_a, tag0[None, split * NT], tas0, tma_bar_ptr=bar)
            with cute.arch.elect_one():
                cute.arch.mbarrier_arrive_and_expect_tx(bar + 1, BYTES)
            cute.copy(atom_b, tbg1[None, split * NT + 1], tbs1, tma_bar_ptr=bar + 1)
            cute.copy(atom_a, tag1[None, split * NT + 1], tas1, tma_bar_ptr=bar + 1)
        tile_active = _tile_active(packed, bn, N, TILE_N, A.shape[1], PRUNE_FOLD)
        if cutlass.const_expr(APPLY_EXTRA):
            tile_active = tile_active & extra
        if tile_active:
            af0 = mma.make_fragment_A(thr.partition_A(sa0))
            bf0 = mma.make_fragment_B(thr.partition_B(sb0))
            af1 = mma.make_fragment_A(thr.partition_A(sa1))
            bf1 = mma.make_fragment_B(thr.partition_B(sb1))
            corr = cute.make_rmem_tensor_like(result)
            for local_pair in cutlass.range((NT + 1) // 2, unroll=1):
                for stage in cutlass.range_constexpr(2):
                    local_kt = local_pair * 2 + stage
                    if local_kt < NT:
                        cute.arch.mbarrier_wait(bar + stage, local_pair % 2)
                        if cutlass.const_expr(F16):
                            if cutlass.const_expr(stage == 0):
                                _ws_four_products(corr, af0, bf0, TILE_N, True)
                            else:
                                _ws_four_products(corr, af1, bf1, TILE_N, False)
                        else:
                            if cutlass.const_expr(stage == 0):
                                _ws_six_products(corr, af0, bf0, TILE_N, True)
                            else:
                                _ws_six_products(corr, af1, bf1, TILE_N, False)
                        if (warp == 0) & (local_kt + 2 < NT):
                            with cute.arch.elect_one():
                                cute.arch.mbarrier_arrive_and_expect_tx(bar + stage, BYTES)
                            if cutlass.const_expr(stage == 0):
                                cute.copy(
                                    atom_b,
                                    tbg0[None, split * NT + local_kt + 2],
                                    tbs0,
                                    tma_bar_ptr=bar,
                                )
                                cute.copy(
                                    atom_a,
                                    tag0[None, split * NT + local_kt + 2],
                                    tas0,
                                    tma_bar_ptr=bar,
                                )
                            else:
                                cute.copy(
                                    atom_b,
                                    tbg1[None, split * NT + local_kt + 2],
                                    tbs1,
                                    tma_bar_ptr=bar + 1,
                                )
                                cute.copy(
                                    atom_a,
                                    tag1[None, split * NT + local_kt + 2],
                                    tas1,
                                    tma_bar_ptr=bar + 1,
                                )
                result.store(result.load() + corr.load())
        else:
            if warp == 0:
                cute.arch.mbarrier_wait(bar, 0)
                cute.arch.mbarrier_wait(bar + 1, 0)
    else:
        sa0 = smem.allocate_tensor(DT, la.outer, byte_alignment=1024, swizzle=la.inner)
        sb0 = smem.allocate_tensor(DT, lb.outer, byte_alignment=1024, swizzle=lb.inner)
        if cutlass.const_expr(NT > 1):
            sa1 = smem.allocate_tensor(DT, la.outer, byte_alignment=1024, swizzle=la.inner)
            sb1 = smem.allocate_tensor(DT, lb.outer, byte_alignment=1024, swizzle=lb.inner)
        STAGES = min(NT, 2)
        barrier = smem.allocate_tensor(Int64, cute.make_layout(STAGES * 2), byte_alignment=8)
        bar = barrier.iterator
        if tid == 0:
            for stage in cutlass.range_constexpr(STAGES):
                cute.arch.mbarrier_init(bar + stage, 1)
                cute.arch.mbarrier_init(bar + STAGES + stage, 4)
        cute.arch.mbarrier_init_fence()
        cute.arch.sync_threads()
        ga = cute.local_tile(tma_a, (64, TILE_K, PLANES), (bm, None, 0))
        gb = cute.local_tile(
            cute.domain_offset((OFFSET, 0, 0), tma_b), (TILE_N, TILE_K, PLANES), (bn, None, 0)
        )
        tas0, tag0 = cpasync.tma_partition(
            atom_a, 0, cute.make_layout(1), cute.group_modes(sa0, 0, 3), cute.group_modes(ga, 0, 3)
        )
        tbs0, tbg0 = cpasync.tma_partition(
            atom_b, 0, cute.make_layout(1), cute.group_modes(sb0, 0, 3), cute.group_modes(gb, 0, 3)
        )
        af0 = mma.make_fragment_A(thr.partition_A(sa0))
        bf0 = mma.make_fragment_B(thr.partition_B(sb0))
        if cutlass.const_expr(NT > 1):
            tas1, tag1 = cpasync.tma_partition(
                atom_a,
                0,
                cute.make_layout(1),
                cute.group_modes(sa1, 0, 3),
                cute.group_modes(ga, 0, 3),
            )
            tbs1, tbg1 = cpasync.tma_partition(
                atom_b,
                0,
                cute.make_layout(1),
                cute.group_modes(sb1, 0, 3),
                cute.group_modes(gb, 0, 3),
            )
            af1 = mma.make_fragment_A(thr.partition_A(sa1))
            bf1 = mma.make_fragment_B(thr.partition_B(sb1))
        warp = cute.arch.warp_idx()
        if warp == 4:
            with cute.arch.elect_one():
                cute.arch.mbarrier_arrive_and_expect_tx(bar, BYTES)
            cute.copy(atom_b, tbg0[None, split * NT], tbs0, tma_bar_ptr=bar)
            cute.copy(atom_a, tag0[None, split * NT], tas0, tma_bar_ptr=bar)
            if cutlass.const_expr(NT > 1):
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive_and_expect_tx(bar + 1, BYTES)
                cute.copy(atom_b, tbg1[None, split * NT + 1], tbs1, tma_bar_ptr=bar + 1)
                cute.copy(atom_a, tag1[None, split * NT + 1], tas1, tma_bar_ptr=bar + 1)
        tile_active = _tile_active(packed, bn, N, TILE_N, A.shape[1], PRUNE_FOLD)
        if cutlass.const_expr(APPLY_EXTRA):
            tile_active = tile_active & extra
        if tile_active:
            if warp == 4:
                for local_pair in cutlass.range(1, (NT + 1) // 2, unroll=1):
                    for stage in cutlass.range_constexpr(STAGES):
                        local_kt = local_pair * 2 + stage
                        if local_kt < NT:
                            cute.arch.mbarrier_wait(bar + STAGES + stage, (local_pair - 1) % 2)
                            with cute.arch.elect_one():
                                cute.arch.mbarrier_arrive_and_expect_tx(bar + stage, BYTES)
                            if cutlass.const_expr(stage == 0):
                                cute.copy(
                                    atom_b,
                                    tbg0[None, split * NT + local_kt],
                                    tbs0,
                                    tma_bar_ptr=bar + stage,
                                )
                                cute.copy(
                                    atom_a,
                                    tag0[None, split * NT + local_kt],
                                    tas0,
                                    tma_bar_ptr=bar + stage,
                                )
                            else:
                                cute.copy(
                                    atom_b,
                                    tbg1[None, split * NT + local_kt],
                                    tbs1,
                                    tma_bar_ptr=bar + stage,
                                )
                                cute.copy(
                                    atom_a,
                                    tag1[None, split * NT + local_kt],
                                    tas1,
                                    tma_bar_ptr=bar + stage,
                                )
            elif tid < 128:
                corr = cute.make_rmem_tensor_like(result)
                for local_pair in cutlass.range((NT + 1) // 2, unroll=1):
                    for stage in cutlass.range_constexpr(STAGES):
                        local_kt = local_pair * 2 + stage
                        if local_kt < NT:
                            cute.arch.mbarrier_wait(bar + stage, local_pair % 2)
                            if cutlass.const_expr(USE_K64):
                                if cutlass.const_expr(stage == 0):
                                    _issue_four_products_k64(corr, af0, bf0, TILE_N)
                                else:
                                    _issue_four_products_k64(corr, af1, bf1, TILE_N)
                                warpgroup.commit_group()
                                warpgroup.wait_group(0)
                                result.store(result.load() + corr.load())
                            elif cutlass.const_expr(F16):
                                if cutlass.const_expr(stage == 0):
                                    _ws_four_products(corr, af0, bf0, TILE_N, True)
                                else:
                                    _ws_four_products(corr, af1, bf1, TILE_N, False)
                            else:
                                if cutlass.const_expr(stage == 0):
                                    _ws_six_products(corr, af0, bf0, TILE_N, True)
                                else:
                                    _ws_six_products(corr, af1, bf1, TILE_N, False)
                            if cute.arch.lane_idx() == 0:
                                cute.arch.mbarrier_arrive(bar + STAGES + stage)
                    if cutlass.const_expr(not USE_K64):
                        result.store(result.load() + corr.load())
        else:
            if warp == 4:
                for stage in cutlass.range_constexpr(STAGES):
                    cute.arch.mbarrier_wait(bar + stage, 0)
    return result, cc


@cute.kernel
def _gemm_wgmma_bothplanes(
    A: cute.Tensor,
    B: cute.Tensor,
    tile_live: cute.Tensor,
    atom_a: cute.CopyAtom,
    tma_a: cute.Tensor,
    atom_b: cute.CopyAtom,
    tma_b: cute.Tensor,
    H: cute.Tensor,
    C: cute.Tensor,
    K: cutlass.Constexpr,
    N: cutlass.Constexpr,
    OFFSET: cutlass.Constexpr,
    SPLIT: cutlass.Constexpr,
    TILE_N: cutlass.Constexpr,
    PARTIAL: cutlass.Constexpr,
    ACT: cutlass.Constexpr,
    UNROLL: cutlass.Constexpr,
    RESIDENT: cutlass.Constexpr = 0,
    F16: cutlass.Constexpr = False,
    K64_OK: cutlass.Constexpr = False,
    SELF: cutlass.Constexpr = 0,
    EC: cute.Tensor = None,
    COLSCALE: cutlass.Constexpr = False,
):
    bn, bm, split = cute.arch.block_idx()
    tid, _, _ = cute.arch.thread_idx()
    cute.arch.griddepcontrol_launch_dependents()
    result, cc = _wgmma_bothplanes_tile(
        A,
        B,
        tile_live,
        atom_a,
        tma_a,
        atom_b,
        tma_b,
        K,
        N,
        OFFSET,
        SPLIT,
        TILE_N,
        UNROLL,
        bm,
        bn,
        split,
        tid,
        False,
        RESIDENT,
        F16,
        K64_OK,
        SELF,
    )
    if tid < 128:
        if cutlass.const_expr(COLSCALE):
            _unscale_columns(result, cc, EC, bn, N, TILE_N)
        if cutlass.const_expr(PARTIAL and A.shape[1] % 64 == 0 and N % TILE_N == 0):
            store_mma = cute.make_tiled_mma(
                warpgroup.MmaF16BF16Op(
                    BFloat16,
                    Float32,
                    (64, TILE_N, 16),
                    warpgroup.OperandSource.SMEM,
                    OperandMajorMode.K,
                    OperandMajorMode.MN,
                )
            )
            store_thr = store_mma.get_slice(tid)
            dst = cute.local_tile(C[split, None, None], (64, TILE_N), (bm, bn))
            cute.autovec_copy(result, store_thr.partition_C(dst))
        else:
            for i in cutlass.range_constexpr(cute.size(result)):
                r = bm * 64 + cc[i][0]
                n = bn * TILE_N + cc[i][1]
                if r < A.shape[1] and n < N:
                    v = result[i]
                    if cutlass.const_expr(PARTIAL):
                        C[split, r, n] = v
                    else:
                        if cutlass.const_expr(ACT):
                            v = v * _dsilu(H[r, n])
                        C[r, n] = v
    cute.arch.sync_threads()
    cute.arch.griddepcontrol_launch_dependents()


@cute.kernel
def _gemm_wgmma_folded_partials(
    A: cute.Tensor,
    B: cute.Tensor,
    tile_live: cute.Tensor,
    atom_a: cute.CopyAtom,
    tma_a: cute.Tensor,
    atom_b: cute.CopyAtom,
    tma_b: cute.Tensor,
    H: cute.Tensor,
    C: cute.Tensor,
    ER: cute.Tensor,
    EC: cute.Tensor,
    K: cutlass.Constexpr,
    N: cutlass.Constexpr,
    OFFSET: cutlass.Constexpr,
    SPLIT: cutlass.Constexpr,
    TILE_N: cutlass.Constexpr,
    PARTIAL: cutlass.Constexpr,
    ACT: cutlass.Constexpr,
    UNROLL: cutlass.Constexpr,
    RESIDENT: cutlass.Constexpr = 0,
    F16: cutlass.Constexpr = False,
    K64_OK: cutlass.Constexpr = False,
    SELF: cutlass.Constexpr = 0,
    live_cols: cute.Tensor = None,
    PERMUTED: cutlass.Constexpr = False,
    UNSCALE: cutlass.Constexpr = False,
):
    bn, bm, split = cute.arch.block_idx()
    tid, _, _ = cute.arch.thread_idx()
    cute.arch.griddepcontrol_launch_dependents()
    tile_active = Boolean(True)
    if cutlass.const_expr(PERMUTED):
        tile_active = (bn * TILE_N) < live_cols[0]
    if tile_active:
        result, cc = _wgmma_bothplanes_tile(
            A,
            B,
            tile_live,
            atom_a,
            tma_a,
            atom_b,
            tma_b,
            K,
            N,
            OFFSET,
            SPLIT,
            TILE_N,
            UNROLL,
            bm,
            bn,
            split,
            tid,
            not PERMUTED,
            RESIDENT,
            F16,
            K64_OK,
            SELF,
        )
        if tid < 128:
            if cutlass.const_expr(UNSCALE):
                _unscale_columns(result, cc, EC, bn, N, TILE_N)
            if cutlass.const_expr(PARTIAL and A.shape[1] % 64 == 0 and N % TILE_N == 0):
                store_mma = cute.make_tiled_mma(
                    warpgroup.MmaF16BF16Op(
                        BFloat16,
                        Float32,
                        (64, TILE_N, 16),
                        warpgroup.OperandSource.SMEM,
                        OperandMajorMode.K,
                        OperandMajorMode.MN,
                    )
                )
                store_thr = store_mma.get_slice(tid)
                dst = cute.local_tile(C[split, None, None], (64, TILE_N), (bm, bn))
                cute.autovec_copy(result, store_thr.partition_C(dst))
            else:
                for i in cutlass.range_constexpr(cute.size(result)):
                    r = bm * 64 + cc[i][0]
                    n = bn * TILE_N + cc[i][1]
                    if r < A.shape[1] and n < N:
                        v = result[i]
                        if cutlass.const_expr(PARTIAL):
                            C[split, r, n] = v
                        else:
                            if cutlass.const_expr(ACT):
                                v = v * _dsilu(H[r, n])
                            C[r, n] = v
        cute.arch.sync_threads()
    cute.arch.griddepcontrol_launch_dependents()


@cute.jit
def gemm_wgmma_folded_split(
    A: cute.Tensor,
    B: cute.Tensor,
    tile_live: cute.Tensor,
    partial: cute.Tensor,
    ER: cute.Tensor,
    EC: cute.Tensor,
    K: cutlass.Constexpr,
    N: cutlass.Constexpr,
    OFFSET: cutlass.Constexpr,
    SPLIT: cutlass.Constexpr,
    stream,
    TILE_N: cutlass.Constexpr = 64,
    UNROLL: cutlass.Constexpr = 8,
    RESIDENT: cutlass.Constexpr = 0,
    F16: cutlass.Constexpr = False,
    K64_OK: cutlass.Constexpr = False,
    SELF_OK: cutlass.Constexpr = 0,
    live_cols: cute.Tensor = None,
    PERMUTED: cutlass.Constexpr = False,
    UNSCALE: cutlass.Constexpr = False,
):
    SELF = _self_ring(K, SPLIT, TILE_N, RESIDENT, F16, SELF_OK, K64_OK)
    atom_a, tma_a, atom_b, tma_b = _make_plane_tma(
        A,
        B,
        tile_live,
        TILE_N,
        2 if F16 else 3,
        64
        if not SELF
        and K64_OK
        and F16
        and not RESIDENT
        and (((K + 31) // 32 + SPLIT - 1) // SPLIT) % 2 == 0
        else 32,
    )
    _gemm_wgmma_folded_partials(
        A,
        B,
        tile_live,
        atom_a,
        tma_a,
        atom_b,
        tma_b,
        partial,
        partial,
        ER,
        EC,
        K,
        N,
        OFFSET,
        SPLIT,
        TILE_N,
        True,
        False,
        UNROLL,
        RESIDENT,
        F16,
        K64_OK,
        SELF,
        live_cols,
        PERMUTED,
        UNSCALE,
    ).launch(
        grid=((N + TILE_N - 1) // TILE_N, (A.shape[1] + 63) // 64, SPLIT),
        block=(128 if SELF else 160, 1, 1),
        stream=stream,
        use_pdl=True,
        preferred_smem_carveout=100,
    )


@cute.jit
def gemm_wgmma_bothplanes_split(
    A: cute.Tensor,
    B: cute.Tensor,
    tile_live: cute.Tensor,
    partial: cute.Tensor,
    K: cutlass.Constexpr,
    N: cutlass.Constexpr,
    OFFSET: cutlass.Constexpr,
    SPLIT: cutlass.Constexpr,
    stream,
    TILE_N: cutlass.Constexpr = 64,
    UNROLL: cutlass.Constexpr = 8,
    RESIDENT: cutlass.Constexpr = 0,
    F16: cutlass.Constexpr = False,
    K64_OK: cutlass.Constexpr = False,
    SELF_OK: cutlass.Constexpr = 0,
    EC: cute.Tensor = None,
    COLSCALE: cutlass.Constexpr = False,
):
    SELF = _self_ring(K, SPLIT, TILE_N, RESIDENT, F16, SELF_OK, K64_OK)
    atom_a, tma_a, atom_b, tma_b = _make_plane_tma(
        A,
        B,
        tile_live,
        TILE_N,
        2 if F16 else 3,
        64
        if not SELF
        and K64_OK
        and F16
        and not RESIDENT
        and (((K + 31) // 32 + SPLIT - 1) // SPLIT) % 2 == 0
        else 32,
    )
    _gemm_wgmma_bothplanes(
        A,
        B,
        tile_live,
        atom_a,
        tma_a,
        atom_b,
        tma_b,
        partial,
        partial,
        K,
        N,
        OFFSET,
        SPLIT,
        TILE_N,
        True,
        False,
        UNROLL,
        RESIDENT,
        F16,
        K64_OK,
        SELF,
        EC,
        COLSCALE,
    ).launch(
        grid=((N + TILE_N - 1) // TILE_N, (A.shape[1] + 63) // 64, SPLIT),
        block=(128 if SELF else 160, 1, 1),
        stream=stream,
        use_pdl=True,
        preferred_smem_carveout=100,
    )


@cute.kernel
def _gemm_wgmma_to_bound_planes(
    A: cute.Tensor,
    B: cute.Tensor,
    tile_live: cute.Tensor,
    atom_a: cute.CopyAtom,
    tma_a: cute.Tensor,
    atom_b: cute.CopyAtom,
    tma_b: cute.Tensor,
    H: cute.Tensor,
    C: cute.Tensor,
    ER: cute.Tensor,
    EC: cute.Tensor,
    MIN_FUSED_EMBEDDING: cute.Tensor,
    EDH: cute.Tensor,
    TILE_N: cutlass.Constexpr,
    LOG_K: cutlass.Constexpr,
    RESIDENT: cutlass.Constexpr = 0,
    K64_OK: cutlass.Constexpr = False,
    SELF: cutlass.Constexpr = 0,
    FP32_SCALE: cutlass.Constexpr = False,
):
    bn, bm, _ = cute.arch.block_idx()
    tid, _, _ = cute.arch.thread_idx()
    cute.arch.griddepcontrol_launch_dependents()
    result, cc = _wgmma_bothplanes_tile(
        A,
        B,
        tile_live,
        atom_a,
        tma_a,
        atom_b,
        tma_b,
        B.shape[1],
        B.shape[2],
        0,
        1,
        TILE_N,
        8,
        bm,
        bn,
        0,
        tid,
        False,
        RESIDENT,
        True,
        K64_OK,
        SELF,
    )
    FAST = A.shape[1] % 64 == 0 and B.shape[2] % TILE_N == 0
    if cutlass.const_expr(FP32_SCALE and FAST and SELF and TILE_N == 128):
        minimum = MIN_FUSED_EMBEDDING[0]
        store_mma = cute.make_tiled_mma(
            warpgroup.MmaF16BF16Op(
                Float16,
                Float32,
                (64, TILE_N, 16),
                warpgroup.OperandSource.SMEM,
                OperandMajorMode.K,
                OperandMajorMode.MN,
            )
        )
        store_thr = store_mma.get_slice(tid)
        hh = cute.make_rmem_tensor(result.shape, Float32)
        cute.autovec_copy(store_thr.partition_C(cute.local_tile(H, (64, TILE_N), (bm, bn))), hh)
        er = cute.make_rmem_tensor(result.shape, Int32)
        ec = cute.make_rmem_tensor(result.shape, Int32)
        rows = cute.make_tensor(
            ER.iterator + bm * 64, cute.make_layout((64, TILE_N), stride=(1, 0))
        )
        cols = cute.make_tensor(
            EC.iterator + bn * TILE_N, cute.make_layout((64, TILE_N), stride=(0, 1))
        )
        cute.autovec_copy(store_thr.partition_C(rows), er)
        cute.autovec_copy(store_thr.partition_C(cols), ec)
        for i in cutlass.range_constexpr(cute.size(result)):
            exponent = cute.max(
                Int32(-113), cute.min(Int32(163), er[i] + minimum - Int32(17 + LOG_K))
            )
            shift = exponent - (er[i] + ec[i])
            h1 = shift >> 1
            h2 = shift - h1
            q1 = h1 >> 1
            q3 = h2 >> 1
            value = result[i] * _dsilu(hh[i])
            value = (value * _pow2_f32(q1)) * _pow2_f32(h1 - q1)
            result[i] = (value * _pow2_f32(q3)) * _pow2_f32(h2 - q3)
            if bn == 0 and cc[i][1] == 0:
                EDH[bm * 64 + cc[i][0]] = exponent
        PITCH = TILE_N + 8
        staging = SmemAllocator().allocate_tensor(
            Float16, cute.make_layout((64, TILE_N), stride=(PITCH, 1)), byte_alignment=16
        )
        staged = store_thr.partition_C(staging)
        rows16 = cute.make_tensor(
            staging.iterator, cute.make_layout((64, TILE_N // 8, 8), stride=(PITCH, 8, 1))
        )
        pieces = cute.make_rmem_tensor(result.shape, Float16)
        chunk = cute.make_rmem_tensor((8,), Float16)
        for plane in cutlass.range_constexpr(2):
            for i in cutlass.range_constexpr(cute.size(result)):
                if cutlass.const_expr(plane == 0):
                    pieces[i] = result[i].to(Float16)
                else:
                    pieces[i] = (result[i] - result[i].to(Float16).to(Float32)).to(Float16)
            if cutlass.const_expr(plane == 1):
                cute.arch.barrier(barrier_id=1, number_of_threads=128)
            cute.autovec_copy(pieces, staged)
            cute.arch.barrier(barrier_id=1, number_of_threads=128)
            tile = cute.local_tile(C[plane, None, None], (64, TILE_N), (bm, bn))
            out16 = cute.make_tensor(
                tile.iterator, cute.make_layout((64, TILE_N // 8, 8), stride=(C.shape[2], 8, 1))
            )
            for k in cutlass.range_constexpr(64 * TILE_N // 8 // 128):
                piece = tid + k * 128
                r = piece // (TILE_N // 8)
                c8 = piece % (TILE_N // 8)
                cute.autovec_copy(rows16[r, c8, None], chunk)
                cute.autovec_copy(chunk, out16[r, c8, None])
    elif tid < 128:
        if cutlass.const_expr(not (FP32_SCALE and FAST)):
            _unscale_fragment(result, cc, ER, EC, bm, bn, A.shape[1], B.shape[2], TILE_N, tid)
        minimum = MIN_FUSED_EMBEDDING[0]
        if cutlass.const_expr(FP32_SCALE and FAST):
            store_mma = cute.make_tiled_mma(
                warpgroup.MmaF16BF16Op(
                    Float16,
                    Float32,
                    (64, TILE_N, 16),
                    warpgroup.OperandSource.SMEM,
                    OperandMajorMode.K,
                    OperandMajorMode.MN,
                )
            )
            store_thr = store_mma.get_slice(tid)
            hh = cute.make_rmem_tensor(result.shape, Float32)
            cute.autovec_copy(store_thr.partition_C(cute.local_tile(H, (64, TILE_N), (bm, bn))), hh)
            er = cute.make_rmem_tensor(result.shape, Int32)
            ec = cute.make_rmem_tensor(result.shape, Int32)
            rows = cute.make_tensor(
                ER.iterator + bm * 64, cute.make_layout((64, TILE_N), stride=(1, 0))
            )
            cols = cute.make_tensor(
                EC.iterator + bn * TILE_N, cute.make_layout((64, TILE_N), stride=(0, 1))
            )
            cute.autovec_copy(store_thr.partition_C(rows), er)
            cute.autovec_copy(store_thr.partition_C(cols), ec)
            for i in cutlass.range_constexpr(cute.size(result)):
                exponent = cute.max(
                    Int32(-113), cute.min(Int32(163), er[i] + minimum - Int32(17 + LOG_K))
                )
                shift = exponent - (er[i] + ec[i])
                h1 = shift >> 1
                h2 = shift - h1
                q1 = h1 >> 1
                q3 = h2 >> 1
                value = result[i] * _dsilu(hh[i])
                value = (value * _pow2_f32(q1)) * _pow2_f32(h1 - q1)
                result[i] = (value * _pow2_f32(q3)) * _pow2_f32(h2 - q3)
                if bn == 0 and cc[i][1] == 0:
                    EDH[bm * 64 + cc[i][0]] = exponent
            pieces = cute.make_rmem_tensor(result.shape, Float16)
            for i in cutlass.range_constexpr(cute.size(result)):
                pieces[i] = result[i].to(Float16)
            cute.autovec_copy(
                pieces,
                store_thr.partition_C(cute.local_tile(C[0, None, None], (64, TILE_N), (bm, bn))),
            )
            for i in cutlass.range_constexpr(cute.size(result)):
                pieces[i] = (result[i] - pieces[i].to(Float32)).to(Float16)
            cute.autovec_copy(
                pieces,
                store_thr.partition_C(cute.local_tile(C[1, None, None], (64, TILE_N), (bm, bn))),
            )
        elif cutlass.const_expr(FAST):
            store_mma = cute.make_tiled_mma(
                warpgroup.MmaF16BF16Op(
                    Float16,
                    Float32,
                    (64, TILE_N, 16),
                    warpgroup.OperandSource.SMEM,
                    OperandMajorMode.K,
                    OperandMajorMode.MN,
                )
            )
            store_thr = store_mma.get_slice(tid)
            hh = cute.make_rmem_tensor(result.shape, Float32)
            cute.autovec_copy(store_thr.partition_C(cute.local_tile(H, (64, TILE_N), (bm, bn))), hh)
            er = cute.make_rmem_tensor(result.shape, Int32)
            rows = cute.make_tensor(
                ER.iterator + bm * 64, cute.make_layout((64, TILE_N), stride=(1, 0))
            )
            cute.autovec_copy(store_thr.partition_C(rows), er)
            for i in cutlass.range_constexpr(cute.size(result)):
                exponent = cute.max(
                    Int32(-113), cute.min(Int32(163), er[i] + minimum - Int32(17 + LOG_K))
                )
                first = exponent >> 1
                value = result[i] * _dsilu(hh[i])
                result[i] = (value * _pow2_f32(first)) * _pow2_f32(exponent - first)
                if bn == 0 and cc[i][1] == 0:
                    EDH[bm * 64 + cc[i][0]] = exponent
            pieces = cute.make_rmem_tensor(result.shape, Float16)
            for i in cutlass.range_constexpr(cute.size(result)):
                pieces[i] = result[i].to(Float16)
            cute.autovec_copy(
                pieces,
                store_thr.partition_C(cute.local_tile(C[0, None, None], (64, TILE_N), (bm, bn))),
            )
            for i in cutlass.range_constexpr(cute.size(result)):
                pieces[i] = (result[i] - pieces[i].to(Float32)).to(Float16)
            cute.autovec_copy(
                pieces,
                store_thr.partition_C(cute.local_tile(C[1, None, None], (64, TILE_N), (bm, bn))),
            )
        else:
            for i in cutlass.range_constexpr(cute.size(result)):
                row = bm * 64 + cc[i][0]
                column = bn * TILE_N + cc[i][1]
                if row < A.shape[1] and column < B.shape[2]:
                    exponent = cute.max(
                        Int32(-113), cute.min(Int32(163), ER[row] + minimum - Int32(17 + LOG_K))
                    )
                    first = exponent >> 1
                    value = result[i] * _dsilu(H[row, column])
                    value = (value * _pow2_f32(first)) * _pow2_f32(exponent - first)
                    hi = value.to(Float16)
                    C[0, row, column] = hi
                    C[1, row, column] = (value - hi.to(Float32)).to(Float16)
                    if bn == 0 and cc[i][1] == 0:
                        EDH[row] = exponent
    cute.arch.sync_threads()
    cute.arch.griddepcontrol_launch_dependents()


@cute.jit
def gemm_wgmma_to_bound_planes(
    A: cute.Tensor,
    B: cute.Tensor,
    tile_live: cute.Tensor,
    H: cute.Tensor,
    C: cute.Tensor,
    ER: cute.Tensor,
    EC: cute.Tensor,
    MIN_FUSED_EMBEDDING: cute.Tensor,
    EDH: cute.Tensor,
    LOG_K: cutlass.Constexpr,
    stream,
    TILE_N: cutlass.Constexpr = 64,
    RESIDENT: cutlass.Constexpr = 0,
    K64_OK: cutlass.Constexpr = False,
    SELF_OK: cutlass.Constexpr = 0,
    FP32_SCALE: cutlass.Constexpr = False,
):
    SELF = _self_ring(B.shape[1], 1, TILE_N, RESIDENT, True, SELF_OK, K64_OK)
    atom_a, tma_a, atom_b, tma_b = _make_plane_tma(
        A,
        B,
        tile_live,
        TILE_N,
        2,
        64
        if not SELF
        and K64_OK
        and not RESIDENT
        and (((B.shape[1] + 31) // 32 + 1 - 1) // 1) % 2 == 0
        else 32,
    )
    _gemm_wgmma_to_bound_planes(
        A,
        B,
        tile_live,
        atom_a,
        tma_a,
        atom_b,
        tma_b,
        H,
        C,
        ER,
        EC,
        MIN_FUSED_EMBEDDING,
        EDH,
        TILE_N,
        LOG_K,
        RESIDENT,
        K64_OK,
        SELF,
        FP32_SCALE,
    ).launch(
        grid=((B.shape[2] + TILE_N - 1) // TILE_N, (A.shape[1] + 63) // 64, 1),
        block=(128 if SELF else 160, 1, 1),
        stream=stream,
        use_pdl=True,
        preferred_smem_carveout=100,
    )
