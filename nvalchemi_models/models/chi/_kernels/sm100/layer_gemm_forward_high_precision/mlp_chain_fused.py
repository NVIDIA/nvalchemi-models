# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Chunked-mailbox leader with C128 K64-grouped B operand barriers."""

import cutlass
import cutlass.cute as cute
import cutlass.utils.blackwell_helpers as sm100_utils
import torch
from cutlass.cute.nvgpu import OperandMajorMode, cpasync, tcgen05
from cutlass.cute.nvgpu.cpasync import CopyDsmemStoreOp
from cutlass.cute.runtime import make_fake_stream, make_fake_tensor
from mlp_chain_split import (
    BF16,
    F32,
    I32,
    KA,
    KW,
    NCW,
    NTHR,
    PRO_W,
    U32,
    W_ST,
    WARP_A,
    WARP_MMA,
    WARP_W,
    X3_TERMS,
    _f32_layout,
    _mwait,
    _promote,
    _split,
    _tmem_weight,
    _v8,
    _v8_tk,
)

try:
    from nvalchemi_models.models.chi._backends.cute.planning.contracts import BundleUnsupported
except ImportError:  # pragma: no cover

    class BundleUnsupported(Exception):
        def __init__(self, reason, code="unsupported"):
            super().__init__(reason)
            self.reason, self.code = reason, code


SMEM_BUDGET = 225 * 1024
NTMAX = 16
SC3_CPP_MAX = 3
RT = 128
RG = 2
RGL = 1
GC = 3
PRO_A_PAIR = 1


def _f32_pair_layout(rows: int, nst: int):
    return cute.make_composed_layout(
        cute.make_swizzle(3, 4, 3),
        0,
        cute.make_layout((rows, KA, 2, nst // 2), stride=(KA, 1, rows * KA, 2 * rows * KA)),
    )


def _stages(BN: int, SC: int = 1, D: int = 0):
    """Stage memory only: the seam writes exact split operands straight into B."""
    f_st = BN * KA * 4
    b_st = 3 * BN * KA * 2
    SF = 8
    SB = 6 if BN == 64 and SC == 3 and D == 1280 else 4
    SW = 6
    push = SC == 2
    recv = (BN // 2) * 128 * 2 * 4 if push else 0
    prefer_activations = push and BN == 64 and D == 1024
    if push and not prefer_activations:
        while SF > 4 and SW * W_ST + SF * f_st + SB * b_st + recv > SMEM_BUDGET:
            SF -= 2
    while SW > 2 and SW * W_ST + SF * f_st + SB * b_st + recv > SMEM_BUDGET:
        SW -= 2
    if push:
        if not (SF * f_st >= BN * 128 * 4):
            raise AssertionError("assertion failed: SF * f_st >= BN * 128 * 4")
    else:
        if not (SF * f_st >= 2 * BN * 128 * 4):
            raise AssertionError("assertion failed: SF * f_st >= 2 * BN * 128 * 4")
    region = SW * W_ST + SF * f_st + SB * b_st
    if not (region + recv <= SMEM_BUDGET):
        raise AssertionError("assertion failed: region + recv <= SMEM_BUDGET")
    return SW, SF, SB, f_st, b_st, region, region + recv


@cute.jit
def _split_h4(
    src: cute.Tensor,
    hi: cute.Tensor,
    mid: cute.Tensor,
    low: cute.Tensor,
    r4: cute.Tensor,
    u4: cute.Tensor,
):
    """Exact RNE BF16 expansion of FP32 SwiGLU registers, without an FP32 seam store."""
    r4.store(src.load())
    hf = cute.recast_tensor(u4, F32)
    hi.store(r4.load().to(BF16))
    hw = cute.recast_tensor(hi, U32)
    mw = cute.recast_tensor(mid, U32)
    for i in cutlass.range_constexpr(2):
        u4[2 * i] = hw[i] << 16
        u4[2 * i + 1] = hw[i] & U32(0xFFFF0000)
    for i in cutlass.range_constexpr(0, 4, 2):
        r4[i], r4[i + 1] = cute.arch.sub_packed_f32x2((r4[i], r4[i + 1]), (hf[i], hf[i + 1]))
    mid.store(r4.load().to(BF16))
    for i in cutlass.range_constexpr(2):
        u4[2 * i] = mw[i] << 16
        u4[2 * i + 1] = mw[i] & U32(0xFFFF0000)
    for i in cutlass.range_constexpr(0, 4, 2):
        r4[i], r4[i + 1] = cute.arch.sub_packed_f32x2((r4[i], r4[i + 1]), (hf[i], hf[i + 1]))
    low.store(r4.load().to(BF16))


@cute.jit
def _epi_h(
    sP: cute.Tensor,
    sv: cute.Tensor,
    tb: cute.Tensor,
    o: cute.Tensor,
    wi,
    lane,
    kz,
    CR,
    CRN,
    hS6: cute.Tensor,
    BN: cutlass.Constexpr,
    SS: cutlass.Constexpr,
    CPP: cutlass.Constexpr,
    NIT: cutlass.Constexpr,
    SAVE: cutlass.Constexpr,
):
    """Rows [kz CR, kz CR + CRN) of the tile: the fixed-order cluster sum of the gate / up partials (DSMEM), swiglu, and the exact split h terms into the B stage of every CTA of the cluster."""
    sbase = sP.iterator.toint()
    split_r4 = cute.make_rmem_tensor(cute.make_layout(4), F32)
    split_u4 = cute.make_rmem_tensor(cute.make_layout(4), U32)
    split_hi = cute.make_rmem_tensor(cute.make_layout(4), BF16)
    split_mid = cute.make_rmem_tensor(cute.make_layout(4), BF16)
    split_low = cute.make_rmem_tensor(cute.make_layout(4), BF16)
    for it in cutlass.range_constexpr(NIT):
        cl0 = wi + it * (CPP * NCW)
        if cl0 < CRN:
            for k in cutlass.range_constexpr(CPP):
                cl = cl0 + k * NCW
                if cl > CRN - 1:
                    cl = CRN - 1
                c = kz * CR + cl
                for s in cutlass.range_constexpr(2):
                    lptr = cute.make_ptr(
                        F32,
                        sbase + (4 * lane + c * 128 + s * (128 * BN)) * 4,
                        cute.AddressSpace.smem,
                        assumed_align=16,
                    )
                    for q in cutlass.range_constexpr(SS):
                        if cutlass.const_expr(SS == 1):
                            cute.autovec_copy(
                                cute.make_tensor(lptr, cute.make_layout(4)), tb[None, q, s, k]
                            )
                        elif q == kz:
                            cute.autovec_copy(
                                cute.make_tensor(lptr, cute.make_layout(4)), tb[None, q, s, k]
                            )
                        else:
                            cute.autovec_copy(
                                cute.make_tensor(
                                    cute.arch.map_dsmem_ptr(lptr, q), cute.make_layout(4)
                                ),
                                tb[None, q, s, k],
                            )
            for k in cutlass.range_constexpr(CPP):
                for s in cutlass.range_constexpr(2):
                    for i in cutlass.range_constexpr(4):
                        acc = tb[i, 0, s, k]
                        for q in cutlass.range_constexpr(1, SS):
                            acc = acc + tb[i, q, s, k]
                        o[i, s] = acc
                cl = cl0 + k * NCW
                if cutlass.const_expr(SAVE):
                    for s in cutlass.range_constexpr(2):
                        for i in cutlass.range_constexpr(4):
                            sv[i, s, k, it] = o[i, s]
                for i in cutlass.range_constexpr(4):
                    gt = o[i, 0]
                    o[i, 0] = (
                        gt
                        * cute.arch.rcp_approx(F32(1.0) + cute.math.exp(-gt, fastmath=True))
                        * o[i, 1]
                    )
                if cl < CRN:
                    _split_h4(o[None, 0], split_hi, split_mid, split_low, split_r4, split_u4)
                    kh = lane // 16
                    k4 = lane % 16
                    row = kz * CR + cl
                    for p in cutlass.range_constexpr(3):
                        src4 = (split_hi, split_mid, split_low)[p]
                        dst_local = cute.local_tile(hS6[row, None, kh * 3 + p], (4,), (k4,))
                        for q in cutlass.range_constexpr(SS):
                            if cutlass.const_expr(SS == 1):
                                cute.autovec_copy(src4, dst_local)
                            else:
                                dst_remote = cute.make_tensor(
                                    cute.arch.map_dsmem_ptr(dst_local.iterator, q), dst_local.layout
                                )
                                cute.autovec_copy(src4, dst_remote)


@cute.jit
def _save_rows(
    mSave: cute.Tensor,
    sv: cute.Tensor,
    wi,
    lane,
    mt,
    nt,
    kz,
    CR,
    CRN,
    Mrow,
    BN: cutlass.Constexpr,
    CPP: cutlass.Constexpr,
    NIT: cutlass.Constexpr,
):
    """The saved gate / up accumulator of the rows ``_epi_h`` summed (same row / lane ownership), stored after the seam."""
    lds = cutlass.Int64(mSave.stride[0])
    for it in cutlass.range_constexpr(NIT):
        for k in cutlass.range_constexpr(CPP):
            cl = wi + it * (CPP * NCW) + k * NCW
            m = mt * BN + kz * CR + cl
            if (cl < CRN) and (m < Mrow):
                for s in cutlass.range_constexpr(2):
                    sp = cute.make_ptr(
                        F32,
                        mSave.iterator.toint()
                        + (cutlass.Int64(m) * lds + cutlass.Int64((nt * 2 + s) * 128 + 4 * lane))
                        * 4,
                        mSave.memspace,
                        assumed_align=16,
                    )
                    cute.autovec_copy(sv[None, s, k, it], cute.make_tensor(sp, cute.make_layout(4)))


@cute.jit
def _epi_h_push(
    sbase,
    rbase,
    sv: cute.Tensor,
    tb: cute.Tensor,
    o: cute.Tensor,
    wi,
    lane,
    kz,
    CR,
    hS6: cute.Tensor,
    peer,
    h_mbar,
    st_h: cute.CopyAtom,
    CPP: cutlass.Constexpr,
    SAVE: cutlass.Constexpr,
    NIT: cutlass.Constexpr,
):
    """SC2 seam: local own/received FP32 partials, exact SwiGLU split, then local down-operand stores and byte-counted async publication to the peer."""
    split_r4 = cute.make_rmem_tensor(cute.make_layout(4), F32)
    split_u4 = cute.make_rmem_tensor(cute.make_layout(4), U32)
    split_hi = cute.make_rmem_tensor(cute.make_layout(4), BF16)
    split_mid = cute.make_rmem_tensor(cute.make_layout(4), BF16)
    split_low = cute.make_rmem_tensor(cute.make_layout(4), BF16)
    for it in cutlass.range_constexpr(NIT):
        cl0 = wi + it * (CPP * NCW)
        if cl0 < CR:
            for k in cutlass.range_constexpr(CPP):
                cl = cl0 + k * NCW
                if cl > CR - 1:
                    cl = CR - 1
                for s in cutlass.range_constexpr(2):
                    off = (4 * lane + cl * 128 + s * (128 * CR)) * 4
                    optr = cute.make_ptr(F32, sbase + off, cute.AddressSpace.smem, assumed_align=16)
                    rptr = cute.make_ptr(F32, rbase + off, cute.AddressSpace.smem, assumed_align=16)
                    cute.autovec_copy(
                        cute.make_tensor(optr, cute.make_layout(4)), tb[None, 0, s, k]
                    )
                    cute.autovec_copy(
                        cute.make_tensor(rptr, cute.make_layout(4)), tb[None, 1, s, k]
                    )
            for k in cutlass.range_constexpr(CPP):
                for s in cutlass.range_constexpr(2):
                    for i in cutlass.range_constexpr(4):
                        if kz == 0:
                            o[i, s] = tb[i, 0, s, k] + tb[i, 1, s, k]
                        else:
                            o[i, s] = tb[i, 1, s, k] + tb[i, 0, s, k]
                cl = cl0 + k * NCW
                if cutlass.const_expr(SAVE):
                    for s in cutlass.range_constexpr(2):
                        for i in cutlass.range_constexpr(4):
                            sv[i, s, k, it] = o[i, s]
                for i in cutlass.range_constexpr(4):
                    gt = o[i, 0]
                    o[i, 0] = (
                        gt
                        * cute.arch.rcp_approx(F32(1.0) + cute.math.exp(-gt, fastmath=True))
                        * o[i, 1]
                    )
                if cl < CR:
                    _split_h4(o[None, 0], split_hi, split_mid, split_low, split_r4, split_u4)
                    kh = lane // 16
                    k4 = lane % 16
                    row = kz * CR + cl
                    for p in cutlass.range_constexpr(3):
                        src4 = (split_hi, split_mid, split_low)[p]
                        dst_local = cute.local_tile(hS6[row, None, kh * 3 + p], (4,), (k4,))
                        cute.autovec_copy(src4, dst_local)
                        dst_remote = cute.make_tensor(
                            cute.arch.map_dsmem_ptr(dst_local.iterator, peer), dst_local.layout
                        )
                        cute.copy(st_h, src4, dst_remote, mbar_ptr=h_mbar)


@cute.jit
def _epi_h_push_chunked(
    sbase,
    rbase,
    p_mbar,
    sv: cute.Tensor,
    tb: cute.Tensor,
    o: cute.Tensor,
    wi,
    lane,
    kz,
    CR,
    hS6: cute.Tensor,
    peer,
    h_mbar,
    st_h: cute.CopyAtom,
    CPP: cutlass.Constexpr,
    SAVE: cutlass.Constexpr,
):
    """C/M128 seam: consume each completed eight-row peer-partial chunk immediately."""
    split_r4 = cute.make_rmem_tensor(cute.make_layout(4), F32)
    split_u4 = cute.make_rmem_tensor(cute.make_layout(4), U32)
    split_hi = cute.make_rmem_tensor(cute.make_layout(4), BF16)
    split_mid = cute.make_rmem_tensor(cute.make_layout(4), BF16)
    split_low = cute.make_rmem_tensor(cute.make_layout(4), BF16)
    for k in cutlass.range_constexpr(CPP):
        _mwait(p_mbar + k, 0)
        cl = wi + k * NCW
        for s in cutlass.range_constexpr(2):
            off = (4 * lane + cl * 128 + s * (128 * CR)) * 4
            optr = cute.make_ptr(F32, sbase + off, cute.AddressSpace.smem, assumed_align=16)
            rptr = cute.make_ptr(F32, rbase + off, cute.AddressSpace.smem, assumed_align=16)
            cute.autovec_copy(cute.make_tensor(optr, cute.make_layout(4)), tb[None, 0, s, k])
            cute.autovec_copy(cute.make_tensor(rptr, cute.make_layout(4)), tb[None, 1, s, k])
            for i in cutlass.range_constexpr(4):
                if kz == 0:
                    o[i, s] = tb[i, 0, s, k] + tb[i, 1, s, k]
                else:
                    o[i, s] = tb[i, 1, s, k] + tb[i, 0, s, k]
        if cutlass.const_expr(SAVE):
            for s in cutlass.range_constexpr(2):
                for i in cutlass.range_constexpr(4):
                    sv[i, s, k, 0] = o[i, s]
        for i in cutlass.range_constexpr(4):
            gt = o[i, 0]
            o[i, 0] = (
                gt * cute.arch.rcp_approx(F32(1.0) + cute.math.exp(-gt, fastmath=True)) * o[i, 1]
            )
        _split_h4(o[None, 0], split_hi, split_mid, split_low, split_r4, split_u4)
        kh = lane // 16
        k4 = lane % 16
        row = kz * CR + cl
        for p in cutlass.range_constexpr(3):
            src4 = (split_hi, split_mid, split_low)[p]
            dst_local = cute.local_tile(hS6[row, None, kh * 3 + p], (4,), (k4,))
            cute.autovec_copy(src4, dst_local)
            dst_remote = cute.make_tensor(
                cute.arch.map_dsmem_ptr(dst_local.iterator, peer), dst_local.layout
            )
            cute.copy(st_h, src4, dst_remote, mbar_ptr=h_mbar)


@cute.jit
def _epi_h_push_chunked64(
    sbase,
    rbase,
    p_mbar,
    sv: cute.Tensor,
    tb: cute.Tensor,
    o: cute.Tensor,
    wi,
    lane,
    kz,
    CR,
    hS6: cute.Tensor,
    peer,
    h_mbar,
    st_h: cute.CopyAtom,
    CPP: cutlass.Constexpr,
    SAVE: cutlass.Constexpr,
    NIT: cutlass.Constexpr,
):
    """BN64 seam: consume each completed sixteen-row peer-partial chunk immediately."""
    split_r4 = cute.make_rmem_tensor(cute.make_layout(4), F32)
    split_u4 = cute.make_rmem_tensor(cute.make_layout(4), U32)
    split_hi = cute.make_rmem_tensor(cute.make_layout(4), BF16)
    split_mid = cute.make_rmem_tensor(cute.make_layout(4), BF16)
    split_low = cute.make_rmem_tensor(cute.make_layout(4), BF16)
    for it in cutlass.range_constexpr(NIT):
        _mwait(p_mbar + it, 0)
        cl0 = wi + it * (CPP * NCW)
        for k in cutlass.range_constexpr(CPP):
            cl = cl0 + k * NCW
            for s in cutlass.range_constexpr(2):
                off = (4 * lane + cl * 128 + s * (128 * CR)) * 4
                optr = cute.make_ptr(F32, sbase + off, cute.AddressSpace.smem, assumed_align=16)
                rptr = cute.make_ptr(F32, rbase + off, cute.AddressSpace.smem, assumed_align=16)
                cute.autovec_copy(cute.make_tensor(optr, cute.make_layout(4)), tb[None, 0, s, k])
                cute.autovec_copy(cute.make_tensor(rptr, cute.make_layout(4)), tb[None, 1, s, k])
                for i in cutlass.range_constexpr(4):
                    if kz == 0:
                        o[i, s] = tb[i, 0, s, k] + tb[i, 1, s, k]
                    else:
                        o[i, s] = tb[i, 1, s, k] + tb[i, 0, s, k]
            if cutlass.const_expr(SAVE):
                for s in cutlass.range_constexpr(2):
                    for i in cutlass.range_constexpr(4):
                        sv[i, s, k, it] = o[i, s]
            for i in cutlass.range_constexpr(4):
                gt = o[i, 0]
                o[i, 0] = (
                    gt
                    * cute.arch.rcp_approx(F32(1.0) + cute.math.exp(-gt, fastmath=True))
                    * o[i, 1]
                )
            _split_h4(o[None, 0], split_hi, split_mid, split_low, split_r4, split_u4)
            kh = lane // 16
            k4 = lane % 16
            row = kz * CR + cl
            for p in cutlass.range_constexpr(3):
                src4 = (split_hi, split_mid, split_low)[p]
                dst_local = cute.local_tile(hS6[row, None, kh * 3 + p], (4,), (k4,))
                cute.autovec_copy(src4, dst_local)
                dst_remote = cute.make_tensor(
                    cute.arch.map_dsmem_ptr(dst_local.iterator, peer), dst_local.layout
                )
                cute.copy(st_h, src4, dst_remote, mbar_ptr=h_mbar)


@cute.kernel
def chain_kernel(
    tiled_mma: cute.TiledMma,
    tiled_down: cute.TiledMma,
    tma_a: cute.CopyAtom,
    mTA: cute.Tensor,
    tma_w: cute.CopyAtom,
    mTW: cute.Tensor,
    tma_d: cute.CopyAtom,
    mTD: cute.Tensor,
    mP: cute.Tensor,
    mSave: cute.Tensor,
    fA_layout: cute.ComposedLayout,
    fP_layout: cute.ComposedLayout,
    sB_layout: cute.ComposedLayout,
    uB_layout: cute.ComposedLayout,
    uW_layout: cute.ComposedLayout,
    aT_layout: cute.ComposedLayout,
    sH_layout: cute.ComposedLayout,
    uH_layout: cute.ComposedLayout,
    v8f: cute.TiledCopy,
    v8h: cute.TiledCopy,
    nu: cutlass.Constexpr,
    NDT: cutlass.Constexpr,
    Mrow: I32,
    BN: cutlass.Constexpr,
    SW: cutlass.Constexpr,
    SF: cutlass.Constexpr,
    SB: cutlass.Constexpr,
    F_ST: cutlass.Constexpr,
    B_ST: cutlass.Constexpr,
    H_OFF: cutlass.Constexpr,
    REGION: cutlass.Constexpr,
    EPI: cutlass.Constexpr,
    SPLIT_T: cutlass.Constexpr,
    NACC: cutlass.Constexpr,
    PDL: cutlass.Constexpr,
    SAVE: cutlass.Constexpr,
    SC: cutlass.Constexpr,
    TW: cutlass.Constexpr,
    K64: cutlass.Constexpr,
):
    NSUB = 2
    PRO_A_PAIRS = (3 if SAVE else 2) if SC == 2 and BN == 48 else PRO_A_PAIR
    _NOCL = SC == 1
    tid, _, _ = cute.arch.thread_idx()
    wi = cute.arch.make_warp_uniform(cute.arch.warp_idx())
    lane = cute.arch.lane_idx()
    mt, nt, kz = cute.arch.block_idx()
    BPAIR = K64 and SC == 2 and BN == 48 and nu == 12
    B_GROUPS = SB // 2 if BPAIR else SB
    if cutlass.const_expr(BPAIR):
        assert SB % 2 == 0  # noqa: S101

    if wi == WARP_W:
        cpasync.prefetch_descriptor(tma_w)
        cpasync.prefetch_descriptor(tma_d)
    if wi == WARP_A:
        cpasync.prefetch_descriptor(tma_a)

    smem = cutlass.utils.SmemAllocator()
    region = smem.allocate(REGION, byte_alignment=1024)
    NDS = min(4, 512 // (3 * BN))
    P_CHUNKS = (
        3 if SC == 2 and BN == 48 else (2 if SC == 2 and BN == 64 and (nu == 16 or SAVE) else 1)
    )
    NBAR = 2 * SW + 2 * SF + 2 * SB + 2 * NACC + NTMAX + NDS + (P_CHUNKS + 1 if SC == 2 else 0)
    s_mb = smem.allocate_tensor(cutlass.Int64, cute.make_layout(NBAR), byte_alignment=16)
    s_tm = smem.allocate_tensor(I32, cute.make_layout(4), byte_alignment=16)
    W_FULL = 0
    W_EMPTY = SW
    F_FULL = 2 * SW
    F_EMPTY = 2 * SW + SF
    B_FULL = 2 * SW + 2 * SF
    B_EMPTY = 2 * SW + 2 * SF + SB
    ACC_FULL = 2 * SW + 2 * SF + 2 * SB
    ACC_EMPTY = ACC_FULL + NACC
    D_FULL = ACC_EMPTY + NACC
    D_EMPTY = D_FULL + NTMAX
    P_FULL = D_EMPTY + NDS
    H_FULL = P_FULL + P_CHUNKS
    PUSH = SC == 2
    CRP = BN // 2
    mb = s_mb.iterator

    w_t = cute.make_tensor(cute.recast_ptr(region, uW_layout.inner, dtype=BF16), uW_layout.outer)
    fA = cute.make_tensor(
        cute.recast_ptr(region + SW * W_ST, fA_layout.inner, dtype=F32), fA_layout.outer
    )
    fP = cute.make_tensor(
        cute.recast_ptr(region + SW * W_ST, fP_layout.inner, dtype=F32), fP_layout.outer
    )
    b_ptr0 = region + SW * W_ST + SF * F_ST
    b_piece_bytes = SB * BN * KA * 2
    bU = []
    bS = []
    for p in cutlass.range_constexpr(3):
        bU.append(
            cute.make_tensor(
                cute.recast_ptr(b_ptr0 + p * b_piece_bytes, uB_layout.inner, dtype=BF16),
                uB_layout.outer,
            )
        )
        bS.append(
            cute.make_tensor(
                cute.recast_ptr(b_ptr0 + p * b_piece_bytes, sB_layout.inner, dtype=BF16),
                sB_layout.outer,
            )
        )

    hS6 = cute.make_tensor(cute.recast_ptr(b_ptr0, sH_layout.inner, dtype=BF16), sH_layout.outer)

    W_COL = NACC * NSUB * BN
    tm_need = W_COL
    if cutlass.const_expr(TW):
        tm_need = W_COL + GC * NSUB * (KW // 2)
    tm_cols = 32
    while tm_cols < tm_need:
        tm_cols *= 2
    if cutlass.const_expr(nu % SC == 0):
        u0 = kz * (nu // SC)
        nuc = nu // SC
    else:
        u0 = (kz * nu) // SC
        nuc = ((kz + 1) * nu) // SC - u0
    if cutlass.const_expr((nu // 2) % SC == 0):
        DT0 = kz * (nu // (2 * SC))
        NT = nu // (2 * SC)
    else:
        DT0 = (kz * NDT) // SC
        NT = ((kz + 1) * NDT) // SC - DT0
    ND = 2 * NT
    NDP = ND
    if NDP > SW:
        NDP = SW
    if wi == WARP_W:
        if lane < SW:
            cute.arch.mbarrier_init(mb + W_FULL + lane, 1)
            cute.arch.mbarrier_init(mb + W_EMPTY + lane, 1)
        if lane < NTMAX:
            cute.arch.mbarrier_init(mb + D_FULL + lane, 1)
        if lane < NDS:
            cute.arch.mbarrier_init(mb + D_EMPTY + lane, NCW)
        cute.arch.mbarrier_init_fence()
        cute.arch.sync_warp()
        thr0e = tiled_mma.get_slice(0)
        for u in cutlass.range_constexpr(min(SW // NSUB, PRO_W)):
            if u < nuc:
                ku = u0 + u
                for s in cutlass.range_constexpr(NSUB):
                    sw = u * NSUB + s
                    with cute.arch.elect_one():
                        cute.arch.mbarrier_arrive_and_expect_tx(mb + W_FULL + sw, W_ST)
                    a_s, a_g = cpasync.tma_partition(
                        tma_w,
                        0,
                        cute.make_layout(1),
                        cute.group_modes(w_t, 0, 3),
                        cute.group_modes(
                            thr0e.partition_A(
                                cute.local_tile(mTW, (128, KW), (nt * NSUB + s, None))
                            ),
                            0,
                            3,
                        ),
                    )
                    cute.copy(tma_w, a_g[None, ku], a_s[None, sw], tma_bar_ptr=mb + W_FULL + sw)
    if wi == WARP_A:
        if lane < SF // 2:
            cute.arch.mbarrier_init(mb + F_FULL + lane, 1)
            cute.arch.mbarrier_init(mb + F_EMPTY + lane, NCW)
        cute.arch.mbarrier_init_fence()
        cute.arch.sync_warp()
        if cutlass.const_expr(PDL):
            cute.arch.griddepcontrol_wait()
        gAe = cute.local_tile(mTA, (BN, KA, 2), (mt, 0, None))
        for u in cutlass.range_constexpr(min(SF // 2, PRO_A_PAIRS)):
            if u < nuc:
                ku = u0 + u
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive_and_expect_tx(mb + F_FULL + u, 2 * F_ST)
                tAs, tAg = cpasync.tma_partition(
                    tma_a,
                    0,
                    cute.make_layout(1),
                    cute.group_modes(fP[None, None, None, u], 0, 3),
                    cute.group_modes(gAe[None, None, None, ku], 0, 3),
                )
                cute.copy(tma_a, tAg, tAs, tma_bar_ptr=mb + F_FULL + u)

    if wi == 0:
        cute.arch.alloc_tmem(tm_cols, s_tm.iterator)
        if lane < B_GROUPS:
            cute.arch.mbarrier_init(mb + B_FULL + lane, NCW)
            cute.arch.mbarrier_init(mb + B_EMPTY + lane, 1)
        if lane < NACC:
            cute.arch.mbarrier_init(mb + ACC_FULL + lane, 1)
            cute.arch.mbarrier_init(mb + ACC_EMPTY + lane, NCW)
        if cutlass.const_expr(PUSH):
            if lane == 0:
                for q in cutlass.range_constexpr(P_CHUNKS):
                    cute.arch.mbarrier_init(mb + P_FULL + q, 1)
                cute.arch.mbarrier_init(mb + H_FULL, NCW + 1)
    cute.arch.mbarrier_init_fence()
    if cutlass.const_expr(PUSH):
        if (wi == 0) and (lane == 0):
            for q in cutlass.range_constexpr(P_CHUNKS):
                cute.arch.mbarrier_arrive_and_expect_tx(
                    mb + P_FULL + q, (CRP // P_CHUNKS) * 128 * 2 * 4
                )
            cute.arch.mbarrier_arrive_and_expect_tx(mb + H_FULL, CRP * 128 * 3 * 2)
    cute.arch.barrier()
    if cutlass.const_expr(PUSH):
        cute.arch.cluster_arrive_relaxed()
    tmem_ptr = cute.arch.retrieve_tmem_ptr(F32, 16, s_tm.iterator)
    if wi == 0:
        cute.arch.relinquish_tmem_alloc_permit()
    if cutlass.const_expr(PDL):
        if wi != WARP_W:
            cute.arch.griddepcontrol_wait()
    acc_fake = tiled_mma.make_fragment_C(tiled_mma.partition_shape_C((128, BN)))

    ld_atom = cute.make_copy_atom(tcgen05.Ld32x32bOp(getattr(tcgen05.Repetition, "x%d" % EPI)), F32)
    tAcc0 = cute.make_tensor(tmem_ptr, acc_fake.layout)
    epi_tiler = ((cute.size(tAcc0, mode=[0, 0]), EPI),)
    tld = tcgen05.make_tmem_copy(ld_atom, cute.zipped_divide(tAcc0, epi_tiler)[None, 0])
    thr_ld = tld.get_slice(tid % 128)
    cC_epi = cute.zipped_divide(
        tiled_mma.get_slice(0).partition_C(cute.make_identity_tensor((128, BN))), epi_tiler
    )
    tLd_c = thr_ld.partition_D(cC_epi)
    NCHH = BN // EPI // 2
    half = wi // 4
    vt = cute.make_rmem_tensor(tLd_c[None, None, 0].shape, F32)
    racc = cute.make_rmem_tensor((cute.size(vt), NCHH * NSUB), F32)
    racc.fill(0.0)
    r8 = cute.make_rmem_tensor(cute.make_layout(8), F32)
    u8 = cute.make_rmem_tensor(cute.make_layout(8), U32)
    th = cute.make_rmem_tensor(cute.make_layout(8), BF16)
    tmv = cute.make_rmem_tensor(cute.make_layout(8), BF16)
    tlv = cute.make_rmem_tensor(cute.make_layout(8), BF16)

    thr0 = tiled_mma.get_slice(0)
    if wi == WARP_W:
        ws_l = []
        wg_l = []
        for s in cutlass.range_constexpr(NSUB):
            w_s, w_g = cpasync.tma_partition(
                tma_w,
                0,
                cute.make_layout(1),
                cute.group_modes(w_t, 0, 3),
                cute.group_modes(
                    thr0.partition_A(cute.local_tile(mTW, (128, KW), (nt * NSUB + s, None))), 0, 3
                ),
            )
            ws_l.append(w_s)
            wg_l.append(w_g)
        pro = min(SW // NSUB, PRO_W)
        if pro > nuc:
            pro = nuc
        for u in cutlass.range(pro, nuc):
            ku = u0 + u
            if cutlass.const_expr(PDL):
                if u == pro:
                    cute.arch.griddepcontrol_wait()
            for s in cutlass.range_constexpr(NSUB):
                w = u * NSUB + s
                sw = w % SW
                if w >= SW:
                    _mwait(mb + W_EMPTY + sw, ((w // SW) - 1) % 2)
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive_and_expect_tx(mb + W_FULL + sw, W_ST)
                cute.copy(tma_w, wg_l[s][None, ku], ws_l[s][None, sw], tma_bar_ptr=mb + W_FULL + sw)
        if cutlass.const_expr(PDL):
            if pro == nuc:
                cute.arch.griddepcontrol_wait()
        for j in cutlass.range(NDP):
            w = nuc * NSUB + j
            sw = w % SW
            if w >= SW:
                _mwait(mb + W_EMPTY + sw, ((w // SW) - 1) % 2)
            with cute.arch.elect_one():
                cute.arch.mbarrier_arrive_and_expect_tx(mb + W_FULL + sw, W_ST)
            d_s, d_g = cpasync.tma_partition(
                tma_d,
                0,
                cute.make_layout(1),
                cute.group_modes(w_t, 0, 3),
                cute.group_modes(
                    thr0.partition_A(cute.local_tile(mTD, (128, KW), (DT0 + j // 2, None))), 0, 3
                ),
            )
            cute.copy(tma_d, d_g[None, nt * 2 + j % 2], d_s[None, sw], tma_bar_ptr=mb + W_FULL + sw)
    elif wi == WARP_A:
        gA = cute.local_tile(mTA, (BN, KA, 2), (mt, 0, None))
        ustart = min(SF // 2, PRO_A_PAIRS)
        if ustart > nuc:
            ustart = nuc
        for u in cutlass.range(ustart, nuc):
            sp = u % (SF // 2)
            if u >= SF // 2:
                _mwait(mb + F_EMPTY + sp, ((u // (SF // 2)) - 1) % 2)
            ku = u0 + u
            with cute.arch.elect_one():
                cute.arch.mbarrier_arrive_and_expect_tx(mb + F_FULL + sp, 2 * F_ST)
            tAs, tAg = cpasync.tma_partition(
                tma_a,
                0,
                cute.make_layout(1),
                cute.group_modes(fP[None, None, None, sp], 0, 3),
                cute.group_modes(gA[None, None, None, ku], 0, 3),
            )
            cute.copy(tma_a, tAg, tAs, tma_bar_ptr=mb + F_FULL + sp)
    elif wi == WARP_MMA:
        uB = (
            tiled_mma.make_fragment_B(bU[0]),
            tiled_mma.make_fragment_B(bU[1]),
            tiled_mma.make_fragment_B(bU[2]),
        )
        fW_fake = tiled_mma.make_fragment_A(aT_layout.outer.shape)
        sW_mma = cute.filter_zeros(w_t)
        s2t_atom = cute.make_copy_atom(tcgen05.Cp128x256bOp(tcgen05.CtaGroup.ONE), BF16)
        for u in cutlass.range(nuc):
            if cutlass.const_expr(TW):
                if cutlass.const_expr(GC < NACC):
                    if u >= GC:
                        prev = u - GC
                        _mwait(mb + ACC_FULL + prev % NACC, (prev // NACC) % 2)
                elif cutlass.const_expr(GC == NACC):
                    if u >= NACC:
                        _mwait(mb + ACC_EMPTY + u % NACC, ((u // NACC) - 1) % 2)
                tW = []
                s2t_cp = []
                s2t_src = []
                s2t_dst = []
                for s in cutlass.range_constexpr(NSUB):
                    tw_s = cute.make_tensor(
                        cute.recast_ptr(
                            tmem_ptr + (W_COL + ((u % GC) * NSUB + s) * (KW // 2)), dtype=BF16
                        ),
                        fW_fake.layout,
                    )
                    tW.append(tw_s)
                    tw_c = cute.filter_zeros(cute.slice_(tw_s, (None, None, None, 0)))
                    cp_s = tcgen05.make_s2t_copy(s2t_atom, tw_c)
                    thr_cp = cp_s.get_slice(0)
                    src_ = thr_cp.partition_S(sW_mma)
                    s2t_cp.append(cp_s)
                    s2t_src.append(tcgen05.get_s2t_smem_desc_tensor(cp_s, src_))
                    s2t_dst.append(thr_cp.partition_D(tw_c))
            for s in cutlass.range_constexpr(NSUB):
                w = u * NSUB + s
                sw = w % SW
                _mwait(mb + W_FULL + sw, (w // SW) % 2)
                if cutlass.const_expr(TW):
                    cute.copy(s2t_cp[s], s2t_src[s][(None, None, None, None, sw)], s2t_dst[s])
                    with cute.arch.elect_one():
                        tcgen05.commit(mb + W_EMPTY + sw)
            slot = u % NACC
            if cutlass.const_expr(not TW or GC != NACC):
                if u >= NACC:
                    _mwait(mb + ACC_EMPTY + slot, ((u // NACC) - 1) % 2)
            if cutlass.const_expr(BPAIR):
                _mwait(mb + B_FULL + u % B_GROUPS, (u // B_GROUPS) % 2)
            else:
                for h in cutlass.range_constexpr(2):
                    j = 2 * u + h
                    _mwait(mb + B_FULL + j % SB, (j // SB) % 2)
            for s in cutlass.range_constexpr(NSUB):
                w = u * NSUB + s
                sw = w % SW
                acc = cute.make_tensor(tmem_ptr + (slot * NSUB + s) * BN, acc_fake.layout)
                for t in cutlass.range_constexpr(3):
                    ia = X3_TERMS[t]
                    for h in cutlass.range_constexpr(2):
                        sb = (2 * u + h) % SB
                        for qk in cutlass.range_constexpr(KA // 16):
                            tiled_mma.set(
                                tcgen05.Field.ACCUMULATE, not (t == 0 and h == 0 and qk == 0)
                            )
                            cute.gemm(
                                tiled_mma,
                                acc,
                                tW[s][None, None, h * (KA // 16) + qk, 0],
                                uB[ia][None, None, qk, sb],
                                acc,
                            )
            with cute.arch.elect_one():
                if cutlass.const_expr(BPAIR):
                    tcgen05.commit(mb + B_EMPTY + u % B_GROUPS)
                else:
                    for h in cutlass.range_constexpr(2):
                        tcgen05.commit(mb + B_EMPTY + (2 * u + h) % SB)
                tcgen05.commit(mb + ACC_FULL + slot)
    else:
        for jj in cutlass.range(0, 2 * nuc, 2):
            sp = (jj // 2) % (SF // 2)
            _mwait(mb + F_FULL + sp, (jj // SF) % 2)
            for q in cutlass.range_constexpr(2):
                j = jj + q
                sf = j % SF
                sb = j % SB
                if cutlass.const_expr(BPAIR):
                    if cutlass.const_expr(q == 0):
                        bu = jj // 2
                        if bu >= B_GROUPS:
                            _mwait(mb + B_EMPTY + bu % B_GROUPS, ((bu // B_GROUPS) - 1) % 2)
                else:
                    if j >= SB:
                        _mwait(mb + B_EMPTY + sb, ((j // SB) - 1) % 2)
                if tid < SPLIT_T:
                    xa = v8f.get_slice(tid)
                    ya = v8h.get_slice(tid)
                    src = xa.partition_S(fA[None, None, sf])
                    _split(
                        src,
                        ya.partition_D(bS[0][None, None, sb]),
                        ya.partition_D(bS[1][None, None, sb]),
                        ya.partition_D(bS[2][None, None, sb]),
                        r8,
                        u8,
                        th,
                        tmv,
                        tlv,
                    )
            cute.arch.fence_view_async_shared()
            cute.arch.sync_warp()
            if lane == 0:
                if cutlass.const_expr(BPAIR):
                    cute.arch.mbarrier_arrive(mb + B_FULL + (jj // 2) % B_GROUPS)
                else:
                    for q in cutlass.range_constexpr(2):
                        cute.arch.mbarrier_arrive(mb + B_FULL + (jj + q) % SB)
                cute.arch.mbarrier_arrive(mb + F_EMPTY + sp)
            for q in cutlass.range_constexpr(1 if K64 else 2):
                g = jj // 2
                if g >= NACC - 1:
                    pg = g - (NACC - 1)
                    pslot = pg % NACC
                    _mwait(mb + ACC_FULL + pslot, (pg // NACC) % 2)
                    _promote(
                        tld,
                        thr_ld,
                        tmem_ptr,
                        acc_fake.layout,
                        epi_tiler,
                        racc,
                        vt,
                        pslot,
                        half,
                        BN,
                        NSUB,
                        NCHH,
                        K64,
                    )
                    cute.arch.fence_view_async_tmem_load()
                    cute.arch.sync_warp()
                    if lane == 0:
                        cute.arch.mbarrier_arrive(mb + ACC_EMPTY + pslot)
        npr = nuc if K64 else 2 * nuc
        p0 = npr - (NACC - 1)
        if p0 < 0:
            p0 = 0
        for pg in cutlass.range(p0, npr):
            pslot = pg % NACC
            _mwait(mb + ACC_FULL + pslot, (pg // NACC) % 2)
            _promote(
                tld,
                thr_ld,
                tmem_ptr,
                acc_fake.layout,
                epi_tiler,
                racc,
                vt,
                pslot,
                half,
                BN,
                NSUB,
                NCHH,
                K64,
            )
        cute.arch.fence_view_async_tmem_load()

    if wi < NCW:
        cute.arch.barrier(barrier_id=7, number_of_threads=32 * NCW)

    if cutlass.const_expr(PUSH):
        cute.arch.cluster_wait()
        if wi < NCW:
            peer = 1 - kz
            sPo = cute.make_tensor(
                cute.recast_ptr(region + SW * W_ST, dtype=F32),
                cute.make_layout((128, CRP, NSUB), stride=(1, 128, 128 * CRP)),
            )
            if half == kz:
                for s in cutlass.range_constexpr(NSUB):
                    for jj in cutlass.range_constexpr(NCHH):
                        c = tLd_c[None, None, half * NCHH + jj][0]
                        for e in cutlass.range_constexpr(cute.size(vt)):
                            sPo[c[0], c[1] + e - kz * CRP, s] = racc[e, s * NCHH + jj]
            else:
                st_p = cute.make_copy_atom(CopyDsmemStoreOp(), F32, num_bits_per_copy=32)
                rb = (region + H_OFF).toint()
                one = cute.make_rmem_tensor(cute.make_layout(1), F32)
                if cutlass.const_expr(P_CHUNKS > 1):
                    for jj in cutlass.range_constexpr(NCHH):
                        p_mbar = cute.arch.map_dsmem_ptr(mb + P_FULL + jj, peer)
                        for s in cutlass.range_constexpr(NSUB):
                            c = tLd_c[None, None, half * NCHH + jj][0]
                            for e in cutlass.range_constexpr(cute.size(vt)):
                                lp = cute.make_ptr(
                                    F32,
                                    rb + (c[0] + 128 * (c[1] + e - peer * CRP) + 128 * CRP * s) * 4,
                                    cute.AddressSpace.smem,
                                    assumed_align=4,
                                )
                                one[0] = racc[e, s * NCHH + jj]
                                cute.copy(
                                    st_p,
                                    one,
                                    cute.make_tensor(
                                        cute.arch.map_dsmem_ptr(lp, peer), cute.make_layout(1)
                                    ),
                                    mbar_ptr=p_mbar,
                                )
                else:
                    p_mbar = cute.arch.map_dsmem_ptr(mb + P_FULL, peer)
                    for s in cutlass.range_constexpr(NSUB):
                        for jj in cutlass.range_constexpr(NCHH):
                            c = tLd_c[None, None, half * NCHH + jj][0]
                            for e in cutlass.range_constexpr(cute.size(vt)):
                                lp = cute.make_ptr(
                                    F32,
                                    rb + (c[0] + 128 * (c[1] + e - peer * CRP) + 128 * CRP * s) * 4,
                                    cute.AddressSpace.smem,
                                    assumed_align=4,
                                )
                                one[0] = racc[e, s * NCHH + jj]
                                cute.copy(
                                    st_p,
                                    one,
                                    cute.make_tensor(
                                        cute.arch.map_dsmem_ptr(lp, peer), cute.make_layout(1)
                                    ),
                                    mbar_ptr=p_mbar,
                                )
            cute.arch.barrier(barrier_id=7, number_of_threads=32 * NCW)
            if cutlass.const_expr(P_CHUNKS == 1):
                _mwait(mb + P_FULL, 0)
            ECPP = 3 if BN == 48 else 2
            ENIT = (CRP + ECPP * NCW - 1) // (ECPP * NCW)
            sv = cute.make_rmem_tensor(
                cute.make_layout((4, NSUB, ECPP, ENIT) if SAVE else (4, NSUB, 1, 1)), F32
            )
            o = cute.make_rmem_tensor(cute.make_layout((4, NSUB), stride=(1, 4)), F32)
            tb = cute.make_rmem_tensor(
                cute.make_layout((4, 2, NSUB, ECPP), stride=(1, 4, 8, 8 * NSUB)), F32
            )
            st_h = cute.make_copy_atom(CopyDsmemStoreOp(), BF16, num_bits_per_copy=64)
            if cutlass.const_expr(P_CHUNKS == 3):
                _epi_h_push_chunked(
                    (region + SW * W_ST).toint(),
                    (region + H_OFF).toint(),
                    mb + P_FULL,
                    sv,
                    tb,
                    o,
                    wi,
                    lane,
                    kz,
                    CRP,
                    hS6,
                    peer,
                    cute.arch.map_dsmem_ptr(mb + H_FULL, peer),
                    st_h,
                    ECPP,
                    SAVE,
                )
            elif cutlass.const_expr(P_CHUNKS == 2):
                _epi_h_push_chunked64(
                    (region + SW * W_ST).toint(),
                    (region + H_OFF).toint(),
                    mb + P_FULL,
                    sv,
                    tb,
                    o,
                    wi,
                    lane,
                    kz,
                    CRP,
                    hS6,
                    peer,
                    cute.arch.map_dsmem_ptr(mb + H_FULL, peer),
                    st_h,
                    ECPP,
                    SAVE,
                    ENIT,
                )
            else:
                _epi_h_push(
                    (region + SW * W_ST).toint(),
                    (region + H_OFF).toint(),
                    sv,
                    tb,
                    o,
                    wi,
                    lane,
                    kz,
                    CRP,
                    hS6,
                    peer,
                    cute.arch.map_dsmem_ptr(mb + H_FULL, peer),
                    st_h,
                    ECPP,
                    SAVE,
                    ENIT,
                )
            cute.arch.fence_view_async_shared()
            cute.arch.sync_warp()
            if lane == 0:
                cute.arch.mbarrier_arrive(mb + H_FULL)
            if cutlass.const_expr(SAVE):
                _save_rows(mSave, sv, wi, lane, mt, nt, kz, CRP, CRP, Mrow, BN, ECPP, ENIT)
    else:
        p_layout = cute.make_layout((128, BN, NSUB), stride=(1, 128, 128 * BN))
        sP = cute.make_tensor(cute.recast_ptr(region + SW * W_ST, dtype=F32), p_layout)
        if wi < NCW:
            for s in cutlass.range_constexpr(NSUB):
                for jj in cutlass.range_constexpr(NCHH):
                    c = tLd_c[None, None, half * NCHH + jj][0]
                    for e in cutlass.range_constexpr(cute.size(vt)):
                        sP[c[0], c[1] + e, s] = racc[e, s * NCHH + jj]
        cute.arch.barrier()

        CR = (BN + SC - 1) // SC
        CPPX = 4
        NIT = (CR + CPPX * NCW - 1) // (CPPX * NCW)
        sv = cute.make_rmem_tensor(
            cute.make_layout((4, NSUB, CPPX, NIT) if SAVE else (4, NSUB, 1, 1)), F32
        )
        if wi < NCW:
            CRN = BN - kz * CR
            if CRN > CR:
                CRN = CR
            o = cute.make_rmem_tensor(cute.make_layout((4, NSUB), stride=(1, 4)), F32)
            tb = cute.make_rmem_tensor(
                cute.make_layout((4, 1, NSUB, 4), stride=(1, 4, 4, 4 * NSUB)), F32
            )
            _epi_h(sP, sv, tb, o, wi, lane, kz, CR, CRN, hS6, BN, SC, CPPX, NIT, SAVE)
            cute.arch.fence_view_async_shared()
        cute.arch.barrier()
        if cutlass.const_expr(SAVE):
            if wi < NCW:
                CRN2 = BN - kz * CR
                if CRN2 > CR:
                    CRN2 = CR
                _save_rows(mSave, sv, wi, lane, mt, nt, kz, CR, CRN2, Mrow, BN, CPPX, NIT)

    if wi == WARP_W:
        for j in cutlass.range(NDP, ND):
            w = nuc * NSUB + j
            sw = w % SW
            _mwait(mb + W_EMPTY + sw, ((w // SW) - 1) % 2)
            with cute.arch.elect_one():
                cute.arch.mbarrier_arrive_and_expect_tx(mb + W_FULL + sw, W_ST)
            d_s, d_g = cpasync.tma_partition(
                tma_d,
                0,
                cute.make_layout(1),
                cute.group_modes(w_t, 0, 3),
                cute.group_modes(
                    thr0.partition_A(cute.local_tile(mTD, (128, KW), (DT0 + j // 2, None))), 0, 3
                ),
            )
            cute.copy(tma_d, d_g[None, nt * 2 + j % 2], d_s[None, sw], tma_bar_ptr=mb + W_FULL + sw)
    elif wi == WARP_MMA:
        uWd = tiled_down.make_fragment_A(w_t)
        uHd = tiled_down.make_fragment_B(
            cute.make_tensor(cute.recast_ptr(b_ptr0, uH_layout.inner, dtype=BF16), uH_layout.outer)
        )
        accd_fake = tiled_down.make_fragment_C(tiled_down.partition_shape_C((128, 3 * BN)))
        if cutlass.const_expr(PUSH):
            _mwait(mb + H_FULL, 0)
            cute.arch.fence_view_async_shared()
        for t in cutlass.range(NT):
            if t >= NDS:
                _mwait(mb + D_EMPTY + t % NDS, ((t // NDS) - 1) % 2)
            acc = cute.make_tensor(tmem_ptr + (t % NDS) * 3 * BN, accd_fake.layout)
            for u2 in cutlass.range_constexpr(2):
                w = nuc * NSUB + 2 * t + u2
                sw = w % SW
                _mwait(mb + W_FULL + sw, (w // SW) % 2)
                for qk in cutlass.range_constexpr(KW // 16):
                    tiled_down.set(tcgen05.Field.ACCUMULATE, not (u2 == 0 and qk == 0))
                    cute.gemm(
                        tiled_down, acc, uWd[None, None, qk, sw], uHd[None, None, qk, u2], acc
                    )
                with cute.arch.elect_one():
                    tcgen05.commit(mb + W_EMPTY + sw)
            with cute.arch.elect_one():
                tcgen05.commit(mb + D_FULL + t)
    elif wi < NCW:
        m4span = I32(mP.shape[1] // 4)
        dspan = NDT * 128
        pbase = mP.iterator.toint()
        direct4 = cute.make_rmem_tensor(cute.make_layout(4), F32)
        vmid = cute.make_rmem_tensor(vt.layout, F32)
        vlow = cute.make_rmem_tensor(vt.layout, F32)
        c0, c1 = F32(2.0**-24), F32(0.0)
        if lane % 2 == 1:
            c0, c1 = F32(0.0), F32(2.0**-24)
        for t in cutlass.range(NT):
            _mwait(mb + D_FULL + t, 0)
            tsrc = thr_ld.partition_S(
                cute.zipped_divide(
                    cute.make_tensor(tmem_ptr + (t % NDS) * 3 * BN, acc_fake.layout), epi_tiler
                )
            )
            tsrc_mid = thr_ld.partition_S(
                cute.zipped_divide(
                    cute.make_tensor(tmem_ptr + (t % NDS) * 3 * BN + BN, acc_fake.layout), epi_tiler
                )
            )
            tsrc_low = thr_ld.partition_S(
                cute.zipped_divide(
                    cute.make_tensor(tmem_ptr + (t % NDS) * 3 * BN + 2 * BN, acc_fake.layout),
                    epi_tiler,
                )
            )
            d0 = (DT0 + t) * 128
            for jj in cutlass.range_constexpr(NCHH):
                cute.copy(tld, tsrc[None, None, half * NCHH + jj], vt)
                cute.copy(tld, tsrc_mid[None, None, half * NCHH + jj], vmid)
                cute.copy(tld, tsrc_low[None, None, half * NCHH + jj], vlow)
                if cutlass.const_expr(jj == NCHH - 1):
                    cute.arch.fence_view_async_tmem_load()
                    cute.arch.sync_warp()
                    if lane == 0:
                        cute.arch.mbarrier_arrive(mb + D_EMPTY + t % NDS)
                for e in cutlass.range_constexpr(0, cute.size(vt), 2):
                    vt[e], vt[e + 1] = cute.arch.fma_packed_f32x2(
                        (vt[e], vt[e + 1]), (c0, c1), (vt[e], vt[e + 1])
                    )
                for e in cutlass.range_constexpr(0, cute.size(vt), 2):
                    lm0, lm1 = cute.arch.add_packed_f32x2(
                        (vmid[e], vmid[e + 1]), (vlow[e], vlow[e + 1])
                    )
                    vt[e], vt[e + 1] = cute.arch.add_packed_f32x2((vt[e], vt[e + 1]), (lm0, lm1))
                c = tLd_c[None, None, half * NCHH + jj][0]
                dd = I32(d0 + c[0])
                for e4 in cutlass.range_constexpr(cute.size(vt) // 4):
                    mm4 = I32((mt * BN + c[1] + 4 * e4) // 4)
                    offset4 = (cutlass.Int64(nt) * (dspan // 32) + dd // 32) * m4span * 32
                    offset4 = offset4 + cutlass.Int64(mm4) * 32 + dd % 32
                    gp = cute.make_ptr(F32, pbase + offset4 * 16, mP.memspace, assumed_align=16)
                    if mm4 < m4span:
                        for q in cutlass.range_constexpr(4):
                            direct4[q] = vt[4 * e4 + q]
                        cute.autovec_copy(direct4, cute.make_tensor(gp, cute.make_layout(4)))
        cute.arch.fence_view_async_tmem_load()
    cute.arch.barrier()
    cute.arch.griddepcontrol_launch_dependents()
    if wi == 0:
        cute.arch.dealloc_tmem(tmem_ptr, tm_cols)
    cute.arch.griddepcontrol_wait()


@cute.jit
def chain_host(
    mA: cute.Tensor,
    mW: cute.Tensor,
    mD: cute.Tensor,
    mP: cute.Tensor,
    mSave: cute.Tensor,
    nu: cutlass.Constexpr,
    NDT: cutlass.Constexpr,
    Mrow: I32,
    stream,
    BN: cutlass.Constexpr,
    SC: cutlass.Constexpr,
    PDL: cutlass.Constexpr,
    SAVE: cutlass.Constexpr,
    TW: cutlass.Constexpr,
    K64: cutlass.Constexpr,
):
    SW, SF, SB, F_ST, B_ST, H_OFF, REGION = _stages(BN, SC, mA.shape[1])
    if cutlass.const_expr(TW):
        tiled_mma = sm100_utils.make_trivial_tiled_mma(
            BF16,
            BF16,
            OperandMajorMode.K,
            OperandMajorMode.K,
            F32,
            tcgen05.CtaGroup.ONE,
            (128, BN),
            tcgen05.OperandSource.TMEM,
        )
    else:
        tiled_mma = sm100_utils.make_trivial_tiled_mma(
            BF16, BF16, OperandMajorMode.K, OperandMajorMode.K, F32, tcgen05.CtaGroup.ONE, (128, BN)
        )
    tiled_down = sm100_utils.make_trivial_tiled_mma(
        BF16, BF16, OperandMajorMode.K, OperandMajorMode.K, F32, tcgen05.CtaGroup.ONE, (128, 3 * BN)
    )
    uH_layout = sm100_utils.make_smem_layout_b(tiled_down, (128, 3 * BN, KW), BF16, 2)
    sH_layout = sm100_utils.make_smem_layout(OperandMajorMode.K, (BN, KW), BF16, 6)
    uW_layout = sm100_utils.make_smem_layout_a(tiled_mma, (128, BN, KW), BF16, SW)
    aT_layout = sm100_utils.make_smem_layout_a(tiled_mma, (128, BN, KW), BF16, 1)
    uW_one = cute.slice_(uW_layout, (None, None, None, 0))
    uB_layout = sm100_utils.make_smem_layout_b(tiled_mma, (128, BN, KA), BF16, SB)
    sB_layout = sm100_utils.make_smem_layout(OperandMajorMode.K, (BN, KA), BF16, SB)
    fA_layout = _f32_layout(BN, SF)
    fP_layout = _f32_pair_layout(BN, SF)
    mA_pair = cute.make_tensor(
        mA.iterator,
        cute.make_layout((mA.shape[0], KA, mA.shape[1] // KA), stride=(mA.stride[0], 1, KA)),
    )
    op = cpasync.CopyBulkTensorTileG2SOp()
    tma_a, mTA = cpasync.make_tiled_tma_atom(op, mA_pair, _f32_layout(BN, 2), (BN, KA, 2))
    tma_w, mTW = cute.nvgpu.make_tiled_tma_atom_A(op, mW, uW_one, (128, BN, KW), tiled_mma)
    tma_d, mTD = cute.nvgpu.make_tiled_tma_atom_A(op, mD, uW_one, (128, BN, KW), tiled_mma)
    EPI = 16 if (BN // 2) % 16 == 0 else (8 if (BN // 2) % 8 == 0 else 4)
    NACC = min(8, (512 - (64 * GC if TW else 0)) // (2 * BN))
    split_t = min(BN, 32 * NCW) * _v8_tk(BN)
    M = mA.shape[0]
    N = mW.shape[0]
    grid = ((M + BN - 1) // BN, N // 256, SC)
    kern = chain_kernel(
        tiled_mma,
        tiled_down,
        tma_a,
        mTA,
        tma_w,
        mTW,
        tma_d,
        mTD,
        mP,
        mSave,
        fA_layout,
        fP_layout,
        sB_layout,
        uB_layout,
        uW_layout,
        aT_layout,
        sH_layout,
        uH_layout,
        _v8(F32, BN),
        _v8(BF16, BN),
        nu,
        NDT,
        Mrow,
        BN,
        SW,
        SF,
        SB,
        F_ST,
        B_ST,
        H_OFF,
        REGION,
        EPI,
        split_t,
        NACC,
        PDL,
        SAVE,
        SC,
        TW,
        K64,
    )
    if cutlass.const_expr(SC == 1):
        kern.launch(grid=grid, block=(NTHR, 1, 1), stream=stream, min_blocks_per_mp=1, use_pdl=PDL)
    else:
        kern.launch(
            grid=grid,
            block=(NTHR, 1, 1),
            cluster=(1, 1, SC),
            stream=stream,
            min_blocks_per_mp=1,
            use_pdl=PDL,
        )


@cute.kernel
def reduce_kernel(
    mP: cute.Tensor,
    mY: cute.Tensor,
    md2: I32,
    Mrow: I32,
    Drow: I32,
    Mpad: cutlass.Constexpr,
    NB: cutlass.Constexpr,
    PDL: cutlass.Constexpr,
):
    """Reduce one native m4-by-d32 block per CTA, one scalar per thread."""
    CH = NB // RG
    tid, _, _ = cute.arch.thread_idx()
    bm4, bd32, _ = cute.arch.block_idx()
    mh = tid & 3
    dl = tid >> 2
    m4span = Mpad // 4
    i1 = I32(((bd32 * m4span + bm4) * 32 + dl) * 4 + mh)
    if cutlass.const_expr(PDL):
        cute.arch.griddepcontrol_wait()
    acc = cute.make_rmem_tensor(cute.make_layout(2), F32)
    buf = cute.make_rmem_tensor(cute.make_layout((1, 4), stride=(1, 1)), F32)
    for half in cutlass.range_constexpr(2):
        for b0 in cutlass.range_constexpr(0, CH, 4):
            for q in cutlass.range_constexpr(4):
                if cutlass.const_expr(b0 + q < CH):
                    cute.autovec_copy(
                        cute.local_tile(mP[half * CH + b0 + q, None], (1,), (i1,)), buf[None, q]
                    )
            for q in cutlass.range_constexpr(4):
                if cutlass.const_expr(b0 + q < CH):
                    if cutlass.const_expr(b0 == 0 and q == 0):
                        acc[half] = buf[0, q]
                    else:
                        acc[half] = acc[half] + buf[0, q]
    acc[0] = acc[0] + acc[1]
    d = I32(bd32 * 32 + dl)
    m0 = I32(bm4 * 4 + mh)
    gp = cute.make_ptr(
        F32, mY.iterator.toint() + (cutlass.Int64(m0) * Drow + d) * 4, mY.memspace, assumed_align=4
    )
    cute.make_tensor(gp, cute.make_layout(1))[0] = acc[0]


@cute.jit
def reduce_host(
    mP: cute.Tensor,
    mY: cute.Tensor,
    md2: I32,
    Mrow: I32,
    Drow: I32,
    Mpad: cutlass.Constexpr,
    stream,
    NB: cutlass.Constexpr,
    PDL: cutlass.Constexpr,
):
    reduce_kernel(mP, mY, md2, Mrow, Drow, Mpad, NB, PDL).launch(
        grid=(Mpad // 4, Drow // 32, 1), block=(RT, 1, 1), stream=stream, use_pdl=PDL
    )


@cute.kernel
def reduce_kernel_scalar(
    mP: cute.Tensor,
    mY: cute.Tensor,
    md1: I32,
    Mrow: I32,
    Drow: I32,
    Mpad: cutlass.Constexpr,
    NB: cutlass.Constexpr,
    PDL: cutlass.Constexpr,
):
    """Fixed-order scalar reducer for exact M64 routes with NB below 64."""
    CH = NB // RG
    tid, _, _ = cute.arch.thread_idx()
    bid, _, _ = cute.arch.block_idx()
    g = bid * RT + tid
    i1 = g // RG
    j = g % RG
    if cutlass.const_expr(PDL):
        cute.arch.griddepcontrol_wait()
    acc = cute.make_rmem_tensor(cute.make_layout(1), F32)
    buf = cute.make_rmem_tensor(cute.make_layout((1, CH), stride=(1, 1)), F32)
    for b in cutlass.range_constexpr(CH):
        bi = j * CH + b
        cute.autovec_copy(cute.local_tile(mP[bi, None], (1,), (i1,)), buf[None, b])
    for b in cutlass.range_constexpr(CH):
        if cutlass.const_expr(b == 0):
            acc[0] = buf[0, 0]
        else:
            acc[0] = acc[0] + buf[0, b]
    for sh in cutlass.range_constexpr(RGL):
        acc[0] = acc[0] + cute.arch.shuffle_sync_bfly(acc[0], offset=1 << sh)
    if j == 0:
        i4 = i1 >> 2
        mh = i1 & 3
        row4 = U32(i4) >> 5
        m4 = U32(Mpad // 4)
        d32 = row4 // m4
        mrem = row4 - d32 * m4
        d = I32(d32 * U32(32) + (U32(i4) & U32(31)))
        m0 = I32(mrem * U32(4) + U32(mh))
        gp = cute.make_ptr(
            F32,
            mY.iterator.toint() + (cutlass.Int64(m0) * Drow + d) * 4,
            mY.memspace,
            assumed_align=4,
        )
        cute.make_tensor(gp, cute.make_layout(1))[0] = acc[0]


@cute.jit
def reduce_host_scalar(
    mP: cute.Tensor,
    mY: cute.Tensor,
    md1: I32,
    Mrow: I32,
    Drow: I32,
    Mpad: cutlass.Constexpr,
    stream,
    NB: cutlass.Constexpr,
    PDL: cutlass.Constexpr,
):
    reduce_kernel_scalar(mP, mY, md1, Mrow, Drow, Mpad, NB, PDL).launch(
        grid=((md1 * RG + RT - 1) // RT, 1, 1), block=(RT, 1, 1), stream=stream, use_pdl=PDL
    )


@cute.kernel
def reduce_kernel_scalar_wide(
    mP: cute.Tensor,
    mY: cute.Tensor,
    md1: I32,
    Mrow: I32,
    Drow: I32,
    Mpad: cutlass.Constexpr,
    NB: cutlass.Constexpr,
    PDL: cutlass.Constexpr,
):
    """Fixed-order scalar reducer used only by the Mpad=64 fused classes."""
    CH = (NB + RG - 1) // RG
    tid, _, _ = cute.arch.thread_idx()
    bid, _, _ = cute.arch.block_idx()
    g = bid * RT + tid
    i1 = g // RG
    j = g % RG
    if cutlass.const_expr(PDL):
        cute.arch.griddepcontrol_wait()
    acc = cute.make_rmem_tensor(cute.make_layout(1), F32)
    acc.fill(0.0)
    buf = cute.make_rmem_tensor(cute.make_layout((1, CH), stride=(1, 1)), F32)
    i1c = i1
    if i1c > md1 - 1:
        i1c = md1 - 1
    for b in cutlass.range_constexpr(CH):
        bi = j * CH + b
        if bi < NB:
            cute.autovec_copy(cute.local_tile(mP[bi, None], (1,), (i1c,)), buf[None, b])
    for b in cutlass.range_constexpr(CH):
        if j * CH + b < NB:
            if cutlass.const_expr(b == 0):
                acc[0] = buf[0, 0]
            else:
                acc[0] = acc[0] + buf[0, b]
    for sh in cutlass.range_constexpr(RGL):
        acc[0] = acc[0] + cute.arch.shuffle_sync_bfly(acc[0], offset=1 << sh)
    if i1 < md1:
        if j == 0:
            i4 = i1 >> 2
            mh = i1 & 3
            row4 = U32(i4) >> 5
            m4 = U32(Mpad // 4)
            d32 = row4 // m4
            mrem = row4 - d32 * m4
            d = I32(d32 * U32(32) + (U32(i4) & U32(31)))
            m0 = I32(mrem * U32(4) + U32(mh))
            if m0 < Mrow:
                gp = cute.make_ptr(
                    F32,
                    mY.iterator.toint() + (cutlass.Int64(m0) * Drow + d) * 4,
                    mY.memspace,
                    assumed_align=4,
                )
                cute.make_tensor(gp, cute.make_layout(1))[0] = acc[0]


@cute.jit
def reduce_host_scalar_wide(
    mP: cute.Tensor,
    mY: cute.Tensor,
    md1: I32,
    Mrow: I32,
    Drow: I32,
    Mpad: cutlass.Constexpr,
    stream,
    NB: cutlass.Constexpr,
    PDL: cutlass.Constexpr,
):
    reduce_kernel_scalar_wide(mP, mY, md1, Mrow, Drow, Mpad, NB, PDL).launch(
        grid=((md1 * RG + RT - 1) // RT, 1, 1), block=(RT, 1, 1), stream=stream, use_pdl=PDL
    )


_CACHE = {}


def _compile_chain(BN, SC, PDL, SAVE, TW, K64, D, MP):
    m = cute.sym_int64(symbol="M")
    k = D
    n = cute.sym_int64(divisibility=256, symbol="N")
    i = cute.sym_int64(divisibility=128, symbol="I")
    ns = cute.sym_int64(divisibility=128, symbol="NS")
    r = cute.sym_int64(symbol="R")
    ldw = cute.sym_int64(divisibility=128)
    ldd = cute.sym_int64(divisibility=128)
    lda = cute.sym_int64(divisibility=128)
    ldp = cute.sym_int64(divisibility=16)
    lds = cute.sym_int64(divisibility=128)
    fa = make_fake_tensor(F32, (m, k), stride=(lda, 1), assumed_align=16)
    fw = make_fake_tensor(BF16, (n, k), stride=(ldw, 1), assumed_align=16)
    fd = make_fake_tensor(BF16, (k, i), stride=(ldd, 1), assumed_align=16)
    mp = MP
    fp = make_fake_tensor(F32, (r, mp), stride=(ldp, 1), assumed_align=16)
    fs = make_fake_tensor(F32, (m, ns), stride=(lds, 1), assumed_align=16)
    stream = make_fake_stream(use_tvm_ffi_env_stream=True)
    return cute.compile(
        chain_host,
        fa,
        fw,
        fd,
        fp,
        fs,
        D // KW,
        D // 128,
        I32(1),
        stream,
        BN,
        SC,
        PDL,
        SAVE,
        TW,
        K64,
        options="--enable-tvm-ffi",
    )


def _compile_reduce(NB, PDL, MP, D):
    q = cute.sym_int64(divisibility=4, symbol="MD")
    fp = make_fake_tensor(F32, (NB, MP * D), stride=(MP * D, 1), assumed_align=16)
    fy = make_fake_tensor(F32, (q,), stride=(1,), assumed_align=16)
    stream = make_fake_stream(use_tvm_ffi_env_stream=True)
    if MP == 64:
        host = reduce_host_scalar if NB < 64 and NB % RG == 0 else reduce_host_scalar_wide
        return cute.compile(
            host, fp, fy, I32(1), I32(1), I32(1), MP, stream, NB, PDL, options="--enable-tvm-ffi"
        )
    if NB % RG:
        raise BundleUnsupported(
            f"mlp chain reduce: NB = {NB} partial blocks must be a multiple of {RG}",
            "small_m_x3_mlp_chain_odd_nb",
        )
    host = reduce_host
    return cute.compile(
        host, fp, fy, I32(1), I32(1), I32(1), MP, stream, NB, PDL, options="--enable-tvm-ffi"
    )


def plan(m, d, i, cfg):
    """(BN, SC) of a shape when the fused chain fits it (else None): D splits into SC uneven contiguous ranges of at most NTMAX whole 128-row W_d tiles (their accumulators cycle through the freed partial slots of TMEM), the cluster's row split covers the tile, and P stays inside int32 indexing."""
    BN, SC = cfg
    if (
        d % 128
        or (d // 128 + SC - 1) // SC > NTMAX
        or d // 128 < SC
        or BN not in (16, 24, 32, 48, 64)
    ):
        return None
    nu = d // KW
    if SC > 1 and nu < 2 * SC:
        return None
    if (SC - 1) * ((BN + SC - 1) // SC) >= BN:
        return None
    mp = ((m + BN - 1) // BN) * BN
    if (i // 128) * mp * d >= 1 << 31 or m * d >= 1 << 31:
        return None
    if m != 64 and (i // 128) % RG:
        return None
    return BN, SC


def run(a, w_gu, w_d, y, pdl, save, cfg):
    """y = down(swiglu(gate_up(a))) through the fused chain launch and the fixed-order reduce launch; ``save`` (M, 2 I) receives the gate / up accumulator."""
    BN, SC = cfg
    M, D = a.shape
    N = w_gu.shape[0]
    ihalf = N // 2
    NB = ihalf // 128
    dev = a.device
    pdl = bool(pdl)
    SAVE = save is not None
    if save is None:
        save = y
    TW = _tmem_weight(BN, 2)
    K64 = BN <= 64 and min(8, (512 - (64 * GC if TW else 0)) // (2 * BN)) >= 2
    MP = M
    key = (BN, SC, pdl, SAVE, TW, K64, D, MP, dev.index)
    fn = _CACHE.get(key)
    if fn is None:
        fn = _CACHE[key] = _compile_chain(BN, SC, pdl, SAVE, TW, K64, D, MP)
    rkey = ("r", NB, pdl, MP, D, dev.index)
    rfn = _CACHE.get(rkey)
    if rfn is None:
        rfn = _CACHE[rkey] = _compile_reduce(NB, pdl, MP, D)
    p = torch.empty((NB * D, MP), dtype=torch.float32, device=dev)
    fn(a, w_gu, w_d, p, save, M)
    rfn(p.view(NB, MP * D), y.view(-1), MP * D if MP == 64 else MP * D // 2, M, D)
