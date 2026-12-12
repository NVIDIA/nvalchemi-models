# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""One-grid UMA-S Conv1 dX with paired BF16x6 HMMA and a two-stage weight ring.

A CuTe repack makes the three BF16 weight planes K32-contiguous; one compute
grid then schedules complex m1, real m0, and complex m2 tiles together.
Four warps own a 64-by-128 tile with 48 KiB of shared memory. Vector FP32
loads, packed-pair decomposition, and interleaved HMMA/cp.async work retain
the six-product order. Complex 3M parks T0 in the caller's output storage,
then produces imaginary T0-T1 and real T0+T2 without another edgewise arena.

This module is imported only after the public SM80 runtime has validated its
device, geometry, packed weights, and row descriptors.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass
from typing import Any, Literal

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import BFloat16, Float32, Int32, Int64, Uint32
from cutlass._mlir.dialects import llvm
from cutlass.cute.runtime import make_fake_stream, make_fake_tensor
from cutlass.cutlass_dsl import T, dsl_user_op
from cutlass.experimental import primitives as prims

from nvalchemi_models._kernels.fastf32._compilation import compile_kernel

BN = 128
BLOCKS_PER_ROUTE = 60
WBLOCK_BYTES = 128 * 128 * 2  # one packed [128 n][128 k] bf16 weight block
COMP_BYTES = BN * 64  # one bf16 [128 n][32 k] plane per stage
STAGE_BYTES = 3 * COMP_BYTES  # 24 KiB
NQ = BN // 16  # n16 groups (one ldmatrix.x4 per component)
NT8 = BN // 8  # n8 tiles per warp row block
QG = 2  # n16 groups per HMMA batch


# Four warps own 64 rows; all routes use a two-stage ring at three CTAs/SM.
CFG_ROUTED = 1


def _cfg_nw(cfg):
    return 4


def _cfg_stages(cfg):
    return 2


def _cfg_min_blocks(cfg):
    return 3


def _cfg_bm(cfg):
    return 16 * _cfg_nw(cfg)


def _cfg_threads(cfg):
    return 32 * _cfg_nw(cfg)


def _smem_bytes(cfg):
    return _cfg_stages(cfg) * STAGE_BYTES


# ---------------------------------------------------------------------------
# Per-output static configuration
#   kind 0: dm0 = raw0 (K=640) @ W  -> N=768      (real path, 1 term)
#   kind 1: dm1 = complex(raw1, K=512) -> N=1024  (Gaussian 3M, 3 terms)
#   kind 2: dm2 = complex(raw2, K=256) -> N=512   (Gaussian 3M, 3 terms)
#   (KA, KOUT, NTERMS, S, D, WBASE, WT, WS)
#   KA: A row pitch, KOUT: output row pitch, S: source (K) blocks per term,
#   D: destination (N) blocks = tiles per record,
#   weight block index = route*60 + WBASE + term*WT + s*WS + d
# ---------------------------------------------------------------------------
def _kind_cfg(kind):
    if kind == 0:
        return (640, 768, 1, 5, 6, 0, 0, 6)
    if kind == 1:
        return (512, 1024, 3, 2, 4, 30, 8, 4)
    return (256, 512, 3, 1, 2, 54, 2, 2)


# ---------------------------------------------------------------------------
# Native SM80 instruction helpers
# ---------------------------------------------------------------------------


def _load_float4(addr):
    # Native vector load avoids the register spills from invariant CopyG2R.
    ptr = cute.make_ptr(Float32, addr, cute.AddressSpace.gmem, assumed_align=16)
    values = prims.load_ext(ptr.llvm_ptr, dtype=Float32, count=4, cache_modifier="cg")
    return values[0], values[1], values[2], values[3]


def _load_readonly_u32(addr):
    ptr = cute.make_ptr(Uint32, addr, cute.AddressSpace.gmem, assumed_align=4)
    copy_layout = cute.make_layout(((1, 1), 1))
    values = cute.make_rmem_tensor((1,), Uint32)
    atom = cute.make_copy_atom(cute.nvgpu.CopyG2ROp(), Uint32, num_bits_per_copy=32, invariant=True)
    cute.copy(
        atom,
        cute.make_tensor(ptr, copy_layout),
        cute.make_tensor(values.iterator, copy_layout),
    )
    return values[0]


def _store_uint4(addr, v0, v1, v2, v3):
    ptr = cute.make_ptr(Uint32, addr, cute.AddressSpace.gmem, assumed_align=16)
    values = cute.make_rmem_tensor((4,), Uint32)
    for i, value in enumerate((v0, v1, v2, v3)):
        values[i] = value
    prims.store_ext(values.load().ir_value(), ptr.llvm_ptr)


def _load_float2(addr):
    ptr = cute.make_ptr(Float32, addr, cute.AddressSpace.gmem, assumed_align=8)
    values = prims.load_ext(ptr.llvm_ptr, dtype=Float32, count=2)
    return values[0], values[1]


def _store_float2(addr, v0, v1):
    ptr = cute.make_ptr(Float32, addr, cute.AddressSpace.gmem, assumed_align=8)
    values = cute.make_rmem_tensor((2,), Float32)
    values[0], values[1] = v0, v1
    prims.store_ext(values.load().ir_value(), ptr.llvm_ptr)


def _copy_async_16(smem_addr, gmem_addr):
    dst = cute.make_ptr(Uint32, smem_addr, cute.AddressSpace.smem, assumed_align=16)
    src = cute.make_ptr(Uint32, gmem_addr, cute.AddressSpace.gmem, assumed_align=16)
    prims.cp_async_shared_global(dst.llvm_ptr, src.llvm_ptr, 16, "cg")


def _load_matrix_x4(smem_addr):
    ptr = cute.make_ptr(Uint32, smem_addr, cute.AddressSpace.smem, assumed_align=16)
    values = prims.ldmatrix(ptr.llvm_ptr, 4, "row")
    return tuple(Uint32(values[i]) for i in range(4))


@dsl_user_op
def _mma_bf16(a, b, c, *, loc=None, ip=None):
    """D = A(16x16 bf16) * B(16x8 bf16) + C (fp32): one HMMA m16n8k16."""
    result = prims.mma_sync(
        llvm.StructType.get_literal([T.f32()] * 4),
        (16, 8, 16),
        "row",
        "col",
        [Uint32(v).ir_value(loc=loc, ip=ip) for v in a],
        [Uint32(v).ir_value(loc=loc, ip=ip) for v in b],
        [Float32(v).ir_value(loc=loc, ip=ip) for v in c],
        multiplicand_a_ptx_type="bf16",
        multiplicand_b_ptx_type="bf16",
        loc=loc,
        ip=ip,
    )
    return tuple(Float32(llvm.extractvalue(T.f32(), result, [i], loc=loc, ip=ip)) for i in range(4))


def _split_bf16x3(x, y):
    """Paired RNE BF16x3 split of two fp32 values (x -> low half, y -> high half).

    p0 = bf16(v); r1 = v - p0; p1 = bf16(r1); p2 = bf16(r1 - p1)  (RNE, exact residuals)
    Returns the three packed bf16x2 words (p0, p1, p2).
    """
    values = cute.make_rmem_tensor((2,), Float32)
    values[0], values[1] = x, y
    words = []
    for component in range(3):
        converted = prims.dialect.convert_f32x2_to_bf16x2(
            T.vector(2, BFloat16.mlir_type),
            values[1],
            values[0],
            rnd=prims.dialect.FPRoundingMode.RN,
        )
        packed = Uint32(llvm.bitcast(T.i32(), converted))
        words.append(packed)
        if component < 2:
            values[0] = values[0] - (packed << Uint32(16)).bitcast(Float32)
            values[1] = values[1] - (packed & Uint32(0xFFFF0000)).bitcast(Float32)
    return tuple(words)


# ---------------------------------------------------------------------------
# Device-side helpers (plain Python: unrolled at trace time)
# ---------------------------------------------------------------------------
PRODUCT_ORDER = ((2, 0), (1, 1), (0, 2), (1, 0), (0, 1), (0, 0))


def _issue_stage(t, j, buf, WT, WS, wbase, sdst0, w_ptr, NW, comps=(0, 1, 2)):
    """cp.async weight planes of step j in static term t into ring slot buf.

    Each warp-instruction covers 8*NW rows x 64 bytes; RG row groups per plane.  The three
    planes are issued one at a time between consecutive HMMA batches so the copy requests
    are spread over the step instead of leaving in one burst."""
    RG = 16 // NW
    s = j >> 2
    kk = j & 3
    widx = wbase + t * WT + s * WS
    # repacked plane: block widx, K32 slice kk is one contiguous 8 KiB [n][k32] tile
    goff = ((widx << 2) + kk).to(Int64) * COMP_BYTES
    sdst = sdst0 + buf * STAGE_BYTES
    for comp in comps:
        for rg in range(RG):
            _copy_async_16(
                sdst + (comp * COMP_BYTES + rg * (NW * 8 * 64)),
                w_ptr[comp] + goff + (rg * (NW * 8 * 64)),
            )


def _load_A(kind, t, col, imag_a, aptr0, aptr1, rawA):
    """Prefetch this thread's A fragment (one m16 tile x K16) at column `col` (elements)."""
    boff = (col * 4).to(Int64)
    src_off = imag_a if kind != 0 and t == 2 else 0
    for sel in range(2):
        base = aptr1 if sel == 1 else aptr0
        v0, v1, v2, v3 = _load_float4(base + boff + (src_off * 4))
        rawA[2 * sel] = v0
        rawA[2 * sel + 1] = v1
        rawA[4 + 2 * sel] = v2
        rawA[4 + 2 * sel + 1] = v3
    if kind != 0 and t == 0:
        for sel in range(2):
            base = aptr1 if sel == 1 else aptr0
            v0, v1, v2, v3 = _load_float4(base + boff + (imag_a * 4))
            rawA[2 * sel] = rawA[2 * sel] + v0
            rawA[2 * sel + 1] = rawA[2 * sel + 1] + v1
            rawA[4 + 2 * sel] = rawA[4 + 2 * sel] + v2
            rawA[4 + 2 * sel + 1] = rawA[4 + 2 * sel + 1] + v3


def _convert_A(kind, t, rawA, afr, pairs=(0, 1, 2, 3)):
    """Split the prefetched fp32 A fragment into three packed bf16 fragments.

    afr[comp*4 + p] receives packed component `comp` of fragment register p.
    """
    for p in pairs:
        i = p * 2
        x = rawA[i]
        y = rawA[i + 1]
        p0, p1, p2 = _split_bf16x3(x, y)
        afr[0 * 4 + p] = p0
        afr[1 * 4 + p] = p1
        afr[2 * 4 + p] = p2


def _ldsm_group(sbase, lo, comp, q):
    """ldmatrix.x4 of plane `comp`, n16 group `q`: B fragments (lo, hi) of its two n8 tiles."""
    r = _load_matrix_x4(sbase + (comp * COMP_BYTES + q * 1024) + lo)
    return [[r[0], r[1]], [r[2], r[3]]]


def _load_B(sbase, lo, q0, QGb, comps=(0, 1, 2)):
    """B fragments for n16 groups [q0, q0+QGb): B[i][comp] for n8 tile i of the batch."""
    B = [[None, None, None] for _ in range(2 * QGb)]
    for q in range(q0, q0 + QGb):
        for comp in comps:
            frs = _ldsm_group(sbase, lo, comp, q)
            for sub in range(2):
                B[2 * (q - q0) + sub][comp] = frs[sub]
    return B


def _compute_batch(sbase, lo, afr, acc, q0, QGb, B, nxt_q0, short_sums=False, second_half=None):
    """Reuse one HMMA body; optional second half extends a short subtotal to K32.

    For m0, lo0 and lo1 feed the same zero-seeded batch before one RN fold.
    Only the last half preloads the following batch's lo0 B fragments.
    Default one-half calls retain the existing complex-path operation order.
    """
    ntile = 2 * QGb
    cacc = []
    if short_sums:
        partial = cute.make_rmem_tensor((ntile * 4,), Float32)
        for e in range(ntile * 4):
            partial[e] = Float32(0.0)
    for i in range(ntile):
        base = (2 * q0 + i) * 4
        if short_sums:
            cacc.append([partial[4 * i + e] for e in range(4)])
        else:
            cacc.append([acc[base], acc[base + 1], acc[base + 2], acc[base + 3]])
    nxt = None
    if nxt_q0 is not None:
        nxt = [[None, None, None] for _ in range(ntile)]
    halves = 2 if second_half is not None else 1
    for half in range(halves):
        current_a = afr if half == 0 else second_half[0]
        A = [[current_a[comp * 4 + p] for p in range(4)] for comp in range(3)]
        if half == 1:
            B = _load_B(sbase, second_half[1], q0, QGb)
        for ai, bi in PRODUCT_ORDER:
            for i in range(ntile):
                cacc[i] = _mma_bf16(A[ai], B[i][bi], cacc[i])
            if nxt is not None and half == halves - 1 and (ai, bi) in ((0, 2), (0, 1)):
                for q in range(nxt_q0, nxt_q0 + QGb):
                    frs = _ldsm_group(sbase, lo, bi, q)
                    for sub in range(2):
                        nxt[2 * (q - nxt_q0) + sub][bi] = frs[sub]
    for i in range(ntile):
        base = (2 * q0 + i) * 4
        for e in range(4):
            if short_sums:
                acc[base + e] = cute.math.add(
                    acc[base + e],
                    cacc[i][e],
                    rounding=cute.math.RoundingMode.NEAREST_EVEN,
                    ftz=False,
                )
            else:
                acc[base + e] = cacc[i][e]
    return nxt


def _compute_groups(
    sbase, lo, afr, acc, q_begin, q_end, QGb, B=None, short_sums=False, second_half=None
):
    """n16 groups [q_begin, q_end) of this warp for one K16 half, in batches of QGb groups,
    with ldmatrix lookahead of the next batch's fragments inside each batch.  `B` may carry
    the fragments of the first batch (already loaded by the previous call); returns the
    fragments of the batch that follows q_end (None at the end of the K16 half)."""
    for q0 in range(q_begin, q_end, QGb):
        if B is None:
            B = _load_B(sbase, lo, q0, QGb)
        elif B[0][0] is None:
            B0 = _load_B(sbase, lo, q0, QGb, comps=(0,))
            for i in range(2 * QGb):
                B[i][0] = B0[i][0]
        nxt_q0 = q0 + QGb if (q0 + QGb) < NQ else None
        B = _compute_batch(sbase, lo, afr, acc, q0, QGb, B, nxt_q0, short_sums, second_half)
    return B


def _qg_of(kind, t):
    """Two n16 groups per batch give four independent HMMA accumulator chains."""
    # One N16 batch offsets the extra short-sum registers in real m0.
    return 1 if kind == 0 else QG


def _k16_col(j, kh):
    """A column base (elements) of K16 half `kh` of K32 step `j` within a term."""
    return j * 32 + kh * 16


# ---------------------------------------------------------------------------
# Device kernel
# ---------------------------------------------------------------------------
@cute.jit
def _conv1_dx_tile(
    mA: cute.Tensor,
    mW0: cute.Tensor,
    mWS: cute.Tensor,
    mRT: cute.Tensor,
    mOut: cute.Tensor,
    rows: Int32,
    routes_one: Int32,
    total_blocks: Int32,
    bid: Int32,
    kind: cutlass.Constexpr[int],
    cfg: cutlass.Constexpr[int],
):
    """One BM x 128 output tile of output `kind` (tile index bid within that output)."""
    KA, KOUT, NTERMS, S, D, WBASE, WT, WS = _kind_cfg(kind)
    NW = _cfg_nw(cfg)
    BM = _cfg_bm(cfg)
    STAGES = _cfg_stages(cfg)
    S4 = S * 4  # K32 steps per term
    NSTEPS = NTERMS * S4  # total K32 steps per tile
    NACC = NT8 * 4
    NRAW = 8
    IMAG_A = S * 128  # column offset of the imaginary A half
    IMAG_OUT = D * 128  # column offset of the imaginary output half

    tidx = cute.arch.thread_idx()[0]
    warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
    lane = cute.arch.lane_idx()
    g = lane >> 2
    c = lane & 3

    rec = bid // D
    d = bid - rec * D

    row_begin = Int32(0)
    valid = Int32(0)
    route = Int32(0)
    if routes_one != 0:
        row_begin = rec * BM
        rem_rows = rows - row_begin
        valid = BM if rem_rows > BM else rem_rows
    else:
        row_begin = mRT[rec, 0]
        valid = mRT[rec, 1]
        route = mRT[rec, 2]

    if valid > 0:
        wbase = route * BLOCKS_PER_ROUTE + WBASE + d

        # ---- A (activation) row pointers, clamped so every load is in bounds
        a_base = mA.iterator.toint()
        last = rows - 1
        r0 = row_begin + warp * 16 + g
        r1 = r0 + 8
        r0 = last if r0 > last else r0
        r1 = last if r1 > last else r1
        aptr0 = a_base + r0.to(Int64) * (KA * 4) + (c * 16).to(Int64)
        aptr1 = a_base + r1.to(Int64) * (KA * 4) + (c * 16).to(Int64)

        # ---- weight planes
        ws_base = mWS.iterator.toint()
        w_ptr = [
            mW0.iterator.toint(),
            ws_base,
            ws_base + total_blocks.to(Int64) * WBLOCK_BYTES,
        ]

        # ---- cp.async thread mapping: 8*NW rows x 4 x 16B chunks per instruction
        cp_row = tidx >> 2
        cp_chunk = tidx & 3
        cp_sw = (tidx >> 3) & 3
        cp_dst = cp_row * 64 + ((cp_chunk ^ cp_sw) << 4)
        cp_src = tidx * 16  # repacked source: 2 KiB contiguous per CTA instruction

        smem_base = cute.arch.get_dyn_smem(cutlass.Uint8, alignment=128).toint()
        sdst0 = smem_base + cp_dst
        for comp in cutlass.range_constexpr(3):
            w_ptr[comp] = w_ptr[comp] + cp_src.to(Int64)

        # ---- ldmatrix.x4 lane offsets (bytes) for k-half 0 / 1
        r_in = (lane & 7) + ((lane >> 4) << 3)
        kc = (lane >> 3) & 1
        swl = (lane & 7) >> 1
        lo0 = r_in * 64 + ((kc ^ swl) << 4)
        lo1 = lo0 ^ 32

        acc = cute.make_rmem_tensor((NACC,), Float32)
        rawA = cute.make_rmem_tensor((NRAW,), Float32)
        afr = cute.make_rmem_tensor((12,), Uint32)  # converted A fragment (three bf16x2 planes)
        afr_next = cute.make_rmem_tensor((12,), Uint32)

        # ---- prologue: fill STAGES-1 ring slots; A pipeline: rawA <- K16 (0, 0)
        for st in cutlass.range_constexpr(STAGES - 1):
            if cutlass.const_expr(st < NSTEPS):
                _issue_stage(0, Int32(st), Int32(st), WT, WS, wbase, sdst0, w_ptr, NW)
            cute.arch.cp_async_commit_group()
        _load_A(kind, 0, Int32(0), IMAG_A, aptr0, aptr1, rawA)
        _convert_A(kind, 0, rawA, afr)

        # ---- main loop (terms unrolled statically, K32 steps dynamic)
        # Invariant: afr holds converted K16 (j, 0) of term t.
        for t in cutlass.range_constexpr(NTERMS):
            QGb = _qg_of(kind, t)
            for i in cutlass.range_constexpr(NACC):
                acc[i] = Float32(0.0)
            for j in cutlass.range(S4, unroll=(1 if kind == 0 else 4)):
                cute.arch.cp_async_wait_group(STAGES - 2)
                cute.arch.sync_threads()
                sbase = smem_base + (j % STAGES) * STAGE_BYTES
                jn = j + 1
                # -- K16 half 0: prefetch half 1, HMMAs; refill the ring one weight plane
                #    at a time behind each of the first three HMMA batches
                _load_A(kind, t, _k16_col(j, 1), IMAG_A, aptr0, aptr1, rawA)
                # m0 keeps only one N16 batch's K32 subtotal live (eight FP32 values).
                if cutlass.const_expr(kind == 0):
                    _convert_A(kind, t, rawA, afr_next)
                Bn = _load_B(sbase, lo0, 0, QGb)
                for comp in cutlass.range_constexpr(3):
                    Bn = _compute_groups(
                        sbase,
                        lo0,
                        afr,
                        acc,
                        comp * QGb,
                        (comp + 1) * QGb,
                        QGb,
                        Bn,
                        short_sums=(kind == 0),
                        second_half=(afr_next, lo1) if kind == 0 else None,
                    )
                    if cutlass.const_expr(t + 1 < NTERMS):
                        _issue_stage(
                            t,
                            j + STAGES - 1,
                            (j + STAGES - 1) % STAGES,
                            WT,
                            WS,
                            wbase,
                            sdst0,
                            w_ptr,
                            NW,
                            (comp,),
                        )
                    else:
                        if j + STAGES - 1 < S4:
                            _issue_stage(
                                t,
                                j + STAGES - 1,
                                (j + STAGES - 1) % STAGES,
                                WT,
                                WS,
                                wbase,
                                sdst0,
                                w_ptr,
                                NW,
                                (comp,),
                            )
                    if cutlass.const_expr(kind != 0):
                        _convert_A(kind, t, rawA, afr_next, (comp,))
                cute.arch.cp_async_commit_group()
                if cutlass.const_expr(kind != 0):
                    _convert_A(kind, t, rawA, afr_next, (3,))
                _compute_groups(
                    sbase,
                    lo0,
                    afr,
                    acc,
                    3 * QGb,
                    NQ,
                    QGb,
                    Bn,
                    short_sums=(kind == 0),
                    second_half=(afr_next, lo1) if kind == 0 else None,
                )
                # -- K16 half 1: prefetch and convert next step's half 0 during current HMMAs
                if jn < S4:
                    _load_A(kind, t, _k16_col(jn, 0), IMAG_A, aptr0, aptr1, rawA)
                else:
                    if cutlass.const_expr(t + 1 < NTERMS):
                        _load_A(kind, t + 1, Int32(0), IMAG_A, aptr0, aptr1, rawA)
                if cutlass.const_expr(kind == 0):
                    # Both current halves are complete; overwrite afr only now.
                    _convert_A(kind, t, rawA, afr)
                else:
                    Bn = _load_B(sbase, lo1, 0, QGb)
                    for comp in cutlass.range_constexpr(3):
                        Bn = _compute_groups(
                            sbase,
                            lo1,
                            afr_next,
                            acc,
                            comp * QGb,
                            (comp + 1) * QGb,
                            QGb,
                            Bn,
                            short_sums=(kind == 0),
                        )
                        _convert_A(kind, t, rawA, afr, (comp,))
                    _convert_A(kind, t, rawA, afr, (3,))
                    _compute_groups(
                        sbase,
                        lo1,
                        afr_next,
                        acc,
                        3 * QGb,
                        NQ,
                        QGb,
                        Bn,
                        short_sums=(kind == 0),
                    )

            # ---- epilogue of term t (row-predicated fp32x2 stores)
            o_base = mOut.iterator.toint()
            for rh in cutlass.range_constexpr(2):
                m_local = warp * 16 + rh * 8 + g
                if m_local < valid:
                    orow = row_begin + m_local
                    optr = o_base + orow.to(Int64) * (KOUT * 4) + ((d * 128 + c * 2) * 4).to(Int64)
                    if cutlass.const_expr(NTERMS == 1 or t == 0):
                        for n8 in cutlass.range_constexpr(NT8):
                            i0 = n8 * 4 + rh * 2
                            # real path result, or T0 parked exactly in the real half
                            _store_float2(optr + (n8 * 32), acc[i0], acc[i0 + 1])
                    else:
                        parked = cute.make_rmem_tensor((16,), Float32)
                        for nb in cutlass.range_constexpr(NT8 // 8):
                            for q in cutlass.range_constexpr(8):
                                n8 = nb * 8 + q
                                u0, u1 = _load_float2(optr + n8 * 32)
                                parked[2 * q] = u0
                                parked[2 * q + 1] = u1
                            for q in cutlass.range_constexpr(8):
                                n8 = nb * 8 + q
                                i0 = n8 * 4 + rh * 2
                                u0 = parked[2 * q]
                                u1 = parked[2 * q + 1]
                                if cutlass.const_expr(t == 1):
                                    _store_float2(
                                        optr + IMAG_OUT * 4 + n8 * 32,
                                        u0 - acc[i0],
                                        u1 - acc[i0 + 1],
                                    )
                                else:
                                    _store_float2(optr + n8 * 32, u0 + acc[i0], u1 + acc[i0 + 1])

        cute.arch.cp_async_wait_group(0)


@cute.kernel
def _conv1_dx_kernel(
    mA0: cute.Tensor,
    mA1: cute.Tensor,
    mA2: cute.Tensor,
    mW0: cute.Tensor,
    mWS: cute.Tensor,
    mRT: cute.Tensor,
    mO0: cute.Tensor,
    mO1: cute.Tensor,
    mO2: cute.Tensor,
    rows: Int32,
    routes_one: Int32,
    total_blocks: Int32,
    n_rec: Int32,
    cfg: cutlass.Constexpr[int],
):
    """Single launch over all three outputs, heaviest tiles first: dm1 (24 K32 steps), dm0 (20), dm2 (12)."""
    bid = cute.arch.block_idx()[0]
    n1 = n_rec * _kind_cfg(1)[4]
    n0 = n_rec * _kind_cfg(0)[4]
    if bid < n1:
        _conv1_dx_tile(mA1, mW0, mWS, mRT, mO1, rows, routes_one, total_blocks, bid, 1, cfg)
    elif bid < n1 + n0:
        _conv1_dx_tile(mA0, mW0, mWS, mRT, mO0, rows, routes_one, total_blocks, bid - n1, 0, cfg)
    else:
        _conv1_dx_tile(
            mA2,
            mW0,
            mWS,
            mRT,
            mO2,
            rows,
            routes_one,
            total_blocks,
            bid - n1 - n0,
            2,
            cfg,
        )


# ---------------------------------------------------------------------------
# Weight repack: [block][n 128][k 128] -> [block][kk 4][n 128][k32], with the k order inside
# each K16 group permuted to (0,1,4,5,8,9,12,13 | 2,3,6,7,10,11,14,15).  Every cp.async warp
# instruction of the main kernel then copies 512 contiguous bytes (4 lines instead of 8), and
# ldmatrix hands lane (g, c) the k pairs (4c, 4c+1) and (4c+2, 4c+3) of its n8 row, which is
# exactly what one 16-byte fp32 load of the activation row provides.  Pure data movement.
# ---------------------------------------------------------------------------
REPACK_THREADS = 256


@cute.kernel
def _repack_kernel(
    mSrcB: cute.Tensor,
    mDstB: cute.Tensor,
    mSrcS: cute.Tensor,
    mDstS: cute.Tensor,
    n_big: Int32,
    n_total: Int32,
):
    tidx = cute.arch.thread_idx()[0]
    bid = cute.arch.block_idx()[0]
    q = bid * REPACK_THREADS + tidx
    if q < n_total:
        src = mSrcB.iterator.toint()
        dst = mDstB.iterator.toint()
        if q >= n_big:
            q = q - n_big
            src = mSrcS.iterator.toint()
            dst = mDstS.iterator.toint()
        b = q >> 11  # 2048 16-byte chunks per [128][128] bf16 block
        r = q & 2047
        kk = r >> 9  # K32 slice
        n = (r >> 2) & 127  # output row
        ch = r & 3  # 16-byte chunk within the 64-byte k32 row
        gk = ch >> 1  # K16 group
        half = ch & 1  # 0: k pairs 0,2,4,6  1: k pairs 1,3,5,7 (4-byte units)
        src_w = b * 8192 + n * 64 + kk * 16 + gk * 8 + half
        sp = src + src_w.to(Int64) * 4
        v0 = _load_readonly_u32(sp)
        v1 = _load_readonly_u32(sp + 8)
        v2 = _load_readonly_u32(sp + 16)
        v3 = _load_readonly_u32(sp + 24)
        _store_uint4(dst + q.to(Int64) * 16, v0, v1, v2, v3)


@cute.jit
def _repack_launch(
    mSrcB: cute.Tensor,
    mDstB: cute.Tensor,
    mSrcS: cute.Tensor,
    mDstS: cute.Tensor,
    n_big: Int32,
    n_total: Int32,
    grid_x: Int32,
    stream: cuda.CUstream,
):
    _repack_kernel(mSrcB, mDstB, mSrcS, mDstS, n_big, n_total).launch(
        grid=[grid_x, 1, 1],
        block=[REPACK_THREADS, 1, 1],
        stream=stream,
    )


# ---------------------------------------------------------------------------
# Combined dX launch (the weight repack is a separate launch)
# ---------------------------------------------------------------------------
@cute.jit
def _conv1_dx_launch(
    mA0: cute.Tensor,
    mA1: cute.Tensor,
    mA2: cute.Tensor,
    mW0: cute.Tensor,
    mWS: cute.Tensor,
    mRT: cute.Tensor,
    mO0: cute.Tensor,
    mO1: cute.Tensor,
    mO2: cute.Tensor,
    rows: Int32,
    routes_one: Int32,
    total_blocks: Int32,
    n_rec: Int32,
    grid_x: Int32,
    stream: cuda.CUstream,
    cfg: cutlass.Constexpr[int],
):
    _conv1_dx_kernel(
        mA0,
        mA1,
        mA2,
        mW0,
        mWS,
        mRT,
        mO0,
        mO1,
        mO2,
        rows,
        routes_one,
        total_blocks,
        n_rec,
        cfg,
    ).launch(
        grid=[grid_x, 1, 1],
        block=[_cfg_threads(cfg), 1, 1],
        smem=_smem_bytes(cfg),
        min_blocks_per_mp=_cfg_min_blocks(cfg),
        preferred_smem_carveout=100,
        stream=stream,
    )


@dataclass(frozen=True, slots=True)
class _CompileKey:
    device_index: int
    architecture: tuple[int, int]
    operation: Literal["repack", "dx"]
    layouts: tuple[tuple[torch.dtype, tuple[int, ...], tuple[int, ...]], ...]


_LOCK = threading.RLock()
_CACHE: dict[_CompileKey, Any] = {}
_TILES_PER_RECORD = sum(_kind_cfg(kind)[4] for kind in range(3))


def _compile_key(
    operation: Literal["repack", "dx"],
    tensors: tuple[torch.Tensor, ...],
) -> _CompileKey:
    device_index = tensors[0].device.index
    assert device_index is not None  # noqa: S101 - Validated CUDA tensor has a device index.
    return _CompileKey(
        device_index=device_index,
        architecture=torch.cuda.get_device_capability(device_index),
        operation=operation,
        # The leading row/block dimension is dynamic for MD and routed batches.
        layouts=tuple(
            (tensor.dtype, tuple(tensor.shape[1:]), tuple(tensor.stride())) for tensor in tensors
        ),
    )


def _get_compiled(
    operation: Literal["repack", "dx"],
    tensors: tuple[torch.Tensor, ...],
) -> Any:
    key = _compile_key(operation, tensors)
    with _LOCK:
        cached = _CACHE.get(key)
        if cached is not None:
            return cached
        dtypes = {
            torch.float32: Float32,
            torch.bfloat16: cutlass.BFloat16,
            torch.int32: Int32,
        }
        views = tuple(
            make_fake_tensor(
                dtypes[dtype],
                (cute.sym_int32(), *trailing_shape),
                strides,
                assumed_align=16,
            )
            for dtype, trailing_shape, strides in key.layouts
        )
        stream = make_fake_stream(use_tvm_ffi_env_stream=False)
        if operation == "repack":
            compiled = compile_kernel(
                cute.compile,
                _repack_launch,
                *views,
                Int32(1),
                Int32(1),
                Int32(1),
                stream,
                options="--enable-tvm-ffi",
            )
        else:
            compiled = compile_kernel(
                cute.compile,
                _conv1_dx_launch,
                *views,
                Int32(1),
                Int32(1),
                Int32(1),
                Int32(1),
                Int32(1),
                stream,
                CFG_ROUTED,
                options="--enable-tvm-ffi",
            )
        _CACHE[key] = compiled
        return compiled


@torch.no_grad()
def prepare_backward_weights(
    weight_big: torch.Tensor,
    weight_small: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Prepare the immutable K32 layouts once for a frozen Conv1 plan."""
    with torch.cuda.device(weight_big.device):
        big = torch.empty_like(weight_big)
        small = torch.empty_like(weight_small)
        tensors = (weight_big, big, weight_small, small)
        repack = _get_compiled("repack", tensors)
        stream = cuda.CUstream(torch.cuda.current_stream(weight_big.device).cuda_stream)
        n_big = weight_big.numel() // 8
        n_total = n_big + weight_small.numel() // 8
        repack(*tensors, n_big, n_total, (n_total + REPACK_THREADS - 1) // REPACK_THREADS, stream)
        return big, small


@torch.no_grad()
def run_grouped_dx_out(
    raw0: torch.Tensor,
    raw1: torch.Tensor,
    raw2: torch.Tensor,
    weight_big: torch.Tensor,
    weight_small: torch.Tensor,
    row_tiles: torch.Tensor,
    dm0: torch.Tensor,
    dm1: torch.Tensor,
    dm2: torch.Tensor,
    *,
    route_count: int,
    packed_big: torch.Tensor | None = None,
    packed_small: torch.Tensor | None = None,
) -> None:
    """Run UMA-S dX with plan-owned weights or fresh packs for direct callers."""
    rows = int(raw0.shape[0])
    total_blocks = route_count * BLOCKS_PER_ROUTE
    n_records = (
        (rows + _cfg_bm(CFG_ROUTED) - 1) // _cfg_bm(CFG_ROUTED)
        if route_count == 1
        else int(row_tiles.shape[0])
    )
    with torch.cuda.device(raw0.device):
        # Live direct callers may change weights; only frozen plans supply packs.
        if packed_big is None and packed_small is None:
            repacked_big, repacked_small = prepare_backward_weights(weight_big, weight_small)
        elif packed_big is None or packed_small is None:
            raise ValueError("both native backward weight tensors are required")
        else:
            for packed, source in ((packed_big, weight_big), (packed_small, weight_small)):
                if (
                    packed.device != source.device
                    or packed.dtype != source.dtype
                    or packed.shape != source.shape
                    or not packed.is_contiguous()
                ):
                    raise ValueError("native backward weights must match the prepared SM80 layout")
            repacked_big, repacked_small = packed_big, packed_small
        current_stream = torch.cuda.current_stream(raw0.device)
        repacked_big.record_stream(current_stream)
        repacked_small.record_stream(current_stream)
        tensors = (
            raw0,
            raw1,
            raw2,
            repacked_big,
            repacked_small,
            row_tiles,
            dm0,
            dm1,
            dm2,
        )
        compute = _get_compiled("dx", tensors)
        stream = cuda.CUstream(current_stream.cuda_stream)
        compute(
            *tensors,
            rows,
            int(route_count == 1),
            total_blocks,
            n_records,
            n_records * _TILES_PER_RECORD,
            stream,
        )
