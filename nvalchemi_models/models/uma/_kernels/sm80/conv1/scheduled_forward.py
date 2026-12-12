# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Scheduled UMA-S Conv1 forward using native SM80 BF16x6 HMMA.

A small preparation launch initializes private queue state. Frozen plans repack
weights once; direct calls continue to repack their live input weights.
The persistent GEMM then schedules gate producers before their consumers, with
three cp.async stages and conversion/load work interleaved between HMMA products.
The six BF16 products, Gaussian 3M, fused bias/gates and auxiliary ABI are retained.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass
from typing import Any

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.memory
import torch
from cutlass import BFloat16, Boolean, Float32, Int32, Int64, Uint32
from cutlass._mlir.dialects import arith, llvm
from cutlass.base_dsl.typing import Numeric
from cutlass.cute.runtime import from_dlpack
from cutlass.cutlass_dsl import T, dsl_user_op
from cutlass.experimental import primitives as prims

from nvalchemi_models._kernels.fastf32._compilation import compile_kernel

PATH = 128
PACKED_BLOCKS = 60
BM, BN, BK = 64, 128, 32  # item rows, per-column output width, K per stage
STAGES = 3
WARP_M, WARP_N = 4, 1
THREADS = 32 * WARP_M * WARP_N
COL_THREADS = 32 * WARP_M  # threads per column (one private pipeline each)
NKB = 30  # K128 blocks per stream per item
UNIT_SPLIT = 18  # K128 blocks in the first (producer) work unit of each stream
NSUB = 8  # 16-column subtiles of the 128-wide warp tile
CN = BN // NSUB  # 16
NG = 2  # subtiles per B-fragment group (2*NG independent HMMA chains, double buffered)
W0, W1, W2 = 768, 1024, 512
OUT_W, AUX_W = 1152, 384
LOG2E = 1.4426950408889634

PLANE_BYTES = BN * BK * 2  # 8 KiB: one (128 N x 32 K) bf16 slab
STAGE_BYTES = 3 * PLANE_BYTES  # 24 KiB
COL_BYTES = STAGES * STAGE_BYTES  # 72 KiB
SMEM_BYTES = WARP_N * COL_BYTES  # 72 KiB
BLOCK_BYTES = PATH * PATH * 2  # one packed weight block (bf16)
TAB_FIELDS = 12
FINE_MAX_ITEMS_PER_SM = 8  # grids with <= this many 64-row items per SM use fine consumer units
FLAGS_PER_ITEM = 6  # gate 0/1 ready, k1(j) ready (per stream), real(j) done (per stream)
SYNC_FLAG_BASE = 1  # work counter followed by six ready flags per item
SLAB_BYTES = PATH * BK * 2  # 8 KiB: one K32 slab (128 rows x 64 B) of a re-laid-out weight block


# ------------------------------------------------------------ stream tables
# descriptor fields: wblk, src, col, lda, is_sum, half, is_end, kind,
#                    bias_col, out_col, gate_col, scratch_col
# kinds: 0 gate, 1 scalar, 2 gated raw0 value, 3 k1 -> scratch, 4 real = k1-k2, 5 imag = k1+k3
def _real_seg(o):
    kind = 0 if o < 2 else (1 if o == 2 else 2)
    return [
        (
            o * 6 + kb,
            0,
            kb * PATH,
            W0,
            0,
            0,
            int(kb == 5),
            kind,
            o * PATH,
            max(o - 2, 0) * PATH,
            max(o - 3, 0) * PATH,
            0,
        )
        for kb in range(6)
    ]


def _m1_seg(t, j):
    col0 = 512 if t == 1 else 0
    out_col = (3 + j) * PATH if t == 1 else (5 + j) * PATH
    return [
        (
            30 + t * 8 + j * 4 + kb,
            1,
            col0 + kb * PATH,
            W1,
            int(t == 0),
            512,
            int(kb == 3),
            3 + t,
            0,
            out_col,
            j * PATH,
            (5 + j) * PATH,
        )
        for kb in range(4)
    ]


def _m2_seg(t):
    col0 = 256 if t == 1 else 0
    out_col = 896 if t == 1 else 1024
    return [
        (
            54 + t * 2 + kb,
            2,
            col0 + kb * PATH,
            W2,
            int(t == 0),
            256,
            int(kb == 1),
            3 + t,
            0,
            out_col,
            PATH,
            1024,
        )
        for kb in range(2)
    ]


def _stream_table():
    # Each producer owns its gate and every real/M2 consumer of that gate. No
    # producer waits on another CTA, even if only one CTA can currently reside.
    # Later M1 units depend strictly on earlier claimed units in the work queue.
    s0 = _real_seg(0) + _real_seg(2) + _real_seg(3) + _m1_seg(0, 0) + _m1_seg(1, 0) + _m1_seg(2, 0)
    s1 = (
        _real_seg(1)
        + _real_seg(4)
        + _m2_seg(0)
        + _m2_seg(1)
        + _m2_seg(2)
        + _m1_seg(0, 1)
        + _m1_seg(1, 1)
        + _m1_seg(2, 1)
    )
    assert len(s0) == NKB  # noqa: S101 - Internal static schedule dimensions must agree.
    assert len(s1) == NKB  # noqa: S101 - Internal static schedule dimensions must agree.
    flat = []
    for e in s0 + s1:
        assert len(e) == TAB_FIELDS  # noqa: S101 - Internal static schedule dimensions must agree.
        flat.extend(e)
    return flat


# ------------------------------------------------------------------ helpers
@dsl_user_op
def sel(c, a, b, *, loc=None, ip=None):
    """Branch-free scalar select (arith.select); a/b: Int32 / Int64 / Float32 / Boolean."""
    ty = type(a) if isinstance(a, Numeric) else (type(b) if isinstance(b, Numeric) else Int32)
    av = ty(a).ir_value(loc=loc, ip=ip)
    bv = ty(b).ir_value(loc=loc, ip=ip)
    cv = Boolean(c).ir_value(loc=loc, ip=ip)
    return ty(arith.select(cv, av, bv, loc=loc, ip=ip))


@cute.jit
def imin(a: Int32, b: Int32):
    return a if a < b else b


@dsl_user_op
def ldsm_x4(addr, *, loc=None, ip=None):
    """ldmatrix.sync.aligned.m8n8.x4.shared.b16 from a 32-bit shared address."""
    ptr = cute.make_ptr(Uint32, Int32(addr), cute.AddressSpace.smem, assumed_align=16)
    values = prims.ldmatrix(ptr.llvm_ptr, 4, "row", loc=loc, ip=ip)
    return tuple(Uint32(values[i]) for i in range(4))


@dsl_user_op
def ld_f32x2(addr, *, loc=None, ip=None):
    """64-bit global load of an fp32 pair."""
    ptr = cute.make_ptr(Float32, Int64(addr), cute.AddressSpace.gmem, assumed_align=8)
    values = prims.load_ext(ptr.llvm_ptr, dtype=Float32, count=2, loc=loc, ip=ip)
    return values[0], values[1]


@dsl_user_op
def ld_f32x2_pred(addr, pred, old0, old1, *, loc=None, ip=None):
    """Predicated 8-byte load via native 64-bit masked carriers; inactive bits pass through."""
    ptr = cute.make_ptr(cutlass.Uint64, Int64(addr), cute.AddressSpace.gmem, assumed_align=8)
    previous = cutlass.Vector.from_elements(
        tuple(Float32(value) for value in (old0, old1)), Float32, loc=loc, ip=ip
    ).bitcast(cutlass.Uint64, loc=loc, ip=ip)
    active = Int32(pred) != 0
    mask = cutlass.Vector.from_elements((active,) * 1, Boolean, loc=loc, ip=ip)
    values = (
        ptr.raw_ptr(loc=loc, ip=ip)
        .masked_load(mask, pass_thru=previous, alignment=8, loc=loc, ip=ip)
        .bitcast(Float32, loc=loc, ip=ip)
    )
    return tuple(values[i] for i in range(2))


@dsl_user_op
def ld_f32x4(addr, *, loc=None, ip=None):
    """128-bit global load of four fp32."""
    ptr = cute.make_ptr(Float32, Int64(addr), cute.AddressSpace.gmem, assumed_align=16)
    values = prims.load_ext(ptr.llvm_ptr, dtype=Float32, count=4, loc=loc, ip=ip)
    return tuple(values[i] for i in range(4))


@dsl_user_op
def ld_f32x4_pred(addr, pred, o0, o1, o2, o3, *, loc=None, ip=None):
    """Predicated 16-byte load via native 64-bit masked carriers; inactive bits pass through."""
    ptr = cute.make_ptr(cutlass.Uint64, Int64(addr), cute.AddressSpace.gmem, assumed_align=16)
    previous = cutlass.Vector.from_elements(
        tuple(Float32(value) for value in (o0, o1, o2, o3)), Float32, loc=loc, ip=ip
    ).bitcast(cutlass.Uint64, loc=loc, ip=ip)
    active = Int32(pred) != 0
    mask = cutlass.Vector.from_elements((active,) * 2, Boolean, loc=loc, ip=ip)
    values = (
        ptr.raw_ptr(loc=loc, ip=ip)
        .masked_load(mask, pass_thru=previous, alignment=16, loc=loc, ip=ip)
        .bitcast(Float32, loc=loc, ip=ip)
    )
    return tuple(values[i] for i in range(4))


@dsl_user_op
def ld_b32x4(addr, *, loc=None, ip=None):
    """128-bit global load of four b32 words (weight re-layout)."""
    ptr = cute.make_ptr(Uint32, Int64(addr), cute.AddressSpace.gmem, assumed_align=16)
    values = prims.load_ext(ptr.llvm_ptr, dtype=Uint32, count=4, loc=loc, ip=ip)
    return tuple(values[i] for i in range(4))


@dsl_user_op
def st_b32x4(addr, w0, w1, w2, w3, *, loc=None, ip=None):
    """128-bit global store of four b32 words (weight re-layout)."""
    ptr = cute.make_ptr(Uint32, Int64(addr), cute.AddressSpace.gmem, assumed_align=16)
    values = cute.make_rmem_tensor((4,), Uint32)
    for i, value in enumerate((w0, w1, w2, w3)):
        values[i] = Uint32(value)
    prims.store_ext(values.load().ir_value(loc=loc, ip=ip), ptr.llvm_ptr, loc=loc, ip=ip)


@dsl_user_op
def ld_nc_s32x4(addr, *, loc=None, ip=None):
    """128-bit read-only global load of four int32 (descriptor table)."""
    ptr = cute.make_ptr(Int32, Int64(addr), cute.AddressSpace.gmem, assumed_align=16)
    copy_layout = cute.make_layout(((4, 1), 1))
    values = cute.make_rmem_tensor((4,), Int32)
    atom = cute.make_copy_atom(cute.nvgpu.CopyG2ROp(), Int32, num_bits_per_copy=128, invariant=True)
    cute.copy(
        atom,
        cute.make_tensor(ptr, copy_layout),
        cute.make_tensor(values.iterator, copy_layout),
        loc=loc,
        ip=ip,
    )
    return tuple(values[i] for i in range(4))


@dsl_user_op
def cp_async_16(dst, src, *, loc=None, ip=None):
    """Native 16-byte global-to-shared copy; optional L2 prefetch hint omitted."""
    destination = cute.make_ptr(Uint32, Int32(dst), cute.AddressSpace.smem, assumed_align=16)
    source = cute.make_ptr(Uint32, Int64(src), cute.AddressSpace.gmem, assumed_align=16)
    prims.cp_async_shared_global(destination.llvm_ptr, source.llvm_ptr, 16, "cg", loc=loc, ip=ip)


@dsl_user_op
def cvt_pack_bf16x2(hi, lo, *, loc=None, ip=None):
    """cvt.rn.bf16x2.f32 d, hi, lo  ->  d = {bf16(hi) : bf16(lo)} (RNE)."""
    # cute.arch.cvt_f32x2_bf16x2 adds satfinite in 4.8. Keep the original
    # non-saturating conversion and the PTX high-then-low operand order.
    converted = prims.dialect.convert_f32x2_to_bf16x2(
        T.vector(2, BFloat16.mlir_type),
        Float32(hi),
        Float32(lo),
        rnd=prims.dialect.FPRoundingMode.RN,
        loc=loc,
        ip=ip,
    )
    return Uint32(llvm.bitcast(T.i32(), converted, loc=loc, ip=ip))


@dsl_user_op
def ld_acquire_u32(addr, *, loc=None, ip=None):
    """ld.acquire.gpu.global.b32 of a gate-ready flag."""
    ptr = cute.make_ptr(Int32, Int64(addr), cute.AddressSpace.gmem, assumed_align=4)
    return prims.load_ext(ptr.llvm_ptr, dtype=Int32, order="acquire", scope="gpu", loc=loc, ip=ip)


@dsl_user_op
def st_release_u32(addr, val, *, loc=None, ip=None):
    """st.release.gpu.global.b32 of a gate-ready flag."""
    ptr = cute.make_ptr(Int32, Int64(addr), cute.AddressSpace.gmem, assumed_align=4)
    prims.store_ext(Int32(val), ptr.llvm_ptr, order="release", scope="gpu", loc=loc, ip=ip)


@dsl_user_op
def nanosleep(*, loc=None, ip=None):
    prims.nanosleep(100, loc=loc, ip=ip)


def bf16lo_f32(u):
    # exact bf16 -> fp32 widening of the low half: shift into the high 16 bits
    return (u << 16).bitcast(Float32)


def bf16hi_f32(u):
    # exact bf16 -> fp32 widening of the high half: mask the low 16 bits
    return (u & Uint32(0xFFFF0000)).bitcast(Float32)


def split_pair(x_lo, x_hi):
    """Three RNE BF16 components of an fp32 pair, packed as bf16x2 words.
    p0 = bf16(x); p1 = bf16(x - p0); p2 = bf16(x - p0 - p1); residuals exact in fp32."""
    u0 = cvt_pack_bf16x2(x_hi, x_lo)
    r1_lo = x_lo - bf16lo_f32(u0)
    r1_hi = x_hi - bf16hi_f32(u0)
    u1 = cvt_pack_bf16x2(r1_hi, r1_lo)
    r2_lo = r1_lo - bf16lo_f32(u1)
    r2_hi = r1_hi - bf16hi_f32(u1)
    u2 = cvt_pack_bf16x2(r2_hi, r2_lo)
    return u0, u1, u2


def sum_pair(rA_f, rA2_f, f, i, cur_sum):
    """fp32 A value pair (flat index i, i+1) of the current K128 block.  cur_sum is the
    block's Gaussian (real + imag) flag: statically False -> the real source only,
    statically True -> real + imag (one fp32 rounding, identical to the reference),
    None -> runtime f in {0.0, 1.0} (fma, exact for both values of f)."""
    if cur_sum is False:
        return rA_f[i], rA_f[i + 1]
    if cur_sum is True:
        return rA2_f[i] + rA_f[i], rA2_f[i + 1] + rA_f[i + 1]
    return rA2_f[i] * f + rA_f[i], rA2_f[i + 1] * f + rA_f[i + 1]


def convert_kk(rA_f, rA2_f, f, tA0_u, tA1_u, tA2_u, kk, cur_sum=None):
    """Split the fp32 A staging registers of k16 block kk into the three bf16 fragments.
    x = rA + f * rA2 with f = 1.0 for the (real + imag) Gaussian term and 0.0 otherwise
    (single rounding either way, identical to the reference's fp32 real + imag).
    Fragment element v of block kk lives at flat index 8*kk + v; pair w -> word 4*kk + w."""
    for w in range(4):
        i = 8 * kk + 2 * w
        x_lo, x_hi = sum_pair(rA_f, rA2_f, f, i, cur_sum)
        u0, u1, u2 = split_pair(x_lo, x_hi)
        tA0_u[4 * kk + w] = u0
        tA1_u[4 * kk + w] = u1
        tA2_u[4 * kk + w] = u2


def issue_a_pair(rA_f, rA2_f, q0, q1, qhs, is_sum, kk, w, imag=None):
    """Load one fp32 A fragment pair (this lane's 2 values) of k16 block kk, pair w
    (row half w&1, k half w>>1) for the real source and, predicated on is_sum, the
    imag source at byte offset qhs.  Pair w of block kk lives at flat index 8*kk + 2*w.
    imag: None -> predicated imag load; True -> unconditional; False -> no imag load."""
    i = 8 * kk + 2 * w
    koff = kk * 64 + (w >> 1) * 32
    pr = q1 if (w & 1) else q0
    a, b = ld_f32x2(pr + koff)
    rA_f[i] = a
    rA_f[i + 1] = b
    if imag is False:
        return
    if imag is True:
        a2, b2 = ld_f32x2(pr + qhs + koff)
    else:
        a2, b2 = ld_f32x2_pred(pr + qhs + koff, is_sum, rA2_f[i], rA2_f[i + 1])
    rA2_f[i] = a2
    rA2_f[i + 1] = b2


def issue_a_quad(rA_f, rA2_f, q0, q1, qhs, is_sum, kk, r, imag=None):
    """Load this lane's four fp32 A values of k16 block kk, row half r (rows lane/4 and
    lane/4 + 8) with one 128-bit load: the weights are re-laid out so that lane t owns the
    k16-local elements 4t..4t+3, i.e. fragment pairs (a0 | a2) = words (r | 2 + r) of the
    block.  Flat staging index of pair w is 8*kk + 2*w.  Imag source at byte offset qhs:
    None -> predicated on is_sum; True -> unconditional; False -> no imag load."""
    koff = kk * 64
    pr = q1 if r else q0
    v0, v1, v2, v3 = ld_f32x4(pr + koff)
    i0 = 8 * kk + 2 * r
    i2 = 8 * kk + 4 + 2 * r
    rA_f[i0] = v0
    rA_f[i0 + 1] = v1
    rA_f[i2] = v2
    rA_f[i2 + 1] = v3
    if imag is False:
        return
    if imag is True:
        u0, u1, u2, u3 = ld_f32x4(pr + qhs + koff)
    else:
        # inactive imag values are never used: zero severs their loop-carried dependency
        u0, u1, u2, u3 = ld_f32x4_pred(
            pr + qhs + koff,
            is_sum,
            Float32(0.0),
            Float32(0.0),
            Float32(0.0),
            Float32(0.0),
        )
    rA2_f[i0] = u0
    rA2_f[i0 + 1] = u1
    rA2_f[i2] = u2
    rA2_f[i2 + 1] = u3


def issue_a(rA_f, rA2_f, p0, p1, p0s, p1s, is_sum, kofs):
    """Load the fp32 A fragment of one K32 step (both k16 blocks) -- prologue only."""
    hs = p0s - p0
    for kk in range(2):
        for r in range(2):
            issue_a_quad(rA_f, rA2_f, p0 + kofs, p1 + kofs, hs, is_sum, kk, r)


def issue_b_plane(sts_s, pb, p):
    """cp.async one (128 N x 32 K) plane slab into the ring stage at sts_s (this thread's
    swizzled destination base + stage offset).  Thread t owns rows t/4 + 32*it, 16-byte
    chunk t%4; the per-thread gmem chunk offset is folded into the plane pointer pb."""
    for it in range(4):
        dst = sts_s + Int32(p * PLANE_BYTES + it * 2048)
        src = pb + Int64(it * 2048)
        cp_async_16(dst, src)


def issue_b_pair(sts_s, sb0, sb1, sb2, slot):
    """Two of the twelve cp.async of one ring stage (plane slot//2, row blocks 2*(slot%2)+{0,1})."""
    p = slot // 2
    pb = (sb0, sb1, sb2)[p]
    for it in (2 * (slot % 2), 2 * (slot % 2) + 1):
        dst = sts_s + Int32(p * PLANE_BYTES + it * 2048)
        src = pb + Int64(it * 2048)
        cp_async_16(dst, src)


def issue_b(sts_s, pb0, pb1, pb2, kofs):
    """cp.async one full (128 N x 32 K x 3 planes) ring stage -- prologue only."""
    for p, pb in enumerate((pb0, pb1, pb2)):
        issue_b_plane(sts_s, pb + Int64(kofs), p)


def ldsm_plane(lds_s, tB_u, ni, p, kk):
    """ldmatrix.x4 of plane p, 16-column subtile ni, k16 half kk ([reg + imm] addressing)."""
    r0, r1, r2, r3 = ldsm_x4(lds_s + Int32(p * PLANE_BYTES + ni * CN * BK * 2))
    tB_u[ni][p][4 * kk + 0] = r0
    tB_u[ni][p][4 * kk + 1] = r1
    tB_u[ni][p][4 * kk + 2] = r2
    tB_u[ni][p][4 * kk + 3] = r3


def mma_prod(tiled_mma, tCrB, ap, bp, acc, subs, kk):
    """One product (A plane ap x B plane bp) for the subtiles of a group: NG independent
    16x16 accumulators (2*NG HMMA chains)."""
    for ni in subs:
        c = acc[ni % NG]
        cute.gemm(tiled_mma, c, ap, tCrB[ni][bp][None, None, kk], c)


def ldsm_first_group(lds_s, tB_u):
    """B fragments (3 planes) of group 0 (k16 half 0, subtiles 0..NG-1) from stage lds_s."""
    for p in range(3):
        for ni in range(NG):
            ldsm_plane(lds_s, tB_u, ni, p, 0)


def k32_step(
    tiled_mma,
    tCrB,
    tB_u,
    acc,
    tCrA0,
    tCrA1,
    tCrA2,
    rA_f,
    rA2_f,
    c_f,
    tA0_u,
    tA1_u,
    tA2_u,
    lds_c0,
    lds_c1,
    sts_s,
    sb0,
    sb1,
    sb2,
    pa0,
    pa1,
    npa0,
    npa1,
    hs,
    nhs,
    c_sum,
    n_sum,
    a_in,
    kofs_a,
    cur_sum=None,
):
    """One K32 step, group-major with both K16 halves in two partial C fragments.
    Convert the current half1 before any next-step A loads. Keep the existing
    cp.async ring and next-A callbacks; prefetch the next group's B planes during
    the current six products. Fold each partial once after both halves."""
    NGRP = NSUB // NG
    # Reuse two C fragments for one K32 group, then fold into its totals.
    partial = [cute.make_fragment_like(acc[0], Float32) for _ in range(NG)]
    convert_kk(rA_f, rA2_f, c_f, tA0_u, tA1_u, tA2_u, 1, cur_sum)

    def a_quad(kk, r):
        if a_in is True:
            q0 = pa0 + kofs_a
            q1 = pa1 + kofs_a
            qhs = Int64(hs)
            q_sum = c_sum
            # same-block loads: the block's sum flag is static when specialised
            imag = cur_sum
        else:
            q0 = sel(a_in, pa0, npa0) + kofs_a
            q1 = sel(a_in, pa1, npa1) + kofs_a
            qhs = Int64(sel(a_in, hs, nhs))
            if cur_sum is None:
                q_sum = sel(a_in, c_sum, n_sum)
            else:
                q_sum = sel(a_in, Int32(1 if cur_sum else 0), n_sum)
            imag = None
        issue_a_quad(rA_f, rA2_f, q0, q1, qhs, q_sum, kk, r, imag)

    def extra(gi, slot):
        # groups 0-1: cp.async of stage step+2, 2 per even product slot (12 total), commit last;
        # odd slots of group 0 and slot 1 of group 1: next-step half-0 A loads (the staging
        # half 0 was consumed by the pre-barrier conversion)
        if gi < 2:
            if slot % 2 == 0:
                issue_b_pair(sts_s, sb0, sb1, sb2, gi * 3 + slot // 2)
            elif gi == 0 and slot < 4:
                a_quad(0, slot // 2)
            if gi == 1 and slot == 5:
                cute.arch.cp_async_commit_group()
        # group 4: next-step half-1 A loads into the freed staging
        elif gi == 4 and slot < 2:
            a_quad(1, slot)

    # group 0 fragments: b0 of both subtiles first (first product), then b1, b2
    for p in range(3):
        for ni in range(NG):
            ldsm_plane(lds_c0, tB_u, ni, p, 0)
    for gi in range(2 * NGRP):
        kk, g = gi % 2, gi // 2
        subs = list(range(g * NG, (g + 1) * NG))
        a0 = tCrA0[None, None, kk]
        a1 = tCrA1[None, None, kk]
        a2 = tCrA2[None, None, kk]
        if gi + 1 < 2 * NGRP:
            nkk, ng = (gi + 1) % 2, (gi + 1) // 2
            lds_n = lds_c0 if nkk == 0 else lds_c1
            nsubs = list(range(ng * NG, (ng + 1) * NG))
        else:
            nkk, lds_n, nsubs = 0, lds_c0, []
        if kk == 0:
            for pi in range(NG):
                partial[pi].fill(0.0)
        # P1: a2 * b0   -> next group's b0
        mma_prod(tiled_mma, tCrB, a2, 0, partial, subs, kk)
        for ni in nsubs:
            ldsm_plane(lds_n, tB_u, ni, 0, nkk)
        extra(gi, 0)
        # P2: a1 * b1   -> next group's b1
        mma_prod(tiled_mma, tCrB, a1, 1, partial, subs, kk)
        for ni in nsubs:
            ldsm_plane(lds_n, tB_u, ni, 1, nkk)
        extra(gi, 1)
        # P3: a0 * b2   -> next group's b2
        mma_prod(tiled_mma, tCrB, a0, 2, partial, subs, kk)
        for ni in nsubs:
            ldsm_plane(lds_n, tB_u, ni, 2, nkk)
        extra(gi, 2)
        # P4: a1 * b0
        mma_prod(tiled_mma, tCrB, a1, 0, partial, subs, kk)
        extra(gi, 3)
        # P5: a0 * b1
        mma_prod(tiled_mma, tCrB, a0, 1, partial, subs, kk)
        extra(gi, 4)
        # P6: a0 * b0
        mma_prod(tiled_mma, tCrB, a0, 0, partial, subs, kk)
        extra(gi, 5)
        if kk == 1:
            for pi, ni in enumerate(subs):
                acc[ni].store(
                    cute.math.add(
                        acc[ni].load(),
                        partial[pi].load(),
                        fastmath=False,
                        ftz=False,
                    )
                )


def convert_stage(rA_f, rA2_f, f, tA0_u, tA1_u, tA2_u, kk, stage, st, cur_sum=None):
    """Stage `stage` (0..4) of the three-way RNE BF16 split of all four fp32 pairs of k16
    block kk, so that consecutive product slots issue *independent* work (4-16 instructions
    per slot) instead of one pair's dependent cvt/sub/cvt/sub/cvt chain each: the F2FP latency
    of every stage is hidden behind the HMMAs of the product in between.  Same operations in
    the same per-value order as split_pair (bit-identical).  st: per-call dict of the
    intermediates (x -> u0 -> r1 -> u1 -> r2)."""
    if stage == 0:
        xs = []
        for w in range(4):
            i = 8 * kk + 2 * w
            xs.append(sum_pair(rA_f, rA2_f, f, i, cur_sum))
        st["x"] = xs
        st["u0"] = [cvt_pack_bf16x2(x_hi, x_lo) for (x_lo, x_hi) in xs]
        for w in range(4):
            tA0_u[4 * kk + w] = st["u0"][w]
    elif stage == 1:
        st["r1"] = [
            (x_lo - bf16lo_f32(u0), x_hi - bf16hi_f32(u0))
            for (x_lo, x_hi), u0 in zip(st["x"], st["u0"], strict=True)
        ]
    elif stage == 2:
        st["u1"] = [cvt_pack_bf16x2(r_hi, r_lo) for (r_lo, r_hi) in st["r1"]]
        for w in range(4):
            tA1_u[4 * kk + w] = st["u1"][w]
    elif stage == 3:
        st["r2"] = [
            (r_lo - bf16lo_f32(u1), r_hi - bf16hi_f32(u1))
            for (r_lo, r_hi), u1 in zip(st["r1"], st["u1"], strict=True)
        ]
    elif stage == 4:
        for w, (r_lo, r_hi) in enumerate(st["r2"]):
            tA2_u[4 * kk + w] = cvt_pack_bf16x2(r_hi, r_lo)


def convert_pair(rA_f, rA2_f, f, tA0_u, tA1_u, tA2_u, kk, w, cur_sum=None):
    """Split fp32 A staging pair w of k16 block kk into the three bf16 fragment words."""
    i = 8 * kk + 2 * w
    x_lo, x_hi = sum_pair(rA_f, rA2_f, f, i, cur_sum)
    u0, u1, u2 = split_pair(x_lo, x_hi)
    tA0_u[4 * kk + w] = u0
    tA1_u[4 * kk + w] = u1
    tA2_u[4 * kk + w] = u2


def c_tile(base_i, row_stride, row_begin, col):
    off = (Int64(row_begin) * Int64(row_stride) + Int64(col)) * Int64(4)
    ptr = cute.make_ptr(Float32, base_i + off, cute.AddressSpace.gmem, assumed_align=16)
    return cute.make_tensor(ptr, cute.make_layout((16, CN), stride=(row_stride, 1)))


def load_c(tiled_copy_C, thr_copy_C, tCpC, frag_v, base_i, row_stride, row_begin, col):
    g = thr_copy_C.partition_S(c_tile(base_i, row_stride, row_begin, col))
    cute.copy(tiled_copy_C, g, frag_v, pred=tCpC)


def store_c(tiled_copy_C, thr_copy_C, tCpC, frag_v, base_i, row_stride, row_begin, col):
    g = thr_copy_C.partition_D(c_tile(base_i, row_stride, row_begin, col))
    cute.copy(tiled_copy_C, frag_v, g, pred=tCpC)


def load_bias(tiled_copy_C, thr_copy_C, frag_v, bias_i, col):
    ptr = cute.make_ptr(
        Float32,
        bias_i + Int64(col) * Int64(4),
        cute.AddressSpace.gmem,
        assumed_align=16,
    )
    gB = cute.make_tensor(ptr, cute.make_layout((16, CN), stride=(0, 1)))
    g = thr_copy_C.partition_S(gB)
    cute.copy(tiled_copy_C, g, frag_v)


def sigmoid(x):
    e = cute.exp2(x * (-LOG2E), fastmath=True)
    return cute.rcp(e + 1.0, approx=True, ftz=True)


class _ScheduledConv1Forward:
    def __init__(self, routed: bool, fine: bool = False):
        self.routed = routed
        self.fine = fine  # small grids: consumer units split into 4-block segments
        self.warp_m = WARP_M
        self.warp_n = WARP_N
        self.col_threads = 32 * self.warp_m
        self.bm = BM
        self.smem_bytes = SMEM_BYTES
        self.stage_bytes = STAGE_BYTES

    # ------------------------------------------------------------------ host
    @cute.jit
    def __call__(
        self,
        mM0: cute.Tensor,
        mM1: cute.Tensor,
        mM2: cute.Tensor,
        mWB: cute.Tensor,
        mWS: cute.Tensor,
        mBias: cute.Tensor,
        mRT: cute.Tensor,
        mOut: cute.Tensor,
        mAux: cute.Tensor,
        mSync: cute.Tensor,
        mTab: cute.Tensor,
        mPW: cute.Tensor,
        num_units: Int32,
        gen: Int32,
        grid_size: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            mM0,
            mM1,
            mM2,
            mWB,
            mWS,
            mBias,
            mRT,
            mOut,
            mAux,
            mSync,
            mTab,
            mPW,
            num_units,
            gen,
        ).launch(
            grid=[grid_size, 1, 1],
            block=[THREADS, 1, 1],
            stream=stream,
        )

    # ---------------------------------------------------------------- device
    @cute.kernel
    def kernel(
        self,
        mM0: cute.Tensor,
        mM1: cute.Tensor,
        mM2: cute.Tensor,
        mWB: cute.Tensor,
        mWS: cute.Tensor,
        mBias: cute.Tensor,
        mRT: cute.Tensor,
        mOut: cute.Tensor,
        mAux: cute.Tensor,
        mSync: cute.Tensor,
        mTab: cute.Tensor,
        mPW: cute.Tensor,
        num_units: Int32,
        gen: Int32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        warp = tidx // 32
        lane = tidx % 32
        WM = self.warp_m
        CT = self.col_threads
        SB = self.stage_bytes
        warp_m = warp % WM
        warp_n = warp // WM  # column of this warp (0 / 1)
        col_tid = tidx % CT  # thread index within the column
        bar_id = warp_n + 1  # named barrier of this column

        rows = mM0.shape[0]
        total_blocks = mWB.shape[0]

        # raw base addresses (bytes)
        m0_i = mM0.iterator.toint()
        m1_i = mM1.iterator.toint()
        m2_i = mM2.iterator.toint()
        bias_i = mBias.iterator.toint()
        out_i = mOut.iterator.toint()
        aux_i = mAux.iterator.toint()
        tab_i = mTab.iterator.toint()
        pw_i = (
            mPW.iterator.toint()
        )  # re-laid-out weight planes: [plane][block][K32 slab][row][64 B]
        pw0_i = pw_i
        pw1_i = pw_i + Int64(total_blocks) * Int64(BLOCK_BYTES)
        pw2_i = pw_i + Int64(2 * total_blocks) * Int64(BLOCK_BYTES)
        sync_i = mSync.iterator.toint()  # invocation-private work counter and ready flags

        # ---------------------------------------------------------- smem
        @cute.struct
        class SharedStorage:
            buf: cute.struct.Align[cute.struct.MemRange[cutlass.Uint8, self.smem_bytes], 1024]
            ubuf: cute.struct.Align[cute.struct.MemRange[Int32, 8], 16]

        smem = cutlass.memory.SmemAllocator()
        storage = smem.allocate(SharedStorage)
        s_buf = storage.buf.get_tensor(cute.make_layout((self.smem_bytes,)))
        smem_i = s_buf.iterator.toint()  # 32-bit shared address
        s_unit = storage.ubuf.get_tensor(cute.make_layout((8,)))

        m_ld = lane >> 3  # ldmatrix matrix index of this lane
        r8 = lane & 7
        n_row = r8 + (m_ld >> 1) * 8  # row within the 16-row subtile
        kh = m_ld & 1  # k half (8 columns) of this lane's matrix
        col_smem = smem_i + warp_n * COL_BYTES
        xr = (r8 >> 1) & 3
        lds_0 = col_smem + n_row * (BK * 2) + ((kh ^ xr) << 4)
        lds_1 = col_smem + n_row * (BK * 2) + (((kh + 2) ^ xr) << 4)
        st_row = col_tid >> 2  # cp.async row (0..31) of this thread
        st_chunk = (col_tid & 3) ^ ((col_tid >> 3) & 3)
        sts_base = col_smem + st_row * (BK * 2) + (st_chunk << 4)
        g_off = Int64(
            st_row * (BK * 2) + (col_tid & 3) * 16
        )  # gmem byte offset of this thread's chunk (slab-major rows)

        # ---------------------------------------------------------- atoms
        mma_op = cute.nvgpu.warp.MmaF16BF16Op(BFloat16, Float32, (16, 8, 16))
        tiled_mma = cute.make_tiled_mma(
            mma_op, cute.make_layout((1, 1, 1)), permutation_mnk=(16, 16, 16)
        )
        thr_mma = tiled_mma.get_slice(lane)

        # B fragments (per subtile, per plane) covering both k16 halves of a K32 step
        cB = cute.make_identity_tensor((CN, BK))
        tCcB = thr_mma.partition_B(cB)
        tCrB = []
        tB_u = []
        for _subtile in cutlass.range_constexpr(NSUB):
            fr = []
            fu = []
            for _plane in cutlass.range_constexpr(3):
                frag = tiled_mma.make_fragment_B(tCcB.shape)
                fr.append(frag)
                fu.append(
                    cute.make_tensor(
                        cute.recast_ptr(frag.iterator, dtype=Uint32),
                        cute.make_layout((cute.size(frag) // 2,)),
                    )
                )
            tCrB.append(fr)
            tB_u.append(fu)

        # A fragments (3 bf16 planes) + fp32 staging (real / imag sources)
        cA = cute.make_identity_tensor((16, BK))
        tCcA = thr_mma.partition_A(cA)
        tCrA0 = tiled_mma.make_fragment_A(tCcA.shape)
        tCrA1 = tiled_mma.make_fragment_A(tCcA.shape)
        tCrA2 = tiled_mma.make_fragment_A(tCcA.shape)
        rA = cute.make_fragment_like(tCrA0, Float32)
        rA2 = cute.make_fragment_like(tCrA0, Float32)
        rA_f = cute.make_tensor(rA.iterator, cute.make_layout((cute.size(rA),)))
        rA2_f = cute.make_tensor(rA2.iterator, cute.make_layout((cute.size(rA2),)))
        tA0_u = cute.make_tensor(
            cute.recast_ptr(tCrA0.iterator, dtype=Uint32),
            cute.make_layout((cute.size(tCrA0) // 2,)),
        )
        tA1_u = cute.make_tensor(
            cute.recast_ptr(tCrA1.iterator, dtype=Uint32),
            cute.make_layout((cute.size(tCrA1) // 2,)),
        )
        tA2_u = cute.make_tensor(
            cute.recast_ptr(tCrA2.iterator, dtype=Uint32),
            cute.make_layout((cute.size(tCrA2) // 2,)),
        )

        # C / epilogue: one accumulator per 16-column subtile
        atom_f32x2 = cute.make_copy_atom(
            cute.nvgpu.CopyUniversalOp(), Float32, num_bits_per_copy=64
        )
        cC = cute.make_identity_tensor((16, CN))
        tCcC = thr_mma.partition_C(cC)
        acc = [tiled_mma.make_fragment_C(tCcC.shape) for _ in range(NSUB)]
        EB = 2  # bound epilogue live ranges for both schedules
        rE0 = [cute.make_fragment_like(acc[0], Float32) for _ in range(EB)]  # bias / gate
        rE1 = [cute.make_fragment_like(acc[0], Float32) for _ in range(EB)]  # scratch k1 / staging
        tiled_copy_C = cute.make_tiled_copy_C(atom_f32x2, tiled_mma)
        thr_copy_C = tiled_copy_C.get_slice(lane)
        rE0_v = [thr_copy_C.retile(f) for f in rE0]
        rE1_v = [thr_copy_C.retile(f) for f in rE1]
        tCcC_c = thr_copy_C.partition_S(cC)
        tCpC = cute.make_rmem_tensor(
            cute.make_layout(
                (
                    tCcC_c.shape[0][1],
                    cute.size(tCcC_c, mode=[1]),
                    cute.size(tCcC_c, mode=[2]),
                )
            ),
            Boolean,
        )

        rA2.fill(0.0)  # skipped imag loads must leave finite values behind
        lane_r = lane >> 2  # A fragment rows of this lane: lane_r, lane_r + 8
        lane_k = (lane & 3) * 4  # A fragment k quad of this lane (k16-local elements 4t..4t+3)

        # ------------------------------------------------------ persistent loop
        # unit u -> producer units first: u < 2*items: (item u//2, stream u%2, half 0);
        # then the consumer units (item (u-2*items)//2, stream (u-2*items)%2, half 1), so the
        # scheduling tail is made of the short 12-block units and every gate / scratch producer
        # is dispatched before its consumers
        if col_tid == 0:
            s_unit[warp_n] = cute.arch.atomic_add(mSync.iterator, Int32(1))
        cute.arch.barrier(barrier_id=bar_id, number_of_threads=CT)
        u = s_unit[warp_n]
        cute.arch.barrier(barrier_id=bar_id, number_of_threads=CT)
        n_prod = num_units >> 1  # producer units (gate owners, 18 blocks) are dispatched first
        if cutlass.const_expr(self.fine):
            n_prod = num_units >> 2  # fine: 8 units per item, 4 segments x (2 items x 2 streams)
        while u < num_units:
            if cutlass.const_expr(self.fine):
                # segment 0: blocks [0, 18) (producer); 1: [18, 22) T0; 2: [22, 26) T1; 3: [26, 30) T2.
                # All segment-s units are dispatched before any segment-(s+1) unit, so every
                # k1 / real producer is dispatched before its consumer.
                seg = (
                    sel(u >= n_prod, Int32(1), Int32(0))
                    + sel(u >= 2 * n_prod, Int32(1), Int32(0))
                    + sel(u >= 3 * n_prod, Int32(1), Int32(0))
                )
                v = u - seg * n_prod
                is_prod = seg == 0
                h = sel(is_prod, Int32(0), Int32(1))
            else:
                is_prod = u < n_prod
                v = sel(is_prod, u, u - n_prod)
                h = sel(is_prod, Int32(0), Int32(1))
                seg = h
            item = v >> 1
            c = v & 1
            if cutlass.const_expr(self.routed):
                row_begin = mRT[item, 0]
                valid = mRT[item, 1]
                route = mRT[item, 2]
            else:
                row_begin = item * self.bm
                valid = imin(Int32(self.bm), rows - row_begin)
                route = Int32(0)
            if valid > 0:
                row_w = row_begin + warp_m * 16
                valid_w = valid - warp_m * 16
                row_last = row_begin + valid - 1
                # row-clamped A rows of this lane (relative to row_w; may be negative)
                dA0 = imin(row_w + lane_r, row_last) - row_w
                dA1 = imin(row_w + lane_r + 8, row_last) - row_w

                route_blk = route * PACKED_BLOCKS
                for ni in cutlass.range_constexpr(NSUB):
                    acc[ni].fill(0.0)

                # ---- descriptor of K128 block i0 of this stream
                if cutlass.const_expr(self.fine):
                    i0 = sel(is_prod, Int32(0), UNIT_SPLIT + (seg - 1) * 4)
                    i1 = sel(is_prod, Int32(UNIT_SPLIT), i0 + 4)
                else:
                    i0 = h * UNIT_SPLIT
                    i1 = sel(h == 1, Int32(NKB), Int32(UNIT_SPLIT))
                tab_c = tab_i + Int64((c * NKB) * TAB_FIELDS * 4)
                e0 = tab_c + Int64(i0) * Int64(TAB_FIELDS * 4)
                c_wblk, c_src, c_col, c_lda = ld_nc_s32x4(e0)
                c_sum, c_half, c_end, c_kind = ld_nc_s32x4(e0 + Int64(16))
                c_base = sel(c_src == 0, m0_i, sel(c_src == 1, m1_i, m2_i))
                pa = c_base + (Int64(row_w) * Int64(c_lda) + Int64(c_col)) * Int64(4)
                pa0 = pa + Int64((dA0 * c_lda + lane_k) * 4)
                pa1 = pa + Int64((dA1 * c_lda + lane_k) * 4)
                hs = c_half * c_sum * 4
                blk = Int64(route_blk + c_wblk) * Int64(BLOCK_BYTES) + g_off
                pb0 = pw0_i + blk
                pb1 = pw1_i + blk
                pb2 = pw2_i + blk
                c_f = c_sum.to(Float32)

                # ---- pipeline prologue (this column): B stages for steps 0 and 1, A for step 0,
                # B fragments of the first group of step 0
                cute.arch.cp_async_wait_group(0)
                cute.arch.barrier(barrier_id=bar_id, number_of_threads=CT)
                issue_b(sts_base, pb0, pb1, pb2, 0)
                cute.arch.cp_async_commit_group()
                issue_b(sts_base + Int32(STAGE_BYTES), pb0, pb1, pb2, SLAB_BYTES)
                cute.arch.cp_async_commit_group()
                issue_a(rA_f, rA2_f, pa0, pa1, pa0 + Int64(hs), pa1 + Int64(hs), c_sum, 0)
                rd_off = Int32(0)  # ring stage read by the current step
                wr_off = Int32(0)  # (narrow) ring stage written for step + 2
                wr_off = Int32(2 * SB)

                for i in range(i0, i1):
                    # ---- descriptor + pointers of the next K128 block (clamped at the unit end)
                    inext = imin(i + 1, i1 - 1)
                    en = tab_c + Int64(inext) * Int64(TAB_FIELDS * 4)
                    n_wblk, n_src, n_col, n_lda = ld_nc_s32x4(en)
                    n_sum, n_half, n_end, n_kind = ld_nc_s32x4(en + Int64(16))
                    n_base = sel(n_src == 0, m0_i, sel(n_src == 1, m1_i, m2_i))
                    npa = n_base + (Int64(row_w) * Int64(n_lda) + Int64(n_col)) * Int64(4)
                    npa0 = npa + Int64((dA0 * n_lda + lane_k) * 4)
                    npa1 = npa + Int64((dA1 * n_lda + lane_k) * 4)
                    nhs = n_half * n_sum * 4
                    nblk = Int64(route_blk + n_wblk) * Int64(BLOCK_BYTES) + g_off
                    npb0 = pw0_i + nblk
                    npb1 = pw1_i + nblk
                    npb2 = pw2_i + nblk

                    if c_sum != 0:
                        for ks in cutlass.range(4, unroll=1):
                            # k16-half-0 conversion of this step (staging loaded one step ago)
                            # ahead of the barrier, so nothing but the group-0 ldmatrix follows it
                            convert_kk(rA_f, rA2_f, c_f, tA0_u, tA1_u, tA2_u, 0, True)
                            cute.arch.cp_async_wait_group(STAGES - 2)
                            cute.arch.barrier(barrier_id=bar_id, number_of_threads=CT)
                            lds_c0 = lds_0 + rd_off
                            lds_c1 = lds_1 + rd_off
                            sts_s = sts_base + wr_off
                            wr_off = rd_off
                            rd_off = sel(
                                rd_off == (STAGES - 1) * STAGE_BYTES,
                                Int32(0),
                                rd_off + STAGE_BYTES,
                            )
                            # step + 2 B sources (steps 0/1 of the next block at ks == 2/3; at the
                            # last block of a unit that is a harmless duplicate prefetch)
                            b_in = ks < 2
                            kofs_b = Int64(sel(b_in, (ks + 2) * SLAB_BYTES, (ks - 2) * SLAB_BYTES))
                            sb0 = sel(b_in, pb0, npb0) + kofs_b
                            sb1 = sel(b_in, pb1, npb1) + kofs_b
                            sb2 = sel(b_in, pb2, npb2) + kofs_b
                            # next-step A sources (row-clamped, next block at ks == 3)
                            a_in = ks < 3
                            kofs_a = Int64(sel(a_in, (ks + 1) * (BK * 4), Int32(0)))
                            k32_step(
                                tiled_mma,
                                tCrB,
                                tB_u,
                                acc,
                                tCrA0,
                                tCrA1,
                                tCrA2,
                                rA_f,
                                rA2_f,
                                c_f,
                                tA0_u,
                                tA1_u,
                                tA2_u,
                                lds_c0,
                                lds_c1,
                                sts_s,
                                sb0,
                                sb1,
                                sb2,
                                pa0,
                                pa1,
                                npa0,
                                npa1,
                                hs,
                                nhs,
                                c_sum,
                                n_sum,
                                a_in,
                                kofs_a,
                                cur_sum=True,
                            )
                    else:
                        for ks in cutlass.range(4, unroll=1):
                            # k16-half-0 conversion of this step (staging loaded one step ago)
                            # ahead of the barrier, so nothing but the group-0 ldmatrix follows it
                            convert_kk(rA_f, rA2_f, c_f, tA0_u, tA1_u, tA2_u, 0, False)
                            cute.arch.cp_async_wait_group(STAGES - 2)
                            cute.arch.barrier(barrier_id=bar_id, number_of_threads=CT)
                            lds_c0 = lds_0 + rd_off
                            lds_c1 = lds_1 + rd_off
                            sts_s = sts_base + wr_off
                            wr_off = rd_off
                            rd_off = sel(
                                rd_off == (STAGES - 1) * STAGE_BYTES,
                                Int32(0),
                                rd_off + STAGE_BYTES,
                            )
                            # step + 2 B sources (steps 0/1 of the next block at ks == 2/3; at the
                            # last block of a unit that is a harmless duplicate prefetch)
                            b_in = ks < 2
                            kofs_b = Int64(sel(b_in, (ks + 2) * SLAB_BYTES, (ks - 2) * SLAB_BYTES))
                            sb0 = sel(b_in, pb0, npb0) + kofs_b
                            sb1 = sel(b_in, pb1, npb1) + kofs_b
                            sb2 = sel(b_in, pb2, npb2) + kofs_b
                            # next-step A sources (row-clamped, next block at ks == 3)
                            a_in = ks < 3
                            kofs_a = Int64(sel(a_in, (ks + 1) * (BK * 4), Int32(0)))
                            k32_step(
                                tiled_mma,
                                tCrB,
                                tB_u,
                                acc,
                                tCrA0,
                                tCrA1,
                                tCrA2,
                                rA_f,
                                rA2_f,
                                c_f,
                                tA0_u,
                                tA1_u,
                                tA2_u,
                                lds_c0,
                                lds_c1,
                                sts_s,
                                sb0,
                                sb1,
                                sb2,
                                pa0,
                                pa1,
                                npa0,
                                npa1,
                                hs,
                                nhs,
                                c_sum,
                                n_sum,
                                a_in,
                                kofs_a,
                                cur_sum=False,
                            )

                    # ---------------------------------------------------- epilogue
                    if c_end != 0:
                        c_bias, c_out, c_gate, c_scr = ld_nc_s32x4(
                            tab_c + Int64(i) * Int64(TAB_FIELDS * 4) + Int64(32)
                        )
                        for v in cutlass.range_constexpr(cute.size(tCpC.shape[0])):
                            for m in cutlass.range_constexpr(cute.size(tCpC.shape[1])):
                                for n in cutlass.range_constexpr(cute.size(tCpC.shape[2])):
                                    tCpC[v, m, n] = cute.elem_less(tCcC_c[(0, v), m, n][0], valid_w)
                        # gated epilogues (kinds 2, 4, 5) need gate g = c_gate / 128 of this
                        # item, produced by an earlier-dispatched unit: acquire-spin on its flag
                        if (c_kind == 2) | (c_kind >= 4):
                            if col_tid == 0:
                                f_addr = sync_i + Int64(
                                    Int32(SYNC_FLAG_BASE) + item * FLAGS_PER_ITEM + c_gate // PATH
                                ) * Int64(4)
                                fv = ld_acquire_u32(f_addr)
                                while fv != gen:
                                    nanosleep()
                                    fv = ld_acquire_u32(f_addr)
                                if cutlass.const_expr(self.fine):  # noqa: SIM102
                                    # T1 (seg 2) needs k1 of its T0 unit; T2 (seg 3) needs the real
                                    # output of its T1 unit (which read k1 out of the scratch slot)
                                    if seg >= 2:
                                        f_addr = sync_i + Int64(
                                            Int32(SYNC_FLAG_BASE)
                                            + item * FLAGS_PER_ITEM
                                            + seg * 2
                                            - 2
                                            + c
                                        ) * Int64(4)
                                        fv = ld_acquire_u32(f_addr)
                                        while fv != gen:
                                            nanosleep()
                                            fv = ld_acquire_u32(f_addr)
                            cute.arch.barrier(barrier_id=bar_id, number_of_threads=CT)
                        if c_kind == 0:
                            # gates: aux[:, o*128 + c] = sigmoid(acc + bias)
                            for b in cutlass.range_constexpr(NSUB // EB):
                                for j in cutlass.range_constexpr(EB):
                                    cofs = (b * EB + j) * CN
                                    load_bias(
                                        tiled_copy_C,
                                        thr_copy_C,
                                        rE0_v[j],
                                        bias_i,
                                        c_bias + cofs,
                                    )
                                for j in cutlass.range_constexpr(EB):
                                    cofs = (b * EB + j) * CN
                                    rE1[j].store(sigmoid(acc[b * EB + j].load() + rE0[j].load()))
                                    store_c(
                                        tiled_copy_C,
                                        thr_copy_C,
                                        tCpC,
                                        rE1_v[j],
                                        aux_i,
                                        AUX_W,
                                        row_w,
                                        c_bias + cofs,
                                    )
                        elif c_kind == 1:
                            # scalar: out[:, 0:128] = s*sig(s); aux[:, 256:384] = sig*(1 + s*(1-sig))
                            for b in cutlass.range_constexpr(NSUB // EB):
                                for j in cutlass.range_constexpr(EB):
                                    cofs = (b * EB + j) * CN
                                    load_bias(
                                        tiled_copy_C,
                                        thr_copy_C,
                                        rE0_v[j],
                                        bias_i,
                                        c_bias + cofs,
                                    )
                                for j in cutlass.range_constexpr(EB):
                                    cofs = (b * EB + j) * CN
                                    sv = acc[b * EB + j].load() + rE0[j].load()
                                    sg = sigmoid(sv)
                                    rE1[j].store(sv * sg)
                                    store_c(
                                        tiled_copy_C,
                                        thr_copy_C,
                                        tCpC,
                                        rE1_v[j],
                                        out_i,
                                        OUT_W,
                                        row_w,
                                        Int32(cofs),
                                    )
                                    rE0[j].store(sg * (1.0 + sv * (1.0 - sg)))
                                    store_c(
                                        tiled_copy_C,
                                        thr_copy_C,
                                        tCpC,
                                        rE0_v[j],
                                        aux_i,
                                        AUX_W,
                                        row_w,
                                        Int32(256 + cofs),
                                    )
                        elif c_kind == 2:
                            # value blocks of raw0: out = (acc + bias) * gate
                            for b in cutlass.range_constexpr(NSUB // EB):
                                for j in cutlass.range_constexpr(EB):
                                    cofs = (b * EB + j) * CN
                                    load_bias(
                                        tiled_copy_C,
                                        thr_copy_C,
                                        rE0_v[j],
                                        bias_i,
                                        c_bias + cofs,
                                    )
                                    load_c(
                                        tiled_copy_C,
                                        thr_copy_C,
                                        tCpC,
                                        rE1_v[j],
                                        aux_i,
                                        AUX_W,
                                        row_w,
                                        c_gate + cofs,
                                    )
                                for j in cutlass.range_constexpr(EB):
                                    cofs = (b * EB + j) * CN
                                    rE0[j].store(
                                        (acc[b * EB + j].load() + rE0[j].load()) * rE1[j].load()
                                    )
                                    store_c(
                                        tiled_copy_C,
                                        thr_copy_C,
                                        tCpC,
                                        rE0_v[j],
                                        out_i,
                                        OUT_W,
                                        row_w,
                                        c_out + cofs,
                                    )
                        elif c_kind == 3:
                            # k1 -> scratch (imag slot of the output)
                            for ni in cutlass.range_constexpr(NSUB):
                                cofs = ni * CN
                                rE1[ni % EB].store(acc[ni].load())
                                store_c(
                                    tiled_copy_C,
                                    thr_copy_C,
                                    tCpC,
                                    rE1_v[ni % EB],
                                    out_i,
                                    OUT_W,
                                    row_w,
                                    c_scr + cofs,
                                )
                        elif c_kind == 4:
                            # real = (k1 - k2) * gate
                            for b in cutlass.range_constexpr(NSUB // EB):
                                for j in cutlass.range_constexpr(EB):
                                    cofs = (b * EB + j) * CN
                                    load_c(
                                        tiled_copy_C,
                                        thr_copy_C,
                                        tCpC,
                                        rE1_v[j],
                                        out_i,
                                        OUT_W,
                                        row_w,
                                        c_scr + cofs,
                                    )
                                    load_c(
                                        tiled_copy_C,
                                        thr_copy_C,
                                        tCpC,
                                        rE0_v[j],
                                        aux_i,
                                        AUX_W,
                                        row_w,
                                        c_gate + cofs,
                                    )
                                for j in cutlass.range_constexpr(EB):
                                    cofs = (b * EB + j) * CN
                                    rE1[j].store(
                                        (rE1[j].load() - acc[b * EB + j].load()) * rE0[j].load()
                                    )
                                    store_c(
                                        tiled_copy_C,
                                        thr_copy_C,
                                        tCpC,
                                        rE1_v[j],
                                        out_i,
                                        OUT_W,
                                        row_w,
                                        c_out + cofs,
                                    )
                        else:
                            # imag = (k1 + k3) * gate  (overwrites the scratch slot)
                            for b in cutlass.range_constexpr(NSUB // EB):
                                for j in cutlass.range_constexpr(EB):
                                    cofs = (b * EB + j) * CN
                                    load_c(
                                        tiled_copy_C,
                                        thr_copy_C,
                                        tCpC,
                                        rE1_v[j],
                                        out_i,
                                        OUT_W,
                                        row_w,
                                        c_scr + cofs,
                                    )
                                    load_c(
                                        tiled_copy_C,
                                        thr_copy_C,
                                        tCpC,
                                        rE0_v[j],
                                        aux_i,
                                        AUX_W,
                                        row_w,
                                        c_gate + cofs,
                                    )
                                for j in cutlass.range_constexpr(EB):
                                    cofs = (b * EB + j) * CN
                                    rE1[j].store(
                                        (rE1[j].load() + acc[b * EB + j].load()) * rE0[j].load()
                                    )
                                    store_c(
                                        tiled_copy_C,
                                        thr_copy_C,
                                        tCpC,
                                        rE1_v[j],
                                        out_i,
                                        OUT_W,
                                        row_w,
                                        c_out + cofs,
                                    )
                        for ni in cutlass.range_constexpr(NSUB):
                            acc[ni].fill(0.0)
                        if c_kind == 0:
                            # gate block g = c done: publish (all four warps' stores first)
                            cute.arch.fence_acq_rel_gpu()
                            cute.arch.barrier(barrier_id=bar_id, number_of_threads=CT)
                            if col_tid == 0:
                                st_release_u32(
                                    sync_i
                                    + Int64(Int32(SYNC_FLAG_BASE) + item * FLAGS_PER_ITEM + c)
                                    * Int64(4),
                                    gen,
                                )
                        if cutlass.const_expr(self.fine):  # noqa: SIM102
                            # end of a T0 (seg 1) / T1 (seg 2) unit: publish k1 ready / real done
                            if (seg == 1) | (seg == 2):
                                cute.arch.fence_acq_rel_gpu()
                                cute.arch.barrier(barrier_id=bar_id, number_of_threads=CT)
                                if col_tid == 0:
                                    st_release_u32(
                                        sync_i
                                        + Int64(
                                            Int32(SYNC_FLAG_BASE)
                                            + item * FLAGS_PER_ITEM
                                            + seg * 2
                                            + c
                                        )
                                        * Int64(4),
                                        gen,
                                    )

                    # ---- advance the stream state
                    c_sum = n_sum
                    c_end = n_end
                    c_kind = n_kind
                    c_f = n_sum.to(Float32)
                    pa0 = npa0
                    pa1 = npa1
                    hs = nhs
                    pb0 = npb0
                    pb1 = npb1
                    pb2 = npb2
            # ---- next unit
            if col_tid == 0:
                s_unit[warp_n] = cute.arch.atomic_add(mSync.iterator, Int32(1))
            cute.arch.barrier(barrier_id=bar_id, number_of_threads=CT)
            u = s_unit[warp_n]
            cute.arch.barrier(barrier_id=bar_id, number_of_threads=CT)

        cute.arch.cp_async_wait_group(0)


@cute.kernel
def _prepare_forward(
    weight_big: cute.Tensor,
    weight_small: cute.Tensor,
    packed_weights: cute.Tensor,
    sync: cute.Tensor,
):
    """Repack all current weights and reset this invocation's queue before GEMM."""
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    grid, _, _ = cute.arch.grid_dim()
    index = bidx * THREADS + tidx
    for offset in range(index, sync.shape[0], grid * THREADS):
        sync[offset] = Int32(0)

    total_blocks = weight_big.shape[0]
    wb_i = weight_big.iterator.toint()
    ws_i = weight_small.iterator.toint()
    pw_i = packed_weights.iterator.toint()
    nseg = Int32(3 * total_blocks) * Int32(PATH * 8)
    for seg in range(index, nseg, grid * THREADS):
        pbk = seg >> 10
        rem = seg & 1023
        row = rem >> 3
        s6 = rem & 7
        plane = sel(pbk >= total_blocks, Int32(1), Int32(0)) + sel(
            pbk >= 2 * total_blocks, Int32(1), Int32(0)
        )
        block = pbk - plane * total_blocks
        source_block = sel(plane == 2, total_blocks + block, block)
        source = sel(plane == 0, wb_i, ws_i) + Int64(source_block) * Int64(BLOCK_BYTES)
        source += Int64(row * PATH * 2 + s6 * 32)
        destination = pw_i + Int64(pbk) * Int64(BLOCK_BYTES)
        destination += Int64((s6 >> 1) * SLAB_BYTES + row * BK * 2 + (s6 & 1) * 32)
        w0, w1, w2, w3 = ld_b32x4(source)
        w4, w5, w6, w7 = ld_b32x4(source + Int64(16))
        st_b32x4(destination, w0, w2, w4, w6)
        st_b32x4(destination + Int64(16), w1, w3, w5, w7)


@cute.jit
def _launch_prepare(
    weight_big: cute.Tensor,
    weight_small: cute.Tensor,
    packed_weights: cute.Tensor,
    sync: cute.Tensor,
    grid: Int32,
    stream: cuda.CUstream,
):
    _prepare_forward(weight_big, weight_small, packed_weights, sync).launch(
        grid=[grid, 1, 1], block=[THREADS, 1, 1], stream=stream
    )


@cute.kernel
def _reset_sync(sync: cute.Tensor):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    grid, _, _ = cute.arch.grid_dim()
    for offset in range(bidx * THREADS + tidx, sync.shape[0], grid * THREADS):
        sync[offset] = Int32(0)


@cute.jit
def _launch_reset(sync: cute.Tensor, grid: Int32, stream: cuda.CUstream):
    _reset_sync(sync).launch(grid=[grid, 1, 1], block=[THREADS, 1, 1], stream=stream)


@dataclass(frozen=True, slots=True)
class _CompileKey:
    device_index: int
    architecture: tuple[int, int]
    routed: bool
    fine: bool
    layouts: tuple[tuple[Any, ...], ...]


_LOCK = threading.RLock()
_CACHE: dict[_CompileKey, tuple[Any, Any]] = {}
_PACKERS: dict[tuple[Any, ...], Any] = {}
# Only immutable descriptors are retained; scratch always belongs to one call.
_TABLES: dict[tuple[int, int], torch.Tensor] = {}


def _wrap(tensor: torch.Tensor, *, dynamic: bool = True) -> cute.Tensor:
    view = from_dlpack(tensor, assumed_align=16, enable_tvm_ffi=True)
    if dynamic:
        view = view.mark_compact_shape_dynamic(mode=0, stride_order=tensor.dim_order())
    return view


def _get_compiled(
    key: _CompileKey, tensors: tuple[torch.Tensor, ...], stream: cuda.CUstream
) -> tuple[Any, Any]:
    with _LOCK:
        cached = _CACHE.get(key)
        if cached is not None:
            return cached
        views = tuple(
            _wrap(tensor, dynamic=index not in (5, 10)) for index, tensor in enumerate(tensors)
        )
        reset = compile_kernel(
            cute.compile,
            _launch_reset,
            views[9],
            Int32(1),
            stream,
            options="--enable-tvm-ffi",
        )
        forward = compile_kernel(
            cute.compile,
            _ScheduledConv1Forward(key.routed, key.fine),
            *views,
            Int32(1),
            Int32(1),
            Int32(1),
            stream,
            options="--enable-tvm-ffi",
        )
        _CACHE[key] = (reset, forward)
        return reset, forward


def _weight_packer(tensors: tuple[torch.Tensor, ...], stream: cuda.CUstream) -> Any:
    key = (
        tensors[0].device.index,
        tuple(
            (tensor.dtype, tuple(tensor.shape[1:]), tuple(tensor.stride())) for tensor in tensors
        ),
    )
    with _LOCK:
        compiled = _PACKERS.get(key)
        if compiled is None:
            compiled = compile_kernel(
                cute.compile,
                _launch_prepare,
                *(_wrap(tensor) for tensor in tensors),
                Int32(1),
                stream,
                options="--enable-tvm-ffi",
            )
            _PACKERS[key] = compiled
        return compiled


@torch.no_grad()
def prepare_forward_weights(weight_big: torch.Tensor, weight_small: torch.Tensor) -> torch.Tensor:
    """Own the tuned visitor's immutable layout in its prepared Conv1 plan."""
    with torch.cuda.device(weight_big.device):
        stream = cuda.CUstream(torch.cuda.current_stream(weight_big.device).cuda_stream)
        packed = torch.empty(3 * weight_big.numel(), dtype=torch.bfloat16, device=weight_big.device)
        sync = torch.empty(1, dtype=torch.int32, device=weight_big.device)
        tensors = (weight_big, weight_small, packed, sync)
        grid = max(1, min((packed.numel() + THREADS - 1) // THREADS, 256))
        _weight_packer(tensors, stream)(*tensors, grid, stream)
        return packed


def run_scheduled_forward(
    m0: torch.Tensor,
    m1: torch.Tensor,
    m2: torch.Tensor,
    weight_big: torch.Tensor,
    weight_small: torch.Tensor,
    bias: torch.Tensor,
    row_tiles: torch.Tensor,
    output: torch.Tensor,
    auxiliary: torch.Tensor,
    *,
    route_count: int,
    cta_cap_per_sm: int,
    packed_weights: torch.Tensor | None = None,
) -> None:
    """Launch the validated UMA-S inputs on their device's current stream."""
    device = m0.device
    with torch.cuda.device(device):
        stream = torch.cuda.current_stream(device)
        device_index = torch.cuda.current_device()
        properties = torch.cuda.get_device_properties(device)
        routed = route_count > 1
        items = int(row_tiles.shape[0]) if routed else (int(m0.shape[0]) + BM - 1) // BM
        fine = items <= FINE_MAX_ITEMS_PER_SM * properties.multi_processor_count
        units = (8 if fine else 4) * items
        grid = max(1, min(units, cta_cap_per_sm * properties.multi_processor_count))

        # Queue state remains private even when immutable weight storage is shared.
        sync = torch.empty(
            SYNC_FLAG_BASE + FLAGS_PER_ITEM * items, dtype=torch.int32, device=device
        )
        packed = packed_weights
        if packed is None:
            packed = torch.empty(3 * weight_big.numel(), dtype=torch.bfloat16, device=device)
        elif (
            packed.device != device
            or packed.dtype != torch.bfloat16
            or tuple(packed.shape) != (3 * weight_big.numel(),)
            or not packed.is_contiguous()
        ):
            raise ValueError("native forward weights must match the prepared SM80 layout")
        packed.record_stream(stream)
        table_key = (device_index, stream.cuda_stream)
        with _LOCK:
            table = _TABLES.get(table_key)
            if table is None:
                table = torch.tensor(_stream_table(), dtype=torch.int32, device=device)
                _TABLES[table_key] = table
        tensors = (
            m0,
            m1,
            m2,
            weight_big,
            weight_small,
            bias,
            row_tiles,
            output,
            auxiliary,
            sync,
            table,
            packed,
        )
        key = _CompileKey(
            device_index=device_index,
            architecture=(properties.major, properties.minor),
            routed=routed,
            fine=fine,
            layouts=tuple(
                (
                    tensor.dtype,
                    tensor.ndim,
                    tuple(tensor.shape[1:]),
                    tuple(tensor.stride()),
                )
                for tensor in tensors
            ),
        )
        cuda_stream = cuda.CUstream(stream.cuda_stream)
        reset, forward = _get_compiled(key, tensors, cuda_stream)
        # Stream ordering replaces the original residency-dependent grid-wide barrier.
        if packed_weights is None:
            repack_tensors = (weight_big, weight_small, packed, sync)
            _weight_packer(repack_tensors, cuda_stream)(*repack_tensors, grid, cuda_stream)
        else:
            reset(sync, grid, cuda_stream)
        forward(*tensors, units, 1, grid, cuda_stream)
