# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Fused SwiGLU fwd / bwd / dbl_bwd for H100 (sm_90a), one CuTe DSL launch per entry.

Each 256-thread CTA covers two rows x (128 lanes x VEC) columns on a 2-D grid
(column blocks fastest, then row pairs). Lanes move VEC bf16 per tensor --
128-bit packets for fwd and dbl_bwd, 64-bit for bwd -- issue all loads before
the fp32 math and round each output once. The kernel is HBM-bound (and
L2-fabric-bound for small M). In the trailing TAIL_BYTES of traffic, inputs
load L2 evict_first and outputs store evict_last, so the last ~28 MB of
outputs are still dirty in L2 when the kernel ends; earlier outputs store with
normal priority and stream back to DRAM.
"""

import cutlass
import torch
from cuda.bindings import driver as cuda
from cutlass import BFloat16, Float32, Int32, Int64, Uint32, Uint64, cute
from cutlass.cute.runtime import make_ptr

ROWS = 4
THREADS = 128 * ROWS
# bf16 per lane for (fwd, bwd, dbl_bwd): 128-bit packets, except 64-bit for bwd
# (chosen on the bwd kernel by a same-GPU interleaved A/B; neutral on dbl).
VECS = (8, 4, 8)
EVICT_NORMAL = 0x1000000000000000
EVICT_FIRST = 0x12F0000000000000
EVICT_LAST = 0x14F0000000000000
EARLY_LOAD_POLICY = None
LATE_LOAD_POLICY = EVICT_FIRST
# Stores: normal priority before the tail window, evict_last inside it
# (chosen by a same-GPU A/B on M >= 8192 rows).
EARLY_STORE_POLICY = None
LATE_STORE_POLICY = EVICT_LAST
TAIL_BYTES = 96 << 20


@cute.jit
def _offset(row: Int32, col: Int32, stride, vec: cutlass.Constexpr):
    if cutlass.const_expr(isinstance(stride, Uint32)):
        product = Uint64(Uint32(row)) * Uint64(stride)
        offset = Int64(product) + Int64(col)
    else:
        offset = Int64(row) * stride + Int64(col)
    return cute.assume(offset, divby=vec)


@cute.jit
def _load8(p: cute.Pointer, row: Int32, col: Int32, stride, policy, vec: cutlass.Constexpr):
    base = cute.recast_ptr(p + _offset(row, col, stride, vec), dtype=Uint32)
    src = cute.make_tensor(base, cute.make_layout(vec // 2))
    packed = cute.make_rmem_tensor(vec // 2, Uint32)
    atom = cute.make_copy_atom(
        cute.nvgpu.CopyG2ROp(),
        Uint32,
        num_bits_per_copy=16 * vec,
    )
    cute.copy(atom, src, packed, cache_policy=policy)
    result = cute.make_rmem_tensor(vec, Float32)
    for i in cutlass.range_constexpr(vec // 2):
        result[2 * i] = (packed[i] << Uint32(16)).bitcast(Float32)
        result[2 * i + 1] = (packed[i] & Uint32(0xFFFF0000)).bitcast(Float32)
    return result.load()


@cute.jit
def _store8(
    p: cute.Pointer,
    row: Int32,
    col: Int32,
    stride,
    value,
    policy,
    vec: cutlass.Constexpr,
):
    target = cute.make_tensor(p + _offset(row, col, stride, vec), cute.make_layout(vec))
    registers = cute.make_rmem_tensor(vec, BFloat16)
    registers.store(value.to(BFloat16))
    atom = cute.make_copy_atom(cute.nvgpu.CopyR2GOp(), BFloat16, num_bits_per_copy=16 * vec)
    cute.copy(atom, registers, target, cache_policy=policy)


@cute.kernel
def _swiglu_kernel(
    ptrs: tuple,
    strides: tuple,
    m: Int32,
    width: Int32,
    tail_row: Int32,
    mode: cutlass.Constexpr,
    guarded: cutlass.Constexpr,
    pdl: cutlass.Constexpr,
):
    vec = VECS[mode]
    tid, _, _ = cute.arch.thread_idx()
    bx, by, _ = cute.arch.block_idx()
    if cutlass.const_expr(pdl):
        cute.arch.griddepcontrol_wait()
    row = by * ROWS + tid // 128
    col = (bx * 128 + tid % 128) * vec

    late = row >= tail_row
    policy = Int64(EVICT_NORMAL if EARLY_STORE_POLICY is None else EARLY_STORE_POLICY)
    if cutlass.const_expr(EARLY_STORE_POLICY != LATE_STORE_POLICY):
        if late:
            policy = Int64(EVICT_NORMAL if LATE_STORE_POLICY is None else LATE_STORE_POLICY)
    lpolicy = Int64(EVICT_NORMAL if EARLY_LOAD_POLICY is None else EARLY_LOAD_POLICY)
    if cutlass.const_expr(EARLY_LOAD_POLICY != LATE_LOAD_POLICY):
        if late:
            lpolicy = Int64(EVICT_NORMAL if LATE_LOAD_POLICY is None else LATE_LOAD_POLICY)

    if cutlass.const_expr(guarded):
        valid = row < m and col < width
    else:
        valid = True
    if valid:
        a = _load8(ptrs[0], row, col, strides[0], lpolicy, vec)
        u = _load8(ptrs[1], row, col, strides[1], lpolicy, vec)
        if cutlass.const_expr(mode >= 1):
            dh = _load8(ptrs[2], row, col, strides[2], lpolicy, vec)
        if cutlass.const_expr(mode == 2):
            dda = _load8(ptrs[3], row, col, strides[3], lpolicy, vec)
            ddu = _load8(ptrs[4], row, col, strides[4], lpolicy, vec)

        abs_a = cute.abs(a)
        neg_abs_a = -abs_a
        if cutlass.const_expr(mode == 2):
            # Double backward needs the tiny tail on either sign. Bound the
            # carrier so no finite bf16 gate can overflow when multiplied by
            # 2^64; beyond 128 the in-scope bf16 output is already zero.
            scaled_tail = (abs_a > 64.0) & (abs_a < 128.0)
        else:
            # Forward/backward only need a carrier on the negative tail.
            scaled_tail = a < -64.0
        shift = cute.where(scaled_tail, cute.full(a.shape, 64.0, Float32), 0.0)
        scale = cute.where(
            scaled_tail,
            cute.full(a.shape, 5.421010862427522e-20, Float32),
            1.0,
        )
        inv_scale = cute.where(
            scaled_tail,
            cute.full(a.shape, 18446744073709551616.0, Float32),
            1.0,
        )
        exponent = cute.fma(
            neg_abs_a,
            cute.full(a.shape, 1.44268798828125, Float32),
            shift,
        )
        z0_scaled = cute.exp2(exponent, fastmath=True)
        correction = neg_abs_a * 4.8884951521436343313e-6
        z_scaled = cute.fma(z0_scaled, correction, z0_scaled)
        z = z_scaled * scale
        r = cute.rcp(1.0 + z, approx=True, ftz=True)
        small_scaled = z_scaled * r
        positive = a >= 0.0
        sigma_scaled = cute.where(positive, r * inv_scale, small_scaled)
        # s = a sigma uses one ex2.approx of exp(-a) and one rcp.approx (no |a| branch): the z * r form above for a < 0
        # rounds the last bf16 bit of s differently more often. The scaled tail carrier (|a| > 64) keeps the scaled path.
        sigma_bw = cute.rcp(
            cute.exp2(a * -1.4426950408889634, fastmath=True) + 1.0, approx=True, ftz=True
        )
        s_scaled = cute.where(scaled_tail, a * sigma_scaled, a * sigma_bw)

        if cutlass.const_expr(mode == 0):
            _store8(
                ptrs[2],
                row,
                col,
                strides[2],
                (s_scaled * u) * scale,
                policy,
                vec,
            )
        else:
            om = cute.where(positive, small_scaled * scale, r)
            sp_scaled = cute.fma(s_scaled, om, sigma_scaled)
            if cutlass.const_expr(mode == 1):
                _store8(
                    ptrs[3],
                    row,
                    col,
                    strides[3],
                    ((dh * u) * sp_scaled) * scale,
                    policy,
                    vec,
                )
                _store8(
                    ptrs[4],
                    row,
                    col,
                    strides[4],
                    (dh * s_scaled) * scale,
                    policy,
                    vec,
                )
            else:
                two = cute.full(a.shape, 2.0, Float32)
                second_numerator = cute.fma(z, two - neg_abs_a, two + neg_abs_a)
                spp_scaled = ((small_scaled * r) * r) * second_numerator
                du = dda * u
                _store8(
                    ptrs[5],
                    row,
                    col,
                    strides[5],
                    (du * sp_scaled + ddu * s_scaled) * scale,
                    policy,
                    vec,
                )
                _store8(
                    ptrs[6],
                    row,
                    col,
                    strides[6],
                    (dh * (du * spp_scaled + ddu * sp_scaled)) * scale,
                    policy,
                    vec,
                )
                _store8(
                    ptrs[7],
                    row,
                    col,
                    strides[7],
                    ((dh * dda) * sp_scaled) * scale,
                    policy,
                    vec,
                )


class _Launch:
    def __init__(self, mode, guarded, pdl):
        self.mode = mode
        self.guarded = guarded
        self.pdl = pdl

    @cute.jit
    def __call__(
        self,
        ptrs: tuple,
        strides: tuple,
        m: Int32,
        width: Int32,
        tail_row: Int32,
        stream: cuda.CUstream,
    ):
        blocks_y = (m + ROWS - 1) // ROWS
        _swiglu_kernel(
            ptrs,
            strides,
            m,
            width,
            tail_row,
            self.mode,
            self.guarded,
            self.pdl,
        ).launch(
            grid=(
                (width + 128 * VECS[self.mode] - 1) // (128 * VECS[self.mode]),
                blocks_y,
                1,
            ),
            block=(THREADS, 1, 1),
            stream=stream,
            use_pdl=self.pdl,
        )


_compiled = {}


def _execute(mode, tensors, pdl):
    ptrs = tuple(
        make_ptr(
            BFloat16,
            t.data_ptr(),
            cutlass.AddressSpace.gmem,
            assumed_align=16,
        )
        for t in tensors
    )
    raw_strides = tuple(t.stride(0) for t in tensors)
    narrow = all(0 <= stride <= 0xFFFFFFFF for stride in raw_strides)
    stride_type = Uint32 if narrow else Int64
    strides = tuple(stride_type(stride) for stride in raw_strides)
    m, width = tensors[0].shape
    tail_row = max(0, m - TAIL_BYTES // (2 * width * len(tensors)))
    args = (
        ptrs,
        strides,
        Int32(m),
        Int32(width),
        Int32(tail_row),
        cuda.CUstream(torch.cuda.current_stream().cuda_stream),
    )
    pdl_flag = bool(pdl)
    for guarded in (False, True):
        key = (mode, pdl_flag, narrow, guarded)
        if key not in _compiled:
            _compiled[key] = cute.compile(_Launch(mode, guarded, pdl_flag), *args)
    tile_cols = 128 * VECS[mode]
    guarded = (m % ROWS != 0) or (width % tile_cols != 0)
    _compiled[(mode, pdl_flag, narrow, guarded)](*args)


def run_fwd(a, u, h, *, pdl=False):
    _execute(0, (a, u, h), pdl)


def run_bwd(dh, a, u, da, du, *, pdl=False):
    _execute(1, (a, u, dh, da, du), pdl)


def run_dbl_bwd(dda, ddu, dh, a, u, g_dh, g_a, g_u, *, pdl=False):
    _execute(2, (a, u, dh, dda, ddu, g_dh, g_a, g_u), pdl)


def _pair(x, layout, m, width):
    if layout == 0:
        return x[:, :width], x[:, width:]
    planes = x.view(2, m, width)
    return planes[0], planes[1]


def run(gu, dh, ddgu, gen_code, entry, layout, y, ygu):
    m = gu.shape[0]
    width = gu.shape[1] // 2
    a, u = _pair(gu, layout, m, width)
    if entry == 0:
        run_fwd(a, u, y)
    elif entry == 1:
        da, du = _pair(ygu, layout, m, width)
        run_bwd(dh, a, u, da, du)
    else:
        dda, ddu = _pair(ddgu, layout, m, width)
        g_a, g_u = _pair(ygu, layout, m, width)
        run_dbl_bwd(dda, ddu, dh, a, u, y, g_a, g_u)
