# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import Float32, Int32, Int64
from cutlass.cute.runtime import make_ptr

# One generic device kernel handles every legal M/I and both pair layouts.
# IO_DTYPE is the only I/O precision choice; changing it to BFloat16 leaves the
# fp32 opmath path intact.
IO_DTYPE = Float32
VEC = 2
THREADS = 512
PAIR_GROUP = 128
THREADS_PER_GROUP = PAIR_GROUP // VEC
GROUPS_PER_CTA = THREADS // THREADS_PER_GROUP
CLUSTER_X = 8
# Ampere (cc < 9): no thread-block clusters. The cluster only co-schedules a row's CTAs (no distributed shared memory / cluster barrier inside), so
# launching without it gives the same bits; False on Hopper / Blackwell (unchanged trace). A hardware constant, fixed at import.
NO_CLUSTER = bool(torch.cuda.is_available() and torch.cuda.get_device_capability()[0] < 9)
NEG_LOG2E = -1.4426950408889634
TAIL_BYTES = 64 << 20
POL_NORMAL = 0x1000000000000000
POL_FIRST = 0x12F0000000000000
POL_LAST = 0x14F0000000000000


def _load_vec(ptr, off, policy):
    off = cute.assume(off, divby=VEC)
    src = cute.make_tensor(ptr + off, cute.make_layout((VEC,), stride=(1,)))
    frag = cute.make_rmem_tensor((VEC,), IO_DTYPE)
    atom = cute.make_copy_atom(
        cute.nvgpu.CopyG2ROp(),
        IO_DTYPE,
        num_bits_per_copy=IO_DTYPE.width * VEC,
        load_cache_mode=cute.nvgpu.common.LoadCacheMode.STREAMING,
    )
    cute.copy(atom, src, frag, cache_policy=policy)
    return frag.load().to(Float32)


def _store_vec(ptr, off, value, policy):
    off = cute.assume(off, divby=VEC)
    dst = cute.make_tensor(ptr + off, cute.make_layout((VEC,), stride=(1,)))
    frag = cute.make_rmem_tensor((VEC,), IO_DTYPE)
    frag.store(value.to(IO_DTYPE))
    atom = cute.make_copy_atom(
        cute.nvgpu.CopyR2GOp(),
        IO_DTYPE,
        num_bits_per_copy=IO_DTYPE.width * VEC,
        store_cache_mode=cute.nvgpu.common.StoreCacheMode.GLOBAL,
    )
    cute.copy(atom, frag, dst, cache_policy=policy)


@cute.kernel
def _dbl_kernel(
    p_gu: cute.Pointer,
    p_dh: cute.Pointer,
    p_ddgu: cute.Pointer,
    p_y: cute.Pointer,
    p_ygu: cute.Pointer,
    i: Int32,
    pair_row_stride: Int32,
    pair_block_mask: Int32,
    pair_delta: Int32,
    tail: Int32,
):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, bidy, bidz = cute.arch.block_idx()
    _, grid_y, _ = cute.arch.grid_dim()

    raw_col = (bidx * THREADS + tidx) * VEC
    raw_row = bidy + bidz * grid_y
    col = cutlass.min(raw_col, i - VEC)
    row = raw_row

    # All offsets remain representable in signed Int32 over the declared scope.
    pair_row_base = row * pair_row_stride
    row_i = row * i
    first = pair_row_base + col + (col & pair_block_mask)
    second = first + pair_delta
    load_policy = Int64(POL_NORMAL)
    store_policy = Int64(POL_LAST)
    if row >= tail:
        load_policy = Int64(POL_FIRST)
        store_policy = Int64(POL_NORMAL)

    # Issue every global load before starting the dependent sigmoid chain.
    a = _load_vec(p_gu, first, load_policy)
    u = _load_vec(p_gu, second, load_policy)
    dda = _load_vec(p_ddgu, first, load_policy)
    ddu = _load_vec(p_ddgu, second, load_policy)
    dh = _load_vec(p_dh, row_i + col, load_policy)

    if raw_col < i:
        e = cute.exp2(a * NEG_LOG2E, fastmath=True)
        dda_u = dda * u
        dh_dda = dh * dda
        sig = cute.rcp(e + 1.0, approx=True, ftz=True)
        om = 1.0 - sig
        silu = a * sig
        sp = cute.fma(silu, om, sig)

        _store_vec(p_y, row_i + col, cute.fma(dda_u, sp, ddu * silu), store_policy)
        _store_vec(p_ygu, second, dh_dda * sp, store_policy)
        q = cute.fma(a, om - sig, cute.full_like(a, 2.0))
        spp = (sig * om) * q
        _store_vec(
            p_ygu,
            first,
            dh * cute.fma(dda_u, spp, ddu * sp),
            store_policy,
        )


@cute.jit
def _launch(
    p_gu: cute.Pointer,
    p_dh: cute.Pointer,
    p_ddgu: cute.Pointer,
    p_y: cute.Pointer,
    p_ygu: cute.Pointer,
    m: Int32,
    i: Int32,
    pair_row_stride: Int32,
    pair_block_mask: Int32,
    pair_delta: Int32,
    tail: Int32,
    stream: cuda.CUstream,
):
    blocks_x = cute.ceil_div(i // PAIR_GROUP, GROUPS_PER_CTA)
    grid_x = cute.ceil_div(blocks_x, CLUSTER_X) * CLUSTER_X
    grid_z = cute.ceil_div(m, 65535)
    grid_y = cute.ceil_div(m, grid_z)
    _dbl_kernel(
        p_gu,
        p_dh,
        p_ddgu,
        p_y,
        p_ygu,
        i,
        pair_row_stride,
        pair_block_mask,
        pair_delta,
        tail,
    ).launch(
        grid=(grid_x, grid_y, grid_z),
        block=(THREADS, 1, 1),
        stream=stream,
        min_blocks_per_mp=2,
        **({} if NO_CLUSTER else {"cluster": (CLUSTER_X, 1, 1)}),
    )


_COMPILED = None


def _ptr(t):
    return make_ptr(IO_DTYPE, t.data_ptr(), cute.AddressSpace.gmem, assumed_align=16)


def _stream():
    return cuda.CUstream(torch.cuda.current_stream().cuda_stream)


def launch(gu, dh, ddgu, y, ygu, m, i, pair_row_stride, pair_block_mask, pair_delta):
    """The double backward on pair operands given by their first element: ``first = row * pair_row_stride + col (+ block
    mask term)``, ``second = first + pair_delta`` (elements) for ``gu`` / ``ddgu`` / ``ygu``; ``dh`` and ``y`` are ``(m, i)``
    row-contiguous. ``gu`` / ``ddgu`` / ``ygu`` are the first-half views (or the buffers themselves)."""
    global _COMPILED
    output_bytes_per_row = 3 * (IO_DTYPE.width // 8) * i
    tail = max(0, m - TAIL_BYTES // output_bytes_per_row)
    if _COMPILED is None:
        fake = make_ptr(IO_DTYPE, 0, cute.AddressSpace.gmem, assumed_align=16)
        _COMPILED = cute.compile(
            _launch,
            fake,
            fake,
            fake,
            fake,
            fake,
            Int32(1),
            Int32(128),
            Int32(0),
            Int32(0),
            Int32(0),
            Int32(0),
            cuda.CUstream(0),
        )

    _COMPILED(
        _ptr(gu),
        _ptr(dh),
        _ptr(ddgu),
        _ptr(y),
        _ptr(ygu),
        Int32(m),
        Int32(i),
        Int32(pair_row_stride),
        Int32(pair_block_mask),
        Int32(pair_delta),
        Int32(tail),
        _stream(),
    )


def run(gu, dh, ddgu, gen_code, entry, layout, y, ygu):
    m, i2 = gu.shape
    i = i2 // 2
    pair_layout = int(layout)
    assert int(entry) == 2  # noqa: S101
    if pair_layout not in (0, 2):
        raise ValueError(f"layout {layout} (0 halves, 2 gu128)")
    assert i % 128 == 0  # noqa: S101

    if pair_layout == 0:
        pair_row_stride, pair_block_mask, pair_delta = 2 * i, 0, i
    else:
        pair_row_stride, pair_block_mask, pair_delta = 2 * i, -128, 128
    launch(gu, dh, ddgu, y, ygu, m, i, pair_row_stride, pair_block_mask, pair_delta)
