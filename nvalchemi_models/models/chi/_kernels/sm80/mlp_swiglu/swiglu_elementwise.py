# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Fused SwiGLU forward / backward / double backward for A100 (sm_80) in CuTe DSL.

One launch per entry. Every lane owns one 16-byte packet (8 bf16) of each operand: a half-warp covers 128 columns of
one row, forward/backward use 256-thread CTAs and double-backward uses a 320-thread CTA. The column block is the
fastest grid index. Large forward calls walk their row groups as FWD_WINDOWS interleaved windows (launch order
alternates between the first and second half of the rows), which keeps more DRAM rows busy for the two-buffer stream;
backward and double backward, with three to five buffers already in flight, walk the rows in order. Forward calls whose
output fits in 36 MiB walk rows in order and reserve unused dynamic shared memory to cap residency at 5 CTAs/SM, which
shortens their drain. Backward and
double-backward calls with M*I > 2^25 pipeline four column tiles per CTA through lane-private cp.async stages; the row
groups that write the L2-retained output tail run as one-tile CTAs so the final wave drains quickly. Math is fp32
(sigma from one ex2.approx + one rcp.approx) with a single RNE rounding per output.

L2 policy: the CTAs that write the last TAIL_BYTES of output load with evict_first and store with evict_normal, so
the end-of-kernel L2 holds dirty output lines rather than spent input lines; earlier CTAs load with evict_normal and
store with evict_last (the persisting set-aside then keeps the outputs written just before the tail). evict_first loads
throughout cost steady-state bandwidth.
"""

import cuda.bindings.driver as cuda
import cutlass
import torch
from cutlass import cute
from cutlass.cute.runtime import make_fake_tensor
from cutlass.runtime import make_fake_stream

THREADS = 256
FWD_SHALLOW_THREADS = 384
DBL_THREADS = 320
PACK = 8
LANES_PER_ROW = 16
ROWS_PER_CTA = THREADS // LANES_PER_ROW
FWD_SHALLOW_ROWS_PER_CTA = FWD_SHALLOW_THREADS // LANES_PER_ROW
DBL_ROWS_PER_CTA = DBL_THREADS // LANES_PER_ROW
FWD_WINDOWS = 2
PIPE_TILES = 4
PIPE_STAGES = 2
PIPE_MIN_ELEMS = 1 << 25
FWD_SHALLOW_MAX_ELEMS = 36 << 19  # forward calls whose output (2 B/element) is <= 36 MiB
FWD_SHALLOW_SMEM = 40 << 10  # unused dynamic shared memory: caps residency at 4 CTAs/SM
TAIL_BYTES = 24 << 20
L2_EVICT_NORMAL = 0x1000000000000000
L2_EVICT_FIRST = 0x12F0000000000000
L2_EVICT_LAST = 0x14F0000000000000
NEG_LOG2E = -1.4426950408889634

_compiled = {}


def _classed_views(args, classes):
    """Rebuild views so tensors with equal runtime row strides share one stride symbol."""
    return tuple(
        cute.make_tensor(
            t.iterator, cute.make_layout(t.shape, stride=(args[classes[j]].stride[0], 1))
        )
        for j, t in enumerate(args)
    )


def _packetize(t):
    """View a row-strided (M, I) tensor as (PACK, M, I / PACK)."""
    m, i = t.shape
    i = cute.assume(i, divby=128)
    row_stride = cute.assume(t.stride[0], divby=8)
    return cute.make_tensor(
        t.iterator, cute.make_layout((PACK, m, i // PACK), stride=(1, row_stride, PACK))
    )


def _sigmoid(a):
    return cute.math.rcp(1.0 + cute.math.exp(-a, fastmath=True), approx=True, ftz=True)


def _sigmoid_scalar(a):
    return cute.arch.rcp_approx(1.0 + cute.math.exp2(a * NEG_LOG2E, approx=True, ftz=True))


def _load(src_packet, policy):
    """One 128-bit bf16x8 load with an L2 eviction policy, widened to fp32."""
    frag = cute.make_rmem_tensor((PACK,), cutlass.BFloat16)
    src = cute.make_tensor(src_packet.iterator, cute.make_layout((PACK,)))
    atom = cute.make_copy_atom(cute.nvgpu.CopyG2ROp(), cutlass.BFloat16, num_bits_per_copy=128)
    cute.copy(atom, src, frag, cache_policy=policy)
    return frag.load().to(cutlass.Float32)


def _stage_async(dst_packet, src_packet, policy=None):
    """Stage one lane-owned 16-byte packet from global to shared with cp.async (optional L2 cache policy)."""
    dst = cute.make_tensor(dst_packet.iterator, cute.make_layout((PACK,)))
    src = cute.make_tensor(src_packet.iterator, cute.make_layout((PACK,)))
    atom = cute.make_copy_atom(
        cute.nvgpu.cpasync.CopyG2SOp(), cutlass.BFloat16, num_bits_per_copy=128
    )
    if policy is None:
        cute.copy(atom, src, dst)
    else:
        cute.copy(atom, src, dst, cache_policy=policy)


def _load_smem(src_packet):
    """Load one lane-owned shared packet and widen its exact bf16 values to fp32."""
    frag = cute.make_rmem_tensor((PACK,), cutlass.BFloat16)
    src = cute.make_tensor(src_packet.iterator, cute.make_layout((PACK,)))
    atom = cute.make_copy_atom(cute.nvgpu.CopyS2ROp(), cutlass.BFloat16, num_bits_per_copy=128)
    cute.copy(atom, src, frag)
    return frag.load().to(cutlass.Float32)


def _load_words(src_packet, policy):
    """Load one global bf16x8 packet and retain its four packed words."""
    src = cute.make_tensor(src_packet.iterator, cute.make_layout((PACK,)))
    src_words = cute.recast_tensor(src, cutlass.Uint32)
    frag = cute.make_rmem_tensor((PACK // 2,), cutlass.Uint32)
    atom = cute.make_copy_atom(cute.nvgpu.CopyG2ROp(), cutlass.Uint32, num_bits_per_copy=128)
    cute.copy(atom, src_words, frag, cache_policy=policy)
    return frag.load()


def _load_smem_words(src_packet):
    """Load one shared bf16x8 packet and retain its four packed words."""
    src = cute.make_tensor(src_packet.iterator, cute.make_layout((PACK,)))
    src_words = cute.recast_tensor(src, cutlass.Uint32)
    frag = cute.make_rmem_tensor((PACK // 2,), cutlass.Uint32)
    atom = cute.make_copy_atom(cute.nvgpu.CopyS2ROp(), cutlass.Uint32, num_bits_per_copy=128)
    cute.copy(atom, src_words, frag)
    return frag.load()


def _widen_pair(word):
    """Exactly widen the two bf16 lanes packed in one Uint32."""
    values = cute.make_rmem_tensor((2,), cutlass.Float32)
    values[0] = (word << 16).bitcast(cutlass.Float32)
    values[1] = (word & cutlass.Uint32(0xFFFF0000)).bitcast(cutlass.Float32)
    return values.load()


def _round_pair(value):
    """Round two final fp32 lanes once and retain the packed bf16 result."""
    values = cute.make_rmem_tensor((2,), cutlass.BFloat16)
    values.store(value.to(cutlass.BFloat16))
    return cute.recast_tensor(values, cutlass.Uint32)[0]


def _store(dst_packet, value, policy):
    """Round once to bf16 and store one 128-bit packet with an L2 eviction policy."""
    frag = cute.make_rmem_tensor((PACK,), cutlass.BFloat16)
    frag.store(value.to(cutlass.BFloat16))
    dst = cute.make_tensor(dst_packet.iterator, cute.make_layout((PACK,)))
    atom = cute.make_copy_atom(cute.nvgpu.CopyR2GOp(), cutlass.BFloat16, num_bits_per_copy=128)
    cute.copy(atom, frag, dst, cache_policy=policy)


def _store_words(dst_packet, value, policy):
    """Store four already-rounded packed bf16 pairs as one 128-bit packet."""
    dst = cute.make_tensor(dst_packet.iterator, cute.make_layout((PACK,)))
    dst_words = cute.recast_tensor(dst, cutlass.Uint32)
    atom = cute.make_copy_atom(cute.nvgpu.CopyR2GOp(), cutlass.Uint32, num_bits_per_copy=128)
    cute.copy(atom, value, dst_words, cache_policy=policy)


@cute.kernel
def _fwd_kernel(
    a8: cute.Tensor,
    u8: cute.Tensor,
    h8: cute.Tensor,
    windows: cutlass.Constexpr,
    rows_per_cta: cutlass.Constexpr,
):
    tidx, _, _ = cute.arch.thread_idx()
    col_block, launch_row, _ = cute.arch.block_idx()
    m = a8.shape[1]
    groups = (m + rows_per_cta - 1) // rows_per_cta
    per_window = (groups + windows - 1) // windows
    # Launch order alternates between the windows; a short last window leaves its spare row groups idle.
    row_block = (launch_row % windows) * per_window + launch_row // windows
    row = row_block * rows_per_cta + tidx // LANES_PER_ROW
    if row_block >= groups:
        row = m
    col = col_block * LANES_PER_ROW + tidx % LANES_PER_ROW
    policy = cutlass.Int64(L2_EVICT_NORMAL)
    store_policy = cutlass.Int64(L2_EVICT_LAST)
    # The tail is the last TAIL_BYTES of output in launch order.
    if (per_window * windows - launch_row) * rows_per_cta * (a8.shape[2] * PACK) <= TAIL_BYTES // 2:
        policy = cutlass.Int64(L2_EVICT_FIRST)
        store_policy = cutlass.Int64(L2_EVICT_NORMAL)
    if row < m:
        a = _load(a8[(None, row, col)], policy)
        u = _load(u8[(None, row, col)], policy)
        h = cute.make_rmem_tensor((PACK,), cutlass.Float32)
        for j in cutlass.range_constexpr(PACK):
            sig = _sigmoid_scalar(a[j])
            h[j] = (a[j] * sig) * u[j]
        _store(h8[(None, row, col)], h.load(), store_policy)


@cute.kernel
def _bwd_kernel(
    dh8: cute.Tensor, a8: cute.Tensor, u8: cute.Tensor, da8: cute.Tensor, du8: cute.Tensor
):
    tidx, _, _ = cute.arch.thread_idx()
    col_block, row_block, _ = cute.arch.block_idx()
    m = a8.shape[1]
    row = row_block * ROWS_PER_CTA + tidx // LANES_PER_ROW
    col = col_block * LANES_PER_ROW + tidx % LANES_PER_ROW
    policy = cutlass.Int64(L2_EVICT_NORMAL)
    store_policy = cutlass.Int64(L2_EVICT_LAST)
    if (m - row_block * ROWS_PER_CTA) * (a8.shape[2] * PACK) <= TAIL_BYTES // 4:
        policy = cutlass.Int64(L2_EVICT_FIRST)
        store_policy = cutlass.Int64(L2_EVICT_NORMAL)
    if row < m:
        a = _load(a8[(None, row, col)], policy)
        u = _load(u8[(None, row, col)], policy)
        dh = _load(dh8[(None, row, col)], policy)
        da = cute.make_rmem_tensor((PACK,), cutlass.Float32)
        du = cute.make_rmem_tensor((PACK,), cutlass.Float32)
        for j in cutlass.range_constexpr(PACK):
            sig = _sigmoid_scalar(a[j])
            silu = a[j] * sig
            silu_p = sig + silu * (1.0 - sig)
            da[j] = (dh[j] * u[j]) * silu_p
            du[j] = dh[j] * silu
        _store(da8[(None, row, col)], da.load(), store_policy)
        _store(du8[(None, row, col)], du.load(), store_policy)


@cute.kernel
def _dbl_kernel(
    dda8: cute.Tensor,
    ddu8: cute.Tensor,
    dh8: cute.Tensor,
    a8: cute.Tensor,
    u8: cute.Tensor,
    gdh8: cute.Tensor,
    ga8: cute.Tensor,
    gu8: cute.Tensor,
):
    tidx, _, _ = cute.arch.thread_idx()
    col_block, row_block, _ = cute.arch.block_idx()
    m = a8.shape[1]
    row = row_block * DBL_ROWS_PER_CTA + tidx // LANES_PER_ROW
    col = col_block * LANES_PER_ROW + tidx % LANES_PER_ROW
    policy = cutlass.Int64(L2_EVICT_NORMAL)
    store_policy = cutlass.Int64(L2_EVICT_LAST)
    if (m - row_block * DBL_ROWS_PER_CTA) * (a8.shape[2] * PACK) <= TAIL_BYTES // 6:
        policy = cutlass.Int64(L2_EVICT_FIRST)
        store_policy = cutlass.Int64(L2_EVICT_NORMAL)
    if row < m:
        a = _load(a8[(None, row, col)], policy)
        u = _load(u8[(None, row, col)], policy)
        dh = _load(dh8[(None, row, col)], policy)
        dda = _load(dda8[(None, row, col)], policy)
        ddu = _load(ddu8[(None, row, col)], policy)
        sig = _sigmoid(a)
        one_minus = 1.0 - sig
        silu = a * sig
        silu_p = sig + silu * one_minus  # s' = sigma (1 + a (1 - sigma))
        _store(gu8[(None, row, col)], (dh * dda) * silu_p, store_policy)
        dda_u = dda * u
        _store(gdh8[(None, row, col)], dda_u * silu_p + ddu * silu, store_policy)
        silu_pp = one_minus * (2.0 * silu_p - silu)  # s'' = sigma (1 - sigma) (2 + a (1 - 2 sigma))
        _store(ga8[(None, row, col)], dh * (dda_u * silu_pp + ddu * silu_p), store_policy)


def _dbl_compute_store(a, u, dh, dda, ddu, gdh_packet, ga_packet, gu_packet, store_policy):
    """Compute one double-backward packet and write each result after its last fp32 use."""
    sig = _sigmoid(a)
    one_minus = 1.0 - sig
    silu = a * sig
    silu_p = sig + silu * one_minus
    _store(gu_packet, (dh * dda) * silu_p, store_policy)
    dda_u = dda * u
    _store(gdh_packet, dda_u * silu_p + ddu * silu, store_policy)
    silu_pp = one_minus * (2.0 * silu_p - silu)
    _store(ga_packet, dh * (dda_u * silu_pp + ddu * silu_p), store_policy)


@cute.jit
def _dbl_compute_store_pairs(
    a_words, u_words, dh_words, dda_words, ddu_words, gdh_packet, ga_packet, gu_packet, store_policy
):
    """Process one packed bf16 pair at a time to shorten fp32 live ranges."""
    packed_gu = cute.make_rmem_tensor((PACK // 2,), cutlass.Uint32)
    packed_gdh = cute.make_rmem_tensor((PACK // 2,), cutlass.Uint32)
    packed_ga = cute.make_rmem_tensor((PACK // 2,), cutlass.Uint32)
    for j in cutlass.range_constexpr(PACK // 2):
        a = _widen_pair(a_words[j])
        sig = _sigmoid(a)
        one_minus = 1.0 - sig
        silu = a * sig
        silu_p = sig + silu * one_minus
        dh = _widen_pair(dh_words[j])
        dda = _widen_pair(dda_words[j])
        packed_gu[j] = _round_pair((dh * dda) * silu_p)
        u = _widen_pair(u_words[j])
        dda_u = dda * u
        ddu = _widen_pair(ddu_words[j])
        packed_gdh[j] = _round_pair(dda_u * silu_p + ddu * silu)
        silu_pp = one_minus * (2.0 * silu_p - silu)
        packed_ga[j] = _round_pair(dh * (dda_u * silu_pp + ddu * silu_p))
    _store_words(gu_packet, packed_gu, store_policy)
    _store_words(gdh_packet, packed_gdh, store_policy)
    _store_words(ga_packet, packed_ga, store_policy)


def _stage_dbl(sbuf, tidx, stage, row, col, dh8, a8, u8, policy):
    """Issue the three staged double-backward input packets of one tile."""
    _stage_async(sbuf[(None, tidx, stage, 0)], a8[(None, row, col)], policy)
    _stage_async(sbuf[(None, tidx, stage, 1)], u8[(None, row, col)], policy)
    _stage_async(sbuf[(None, tidx, stage, 2)], dh8[(None, row, col)], policy)


def _bwd_compute_store(a, u, dh, da_packet, du_packet, store_policy):
    """Compute one backward packet and store both outputs."""
    sig = _sigmoid(a)
    silu = a * sig
    silu_p = sig + silu * (1.0 - sig)
    _store(da_packet, (dh * u) * silu_p, store_policy)
    _store(du_packet, dh * silu, store_policy)


@cute.kernel
def _bwd_pipe_kernel(
    dh8: cute.Tensor,
    a8: cute.Tensor,
    u8: cute.Tensor,
    da8: cute.Tensor,
    du8: cute.Tensor,
    bulk_groups: cutlass.Int32,
):
    tidx, _, _ = cute.arch.thread_idx()
    col_block, launch_row, _ = cute.arch.block_idx()
    m = a8.shape[1]
    width = a8.shape[2]
    sub = tidx // LANES_PER_ROW
    lane = tidx % LANES_PER_ROW
    # Lane-private staging of a and u: each thread reads back only what it copied, so no barrier is needed.
    smem_layout = cute.make_layout(
        (PACK, THREADS, PIPE_STAGES, 2),
        stride=(1, PACK, PACK * THREADS, PACK * THREADS * PIPE_STAGES),
    )
    smem = cutlass.utils.SmemAllocator()
    sbuf = smem.allocate_tensor(
        element_type=cutlass.BFloat16, layout=smem_layout, byte_alignment=16
    )
    if launch_row < bulk_groups:
        # Bulk rows: PIPE_TILES column tiles per CTA through a PIPE_STAGES-deep cp.async pipeline. Every group is
        # committed (possibly empty) so the wait counts stay static for partial column tiles.
        row = launch_row * ROWS_PER_CTA + sub
        col = col_block * (PIPE_TILES * LANES_PER_ROW) + lane
        policy = cutlass.Int64(L2_EVICT_NORMAL)
        store_policy = cutlass.Int64(L2_EVICT_LAST)
        if row < m:
            for p in cutlass.range_constexpr(PIPE_STAGES - 1):
                c = col + p * LANES_PER_ROW
                if c < width:
                    _stage_async(sbuf[(None, tidx, p % PIPE_STAGES, 0)], a8[(None, row, c)], policy)
                    _stage_async(sbuf[(None, tidx, p % PIPE_STAGES, 1)], u8[(None, row, c)], policy)
                cute.arch.cp_async_commit_group()
            for t in cutlass.range_constexpr(PIPE_TILES):
                nxt = t + PIPE_STAGES - 1
                if cutlass.const_expr(nxt < PIPE_TILES):
                    c = col + nxt * LANES_PER_ROW
                    if c < width:
                        _stage_async(
                            sbuf[(None, tidx, nxt % PIPE_STAGES, 0)], a8[(None, row, c)], policy
                        )
                        _stage_async(
                            sbuf[(None, tidx, nxt % PIPE_STAGES, 1)], u8[(None, row, c)], policy
                        )
                    cute.arch.cp_async_commit_group()
                cute.arch.cp_async_wait_group(min(PIPE_TILES - 1 - t, PIPE_STAGES - 1))
                c = col + t * LANES_PER_ROW
                if c < width:
                    dh = _load(dh8[(None, row, c)], policy)
                    a = _load_smem(sbuf[(None, tidx, t % PIPE_STAGES, 0)])
                    u = _load_smem(sbuf[(None, tidx, t % PIPE_STAGES, 1)])
                    _bwd_compute_store(
                        a, u, dh, da8[(None, row, c)], du8[(None, row, c)], store_policy
                    )
    else:
        # Final wave (the L2-retained output tail): one tile per CTA so the drain stays short.
        rg = bulk_groups + (launch_row - bulk_groups) // PIPE_TILES
        row = rg * ROWS_PER_CTA + sub
        c = (
            col_block * PIPE_TILES + (launch_row - bulk_groups) % PIPE_TILES
        ) * LANES_PER_ROW + lane
        policy = cutlass.Int64(L2_EVICT_FIRST)
        if row < m:
            if c < width:
                a = _load(a8[(None, row, c)], policy)
                u = _load(u8[(None, row, c)], policy)
                dh = _load(dh8[(None, row, c)], policy)
                _bwd_compute_store(
                    a,
                    u,
                    dh,
                    da8[(None, row, c)],
                    du8[(None, row, c)],
                    cutlass.Int64(L2_EVICT_NORMAL),
                )


@cute.kernel
def _dbl_pipe_kernel(
    dda8: cute.Tensor,
    ddu8: cute.Tensor,
    dh8: cute.Tensor,
    a8: cute.Tensor,
    u8: cute.Tensor,
    gdh8: cute.Tensor,
    ga8: cute.Tensor,
    gu8: cute.Tensor,
    bulk_groups: cutlass.Int32,
):
    tidx, _, _ = cute.arch.thread_idx()
    col_block, launch_row, _ = cute.arch.block_idx()
    m = a8.shape[1]
    width = a8.shape[2]
    sub = tidx // LANES_PER_ROW
    lane = tidx % LANES_PER_ROW
    # Lane-private staging of a, u and dh; pairwise dda/ddu loads keep their fp32 live ranges short.
    smem_layout = cute.make_layout(
        (PACK, THREADS, PIPE_STAGES, 3),
        stride=(1, PACK, PACK * THREADS, PACK * THREADS * PIPE_STAGES),
    )
    smem = cutlass.utils.SmemAllocator()
    sbuf = smem.allocate_tensor(
        element_type=cutlass.BFloat16, layout=smem_layout, byte_alignment=16
    )
    if launch_row < bulk_groups:
        row = launch_row * ROWS_PER_CTA + sub
        col = col_block * (PIPE_TILES * LANES_PER_ROW) + lane
        policy = cutlass.Int64(L2_EVICT_NORMAL)
        store_policy = cutlass.Int64(L2_EVICT_LAST)
        if row < m:
            for p in cutlass.range_constexpr(PIPE_STAGES - 1):
                c = col + p * LANES_PER_ROW
                if c < width:
                    _stage_dbl(sbuf, tidx, p % PIPE_STAGES, row, c, dh8, a8, u8, policy)
                cute.arch.cp_async_commit_group()
            for t in cutlass.range_constexpr(PIPE_TILES):
                nxt = t + PIPE_STAGES - 1
                if cutlass.const_expr(nxt < PIPE_TILES):
                    c = col + nxt * LANES_PER_ROW
                    if c < width:
                        _stage_dbl(sbuf, tidx, nxt % PIPE_STAGES, row, c, dh8, a8, u8, policy)
                    cute.arch.cp_async_commit_group()
                cute.arch.cp_async_wait_group(min(PIPE_TILES - 1 - t, PIPE_STAGES - 1))
                c = col + t * LANES_PER_ROW
                if c < width:
                    ddu_words = _load_words(ddu8[(None, row, c)], policy)
                    a_words = _load_smem_words(sbuf[(None, tidx, t % PIPE_STAGES, 0)])
                    u_words = _load_smem_words(sbuf[(None, tidx, t % PIPE_STAGES, 1)])
                    dh_words = _load_smem_words(sbuf[(None, tidx, t % PIPE_STAGES, 2)])
                    dda_words = _load_words(dda8[(None, row, c)], policy)
                    _dbl_compute_store_pairs(
                        a_words,
                        u_words,
                        dh_words,
                        dda_words,
                        ddu_words,
                        gdh8[(None, row, c)],
                        ga8[(None, row, c)],
                        gu8[(None, row, c)],
                        store_policy,
                    )
    else:
        rg = bulk_groups + (launch_row - bulk_groups) // PIPE_TILES
        row = rg * ROWS_PER_CTA + sub
        c = (
            col_block * PIPE_TILES + (launch_row - bulk_groups) % PIPE_TILES
        ) * LANES_PER_ROW + lane
        policy = cutlass.Int64(L2_EVICT_FIRST)
        if row < m:
            if c < width:
                a = _load(a8[(None, row, c)], policy)
                u = _load(u8[(None, row, c)], policy)
                dh = _load(dh8[(None, row, c)], policy)
                dda = _load(dda8[(None, row, c)], policy)
                ddu = _load(ddu8[(None, row, c)], policy)
                _dbl_compute_store(
                    a,
                    u,
                    dh,
                    dda,
                    ddu,
                    gdh8[(None, row, c)],
                    ga8[(None, row, c)],
                    gu8[(None, row, c)],
                    cutlass.Int64(L2_EVICT_NORMAL),
                )


@cute.jit
def _pipe_split(m: cutlass.Int32, packets_per_row: cutlass.Int32, tail_elems: cutlass.Constexpr):
    """Row groups before the L2 output tail run pipelined; each tail row group becomes PIPE_TILES one-tile CTAs."""
    groups = (m + ROWS_PER_CTA - 1) // ROWS_PER_CTA
    tail_rows = tail_elems // (packets_per_row * PACK)
    bulk_groups = groups - (tail_rows + ROWS_PER_CTA - 1) // ROWS_PER_CTA
    if bulk_groups < 0:
        bulk_groups = 0
    return bulk_groups, bulk_groups + (groups - bulk_groups) * PIPE_TILES


def _grid(x8, rows_per_cta):
    m, packets_per_row = x8.shape[1], x8.shape[2]
    return (packets_per_row // LANES_PER_ROW, cute.ceil_div(m, rows_per_cta), 1)


def _fwd_grid(x8, windows, rows_per_cta):
    m, packets_per_row = x8.shape[1], x8.shape[2]
    groups = cute.ceil_div(m, rows_per_cta)
    return (packets_per_row // LANES_PER_ROW, cute.ceil_div(groups, windows) * windows, 1)


@cute.jit
def _launch_fwd(
    a: cute.Tensor,
    u: cute.Tensor,
    h: cute.Tensor,
    classes: cutlass.Constexpr,
    stream: cuda.CUstream,
):
    a_v, u_v, h_v = _classed_views((a, u, h), classes)
    a8, u8, h8 = _packetize(a_v), _packetize(u_v), _packetize(h_v)
    # Outputs small enough to stay mostly in L2 make the call read-bound; fewer resident CTAs per SM shorten its
    # drain. Larger calls keep full occupancy.
    if cutlass.Int64(a8.shape[1]) * cutlass.Int64(a8.shape[2] * PACK) <= FWD_SHALLOW_MAX_ELEMS:
        _fwd_kernel(a8, u8, h8, FWD_WINDOWS, FWD_SHALLOW_ROWS_PER_CTA).launch(
            grid=_fwd_grid(a8, FWD_WINDOWS, FWD_SHALLOW_ROWS_PER_CTA),
            block=(FWD_SHALLOW_THREADS, 1, 1),
            smem=FWD_SHALLOW_SMEM,
            stream=stream,
        )
    else:
        _fwd_kernel(a8, u8, h8, FWD_WINDOWS, ROWS_PER_CTA).launch(
            grid=_fwd_grid(a8, FWD_WINDOWS, ROWS_PER_CTA), block=(THREADS, 1, 1), stream=stream
        )


@cute.jit
def _launch_bwd(
    dh: cute.Tensor,
    a: cute.Tensor,
    u: cute.Tensor,
    da: cute.Tensor,
    du: cute.Tensor,
    classes: cutlass.Constexpr,
    stream: cuda.CUstream,
):
    dh_v, a_v, u_v, da_v, du_v = _classed_views((dh, a, u, da, du), classes)
    dh8, a8, u8 = _packetize(dh_v), _packetize(a_v), _packetize(u_v)
    da8, du8 = _packetize(da_v), _packetize(du_v)
    m, packets_per_row = a8.shape[1], a8.shape[2]
    # Larger calls: pipelined bulk rows plus a one-tile-per-CTA final wave; small calls keep one packet per lane.
    if cutlass.Int64(m) * cutlass.Int64(packets_per_row * PACK) > PIPE_MIN_ELEMS:
        bulk_groups, launch_rows = _pipe_split(m, packets_per_row, TAIL_BYTES // 4)
        _bwd_pipe_kernel(dh8, a8, u8, da8, du8, bulk_groups).launch(
            grid=(cute.ceil_div(packets_per_row // LANES_PER_ROW, PIPE_TILES), launch_rows, 1),
            block=(THREADS, 1, 1),
            stream=stream,
        )
    else:
        _bwd_kernel(dh8, a8, u8, da8, du8).launch(
            grid=_grid(a8, ROWS_PER_CTA), block=(THREADS, 1, 1), stream=stream
        )


@cute.jit
def _launch_dbl(
    dda: cute.Tensor,
    ddu: cute.Tensor,
    dh: cute.Tensor,
    a: cute.Tensor,
    u: cute.Tensor,
    g_dh: cute.Tensor,
    g_a: cute.Tensor,
    g_u: cute.Tensor,
    classes: cutlass.Constexpr,
    stream: cuda.CUstream,
):
    v = [_packetize(t) for t in _classed_views((dda, ddu, dh, a, u, g_dh, g_a, g_u), classes)]
    m, packets_per_row = v[3].shape[1], v[3].shape[2]
    # Larger calls: pipelined bulk rows plus a one-tile-per-CTA final wave; small calls keep one packet per lane.
    if cutlass.Int64(m) * cutlass.Int64(packets_per_row * PACK) > PIPE_MIN_ELEMS:
        bulk_groups, launch_rows = _pipe_split(m, packets_per_row, TAIL_BYTES // 6)
        _dbl_pipe_kernel(*v, bulk_groups).launch(
            grid=(cute.ceil_div(packets_per_row // LANES_PER_ROW, PIPE_TILES), launch_rows, 1),
            block=(THREADS, 1, 1),
            stream=stream,
        )
    else:
        _dbl_kernel(*v).launch(
            grid=_grid(v[3], DBL_ROWS_PER_CTA), block=(DBL_THREADS, 1, 1), stream=stream
        )


_LAUNCHERS = (_launch_fwd, _launch_bwd, _launch_dbl)


def _stride_classes(tensors):
    """Equal-row-stride classes: (M, I) views sharing a row stride share one runtime stride symbol."""
    strides = tuple(t.stride(0) for t in tensors)
    return tuple(strides.index(s) for s in strides)


def _fake_tensors(classes):
    m = cute.sym_int()
    width = cute.sym_int(divisibility=128)
    stride_symbols = {c: cute.sym_int64(divisibility=8) for c in set(classes)}
    return tuple(
        make_fake_tensor(cutlass.BFloat16, (m, width), (stride_symbols[c], 1), assumed_align=16)
        for c in classes
    )


def _launch(entry, tensors):
    """Compile once per (entry, row-stride class); M, I and the strides stay runtime values."""
    classes = _stride_classes(tensors)
    key = (entry, classes)
    fn = _compiled.get(key)
    if fn is None:
        fn = cute.compile(
            _LAUNCHERS[entry],
            *_fake_tensors(classes),
            classes,
            make_fake_stream(),
            options="--enable-tvm-ffi",
        )
        _compiled[key] = fn
    fn(*tensors, cuda.CUstream(torch.cuda.current_stream().cuda_stream))


def run_fwd(a, u, h, *, pdl=False):
    """h = silu(a) u. ``pdl`` is accepted and ignored on sm_80 (no griddepcontrol)."""
    _launch(0, (a, u, h))


def run_bwd(dh, a, u, da, du, *, pdl=False):
    """da = dh u s'(a), du = dh s(a). ``pdl`` is accepted and ignored on sm_80."""
    _launch(1, (dh, a, u, da, du))


def run_dbl_bwd(dda, ddu, dh, a, u, g_dh, g_a, g_u, *, pdl=False):
    """g_dh = dda u s' + ddu s, g_a = dh (dda u s'' + ddu s'), g_u = dh dda s'. ``pdl`` is ignored on sm_80."""
    _launch(2, (dda, ddu, dh, a, u, g_dh, g_a, g_u))


def _pair(x, layout, i):
    if int(layout) == 0:  # halves: X[:, :I] | X[:, I:]
        return x[:, :i], x[:, i:]
    if int(layout) == 1:  # planes: X.view(2, M, I)[0] | [1]
        planes = x.view(2, x.shape[0], i)
        return planes[0], planes[1]
    raise ValueError("layout must be 0 (halves) or 1 (planes)")


def run(gu, dh, ddgu, gen_code, entry, layout, y, ygu):
    i = gu.shape[1] // 2
    a, u = _pair(gu, layout, i)
    e = int(entry)
    if e == 0:
        run_fwd(a, u, y)
    elif e == 1:
        da, du = _pair(ygu, layout, i)
        run_bwd(dh, a, u, da, du)
    elif e == 2:
        dda, ddu = _pair(ddgu, layout, i)
        g_a, g_u = _pair(ygu, layout, i)
        run_dbl_bwd(dda, ddu, dh, a, u, y, g_a, g_u)
    else:
        raise ValueError("entry must be 0, 1 or 2")
