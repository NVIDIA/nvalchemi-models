# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""UMA-S post-reduce inverse-Wigner + Conv1 gate adjoint (FP32, SM90a, CuTe DSL).

Thread-per-channel design: a 128-thread CTA owns one channel per thread and
keeps the current target's 111 aggregate-gradient values for that channel in
registers.  Persistent CTAs walk balanced contiguous edge ranges of the
target-sorted CSR, reloading the register-resident aggregate rows whenever the
target changes. Immutable GA block metadata packs four byte-sized indices per
32-bit word, retaining the original natural GA staging and exact per-field
values. Two six-bit Wigner copy IDs per thread are packed into the existing
metadata table; startup reads them volatile from global memory, while refills
read them volatile from shared memory after publication. Affine shared copy
destinations remain unchanged, with no persistent source/destination state. A host metadata-only compile specialization selects 64-bit
global payload offsets when edge or target row strides exceed signed32 range;
small shapes retain the exact original signed32 payload arithmetic. CSR and
loop IDs remain signed32, with widened temporary search arithmetic.

Raw output stores retire each complete source class while keeping all 35 Wigner
partials for the original butterfly. This shortens dX/input live ranges and
spreads output memory traffic across the computation.

Wigner gradients are reduced across the 128 channels with a transposed
shuffle butterfly per warp plus a 4-warp shared-memory sum.  The 35 entries
fall into three classes whose terms use identical source rows (rows 0-2: the
9 bias entries, rows 3-6: 16 entries, rows 7-8: 10 entries).  Inside a class
every lane may accumulate its entries in a lane-dependent slot order, provided
its aggregate registers and Wigner values follow the same permutation.  Lanes
permute slots by XOR with lane bits 4, 3 and 2, so the first three butterfly levels
exchange matching slots directly and need no select instructions.
"""

import cutlass
import cutlass.cute as cute
import cutlass.experimental.primitives as prims
from cuda.bindings.driver import CUstream
from cutlass.memory import SmemAllocator

from nvalchemi_models.models.uma._kernels.common.post_reduce_backward import _copy_async

from ..common.row_scaling import row_scale_from_amax
from .post_reduce_backward_layout import (
    _CLASS_BASE,
    _CLASS_OF_SLOT,
    _CLASS_SROWS,
    _CLASSES,
    _ENT,
    _FIDX,
    _FINAL,
    _FINAL_LOC,
    _FLAT,
    _LEVELS,
    NBIAS,
    _slot_entry,
)

CH = 128
ROWS = 9
NBLK = 111
NW = 35
THREADS = 128
WARPS = 4
STAGES = 4
GA_FLOATS = NBLK * CH
GN_FLOATS = ROWS * CH
W_OFF = (ROWS + 3) * CH
WVAR = 40  # Class-padded coefficient layout: (12,16,12), four low-bit variants.
STAGE_FLOATS = W_OFF + 4 * WVAR
RSLOTS = 40
FIN = (NW + 3) // 4  # Wigner entries finished per warp


# Only35 of the64 final butterfly values are complete reductions. Compact
# the24 live val0 lanes and11 live val1 lanes into separate conflict-free
# store ranges, without changing any arithmetic or channel association.
_VAL1_LANES = (0, 2, 4, 8, 10, 12, 16, 18, 20, 24, 28)
_VAL1_COMPACT = {lane: 24 + rank for rank, lane in enumerate(_VAL1_LANES)}
_COMPACT_FINAL_LOC = {
    entry: ((owner // 2) - (owner // 2 >> 2) if owner % 2 == 0 else _VAL1_COMPACT[owner // 2])
    for entry, owner in _FINAL_LOC.items()
}
if not (sorted(_COMPACT_FINAL_LOC.values()) == list(range(NW))):
    raise RuntimeError("invalid post-reduction lane mapping")
if not (
    sorted(owner // 2 for owner in _FINAL_LOC.values() if owner % 2 == 0)
    == [lane for lane in range(32) if lane % 4 != 3]
):
    raise RuntimeError("invalid post-reduction lane mapping")
if not (sorted(owner // 2 for owner in _FINAL_LOC.values() if owner % 2 == 1) == list(_VAL1_LANES)):
    raise RuntimeError("invalid post-reduction lane mapping")


# Constant lookup table (input independent): four aggregate block indices
# packed into each 32-bit word per variant, Wigner staging copies, bias rows.
TAB_GA = 0
GA_WORDS = (NBLK + 3) // 4
TAB_W = 8 * GA_WORDS
NCOPY = 4 * WVAR  # Source-only descriptors for all160 affine destinations.
TAB_B = TAB_W + NCOPY
TAB_RED = TAB_B + 8 * NBIAS
TAB_LEN = TAB_RED + 32
_W_CLASS_BASE = (0, 12, 28)
_W_PADDING = (9, 10, 11, 38, 39)
_RED_VAL1_SLOT = [_VAL1_COMPACT.get(lane, NW) for lane in range(32)]
TAB_FIN_SLOT = TAB_LEN + 4 * len(_W_PADDING)
TAB_PAD = (TAB_FIN_SLOT + NW + THREADS - 1) // THREADS * THREADS


def _table():
    t = [0] * TAB_PAD
    for k in range(NCOPY):
        t[TAB_W + k] = -1
    for x in range(8):
        for f, (j, p) in enumerate(_FLAT):
            block = _ENT[_slot_entry(x, j)]["blocks"][p]
            word = TAB_GA + x * GA_WORDS + f // 4
            t[word] |= block << (8 * (f % 4))
        if x < 4:
            for j in range(NW):
                c = _CLASS_OF_SLOT[j]
                packed = _W_CLASS_BASE[c] + j - _CLASS_BASE[c]
                t[TAB_W + x * WVAR + packed] = _slot_entry(x, j)
        for j in range(NBIAS):
            row, deg = _ENT[_slot_entry(x, j)]["bias"]
            t[TAB_B + x * NBIAS + j] = row * 4 + deg
    t[TAB_RED : TAB_RED + 32] = _RED_VAL1_SLOT
    for x in range(4):
        for k, pad in enumerate(_W_PADDING):
            t[TAB_LEN + 5 * x + k] = x * WVAR + pad
    for entry in range(NW):
        t[TAB_FIN_SLOT + entry] = _COMPACT_FINAL_LOC[entry]
    # Pack this thread's first and optional second affine Wigner source IDs
    # only after every original metadata descriptor has been materialized.
    # The unused32 trailing W words retain their old values but are never read.
    for tid in range(THREADS):
        source1 = t[TAB_W + tid]
        source2 = t[TAB_W + THREADS + tid] if tid < NCOPY - THREADS else -1
        t[TAB_W + tid] = (63 if source1 < 0 else source1) | ((63 if source2 < 0 else source2) << 6)
    return t


_TABLE = _table()


@cute.jit
def _slot_of(j: cutlass.Int32) -> cutlass.Int32:
    s = cutlass.Int32(_COMPACT_FINAL_LOC[0])
    for jj in cutlass.range_constexpr(1, NW):
        if j == jj:
            s = cutlass.Int32(_COMPACT_FINAL_LOC[jj])
    return s


def _mul_rn(a, b):
    return cute.mul(a, b, rounding=cute.RoundingMode.NEAREST_EVEN, ftz=False)


def _store_raw(pointer, value):
    prims.store_ext(value.ir_value(), pointer, l2_cache_hint=cutlass.Int64(0x14F0000000000000))


def _add_rn(a, b):
    return cute.add(a, b, rounding=cute.RoundingMode.NEAREST_EVEN, ftz=False)


def _acc_rn(acc, a, b):
    return cute.fma(a, b, acc, rounding=cute.RoundingMode.NEAREST_EVEN, ftz=False)


def _sel(cond, a, b):
    return cutlass.Float32(cutlass.select_(cond, a, b))


def _butterfly(part, lane):
    vals = {j: part[j] for j in range(NW)}
    for off, ops in _LEVELS:
        upper = (lane & off) != 0
        new = {}
        for op in ops:
            a = vals[op[1]]
            if op[0] == "free":
                new[op[1]] = _add_rn(a, cute.arch.shuffle_sync_bfly(vals[op[2]], offset=off))
            elif op[0] == "fsel":
                b = vals[op[2]]
                send = _sel(upper, a, b)
                keep = _sel(upper, b, a)
                new[op[1]] = _add_rn(keep, cute.arch.shuffle_sync_bfly(send, offset=off))
            else:
                new[op[1]] = _add_rn(a, cute.arch.shuffle_sync_bfly(a, offset=off))
        vals = new
    return [vals[j] for j in _FINAL]


def _ga_block_index(sTab, tab_ga, f):
    # f is a trace-time Python field index. Neighboring fields share one
    # immutable 32-bit metadata word, allowing load CSE within target reloads.
    packed = sTab[(tab_ga + f // 4,)]
    return (packed >> (8 * (f % 4))) & 127


def _offset_index(x, wide):
    """Trace-time width selection; the small-shape path returns x unchanged."""
    if wide:
        return cutlass.Int64(x)
    return x


def _load4(src):
    f = cute.make_rmem_tensor((4,), cutlass.Float32)
    cute.autovec_copy(src, f)
    return [f[i] for i in range(4)]


STAGE_FLOATS1 = W_OFF + 4 * WVAR


@cute.jit
def _issue_edge(
    mAct: cute.Tensor,
    mAux: cute.Tensor,
    mW: cute.Tensor,
    sStage: cute.Tensor,
    e: cutlass.Int32,
    soff: cutlass.Int32,
    t4: cutlass.Int32,
    warp: cutlass.Int32,
    tid: cutlass.Int32,
    descriptors: cute.Tensor,
    shared_descriptors: cutlass.Constexpr,
    wide_offsets: cutlass.Constexpr,
):
    """Three 16-byte chunks of the edge row per thread plus two Wigner word copies.

    Global element offsets widen before multiplication; shared offsets and
    traversal IDs remain signed32."""
    # Startup has not published sTab yet, so its calls use volatile GMEM
    # metadata. Main-loop refills use volatile shared metadata, keeping copy
    # source IDs and derived addresses out of long-lived loop registers.
    if cutlass.const_expr(shared_descriptors):
        packed = prims.load_ext(
            descriptors.iterator + TAB_W + tid,
            dtype=cutlass.Int32,
            order=prims.MemOrder.VOLATILE,
            shared_space=prims.SharedSpace.shared_cta,
        )
    else:
        packed = prims.load_ext(
            descriptors.iterator + TAB_W + tid, dtype=cutlass.Int32, order=prims.MemOrder.VOLATILE
        )
    dst = sStage.iterator + (soff + t4)
    global_edge = _offset_index(e, wide_offsets)
    src = mAct.iterator + (global_edge * (ROWS * CH) + t4)
    _copy_async(dst, src, 16, "cg")
    _copy_async(dst + 4 * THREADS, src + 4 * THREADS, 16, "cg")
    # Chunk 256 + tid: warp 0 finishes the activations, warps 1-3 copy auxiliary.
    if warp == 0:
        _copy_async(dst + 8 * THREADS, src + 8 * THREADS, 16, "cg")
    else:
        _copy_async(
            dst + 8 * THREADS, mAux.iterator + (global_edge * (3 * CH) + t4 - 4 * 32), 16, "cg"
        )
    wrow = global_edge * NW
    source1 = packed & 63
    source2 = (packed >> 6) & 63
    if source1 < NW:
        _copy_async(sStage.iterator + soff + W_OFF + tid, mW.iterator + wrow + source1, 4, "ca")
    # Only threads0:32 have a valid second source; 63 predicates every other
    # thread and each padding destination before any memory access.
    if source2 < NW:
        _copy_async(
            sStage.iterator + soff + W_OFF + THREADS + tid, mW.iterator + wrow + source2, 4, "ca"
        )


@cute.jit
def _issue_target(
    mGA: cute.Tensor,
    mGN: cute.Tensor,
    sGA: cute.Tensor,
    sGN: cute.Tensor,
    t: cutlass.Int32,
    tid: cutlass.Int32,
    wide_offsets: cutlass.Constexpr,
):
    """Stage one target's aggregate rows and grad_node rows into shared memory."""
    global_target = _offset_index(t, wide_offsets)
    ga_base = global_target * GA_FLOATS
    gn_base = global_target * GN_FLOATS
    for i in cutlass.range_constexpr((GA_FLOATS // 4 + THREADS - 1) // THREADS):
        k = tid + i * THREADS
        if cutlass.const_expr((i + 1) * THREADS <= GA_FLOATS // 4):
            _copy_async(sGA.iterator + 4 * k, mGA.iterator + (ga_base + 4 * k), 16, "cg")
        else:
            if k < GA_FLOATS // 4:
                _copy_async(sGA.iterator + 4 * k, mGA.iterator + (ga_base + 4 * k), 16, "cg")
    for i in cutlass.range_constexpr((GN_FLOATS // 4 + THREADS - 1) // THREADS):
        k = tid + i * THREADS
        if cutlass.const_expr((i + 1) * THREADS <= GN_FLOATS // 4):
            _copy_async(sGN.iterator + 4 * k, mGN.iterator + (gn_base + 4 * k), 16, "cg")
        else:
            if k < GN_FLOATS // 4:
                _copy_async(sGN.iterator + 4 * k, mGN.iterator + (gn_base + 4 * k), 16, "cg")


@cute.jit
def _find_target(
    mRP: cute.Tensor, x: cutlass.Int32, lo0: cutlass.Int32, hi0: cutlass.Int32, lane: cutlass.Int32
) -> cutlass.Int32:
    """32-ary warp ballot search: last t in [lo0, hi0) with rp[t] <= x (rp[lo0] <= x)."""
    lo = lo0
    hi = hi0
    while hi - lo > 1:
        step = cutlass.Int32((cutlass.Int64(hi) - cutlass.Int64(lo) + 31) // 32)
        pos = cutlass.Int64(lo) + cutlass.Int64(lane) * cutlass.Int64(step)
        hit = cutlass.Int32(0)
        if pos < hi:
            if mRP[(pos,)] <= x:
                hit = cutlass.Int32(1)
        cnt = cute.arch.popc(cute.arch.vote_ballot_sync(hit != 0))
        lo = lo + (cnt - 1) * step
        hi = cutlass.Int32(cutlass.min(cutlass.Int64(lo) + cutlass.Int64(step), cutlass.Int64(hi)))
    return lo


@cute.jit
def _locate(
    mRP: cute.Tensor,
    x: cutlass.Int32,
    t_floor: cutlass.Int32,
    num_nodes: cutlass.Int32,
    num_edges: cutlass.Int32,
    lane: cutlass.Int32,
):
    """Owner t of edge x (rp[t] <= x < rp[t + 1], t >= t_floor) and rp[t], rp[t + 1].

    One 32-wide window around the proportional guess usually brackets x; the
    ballot search covers skewed degree distributions."""
    g = cutlass.Int32(
        cutlass.Float32(x) * (cutlass.Float32(num_nodes) / cutlass.Float32(num_edges))
    )
    base = cutlass.max(cutlass.min(g - 8, num_nodes - 32), t_floor)
    pos = base + lane
    v = mRP[(cutlass.min(pos, num_nodes),)]
    hit = cutlass.Int32(0)
    if pos < num_nodes:
        if v <= x:
            hit = cutlass.Int32(1)
    cnt = cute.arch.popc(cute.arch.vote_ballot_sync(hit != 0))
    t = base + cnt - 1
    rb = cute.arch.shuffle_sync(v, cutlass.max(cnt - 1, 0))
    re = cute.arch.shuffle_sync(v, cutlass.min(cnt, 31))
    if cnt == 0 or cnt == 32:
        lo = t_floor
        hi = base
        if cnt == 32:
            lo = base + 31
            hi = num_nodes
        t = _find_target(mRP, x, lo, hi, lane)
        rb = mRP[(t,)]
        re = mRP[(t + 1,)]
    return t, rb, re


def _store_raw_max(dst, value, row_max_bits, emit_row_scale):
    _store_raw(dst, value)
    if cutlass.const_expr(emit_row_scale):
        row_max_bits = cutlass.max(
            row_max_bits, value.bitcast(cutlass.Uint32) & cutlass.Uint32(0x7FFFFFFF)
        )
    return row_max_bits


class _PostReduceGate:
    def __init__(
        self,
        *,
        grid_cap: int,
        stages: int = STAGES,
        wide_offsets: bool = False,
        emit_row_scale: bool = False,
    ):
        self.grid_cap = grid_cap
        self.stages = stages
        self.wide_offsets = wide_offsets
        self.emit_row_scale = emit_row_scale

    @cute.jit
    def __call__(
        self,
        mGA: cute.Tensor,
        mGN: cute.Tensor,
        mAct: cute.Tensor,
        mBias: cute.Tensor,
        mW: cute.Tensor,
        mRP: cute.Tensor,
        mAux: cute.Tensor,
        mRaw0: cute.Tensor,
        mRaw1: cute.Tensor,
        mRaw2: cute.Tensor,
        mGW: cute.Tensor,
        mTab: cute.Tensor,
        stream: CUstream,
        mRowScale=None,
    ):
        grid_x = cutlass.max(1, cutlass.min(mAct.shape[0], self.grid_cap))
        self.kernel(
            mGA, mGN, mAct, mBias, mW, mRP, mAux, mRaw0, mRaw1, mRaw2, mGW, mTab, mRowScale
        ).launch(grid=[grid_x, 1, 1], block=[THREADS, 1, 1], stream=stream)

    @cute.kernel
    def kernel(
        self,
        mGA: cute.Tensor,
        mGN: cute.Tensor,
        mAct: cute.Tensor,
        mBias: cute.Tensor,
        mW: cute.Tensor,
        mRP: cute.Tensor,
        mAux: cute.Tensor,
        mRaw0: cute.Tensor,
        mRaw1: cute.Tensor,
        mRaw2: cute.Tensor,
        mGW: cute.Tensor,
        mTab: cute.Tensor,
        mRowScale,
    ):
        emit_row_scale = self.emit_row_scale
        S = self.stages
        W = self.wide_offsets
        tid, _, _ = cute.arch.thread_idx()
        cta, _, _ = cute.arch.block_idx()
        lane = cute.arch.lane_idx()
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())

        smem = SmemAllocator()
        if cutlass.const_expr(self.emit_row_scale):
            sRowMax = smem.allocate_tensor(cutlass.Uint32, cute.make_layout((WARPS,)), 16)
        sStage = smem.allocate_tensor(
            cutlass.Float32, cute.make_layout((S, STAGE_FLOATS1), stride=(STAGE_FLOATS1, 1)), 16
        )
        sRed = smem.allocate_tensor(
            cutlass.Float32,
            cute.make_layout((2, WARPS, RSLOTS), stride=(WARPS * RSLOTS, RSLOTS, 1)),
            16,
        )
        sGA = smem.allocate_tensor(cutlass.Float32, cute.make_layout((GA_FLOATS,)), 16)
        sGN = smem.allocate_tensor(cutlass.Float32, cute.make_layout((GN_FLOATS,)), 16)
        sTab = smem.allocate_tensor(cutlass.Int32, cute.make_layout((TAB_PAD,)), 16)
        sStageF = cute.make_tensor(sStage.iterator, cute.make_layout((S * STAGE_FLOATS1,)))
        sRedF = cute.make_tensor(sRed.iterator, cute.make_layout((2 * WARPS * RSLOTS,)))
        sStage4 = cute.make_tensor(
            sStage.iterator, cute.make_layout((S * STAGE_FLOATS1 // 4, 4), stride=(4, 1))
        )

        num_edges = mAct.shape[0]
        num_nodes = mRP.shape[0] - 1
        grid_x, _, _ = cute.arch.grid_dim()
        quot = num_edges // grid_x
        rem = num_edges - quot * grid_x
        e_begin = cta * quot + cutlass.min(cta, rem)
        n_local = quot
        if cta < rem:
            n_local = n_local + 1

        # Locate the first target with a bounded32-row CSR window; a complete
        # ballot-search fallback handles empty rows, skew and inaccurate guesses.
        step_e = cutlass.Int32(1)
        e_first = e_begin
        if (cta & 1) == 1:
            step_e = cutlass.Int32(-1)
            e_first = e_begin + n_local - 1
        t0, p_beg, p_end = _locate(mRP, e_first, cutlass.Int32(0), num_nodes, num_edges, lane)
        # The target is the oldest copy group. Constant-table setup and the
        # edge prologue can overlap its larger transfer.
        _issue_target(mGA, mGN, sGA, sGN, t0, tid, W)
        cute.arch.cp_async_commit_group()

        # Constant permutation tables -> shared memory (read after the first barrier).
        for k in cutlass.range_constexpr(TAB_PAD // THREADS):
            sTab[k * THREADS + tid] = mTab[(k * THREADS + tid,)]
        # Coefficient padding slots are never written by the copies: zero them once.
        pad_slot = mTab[(TAB_LEN + cutlass.min(tid, 19),)]
        if tid < 20:
            for s in cutlass.range_constexpr(S):
                sStageF[s * STAGE_FLOATS1 + W_OFF + pad_slot] = cutlass.Float32(0.0)
        # Per-lane slot permutation variant and per-thread Wigner staging copies.
        xv = ((lane >> 4) & 1) | (((lane >> 3) & 1) << 1) | (((lane >> 2) & 1) << 2)
        tab_ga = TAB_GA + xv * GA_WORDS
        tab_b = TAB_B + xv * NBIAS
        wq0 = (W_OFF + (xv & 3) * WVAR) // 4
        xhi = xv >> 2
        red_slot1 = mTab[(TAB_RED + lane,)]
        t4 = 4 * tid
        # Two finish warps issue one coalesced32-entry store and its3-entry tail.
        fin_entry = cutlass.Int32(NW)
        if warp == 2:
            fin_entry = lane
        elif warp == 3:
            if lane < NW - 32:
                fin_entry = 32 + lane
        fin_slot = mTab[(TAB_FIN_SLOT + cutlass.min(fin_entry, NW - 1),)]

        bias = cute.make_rmem_tensor((3,), cutlass.Float32)
        for d in cutlass.range_constexpr(3):
            bias[d] = mBias[(d * CH + tid,)]

        # Each edge has its own copy group. On the first normal wait,
        # target group0 and edge0 group1 are both older than the newestS-2.
        for i in cutlass.range_constexpr(S - 1):
            if i < n_local:
                _issue_edge(
                    mAct,
                    mAux,
                    mW,
                    sStage,
                    e_first + step_e * i,
                    i * STAGE_FLOATS1,
                    t4,
                    warp,
                    tid,
                    mTab,
                    False,
                    W,
                )
            cute.arch.cp_async_commit_group()

        # Producer-side target tracking.  Each edge's switch flag (0 same
        # target, 1 switch with rows staged in sGA/sGN, 2 switch, consumer
        # looks the target up itself) travels in a 2-bit register FIFO.
        p_tgt = t0
        pf_pending = cutlass.Int32(1)
        staged_tgt = t0
        fifo = cutlass.Int32(1)
        for i in cutlass.range_constexpr(1, S - 1):
            ep = e_first + step_e * i
            if i < n_local:
                if ep >= p_end or ep < p_beg:
                    while mRP[(p_tgt + 1,)] <= ep:
                        p_tgt = p_tgt + 1
                    while mRP[(p_tgt,)] > ep:
                        p_tgt = p_tgt - 1
                    p_beg = mRP[(p_tgt,)]
                    p_end = mRP[(p_tgt + 1,)]
                    fifo = fifo | (2 << (2 * i))
        c_tgt = t0
        ga = cute.make_rmem_tensor((NBLK,), cutlass.Float32)
        bt = cute.make_rmem_tensor((NBIAS,), cutlass.Float32)
        cur = cute.make_rmem_tensor((ROWS + 3,), cutlass.Float32)
        dx = cute.make_rmem_tensor((ROWS,), cutlass.Float32)
        part = cute.make_rmem_tensor((NW,), cutlass.Float32)

        i = cutlass.Int32(0)
        e = e_first
        soff = cutlass.Int32(0)
        boff = cutlass.Int32(0)
        while i < n_local:
            # The same wait covers target+edge0 at startup and the current
            # edge thereafter, including short rows with empty committed groups.
            cute.arch.cp_async_wait_group(S - 2)
            cute.arch.barrier()
            # Refill the stage consumed in the previous iteration.
            nsoff = soff - STAGE_FLOATS1
            if soff == 0:
                nsoff = cutlass.Int32((S - 1) * STAGE_FLOATS1)
            ep = e + step_e * (S - 1)
            if i + (S - 1) < n_local:
                if ep >= p_end or ep < p_beg:
                    if ep >= p_end:
                        v = mRP[(cutlass.min(p_tgt + 2, num_nodes),)]
                        if v > ep:
                            p_tgt = p_tgt + 1
                            p_beg = p_end
                            p_end = v
                        else:
                            while mRP[(p_tgt + 1,)] <= ep:
                                p_tgt = p_tgt + 1
                            p_beg = mRP[(p_tgt,)]
                            p_end = mRP[(p_tgt + 1,)]
                    else:
                        v = mRP[(cutlass.max(p_tgt - 1, 0),)]
                        if v <= ep:
                            p_tgt = p_tgt - 1
                            p_end = p_beg
                            p_beg = v
                        else:
                            while mRP[(p_tgt,)] > ep:
                                p_tgt = p_tgt - 1
                            p_beg = mRP[(p_tgt,)]
                            p_end = mRP[(p_tgt + 1,)]
                    if pf_pending == 0:
                        _issue_target(mGA, mGN, sGA, sGN, p_tgt, tid, W)
                        pf_pending = cutlass.Int32(1)
                        staged_tgt = p_tgt
                        fifo = fifo | (1 << (2 * (S - 1)))
                    else:
                        fifo = fifo | (2 << (2 * (S - 1)))
                _issue_edge(mAct, mAux, mW, sStage, ep, nsoff, t4, warp, tid, sTab, True, W)
            cute.arch.cp_async_commit_group()
            # Finish the previous edge's Wigner gradient.
            if i > 0:
                if fin_entry < NW:
                    rb = (WARPS * RSLOTS) - boff
                    acc = sRedF[rb + fin_slot]
                    acc = _add_rn(acc, sRedF[rb + RSLOTS + fin_slot])
                    acc = _add_rn(acc, sRedF[rb + 2 * RSLOTS + fin_slot])
                    acc = _add_rn(acc, sRedF[rb + 3 * RSLOTS + fin_slot])
                    mGW.iterator[_offset_index(e - step_e, W) * NW + fin_entry] = acc

            flag_c = fifo & 3
            fifo = fifo >> 2
            if flag_c != 0:
                if flag_c == 1:
                    # Staged by the producer together with this edge's group.
                    for f in cutlass.range_constexpr(NBLK):
                        ga[f] = sGA[(_ga_block_index(sTab, tab_ga, f) * CH + tid,)]
                    for j in cutlass.range_constexpr(NBIAS):
                        rd = sTab[(tab_b + j,)]
                        bv = cutlass.Float32(
                            cutlass.select_(
                                (rd & 3) == 0,
                                bias[0],
                                cutlass.select_((rd & 3) == 1, bias[1], bias[2]),
                            )
                        )
                        bt[j] = _mul_rn(sGN[((rd >> 2) * CH + tid,)], bv)
                    pf_pending = cutlass.Int32(0)
                    c_tgt = staged_tgt
                else:
                    while mRP[(c_tgt + 1,)] <= e:
                        c_tgt = c_tgt + 1
                    while mRP[(c_tgt,)] > e:
                        c_tgt = c_tgt - 1
                    for f in cutlass.range_constexpr(NBLK):
                        ga[f] = mGA[
                            (_offset_index(c_tgt, W), _ga_block_index(sTab, tab_ga, f) * CH + tid)
                        ]
                    for j in cutlass.range_constexpr(NBIAS):
                        rd = sTab[(tab_b + j,)]
                        bv = cutlass.Float32(
                            cutlass.select_(
                                (rd & 3) == 0,
                                bias[0],
                                cutlass.select_((rd & 3) == 1, bias[1], bias[2]),
                            )
                        )
                        bt[j] = _mul_rn(mGN[(_offset_index(c_tgt, W), rd >> 2, tid)], bv)

            for r in cutlass.range_constexpr(ROWS + 3):
                cur[r] = sStageF[(soff + r * CH + tid,)]
            for r in cutlass.range_constexpr(ROWS):
                dx[r] = cutlass.Float32(0.0)
            for j in cutlass.range_constexpr(NW):
                if cutlass.const_expr(j < NBIAS):
                    part[j] = bt[j]
                else:
                    part[j] = cutlass.Float32(0.0)

            # Gate prefixes become available with each complete source class.
            # Each arithmetic update retains the original row association.
            row_max_bits = cutlass.Uint32(0)
            gate0 = cutlass.Float32(0.0)
            gate1 = cutlass.Float32(0.0)
            g0 = cur[ROWS + 0]
            g1 = cur[ROWS + 1]

            # The third lane permutation bit selects the partner four-value
            # Wigner chunk, avoiding another four complete staged variants.
            wq = soff // 4 + wq0
            for c in cutlass.range_constexpr(3):
                for c4 in cutlass.range_constexpr((len(_CLASSES[c]) + 3) // 4):
                    if cutlass.const_expr(4 * c4 < 8 * (len(_CLASSES[c]) // 8)):
                        chunk = c4 ^ xhi
                    else:
                        chunk = cutlass.Int32(c4)
                    wv = _load4(sStage4[wq + _W_CLASS_BASE[c] // 4 + chunk, None])
                    for jj in cutlass.range_constexpr(4):
                        local_j = 4 * c4 + jj
                        if cutlass.const_expr(local_j < len(_CLASSES[c])):
                            j = _CLASS_BASE[c] + local_j
                            srows = _CLASS_SROWS[c]
                            for p in cutlass.range_constexpr(len(srows)):
                                srow = srows[p]
                                g = ga[_FIDX[(j, p)]]
                                dx[srow] = _acc_rn(dx[srow], wv[jj], g)
                                part[j] = _acc_rn(part[j], g, cur[srow])

                # Emit a source class as soon as its complete dX values exist.
                # Wigner partials and their final butterfly stay unchanged.
                if cutlass.const_expr(c == 0):
                    gate0 = _mul_rn(dx[1], cur[1])
                    gate1 = _mul_rn(dx[2], cur[2])
                    p0c = mRaw0.iterator + (_offset_index(e, W) * (5 * CH) + tid)
                    row_max_bits = _store_raw_max(
                        p0c + 2 * CH, _mul_rn(dx[0], cur[ROWS + 2]), row_max_bits, emit_row_scale
                    )
                    row_max_bits = _store_raw_max(
                        p0c + 3 * CH, _mul_rn(dx[1], g0), row_max_bits, emit_row_scale
                    )
                    row_max_bits = _store_raw_max(
                        p0c + 4 * CH, _mul_rn(dx[2], g1), row_max_bits, emit_row_scale
                    )
                elif cutlass.const_expr(c == 1):
                    gate0 = _acc_rn(gate0, dx[3], cur[3])
                    gate0 = _acc_rn(gate0, dx[5], cur[5])
                    gate1 = _acc_rn(gate1, dx[4], cur[4])
                    gate1 = _acc_rn(gate1, dx[6], cur[6])
                    p0c = mRaw0.iterator + (_offset_index(e, W) * (5 * CH) + tid)
                    p1c = mRaw1.iterator + (_offset_index(e, W) * (4 * CH) + tid)
                    row_max_bits = _store_raw_max(
                        p0c,
                        _mul_rn(gate0, _add_rn(cutlass.Float32(1.0), -g0)),
                        row_max_bits,
                        emit_row_scale,
                    )
                    row_max_bits = _store_raw_max(
                        p1c, _mul_rn(dx[3], g0), row_max_bits, emit_row_scale
                    )
                    row_max_bits = _store_raw_max(
                        p1c + CH, _mul_rn(dx[4], g1), row_max_bits, emit_row_scale
                    )
                    row_max_bits = _store_raw_max(
                        p1c + 2 * CH, _mul_rn(dx[5], g0), row_max_bits, emit_row_scale
                    )
                    row_max_bits = _store_raw_max(
                        p1c + 3 * CH, _mul_rn(dx[6], g1), row_max_bits, emit_row_scale
                    )
                else:
                    gate1 = _acc_rn(gate1, dx[7], cur[7])
                    gate1 = _acc_rn(gate1, dx[8], cur[8])
                    p0c = mRaw0.iterator + (_offset_index(e, W) * (5 * CH) + tid)
                    p2c = mRaw2.iterator + (_offset_index(e, W) * (2 * CH) + tid)
                    row_max_bits = _store_raw_max(
                        p0c + CH,
                        _mul_rn(gate1, _add_rn(cutlass.Float32(1.0), -g1)),
                        row_max_bits,
                        emit_row_scale,
                    )
                    row_max_bits = _store_raw_max(
                        p2c, _mul_rn(dx[7], g1), row_max_bits, emit_row_scale
                    )
                    row_max_bits = _store_raw_max(
                        p2c + CH, _mul_rn(dx[8], g1), row_max_bits, emit_row_scale
                    )

            if cutlass.const_expr(self.emit_row_scale):
                for offset in (16, 8, 4, 2, 1):
                    row_max_bits = cutlass.max(
                        row_max_bits, cute.arch.shuffle_sync_bfly(row_max_bits, offset=offset)
                    )
                if lane == 0:
                    sRowMax[warp] = row_max_bits
                cute.arch.sync_threads()
                if tid == 0:
                    edge_max = cutlass.Uint32(0)
                    for w in cutlass.range_constexpr(WARPS):
                        edge_max = cutlass.max(edge_max, sRowMax[w])
                    mRowScale[_offset_index(e, W)] = row_scale_from_amax(
                        edge_max.bitcast(cutlass.Float32)
                    )
                cute.arch.sync_threads()

            # Transposed butterfly: 35 partials -> 2 per lane.
            vals = _butterfly(part, lane)
            if (lane & 3) != 3:
                sRedF[boff + warp * RSLOTS + lane - (lane >> 2)] = vals[0]
            if red_slot1 < NW:
                sRedF[boff + warp * RSLOTS + red_slot1] = vals[1]
            boff = (WARPS * RSLOTS) - boff
            soff = soff + STAGE_FLOATS1
            if soff == S * STAGE_FLOATS1:
                soff = cutlass.Int32(0)
            e = e + step_e
            i = i + 1

        cute.arch.barrier()
        if fin_entry < NW:
            rb = (WARPS * RSLOTS) - boff
            acc = sRedF[rb + fin_slot]
            acc = _add_rn(acc, sRedF[rb + RSLOTS + fin_slot])
            acc = _add_rn(acc, sRedF[rb + 2 * RSLOTS + fin_slot])
            acc = _add_rn(acc, sRedF[rb + 3 * RSLOTS + fin_slot])
            mGW.iterator[_offset_index(e - step_e, W) * NW + fin_entry] = acc
        cute.arch.cp_async_wait_group(0)
