# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""SM90 node-owned FP32 post-reduction and gate adjoint.

The27 class0 aggregate float4 fields stay cached. Class1 uses the same
coefficient and path order through four runtime groups, shrinking static code.
Its four lane-private prefix planes overwrite the consumed activation row0
of the current input panel. Plane-contiguous scalar stores and loads avoid
shared bank conflicts. No extra
shared allocation or synchronization is required. All numerical expressions,
edge ownership, other classes, output stores and cache hints are unchanged.
"""

import cutlass
import cutlass.cute as cute
from cuda.bindings.driver import CUstream
from cutlass.experimental import primitives as prims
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
THREADS = 256
WARPS = 8
PANEL_FLOATS = 1696
STAGES = 3
CACHE_COUNT = 27
VECTOR = 4
GA_FLOATS = NBLK * CH
GN_FLOATS = ROWS * CH
W_OFF = (ROWS + 3) * CH
WVAR = 40
STAGE_FLOATS = PANEL_FLOATS
RSLOTS = 64


TAB_GA = 0
TAB_W = 8 * NBLK
NCOPY = 4 * WVAR  # 160 padded destinations,140 live source entries.
TAB_FIN = TAB_W + NCOPY
TAB_PADS = TAB_FIN + 64
TAB_GATHER = TAB_PADS + 20
TAB_LEN = TAB_GATHER + 32
TAB_PAD = (TAB_LEN + THREADS - 1) // THREADS * THREADS
TAB_SHARED_PAD = (TAB_W + THREADS - 1) // THREADS * THREADS
_W_CLASS_BASE = (0, 12, 28)
_W_PADDING = (9, 10, 11, 38, 39)


def _table():
    t = [0] * TAB_PAD
    for f, (j, p) in enumerate(_FLAT):
        for x in range(8):
            block = _ENT[_slot_entry(x, j)]["blocks"][p]
            t[TAB_GA + 8 * block + x] = f
    # Source-only descriptors follow natural shared destination order.
    # Each32-position group maps lane directly to one distinct shared bank.
    for k in range(NCOPY):
        t[TAB_W + k] = -1
    for x in range(4):
        for j in range(NW):
            c = _CLASS_OF_SLOT[j]
            packed = _W_CLASS_BASE[c] + j - _CLASS_BASE[c]
            t[TAB_W + x * WVAR + packed] = _slot_entry(x, j)
        for k, pad in enumerate(_W_PADDING):
            t[TAB_PADS + 5 * x + k] = x * WVAR + pad
    for owner in range(64):
        t[TAB_FIN + owner] = NW
    for entry, owner in _FINAL_LOC.items():
        t[TAB_FIN + owner] = entry
    entry_by_owner = {owner: entry for entry, owner in _FINAL_LOC.items()}
    primary_entries = []
    for lane in range(32):
        pick1 = lane % 4 == 1 or lane == 31
        if lane == 31:
            owner = 2 * 10 + 1  # entry0; rebuild its duplicate's bias lookup.
            t[TAB_FIN + 2 * lane + 1] = 0
        elif lane % 4 == 1:
            owner = 2 * (lane - 1) + 1
        elif lane % 4 == 3:
            owner = 2 * (lane ^ 2)
        else:
            owner = 2 * lane
        primary = entry_by_owner[owner]
        secondary = 30 if lane == 2 else 33 if lane == 29 else 34 if lane == 18 else 0
        t[TAB_GATHER + lane] = primary | (secondary << 6) | (int(pick1) << 12)
        primary_entries.append(primary)
    if not (sorted(primary_entries + [30, 33, 34]) == list(range(NW))):
        raise RuntimeError("invalid post-reduction lane mapping")
    # Five six-bit copy source IDs per lane; 63 marks a padding destination.
    for lane in range(32):
        packed = 0
        for k in range(5):
            source = t[TAB_W + 32 * k + lane]
            packed |= (source if source >= 0 else 63) << (6 * k)
        t[TAB_W + lane] = packed
    return t


_TABLE = _table()


def _mul_rn(a, b):
    return cute.mul(a, b, rounding=cute.RoundingMode.NEAREST_EVEN, ftz=False)


def _add_rn(a, b):
    return cute.add(a, b, rounding=cute.RoundingMode.NEAREST_EVEN, ftz=False)


def _acc_rn(acc, a, b):
    return cute.fma(a, b, acc, rounding=cute.RoundingMode.NEAREST_EVEN, ftz=False)


def _sel(cond, a, b):
    return cutlass.Float32(cutlass.select_(cond, a, b))


def _prefix_keys(c):
    keys = {op[1] for op in _LEVELS[0][1] if _CLASS_OF_SLOT[op[1]] == c}
    for op in _LEVELS[1][1]:
        if op[1] in keys and (op[0] == "pad" or op[2] in keys):
            if op[0] != "pad":
                keys.remove(op[2])
    return sorted(keys)


_PREFIX_KEYS = tuple(_prefix_keys(c) for c in range(3))
if not (tuple(map(len, _PREFIX_KEYS)) == (3, 4, 3)):
    raise RuntimeError("invalid post-reduction lane mapping")


def _class_prefix(part, c, lane):
    base = _CLASS_BASE[c]
    vals = {}
    for op in _LEVELS[0][1]:
        j = op[1]
        if _CLASS_OF_SLOT[j] == c:
            a = part[j - base]
            if op[0] == "free":
                vals[j] = _add_rn(a, cute.arch.shuffle_sync_bfly(part[op[2] - base], offset=16))
            else:
                vals[j] = _add_rn(a, cute.arch.shuffle_sync_bfly(a, offset=16))
    new = dict(vals)
    for op in _LEVELS[1][1]:
        if op[1] in vals and (op[0] == "pad" or op[2] in vals):
            a = vals[op[1]]
            if op[0] == "free":
                new[op[1]] = _add_rn(a, cute.arch.shuffle_sync_bfly(vals[op[2]], offset=8))
            elif op[0] == "fsel":
                b = vals[op[2]]
                upper = (lane & 8) != 0
                new[op[1]] = _add_rn(
                    _sel(upper, b, a), cute.arch.shuffle_sync_bfly(_sel(upper, a, b), offset=8)
                )
            else:
                new[op[1]] = _add_rn(a, cute.arch.shuffle_sync_bfly(a, offset=8))
    return [new[j] for j in _PREFIX_KEYS[c]]


def _finish_prefix(red0, red1, red2, lane):
    vals = {
        j: red[i] for red, keys in zip((red0, red1, red2), _PREFIX_KEYS) for i, j in enumerate(keys)
    }
    for op in _LEVELS[1][1]:
        if op[0] == "fsel" and _CLASS_OF_SLOT[op[1]] != _CLASS_OF_SLOT[op[2]]:
            a, b = vals[op[1]], vals[op[2]]
            upper = (lane & 8) != 0
            vals[op[1]] = _add_rn(
                _sel(upper, b, a), cute.arch.shuffle_sync_bfly(_sel(upper, a, b), offset=8)
            )
    vals = {op[1]: vals[op[1]] for op in _LEVELS[1][1]}
    for off, ops in _LEVELS[2:]:
        upper = (lane & off) != 0
        new = {}
        for op in ops:
            a = vals[op[1]]
            if op[0] == "free":
                new[op[1]] = _add_rn(a, cute.arch.shuffle_sync_bfly(vals[op[2]], offset=off))
            elif op[0] == "fsel":
                b = vals[op[2]]
                new[op[1]] = _add_rn(
                    _sel(upper, b, a), cute.arch.shuffle_sync_bfly(_sel(upper, a, b), offset=off)
                )
            else:
                new[op[1]] = _add_rn(a, cute.arch.shuffle_sync_bfly(a, offset=off))
        vals = new
    return [vals[j] for j in _FINAL]


def _coefficient4(sPanel4, warp, stage, xv, c, first):
    """Four coefficients: low permutation bits are staged, high bit picks a chunk."""
    chunk = first // 4
    if first < 8 * (len(_CLASSES[c]) // 8):
        chunk = chunk ^ (xv >> 2)
    qrow = (W_OFF + (xv & 3) * WVAR + _W_CLASS_BASE[c]) // 4 + chunk
    return _load4(sPanel4[warp, stage, qrow, None])


# CUTLASS SM90 L2 cache-policy descriptors (createpolicy encodings).
_L2_EVICT_NORMAL = 0x1000000000000000
_L2_EVICT_LAST = 0x14F0000000000000


def _store4_hint(dst, values, policy):
    """One 128-bit raw-gradient store carrying an explicit L2 eviction policy."""
    vec = cutlass.Vector.from_elements(tuple(values), dtype=cutlass.Float32)
    prims.store_ext(vec, dst.iterator, l2_cache_hint=policy)


def _store4_max(dst, values, policy, row_max_bits, emit_row_scale):
    _store4_hint(dst, values, policy)
    if cutlass.const_expr(emit_row_scale):
        for v in range(4):
            row_max_bits = cutlass.max(
                row_max_bits, values[v].bitcast(cutlass.Uint32) & cutlass.Uint32(0x7FFFFFFF)
            )
    return row_max_bits


def _load4(src):
    f = cute.make_rmem_tensor((4,), cutlass.Float32)
    cute.autovec_copy(src, f)
    return [f[i] for i in range(4)]


def _load_aggregate4(sGA4, ga_cache, cache_count, f, lane):
    if f < cache_count:
        return [ga_cache[f, v] for v in range(4)]
    return _load4(sGA4[f, lane, None])


def _load_panel_rows(cur, sPanel4, warp, stage, lane, rows):
    """Read each requested float4 input row once, close to its last uses."""
    for row in rows:
        values = _load4(sPanel4[warp, stage, row * 32 + lane, None])
        for v in range(4):
            cur[row, v] = values[v]


def _accumulate_reduce_class(
    dx, cur, sGA4, ga_cache, cache_count, sPanel4, stage, warp, lane, xv, c
):
    prefixes = []
    m = len(_CLASSES[c])
    for first in range(0, m, 4):
        count = min(4, m - first)
        part = cute.make_rmem_tensor((count,), cutlass.Float32)
        part.fill(0.0)
        weights = _coefficient4(sPanel4, warp, stage, xv, c, first)
        for p, row in enumerate(_CLASS_SROWS[c]):
            # Consume one float4 field at a time, limiting live temporaries.
            for j in range(count):
                values = _load_aggregate4(
                    sGA4, ga_cache, cache_count, _FIDX[(_CLASS_BASE[c] + first + j, p)], lane
                )
                for v in range(4):
                    dx[p, v] = _acc_rn(dx[p, v], weights[j], values[v])
                    part[j] = _acc_rn(part[j], values[v], cur[row, v])
        if count >= 2:
            a = _add_rn(part[0], cute.arch.shuffle_sync_bfly(part[1], offset=16))
        else:
            a = _add_rn(part[0], cute.arch.shuffle_sync_bfly(part[0], offset=16))
        if count == 4:
            b = _add_rn(part[2], cute.arch.shuffle_sync_bfly(part[3], offset=16))
            a = _add_rn(a, cute.arch.shuffle_sync_bfly(b, offset=8))
        # The single/pair tail participates in the deferred cross-class level8.
        prefixes.append(a)
    return prefixes


@cute.jit
def _accumulate_reduce_class1(
    dx: cute.Tensor,
    cur: cute.Tensor,
    sGA4: cute.Tensor,
    sPanel4: cute.Tensor,
    stage: cutlass.Int32,
    warp: cutlass.Int32,
    lane: cutlass.Int32,
    xv: cutlass.Int32,
):
    # Class1 has16 coefficient slots and four source paths per slot. Its
    # aggregate fields are27..90 and are all shared for CACHE_COUNT27.
    # Only the group dimension is dynamic; p/j/v remain statically unrolled.
    sPrefix = cute.make_tensor(
        sPanel4.iterator + (warp * STAGES + stage) * PANEL_FLOATS,
        cute.make_layout((4, 32), stride=(32, 1)),
    )
    for group in cutlass.range(4, unroll=1):
        chunk = group ^ (xv >> 2)
        qrow = (W_OFF + (xv & 3) * WVAR + _W_CLASS_BASE[1]) // 4 + chunk
        weights = _load4(sPanel4[warp, stage, qrow, None])
        part = cute.make_rmem_tensor((4,), cutlass.Float32)
        part.fill(0.0)
        for p in cutlass.range_constexpr(4):
            row = _CLASS_SROWS[1][p]
            for j in cutlass.range_constexpr(4):
                field = 27 + (4 * group + j) * 4 + p
                values = _load4(sGA4[field, lane, None])
                for v in cutlass.range_constexpr(4):
                    dx[p, v] = _acc_rn(dx[p, v], weights[j], values[v])
                    part[j] = _acc_rn(part[j], values[v], cur[row, v])
        a = _add_rn(part[0], cute.arch.shuffle_sync_bfly(part[1], offset=16))
        b = _add_rn(part[2], cute.arch.shuffle_sync_bfly(part[3], offset=16))
        a = _add_rn(a, cute.arch.shuffle_sync_bfly(b, offset=8))
        # Each group occupies32 adjacent words, one per lane/bank. Every
        # read below observes only that lane's own ordered generic stores.
        sPrefix[group, lane] = a
    return [sPrefix[group, lane] for group in range(4)]


@cute.jit
def _payload_index(edge: cutlass.Uint64):
    # Widen before multiplying any global payload stride, for every edge count.
    return cutlass.Int64(edge)


@cute.jit
def _publish_row_scale(row_max_bits, mRowScale, payload, lane):
    for offset in cutlass.range_constexpr(5):
        row_max_bits = cutlass.max(
            row_max_bits, cute.arch.shuffle_sync_bfly(row_max_bits, offset=1 << offset)
        )
    if lane == 0:
        mRowScale[payload] = row_scale_from_amax(row_max_bits.bitcast(cutlass.Float32))


def _compute_edge(
    sPanel4,
    stage,
    sGA4,
    ga_cache,
    cache_count,
    bias0,
    bias1,
    mRaw0,
    mRaw1,
    mRaw2,
    mGW,
    e,
    warp,
    lane,
    xv,
    gather_meta,
    policy,
    mRowScale,
    emit_row_scale,
):
    row_max_bits = cutlass.Uint32(0)
    cur = cute.make_rmem_tensor((ROWS + 3, 4), cutlass.Float32)
    _load_panel_rows(cur, sPanel4, warp, stage, lane, (0, 1, 2))
    dx0 = cute.make_rmem_tensor((3, 4), cutlass.Float32)
    dx0.fill(0.0)
    red0 = _accumulate_reduce_class(
        dx0, cur, sGA4, ga_cache, cache_count, sPanel4, stage, warp, lane, xv, 0
    )
    gate0 = cute.make_rmem_tensor((4,), cutlass.Float32)
    gate1 = cute.make_rmem_tensor((4,), cutlass.Float32)
    for v in range(4):
        gate0[v] = _mul_rn(dx0[1, v], cur[1, v])
        gate1[v] = _mul_rn(dx0[2, v], cur[2, v])
    _load_panel_rows(cur, sPanel4, warp, stage, lane, (9, 10, 11))
    payload = _payload_index(e)
    p0 = cute.make_tensor(
        mRaw0.iterator, cute.make_layout((mRaw0.shape[0], 5, 32, 4), stride=(5 * CH, CH, 4, 1))
    )
    row_max_bits = _store4_max(
        p0[payload, 2, lane, None],
        [_mul_rn(dx0[0, v], cur[11, v]) for v in range(4)],
        policy,
        row_max_bits,
        emit_row_scale,
    )
    row_max_bits = _store4_max(
        p0[payload, 3, lane, None],
        [_mul_rn(dx0[1, v], cur[9, v]) for v in range(4)],
        policy,
        row_max_bits,
        emit_row_scale,
    )
    row_max_bits = _store4_max(
        p0[payload, 4, lane, None],
        [_mul_rn(dx0[2, v], cur[10, v]) for v in range(4)],
        policy,
        row_max_bits,
        emit_row_scale,
    )

    _load_panel_rows(cur, sPanel4, warp, stage, lane, (3, 4, 5, 6))
    dx1 = cute.make_rmem_tensor((4, 4), cutlass.Float32)
    dx1.fill(0.0)
    red1 = _accumulate_reduce_class1(dx1, cur, sGA4, sPanel4, stage, warp, lane, xv)
    for v in range(4):
        gate0[v] = _acc_rn(gate0[v], dx1[0, v], cur[3, v])
        gate0[v] = _acc_rn(gate0[v], dx1[2, v], cur[5, v])
        gate1[v] = _acc_rn(gate1[v], dx1[1, v], cur[4, v])
        gate1[v] = _acc_rn(gate1[v], dx1[3, v], cur[6, v])
    p1 = cute.make_tensor(
        mRaw1.iterator, cute.make_layout((mRaw1.shape[0], 4, 32, 4), stride=(4 * CH, CH, 4, 1))
    )
    row_max_bits = _store4_max(
        p1[payload, 0, lane, None],
        [_mul_rn(dx1[0, v], cur[9, v]) for v in range(4)],
        policy,
        row_max_bits,
        emit_row_scale,
    )
    row_max_bits = _store4_max(
        p1[payload, 1, lane, None],
        [_mul_rn(dx1[1, v], cur[10, v]) for v in range(4)],
        policy,
        row_max_bits,
        emit_row_scale,
    )
    row_max_bits = _store4_max(
        p1[payload, 2, lane, None],
        [_mul_rn(dx1[2, v], cur[9, v]) for v in range(4)],
        policy,
        row_max_bits,
        emit_row_scale,
    )
    row_max_bits = _store4_max(
        p1[payload, 3, lane, None],
        [_mul_rn(dx1[3, v], cur[10, v]) for v in range(4)],
        policy,
        row_max_bits,
        emit_row_scale,
    )
    row_max_bits = _store4_max(
        p0[payload, 0, lane, None],
        [_mul_rn(gate0[v], _add_rn(cutlass.Float32(1.0), -cur[9, v])) for v in range(4)],
        policy,
        row_max_bits,
        emit_row_scale,
    )

    _load_panel_rows(cur, sPanel4, warp, stage, lane, (7, 8))
    dx2 = cute.make_rmem_tensor((2, 4), cutlass.Float32)
    dx2.fill(0.0)
    red2 = _accumulate_reduce_class(
        dx2, cur, sGA4, ga_cache, cache_count, sPanel4, stage, warp, lane, xv, 2
    )
    for v in range(4):
        gate1[v] = _acc_rn(gate1[v], dx2[0, v], cur[7, v])
        gate1[v] = _acc_rn(gate1[v], dx2[1, v], cur[8, v])
    p2 = cute.make_tensor(
        mRaw2.iterator, cute.make_layout((mRaw2.shape[0], 2, 32, 4), stride=(2 * CH, CH, 4, 1))
    )
    row_max_bits = _store4_max(
        p2[payload, 0, lane, None],
        [_mul_rn(dx2[0, v], cur[10, v]) for v in range(4)],
        policy,
        row_max_bits,
        emit_row_scale,
    )
    row_max_bits = _store4_max(
        p2[payload, 1, lane, None],
        [_mul_rn(dx2[1, v], cur[10, v]) for v in range(4)],
        policy,
        row_max_bits,
        emit_row_scale,
    )
    row_max_bits = _store4_max(
        p0[payload, 1, lane, None],
        [_mul_rn(gate1[v], _add_rn(cutlass.Float32(1.0), -cur[10, v])) for v in range(4)],
        policy,
        row_max_bits,
        emit_row_scale,
    )

    if cutlass.const_expr(emit_row_scale):
        _publish_row_scale(row_max_bits, mRowScale, payload, lane)

    vals = _finish_prefix(red0, red1, red2, lane)
    _write_wigner(vals[0], vals[1], bias0, bias1, mGW, e, lane, gather_meta)


@cute.jit
def _write_wigner(
    value0: cutlass.Float32,
    value1: cutlass.Float32,
    bias0: cutlass.Float32,
    bias1: cutlass.Float32,
    mGW: cute.Tensor,
    e: cutlass.Uint64,
    lane: cutlass.Int32,
    gather_meta: cutlass.Int32,
):
    # The existing final butterfly duplicates enough owner values to select
    # 32 unique entries locally. Entry0 uses lane31's already-complete copy;
    # its bias lookup is explicitly rebuilt in the immutable metadata table.
    # Canonical owners write the omitted30,33,34. This zero-shuffle assignment
    # minimizes the two store instructions' total sector count over8alignments.
    total0 = _add_rn(value0, bias0)
    total1 = _add_rn(value1, bias1)
    primary = _sel((gather_meta & 4096) != 0, total1, total0)
    payload = _payload_index(e)
    mGW.iterator[payload * NW + (gather_meta & 63)] = primary
    if lane == 2 or lane == 18 or lane == 29:
        tail = _sel(lane == 29, total0, total1)
        mGW.iterator[payload * NW + ((gather_meta >> 6) & 63)] = tail


@cute.jit
def _issue_panel(
    mAct: cute.Tensor,
    mAux: cute.Tensor,
    mW: cute.Tensor,
    sPanel: cute.Tensor,
    e: cutlass.Uint64,
    warp: cutlass.Int32,
    stage: cutlass.Int32,
    lane: cutlass.Int32,
    wdesc: cute.Tensor,
):
    pbase = (warp * STAGES + stage) * PANEL_FLOATS
    packed = prims.load_ext(
        wdesc.iterator + lane,
        dtype=cutlass.Int32,
        order=prims.MemOrder.VOLATILE,
        shared_space=prims.SharedSpace.shared_cta,
    )
    payload = _payload_index(e)
    for row in cutlass.range_constexpr(ROWS):
        _copy_async(
            sPanel.iterator + pbase + row * CH + 4 * lane,
            mAct.iterator + payload * (ROWS * CH) + row * CH + 4 * lane,
            16,
            "cg",
        )
    for row in cutlass.range_constexpr(3):
        _copy_async(
            sPanel.iterator + pbase + (ROWS + row) * CH + 4 * lane,
            mAux.iterator + payload * (3 * CH) + row * CH + 4 * lane,
            16,
            "cg",
        )
    for k in cutlass.range_constexpr(5):
        source = (packed >> (6 * k)) & 63
        if source < NW:
            _copy_async(
                sPanel.iterator + pbase + W_OFF + 32 * k + lane,
                mW.iterator + payload * NW + source,
                4,
                "ca",
            )


@cute.jit
def _pack_target(
    mGA: cute.Tensor, sGA: cute.Tensor, sTab: cute.Tensor, target: cutlass.Int32, tid: cutlass.Int32
):
    for q in cutlass.range_constexpr((NBLK * 32 + THREADS - 1) // THREADS):
        k = tid + q * THREADS
        if k < NBLK * 32:
            block = k // 32
            vlane = k & 31
            xv = ((vlane >> 4) & 1) | (((vlane >> 3) & 1) << 1) | (((vlane >> 2) & 1) << 2)
            # A warp reads all 32 float4 chunks of one natural source row.
            # The inverse map preserves the existing permuted shared layout.
            f = sTab[TAB_GA + 8 * block + xv]
            _copy_async(
                sGA.iterator + f * CH + 4 * vlane,
                mGA.iterator + cutlass.Int64(target) * GA_FLOATS + block * CH + 4 * vlane,
                16,
                "cg",
            )


def _bias_dot_vector(mGN, mBias, target, row, degree, lane):
    """Reproduce lane0's four ordered 32-channel RN sums with float4 loads."""
    source4 = cute.make_tensor(
        mGN.iterator + cutlass.Int64(target) * GN_FLOATS + row * CH + 4 * lane,
        cute.make_layout((4,)),
    )
    bias4 = cute.make_tensor(mBias.iterator + degree * CH + 4 * lane, cute.make_layout((4,)))
    source = _load4(source4)
    bias = _load4(bias4)
    values = [_mul_rn(source[v], bias[v]) for v in range(4)]
    # Channel offsets 16,8,4 become lane offsets 4,2,1 while the four
    # adjacent-channel components remain independent: exactly 12 shuffles.
    for offset in (4, 2, 1):
        values = [
            _add_rn(values[v], cute.arch.shuffle_sync_bfly(values[v], offset=offset))
            for v in range(4)
        ]
    # Preserve the original next two butterfly levels (channel offsets 2,1).
    even = _add_rn(values[0], values[2])
    odd = _add_rn(values[1], values[3])
    quarter = _add_rn(even, odd)
    # Lanes0..7 own quarter0. Fixed gathers from the same low-three lane
    # bits obtain quarters1,2,3; lane0 is the only final store owner. Other
    # lanes' final sums are intentionally unused. All three gathers read the
    # original quarter SSA value, so source lanes8,16,24 remain valid.
    within = lane & 7
    quarter1 = cute.arch.shuffle_sync(quarter, within + 8)
    quarter2 = cute.arch.shuffle_sync(quarter, within + 16)
    quarter3 = cute.arch.shuffle_sync(quarter, within + 24)
    value = _add_rn(quarter, quarter1)
    value = _add_rn(value, quarter2)
    return _add_rn(value, quarter3)


@cute.jit
def _bias_entries(
    mGN: cute.Tensor,
    mBias: cute.Tensor,
    sBias: cute.Tensor,
    target: cutlass.Int32,
    tid: cutlass.Int32,
    lane: cutlass.Int32,
    warp: cutlass.Int32,
):
    # A warp owns each complete entry. Vector loads and a 15-shuffle mapping
    # retain lane0's exact four-quarter sum and original RN association.
    for q in cutlass.range_constexpr((NBIAS + WARPS - 1) // WARPS):
        j = warp + q * WARPS
        if j < NBIAS:
            row = cutlass.Int32(0)
            degree = cutlass.Int32(0)
            entry = cutlass.Int32(0)
            if j < 4:
                row = 4 + j
                degree = cutlass.Int32(2)
                entry = 12 + 5 * j
            elif j < 7:
                row = j - 3
                degree = cutlass.Int32(1)
                entry = 3 * j - 10
            elif j == 7:
                row = cutlass.Int32(8)
                degree = cutlass.Int32(2)
                entry = cutlass.Int32(32)
            value = _bias_dot_vector(mGN, mBias, target, row, degree, lane)
            if lane == 0:
                sBias[entry] = value


class _NodeVectorClassCache:
    def __init__(self, *, stagger_cap, cache_count=CACHE_COUNT, emit_row_scale=False):
        if not 0 <= cache_count <= NBLK:
            raise ValueError("cache_count must be between zero and 111")
        self.cache_count = cache_count
        self.stagger_cap = stagger_cap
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
        num_nodes = mRP.shape[0] - 1
        stagger = cutlass.min(num_nodes, self.stagger_cap)
        self.kernel(
            mGA, mGN, mAct, mBias, mW, mRP, mAux, mRaw0, mRaw1, mRaw2, mGW, mTab, mRowScale
        ).launch(
            grid=[num_nodes + stagger, 1, 1],
            block=[THREADS, 1, 1],
            min_blocks_per_mp=1,
            preferred_smem_carveout=100,
            stream=stream,
        )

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
        C = self.cache_count
        tid, _, _ = cute.arch.thread_idx()
        node, _, _ = cute.arch.block_idx()
        lane = cute.arch.lane_idx()
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        xv = ((lane >> 4) & 1) | (((lane >> 3) & 1) << 1) | (((lane >> 2) & 1) << 2)
        allocator = SmemAllocator()
        sGA = allocator.allocate_tensor(cutlass.Float32, cute.make_layout((NBLK * CH,)), 16)
        sPanel = allocator.allocate_tensor(
            cutlass.Float32,
            cute.make_layout(
                (WARPS, STAGES, PANEL_FLOATS), stride=(STAGES * PANEL_FLOATS, PANEL_FLOATS, 1)
            ),
            128,
        )
        sBias = allocator.allocate_tensor(cutlass.Float32, cute.make_layout((NW,)), 16)
        wdesc = allocator.allocate_tensor(cutlass.Int32, cute.make_layout((32,)), 16)
        sGA4 = cute.make_tensor(sGA.iterator, cute.make_layout((NBLK, 32, 4), stride=(CH, 4, 1)))
        sPanel4 = cute.make_tensor(
            sPanel.iterator,
            cute.make_layout(
                (WARPS, STAGES, PANEL_FLOATS // 4, 4),
                stride=(STAGES * PANEL_FLOATS, PANEL_FLOATS, 4, 1),
            ),
        )
        # Allocated once; overwritten after each target's packed rows are ready.
        # The cached fields remain live across the warp's edge loop.
        ga_cache = cute.make_rmem_tensor((max(1, C), 4), cutlass.Float32)
        # Keep staged-loop list types stable even when the cache prefix is empty.
        cache_values = [cutlass.Float32(0.0) for _ in range(4)]
        if tid < NW:
            # Bias entries have one complete warp owner; do not race those
            # writes with an initial zero store from another warp.
            if (
                tid != 0
                and tid != 2
                and tid != 5
                and tid != 8
                and tid != 12
                and tid != 17
                and tid != 22
                and tid != 27
                and tid != 32
            ):
                sBias[tid] = cutlass.Float32(0.0)
        if warp == 0:
            wdesc[lane] = mTab[TAB_W + lane]
        fin0 = mTab[TAB_FIN + 2 * lane]
        fin1 = mTab[TAB_FIN + 2 * lane + 1]
        gather_meta = mTab[TAB_GATHER + lane]
        num_nodes = mRP.shape[0] - 1
        stagger = cutlass.min(num_nodes, self.stagger_cap)
        item = node
        if node >= num_nodes:
            node = node - num_nodes
        # Logical item index drives the stagger split; targets run descending.
        lnode = node
        node = num_nodes - 1 - lnode
        row_begin = mRP[node]
        row_end = mRP[node + 1]
        begin32 = row_begin
        end32 = row_end
        if lnode < stagger:
            # Head edges of target b: floor(deg * (b + 1) / stagger).
            split = row_begin + cutlass.Int32(
                cutlass.Int64(row_end - row_begin)
                * cutlass.Int64(lnode + 1)
                // cutlass.Int64(stagger)
            )
            if item < num_nodes:
                end32 = split
            else:
                begin32 = split
        policy = cutlass.Int64(_L2_EVICT_NORMAL)
        if item >= num_nodes:
            policy = cutlass.Int64(_L2_EVICT_LAST)
        node = cute.arch.make_warp_uniform(node)
        begin32 = cute.arch.make_warp_uniform(begin32)
        end32 = cute.arch.make_warp_uniform(end32)
        if begin32 < end32:
            # Packing metadata is immutable and needed only during target startup.
            # Reading it from the constant global table frees the shared lookup pool.
            _pack_target(mGA, sGA, mTab, node, tid)
            cute.arch.cp_async_commit_group()
            _bias_entries(mGN, mBias, sBias, node, tid, lane, warp)
            cute.arch.cp_async_wait_group(0)
            cute.arch.barrier()
            bias0 = cutlass.Float32(0.0)
            bias1 = cutlass.Float32(0.0)
            if fin0 < NW:
                bias0 = sBias[fin0]
            if fin1 < NW:
                bias1 = sBias[fin1]
            # The selected aggregate-field prefix stays live for the full node;
            # its length depends only on the compile-time cache count.
            for f in cutlass.range_constexpr(C):
                cache_values = _load4(sGA4[f, lane, None])
                for v in cutlass.range_constexpr(4):
                    ga_cache[f, v] = cache_values[v]
            # Each private panel's padding is immutable for this node. The
            # first wait1 + full-warp rendezvous publishes all 20 writers before
            # any vector coefficient load; subsequent copies never touch pads.
            if lane < 20:
                pad_slot = mTab[TAB_PADS + lane]
                for panel in cutlass.range_constexpr(STAGES):
                    sPanel[(warp, panel, W_OFF + pad_slot)] = cutlass.Float32(0.0)
            edge = cutlass.Uint64(cutlass.Uint32(begin32)) + cutlass.Uint64(warp)
            end = cutlass.Uint64(cutlass.Uint32(end32))
            if edge < end:
                # Always create both prologue groups, including empty tail
                # groups: the current panel then has exactly one newer group.
                for pre in cutlass.range_constexpr(STAGES - 1):
                    pre_edge = edge + cutlass.Uint64(pre * WARPS)
                    if pre_edge < end:
                        _issue_panel(
                            mAct, mAux, mW, sPanel, pre_edge, warp, cutlass.Int32(pre), lane, wdesc
                        )
                    cute.arch.cp_async_commit_group()
                stage = cutlass.Int32(0)
                while edge < end:
                    stage = cute.arch.make_warp_uniform(stage)
                    edge32 = cute.arch.make_warp_uniform(cutlass.Int32(edge))
                    current = cutlass.Uint64(cutlass.Uint32(edge32))
                    cute.arch.cp_async_wait_group(STAGES - 2)
                    cute.arch.sync_warp()
                    refill_stage = stage + (STAGES - 1)
                    if refill_stage >= STAGES:
                        refill_stage = refill_stage - STAGES
                    future_edge = current + cutlass.Uint64((STAGES - 1) * WARPS)
                    if future_edge < end:
                        _issue_panel(
                            mAct, mAux, mW, sPanel, future_edge, warp, refill_stage, lane, wdesc
                        )
                    cute.arch.cp_async_commit_group()
                    _compute_edge(
                        sPanel4,
                        stage,
                        sGA4,
                        ga_cache,
                        C,
                        bias0,
                        bias1,
                        mRaw0,
                        mRaw1,
                        mRaw2,
                        mGW,
                        current,
                        warp,
                        lane,
                        xv,
                        gather_meta,
                        policy,
                        mRowScale,
                        self.emit_row_scale,
                    )
                    edge = current + cutlass.Uint64(WARPS)
                    stage = stage + 1
                    if stage == STAGES:
                        stage = cutlass.Int32(0)
                cute.arch.cp_async_wait_group(0)
                cute.arch.sync_warp()
