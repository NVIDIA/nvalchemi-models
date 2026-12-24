# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Weight-only prep of the COLUMN-PRUNED readout fold (owned-row mode)."""

import weakref

import cutlass
import cutlass.cute as cute
import torch
from cutlass import Float32, Float64, Int32
from cutlass.cute.runtime import from_dlpack
from gemm_fold import prep_fold
from readout_fold_planes_cached import _prep_f16_columns

MAP_COUNT = 128
MAP_OFFSET = 129
MAP_INV = 130
MAP_WIDTH = 258


@cute.kernel
def _fold_support(
    centres: cute.Tensor,
    widths: cute.Tensor,
    env_params: cute.Tensor,
    fold_map: cute.Tensor,
    live_cols: cute.Tensor,
):
    """One CTA of 128 threads (one per centre): the live-centre compaction of both groups."""
    tid, _, _ = cute.arch.thread_idx()
    lane = cute.arch.lane_idx()
    warp = cute.arch.warp_idx()
    counts = cute.arch.alloc_smem(Int32, 8, alignment=16)
    lmask = (Int32(1) << lane) - 1
    for g in cutlass.range_constexpr(2):
        fold_map[g, MAP_INV + tid] = Int32(-1)
    cute.arch.sync_threads()
    total0 = Int32(0)
    total1 = Int32(0)
    for g in cutlass.range_constexpr(2):
        c = Float64(centres[g, tid])
        w = cute.abs(Float64(widths[g, tid]))
        cutoff = Float64(env_params[g, 0])
        live = (
            (cutoff > Float64(0.0))
            & ((c + Float64(8.0) * w) > Float64(0.0))
            & ((c - Float64(8.0) * w) < cutoff)
        )
        bal = cute.arch.vote_ballot_sync(live)
        if lane == 0:
            (counts + g * 4 + warp).store(Int32(cute.arch.popc(bal)))
        cute.arch.sync_threads()
        prefix = Int32(0)
        total = Int32(0)
        for ww in cutlass.range_constexpr(4):
            cnt = (counts + g * 4 + ww).load()
            if ww < warp:
                prefix = prefix + cnt
            total = total + cnt
        rank = prefix + Int32(cute.arch.popc(bal & lmask))
        if live:
            fold_map[g, tid] = rank
            fold_map[g, MAP_INV + rank] = tid
        else:
            fold_map[g, tid] = Int32(-1)
        if cutlass.const_expr(g == 0):
            total0 = total
        else:
            total1 = total
    if tid == 0:
        fold_map[0, MAP_COUNT] = total0
        fold_map[0, MAP_OFFSET] = Int32(0)
        fold_map[1, MAP_COUNT] = total1
        fold_map[1, MAP_OFFSET] = 4 * total0
        live_cols[0] = 4 * (total0 + total1)


@cute.kernel
def _fold_gather(fw: cute.Tensor, fwp: cute.Tensor, fold_map: cute.Tensor, live_cols: cute.Tensor):
    """fwp[:, newcol] = fw[:, old column of the live centre], zeros past the live columns."""
    cb, row, _ = cute.arch.block_idx()
    tid, _, _ = cute.arch.thread_idx()
    newcol = cb * 128 + tid
    if newcol < fwp.shape[1]:
        v = Float32(0.0)
        if newcol < live_cols[0]:
            off1 = fold_map[1, MAP_OFFSET]
            g = Int32(0)
            fold_map[0, MAP_COUNT]
            off = Int32(0)
            if newcol >= off1:
                g = Int32(1)
                fold_map[1, MAP_COUNT]
                off = off1
            rel = newcol - off
            b = rel % 4
            i = rel // 4
            m = fold_map[g, MAP_INV + i]
            v = fw[row, (g * 4 + b) * 128 + m]
        fwp[row, newcol] = v


@cute.jit
def _prepare_pruned(
    w1: cute.Tensor,
    wo0: cute.Tensor,
    wm0: cute.Tensor,
    wo1: cute.Tensor,
    wm1: cute.Tensor,
    centres: cute.Tensor,
    widths: cute.Tensor,
    env_params: cute.Tensor,
    fw: cute.Tensor,
    fwp: cute.Tensor,
    php: cute.Tensor,
    ehp: cute.Tensor,
    fold_map: cute.Tensor,
    live_cols: cute.Tensor,
    stream,
):
    prep_fold(w1, wo0, wm0, wo1, wm1, fw, stream)
    _fold_support(centres, widths, env_params, fold_map, live_cols).launch(
        grid=(1, 1, 1), block=(128, 1, 1), stream=stream
    )
    _fold_gather(fw, fwp, fold_map, live_cols).launch(
        grid=((fwp.shape[1] + 127) // 128, fwp.shape[0], 1), block=(128, 1, 1), stream=stream
    )
    _prep_f16_columns(fwp, php, ehp, 0).launch(
        grid=((php.shape[2] + 127) // 128, 1, 1), block=(128, 1, 1), stream=stream
    )


_PREP_CODE = {}
_PRUNED = {}
_retired = []


def cached_pruned_planes(weights, tables, stream):
    """(php, ehp, live_cols, fold_map) of the pruned fold; weights = (w_post1, w_occ0, w_mom0, w_occ1, w_mom1), tables = (rbf_centers, rbf_widths, env_params)."""
    params = tuple(weights) + tuple(tables)
    try:
        versions = tuple(p._version for p in params)
    except RuntimeError:
        versions = None
    shapes = tuple((tuple(p.shape), str(p.dtype), p.device) for p in params)
    key = (tuple(id(p) for p in params), shapes)
    entry = _PRUNED.get(key)
    same = entry is not None and all(ref() is p for ref, p in zip(entry[0], params))
    if same and versions is not None and entry[1] == versions:
        return entry[2]
    w1, wo0, wm0, wo1, wm1 = weights
    hidden = int(w1.shape[0])
    width = int(w1.shape[1]) // int(wo0.shape[0]) * int(wo0.shape[1])
    dev = w1.device
    if same:
        php, ehp, live_cols, fold_map = entry[2]
    else:
        php = torch.empty((2, hidden, width), dtype=torch.float16, device=dev)
        ehp = torch.empty((width,), dtype=torch.int32, device=dev)
        live_cols = torch.empty((1,), dtype=torch.int32, device=dev)
        fold_map = torch.empty((2, MAP_WIDTH), dtype=torch.int32, device=dev)
    fw = torch.empty((hidden, width), dtype=torch.float32, device=dev)
    fwp = torch.empty((hidden, width), dtype=torch.float32, device=dev)
    args = tuple(
        from_dlpack(t) for t in (*weights, *tables, fw, fwp, php, ehp, fold_map, live_cols)
    )
    fn = _PREP_CODE.get(shapes)
    if fn is None:
        fn = cute.compile(_prepare_pruned, *args, stream)
        _PREP_CODE[shapes] = fn
    fn(*args, stream)

    def _release(ref, cachekey=key):
        saved = _PRUNED.get(cachekey)
        if saved is not None and any(r() is None for r in saved[0]):
            # the weights died: dropped, not retired. Whatever can still replay a graph over this entry holds those weights
            # (a held capture replays bit for bit after its wrapper is dropped), so no such graph is left
            _PRUNED.pop(cachekey, None)

    refs = tuple(weakref.ref(p, _release) for p in params)
    prepared = (php, ehp, live_cols, fold_map)
    if key in _PRUNED:
        _retired.append(_PRUNED.pop(key))
    _PRUNED[key] = (refs, versions, prepared)
    return prepared
