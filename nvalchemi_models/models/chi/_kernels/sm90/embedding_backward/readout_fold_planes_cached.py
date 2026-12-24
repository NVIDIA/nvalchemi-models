# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CuTe folded backward with cached weight planes under constraint 7b."""

import weakref

import cutlass
import cutlass.cute as cute
import torch
from cutlass import BFloat16, Float16, Float32, Int32
from cutlass.cute.runtime import from_dlpack
from cutlass.utils import SmemAllocator
from gemm_fold import prep_fold


@cute.jit
def _store_planes(P: cute.Tensor, row, col, v: Float32):
    hf = (v.bitcast(Int32) & Int32(-65536)).bitcast(Float32)
    hi = hf.to(BFloat16)
    residual = v - hf
    mid = residual.to(BFloat16)
    lo = (residual - mid.to(Float32)).to(BFloat16)
    P[0, row, col] = hi
    P[1, row, col] = mid
    P[2, row, col] = lo


@cute.jit
def _col_pow2_f32(e):
    return (Int32(e + 127) << 23).bitcast(Float32)


@cute.kernel
def _prep_f16_columns(X: cute.Tensor, P: cute.Tensor, E: cute.Tensor, OFFSET: cutlass.Constexpr):
    """Column-scaled fp16 hi / lo planes of X[:, OFFSET:OFFSET+N]."""
    block, _, _ = cute.arch.block_idx()
    tid, _, _ = cute.arch.thread_idx()
    n = block * 128 + tid
    K = P.shape[1]
    if n < P.shape[2]:
        m = Float32(0.0)
        for k in cutlass.range(K, unroll=4):
            m = cute.max(m, cute.abs(X[k, OFFSET + n]))
        e = Int32(0)
        if m > Float32(0.0):
            field = (m.bitcast(Int32) >> 23) & Int32(255)
            if field == Int32(0):
                field = (((m * _col_pow2_f32(64)).bitcast(Int32) >> 23) & Int32(255)) - Int32(64)
            e = Int32(141) - field
        E[n] = e
        e1 = e >> 1
        s1 = _col_pow2_f32(e1)
        s2 = _col_pow2_f32(e - e1)
        for k in cutlass.range(K, unroll=4):
            x = (X[k, OFFSET + n] * s1) * s2
            h = x.to(Float16)
            P[0, k, n] = h
            P[1, k, n] = (x - h.to(Float32)).to(Float16)


@cute.kernel
def _reduce_column_exponents(E: cute.Tensor, minimum: cute.Tensor):
    tid, _, _ = cute.arch.thread_idx()
    value = Int32(2147483647)
    for tile in cutlass.range_constexpr((E.shape[0] + 127) // 128):
        index = tile * 128 + tid
        if index < E.shape[0]:
            value = cute.min(value, E[index])
    for shift in cutlass.range_constexpr(5):
        value = cute.min(value, cute.arch.shuffle_sync_bfly(value, 16 >> shift))
    allocator = SmemAllocator()
    parts = allocator.allocate_tensor(Int32, cute.make_layout(4))
    if tid % 32 == 0:
        parts[tid // 32] = value
    cute.arch.sync_threads()
    if tid == 0:
        result = parts[0]
        for warp in cutlass.range_constexpr(1, 4):
            result = cute.min(result, parts[warp])
        minimum[0] = result


@cute.jit
def _prepare(
    wn: cute.Tensor,
    w2: cute.Tensor,
    w1: cute.Tensor,
    wo0: cute.Tensor,
    wm0: cute.Tensor,
    wo1: cute.Tensor,
    wm1: cute.Tensor,
    fw: cute.Tensor,
    pn: cute.Tensor,
    p2: cute.Tensor,
    pf: cute.Tensor,
    en: cute.Tensor,
    e2: cute.Tensor,
    ph: cute.Tensor,
    eh: cute.Tensor,
    minimum_fused_embedding: cute.Tensor,
    stream,
):
    prep_fold(w1, wo0, wm0, wo1, wm1, fw, stream)
    _prep_f16_columns(wn, pn, en, wn.shape[1] - pn.shape[2]).launch(
        grid=((pn.shape[2] + 127) // 128, 1, 1), block=(128, 1, 1), stream=stream
    )
    _prep_f16_columns(w2, p2, e2, 0).launch(
        grid=((p2.shape[2] + 127) // 128, 1, 1), block=(128, 1, 1), stream=stream
    )
    _reduce_column_exponents(e2, minimum_fused_embedding).launch(
        grid=(1, 1, 1), block=(128, 1, 1), stream=stream
    )
    _prep_f16_columns(fw, ph, eh, 0).launch(
        grid=((ph.shape[2] + 127) // 128, 1, 1), block=(128, 1, 1), stream=stream
    )


_PREP_CODE = {}
_WEIGHT_PLANES = {}
_retired = []


def _cached_weight_planes(weights, eps, stream):
    """Prepare only weight-derived state, invalidated by identity or mutation."""
    wn, w2, w1, wo0, wm0, wo1, wm1 = weights
    try:
        versions = tuple(w._version for w in weights)
    except RuntimeError:
        versions = None
    shapes = tuple((tuple(w.shape), str(w.dtype), w.device) for w in weights)
    key = (tuple(id(w) for w in weights), float(eps), shapes)
    entry = _WEIGHT_PLANES.get(key)
    same_weights = entry is not None and all(ref() is w for ref, w in zip(entry[0], weights))
    if same_weights and versions is not None and entry[1] == versions:
        return entry[2]
    d = wn.shape[0]
    hidden = w1.shape[0]
    groups = w1.shape[1] // (4 * wo0.shape[0])
    width = groups * 4 * wo0.shape[1]
    if same_weights:
        pn, p2, pf, en, e2, ph, eh, minimum_fused_embedding = entry[2]
    else:
        pn = torch.empty((2, d, d), dtype=torch.float16, device=wn.device)
        p2 = torch.empty((2, *w2.shape), dtype=torch.float16, device=w2.device)
        en = torch.empty((d,), dtype=torch.int32, device=wn.device)
        e2 = torch.empty((w2.shape[1],), dtype=torch.int32, device=w2.device)
        ph = torch.empty((2, hidden, width), dtype=torch.float16, device=w1.device)
        pf = ph
        eh = torch.empty((width,), dtype=torch.int32, device=w1.device)
        minimum_fused_embedding = torch.empty((1,), dtype=torch.int32, device=w1.device)
    fw = torch.empty((hidden, width), dtype=torch.float32, device=w1.device)
    args = tuple(
        from_dlpack(t) for t in (*weights, fw, pn, p2, pf, en, e2, ph, eh, minimum_fused_embedding)
    )
    fn = _PREP_CODE.get(shapes)
    if fn is None:
        fn = cute.compile(_prepare, *args, stream)
        _PREP_CODE[shapes] = fn
    fn(*args, stream)

    def _release_unused_weight(ref, cachekey=key):
        saved = _WEIGHT_PLANES.get(cachekey)
        if saved is not None and any(r() is None for r in saved[0]):
            # the weights died: dropped, not retired. Whatever can still replay a graph over this entry holds those weights
            # (a held capture replays bit for bit after its wrapper is dropped), so no such graph is left
            _WEIGHT_PLANES.pop(cachekey, None)

    refs = tuple(weakref.ref(w, _release_unused_weight) for w in weights)
    prepared = (pn, p2, pf, en, e2, ph, eh, minimum_fused_embedding)
    if key in _WEIGHT_PLANES:
        _retired.append(_WEIGHT_PLANES.pop(key))
    _WEIGHT_PLANES[key] = (refs, versions, prepared)
    return prepared
