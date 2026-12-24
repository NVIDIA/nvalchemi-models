# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Host helpers, operand checks, the split-K slot reader and the tile planner shared by the sm_90a o_dv / phase entries (`entry.py` and its route siblings): one copy, imported by bare name (the bundle loader cleans the siblings after the load)."""

import functools

import cutlass
import cutlass.cute as cute
import torch
from cutlass import Float32

DH = 128


EPI_F32, EPI_QKV, EPI_GU = 0, 1, 2


_SMEM_BUDGET = 220 * 1024


def _fake(dtype, ndim, div):
    """Fake (symbolic-shape) row-major tensor for compilation: contiguous last mode, row stride divisible by `div` elements."""
    if ndim == 1:
        return cute.runtime.make_fake_tensor(
            dtype, (cute.sym_int(),), stride=(1,), assumed_align=16
        )
    return cute.runtime.make_fake_tensor(
        dtype,
        (cute.sym_int(), cute.sym_int()),
        stride=(cute.sym_int64(divisibility=div), 1),
        assumed_align=16,
    )


def _stream():
    return cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)


MAX_ROWS = 131072


MAX_ACTIVATION_ELEMENTS = 1 << 31


def _numel_from_shape(t):
    total = 1
    for extent in t.shape:
        total *= int(extent)
    return total


def _check_activation(t, name):
    if t is not None and _numel_from_shape(t) > MAX_ACTIVATION_ELEMENTS:
        raise ValueError(f"{name} exceeds the 2^31-element activation limit")


def _validate_gemm_inputs(x, w, *, n_multiple=128):
    if x is None or w is None or len(x.shape) != 2 or len(w.shape) != 2:
        raise ValueError("GEMM operands must be rank-2")
    m, k = int(x.shape[0]), int(x.shape[1])
    n, wk = int(w.shape[0]), int(w.shape[1])
    if m < 16 or m > MAX_ROWS or m % 16:
        raise ValueError("M is outside the declared [16, 131072] multiple-of-16 scope")
    if k < 64 or k > 16384 or k % 64 or wk != k:
        raise ValueError("K is outside scope or inconsistent with the weight")
    if n < n_multiple or n > 32768 or n % n_multiple:
        raise ValueError("N is outside the declared scope")
    _check_activation(x, "activation")
    return m, n, k


def _validate_matrix(t, rows, cols, name):
    if t is None or len(t.shape) != 2 or tuple(t.shape) != (rows, cols):
        raise ValueError(f"{name} has an out-of-scope shape")
    _check_activation(t, name)


class _Slot:
    """Split-K partial slot s of this rank's rows: in the staged tile (rows r0 ..) when s is the rank itself, else in the receive buffer."""

    def __init__(self, own, recv, s, kz, r0):
        self.own, self.recv, self.s, self.kz, self.r0 = own, recv, s, kz, r0


@cute.jit
def _ld4(t, rr, c4):
    """4 fp32 of row rr, columns 4 c4 .. of a staged tile or of a split-K slot."""
    if cutlass.const_expr(isinstance(t, _Slot)):
        v = cute.make_rmem_tensor((1, 4), Float32)
        if t.s == t.kz:
            v.store(cute.local_tile(t.own, (1, 4), (t.r0 + rr, c4)).load())
        else:
            v.store(cute.local_tile(t.recv, (1, 4), (rr, c4)).load())
        return v.load()
    else:
        return cute.local_tile(t, (1, 4), (rr, c4)).load()


@functools.cache
def _sms():
    """SM count of the current device (132 on an H100 SXM, 114 on a PCIe card)."""
    return torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count


_MAX_CTAS = {2: 128, 3: 96, 4: 120, 6: 96, 8: 120}


def _feasible(bm, bn, split):
    """The staged C tile aliases the ring; split > 1 adds a dedicated receive buffer; >= 2 stages."""
    per_stage = (bm + bn) * 64 * 2
    ctile = bm * (bn + 8) * 4
    rbytes = split * ((bm + split - 1) // split) * (bn + 8) * 4 if split > 1 else 16
    stages = min(16, (_SMEM_BUDGET - 2048 - rbytes) // per_stage)
    return stages >= 2 and stages * per_stage >= ctile


def _plan_gu(m, n, k):
    """gate_up tile (bm, bn = 2 bh): fewest waves first (a second wave costs a whole latency-bound tile), then the smallest per-CTA max(tensor-core cycles, streaming cycles) (2048 bf16 MAC / clk / SM; ~85 B / clk / SM of latency-bound TMA streaming), then less streaming."""
    cands = []
    for bm in (64, 128, 192):
        if bm == 128 and m <= 64:
            continue
        mt = (m + bm - 1) // bm
        for bh in (128, 64, 32):
            if bm == 192 and bh != 64:
                continue
            ctas = mt * (n // (2 * bh))
            waves = (ctas + _sms() - 1) // _sms()
            stream = (bm + 2 * bh) * k * 2 / 85.0
            cands.append((waves, int(max(bm * 2 * bh * k / 2048.0, stream)), int(stream), -bh, bm))
    cands.sort()
    _, _, _, nbh, bm = cands[0]
    if m >= 128 and ((m + 127) // 128) * (n // 64) <= _sms():
        return 128, 64
    return bm, -2 * nbh


def _plan(epi, m, n, kt, splits=(1, 2, 4, 8), *, max_tile=None):
    """(bm, bn, split, mc, wn)."""
    k = kt * 64
    if epi == EPI_GU:
        bm, bn = _plan_gu(m, n, k)
        return bm, bn, 1, 1, _wn(epi, bm, bn)
    best = None
    tiles = _bm_bn_cands(epi, m, n, kt)
    if max_tile is not None:
        tiles = list(
            dict.fromkeys((min(bm, max_tile[0]), min(bn, max_tile[1])) for bm, bn in tiles)
        )
        if m <= 64:
            tiles.append((64, 32))
        if m > 64 and k >= 2048:
            tiles.append((128, 96))
    for bm, bn in tiles:
        mt = (m + bm - 1) // bm
        nt = (n + bn - 1) // bn
        for split in splits:
            if bn == 96 and split != 2:
                continue
            ctas = mt * nt * split
            max_ctas = (
                (_sms() // 2) * 2 if bn == 96 and split == 2 else _MAX_CTAS.get(split, _sms())
            )
            if split > 1 and (ctas > max_ctas or kt < 2 * split or not _feasible(bm, bn, split)):
                continue
            waves = (ctas + _sms() - 1) // _sms()
            kk = k / split
            cyc = max(bm * bn * kk / 2048.0, (bm + bn) * kk * 2 / 85.0)
            if split > 1:
                cyc += 600 + bm * bn * 4 * (split - 1) / split / 16.0
            if best is None or (waves, cyc) < best[0]:
                best = ((waves, cyc), bm, bn, split)
    bm, bn, split = best[1], best[2], best[3]
    return bm, bn, split, 1, _wn(epi, bm, bn)


def _wn(epi, bm, bn):
    """Two consumer warpgroups along N for a 64-row tile whose MMA is >= 64 wide (qkv, gate_up halves of 64 / 128)."""
    bh = bn // 2 if epi == EPI_GU else bn
    if epi == EPI_QKV and bm == 128:
        return 2
    if epi == EPI_GU and bm == 128 and bn >= 128:
        return 2
    return 2 if bm == 64 and bh >= 64 and epi != EPI_F32 else 1


def _bm_bn_cands(epi, m, n, kt=0):
    bms = (64,) if m <= 64 else ((128, 64) if m <= 512 else (128,))
    out = []
    if epi == EPI_QKV and m == 384:
        out.append((192, 128))
    elif epi == EPI_F32 and m == 384 and kt >= 50:
        out += [(192, 128), (192, 64)]
    for bm in bms:
        if epi == EPI_QKV:
            out.append((bm, 128))
        elif m > 512:
            mt = (m + 127) // 128
            for bn in (256, 128) if n % 256 == 0 and mt * (n // 256) >= _sms() else (128,):
                out.append((bm, bn))
        else:
            out += [(bm, 128), (bm, 64)]
    return out
