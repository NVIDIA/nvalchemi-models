# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CuTe DSL (sm_80) named entries of the default (bf16) layer forward GEMMs (``layer_gemm_forward``), called through the op's entry table."""

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import phase_gemm_warp_k as G
import torch
from cutlass.cute.runtime import from_dlpack
from refusal import BundleUnsupported

DH = 128
BLK = 128
NB = 64
CD = 24
_I31 = 2**31

_compiled = {}


def _ct(x, div=8):
    """torch tensor -> cute tensor with dynamic (compact, row-major) shape, 32-bit strides (every tensor < 2^31 elements); the contiguous mode divisible by `div`."""
    t = from_dlpack(x, assumed_align=16, use_32bit_stride=True)
    if x.dim() == 2:
        t = t.mark_compact_shape_dynamic(mode=1, stride_order=(0, 1), divisibility=div)
        t = t.mark_compact_shape_dynamic(mode=0, stride_order=(0, 1), divisibility=1)
    else:
        t = t.mark_compact_shape_dynamic(mode=0, divisibility=div)
    return t


def _stream():
    return cuda.CUstream(torch.cuda.current_stream().cuda_stream)


def _dummy(x, dtype):
    return torch.empty((16, 64), dtype=dtype, device=x.device)


_NSM = torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count


def _warps(bm, bn):
    if bn >= 128:
        return (1, 8) if bm == 16 else (2, 4)
    return (1, 4) if bm == 16 else (2, 2)


def _warps_any(bm, bn):
    """Warp grid for non-power-of-two BM tiles used by the one-wave epilogue planner."""
    even = (bm // 16) % 2 == 0
    if bn == 256:
        return (2, 4) if even else (1, 8)
    if bn == 128:
        return (2, 4) if (even and bm >= 64) else (1, 4)
    return (2, 2) if even else (1, 4)


def _plan_epi16(m, n, k, epi):
    """Cost model over every 16-row BM multiple; used only when it selects BM48 for a one-wave QKV grid."""
    best = None
    bns = (128,) if epi == G.EPI_QKV else (64, 128, 256)
    m16 = -(-m // 16) * 16
    for bn in bns:
        for bm in range(16, 129, 16):
            if bm > m16:
                break
            ctas = -(-m // bm) * (n // bn)
            stage_b = (bm + bn) * 128
            if 3 * stage_b > 150 * 1024:
                continue
            occ = 2 if (ctas > _NSM and 3 * stage_b <= 72 * 1024) else 1
            rounds = -(-ctas // (_NSM * occ))
            t_mma = bm * bn * k / (1024.0 * 0.75)
            t_in = (bm + bn) * k * 2 / min(60.0, 3400.0 / min(ctas, _NSM))
            t = rounds * occ * (max(t_mma, t_in) + 1500)
            if best is None or t < best[0] * 0.995:
                best = (t, bm, bn, ctas)
    _, bm, bn, ctas = best
    wm, wn = _warps_any(bm, bn)
    budget = (148 if ctas <= _NSM else 72) * 1024
    stages = max(3, min(8, budget // ((bm + bn) * 128), k // 64 + 1))
    return bm, bn, 64, stages, wm, wn, 1


def _cost(m, n, k, bm, bn, nsplit, epi):
    """sm_80 cost model (calibrated on A100 timings, in its own units): each SM streams its CTAs' A + B tiles, overlapped with the tensor-core time, plus a fixed cost per launch (the split-K reduce is a second launch plus its partial traffic)."""
    m_tiles = -(-m // bm)
    ctas = m_tiles * (n // bn) * nsplit
    per_sm = -(-ctas // _NSM)
    kc = k // nsplit
    out_b = bm * bn * (4 if (nsplit > 1 or epi in (G.EPI_F32, G.EPI_ODV)) else 2)
    cta_b = (bm + bn) * kc * 2 + out_b
    cta_t = max(cta_b / 28.0, bm * bn * kc / 1024.0) + 1200
    t = per_sm * cta_t + 5000
    if nsplit > 1:
        t += 5000 + (nsplit + 1) * m * n * 4 / (_NSM * 28.0)
    return t


def _pick_tiles(m, n, k, epi):
    """(bm, bn, stages, wm, wn, nsplit) minimising `_cost`; split-K only for the fp32 phases."""
    if epi == G.EPI_QKV and m <= 512:
        epi16 = _plan_epi16(m, n, k, epi)
        if epi16[0] == 48:
            return epi16
    k_tiles = k // 64
    bm_cap = 16
    while bm_cap < m and bm_cap < 128:
        bm_cap *= 2
    if epi == G.EPI_QKV:
        bns = (128,)
    elif epi == G.EPI_GU and ((m == 384 and k >= 1280) or m in (1024, 8192)):
        bns = (256, 128, 64)
    else:
        bns = (128, 64)
    splits = (1,)
    if epi in (G.EPI_F32, G.EPI_ODV):
        max_split = 1
        if epi == G.EPI_F32:
            max_split = 8 if m <= 64 else (4 if m <= 128 else 1)
        splits = (1,) + tuple(
            d for d in (2, 3, 4, 6, 8) if d <= max_split and k_tiles % d == 0 and k_tiles // d >= 2
        )
    best = None
    bm_choices = (
        (16, 32, 64, 96, 128) if epi == G.EPI_GU and m == 384 and k >= 1280 else (16, 32, 64, 128)
    )
    for bm in bm_choices:
        if bm > bm_cap:
            continue
        for bn in bns:
            for d in splits:
                c = _cost(m, n, k, bm, bn, d, epi)
                if best is None or c < best[0] * 0.98:
                    best = (c, bm, bn, d)
    _, bm, bn, nsplit = best
    if epi == G.EPI_GU and m == 64 and k == 768:
        bm, bn = 64, 64
    wm, wn = _warps(bm, bn)
    if epi == G.EPI_ODV and wm * wn <= 4 and (m <= 128 or m * n <= 200000):
        ctas = -(-m // bm) * (n // bn) * nsplit
        budget = (148 if ctas <= _NSM else 72) * 1024
        bk = 128 if k % (128 * nsplit) == 0 and k // (128 * nsplit) >= 2 else 64
        stages = max(3, min(8, budget // ((bm + bn) * bk * 2), -(-(k // bk) // nsplit) + 1))
        return bm, bn, bk, stages, wm, wn, nsplit, 2
    if epi == G.EPI_GU and -(-m // bm) * (n // bn) > _NSM:
        one = None
        for tbm, tbn in ((192, 128), (256, 128), (64, 256), (128, 256)):
            if tbm >= 2 * m or -(-m // tbm) * (n // tbn) > _NSM:
                continue
            if one is None or tbm + tbn < one[0] + one[1]:
                one = (tbm, tbn)
        if one is not None:
            bm, bn = one
            wm, wn = (4, 2) if bn == 128 else (2, 4)
            if bm == 64:
                return bm, bn, 64, 4, wm, wn, 1
            return bm, bn, 64, 3, wm, wn, 1
    ctas = -(-m // bm) * (n // bn) * nsplit
    budget = (148 if ctas <= _NSM else 72) * 1024
    bk = 64
    if (
        epi in (G.EPI_F32, G.EPI_ODV)
        and k % (128 * nsplit) == 0
        and k // (128 * nsplit) >= 2
        and budget // ((bm + bn) * 256) >= 3
    ):
        bk = 128
    stage_bytes = (bm + bn) * bk * 2
    kt_per = -(-(k // bk) // nsplit)
    stages = max(3, min(8, budget // stage_bytes, kt_per + 1))
    return bm, bn, bk, stages, wm, wn, nsplit


def _gemm(epi, a, w, a2, w2, gq, gk, y16, y32, s16, hq, eps, save=False, scatter=False):
    m, k = a.shape
    n = w.shape[0]
    cfg = _pick_tiles(m, n, k, epi)
    bm, bn, bk, stages, wm, wn, nsplit = cfg[:7]
    wk = cfg[7] if len(cfg) > 7 else 1
    out32 = y32
    if nsplit > 1:
        raise BundleUnsupported(
            f"small_m_gemm_fwd sm80: no split-K route (m={m} n={n} k={k}; split-K shapes are outside the release envelope)",
            "small_m_fwd_sm80_splitk",
        )
    m_tiles = -(-m // bm)
    if bm == 48:
        group_m = min(m_tiles, 8)
    else:
        group_m = 1
        while group_m < m_tiles and group_m < 8:
            group_m *= 2
    full_m = (m % bm) == 0
    direct_f32 = (
        wk == 1
        and full_m
        and ((epi == G.EPI_ODV and m * n >= 100000) or (epi == G.EPI_F32 and m * n >= 480000))
    )
    tail_first = epi == G.EPI_ODV and m == 64
    key = (
        "gemm",
        epi,
        bm,
        bn,
        bk,
        stages,
        wm,
        wn,
        bool(save),
        bool(scatter),
        nsplit > 1,
        group_m,
        full_m,
        direct_f32,
        tail_first,
        wk,
    )
    args = [
        _ct(a),
        _ct(w),
        _ct(a2, 4),
        _ct(w2),
        _ct(gq, 4),
        _ct(gk, 4),
        _ct(y16),
        _ct(out32, 4),
        _ct(s16),
    ]
    sc = (cutlass.Int32(hq), cutlass.Float32(eps), cutlass.Int32(nsplit))
    fn = _compiled.get(key)
    if fn is None:
        obj = G.PhaseGemm(
            epi,
            bm,
            bn,
            bk,
            stages,
            wm,
            wn,
            save=save,
            scatter=scatter,
            splitk=nsplit > 1,
            group_m=group_m,
            full_m=full_m,
            direct_f32=direct_f32,
            tail_first=tail_first,
            wk=wk,
        )
        fn = cute.compile(obj, *args, *sc, _stream())
        _compiled[key] = fn
    fn(*args, *sc, _stream())


def _p2_operand(p2, m_expected, k_expected, device):
    """The P2 rows launch: returns the bf16 A workspace (M, K) (and writes v_out for PRO >= 2)."""
    pro, eps, x_res, y_br, g_a, g_b, scalar, mask, v_out = p2
    pro = int(pro)
    if pro not in (1, 2, 3):
        raise ValueError("PRO must be 1, 2 or 3")
    m, k = x_res.shape
    if m != m_expected or k != k_expected:
        raise ValueError("P2 shapes do not match the GEMM")
    if k % 128 != 0 or k > 4096 or k < 128:
        raise ValueError("P2 needs D a multiple of 128 up to 4096")
    if mask.shape[0] != m or g_b.shape[0] != k:
        raise ValueError("P2 mask / g_b shape")
    if pro >= 2:
        if y_br.shape != x_res.shape or g_a.shape[0] != k or v_out.shape != x_res.shape:
            raise ValueError("P2 y_br / g_a / v_out shape")
    if pro == 3 and scalar.numel() != 1:
        raise ValueError("P2 scalar shape")
    a_ws = torch.empty((m, k), dtype=torch.bfloat16, device=device)
    yb = y_br if pro >= 2 else x_res
    ga = g_a if pro >= 2 else g_b
    sc = scalar if pro == 3 else g_b
    vo = v_out if pro >= 2 else x_res
    nthr = 256 if m == 64 else 128
    nch = (k + 4 * nthr - 1) // (4 * nthr)
    key = ("p2", pro, nch, nthr)
    args = [
        _ct(x_res, 4),
        _ct(yb, 4),
        _ct(ga, 4),
        _ct(g_b, 4),
        _ct(sc, 1),
        _ct(mask, 1),
        _ct(vo, 4),
        _ct(a_ws, 8),
    ]
    fn = _compiled.get(key)
    if fn is None:
        fn = cute.compile(G.P2Rows(pro, nch, nthr), *args, cutlass.Float32(eps), _stream())
        _compiled[key] = fn
    fn(*args, cutlass.Float32(eps), _stream())
    return a_ws


def _check_common(m, k, n):
    if m < 16 or m > 131072 or m % 16:
        raise ValueError("M out of scope")
    if k < 64 or k > 16384 or k % 64:
        raise ValueError("K out of scope")
    if n < 128 or n > 32768 or n % 128:
        raise ValueError("N out of scope")
    if m * k > _I31:
        raise ValueError("M * K over 2^31")


def run_gate_up(x, w, h, *, pdl=False, save=None, p2=None):
    """gate_up (phase 2): `h = silu(g) u` bf16 (gate / up interleaved in 128-row blocks of `w`); `save` = the (M, N) accumulator rounded once."""
    n, k = w.shape
    m = h.shape[0]
    _check_common(m, k, n)
    if n % 256 or tuple(h.shape) != (m, n // 2):
        raise ValueError("gate_up shapes")
    if save is not None and (tuple(save.shape) != (m, n) or m * n > _I31):
        raise ValueError("gate_up save shape")
    if p2 is not None:
        x = _p2_operand(p2, m, k, w.device)
    elif tuple(x.shape) != (m, k):
        raise ValueError("x shape")
    s16 = save if save is not None else _dummy(x, torch.bfloat16)
    _gemm(
        G.EPI_GU,
        x,
        w,
        _dummy(x, torch.float32),
        w,
        _dummy(x, torch.float32).view(-1),
        _dummy(x, torch.float32).view(-1),
        h,
        _dummy(x, torch.float32),
        s16,
        0,
        0.0,
        save=save is not None,
    )
