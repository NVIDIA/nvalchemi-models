# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CuTe DSL (sm_80) named entries of the default (bf16) layer forward GEMMs (``layer_gemm_forward``), called through the op's entry table."""

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import down_dispatch
import gate_up_planned
import layer_fwd_prologue_rows
import odv_dispatch
import phase_gemm as G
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


def _warps(bm, bn, epi=None):
    if bn == 128:
        if bm == 16:
            return (1, 8)
        if (bm == 32 and epi == G.EPI_QKV) or (bm == 64 and epi == G.EPI_GU):
            return (1, 4) if bm == 32 else (2, 2)
        return (2, 4)
    if bn == 32:
        return (1, 2) if bm == 16 else (2, 2)
    return (1, 4) if bm == 16 else (2, 2)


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


_FLEX_WARPS = {48: (1, 4), 96: (2, 4), 192: (4, 2)}


def _qkv_rows(m, n, bm):
    """qkv tiles are one head wide (the per-head norm), so the grid is (M tiles) x (heads): pick the tile height that puts the most M tiles in one wave of 108 SMs when a 48 / 96 / 192-row tile beats the power-of-two one."""
    heads = n // 128
    per = _NSM // heads
    if per < 1:
        return None
    rows = -(-m // per)
    rows = -(-rows // 16) * 16
    cur = bm * -(-(-(-m // bm) * heads) // _NSM)
    for cand in (48, 96, 192):
        if cand >= rows and cand < cur and -(-m // cand) * heads <= _NSM:
            return (cand,) + _FLEX_WARPS[cand]
    return None


def _gu_time(m, n, k, bm, gw):
    """sm_80 per-SM time model of a gate_up tile (in the cost model's units): the busiest SM's CTAs, each bound by its MMA work (a fraction of the tensor peak that depends on the tile rows) or by its bytes in + out."""
    ctas = -(-m // bm) * -(-(n // 2) // gw)
    bn = 2 * gw
    t_mma = bm * bn * k / (870.0 if bm >= 128 else 720.0)
    t_mem = ((bm + bn) * k * 2 + bm * bn * 2 + bm * gw * 2) / 30.0
    return -(-ctas // _NSM) * max(t_mma, t_mem)


def _gu_tile(m, n, k, bm, bn):
    """gate_up: the cost-model tile, or -- when the busiest-SM model puts it clearly (8 %) ahead -- one wave of a larger power-of-two tile or a gather tile of 48 / 80 h-columns."""
    cur = _gu_time(m, n, k, bm, bn // 2)
    best = None
    for cbm, gw, wm, wn in (
        (256, 64, 4, 2),
        (192, 64, 4, 2),
        (128, 128, 2, 4),
        (64, 48, 2, 2),
        (64, 80, 2, 2),
        (128, 48, 4, 2),
        (128, 80, 4, 2),
        (128, 96, 4, 2),
        (192, 96, 4, 2),
    ):
        if cbm > max(64, m):
            continue
        t = _gu_time(m, n, k, cbm, gw)
        if best is None or t < best[0]:
            best = (t, (cbm, gw, wm, wn))
    if best is not None and best[0] < 0.92 * cur:
        return best[1]
    return None


def _pick_tiles(m, n, k, epi):
    """(bm, bn, stages, wm, wn, nsplit) minimising `_cost`; split-K only for the fp32 phases."""
    k_tiles = k // 64
    bm_cap = 16
    while bm_cap < m and bm_cap < 128:
        bm_cap *= 2
    bns = (
        (128,)
        if epi == G.EPI_QKV
        else ((128, 64, 32) if epi in (G.EPI_F32, G.EPI_ODV) else (128, 64))
    )
    splits = (1,)
    if epi in (G.EPI_F32, G.EPI_ODV):
        max_split = 1
        if epi == G.EPI_F32:
            max_split = 8 if m <= 64 else (4 if m <= 128 else 1)
        splits = (1,) + tuple(
            d for d in (2, 3, 4, 6, 8) if d <= max_split and k_tiles % d == 0 and k_tiles // d >= 2
        )
    best = None
    for bm in (16, 32, 64, 128):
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
    wm, wn = _warps(bm, bn, epi)
    if epi == G.EPI_QKV:
        flex = _qkv_rows(m, n, bm)
        if flex is not None:
            bm, wm, wn = flex
            stages = (
                4
                if bm in (48, 96)
                else max(3, min(8, (148 * 1024) // ((bm + bn) * 128), k // 64 + 1))
            )
            return bm, bn, 64, stages, wm, wn, 1, 0
    gu_ctas = -(-m // bm) * (n // bn)
    if epi == G.EPI_GU and (gu_ctas > _NSM or (gu_ctas < 0.85 * _NSM and m >= 128)):
        alt = _gu_tile(m, n, k, bm, bn)
        if alt is not None:
            bm, gw, wm, wn = alt
            bn = 2 * gw
            stages = max(3, min(8, (148 * 1024) // ((bm + bn) * 128), k // 64 + 1))
            if bm == 64 and gu_ctas <= _NSM:
                stages = 4
            return bm, bn, 64, stages, wm, wn, 1, (gw if 128 % gw else 0)
    ctas = -(-m // bm) * (n // bn) * nsplit
    budget = (148 if ctas <= _NSM else 72) * 1024
    bk = 64
    if (
        epi in (G.EPI_F32, G.EPI_ODV)
        and (bm != 32 or k > 2048)
        and k % (128 * nsplit) == 0
        and k // (128 * nsplit) >= 2
        and budget // ((bm + bn) * 256) >= 3
    ):
        bk = 128
    stage_bytes = (bm + bn) * bk * 2
    kt_per = -(-(k // bk) // nsplit)
    stages = max(3, min(8, budget // stage_bytes, kt_per + 1))
    if (epi == G.EPI_QKV and bm == 32) or (epi == G.EPI_GU and bm == 64):
        stages = 4
    if epi == G.EPI_GU and bm == 128 and bn == 128 and k <= 768:
        stages = 3
    return bm, bn, bk, stages, wm, wn, nsplit, 0


def _gemm(epi, a, w, a2, w2, gq, gk, y16, y32, s16, hq, eps, save=False, scatter=False):
    m, k = a.shape
    n = w.shape[0]
    bm, bn, bk, stages, wm, wn, nsplit, gw = _pick_tiles(m, n, k, epi)
    out32 = y32
    if nsplit > 1:
        raise BundleUnsupported(
            f"small_m_gemm_fwd sm80: no split-K route (m={m} n={n} k={k}; split-K shapes are outside the release envelope)",
            "small_m_fwd_sm80_splitk",
        )
    m_tiles = -(-m // bm)
    group_m = min(m_tiles, 8)
    if epi == G.EPI_QKV and m_tiles * (n // bn) <= _NSM:
        group_m = 1
    full_m = (m % bm) == 0
    direct_f32 = full_m and (
        (epi == G.EPI_ODV and m * n >= 100000) or (epi == G.EPI_F32 and m * n >= 480000)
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
        gw,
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
            gw=gw,
        )
        fn = cute.compile(obj, *args, *sc, _stream())
        _compiled[key] = fn
    fn(*args, *sc, _stream())


def _p2_operand(p2, m_expected, k_expected, device):
    """The P2 rows launch (layer_fwd_prologue_rows's K / 4-thread rows kernel): returns the bf16 A workspace (M, K) (and writes v_out for PRO >= 2)."""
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
    layer_fwd_prologue_rows._get_prep(pro, k)(
        x_res,
        y_br if pro >= 2 else None,
        g_a if pro >= 2 else None,
        g_b,
        scalar if pro == 3 else None,
        mask,
        v_out if pro >= 2 else None,
        a_ws,
        float(eps),
    )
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


def run_qkv_norm(x, w, g_q, g_k, hq, eps, y, *, pdl=False, scatter=False, save=None, p2=None):
    """qkv_norm (phase 0): `y` = packed (or scatter-layout) q / gq / k / v / gk bf16 after the per-head RMSNorm of q and k; `save` = the fp32 pre-norm [q | k]."""
    hq = int(hq)
    n, k = w.shape
    m = y.shape[0]
    _check_common(m, k, n)
    qd = hq * DH
    if hq < 4 or hq > 32 or hq % 4:
        raise ValueError("hq out of scope")
    gw2 = n - 3 * qd
    if gw2 <= 0 or gw2 % 256:
        raise ValueError("qkv N does not match hq")
    width = n + (3 * qd if scatter else 0)
    if scatter and hq > 16:
        raise ValueError("scatter needs hq <= 16")
    if tuple(y.shape) != (m, width) or m * width > _I31:
        raise ValueError("qkv output shape")
    if save is not None and (tuple(save.shape) != (m, 2 * qd) or save.dtype != torch.float32):
        raise ValueError("qkv save shape")
    if g_q.shape[0] != DH or g_k.shape[0] != DH:
        raise ValueError("g_q / g_k shape")
    if p2 is not None:
        x = _p2_operand(p2, m, k, w.device)
    elif tuple(x.shape) != (m, k):
        raise ValueError("x shape")
    s32 = save if save is not None else _dummy(x, torch.float32)
    _gemm(
        G.EPI_QKV,
        x,
        w,
        _dummy(x, torch.float32),
        w,
        g_q,
        g_k,
        y,
        s32,
        y,
        hq,
        float(eps),
        save=save is not None,
        scatter=bool(scatter),
    )


def run_o_dv(o, dmom, w_o, w_dv, y, *, pdl=False):
    """o_dv (phase 1) is served by the in-CTA specialists of `odv_dispatch`."""
    odv_dispatch.run_o_dv(o, dmom, w_o, w_dv, y, pdl=pdl)


def run_gate_up(x, w, h, *, pdl=False, save=None, p2=None):
    """gate_up (phase 2): `h = silu(g) u` bf16 (gate / up interleaved in 128-row blocks of `w`); `save` = the (M, N) accumulator rounded once."""
    n, k = w.shape
    m = h.shape[0]
    if m in (1024, 8192) or (m == 512 and k <= 768) or (m == 384 and (k == 1024 or k >= 2048)):
        gate_up_planned.run_gate_up(x, w, h, pdl=pdl, save=save, p2=p2)
        return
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


def run_down(h, w, y, *, pdl=False):
    """down (phase 3, mlp_down): `y` (fp32) = h @ W_d^T --"""
    m, k = h.shape
    n = w.shape[0]
    _check_common(m, k, n)
    if tuple(y.shape) != (m, n):
        raise ValueError("down shapes")
    down_dispatch.run_down(h, w, y)
