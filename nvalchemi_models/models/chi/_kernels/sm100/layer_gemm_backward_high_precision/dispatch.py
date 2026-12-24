# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import layer_bwd_three_term_down_wide as _c
import layer_bwd_three_term_small_m as _e
import torch

DH = 128
NB = 64
CD = 24
M_MAX = 131072
INT32 = 1 << 31


def _fp32(*ts):
    for t in ts:
        if t.dtype != torch.float32 or t.dim() < 2:
            raise ValueError(
                "every activation / cotangent / saved-state / output tensor is a >= 2-D fp32 tensor"
            )
        if t.numel() > INT32:
            raise ValueError(
                f"a tensor of {t.numel()} elements > 2^31: outside the int32 element-offset scope"
            )
        if t.stride(-1) != 1 or any(s % 4 for s in t.stride()[:-1]) or t.data_ptr() % 16:
            raise ValueError("fp32 tensors must be row-contiguous with 16-byte aligned rows")


def _weight(w, rows=None, cols=None, k_rule=True):
    if (
        w.dtype != torch.bfloat16
        or w.dim() != 2
        or w.stride(1) != 1
        or w.stride(0) % 8
        or w.data_ptr() % 16
    ):
        raise ValueError("a weight is a 2-D row-major bf16 (N, K) tensor with 16-byte aligned rows")
    n, k = w.shape
    if n % 128 or not 128 <= n <= 32768:
        raise ValueError(
            f"weight rows N {n} outside the contract (multiple of 128 in [128, 32768])"
        )
    if k_rule and (k % 64 or not 64 <= k <= 16384):
        raise ValueError(
            f"weight columns K {k} outside the contract (multiple of 64 in [64, 16384])"
        )
    if rows is not None and n != rows:
        raise ValueError(f"weight rows {n} != {rows}")
    if cols is not None and k != cols:
        raise ValueError(f"weight columns {k} != {cols}")


def _rows(m):
    if m % 16 or not 16 <= m <= M_MAX:
        raise ValueError(f"M {m} outside the contract (multiple of 16 in [16, {M_MAX}])")


def _shape(t, *shape):
    if tuple(t.shape) != tuple(shape):
        raise ValueError(f"tensor shape {tuple(t.shape)} != expected {tuple(shape)}")


def check_qkv_norm_bwd(dq, dk, dv, dgq, dgk, qk, w, g_q, g_k, hq, dx):
    """the complete shape / dtype / scope validation of qkv_norm_bwd (shared by the prep + GEMM chain and the one-launch route)"""
    hq = int(hq)
    m = qk.shape[0]
    _rows(m)
    if hq % 4 or not 4 <= hq <= 32:
        raise ValueError(f"hq {hq} outside the contract (multiple of 4 in [4, 32])")
    gw = dgq.shape[-1]
    if gw % (4 * NB) or not 4 * NB <= gw <= 16 * NB:
        raise ValueError(f"GW {gw} != HL NB for HL a multiple of 4 in [4, 16]")
    n = 3 * hq * DH + 2 * gw
    _weight(w, rows=n)
    k = w.shape[1]
    for t in (dq, dk, dv):
        _shape(t, hq, m, DH)
    _shape(dgq, m, gw)
    _shape(dgk, m, gw)
    _shape(qk, m, 2 * hq * DH)
    _shape(dx, m, k)
    _fp32(dq, dk, dv, dgq, dgk, qk, dx)
    for g in (g_q, g_k):
        if (
            g.dtype != torch.float32
            or tuple(g.shape) != (DH,)
            or g.stride(0) != 1
            or g.data_ptr() % 16
        ):
            raise ValueError("g_q / g_k are contiguous fp32 (DH,) gains")
    if m * n > INT32:
        raise ValueError("the fp32 operand P (M, N) exceeds 2^31 elements")


def run_qkv_norm_bwd(dq, dk, dv, dgq, dgk, qk, w, g_q, g_k, hq, eps, dx, *, pdl=False):
    check_qkv_norm_bwd(dq, dk, dv, dgq, dgk, qk, w, g_q, g_k, hq, dx)
    _e.qkv_norm_bwd(dq, dk, dv, dgq, dgk, qk, w, g_q, g_k, int(hq), float(eps), dx, bool(pdl))


def run_o_dv_bwd(dy, w_o, w_dv, go, gd, *, pdl=False):
    m = dy.shape[0]
    _rows(m)
    _weight(w_o)
    n, k = w_o.shape
    if k % DH or not 4 <= k // DH <= 32 or k // DH % 4:
        raise ValueError(f"w_o columns {k} != HQ DH for HQ a multiple of 4 in [4, 32]")
    k2 = w_dv.shape[-1]
    if k2 % (4 * CD) or not 4 * CD <= k2 <= 16 * CD:
        raise ValueError(f"w_dv columns {k2} != HL CD for HL a multiple of 4 in [4, 16]")
    _weight(w_dv, rows=n, cols=k2, k_rule=False)
    _shape(dy, m, n)
    _shape(go, m, k)
    _shape(gd, m, k2)
    _fp32(dy, go, gd)
    _e.o_dv_bwd(dy, w_o, w_dv, go, gd, bool(pdl), m >= 4096 and n <= 2048)


def run_gate_up_bwd(dh, gu, w, dx, *, pdl=False, defer=None):
    """``defer``: see ``layer_bwd_three_term_small_m.gemm3``; returns the route's (S, RG, H0) spec when it deferred (or, with ``defer.query``, would defer) its reduce, else None."""
    m = gu.shape[0]
    _rows(m)
    _weight(w)
    n, k = w.shape
    if n % 256:
        raise ValueError(
            f"W_gu rows {n} must be a multiple of 256 (gate / up interleaved in 128-row blocks)"
        )
    _shape(dh, m, n // 2)
    _shape(gu, m, n)
    _shape(dx, m, k)
    _fp32(dh, gu, dx)
    return _e.gate_up_bwd(dh, gu, w, dx, bool(pdl), defer)


def gate_up_engine(m, n, k):
    """The engine of gate_up_bwd at (M, N = 2 I, K = D)."""
    return "layer_bwd_three_term_small_m"


def run_down_bwd(dy, w, dh, *, pdl=False):
    m = dy.shape[0]
    _rows(m)
    _weight(w)
    n, k = w.shape
    _shape(dy, m, n)
    _shape(dh, m, k)
    _fp32(dy, dh)
    if n >= 2048 and k >= 8192 and 256 < m < 512:
        _c.plain_bwd(dy, w, None, dh, None, bool(pdl))
    else:
        _e.down_bwd(dy, w, dh, bool(pdl))
