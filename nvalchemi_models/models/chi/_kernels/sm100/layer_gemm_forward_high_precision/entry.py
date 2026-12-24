# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CuTe DSL (sm100) named entries of the high-precision (three-term) layer forward GEMMs (``layer_gemm_forward_high_precision``), called through the op's entry table."""

import dispatch as G
import layer_fwd_three_term_prologue_rows as R
import mlp_chain as _chain
import torch


def _p2_source(p2):
    x_res = p2[2]
    if x_res.dim() != 2 or x_res.dtype != torch.float32:
        raise ValueError("x_res must be 2-D fp32")
    return x_res


def _rows(p2, fused, dead=None, big=False):
    """The P2 rows launch in the form the GEMM route takes: ``(A workspace, None)`` or, fused, ``(row source, (rs, g_b))`` (only ``v_out`` and the per-row statistic rs = rsqrt(mean(v^2) + eps), 0 on masked rows, are written)."""
    x_res = p2[2]
    if fused:
        rs = torch.empty((x_res.shape[0],), dtype=torch.float32, device=x_res.device)
        R.run_p2(p2, None, dead, rs=rs, rp=2 if big else 1)
        return (p2[8] if p2[0] >= 2 else x_res), (rs, p2[5])
    ws = torch.empty(x_res.shape, dtype=torch.float32, device=x_res.device)
    R.run_p2(p2, ws, dead, rp=2 if big else 1)
    return ws, None


def qkv_window_ok(m, k, n, device, scatter=False):
    """Whether ``run_qkv_norm(y_col0=)`` runs on this shape (``dispatch.qkv_window_ok``)."""
    return G.qkv_window_ok(m, k, n, device, scatter)


def run_qkv_norm(
    x, w, g_q, g_k, hq, eps, y, *, pdl=False, scatter=False, save=None, p2=None, y_col0=0
):
    """qkv_norm (phase 0): `y` = packed (or scatter) q / gq / k / v / gk after the per-head RMSNorm; `save` = the pre-norm [q | k]."""
    a = x if p2 is None else _p2_source(p2)
    G._check(a, w, y, save)
    hq = int(hq)
    if hq % 4 or not 4 <= hq <= 32 or (scatter and hq > 16):
        raise ValueError(f"hq {hq} outside the contract")
    gw2 = w.shape[0] - 3 * hq * G.DH
    if gw2 % (8 * G.NB) or not 8 * G.NB <= gw2 <= 32 * G.NB:
        raise ValueError(
            f"qkv width {w.shape[0]}: 2 GW = {gw2} is not 2 HL NB with HL a multiple of 4 in [4, 16]"
        )
    if y.shape[1] != (6 * hq * G.DH + gw2 if scatter else w.shape[0]) - int(y_col0):
        raise ValueError(f"y width {y.shape[1]} does not match the variant")

    def prep(gz, fused, big=False):
        dead = (y, hq, gw2 // 2) if scatter and not gz else None
        if p2 is not None:
            return _rows(p2, fused, dead, big)
        if dead is not None:
            raise G.NoRoute(
                "small_m_gemm_three_term_fwd qkv_norm: a PRO-0 dead-head scatter needs the P2 prologue (p2=)"
            )
        return a, None

    G.run_qkv_norm(
        a,
        w,
        g_q,
        g_k,
        hq,
        eps,
        y,
        pdl=pdl,
        scatter=scatter,
        save=save,
        prep=prep,
        pro=0 if p2 is None else int(p2[0]),
        **({"y_col0": int(y_col0)} if y_col0 else {}),
    )


def run_o_dv(o, dmom, w_o, w_dv, y, *, pdl=False):
    G.run_o_dv(o, dmom, w_o, w_dv, y, pdl=pdl)


def run_gate_up(x, w, h, *, pdl=False, save=None, p2=None):
    """gate_up (phase 2): `h = silu(g) u`; `save` = the gate / up accumulator."""
    if p2 is None:
        G.run_gate_up(x, w, h, pdl=pdl, save=save)
    else:
        G.run_gate_up(
            _p2_source(p2),
            w,
            h,
            pdl=pdl,
            save=save,
            prep=lambda fused, big=False: _rows(p2, fused, big=big),
        )


def run_down(h, w, y, *, pdl=False):
    G.run_down(h, w, y, pdl=pdl)


MLP_M_MIN, MLP_M_MAX, MLP_D_MAX, MLP_I_MAX = 64, 512, 4096, 16384


def mlp_ok(m, d, i, *, save=False):
    """Whether :func:`run_mlp` serves (M rows, model width D, MLP width I): M a multiple of 16 in [64, 512], D a multiple of 128 up to 4096, I a multiple of 128 up to 16384."""
    return (
        m % 16 == 0
        and MLP_M_MIN <= m <= MLP_M_MAX
        and d % 128 == 0
        and 128 <= d <= MLP_D_MAX
        and i % 128 == 0
        and 128 <= i <= MLP_I_MAX
    )


def run_mlp(w_gu, w_d, h, y, *, pdl=False, save=None, p2=None):
    """gate_up (+ swiglu, ``save`` = the gate / up accumulator) then down: ``y (M, D) = swiglu(P2(x) @ w_gu^T) @ w_d^T`` with the P2 prologue tuple ``p2`` (PRO 1 / 2 / 3, as :func:`run_gate_up`)."""
    _chain.run_mlp(w_gu, w_d, h, y, pdl=pdl, save=save, p2=p2)
