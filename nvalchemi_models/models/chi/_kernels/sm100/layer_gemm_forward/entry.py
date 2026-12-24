# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CuTe DSL (sm100) named entries of the default (bf16) layer forward GEMMs (``layer_gemm_forward``), called through the op's entry table."""

import dispatch as G
import layer_fwd_prologue_rows as R
import torch

DH = 128


def _p2_operand(p2, dead=None, rowfirst=False):
    """The bf16 A operand of the P2 prologue in a per-call workspace (written by the rows launch, read by the GEMM)."""
    x_res = p2[2]
    if x_res.dim() != 2 or x_res.dtype != torch.float32:
        raise ValueError("x_res must be a 2-D fp32 tensor")
    ws = torch.empty(x_res.shape, dtype=torch.bfloat16, device=x_res.device)
    R.run_p2(p2, ws, dead, rowfirst=rowfirst)
    return ws


def run_qkv_norm(x, w, g_q, g_k, hq, eps, y, *, pdl=False, scatter=False, save=None, p2=None):
    """qkv_norm (phase 0): `y` = packed (or scatter) q / gq / k / v / gk bf16 after the per-head RMSNorm; `save` = the fp32 pre-norm [q | k]."""
    hq = int(hq)
    if scatter:
        gw2 = int(w.shape[0]) - 3 * hq * DH
        if gw2 <= 0 or gw2 % 2 or int(y.shape[1]) != 6 * hq * DH + gw2:
            raise ValueError(
                f"scatter y width {tuple(y.shape)} does not match the variant (hq {hq}, N {int(w.shape[0])})"
            )
    pro = int(p2[0]) if p2 is not None else 0
    zg = False
    if p2 is not None:
        xr = p2[2]
        m, d = int(xr.shape[0]), int(xr.shape[1])
        zg = scatter and G.zeros_in_gemm(m, d, save is not None, int(w.shape[0]))
        x = _p2_operand(
            p2,
            (y, hq, gw2 // 2) if (scatter and not zg) else None,
            rowfirst=scatter and zg,
        )
    elif scatter:
        raise G.BundleUnsupported(
            "small_m_gemm_fwd: qkv_norm scatter needs the P2 prologue (p2=)",
            "small_m_fwd_pro0_scatter",
        )
    G.run_qkv_norm(
        x,
        w,
        g_q,
        g_k,
        hq,
        eps,
        y,
        pdl=pdl and p2 is not None,
        scatter=scatter,
        save=save,
        pdl_all=p2 is not None,
        pro=pro,
        zdead=zg,
    )


def run_o_dv(o, dmom, w_o, w_dv, y, *, pdl=False):
    G.run_o_dv(o, dmom, w_o, w_dv, y, pdl=pdl)


def run_gate_up(x, w, h, *, pdl=False, save=None, p2=None):
    """gate_up (phase 2): `h = silu(g) u` bf16; `save` = the gate / up accumulator rounded once."""
    if p2 is not None:
        x = _p2_operand(p2)
    G.run_gate_up(x, w, h, pdl=pdl and p2 is not None, save=save, pdl_all=p2 is not None)


def run_down(h, w, y, *, pdl=False):
    G.run_down(h, w, y, pdl=pdl)
