# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The Hopper / Ampere entry of the layer's last row phases (rows_last): ``run_p2(p2, ws)``, the call ``SharedRows.run_residual_norms`` makes, over the one plain kernel ``rows_last.py`` (this folder: single source for sm90 and sm80, ec and sp; the sp bf16 ``xn`` is served from here too)."""

from __future__ import annotations

import rows_last as K
import torch

D_VALIDATED = (768, 1024, 1280, 2048)
M_MAX = 131072


def _as_pro2(p2):
    """PRO 1 ``(1, eps, x, None, None, g, None, mask, None)`` as the PRO 2 call it equals: ``y_br = x``, ``g_a = 0``, a scratch ``v_out``."""
    pro, eps, x, y_br, g_a, g_b, scalar, mask, v_out = p2
    if int(pro) != 1:
        return p2
    return (2, eps, x, x, torch.zeros_like(g_b), g_b, None, mask, torch.empty_like(x))


def supports_p2(p2, ws) -> str | None:
    """None when this call is inside the kernel's contract, else the reason it is not."""
    if int(p2[0]) not in (1, 2, 3):
        return f"PRO {p2[0]}: no kernel for this prologue"
    if int(p2[0]) == 1 and (p2[2] is None or p2[5] is None):
        return "PRO 1 takes x and a gain"
    pro, _eps, x_res, y_br, g_a, g_b, scalar, mask, v_out = _as_pro2(p2)
    if x_res.dim() != 2:
        return "x_res must be 2-D"
    m, d = int(x_res.shape[0]), int(x_res.shape[1])
    if d not in D_VALIDATED:
        return f"D={d} outside the validated widths {D_VALIDATED}"
    if m < 16 or m % 16 or m > M_MAX:
        return f"M={m} outside the kernel's contract (a multiple of 16, 16 .. {M_MAX})"
    if ws.dtype not in (torch.float32, torch.bfloat16):
        return f"ws dtype {ws.dtype} (this kernel writes fp32 or bf16)"
    for name, t, shape in (
        ("x_res", x_res, (m, d)),
        ("y_br", y_br, (m, d)),
        ("v_out", v_out, (m, d)),
        ("g_a", g_a, (d,)),
        ("g_b", g_b, (d,)),
    ):
        if (
            t is None
            or t.dtype != torch.float32
            or tuple(t.shape) != shape
            or not t.is_contiguous()
        ):
            return f"{name}: not a contiguous fp32 tensor of shape {shape}"
    if tuple(ws.shape) != (m, d) or not ws.is_contiguous():
        return f"ws: not a contiguous {(m, d)} tensor"
    if (
        mask is None
        or mask.dtype != torch.int32
        or tuple(mask.shape) != (m,)
        or not mask.is_contiguous()
    ):
        return "mask must be int32 (M,)"
    if int(pro) == 3 and (scalar is None or scalar.dtype != torch.float32 or scalar.numel() != 1):
        return "PRO 3 takes a 1-element fp32 scalar"
    if v_out.data_ptr() in (x_res.data_ptr(), y_br.data_ptr()):
        return "v_out aliases an input"
    return None


def run_p2(p2, ws, dead=None, rowfirst=False):
    """One launch: ``ws`` = the normed operand of ``p2 = (pro, eps, x_res, y_br, g_a, g_b, scalar, mask, v_out)``, ``v_out`` = v."""
    if dead is not None:
        raise ValueError("rows_last: the scatter dead-head zeroing is not part of this kernel")
    why = supports_p2(p2, ws)
    if why is not None:
        raise ValueError(f"rows_last: {why}")
    pro, eps, x_res, y_br, g_a, g_b, scalar, mask, v_out = _as_pro2(p2)
    sc = scalar if int(pro) == 3 else g_b[:1]
    K.run(x_res, y_br, g_a, g_b, sc, mask, float(eps), int(pro), v_out, ws)
