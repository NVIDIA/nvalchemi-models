# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The K64 build of the 2-CTA persistent pair-tile engine: ``persistent_pair`` with ``chk=True`` (one 64-k x3 window per unit, one checkerboard-rounded promotion per window, a stream-K plan baked into the kernel as a compile-time tuple)."""

import persistent_pair as _e

plan = _e.plan
_sk_plan = _e._sk_plan
uses_sk = _e.uses_sk
window_ok = _e.window_ok
x3p2_kernel = _e.x3p2_kernel
x3p2_host = _e.x3p2_host


def run_qkv_norm(
    x,
    w,
    g_q,
    g_k,
    hq,
    eps,
    y,
    *,
    pdl=False,
    scatter=False,
    save=None,
    zero_dead=False,
    p2f=None,
    y_col0=0,
):
    """``y_col0`` > 0: ``y`` holds only the output columns ``[y_col0, N)`` (the key side ``[k | v | gk]`` straight into a key buffer)."""
    _e._gemm(
        0,
        x,
        w,
        None,
        None,
        g_q,
        g_k,
        hq,
        eps,
        y,
        save,
        pdl,
        scatter,
        zero_dead,
        p2f,
        ycol0=y_col0,
        chk=True,
    )


def run_o_dv(o, dmom, w_o, w_dv, y, *, pdl=False):
    g = o.as_strided((o.numel(),), (1,), o.storage_offset())
    _e._gemm(1, o, w_o, dmom, w_dv, g, g, 24, 1e-6, y, None, pdl, False, chk=True)


def run_gate_up(x, w, h, *, pdl=False, save=None, p2f=None):
    g = x.view(-1)
    _e._gemm(2, x, w, None, None, g, g, 24, 1e-6, h, save, pdl, False, p2f=p2f, chk=True)


def run_down(h, w, y, *, pdl=False):
    g = h.view(-1)
    _e._gemm(3, h, w, None, None, g, g, 24, 1e-6, y, None, pdl, False, chk=True)
