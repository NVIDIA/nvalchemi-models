# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CuTe DSL (sm100) named entries of the high-precision (three-term) layer backward GEMMs (``layer_gemm_backward_high_precision``), called through the op's entry table."""

import dispatch as G
import layer_bwd_three_term_prologue_rows as P
import torch


def _p3_operand(p3):
    eps, dn, x_v, y_br, g_a, g_b, scalar, dx_res, mask, dt_out = p3
    ws = torch.empty(x_v.shape, dtype=torch.float32, device=x_v.device)
    P.run_p3(dn, x_v, y_br, g_a, g_b, scalar, dx_res, mask, float(eps), ws, dt_out)
    return ws


def _check_o_dv(m, w_o, w_dv, go, gd):
    """The complete shape/dtype validation on the direct TS route."""
    G._rows(m)
    G._weight(w_o)
    n, k = w_o.shape
    if k % G.DH or not 4 <= k // G.DH <= 32 or k // G.DH % 4:
        raise ValueError(f"w_o columns {k} != HQ DH for HQ a multiple of 4 in [4, 32]")
    k2 = w_dv.shape[-1]
    if k2 % (4 * G.CD) or not 4 * G.CD <= k2 <= 16 * G.CD:
        raise ValueError(f"w_dv columns {k2} != HL CD for HL a multiple of 4 in [4, 16]")
    G._weight(w_dv, rows=n, cols=k2, k_rule=False)
    G._shape(go, m, k)
    G._shape(gd, m, k2)
    G._fp32(go, gd)


def run_qkv_norm_bwd(dq, dk, dv, dgq, dgk, qk, w, g_q, g_k, hq, eps, dx, *, pdl=False):
    G.check_qkv_norm_bwd(dq, dk, dv, dgq, dgk, qk, w, g_q, g_k, hq, dx)
    G.run_qkv_norm_bwd(dq, dk, dv, dgq, dgk, qk, w, g_q, g_k, hq, eps, dx, pdl=pdl)


def run_o_dv_bwd(dy, w_o, w_dv, go, gd, *, pdl=False, p3=None):
    """o_dv_bwd (phase 1): `go = dy @ W_o`, `gd = dy @ W_dv`; P3 in front when `p3` is given."""
    if p3 is not None:
        _check_o_dv(go.shape[0], w_o, w_dv, go, gd)
        dy = _p3_operand(p3)
    G.run_o_dv_bwd(dy, w_o, w_dv, go, gd, pdl=pdl)


class DeferredDn:
    """``dn`` handed over as the producer's split-K partials (its reduce launch skipped): ``ws`` (ns, M, D) fp32, summed by the P3 rows in the reduce's order (``rg`` contiguous slice groups); rows [0, h0) are the plain rows of ``direct`` (the producer wrote them itself), rows [h0, M) the partials' sum."""

    is_deferred_dn = True

    def __init__(self, ws, ns, rg, h0, direct):
        self.ws, self.ns, self.rg, self.h0, self.direct = ws, int(ns), int(rg), int(h0), direct


DEFER_MAX_SPLITS = 16


class _Defer:
    def __init__(self, ws=None, query=False):
        self.ws, self.query = ws, query


def gate_up_bwd_defer(m, n, k, *, pdl=False, device="cuda"):
    """(ns, (rg, h0), M, K): the fp32 workspace (ns, M, K) ``run_gate_up_bwd(..., defer_ws=)`` fills instead of launching its split-K reduce at (M, N = 2 I, K = D), or None (that route writes dx itself)."""
    import torch as _t

    dev = _t.device(device)
    dh = _t.empty((m, n // 2), dtype=_t.float32, device=dev)
    gu = _t.empty((m, n), dtype=_t.float32, device=dev)
    w = _t.empty((n, k), dtype=_t.bfloat16, device=dev)
    dx = _t.empty((m, k), dtype=_t.float32, device=dev)
    spec = G.run_gate_up_bwd(dh, gu, w, dx, pdl=pdl, defer=_Defer(query=True))
    if spec is not None and int(spec[0]) > DEFER_MAX_SPLITS:
        return None
    return None if spec is None else (int(spec[0]), (int(spec[1]), int(spec[2])), int(m), int(k))


def deferred_dn(ws, spec, direct):
    """The consumer's ``dn`` over the workspace ``ws`` of ``gate_up_bwd_defer``'s ``spec`` (ns, (rg, h0), M, K)."""
    ns, (rg, h0), _, _ = spec
    return DeferredDn(ws, ns, rg, h0, direct)


def run_gate_up_bwd(dh, gu, w, dx, *, pdl=False, defer_ws=None):
    """``defer_ws`` (a (ns, M, K) fp32 buffer of ``gate_up_bwd_defer``'s spec): returns a ``DeferredDn`` for the consumer's P3 rows when the route deferred its reduce there, else None (dx written in full)."""
    if defer_ws is None:
        G.run_gate_up_bwd(dh, gu, w, dx, pdl=pdl)
        return None
    spec = G.run_gate_up_bwd(dh, gu, w, dx, pdl=pdl, defer=_Defer(ws=defer_ws))
    return None if spec is None else DeferredDn(defer_ws, spec[0], spec[1], spec[2], dx)


def run_down_bwd(dy, w, dh, *, pdl=False, p3=None):
    """down_bwd (phase 3): `dh = dy @ W_d`; P3 in front when `p3` is given."""
    if p3 is not None:
        m = dh.shape[0]
        G._rows(m)
        G._weight(w)
        G._shape(dh, m, w.shape[1])
        dy = _p3_operand(p3)
    G.run_down_bwd(dy, w, dh, pdl=pdl)
