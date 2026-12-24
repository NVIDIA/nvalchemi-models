# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Named entry of the high-precision MLP chain (CuTe DSL, sm100), called through the op's entry table: the MLP chain"""

import mlp_chain_fused as _fc
import mlp_chain_mid_m as _var
import mlp_chain_phases as G
import mlp_chain_prologue_rows as R
import torch

D_MAX = 4096
M_MIN, M_MAX = 64, 512

_C, _MID, _E, _H = (768, 3072), (1024, 4096), (1280, 5120), (2048, 8192)

_VAR, _VAR64, _VAR64N = ("var", False), ("var", True), ("varnp", True)
_GATE = {
    (256, _C, False): _VAR64,
    (384, _C, False): _VAR64,
    (128, _MID, False): _VAR64,
    (256, _MID, False): _VAR64,
    (384, _MID, False): _VAR64N,
    (128, _E, False): _VAR64,
    (256, _E, False): _VAR64N,
    (384, _E, False): _VAR64,
    (256, _H, False): _VAR64N,
}


_VAR_DOWN = {(256, _C), (384, _C), (256, _MID), (384, _MID), (256, _H), (128, _H), (256, _E)}


def _check(w_gu, w_d, h, y, save, p2):
    if p2 is None or len(p2) != 9:
        raise ValueError(
            "run_mlp takes the P2 tuple (pro, eps, x_res, y_br, g_a, g_b, scalar, mask, v_out)"
        )
    x_res = p2[2]
    if not isinstance(x_res, torch.Tensor) or x_res.dim() != 2 or x_res.dtype != torch.float32:
        raise ValueError("x_res must be 2-D fp32")
    m, d = x_res.shape
    if m % 16 or not M_MIN <= m <= M_MAX:
        raise ValueError(f"M {m} outside the contract (a multiple of 16 in [{M_MIN}, {M_MAX}])")
    if d % 128 or not 128 <= d <= D_MAX:
        raise ValueError(f"D {d} outside the contract (a multiple of 128 up to {D_MAX})")
    if (
        w_gu.dim() != 2
        or w_d.dim() != 2
        or w_gu.dtype != torch.bfloat16
        or w_d.dtype != torch.bfloat16
    ):
        raise ValueError("the weights must be 2-D bf16")
    n, i = w_gu.shape[0], w_d.shape[1]
    if w_gu.shape[1] != d or n % 256 or n != 2 * i or tuple(w_d.shape) != (d, i):
        raise ValueError(
            f"weights {tuple(w_gu.shape)} / {tuple(w_d.shape)} do not match D {d}: W_gu (2 I, D), W_d (D, I)"
        )
    if (
        tuple(h.shape) != (m, i)
        or tuple(y.shape) != (m, d)
        or (save is not None and tuple(save.shape) != (m, n))
    ):
        raise ValueError("h (M, I), y (M, D), save (M, 2 I) expected")
    G._check(x_res, w_gu, h, save, gate=True)
    G._check(h, w_d, y)


def _rows(p2, big):
    """The P2 rows launch writing the fp32 A operand to a per-call workspace (``big``: pack row groups per CTA so the full-smem GEMM CTAs find more SMs free for their PDL-overlapped prologue)."""
    x_res = p2[2]
    ws = torch.empty(x_res.shape, dtype=torch.float32, device=x_res.device)
    R.run_p2(p2, ws, None, rp=2 if big else 1)
    return ws


def _gate_up(eng, a, w, h, pdl, save):
    kind, k64 = eng
    if kind == "varnp":
        _var.gemm(
            2, a, w, None, None, None, None, 24, 1e-6, h, save, False, pdl, k32=True, k64=True
        )
        return
    k32 = G._k32_class(2, a, w, False, save)
    k64 = k64 or G._k64_class(2, a, w, False, save)
    _var.gemm(2, a, w, None, None, None, None, 24, 1e-6, h, save, False, pdl, k32=k32, k64=k64)


def _seed_rows(p2):
    def prep(fused, big=False):
        x_res = p2[2]
        if fused:
            rs = torch.empty((x_res.shape[0],), dtype=torch.float32, device=x_res.device)
            R.run_p2(p2, None, None, rs=rs, rp=2 if big else 1)
            return (p2[8] if p2[0] >= 2 else x_res), (rs, p2[5])
        return _rows(p2, big), None

    return prep


_FUSE = {
    (64, _C, False): (24, 2),
    (64, _C, True): (24, 2),
    (128, _C, False): (48, 2),
    (128, _C, True): (48, 2),
    (64, _MID, False): (32, 2),
    (64, _MID, True): (32, 2),
    (128, _MID, False): (64, 2),
    (128, _MID, True): (64, 2),
}


def run_mlp(w_gu, w_d, h, y, *, pdl=False, save=None, p2=None):
    """The MLP chain as production calls it: P2 rows, gate_up (+ swiglu epilogue, optional ``save`` = the gate / up accumulator) writing ``h (M, I)`` fp32, then down ``y (M, D) = h @ w_d^T``."""
    _check(w_gu, w_d, h, y, save, p2)
    pdl = bool(pdl)
    x_res = p2[2]
    m, d = x_res.shape
    cls = (d, w_d.shape[1])
    fcfg = _FUSE.get((m, cls, save is not None))
    if m == 64 and cls in (_E, _H):
        fcfg = (64, 2)
    if fcfg is not None:
        fcfg = _fc.plan(m, d, w_d.shape[1], fcfg)
    if fcfg is not None:
        _fc.run(_rows(p2, False), w_gu, w_d, y, pdl, save, fcfg)
        return
    if m == 384 and cls == _H:
        a = _rows(p2, False)
        save_head = None if save is None else save[:256]
        save_tail = None if save is None else save[256:]
        _gate_up(_VAR64N, a[:256], w_gu, h[:256], pdl, save_head)
        _gate_up(_VAR64, a[256:], w_gu, h[256:], pdl, save_tail)
    else:
        eng = _GATE.get((m, cls, save is not None))
        if m == 512 and save is not None and d >= 1536:
            eng = _VAR64N
        if eng is None:
            G.run_gate_up(x_res, w_gu, h, pdl=pdl, save=save, prep=_seed_rows(p2))
        else:
            pack_rows = eng[0] == "var" and m <= 256
            _gate_up(eng, _rows(p2, pack_rows), w_gu, h, pdl, save)
    if m == 384 and cls == _H:
        _var.run_independent_down(h, w_d, y, pdl=pdl, split=6)
        return
    if (
        (m, cls) in _VAR_DOWN
        or (m == 64 and d == 1024)
        or (m == 128 and d == 1024 and h.shape[1] >= 4096)
    ):
        G._var_down(h, w_d, y, pdl)
    else:
        G.run_down(h, w_d, y, pdl=pdl)
