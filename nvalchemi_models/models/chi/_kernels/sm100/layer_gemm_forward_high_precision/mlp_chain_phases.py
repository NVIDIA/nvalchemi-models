# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""MLP-only CuTe three_term routes for M=64..512, D<=4096 and I<=16384."""

import layer_fwd_three_term_persistent as _pers
import mlp_chain_mid_m as _var
import torch

_INT32 = 1 << 31


class NoRoute(NotImplementedError):
    """No MLP engine serves this shape."""


def _no_route(phase, m, n, k):
    """No unfused 64-row / M < 128 MLP route: such a call raises ``NoRoute`` (typed ``gemm_no_route`` by the release wrapper)."""
    raise NoRoute(
        f"small_m_gemm_three_term_fwd MLP {phase}: no unfused kernel for M={m} N={n} K={k} (rows are a multiple of 128)"
    )


def _check(a, w, *outs, gate=False):
    if a.dtype != torch.float32 or a.dim() != 2 or w.dtype != torch.bfloat16 or w.dim() != 2:
        raise ValueError("the activation must be 2-D fp32 and the weight 2-D bf16")
    m, k = a.shape
    n = w.shape[0]
    if m % 16 or not 64 <= m <= 512:
        raise ValueError("M outside the MLP contract: multiple of 16 in [64, 512]")
    if gate:
        valid = k % 128 == 0 and 128 <= k <= 4096 and n % 256 == 0 and 256 <= n <= 32768
    else:
        valid = k % 128 == 0 and 128 <= k <= 16384 and n % 128 == 0 and 128 <= n <= 4096
    if not valid or w.shape[1] != k:
        raise ValueError(
            f"shapes outside the MLP contract: activation {tuple(a.shape)}, weight {tuple(w.shape)}"
        )
    for t in (a, *outs):
        if t is not None and t.numel() > _INT32:
            raise ValueError("activation-side tensor exceeds 2^31 elements")
        if t is not None and (t.dtype != torch.float32 or t.dim() != 2 or t.shape[0] != m):
            raise ValueError("activation-side tensors must be 2-D fp32 with M rows")


def _nsm(a):
    n = _var._NSM.get(a.device.index)
    if n is None:
        n = torch.cuda.get_device_properties(a.device).multi_processor_count
        _var._NSM[a.device.index] = n
    return n


def _var_gate(a, w, h, pdl, save, cfg=None):
    _var.gemm(
        2, a, w, None, None, None, None, 24, 1e-6, h, save, False, pdl, cfg=cfg, k32=True, k64=True
    )


def _small_gate(a, w, h, pdl, save):
    _var.gemm(
        2,
        a,
        w,
        None,
        None,
        None,
        None,
        24,
        1e-6,
        h,
        save,
        False,
        pdl,
        k32=True,
        k64=_k64_class(2, a, w, save=save),
    )


def _gate_route(x, w, h, pdl, save):
    m, k = x.shape
    n = w.shape[0]
    if m == 512:
        return lambda a: _var_gate(a, w, h, pdl, save), False
    if m == 64 or (m == 128 and k <= 768):
        _no_route("gate_up", m, n, k)
    if (128 < m <= 256 and (n < 8192 or (n == 8192 and k <= 1024))) or (
        256 < m < 512 and n <= 6144
    ):
        return lambda a: _small_gate(a, w, h, pdl, save), m <= 256
    if 128 < m < 512 and n >= 8192:
        return lambda a: _pers.run_gate_up(a, w, h, pdl=pdl, save=save), False
    if m < 128:
        _no_route("gate_up", m, n, k)
    if m == 128 and k >= 1280:
        cfg = (256, 1) if 5 * (n // 256) >= 3 * _nsm(x) else None
        return lambda a: _var_gate(a, w, h, pdl, save, cfg), False
    return lambda a: _small_gate(a, w, h, pdl, save), True


def _k32_class(phase, a, w, scatter=False, save=None):
    return True


def _k64_class(phase, a, w, scatter=False, save=None):
    return phase == 3 or (save is not None and (a.shape[0] != 512 or a.shape[1] < 1536))


def run_gate_up(x, w, h, *, pdl=False, save=None, prep=None):
    """h=silu(gate)*up in fp32; optional save receives the gate/up accumulator."""
    _check(x, w, h, save, gate=True)
    n = w.shape[0]
    if h.shape[1] * 2 != n or (save is not None and save.shape[1] != n):
        raise ValueError("gate_up widths outside the contract")
    launch, big = _gate_route(x, w, h, bool(pdl), save)
    if prep is None:
        launch(x)
    else:
        a, _ = prep(False, big)
        launch(a)


def _narrow_cfg(m, d, k):
    if m == 128 and d == 2048 and k == 8192:
        return 96, 6
    if m == 128 and d == 1280 and k == 5120:
        return 96, 8
    if 64 <= m <= 128 and 2048 <= d <= 2304 and 4096 <= k <= 8192:
        return 96, 6
    if m > 128 or (k >= 4096 and d != 768):
        return None
    if d == 768:
        return (48, 6) if 1024 <= k < 1200 else (64, 8)
    if d <= 512 and k >= 1536:
        return 48, 8
    if 2048 <= d <= 2304:
        return 80, 5
    return None


def _var_down(h, w, y, pdl):
    _var.gemm(3, h, w, None, None, None, None, 24, 1e-6, y, None, False, pdl, k32=True, k64=True)


def run_down(h, w, y, *, pdl=False):
    """y=h @ w.T with an on-chip three-term bf16 split of fp32 h."""
    _check(h, w, y)
    m, k = h.shape
    d = w.shape[0]
    if y.shape[1] != d:
        raise ValueError("y width != D")
    pdl = bool(pdl)
    if m == 64 and d == 1280 and k >= 4096:
        _var_down(h, w, y, pdl)
    elif m == 64 and d <= 1280:
        _no_route("down", m, d, k)
    else:
        if m < 128 and _narrow_cfg(m, d, k) is None:
            _no_route("down", m, d, k)
        _var_down(h, w, y, pdl)
