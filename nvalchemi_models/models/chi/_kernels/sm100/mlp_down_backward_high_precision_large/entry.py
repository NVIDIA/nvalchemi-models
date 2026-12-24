# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""three_term large-M layer-linear GEMM (CuTe DSL, B300)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import torch

_BUNDLES = {}
_SMS = {}

_VARIANTS = {
    "mlp_down_three_term_high_k.py": (
        "mlp_down_three_term_dense.py",
        {"S_B": 5, "REG_DMA": 48, "REG_IDLE": 24, "EPI_NB": 1},
    ),
    "mlp_down_three_term_dense_tail.py": (
        "mlp_down_three_term_high_k_tail.py",
        {"S_B": 4, "REG_DMA": 40, "REG_IDLE": 40, "EPI_NB": 2},
    ),
    "mlp_down_three_term_tail.py": (
        "mlp_down_three_term_high_k_tail.py",
        {"S_A": 4, "S_B": 3, "S_16": 4, "U_SPL": 4},
    ),
}


def _bundle(fname: str):
    """``fname`` next to this file (needs ``cutlass``), loaded once under a private module name."""
    mod = _BUNDLES.get(fname)
    if mod is None:
        name = "chi_three_term_" + fname[:-3]
        src, variant = _VARIANTS.get(fname, (fname, None))
        path = Path(__file__).resolve().with_name(src)
        spec = importlib.util.spec_from_file_location(name, str(path))
        mod = importlib.util.module_from_spec(spec)
        if variant is not None:
            mod._VARIANT = variant
        sys.modules[name] = mod
        try:
            spec.loader.exec_module(mod)
        except Exception:
            sys.modules.pop(name, None)
            raise
        _BUNDLES[fname] = mod
    return mod


def _sms(dev: torch.device) -> int:
    sms = _SMS.get(dev.index)
    if sms is None:
        sms = torch.cuda.get_device_properties(dev).multi_processor_count
        _SMS[dev.index] = sms
    return sms


def run(a, w, trans, y):
    """``y = a @ w^T`` (``trans`` 0) or ``y = a @ w`` (``trans`` 1), ``w`` the bf16 weight (out, in); writes ``y``."""
    t = int(trans)
    if t not in (0, 1):
        raise ValueError(f"trans must be 0 or 1, got {trans}")
    if w.dtype != torch.bfloat16 or w.dim() != 2:
        raise ValueError("w must be a 2-D bf16 tensor (the nn.Linear weight, out x in)")
    if a.dtype != torch.float32 or a.dim() != 2:
        raise ValueError("a must be a 2-D fp32 tensor")
    m, k = a.shape
    if k % 64 or not 256 <= k <= 16384:
        raise ValueError(f"K {k} outside the contract (multiple of 64 in [256, 16384])")
    b = w if t == 0 else w.t()
    n = b.shape[0]
    if b.shape[1] != k or tuple(y.shape) != (m, n):
        raise ValueError(
            f"shape mismatch: a {tuple(a.shape)}, w {tuple(w.shape)}, trans {t}, y {tuple(y.shape)}"
        )
    if n % 128 or not 256 <= n <= 32768:
        raise ValueError(f"N {n} outside the contract (multiple of 128 in [256, 32768])")
    if not 1 <= m <= 524288 or m * k >= 2**31 or m * n >= 2**31:
        raise ValueError(f"M {m} outside the contract")
    if t == 1 and k >= 12288:
        stem = "mlp_down_three_term_high_k"
    else:
        stem = "mlp_down_three_term_dense"
    tail = _bundle(stem + "_tail.py")
    split_parts = tail.tail_plan(m, k, n, _sms(a.device))[0]
    if split_parts > 0:
        tail.gemm(a, b, y, red=_bundle("mlp_down_three_term_tail.py").reducer)
    else:
        _bundle(stem + ".py").gemm(a, b, y)
