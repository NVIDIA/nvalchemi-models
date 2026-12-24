# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The H / A tiles glue's copies and the per-step virial on CuTe DSL launches.

* :func:`copy_` (``dst[...] = src[...]`` with a dtype cast, <= 5 dims, any strides): the elementwise kernel for the small irregular copies
  (the captured step's pos / cell refill).
* :func:`put3` / :func:`get3`: the tiles route's grouped q / k / v (or dq / dk / dv) moves between the consumer's ``(P, hd0, N, DH)`` views and the
  ``(3, P, hd0, N, DH)`` tiles buffers, one row-kernel launch per group of equal-stride operands.
* :func:`rows_` (one ``(P, H, N, DH)``-like tensor, (head, row) strides, the last axis contiguous): single-plane row copies (the o / do copies).
* :func:`refill_` (``pos_dst <- pos_src`` and ``cell_dst <- cell_src`` in ONE launch): the captured step's per-call refill, the only
  strided_copy launch made from Python on every replay.
* :func:`gather_rows_` (``dst[r] = src[idx[r]]`` where ``idx[r] >= 0``, int32 ``idx``): the release front end's caller-row -> packed refill.
* :func:`virial_flush` (``virial += tcell^T @ stack.sum(0)[0]`` then ``stack = 0``): the tiles route's strain virial once per step.

Every op takes the kernel where the bundle loads on this device and the operands meet its contract, else the torch reference (CPU, a device the
bundle does not declare, ``kernel_impl=reference``); the route taken is counted in :data:`ROUTES` (an engagement check for the A/B and the
zero-torch-ops record). The kernels compute the same values as the torch ops element for element (one dtype conversion per element; the virial
up to fp32 reduction order).
"""

from __future__ import annotations

import importlib.util
import sys
import threading
from typing import Any

import torch

from nvalchemi_models.models.chi._kernels._layout import KERNELS_ROOT, resolve_bundle_file

__all__ = [
    "ROUTES",
    "copy_",
    "gather_rows_",
    "get3",
    "load",
    "put3",
    "refill_",
    "rows_",
    "virial_flush",
]

_DIR = KERNELS_ROOT / "common" / "strided_copy"
ELEM_FILE = _DIR / "strided_copy.py"
ROWS_FILE = _DIR / "rows.py"
_MOD: dict[str, Any] = {}
_LOCK = threading.Lock()
ROUTES = {"kernel": 0, "torch": 0}


def _use_kernel() -> bool:
    from nvalchemi_models.models.chi._kernels._operations import kernel_impl

    return kernel_impl() != "reference"


def load(which: str) -> Any:
    """The bundle module ``which`` ('elem' | 'rows'), or None where it does not load (no CUDA / DSL / the arch not declared); cached."""
    key, file = {"elem": ("elem", ELEM_FILE), "rows": ("rows", ROWS_FILE)}[which]
    with _LOCK:
        mod = _MOD.get(key)
        if mod is None and f"{key}_error" not in _MOD:
            try:
                if not torch.cuda.is_available():
                    raise RuntimeError("no CUDA device")
                from nvalchemi_models.models.chi._kernels._operations import (
                    cute_available,
                    require_bundle_arch,
                )

                if not cute_available():
                    raise RuntimeError("the CuTe DSL (cutlass.cute) does not import")
                require_bundle_arch(file)
                spec = importlib.util.spec_from_file_location(
                    f"_chi_strided_copy_{key}", str(resolve_bundle_file(file))
                )
                loaded = importlib.util.module_from_spec(spec)
                sys.modules[spec.name] = loaded
                try:
                    spec.loader.exec_module(loaded)
                except BaseException:
                    sys.modules.pop(spec.name, None)
                    raise
                mod = _MOD[key] = loaded
            except Exception as e:  # noqa: BLE001 -- no DSL / no GPU / the arch is not declared: the torch reference
                _MOD[f"{key}_error"] = f"{type(e).__name__}: {str(e)[:160]}"
    return mod


def copy_(dst: torch.Tensor, src: torch.Tensor) -> torch.Tensor:
    """``dst.copy_(src)`` (same shape; ``src`` cast to ``dst.dtype``) on the elementwise kernel where it applies; returns ``dst``."""
    mod = load("elem") if dst.is_cuda and _use_kernel() else None
    if mod is not None and mod.supports(dst, src):
        mod.run(dst, src)
        ROUTES["kernel"] += 1
    else:
        dst.copy_(src)
        ROUTES["torch"] += 1
    return dst


def _rows_ok(mod, ts) -> bool:
    return (
        mod is not None
        and all(
            t.is_cuda
            and t.dim() == 4
            and t.shape[0] == 1
            and t.stride(3) == 1
            and t.shape[3] == 128
            for t in ts
        )
        and all(t.dtype in (torch.float32, torch.bfloat16) for t in ts)
    )


def _rows(srcs: list, dsts: list) -> None:
    """``dsts[i] <- srcs[i]``: equal-stride groups of ``(1, H, N, 128)`` views, one row-kernel launch per group."""
    mod = load("rows")
    s0, d0 = srcs[0], dsts[0]
    h, n = int(s0.shape[1]), int(s0.shape[2])
    mod.cvt(
        [s[0] for s in srcs],
        [d[0] for d in dsts],
        h,
        h,
        n,
        (s0.stride(1), s0.stride(2)),
        (d0.stride(1), d0.stride(2)),
    )


def put3(dst: torch.Tensor, src: tuple, rnd: torch.dtype | None = None) -> None:
    """``dst (3, P, hd0, N, DH) <- src`` (three ``(P, hd0, N, DH)`` views, cast to ``dst.dtype``; ``rnd`` names that target for the torch arm)."""
    mod = load("rows") if dst.is_cuda and _use_kernel() else None
    planes = [dst[i] for i in range(3)]
    if _rows_ok(mod, (*src, *planes)) and all(p.dtype == planes[0].dtype for p in planes):
        rows = mod
        for g in rows.groups(list(src)):
            i0 = next(i for i, s in enumerate(src) if s is g[0])
            ds = planes[i0 : i0 + len(g)]
            if len({d.stride() for d in ds}) != 1:
                for s, d in zip(g, ds, strict=True):
                    _rows([s], [d])
            else:
                _rows(list(g), ds)
        ROUTES["kernel"] += 1
        return
    for i, s in enumerate(src):
        dst[i].copy_(s.to(rnd) if rnd is not None and s.dtype != rnd else s)
    ROUTES["torch"] += 1


def get3(dst: tuple, src: torch.Tensor) -> None:
    """``dst`` (three ``(P, hd0, N, DH)`` views) ``<- src (3, P, hd0, N, DH)`` (cast to each destination's dtype)."""
    mod = load("rows") if src.is_cuda and _use_kernel() else None
    planes = [src[i] for i in range(3)]
    if _rows_ok(mod, (*dst, *planes)) and all(d.dtype == dst[0].dtype for d in dst):
        for g in mod.groups(list(dst)):
            i0 = next(i for i, d in enumerate(dst) if d is g[0])
            ss = planes[i0 : i0 + len(g)]
            if len({s.stride() for s in ss}) != 1:
                for s, d in zip(ss, g, strict=True):
                    _rows([s], [d])
            else:
                _rows(ss, list(g))
        ROUTES["kernel"] += 1
        return
    for i, d in enumerate(dst):
        d.copy_(src[i])
    ROUTES["torch"] += 1


def rows_(dst: torch.Tensor, src: torch.Tensor) -> torch.Tensor:
    """``dst.copy_(src)`` for one ``(1, H, N, 128)``-shaped pair of (head, row)-strided views (e.g. a transposed ``(1, N, H, 128)`` buffer viewed
    head-major), the row kernel where it applies; any other shape goes through :func:`copy_`."""
    mod = load("rows") if dst.is_cuda and _use_kernel() else None
    if tuple(dst.shape) == tuple(src.shape) and _rows_ok(mod, (dst, src)):
        _rows([src], [dst])
        ROUTES["kernel"] += 1
        return dst
    return copy_(dst, src)


def refill_(
    pos_dst: torch.Tensor,
    pos_src: torch.Tensor,
    cell_dst: torch.Tensor | None = None,
    cell_src: torch.Tensor | None = None,
) -> None:
    """``pos_dst.copy_(pos_src)`` and (when ``cell_src`` is given) ``cell_dst.copy_(cell_src)`` in ONE kernel launch where the bundle loads and
    every operand is contiguous on the destination's device; else :func:`copy_` per pair."""
    mod = load("elem") if pos_dst.is_cuda and _use_kernel() else None
    ops = (pos_dst, pos_src) if cell_src is None else (pos_dst, pos_src, cell_dst, cell_src)
    if (
        mod is not None
        and all(t.is_cuda and t.is_contiguous() and t.device == pos_dst.device for t in ops)
        and all(t.dtype in (torch.float64, torch.float32, torch.bfloat16) for t in ops)
        and pos_dst.numel() == pos_src.numel()
        and (cell_src is None or cell_dst.numel() == cell_src.numel())
    ):
        mod.refill(pos_dst, pos_src, cell_dst, cell_src)
        ROUTES["kernel"] += 1
        return
    copy_(pos_dst, pos_src)
    if cell_src is not None:
        copy_(cell_dst, cell_src)


def gather_rows_(dst: torch.Tensor, src: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    """``dst[r] = src[idx[r]]`` for every row with ``idx[r] >= 0`` (the others untouched), cast to ``dst.dtype``; 2-D ``dst (R, W)`` /
    ``src (T, W)``, int32 ``idx (R,)``. One kernel launch, no host sync, where the bundle loads; returns ``dst``."""
    mod = load("elem") if dst.is_cuda and _use_kernel() else None
    if (
        mod is not None
        and idx.dtype == torch.int32
        and idx.is_contiguous()
        and dst.dim() == src.dim() == 2
        and src.is_cuda
        and dst.dtype in (torch.float64, torch.float32, torch.bfloat16)
        and src.dtype in (torch.float64, torch.float32, torch.bfloat16)
    ):
        mod.gather_rows(dst, src, idx)
        ROUTES["kernel"] += 1
        return dst
    keep = idx >= 0
    dst[keep] = src[idx[keep].long()].to(dst.dtype)
    ROUTES["torch"] += 1
    return dst


def virial_flush(virial: torch.Tensor, tcell: torch.Tensor, stack: torch.Tensor) -> None:
    """``virial += tcell^T @ stack.sum(0)[0]``, then ``stack.zero_()`` (one launch where the bundle loads)."""
    mod = load("elem") if virial.is_cuda and _use_kernel() else None
    ok = (
        mod is not None
        and virial.dtype == tcell.dtype == stack.dtype == torch.float32
        and virial.is_contiguous()
        and tcell.is_contiguous()
        and stack.is_contiguous()
        and tuple(virial.shape) == (3, 3)
        and tuple(tcell.shape) == (3, 3)
        and tuple(stack.shape[1:]) == (1, 3, 3)
    )
    if ok:
        mod.virial_flush(virial, tcell, stack)
        ROUTES["kernel"] += 1
        return
    virial.add_(tcell.float().t() @ stack.sum(0)[0])
    stack.zero_()
    ROUTES["torch"] += 1
