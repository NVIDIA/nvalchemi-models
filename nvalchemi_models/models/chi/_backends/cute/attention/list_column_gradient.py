# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The image list's column gather ``pos_j = pos[nbr_col]`` with a contention-free, deterministic backward.

Gradient heads rebuild the image list differentiably (``preprocess.rebuild_list_rows``): every slot's column position
``pos[:, nbr_col]`` is a ``torch.gather`` whose backward is a ``scatter_add`` of fp32 atomics into ``pos``. Every
PADDING slot of the list points at column 0 -- ~90 % of a 1024-slot list at a 6 A cutoff -- and every live column
takes ~L contributions, so the scatter serialised on a handful of addresses: on GB300 (A model, graph replay) it was
the largest single stage of the gradient step (``bwd/data_preprocess/pre:image_list``: 1.5 ms of 7 ms at 1000 atoms,
0.2 ms at 100), and its sum order (hence the forces' last bits) changed run to run.

:func:`gather_list_columns` returns the same values (one ``torch.gather``) but differentiates only through the LIVE
slots -- exactly ``where(live, pos[col], pos[col].detach())``; every consumer masks the padding slots out, so their
gradient is zero anyway -- and reduces each column's gradient with a sort-based segmented sum instead of atomics:

1. key every slot ``p N + col`` (dead slots ``P N``) and ``torch.sort(stable=True)`` the int32 keys (once per
   backward; the plan is reused by a double backward);
2. ``out[s] = sum_{k: key[k] == s} g[perm[k]]``: the CuTe DSL kernel ``_kernels/<arch>/list_column_gradient`` (one warp
   per output row, fixed lane assignment and combine tree -- no atomics), or ``torch.segment_reduce`` over the live
   entries (CPU; and CUDA without the DSL).

Both are deterministic: the stable sort fixes the order, and the reduction order is a function of it. Against an atomic
scatter the column sums agree to fp32 rounding (the atomics' order is arbitrary), not bitwise.

Twice differentiable: the backward is the linear map :class:`_ColScatter`, whose own backward is the masked gather
again, so ``create_graph=True`` training (``GradientStackedHeadGroup``) differentiates through it.

The reduction mode (read per call; ``kernel_impl=reference`` -> torch): ``auto`` (default: the CuTe kernel where the DSL loads on CUDA and the inputs
are fp32, else the torch segmented sum), ``cute`` (the kernel or an error), ``torch`` (the torch segmented sum),
``autograd`` (the plain ``torch.gather``, i.e. the atomic scatter -- the A/B baseline).
"""

from __future__ import annotations

import importlib.util
import sys
import threading
from pathlib import Path
from typing import Any

import torch

from nvalchemi_models.models.chi._kernels._layout import KERNELS_ROOT, resolve_bundle_file

__all__ = [
    "col_scatter_add",
    "col_scatter_add_reference",
    "gather_list_columns",
    "load_scatter_backend",
    "load_segsum_backend",
]

SEGSUM_FILE = KERNELS_ROOT / "common" / "list_column_gradient" / "list_col_segsum.py"
SCATTER_FILE = KERNELS_ROOT / "common" / "list_column_gradient" / "list_col_scatter.py"
_MOD: dict[str, Any] = {}
_LOCK = threading.Lock()
_MODES = ("auto", "cute", "torch", "autograd")


_FORCED_SEGSUM: str | None = None


def _force_mode(mode: str | None) -> None:
    """Tests only: pin the column-gradient reduction to one of ('auto', 'cute', 'torch', 'autograd') (``None`` = follow ``kernel_impl``)."""
    global _FORCED_SEGSUM
    if mode is not None and mode not in ("auto", "cute", "torch", "autograd"):
        raise ValueError(
            f"column-gradient reduction _force_mode: expected None or one of ('auto', 'cute', 'torch', 'autograd'), got {mode!r}"
        )
    _FORCED_SEGSUM = mode


def _mode() -> str:
    """``auto`` (the CuTe DSL kernel where it loads) or ``torch`` under ``kernel_impl=reference``; a test's :func:`_force_mode` wins."""
    if _FORCED_SEGSUM is not None:
        return _FORCED_SEGSUM
    from nvalchemi_models.models.chi._kernels._operations import kernel_impl

    return "torch" if kernel_impl() == "reference" else "auto"


def _load_file_backend(key: str, file: Path, label: str, required: bool) -> Any:
    """The CuTe DSL module of one bundle FILE (cached per process under ``key``; ``None`` + a recorded error when it does not load)."""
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
                    f"_chi_{label}", str(resolve_bundle_file(file))
                )
                loaded = importlib.util.module_from_spec(spec)
                sys.modules[spec.name] = loaded  # Dynamo imports fn.__module__ by name
                try:
                    spec.loader.exec_module(loaded)
                except BaseException:
                    sys.modules.pop(spec.name, None)
                    raise
                mod = _MOD[key] = loaded
            except Exception as e:  # noqa: BLE001 -- no DSL / no GPU / the arch is not declared: the torch path
                _MOD[f"{key}_error"] = f"{type(e).__name__}: {str(e)[:160]}"
    if mod is None and required:
        raise RuntimeError(
            f"{label}: the CuTe DSL kernel does not load ({_MOD.get(f'{key}_error')})"
        )
    return mod


def load_segsum_backend(required: bool = False) -> Any:
    """The CuTe DSL segmented-sum module (``_kernels/<arch>/list_column_gradient``) or None (no DSL / no CUDA device).
    ``required``: raise instead of returning None."""
    return _load_file_backend("cute", SEGSUM_FILE, "list_column_gradient", required)


def load_scatter_backend(required: bool = False) -> Any:
    """The CuTe DSL column scatter-add module (``_kernels/<arch>/list_column_gradient/kernel/common/list_col_scatter.py``) or None (no DSL / no CUDA device / an arch the entry does not declare)."""
    return _load_file_backend("scatter", SCATTER_FILE, "list_col_scatter", required)


def col_scatter_add_reference(
    dst: torch.Tensor, src: torch.Tensor, idx: torch.Tensor, live: torch.Tensor
) -> None:
    """The torch pair the kernel replaces (the production call of the row-chunked gradient step): ``src``'s dead rows are zeroed IN PLACE (``src`` is the caller's
    per-piece scratch), then ``dst[:, :src.shape[1]].index_add_(0, idx, src)``."""
    dst[:, : src.shape[1]].index_add_(0, idx, src.masked_fill_(~live[:, None], 0.0))


COL_SCATTER_ROUTES = {
    "kernel": 0,
    "reference": 0,
}  # host-side count of the route each col_scatter_add call took (a silent fallback shows up here; capture records once)


def col_scatter_routes(reset: bool = False) -> dict:
    """The per-process route counts of :func:`col_scatter_add` (``kernel`` = the CuTe launch, ``reference`` = the torch pair)."""
    out = dict(COL_SCATTER_ROUTES)
    if reset:
        COL_SCATTER_ROUTES.update(kernel=0, reference=0)
    return out


def _on_cuda(t: torch.Tensor) -> bool:
    return t.is_cuda


def col_scatter_add(
    dst: torch.Tensor, src: torch.Tensor, idx: torch.Tensor, live: torch.Tensor
) -> None:
    """``dst[idx[m], :768] += src[m]`` for every live slot ``m`` of a chunk's column-window piece (``dst (N, 771)`` fp32 in / out, ``src (M, 768)`` fp32 scratch,
    ``idx (M,)`` int64 or int32 (the compact chunk set's) with unique live entries, dead entries any in-range row (0, or the dump row), ``live (M,)`` bool); columns 768..770 of ``dst`` are untouched. The CuTe DSL kernel
    (``_kernels/<arch>/list_column_gradient/kernel/common/list_col_scatter.py``, one launch, no atomics) where it loads and takes the inputs, else the torch pair
    (:func:`col_scatter_add_reference`; ``kernel_impl=reference`` forces it). Both give the same bits (each destination row is written once)."""
    if _mode() != "torch" and _on_cuda(dst):
        mod = load_scatter_backend()
        if mod is not None and mod.supports(dst, src, idx, live):
            mod.run(dst, src, idx, live)
            COL_SCATTER_ROUTES["kernel"] += 1
            return
        # a CUDA input in auto / cute mode that misses the kernel: the torch pair would be a FALLBACK. Reported; it raises unless the run is an
        # explicit reference run (route_report.strict: strict by default on CUDA, no environment variable needed)
        from nvalchemi_models.models.chi._backends.cute.planning.route_report import note_fallback

        note_fallback(
            "list_col_gather.col_scatter_add",
            "no kernel backend"
            if mod is None
            else f"the kernel does not take the input (idx {idx.dtype}, src {tuple(src.shape)} {src.dtype}, dst {tuple(dst.shape)})",
        )
    elif _mode() == "torch":
        from nvalchemi_models.models.chi._backends.cute.planning.route_report import note_by_design

        note_by_design("list_col_gather.col_scatter_add.kernel_impl_reference")
    COL_SCATTER_ROUTES["reference"] += 1
    col_scatter_add_reference(dst, src, idx, live)


def _sort_plan(
    col: torch.Tensor, live: torch.Tensor, n_cols: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """``(keys, perm)``: the slots of ``col (P, R, C)`` stably sorted by ``p * n_cols + col``; dead slots (``~live``)
    are keyed ``P * n_cols`` and sort to the end. int32 keys (the radix sort's passes scale with the key width)."""
    p_ = int(col.shape[0])
    sentinel = p_ * n_cols
    # int64: the torch segmented sum takes it, the kernel not
    kdt = torch.int32 if sentinel < 2**31 - 1 else torch.int64
    key = col.to(kdt)
    if p_ > 1:
        key = key + torch.arange(p_, device=col.device, dtype=kdt).view(p_, 1, 1) * n_cols
    key = torch.where(live, key, sentinel).reshape(
        -1
    )  # two passes over the list (cast, select) for one pack
    keys, perm = torch.sort(key, stable=True)
    return keys, perm


def _segsum(
    g: torch.Tensor, plan: tuple[torch.Tensor, torch.Tensor], p_: int, n_cols: int
) -> torch.Tensor:
    """``out (P, n_cols, 3)``: every live slot's ``g`` summed into its column, in the sorted order (deterministic)."""
    keys, perm = plan
    s = p_ * n_cols
    g2 = g.reshape(-1, 3)
    mode = _mode()
    mod = None
    if g2.is_cuda and mode in ("auto", "cute"):
        mod = load_segsum_backend(required=mode == "cute")
        g2c = g2.contiguous()
        if mod is not None and mod.supports(keys, perm, g2c, s):
            return mod.segsum(keys, perm, g2c, s).view(p_, n_cols, 3)
        if mode == "cute":
            raise RuntimeError(
                f"column-gradient mode cute: the kernel does not take a {g2.dtype} gradient {tuple(g.shape)}"
            )
        from nvalchemi_models.models.chi._backends.cute.planning.route_report import (
            note_by_design,
            note_fallback,
        )

        if (
            g2.dtype == torch.float64
        ):  # the fp64 anchor / reference model: outside the kernel's dtype contract, the torch sum is the reference
            note_by_design("list_col_gather.segsum.fp64")
        else:
            note_fallback(
                "list_col_gather.segsum",
                "no kernel backend"
                if mod is None
                else f"the kernel does not take the input ({g2.dtype} gradient {tuple(g.shape)})",
            )
    elif g2.is_cuda and mode == "torch":
        from nvalchemi_models.models.chi._backends.cute.planning.route_report import note_by_design

        note_by_design("list_col_gather.segsum.kernel_impl_reference")
    # torch: segment_reduce over the live entries only (the dead tail -- keyed s -- is one long segment that the
    # per-segment serial reduction would walk; offsets s + 1 entries, the last = the live count, end it before it)
    offsets = torch.searchsorted(keys, torch.arange(s + 1, device=keys.device, dtype=keys.dtype))
    gs = g2[perm]
    # ``segment_reduce`` reads ``data[offsets[i]:offsets[i + 1]]``; padding the data's length with the dead tail is
    # allowed (the trailing entries belong to no segment)
    out = torch.segment_reduce(gs, "sum", offsets=offsets, axis=0, unsafe=True)
    return out.view(p_, n_cols, 3)


class _ColGather(torch.autograd.Function):
    """``pos (P, N, 3)`` -> ``pos[p, col[p, r, c]]`` ``(P, R, C, 3)``; gradient through the live slots only."""

    @staticmethod
    def forward(ctx, pos, col, live, plan_box):
        p_, r_, c_ = col.shape
        ctx.save_for_backward(col, live)
        ctx.n_cols = int(pos.shape[1])
        ctx.plan_box = plan_box
        idx = col.reshape(p_, r_ * c_, 1).expand(-1, -1, 3)
        return torch.gather(pos, 1, idx).reshape(p_, r_, c_, 3)

    @staticmethod
    def backward(ctx, g):
        col, live = ctx.saved_tensors
        return _ColScatter.apply(g, col, live, ctx.n_cols, ctx.plan_box), None, None, None


class _ColScatter(torch.autograd.Function):
    """The adjoint of :class:`_ColGather`: ``g (P, R, C, 3)`` -> ``(P, N, 3)``, live slots summed into their column."""

    @staticmethod
    def forward(ctx, g, col, live, n_cols, plan_box):
        ctx.save_for_backward(col, live)
        ctx.plan_box = plan_box
        if plan_box[0] is None:
            plan_box[0] = _sort_plan(col, live, n_cols)
        return _segsum(g, plan_box[0], int(col.shape[0]), n_cols)

    @staticmethod
    def backward(ctx, gg):
        col, live = ctx.saved_tensors
        gathered = _ColGather.apply(gg, col, live, ctx.plan_box)
        return (
            torch.where(live.unsqueeze(-1), gathered, torch.zeros_like(gathered)),
            None,
            None,
            None,
            None,
        )


def gather_list_columns(pos: torch.Tensor, col: torch.Tensor, live: torch.Tensor) -> torch.Tensor:
    """``pos (P, N, 3)``, ``col (P, R, C)`` int64 in ``[0, N)``, ``live (P, R, C)`` bool -> ``pos[p, col]`` ``(P, R, C,
    3)``. Same values as ``torch.gather``; when ``pos`` carries a gradient, the gradient flows through the live slots
    only and is reduced deterministically without atomics (module docstring). ``_force_mode("autograd")`` = the
    plain gather."""
    if not (pos.requires_grad and torch.is_grad_enabled()) or _mode() == "autograd":
        p_, r_, c_ = col.shape
        return torch.gather(pos, 1, col.reshape(p_, r_ * c_, 1).expand(-1, -1, 3)).reshape(
            p_, r_, c_, 3
        )
    return _ColGather.apply(pos, col, live, [None])
