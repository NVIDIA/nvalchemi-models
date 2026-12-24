# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The double-backward kernels of gradient-force training (process-wide registration).

Three ops serve the force loss's second derivative: ``list_attention_double_backward`` (the bf16 line),
``list_attention_double_backward_high_precision`` (the six_term line) and ``displacement_moments_double_backward``. The autograd
Functions of ``_backends/cute/attention/list_attention.py`` and ``_backends/cute/embedding/displacement_moments.py`` call a registered
kernel when there is one and the torch reference (double autograd) otherwise. :func:`enable` registers all three and returns a one-line
route summary; :class:`DoubleBackward` is the same as a route object.

``mode``: ``auto`` runs the kernel where it serves the call and loads (else the torch reference, warned once per reason),
``kernel`` the kernel or an error, ``reference`` the torch reference (the A/B anchor). To switch the kernels off do not call
:func:`enable`.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Literal

import torch
from torch import Tensor

from nvalchemi_models.models.chi._backends.cute.attention import list_attention as _la
from nvalchemi_models.models.chi._backends.cute.embedding import displacement_moments as _dm
from nvalchemi_models.models.chi._kernels._operations import kernel, kernel_usable
from nvalchemi_models.models.chi._layers.attention.state import LIST_ATTN_BASIS, LIST_ATTN_SLOTS

__all__ = [
    "DOUBLE_BACKWARD_MODES",
    "DISPLACEMENT_MOMENTS_DOUBLE_BACKWARD",
    "LIST_ATTENTION_DOUBLE_BACKWARD",
    "LIST_ATTENTION_DOUBLE_BACKWARD_HIGH_PRECISION",
    "DoubleBackward",
    "enable",
    "list_double_backward_high_precision_route_summary",
]

LIST_ATTENTION_DOUBLE_BACKWARD = "list_attention_double_backward"
LIST_ATTENTION_DOUBLE_BACKWARD_HIGH_PRECISION = "list_attention_double_backward_high_precision"
DISPLACEMENT_MOMENTS_DOUBLE_BACKWARD = "displacement_moments_double_backward"
DOUBLE_BACKWARD_MODES = ("auto", "kernel", "reference")

# The floor "can bind" above this m (a pair weight below e^m is floored; e^-20 ~ 2e-9 is never reached by real weights).
_FLOOR_BINDS_ABOVE = -20.0
# the bf16 kernel is wrong with FEWER THAN 8 list heads when the floor binds (second-order errors of 5.6e-2 / 1.3e-1 at m = -6;
# fine at m = -23, and at HL >= 8 for any m).
_FLOOR_NET_MAX_HL = 8

# Per-architecture gate of the six_term kernel's list-head count HL (compute-capability major -> the largest HL the architecture's
# kernel is gated for). The sm_100 kernel serves every HL of the contract (4 / 8 / 12 / 16); the sm_90 one is gated for HL <= 12
# (H <= 24): its list backward is wrong at HL = 16, so an HL = 16 call takes the torch reference.
_SIX_TERM_MAX_HL: dict[int, int] = {9: 12}
_SIX_TERM_ROUTES: dict[tuple[str, str], int] = {}  # (route, reason) -> calls (host bookkeeping)
_WARNED: set[str] = set()

_BF16_WIDTH_MSG = (
    "list_attn bf16: the double backward (gradient-force TRAINING) takes the C-wide list of at most {slots} slots "
    "(model.list_attn_capacity); this call carries {c} slots per row (forward-only calls take any width and have no "
    "double backward)"
)
_SIX_TERM_WIDTH_MSG = (
    "list_attn six_term: the double backward (gradient-force TRAINING) takes the C-wide list of at most {slots} slots "
    "(model.list_attn_capacity); this call carries {c} slots per row (forward-only calls take any width up to 8192 and have no "
    "double backward)"
)


def _warn_once(reason: str, what: str) -> None:
    if reason not in _WARNED:
        _WARNED.add(reason)
        warnings.warn(
            f"{what}: the torch reference instead of the kernel ({reason}); mode='kernel' makes this an error",
            stacklevel=4,
        )


def _floor_net(hl: int | None) -> str | None:
    """Why the bf16 kernel must not serve a call with ``hl`` list heads under the process' pair-bias floor m (``None`` = it may)."""
    m = _la.list_floor_min()
    if hl is None or m is None or int(hl) >= _FLOOR_NET_MAX_HL or m <= _FLOOR_BINDS_ABOVE:
        return None
    return (
        f"{hl} list heads (< {_FLOOR_NET_MAX_HL}) with a pair-bias floor that can bind (linear_bias_min_value = {m:g} > "
        f"{_FLOOR_BINDS_ABOVE:g}): the {LIST_ATTENTION_DOUBLE_BACKWARD} kernel is inaccurate there (a known accuracy limit of that kernel)"
    )


def _six_term_hl_reason(cc_major: int, hl: int) -> str | None:
    cap = _SIX_TERM_MAX_HL.get(int(cc_major))
    if cap is not None and int(hl) > cap:
        return f"sm_{int(cc_major)}0 kernel gated to HL <= {cap} (H <= {2 * cap}), call has HL = {int(hl)}"
    return None


def list_double_backward_high_precision_route_summary() -> str:
    """One line per (route, reason) with its call count."""
    if not _SIX_TERM_ROUTES:
        return "list_attn six_term double backward: no calls"
    rows = [f"  {r:9s} {why:60s} x{n}" for (r, why), n in sorted(_SIX_TERM_ROUTES.items())]
    return "list_attn six_term double backward routes:\n" + "\n".join(rows)


def _check_width(msg: str, nbr_dist: Tensor) -> None:
    """The double-backward kernels are compiled for lists of at most ``LIST_ATTN_SLOTS`` slots; the forward / first-order pairs take wider
    ones. A typed ``NotImplementedError`` instead of the kernel's plain ``ValueError``."""
    if int(nbr_dist.shape[2]) > LIST_ATTN_SLOTS:
        raise NotImplementedError(msg.format(slots=LIST_ATTN_SLOTS, c=int(nbr_dist.shape[2])))


def _bf16_impl(mode: str):
    def impl(dev: torch.device, hl: int | None = None) -> str:
        net = _floor_net(hl)
        if mode == "reference":
            return mode
        if mode == "kernel":
            if net is not None:
                raise RuntimeError(
                    f"{LIST_ATTENTION_DOUBLE_BACKWARD}: mode='kernel' refused: {net}"
                )
            return mode
        reason = None
        if dev.type != "cuda":
            reason = f"device {dev}"
        elif net is not None:
            reason = net
        elif not kernel_usable(LIST_ATTENTION_DOUBLE_BACKWARD, dev):
            reason = f"{LIST_ATTENTION_DOUBLE_BACKWARD} does not load here"
        if reason is None:
            return "kernel"
        _warn_once(reason, "list_attn double backward")
        return "reference"

    return impl


def _six_term_impl(mode: str):
    def impl(dev: torch.device, hl: int | None = None) -> str:
        reason = None
        if dev.type == "cuda" and hl is not None:
            reason = _six_term_hl_reason(torch.cuda.get_device_capability(dev)[0], hl)
        if mode == "kernel" and reason is not None:
            raise ValueError(f"list_attn six_term double backward: mode='kernel' but {reason}")
        if mode in ("kernel", "reference"):
            return mode
        if reason is None:
            if dev.type != "cuda":
                reason = f"device {dev}"
            elif not kernel_usable(LIST_ATTENTION_DOUBLE_BACKWARD_HIGH_PRECISION, dev):
                reason = f"{LIST_ATTENTION_DOUBLE_BACKWARD_HIGH_PRECISION} does not load here"
        route = "kernel" if reason is None else "reference"
        if not torch.compiler.is_compiling():
            _SIX_TERM_ROUTES[(route, reason or "ok")] = (
                _SIX_TERM_ROUTES.get((route, reason or "ok"), 0) + 1
            )
        if reason is None:
            return "kernel"
        _warn_once(reason, "list_attn six_term double backward")
        return "reference"

    return impl


def _bf16_launch(args: tuple, row0: int, dd: tuple) -> tuple:
    """The ``list_attention_double_backward`` call: ``args`` = the 20 inputs + ``o32, lse, go, dD``, ``row0`` the call's row offset, ``dd``
    = the eight second cotangents; returns the ten second-order outputs (fp32 contiguous): row outputs with ``NR`` rows, column PARTIALS
    with ``N`` columns, ``g2_params`` per pack. Any ``row0 / NR / N``."""
    q, k, _v, _nd, nbr_dist, _col, gq = args[:7]
    P, H, NR, DH = q.shape
    N, HL, C, dev = int(k.shape[2]), gq.shape[2], nbr_dist.shape[2], q.device

    def f32(*shape):
        return torch.empty(shape, dtype=_la._BF16_LINE_F32, device=dev)

    g2 = (
        f32(P, H, NR, DH), f32(P, H, N, DH), f32(P, H, N, DH), f32(P, NR, HL, LIST_ATTN_BASIS),
        f32(P, N, HL, LIST_ATTN_BASIS), f32(P, 2, 3), f32(P, NR, C, 3), f32(P, N, 3), f32(P, NR, H, DH),
        f32(P, NR, HL, _la.LIST_ATTN_CHANNELS),
    )  # fmt: skip
    kernel(LIST_ATTENTION_DOUBLE_BACKWARD, dev).run(*args[:20], int(row0), *args[20:], *dd, *g2)
    return g2


def _six_term_launch(args: tuple, row0: int, dd: tuple) -> tuple:
    """The ``list_attention_double_backward_high_precision`` call (same argument layout as :func:`_bf16_launch`; fp32 outputs)."""
    q, k, _v, _nd, nbr_dist, _col, gq = args[:7]
    P, H, NR, DH = q.shape
    N, HL, C, dev = int(k.shape[2]), gq.shape[2], nbr_dist.shape[2], q.device

    def f32(*shape):
        return torch.empty(shape, dtype=_la._SIX_TERM_F32, device=dev)

    g2 = (
        f32(P, H, NR, DH), f32(P, H, N, DH), f32(P, H, N, DH), f32(P, NR, HL, LIST_ATTN_BASIS),
        f32(P, N, HL, LIST_ATTN_BASIS), f32(P, 2, 3), f32(P, NR, C, 3), f32(P, N, 3), f32(P, NR, H, DH),
        f32(P, NR, HL, _la.LIST_ATTN_CHANNELS),
    )  # fmt: skip
    gen_code = torch.zeros(
        (1, 1), dtype=torch.int32, device=dev
    )  # the contract's generator bookkeeping: never read
    kernel(LIST_ATTENTION_DOUBLE_BACKWARD_HIGH_PRECISION, dev).run(
        *args[:20], int(row0), *args[20:], *dd, gen_code, *g2
    )
    return g2


def _dm_impl(mode: str):
    def impl(dev: torch.device) -> str:
        if mode in ("kernel", "reference"):
            return mode
        reason = None
        if dev.type != "cuda":
            reason = f"device {dev}"
        elif not kernel_usable(DISPLACEMENT_MOMENTS_DOUBLE_BACKWARD, dev):
            reason = f"{DISPLACEMENT_MOMENTS_DOUBLE_BACKWARD} does not load here"
        if reason is None:
            return "kernel"
        _warn_once(reason, "disp_moments double backward")
        return "reference"

    return impl


def _dm_launch(args: tuple, dd: tuple) -> tuple:
    """The ``displacement_moments_double_backward`` call: ``args`` = the 15 common inputs + ``gocc, gmom`` (exactly the backward's), ``dd`` =
    ``(dd_eparams, dd_nbr_disp, dd_pos)``; returns ``(g2_nbr_disp, g2_pos, g2_eparams (P, 2, 3) per pack, g2_gocc, g2_gmom)``."""
    nbr_disp, nbr_dist, centers = args[0], args[1], args[6]
    p_, n_, c_ = nbr_dist.shape
    g_, m_ = centers.shape
    dev = nbr_disp.device

    def buf(*shape):
        return torch.empty(shape, dtype=_dm._DM_F32, device=dev)

    g2 = (
        buf(p_, n_, c_, 3),
        buf(p_, n_, 3),
        buf(p_, g_, 3),
        buf(p_, n_, g_, m_),
        buf(p_, n_, g_, m_, 3),
    )
    kernel(DISPLACEMENT_MOMENTS_DOUBLE_BACKWARD, dev).run(*args, *dd, *g2)
    return g2


def enable(mode: Literal["auto", "kernel", "reference"] = "auto") -> str:
    """Register the three double-backward kernels for this process and return the route-summary line.

    Registration is process-wide: it stays in force for every model of the process until :func:`disable`. ``mode`` is read by the
    registered closures on every call.
    """
    if mode not in DOUBLE_BACKWARD_MODES:
        raise ValueError(
            f"double-backward mode must be one of {DOUBLE_BACKWARD_MODES}, got {mode!r}"
        )
    _la.register_double_backward(
        "bf16",
        _la.DoubleBackwardKernel(
            launch=_bf16_launch,
            impl=_bf16_impl(mode),
            check=lambda nbr_dist: None
            if mode == "reference"
            else _check_width(_BF16_WIDTH_MSG, nbr_dist),
        ),
    )
    _la.register_double_backward(
        "six_term",
        _la.DoubleBackwardKernel(
            launch=_six_term_launch,
            impl=_six_term_impl(mode),
            check=lambda nbr_dist: _check_width(_SIX_TERM_WIDTH_MSG, nbr_dist),
        ),
    )
    _la.register_class_bundles("bf16", (LIST_ATTENTION_DOUBLE_BACKWARD,))
    _la.register_class_bundles("six_term", (LIST_ATTENTION_DOUBLE_BACKWARD_HIGH_PRECISION,))
    _dm.register_dm_double_backward(
        _dm.DmDoubleBackwardKernel(launch=_dm_launch, impl=_dm_impl(mode))
    )
    return f"double backward kernels: {mode} (list attention bf16 + six_term, displacement moments)"


def disable() -> None:
    """Remove the registered kernels: every double backward takes the torch reference again."""
    _la.register_double_backward("bf16", None)
    _la.register_double_backward("six_term", None)
    _dm.register_dm_double_backward(None)


def _load_kernels(model: object, *, strict: bool) -> None:
    """Resolve the double-backward kernels of ``model``'s precision lines now, on the model's device. A kernel first resolved inside a
    ``torch.compile`` region (the compiled force vjp) would take the loader's lock there, which Dynamo cannot trace; resolved here, the
    traced lookup is a cache hit. ``strict`` (``mode='kernel'``): a kernel that does not load raises; ``auto`` leaves it to the
    double backward's own fallback."""
    from nvalchemi_models.models.chi._kernels._operations import kernel

    params = getattr(model, "parameters", None)
    first = next(iter(params()), None) if callable(params) else None
    if first is None or first.device.type != "cuda":
        return
    lines = {m.kernel_precision for m in model.modules() if hasattr(m, "kernel_precision")}  # type: ignore[attr-defined]
    names = [DISPLACEMENT_MOMENTS_DOUBLE_BACKWARD]
    if "six_term" in lines:
        names.append(LIST_ATTENTION_DOUBLE_BACKWARD_HIGH_PRECISION)
    if lines - {"six_term"}:
        names.append(LIST_ATTENTION_DOUBLE_BACKWARD)
    for name in names:
        try:
            kernel(name, first.device)
        except (RuntimeError, ImportError, OSError):
            if strict:
                raise
    # ``enable`` re-registered the class bundles, which cleared the list attention's per-process kernel-availability decision; take it
    # again here, outside any trace (a decision first taken inside the compiled force vjp loads bundles under the loader's lock)
    for line in sorted(lines):
        _la.list_attn_reference(line)


@dataclass(frozen=True)
class DoubleBackward:
    """The double-backward kernels as a training route: ``apply(model)`` registers them (process-wide) and returns the summary line."""

    mode: Literal["auto", "kernel", "reference"] = "auto"

    def apply(self, model: object) -> str:
        line = enable(self.mode)
        if self.mode != "reference":
            _load_kernels(model, strict=self.mode == "kernel")
        return line
