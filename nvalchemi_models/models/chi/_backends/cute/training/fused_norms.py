# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Training route: the model's RMSNorm modules on the fused twice-differentiable CuTe kernels.

:class:`FusedNorms` is a :class:`~nvalchemi_models.models.chi._training.routes.TrainingRoute`. :meth:`FusedNorms.apply` re-classes
every ``torch.nn.RMSNorm`` module of a model whose weight and device the kernels admit, in place: the module keeps its ``weight``
Parameter (state-dict keys and optimizer state are untouched), and in training mode its forward runs :func:`fused_rmsnorm` (forward,
force-leg backward, outer backward and double backward are kernel entries, see :mod:`fused_norm_functions`). In eval mode the module
computes what it always did. Modules named ``q_norm`` / ``k_norm`` (the per-head query / key norms over ``(..., H, DH)`` rows) use the
``query_key`` kernel, every other RMSNorm the ``hidden`` kernel:

=========== ==================================== ==========================================================
kind        op                                   table (fp32 throughout)
=========== ==================================== ==========================================================
hidden      ``rmsnorm_hidden_high_precision``    ``D`` a multiple of 128 in [128, 4096], contiguous rows
query_key   ``rmsnorm_query_key_high_precision`` ``DH`` in {64, 128}, ``H`` in [1, 64], strided fused-projection view
both        ``rmsnorm_double_backward_high_precision``  the double backward of either kind
=========== ==================================== ==========================================================

A module outside the table at ``apply`` time (another width, a non-fp32 weight, ``eps=None``, a weight off CUDA, an op that does not
load on its device: an architecture without the kernel, ``kernel_impl='reference'``) stays on the canonical torch norm and the report
line names it. A fused module called with an input outside the table raises :class:`FusedNormShapeError`: there is no torch path
behind a fused call. ``mode='kernel'`` makes ``apply`` itself strict: it raises :class:`FusedNormsRefused` when any norm would stay
canonical.

The modules of one ``apply`` share one :class:`NormRuntime` (stream order per device and kind, ``ddg`` placeholders); it lives on the
installed modules (the launch functions find it by a small int id through a weak registry, which is what lets the Functions run inside
``torch.compile``), and a second ``apply`` on the same model reuses the installed modules. Apply after the model is on
its device and before it is wrapped for data parallelism or captured into a CUDA graph.

The norms of the bf16-backbone policy (:class:`~nvalchemi_models.models.chi._training.bf16_backbone_modules.Bf16Norm`, produced by the
``Bf16Backbone`` route, which must be applied first) keep their class and take the bf16 kernels through their ``fused`` hook: rounded
input and gain, bf16 output (:mod:`fused_norm_bf16_functions`). The ``hidden`` pre-norms use ``rmsnorm_hidden`` (``D`` a multiple of
128 up to 4096, up to 2048 on sm100), the q / k norms ``rmsnorm_query_key`` (the strided bf16 view of the fused projection). In eval
mode (autograd off) the hook runs the torch operations. The policy's post-norms and final norm stay fp32 and take the fp32 kinds above.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from functools import partial
from typing import Literal

import torch
from torch import nn

from nvalchemi_models.models.chi._backends.cute.training.fused_norm_bf16_functions import (
    BF16_KIND_OPS,
    fused_rmsnorm_bf16,
    validate_hidden_layout_bf16,
)
from nvalchemi_models.models.chi._backends.cute.training.fused_norm_functions import (
    DOUBLE_BACKWARD_OP,
    KIND_OPS,
    FusedNormShapeError,
    NormRuntime,
    fused_rmsnorm,
    register_runtime,
)
from nvalchemi_models.models.chi._kernels._operations import kernel_usable
from nvalchemi_models.models.chi._training.bf16_backbone import rms_norm_bf16
from nvalchemi_models.models.chi._training.bf16_backbone_modules import Bf16Norm

__all__ = ["FusedNorms", "FusedNormShapeError", "FusedNormsRefused"]

_QUERY_KEY_NAMES = ("q_norm", "k_norm")
_FUSED_CLASSES: dict[
    type, type
] = {}  # original class -> its fused subclass (classes only, no model state)


class FusedNormsRefused(ValueError):
    """``FusedNorms(mode='kernel')`` found a norm module it cannot put on the kernels (the message names them)."""


class _FusedNormMixin:
    """Forward of a re-classed RMSNorm: the fused kernels in training mode, the module's own canonical forward otherwise."""

    _fused_kind: str
    _fused_runtime: NormRuntime

    @torch.autocast("cuda", enabled=False)
    def forward(self, input: torch.Tensor) -> torch.Tensor:  # noqa: A002
        if not self.training:
            return super().forward(input)  # type: ignore[misc]
        return fused_rmsnorm(
            input, self.weight, self._fused_runtime.rid, float(self.eps), kind=self._fused_kind
        )  # type: ignore[attr-defined]


def _bf16_hook(x: torch.Tensor, weight: torch.Tensor, eps: float, *, rid: int, kind: str):
    """The ``Bf16Norm.fused`` hook: the fused kernels with autograd on, the torch operations without."""
    if not torch.is_grad_enabled():
        return rms_norm_bf16(x, weight, eps)
    return fused_rmsnorm_bf16(x, weight, rid, float(eps), kind=kind)


def _bf16_refusal(kind: str, mod: Bf16Norm) -> str | None:
    """Why a bf16-backbone norm stays on the torch operations, or None."""
    w = mod.weight
    if mod.eps is None:
        return "eps is None"
    if w is None or w.dim() != 1:
        return "no 1-D weight"
    if w.dtype != torch.float32:
        return f"weight {w.dtype}"
    n = int(w.shape[0])
    if kind == "query_key" and n not in (64, 128):
        return f"head dim {n} (64 or 128)"
    if w.device.type != "cuda":
        return f"weight on {w.device}"
    if kind == "hidden":
        probe = torch.empty((1, n), dtype=torch.float32, device=w.device)
        why = validate_hidden_layout_bf16(probe, w.detach())
        if why is not None:
            return why
    if not kernel_usable(BF16_KIND_OPS[kind], w.device):
        return f"{BF16_KIND_OPS[kind]} does not load on {w.device}"
    return None


def _fused_class(cls: type) -> type:
    sub = _FUSED_CLASSES.get(cls)
    if sub is None:
        sub = _FUSED_CLASSES[cls] = type(
            f"Fused{cls.__name__}", (_FusedNormMixin, cls), {"__module__": __name__}
        )
    return sub


def _kind_of(name: str) -> str:
    return "query_key" if name.rsplit(".", 1)[-1] in _QUERY_KEY_NAMES else "hidden"


def _static_refusal(kind: str, mod: nn.RMSNorm) -> str | None:
    """Why ``mod`` stays canonical, or None when its parameters and device are inside the kernel's table."""
    w = mod.weight
    if mod.eps is None:
        return "eps is None"
    if w is None or w.dim() != 1:
        return "no 1-D weight"
    if w.dtype != torch.float32:
        return f"weight {w.dtype}"
    n = int(w.shape[0])
    if kind == "hidden" and (n % 128 or not 128 <= n <= 4096):
        return f"hidden width {n} (a multiple of 128 in [128, 4096])"
    if kind == "query_key" and n not in (64, 128):
        return f"head dim {n} (64 or 128)"
    if w.device.type != "cuda":
        return f"weight on {w.device}"
    for op in (KIND_OPS[kind], DOUBLE_BACKWARD_OP):
        if not kernel_usable(op, w.device):
            return f"{op} does not load on {w.device}"
    return None


@dataclass(frozen=True)
class FusedNorms:
    """Put the model's fp32 RMSNorm modules on the fused twice-differentiable kernels (see the module docstring).

    ``mode``: ``"auto"`` fuses every norm the kernels admit and reports the rest; ``"kernel"`` raises
    :class:`FusedNormsRefused` unless every norm module of the model is fused. ``precision``: ``"auto"`` serves every norm the
    model has (fp32 norms and bf16-backbone norms), ``"fp32"`` the fp32 ones only, ``"bf16"`` the bf16-backbone ones only and raises
    :class:`FusedNormsRefused` when the model has none (the ``Bf16Backbone`` route is applied first). The off state is not passing
    the route.
    """

    mode: Literal["auto", "kernel"] = "auto"
    precision: Literal["auto", "fp32", "bf16"] = "auto"

    def __post_init__(self) -> None:
        if self.mode not in ("auto", "kernel"):
            raise ValueError(f"FusedNorms.mode must be 'auto' or 'kernel', got {self.mode!r}")
        if self.precision not in ("auto", "fp32", "bf16"):
            raise ValueError(
                f"FusedNorms.precision must be 'auto', 'fp32' or 'bf16', got {self.precision!r}"
            )

    def apply(self, model: nn.Module) -> str:
        """Re-class the admitted RMSNorm modules of ``model``; return one line saying what runs fused and what stays canonical."""
        runtime = NormRuntime()
        register_runtime(runtime)
        fused: Counter[str] = Counter()
        canonical: Counter[str] = Counter()
        bf16_norms = [(n, m) for n, m in model.named_modules() if isinstance(m, Bf16Norm)]
        if self.precision == "bf16" and not bf16_norms:
            raise FusedNormsRefused(
                "FusedNorms(precision='bf16'): the model has no bf16-backbone norm (apply the Bf16Backbone route first)"
            )
        if self.precision != "fp32":
            for name, mod in bf16_norms:
                kind = "query_key" if mod.kind == "head" else "hidden"
                label = f"{kind} bf16"
                if getattr(mod.fused, "func", None) is _bf16_hook:
                    fused[label] += 1
                    continue
                why = _bf16_refusal(kind, mod)
                if why is not None:
                    canonical[f"{label}: {why}"] += 1
                    continue
                mod.fused = partial(_bf16_hook, rid=runtime.rid, kind=kind)
                fused[label] += 1
        for name, mod in model.named_modules():
            if not isinstance(mod, nn.RMSNorm) or isinstance(mod, Bf16Norm):
                continue
            if isinstance(mod, _FusedNormMixin):
                fused[mod._fused_kind] += 1
                continue
            kind = _kind_of(name)
            why = _static_refusal(kind, mod)
            if why is not None:
                canonical[f"{kind}: {why}"] += 1
                continue
            mod.__class__ = _fused_class(type(mod))
            mod._fused_kind = kind
            mod._fused_runtime = runtime
            fused[kind] += 1
        if self.mode == "kernel" and (canonical or not fused):
            left = (
                "; ".join(f"{n} x {r}" for r, n in sorted(canonical.items()))
                or "no RMSNorm module in the model"
            )
            raise FusedNormsRefused(
                f"FusedNorms(mode='kernel'): not every norm can run on the kernels ({left})"
            )

        def _op(k: str) -> str:
            return BF16_KIND_OPS[k.split()[0]] if k.endswith("bf16") else KIND_OPS[k]

        on = ", ".join(f"{n} {k} ({_op(k)})" for k, n in sorted(fused.items())) or "none"
        line = f"fused norms [{self.mode}]: fused {on}"
        if any(not k.endswith("bf16") for k in fused):
            line += f"; double backward {DOUBLE_BACKWARD_OP}"
        if canonical:
            line += "; canonical " + ", ".join(f"{n} x {r}" for r, n in sorted(canonical.items()))
        return line
