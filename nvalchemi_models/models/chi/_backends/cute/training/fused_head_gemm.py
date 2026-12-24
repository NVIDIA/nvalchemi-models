# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Training route: the stacked-head GEMMs of a step on the CuTe six_term kernel instead of the torch reference.

The stacked head MLP (``BatchedHeadStack``) multiplies in the six_term arithmetic. Without this route every product, forward and
backward, is six fp32 matmuls of the bf16 pieces (``six_term_matmul_reference``), which dominates the head cost of a step.
:class:`FusedHeadGemm` is a :class:`~nvalchemi_models.models.chi._training.routes.TrainingRoute`: :meth:`FusedHeadGemm.apply` sets the
product hook of :mod:`~nvalchemi_models.models.chi._layers.linear.six_term_matmul` to the CuTe GEMM
(:func:`~nvalchemi_models.models.chi._backends.cute.gemm.six_term_matmul.six_term_matmul`), whose autograd function runs the same GEMM for
the gradient products and their derivatives, so the gradient heads' double backward needs no further wiring.

The product hook is process-wide and installed once (the product has no model argument), but the route serves only the heads of the models
it was applied to, and only while such a head runs in training mode: ``apply`` marks each stacked head of the model and installs one pair
of process-wide module hooks (once, for all models), and the hook function declines (silently: the product is not the route's) unless a
marked head is inside a training-mode call. A model the route was not applied to, and an applied model in evaluation mode, keep the torch
reference product bit-for-bit. Any number of models can be applied in one process (a teacher and a student, a second module of a probe):
each is served by its own ``mode``, applying the same model again replaces only that model's marks, and ``served()`` / ``fallbacks()`` sum
over all of them until
:meth:`FusedHeadGemm.clear`. ``clear()`` restores the torch reference everywhere; ``clear(model)`` stops serving that one model.

The GEMM serves CUDA fp32 operands. Inside it, a product whose shape the six_term family does not take (a dimension below its tile floor, a
short reduction) runs true-fp32 cuBLAS, which is at least as exact; :meth:`FusedHeadGemm.served` counts the products of each kind.
A product outside the GEMM's contract keeps the torch reference in ``auto``: each reason is logged once (a warning) and
:meth:`FusedHeadGemm.fallbacks` returns how many products each reason has kept on it. ``mode="kernel"`` raises
:class:`FusedHeadGemmRefused` instead, at ``apply`` where the device or the model cannot use the route and at the product for one it does
not serve.

The product is the route's own opaque launch (``chi::fused_head_gemm_mm``, the same pattern as the CuTe GEMM's ``chi::six_term_mm_x6``)
inside a ``setup_context`` autograd function whose backward calls it again, so every derivative order runs the same GEMM. The
:meth:`FusedHeadGemm.served` counts are made INSIDE that launch: they count what ran, in eager, at each compiled-graph call, and at
CUDA-graph capture (a replay runs no Python, so a captured step counts once per capture, not per replay). Each forward, dgrad and wgrad
product is one launch. Nothing the compiler traces reads or writes the counts: a Python dict read inside a traced region becomes a
Dynamo guard on its value, and a counter that changes every call recompiles the region until the recompile limit. The scope
decision (``_ACTIVE``, set by the module hooks) is read in the traced region, but its value at the start of every region is the
same constant, so its guard never fails. A product that ``auto`` declines inside a compiled region is not counted in
:meth:`FusedHeadGemm.fallbacks` (that is Python bookkeeping in the traced region); ``mode="kernel"`` raises there as everywhere.
"""

from __future__ import annotations

import logging
import weakref
from dataclasses import dataclass
from typing import Literal

import torch

from nvalchemi_models.models.chi._common.opaque import OpaqueKernel, allow_in_graph
from nvalchemi_models.models.chi._layers.linear import six_term_matmul as _st

__all__ = ["FusedHeadGemm", "FusedHeadGemmRefused"]

MODES = ("auto", "kernel")
_HOOK = "six_term_matmul_fn"
_LOG = logging.getLogger(__name__)
_FALLBACKS: dict[str, int] = {}
_SERVED: dict[str, int] = {}
_ACTIVE = [0]  # stacked-head calls of applied models in training mode that are running now
_MODES: list[str] = []  # the mode of each of those calls, innermost last: the product reads the top
# the head attribute that marks an applied head and carries its model's mode. The scope hooks are two process-wide module hooks, not hooks
# registered on each head: a compiled region guards on the keys of a module's own hook dicts (one handle id per registration), so a second
# applied model with its own head hooks would recompile every region the first one compiled.
_MODE_ATTR = "_fused_head_gemm_mode"
_GLOBAL_HANDLES: list = []  # the two process-wide module hooks, while any model is applied
# the mode of the latest apply: what a product uses when no head call is on the stack
_LAST_MODE = ["auto"]
# applied model -> its stacked heads
_APPLIED: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()


class FusedHeadGemmRefused(ValueError):
    """``FusedHeadGemm`` cannot serve this model, device or product in ``mode='kernel'`` (the message names why)."""


def _device_reason(device: torch.device) -> str | None:
    """Why the CuTe GEMM cannot run on ``device``, or None."""
    from nvalchemi_models.models.chi._backends.cute.gemm.six_term_matmul import (
        six_term_kernel_available,
    )
    from nvalchemi_models.models.chi._kernels._operations import kernel_impl

    if device.type != "cuda":
        return f"the operands are on {device.type}, the GEMM runs on CUDA"
    if kernel_impl() == "reference":
        return "kernel_impl is reference"
    if not six_term_kernel_available():
        return "no CuTe DSL release for the six_term GEMM on this device"
    return None


def _declined(mode: str, why: str) -> None:
    """A product the GEMM does not serve: ``kernel`` raises; ``auto`` counts it and logs the reason once, and the caller returns None."""
    if mode == "kernel":
        raise FusedHeadGemmRefused(f"fused head gemm: {why}")
    if torch.compiler.is_compiling():
        return  # no Python bookkeeping in a traced region (it would be a Dynamo guard); the product keeps the reference
    if why not in _FALLBACKS:
        _LOG.warning("fused head gemm: a product stays on the torch reference (%s)", why)
    _FALLBACKS[why] = _FALLBACKS.get(why, 0) + 1


def _kind(a: torch.Tensor, b: torch.Tensor) -> str:
    """``x6_family`` or ``true_fp32``: what ``six_term_mm_cuda`` runs for this product (its own routing rule)."""
    from nvalchemi_models.models.chi._backends.cute.embedding import six_term_gemm as x6
    from nvalchemi_models.models.chi._backends.cute.gemm import six_term_matmul as g

    m, k = a.shape
    n = b.shape[1]
    if (
        m == 0
        or n == 0
        or k == 0
        or g._prefer_fp32(m, n, k, a.device)
        or x6.impl_for(a.device) == "none"
    ):
        return "true_fp32"
    return "x6_family"


def _launch(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """One product on the CuTe GEMM, counted where it runs (never inside a traced region: the launch is opaque to the compiler)."""
    from nvalchemi_models.models.chi._backends.cute.gemm.six_term_matmul import six_term_mm_cuda

    kind = _kind(a, b)
    _SERVED[kind] = _SERVED.get(kind, 0) + 1
    return six_term_mm_cuda(a, b)


def _fake(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return a.new_empty((a.shape[0], b.shape[1]))


_MM = OpaqueKernel("fused_head_gemm_mm", _launch, _fake)


@allow_in_graph
class _HeadMM(torch.autograd.Function):
    """``a @ b`` in the ``setup_context`` form over :data:`_MM`; the backward calls it again (dgrad ``g @ b^T``, wgrad ``a^T @ g``)."""

    @staticmethod
    def forward(a, b):
        return _MM(a, b)

    @staticmethod
    def setup_context(ctx, inputs, output) -> None:
        ctx.save_for_backward(*inputs)

    @staticmethod
    def backward(ctx, g):  # type: ignore[override]
        a, b = ctx.saved_tensors
        ga = _HeadMM.apply(g, b.t()) if ctx.needs_input_grad[0] else None
        gb = _HeadMM.apply(a.t(), g) if ctx.needs_input_grad[1] else None
        return ga, gb


def _product(mode: str, a: torch.Tensor, b: torch.Tensor):
    """The product hook: ``a @ b`` through the route's own autograd function, or None for a product it does not serve."""
    if not _ACTIVE[0]:
        return None  # not a training-mode head call of an applied model: the reference product, uncounted
    why = _device_reason(a.device)
    if why is not None:
        return _declined(mode, why)
    if (
        a.dim() != 2
        or b.dim() != 2
        or a.shape[1] != b.shape[0]
        or a.dtype != torch.float32
        or b.dtype != torch.float32
    ):
        return None  # not a product the GEMM contract covers: the reference raises its own error
    return _HeadMM.apply(a, b)


def _stacked_heads(model: torch.nn.Module) -> list[torch.nn.Module]:
    from nvalchemi_models.models.chi._heads.stacked import BatchedHeadStack

    return [m for m in model.modules() if isinstance(m, BatchedHeadStack)]


def _enter(module, args) -> None:
    """Forward pre-hook: a training-mode call of an applied head counts as the route's, in the mode its model was applied with."""
    mode = getattr(module, _MODE_ATTR, None)
    if mode is not None and module.training:
        _ACTIVE[0] += 1
        _MODES.append(mode)


def _leave(module, args, output) -> None:
    if getattr(module, _MODE_ATTR, None) is not None and module.training:
        _ACTIVE[0] -= 1
        _MODES.pop()


def _hook(a: torch.Tensor, b: torch.Tensor):
    """The one process-wide product hook: the mode is that of the model whose head is running."""
    return _product(_MODES[-1] if _MODES else _LAST_MODE[0], a, b)


def _forget(model: torch.nn.Module) -> None:
    for head in _APPLIED.pop(model, ()):
        if hasattr(head, _MODE_ATTR):
            delattr(head, _MODE_ATTR)


def _unhook(model: torch.nn.Module | None = None) -> None:
    """Remove the heads' hooks of ``model``, or of every applied model, and drop the product hook once none is left."""
    for m in [model] if model is not None else list(_APPLIED):
        _forget(m)
    if not _APPLIED:
        while _GLOBAL_HANDLES:
            _GLOBAL_HANDLES.pop().remove()
        setattr(_st, _HOOK, None)
        _ACTIVE[0] = 0
        _MODES.clear()
        _FALLBACKS.clear()
        _SERVED.clear()


@dataclass(frozen=True)
class FusedHeadGemm:
    """The stacked-head GEMMs of every training step on the CuTe six_term GEMM. ``mode``: ``auto`` (the torch reference for a device or a
    product the GEMM does not serve, reported and counted) or ``kernel`` (refuse instead)."""

    mode: Literal["auto", "kernel"] = "auto"

    def __post_init__(self) -> None:
        if self.mode not in MODES:
            raise ValueError(f"FusedHeadGemm: mode must be one of {MODES}, got {self.mode!r}")

    def apply(self, model: torch.nn.Module) -> str:
        """Serve the stacked heads of ``model`` (other applied models stay served); return the one-line report."""
        if not hasattr(_st, _HOOK):
            raise FusedHeadGemmRefused("fused head gemm: this package has no six_term product hook")
        heads = _stacked_heads(model)
        why = (
            "the model has no stacked head"
            if not heads
            else _device_reason(next(model.parameters()).device)
        )
        if why is not None:
            if self.mode == "kernel":
                raise FusedHeadGemmRefused(f"fused head gemm: {why}")
            return f"fused head gemm: auto, left on the torch reference ({why})"
        _forget(model)  # applying the same model again replaces its own marks only
        for head in heads:
            setattr(head, _MODE_ATTR, self.mode)
        _APPLIED[model] = heads
        if not _GLOBAL_HANDLES:
            _GLOBAL_HANDLES.append(torch.nn.modules.module.register_module_forward_pre_hook(_enter))
            _GLOBAL_HANDLES.append(
                torch.nn.modules.module.register_module_forward_hook(_leave, always_call=True)
            )
        _LAST_MODE[0] = self.mode
        setattr(_st, _HOOK, _hook)
        return (
            f"fused head gemm: {self.mode} (the stacked heads of this model in training mode; the CuTe six_term GEMM for CUDA fp32 products, true-fp32 cuBLAS inside it for the shapes "
            "the family does not take; a product outside that "
            + (
                "is refused"
                if self.mode == "kernel"
                else "keeps the torch reference, logged once per reason and counted in fallbacks()"
            )
            + ")"
        )

    @staticmethod
    def fallbacks() -> dict[str, int]:
        """``{reason: products}`` that ``auto`` has kept on the torch reference since the last ``clear`` (empty when every product ran on the
        GEMM), summed over every applied model. A new dict: changing it changes nothing."""
        return dict(_FALLBACKS)

    @staticmethod
    def served() -> dict[str, int]:
        """``{kind: launches}`` the route has run since the last ``clear``, over every applied model (forward, dgrad and wgrad products): ``x6_family`` (the six_term
        kernel) and ``true_fp32`` (cuBLAS, for the shapes the family does not take). Counted at execution; a CUDA-graph replay counts
        nothing (once per capture). A new dict."""
        return dict(_SERVED)

    @staticmethod
    def clear(model: torch.nn.Module | None = None) -> None:
        """Without an argument: restore the torch reference product everywhere, remove every applied model's hooks and forget the counts.
        With ``model``: stop serving that model only (a model that is not applied is ignored); once no applied model is left, as without
        an argument."""
        _unhook(model)
