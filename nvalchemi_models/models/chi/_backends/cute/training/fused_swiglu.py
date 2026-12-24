# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Training route: the MLP activation ``silu(gate) * up`` on the fused, twice-differentiable SwiGLU kernels.

A gradient-head training step differentiates every MLP activation three times: the force leg's backward under ``create_graph``, the
outer loss backward, and the double backward of the first. The canonical chain keeps several fp32 temporaries per layer for them.
The kernels here save only ``[gate | up]`` and run each direction as one launch. A direct-force step differentiates the activation once
(forward and one backward launch per layer).

With gate pre-activation ``a``, up pre-activation ``u`` (both ``(M, I)``), ``sigma = 1 / (1 + exp(-a))``, ``s = a * sigma``,
``s' = sigma * (1 + a * (1 - sigma))`` and ``s'' = sigma * (1 - sigma) * (2 + a * (1 - 2 * sigma))``::

    run_fwd      h    = s u
    run_bwd      da   = dh u s',                  du  = dh s
    run_dbl_bwd  g_dh = dda u s' + ddu s,         g_a = dh (dda u s'' + ddu s'),    g_u = dh dda s'

``run_dbl_bwd`` is the vector-Jacobian product of ``run_bwd`` with respect to ``(dh, a, u)`` for cotangents ``(dda, ddu)``.

Two kernels, chosen by the dtype of the activations: ``mlp_swiglu`` (bf16) and ``mlp_swiglu_high_precision`` (fp32, the high-precision
class whose linears produce fp32 outputs). Arithmetic runs in fp32; a bf16 output is rounded once. The operands are read in the
``halves`` layout: one buffer ``(M, 2I)`` with ``a = buf[:, :I]`` and ``u = buf[:, I:]``; the gradients come back as one
contiguous ``(M, 2I)`` buffer. A step then costs four launches per layer (forward once, backward twice, double backward once).

Admission, per call: training mode with autograd on; ``gate`` and ``up`` the same dtype, bf16 or fp32; ``I`` a multiple of 128 in
[128, 16384]; each half a 2-D view with unit inner stride, a row stride that is a multiple of 8 elements and at least ``I``, and a
16-byte aligned base; a CUDA device with the kernel. Rows are cut into chunks of at most 65536 per launch (the operation is
elementwise, so chunking is exact). A call outside this stays on the canonical chain; ``mode="kernel"`` raises ``ValueError`` for a
call outside it instead. The kernels keep only their compiled-code caches between calls: run one eager step before capturing a CUDA
graph, because the first call of each entry compiles it.

Direct-force heads differentiate the activation once (the backward kernel writes ``[da | du]`` into one buffer, so the fused form still
removes the chain's elementwise kernels): such a model gets the fused activation on its bf16-backbone MLPs. Its plain fp32 MLPs stay
on the canonical chain.

Two kinds of MLP are served. A plain MLP (``gate_proj`` / ``up_proj`` / ``down_proj`` modules and an ``act_fn``) gets a fused forward in
training. A bf16-backbone MLP (:class:`~nvalchemi_models.models.chi._training.bf16_backbone_modules.Bf16Mlp`, produced by the
``Bf16Backbone`` route, which must be applied first) already computes ``[gate | up]`` as one bf16 GEMM: it gets the fused activation on
that buffer through its ``fused_swiglu`` hook, and the kernels' rounding (arithmetic in fp32, one bf16 rounding of the output) replaces the
torch chain's.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from typing import Any, Literal

import torch
from torch import Tensor
from torch.autograd.function import once_differentiable

from nvalchemi_models.models.chi._common.opaque import OpaqueKernel, allow_in_graph, misaligned
from nvalchemi_models.models.chi._kernels import _operations as registry
from nvalchemi_models.models.chi._training.bf16_backbone import swiglu_bf16
from nvalchemi_models.models.chi._training.bf16_backbone_modules import Bf16Mlp

__all__ = ["FusedSwiglu", "FusedSwigluRefused"]

_BF16 = "mlp_swiglu"
_FP32 = "mlp_swiglu_high_precision"
_OPS: dict[torch.dtype, str] = {torch.bfloat16: _BF16, torch.float32: _FP32}

_MAX_ROWS = 65536  # rows per launch
_MIN_I, _MAX_I = 128, 16384
_INT32_ROWS = (1 << 31) - 1  # the double backward indexes with int32 offsets

# Launches per entry (forward, backward, double backward), counted where the kernel runs: inside the opaque launch, never in a traced
# region. Eager: every call; a compiled graph: every execution; a CUDA-graph replay launches no Python, so it counts once per capture.
_LAUNCHES = [0, 0, 0]


@torch.compiler.assume_constant_result
def _usable(op: str, device: torch.device) -> bool:
    """Whether kernel ``op`` loads on ``device`` (a trace-time constant: host-side load state)."""
    return registry.kernel_usable(op, device)


# ------------------------------------------------------------------------------------------------ admission
def _view_reason(t: Tensor, i: int) -> str | None:
    """``None`` when the ``(M, I)`` view ``t`` is inside the kernels' operand contract, else the reason."""
    if t.dim() != 2 or int(t.shape[1]) != i:
        return f"operand must be (M, {i}), got {tuple(t.shape)}"
    if t.shape[0] == 0:
        return None
    if t.stride(1) != 1:
        return f"inner stride must be 1, got {t.stride(1)}"
    if t.stride(0) % 8 or t.stride(0) < i:
        return f"row stride {t.stride(0)} must be a multiple of 8 elements and >= I = {i}"
    if misaligned(t):
        return "operand base is not 16-byte aligned"
    return None


def _halves(x: Tensor) -> tuple[Tensor, Tensor]:
    i = x.shape[-1] // 2
    return x[:, :i], x[:, i:]


def _admission_reason(gu: Tensor) -> str | None:
    """``None`` when ``gu (M, 2I)`` is inside the kernels' contract, else the reason."""
    if gu.dtype not in _OPS:
        return f"dtype {gu.dtype} (bf16 or fp32 only)"
    if not gu.is_cuda:
        return "not a CUDA tensor"
    if gu.dim() != 2 or gu.shape[1] % 2:
        return f"[gate | up] must be (M, 2I), got {tuple(gu.shape)}"
    i = int(gu.shape[1]) // 2
    if i % 128 or not _MIN_I <= i <= _MAX_I:
        return f"I = {i} outside the kernels' range (a multiple of 128 in [{_MIN_I}, {_MAX_I}])"
    for half in _halves(gu):
        why = _view_reason(half, i)
        if why is not None:
            return why
    if not _usable(_OPS[gu.dtype], gu.device):
        return f"kernel {_OPS[gu.dtype]} is unavailable on this device"
    return None


def _rows_ready(t: Tensor | None, m: int, i: int, like: Tensor) -> Tensor:
    """A ``(M, I)`` cotangent in the operand contract: zeros for ``None``, ``like``'s dtype, contiguous when its own layout is not."""
    if t is None:
        return torch.zeros((m, i), dtype=like.dtype, device=like.device)
    if t.dtype != like.dtype:
        t = t.to(like.dtype)
    if tuple(t.shape) != (m, i):
        t = t.reshape(m, i)
    if _view_reason(t, i) is not None:
        t = t.contiguous()
    return t


def _buffer_ready(t: Tensor | None, gu: Tensor) -> Tensor:
    """A cotangent of ``dgu`` in the operand contract (same shape as ``gu``): zeros for ``None``, contiguous when a half is not."""
    if t is None:
        return torch.zeros(gu.shape, dtype=gu.dtype, device=gu.device)
    if t.dtype != gu.dtype:
        t = t.to(gu.dtype)
    if t.shape != gu.shape:
        t = t.reshape(gu.shape)
    i = int(gu.shape[1]) // 2
    if any(_view_reason(h, i) is not None for h in _halves(t)):
        t = t.contiguous()
    return t


# ------------------------------------------------------------------------------------------------ launches
def _launch_entry(
    op: str, entry: int, gu: Tensor, *, dh: Tensor | None = None, ddgu: Tensor | None = None
) -> dict[str, Tensor]:
    """Run one entry (0 forward, 1 backward, 2 double backward) of kernel ``op`` over all rows of ``gu`` in chunks; return
    ``{"y": (M, I)}`` (entries 0, 2) and ``{"gu": (M, 2I)}`` (entries 1, 2)."""
    m, i = int(gu.shape[0]), int(gu.shape[1]) // 2
    out: dict[str, Tensor] = {}
    _LAUNCHES[entry] += 1
    if entry in (0, 2):
        out["y"] = torch.empty((m, i), dtype=gu.dtype, device=gu.device)
    if entry in (1, 2):
        out["gu"] = torch.empty((m, 2 * i), dtype=gu.dtype, device=gu.device)
    if m == 0:
        return out
    module = registry.kernel(op, gu.device).module
    a, u = _halves(gu)
    if entry == 2:
        dda, ddu = _halves(ddgu)
    if entry in (1, 2):
        o1, o2 = _halves(out["gu"])
    step = _MAX_ROWS if entry != 2 else max(1, min(_MAX_ROWS, _INT32_ROWS // (2 * i) - 1))
    for r0 in range(0, m, step):
        sl = slice(r0, min(m, r0 + step))
        if entry == 0:
            module.run_fwd(a[sl], u[sl], out["y"][sl])
        elif entry == 1:
            module.run_bwd(dh[sl], a[sl], u[sl], o1[sl], o2[sl])
        else:
            module.run_dbl_bwd(dda[sl], ddu[sl], dh[sl], a[sl], u[sl], out["y"][sl], o1[sl], o2[sl])
    return out


def _forward_launch(gu: Tensor, op: str) -> Tensor:
    return _launch_entry(op, 0, gu)["y"]


def _forward_fake(gu: Tensor, op: str) -> Tensor:
    return gu.new_empty((gu.shape[0], gu.shape[1] // 2))


def _backward_launch(dy: Tensor, gu: Tensor, op: str) -> Tensor:
    return _launch_entry(op, 1, gu, dh=dy)["gu"]


def _backward_fake(dy: Tensor, gu: Tensor, op: str) -> Tensor:
    return gu.new_empty(gu.shape)


def _double_backward_launch(dy: Tensor, gu: Tensor, ddgu: Tensor, op: str) -> tuple[Tensor, Tensor]:
    # the double-backward kernel of the fp32 op takes one shared row stride for (gu, ddgu, output) and a row-contiguous dh
    if gu.dtype == torch.float32:
        if not (gu.is_contiguous() and ddgu.is_contiguous()):
            gu, ddgu = gu.contiguous(), ddgu.contiguous()
        if not dy.is_contiguous():
            dy = dy.contiguous()
    out = _launch_entry(op, 2, gu, dh=dy, ddgu=ddgu)
    return out["y"], out["gu"]


def _double_backward_fake(dy: Tensor, gu: Tensor, ddgu: Tensor, op: str) -> tuple[Tensor, Tensor]:
    return gu.new_empty((gu.shape[0], gu.shape[1] // 2)), gu.new_empty(gu.shape)


_FORWARD = OpaqueKernel("swiglu_forward", _forward_launch, _forward_fake)
_BACKWARD = OpaqueKernel("swiglu_backward", _backward_launch, _backward_fake)
_DOUBLE_BACKWARD = OpaqueKernel(
    "swiglu_double_backward", _double_backward_launch, _double_backward_fake
)


# ------------------------------------------------------------------------------------------------ autograd
class _SwigluFunction(torch.autograd.Function):
    """``y = silu(a) * u`` on ``[a | u]``: forward = ``run_fwd``, backward = :class:`_SwigluBackwardFunction`."""

    @staticmethod
    def forward(gu, op):  # type: ignore[override]
        return _FORWARD(gu, op)

    @staticmethod
    def setup_context(ctx, inputs, output):
        gu, op = inputs
        ctx.save_for_backward(gu)
        ctx.op = op

    @staticmethod
    def backward(ctx, dy):  # type: ignore[override]
        if not ctx.needs_input_grad[0]:
            return None, None
        (gu,) = ctx.saved_tensors
        dy = _rows_ready(dy, int(gu.shape[0]), int(gu.shape[1]) // 2, gu)
        # a backward that records no graph needs no operands saved for the double backward
        return _SwigluBackwardFunction.apply(dy, gu, ctx.op, torch.is_grad_enabled()), None


class _SwigluBackwardFunction(torch.autograd.Function):
    """The backward as a function: forward = ``run_bwd`` (one buffer in ``gu``'s layout), backward = ``run_dbl_bwd``."""

    @staticmethod
    def forward(dy, gu, op, keep=True):  # type: ignore[override]
        dy = _rows_ready(dy, int(gu.shape[0]), int(gu.shape[1]) // 2, gu)
        return _BACKWARD(dy, gu, op)

    @staticmethod
    def setup_context(ctx, inputs, output):
        dy, gu, op, *rest = inputs
        ctx.op = op
        if rest and not rest[0]:
            return
        ctx.save_for_backward(_rows_ready(dy, int(gu.shape[0]), int(gu.shape[1]) // 2, gu), gu)

    @staticmethod
    @once_differentiable
    def backward(ctx, ddgu):  # type: ignore[override]
        dy, gu = ctx.saved_tensors
        need = ctx.needs_input_grad
        if ddgu is None or not (need[0] or need[1]):
            return None, None, None, None
        g_dh, g_gu = _DOUBLE_BACKWARD(dy, gu, _buffer_ready(ddgu, gu), ctx.op)
        return (g_dh if need[0] else None), (g_gu if need[1] else None), None, None


allow_in_graph(_SwigluFunction)
allow_in_graph(_SwigluBackwardFunction)


# ------------------------------------------------------------------------------------------------ the route
def _activate(
    gate: Tensor, up: Tensor, act_fn: Any, mode: str, ops: dict[torch.dtype, str]
) -> Tensor:
    """``act_fn(gate) * up``: on the fused kernels where the call is admitted, else (``auto``) on the canonical chain."""
    reason = None
    gu = None
    if not torch.is_grad_enabled():
        reason = "autograd is off"
    elif gate.dtype != up.dtype or gate.dtype not in ops:
        reason = f"dtypes {gate.dtype} / {up.dtype} (bf16 or fp32, equal, only)"
    elif gate.shape != up.shape or gate.dim() < 1:
        reason = f"gate {tuple(gate.shape)} and up {tuple(up.shape)} differ"
    else:
        gu = torch.cat((gate, up), dim=-1).reshape(-1, 2 * gate.shape[-1])
        reason = _admission_reason(gu)
    if reason is not None:
        if mode == "kernel" and torch.is_grad_enabled():
            raise ValueError(f"fused SwiGLU: call outside the kernels' contract: {reason}")
        return act_fn(gate) * up
    y = _SwigluFunction.apply(gu, ops[gate.dtype])
    return y.reshape(gate.shape)


class FusedSwigluRefused(ValueError):
    """``FusedSwiglu`` was asked for a kind of MLP the model does not have (the message names what it found)."""


def _bf16_activation(gate_up: Tensor, mode: str) -> Tensor:
    """The ``fused_swiglu`` hook of a bf16-backbone MLP: ``silu(gate) * up`` of the bf16 ``(..., 2I)`` buffer, bf16 ``(..., I)`` out."""
    gu = gate_up.reshape(-1, gate_up.shape[-1])
    reason = "autograd is off" if not torch.is_grad_enabled() else _admission_reason(gu)
    if gu.dtype != torch.bfloat16:
        reason = f"[gate | up] is {gu.dtype}, not bf16"
    if reason is not None:
        if mode == "kernel" and torch.is_grad_enabled():
            raise ValueError(f"fused SwiGLU: call outside the kernels' contract: {reason}")
        return swiglu_bf16(*gate_up.chunk(2, dim=-1))
    y = _SwigluFunction.apply(gu, _BF16)
    return y.reshape(*gate_up.shape[:-1], gate_up.shape[-1] // 2)


def _fused_forward(mlp: torch.nn.Module, act_fn: Any, mode: str, ops: dict[torch.dtype, str]):
    def forward(x: Tensor) -> Tensor:
        gate = mlp.gate_proj(x)
        up = mlp.up_proj(x)
        if mlp.training:
            hidden = _activate(gate, up, act_fn, mode, ops)
        else:
            hidden = act_fn(gate) * up
        return mlp.down_proj(hidden)

    return forward


@dataclass(frozen=True)
class FusedSwiglu:
    """Run the MLP activation of a model on the fused twice-differentiable SwiGLU kernels.

    ``mode``: ``"auto"`` runs the kernels for every call they admit and the canonical chain for the rest; ``"kernel"`` raises
    ``ValueError`` for a training call outside their contract. ``precision``: ``"auto"`` serves every MLP the model has (plain and
    bf16-backbone), ``"fp32"`` the plain ones only, ``"bf16"`` the bf16-backbone ones only and raises :class:`FusedSwigluRefused` when
    the model has none (the ``Bf16Backbone`` route is applied first). Not passing the route is the off state.
    """

    mode: Literal["auto", "kernel"] = "auto"
    precision: Literal["auto", "fp32", "bf16"] = "auto"

    def __post_init__(self) -> None:
        if self.mode not in ("auto", "kernel"):
            raise ValueError(f"FusedSwiglu mode must be 'auto' or 'kernel', got {self.mode!r}")
        if self.precision not in ("auto", "fp32", "bf16"):
            raise ValueError(
                f"FusedSwiglu precision must be 'auto', 'fp32' or 'bf16', got {self.precision!r}"
            )

    def apply(self, model: torch.nn.Module) -> str:
        """Swap the activation of every MLP of ``model`` for the fused one; return the one-line report."""
        cfg = getattr(model, "config", None)
        direct = cfg is not None and bool(getattr(cfg, "direct_forces", False))
        mlps = [
            m
            for m in model.modules()
            if hasattr(m, "gate_proj") and hasattr(m, "up_proj") and hasattr(m, "down_proj")
        ]
        bf16_mlps = [m for m in mlps if isinstance(m, Bf16Mlp)]
        mlps = [m for m in mlps if hasattr(m, "act_fn") and not isinstance(m, Bf16Mlp)]
        if self.precision == "bf16" or direct:
            mlps = []  # a plain MLP of a direct-force model keeps the canonical chain
        if self.precision == "fp32":
            bf16_mlps = []
        if self.precision == "bf16" and not bf16_mlps:
            raise FusedSwigluRefused(
                "FusedSwiglu(precision='bf16'): the model has no bf16-backbone MLP (apply the Bf16Backbone route first)"
            )
        if not mlps and not bf16_mlps:
            if direct:
                return "FusedSwiglu: model with direct-force heads and no bf16-backbone MLP, left on the canonical chain"
            return "FusedSwiglu: no gated MLP in the model, nothing changed"
        try:
            device = next(model.parameters()).device
        except StopIteration:
            return "FusedSwiglu: model without parameters, nothing changed"
        if device.type != "cuda":
            return f"FusedSwiglu: device {device} is not CUDA, left on the canonical chain"
        ops = {dt: op for dt, op in _OPS.items() if registry.kernel_usable(op, device)}
        if not ops:
            if self.mode == "kernel":
                raise RuntimeError(
                    f"FusedSwiglu(mode='kernel'): neither {_BF16} nor {_FP32} loads on {device}"
                )
            return f"FusedSwiglu: kernels {_BF16} / {_FP32} unavailable on {device}, left on the canonical chain"
        if bf16_mlps and _BF16 not in ops.values():
            if self.mode == "kernel" or self.precision == "bf16":
                raise RuntimeError(
                    f"FusedSwiglu(mode='{self.mode}'): {_BF16} does not load on {device}"
                )
            bf16_mlps = []
        for m in mlps:
            original = getattr(m, "_swiglu_original_act_fn", None) or m.act_fn
            m._swiglu_original_act_fn = original
            m.forward = _fused_forward(m, original, self.mode, ops)
        hook = partial(_bf16_activation, mode=self.mode)
        for m in bf16_mlps:
            m.fused_swiglu = hook
        names = " / ".join(ops.values())
        kinds = f"{len(mlps)} plain" if mlps else ""
        if bf16_mlps:
            kinds += (", " if kinds else "") + f"{len(bf16_mlps)} bf16-backbone"
        return (
            f"FusedSwiglu({self.mode}): {len(mlps) + len(bf16_mlps)} MLP activations ({kinds}) on {names} in training "
            "(bf16 / fp32 [gate | up], I a multiple of 128 up to 16384); other calls on the canonical chain"
        )
