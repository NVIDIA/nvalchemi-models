# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run a frozen gated feed-forward block with two FP16x3 GEMMs.

- The input GEMM computes ``[v | g] = x @ W_in.T + b_in`` and writes
  ``h = v * f(g)`` directly. The gate is ``"sigmoid"``, ``"silu"``, or
  ``"gelu_tanh"``. The output GEMM computes ``h @ W_out.T + b_out`` and
  can add a residual and write after prefix rows in the same buffer.
- When the input needs a gradient, forward saves two FP32 values per hidden
  element (``8 * d_ff`` bytes per row). Sigmoid saves ``(h, sigmoid(g))``.
  SiLU and tanh GELU save ``(f(g), v * f'(g))``.
- Backward applies the gate derivative to ``dh = dy @ W_out`` in that GEMM's
  output step, then computes ``dx = [dv | dg] @ W_in``. Only first-order
  gradients are supported for the input and any residual or prefix.
- Packing pairs the value and gate rows in the target backend's order.
  SM90 uses WGMMA. SM80 and opt-in SM120 use ``mma.sync``.
"""

from __future__ import annotations

__all__ = (
    "FP16x3GatedFeedForward",
    "fp16x3_swiglu_unsupported_reason",
)

import copy
from collections.abc import Callable
from functools import lru_cache
from typing import Any

import torch
from torch import nn

from nvalchemi_models._kernels.fastf32.fp16x3 import _backends
from nvalchemi_models._kernels.fastf32.fp16x3._backends import (
    GatedKernels,
    GemmBackendSpec,
    backend_for,
    fp16x3_unsupported_reason,
)
from nvalchemi_models._kernels.fastf32.fp16x3.linear import (
    _check_extras,
    extras_grad,
    gemm_with_prefix,
)
from nvalchemi_models._kernels.fastf32.fp16x3.packed_weights import pack_fp16x3_weights
from nvalchemi_models._kernels.fastf32.validation import (
    ParameterBinding,
    is_compiler_visible_tracing,
    packed_parameter_guard_inputs,
    register_guarded_packed_op,
    register_packed_parameter_guards,
)

_LIB = "nvalchemi_models"
_D_MODEL_MULTIPLE = 32


def fp16x3_swiglu_unsupported_reason(
    d_model: int, d_ff: int, device: torch.device | None = None
) -> str | None:
    """Check whether the gated FP16x3 path supports the given widths and device.

    Parameters
    ----------
    d_model : int
        Width of the input and output features.
    d_ff : int
        Hidden width after applying the gate.
    device : torch.device or None, optional
        CUDA device to check. Defaults to the current CUDA device.

    Returns
    -------
    str or None
        Reason the gated path is unavailable, or ``None`` when it is available.
    """
    reason = fp16x3_unsupported_reason(device)
    if reason is not None:
        return reason
    backend = backend_for(device)
    if backend.gated is None:
        return f"{backend.name} has no FP16x3 gated (SwiGLU) output operations"
    if d_model % _D_MODEL_MULTIPLE:
        return f"d_model={d_model} is not a multiple of {_D_MODEL_MULTIPLE}"
    block = _loaded(backend)[1].block  # whole hidden blocks per GEMM tile
    if d_ff % block:
        return f"d_ff={d_ff} is not a multiple of {block}"
    return None


def _activation(name: str):
    from nvalchemi_models._kernels.fastf32.common.gated import gate_activation

    return gate_activation(name)


@lru_cache(maxsize=None)
def _capability(index: int) -> tuple[int, int]:
    major, minor = torch.cuda.get_device_capability(index)
    return major, minor


@lru_cache(maxsize=None)
def _loaded(backend: GemmBackendSpec) -> tuple[Callable[..., torch.Tensor], GatedKernels]:
    return backend.load(), backend.load_gated()


def _kernels(
    device: torch.device, backend: str
) -> tuple[Callable[..., torch.Tensor], GatedKernels]:
    """The GEMM and gated kernels of the device's backend, which must be ``backend``.

    Fails cleanly if a prepared block was moved to another architecture (mixed nodes).
    """
    index = device.index if device.index is not None else torch.cuda.current_device()
    capability = _capability(index)
    found = _backends.BACKENDS.get(capability)
    if found is None or found.name != backend or found.gated is None:
        major, minor = capability
        raise RuntimeError(
            f"FP16x3GatedFeedForward was prepared for {backend}, but the input is on "
            f"sm{major}{minor}; prepare the model on the target GPU"
        )
    return _loaded(found)


def _run_fp16x3_swiglu_ffn(
    x: torch.Tensor,
    w1_hi: torch.Tensor,
    w1_lo: torch.Tensor,
    w1_inv: torch.Tensor,
    b1: torch.Tensor | None,
    w2_hi: torch.Tensor,
    w2_lo: torch.Tensor,
    w2_inv: torch.Tensor,
    b2: torch.Tensor | None,
    w2t_hi: torch.Tensor,
    w2t_lo: torch.Tensor,
    w2t_inv: torch.Tensor,
    w1t_hi: torch.Tensor,
    w1t_lo: torch.Tensor,
    w1t_inv: torch.Tensor,
    save: bool,
    activation: str,
    backend: str,
    residual: torch.Tensor | None = None,
    prefix: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run the gated feed-forward projections and optionally save activations.

    Parameters
    ----------
    x : torch.Tensor
        FP32 input of shape ``(M, d_model)``.
    w1_hi, w1_lo : torch.Tensor
        FP16 parts of ``W_in`` in the backend's row order, each of shape ``(2 * d_ff,
        d_model)``.
    w1_inv : torch.Tensor
        FP32 inverse scales for the permuted ``W_in`` rows.
    b1 : torch.Tensor or None
        Input projection bias in the same row order as the packed ``W_in``.
    w2_hi, w2_lo : torch.Tensor
        FP16 parts of ``W_out``, each of shape ``(d_model, d_ff)``.
    w2_inv : torch.Tensor
        FP32 inverse scales for the ``W_out`` rows.
    b2 : torch.Tensor or None
        Output projection bias of shape ``(d_model,)``.
    w2t_hi, w2t_lo : torch.Tensor
        FP16 parts of ``W_out.T``, each of shape ``(d_ff, d_model)``. Saved for backward.
    w2t_inv : torch.Tensor
        FP32 inverse scales for the ``d_ff`` hidden features. Saved for backward.
    w1t_hi, w1t_lo : torch.Tensor
        FP16 parts of ``W_in.T`` in the original projection order, each of shape ``(d_model, 2 *
        d_ff)``. Saved for backward.
    w1t_inv : torch.Tensor
        FP32 inverse scales for the ``d_model`` input features. Saved for backward.
    save : bool
        Whether to return the activation tensors needed for the input gradient.
    activation : str
        Gate activation name. Supported names include ``"sigmoid"``, ``"silu"``, and
        ``"gelu_tanh"``.
    backend : str
        Name of the backend used to prepare the packed weights.
    residual : torch.Tensor or None, optional
        Term of shape ``(M, d_model)`` added to the output projection.
    prefix : torch.Tensor or None, optional
        Rows of shape ``(P, d_model)`` placed before the projected output.

    Returns
    -------
    y : torch.Tensor
        Projected output, including any bias and residual, preceded by any prefix rows.
    saved0, saved1 : torch.Tensor
        Activation tensors of shape ``(M, d_ff)`` when needed and requested. Unused entries are
        empty tensors.
    """
    _check_extras(x, w2_hi.shape[0], residual, prefix)
    gemm, gated = _kernels(x.device, backend)
    h, saved = gated.forward(x, w1_hi, w1_lo, w1_inv, b1, save, activation)
    y = gemm_with_prefix(gemm, h, (w2_hi, w2_lo, w2_inv), b2, residual, prefix)
    # Distinct placeholders: custom-op outputs may not alias each other.
    saved += tuple(x.new_empty(0) for _ in range(2 - len(saved)))
    return y, saved[0], saved[1]


fp16x3_swiglu_ffn = torch.library.custom_op(
    f"{_LIB}::fp16x3_swiglu_ffn", _run_fp16x3_swiglu_ffn, mutates_args=()
)


@fp16x3_swiglu_ffn.register_fake
def _fake_fp16x3_swiglu_ffn(
    x,
    w1_hi,
    w1_lo,
    w1_inv,
    b1,
    w2_hi,
    w2_lo,
    w2_inv,
    b2,
    w2t_hi,
    w2t_lo,
    w2t_inv,
    w1t_hi,
    w1t_lo,
    w1t_inv,
    save,
    activation,
    backend,
    residual=None,
    prefix=None,
):
    lead = 0 if prefix is None else prefix.shape[0]
    y = x.new_empty((lead + x.shape[0], w2_hi.shape[0]))
    num_saved = _activation(activation).num_saved if save else 0
    hidden = (x.shape[0], w2_hi.shape[1])
    saved = [x.new_empty(hidden if k < num_saved else 0) for k in range(2)]
    return y, saved[0], saved[1]


@torch.library.custom_op(f"{_LIB}::fp16x3_swiglu_ffn_backward", mutates_args=())
def fp16x3_swiglu_ffn_backward(
    dy: torch.Tensor,
    saved0: torch.Tensor,
    saved1: torch.Tensor,
    w2t_hi: torch.Tensor,
    w2t_lo: torch.Tensor,
    w2t_inv: torch.Tensor,
    w1t_hi: torch.Tensor,
    w1t_lo: torch.Tensor,
    w1t_inv: torch.Tensor,
    activation: str,
    backend: str,
) -> torch.Tensor:
    """Compute the gated feed-forward block's input gradient.

    Parameters
    ----------
    dy : torch.Tensor
        Output gradient of shape ``(M, d_model)`` for the projected rows.
    saved0, saved1 : torch.Tensor
        Activation tensors returned by the forward operation.
    w2t_hi, w2t_lo : torch.Tensor
        FP16 parts of ``W_out.T``, each of shape ``(d_ff, d_model)``.
    w2t_inv : torch.Tensor
        FP32 inverse scales for the ``d_ff`` hidden features.
    w1t_hi, w1t_lo : torch.Tensor
        FP16 parts of ``W_in.T`` in the original projection order, each of shape ``(d_model, 2 *
        d_ff)``.
    w1t_inv : torch.Tensor
        FP32 inverse scales for the ``d_model`` input features.
    activation : str
        Gate activation name. Supported names include ``"sigmoid"``, ``"silu"``, and
        ``"gelu_tanh"``.
    backend : str
        Name of the backend used to prepare the packed weights.

    Returns
    -------
    torch.Tensor
        Input gradient of shape ``(M, d_model)``.
    """
    gemm, gated = _kernels(dy.device, backend)
    saved = (saved0, saved1)[: _activation(activation).num_saved]
    d_hidden = gated.grad(dy, w2t_hi, w2t_lo, w2t_inv, saved, activation)
    return gemm(d_hidden, w1t_hi, w1t_lo, w1t_inv)


@fp16x3_swiglu_ffn_backward.register_fake
def _fake_fp16x3_swiglu_ffn_backward(
    dy, saved0, saved1, w2t_hi, w2t_lo, w2t_inv, w1t_hi, w1t_lo, w1t_inv, activation, backend
):
    return dy.new_empty((dy.shape[0], w1t_hi.shape[0]))


def _setup_context(ctx, inputs, output) -> None:
    _, saved0, saved1 = output
    ctx.mark_non_differentiable(saved0, saved1)
    ctx.set_materialize_grads(False)
    ctx.saved, ctx.activation, ctx.backend = inputs[15:18]
    prefix = inputs[19] if len(inputs) > 19 else None
    ctx.prefix_rows = None if prefix is None else prefix.shape[0]
    ctx.save_for_backward(saved0, saved1, *inputs[9:15])


def _backward(ctx, dy, _dsaved0, _dsaved1, *, needs_input_grad=None):
    if needs_input_grad is None:
        needs_input_grad = ctx.needs_input_grad
    if any(needs_input_grad[1:18]):
        raise RuntimeError(
            "FP16x3GatedFeedForward is inference-only; weight and bias gradients are unsupported"
        )
    grad_x = grad_residual = grad_prefix = None
    if dy is not None:
        rows, grad_residual, grad_prefix = extras_grad(ctx, dy, 18, needs_input_grad)
    if dy is not None and needs_input_grad[0]:
        if not ctx.saved:
            raise RuntimeError("fp16x3_swiglu_ffn ran with save=False; no input gradient")
        saved0, saved1, *planes = ctx.saved_tensors
        grad_x = torch.ops.nvalchemi_models.fp16x3_swiglu_ffn_backward(
            rows.contiguous(), saved0, saved1, *planes, ctx.activation, ctx.backend
        )
    grads = (grad_x,) + (None,) * 17 + (grad_residual, grad_prefix)
    return grads[: len(needs_input_grad)]


fp16x3_swiglu_ffn.register_autograd(_backward, setup_context=_setup_context)
register_guarded_packed_op(
    f"{_LIB}::fp16x3_swiglu_ffn_guarded",
    _run_fp16x3_swiglu_ffn,
    _fake_fp16x3_swiglu_ffn,
    _setup_context,
    _backward,
    rebuild="rebuild it with from_linears()",
)


class FP16x3GatedFeedForward(nn.Module):
    """Frozen gated feed-forward block on FP16x3 GEMMs with gated output operations.

    ``y = (v * f(g)) @ W_out.T + b_out`` with ``[v | g] = x @ W_in.T + b_in``
    and the gate ``activation`` ``f`` (``"sigmoid"``, ``"silu"`` or
    ``"gelu_tanh"``). Build with :meth:`from_linears`. The source
    ``w_in``/``w_out`` ``nn.Linear`` modules are kept as frozen children, so
    state-dict keys are unchanged; the packed planes are non-persistent
    buffers, in the row order of the backend of ``w_in``'s device. Without
    grad (``torch.no_grad`` or an input that does not require grad) the
    forward saves nothing. Rebuild after changing the source parameters and
    recapture any CUDA Graph that uses the block.

    Parameters
    ----------
    w_in : torch.nn.Linear
        Frozen FP32 CUDA layer mapping ``d_model`` to ``2 * d_ff`` with value rows followed by
        gate rows.
    w_out : torch.nn.Linear
        Frozen FP32 CUDA layer mapping ``d_ff`` back to ``d_model``.
    activation : str, optional
        Gate activation name. Supported names include ``"sigmoid"``, ``"silu"``, and
        ``"gelu_tanh"``.
    """

    def __init__(self, w_in: nn.Linear, w_out: nn.Linear, activation: str = "sigmoid") -> None:
        super().__init__()
        self.w_in = w_in
        self.w_out = w_out
        self.d_model = w_out.out_features
        self.d_ff = w_out.in_features
        self.activation = _activation(activation).name
        weight_in = w_in.weight.detach()
        backend = backend_for(weight_in.device)
        #: Name of the backend the planes are packed for.
        self.backend_name = backend.name
        perm = _loaded(backend)[1].row_permutation(self.d_ff, weight_in.device)
        packed = {
            "w1": pack_fp16x3_weights(weight_in[perm]),
            "w2": pack_fp16x3_weights(w_out.weight.detach()),
            "w2t": pack_fp16x3_weights(w_out.weight.detach().t()),
            "w1t": pack_fp16x3_weights(weight_in.t()),
        }
        for prefix, planes in packed.items():
            for suffix, tensor in zip(("hi", "lo", "inv"), planes, strict=True):
                self.register_buffer(f"{prefix}_{suffix}", tensor, persistent=False)
        b1 = None if w_in.bias is None else w_in.bias.detach()[perm].contiguous()
        self.register_buffer("b1", b1, persistent=False)
        self._record_parameter_bindings()
        self.training = False  # inference only

    @classmethod
    def from_linears(
        cls, w_in: nn.Module, w_out: nn.Module, activation: str = "sigmoid"
    ) -> FP16x3GatedFeedForward:
        """Wrap frozen, eval-mode FP32 CUDA projections in a gated FP16x3 block.

        Parameters
        ----------
        w_in : torch.nn.Linear
            Frozen FP32 CUDA layer mapping ``d_model`` to ``2 * d_ff`` with value rows followed
            by gate rows.
        w_out : torch.nn.Linear
            Frozen FP32 CUDA layer mapping ``d_ff`` back to ``d_model``.
        activation : str, optional
            Gate activation name. Supported names include ``"sigmoid"``, ``"silu"``, and
            ``"gelu_tanh"``.

        Returns
        -------
        FP16x3GatedFeedForward
            Packed module for the source layers' device backend.
        """
        _activation(activation)
        if type(w_in) is not nn.Linear or type(w_out) is not nn.Linear:
            raise TypeError("w_in/w_out must be exactly nn.Linear")
        if w_in.training or w_out.training:
            raise RuntimeError("source w_in/w_out must be in eval mode")
        params = [p for p in (w_in.weight, w_in.bias, w_out.weight, w_out.bias) if p is not None]
        if any(p.requires_grad for p in params):
            raise RuntimeError("source parameters must be frozen (requires_grad=False)")
        if any(p.dtype != torch.float32 or p.device.type != "cuda" for p in params):
            raise TypeError("source parameters must be float32 on CUDA")
        if not all(torch.isfinite(w).all() for w in (w_in.weight, w_out.weight)):
            raise ValueError("FP16x3 needs finite weights")
        d_model, d_ff = w_out.out_features, w_out.in_features
        if w_in.in_features != d_model or w_in.out_features != 2 * d_ff:
            raise ValueError("w_in must map d_model -> 2 * d_ff")
        reason = fp16x3_swiglu_unsupported_reason(d_model, d_ff, w_in.weight.device)
        if reason is not None:
            raise RuntimeError(reason)
        return cls(w_in, w_out, activation)

    def _source_parameters(self) -> list[torch.Tensor]:
        return [
            parameter
            for parameter in (self.w_in.weight, self.w_in.bias, self.w_out.weight, self.w_out.bias)
            if parameter is not None
        ]

    def _record_parameter_bindings(self) -> None:
        self._parameter_bindings = tuple(
            ParameterBinding.capture(layer.weight, layer.bias) for layer in (self.w_in, self.w_out)
        )
        self._guard_identities = register_packed_parameter_guards(self, self._source_parameters())

    def _check_parameter_bindings(self) -> None:
        for binding, layer in zip(self._parameter_bindings, (self.w_in, self.w_out), strict=True):
            binding.check_tensors(
                layer.weight,
                layer.bias,
                adapter_name=type(self).__name__,
                rebuild="rebuild it with from_linears()",
            )

    def _prepared_parameter_sources(self) -> list[torch.Tensor]:
        self._check_parameter_bindings()
        return self._source_parameters()

    def _parameter_guards(self) -> tuple[list[torch.Tensor], list[int] | None]:
        if not is_compiler_visible_tracing():
            self._check_parameter_bindings()
            return [], None
        return packed_parameter_guard_inputs(
            self, self._source_parameters(), self._guard_identities
        )

    def __deepcopy__(self, memo: dict[int, Any]) -> FP16x3GatedFeedForward:
        """Rebind both source projections after copying the packed block."""
        self._check_parameter_bindings()
        clone = type(self).__new__(type(self))
        memo[id(self)] = clone
        for key, value in self.__dict__.items():
            clone.__dict__[key] = copy.deepcopy(value, memo)
        clone._record_parameter_bindings()
        return clone

    @property
    def backend(self) -> str:
        """Return the packed backend name and gate activation label."""
        return f"{self.backend_name}_gated_{self.activation}"

    def train(self, mode: bool = True) -> FP16x3GatedFeedForward:
        """Keep the frozen feed-forward block in evaluation mode.

        Parameters
        ----------
        mode : bool, optional
            Pass ``False`` to set evaluation mode. ``True`` raises ``RuntimeError``.

        Returns
        -------
        FP16x3GatedFeedForward
            This module in evaluation mode.
        """
        if mode:
            raise RuntimeError(f"{type(self).__name__} is inference-only")
        return super().train(False)

    #: :meth:`forward` takes ``residual`` and ``prefix``.
    supports_fused_output = True

    def forward(
        self,
        features: torch.Tensor,
        residual: torch.Tensor | None = None,
        *,
        prefix: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Apply the gated feed-forward block along the last axis.

        Parameters
        ----------
        features : torch.Tensor
            Input of shape ``(..., d_model)``.
        residual : torch.Tensor or None, optional
            Term with the projected output shape, added before any prefix rows.
        prefix : torch.Tensor or None, optional
            Rows of shape ``(P, d_model)`` to prepend. Requires 2-D input.

        Returns
        -------
        torch.Tensor
            Result of ``(v * f(g)) @ W_out.T`` with any bias and residual, preceded by any
            prefix rows.
        """
        guards = self._parameter_guards()
        shape = features.shape
        x = features.reshape(-1, self.d_model).contiguous()
        save = torch.is_grad_enabled() and x.requires_grad
        extras = ()
        if residual is not None or prefix is not None:
            if prefix is not None and len(shape) != 2:
                raise ValueError("prefix needs 2-D features")
            if residual is not None:
                residual = residual.reshape(-1, self.d_model)
            extras = (residual, prefix)
        args = (
            x,
            self.w1_hi,
            self.w1_lo,
            self.w1_inv,
            self.b1,
            self.w2_hi,
            self.w2_lo,
            self.w2_inv,
            self.w_out.bias,
            self.w2t_hi,
            self.w2t_lo,
            self.w2t_inv,
            self.w1t_hi,
            self.w1t_lo,
            self.w1t_inv,
            save,
            self.activation,
            self.backend_name,
        )
        if guards[0]:
            y, _, _ = torch.ops.nvalchemi_models.fp16x3_swiglu_ffn_guarded(*guards, *args, *extras)
        else:
            y, _, _ = torch.ops.nvalchemi_models.fp16x3_swiglu_ffn(*args, *extras)
        if prefix is not None:
            return y
        return y.reshape(*shape[:-1], self.d_model)

    def extra_repr(self) -> str:
        """Return the feature widths, gate activation, and backend for the module representation."""
        return (
            f"d_model={self.d_model}, d_ff={self.d_ff}, activation={self.activation!r}, "
            f"FP16x3 gated output operations ({self.backend_name})"
        )
