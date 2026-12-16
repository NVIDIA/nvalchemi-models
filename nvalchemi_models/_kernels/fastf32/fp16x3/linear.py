# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run a frozen ``nn.Linear`` on the device's FP16x3 GEMM backend.

- Pack ``W`` for the forward pass and ``W.T`` for the input gradient once
  at construction. The packed weights work across backends. Each kernel splits
  activations and gradients as it runs.
- Support first-order input gradients for inference workloads such as forces.
  Custom ops with fake implementations support ``torch.compile(fullgraph=True)``
  with a dynamic row count.
- Add a residual in the GEMM and write the result after optional prefix rows
  in the same output buffer. Their gradients come from the output gradient.
- Scatter to caller-specified rows and add residuals in output order. Each
  output row is written once. Backward computes ``grad @ W`` and gathers the
  mapped rows for the input gradient.
"""

from __future__ import annotations

__all__ = ("FP16x3Linear", "fp16x3_unsupported_reason")

import copy
from collections.abc import Callable
from typing import Any

import torch
from torch import nn

from nvalchemi_models._kernels.fastf32.fp16x3._backends import (
    backend_for,
    fp16x3_unsupported_reason,
    gemm_fp16x3,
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
_WIDTH_MULTIPLE = 32


def _gemm(
    a: torch.Tensor,
    hi: torch.Tensor,
    lo: torch.Tensor,
    inv: torch.Tensor,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    return gemm_fp16x3(a, hi, lo, inv, bias)


def gemm_with_prefix(
    gemm: Callable[..., torch.Tensor],
    a: torch.Tensor,
    planes: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    bias: torch.Tensor | None,
    residual: torch.Tensor | None,
    prefix: torch.Tensor | None,
) -> torch.Tensor:
    """Compute the GEMM and write its result after any prefix rows.

    Parameters
    ----------
    gemm : callable
        Kernel with the :func:`~._backends.gemm_fp16x3` contract.
    a : torch.Tensor
        FP32 input of shape ``(M, K)``.
    planes : tuple of torch.Tensor
        Packed high and low parts of ``B.T`` of shape ``(N, K)`` and inverse scales of shape
        ``(N,)``.
    bias : torch.Tensor or None
        Optional output bias of shape ``(N,)``.
    residual : torch.Tensor or None
        Term added to the projected rows. It has shape ``(M, N)``.
    prefix : torch.Tensor or None
        Rows of shape ``(P, N)`` placed before the projected rows in the result.

    Returns
    -------
    torch.Tensor
        The projected rows, preceded by the prefix rows when supplied.
    """
    if residual is not None:
        residual = residual.contiguous()
    if prefix is None:
        if residual is None:
            return gemm(a, *planes, bias)
        return gemm(a, *planes, bias, residual=residual)
    lead = prefix.shape[0]
    out = a.new_empty((lead + a.shape[0], planes[0].shape[0]))
    out[:lead].copy_(prefix)
    gemm(a, *planes, bias, residual=residual, out=out[lead:])
    return out


def _check_extras(
    x: torch.Tensor, n: int, residual: torch.Tensor | None, prefix: torch.Tensor | None
) -> None:
    if residual is not None and residual.shape != (x.shape[0], n):
        raise ValueError(f"residual must be [{x.shape[0]}, {n}], got {tuple(residual.shape)}")
    if prefix is not None and (prefix.dim() != 2 or prefix.shape[1] != n):
        raise ValueError(f"prefix must be [P, {n}], got {tuple(prefix.shape)}")


def extras_grad(
    ctx, grad: torch.Tensor, residual_index: int, needs_input_grad: tuple[bool, ...]
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """Split the output gradient into the GEMM rows and the optional input gradients.

    Parameters
    ----------
    ctx : torch.autograd.function.FunctionCtx
        Autograd context with ``prefix_rows``.
    grad : torch.Tensor
        Gradient of the full output, including prefix rows when present.
    residual_index : int
        Position of the residual in the input arguments. The prefix follows it.
    needs_input_grad : tuple of bool
        Whether each numerical argument requires a gradient.

    Returns
    -------
    gemm_grad : torch.Tensor
        Gradient for the GEMM output rows.
    residual_grad, prefix_grad : torch.Tensor or None
        Gradients for the residual and prefix when requested.
    """
    needs = needs_input_grad + (False, False)
    lead = ctx.prefix_rows
    if lead is None:
        rows, grad_prefix = grad, None
    else:
        rows = grad[lead:]
        grad_prefix = grad[:lead] if needs[residual_index + 1] else None
    grad_residual = rows if needs[residual_index] else None
    return rows, grad_residual, grad_prefix


@torch.library.custom_op(f"{_LIB}::fp16x3_mm", mutates_args=())
def fp16x3_mm(
    a: torch.Tensor, hi: torch.Tensor, lo: torch.Tensor, inv: torch.Tensor
) -> torch.Tensor:
    """Multiply ``a @ B`` using packed FP16x3 weights.

    Parameters
    ----------
    a : torch.Tensor
        FP32 input of shape ``(M, K)``.
    hi, lo : torch.Tensor
        FP16 high and low parts packed from ``B.T``, each of shape ``(N, K)``.
    inv : torch.Tensor
        FP32 inverse weight scales of shape ``(N,)``.

    Returns
    -------
    torch.Tensor
        FP32 product of shape ``(M, N)``.
    """
    return _gemm(a, hi, lo, inv)


@fp16x3_mm.register_fake
def _fake_fp16x3_mm(
    a: torch.Tensor, hi: torch.Tensor, lo: torch.Tensor, inv: torch.Tensor
) -> torch.Tensor:
    return a.new_empty((a.shape[0], hi.shape[0]))


def _run_fp16x3_linear(
    x: torch.Tensor,
    w_hi: torch.Tensor,
    w_lo: torch.Tensor,
    w_inv: torch.Tensor,
    wt_hi: torch.Tensor,
    wt_lo: torch.Tensor,
    wt_inv: torch.Tensor,
    bias: torch.Tensor | None = None,
    residual: torch.Tensor | None = None,
    prefix: torch.Tensor | None = None,
) -> torch.Tensor:
    """Apply the frozen projection ``x @ W.T`` and any optional output terms.

    Parameters
    ----------
    x : torch.Tensor
        FP32 activations of shape ``(M, K)``.
    w_hi, w_lo : torch.Tensor
        FP16 high and low parts packed from ``W``, each of shape ``(N, K)``.
    w_inv : torch.Tensor
        FP32 inverse scale for each of the ``N`` output columns.
    wt_hi, wt_lo : torch.Tensor
        FP16 high and low parts packed from ``W.T`` for the input gradient, each of shape ``(K,
        N)``.
    wt_inv : torch.Tensor
        FP32 inverse scale for each of the ``K`` input features.
    bias : torch.Tensor or None, optional
        Output bias of shape ``(N,)``.
    residual : torch.Tensor or None, optional
        Term added to the projected rows. It has shape ``(M, N)``.
    prefix : torch.Tensor or None, optional
        Rows of shape ``(P, N)`` placed before the projected rows in the result.

    Returns
    -------
    torch.Tensor
        Projected rows including bias and residual when supplied, preceded by any prefix rows.
    """
    _check_extras(x, w_hi.shape[0], residual, prefix)
    return gemm_with_prefix(gemm_fp16x3, x, (w_hi, w_lo, w_inv), bias, residual, prefix)


fp16x3_linear = torch.library.custom_op(
    f"{_LIB}::fp16x3_linear", _run_fp16x3_linear, mutates_args=()
)


@fp16x3_linear.register_fake
def _fake_fp16x3_linear(
    x, w_hi, w_lo, w_inv, wt_hi, wt_lo, wt_inv, bias=None, residual=None, prefix=None
):
    lead = 0 if prefix is None else prefix.shape[0]
    return x.new_empty((lead + x.shape[0], w_hi.shape[0]))


def _setup_context(ctx, inputs, output) -> None:
    prefix = inputs[9] if len(inputs) > 9 else None
    ctx.prefix_rows = None if prefix is None else prefix.shape[0]
    ctx.save_for_backward(*inputs[4:7])


def _backward(ctx, grad: torch.Tensor, *, needs_input_grad=None):
    if needs_input_grad is None:
        needs_input_grad = ctx.needs_input_grad
    wt_hi, wt_lo, wt_inv = ctx.saved_tensors
    if any(needs_input_grad[1:8]):
        raise RuntimeError(
            "FP16x3Linear is inference-only; weight and bias gradients are unsupported"
        )
    rows, grad_residual, grad_prefix = extras_grad(ctx, grad, 8, needs_input_grad)
    grad_x = None
    if needs_input_grad[0]:
        # dL/dx = grad @ W: the packed W.T planes have one row per input feature.
        grad_x = torch.ops.nvalchemi_models.fp16x3_mm(rows.contiguous(), wt_hi, wt_lo, wt_inv)
    grads = (grad_x,) + (None,) * 7 + (grad_residual, grad_prefix)
    return grads[: len(needs_input_grad)]


fp16x3_linear.register_autograd(_backward, setup_context=_setup_context)
register_guarded_packed_op(
    f"{_LIB}::fp16x3_linear_guarded",
    _run_fp16x3_linear,
    _fake_fp16x3_linear,
    _setup_context,
    _backward,
    rebuild="rebuild it with from_linear()",
)


def _run_fp16x3_linear_scatter(
    x: torch.Tensor,
    w_hi: torch.Tensor,
    w_lo: torch.Tensor,
    w_inv: torch.Tensor,
    wt_hi: torch.Tensor,
    wt_lo: torch.Tensor,
    wt_inv: torch.Tensor,
    bias: torch.Tensor | None,
    rows: torch.Tensor,
    residuals: list[torch.Tensor],
    num_rows: int,
) -> torch.Tensor:
    """Apply the frozen projection and scatter its rows into the destination.

    Parameters
    ----------
    x : torch.Tensor
        FP32 activations of shape ``(M, K)``.
    w_hi, w_lo : torch.Tensor
        FP16 high and low parts packed from ``W``, each of shape ``(N, K)``.
    w_inv : torch.Tensor
        FP32 inverse scale for each of the ``N`` output columns.
    wt_hi, wt_lo : torch.Tensor
        FP16 high and low parts packed from ``W.T`` for the input gradient, each of shape ``(K,
        N)``.
    wt_inv : torch.Tensor
        FP32 inverse scale for each of the ``K`` input features.
    bias : torch.Tensor or None
        Optional output bias of shape ``(N,)``.
    rows : torch.Tensor
        Int32 destination indices of shape ``(M,)``. Assign each destination row exactly once.
        Negative entries drop input rows.
    residuals : list of torch.Tensor
        Terms of shape ``(num_rows, N)`` to add in destination order.
    num_rows : int
        Number of rows in the destination.

    Returns
    -------
    torch.Tensor
        Projected rows with the optional bias and residuals, of shape ``(num_rows, N)``.
    """
    out = x.new_empty((num_rows, w_hi.shape[0]))
    return gemm_fp16x3(x, w_hi, w_lo, w_inv, bias, residual=tuple(residuals), out=out, rows=rows)


fp16x3_linear_scatter = torch.library.custom_op(
    f"{_LIB}::fp16x3_linear_scatter", _run_fp16x3_linear_scatter, mutates_args=()
)


@fp16x3_linear_scatter.register_fake
def _fake_fp16x3_linear_scatter(
    x, w_hi, w_lo, w_inv, wt_hi, wt_lo, wt_inv, bias, rows, residuals, num_rows
):
    return x.new_empty((num_rows, w_hi.shape[0]))


def _scatter_setup_context(ctx, inputs, output) -> None:
    ctx.save_for_backward(*inputs[4:7], inputs[8])
    ctx.num_residuals = len(inputs[9])


def gathered_rows(source: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
    """Gather rows from a matrix and fill negative indices with zeros.

    Parameters
    ----------
    source : torch.Tensor
        Source matrix to index along its first axis.
    rows : torch.Tensor
        One-dimensional integer indices. Negative entries select a zero row.

    Returns
    -------
    torch.Tensor
        Gathered matrix with one row per index.
    """
    if source.shape[0] == 0:
        return source.new_zeros((rows.shape[0], source.shape[1]))
    valid = (rows >= 0).unsqueeze(-1)
    gathered = source.index_select(0, rows.clamp_min(0))
    return torch.where(valid, gathered, torch.zeros((), dtype=source.dtype, device=source.device))


def _scatter_backward(ctx, grad: torch.Tensor, *, needs_input_grad=None):
    if needs_input_grad is None:
        needs_input_grad = ctx.needs_input_grad
    wt_hi, wt_lo, wt_inv, rows = ctx.saved_tensors
    if any(needs_input_grad[1:8]):
        raise RuntimeError(
            "FP16x3Linear is inference-only; weight and bias gradients are unsupported"
        )
    grad_x = None
    if needs_input_grad[0]:
        # Row m of grad[rows] @ W is row rows[m] of grad @ W, so the GEMM runs in
        # output order and the gather fuses into the consumer of grad_x.
        product = torch.ops.nvalchemi_models.fp16x3_mm(grad.contiguous(), wt_hi, wt_lo, wt_inv)
        grad_x = gathered_rows(product, rows)
    # Each output row holds one row of every residual.
    grad_residuals = [grad] * ctx.num_residuals if needs_input_grad[9] else None
    return (grad_x,) + (None,) * 8 + (grad_residuals, None)


fp16x3_linear_scatter.register_autograd(_scatter_backward, setup_context=_scatter_setup_context)
register_guarded_packed_op(
    f"{_LIB}::fp16x3_linear_scatter_guarded",
    _run_fp16x3_linear_scatter,
    _fake_fp16x3_linear_scatter,
    _scatter_setup_context,
    _scatter_backward,
    rebuild="rebuild it with from_linear()",
)


class FP16x3Linear(nn.Module):
    """Frozen ``nn.Linear`` on the FP16x3 GEMM (backend chosen by device capability).

    Build with :meth:`from_linear`. The source ``weight``/``bias`` parameters
    are re-registered as-is, so state-dict keys are unchanged; the packed FP16
    planes are non-persistent buffers. The bias is added in the GEMM
    output_ops. Rebuild after changing the source parameters and recapture any
    CUDA Graph that uses the module.

    Parameters
    ----------
    weight : torch.nn.Parameter
        Frozen FP32 weight of shape ``(out_features, in_features)``.
    bias : torch.nn.Parameter or None
        Frozen bias of shape ``(out_features,)``, if present.
    """

    w_hi: torch.Tensor
    w_lo: torch.Tensor
    w_inv: torch.Tensor
    wt_hi: torch.Tensor
    wt_lo: torch.Tensor
    wt_inv: torch.Tensor

    def __init__(self, weight: nn.Parameter, bias: nn.Parameter | None) -> None:
        super().__init__()
        self.in_features = weight.shape[1]
        self.out_features = weight.shape[0]
        self.weight = weight
        self.bias = bias
        packed = {
            "w": pack_fp16x3_weights(weight.detach()),
            "wt": pack_fp16x3_weights(weight.detach().t()),
        }
        for prefix, planes in packed.items():
            for suffix, tensor in zip(("hi", "lo", "inv"), planes, strict=True):
                self.register_buffer(f"{prefix}_{suffix}", tensor, persistent=False)
        self._record_parameter_bindings()

    def _record_parameter_bindings(self) -> None:
        self._parameter_binding = ParameterBinding.capture(self.weight, self.bias)
        self._guard_identities = register_packed_parameter_guards(self, self._source_parameters())

    def _source_parameters(self) -> list[torch.Tensor]:
        return [self.weight] if self.bias is None else [self.weight, self.bias]

    def _check_parameter_bindings(self) -> None:
        self._parameter_binding.check_tensors(
            self.weight,
            self.bias,
            adapter_name=type(self).__name__,
            rebuild="rebuild it with from_linear()",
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

    def __deepcopy__(self, memo: dict[int, Any]) -> FP16x3Linear:
        """Rebind validation to the copied parameters and packed buffers."""
        self._check_parameter_bindings()
        clone = type(self).__new__(type(self))
        memo[id(self)] = clone
        for key, value in self.__dict__.items():
            clone.__dict__[key] = copy.deepcopy(value, memo)
        clone._record_parameter_bindings()
        return clone

    @classmethod
    def from_linear(cls, module: nn.Linear) -> FP16x3Linear:
        """Wrap a frozen, eval-mode FP32 CUDA ``nn.Linear``; raise with a reason otherwise.

        Parameters
        ----------
        module : torch.nn.Linear
            Frozen, eval-mode FP32 CUDA linear layer with supported feature widths.

        Returns
        -------
        FP16x3Linear
            Wrapper sharing the source parameters and holding packed weights for both passes.
        """
        if type(module) is not nn.Linear:
            raise TypeError("module must be exactly torch.nn.Linear")
        if module.training:
            raise RuntimeError("source nn.Linear must be in eval mode")
        weight = module.weight
        if weight.requires_grad or (module.bias is not None and module.bias.requires_grad):
            raise RuntimeError("source nn.Linear parameters must be frozen")
        if weight.dtype != torch.float32 or weight.device.type != "cuda":
            raise TypeError("source nn.Linear weight must be FP32 on CUDA")
        if module.in_features % _WIDTH_MULTIPLE or module.out_features % _WIDTH_MULTIPLE:
            raise ValueError(
                f"FP16x3 needs in/out features divisible by {_WIDTH_MULTIPLE}, got "
                f"({module.in_features}, {module.out_features})"
            )
        if not torch.isfinite(weight).all():
            raise ValueError("FP16x3 needs a finite weight")
        reason = fp16x3_unsupported_reason(weight.device)
        if reason is not None:
            raise RuntimeError(reason)
        return cls(weight, module.bias)

    @property
    def backend(self) -> str:
        """Return the FP16x3 backend name for the weight's device."""
        return backend_for(self.weight.device).name

    def train(self, mode: bool = True) -> FP16x3Linear:
        """Keep the frozen projection in evaluation mode.

        Parameters
        ----------
        mode : bool, optional
            Pass ``False`` to set evaluation mode. ``True`` raises ``RuntimeError``.

        Returns
        -------
        FP16x3Linear
            This module in evaluation mode.
        """
        if mode:
            raise RuntimeError("FP16x3Linear is inference-only and cannot enter train mode")
        return super().train(False)

    #: The output GEMM supports both residual addition and a prefix.
    supports_fused_output = True

    def _forward_mapped(
        self, x: torch.Tensor, rows: torch.Tensor, residuals: tuple[torch.Tensor, ...]
    ) -> torch.Tensor:
        """Write to caller-planned output rows and add residuals in output order.

        The caller's planner must assign each output row exactly once. Negative
        entries drop input rows. The map contents are trusted to avoid a device
        synchronization on the forward path.
        """
        guards = self._parameter_guards()
        if x.dim() != 2 or x.shape[1] != self.in_features or not residuals:
            raise ValueError(f"mapped output needs [M, {self.in_features}] input and a residual")
        if rows.dtype != torch.int32 or rows.shape != (x.shape[0],):
            raise ValueError(f"rows must be int32 [{x.shape[0]}]")
        num_rows = residuals[0].shape[0]
        for term in residuals:
            if term.shape != (num_rows, self.out_features):
                raise ValueError(
                    f"residuals must be [{num_rows}, {self.out_features}], got {tuple(term.shape)}"
                )
        planes = (self.w_hi, self.w_lo, self.w_inv, self.wt_hi, self.wt_lo, self.wt_inv)
        args = (x.contiguous(), *planes, self.bias, rows, list(residuals), num_rows)
        if guards[0]:
            return torch.ops.nvalchemi_models.fp16x3_linear_scatter_guarded(*guards, *args)
        return torch.ops.nvalchemi_models.fp16x3_linear_scatter(*args)

    def forward(
        self,
        x: torch.Tensor,
        residual: torch.Tensor | None = None,
        *,
        prefix: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Project the last axis and add any optional residual.

        Parameters
        ----------
        x : torch.Tensor
            Input of shape ``(..., in_features)``.
        residual : torch.Tensor or None, optional
            Term with the projected output shape, added before any prefix rows.
        prefix : torch.Tensor or None, optional
            Rows of shape ``(P, out_features)`` to prepend. Requires a 2-D input.

        Returns
        -------
        torch.Tensor
            Result of ``x @ W.T`` with any bias and residual, preceded by any prefix rows.
        """
        guards = self._parameter_guards()
        shape = x.shape
        planes = (self.w_hi, self.w_lo, self.w_inv, self.wt_hi, self.wt_lo, self.wt_inv)
        x = x.reshape(-1, self.in_features).contiguous()
        extras = ()
        if residual is not None or prefix is not None:
            if prefix is not None and len(shape) != 2:
                raise ValueError("prefix needs a 2-D input")
            if residual is not None:
                residual = residual.reshape(-1, self.out_features)
            extras = (residual, prefix)
        if guards[0]:
            y = torch.ops.nvalchemi_models.fp16x3_linear_guarded(
                *guards, x, *planes, self.bias, *extras
            )
        else:
            y = torch.ops.nvalchemi_models.fp16x3_linear(x, *planes, self.bias, *extras)
        return y if prefix is not None else y.reshape(*shape[:-1], self.out_features)

    def extra_repr(self) -> str:
        """Return the feature widths and FP16x3 label for the module representation."""
        return f"in_features={self.in_features}, out_features={self.out_features}, FP16x3"
