# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Replace frozen PET attention layers with optimized CUDA implementations."""

from __future__ import annotations

__all__ = ("FusedPETAttention", "apply_fused_attention")

import copy
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import torch
from torch import nn

from nvalchemi_models._kernels.fastf32.validation import (
    ParameterBinding,
    TensorGuard,
    is_compiler_visible_tracing,
)
from nvalchemi_models.models.pet._kernels.attention._backends import backend_for
from nvalchemi_models.models.pet._kernels.attention._ops import (
    GEMM_SCHEMES,
    attention_unsupported_reason,
    core_math_unsupported_reason,
    prepare_dense_plans,
    release_dense_plans,
    retain_dense_plans,
    slack_rows,
    split_pet_attention,
    split_pet_attention_residual,
)

if TYPE_CHECKING:
    from nvalchemi_models.models.pet._layers import OperationTable
    from nvalchemi_models.models.pet._neighbors import _AttentionLayout


class FusedPETAttention(nn.Module):
    """Run a frozen ``PETAttention`` with separate projection and attention kernels.

    Use :meth:`from_attention` to prepare and configure the module. The two
    linear layers keep their original names so state-dict keys stay the same.
    Copies share the packed weights. Parameter bindings detect replaced or
    modified source weights and biases during eager calls and copying.

    The module targets FP32 accuracy for inference, including first derivatives
    for forces and stress. Training, weight gradients, second derivatives,
    autocast, and moving or casting the prepared module are unsupported.
    """

    def __init__(self) -> None:
        """Require callers to create the module with :meth:`from_attention`."""
        raise TypeError("use FusedPETAttention.from_attention()")

    @classmethod
    def from_attention(
        cls,
        module: nn.Module,
        *,
        save_qkv: bool = True,
        gemm: str | None = None,
        core: str | None = None,
        residual: bool = True,
    ) -> FusedPETAttention:
        """Prepare a fused replacement for a frozen attention layer.

        Parameters
        ----------
        module : nn.Module
            Source ``PETAttention`` in evaluation mode with frozen FP32 CUDA weights.
        save_qkv : bool, optional
            Whether to save the projected queries, keys, and values for backward.
            ``True`` saves them. ``False`` recomputes them during backward and
            saves ``12 * d_model`` bytes per row. Defaults to ``True``.
        gemm : str or None, optional
            Arithmetic for the input and output projections. Options are
            ``"fp32"``, ``"fp16x3"``, and ``"bf16x6"``. Availability depends
            on the source layer's GPU. ``"fp32"`` uses PyTorch's matmul
            precision settings. Defaults to ``None``, which uses the model's GEMM
            setting when fused attention supports it, or the GPU backend's
            projection default when there is no supported model setting.
        core : str or None, optional
            Attention kernel arithmetic. Options are ``"fp32"``
            and ``"bf16x6"``. Core support is independent of ``gemm``. Use
            :func:`core_math_unsupported_reason` to check a mode for the source GPU and head size.
            Defaults to ``None``, which uses that GPU's default attention arithmetic.
        residual : bool, optional
            Whether to add the edge residual inside the output projection.
            ``True`` enables this with FP16x3 projections. ``False`` adds the
            residual separately. Defaults to ``True``.

        Returns
        -------
        FusedPETAttention
            Prepared module in evaluation mode that shares the source projections.
        """
        from nvalchemi_models.models.pet._layers import PETAttention

        if type(module) is not PETAttention:
            raise TypeError(f"module must be exactly PETAttention, got {type(module).__name__}")
        if module.training:
            raise RuntimeError("source PETAttention must be in eval mode")
        w_in, w_out = module.input_linear, module.output_linear
        if type(w_in) is not nn.Linear or type(w_out) is not nn.Linear:
            raise TypeError("PETAttention.input_linear/output_linear must be exactly nn.Linear")
        if w_in.bias is None or w_out.bias is None:
            raise ValueError("PETAttention linears must have biases")
        params = (w_in.weight, w_in.bias, w_out.weight, w_out.bias)
        if any(p.requires_grad for p in params):
            raise RuntimeError("source parameters must be frozen (requires_grad=False)")
        if any(p.dtype != torch.float32 or p.device.type != "cuda" for p in params):
            raise TypeError("source parameters must be float32 on CUDA")
        d_model = w_out.out_features
        if tuple(w_in.weight.shape) != (3 * d_model, d_model) or tuple(w_in.bias.shape) != (
            3 * d_model,
        ):
            raise ValueError("input_linear must be Linear(d_model, 3 * d_model) with bias")
        if tuple(w_out.weight.shape) != (d_model, d_model) or tuple(w_out.bias.shape) != (d_model,):
            raise ValueError("output_linear must be Linear(d_model, d_model) with bias")
        if any(p.device != w_in.weight.device for p in params):
            raise ValueError("all weights must share one device")
        reason = attention_unsupported_reason(d_model, module.num_heads, w_in.weight.device)
        if reason is not None:
            raise RuntimeError(reason)
        if module.head_dim * module.num_heads != d_model:
            raise ValueError("PETAttention head_dim * num_heads must equal d_model")
        if gemm is None:
            gemm = backend_for(w_in.weight.device).default_gemm
        if gemm not in GEMM_SCHEMES:
            raise ValueError(f"gemm must be one of {GEMM_SCHEMES}, got {gemm!r}")
        if core is not None:
            reason = core_math_unsupported_reason(
                core, w_in.weight.device, head_dim=module.head_dim
            )
            if reason is not None:
                raise ValueError(reason)
        converted = cls.__new__(cls)
        nn.Module.__init__(converted)
        converted.input_linear = w_in
        converted.output_linear = w_out
        converted.num_heads = module.num_heads
        converted.head_dim = module.head_dim
        converted.scale = float(module.scale)
        converted.d_model = d_model
        converted.save_qkv = save_qkv
        converted.gemm = gemm
        converted.core = core
        converted.residual = residual
        converted._plans = prepare_dense_plans(*params, gemm=gemm, core=core)
        converted._register_guard_sentinels()
        nn.Module.train(converted, False)
        return converted

    def _guarded_sources(self) -> list[torch.Tensor]:
        return [
            self.input_linear.weight,
            self.input_linear.bias,
            self.output_linear.weight,
            self.output_linear.bias,
        ]

    def _register_guard_sentinels(self) -> None:
        """Save markers for detecting changes to the source weights and biases."""
        self._parameter_bindings = (
            ParameterBinding.capture(self.input_linear.weight, self.input_linear.bias),
            ParameterBinding.capture(self.output_linear.weight, self.output_linear.bias),
        )
        for index, source in enumerate(self._guarded_sources()):
            marker = TensorGuard.capture(f"attention source {index}", source).version_sentinel
            self.register_buffer(f"_version_sentinel_{index}", marker, persistent=False)

    def _check_parameter_bindings(self) -> None:
        for binding, linear in zip(
            self._parameter_bindings, (self.input_linear, self.output_linear), strict=True
        ):
            binding.check_tensors(
                linear.weight,
                linear.bias,
                adapter_name=type(self).__name__,
                rebuild="rebuild it with from_attention()",
            )

    def _guard_sentinels(self) -> list[torch.Tensor]:
        return [
            getattr(self, f"_version_sentinel_{index}")
            for index in range(len(self._guarded_sources()))
        ]

    def __deepcopy__(self, memo: dict[int, Any]) -> FusedPETAttention:
        """Copy the module, sharing its packed weights.

        Register new version checks against the copy's weights and biases.
        """
        self._check_parameter_bindings()
        clone = type(self).__new__(type(self))
        memo[id(self)] = clone
        # A partial copy must never release the original's plan reference.
        clone.__dict__["_plans"] = -1
        for key, value in self.__dict__.items():
            if key != "_plans":
                clone.__dict__[key] = copy.deepcopy(value, memo)
        clone._register_guard_sentinels()
        if self._plans >= 0:
            retain_dense_plans(self._plans)
            clone._plans = self._plans
        return clone

    def __del__(self) -> None:
        plans = self.__dict__.get("_plans", -1)
        if plans >= 0:
            release_dense_plans(plans)

    def train(self, mode: bool = True) -> FusedPETAttention:
        """Set the module to evaluation mode.

        Parameters
        ----------
        mode : bool, optional
            Pass ``False`` to select evaluation mode. ``True`` raises ``RuntimeError``.

        Returns
        -------
        FusedPETAttention
            This module in evaluation mode.
        """
        if mode:
            raise RuntimeError("FusedPETAttention is inference-only")
        return super().train(False)

    def _apply(self, fn: Callable[[torch.Tensor], torch.Tensor], recurse: bool = True):
        del fn, recurse
        raise RuntimeError(
            "a prepared FusedPETAttention cannot be moved or converted; "
            "move the source PETAttention first, then call from_attention() again"
        )

    def forward(
        self,
        tokens: torch.Tensor,
        layout: _AttentionLayout,
        *,
        double_backward: bool,
        operation_table: OperationTable | None = None,
        operation_path: str | None = None,
    ) -> torch.Tensor:
        """Compute attention for each atom and its neighbors.

        The input linear layer projects ``tokens`` into queries ``Q``, keys
        ``K``, and values ``V``. For each atom and head, the attention kernel
        computes ``softmax(scale * Q @ K.T + bias) @ V``, with softmax over the
        keys and ``scale = 1 / (sqrt(head_dim) * temperature)`` from the source
        layer. The output linear layer then projects the combined head outputs
        into the returned token features.

        Parameters
        ----------
        tokens : torch.Tensor, shape (N + E, d_model)
            Packed input with ``N`` central atom rows followed by ``E`` edge slots.
        layout : _AttentionLayout
            Packed row indices and attention bias for each atom's attention slots.
        double_backward : bool
            Must be ``False``. The fused implementation supports first derivatives.
        operation_table : mapping of str to callable or None, optional
            Accepted for compatibility with ``PETAttention.forward`` and ignored.
        operation_path : str or None, optional
            Accepted for compatibility with ``PETAttention.forward`` and ignored.

        Returns
        -------
        torch.Tensor, shape (N + E, d_model)
            Projected attention output in the input row order, with zeros in unused rows.
        """
        self._check_call(tokens, double_backward)
        unpack = layout.unpack_indices
        bias = layout.attention_bias.reshape(unpack.shape)
        guard_tensors = self._guarded_sources()
        guard_sentinels = self._guard_sentinels()
        out, _ = split_pet_attention(
            tokens.contiguous(),
            unpack.contiguous(),
            bias.contiguous(),
            layout.pack_indices.contiguous(),
            self._plans,
            self.save_qkv,
            self.scale,
            self.head_dim,
            guard_tensors,
            guard_sentinels,
        )
        # Outside the custom op so a compiled graph fuses it into the consumer.
        return out.masked_fill(slack_rows(unpack, layout.pack_indices), 0.0)

    @property
    def adds_edge_residual(self) -> bool:
        """Return whether the output projection can add the edge residual directly."""
        return self.residual and self.gemm == "fp16x3"

    def forward_residual(
        self,
        tokens: torch.Tensor,
        layout: _AttentionLayout,
        residual: torch.Tensor,
        *,
        double_backward: bool,
        operation_table: OperationTable | None = None,
        operation_path: str | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the central rows and the edge rows with their residual added.

        Parameters
        ----------
        tokens : torch.Tensor, shape (N + E, d_model)
            Packed input with ``N`` central atom rows followed by ``E`` edge slots.
        layout : _AttentionLayout
            Packed row indices and attention bias for each atom's attention slots.
        residual : torch.Tensor, shape (E, d_model)
            Residual to add to the packed edge rows.
        double_backward : bool
            Must be ``False``. The fused implementation supports first derivatives.
        operation_table : mapping of str to callable or None, optional
            Accepted for compatibility with ``PETAttention.forward`` and ignored.
        operation_path : str or None, optional
            Accepted for compatibility with ``PETAttention.forward`` and ignored.

        Returns
        -------
        center : torch.Tensor, shape (N, d_model)
            Projected attention output for the central atoms.
        edges : torch.Tensor, shape (E, d_model)
            Projected attention output for the edge rows with the residual added.

        Notes
        -----
        With :attr:`adds_edge_residual`, the output projection adds the residual.
        Unused edge rows then contain the residual plus the output bias. When
        the residual is added separately, those rows contain only the residual.
        The caller ignores unused rows in either case.
        """
        if not self.adds_edge_residual:
            attended = self(
                tokens,
                layout,
                double_backward=double_backward,
                operation_table=operation_table,
                operation_path=operation_path,
            )
            atoms = layout.unpack_indices.shape[0]
            return attended[:atoms], residual + attended[atoms:]
        self._check_call(tokens, double_backward)
        unpack = layout.unpack_indices
        center, rows, _ = split_pet_attention_residual(
            tokens.contiguous(),
            residual.contiguous(),
            unpack.contiguous(),
            layout.attention_bias.reshape(unpack.shape).contiguous(),
            layout.pack_indices.contiguous(),
            self._plans,
            self.save_qkv,
            self.scale,
            self.head_dim,
            self._guarded_sources(),
            self._guard_sentinels(),
        )
        return center, rows

    def _check_call(self, tokens: torch.Tensor, double_backward: bool) -> None:
        if not is_compiler_visible_tracing():
            self._check_parameter_bindings()
        if double_backward:
            raise RuntimeError(
                "FusedPETAttention supports only first derivatives (double_backward=False); "
                "training keeps the canonical PETAttention"
            )
        if tokens.ndim != 2 or tokens.shape[-1] != self.d_model:
            raise ValueError(f"tokens must be [N+E, {self.d_model}]")


def apply_fused_attention(model: nn.Module, **options: object) -> list[str]:
    """Replace standard ``PETAttention`` layers in a frozen model in eval mode.

    Prepare every replacement before changing the model so an unsupported layer
    leaves it intact.

    Parameters
    ----------
    model : nn.Module
        Frozen model in evaluation mode to update in place.
    **options : object
        Options forwarded to :meth:`FusedPETAttention.from_attention`.

    Returns
    -------
    list[str]
        Paths of the replaced attention layers.
    """
    from nvalchemi_models.models.pet._layers import PETAttention

    targets = [
        (name, module) for name, module in model.named_modules() if type(module) is PETAttention
    ]
    converted = [
        (name, FusedPETAttention.from_attention(module, **options)) for name, module in targets
    ]
    for name, fused in converted:
        parent_name, _, child = name.rpartition(".")
        parent = model.get_submodule(parent_name) if parent_name else model
        setattr(parent, child, fused)
    return [name for name, _ in converted]
