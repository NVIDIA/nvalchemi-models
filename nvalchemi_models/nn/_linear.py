# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Linear maps for ordinary and graph-conditioned features."""

from __future__ import annotations

import math

import torch
from torch import nn

from nvalchemi_models._runtime.graph_inputs import skip_eager_validation
from nvalchemi_models.nn._expert_linear_ops import _expert_mixture_apply

__all__ = ("ExpertMixtureLinear",)


class ExpertMixtureLinear(nn.Module):
    """Apply a coefficient-weighted expert linear map to ragged graph rows.

    ``x`` is grouped by graph. ``batch_ptr`` has shape ``(B + 1,)``, starts
    at zero, and ends at the row count. Expert matrices are mixed once per graph
    and applied through opaque segmented matrix operations.

    Parameters
    ----------
    in_features : int
        Input feature width.
    out_features : int
        Output feature width.
    num_experts : int
        Number of expert matrices in the shared parameter bank.
    bias : bool, default=True
        Whether to add one shared output bias after the grouped products.
    device : torch.device, str, or None, optional
        Device used to initialize parameters. ``None`` uses the current default.
    dtype : torch.dtype or None, optional
        Parameter dtype. ``None`` uses the current default floating-point dtype.
    validate_inputs : bool, default False
        Whether to check boundary values outside compilation and tracing.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        num_experts: int,
        *,
        bias: bool = True,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
        validate_inputs: bool = False,
    ) -> None:
        super().__init__()
        if in_features <= 0 or out_features <= 0 or num_experts <= 0:
            raise ValueError("feature widths and num_experts must be positive")

        self.in_features = in_features
        self.out_features = out_features
        self.num_experts = num_experts
        self.validate_inputs = validate_inputs
        factory_kwargs = {"device": device, "dtype": dtype}
        self.weight = nn.Parameter(
            torch.empty((num_experts, out_features, in_features), **factory_kwargs)
        )
        if bias:
            self.bias = nn.Parameter(torch.empty(out_features, **factory_kwargs))
        else:
            self.register_parameter("bias", None)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        """Initialize each expert like a linear layer and the shared bias to zero."""
        bound = 1.0 / math.sqrt(self.in_features)
        nn.init.uniform_(self.weight, -bound, bound)
        if self.bias is not None:
            nn.init.zeros_(self.bias)

    def forward(
        self,
        x: torch.Tensor,
        coefficients: torch.Tensor,
        batch_ptr: torch.Tensor,
    ) -> torch.Tensor:
        """Apply graph-conditioned experts to rows grouped by graph batch_ptr.

        Parameters
        ----------
        x : torch.Tensor
            Input features with shape ``(R, in_features)``.
        coefficients : torch.Tensor
            Expert mixture weights with shape ``(B, num_experts)``, one row per
            graph group.
        batch_ptr : torch.Tensor
            Cumulative group boundaries with shape ``(B + 1,)`` and dtype
            ``torch.int32`` or ``torch.int64``. The first entry is zero and the
            final entry is the total row count ``R``.

        Returns
        -------
        torch.Tensor
            Transformed features with shape ``(R, out_features)``.

        Raises
        ------
        ValueError
            If ``x`` or ``coefficients`` has an incompatible rank or feature
            width, or if ``batch_ptr`` does not contain one entry per group.
        TypeError
            If ``batch_ptr`` does not have an integer dtype supported by the
            segmented operation.
        """
        if x.ndim != 2 or x.shape[-1] != self.in_features:
            raise ValueError(f"x must have shape (R, {self.in_features})")
        if coefficients.ndim != 2 or coefficients.shape[-1] != self.num_experts:
            raise ValueError(f"coefficients must have shape (B, {self.num_experts})")
        if batch_ptr.ndim != 1 or batch_ptr.shape[0] != coefficients.shape[0] + 1:
            raise ValueError("batch_ptr must contain one more boundary than coefficient rows")
        if batch_ptr.dtype not in (torch.int32, torch.int64):
            raise TypeError("batch_ptr must have dtype torch.int32 or torch.int64")
        if batch_ptr.device != x.device or coefficients.device != x.device:
            raise ValueError("x, coefficients, and batch_ptr must share a device")
        groups = coefficients.shape[0]
        # Mix shared experts once per group, without row-wise weight expansion.
        mixed = coefficients @ self.weight.reshape(self.num_experts, -1)
        mixed = mixed.reshape(groups, self.out_features, self.in_features)
        output = _expert_mixture_apply(
            x,
            mixed.mT,
            batch_ptr,
            self.validate_inputs and not skip_eager_validation(),
        )
        if self.bias is not None:
            output = output + self.bias
        return output

    def to_linear(self, coefficients: torch.Tensor) -> nn.Linear:
        """Return a dense linear layer for one fixed expert mixture.

        Parameters
        ----------
        coefficients : torch.Tensor
            One expert mixture with shape ``(num_experts,)``.

        Returns
        -------
        torch.nn.Linear
            Linear layer whose weight is the coefficient-weighted expert matrix
            and whose bias is copied from this module when present.

        Raises
        ------
        ValueError
            If the coefficient vector does not match ``num_experts``.
        """
        if coefficients.shape != (self.num_experts,):
            raise ValueError(f"coefficients must have shape ({self.num_experts},)")
        linear = nn.Linear(
            self.in_features,
            self.out_features,
            bias=self.bias is not None,
            device=self.weight.device,
            dtype=self.weight.dtype,
        )
        with torch.no_grad():
            linear.weight.copy_(
                (coefficients @ self.weight.reshape(self.num_experts, -1)).reshape(
                    self.out_features, self.in_features
                )
            )
            if self.bias is not None:
                linear.bias.copy_(self.bias)
        return linear
