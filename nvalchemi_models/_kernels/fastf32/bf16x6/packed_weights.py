# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""One-time host packing for frozen BF16x6 weight tensors."""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True, slots=True)
class PackedBF16x6Weights:
    """Three BF16 residual planes in the shared two-buffer kernel layout.

    ``leading`` stores the first plane as ``[groups, ...]``. ``residuals``
    concatenates the second and third planes along that group dimension. This
    is the layout consumed by both complete SM80 and SM90 linear kernels.
    """

    leading: torch.Tensor
    residuals: torch.Tensor

    def __post_init__(self) -> None:
        """Reject buffers that do not satisfy the shared packed layout."""
        if not isinstance(self.leading, torch.Tensor) or not isinstance(
            self.residuals, torch.Tensor
        ):
            raise TypeError("leading and residuals must be torch.Tensor instances")
        if self.leading.dtype != torch.bfloat16 or self.residuals.dtype != torch.bfloat16:
            raise TypeError("packed BF16x6 buffers must have dtype torch.bfloat16")
        if self.leading.ndim == 0:
            raise ValueError("packed BF16x6 weights must have a group dimension")
        expected_residual_shape = (2 * self.leading.shape[0], *self.leading.shape[1:])
        if tuple(self.residuals.shape) != expected_residual_shape:
            raise ValueError(
                "residuals must contain the second and third planes concatenated "
                "along the group dimension"
            )
        if self.leading.device != self.residuals.device:
            raise ValueError("packed BF16x6 buffers must share a device")
        if self.leading.requires_grad or self.residuals.requires_grad:
            raise ValueError("packed BF16x6 buffers must be frozen")
        if not self.leading.is_contiguous() or not self.residuals.is_contiguous():
            raise ValueError("packed BF16x6 buffers must be contiguous")

    @property
    def group_count(self) -> int:
        """Return the number of independently packed weight groups."""
        return int(self.leading.shape[0])

    @property
    def small(self) -> torch.Tensor:
        """Return a view of the second BF16 residual plane."""
        return self.residuals[: self.group_count]

    @property
    def tiny(self) -> torch.Tensor:
        """Return a view of the third BF16 residual plane."""
        return self.residuals[self.group_count :]

    def transpose_last_two(self) -> PackedBF16x6Weights:
        """Return an independently contiguous pack with its matrix axes swapped."""
        if self.leading.ndim < 3:
            raise ValueError("transposing packed weights requires at least two matrix axes")
        with torch.inference_mode(False):
            leading = self.leading.transpose(-2, -1).contiguous()
            small = self.small.transpose(-2, -1).contiguous()
            tiny = self.tiny.transpose(-2, -1).contiguous()
            residuals = torch.cat((small, tiny), dim=0).contiguous()
        return PackedBF16x6Weights(leading=leading, residuals=residuals)


def split_fp32_tensor(
    values: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Split an FP32 tensor into three contiguous BF16 residual planes."""
    if not isinstance(values, torch.Tensor):
        raise TypeError("values must be a torch.Tensor")
    if values.dtype != torch.float32:
        raise TypeError("values must have dtype torch.float32")
    with torch.inference_mode(False):
        contiguous = values.contiguous()
        leading = contiguous.to(torch.bfloat16)
        residual1 = contiguous - leading.to(torch.float32)
        small = residual1.to(torch.bfloat16)
        residual2 = residual1 - small.to(torch.float32)
        tiny = residual2.to(torch.bfloat16)
        return leading.contiguous(), small.contiguous(), tiny.contiguous()


def pack_bf16x6_weights(
    values: torch.Tensor,
    *,
    name: str = "weights",
) -> PackedBF16x6Weights:
    """Validate and pack frozen FP32 weights once for shared BF16x6 kernels."""
    if not isinstance(name, str) or not name:
        raise ValueError("name must be a non-empty string")
    if not isinstance(values, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor")
    if values.dtype != torch.float32:
        raise TypeError(f"{name} must have dtype torch.float32")
    if values.requires_grad:
        raise ValueError(f"{name} must be frozen (requires_grad=False)")
    if values.ndim == 0 or values.shape[0] == 0:
        raise ValueError(f"{name} must contain at least one weight group")
    if not bool(torch.isfinite(values).all().item()):
        raise ValueError(f"{name} must be finite")

    leading, small, tiny = split_fp32_tensor(values)
    with torch.inference_mode(False):
        residuals = torch.cat((small, tiny), dim=0).contiguous()
    return PackedBF16x6Weights(leading=leading, residuals=residuals)


__all__ = ("PackedBF16x6Weights", "pack_bf16x6_weights", "split_fp32_tensor")
