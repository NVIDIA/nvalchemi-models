# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

"""Prepare frozen weight planes for UMA's three-product SM90 kernels.

Weights use a fixed power-of-two scale of 256 before splitting into leading
FP16 values and FP16 residuals. The native predictor supplies separate producer
scales for live operands; consumers account for both scales in FP32. This does
not provide full-range FP32 equivalence, and weight overflow is rejected during
preparation instead of being saturated.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch

from nvalchemi_models._kernels.fastf32.linear.plan import (
    GroupedLinearPath,
    _PreparedWeightPack,
    _validate_weights,
)
from nvalchemi_models._kernels.fastf32.validation import TensorGuard

OPERAND_SCALE = 256.0
PRODUCT_UNSCALE = 2.0**-16


def _split_scaled_fp16(values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Split frozen FP32 weights, rejecting overflow instead of saturating.

    The value check synchronizes during preparation only. Live activation and
    gradient splitting is performed by the kernel, without a host value read.
    """
    if not isinstance(values, torch.Tensor) or values.dtype != torch.float32:
        raise TypeError("scaled FP16 weights must be a torch.float32 tensor")
    if values.requires_grad:
        raise ValueError("scaled FP16 weights must be frozen (requires_grad=False)")
    with torch.inference_mode(False):
        scaled = values * OPERAND_SCALE
        leading = scaled.to(torch.float16)
        if not bool(torch.isfinite(leading).all().item()):
            raise ValueError("scaled FP16 weights must be finite and fit the FP16 range")
        residual = (scaled - leading.float()).to(torch.float16)
        return leading.contiguous(), residual.contiguous()


def prepare_fp16x3_weights(
    weights: Sequence[torch.Tensor],
    paths: tuple[GroupedLinearPath, ...],
    *,
    path_width: int = 128,
    guard_sources: Sequence[torch.Tensor] | None = None,
    retain_source_guards: bool = True,
) -> _PreparedWeightPack:
    """Pack route-major canonical matrices once for matched forward and dX."""
    if not isinstance(retain_source_guards, bool):
        raise TypeError("retain_source_guards must be a bool")
    tensors, route_count, block_guards = _validate_weights(weights, path_width=path_width)
    if len(tensors) != len(paths):
        raise ValueError("weights and paths must have the same non-zero length")
    if any(not isinstance(path, GroupedLinearPath) for path in paths):
        raise TypeError("every path must be a GroupedLinearPath")
    if any(path.path_width != path_width for path in paths):
        raise ValueError("all paths must use the supplied path_width")
    source_guards = (
        block_guards
        if guard_sources is None
        else tuple(
            TensorGuard.capture(f"source weights[{index}]", tensor)
            for index, tensor in enumerate(guard_sources)
        )
    )
    with torch.inference_mode(False):
        canonical = torch.stack(
            [weight * path.coefficient for weight, path in zip(tensors, paths, strict=True)],
            dim=1,
        ).reshape(route_count * len(paths), path_width, path_width)
        backward_big, backward_small = _split_scaled_fp16(canonical)
        forward_big = backward_big.transpose(-2, -1).contiguous()
        forward_small = backward_small.transpose(-2, -1).contiguous()
    for guard in (*block_guards, *source_guards):
        guard.check()
    derived_guards = tuple(
        TensorGuard.capture(name, tensor)
        for name, tensor in (
            ("packed forward leading", forward_big),
            ("packed forward residual", forward_small),
            ("packed backward leading", backward_big),
            ("packed backward residual", backward_small),
        )
    )
    return _PreparedWeightPack(
        forward_big=forward_big,
        forward_small=forward_small,
        backward_big=backward_big,
        backward_small=backward_small,
        route_count=route_count,
        source_guards=source_guards if retain_source_guards else (),
        derived_guards=derived_guards,
    )
