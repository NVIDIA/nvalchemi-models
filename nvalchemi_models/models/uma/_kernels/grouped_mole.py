# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Prepared adaptive FP16x3 MoLE and its first input adjoint."""

from __future__ import annotations

import torch

from nvalchemi_models._kernels.fastf32.linear.plan import (
    BoundPreparedGroupedLinear,
    PreparedGroupedLinear,
    prepare_dense_linear,
)
from nvalchemi_models._kernels.fastf32.linear.route_schedule import build_route_row_schedule_device
from nvalchemi_models._kernels.fastf32.validation import (
    TENSOR_ALIGNMENT,
    validate_cuda_autocast_disabled,
    validate_flattened_address_range,
)

__all__ = (
    "apply_uma_grouped_mole",
    "build_route_row_schedule_device",
    "prepare_uma_grouped_mole",
)


def prepare_uma_grouped_mole(
    weight: torch.Tensor,
    *,
    bias: torch.Tensor | None = None,
    retain_source_guards: bool = True,
) -> PreparedGroupedLinear:
    """Prepare frozen FP32 effective weights of shape [route, input, output].

    Requires SM90, at least two weight banks, widths divisible by 128, and
    weights representable in FP16 after multiplication by 256. The optional
    FP32 bias is shared across routes. The caller owns expert mixing and
    prepares a route schedule for each call layout. Retain source guards unless
    the effective weights are a one-time temporary discarded after preparation.
    """
    return prepare_dense_linear(
        weight,
        bias=bias,
        arithmetic="fp16x3",
        forward_cta_cap_per_sm=2,
        backward_cta_cap_per_sm=2,
        retain_source_guards=retain_source_guards,
    )


class _GroupedMoLE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, features, radial, bound, complex_out_channels):
        # Import the device producer only when a supported CUDA call runs.
        from nvalchemi_models._kernels.fastf32.sm90._grouped_row_scale import pack_scaled_rows

        bound.schedule.check()
        table = bound.schedule.operands().table
        plan = bound.plan
        ctx.plan = plan
        ctx.feature_shape = features.shape
        ctx.is_complex = complex_out_channels is not None
        ctx.has_radial = radial is not None
        if radial is None:
            ctx.save_for_backward(table)
        else:
            ctx.save_for_backward(table, features, radial)

        if (
            radial is not None
            or not features.is_contiguous()
            or features.data_ptr() % TENSOR_ALIGNMENT
        ):
            source, scales = pack_scaled_rows(features, radial)
        else:
            source, scales = features.view(-1, plan.input_width), None
        output = plan._run_forward(source, table, input_scales=scales)
        if complex_out_channels is None:
            return output.view(*features.shape[:-1], plan.output_width)

        edges = features.shape[0]
        r0, i0, r1, i1 = output.view(edges, 4, plan.output_width // 2).unbind(dim=1)
        real = (r0 - i1).view(edges, -1, complex_out_channels)
        imag = (r1 + i0).view(edges, -1, complex_out_channels)
        return real, imag

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, *grad_outputs):
        from nvalchemi_models._kernels.fastf32.sm90._grouped_row_scale import (
            complex_dx_scaled_rows,
            pack_scaled_rows,
        )

        validate_cuda_autocast_disabled()
        table, *radial_state = ctx.saved_tensors
        if ctx.is_complex:
            gradient, scales = complex_dx_scaled_rows(*grad_outputs)
        else:
            gradient = grad_outputs[0]
            if not gradient.is_contiguous() or gradient.data_ptr() % TENSOR_ALIGNMENT:
                gradient, scales = pack_scaled_rows(gradient)
            else:
                gradient, scales = gradient.view(-1, ctx.plan.output_width), None
        dx = ctx.plan._run_backward(gradient, table, input_scales=scales).view(ctx.feature_shape)
        dradial = None
        if ctx.has_radial:
            features, radial = radial_state
            broadcast = radial[:, None] if features.ndim == 3 else radial
            if ctx.needs_input_grad[1]:
                dradial = (dx * features).sum_to_size(broadcast.shape).view_as(radial)
            if ctx.needs_input_grad[0]:
                dx = dx * broadcast
        return dx if ctx.needs_input_grad[0] else None, dradial, None, None


def apply_uma_grouped_mole(
    bound: BoundPreparedGroupedLinear,
    features: torch.Tensor,
    *,
    radial: torch.Tensor | None = None,
    complex_out_channels: int | None = None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Apply a routed plan to FP32 [edge, input] or [edge, 2, input] features.

    The route schedule counts flattened feature rows, including both rows of
    each complex edge. Optional FP32 [edge, input] radial coefficients multiply
    each edge's features before the GEMM. If `complex_out_channels` is provided,
    return real and imaginary outputs as [edge, output // (2 * channels), channels].
    Otherwise return the raw linear outputs, with the leading dimensions preserved.

    Supports eager execution and first gradients of features and radial
    coefficients. Prepare the plan and route schedule outside the hot path.
    """
    if torch.compiler.is_compiling():
        raise RuntimeError("fused UMA grouped MoLE requires eager execution")
    validate_cuda_autocast_disabled()
    if not isinstance(bound, BoundPreparedGroupedLinear) or bound.plan.arithmetic != "fp16x3":
        raise TypeError("bound must be a routed adaptive FP16x3 plan")
    if not isinstance(features, torch.Tensor) or features.dtype != torch.float32:
        raise TypeError("features must be a torch.float32 tensor")
    plan = bound.plan
    if features.device != bound.schedule.device:
        raise ValueError("features, weights, and route schedule must share the CUDA device")
    if features.ndim not in (2, 3) or (features.ndim == 3 and features.shape[1] != 2):
        raise ValueError("features must have shape [edge, input] or [edge, 2, input]")
    if features.shape[-1] != plan.input_width:
        raise ValueError("features width must match the prepared weights")
    rows = features.numel() // plan.input_width
    if rows != bound.schedule.rows:
        raise ValueError("the route schedule must cover every flattened feature row")
    validate_flattened_address_range(
        rows=rows, width=max(plan.input_width, plan.output_width), name="features"
    )
    if radial is not None:
        if not isinstance(radial, torch.Tensor) or radial.dtype != torch.float32:
            raise TypeError("radial must be a torch.float32 tensor")
        if (
            radial.shape != (features.shape[0], plan.input_width)
            or radial.device != features.device
        ):
            raise ValueError("radial must have shape [edge, input] on the feature device")
    if complex_out_channels is not None and (
        type(complex_out_channels) is not int
        or complex_out_channels < 1
        or features.ndim != 3
        or (plan.output_width // 2) % complex_out_channels
    ):
        raise ValueError("complex_out_channels must divide the half output for complex features")
    return _GroupedMoLE.apply(features, radial, bound, complex_out_channels)
