# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compiler-visible calls around prepared cuEq ``uniform_1d`` metadata."""

from __future__ import annotations

from threading import RLock
from typing import Any

import torch
from torch import Tensor

from nvalchemi_models._kernels.fastf32.runtime import current_cuda_stream_handle
from nvalchemi_models._kernels.fastf32.validation import (
    check_guard_versions,
    check_parameter_binding,
    validate_cuda_autocast_disabled,
    validate_flattened_address_range,
    validate_tensor_alignment,
)

from .plan import NativeUniform1DPlan, PreparedUniform1DPlan

_PLAN_LOCK = RLock()
_PLAN_REGISTRY: dict[str, PreparedUniform1DPlan] = {}


def register_uniform_1d_plan(plan: PreparedUniform1DPlan) -> None:
    """Retain one immutable tensor-free descriptor for the process lifetime."""
    if not isinstance(plan.key, str) or not plan.key:
        raise ValueError("a prepared uniform_1d plan must have a non-empty key")
    with _PLAN_LOCK:
        existing = _PLAN_REGISTRY.get(plan.key)
        if existing is None:
            _PLAN_REGISTRY[plan.key] = plan
            return
        if existing.signature != plan.signature:
            raise RuntimeError("uniform_1d plan-key collision")


def _plan_for_key(plan_key: str) -> PreparedUniform1DPlan:
    if not isinstance(plan_key, str) or not plan_key:
        raise ValueError("plan_key must be a non-empty string")
    with _PLAN_LOCK:
        plan = _PLAN_REGISTRY.get(plan_key)
    if plan is None:
        raise RuntimeError("the prepared uniform_1d plan is not registered")
    return plan


def _validate_width(value: int, expected: int, *, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer")
    if value != expected:
        raise ValueError(f"{name} must equal {expected}")


def _validate_projected_weight(
    weight: Tensor,
    plan: PreparedUniform1DPlan,
) -> None:
    if weight.device.type != "cuda" or weight.dtype != torch.float32:
        raise TypeError("projected symmetric-contraction weight must be CUDA FP32")
    if weight.ndim != 2 or tuple(weight.shape) != plan.weight_shape:
        raise ValueError(
            f"projected symmetric-contraction weight must have shape {list(plan.weight_shape)}"
        )
    if not weight.is_contiguous():
        raise ValueError("projected symmetric-contraction weight must be contiguous")
    if weight.requires_grad:
        raise ValueError("projected symmetric-contraction weight must be frozen")
    validate_tensor_alignment(weight, name="projected symmetric-contraction weight")


def _validate_features(
    features: Tensor,
    *,
    width: int,
    device: torch.device,
    name: str,
) -> int:
    if features.device != device or features.device.type != "cuda":
        raise ValueError(f"{name} must share the prepared CUDA device")
    if features.dtype != torch.float32:
        raise TypeError(f"{name} must have dtype torch.float32")
    if features.ndim != 2 or features.shape[1] != width:
        raise ValueError(f"{name} must have shape [rows, {width}]")
    rows = int(features.shape[0])
    if rows <= 0:
        raise ValueError(f"{name} must contain at least one row")
    validate_flattened_address_range(rows=rows, width=width, name=name)
    return rows


def _validate_species_index(
    species_index: Tensor,
    *,
    rows: int,
    device: torch.device,
) -> None:
    if species_index.device != device or species_index.device.type != "cuda":
        raise ValueError("species_index must share the prepared CUDA device")
    if species_index.dtype != torch.int32:
        raise TypeError("species_index must have dtype torch.int32")
    if species_index.ndim != 1 or species_index.shape[0] != rows:
        raise ValueError("species_index must contain one entry per feature row")


def _validate_bindings(
    projected_weight: Tensor,
    bound_weight: Tensor,
    bound_projection: Tensor,
    weight_binding_metadata: list[int],
    projection_binding_metadata: list[int],
    projected_binding_metadata: list[int],
) -> None:
    check_parameter_binding(
        bound_weight,
        bound_projection,
        weight_binding_metadata,
        projection_binding_metadata,
        input_width=1,
        output_width=1,
        device=projected_weight.device,
    )
    check_parameter_binding(
        projected_weight,
        None,
        projected_binding_metadata,
        [],
        input_width=1,
        output_width=1,
        device=projected_weight.device,
    )


def _run_native(
    plan: NativeUniform1DPlan,
    data_inputs: tuple[Tensor, ...],
    species_index: Tensor,
    *,
    batch_size: int,
) -> Tensor:
    import cuequivariance_ops_torch._ext as ext

    output = torch.empty(
        (batch_size, plan.output_width),
        dtype=plan.output_dtype,
        device=data_inputs[0].device,
    )
    tensors = [value.contiguous() for value in data_inputs]
    tensors.append(output)
    tensors.append(species_index.contiguous())
    ext.uniform_1d.run(
        plan.name,
        plan.math_dtype,
        plan.operand_extent,
        plan.num_inputs,
        plan.num_outputs,
        plan.num_index,
        plan.buffer_dim,
        plan.buffer_num_segments,
        plan.batch_dim,
        plan.io_index_buffer,
        plan.index_extent,
        plan.tensor_dtypes,
        plan.operations,
        plan.num_paths,
        plan.path_indices_start,
        plan.path_coefficients_start,
        plan.path_indices,
        plan.path_coefficients,
        batch_size,
        tensors,
        current_cuda_stream_handle(data_inputs[0].device),
    )
    return output


@torch.library.custom_op(
    "nvalchemi_models::mace_fastf32_uniform_1d",
    mutates_args=(),
    device_types="cuda",
)
def fastf32_uniform_1d(
    projected_weight: Tensor,
    features: Tensor,
    species_index: Tensor,
    bound_weight: Tensor,
    bound_projection: Tensor,
    weight_binding_metadata: list[int],
    projection_binding_metadata: list[int],
    projected_binding_metadata: list[int],
    plan_key: str,
    output_width: int,
    guard_tensors: list[Tensor],
    guard_sentinels: list[Tensor],
) -> Tensor:
    """Run one cached symmetric-contraction forward on dynamic atom rows."""
    validate_cuda_autocast_disabled()
    plan = _plan_for_key(plan_key)
    _validate_width(output_width, plan.output_width, name="output_width")
    check_guard_versions(guard_tensors, guard_sentinels)
    _validate_bindings(
        projected_weight,
        bound_weight,
        bound_projection,
        weight_binding_metadata,
        projection_binding_metadata,
        projected_binding_metadata,
    )
    _validate_projected_weight(projected_weight, plan)
    rows = _validate_features(
        features,
        width=plan.input_width,
        device=projected_weight.device,
        name="symmetric-contraction features",
    )
    _validate_species_index(
        species_index,
        rows=rows,
        device=projected_weight.device,
    )
    return _run_native(
        plan.forward,
        (projected_weight, features),
        species_index,
        batch_size=rows,
    )


@fastf32_uniform_1d.register_fake
def _fake_fastf32_uniform_1d(
    projected_weight: Tensor,
    features: Tensor,
    species_index: Tensor,
    bound_weight: Tensor,
    bound_projection: Tensor,
    weight_binding_metadata: list[int],
    projection_binding_metadata: list[int],
    projected_binding_metadata: list[int],
    plan_key: str,
    output_width: int,
    guard_tensors: list[Tensor],
    guard_sentinels: list[Tensor],
) -> Tensor:
    del projected_weight, species_index, bound_weight, bound_projection
    del weight_binding_metadata, projection_binding_metadata, projected_binding_metadata
    del plan_key, guard_tensors, guard_sentinels
    if features.ndim != 2:
        raise ValueError("symmetric-contraction features must be rank two")
    return features.new_empty((features.shape[0], output_width))


@torch.library.custom_op(
    "nvalchemi_models::mace_fastf32_uniform_1d_dx",
    mutates_args=(),
    device_types="cuda",
)
def fastf32_uniform_1d_dx(
    projected_weight: Tensor,
    features: Tensor,
    grad_output: Tensor,
    species_index: Tensor,
    bound_weight: Tensor,
    bound_projection: Tensor,
    weight_binding_metadata: list[int],
    projection_binding_metadata: list[int],
    projected_binding_metadata: list[int],
    plan_key: str,
    input_width: int,
    output_width: int,
    guard_tensors: list[Tensor],
    guard_sentinels: list[Tensor],
) -> Tensor:
    """Run the matching feature adjoint while keeping all weights frozen."""
    validate_cuda_autocast_disabled()
    plan = _plan_for_key(plan_key)
    _validate_width(input_width, plan.input_width, name="input_width")
    _validate_width(output_width, plan.output_width, name="output_width")
    check_guard_versions(guard_tensors, guard_sentinels)
    _validate_bindings(
        projected_weight,
        bound_weight,
        bound_projection,
        weight_binding_metadata,
        projection_binding_metadata,
        projected_binding_metadata,
    )
    _validate_projected_weight(projected_weight, plan)
    rows = _validate_features(
        features,
        width=plan.input_width,
        device=projected_weight.device,
        name="symmetric-contraction features",
    )
    _validate_features(
        grad_output,
        width=plan.output_width,
        device=projected_weight.device,
        name="symmetric-contraction grad_output",
    )
    if grad_output.shape[0] != rows:
        raise ValueError("features and grad_output must contain the same rows")
    _validate_species_index(
        species_index,
        rows=rows,
        device=projected_weight.device,
    )
    return _run_native(
        plan.backward_x,
        (projected_weight, features, grad_output),
        species_index,
        batch_size=rows,
    )


@fastf32_uniform_1d_dx.register_fake
def _fake_fastf32_uniform_1d_dx(
    projected_weight: Tensor,
    features: Tensor,
    grad_output: Tensor,
    species_index: Tensor,
    bound_weight: Tensor,
    bound_projection: Tensor,
    weight_binding_metadata: list[int],
    projection_binding_metadata: list[int],
    projected_binding_metadata: list[int],
    plan_key: str,
    input_width: int,
    output_width: int,
    guard_tensors: list[Tensor],
    guard_sentinels: list[Tensor],
) -> Tensor:
    del projected_weight, species_index, bound_weight, bound_projection
    del weight_binding_metadata, projection_binding_metadata, projected_binding_metadata
    del plan_key, output_width, guard_tensors, guard_sentinels
    if features.ndim != 2 or grad_output.ndim != 2:
        raise ValueError("symmetric-contraction features and grad_output must be rank two")
    return features.new_empty((features.shape[0], input_width))


def _setup_context(ctx: Any, inputs: tuple[Any, ...], output: Tensor) -> None:
    del output
    (
        projected_weight,
        features,
        species_index,
        bound_weight,
        bound_projection,
        weight_binding_metadata,
        projection_binding_metadata,
        projected_binding_metadata,
        plan_key,
        output_width,
        guard_tensors,
        guard_sentinels,
    ) = inputs
    ctx.save_for_backward(
        projected_weight,
        features,
        species_index,
        bound_weight,
        bound_projection,
        *guard_tensors,
        *guard_sentinels,
    )
    ctx.weight_binding_metadata = weight_binding_metadata
    ctx.projection_binding_metadata = projection_binding_metadata
    ctx.projected_binding_metadata = projected_binding_metadata
    ctx.weight_binding_metadata_empty = not weight_binding_metadata
    ctx.projection_binding_metadata_empty = not projection_binding_metadata
    ctx.projected_binding_metadata_empty = not projected_binding_metadata
    ctx.plan_key = plan_key
    ctx.output_width = output_width
    ctx.guard_count = len(guard_tensors)


def _backward(ctx: Any, grad_output: Tensor) -> tuple[Any, ...]:
    saved = ctx.saved_tensors
    projected_weight, features, species_index, bound_weight, bound_projection = saved[:5]
    guard_begin = 5
    guard_end = guard_begin + ctx.guard_count
    guard_tensors = list(saved[guard_begin:guard_end])
    guard_sentinels = list(saved[guard_end:])
    plan = _plan_for_key(ctx.plan_key)
    grad_features = fastf32_uniform_1d_dx(
        projected_weight,
        features,
        grad_output,
        species_index,
        bound_weight,
        bound_projection,
        ctx.weight_binding_metadata,
        ctx.projection_binding_metadata,
        ctx.projected_binding_metadata,
        ctx.plan_key,
        plan.input_width,
        ctx.output_width,
        guard_tensors,
        guard_sentinels,
    )
    weight_metadata_grad = [] if ctx.weight_binding_metadata_empty else None
    projection_metadata_grad = [] if ctx.projection_binding_metadata_empty else None
    projected_metadata_grad = [] if ctx.projected_binding_metadata_empty else None
    return (
        None,
        grad_features,
        None,
        None,
        None,
        weight_metadata_grad,
        projection_metadata_grad,
        projected_metadata_grad,
        None,
        None,
        [None] * ctx.guard_count,
        [None] * ctx.guard_count,
    )


fastf32_uniform_1d.register_autograd(_backward, setup_context=_setup_context)


__all__ = (
    "fastf32_uniform_1d",
    "fastf32_uniform_1d_dx",
    "register_uniform_1d_plan",
)
