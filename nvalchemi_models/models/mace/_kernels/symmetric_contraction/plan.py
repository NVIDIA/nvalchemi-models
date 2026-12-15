# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Prepare immutable cuEq ``uniform_1d`` metadata for MACE inference."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any

import torch


@dataclass(frozen=True, slots=True)
class NativeUniform1DPlan:
    """Arguments invariant across every invocation of one native operation."""

    name: str
    math_dtype: Any
    operand_extent: int
    num_inputs: int
    num_outputs: int
    num_index: int
    buffer_dim: tuple[Any, ...]
    buffer_num_segments: tuple[int, ...]
    batch_dim: tuple[Any, ...]
    io_index_buffer: tuple[int, ...]
    index_extent: tuple[int, ...]
    tensor_dtypes: tuple[Any, ...]
    operations: tuple[tuple[int, ...], ...]
    num_paths: tuple[int, ...]
    path_indices_start: tuple[int, ...]
    path_coefficients_start: tuple[int, ...]
    path_indices: tuple[int, ...]
    path_coefficients: tuple[float, ...]
    output_width: int
    output_dtype: torch.dtype


@dataclass(frozen=True, slots=True)
class PreparedUniform1DPlan:
    """Prepared forward and feature-adjoint descriptors for one product layer."""

    layer: int
    forward: NativeUniform1DPlan
    backward_x: NativeUniform1DPlan
    weight_shape: tuple[int, int]
    input_width: int
    output_width: int
    expected_value_dtype: torch.dtype
    expected_index_dtype: torch.dtype
    signature: tuple[Any, ...]
    key: str


def _map_dtype(ext: Any, dtype: torch.dtype) -> Any:
    table = {
        torch.float64: ext.uniform_1d.Datatype.kFloat64,
        torch.float32: ext.uniform_1d.Datatype.kFloat32,
        torch.float16: ext.uniform_1d.Datatype.kFloat16,
        torch.bfloat16: ext.uniform_1d.Datatype.kBFloat16,
        torch.int32: ext.uniform_1d.Datatype.kInt32,
        torch.int64: ext.uniform_1d.Datatype.kInt64,
    }
    try:
        return table[dtype]
    except KeyError as error:
        raise TypeError(f"uniform_1d does not support {dtype}") from error


def _map_buffer_dim(ext: Any, value: int) -> Any:
    if value == 0:
        return ext.uniform_1d.Dimension.kScalar
    if value == 1:
        return ext.uniform_1d.Dimension.kOneDimensional
    raise ValueError(f"unknown uniform_1d buffer dimension {value}")


def _map_batch_dim(ext: Any, value: int, primitive: Any) -> Any:
    if value == primitive.BATCH_DIM_BATCHED:
        return ext.uniform_1d.BatchDimension.kBatched
    if value == primitive.BATCH_DIM_SHARED:
        return ext.uniform_1d.BatchDimension.kShared
    if value == primitive.BATCH_DIM_INDEXED:
        return ext.uniform_1d.BatchDimension.kIndexed
    raise ValueError(f"unresolved uniform_1d batch dimension {value}")


def _buffer_width(operand_extent: int, dimension: int, segments: int) -> int:
    if dimension == 0:
        return segments
    if dimension == 1:
        return operand_extent * segments
    raise ValueError(f"unknown uniform_1d buffer dimension {dimension}")


def _unflatten_operations(
    num_operands: tuple[int, ...], operations: tuple[int, ...]
) -> tuple[tuple[int, ...], ...]:
    result: list[tuple[int, ...]] = []
    offset = 0
    for count in num_operands:
        result.append(tuple(operations[offset : offset + count]))
        offset += count
    if offset != len(operations):
        raise RuntimeError("malformed flattened uniform_1d operation table")
    return tuple(result)


def _output_dtype(
    descriptor_dtypes: tuple[int, ...],
    output_index: int,
    data_dtypes: list[torch.dtype],
    math_dtype: torch.dtype,
) -> torch.dtype:
    source = descriptor_dtypes[output_index]
    return math_dtype if source == -1 else data_dtypes[source]


def _backward_name(name: str) -> str:
    if "_fwd" in name:
        return name.replace("_fwd", "_bwd", 1)
    if "_bwd" in name:
        return name.replace("_bwd", "_bwd_bwd", 1)
    return name + "_bwd"


def _primitive_signature(layer: int, primitive: Any, weight: torch.Tensor) -> tuple[Any, ...]:
    """Return plain immutable values used to compare prepared descriptors."""
    return (
        layer,
        int(primitive.operand_extent),
        int(primitive.num_inputs),
        int(primitive.num_outputs),
        1,
        tuple(int(value) for value in primitive.buffer_dim),
        tuple(int(value) for value in primitive.buffer_num_segments),
        tuple(int(value) for value in primitive.dtypes),
        tuple(int(value) for value in primitive.num_operands),
        tuple(int(value) for value in primitive.operations),
        tuple(int(value) for value in primitive.num_paths),
        tuple(int(value) for value in primitive.path_indices_start),
        tuple(int(value) for value in primitive.path_coefficients_start),
        tuple(int(value) for value in primitive.path_indices),
        tuple(float(value) for value in primitive.path_coefficients),
        tuple(weight.shape),
        str(weight.dtype),
    )


def prepare_uniform_1d_plan(
    layer: int,
    primitive: Any,
    weight: torch.Tensor,
    ext: Any,
) -> PreparedUniform1DPlan:
    """Prepare cuEq 0.11.1 forward and dX metadata once for one frozen layer."""
    if layer not in (0, 1):
        raise ValueError("only product layers 0 and 1 are supported")
    if primitive.num_inputs != 2 or primitive.num_outputs != 1:
        raise RuntimeError(
            f"products.{layer} expected two inputs and one output; found "
            f"{primitive.num_inputs} and {primitive.num_outputs}"
        )
    if weight.ndim != 2 or not weight.is_contiguous():
        raise RuntimeError("cached symmetric-contraction weight must be contiguous and 2-D")

    value_dtype = weight.dtype
    index_dtype = torch.int32
    math_dtype = primitive.math_dtype or value_dtype
    if math_dtype != torch.float32 or value_dtype != torch.float32:
        raise TypeError("FastF32 symmetric contractions require FP32 values and math")

    buffer_dim = tuple(int(value) for value in primitive.buffer_dim)
    buffer_num_segments = tuple(int(value) for value in primitive.buffer_num_segments)
    descriptor_dtypes = tuple(int(value) for value in primitive.dtypes)
    num_operands = tuple(int(value) for value in primitive.num_operands)
    operations = _unflatten_operations(
        num_operands,
        tuple(int(value) for value in primitive.operations),
    )
    num_paths = tuple(int(value) for value in primitive.num_paths)
    path_indices_start = tuple(int(value) for value in primitive.path_indices_start)
    path_coefficients_start = tuple(int(value) for value in primitive.path_coefficients_start)
    path_indices = tuple(int(value) for value in primitive.path_indices)
    path_coefficients = tuple(float(value) for value in primitive.path_coefficients)

    if len(buffer_dim) != 3 or len(buffer_num_segments) != 3 or len(descriptor_dtypes) != 3:
        raise RuntimeError(f"products.{layer} has an unexpected forward buffer table")
    if int(primitive.operand_extent) <= 0 or any(value <= 0 for value in buffer_num_segments):
        raise RuntimeError(f"products.{layer} has nonpositive buffer extents")
    if any(value not in (0, 1) for value in buffer_dim):
        raise RuntimeError(f"products.{layer} has an unsupported buffer dimension")
    if any(value < -1 or value >= 2 for value in descriptor_dtypes):
        raise RuntimeError(f"products.{layer} has an invalid dtype source")
    operation_count = len(operations)
    if not (
        len(num_paths) == len(path_indices_start) == len(path_coefficients_start) == operation_count
    ):
        raise RuntimeError(f"products.{layer} has inconsistent operation metadata")
    if any(value <= 0 for value in num_operands):
        raise RuntimeError(f"products.{layer} operations must have positive arity")
    if any(value < 0 for value in num_paths):
        raise RuntimeError(f"products.{layer} path counts must be nonnegative")
    if any(value < 0 for value in (*path_indices_start, *path_coefficients_start)):
        raise RuntimeError(f"products.{layer} path offsets must be nonnegative")
    if any(
        buffer_index < 0 or buffer_index >= 3
        for operation in operations
        for buffer_index in operation
    ):
        raise RuntimeError(f"products.{layer} operations reference an unknown buffer")
    input_width = _buffer_width(
        int(primitive.operand_extent),
        buffer_dim[1],
        buffer_num_segments[1],
    )
    output_width = _buffer_width(
        int(primitive.operand_extent),
        buffer_dim[2],
        buffer_num_segments[2],
    )
    if int(weight.shape[1]) != _buffer_width(
        int(primitive.operand_extent),
        buffer_dim[0],
        buffer_num_segments[0],
    ):
        raise RuntimeError(f"products.{layer} cached weight width disagrees with its descriptor")

    forward_data_dtypes = [value_dtype, value_dtype]
    forward_output_dtype = _output_dtype(
        descriptor_dtypes,
        2,
        forward_data_dtypes,
        math_dtype,
    )
    if forward_output_dtype != value_dtype:
        raise RuntimeError(f"products.{layer} must produce FP32 values")

    resolved_forward_batch = (
        primitive.BATCH_DIM_INDEXED,
        primitive.BATCH_DIM_BATCHED,
        primitive.BATCH_DIM_BATCHED,
    )
    signature = _primitive_signature(layer, primitive, weight)
    key = hashlib.sha256(repr(signature).encode()).hexdigest()
    name = f"mace_product{layer}_symmetric_{key[:16]}_fwd"
    forward = NativeUniform1DPlan(
        name=name,
        math_dtype=_map_dtype(ext, math_dtype),
        operand_extent=int(primitive.operand_extent),
        num_inputs=2,
        num_outputs=1,
        num_index=1,
        buffer_dim=tuple(_map_buffer_dim(ext, value) for value in buffer_dim),
        buffer_num_segments=buffer_num_segments,
        batch_dim=tuple(_map_batch_dim(ext, value, primitive) for value in resolved_forward_batch),
        io_index_buffer=(0, -1, -1),
        index_extent=(int(weight.shape[0]),),
        tensor_dtypes=(
            _map_dtype(ext, value_dtype),
            _map_dtype(ext, value_dtype),
            _map_dtype(ext, forward_output_dtype),
            _map_dtype(ext, index_dtype),
        ),
        operations=operations,
        num_paths=num_paths,
        path_indices_start=path_indices_start,
        path_coefficients_start=path_coefficients_start,
        path_indices=path_indices,
        path_coefficients=path_coefficients,
        output_width=output_width,
        output_dtype=forward_output_dtype,
    )

    backward_operations: list[tuple[int, ...]] = []
    backward_num_paths: list[int] = []
    backward_path_indices_start: list[int] = []
    backward_path_coefficients_start: list[int] = []
    for operation_index, operation in enumerate(operations):
        for operand_index, buffer_index in enumerate(operation):
            if buffer_index != 1:
                continue
            derivative_operation = list(operation)
            derivative_operation[operand_index] = 3
            backward_operations.append(tuple(derivative_operation))
            backward_num_paths.append(num_paths[operation_index])
            backward_path_indices_start.append(path_indices_start[operation_index])
            backward_path_coefficients_start.append(path_coefficients_start[operation_index])
    if not backward_operations:
        raise RuntimeError(f"products.{layer} descriptor has no feature derivative")

    backward_buffer_dim = (*buffer_dim, buffer_dim[1])
    backward_buffer_num_segments = (*buffer_num_segments, buffer_num_segments[1])
    resolved_backward_batch = (*resolved_forward_batch, primitive.BATCH_DIM_BATCHED)
    backward_descriptor_dtypes = (*descriptor_dtypes, descriptor_dtypes[1])
    backward_data_dtypes = [value_dtype, value_dtype, forward_output_dtype]
    backward_output_dtype = _output_dtype(
        backward_descriptor_dtypes,
        3,
        backward_data_dtypes,
        math_dtype,
    )
    if backward_output_dtype != value_dtype:
        raise RuntimeError(f"products.{layer} feature derivative must be FP32")
    backward = NativeUniform1DPlan(
        name=_backward_name(name),
        math_dtype=_map_dtype(ext, math_dtype),
        operand_extent=int(primitive.operand_extent),
        num_inputs=3,
        num_outputs=1,
        num_index=1,
        buffer_dim=tuple(_map_buffer_dim(ext, value) for value in backward_buffer_dim),
        buffer_num_segments=backward_buffer_num_segments,
        batch_dim=tuple(_map_batch_dim(ext, value, primitive) for value in resolved_backward_batch),
        io_index_buffer=(0, -1, -1, -1),
        index_extent=(int(weight.shape[0]),),
        tensor_dtypes=(
            _map_dtype(ext, value_dtype),
            _map_dtype(ext, value_dtype),
            _map_dtype(ext, forward_output_dtype),
            _map_dtype(ext, backward_output_dtype),
            _map_dtype(ext, index_dtype),
        ),
        operations=tuple(backward_operations),
        num_paths=tuple(backward_num_paths),
        path_indices_start=tuple(backward_path_indices_start),
        path_coefficients_start=tuple(backward_path_coefficients_start),
        path_indices=path_indices,
        path_coefficients=path_coefficients,
        output_width=input_width,
        output_dtype=backward_output_dtype,
    )
    return PreparedUniform1DPlan(
        layer=layer,
        forward=forward,
        backward_x=backward,
        weight_shape=(int(weight.shape[0]), int(weight.shape[1])),
        input_width=input_width,
        output_width=output_width,
        expected_value_dtype=value_dtype,
        expected_index_dtype=index_dtype,
        signature=signature,
        key=key,
    )


__all__ = (
    "NativeUniform1DPlan",
    "PreparedUniform1DPlan",
    "prepare_uniform_1d_plan",
)
