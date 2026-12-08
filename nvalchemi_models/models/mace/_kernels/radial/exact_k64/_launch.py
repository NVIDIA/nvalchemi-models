# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Host launch checks shared by the SM80 and SM90 exact-K64 kernels."""

from __future__ import annotations

import torch

from nvalchemi_models._kernels.fastf32.validation import (
    INT32_MAX as _INT32_MAX,
)
from nvalchemi_models._kernels.fastf32.validation import (
    TENSOR_ALIGNMENT as _ALIGNMENT,
)


def _validate_activation(
    tensor: torch.Tensor,
    *,
    name: str,
    width: int,
) -> int:
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor")
    if tensor.dtype != torch.float32:
        raise TypeError(f"{name} must have dtype torch.float32")
    if tensor.ndim != 2 or int(tensor.shape[1]) != width:
        raise ValueError(f"{name} must have shape [rows, {width}]")
    if not tensor.is_cuda:
        raise ValueError(f"{name} must be a CUDA tensor")
    rows = int(tensor.shape[0])
    if rows <= 0:
        raise ValueError(f"{name} must contain at least one row")
    if tensor.requires_grad:
        raise ValueError(f"{name} must be detached from autograd")
    if not tensor.is_contiguous():
        raise ValueError(f"{name} must be contiguous")
    if tensor.data_ptr() % _ALIGNMENT:
        raise ValueError(f"{name} must be {_ALIGNMENT}-byte aligned")
    return rows


def _validate_planes(
    planes: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    *,
    shape: tuple[int, int],
    device: torch.device,
) -> None:
    for index, plane in enumerate(planes):
        name = f"weight_p{index}"
        if not isinstance(plane, torch.Tensor):
            raise TypeError(f"{name} must be a torch.Tensor")
        if plane.dtype != torch.bfloat16:
            raise TypeError(f"{name} must have dtype torch.bfloat16")
        if plane.ndim != 2 or tuple(int(value) for value in plane.shape) != shape:
            raise ValueError(f"{name} must have shape {list(shape)}")
        if not plane.is_cuda:
            raise ValueError(f"{name} must be a CUDA tensor")
        if plane.device != device:
            raise ValueError("activations and packed weight planes must share a CUDA device")
        if plane.requires_grad:
            raise ValueError(f"{name} must be frozen")
        if not plane.is_contiguous():
            raise ValueError(f"{name} must be contiguous")
        if plane.data_ptr() % _ALIGNMENT:
            raise ValueError(f"{name} must be {_ALIGNMENT}-byte aligned")


def _validate_flattened_range(rows: int, input_width: int, output_width: int) -> None:
    largest_width = max(input_width, output_width)
    if rows > _INT32_MAX // largest_width:
        raise ValueError("flattened activation address range exceeds signed int32")


def _as_rank3(tensor: torch.Tensor) -> torch.Tensor:
    rows, width = (int(value) for value in tensor.shape)
    return tensor.as_strided(
        (rows, width, 1),
        (*tensor.stride(), 0),
    )
