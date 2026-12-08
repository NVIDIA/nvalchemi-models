# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

"""Shared host validation and tensor layouts for native dual-radial schedules."""

from __future__ import annotations

import torch

from nvalchemi_models._kernels.fastf32.runtime import (
    validate_cuda_tensor as _validate_tensor,
)
from nvalchemi_models._kernels.fastf32.validation import (
    TENSOR_ALIGNMENT as _ALIGNMENT,
)

_PATH_WIDTH = 128


def validate_packed_weights(
    weight_big: torch.Tensor,
    weight_small: torch.Tensor,
    *,
    device: torch.device,
    packed_weight_blocks: int,
) -> None:
    for name, tensor, groups in (
        ("weight_big", weight_big, packed_weight_blocks),
        ("weight_small", weight_small, 2 * packed_weight_blocks),
    ):
        _validate_tensor(tensor, name=name, dtype=torch.bfloat16, ndim=3)
        if tuple(tensor.shape) != (groups, _PATH_WIDTH, _PATH_WIDTH):
            raise ValueError(f"{name} must have shape [{groups}, 128, 128]")
        if tensor.device != device:
            raise ValueError("packed weights and activations must share a device")
        if tensor.requires_grad:
            raise ValueError("packed dual-radial weights must be frozen")
        if tensor.data_ptr() % _ALIGNMENT:
            raise ValueError(f"{name} must be {_ALIGNMENT}-byte aligned")


def as_nkg(weight_gnk: torch.Tensor, *, packed_weight_blocks: int) -> torch.Tensor:
    return weight_gnk.as_strided(
        (_PATH_WIDTH, _PATH_WIDTH, packed_weight_blocks),
        (_PATH_WIDTH, 1, _PATH_WIDTH * _PATH_WIDTH),
    )


def as_three_nkg(
    weight_big: torch.Tensor,
    weight_small: torch.Tensor,
    *,
    packed_weight_blocks: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return (
        as_nkg(weight_big, packed_weight_blocks=packed_weight_blocks),
        as_nkg(weight_small[:packed_weight_blocks], packed_weight_blocks=packed_weight_blocks),
        as_nkg(weight_small[packed_weight_blocks:], packed_weight_blocks=packed_weight_blocks),
    )


def as_rank3(tensor: torch.Tensor) -> torch.Tensor:
    rows, width = tensor.shape
    return tensor.as_strided((rows, width, 1), (*tensor.stride(), 0))


def forward_fake_tensors(
    layouts: tuple[tuple[int, ...], ...],
    *,
    input_width: int,
    edge_width: int,
    message_width: int,
    output_width: int,
    packed_weight_blocks: int,
):
    """Build the shared forward ABI only on a native compilation cache miss."""
    import cutlass
    import cutlass.cute as cute
    from cutlass.cute.runtime import make_fake_tensor

    rows = cute.sym_int32()
    shapes = (
        (rows, input_width, 1),
        (_PATH_WIDTH, _PATH_WIDTH, packed_weight_blocks),
        (_PATH_WIDTH, _PATH_WIDTH, packed_weight_blocks),
        (_PATH_WIDTH, _PATH_WIDTH, packed_weight_blocks),
        (rows, edge_width, 1),
        (rows, message_width, 1),
        (output_width,),
    )
    dtypes = (
        cutlass.Float32,
        cutlass.BFloat16,
        cutlass.BFloat16,
        cutlass.BFloat16,
        cutlass.Float32,
        cutlass.Float32,
        cutlass.Float32,
    )
    return tuple(
        make_fake_tensor(dtype, shape, strides, assumed_align=_ALIGNMENT)
        for dtype, shape, strides in zip(dtypes, shapes, layouts, strict=True)
    )
