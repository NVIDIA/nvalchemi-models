# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0
"""Compact index storage; flattened tensor addresses remain 64-bit."""

from __future__ import annotations

import torch
from torch import Tensor


def compact_indices(indices: Tensor, *, name: str) -> Tensor:
    """Keep native int32 tensors and range-check legacy int64 before narrowing."""
    if indices.dtype == torch.int32:
        return indices
    if indices.dtype != torch.int64:
        raise ValueError(f"{name} must have dtype int32 or int64")
    torch._assert_async(
        torch.all((indices >= -(1 << 31)) & (indices < (1 << 31))),
        f"{name} exceeds the int32 index range",
    )
    return indices.to(torch.int32)
