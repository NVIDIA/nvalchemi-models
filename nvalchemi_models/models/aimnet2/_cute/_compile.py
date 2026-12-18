# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compact tensor descriptors for shape-dynamic AIMNet2 CuTe launchers."""

from __future__ import annotations

import cutlass
from cutlass import cute

from ._dispatch import _INT32_MAX


def select_offset_type(rows: int, capacity: int) -> type[cutlass.Integer]:
    """Select offsets for the largest moment or direction tensor in the batch.

    Pass the row count separately in this type. CuTe can narrow a flat tensor's
    length to int32 when reading shape[0], even with a 64-bit descriptor.
    """
    if rows * 1024 > _INT32_MAX or rows * capacity * 3 > _INT32_MAX:
        return cutlass.Int64
    return cutlass.Int32


def fake_flat_tensor(
    dtype: type[cutlass.Numeric], size: int | cute.SymInt | None = None
) -> cute.Tensor:
    """Describe flat storage, including tensors with more than INT32_MAX elements.

    Kernels must also widen the index before multiplying it by the row stride.
    The descriptor alone cannot prevent overflow in the address calculation.
    """
    return cute.runtime.make_fake_tensor(
        dtype, (cute.sym_int64() if size is None else size,), stride=(1,)
    )
