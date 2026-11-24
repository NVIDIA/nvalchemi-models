# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

"""Small graph-conditioning and tracing helpers shared by native models."""

from __future__ import annotations

import torch
from torch.fx._symbolic_trace import is_fx_symbolic_tracing
from torch.fx.experimental.proxy_tensor import get_proxy_mode

_INTEGER_DTYPES = (
    torch.uint8,
    torch.uint16,
    torch.uint32,
    torch.uint64,
    torch.int8,
    torch.int16,
    torch.int32,
    torch.int64,
)


def flatten_graph_conditioning(
    value: torch.Tensor,
    *,
    name: str,
    batch_size: int,
    device: torch.device,
    allow_scalar: bool = False,
) -> torch.Tensor:
    """Validate graph-conditioning shape, dtype, and device and return a flat view.

    Parameters
    ----------
    value : torch.Tensor
        Conditioning data shaped ``(B,)`` or ``(B, 1)``; when ``allow_scalar``
        is true, a scalar shared by the full batch is also accepted.
    name : str
        Field name used in error messages.
    batch_size : int
        Number of graph rows expected for batched conditioning.
    device : torch.device
        Device required for the conditioning tensor.
    allow_scalar : bool, default=False
        Whether a zero-dimensional shared value is accepted.

    Returns
    -------
    torch.Tensor
        A one-dimensional view. Scalars become a one-element view.

    Raises
    ------
    TypeError
        If ``value`` is not a tensor.
    ValueError
        If its shape, dtype, or device is unsupported.
    """
    if not isinstance(value, torch.Tensor):
        raise TypeError(f"{name} must be a tensor")
    if allow_scalar and value.ndim == 0:
        flattened = value.reshape(1)
    elif value.ndim == 1 and value.shape[0] == batch_size:
        flattened = value
    elif value.ndim == 2 and value.shape == (batch_size, 1):
        flattened = value[:, 0]
    else:
        expected = "a scalar, (B,), or (B, 1)" if allow_scalar else "(B,) or (B, 1)"
        raise ValueError(f"{name} must have shape {expected}")
    if (
        value.dtype == torch.bool
        or value.is_complex()
        or not (value.is_floating_point() or value.dtype in _INTEGER_DTYPES)
    ):
        raise ValueError(f"{name} must use an integer or floating-point dtype")
    if value.device != device:
        raise ValueError(f"{name} must be on the same device as the model")
    return flattened


def skip_eager_validation() -> bool:
    """Return whether value-dependent eager checks must be skipped during capture.

    Returns
    -------
    bool
        Whether eager checks that inspect tensor values must be skipped.
    """
    if torch.compiler.is_compiling():
        return True
    if torch.jit.is_tracing():
        return True
    if is_fx_symbolic_tracing():
        return True
    if get_proxy_mode() is not None:
        return True
    return False
