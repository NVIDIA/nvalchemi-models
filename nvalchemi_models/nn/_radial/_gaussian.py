# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared shifted-Gaussian parameter construction helpers."""

import math
from collections.abc import Sequence
from typing import Literal

import torch


def uniform_shifted_gaussian_centers(
    start: float,
    cutoff: float,
    num_basis: int,
    *,
    endpoint: Literal["exclude", "include"] = "exclude",
    dtype: torch.dtype = torch.float32,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """Construct uniformly spaced shifted-Gaussian centers.

    The default takes the first ``num_basis`` values from a ``num_basis + 1``
    point interval, leaving the final center one spacing below ``cutoff``.
    ``endpoint="include"`` instead places centers at both interval endpoints.

    Parameters
    ----------
    start : float
        Lower radial-bound value.
    cutoff : float
        Upper radial bound used to infer center positions.
    num_basis : int
        Number of centers to construct.
    endpoint : {"exclude", "include"}, default="exclude"
        Whether the final center is one spacing below ``cutoff`` or equals it.
    dtype : torch.dtype, optional
        Output floating-point dtype. Default is ``torch.float32``.
    device : torch.device | str | None, optional
        Output device. Default is ``None``.

    Returns
    -------
    torch.Tensor
        Center positions with shape ``(num_basis,)``.

    Raises
    ------
    ValueError
        If the interval is invalid or ``num_basis`` is not positive.
    """
    if not 0 <= start < cutoff:
        raise ValueError("start must be non-negative and smaller than cutoff")
    if num_basis <= 0:
        raise ValueError("num_basis must be positive")
    if endpoint not in ("exclude", "include"):
        raise ValueError("endpoint must be 'exclude' or 'include'")
    if endpoint == "include" and num_basis < 2:
        raise ValueError("endpoint='include' requires at least two centers")
    if endpoint == "include":
        return torch.linspace(start, cutoff, num_basis, dtype=dtype, device=device)
    return torch.linspace(start, cutoff, num_basis + 1, dtype=dtype, device=device)[:-1]


def uniform_shifted_gaussian_width(
    start: float,
    cutoff: float,
    num_basis: int,
    *,
    endpoint: Literal["exclude", "include"] = "exclude",
    width_coefficient: float = 1.0,
    dtype: torch.dtype = torch.float32,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """Construct a Gaussian width for a uniform basis.

    Parameters
    ----------
    start : float
        Lower radial-bound value.
    cutoff : float
        Upper radial bound used to infer center spacing.
    num_basis : int
        Number of uniformly spaced basis functions.
    endpoint : {"exclude", "include"}, default="exclude"
        Center-spacing convention used by the basis.
    width_coefficient : float, default=1.0
        Positive coefficient in the inverse-square spacing width rule.
    dtype : torch.dtype, optional
        Output floating-point dtype. Default is ``torch.float32``.
    device : torch.device | str | None, optional
        Output device. Default is ``None``.

    Returns
    -------
    torch.Tensor
        Scalar width ``width_coefficient / spacing**2``.

    Raises
    ------
    ValueError
        If the interval is invalid or ``num_basis`` is not positive.
    """
    if not 0 <= start < cutoff:
        raise ValueError("start must be non-negative and smaller than cutoff")
    if num_basis <= 0:
        raise ValueError("num_basis must be positive")
    if endpoint not in ("exclude", "include"):
        raise ValueError("endpoint must be 'exclude' or 'include'")
    if endpoint == "include" and num_basis < 2:
        raise ValueError("endpoint='include' requires at least two centers")
    if not math.isfinite(width_coefficient) or width_coefficient <= 0:
        raise ValueError("width_coefficient must be positive")
    intervals = num_basis if endpoint == "exclude" else num_basis - 1
    return torch.tensor(
        width_coefficient * (intervals / (cutoff - start)) ** 2,
        dtype=dtype,
        device=device,
    )


def resolve_shifted_gaussian_parameters(
    start: float,
    cutoff: float,
    num_basis: int,
    *,
    centers: torch.Tensor | Sequence[float] | None = None,
    width: torch.Tensor | float | None = None,
    endpoint: Literal["exclude", "include"] = "exclude",
    width_coefficient: float = 1.0,
    dtype: torch.dtype = torch.float32,
    device: torch.device | str | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Resolve explicit or uniform-default Gaussian basis parameters.

    Explicit centers and width take precedence independently. Missing centers are
    placed uniformly from ``start`` to below ``cutoff`` when ``endpoint`` is
    ``"exclude"``, or through ``cutoff`` when it is ``"include"``. Missing width
    uses the corresponding uniform-basis formula.

    Parameters
    ----------
    start : float
        Lower radial-bound value used for inferred parameters.
    cutoff : float
        Upper radial bound used for inferred parameters; ``endpoint`` controls
        whether an inferred center equals this value.
    num_basis : int
        Required number of centers.
    centers : torch.Tensor | Sequence[float] | None, optional
        Explicit center positions. When ``None``, uniform centers are inferred.
    width : torch.Tensor | float | None, optional
        Explicit scalar or per-basis Gaussian width. When ``None``, the scalar
        uniform-basis width is inferred.
    endpoint : {"exclude", "include"}, default="exclude"
        Endpoint convention for inferred center positions and width spacing.
    width_coefficient : float, default=1.0
        Positive coefficient used when inferring the width.
    dtype : torch.dtype, optional
        Dtype used for explicit values and inferred tensors.
    device : torch.device | str | None, optional
        Device used for explicit values and inferred tensors.

    Returns
    -------
    tuple[torch.Tensor, torch.Tensor]
        Centers of shape ``(num_basis,)`` and a scalar or per-basis width.

    Raises
    ------
    ValueError
        If explicit center or width shapes are incompatible with ``num_basis``.
    """
    if centers is None:
        resolved_centers = uniform_shifted_gaussian_centers(
            start, cutoff, num_basis, endpoint=endpoint, dtype=dtype, device=device
        )
    else:
        resolved_centers = torch.as_tensor(centers, dtype=dtype, device=device)
        if resolved_centers.shape != (num_basis,):
            raise ValueError("centers must have shape (num_basis,)")
    if width is None:
        resolved_width = uniform_shifted_gaussian_width(
            start,
            cutoff,
            num_basis,
            endpoint=endpoint,
            width_coefficient=width_coefficient,
            dtype=dtype,
            device=device,
        )
    else:
        resolved_width = torch.as_tensor(width, dtype=dtype, device=device)
        if resolved_width.ndim > 1 or resolved_width.numel() not in (1, num_basis):
            raise ValueError("width must be scalar or contain one value per basis function")
    return resolved_centers, resolved_width


def shifted_gaussian_basis(
    distances: torch.Tensor, centers: torch.Tensor, width: torch.Tensor
) -> torch.Tensor:
    """Expand distances into shifted Gaussian features.

    Parameters
    ----------
    distances : torch.Tensor
        Distances with arbitrary leading shape.
    centers : torch.Tensor
        Gaussian center positions with shape ``(num_basis,)``.
    width : torch.Tensor
        Scalar or per-basis positive Gaussian width.

    Returns
    -------
    torch.Tensor
        Expanded features with shape ``(*distances.shape, num_basis)``.
    """
    return torch.exp(-width * (distances[..., None] - centers).square())
