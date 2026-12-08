# SPDX-FileCopyrightText: Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: MIT AND Apache-2.0

"""Quaternion helpers adapted from FairChem.

Origin: FairChem release ``fairchem_core-2.22.0``,
commit ``bb0a062a9a08d8b3ad3995aca5b9765e07804990``,
``src/fairchem/core/models/uma/common/quaternion/quaternion_utils.py`` and
``src/fairchem/core/models/uma/common/quaternion/wigner_d_custom_kernels.py``.
The inherited MIT license is reproduced in ``.licenses/FairChem-MIT.txt``.
"""

from __future__ import annotations

import torch
from torch.nn import functional as F


def _quaternion_to_y_axis(vector: torch.Tensor) -> torch.Tensor:
    """Build a two-chart quaternion rotating a nonzero vector direction to +Y.

    Parameters
    ----------
    vector : torch.Tensor
        Normalized vector directions with shape ``(..., 3)``.

    Returns
    -------
    torch.Tensor
        Unit quaternions in ``(w, x, y, z)`` order with shape ``(..., 4)``.
    """
    ex, ey, ez = vector.unbind(dim=-1)
    q1 = torch.stack((1.0 + ey, -ez, torch.zeros_like(ex), ex), dim=-1)
    q2 = torch.stack((-ez, 1.0 - ey, ex, torch.zeros_like(ex)), dim=-1)
    eps = torch.finfo(vector.dtype).eps
    q1 = q1 / q1.square().sum(dim=-1, keepdim=True).clamp_min(eps).sqrt()
    q2 = q2 / q2.square().sum(dim=-1, keepdim=True).clamp_min(eps).sqrt()

    t = ((ey + 0.9) / 1.8).clamp(0.0, 1.0)
    t_eps = torch.finfo(t.dtype).eps
    numerator = 2.0 * t - 1.0
    denominator = (t * (1.0 - t)).clamp_min(t_eps)
    blend = torch.sigmoid(numerator / denominator)
    blend = torch.where(t < t_eps, torch.zeros_like(blend), blend)
    blend = torch.where(t > 1.0 - t_eps, torch.ones_like(blend), blend)

    dot = (q2 * q1).sum(dim=-1, keepdim=True)
    q2 = torch.where(dot < 0, -q2, q2)
    blend = blend.unsqueeze(-1)
    return F.normalize((1.0 - blend) * q2 + blend * q1, dim=-1)


def _quaternion_multiply(first: torch.Tensor, second: torch.Tensor) -> torch.Tensor:
    """Compute the Hamilton product in ``(w, x, y, z)`` order.

    Parameters
    ----------
    first : torch.Tensor
        Left quaternion tensor with shape ``(..., 4)``.
    second : torch.Tensor
        Right quaternion tensor with shape ``(..., 4)``.

    Returns
    -------
    torch.Tensor
        Product quaternion with shape ``(..., 4)``.
    """
    w1, x1, y1, z1 = first.unbind(dim=-1)
    w2, x2, y2, z2 = second.unbind(dim=-1)
    return torch.stack(
        (
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ),
        dim=-1,
    )


def _rotation_from_quaternion(quaternion: torch.Tensor) -> torch.Tensor:
    """Return the Cartesian ``l=1`` rotation matrix for a unit quaternion.

    Parameters
    ----------
    quaternion : torch.Tensor
        Unit quaternions in ``(w, x, y, z)`` order with shape ``(..., 4)``.

    Returns
    -------
    torch.Tensor
        Cartesian rotation matrices with shape ``(..., 3, 3)``.
    """
    w, x, y, z = quaternion.unbind(dim=-1)
    x2, y2, z2 = x.square(), y.square(), z.square()
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    row0 = torch.stack((1 - 2 * (y2 + z2), 2 * (xy - wz), 2 * (xz + wy)), dim=-1)
    row1 = torch.stack((2 * (xy + wz), 1 - 2 * (x2 + z2), 2 * (yz - wx)), dim=-1)
    row2 = torch.stack((2 * (xz - wy), 2 * (yz + wx), 1 - 2 * (x2 + y2)), dim=-1)
    return torch.stack((row0, row1, row2), dim=-2)
