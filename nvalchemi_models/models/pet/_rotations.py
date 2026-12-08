# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Rotational averaging over a fixed O(3) quadrature.

PET is not rotationally invariant by construction. Averaging its prediction
over a fixed set of orientations removes the orientation dependence up to a
chosen angular degree. The model rotates its neighbor vectors internally, so
forces and stress from autograd are rotated back automatically.
"""

from __future__ import annotations

__all__ = ("rotational_quadrature", "rotate_neighbors")

import dataclasses
import math

import torch

from nvalchemi_models.models.pet._neighbors import _PreparedNeighbors

# Orders supported by scipy.integrate.lebedev_rule.
# fmt: off
_LEBEDEV_ORDERS = (
    3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31, 35, 41,
    47, 53, 59, 65, 71, 77, 83, 89, 95, 101, 107, 113, 119, 125, 131,
)
# fmt: on

_INT32_MAX = torch.iinfo(torch.int32).max


def rotational_quadrature(l_max: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Build a weighted O(3) quadrature exact up to angular degree ``l_max``.

    Parameters
    ----------
    l_max : int
        Highest angular degree averaged out exactly, in ``[0, 131]``. ``0``
        averages over the identity and the inversion only.

    Returns
    -------
    rotations : torch.Tensor, shape (M, 3, 3), dtype float64
        Proper rotations followed by their inversions.
    weights : torch.Tensor, shape (M,), dtype float64
        Weights that sum to one. Some Lebedev rules have negative weights.

    Raises
    ------
    ValueError
        If ``l_max`` is outside ``[0, 131]``.
    ImportError
        If ``l_max > 0`` and SciPy 1.15 or newer is not installed.

    Notes
    -----
    The grid is a Lebedev rule on the sphere for the rotation axis times
    ``2 * l_max + 1`` evenly spaced in-plane angles, composed as ZYZ Euler
    rotations. Adding the inversion of every rotation extends it from SO(3)
    to O(3). This matches the quadrature used by PET's ASE calculator.

    The Lebedev rule comes from SciPy, imported only here. The model calls
    this once at construction, so SciPy is never used during evaluation.
    """
    if not 0 <= l_max <= _LEBEDEV_ORDERS[-1]:
        raise ValueError(f"l_max must lie in [0, {_LEBEDEV_ORDERS[-1]}]")
    if l_max == 0:
        proper = torch.eye(3, dtype=torch.float64)[None]
        proper_weights = torch.ones(1, dtype=torch.float64)
    else:
        try:
            from scipy.integrate import lebedev_rule
        except ImportError as error:
            raise ImportError(
                "rotational averaging needs SciPy 1.15 or newer for its Lebedev grids; "
                "install scipy"
            ) from error
        order = min(o for o in _LEBEDEV_ORDERS if o >= l_max)
        nodes, node_weights = lebedev_rule(order)
        nodes = torch.tensor(nodes.T, dtype=torch.float64).contiguous()
        node_weights = torch.tensor(node_weights, dtype=torch.float64)  # sum to 4*pi
        alpha = torch.atan2(nodes[:, 1], nodes[:, 0])[:, None]
        beta = torch.acos(nodes[:, 2].clamp(-1.0, 1.0))[:, None]
        num_inplane = 2 * l_max + 1
        gamma = torch.arange(num_inplane, dtype=torch.float64) * (2.0 * math.pi / num_inplane)
        ca, sa = alpha.cos(), alpha.sin()
        cb, sb = beta.cos(), beta.sin()
        cg, sg = gamma.cos(), gamma.sin()
        # Intrinsic ZYZ Euler rotations: Rz(alpha) @ Ry(beta) @ Rz(gamma).
        proper = torch.stack(
            (
                ca * cb * cg - sa * sg,
                -ca * cb * sg - sa * cg,
                (ca * sb).expand(-1, num_inplane),
                sa * cb * cg + ca * sg,
                -sa * cb * sg + ca * cg,
                (sa * sb).expand(-1, num_inplane),
                -sb * cg,
                sb * sg,
                cb.expand(-1, num_inplane),
            ),
            dim=-1,
        ).reshape(-1, 3, 3)
        proper_weights = (node_weights / (4.0 * math.pi * num_inplane)).repeat_interleave(
            num_inplane
        )

    rotations = torch.cat((proper, -proper), dim=0)
    weights = torch.cat((proper_weights, proper_weights)) / 2.0
    return rotations, weights


def rotate_neighbors(neighbors: _PreparedNeighbors, rotations: torch.Tensor) -> _PreparedNeighbors:
    """Stack one rotated copy of every atom per quadrature rotation.

    Parameters
    ----------
    neighbors : _PreparedNeighbors
        Prepared tensors for ``N`` atoms.
    rotations : torch.Tensor, shape (M, 3, 3)
        Rotation matrices.

    Returns
    -------
    _PreparedNeighbors
        Tensors for ``M * N`` atoms, rotation-major: copy ``r`` holds atoms
        ``r*N`` to ``(r+1)*N - 1``. Only the vectors in
        ``geometry_features`` are rotated. Distances, cutoff factors, biases
        and neighbor species do not change under rotation and are repeated,
        and ``reverse_index`` is offset so each copy pairs within itself.

    Raises
    ------
    ValueError
        If ``M * N * K`` exceeds the int32 range of ``reverse_index``.
    """
    num_rotations = rotations.shape[0]
    num_atoms, max_neighbors = neighbors.cutoff_factors.shape
    if num_rotations * num_atoms * max_neighbors > _INT32_MAX:
        raise ValueError("rotational averaging exceeds the int32 neighbor-slot range")

    def repeat(tensor: torch.Tensor) -> torch.Tensor:
        return tensor.expand(num_rotations, *tensor.shape).flatten(0, 1)

    geometry = neighbors.geometry_features
    # v' = R v for every slot, stored as [M, N, K, 3].
    rotated = torch.einsum("rab,nkb->rnka", rotations, geometry[..., :3])
    distances = geometry[..., 3:].expand(num_rotations, *geometry.shape[:-1], 1)
    offsets = torch.arange(num_rotations, dtype=torch.int32, device=geometry.device) * (
        num_atoms * max_neighbors
    )
    return dataclasses.replace(
        neighbors,
        neighbor_species=repeat(neighbors.neighbor_species),
        cutoff_factors=repeat(neighbors.cutoff_factors),
        attention_bias=repeat(neighbors.attention_bias),
        geometry_features=torch.cat((rotated, distances), dim=-1).flatten(0, 1),
        reverse_index=(offsets[:, None] + neighbors.reverse_index[None, :]).flatten(),
    )
