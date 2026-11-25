# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Developed using AIMNetCentral source as an implementation reference:
# https://github.com/isayevlab/aimnetcentral
# Upstream provenance and retained notices: .licenses/Third_party_attr_source.txt.

"""Topology-neutral scalar/vector moment projections."""

from __future__ import annotations

import torch

__all__ = ("scalar_vector_invariants",)


def scalar_vector_invariants(
    moments: torch.Tensor,
    projection: torch.Tensor,
) -> torch.Tensor:
    """Flatten scalar moments and append squared projected vector invariants.

    Parameters
    ----------
    moments : torch.Tensor
        Per-node local moments with scalar values in the final axis at index zero
        and Cartesian vector components at indices one through three.
    projection : torch.Tensor
        Coefficients that project the vector-moment radial axis.

    Returns
    -------
    torch.Tensor
        Concatenated scalar moments and rotation-invariant projected-vector
        magnitudes, flattened per node.

    """
    scalar_moments = moments[..., 0].flatten(start_dim=1)
    vector_moments = moments[..., 1:4]
    projected_vectors = torch.einsum("ncrd,crv->ncvd", vector_moments, projection)
    vector_invariants = projected_vectors.square().sum(dim=-1).flatten(start_dim=1)
    return torch.cat((scalar_moments, vector_invariants), dim=-1)
