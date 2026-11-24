# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# The edge-to-+Y quaternion construction in `_quaternion_to_y_axis` and its
# use in `SO3WignerRotation.forward` are adapted from fairchem at commit
# bb0a062a9a08d8b3ad3995aca5b9765e07804990 (fairchem_core-2.22.0):
# https://github.com/facebookresearch/fairchem/tree/bb0a062a9a08d8b3ad3995aca5b9765e07804990/src/fairchem/core/models/uma/common/quaternion
# Sources: quaternion_utils.py and wigner_d_hybrid.py. This implementation combines
# the two chart functions and smoothstep and uses an explicit roll angle.
# The marked portions retain the upstream MIT terms; NVIDIA additions are
# Apache-2.0. See .licenses/Third_party_attr_source.txt, "fairchem rotation".

"""Real SO(3) Wigner matrices for rotations that align vectors with +Y."""

from __future__ import annotations

import math

import cuequivariance as cue
import torch
from torch import nn
from torch.nn import functional as F

from nvalchemi_models.nn._spherical_layout import validate_degrees

__all__ = ("SO3WignerRotation",)


_RANK2_BASIS_VALUES = (
    ((0.0, 0.0, 1.0 / math.sqrt(2.0)), (0.0, 0.0, 0.0), (1.0 / math.sqrt(2.0), 0.0, 0.0)),
    ((0.0, 1.0 / math.sqrt(2.0), 0.0), (1.0 / math.sqrt(2.0), 0.0, 0.0), (0.0, 0.0, 0.0)),
    (
        (-1.0 / math.sqrt(6.0), 0.0, 0.0),
        (0.0, 2.0 / math.sqrt(6.0), 0.0),
        (0.0, 0.0, -1.0 / math.sqrt(6.0)),
    ),
    ((0.0, 0.0, 0.0), (0.0, 0.0, 1.0 / math.sqrt(2.0)), (0.0, 1.0 / math.sqrt(2.0), 0.0)),
    ((-1.0 / math.sqrt(2.0), 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 1.0 / math.sqrt(2.0))),
)


# SPDX-SnippetBegin
# SPDX-License-Identifier: Apache-2.0 AND MIT
# SPDX-SnippetCopyrightText: Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-SnippetCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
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


# SPDX-SnippetEnd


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


class SO3WignerRotation(nn.Module):
    """Compute source-convention real Wigner matrices for nonzero vectors.

    ``vectors`` has shape ``[N, 3]`` and ``gamma`` has shape ``[N]``; the
    returned vector-to-``+Y`` and inverse matrices each have shape ``[E,K,K]``,
    where ``K=(lmax+1)**2``. The nonzero vector is rotated to ``+Y`` with a
    piecewise-smooth two-chart quaternion construction. Its chart/sign boundary
    can change the selected frame discontinuously, so derivatives are local to
    the chosen branch and finite differences must not cross that boundary. An
    explicit ``gamma`` applies the Y-axis roll; no train/eval mode or random
    policy is captured here.
    For l=2, the real basis is ``(xz, xy, 2*y*y-x*x-z*z, yz, z*z-x*x)`` with
    orthonormal traceless quadratic components. The output dtype follows
    ``vectors``. Zero-length vector directions are undefined; empty vector tensors
    are supported.

    Parameters
    ----------
    lmax : int
        Maximum rotation degree, supported from zero through four.
    """

    def __init__(self, lmax: int) -> None:
        super().__init__()
        validate_degrees(lmax)
        if lmax > 4:
            raise ValueError("SO3WignerRotation supports lmax up to 4")
        self.lmax = lmax
        if lmax >= 2:
            self.register_buffer(
                "_rank2_basis",
                torch.tensor(_RANK2_BASIS_VALUES, dtype=torch.float64),
                persistent=False,
            )
        else:
            self.register_buffer(
                "_rank2_basis", torch.empty((0, 3, 3), dtype=torch.float64), persistent=False
            )

        for degree in range(3, lmax + 1):
            self.register_buffer(f"_cg_l{degree}", self._coupling(degree), persistent=False)

    @staticmethod
    def _coupling(degree: int, device: torch.device | None = None) -> torch.Tensor:
        """Return orthonormal real CG columns for ``(degree-1) x 1 -> degree``."""
        coefficients = cue.clebsch_gordan(cue.SO3(degree - 1), cue.SO3(1), cue.SO3(degree))[0]
        return torch.tensor(coefficients, dtype=torch.float64, device=device)

    def _apply(self, fn):
        """Move constants with the module while retaining their FP64 values.

        Parameters
        ----------
        fn : callable
            Device or dtype conversion applied by ``torch.nn.Module``.

        Returns
        -------
        SO3WignerRotation
            This module after moving its buffers, with its fixed rotation coefficients
            restored to float64.
        """
        super()._apply(fn)
        if self.lmax >= 2:
            self._rank2_basis = torch.tensor(
                _RANK2_BASIS_VALUES,
                dtype=torch.float64,
                device=self._rank2_basis.device,
            )
        for degree in range(3, self.lmax + 1):
            name = f"_cg_l{degree}"
            setattr(self, name, self._coupling(degree, getattr(self, name).device))
        return self

    def forward(
        self,
        vectors: torch.Tensor,
        gamma: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return vector-to-``+Y`` and inverse real Wigner matrices.

        Parameters
        ----------
        vectors : torch.Tensor
            Vectors with shape ``(N, 3)`` and a floating-point dtype.
        gamma : torch.Tensor
            Y-axis roll angle for each vector with shape ``(N,)``.

        Returns
        -------
        tuple of torch.Tensor
            Vector-to-``+Y`` matrices and their transposed inverses, each with
            shape ``(N, K, K)``, where ``K = (lmax + 1)**2``. Both outputs use
            the dtype and device of ``vectors``.

        Raises
        ------
        ValueError
            If vector and angle shapes do not match or inputs are on different
            devices.
        TypeError
            If ``vectors`` is not floating point.
        """
        if vectors.ndim != 2 or vectors.shape[-1] != 3:
            raise ValueError("vectors must have shape (E, 3)")
        if gamma.shape != (vectors.shape[0],):
            raise ValueError("gamma must have shape (E,)")
        if not vectors.is_floating_point():
            raise TypeError("vectors must have a floating-point dtype")
        if gamma.device != vectors.device:
            raise ValueError("gamma and vectors must be on the same device")

        # SPDX-SnippetBegin
        # SPDX-License-Identifier: Apache-2.0 AND MIT
        # SPDX-SnippetCopyrightText: Copyright (c) Meta Platforms, Inc. and affiliates.
        # SPDX-SnippetCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
        directions = F.normalize(vectors, dim=-1)
        vector_to_y = _quaternion_to_y_axis(directions)
        gamma = gamma.to(dtype=vectors.dtype)
        half_gamma = gamma / 2.0
        q_gamma = torch.stack(
            (
                half_gamma.cos(),
                torch.zeros_like(gamma),
                half_gamma.sin(),
                torch.zeros_like(gamma),
            ),
            dim=-1,
        )
        rotation = _rotation_from_quaternion(_quaternion_multiply(q_gamma, vector_to_y))
        # SPDX-SnippetEnd

        size = (self.lmax + 1) ** 2
        wigner = vectors.new_zeros((vectors.shape[0], size, size))
        wigner[:, 0, 0] = 1.0
        if self.lmax >= 1:
            wigner[:, 1:4, 1:4] = rotation
        if self.lmax >= 2:
            basis = self._rank2_basis.to(device=vectors.device, dtype=vectors.dtype)
            rotated_basis = rotation[:, None] @ basis[None] @ rotation.mT[:, None]
            degree_two = torch.einsum("iab,ejab->eij", basis, rotated_basis)
            wigner[:, 4:9, 4:9] = degree_two
            previous_rotation = degree_two
            for degree in range(3, self.lmax + 1):
                coupling = getattr(self, f"_cg_l{degree}").to(dtype=vectors.dtype)
                # C has orthonormal columns: D_l = C.T @ (D_(l-1) tensor-product D_1) @ C.
                # a,b index degree-(l-1), i,j degree-one, and k,l degree-l bases;
                # e indexes edges. Apply D_1, then D_(l-1), then project with C.T.
                vector_rotated_coupling = torch.einsum("eij,bjl->ebil", rotation, coupling)
                rotated_coupling = torch.einsum(
                    "eab,ebil->eail", previous_rotation, vector_rotated_coupling
                )
                previous_rotation = torch.einsum("aik,eail->ekl", coupling, rotated_coupling)
                wigner[:, degree**2 : (degree + 1) ** 2, degree**2 : (degree + 1) ** 2] = (
                    previous_rotation
                )
        inverse = wigner.mT.contiguous()
        return wigner, inverse
