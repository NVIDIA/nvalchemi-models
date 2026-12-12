# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# The edge-to-+Y construction uses the FairChem-derived helpers in
# _fairchem_quaternion.py, which documents the fairchem_core-2.22.0 sources.
# See .licenses/Third_party_attr_source.txt, "fairchem rotation", for the
# retained MIT notice.

"""Real SO(3) Wigner matrices for rotations that align vectors with +Y."""

from __future__ import annotations

import math

import cuequivariance as cue
import torch
from torch import nn
from torch.nn import functional as F

from nvalchemi_models.nn._o3._fairchem_quaternion import (
    _quaternion_multiply,
    _quaternion_to_y_axis,
    _rotation_from_quaternion,
)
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


def _degree_two_from_rotation(rotation: torch.Tensor) -> torch.Tensor:
    """Evaluate the traceless quadratic basis without tiny batched GEMMs.

    These are the expanded entries of ``<B_i, R B_j R.T>`` in the basis
    documented below. Elementwise expressions fuse in both derivative orders;
    no orthogonality simplification changes derivatives off the unit sphere.
    """
    a, b, c, d, e, f, g, h, i = rotation.flatten(-2).unbind(-1)
    aa, bb, cc = a.square(), b.square(), c.square()
    dd, ee, ff = d.square(), e.square(), f.square()
    gg, hh, ii = g.square(), h.square(), i.square()
    inv_sqrt3 = 1 / math.sqrt(3)
    inv_sqrt12 = 1 / math.sqrt(12)
    return torch.stack(
        (
            a * i + c * g,
            a * h + b * g,
            (-a * g + 2 * b * h - c * i) * inv_sqrt3,
            b * i + c * h,
            c * i - a * g,
            a * f + c * d,
            a * e + b * d,
            (-a * d + 2 * b * e - c * f) * inv_sqrt3,
            b * f + c * e,
            c * f - a * d,
            (2 * d * f - a * c - g * i) * inv_sqrt3,
            (2 * d * e - a * b - g * h) * inv_sqrt3,
            (aa - 2 * bb + cc - 2 * dd + 4 * ee - 2 * ff + gg - 2 * hh + ii) / 6,
            (2 * e * f - b * c - h * i) * inv_sqrt3,
            (aa - cc - 2 * dd + 2 * ff + gg - ii) * inv_sqrt12,
            d * i + f * g,
            d * h + e * g,
            (-d * g + 2 * e * h - f * i) * inv_sqrt3,
            e * i + f * h,
            f * i - d * g,
            g * i - a * c,
            g * h - a * b,
            (aa - 2 * bb + cc - gg + 2 * hh - ii) * inv_sqrt12,
            h * i - b * c,
            (aa - cc - gg + ii) / 2,
        ),
        dim=-1,
    ).unflatten(-1, (5, 5))


class SO3WignerRotation(nn.Module):
    """Compute source-convention real Wigner matrices for nonzero vectors.

    ``vectors`` has shape ``[N, 3]`` and optional ``gamma`` has shape ``[N]``.
    The returned vector-to-``+Y`` and inverse matrices each have shape ``[E,K,K]``,
    where ``K=(lmax+1)**2``. The nonzero vector is rotated to ``+Y`` with a
    piecewise-smooth two-chart quaternion construction. Its chart/sign boundary
    can change the selected frame discontinuously, so derivatives are local to
    the chosen branch and finite differences must not cross that boundary. An
    explicit ``gamma`` applies the Y-axis roll. Omit it to skip the roll.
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

    def _blocks(
        self, vectors: torch.Tensor, gamma: torch.Tensor | None
    ) -> tuple[torch.Tensor, ...]:
        """Build shared degree blocks for dense and compact representations."""
        if vectors.ndim != 2 or vectors.shape[-1] != 3:
            raise ValueError("vectors must have shape (E, 3)")
        if gamma is not None and gamma.shape != (vectors.shape[0],):
            raise ValueError("gamma must have shape (E,)")
        if not vectors.is_floating_point():
            raise TypeError("vectors must have a floating-point dtype")
        if gamma is not None and gamma.device != vectors.device:
            raise ValueError("gamma and vectors must be on the same device")

        # SPDX-SnippetBegin
        # SPDX-License-Identifier: MIT AND Apache-2.0
        # SPDX-SnippetCopyrightText: Copyright (c) Meta Platforms, Inc. and affiliates.
        # SPDX-SnippetCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
        directions = F.normalize(vectors, dim=-1)
        vector_to_y = _quaternion_to_y_axis(directions)
        if gamma is not None:
            half_gamma = gamma.to(dtype=vectors.dtype) / 2.0
            q_gamma = torch.stack(
                (
                    half_gamma.cos(),
                    torch.zeros_like(half_gamma),
                    half_gamma.sin(),
                    torch.zeros_like(half_gamma),
                ),
                dim=-1,
            )
            vector_to_y = _quaternion_multiply(q_gamma, vector_to_y)
        rotation = _rotation_from_quaternion(vector_to_y)
        # SPDX-SnippetEnd

        blocks = [vectors.new_ones((vectors.shape[0], 1, 1))]
        if self.lmax >= 1:
            blocks.append(rotation)
        if self.lmax >= 2:
            previous_rotation = _degree_two_from_rotation(rotation)
            blocks.append(previous_rotation)
            for degree in range(3, self.lmax + 1):
                coupling = getattr(self, f"_cg_l{degree}").to(dtype=vectors.dtype)
                # Preserve the higher-degree CG recurrence from the dense interface.
                vector_rotated_coupling = torch.einsum("eij,bjl->ebil", rotation, coupling)
                rotated_coupling = torch.einsum(
                    "eab,ebil->eail", previous_rotation, vector_rotated_coupling
                )
                previous_rotation = torch.einsum("aik,eail->ekl", coupling, rotated_coupling)
                blocks.append(previous_rotation)
        return tuple(blocks)

    def forward(
        self,
        vectors: torch.Tensor,
        gamma: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return vector-to-``+Y`` and inverse real Wigner matrices.

        Parameters
        ----------
        vectors : torch.Tensor
            Vectors with shape ``(N, 3)`` and a floating-point dtype.
        gamma : torch.Tensor or None, optional
            Y-axis roll angle for each vector with shape ``(N,)``. The default
            skips the roll.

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
        blocks = self._blocks(vectors, gamma)
        size = (self.lmax + 1) ** 2
        wigner = vectors.new_zeros((vectors.shape[0], size, size))
        for degree, block in enumerate(blocks):
            start, width = degree * degree, 2 * degree + 1
            wigner[:, start : start + width, start : start + width] = block
        inverse = wigner.mT.contiguous()
        return wigner, inverse

    def compact(
        self, vectors: torch.Tensor, gamma: torch.Tensor | None = None, *, mmax: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Pack retained degree rows directly, avoiding a dense Wigner arena.

        Parameters
        ----------
        vectors : torch.Tensor
            Vectors with shape ``(N, 3)`` and a floating-point dtype.
        gamma : torch.Tensor or None, optional
            Y-axis roll angle for each vector with shape ``(N,)``. The default
            skips the roll.
        mmax : int
            Maximum retained local order, between zero and ``lmax``.

        Returns
        -------
        tuple of torch.Tensor
            Flattened retained rows and their transposes, concatenated in
            degree order. Each output has shape ``(N, W)`` with
            ``W = sum((2*min(l,mmax)+1)*(2*l+1) for l in range(lmax+1))``.
        """
        validate_degrees(self.lmax, mmax)
        # SPDX-SnippetBegin
        # SPDX-SnippetCopyrightText: Copyright (c) Meta Platforms, Inc. and affiliates.
        # SPDX-SnippetCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
        # SPDX-License-Identifier: MIT AND Apache-2.0
        # Compact flatten/transpose format adapted from axis_angle_wigner_hybrid
        # src/fairchem/core/models/uma/common/quaternion/wigner_d_hybrid.py,
        # compact_l2 branch in FairChem release fairchem_core-2.23.0,
        # commit db9b17fc6eff8bd167fc2174fddc8f43bab34629.
        # NVIDIA generalized the packing to retained rows and additional degrees.
        # See .licenses/FairChem-MIT.txt for the inherited MIT license.
        forward_blocks, inverse_blocks = [], []
        for degree, block in enumerate(self._blocks(vectors, gamma)):
            retained = min(degree, mmax)
            rows = block[:, degree - retained : degree + retained + 1, :]
            forward_blocks.append(rows.flatten(1))
            inverse_blocks.append(rows.transpose(1, 2).flatten(1))
        return torch.cat(forward_blocks, dim=1), torch.cat(inverse_blocks, dim=1)
        # SPDX-SnippetEnd
