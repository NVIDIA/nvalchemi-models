# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Per-atom periodic geometry and the direction-in-value channel layout (torch only).

:class:`LatticeGeom` is the geometry every periodic consumer reads: the list-attention kernels
(``list_fused_attention``), the disp-moment kernels, a rank's local column set
(``row0``), the vjp split and the dense torch references (``moments_reference``).
:func:`nvalchemi_models.models.chi._geometry.preprocess.build_lattice_geom` builds it once per forward.

:func:`dir_value_channels` / :func:`dir_value_channels_padded` give the channel count of the
``attn_dir_value`` pair monomials and of the kernels' zero-padded output tensor.

Torch only.
"""

from __future__ import annotations

import dataclasses

import torch

__all__ = [
    "DIR_VALUE_PAD",
    "LatticeGeom",
    "dir_value_channels",
    "dir_value_channels_padded",
    "wrap_positions",
    "wrap_shift",
]


@dataclasses.dataclass
class LatticeGeom:
    """Per-atom periodic geometry the lattice kernels consume.

    Everything is broadcast per ATOM (row atom's sample) exactly as
    :func:`nvalchemi_models.models.chi._geometry.preprocess.pairwise_disp_dist` does for the min-image
    kernel, so padding atoms (``sid = -1``) map to an identity cell with no PBC.
    ``amask``/``sid`` are int32 (converted once here, reused by every launch).
    """

    pos: torch.Tensor  # (P, N, 3)
    cell: torch.Tensor  # (P, N, 3, 3) rows = lattice vectors
    inv: torch.Tensor  # (P, N, 3, 3) inverse cell
    pbc: torch.Tensor  # (P, N, 3) 0/1 in pos.dtype
    amask: torch.Tensor  # (P, N) int32
    sid: torch.Tensor  # (P, N) int32
    # Gradient EFS heads: ``pos`` / ``cell`` are differentiable inputs (forces / stress). Set
    # explicitly by ``preprocess.build_lattice_geom`` and the vjp split, because inside a
    # ``torch.func`` transform or a Dynamo trace ``requires_grad`` is not a reliable signal.
    differentiable: bool = False
    # A rank's LOCAL columns (distributed column split): the geometry is a rank's column set and the rank's own rows
    # are ``[row0, row0 + n_owned)`` of it (consumers that compute every row and keep the owned ones slice here).
    row0: int | None = None

    @property
    def num_atoms(self) -> int:
        return int(self.pos.shape[1])


_DIR_VALUE_CHANNELS = {1: 3, 2: 9, 3: 19, 4: 34}
# The kernel's output is padded to a multiple of this many channels (zeros): with C = 19 the
# attention-weighted contraction fell into an ``align1`` cutlass GEMM and its backward into a
# magma sgemm; 24 keeps every operand 16-byte aligned.
DIR_VALUE_PAD = 8


def dir_value_channels(lmax: int) -> int:
    """Monomial channels of the i -> j displacement up to degree ``lmax``: 3 / 9 / 19 / 34 (degree 4 on the list path only)."""
    try:
        return _DIR_VALUE_CHANNELS[int(lmax)]
    except KeyError:
        raise ValueError(f"attn_dir_value_lmax must be 1, 2, 3 or 4; got {lmax}") from None


def dir_value_channels_padded(lmax: int) -> int:
    """Channels of the kernel's (zero-padded) output tensor: ``dir_value_channels`` rounded up to a multiple of 8."""
    c = dir_value_channels(lmax)
    return ((c + DIR_VALUE_PAD - 1) // DIR_VALUE_PAD) * DIR_VALUE_PAD


def wrap_shift(
    pos: torch.Tensor, cell: torch.Tensor, pbc: torch.Tensor, sample_id: torch.Tensor | None = None
) -> torch.Tensor:
    """The fp64 lattice translation ``n . cell`` (``n = floor(frac)`` on the periodic axes) that takes every position into its home cell: shape
    ``(M, 3)`` fp64 for the flattened ``pos`` (zero on non-periodic axes, singular cells and padding rows). See :func:`wrap_positions` for the layouts.
    ``pos - shift`` is the wrapped position; a caller that must hold ``n`` fixed over several calls (an epoch's reused neighbour lists) keeps the shift."""
    single = sample_id is None
    if single:
        flat, cells, pbcs = pos.reshape(-1, 3), cell.reshape(1, 3, 3), pbc.reshape(1, 3)
        idx, live = torch.zeros(flat.shape[0], dtype=torch.long, device=pos.device), None
    else:
        flat, cells, pbcs = pos.reshape(-1, 3), cell.reshape(-1, 3, 3), pbc.reshape(-1, 3)
        sid = sample_id.reshape(-1)
        idx, live = sid.clamp(min=0).long(), sid >= 0
    c64 = cells.to(torch.float64)
    a, b, c = c64[:, 0], c64[:, 1], c64[:, 2]
    bc, ca, ab = torch.cross(b, c, dim=-1), torch.cross(c, a, dim=-1), torch.cross(a, b, dim=-1)
    det = (a * bc).sum(-1)
    scale = a.norm(dim=-1) * b.norm(dim=-1) * c.norm(dim=-1)
    usable = (det.abs() > 1e-6 * scale) & pbcs.to(torch.bool).any(
        -1
    )  # the closed-form inverse (elementwise: capturable in a CUDA graph)
    inv = (
        torch.stack([bc, ca, ab], dim=-1)
        / torch.where(usable, det, torch.ones_like(det))[:, None, None]
    )
    axes = pbcs.to(torch.bool) & usable[:, None]
    axes = axes[idx] if live is None else axes[idx] & live[:, None]
    frac = torch.einsum(
        "md,mde->me",
        flat.to(torch.float64),
        torch.where(usable[:, None, None], inv, torch.zeros_like(inv))[idx],
    )
    return torch.einsum("me,mef->mf", torch.floor(frac) * axes, c64[idx])


def wrap_positions(
    pos: torch.Tensor, cell: torch.Tensor, pbc: torch.Tensor, sample_id: torch.Tensor | None = None
) -> torch.Tensor:
    """Positions translated by LATTICE VECTORS into the home cell (fractional coordinates in [0, 1) on the periodic axes), computed in fp64 and cast
    back to ``pos.dtype``: a new tensor, the input is never modified. The fp32 geometry kernels form ``r_j - r_i + n . cell`` from raw positions, whose
    rounding error grows linearly with ``|x|`` (periodic force error 1.2e-4 eV/A one cell away, 1.7e-3 at fifty); inside one cell it does not.

    Every periodic function (energy, forces, stress) is unchanged by a lattice translation of one atom, so the outputs of a wrapped call equal the
    unwrapped call's up to that rounding; the shift ``n = floor(frac)`` is an integer taken without gradient (``pos_w = pos - n . cell`` keeps
    d pos_w / d pos = 1 and, under a strain applied to ``pos`` and ``cell`` together, the same energy derivative). Atoms already inside the cell
    are returned bit for bit (n = 0). Non-periodic axes, singular cells (the sentinel samples of ``cell_geometry``) and padding (``sample_id < 0``)
    are left alone.

    Layouts: ``pos (P, N, 3)`` + ``cell (S, 3, 3)`` + ``pbc (S, 3)`` + ``sample_id (P, N)`` (packed batch), or ``pos (N, 3)`` + ``cell (3, 3)`` +
    ``pbc (3,)`` (one system; ``sample_id`` omitted). No host sync, safe inside a CUDA-graph capture."""
    return (
        (pos.reshape(-1, 3).to(torch.float64) - wrap_shift(pos, cell, pbc, sample_id))
        .to(pos.dtype)
        .reshape(pos.shape)
    )
