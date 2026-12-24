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

"""Shared machinery for the periodic-cell *setting invariance* contract."""

from __future__ import annotations

import dataclasses
import math
import sys

import numpy as np
import torch

from nvalchemi_models.models.chi._geometry.cell import canonicalize_cell, regularize_cell
from nvalchemi_models.models.chi._geometry.preprocess import (
    _pairwise_disp_dist_dense,
    _per_atom_cell_tensors,
    _regularize_cell_and_pbc,
    lattice_pair_images,
)
from nvalchemi_models.models.chi._inputs.batch import ChiBatch

DATASET = "test_ds"
MODES = ("list",)  # a harness label: the level-B model's geometry is the lattice-image list
LEVEL_B_HEAD_DIM = 16
# The 27-image minimum-image search (``pairwise_disp_dist``) can miss the true
# nearest image in a skewed, non-reduced basis: the model input itself (dist/disp)
# then depends on the setting.
MIN_IMAGE_REASON = "non-reduced skewed cell: the min-image geometry is setting-dependent; data.canonical_cell fixes it"
# The lattice-image list (every image inside the cutoff).
LIST_REASON = "non-reduced skewed cell: the image list's shift box clamps (|n| <= 8); data.canonical_cell fixes it"
LEVEL_B_LIST_CUTOFF = 6.0  # the tiny model's envelope_cutoff_max (tests/conftest.py)
EPS_LADDER = (1e-2, 1e-3, 1e-4)  # strain / rattle continuity ladder
# Lattice constant of rock-salt MgO (4.21 A) rounded to 4 + 27/128 so it is fp32-exact.
A_CUBIC = 4.2109375
# Generic decoration: every family is rattled by this (A) before use. Ideal
# rock-salt / hcp positions sit at fractional 0, 1/2, 1/3, so they are blind to
# sign-flip relabellings (symmetric positions), and pairs
# at exactly half a lattice vector make the minimum-image displacement ambiguous
# with a setting-dependent tie-break. Neither is what this suite is about.
DECORATION_RATTLE = 0.05


def dyadic(x: torch.Tensor | float, bits: int = 10) -> torch.Tensor:
    """Round to a multiple of ``2**-bits`` -> exactly representable in fp32 for |x| < 2**(24-bits)."""
    scale = float(2**bits)
    return torch.round(torch.as_tensor(x, dtype=torch.float64) * scale) / scale


def fp32_value(x: float) -> float:
    """``x`` rounded to the nearest fp32 (as a python float)."""
    return float(torch.tensor(x, dtype=torch.float32).item())


# ---------------------------------------------------------------------------
# Structures
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class Structure:
    """One periodic (or molecular) sample: Cartesian positions + row-vector cell."""

    name: str
    atomic_numbers: torch.Tensor  # (N,) long
    pos: torch.Tensor  # (N, 3) float64, Cartesian
    cell: torch.Tensor  # (3, 3) float64, rows = lattice vectors (zeros for molecules)
    pbc: torch.Tensor  # (3,) bool
    # Which KNOWN defect a canonical=True relabelling failure of this family is
    # attributed to (see the test modules' docstrings): "a" symmetric lattice,
    # "c" Niggli epsilon dead band, "" none expected.
    defect_hint: str = ""

    @property
    def natoms(self) -> int:
        return int(self.atomic_numbers.numel())

    def replace(self, **changes) -> Structure:
        return dataclasses.replace(self, **changes)

    def relabelled(self, U: torch.Tensor, name: str | None = None) -> Structure:
        """Same lattice, new basis ``cell' = U @ cell`` (``U`` integer, ``det = +-1``); positions untouched."""
        U = torch.as_tensor(U, dtype=torch.float64)
        det = round(float(torch.linalg.det(U)))
        assert abs(det) == 1, f"U must be unimodular, got det={det}"
        return self.replace(cell=U @ self.cell, name=name or f"{self.name}[U]")

    def translated(self, t: torch.Tensor) -> Structure:
        return self.replace(pos=self.pos + torch.as_tensor(t, dtype=torch.float64))

    def affine(self, F: torch.Tensor) -> Structure:
        """Apply the linear map ``F`` to positions AND cell (strain, rotation): ``x -> x @ F``."""
        F = torch.as_tensor(F, dtype=torch.float64)
        return self.replace(pos=self.pos @ F, cell=self.cell @ F)

    def supercell(self, reps: tuple[int, int, int]) -> Structure:
        shifts = torch.tensor(
            [[i, j, k] for i in range(reps[0]) for j in range(reps[1]) for k in range(reps[2])],
            dtype=torch.float64,
        )
        cart = shifts @ self.cell  # (M, 3)
        pos = (self.pos[None, :, :] + cart[:, None, :]).reshape(-1, 3)
        z = self.atomic_numbers.repeat(shifts.shape[0])
        cell = torch.diag(torch.tensor(reps, dtype=torch.float64)) @ self.cell
        return self.replace(pos=pos, atomic_numbers=z, cell=cell, name=f"{self.name}x{reps}")

    def rattled(self, sigma: float, seed: int = 0) -> Structure:
        g = torch.Generator().manual_seed(seed)
        noise = torch.randn(self.pos.shape, generator=g, dtype=torch.float64)
        return self.replace(pos=self.pos + sigma * noise)

    def in_box(self, L: float) -> Structure:
        """A molecule declared periodic in an ``L`` A cubic box, centred."""
        cell = torch.eye(3, dtype=torch.float64) * L
        pos = self.pos - self.pos.mean(dim=0, keepdim=True) + 0.5 * L
        return self.replace(
            cell=cell, pos=pos, pbc=torch.ones(3, dtype=torch.bool), name=f"{self.name}@L{L:g}"
        )


_ALL_PBC = torch.ones(3, dtype=torch.bool)
_MGO_FRAC = torch.tensor(
    [
        [0.0, 0.0, 0.0],
        [0.5, 0.5, 0.0],
        [0.5, 0.0, 0.5],
        [0.0, 0.5, 0.5],  # Mg
        [0.5, 0.0, 0.0],
        [0.0, 0.5, 0.0],
        [0.0, 0.0, 0.5],
        [0.5, 0.5, 0.5],  # O
    ],
    dtype=torch.float64,
)
_MGO_Z = torch.tensor([12, 12, 12, 12, 8, 8, 8, 8], dtype=torch.long)


def _from_frac(
    name: str, frac: torch.Tensor, z: torch.Tensor, cell: torch.Tensor, hint: str
) -> Structure:
    cell = cell.to(torch.float64)
    return Structure(name, z.clone(), frac.to(torch.float64) @ cell, cell, _ALL_PBC.clone(), hint)


def _random_frac(n: int, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    frac = torch.rand(n, 3, generator=g, dtype=torch.float64)
    z = torch.tensor([6, 8, 14, 7, 1, 12][:n] * (n // 6 + 1), dtype=torch.long)[:n]
    return frac, z


def mgo_rocksalt() -> Structure:
    """8-atom conventional rock-salt MgO, a = 4.2109375 A."""
    return _from_frac(
        "cubic_MgO", _MGO_FRAC, _MGO_Z, torch.eye(3, dtype=torch.float64) * A_CUBIC, "a"
    )


def hcp_mg() -> Structure:
    """2-atom hcp Mg, gamma = 120 deg. ``b_y`` is fp32(a sqrt3/2): exact under coefficients {-2..2}."""
    a, c = 3.2109375, 5.2109375
    cell = torch.tensor(
        [[a, 0.0, 0.0], [-a / 2, fp32_value(a * math.sqrt(3) / 2), 0.0], [0.0, 0.0, c]]
    )
    frac = torch.tensor([[1 / 3, 2 / 3, 0.25], [2 / 3, 1 / 3, 0.75]], dtype=torch.float64)
    return _from_frac("hexagonal_hcpMg", frac, torch.tensor([12, 12]), cell, "a")


def tetragonal() -> Structure:
    cell = torch.diag(torch.tensor([4.0625, 4.0625, 5.5], dtype=torch.float64))
    frac, z = _random_frac(4, seed=11)
    return _from_frac("tetragonal", frac, z, cell, "a")


def orthorhombic() -> Structure:
    cell = torch.diag(torch.tensor([3.75, 4.5, 5.625], dtype=torch.float64))
    frac, z = _random_frac(4, seed=12)
    return _from_frac("orthorhombic", frac, z, cell, "a")


def monoclinic() -> Structure:
    a, b, c, beta = 4.25, 5.0, 5.75, math.radians(105.0)
    cell = torch.tensor(
        [[a, 0.0, 0.0], [0.0, b, 0.0], [c * math.cos(beta), 0.0, c * math.sin(beta)]]
    )
    frac, z = _random_frac(4, seed=13)
    return _from_frac("monoclinic", frac, z, dyadic(cell), "a")


def triclinic() -> Structure:
    g = torch.Generator().manual_seed(3)
    cell = dyadic(
        4.5 * torch.eye(3, dtype=torch.float64)
        + 0.8 * torch.randn(3, 3, generator=g, dtype=torch.float64)
    )
    if torch.linalg.det(cell) < 0:
        cell[2] = -cell[2]
    assert torch.linalg.det(cell) > 30.0, "degenerate random triclinic cell"
    frac, z = _random_frac(5, seed=14)
    return _from_frac("triclinic", frac, z, cell, "")


def rattled_cubic() -> Structure:
    """MgO cell under ~1e-3 random strain + 1e-2 A position noise: a GENERIC lattice."""
    g = torch.Generator().manual_seed(5)
    strain = torch.eye(3, dtype=torch.float64) + 1e-3 * torch.randn(
        3, 3, generator=g, dtype=torch.float64
    )
    cell = dyadic(torch.eye(3, dtype=torch.float64) * A_CUBIC @ strain, bits=12)
    base = mgo_rocksalt()
    pos = base.pos + 1e-2 * torch.randn(base.pos.shape, generator=g, dtype=torch.float64)
    return Structure("rattled_cubic", base.atomic_numbers, pos, cell, _ALL_PBC.clone(), "")


def near_cubic() -> Structure:
    """Cubic to within ~1e-6 relative -- INSIDE the Niggli epsilon dead band (1e-5 vol^(1/3))."""
    cell = torch.diag(
        torch.tensor([A_CUBIC, A_CUBIC + 2.0**-20, A_CUBIC + 2.0**-19], dtype=torch.float64)
    )
    return _from_frac("near_cubic", _MGO_FRAC, _MGO_Z, cell, "c")


# Second setting of the near-cubic cell: swap a<->b, flip c (det +1).
NEAR_CUBIC_SETTING_2 = torch.tensor([[0, 1, 0], [1, 0, 0], [0, 0, -1]], dtype=torch.long)


def slab(rattle: float = DECORATION_RATTLE) -> Structure:
    """MgO (001) two-layer slab, pbc = (T, T, F), vacuum axis 20 A (the datapath refills it to 300 A)."""
    base = mgo_rocksalt()
    cell = torch.diag(torch.tensor([A_CUBIC, A_CUBIC, 20.0], dtype=torch.float64))
    return Structure(
        "slab_MgO", base.atomic_numbers, base.pos, cell, torch.tensor([True, True, False]), "b"
    ).rattled(rattle, seed=8)


def water() -> Structure:
    """Non-periodic H2O; all-zero cell like ``pack_batch``'s molecular default."""
    pos = torch.tensor(
        [[0.0, 0.0, 0.1173], [0.0, 0.7572, -0.4692], [0.0, -0.7572, -0.4692]], dtype=torch.float64
    )
    return Structure(
        "water",
        torch.tensor([8, 1, 1]),
        pos,
        torch.zeros(3, 3, dtype=torch.float64),
        torch.zeros(3, dtype=torch.bool),
    )


def cubic_random() -> Structure:
    """MgO cell with 8 GENERIC positions (no half-cell ties) for the strain-continuity probes."""
    frac, _ = _random_frac(8, seed=21)
    return _from_frac(
        "cubic_random", frac, _MGO_Z, torch.eye(3, dtype=torch.float64) * A_CUBIC, "a"
    )


def families(rattle: float = DECORATION_RATTLE) -> dict[str, Structure]:
    """The relabelling-invariance families, keyed by test id, with a generic decoration."""
    ideal = {
        "cubic": mgo_rocksalt(),
        "hexagonal": hcp_mg(),
        "tetragonal": tetragonal(),
        "orthorhombic": orthorhombic(),
        "monoclinic": monoclinic(),
        "triclinic": triclinic(),
        "rattled_cubic": rattled_cubic(),
        "near_cubic": near_cubic(),
    }
    return {name: struct.rattled(rattle, seed=i) for i, (name, struct) in enumerate(ideal.items())}


def continuity_structs() -> dict[str, Structure]:
    """Structures for the strain / rattle continuity ladders.

    All use GENERIC positions whose minimum images sit far from any half-cell
    boundary for the eps ladder (a min-image flip is a real discontinuity of the
    single-image convention). ``near_cubic_setting_1/2`` are
    the same near-cubic lattice written in two settings.
    """
    frac, _ = _random_frac(8, seed=21)
    near = _from_frac("near_cubic_generic", frac, _MGO_Z, near_cubic().cell, "c")
    return {
        "cubic_random": cubic_random(),
        "near_cubic_setting_1": near,
        "near_cubic_setting_2": near.relabelled(NEAR_CUBIC_SETTING_2, name="near_cubic_generic_s2"),
        "triclinic": families()["triclinic"],
    }


# ---------------------------------------------------------------------------
# Relabellings (unimodular integer matrices acting on the cell ROWS)
# ---------------------------------------------------------------------------


def _m(rows) -> torch.Tensor:
    return torch.tensor(rows, dtype=torch.long)


def random_unimodular(seed: int, steps: int = 6, max_abs: int = 2) -> torch.Tensor:
    """Product of elementary shears / row swaps / row negations, entries bounded by ``max_abs``."""
    rng = np.random.default_rng(seed)
    while True:
        U = np.eye(3, dtype=np.int64)
        for _ in range(steps):
            op = int(rng.integers(3))
            if op == 0:
                i, j = (int(v) for v in rng.choice(3, 2, replace=False))
                U[i] += int(rng.choice([-1, 1])) * U[j]
            elif op == 1:
                i, j = (int(v) for v in rng.choice(3, 2, replace=False))
                U[[i, j]] = U[[j, i]]
            else:
                i = int(rng.integers(3))
                U[i] = -U[i]
        if np.abs(U).max() <= max_abs and not np.array_equal(U, np.eye(3, dtype=np.int64)):
            return torch.from_numpy(U)


RELABELLINGS: dict[str, torch.Tensor] = {
    "perm_bca": _m([[0, 1, 0], [0, 0, 1], [1, 0, 0]]),  # cyclic, det +1
    "swap_ab": _m([[0, 1, 0], [1, 0, 0], [0, 0, 1]]),  # det -1
    "flip_a": _m([[-1, 0, 0], [0, 1, 0], [0, 0, 1]]),  # det -1
    "flip_ab": _m([[-1, 0, 0], [0, -1, 0], [0, 0, 1]]),  # det +1
    "inversion": -torch.eye(3, dtype=torch.long),  # det -1
    "shear_c+a": _m([[1, 0, 0], [0, 1, 0], [1, 0, 1]]),
    "shear_b+a_c-b": _m([[1, 0, 0], [1, 1, 0], [0, -1, 1]]),
    "unimodular_0": random_unimodular(0),
    "unimodular_1": random_unimodular(1),
    "unimodular_2": random_unimodular(2),
}
# Deliberately skewed setting: |h'|_inf of the ~65 shortest reciprocal vectors reaches
# 6-9, outside the production n_max=5 pool but inside n_max=9 (level-A pool demo).
SKEWED_RELABELLING = _m([[1, 0, 0], [2, 1, 0], [0, 2, 1]])
HEX_RELABELLINGS: dict[str, torch.Tensor] = {
    "hex_(b,-a-b)": _m([[0, 1, 0], [-1, -1, 0], [0, 0, 1]]),  # 120-degree rotation of the basis
    "hex_(a+b,-a)": _m([[1, 1, 0], [-1, 0, 0], [0, 0, 1]]),
}
# 2D in-plane relabellings for the slab (the vacuum axis is not a periodicity direction).
SLAB_RELABELLINGS: dict[str, torch.Tensor] = {
    "swap_ab": RELABELLINGS["swap_ab"],
    "flip_a": RELABELLINGS["flip_a"],
    "rot90_(b,-a)": _m([[0, 1, 0], [-1, 0, 0], [0, 0, 1]]),
    "shear_a+b": _m([[1, 1, 0], [0, 1, 0], [0, 0, 1]]),
}


def relabellings_for(family: str) -> dict[str, torch.Tensor]:
    """The relabellings exercised for a family: the shared set plus family-specific ones."""
    out = dict(RELABELLINGS)
    if family == "hexagonal":
        out.update(HEX_RELABELLINGS)
    if family == "near_cubic":
        out["setting_2"] = NEAR_CUBIC_SETTING_2
    return out


# ---------------------------------------------------------------------------
# Probes: strain, rotation
# ---------------------------------------------------------------------------


def strain_direction(seed: int = 7) -> torch.Tensor:
    """A fixed generic (non-symmetric) unit-scale strain direction ``S``; ``F = I + eps S``."""
    g = torch.Generator().manual_seed(seed)
    return 0.5 * torch.randn(3, 3, generator=g, dtype=torch.float64)


def strain_matrix(eps: float, S: torch.Tensor | None = None) -> torch.Tensor:
    S = strain_direction() if S is None else S
    return torch.eye(3, dtype=torch.float64) + eps * S


def random_rotation(seed: int = 9) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    q, r = torch.linalg.qr(torch.randn(3, 3, generator=g, dtype=torch.float64))
    q = q * torch.sign(torch.diagonal(r))
    if torch.linalg.det(q) < 0:
        q[:, 0] = -q[:, 0]
    return q


# ---------------------------------------------------------------------------
# Datapath contract: cell regularization
# ---------------------------------------------------------------------------


def datapath_cell(struct: Structure, canonical: bool) -> tuple[torch.Tensor, torch.Tensor]:
    """The trainer's input contract: ``regularize_cell`` (fp32, optional Niggli, 300 A fill) -> fp64.

    Returns ``(cell (1, 3, 3) float64, pbc (1, 3) bool)``.
    """
    cell, pbc = regularize_cell(struct.cell, struct.pbc, canonical=canonical)
    return cell.to(torch.float64), pbc


def datapath_cell_fp64(struct: Structure, canonical: bool) -> tuple[torch.Tensor, torch.Tensor]:
    """fp64 mirror of ``regularize_cell`` for probes whose cells are not fp32-exact (rotations)."""
    cell = struct.cell.reshape(1, 3, 3).to(torch.float64)
    pbc = struct.pbc.reshape(1, 3).to(torch.bool)
    if torch.linalg.det(cell).abs() < 1e-6:
        pbc = torch.zeros(1, 3, dtype=torch.bool)
    if canonical and bool(pbc.all()):
        cell = canonicalize_cell(cell, pbc).to(torch.float64)
    if (~pbc).any():
        fill = torch.eye(3, dtype=torch.float64).unsqueeze(0) * 300.0
        mask = pbc.to(torch.float64).view(1, 3, 1)
        cell = cell * mask + fill * (1.0 - mask)
    return cell, pbc


# ---------------------------------------------------------------------------
# Batches
# ---------------------------------------------------------------------------


def make_batch(struct: Structure, canonical: bool, *, fp64_cell: bool = False) -> ChiBatch:
    """One-sample packed ``ChiBatch`` (fp64) via the production ``AtomicData -> pack_batch`` path.

    ``fp64_cell=True`` bypasses the datapath's fp32 cast (rotation probes only).
    """
    from nvalchemi_models.models.chi._inputs.packing import pack_batch
    from tests.models.chi._batches import stack_systems, system_data

    cell, pbc = (datapath_cell_fp64 if fp64_cell else datapath_cell)(struct, canonical)
    n = struct.natoms
    dtype = torch.float64
    data = system_data(
        positions=struct.pos.to(dtype),
        atomic_numbers=struct.atomic_numbers.to(torch.long),
        cell=cell.to(dtype),
        pbc=pbc,
        charge=torch.zeros(1, 1, dtype=dtype),
        spin=torch.zeros(1, 1, dtype=dtype),
        energy=torch.zeros(1, 1, dtype=dtype),
        forces=torch.zeros(n, 3, dtype=dtype),
    )
    data.add_system_property("dataset_id", torch.zeros(1, 1, dtype=torch.long))
    return pack_batch(
        stack_systems([data]),
        max_atoms_per_pack=n,
        fixed_num_packs=1,
        dataset_id_to_name={0: DATASET},
    )


# ---------------------------------------------------------------------------
# Strict-xfail predicates, shared by both test modules and the matrix printer
# ---------------------------------------------------------------------------


def relabelling_xfail_reason(struct: Structure, U: torch.Tensor, canonical: bool) -> str | None:
    """Why the model is expected to fail this relabelling case (``None`` = must pass): the minimum-image geometry it
    consumes differs between the two settings (:func:`min_image_geometry_differs`)."""
    return MIN_IMAGE_REASON if min_image_geometry_differs(struct, U, canonical) else None


def min_image_geometry(batch: ChiBatch) -> tuple[torch.Tensor, torch.Tensor]:
    """``(dist (N, N), disp (N, N, 3))`` of sample 0 from the dense 27-image reference path (what the model consumes)."""
    cell, pbc = _regularize_cell_and_pbc(batch.cell, batch.pbc)
    cell_pa, inv_pa, pbc_pa = _per_atom_cell_tensors(cell, pbc, batch.sample_id)
    dist, disp = _pairwise_disp_dist_dense(
        batch.pos, cell_pa, inv_pa, pbc_pa, batch.atom_mask, batch.sample_id
    )
    mask = batch.atom_mask[0]
    return dist[0][mask][:, mask], disp[0][mask][:, mask]


def min_image_geometry_differs(struct: Structure, U: torch.Tensor, canonical: bool) -> bool:
    """Does the minimum-image geometry the model sees depend on the setting?

    True when the 27-image search around the rounded fractional separation picks a
    different (longer) image in one of the two bases -- a skewed, non-reduced cell.
    Setting-independent for every reduced cell, hence for ``canonical=True``.
    """
    d0, v0 = min_image_geometry(make_batch(struct, canonical))
    d1, v1 = min_image_geometry(make_batch(struct.relabelled(U), canonical))
    return not (
        torch.allclose(d0, d1, rtol=0.0, atol=1e-9) and torch.allclose(v0, v1, rtol=0.0, atol=1e-9)
    )


def list_geometry(
    batch: ChiBatch, cutoff: float = LEVEL_B_LIST_CUTOFF
) -> list[tuple[torch.Tensor, ...]]:
    """Per real row of sample 0, the setting-independent summary of its lattice-image list: the sorted in-cutoff distances, ``sum disp`` and ``sum disp disp^T`` over the images."""
    cell, pbc = _regularize_cell_and_pbc(batch.cell, batch.pbc)
    disp, dist, _col = lattice_pair_images(
        batch.pos,
        batch.atom_mask,
        batch.sample_id,
        (cell, pbc),
        capacity=1024,
        cutoff=float(cutoff),
    )
    rows = []
    for i in torch.nonzero(batch.atom_mask[0]).flatten().tolist():
        live = dist[0, i] < cutoff
        d, v = dist[0, i][live], disp[0, i][live]
        rows.append((torch.sort(d).values, v.sum(0), v.T @ v))
    return rows


def list_geometry_differs(struct: Structure, U: torch.Tensor, canonical: bool) -> bool:
    """Does the lattice-image list the level-B model consumes depend on the setting? The list holds EVERY image inside
    the cutoff, so only a non-reduced cell whose per-row shift box clamps at ``|n| <= 8`` can lose images."""
    a = list_geometry(make_batch(struct, canonical))
    b = list_geometry(make_batch(struct.relabelled(U), canonical))
    if len(a) != len(b):
        return True
    for ra, rb in zip(a, b, strict=True):
        if ra[0].shape != rb[0].shape or any(
            not torch.allclose(x, y, rtol=0.0, atol=1e-9) for x, y in zip(ra, rb, strict=True)
        ):
            return True
    return False


def model_relabelling_xfail_reason(
    struct: Structure, U: torch.Tensor, canonical: bool
) -> str | None:
    """Level-B (whole model) twin of :func:`relabelling_xfail_reason`: the model's geometry is the lattice-image list
    , so the expected failures are the cases whose list differs (:func:`list_geometry_differs`)."""
    return LIST_REASON if list_geometry_differs(struct, U, canonical) else None


def strain_xfail_reason(struct: Structure, canonical: bool) -> str | None:
    """No expected strain-continuity defect: the min-image geometry is continuous under strain for every cell here
    (a canonicalization jump relabels the cell, which the min-image model does not see)."""
    return None


# ---------------------------------------------------------------------------
# Level B: tiny fp64 model
# ---------------------------------------------------------------------------


def efs_heads_spec(dataset: str = DATASET) -> dict:
    """1-slot direct energy+forces+stress stack with identity normalizers."""

    def norm():
        return {
            "transform": "linear",
            "default_dataset": dataset,
            "dataset_stats": {dataset: {"mean": 0.0, "std": 1.0}},
        }

    return {
        "efs_stack": {
            "kind": "stacked_direct_energy_force_stress",
            "slots": [
                {
                    "energy_task": "energy",
                    "forces_task": "forces",
                    "stress_task": "stress",
                    "energy_normalizer": norm(),
                    "forces_normalizer": norm(),
                    "stress_normalizer": norm(),
                }
            ],
        }
    }


def build_fp64_model(*, canonical: bool, seed: int = 0):
    """Tiny direct-EFS ``ChiForAtomisticsBase`` (minimum-image geometry only; the one attention implementation), fp64, eval.

    ``data_preprocess`` casts charge/spin to fp32 unconditionally; the two
    forward-pre-hooks cast them back to the (fp64) embedding weight dtype so the
    model can run in double precision without touching ``src/``.
    """
    from tests.models.chi.conftest import make_tiny_atomistics, set_seed

    set_seed(seed)
    model = make_tiny_atomistics(
        heads=efs_heads_spec(),
        head_dim=LEVEL_B_HEAD_DIM,
        regress_stress=True,
        direct_forces=True,
        pbc_canonical_cell=canonical,
    )
    model = model.to(torch.float64).eval()

    def _cast_to_weight_dtype(module, args):
        return (args[0].to(module.weight.dtype), *args[1:])

    emb = model.model.embed_tokens
    emb.charge_embedding.register_forward_pre_hook(_cast_to_weight_dtype)
    emb.spin_embedding.register_forward_pre_hook(_cast_to_weight_dtype)
    return model


def predict_struct(
    model, struct: Structure, canonical: bool, *, fp64_cell: bool = False
) -> dict[str, torch.Tensor]:
    """``model.predict`` on one structure -> ``{"energy": (), "forces": (N, 3), "stress": (6,)}`` in physical units."""
    batch = make_batch(struct, canonical, fp64_cell=fp64_cell)
    out = model.predict(batch)
    n = struct.natoms
    return {
        "energy": out["energy"]["energy"][0].detach(),
        "forces": out["forces"]["forces"][0, :n].detach(),
        "stress": out["stress"]["stress"][0].detach(),
    }


# ---------------------------------------------------------------------------
# Comparison helpers
# ---------------------------------------------------------------------------


def max_abs(x: torch.Tensor) -> float:
    return float(x.detach().abs().max().item()) if x.numel() else 0.0


def rel_delta(a: torch.Tensor, b: torch.Tensor) -> float:
    """``max|a - b| / max|b|`` (``max|a - b|`` if ``b`` is ~0)."""
    scale = max_abs(b)
    d = max_abs(a - b)
    return d / scale if scale > 1e-300 else d


def prediction_deltas(p: dict[str, torch.Tensor], ref: dict[str, torch.Tensor]) -> dict[str, float]:
    return {key: rel_delta(p[key], ref[key]) for key in ref}


def continuity_ratios(deltas: list[float]) -> list[float]:
    """Successive ratios ``delta[i+1] / delta[i]`` of output changes for a decreasing eps ladder."""
    return [
        (deltas[i + 1] / deltas[i]) if deltas[i] > 0 else float("inf")
        for i in range(len(deltas) - 1)
    ]


# ---------------------------------------------------------------------------
# pytest-free matrix printer
# ---------------------------------------------------------------------------


def _stub_pytest_if_missing() -> None:
    try:
        import pytest  # noqa: F401
    except ImportError:  #  conftest only needs these names at import
        import types

        stub = types.ModuleType("pytest")

        def fixture(*args, **kwargs):
            if args and callable(args[0]):
                return args[0]
            return lambda fn: fn

        stub.fixture = fixture
        stub.mark = types.SimpleNamespace(
            skipif=lambda *a, **k: lambda fn: fn, skip=lambda *a, **k: lambda fn: fn
        )
        stub.skip = lambda *a, **k: None
        stub.fail = lambda *a, **k: None
        sys.modules["pytest"] = stub


def _print_matrix(level: str, rows: list[tuple]) -> None:
    print(f"\n=== {level} ===")
    print(f"{'family':<16}{'transform':<18}{'canon':<7}{'observed':<10}{'rule':<8}{'delta'}")
    for family, name, canonical, delta, passed, predicted_fail in rows:
        flag = "" if passed == (not predicted_fail) else "   <-- RULE MISMATCH"
        print(
            f"{family:<16}{name:<18}{str(canonical):<7}{'PASS' if passed else 'FAIL':<10}{'xfail' if predicted_fail else 'pass':<8}{delta:.2e}{flag}"
        )


def _matrix_level_b(mode: str, tol: float = 1e-9) -> None:
    # fp64 model: the torch reference geometry (``list_images.lattice_neighbors_dense``)
    rows = []
    for canonical in (True, False):
        model = build_fp64_model(canonical=canonical)
        for family, struct in list(families().items()) + [("slab", slab())]:
            transforms = SLAB_RELABELLINGS if family == "slab" else relabellings_for(family)
            ref = predict_struct(model, struct, canonical)
            for name, U in transforms.items():
                got = predict_struct(model, struct.relabelled(U), canonical)
                d = max(prediction_deltas(got, ref).values())
                xfail = model_relabelling_xfail_reason(struct, U, canonical) is not None
                rows.append((family, name, canonical, d, d <= tol, xfail))
        # strain continuity
        for family, struct in continuity_structs().items():
            ref = predict_struct(model, struct, canonical)
            deltas = [
                max(
                    prediction_deltas(
                        predict_struct(model, struct.affine(strain_matrix(e)), canonical), ref
                    ).values()
                )
                for e in EPS_LADDER
            ]
            ratios = continuity_ratios(deltas)
            ok = all(0.05 <= r <= 0.2 for r in ratios)
            jump = strain_xfail_reason(struct, canonical) is not None
            rows.append((family, "strain_ladder", canonical, max(deltas), ok, jump))
            print(
                f"  strain {family} canonical={canonical}: deltas={[f'{d:.2e}' for d in deltas]} "
                f"ratios={[f'{r:.3f}' for r in ratios]}"
            )
        # diagnostics
        mgo = families()["cubic"]
        ref = predict_struct(model, mgo, canonical)
        print(
            f"  diag scales canonical={canonical}: E/atom={float(ref['energy']) / mgo.natoms:.3e} "
            f"|F|max={max_abs(ref['forces']):.3e} |stress|max={max_abs(ref['stress']):.3e}"
        )
        for reps in ((2, 1, 1), (2, 2, 2), (3, 1, 1)):
            sc = predict_struct(model, mgo.supercell(reps), canonical)
            n = mgo.natoms
            print(
                f"  diag supercell {reps} canonical={canonical}: "
                f"dE/atom={float(sc['energy'] / sc['forces'].shape[0] - ref['energy'] / n):.3e} "
                f"dF(first cell)={max_abs(sc['forces'][:n] - ref['forces']):.3e} "
                f"dStress={max_abs(sc['stress'] - ref['stress']):.3e}"
            )
        R = random_rotation()
        ref64 = predict_struct(model, mgo, canonical, fp64_cell=True)
        rot = predict_struct(model, mgo.affine(R), canonical, fp64_cell=True)
        print(
            f"  diag rotation canonical={canonical}: dE={float(rot['energy'] - ref64['energy']):.3e} "
            f"dF={max_abs(rot['forces'] - ref64['forces'] @ R):.3e}"
        )
        h2o = water()
        ref = predict_struct(model, h2o, canonical)
        for L in (30.0, 100.0, 300.0):
            box = predict_struct(model, h2o.in_box(L), canonical)
            print(
                f"  diag water L={L:g} canonical={canonical}: dE={float(box['energy'] - ref['energy']):.3e} "
                f"dF={max_abs(box['forces'] - ref['forces']):.3e}"
            )
    _print_matrix(f"level B ({mode}): fp64 tiny model, relabelling + strain", rows)


if __name__ == "__main__":
    _stub_pytest_if_missing()
    for _mode in MODES:
        _matrix_level_b(_mode)
