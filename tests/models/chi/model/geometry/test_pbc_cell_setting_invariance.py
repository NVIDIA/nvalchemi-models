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

"""Level B: cell-setting invariance of the whole periodic model (tiny fp64 ``ChiForAtomisticsBase``)."""

from __future__ import annotations

import functools

import pytest
import torch

from nvalchemi_models.models.chi._geometry.cell import voigt6_to_3x3
from tests.models.chi.model.geometry.pbc_settings import (
    EPS_LADDER,
    MODES,
    SLAB_RELABELLINGS,
    Structure,
    build_fp64_model,
    continuity_ratios,
    continuity_structs,
    families,
    list_geometry_differs,
    max_abs,
    model_relabelling_xfail_reason,
    predict_struct,
    random_rotation,
    relabellings_for,
    slab,
    strain_matrix,
    strain_xfail_reason,
    water,
)

# fp64 end to end EXCEPT transformers' ``eager_attention_forward``, which takes its
# softmax in fp32 and casts back. Two settings that agree to ~1e-15 upstream
# therefore agree bit-for-bit downstream unless one logit straddles an fp32
# rounding boundary (probability ~1e-7 per element); 1e-9 relative leaves margin
# for that while staying 6+ orders below any setting-dependence defect (>= 1e-3).
EXACT_RTOL = 1e-9
EXACT_ATOL = 1e-12
CONTINUITY_RATIO_BOUNDS = (0.05, 0.2)
CANONICAL = (True, False)

FAMILIES = families()


@pytest.fixture(scope="module", autouse=True)
def _clear_model_cache():
    """The fp64 CPU model runs the torch reference geometry on its own (``list_images.lattice_neighbors_dense``)."""
    yield
    _model.cache_clear()
    _reference.cache_clear()


@functools.cache
def _model(canonical: bool, mode: str):
    return build_fp64_model(canonical=canonical)


@functools.cache
def _reference(family: str, canonical: bool, mode: str) -> dict[str, torch.Tensor]:
    return predict_struct(_model(canonical, mode), FAMILIES[family], canonical)


def _predict(struct: Structure, canonical: bool, mode: str, **kwargs) -> dict[str, torch.Tensor]:
    return predict_struct(_model(canonical, mode), struct, canonical, **kwargs)


def _assert_same_predictions(
    got: dict[str, torch.Tensor], ref: dict[str, torch.Tensor], what: str
) -> None:
    for key in ("energy", "forces", "stress"):
        torch.testing.assert_close(
            got[key],
            ref[key],
            rtol=EXACT_RTOL,
            atol=EXACT_ATOL,
            msg=lambda m, key=key: f"{key} changed under {what}: {m}",
        )


def _xfail(reason: str | None) -> list:
    return [pytest.mark.xfail(strict=True, reason=reason)] if reason else []


def _relabelling_params():
    for mode in MODES:
        for family, struct in FAMILIES.items():
            for name, U in relabellings_for(family).items():
                for canonical in CANONICAL:
                    yield pytest.param(
                        mode,
                        family,
                        name,
                        canonical,
                        marks=_xfail(model_relabelling_xfail_reason(struct, U, canonical)),
                        id=f"{family}-{name}-canon{int(canonical)}-{mode}",
                    )


def _slab_params():
    struct = slab()
    for mode in MODES:
        for name, U in SLAB_RELABELLINGS.items():
            for canonical in CANONICAL:
                yield pytest.param(
                    mode,
                    name,
                    canonical,
                    marks=_xfail(model_relabelling_xfail_reason(struct, U, canonical)),
                    id=f"slab-{name}-canon{int(canonical)}-{mode}",
                )


def _strain_params():
    for mode in MODES:
        for name, struct in continuity_structs().items():
            for canonical in CANONICAL:
                yield pytest.param(
                    mode,
                    name,
                    canonical,
                    marks=_xfail(strain_xfail_reason(struct, canonical)),
                    id=f"{name}-canon{int(canonical)}-{mode}",
                )


# ---------------------------------------------------------------------------
# MUST 1: relabelling
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mode,family,transform,canonical", list(_relabelling_params()))
def test_setting_invariance(mode, family, transform, canonical):
    """Energy / forces / stress of one crystal must not depend on how its cell is written."""
    struct = FAMILIES[family]
    U = relabellings_for(family)[transform]
    got = _predict(struct.relabelled(U), canonical, mode)
    _assert_same_predictions(
        got, _reference(family, canonical, mode), f"{transform} (canonical={canonical}, {mode})"
    )


@pytest.mark.parametrize("mode,transform,canonical", list(_slab_params()))
def test_slab_inplane_setting_invariance(mode, transform, canonical):
    struct = slab()
    U = SLAB_RELABELLINGS[transform]
    _assert_same_predictions(
        _predict(struct.relabelled(U), canonical, mode),
        _predict(struct, canonical, mode),
        f"{transform} ({mode})",
    )


def test_list_geometry_is_the_only_canonical_false_setting_dependence():
    """Root cause of the canonical=False xfails: for every family x relabelling the model's outputs are identical iff
    the image list is identical, i.e. the predicate behind ``LIST_REASON`` is exact."""
    model = _model(False, MODES[0])
    mismatches = []
    for family, struct in FAMILIES.items():
        ref = predict_struct(model, struct, False)
        for name, U in relabellings_for(family).items():
            got = predict_struct(model, struct.relabelled(U), False)
            same = all(
                torch.allclose(got[key], ref[key], rtol=EXACT_RTOL, atol=EXACT_ATOL)
                for key in ("energy", "forces", "stress")
            )
            if same == list_geometry_differs(struct, U, False):
                mismatches.append(f"{family}/{name}: outputs {'identical' if same else 'differ'}")
    assert not mismatches, "geometry predicate disagrees with the model on: " + "; ".join(
        mismatches
    )


# ---------------------------------------------------------------------------
# MUST 2: translation, wrap, continuity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("canonical", CANONICAL, ids=lambda c: f"canon{int(c)}")
@pytest.mark.parametrize("family", ["cubic", "hexagonal", "triclinic"])
def test_translation_exactness(family, canonical, mode):
    struct = FAMILIES[family]
    shifted = struct.translated(torch.tensor([0.731, -1.2345, 2.0]))
    _assert_same_predictions(
        _predict(shifted, canonical, mode), _reference(family, canonical, mode), "rigid translation"
    )


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("canonical", CANONICAL, ids=lambda c: f"canon{int(c)}")
@pytest.mark.parametrize("family", ["cubic", "hexagonal", "triclinic"])
def test_wrap_exactness(family, canonical, mode):
    """Wrapping ONE atom by a lattice vector: per-atom outputs identical, atom order preserved."""
    struct = FAMILIES[family]
    pos = struct.pos.clone()
    pos[1] = pos[1] + struct.cell[0] + 2.0 * struct.cell[2] - struct.cell[1]
    _assert_same_predictions(
        _predict(struct.replace(pos=pos), canonical, mode),
        _reference(family, canonical, mode),
        "lattice wrap",
    )


def _max_delta(got: dict[str, torch.Tensor], ref: dict[str, torch.Tensor]) -> float:
    return max(max_abs(got[k] - ref[k]) for k in ("energy", "forces", "stress"))


def _assert_linear_scaling(deltas: list[float], what: str) -> None:
    ratios = continuity_ratios(deltas)
    lo, hi = CONTINUITY_RATIO_BOUNDS
    assert all(lo <= r <= hi for r in ratios), (
        f"{what}: output change does not scale linearly with eps (jump). deltas={[f'{d:.3e}' for d in deltas]} "
        f"ratios={[f'{r:.3f}' for r in ratios]} expected each in [{lo}, {hi}]"
    )


@pytest.mark.parametrize("mode,name,canonical", list(_strain_params()))
def test_strain_continuity(mode, name, canonical):
    """Affine strain ``F = I + eps S`` of cell AND positions: output change must scale linearly with eps."""
    struct = continuity_structs()[name]
    ref = _predict(struct, canonical, mode)
    deltas = [
        _max_delta(_predict(struct.affine(strain_matrix(eps)), canonical, mode), ref)
        for eps in EPS_LADDER
    ]
    _assert_linear_scaling(
        deltas, f"strain ladder {EPS_LADDER} on {name}, canonical={canonical}, mode={mode}"
    )


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("canonical", CANONICAL, ids=lambda c: f"canon{int(c)}")
def test_rattle_continuity(canonical, mode):
    struct = continuity_structs()["cubic_random"]
    ref = _predict(struct, canonical, mode)
    g = torch.Generator().manual_seed(17)
    noise = torch.randn(struct.pos.shape, generator=g, dtype=torch.float64)
    deltas = [
        _max_delta(_predict(struct.replace(pos=struct.pos + eps * noise), canonical, mode), ref)
        for eps in EPS_LADDER
    ]
    _assert_linear_scaling(
        deltas, f"rattle ladder on cubic_random, canonical={canonical}, mode={mode}"
    )


# ---------------------------------------------------------------------------
# SHOULD / diagnostics: supercell, rotation, L-box molecule (measured, not asserted)
# ---------------------------------------------------------------------------


def _voigt_rotate(voigt: torch.Tensor, R: torch.Tensor) -> torch.Tensor:
    """Voigt-6 stress under ``x -> x @ R``: ``sigma' = R^T sigma R`` -> Voigt (xx, yy, zz, yz, xz, xy)."""
    s = voigt6_to_3x3(voigt.to(torch.float64))[0]
    s = R.transpose(0, 1) @ s @ R
    return torch.stack([s[0, 0], s[1, 1], s[2, 2], s[1, 2], s[0, 2], s[0, 1]])


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("canonical", CANONICAL, ids=lambda c: f"canon{int(c)}")
def test_diagnostics(canonical, mode, record_property):
    """Record (never assert) how far the model is from supercell, rotation and large-box invariance.

    Rows are ``(probe, dE_per_atom, dF_max, dStress_max)`` in the model's (untrained,
    physical-unit) output scale; the first row holds the reference scales. Printed
    under ``-s`` and attached to the junit report via ``record_property``.
    """
    rows: list[tuple[str, float, float, float]] = []
    mgo = FAMILIES["cubic"]
    n = mgo.natoms
    ref = _reference("cubic", canonical, mode)
    rows.append(
        (
            "scale(|E|/atom,|F|,|s|)",
            abs(float(ref["energy"])) / n,
            max_abs(ref["forces"]),
            max_abs(ref["stress"]),
        )
    )
    for reps in ((2, 1, 1), (3, 1, 1), (2, 2, 2)):
        sc = mgo.supercell(reps)
        got = _predict(sc, canonical, mode)
        rows.append(
            (
                f"supercell{reps}",
                abs(float(got["energy"]) / sc.natoms - float(ref["energy"]) / n),
                max_abs(got["forces"][:n] - ref["forces"]),
                max_abs(got["stress"] - ref["stress"]),
            )
        )
    R = random_rotation()
    ref64 = _predict(mgo, canonical, mode, fp64_cell=True)
    rot = _predict(mgo.affine(R), canonical, mode, fp64_cell=True)
    rows.append(
        (
            "rotation",
            abs(float(rot["energy"] - ref64["energy"])) / n,
            max_abs(rot["forces"] - ref64["forces"] @ R),
            max_abs(rot["stress"] - _voigt_rotate(ref64["stress"], R)),
        )
    )
    h2o = water()
    ref = _predict(h2o, canonical, mode)
    for L in (30.0, 100.0, 300.0):
        got = _predict(h2o.in_box(L), canonical, mode)
        rows.append(
            (
                f"water_box_L{L:g}",
                abs(float(got["energy"] - ref["energy"])) / h2o.natoms,
                max_abs(got["forces"] - ref["forces"]),
                max_abs(got["stress"] - ref["stress"]),
            )
        )
    print(
        f"\n[level B diagnostics, mode={mode}, canonical={canonical}]  (first row = reference scales)"
    )
    print(f"  {'probe':<24}{'dE/atom':>12}{'dF_max':>12}{'dStress_max':>14}")
    for name, de, df, ds in rows:
        print(f"  {name:<24}{de:>12.3e}{df:>12.3e}{ds:>14.3e}")
    record_property(f"pbc_diagnostics_{mode}_canon{int(canonical)}", rows)
    assert all(torch.isfinite(torch.tensor([de, df, ds])).all() for _, de, df, ds in rows)
