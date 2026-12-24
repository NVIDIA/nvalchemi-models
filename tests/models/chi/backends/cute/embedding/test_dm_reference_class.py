# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Class-aware precision of the disp-moments torch references (the shipped fallback and the GP rect entry on sm90 / sm80)."""

from __future__ import annotations

import pytest
import torch

from nvalchemi_models.models.chi._backends.cute.embedding import displacement_moments as dm
from tests.models.chi.backends.cute.embedding.test_disp_moments import M, _system


def _recording_einsum(monkeypatch):
    seen: list[torch.dtype] = []
    real = torch.einsum

    def rec(eq, *ops):
        seen.append(ops[0].dtype)
        return real(eq, *ops)

    monkeypatch.setattr(torch, "einsum", rec)
    return seen


def _cast(x: dict) -> dict:
    return {
        k: (v.float() if torch.is_tensor(v) and v.is_floating_point() else v)
        for k, v in x.items()
        if k != "lattice"
    }


def _call(x: dict, prec: str):
    return dm.dm_groups_moments_reference(
        x["nbr_disp"], x["nbr_dist"], x["pos"], x["sid"], x["pos"], x["amask"], x["sid"],
        list(x["centers"]), list(x["width"]), list(x["eparams"]), x["group_mask"], 6.0, [True, True], [False, True],
        precision=prec,
    )  # fmt: skip


@pytest.mark.parametrize("prec,expect", [("six_term", torch.float64), ("bf16", torch.float32)])
def test_groups_reference_compute_dtype_follows_the_class(prec, expect, monkeypatch):
    x32 = _cast(_system("molecule", seed=2, packs=[[11, 9]], n_pad=24, m=16))
    seen = _recording_einsum(monkeypatch)
    agg, occ = _call(x32, prec)
    assert seen and set(seen) == {expect}
    assert agg.dtype == occ.dtype == torch.float32  # outputs keep the caller's dtype


@pytest.mark.parametrize("prec", ["six_term", "bf16"])
def test_groups_reference_matches_fp64_oracle_at_the_bar(prec):
    x64 = _system("molecule", seed=3, packs=[[11, 9]], n_pad=24, m=16)
    ref_agg, ref_occ = _call(x64, "bf16")
    agg, occ = _call(_cast(x64), prec)
    for a, b in ((agg, ref_agg), (occ, ref_occ)):
        assert float((a.double() - b).norm() / b.norm()) < 5e-5


def test_first_derivative_is_fp64_inside_and_fp32_outside():
    """Autograd runs through the casts: the position gradient of the high-precision reference is the fp64 one rounded to fp32."""
    x64 = _system("molecule", seed=5, packs=[[11, 9]], n_pad=24, m=16)
    x32 = _cast(x64)

    def grad(x, dtype, prec):
        nd = x["nbr_disp"].clone().requires_grad_(True)
        agg, occ = _call({**x, "nbr_disp": nd}, prec)
        (g,) = torch.autograd.grad(agg.square().sum() + occ.sum(), nd)
        assert g.dtype == dtype
        return g.double()

    ref = grad(x64, torch.float64, "bf16")
    g = grad(x32, torch.float32, "six_term")
    assert float((g - ref).norm() / ref.norm()) < 5e-5


def test_lattice_reference_and_rows_reference_follow_the_class(monkeypatch):
    from nvalchemi_models.models.chi._geometry.lattice_geom import LatticeGeom
    from nvalchemi_models.models.chi._geometry.moments import lattice_moments_reference

    x = _cast(_system("crystal", seed=6, packs=[[10]], n_pad=16, m=16))
    lat = LatticeGeom(*(x[k] for k in ("pos", "cell", "inv", "pbc", "amask", "sid")))
    for prec, expect in (("six_term", torch.float64), ("bf16", torch.float32)):
        seen = _recording_einsum(monkeypatch)
        mom, occ = lattice_moments_reference(
            lat, x["centers"][0], x["width"][0], x["eparams"][0], precision=prec
        )
        assert expect in set(seen) and mom.dtype == occ.dtype == torch.float32
        assert expect == torch.float64 or torch.float64 not in set(seen)
        monkeypatch.undo()
    seen = _recording_einsum(monkeypatch)
    rows = slice(0, 8)
    occ, mom = dm.dm_list_moments_rows_reference(
        x["nbr_disp"][0], x["nbr_dist"][0], x["pos"][0], x["amask"][0], x["sid"][0], x["centers"], x["width"], x["eparams"],
        x["group_mask"][0], 6.0, rows, precision="six_term",
    )  # fmt: skip
    assert set(seen) == {torch.float64} and mom.dtype == torch.float32


def test_m_is_the_production_grid():
    assert M == 128
