# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``preprocess.cell_geometry``: the per-step cell glue once per forward, closed-form fp64 3x3 arithmetic."""

from __future__ import annotations

import pytest
import torch

from nvalchemi_models.models.chi._geometry import preprocess as pre


def _cells(S, seed, dtype=torch.float32):
    g = torch.Generator().manual_seed(seed)
    c = (
        torch.randn(S, 3, 3, generator=g, dtype=torch.float64) * 6.0
        + torch.eye(3, dtype=torch.float64) * 12.0
    )
    kind = torch.arange(S) % 6
    c[kind == 0] = 0.0  # molecule: the zero cell
    c[kind == 1] = torch.diag_embed(
        torch.rand(int((kind == 1).sum()), 3, generator=g, dtype=torch.float64) * 40 + 2
    )
    sing = kind == 2  # rank-deficient (row 2 = row 0 + row 1)
    c[sing, 2] = c[sing, 0] + c[sing, 1]
    near = kind == 3  # nearly so, but above the 1e-6 scale-invariant threshold
    c[near, 2] = (
        c[near, 0]
        + c[near, 1]
        + 1e-3 * torch.randn(int(near.sum()), 3, generator=g, dtype=torch.float64)
    )
    c[kind == 4] *= 1e3
    pbc = torch.rand(S, 3, generator=g) > 0.3
    return c.to(dtype), pbc


def _sid(P, N, S, seed):
    g = torch.Generator().manual_seed(seed)
    return torch.randint(-1, S, (P, N), generator=g)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_torch_path_semantics(dtype):
    cell, pbc = _cells(48, 0, dtype)
    sid = _sid(2, 50, 48, 1)
    geo = pre.cell_geometry(cell, pbc, sid)
    reg, rpbc = pre._regularize_cell_and_pbc(cell, pbc)
    assert torch.equal(geo.cell, reg) and torch.equal(geo.pbc, rpbc)
    singular = pre.cell_is_singular(cell)
    assert (
        singular[0::6].all()
        and singular[2::6].all()
        and not singular[3::6].any()
        and not singular[1::6].any()
    )
    eye = torch.eye(3, dtype=dtype)
    assert torch.equal(geo.cell[singular], eye.expand(int(singular.sum()), 3, 3))
    assert not geo.pbc[singular].any()
    inv = torch.linalg.inv(geo.cell.double())  # per-sample fp64 LU reference
    eps = 4 * torch.finfo(dtype).eps
    shifted = (sid + 1).clamp(min=0)
    ref_inv = torch.cat([torch.eye(3, dtype=torch.float64)[None], inv])[shifted]
    err = (geo.inv_pa.double() - ref_inv).abs().amax((-1, -2)) / ref_inv.abs().amax((-1, -2))
    assert err.max() < max(eps, 1e-13) * 10, err.max()
    assert torch.equal(geo.cell_pa, torch.cat([eye[None], geo.cell])[shifted])
    assert torch.equal(
        geo.pbc_pa, torch.cat([torch.zeros(1, 3, dtype=torch.bool), geo.pbc])[shifted].float()
    )
    pa = pre._per_atom_cell_tensors(geo.cell, geo.pbc, sid)
    for x, y in zip(pa, geo.per_atom):
        assert torch.equal(x, y)


def test_strained_cell_gradient_matches_lu():
    cell, pbc = _cells(12, 3, torch.float64)
    keep = ~pre.cell_is_singular(cell)
    sid = _sid(1, 30, 12, 4)
    strain = torch.zeros(12, 3, 3, dtype=torch.float64, requires_grad=True)
    sym = 0.5 * (strain + strain.transpose(-1, -2))
    geo = pre.cell_geometry(cell + cell @ sym, pbc, sid)
    w = torch.randn(geo.inv_pa.shape, dtype=torch.float64)
    (g_new,) = torch.autograd.grad((w * geo.inv_pa).sum() + geo.cell_pa.square().sum(), strain)
    sym = 0.5 * (strain + strain.transpose(-1, -2))
    reg, _ = pre._regularize_cell_and_pbc(cell + cell @ sym, pbc)
    inv_lu = torch.cat([torch.eye(3, dtype=torch.float64)[None], torch.linalg.inv(reg)])[
        (sid + 1).clamp(min=0)
    ]
    cell_lu = torch.cat([torch.eye(3, dtype=torch.float64)[None], reg])[(sid + 1).clamp(min=0)]
    (g_ref,) = torch.autograd.grad((w * inv_lu).sum() + cell_lu.square().sum(), strain)
    torch.testing.assert_close(g_new[keep], g_ref[keep], rtol=1e-10, atol=1e-12)
    assert torch.equal(g_new[~keep], torch.zeros_like(g_new[~keep]))


def test_cell_geometry_keeps_autograd_to_the_cell():
    """A strained (grad-carrying) cell keeps its graph: it must reach the stress leaf."""
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    cell, pbc = _cells(4, 5)
    cell = cell.to(dev).requires_grad_(True)
    geo = pre.cell_geometry(cell, pbc.to(dev), _sid(1, 10, 4, 6).to(dev))
    assert geo.cell_pa.requires_grad and geo.inv_pa.requires_grad


def test_data_preprocess_builds_the_cell_tables_once(monkeypatch):
    from tests.models.chi.conftest import make_tiny_atomistics, set_seed
    from tests.models.chi.model._lattice_fixtures import DEV, _batch, _crystal, _lattice_cfg

    set_seed(0)
    model = make_tiny_atomistics(**_lattice_cfg()).double().to(DEV).eval()
    batch = _batch([_crystal(5, seed=1), _crystal(7, seed=2)])
    with torch.no_grad():
        ref = model(batch)
    calls = []
    real = pre.cell_geometry
    monkeypatch.setattr(pre, "cell_geometry", lambda *a, **k: calls.append(1) or real(*a, **k))

    def _no_per_atom(*_a, **_k):
        raise AssertionError("per-atom cell tables rebuilt outside cell_geometry")

    monkeypatch.setattr(pre, "_per_atom_cell_tensors", _no_per_atom)
    with torch.no_grad():
        out = model(batch)
    assert len(calls) == 1
    # (the model's own reductions are not bitwise run to run in fp64: rounding-level tolerance)
    torch.testing.assert_close(
        out["energy"]["energy"], ref["energy"]["energy"], rtol=1e-12, atol=1e-12
    )
