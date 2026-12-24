# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``model.dense_periodic: image_sum``: the dense groups' exact periodic image sum over shift-carrying column copies (``geometry/image_columns.py``), on the fused list layer, fp64."""

from __future__ import annotations

import pytest
import torch

from tests.models.chi.conftest import make_tiny_atomistics, set_seed
from tests.models.chi.model.api.test_list_fused_attention import (
    _atomic_data,
    _batch,
    _crystal,
    _randomize,
    _real_forces,
    _supercell,
    _v3_cfg,
)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")

# a small cell (3.4 - 4.2 A) and a 12 A dense group: the cutoff is ~3x the box, so ~10^3 images per pair matter
_CFG = {"head_cutoff_caps": [6.0, 12.0], "head_group_cutoff_init": [5.0, 11.0]}


@pytest.fixture(autouse=True)
def _exact_reference():
    """The reference without the bf16 operand rounding of the kernels' contract: the rounding makes the energy a step
    function of the positions at the ~1e-4 level, which no finite difference survives."""
    from nvalchemi_models.models.chi._layers.attention.list_attention import set_operand_rounding

    set_operand_rounding(False)
    yield
    set_operand_rounding(None)


def _model(mode: str):
    set_seed(0)
    m = make_tiny_atomistics(**_v3_cfg(**_CFG), dense_periodic=mode)
    m = m.double().cuda()
    _randomize(m)
    m.eval()
    return m


def _energy_forces(model, samples, pack=64):
    b = _batch(samples, max_atoms_per_pack=pack)
    with torch.no_grad():
        o = model(b)
    return o["energy"]["energy"], _real_forces(o["forces"]["forces"], b)


def test_image_sum_supercell_identity():
    model = _model("image_sum")
    base = _crystal(4, seed=3)
    e1, f1 = _energy_forces(model, [base])
    e2, f2 = _energy_forces(model, [_supercell(base, 2, 0)])
    torch.testing.assert_close(e2.sum(), 2 * e1.sum(), rtol=1e-9, atol=1e-9)
    torch.testing.assert_close(f2, f1.repeat(2, 1), rtol=1e-8, atol=1e-8)


def test_plain_route_breaks_the_supercell_identity():
    """The contrast: the plain-distance dense group is not a periodic function at this cutoff."""
    model = _model("plain")
    base = _crystal(4, seed=3)
    e1, _ = _energy_forces(model, [base])
    e2, _ = _energy_forces(model, [_supercell(base, 2, 0)])
    assert abs(float(e2.sum() - 2 * e1.sum())) > 1e-4 * abs(float(e1.sum())) + 1e-6


def test_pruning_is_exact(monkeypatch):
    """Copies outside the home box + cutoff contribute nothing: keeping every candidate image gives the same energy."""
    import nvalchemi_models.models.chi._geometry.image_columns as ic

    model = _model("image_sum")
    sample = _crystal(5, seed=4)
    e_pruned, f_pruned = _energy_forces(model, [sample])
    real_bounds = ic.image_shift_bounds
    monkeypatch.setattr(ic, "image_shift_bounds", lambda inv, pbc, c: real_bounds(inv, pbc, c) + 1)
    e_long_range, f_long_range = _energy_forces(model, [sample])
    torch.testing.assert_close(e_long_range, e_pruned, rtol=1e-11, atol=1e-11)
    torch.testing.assert_close(f_long_range, f_pruned, rtol=1e-10, atol=1e-10)


def test_molecules_unchanged():
    """No periodic sample: the image route is off and the model is bitwise the plain one."""
    from tests.models.chi.model.api.test_list_fused_attention import _molecule

    mol = _molecule(6, seed=1)
    e_img, f_img = _energy_forces(_model("image_sum"), [mol])
    e_pl, f_pl = _energy_forces(_model("plain"), [mol])
    assert torch.equal(e_img, e_pl) and torch.equal(f_img, f_pl)


def _grad_model():
    from tests.models.chi.conftest import make_tiny_gradient_heads

    set_seed(0)
    cfg = _v3_cfg(**_CFG, direct_forces=False, regress_stress=True)
    m = make_tiny_atomistics(
        heads=make_tiny_gradient_heads(with_stress=True),
        **cfg,
        dense_periodic="image_sum",
    )
    m = m.double().cuda()
    _randomize(m)
    return m.eval()


def test_gradient_forces_and_stress_match_finite_differences():
    """The gradient head's forces (-dE/dpos) and stress ((1/V) dE/dstrain, Voigt xx yy zz yz xz xy) through the image
    copies' shifts (pos_ext = pos[j] + L . cell) against central finite differences of the energy."""
    model = _grad_model()
    base = _crystal(4, seed=5)
    cell0 = base.cell.reshape(3, 3).clone()
    pos0 = base.positions.clone()

    def run(pos, cell):
        s = _atomic_data(pos, base.atomic_numbers, cell, pbc=True, device=pos.device)
        b = _batch([s], max_atoms_per_pack=64)
        out = model(b)
        d = model.denormalize_predictions(out, b)  # physical energy / forces / stress
        return (
            d["energy"]["energy"].sum(),
            _real_forces(d["forces"]["forces"], b),
            d["stress"]["stress"].reshape(-1)[:6],
        )

    energy = lambda p, c: float(run(p, c)[0])  # noqa: E731
    _, forces, stress = run(pos0, cell0)
    h = 1e-5
    # forces: atom 1, every component
    for c in range(3):
        d = torch.zeros_like(pos0)
        d[1, c] = h
        fd = -(energy(pos0 + d, cell0) - energy(pos0 - d, cell0)) / (2 * h)
        assert abs(fd - float(forces[1, c])) < 1e-6 * max(1.0, abs(fd)), (
            c,
            fd,
            float(forces[1, c]),
        )
    vol = float(torch.linalg.det(cell0).abs())
    voigt = ((0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1))
    for v, (a, b) in enumerate(voigt):
        e = torch.zeros(3, 3, dtype=torch.float64, device=cell0.device)
        e[a, b] += h / 2
        e[b, a] += h / 2
        up, dn = (
            torch.eye(3, dtype=torch.float64, device=cell0.device) + e,
            torch.eye(3, dtype=torch.float64, device=cell0.device) - e,
        )
        fd = (energy(pos0 @ up, cell0 @ up) - energy(pos0 @ dn, cell0 @ dn)) / (2 * h) / vol
        assert abs(fd - float(stress[v])) < 1e-6 * max(1.0, abs(fd)), (v, fd, float(stress[v]))


@pytest.mark.parametrize("long_range_cutoff", [5.0, 11.0])
def test_embedding_long_range_group_supercell_identity(long_range_cutoff):
    """The embedding's wide group: inside the image list (5 A < 6 A: the list shortcut) and outside it (11 A: the
    reference over the image copies) -- both exact image sums, so the supercell identity holds."""
    set_seed(0)
    m = make_tiny_atomistics(
        **_v3_cfg(**_CFG, embed_cutoff_caps=[6.0, 12.0]), dense_periodic="image_sum",
    ).double().cuda()  # fmt: skip
    _randomize(m)
    env = m.model.embed_tokens.embed_group_envelopes
    with torch.no_grad():
        env.cutoff[1] = long_range_cutoff
    m.eval()
    base = _crystal(4, seed=6)
    e1, f1 = _energy_forces(m, [base])
    e2, f2 = _energy_forces(m, [_supercell(base, 2, 0)])
    torch.testing.assert_close(e2.sum(), 2 * e1.sum(), rtol=1e-9, atol=1e-9)
    torch.testing.assert_close(f2, f1.repeat(2, 1), rtol=1e-8, atol=1e-8)


def test_config_knob_registration():
    """``dense_periodic``: absent -> ``plain``; a bad value is refused; ``image_sum`` is carried."""
    from nvalchemi_models.models.chi._settings import ChiSettings
    from tests.models.chi.conftest import _tiny_chi_config_kwargs

    assert ChiSettings(**_tiny_chi_config_kwargs()).dense_periodic == "plain"
    with pytest.raises(ValueError, match="dense_periodic"):
        ChiSettings(**_tiny_chi_config_kwargs(dense_periodic="images"))
    assert (
        ChiSettings(**_tiny_chi_config_kwargs(dense_periodic="image_sum")).dense_periodic
        == "image_sum"
    )


def test_image_sum_refuses_typed_past_free_memory(monkeypatch):
    """A periodic system whose canonical image sum would not fit refuses with ImageSumTooLarge before any allocation (CUDA)."""
    from nvalchemi_models.models.chi._geometry.image_columns import ImageSumTooLarge

    model = _model("image_sum")
    base = _crystal(4, seed=3)
    total = torch.cuda.mem_get_info()[1]
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda *a, **k: (1, total))
    with pytest.raises(ImageSumTooLarge, match="optimized"):
        _energy_forces(model, [base])
