# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The lattice-image LIST path and its per-image radial gate (``attn_radial_gate``),"""

from __future__ import annotations

import pytest
import torch

from tests.models.chi.conftest import make_tiny_atomistics, set_seed
from tests.models.chi.model._lattice_fixtures import (
    DEV,
    _atomic_data,
    _batch,
    _crystal,
    _grad_model,
    _lattice_cfg,
    _randomize_gate,
    _real_forces,
    _supercell,
)

_GATE_KNOBS = [
    {"attn_radial_gate": 4},
    {"attn_radial_gate": 4, "attn_radial_gate_lmax": 2},
    {"attn_radial_gate": 4, "attn_radial_gate_lmax": 1},
    {"attn_radial_gate": 3, "attn_radial_gate_lmax": 3},
    {"attn_radial_gate": 4, "attn_radial_gate_lmax": 4},
]  # one gate per head


@pytest.mark.parametrize("knob", _GATE_KNOBS)
def test_zero_init_gate_is_the_plain_model(knob):
    set_seed(0)
    plain = make_tiny_atomistics(**_lattice_cfg()).double().to(DEV).eval()
    new = make_tiny_atomistics(**_lattice_cfg(**knob)).double().to(DEV).eval()
    missing, unexpected = new.load_state_dict(plain.state_dict(), strict=False)
    assert not unexpected and all("rad_" in k for k in missing), (missing, unexpected)
    batch = _batch([_crystal(5, seed=1), _crystal(7, seed=2)])
    with torch.no_grad():
        o1, o2 = plain(batch), new(batch)
    torch.testing.assert_close(
        o1["energy"]["energy"], o2["energy"]["energy"], rtol=1e-12, atol=1e-14
    )
    torch.testing.assert_close(
        o1["forces"]["forces"], o2["forces"]["forces"], rtol=1e-12, atol=1e-14
    )


def test_nonzero_gate_changes_prediction_and_is_finite():
    set_seed(0)
    plain = make_tiny_atomistics(**_lattice_cfg()).double().to(DEV).eval()
    new = (
        make_tiny_atomistics(**_lattice_cfg(attn_radial_gate=4, attn_radial_gate_lmax=2))
        .double()
        .to(DEV)
    )
    new.load_state_dict(plain.state_dict(), strict=False)
    _randomize_gate(new)
    new.eval()
    batch = _batch([_crystal(5, seed=1), _crystal(3, seed=4)])
    with torch.no_grad():
        o1 = plain(batch)
    o2 = new(batch)
    assert not torch.allclose(o1["energy"]["energy"], o2["energy"]["energy"])
    loss = o2["energy"]["energy"].sum() + o2["forces"]["forces"].square().sum()
    loss.backward()
    assert torch.isfinite(loss)
    for n, p in new.named_parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all(), n
    assert new.model.layers[0].self_attn.rad_q.weight.grad.abs().sum() > 0
    assert new.model.layers[0].self_attn.rad_k.weight.grad.abs().sum() > 0


@pytest.mark.parametrize(
    "knob",
    [
        {},
        {"attn_radial_gate": 4},
        {"attn_radial_gate": 4, "attn_radial_gate_lmax": 1},
        {"attn_radial_gate": 3, "attn_radial_gate_lmax": 3},
    ],
)
def test_supercell_identity_exact_for_one_group(knob):
    set_seed(0)
    model = make_tiny_atomistics(**_lattice_cfg(**knob)).double().to(DEV)
    if knob:
        _randomize_gate(model)
    model.eval()
    base = _crystal(5, seed=2)
    sup = _supercell(base, 2, 0)
    b1, b2 = _batch([base]), _batch([sup])
    with torch.no_grad():
        o1, o2 = model(b1), model(b2)
    torch.testing.assert_close(
        2 * o1["energy"]["energy"], o2["energy"]["energy"], rtol=1e-8, atol=1e-8
    )
    f1, f2 = _real_forces(o1["forces"]["forces"], b1), _real_forces(o2["forces"]["forces"], b2)
    torch.testing.assert_close(f2, f1.repeat(2, 1), rtol=1e-8, atol=1e-8)


def test_grouped_gate_supercell_close():
    """G > 1 (one gate per head): logits exact per head, and the dir-value moments too -- assert within 1 %."""
    set_seed(0)
    model = (
        make_tiny_atomistics(**_lattice_cfg(attn_radial_gate=4, attn_radial_gate_lmax=1))
        .double()
        .to(DEV)
    )
    _randomize_gate(model)
    model.eval()
    base = _crystal(5, seed=2)
    b1, b2 = _batch([base]), _batch([_supercell(base, 2, 0)])
    with torch.no_grad():
        o1, o2 = model(b1), model(b2)
    e1, e2 = 2 * o1["energy"]["energy"], o2["energy"]["energy"]
    rel = float((e1 - e2).abs() / e1.abs().clamp_min(1e-6))
    assert torch.isfinite(e2).all() and rel < 1e-2, rel


def test_gate_sees_image_multiplicity():
    set_seed(0)
    plain = make_tiny_atomistics(**_lattice_cfg()).double().to(DEV).eval()
    new = make_tiny_atomistics(**_lattice_cfg(attn_radial_gate=4)).double().to(DEV)
    new.load_state_dict(plain.state_dict(), strict=False)
    _randomize_gate(new)
    new.eval()
    small = _crystal(2, seed=3)
    big = _atomic_data(
        small.positions * 1.6, small.atomic_numbers, small.cell.reshape(3, 3) * 1.6, device=DEV
    )
    deltas = []
    for s in (small, big):
        b = _batch([s])
        with torch.no_grad():
            deltas.append((new(b)["energy"]["energy"] - plain(b)["energy"]["energy"]).item())
    assert all(abs(d) > 1e-9 for d in deltas), deltas
    assert abs(deltas[0] - deltas[1]) > 1e-9, deltas


# ---------------------------------------------------------------------------
# gradient (conservative-force) heads on the list path
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("knob", [{}, {"attn_radial_gate": 4, "attn_radial_gate_lmax": 1}])
def test_gradient_head_forces_are_minus_energy_gradient(knob):
    """Forces of the gradient head == central finite difference of the energy, through the
    differentiable list geometry (and the eager gate when on)."""
    set_seed(0)
    model = _grad_model(**knob)
    base = _crystal(5, seed=2)
    batch = _batch([base])
    out = model(batch)
    e0 = out["energy"]["energy"].sum()
    f = _real_forces(out["forces"]["forces"], batch)
    assert torch.isfinite(f).all()
    # fp64: a 1e-5 step keeps the FD's truncation error below the bar (the one-gate-per-head model with PyTorch's init,
    #  Is curved enough that 1e-4 misses by 0.5 % on one component)
    h = 1e-5
    for atom, comp in [(0, 0), (2, 1), (4, 2)]:
        es = []
        for sign in (+1.0, -1.0):
            pos = base.positions.clone()
            pos[atom, comp] += sign * h
            moved = _atomic_data(pos, base.atomic_numbers, base.cell.reshape(3, 3), device=DEV)
            with torch.no_grad():
                es.append(model(_batch([moved]))["energy"]["energy"].sum())
        fd = -(es[0] - es[1]) / (2 * h)
        torch.testing.assert_close(f[atom, comp], fd, rtol=1e-4, atol=1e-6)
    del e0


def test_gradient_head_supercell_identity_with_gate():
    set_seed(0)
    model = _grad_model(attn_radial_gate=4, attn_radial_gate_lmax=1)
    base = _crystal(5, seed=2)
    b1, b2 = _batch([base]), _batch([_supercell(base, 2, 0)])
    o1, o2 = model(b1), model(b2)
    torch.testing.assert_close(
        2 * o1["energy"]["energy"], o2["energy"]["energy"], rtol=1e-8, atol=1e-8
    )
    f1, f2 = _real_forces(o1["forces"]["forces"], b1), _real_forces(o2["forces"]["forces"], b2)
    torch.testing.assert_close(f2, f1.repeat(2, 1), rtol=1e-7, atol=1e-8)
    torch.testing.assert_close(o1["stress"]["stress"], o2["stress"]["stress"], rtol=1e-6, atol=1e-8)


def test_dir_value_degree_four_runs_and_is_wider():
    """``attn_dir_value_lmax 4`` adds the 15 quartic monomials (34 channels); finite forward, exact
    ``lmax 3`` recovery when the quartic readout columns are zero."""
    set_seed(0)
    from nvalchemi_models.models.chi._layers.attention.features import dir_value_features

    v = torch.randn(7, 3, dtype=torch.float64)
    f3, f4 = dir_value_features(v, 3, 0.5), dir_value_features(v, 4, 0.5)
    assert f3.shape[-1] == 19 and f4.shape[-1] == 34
    torch.testing.assert_close(f4[..., :19], f3)
    torch.testing.assert_close(f4[..., 19], 0.5 * v[:, 0] ** 4)
    model = make_tiny_atomistics(**_lattice_cfg(attn_dir_value_lmax=4)).double().to(DEV).eval()
    with torch.no_grad():
        for layer in model.model.layers:
            layer.self_attn.dir_value_proj_weight.normal_(std=0.05)
    batch = _batch([_crystal(5, seed=1), _crystal(7, seed=2)])
    with torch.no_grad():
        out = model(batch)
    assert (
        torch.isfinite(out["energy"]["energy"]).all()
        and torch.isfinite(out["forces"]["forces"]).all()
    )


def test_hard_mask_is_additive_across_isolated_fragments():
    """The hard mask: pairs without an image inside the cutoff get exactly zero attention,
    so the energy of two fragments 20 A apart in a non-periodic box equals the sum of the isolated fragments."""
    set_seed(0)
    hard = (
        make_tiny_atomistics(**_lattice_cfg(attn_radial_gate=4, attn_radial_gate_lmax=1))
        .double()
        .to(DEV)
        .eval()
    )
    _randomize_gate(hard)
    # Two 3-atom fragments, 20 A apart, in a 60 A non-periodic box.
    g = torch.Generator().manual_seed(3)
    frag = torch.rand(3, 3, generator=g, dtype=torch.float64) * 1.5
    pos = torch.cat([frag, frag + torch.tensor([20.0, 0.0, 0.0], dtype=torch.float64)])
    cell = torch.eye(3, dtype=torch.float64) * 60.0
    z = torch.tensor([8, 1, 1, 6, 1, 1])
    both = _batch([_atomic_data(pos, z, cell, device=DEV)])
    a = _batch([_atomic_data(pos[:3], z[:3], cell, device=DEV)])
    b = _batch([_atomic_data(pos[3:], z[3:], cell, device=DEV)])
    with torch.no_grad():
        e_both = hard(both)["energy"]["energy"].sum()
        e_sep = hard(a)["energy"]["energy"].sum() + hard(b)["energy"]["energy"].sum()
    torch.testing.assert_close(
        e_both, e_sep, rtol=1e-9, atol=1e-9
    )  # exactly no cross-fragment attention


def _list_group_cfg(**knob):
    return _lattice_cfg(
        attn_radial_gate=4,
        attn_radial_gate_lmax=1,
        head_cutoff_caps=[6.0, 30.0],
        head_group_sizes=[2, 2],
        head_group_cutoff_init=[
            5.0,
            29.0,
        ],  # the dense group starts wide (default would be min(init, cap - 1) = 5 A)
        **knob,
    )


def test_list_head_groups_masked_dense_group_equals_sliced_list_model():
    """List head groups: with the dense 30 A group masked for the dataset, the 4-head model (2 list
    heads + 2 dense heads) equals the plain 2-head list model carrying the same (sliced) weights."""
    set_seed(0)
    big = (
        make_tiny_atomistics(**_list_group_cfg(head_group_datasets={"test_ds": [0]}))
        .double()
        .to(DEV)
        .eval()
    )
    small = (
        make_tiny_atomistics(
            **_lattice_cfg(
                attn_radial_gate=4,
                attn_radial_gate_lmax=1,
                num_attention_heads=2,
            )
        )
        .double()
        .to(DEV)
        .eval()
    )
    _randomize_gate(big)
    with torch.no_grad():
        for layer in big.model.layers:
            layer.self_attn.dir_value_proj_weight.normal_(std=0.05)
    h0, d = 2, big.config.head_dim
    cprime = big.config.dir_value_pair_channels
    hd = big.config.num_attention_heads * cprime
    sd = {}
    for k, v in big.state_dict().items():
        if (
            ".self_attn.q_proj.weight" in k
            or ".self_attn.k_proj.weight" in k
            or ".self_attn.v_proj.weight" in k
        ):
            v = v[: h0 * d]
        elif ".self_attn.o_proj.weight" in k:
            v = v[:, : h0 * d]
        elif k.endswith("dir_value_proj_weight"):
            v = torch.cat(
                [v[:, : h0 * cprime], v[:, hd : hd + h0]], dim=1
            )  # moments (head-major) + lse
        elif ".self_attn.head_envelopes." in k:
            continue  # the dense groups' envelopes do not exist in the small model
        sd[k] = v
    missing, unexpected = small.load_state_dict(sd, strict=False)
    assert not missing and not unexpected, (missing, unexpected)
    batch = _batch([_crystal(5, seed=1), _crystal(7, seed=2)])
    with torch.no_grad():
        ob, os_ = big(batch), small(batch)
    torch.testing.assert_close(
        ob["energy"]["energy"], os_["energy"]["energy"], rtol=1e-10, atol=1e-10
    )
    torch.testing.assert_close(
        ob["forces"]["forces"], os_["forces"]["forces"], rtol=1e-10, atol=1e-10
    )


def test_list_head_groups_dense_group_reaches_beyond_the_list_cutoff():
    """With the dense 30 A group ACTIVE for the dataset, two fragments 20 A apart interact (the
    list group alone, hard-masked at 6 A, is exactly additive)."""
    set_seed(0)
    active = (
        make_tiny_atomistics(**_list_group_cfg(head_group_datasets={"test_ds": [0, 1]}))
        .double()
        .to(DEV)
        .eval()
    )
    masked = (
        make_tiny_atomistics(**_list_group_cfg(head_group_datasets={"test_ds": [0]}))
        .double()
        .to(DEV)
        .eval()
    )
    masked.load_state_dict(active.state_dict())
    g = torch.Generator().manual_seed(3)
    frag = torch.rand(3, 3, generator=g, dtype=torch.float64) * 1.5
    pos = torch.cat([frag, frag + torch.tensor([20.0, 0.0, 0.0], dtype=torch.float64)])
    cell = torch.eye(3, dtype=torch.float64) * 60.0
    z = torch.tensor([8, 1, 1, 6, 1, 1])
    both = _batch([_atomic_data(pos, z, cell, device=DEV, pbc=False)])
    a = _batch([_atomic_data(pos[:3], z[:3], cell, device=DEV, pbc=False)])
    b = _batch([_atomic_data(pos[3:], z[3:], cell, device=DEV, pbc=False)])
    with torch.no_grad():
        e_active = (
            active(both)["energy"]["energy"].sum()
            - active(a)["energy"]["energy"].sum()
            - active(b)["energy"]["energy"].sum()
        )
        e_masked = (
            masked(both)["energy"]["energy"].sum()
            - masked(a)["energy"]["energy"].sum()
            - masked(b)["energy"]["energy"].sum()
        )
    assert abs(float(e_masked)) < 1e-9, float(e_masked)
    assert abs(float(e_active)) > 1e-8 and abs(float(e_active)) > 100 * abs(float(e_masked)), (
        float(e_active),
        float(e_masked),
    )
    assert torch.isfinite(active(both)["forces"]["forces"]).all()


def test_list_path_embedding_cutoff_groups_run_lattice_moments():
    """``embed_cutoff_caps`` on the list path (v3c): layer 0 runs v2's lattice-sum moments with one
    capped envelope per group over the per-atom geometry the preprocess builds for it. The energy
    depends on each group's envelope it uses; a dataset restricted to group 0 never reaches the 30 A group's envelope."""
    set_seed(0)
    for allowed, long_range_sees_grad in (([0, 1], True), ([0], False)):
        model = (
            make_tiny_atomistics(
                **_list_group_cfg(
                    embed_cutoff_caps=[6.0, 30.0],
                    embed_group_rbf_radius_scale=0.8,
                    head_group_datasets={"test_ds": allowed},
                )
            )
            .double()
            .to(DEV)
        )
        emb = model.model.embed_tokens
        assert (
            emb.embed_groups
            and emb.disp_envelope is None
            and emb.embed_group_envelopes.num_groups == 2
        )
        batch = _batch(
            [_crystal(5, seed=1, pbc=False), _crystal(7, seed=2, pbc=False)]
        )  # dense heads are molecular-only (data_preprocess checks)
        energy = model.eval()(batch)["energy"]["energy"].sum()
        assert torch.isfinite(energy)
        energy.backward()
        g = emb.embed_group_envelopes.cutoff.grad
        assert g is not None and torch.isfinite(g).all()
        assert g[0].abs().item() > 0  # the 6 A group always feeds
        assert (g[1].abs().item() > 0) is long_range_sees_grad, (allowed, g)


def test_periodic_sample_with_the_dense_group_on_raises():
    """The dense group is min-image, molecular-only: on a periodic sample the model would not be a periodic function (wrapped and unwrapped
    copies of one frame differ), so ``data_preprocess`` refuses a periodic sample whose dataset has a dense head on."""
    model = (
        make_tiny_atomistics(**_list_group_cfg(head_group_datasets={"test_ds": [0, 1]}))
        .double()
        .to(DEV)
        .eval()
    )
    with torch.no_grad(), pytest.raises(ValueError, match="periodic"):
        model(_batch([_crystal(5, seed=1)]))
    with torch.no_grad():
        model(_batch([_crystal(5, seed=1, pbc=False)]))  # the same sample as a molecule is fine
