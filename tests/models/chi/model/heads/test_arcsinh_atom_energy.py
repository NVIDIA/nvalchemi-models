# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``transform: arcsinh_atom`` -- the EXTENSIVE per-atom arcsinh energy transform."""

from __future__ import annotations

import pytest
import torch

from nvalchemi_models.models.chi._heads.stacked import ENERGY_ARCSINH_ATOM_CLAMP
from tests.models.chi.conftest import make_tiny_atomistics, pack_synthetic_samples, set_seed

_DEV = "cuda" if torch.cuda.is_available() else "cpu"
_MU, _SIGMA = 0.4, 2.0


def _heads(transform: str):
    return {
        "ef_stack": {
            "kind": "stacked_direct_energy_force",
            "slots": [
                {
                    "energy_task": "energy",
                    "forces_task": "forces",
                    "energy_normalizer": {
                        "transform": transform,
                        "default_dataset": "test_ds",
                        "dataset_stats": {"test_ds": {"mean": _MU, "std": _SIGMA}},
                    },
                    "forces_normalizer": {
                        "transform": "linear",
                        "default_dataset": "test_ds",
                        "dataset_stats": {"test_ds": {"mean": 0.0, "std": 1.0}},
                    },
                }
            ],
        }
    }


def _model(transform: str, **over):
    set_seed(0)
    m = make_tiny_atomistics(heads=_heads(transform), **over)
    return m.double().to(_DEV).eval()


def _mol(pos: torch.Tensor, z: torch.Tensor):
    """Non-periodic molecule in a 300 A box (the production molecular setting)."""
    from tests.models.chi._batches import system_data

    n = pos.shape[0]
    data = system_data(
        positions=pos.to(_DEV),
        atomic_numbers=z.to(_DEV),
        cell=(torch.eye(3, dtype=pos.dtype) * 300.0).unsqueeze(0).to(_DEV),
        pbc=torch.zeros(1, 3, dtype=torch.bool, device=_DEV),
        charge=torch.zeros(1, 1, device=_DEV),
        spin=torch.zeros(1, 1, device=_DEV),
        energy=torch.zeros(1, 1, dtype=pos.dtype, device=_DEV),
        forces=torch.zeros((n, 3), dtype=pos.dtype, device=_DEV),
        dataset_id=torch.zeros(1, 1, dtype=torch.long, device=_DEV),
    )
    return data


def _fragments():
    """A (5 atoms) and B (6 atoms), each inside a ~4 A cube; B sits 60 A away from A
    (10x the 6 A cutoff) so the only coupling left in the AB box is the e^-23 floor."""
    g = torch.Generator().manual_seed(3)
    pa = torch.rand(5, 3, generator=g, dtype=torch.float64) * 4.0 + 100.0
    pb = torch.rand(6, 3, generator=g, dtype=torch.float64) * 4.0 + 160.0
    za = torch.randint(1, 20, (5,), generator=g)
    zb = torch.randint(1, 20, (6,), generator=g)
    return (pa, za), (pb, zb)


def _batch(samples):
    b = pack_synthetic_samples(samples, max_atoms_per_pack=16, fixed_num_packs=2)
    b.pos = b.pos.double()
    return b


def _activations(model, batch) -> torch.Tensor:
    """Per-atom energy ACTIVATIONS e_i (the head's channel 0) on the real atoms."""
    hs = model.heads["ef_stack"].head
    captured = {}
    h = hs.register_forward_hook(
        lambda _m, _i, out: captured.__setitem__("e", out[..., 0].detach())
    )
    try:
        with torch.no_grad():
            model(batch)
    finally:
        h.remove()
    return captured["e"][batch.atom_mask]


def _scale_head(model, batch, *, std: float = 1.0, bias: float = 0.5):
    """Rescale the head's energy channel so the per-atom activations have the given
    std (random init gives ~1e-2, where sinh is linear) and an off-zero mean, so the
    sinh is genuinely nonlinear and the atoms are heterogeneous."""
    hs = model.heads["ef_stack"].head
    s0 = float(_activations(model, batch).std())
    assert s0 > 0
    with torch.no_grad():
        hs.down_W[..., 0] *= std / s0
        hs.down_b[..., 0] += bias


def _energies(model, batch):
    with torch.no_grad():
        return model.predict(batch)["energy"]["energy"].reshape(-1).double()


# ---------------------------------------------------------------------------
# 1. additivity
# ---------------------------------------------------------------------------


def _predict_with_activations(model, batch, act_of_z):
    """Physical energies with the head's energy ACTIVATION e_i replaced by
    ``act_of_z(Z_i)`` (the same per-atom value whichever batch an atom sits in), so
    the three batches (A, B, AB) see identical per-atom inputs to the transform."""
    hs = model.heads["ef_stack"].head
    act = act_of_z(batch.atomic_numbers.double()).to(_DEV)  # (P, N)

    def hook(_mod, _inp, out):
        out = out.clone()
        out[..., 0] = act.unsqueeze(-1).to(out.dtype)
        return out

    h = hs.register_forward_hook(hook)
    try:
        return _energies(model, batch)
    finally:
        h.remove()


def _designed_gap() -> tuple[float, float, torch.Tensor]:
    """E_AB - (E_A + E_B) with designed activations e_i = Z_i / 4 (0.25 .. 4.75,
    inside the clamp), plus the analytic values the transform must produce."""
    model = _model("arcsinh_atom")
    (pa, za), (pb, zb) = _fragments()
    act = lambda z: z / 4.0  # noqa: E731
    e_a = _predict_with_activations(model, _batch([_mol(pa, za)]), act)[0]
    e_b = _predict_with_activations(model, _batch([_mol(pb, zb)]), act)[0]
    e_ab = _predict_with_activations(
        model, _batch([_mol(torch.cat([pa, pb]), torch.cat([za, zb]))]), act
    )[0]
    ea, eb = act(za.double()), act(zb.double())
    f = lambda e: (_SIGMA * torch.sinh(e) + _MU).sum()  # noqa: E731
    analytic = torch.stack([f(ea), f(eb), f(torch.cat([ea, eb]))]).to(e_a.device)
    torch.testing.assert_close(torch.stack([e_a, e_b, e_ab]), analytic, rtol=1e-9, atol=1e-9)
    gap = float((e_ab - (e_a + e_b)).abs())
    return gap, float((e_a + e_b).abs()), analytic


def test_arcsinh_atom_energy_is_additive_over_distant_fragments():
    gap, scale, _ = _designed_gap()
    assert gap <= 1e-9 * max(scale, 1.0), (gap, scale)


def test_arcsinh_atom_is_additive_with_random_head_weights():
    """The real head (random weights rescaled to O(1), heterogeneous activations),
    not designed activations: only the e^-23 attention floor couples the fragments."""
    model = _model("arcsinh_atom")
    (pa, za), (pb, zb) = _fragments()
    batch_ab = _batch([_mol(torch.cat([pa, pb]), torch.cat([za, zb]))])
    _scale_head(model, batch_ab)
    assert float(_activations(model, batch_ab).std()) > 0.5
    e_a = _energies(model, _batch([_mol(pa, za)]))[0]
    e_b = _energies(model, _batch([_mol(pb, zb)]))[0]
    e_ab = _energies(model, batch_ab)[0]
    gap = float((e_ab - (e_a + e_b)).abs())
    assert gap <= 1e-6 * max(float((e_a + e_b).abs()), 1.0), gap


# ---------------------------------------------------------------------------
# 2. homogeneous equivalence (prediction + energy gradient)
# ---------------------------------------------------------------------------


def _make_homogeneous(model, value: float):
    """Zero the head's energy weights; a constant bias = the same activation on every atom."""
    hs = model.heads["ef_stack"].head
    with torch.no_grad():
        hs.down_W[..., 0].zero_()
        hs.down_b[..., 0] = value


def test_homogeneous_activations_give_n_sigma_sinh():
    (pa, za), (pb, zb) = _fragments()
    batch = _batch([_mol(pa, za), _mol(pb, zb)])
    new = _model("arcsinh_atom")
    for value in (0.0, 0.7, -1.9):
        _make_homogeneous(new, value)
        e_new = _energies(new, batch)
        natoms = batch.natoms.double().to(e_new.device)
        expect = natoms * (_SIGMA * torch.sinh(torch.tensor(value, dtype=torch.float64)) + _MU)
        torch.testing.assert_close(e_new, expect.to(e_new.device), rtol=1e-10, atol=1e-10)


def _energy_grad_wrt_activations(model, batch, activation: torch.Tensor):
    """Gradient of the summed PHYSICAL energy w.r.t. the per-atom energy ACTIVATION ``e_i`` (the head's channel 0), captured by replacing
    the head output with a leaf through a hook (eval mode: the inference forward + denormalization, with grad)."""
    hs = model.heads["ef_stack"].head
    captured = {}

    def hook(_mod, _inp, out):
        out = out.detach().clone()
        out[..., 0] = activation.to(out.dtype)
        out.requires_grad_(True)
        captured["out"] = out
        return out

    h = hs.register_forward_hook(hook)
    try:
        model.eval()
        batch = model.adapt_input(batch)
        energy = model.denormalize_predictions(model(batch), batch)["energy"]["energy"].sum()
        energy.backward()
    finally:
        h.remove()
    return captured["out"].grad[..., 0].squeeze(-1).detach(), energy.detach()  # (P, N)


def test_homogeneous_gradient_is_sigma_cosh():
    """dE/de_i = sigma_d cosh(e_i) on every real atom (inside the clamp), whatever the structure: the per-atom transform the forces of an
    arcsinh_atom head go through."""
    (pa, za), (pb, zb) = _fragments()
    batch = _batch([_mol(pa, za), _mol(pb, zb)])
    model = _model("arcsinh_atom")
    act = torch.full(
        (*batch.atom_mask.shape, 1), 0.8, dtype=torch.float64, device=_DEV
    )  # (P, N, K=1)
    grad, energy = _energy_grad_wrt_activations(model, batch, act)
    assert torch.isfinite(energy)
    mask = batch.atom_mask
    expect = torch.full_like(
        grad[mask], _SIGMA * torch.cosh(torch.tensor(0.8, dtype=torch.float64)).item()
    )
    torch.testing.assert_close(grad[mask], expect, rtol=1e-10, atol=1e-12)
    assert torch.all(grad[~mask] == 0)


# ---------------------------------------------------------------------------
# 3. heterogeneous gradient: finite, clamp caps a runaway atom
# ---------------------------------------------------------------------------


def test_heterogeneous_gradient_is_finite_and_clamp_caps_a_runaway_atom():
    (pa, za), (pb, zb) = _fragments()
    batch = _batch([_mol(pa, za), _mol(pb, zb)])
    model = _model("arcsinh_atom")
    g = torch.Generator().manual_seed(5)
    act = (torch.randn(*batch.atom_mask.shape, 1, generator=g, dtype=torch.float64) * 1.5).to(_DEV)
    grad, energy = _energy_grad_wrt_activations(model, batch, act)
    assert torch.isfinite(energy) and torch.isfinite(grad).all()
    # One atom far outside the clamp: its gradient is exactly 0 (clamped) and the
    # energy contribution is capped at sigma*sinh(c).
    act2 = act.clone()
    act2[0, 0, 0] = 50.0
    grad2, energy2 = _energy_grad_wrt_activations(model, batch, act2)
    assert torch.isfinite(energy2) and torch.isfinite(grad2).all()
    assert float(grad2[0, 0]) == 0.0  # clamped: d sinh(clamp(e))/de = 0 beyond c
    norm = model.heads["ef_stack"].energy_transform.normalizer
    e = norm.atom_energy_physical(act2.permute(2, 0, 1), batch)  # (K, P, N)
    cap = _SIGMA * torch.sinh(torch.tensor(ENERGY_ARCSINH_ATOM_CLAMP, dtype=torch.float64)) + _MU
    torch.testing.assert_close(e[0, 0, 0].cpu(), cap, rtol=1e-12, atol=1e-12)
    assert float(e.abs().max()) <= float(cap) + 1e-9


# ---------------------------------------------------------------------------
# 4. guards + plumbing
# ---------------------------------------------------------------------------


def test_normalizer_guards():
    from nvalchemi_models.models.chi._heads.stacked import BatchedDatasetNormalizer

    with pytest.raises(ValueError, match="energy kind only"):
        BatchedDatasetNormalizer(
            num_slots=1, num_datasets=1, target_kind="atom", transform="arcsinh_atom"
        )
    with pytest.raises(ValueError, match="summed-energy arcsinh"):
        BatchedDatasetNormalizer(
            num_slots=1, num_datasets=1, target_kind="energy", transform="arcsinh"
        )
    # the per-component arcsinh stays for forces / stress
    BatchedDatasetNormalizer(num_slots=1, num_datasets=1, target_kind="system", transform="arcsinh")
    assert ENERGY_ARCSINH_ATOM_CLAMP == 6.0


def test_denorm_is_identity_and_norm_is_the_loss_compression():
    from types import SimpleNamespace

    from nvalchemi_models.models.chi._heads.stacked import BatchedDatasetNormalizer

    n = BatchedDatasetNormalizer(
        num_slots=1, num_datasets=1, target_kind="energy", transform="arcsinh_atom"
    )
    n.set_slot_stats(0, {0: {"mean": _MU, "std": _SIGMA}})
    b = SimpleNamespace(dataset_id=torch.tensor([0, 0]), natoms=torch.tensor([3, 5]))
    e = torch.tensor([[7.0, -2.0]], dtype=torch.float64)
    torch.testing.assert_close(n.denorm(e, b), e)
    nat = torch.tensor([3.0, 5.0], dtype=torch.float64)
    torch.testing.assert_close(n.norm(e, b)[0], nat * torch.asinh((e[0] / nat - _MU) / _SIGMA))


def test_summed_energy_arcsinh_does_not_build():
    """A model whose energy head asks for the summed-energy ``arcsinh`` is refused at construction (``arcsinh_atom`` builds)."""
    assert _model("arcsinh_atom").heads["ef_stack"].energy_atom_transform
    with pytest.raises(ValueError, match="summed-energy arcsinh"):
        _model("arcsinh")


def _grad_heads():
    h = _heads("arcsinh_atom")
    h["ef_stack"]["kind"] = "stacked_gradient_energy_force"
    del h["ef_stack"]["slots"][0]["forces_normalizer"]  # gradient forces stay physical
    return h


def _grad_model():
    set_seed(0)
    m = make_tiny_atomistics(heads=_grad_heads(), direct_forces=False)
    return m.double().to(_DEV).eval()


def test_gradient_head_accepts_arcsinh_atom_and_is_additive():
    """Gradient head + ``arcsinh_atom``: constructs, and two fragments 60 A apart in one
    box carry the sum of their separate energies (the per-atom sinh runs before the sum)."""
    model = _grad_model()
    (pa, za), (pb, zb) = _fragments()
    batch_ab = _batch([_mol(torch.cat([pa, pb]), torch.cat([za, zb]))])
    _scale_head(model, batch_ab)
    e_a = _energies(model, _batch([_mol(pa, za)]))[0]
    e_b = _energies(model, _batch([_mol(pb, zb)]))[0]
    e_ab = _energies(model, batch_ab)[0]
    gap = float((e_ab - (e_a + e_b)).abs())
    assert gap <= 1e-6 * max(float((e_a + e_b).abs()), 1.0), gap


def test_gradient_head_arcsinh_atom_energy_is_the_per_atom_sinh_sum():
    """E_phys == sum_i sigma sinh(clamp(e_i)) + mu over the real atoms (no refs here)."""
    model = _grad_model()
    (pa, za), _ = _fragments()
    batch = _batch([_mol(pa, za)])
    _scale_head(model, batch)
    acts = _activations(model, batch)  # real atoms' e_i
    clamp = ENERGY_ARCSINH_ATOM_CLAMP
    manual = float((_SIGMA * torch.sinh(acts.clamp(-clamp, clamp)) + _MU).sum())
    pred = float(_energies(model, batch)[0])
    assert pred == pytest.approx(manual, rel=1e-9, abs=1e-9)


def test_gradient_head_arcsinh_atom_forces_match_finite_difference():
    """Forces are -dE_phys/dpos of the extensive arcsinh energy (central difference, fp64)."""
    model = _grad_model()
    (pa, za), _ = _fragments()
    batch = _batch([_mol(pa, za)])
    _scale_head(model, batch)
    with torch.no_grad():
        out = model.predict(batch)
    forces = out["forces"]["forces"]
    pack, atom = batch.atom_mask.nonzero()[0].tolist()
    h = 1e-4
    es = []
    for sign in (+1.0, -1.0):
        pert = _batch([_mol(pa, za)])
        pert.pos = pert.pos.detach().clone()
        pert.pos[pack, atom, 0] += sign * h
        es.append(float(_energies(model, pert)[0]))
    fd = -(es[0] - es[1]) / (2 * h)
    assert float(forces[pack, atom, 0]) == pytest.approx(fd, rel=1e-4, abs=1e-6)
