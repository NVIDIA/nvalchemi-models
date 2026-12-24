# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The fused list layer's contract (``ChiSettings.uses_list_attention``) and the exact per-head gate."""

from __future__ import annotations

import pytest
import torch

from tests.models.chi.conftest import make_tiny_atomistics, pack_synthetic_samples, set_seed

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")

_CELL = torch.tensor([[3.4, 0.0, 0.0], [0.3, 3.9, 0.0], [0.1, 0.4, 4.2]], dtype=torch.float64)
_M = -23.0


# ------------------------------------------------------------------------------------------------ helpers


def _atomic_data(pos, z, cell, *, pbc: bool, device):
    from tests.models.chi._batches import system_data

    n = pos.shape[0]
    dtype = pos.dtype
    data = system_data(
        positions=pos.to(device),
        atomic_numbers=z.to(device),
        cell=cell.unsqueeze(0).to(device),
        pbc=torch.full((1, 3), bool(pbc), dtype=torch.bool, device=device),
        charge=torch.zeros(1, 1, device=device),
        spin=torch.zeros(1, 1, device=device),
        energy=torch.zeros(1, 1, dtype=dtype, device=device),
        forces=torch.zeros((n, 3), dtype=dtype, device=device),
    )
    data.add_system_property("dataset_id", torch.zeros(1, 1, dtype=torch.long, device=device))
    return data


def _crystal(
    n_atoms: int, *, seed: int = 0, device="cuda", dtype=torch.float64, cell=_CELL, pbc: bool = True
):
    g = torch.Generator().manual_seed(seed)
    frac = torch.rand(n_atoms, 3, generator=g, dtype=torch.float64)
    pos = (frac @ cell).to(dtype)
    z = torch.randint(1, 20, (n_atoms,), generator=g)
    return _atomic_data(pos, z, cell.to(dtype), pbc=pbc, device=device)


def _molecule(
    n_atoms: int, *, seed: int = 0, device="cuda", dtype=torch.float64, spread: float = 4.0
):
    """A compact molecule in a 300 A box, no PBC (the production molecular convention)."""
    g = torch.Generator().manual_seed(seed)
    pos = (torch.rand(n_atoms, 3, generator=g, dtype=torch.float64) * spread).to(dtype)
    z = torch.randint(1, 20, (n_atoms,), generator=g)
    cell = torch.eye(3, dtype=dtype) * 300.0
    return _atomic_data(pos, z, cell, pbc=False, device=device)


def _supercell(sample, factor: int = 2, axis: int = 0):
    pos = sample.positions
    cell = sample.cell.reshape(3, 3)
    shifts = torch.stack([cell[axis] * k for k in range(factor)])
    new_pos = (pos.unsqueeze(0) + shifts.unsqueeze(1)).reshape(-1, 3)
    new_cell = cell.clone()
    new_cell[axis] = cell[axis] * factor
    return _atomic_data(
        new_pos, sample.atomic_numbers.repeat(factor), new_cell, pbc=True, device=pos.device
    )


def _batch(samples, max_atoms_per_pack=12, dtype=torch.float64):
    batch = pack_synthetic_samples(
        samples, max_atoms_per_pack=max_atoms_per_pack, fixed_num_packs=2
    )
    batch.pos = batch.pos.to(dtype)
    return batch


def _real_forces(forces, batch):
    return forces.reshape(-1, 3)[batch.atom_mask.reshape(-1)]


def _lattice_cfg(**overrides):
    base = {
        "lattice_max_neighbors": 512,
        "linear_bias_min_value": _M,
        "envelope_cutoff_max": 6.0,
        "learnable_cutoff_init": 5.0,
        "embedding_learnable_cutoff_init": 5.0,
        "disp_rbf_count": 8,
        "attn_dir_value": True,
        "attn_dir_value_lmax": 3,
        "attn_dir_value_cubic_scale": 1.0 / 36.0,
    }
    base.update(overrides)
    return base


def _v3_cfg(**overrides):
    """The v3 layer shape the kernels are specialised to (24 x 128 heads in 12 + 12, one gate per list head)
    on a tiny hidden size."""
    cfg = _lattice_cfg(
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=24,
        head_dim=128,
        lattice_max_neighbors=1024,
        attn_radial_gate=4,
        attn_radial_gate_lmax=3,
        attn_radial_gate_clamp=10.0,
        head_cutoff_caps=[6.0, 30.0],
        head_group_sizes=[12, 12],
        head_group_cutoff_init=[5.0, 29.0],
    )
    cfg.update(overrides)
    return cfg


def _randomize(model, gate_std=0.1, dv_std=0.05):
    with torch.no_grad():
        for layer in model.model.layers:
            attn = layer.self_attn
            if hasattr(attn, "rad_q"):
                attn.rad_q.weight.normal_(std=gate_std)
                attn.rad_k.weight.normal_(std=gate_std)
            if hasattr(attn, "dir_value_proj_weight"):
                attn.dir_value_proj_weight.normal_(std=dv_std)


# ------------------------------------------------------------------------------------------------ 1. exact gate (torch)


def test_exact_gate_makes_the_supercell_identity_tight_for_several_groups():
    """Distinct per-head gates: the exact per-head pair value keeps the merge identity to fp64 precision (the retired
    group-mean form only approximated it)."""
    set_seed(0)
    cfg = _lattice_cfg(attn_radial_gate=4, attn_radial_gate_lmax=1)
    model = make_tiny_atomistics(**cfg).double().cuda()
    _randomize(model, gate_std=1.0)
    model.eval()
    base = _crystal(5, seed=2)
    b1, b2 = _batch([base]), _batch([_supercell(base, 2, 0)])
    with torch.no_grad():
        o1, o2 = model(b1), model(b2)
    torch.testing.assert_close(
        2 * o1["energy"]["energy"], o2["energy"]["energy"], rtol=1e-8, atol=1e-8
    )
    f1, f2 = _real_forces(o1["forces"]["forces"], b1), _real_forces(o2["forces"]["forces"], b2)
    torch.testing.assert_close(f2, f1.repeat(2, 1), rtol=1e-8, atol=1e-8)


def test_the_fused_list_layer_serves_the_v3_layer_only():
    """``ChiSettings.uses_list_attention``: the v3 layer runs the fused list layer; outside its contract (a 512-image list) the dense
    torch attention, the reason named by ``list_attn_contract_violation``."""
    from nvalchemi_models.models.chi._settings import ChiSettings
    from tests.models.chi.conftest import _tiny_chi_config_kwargs

    v3 = ChiSettings(**_tiny_chi_config_kwargs(**_v3_cfg()))
    assert v3.uses_list_attention() and v3.list_attn_contract_violation() is None
    narrow = ChiSettings(**_tiny_chi_config_kwargs(**_v3_cfg(lattice_max_neighbors=512)))
    assert not narrow.uses_list_attention()
    assert "lattice_max_neighbors" in narrow.list_attn_contract_violation()
