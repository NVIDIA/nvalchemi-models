# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Shared fixtures of the lattice / list-path model tests."""

from __future__ import annotations

import torch

from tests.models.chi.conftest import make_tiny_atomistics, pack_synthetic_samples

_M = -23.0
_CELL = torch.tensor([[3.4, 0.0, 0.0], [0.3, 3.9, 0.0], [0.1, 0.4, 4.2]], dtype=torch.float64)
# CUDA when there is one, else the CPU: fp64 models take the torch reference geometry on either
DEV = "cuda" if torch.cuda.is_available() else "cpu"


# ---------------------------------------------------------------------------
# heads and samples
# ---------------------------------------------------------------------------


def _efs_heads(dataset_keys=("test_ds",)):
    ident = {
        "transform": "linear",
        "default_dataset": dataset_keys[0],
        "dataset_stats": {ds: {"mean": 0.0, "std": 1.0} for ds in dataset_keys},
    }
    return {
        "efs_stack": {
            "kind": "stacked_direct_energy_force_stress",
            "slots": [
                {
                    "energy_task": "energy",
                    "forces_task": "forces",
                    "stress_task": "stress",
                    "energy_normalizer": dict(ident),
                    "forces_normalizer": dict(ident),
                    "stress_normalizer": dict(ident),
                }
            ],
        }
    }


def _atomic_data(pos, z, cell, *, device, dataset_id: int = 0, pbc: bool = True):
    from tests.models.chi._batches import system_data

    n = pos.shape[0]
    dtype = pos.dtype
    data = system_data(
        positions=pos.to(device),
        atomic_numbers=z.to(device),
        cell=cell.unsqueeze(0).to(device),
        pbc=torch.full((1, 3), pbc, dtype=torch.bool, device=device),
        charge=torch.zeros(1, 1, device=device),
        spin=torch.zeros(1, 1, device=device),
        energy=torch.zeros(1, 1, dtype=dtype, device=device),
        forces=torch.zeros((n, 3), dtype=dtype, device=device),
    )
    data.add_system_property(
        "dataset_id", torch.full((1, 1), int(dataset_id), dtype=torch.long, device=device)
    )
    return data


def _crystal(n_atoms: int, *, seed: int = 0, device=DEV, dtype=torch.float64, pbc: bool = True):
    g = torch.Generator().manual_seed(seed)
    frac = torch.rand(n_atoms, 3, generator=g, dtype=torch.float64)
    pos = (frac @ _CELL).to(dtype)
    z = torch.randint(1, 20, (n_atoms,), generator=g)
    return _atomic_data(pos, z, _CELL.to(dtype), device=device, pbc=pbc)


def _crystal_of(ds_idx, n, *, seed, device, dtype=torch.float64, pbc: bool = True):
    """``_crystal`` with the sample stamped ``dataset_id = ds_idx``."""
    g = torch.Generator().manual_seed(seed)
    frac = torch.rand(n, 3, generator=g, dtype=torch.float64)
    pos = (frac @ _CELL).to(dtype)
    z = torch.randint(1, 20, (n,), generator=g)
    return _atomic_data(pos, z, _CELL.to(dtype), device=device, dataset_id=ds_idx, pbc=pbc)


def _supercell(sample, factor: int = 2, axis: int = 0):
    pos = sample.positions
    cell = sample.cell.reshape(3, 3)
    shifts = torch.stack([cell[axis] * k for k in range(factor)])
    new_pos = (pos.unsqueeze(0) + shifts.unsqueeze(1)).reshape(-1, 3)
    new_cell = cell.clone()
    new_cell[axis] = cell[axis] * factor
    return _atomic_data(new_pos, sample.atomic_numbers.repeat(factor), new_cell, device=pos.device)


def _real_forces(forces, batch):
    return forces.reshape(-1, 3)[batch.atom_mask.reshape(-1)]


def _to_double(batch):
    """Every floating tensor of the packed batch (fields + targets) in fp64, for a double() model."""
    import dataclasses

    for f in dataclasses.fields(batch):
        v = getattr(batch, f.name)
        if torch.is_tensor(v) and torch.is_floating_point(v):
            setattr(batch, f.name, v.double())
    for k, v in list(batch.targets.items()):
        if torch.is_tensor(v) and torch.is_floating_point(v):
            batch.targets[k] = v.double()
    return batch


# ---------------------------------------------------------------------------
# the list-path test model
# ---------------------------------------------------------------------------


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


def _batch(samples, max_atoms_per_pack=12):
    batch = pack_synthetic_samples(
        samples, max_atoms_per_pack=max_atoms_per_pack, fixed_num_packs=2
    )
    batch.pos = batch.pos.double()
    return batch


def _randomize_gate(model):
    with torch.no_grad():
        for layer in model.model.layers:
            if not hasattr(layer.self_attn, "rad_q"):  # ungated model (attn_radial_gate = 0)
                continue
            layer.self_attn.rad_q.weight.normal_(std=1.0)
            layer.self_attn.rad_k.weight.normal_(std=1.0)


def _grad_model(**knob):
    from tests.models.chi.conftest import make_tiny_gradient_heads

    cfg = _lattice_cfg(direct_forces=False, regress_stress=True, **knob)
    model = (
        make_tiny_atomistics(heads=make_tiny_gradient_heads(with_stress=True), **cfg)
        .double()
        .to(DEV)
    )
    if cfg.get("attn_radial_gate", 0) > 0:
        _randomize_gate(model)
    with torch.no_grad():
        for layer in model.model.layers:  # open the zero-init dir-value readout
            layer.self_attn.dir_value_proj_weight.normal_(std=0.05)
    return model.eval()
