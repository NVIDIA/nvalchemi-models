# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A tiny stacked head group built from the MODEL's classes (the oracle of the release head tests) and its mirror in release form (spec, slot specs, state dict, tensors)."""

from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace

import torch

from nvalchemi_models.models.chi._backends.cute.planning import HeadFwdInputs, ModelSpec
from nvalchemi_models.models.chi._heads.stacked import (
    BatchedDatasetElementReferences,
    BatchedDatasetNormalizer,
    BatchedHeadStack,
    BatchedTransform,
    EnergyForceSlot,
    EnergyForceStressSlot,
    GradientStackedHeadGroup,
    StackedHeadGroup,
)

D, INTER, K, DS, NZ = 24, 48, 3, 4, 10
NAMES = ["a", "b", "c", "d"]
OWNER = [0, 1, 2, 0]  # dataset id -> owning slot (all owned)
EPS = 1e-6


@dataclass
class Case:
    spec: ModelSpec
    group: StackedHeadGroup
    slots: list
    state_dict: dict
    x: torch.Tensor  # (M, D) fp32 head input (pre final norm)
    batch: SimpleNamespace  # the model's batch view
    inputs: HeadFwdInputs
    norm: torch.nn.RMSNorm


def build(
    kind="direct",
    e_tr="linear",
    f_tr="linear",
    s_tr="linear",
    stress=False,
    down_mult=None,
    seed=0,
    scale=0.4,
):
    g = torch.Generator().manual_seed(seed)
    out_dim = 1 if kind == "gradient" else (10 if stress else 4)
    slot_specs = tuple(
        (
            EnergyForceStressSlot(f"e{i}", f"f{i}", f"s{i}")
            if stress
            else EnergyForceSlot(f"e{i}", f"f{i}")
        )
        for i in range(K)
    )
    head = BatchedHeadStack(
        K,
        D,
        INTER,
        out_dim,
        "silu",
        down_mult=1.0 if down_mult is None else down_mult,
    )
    with torch.no_grad():
        for p in (head.gate_W, head.up_W, head.down_W):
            p.copy_(torch.randn(p.shape, generator=g) * scale)
        head.down_b.copy_(torch.randn(head.down_b.shape, generator=g) * 0.1)

    def norm(kind_, tr):
        n = BatchedDatasetNormalizer(K, DS, kind_, tr)
        for k in range(K):
            cells = {}
            for ds in range(DS):
                if (k + ds) % 3 != 2:  # leave some cells unregistered (identity)
                    cells[ds] = {
                        "mean": 0.0 if tr == "arcsinh_norm" else 0.3 * (k + 1) - 0.1 * ds,
                        "std": 0.5 + 0.25 * ((k + ds) % 4),
                    }
            n.set_slot_stats(k, cells)
        return n

    refs = BatchedDatasetElementReferences(K, DS, NZ)
    with torch.no_grad():
        refs.refs_table.copy_(
            torch.randn(refs.refs_table.shape, generator=g, dtype=torch.float64) * 5.0
        )
    et = BatchedTransform(norm("energy", e_tr), refs)
    ft = BatchedTransform(norm("atom", f_tr)) if kind == "direct" else None
    st = BatchedTransform(norm("system", s_tr)) if (kind == "direct" and stress) else None
    cls = StackedHeadGroup if kind == "direct" else GradientStackedHeadGroup
    d2s = torch.tensor(OWNER, dtype=torch.long)
    group = cls(None, slot_specs, head, et, ft, st, dataset_to_slot=d2s)
    group.eval()
    rn = torch.nn.RMSNorm(D, eps=EPS)
    with torch.no_grad():
        rn.weight.copy_(1.0 + 0.2 * torch.randn(D, generator=g))

    # 2 packs x 8 atoms, 4 sample slots; non-monotone raw ids, padding -1, sample 3 empty
    sid = torch.tensor([[2, 2, 0, 0, 0, 0, 0, -1], [1, 1, 1, 1, 1, 1, 1, 1]])
    z = torch.randint(1, NZ, (2, 8), generator=g)
    ds_of_sample = torch.tensor([2, 0, 1, 3])  # sample 0 -> dataset c(2), 1 -> a(0), 2 -> b(1)
    m = 16
    x = torch.randn(m, D, generator=g) * 2.0
    x[7] = (
        1e3  # padding row: finite garbage (the model multiplies by the mask, so NaN would poison its own energy)
    )
    natoms = torch.stack([(sid == s).sum() for s in range(4)])
    batch = SimpleNamespace(
        sample_id=sid,
        atom_mask=sid >= 0,
        atomic_numbers=z,
        dataset_id=ds_of_sample,
        natoms=natoms,
    )
    spec = ModelSpec(
        hidden=D,
        heads=2,
        head_dim=12,
        layers=1,
        mlp_dim=48,
        head_slots=K,
        head_kind=kind,
        with_stress=stress,
        energy_transform=e_tr,
        num_elements=NZ,
        num_datasets=DS,
    )
    sd = {"model.norm.weight": rn.weight.detach().clone()}
    sd.update({f"heads.g.{k}": v.detach().clone() for k, v in group.state_dict().items()})

    def nspec(tr, kind_):
        stats = {}
        return {"transform": tr, "dataset_stats": stats}

    slots = []
    for k in range(K):
        owned = [NAMES[i] for i in range(DS) if OWNER[i] == k]
        slots.append({
            "datasets": owned,
            "energy_normalizer": {"transform": e_tr, "dataset_stats": {n: {} for n in owned}},
            **({"forces_normalizer": {"transform": f_tr, "dataset_stats": {n: {} for n in owned}}} if kind == "direct" else {}),
            **({"stress_normalizer": {"transform": s_tr, "dataset_stats": {n: {} for n in owned}}} if (kind == "direct" and stress) else {}),
        })  # fmt: skip
    inputs = HeadFwdInputs(x_last=x, sample_id=sid, atomic_numbers=z, dataset_id=ds_of_sample)
    return Case(spec, group, slots, sd, x, batch, inputs, rn)


def oracle_predict(c: Case):
    """The model's predict path on the case: (energy (K,S) f64, forces (P,N,K,3), stress (K,S,6) | None)."""
    with torch.no_grad():
        nr = c.norm(c.x).reshape(2, 8, D)
        st = (
            c.group.stacked_forward({"node_reps": nr}, c.batch)
            if c.spec.head_kind == "direct"
            else None
        )
        if st is not None:
            st = c.group.denormalize(st, c.batch)
            return st.energy_stack, st.forces_stack, st.stress_stack
    nr = c.norm(c.x).reshape(2, 8, D)
    _stack, e_phys = c.group.energy_from_hidden(nr, c.batch)
    return e_phys.detach(), None, None


def oracle_seed(c: Case):
    """The model's autograd UNIT seed: d(sum_s routed E_phys[slot(s), s])/dx_last."""
    x = c.x.detach().clone().requires_grad_(True)
    nr = c.norm(x).reshape(2, 8, D)
    _stack, e_phys = c.group.energy_from_hidden(nr, c.batch)
    _slot, _owned, routed = c.group._route_energy(e_phys, c.batch)
    tot = routed.sum()
    (g,) = torch.autograd.grad(tot, x)
    return g
