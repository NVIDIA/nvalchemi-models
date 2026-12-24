# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Isolated-atom reference energies, CPU."""

from __future__ import annotations

import pytest
import torch

from nvalchemi_models.models.chi._presets import ReleaseFormatError, check_iso_atom_refs
from tests.models.chi._batches import stack_systems, system_data
from tests.models.chi._release_fakes import _native, chi_inputs
from tests.models.chi.conftest import make_tiny_atomistics, set_seed

E_H, E_O, E_O_MINUS = -1.25, -7.5, -8.0  # synthetic table values (no third-party data in the repo)
REFS = {
    "tables": {
        "t": {"source": "test", "energies": {"1": {"0": E_H}, "8": {"0": E_O, "-1": E_O_MINUS}}}
    },
    "datasets": {"test_ds": "t"},
}


def _model(refs=REFS):
    set_seed(0)
    kw = {} if refs is None else {"iso_atom_refs": refs}
    return make_tiny_atomistics(
        direct_forces=False,
        head_init_std=0.2,
        head_cutoff_caps=[6.0, 12.0],
        embed_cutoff_caps=[6.0, 12.0],
        **kw,
    ).eval()


# ------------------------------------------------------------------------------------------ the contract
def test_validation_accepts_the_table_and_returns_it_per_dataset():
    got = check_iso_atom_refs(REFS, ["test_ds", "other"])
    assert got == {"test_ds": {(1, 0): E_H, (8, 0): E_O, (8, -1): E_O_MINUS}}


@pytest.mark.parametrize(
    "refs, match",
    [
        ({"tables": {}}, "tables"),
        (
            {"tables": {"t": {"source": "s", "energies": {"0": {"0": 1.0}}}}, "datasets": {}},
            "atomic number",
        ),
        (
            {"tables": {"t": {"source": "s", "energies": {"119": {"0": 1.0}}}}, "datasets": {}},
            "atomic number",
        ),
        (
            {"tables": {"t": {"source": "s", "energies": {"1": {"0.5": 1.0}}}}, "datasets": {}},
            "not an integer",
        ),
        (
            {
                "tables": {"t": {"source": "s", "energies": {"1": {"0": float("nan")}}}},
                "datasets": {},
            },
            "finite",
        ),
        (
            {
                "tables": {"t": {"source": "s", "energies": {"1": {"0": 1.0}}}},
                "datasets": {"nope": "t"},
            },
            "not in dataset_list",
        ),
        (
            {
                "tables": {"t": {"source": "s", "energies": {"1": {"0": 1.0}}}},
                "datasets": {"test_ds": "u"},
            },
            "not defined",
        ),
        ({"tables": {"t": {"energies": {"1": {"0": 1.0}}}}, "datasets": {}}, "source"),
    ],
)
def test_validation_refuses_a_malformed_table(refs, match):
    with pytest.raises(ReleaseFormatError, match=match):
        check_iso_atom_refs(refs, ["test_ds"])


def test_validation_refuses_a_preset_split_across_tables():
    refs = {
        "tables": {
            "a": {"source": "s", "energies": {"1": {"0": 1.0}}},
            "b": {"source": "s", "energies": {"1": {"0": 2.0}}},
        },
        "datasets": {"d1": "a", "d2": "b"},
    }
    presets = {"p": {"datasets": ["d1", "d2"]}}
    with pytest.raises(ReleaseFormatError, match="one table or none per preset"):
        check_iso_atom_refs(refs, ["d1", "d2"], presets)
    refs["datasets"] = {"d1": "a"}  # a member mapped, the other not: also split
    with pytest.raises(ReleaseFormatError, match="one table or none per preset"):
        check_iso_atom_refs(refs, ["d1", "d2"], presets)
    refs["datasets"] = {"d1": "a", "d2": "a"}
    assert check_iso_atom_refs(refs, ["d1", "d2"], presets)["d2"] == {(1, 0): 1.0}


def test_the_table_rides_the_config_round_trip():
    from nvalchemi_models.models.chi._settings import ChiSettings

    cfg = _model().config
    assert cfg.iso_atom_refs == REFS
    back = ChiSettings(**cfg.to_dict())
    assert back.iso_atom_refs == REFS
    assert "iso_atom_refs" not in _model(None).config.to_dict()  # written only when set


# ------------------------------------------------------------------------------------------ the native model (reference run)
def _data(n, *, pbc=False, z=None, charge=0, seed=0):
    g = torch.Generator().manual_seed(seed)
    pos = torch.rand((n, 3), generator=g) * 4.0 + 4.0
    nums = torch.tensor(
        z if z is not None else [8, 1, 1, 6, 7][:n] + [1] * max(0, n - 5), dtype=torch.long
    )[:n]
    return system_data(
        positions=pos, atomic_numbers=nums, cell=(torch.eye(3) * 12.0).unsqueeze(0), pbc=torch.tensor([[pbc] * 3]),
        charge=torch.full((1, 1), float(charge)), spin=torch.ones(1, 1),
    )  # fmt: skip


def _energies_forces(model, items):
    """Energies, forces and the runtime of one call of the native model's reference run on ``items`` (one batch)."""
    native = _native(model)
    out = native(chi_inputs(stack_systems(items)))
    return (
        out["energy"].double().reshape(-1),
        out["forces"].double().reshape(-1, 3),
        native._reference.runtime,
    )


def _atom(z, *, charge=0, pbc=False):
    return _data(1, z=[z], charge=charge, pbc=pbc)


def _water():
    return _data(3, z=[8, 1, 1], seed=3)


def test_a_lone_atom_is_answered_from_the_table_with_zero_forces():
    model = _model()
    for z, e in ((1, E_H), (8, E_O)):
        got, f, rt = _energies_forces(model, [_atom(z)])
        assert got.item() == pytest.approx(e, abs=1e-9)  # the table value (fp64 energy)
        assert torch.equal(f, torch.zeros(1, 3, dtype=f.dtype))
        assert rt.last_iso_atom_hits == (0,)
    got, _, _ = _energies_forces(model, [_atom(8, charge=-1)])
    assert got.item() == pytest.approx(E_O_MINUS, abs=1e-9)


def test_a_charge_or_element_miss_is_the_models():
    model, ref = _model(), _model(None)
    for at_kw in ({"z": 8, "charge": 1}, {"z": 6}):  # O+ and C: no entry
        e, _, rt = _energies_forces(model, [_atom(**at_kw)])
        e0, _, _ = _energies_forces(ref, [_atom(**at_kw)])
        assert e.item() == e0.item()  # the model's answer, unchanged by the table
        assert rt.last_iso_atom_hits == ()


def test_a_periodic_one_atom_cell_never_hits_the_table():
    e, _, rt = _energies_forces(_model(), [_atom(1, pbc=True)])
    e0, _, _ = _energies_forces(_model(None), [_atom(1, pbc=True)])
    assert e.item() == e0.item() and e.item() != E_H
    assert rt.last_iso_atom_hits == ()


def test_a_multi_atom_system_and_an_unmapped_dataset_are_the_models():
    e, _, _ = _energies_forces(_model(), [_water()])
    e0, _, _ = _energies_forces(_model(None), [_water()])
    assert e.item() == e0.item()
    e, _, rt = _energies_forces(_model({**REFS, "datasets": {}}), [_atom(1)])
    assert e.item() != E_H and rt.last_iso_atom_hits == ()


# ------------------------------------------------------------------------------------------ batched
def test_batched_mixed_sizes_override_only_the_lone_atoms():
    items = [
        _data(3, seed=1),
        _data(1, z=[1]),
        _data(5, seed=2),
        _data(1, z=[8], pbc=True),
        _data(1, z=[8]),
    ]
    e, f, rt = _energies_forces(_model(), items)
    e0, f0, _ = _energies_forces(_model(None), items)
    assert rt.last_iso_atom_hits == (1, 4)
    assert e[1].item() == pytest.approx(E_H, abs=1e-9) and e[4].item() == pytest.approx(
        E_O, abs=1e-9
    )
    for s in (0, 2, 3):  # multi-atom and the periodic lone atom: the model's, untouched
        assert e[s].item() == e0[s].item()
    rows = [0, *torch.tensor([len(d.atomic_numbers) for d in items]).cumsum(0).tolist()]
    for s in (1, 4):
        assert torch.equal(f[rows[s] : rows[s + 1]], torch.zeros(1, 3, dtype=f.dtype))
    keep = torch.ones(len(f), dtype=torch.bool)
    keep[[rows[1], rows[4]]] = False
    assert torch.equal(f[keep], f0[keep])


def test_a_batch_of_only_table_hits_runs_no_model():
    items = [_data(1, z=[1]), _data(1, z=[8])]
    e, f, rt = _energies_forces(_model(), items)
    assert e.tolist() == pytest.approx([E_H, E_O], abs=1e-9) and torch.equal(f, torch.zeros_like(f))
    assert rt.last_path == "iso_atom_table"


def test_a_packed_batch_without_a_lone_atom_is_decided_from_the_host_counts():
    """The release packer's host atom counts (``meta["natoms_list"]``) decide a batch with no one-atom sample without reading any device
    field: the normal N > 1 path adds no op (zero_torch_ops stays FEWER-only). A bare namespace with only the counts proves no read."""
    from types import SimpleNamespace

    from nvalchemi_models.models.chi._iso_atoms import IsoAtomTable

    tab = IsoAtomTable({0: {(1, 0): E_H}})
    assert tab.hits(SimpleNamespace(meta={"natoms_list": [3, 5, 2]})) == []


def test_the_release_packer_records_the_host_atom_counts():
    items = [_data(3, seed=1), _data(1, z=[1]), _data(5, seed=2)]
    _, _, rt = _energies_forces(_model(), items)
    assert rt.last_iso_atom_hits == (1,)
