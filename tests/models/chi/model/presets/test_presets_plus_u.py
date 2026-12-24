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
"""The auto-routed ``+U`` preset: the training split's rule per structure (``presets.is_plus_u`` / ``route_dataset_ids``), the ``route`` validation of the release record (``_release_meta``) and the serving front end (the native ``ChiModel`` and its release
packer)."""

from __future__ import annotations

import copy

import pytest
import torch

from nvalchemi_models.models.chi import _presets as P
from nvalchemi_models.models.chi._presets import (
    ROUTE_FIELDS,
    PresetError,
    ReleaseFormatError,
    check_system,
    is_plus_u,
    resolve_preset,
    route_dataset_ids,
    validate_release_config,
)
from tests.models.chi._release_fakes import _native
from tests.models.chi.conftest import make_tiny_atomistics, set_seed

U_METALS = [27, 24, 26, 25, 42, 28, 23, 74]
U_ANIONS = [8, 9]  # U_ANIONS
ROUTE = {"plus_u": "ds_u", "plain": "ds_plain", "u_metals": U_METALS, "anions": U_ANIONS}

# name -> atomic numbers
COMPOSITIONS = {
    "Fe2O3": ([26, 26, 8, 8, 8], True),
    "NiO": ([28, 8], True),
    "CoF2": ([27, 9, 9], True),
    "MnO2": ([25, 8, 8], True),
    "WO3": ([74, 8, 8, 8], True),
    "LiCoO2": ([3, 27, 8, 8], True),
    "Fe": ([26, 26], False),  # no anion
    "Fe3C": ([26, 26, 26, 6], False),  # C is not an anion here
    "Al2O3": ([13, 13, 8, 8, 8], False),  # no U metal
    "CuO": ([29, 8], False),  # Cu is not a U metal
    "FeS": ([26, 16], False),  # S is not an anion here
}


def _slot(tag: str, ds: str) -> dict:
    return {
        "energy_task": f"{tag}_energy",
        "forces_task": f"{tag}_forces",
        "datasets": [ds],
        "energy_normalizer": {"transform": "linear", "default_dataset": ds, "dataset_stats": {ds: {"mean": 0.0, "std": 1.0}}},
    }  # fmt: skip


def _heads() -> dict:
    return {
        "grad_stack": {
            "kind": "stacked_gradient_energy_force",
            "slots": [_slot("plain", "ds_plain"), _slot("plus_u", "ds_u")],
        }
    }


def _presets(charge_spin: bool = False) -> dict:
    common = {
        "embedding_group": None,
        "dispersion": "none",
        "theory": "pbe",
        "domain": "periodic",
        "variant": None,
    }
    return {
        "plain_p": {"slot": "plain", "datasets": ["ds_plain"], "charge_spin": charge_spin, **common},
        "u_p": {
            "slot": "plus_u", "datasets": ["ds_u"], "charge_spin": charge_spin, "route": copy.deepcopy(ROUTE), **common,
        },
    }  # fmt: skip


def _cfg() -> dict:
    """A pure-dict v2 release config (no torch model): ids are sorted(dataset_list) = ds_plain 0, ds_u 1."""
    return {
        "format_version": 2,
        "dataset_list": ["ds_plain", "ds_u"],
        "heads": _heads(),
        "variants": {},
        "presets": _presets(),
    }


@pytest.fixture(autouse=True)
def _fresh_warned():
    P._WARNED.clear()
    yield
    P._WARNED.clear()


# ------------------------------------------------------------------------------------------------ 1. the rule


@pytest.mark.parametrize("name", sorted(COMPOSITIONS))
def test_is_plus_u_rule_on_known_compositions(name):
    zs, want = COMPOSITIONS[name]
    p = resolve_preset(_cfg(), "u_p")
    assert is_plus_u(p, zs) is want, name


def test_resolve_carries_the_route():
    p = resolve_preset(_cfg(), "u_p")
    assert (p.dataset, p.dataset_id, p.plain_dataset, p.plain_dataset_id) == (
        "ds_u",
        1,
        "ds_plain",
        0,
    )
    assert p.u_metals == frozenset(U_METALS) and p.anions == frozenset(U_ANIONS)
    q = resolve_preset(_cfg(), "plain_p")
    assert q.plain_dataset_id is None and q.dataset_id == 0
    assert (
        resolve_preset(_cfg(), "DS_U").name == "u_p"
    )  # a member dataset resolves to the routed preset


# ------------------------------------------------------------------------------------------------ 2. route_dataset_ids


def _flat(comps):
    zs, bidx = [], []
    for i, c in enumerate(comps):
        z = COMPOSITIONS[c][0]
        zs += z
        bidx += [i] * len(z)
    return zs, bidx


def test_route_dataset_ids_on_a_mixed_batch():
    zs, bidx = _flat(["Fe2O3", "Al2O3", "NiO"])
    p = resolve_preset(_cfg(), "u_p")
    assert route_dataset_ids(p, zs, bidx, 3) == [1, 0, 1]
    # host tensors are accepted too
    assert route_dataset_ids(p, torch.tensor(zs), torch.tensor(bidx), 3) == [1, 0, 1]
    # interleaved batch index order does not matter (the rule groups by structure)
    order = list(range(len(zs)))[
        ::-1
    ]  # atoms of the three structures in reverse (interleaved structure order)
    zs2, bidx2 = [zs[i] for i in order], [bidx[i] for i in order]
    assert route_dataset_ids(p, zs2, bidx2, 3) == [1, 0, 1]


def test_route_dataset_ids_non_routed_preset():
    zs, bidx = _flat(["Fe2O3", "Al2O3", "NiO"])
    assert route_dataset_ids(resolve_preset(_cfg(), "plain_p"), zs, bidx, 3) == [
        0,
        0,
        0,
    ]  # its own id for all


def test_there_is_no_head_knob():
    """The routing is the preset's NAME; no public option forces one head (the expert dataset override does)."""
    with pytest.raises(TypeError):
        resolve_preset(_cfg(), "u_p", head="plus_u")
    assert not hasattr(resolve_preset(_cfg(), "u_p"), "head")


# ------------------------------------------------------------------------------------------------ 3. validation


def test_valid_route_passes():
    assert validate_release_config(_cfg()) == 2  # the negative control of every refusal below


def _broken(**route_edits):
    cfg = _cfg()
    for k, v in route_edits.items():
        if v is _DROP:
            del cfg["presets"]["u_p"]["route"][k]
        else:
            cfg["presets"]["u_p"]["route"][k] = v
    return cfg


_DROP = object()


def test_route_refusals():
    with pytest.raises(ReleaseFormatError, match="not one of its datasets"):
        validate_release_config(_broken(plus_u="ds_plain"))
    with pytest.raises(ReleaseFormatError, match="must be a dataset of a base preset"):
        validate_release_config(_broken(plain="ds_nope"))
    for bad in ([], ["Fe"], [26.0], [0], [119]):
        for field in ("u_metals", "anions"):
            with pytest.raises(ReleaseFormatError, match="non-empty list of atomic numbers"):
                validate_release_config(_broken(**{field: bad}))
    for field in ROUTE_FIELDS:
        with pytest.raises(ReleaseFormatError, match="route missing"):
            validate_release_config(_broken(**{field: _DROP}))


def test_route_plain_must_belong_to_a_base_preset_not_a_variant():
    cfg = _cfg()
    cfg["variants"] = {
        "v_head": {
            "lora": None, "slot": "plain", "datasets": ["ds_plain"], "embedding_group": None, "sha256": "x",
            "trained": True, "eval": {},
        }
    }  # fmt: skip
    cfg["presets"]["plain_p"]["variant"] = "v_head"
    with pytest.raises(ReleaseFormatError, match="must be a dataset of a base preset"):
        validate_release_config(cfg)


# ------------------------------------------------------------------------------------------------ 4. the native model, one structure


def _model():
    set_seed(0)
    model = make_tiny_atomistics(
        heads=_heads(),
        direct_forces=False,
        dataset_list=["ds_plain", "ds_u"],
        head_init_std=0.2,
        head_cutoff_caps=[6.0, 12.0],
        embed_cutoff_caps=[6.0, 12.0],
        max_num_elements=80,  # W = 74
    ).eval()
    model.config._replace_construction_in_place(variants={}, presets=_presets())
    return model


# (symbols, +U by the rule)
STRUCTS = (("Fe2O3", True), ("Al2O3", False), ("NiO", True))


def _inputs(
    structs, *, charge: int = 0, dataset_index: int | None = None
) -> dict[str, torch.Tensor]:
    """``structs`` (``(composition, seed)`` pairs) as one ``make_spec`` mapping: random positions in a periodic 7 A box; ``dataset_index``
    pins every structure to one head (the per-sample expert override)."""
    zs, pos, counts = [], [], []
    for sym, seed in structs:
        z = COMPOSITIONS[sym][0]
        zs += z
        pos.append(torch.rand(len(z), 3, generator=torch.Generator().manual_seed(seed)) * 4.0)
        counts.append(len(z))
    b = len(counts)
    out = {
        "atomic_numbers": torch.tensor(zs, dtype=torch.int32),
        "positions": torch.cat(pos),
        "batch_idx": torch.repeat_interleave(
            torch.arange(b, dtype=torch.int32), torch.tensor(counts)
        ),
        "batch_ptr": torch.tensor([0, *torch.tensor(counts).cumsum(0).tolist()], dtype=torch.int32),
        "cell": (torch.eye(3) * 7.0).expand(b, 3, 3).contiguous(),
        "pbc": torch.ones(b, 3, dtype=torch.bool),
        "charge": torch.full((b,), charge, dtype=torch.int32),
        "spin": torch.zeros(b, dtype=torch.int32),
    }
    if dataset_index is not None:
        out["dataset_index"] = torch.full((b,), dataset_index, dtype=torch.int32)
    return out


def _run(native, structs, **kw):
    """``(energy, forces, served datasets)`` of one call."""
    out = native(_inputs(structs, **kw))
    return out["energy"], out["forces"], list(native._reference.served_datasets)


def test_native_routes_per_structure():
    model = _model()
    native = _native(model, preset="u_p")
    for i, (sym, plus_u) in enumerate(STRUCTS):
        _, _, served = _run(native, [(sym, i)])
        assert served == ["ds_u" if plus_u else "ds_plain"], sym
    w = native._reference
    assert w.default_dataset_id == 1 and w.preset.plain_dataset_id == 0


def test_native_dataset_index_pins_one_head():
    model = _model()
    for head, ds_id, ds in (("plain", 0, "ds_plain"), ("plus_u", 1, "ds_u")):
        native = _native(model, preset="u_p")
        for i, (sym, _) in enumerate(STRUCTS):
            _, _, served = _run(native, [(sym, i)], dataset_index=ds_id)
            assert served == [ds], (head, sym)


def test_native_routed_equals_the_explicit_head_per_structure():
    """The routed preset serves each structure exactly as the same model pinned to that structure's head. Same dataset id, same pack
    of ONE structure, same CPU torch path: the arithmetic is identical, so the comparison is bitwise (``torch.equal`` semantics)."""
    model = _model()
    routed = _native(model, preset="u_p")
    pin = {"plus_u": (_native(model, preset="u_p"), 1), "plain": (_native(model, preset="u_p"), 0)}
    base = _native(model, preset="plain_p")  # the plain base preset itself
    energies = {}
    for i, (sym, plus_u) in enumerate(STRUCTS):
        e, f, _ = _run(routed, [(sym, i)])
        head = "plus_u" if plus_u else "plain"
        e_pin, f_pin, _ = _run(pin[head][0], [(sym, i)], dataset_index=pin[head][1])
        assert torch.equal(e, e_pin) and torch.equal(f, f_pin), sym
        # the other head answers differently (the test can tell the heads apart)
        other, other_id = pin["plain" if plus_u else "plus_u"]
        e_other, _, _ = _run(other, [(sym, i)], dataset_index=other_id)
        assert not torch.equal(e_other, e), sym
        energies[sym] = (e, f)
    e_base, f_base, _ = _run(
        base, [("Al2O3", 1)]
    )  # a non-+U structure equals the plain base preset's answer
    assert torch.equal(energies["Al2O3"][0], e_base) and torch.equal(energies["Al2O3"][1], f_base)


# ------------------------------------------------------------------------------------------------ 5. a batch


def test_native_routes_a_mixed_batch_and_matches_each_structure_alone():
    model = _model()
    structs = [(sym, i) for i, (sym, _) in enumerate(STRUCTS)]
    native = _native(model, preset="u_p")
    e, _, served = _run(native, structs)
    assert served == ["ds_u", "ds_plain", "ds_u"]
    assert e.shape == (3, 1)
    for i, (sym, seed) in enumerate(structs):
        e_alone, _, served_alone = _run(_native(model, preset="u_p"), [(sym, seed)])
        assert served_alone == [served[i]]
        # batch vs alone differ only by fp32 summation order of the packed layout (not bitwise); a wrong head differs by O(1)
        torch.testing.assert_close(e[i], e_alone[0], rtol=0, atol=1e-5)


def test_native_dataset_index_pins_one_head_on_a_batch():
    """``dataset_index`` on every structure: every structure on that head; it equals the routed answer where the rule picks the same
    head and differs where it does not."""
    model = _model()
    structs = [(sym, i) for i, (sym, _) in enumerate(STRUCTS)]
    routed, _, _ = _run(_native(model, preset="u_p"), structs)
    for ds_id, plus in ((1, True), (0, False)):
        pinned, _, _ = _run(_native(model, preset="u_p"), structs, dataset_index=ds_id)
        for i, (_sym, plus_u) in enumerate(STRUCTS):
            if plus_u == plus:
                torch.testing.assert_close(pinned[i], routed[i], rtol=0, atol=1e-6)
            else:
                assert abs(float(pinned[i]) - float(routed[i])) > 1e-4


def test_routed_dataset_ids_directly_on_a_hand_built_batch():
    """No forward: ``_routed_dataset_ids`` on a minimal data object (also covers a per-sample ``dataset_id`` property winning)."""
    w = _native(_model(), preset="u_p")._reference_serving()
    zs, bidx = _flat(["Fe2O3", "Al2O3", "NiO"])

    class Data(dict):
        atomic_numbers = torch.tensor(zs)
        batch_idx = torch.tensor(bidx)
        positions = torch.zeros(len(zs), 3)

    ids = w._routed_dataset_ids(Data(), 3)
    assert ids.tolist() == [1, 0, 1] and w.served_datasets == ["ds_u", "ds_plain", "ds_u"]
    explicit = Data(dataset_id=torch.tensor([0, 0, 0]))
    assert w._routed_dataset_ids(explicit, 3).tolist() == [0, 0, 0]


# ------------------------------------------------------------------------------------------------ 6. refusals keep holding


def test_routed_preset_keeps_the_call_time_refusals():
    p = resolve_preset(_cfg(), "u_p")
    check_system(p, periodic=True)
    with pytest.raises(PresetError, match="charge / spin"):
        check_system(p, periodic=True, charge=1.0)
    with pytest.raises(PresetError, match="charge / spin"):
        check_system(p, periodic=True, spin=3.0)
    with pytest.raises(PresetError, match="required"):
        resolve_preset(_cfg(), None)
    with pytest.raises(PresetError, match="unknown preset"):
        resolve_preset(_cfg(), "nope")


def test_native_refuses_charge_on_a_routed_preset():
    native = _native(_model(), preset="u_p")
    with pytest.raises(PresetError, match="charge / spin"):
        native(_inputs([("Fe2O3", 0)], charge=1))


def test_native_records_the_served_head_without_routing_too():
    model = _model()
    structs = [(sym, i) for i, (sym, _) in enumerate(STRUCTS)]
    _, _, served = _run(_native(model, preset="u_p"), structs, dataset_index=1)
    assert served == ["ds_u"] * 3
    _, _, served = _run(_native(model, preset="plain_p"), structs)
    assert served == ["ds_plain"] * 3
