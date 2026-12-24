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

"""Presets as the one selector (``nvalchemi_models.models.chi._presets``) and its entry points: ``resolve_preset`` / ``check_system``, and the
native model's preset resolution (``ChiServing(preset=)`` / ``select_preset``) and refusals."""

from __future__ import annotations

import warnings

import pytest
import torch

from nvalchemi_models.models.chi import _presets as P
from nvalchemi_models.models.chi._presets import (
    PresetError,
    check_system,
    resolve_preset,
)
from tests.models.chi._release_fakes import _native
from tests.models.chi.conftest import make_tiny_atomistics, set_seed


def _slot(tag: str, ds: str) -> dict:
    return {
        "energy_task": f"{tag}_energy",
        "forces_task": f"{tag}_forces",
        "datasets": [ds],
        "energy_normalizer": {"transform": "linear", "default_dataset": ds, "dataset_stats": {ds: {"mean": 0.0, "std": 1.0}}},
    }  # fmt: skip


def _model(presets=True):
    set_seed(0)
    heads = {
        "grad_stack": {
            "kind": "stacked_gradient_energy_force",
            "slots": [_slot("old", "ds_a"), _slot("new", "ds_b")],
        }
    }
    model = make_tiny_atomistics(
        heads=heads,
        direct_forces=False,
        dataset_list=["ds_a", "ds_b", "ds_c"],
        head_init_std=0.2,
        head_cutoff_caps=[6.0, 12.0],
        embed_cutoff_caps=[6.0, 12.0],
    ).eval()
    if presets:
        common = {"embedding_group": None, "dispersion": "none", "theory": "pbe"}
        variants = {"v_lora": {"lora": {"rank": 2, "alpha": 4, "targets": ["q_proj"]}}}
        presets = {
            "mol": {"slot": "old", "datasets": ["ds_a", "ds_c"], "domain": "molecule", "charge_spin": False,
                    "variant": None, **common},
            "per": {"slot": "new", "datasets": ["ds_b"], "domain": "periodic", "charge_spin": True,
                    "variant": None, **common},
            "lora": {"slot": "new", "datasets": ["ds_b"], "domain": "periodic", "charge_spin": True,
                     "variant": "v_lora", **common},
        }  # fmt: skip
        model.config._replace_construction_in_place(variants=variants, presets=presets)
    return model


@pytest.fixture(autouse=True)
def _fresh_warned():
    P._WARNED.clear()
    yield
    P._WARNED.clear()


def test_resolve_by_name_and_member_dataset_case_insensitive():
    cfg = _model().config
    p = resolve_preset(cfg, "MOL")
    assert p.name == "mol" and p.slot == "old" and p.dataset == "ds_a" and p.dataset_id == 0
    assert (p.energy_task, p.forces_task, p.stress_task) == ("old_energy", "old_forces", None)
    q = resolve_preset(cfg, "DS_B")
    assert q.name == "per" and q.dataset_id == 1
    assert resolve_preset(cfg, "ds_c").name == "mol"  # a member that is not the representative


def test_resolve_refusals():
    cfg = _model().config
    with pytest.raises(PresetError, match="required") as e:
        resolve_preset(cfg, None)
    assert "mol" in str(e.value) and "per" in str(e.value)
    with pytest.raises(PresetError, match="unknown preset"):
        resolve_preset(cfg, "nope")
    assert resolve_preset(
        cfg, "lora"
    ).exclusive  # a LoRA preset resolves (step 4a); the loaded model decides (check_loaded_variant)
    with pytest.raises(PresetError, match="no presets"):
        resolve_preset(_model(presets=False).config, "mol")


def test_check_system_refusals_and_one_time_warning():
    cfg = _model().config
    mol, per = resolve_preset(cfg, "mol"), resolve_preset(cfg, "per")
    check_system(mol, periodic=False)
    check_system(
        mol, periodic=True
    )  # periodic input on a molecule preset: the runtime's route decides, not the preset
    with pytest.raises(PresetError, match="charge / spin"):
        check_system(mol, periodic=False, charge=1.0)
    with pytest.raises(PresetError, match="charge / spin"):
        check_system(mol, periodic=False, spin=3.0)
    check_system(per, periodic=True, charge=2.0, spin=2.0)
    with pytest.warns(UserWarning, match="outside its training domain"):
        check_system(per, periodic=False)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        check_system(per, periodic=False)  # once


def _h2(*, periodic=False, charge=0) -> dict[str, torch.Tensor]:
    """H2 as the ``make_spec`` mapping (a 5 A periodic box, or a molecule)."""
    return {
        "atomic_numbers": torch.tensor([1, 1], dtype=torch.int32),
        "positions": torch.tensor([[0.0, 0.0, 0.0], [0.0, 0.0, 0.74]]),
        "batch_idx": torch.zeros(2, dtype=torch.int32),
        "batch_ptr": torch.tensor([0, 2], dtype=torch.int32),
        "cell": (torch.eye(3) * (5.0 if periodic else 0.0)).unsqueeze(0),
        "pbc": torch.full((1, 3), periodic, dtype=torch.bool),
        "charge": torch.tensor([charge], dtype=torch.int32),
        "spin": torch.zeros(1, dtype=torch.int32),
    }


def _packer(model, preset=None):
    """The release packer of the native model's reference run (CPU) serving ``preset``."""
    return _native(model, preset=preset)._reference_serving()


def test_native_preset_sets_dataset_and_tasks():
    model = _model()
    w = _packer(model, "per")
    assert w.default_dataset_id == 1 and w.preset.name == "per"
    assert (w.preset.energy_task, w.preset.forces_task, w.preset.stress_task) == (
        "new_energy",
        "new_forces",
        None,
    )
    w = _packer(model, "ds_c")
    assert w.default_dataset_id == 0 and w.preset.energy_task == "old_energy"


def test_native_selection_rules():
    model = _model()
    with pytest.raises(PresetError, match="Available presets"):
        _packer(model)
    with pytest.raises(PresetError, match="Available presets"):
        _native(model)(_h2())
    native = _native(model)
    native.select_preset("per")
    assert native.served_preset == "per" and native._reference_serving().preset.name == "per"
    with pytest.raises(PresetError, match="unknown preset"):
        native.select_preset("nope")
    with pytest.raises(PresetError, match="no presets"):
        _packer(_model(presets=False), "mol")
    assert _packer(_model(presets=False)).preset is None


def test_native_serves_periodic_on_a_molecule_preset_and_refuses_charge_on_a_neutral_one():
    """No blanket preset rule for periodic input on a molecule preset: this tiny model has no dense group live, so the runtime serves it
    (the dense_periodic_plain refusal of a dense dataset is the runtime's)."""
    native = _native(_model(), preset="mol")
    assert torch.isfinite(native(_h2(periodic=True))["energy"]).all()
    with pytest.raises(PresetError, match="charge / spin"):
        native(_h2(charge=1))


def test_packer_call_time_check_runs_on_the_signature():
    w = _packer(_model(), "mol")

    def sig(pbc, charge, spin):
        return {
            "pbc": torch.tensor([[pbc] * 3, [False] * 3]),
            "charge": torch.tensor([charge, 0.0]),
            "spin": torch.tensor([spin, 1.0]),
        }

    w._check_preset(sig(False, 0.0, 1.0))
    w._check_preset(
        sig(True, 0.0, 1.0)
    )  # periodic on a molecule preset: the runtime's route decides
    with pytest.raises(PresetError, match="charge / spin"):
        w._check_preset(sig(False, -1.0, 1.0))


def _one_dataset_model():
    set_seed(0)
    heads = {
        "grad_stack": {"kind": "stacked_gradient_energy_force", "slots": [_slot("old", "ds_a")]}
    }
    return make_tiny_atomistics(heads=heads, direct_forces=False, dataset_list=["ds_a"], head_init_std=0.2,
                                head_cutoff_caps=[6.0, 12.0], embed_cutoff_caps=[6.0, 12.0]).eval()  # fmt: skip


def test_a_file_without_presets_and_several_datasets_needs_the_dataset_named():
    """A format-1 file serving several datasets has no default dataset: a structure without its own ``dataset_index`` raises, naming the
    datasets (it would otherwise run as dataset 0, another dataset's embedding row, normaliser and element references); a structure
    that names its dataset is served."""
    native = _native(_model(presets=False))
    with pytest.raises(PresetError, match=r"no presets and serves 3 datasets \(ds_a, ds_b, ds_c\)"):
        native(_h2())
    out = native({**_h2(), "dataset_index": torch.tensor([1], dtype=torch.int32)})
    assert torch.isfinite(out["energy"]).all()


def test_a_file_without_presets_and_one_dataset_serves_it_unnamed():
    native = _native(_one_dataset_model())
    unnamed = native(_h2())["energy"]
    named = native({**_h2(), "dataset_index": torch.tensor([0], dtype=torch.int32)})["energy"]
    assert torch.equal(unnamed, named)
