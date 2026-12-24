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
"""A domain-decomposed system runs ONE dataset, chosen by preset NAME: ``dataset_id_of_preset`` resolves it in the model's own namespace, refuses a preset the
loaded weights do not serve (a LoRA variant the model was not loaded for, a composition-routed preset), and a predictor loaded for a preset refuses a call that
names another dataset. CPU only (tiny presets config; the predictor's scope check is called on a bare object)."""

from __future__ import annotations

import copy
from types import SimpleNamespace

import pytest
import torch

from nvalchemi_models.models.chi._backends.cute.domain_decomposition.predict import DomainPredictor
from nvalchemi_models.models.chi._backends.cute.planning.route_report import Refusal
from nvalchemi_models.models.chi._inputs.adapters import dataset_key_to_id_from_config
from nvalchemi_models.models.chi._presets import PresetError
from nvalchemi_models.models.chi.domain_decomposition import (
    DomainPresetRefused,
    dataset_id_of_preset,
)
from tests.models.chi.conftest import make_tiny_atomistics, set_seed


def _slot(tag: str, ds: str) -> dict:
    return {
        "energy_task": f"{tag}_energy",
        "forces_task": f"{tag}_forces",
        "datasets": [ds],
        "energy_normalizer": {"transform": "linear", "default_dataset": ds, "dataset_stats": {ds: {"mean": 0.0, "std": 1.0}}},
    }  # fmt: skip


ROUTE = {"plus_u": "ds_u", "plain": "ds_b", "u_metals": [26, 28], "anions": [8, 9]}


def _model():
    set_seed(0)
    heads = {
        "grad_stack": {
            "kind": "stacked_gradient_energy_force",
            "slots": [_slot("old", "ds_a"), _slot("new", "ds_b"), _slot("u", "ds_u")],
        }
    }
    model = make_tiny_atomistics(
        heads=heads,
        direct_forces=False,
        dataset_list=["ds_u", "ds_a", "ds_b", "ds_c"],  # sorted: ds_a 0, ds_b 1, ds_c 2, ds_u 3
        head_init_std=0.2,
        head_cutoff_caps=[6.0, 12.0],
        embed_cutoff_caps=[6.0, 12.0],
        max_num_elements=80,
    ).eval()
    common = {"embedding_group": None, "dispersion": "none", "theory": "pbe", "charge_spin": False}
    presets = {
        "mol": {"slot": "old", "datasets": ["ds_a", "ds_c"], "domain": "molecule", "variant": None, **common},
        "per": {"slot": "new", "datasets": ["ds_b"], "domain": "periodic", "variant": None, **common},
        "lora": {"slot": "new", "datasets": ["ds_b"], "domain": "periodic", "variant": "v_lora", **common},
        "u_routed": {"slot": "u", "datasets": ["ds_u"], "domain": "periodic", "variant": None, "route": copy.deepcopy(ROUTE), **common},
    }  # fmt: skip
    variants = {"v_lora": {"lora": {"rank": 2, "alpha": 4, "targets": ["q_proj"]}}}
    model.config._replace_construction_in_place(variants=variants, presets=presets)
    return model


def test_the_id_is_the_models_own_by_name():
    m = _model()
    ids = dataset_key_to_id_from_config(m.config)
    assert dataset_id_of_preset(m, "per") == ids["ds_b"] == 1
    assert dataset_id_of_preset(m, "mol") == ids["ds_a"] == 0  # the representative member
    assert dataset_id_of_preset(m, "PER") == 1  # preset names are case-insensitive, as everywhere
    assert dataset_id_of_preset(m, "ds_c") == 0  # a member dataset name resolves to its BASE preset


def test_a_chi_model_wrapper_is_accepted():
    m = _model()
    wrapper = SimpleNamespace(potential=m)
    assert dataset_id_of_preset(wrapper, "per") == dataset_id_of_preset(m, "per")


def test_an_unknown_preset_lists_the_available_ones():
    with pytest.raises(PresetError, match="unknown preset 'nope'.*mol"):
        dataset_id_of_preset(_model(), "nope")


def test_a_lora_preset_is_refused_unless_the_model_was_loaded_for_the_variant():
    m = _model()
    with pytest.raises(DomainPresetRefused, match="LoRA variant") as err:
        dataset_id_of_preset(m, "lora")
    assert err.value.code == "preset_variant_not_loaded" and isinstance(
        err.value, (Refusal, ValueError)
    )
    m.release_variant = "v_lora"  # the folded serving copy ChiModel hands the runtime
    assert dataset_id_of_preset(m, "lora") == 1
    with pytest.raises(
        DomainPresetRefused
    ):  # a model loaded for the variant serves only its presets
        dataset_id_of_preset(m, "mol")


def test_a_routed_preset_is_refused():
    with pytest.raises(DomainPresetRefused, match="one dataset") as err:
        dataset_id_of_preset(_model(), "u_routed")
    assert (
        err.value.code == "preset_routed" and "ds_b" in str(err.value) and "ds_u" in str(err.value)
    )


def _predictor(dataset_id):
    p = object.__new__(DomainPredictor)
    p.dataset_id = dataset_id
    p.pipe = SimpleNamespace(spec=None)
    p._refuse_unserved_arch = lambda: None
    return p


def test_a_call_for_another_dataset_is_refused():
    p = _predictor(1)
    with pytest.raises(DomainPresetRefused, match="dataset id 0.*is 1") as err:
        p.check_scope(128, torch.ones(3, dtype=torch.bool), torch.tensor([0]))
    assert err.value.code == "preset_dataset_mismatch" and err.value.entry == "DomainPredictor"


def test_predict_all_sorts_inside_and_returns_the_callers_order(monkeypatch):
    """``DomainPredictor.predict_all``: all atoms in any order; the step sees them in the curve order, the forces come back in the caller's order."""
    from nvalchemi_models.models.chi._backends.cute import spatial_sort
    from nvalchemi_models.models.chi._backends.cute.domain_decomposition.predict import DomainResult

    n = 6
    order = torch.tensor([3, 0, 5, 1, 4, 2])
    monkeypatch.setattr(spatial_sort, "hilbert_system_order", lambda pos, system, cell, pbc: order)
    seen = {}

    def predict(pos, z, n_total, cell, pbc, dataset_id, **kw):
        seen.update(pos=pos, z=z, n=n_total, kw=kw)
        return DomainResult(
            torch.tensor(1.5, dtype=torch.float64), pos * 2.0, torch.arange(n_total), torch.ones(6)
        )

    stub = SimpleNamespace(world=1, predict=predict)
    pos = torch.arange(n * 3, dtype=torch.float32).reshape(n, 3)
    z = torch.arange(n) + 1
    res = DomainPredictor.predict_all(
        stub,
        pos,
        z,
        torch.eye(3),
        torch.ones(3, dtype=torch.bool),
        torch.zeros(1, dtype=torch.long),
        want_stress=True,
        charge=None,
        multiplicity=None,
    )
    assert (
        torch.equal(seen["pos"], pos[order])
        and torch.equal(seen["z"], z[order])
        and seen["n"] == n
        and seen["kw"]["want_stress"]
    )
    assert torch.equal(res.forces, pos * 2.0)  # row i is the caller's atom i
    assert (
        torch.equal(res.gids, torch.arange(n))
        and float(res.energy) == 1.5
        and res.stress.shape == (6,)
    )
    with pytest.raises(ValueError, match="whole system on one rank"):
        DomainPredictor.predict_all(
            SimpleNamespace(world=2),
            pos,
            z,
            torch.eye(3),
            torch.ones(3, dtype=torch.bool),
            torch.zeros(1, dtype=torch.long),
        )


def test_the_single_call_limit_is_public():
    from nvalchemi_models.models.chi.domain_decomposition import SINGLE_CALL_MAX_ATOMS

    assert SINGLE_CALL_MAX_ATOMS == 131072


def test_the_domain_route_takes_a_multiplicity_and_refuses_a_public_spin():
    from nvalchemi_models.models.chi._backends.cute.domain_decomposition.predict import (
        check_multiplicity,
    )

    check_multiplicity(None, None)  # the route's default: neutral singlet
    check_multiplicity(torch.tensor([1]), None)  # singlet
    check_multiplicity(torch.tensor([3]), None)  # triplet
    with pytest.raises(TypeError, match="multiplicity = spin \\+ 1"):
        check_multiplicity(None, torch.tensor([0]))  # a public 2S passed as spin=
    with pytest.raises(ValueError, match="unknown-spin"):
        check_multiplicity(torch.tensor([0]), None)  # 0 is not a singlet
