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

"""The release checkpoint contract (``nvalchemi_models.models.chi._presets``): format 2 configs (base + head-only / LoRA variants, presets, identity) refuse every broken contract, the group hashes split the base from each variant, and the per-slot statistics live in the tensors only (``strip_slot_values`` / ``fill_slot_values``)."""

from __future__ import annotations

import copy
import json

import pytest
import torch

from nvalchemi_models.models.chi._presets import (
    RELEASE_MODEL_TYPE,
    ReleaseFormatError,
    group_hashes,
    model_identity,
    validate_release_config,
)
from tests.models.chi.conftest import make_tiny_atomistics, set_seed


def _slot(tag: str, ds: str) -> dict:
    return {
        "energy_task": f"{tag}_energy",
        "forces_task": f"{tag}_forces",
        "datasets": [ds],
        "energy_normalizer": {"transform": "linear", "default_dataset": ds, "dataset_stats": {ds: {"mean": 0.0, "std": 1.0}}},
    }  # fmt: skip


def _model(groups=None):
    """Two stacked-gradient slots: ``old`` owns ds_a (the base), ``new`` owns ds_b (the variant's)."""
    set_seed(0)
    heads = {
        "grad_stack": {
            "kind": "stacked_gradient_energy_force",
            "slots": [_slot("old", "ds_a"), _slot("new", "ds_b")],
        }
    }
    return make_tiny_atomistics(
        heads=heads,
        direct_forces=False,
        dataset_list=["ds_a", "ds_b"],
        head_init_std=0.2,
        dataset_embedding_groups=groups,
    )


def _state(model) -> dict:
    return {k: v.detach().clone().contiguous() for k, v in model.state_dict().items()}


def _cfg(model) -> dict:
    return json.loads(json.dumps(model.config.to_dict(), default=str))


MODEL_ID = "chi-0-1k-cons"


def _v2_cfg(model, lora=None) -> dict:
    cfg = _cfg(model)
    cfg["format_version"] = 2
    cfg["model_type"] = "chi"  # the release identity
    cfg.pop("architectures", None)
    cfg.update(model_identity(MODEL_ID))
    cfg["variants"] = {
        "v_new": {
            "lora": lora,
            "slot": "new",
            "datasets": ["ds_b"],
            "embedding_group": None,
            "sha256": None,
            "trained": {},
            "eval": {},
        }
    }
    common = {"domain": "molecule", "charge_spin": "any", "theory": "pbe", "dispersion": "none"}
    cfg["presets"] = {
        "base_p": {
            "slot": "old",
            "datasets": ["ds_a"],
            "embedding_group": "ds_a",
            "variant": None,
            **common,
        },
        "new_p": {
            "slot": "new",
            "datasets": ["ds_b"],
            "embedding_group": "ds_b",
            "variant": "v_new",
            **common,
        },
    }
    return cfg


def _head_key(state: dict) -> str:
    return next(k for k in state if k.endswith("gate_W"))


def test_hashes_split_base_from_variant():
    model = _model()
    state, cfg = _state(model), _v2_cfg(model)
    h0 = group_hashes(state, cfg)
    key = _head_key(state)
    # a BASE slot row (slot 0): the base hash changes, the variant's does not
    t = {k: v.clone() for k, v in state.items()}
    t[key][0].view(-1)[0] += 1.0
    h1 = group_hashes(t, cfg)
    assert h1["sha256.base"] != h0["sha256.base"]
    assert h1["sha256.variant.v_new"] == h0["sha256.variant.v_new"]
    # the VARIANT's slot row (slot 1): only the variant's hash changes
    t = {k: v.clone() for k, v in state.items()}
    t[key][1].view(-1)[0] += 1.0
    h2 = group_hashes(t, cfg)
    assert h2["sha256.base"] == h0["sha256.base"]
    assert h2["sha256.variant.v_new"] != h0["sha256.variant.v_new"]


def test_variant_reusing_a_base_embedding_group_owns_no_row():
    """The +U case: the variant's dataset reuses a base embedding group (its row is the base's), so the row stays in sha256.base.
    Three datasets in two groups (a model with ONE group has no dataset_embedding table): old owns ds_a (g) and ds_c (h), new owns ds_b (h)."""
    set_seed(0)
    old = {**_slot("old", "ds_a"), "datasets": ["ds_a", "ds_c"]}
    old["energy_normalizer"] = {
        **old["energy_normalizer"],
        "dataset_stats": {d: {"mean": 0.0, "std": 1.0} for d in ("ds_a", "ds_c")},
    }
    heads = {
        "grad_stack": {
            "kind": "stacked_gradient_energy_force",
            "slots": [old, _slot("new", "ds_b")],
        }
    }
    model = make_tiny_atomistics(
        heads=heads,
        direct_forces=False,
        dataset_list=["ds_a", "ds_b", "ds_c"],
        head_init_std=0.2,
        dataset_embedding_groups={"ds_a": "g", "ds_c": "h", "ds_b": "h"},
    )
    state, cfg = _state(model), _v2_cfg(model)
    cfg["variants"]["v_new"]["embedding_group"] = "h"
    cfg["presets"]["base_p"]["embedding_group"] = "g"
    cfg["presets"]["new_p"]["embedding_group"] = "h"
    cfg["presets"]["c_p"] = {
        **cfg["presets"]["base_p"],
        "datasets": ["ds_c"],
        "embedding_group": "h",
    }
    assert validate_release_config(cfg) == 2
    h0 = group_hashes(state, cfg)
    key = next(k for k in state if k.endswith("dataset_embedding.weight"))
    t = {k: v.clone() for k, v in state.items()}
    t[key][1].view(-1)[0] += (
        1.0  # row 1 = group "h" (sorted: g, h), shared by ds_c (base) and ds_b (variant)
    )
    h1 = group_hashes(t, cfg)
    assert h1["sha256.base"] != h0["sha256.base"]
    assert h1["sha256.variant.v_new"] == h0["sha256.variant.v_new"]


def _edit_fv(c):
    c["format_version"] = 3


def _edit_missing_field(c):
    del c["variants"]["v_new"]["eval"]


def _edit_lora_rank(c):
    c["variants"]["v_new"]["lora"] = {"alpha": 4, "targets": ["q_proj"]}  # no rank


def _edit_slot_not_head(c):
    c["variants"]["v_new"]["slot"] = "nope"


def _edit_ds_unknown(c):
    c["variants"]["v_new"]["datasets"] = ["ghost"]


def _edit_ds_other_slot(c):
    c["variants"]["v_new"]["datasets"] = ["ds_a"]


def _edit_shared_slot(c):
    c["variants"]["w"] = {**copy.deepcopy(c["variants"]["v_new"]), "datasets": []}


def _edit_dispersion(c):
    c["presets"]["base_p"]["dispersion"] = "d4rev"


def _edit_domain(c):
    c["presets"]["base_p"]["domain"] = "gas"


def _edit_preset_variant(c):
    c["presets"]["new_p"]["variant"] = "ghost"


def _edit_dataset_twice(c):
    c["presets"]["dup"] = {**copy.deepcopy(c["presets"]["base_p"]), "variant": None}


def _edit_dataset_orphan(c):
    c["presets"]["new_p"]["datasets"] = []


def _edit_preset_slot(c):
    c["presets"]["new_p"]["slot"] = "old"


_SCHEMA_EDITS = [
    (_edit_fv, "format_version"),
    (_edit_missing_field, "missing"),
    (_edit_lora_rank, "lora needs"),
    (_edit_slot_not_head, "not a head slot"),
    (_edit_ds_unknown, "not in dataset_list"),
    (_edit_ds_other_slot, "not owned"),
    (_edit_shared_slot, "share a slot"),
    (_edit_dispersion, "dispersion"),
    (_edit_domain, "domain"),
    (_edit_preset_variant, "not in variants"),
    (_edit_dataset_twice, "is in presets"),
    (_edit_dataset_orphan, "no preset"),
    (_edit_preset_slot, "variant's"),
]


def test_valid_v2_config_passes():  # the negative control of the refusals below
    assert validate_release_config(_v2_cfg(_model())) == 2


@pytest.mark.parametrize(
    ("edit", "match"), _SCHEMA_EDITS, ids=[e.__name__ for e, _ in _SCHEMA_EDITS]
)
def test_schema_refusals(edit, match):
    cfg = _v2_cfg(_model())
    edit(cfg)
    with pytest.raises(ReleaseFormatError, match=match):
        validate_release_config(cfg)


# ------------------------------------------------------------------------------------------------ identity


@pytest.mark.parametrize("bad", ["foo", "Chi", "chi_v0"])
def test_unknown_model_type_is_refused(bad):
    from nvalchemi_models.models.chi._settings import ChiSettings

    model = _model()
    raw = _cfg(model)
    with pytest.raises(ReleaseFormatError, match="model_type"):
        ChiSettings(**{**raw, "model_type": bad})
    with pytest.raises(ReleaseFormatError, match="model_type"):
        validate_release_config({**_v2_cfg(model), "model_type": bad})
    # the negative control: the release name builds; to_dict writes the class attribute back
    assert (
        ChiSettings(**{**raw, "model_type": RELEASE_MODEL_TYPE}).to_dict()["model_type"]
        == ChiSettings.model_type
    )
    assert validate_release_config({**_v2_cfg(model), "model_type": RELEASE_MODEL_TYPE}) == 2


@pytest.mark.parametrize("version", [None, 1, 3])
def test_only_format_2_is_read(version):
    """The native reader takes format 2 only; any other format_version is refused."""
    cfg = _v2_cfg(_model())
    if version is None:
        cfg.pop("format_version")
    else:
        cfg["format_version"] = version
    with pytest.raises(ReleaseFormatError, match="format_version"):
        validate_release_config(cfg)


@pytest.mark.parametrize(
    ("edit", "match"),
    [
        (lambda c: c.pop("model_id"), "identity fields missing"),
        (lambda c: c.update(model_id="chi-0-50M-cons"), "expected <name>"),
        (lambda c: c.update(model_id="chi-0-50m-grad"), "expected <name>"),
        (lambda c: c.update(model_version="1"), "disagree"),
        (lambda c: c.update(model_id="chi-0-50m-direct"), "direct heads"),
    ],
)
def test_identity_refusals(edit, match):
    cfg = _v2_cfg(_model())
    edit(cfg)
    with pytest.raises(ReleaseFormatError, match=match):
        validate_release_config(cfg)


# --- the per-slot statistics live in the tensors only ---------------------------------------------------------------------


def _model_with_stats():
    """``_model`` with non-trivial element references and normaliser stats on both slots (fp64, every element)."""
    g = torch.Generator().manual_seed(7)
    slots = []
    for i, (tag, ds) in enumerate((("old", "ds_a"), ("new", "ds_b"))):
        s = _slot(tag, ds)
        s["energy_normalizer"]["dataset_stats"] = {ds: {"mean": -0.3 - i, "std": 0.7 + 0.1 * i}}
        refs = (
            torch.randn(20, generator=g, dtype=torch.float64) * 50.0
        ).tolist()  # the tiny model's element table
        s["energy_element_references"] = {
            "dataset_element_references": {ds: refs},
            "default_dataset": ds,
        }
        slots.append(s)
    set_seed(0)
    heads = {"grad_stack": {"kind": "stacked_gradient_energy_force", "slots": slots}}
    return make_tiny_atomistics(
        heads=heads, direct_forces=False, dataset_list=["ds_a", "ds_b"], head_init_std=0.2
    )


def test_stripped_config_carries_dataset_names_only_and_refills_from_the_tensors():
    from nvalchemi_models.models.chi._presets import fill_slot_values, strip_slot_values

    model = _model_with_stats()
    state, cfg = _state(model), _v2_cfg(model)
    got = strip_slot_values(cfg)
    for k, slot in enumerate(got["heads"]["grad_stack"]["slots"]):
        ds = slot["datasets"]
        assert slot["energy_normalizer"]["dataset_stats"] == ds, k
        assert slot["energy_element_references"]["dataset_element_references"] == ds, k
        assert (
            slot["energy_normalizer"]["transform"]
            == cfg["heads"]["grad_stack"]["slots"][k]["energy_normalizer"]["transform"]
        )
    assert got == strip_slot_values(got)  # idempotent; nothing else changes
    assert (
        fill_slot_values(got, state) == cfg
    )  # refilled from the tensors: the very numbers the build wrote
    assert fill_slot_values(cfg, state) is cfg  # a config with values is left as it is
    # a names-only spec whose tables are missing is refused, not built with placeholders
    with pytest.raises(ReleaseFormatError, match="refs_table"):
        fill_slot_values(got, {k: v for k, v in state.items() if not k.endswith("refs_table")})
