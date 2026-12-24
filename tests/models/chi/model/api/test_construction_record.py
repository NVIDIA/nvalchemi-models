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

"""``ChiSettings`` = a frozen construction record + validated run-time options (CPU, no model build)."""

from __future__ import annotations

import copy
import inspect
import pickle
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from nvalchemi_models.models.chi._settings import (
    CONFIG_DERIVED_FIELDS,
    CONSTRUCTION_FIELDS,
    CONSTRUCTION_VERSION,
    RUNTIME_FIELDS,
    ChiConfig,
    ChiRuntimeOptions,
    ChiSettings,
    UnknownConfigKeys,
)
from tests.models.chi._v3_builders import base_cfg, heads_spec, v3_cfg


def _v3() -> ChiSettings:
    args = SimpleNamespace(
        hidden=256, intermediate=512, layers=1, n_padded=64, num_heads=16, mode="crystal"
    )
    return ChiSettings(**{**base_cfg(), **v3_cfg(args), "heads": heads_spec()})


def _params() -> set[str]:
    init = getattr(ChiSettings.__init__, "__wrapped__", ChiSettings.__init__)
    return {
        n
        for n, p in inspect.signature(init).parameters.items()
        if p.kind is p.POSITIONAL_OR_KEYWORD and n != "self"
    }


def test_the_records_partition_the_constructor():
    c, r = set(CONSTRUCTION_FIELDS), set(RUNTIME_FIELDS)
    assert not c & r
    assert _params() <= c | r
    assert not set(CONFIG_DERIVED_FIELDS) & (c | r)


def test_record_defaults_are_the_constructors():
    cfg = ChiSettings()
    assert (
        cfg.construction == ChiConfig.model_construct()
    )  # model_construct: the declared defaults, no validation
    assert cfg.runtime == ChiRuntimeOptions()
    assert cfg.construction.construction_version == CONSTRUCTION_VERSION


def test_construction_is_frozen():
    cfg = _v3()
    with pytest.raises(AttributeError, match="frozen construction record"):
        cfg.hidden_size = 512
    with pytest.raises(ValidationError):
        cfg.construction.hidden_size = 512  # the record itself
    with pytest.raises(AttributeError, match="no field"):
        cfg.not_a_field = 1
    cfg._cache = object()  # private caches stay free
    assert cfg.hidden_size == 256


def test_runtime_assignment_is_validated_and_rolled_back():
    cfg = _v3()
    cfg.list_slots = "auto"
    assert cfg.list_slots == "auto" and cfg.runtime.list_slots == "auto"
    with pytest.raises(ValidationError):
        cfg.kernel_precision = "bogus"
    assert cfg.kernel_precision == "bf16"
    with pytest.raises(
        ValidationError, match="list_slots"
    ):  # the record's own cross check (the ceiling)
        cfg.list_slots = 4096
    assert cfg.list_slots == "auto" and cfg.runtime.list_slots == "auto"
    cfg.use_compile = False  # a run-time option
    assert cfg.runtime.use_compile is False


def test_round_trips():
    cfg = _v3()
    d = cfg.to_dict()
    assert (
        set(d)
        == set(CONSTRUCTION_FIELDS)
        - {
            "format_version",
            "variants",
            "presets",
            "model_name",
            "model_version",
            "model_id",
            "iso_atom_refs",
            "dataset_embedding_single_group",  # written only when set: existing records stay byte-identical
        }
        | set(RUNTIME_FIELDS)
        | set(CONFIG_DERIVED_FIELDS)
        | {"model_type"}
    )
    assert ChiSettings.from_dict(d) == cfg
    assert ChiSettings.from_construction(cfg.construction, cfg.runtime) == cfg
    assert ChiConfig.model_validate(d) == cfg.construction  # a plain dict goes through ChiSettings
    js = cfg.construction.model_dump_json()
    assert ChiConfig.model_validate_json(js) == cfg.construction
    assert copy.deepcopy(cfg) == cfg and pickle.loads(pickle.dumps(cfg)) == cfg  # noqa: S301
    other = cfg.replace(hidden_size=512)
    assert other.hidden_size == 512 and cfg.hidden_size == 256


def test_plain_dicts_are_checked_like_the_config():
    with pytest.raises(ValidationError, match="extra|unknown"):
        ChiConfig.model_validate({"hidden_size": 64, "bogus": 1})
    with pytest.raises(ValidationError, match="construction_version"):
        ChiConfig.model_validate({"construction_version": 99})
    with pytest.raises(UnknownConfigKeys):
        ChiSettings(bogus=1)
    with pytest.raises(ValidationError):
        ChiRuntimeOptions(bogus=1)


def test_release_keys_only_when_given():
    cfg = ChiSettings(**base_cfg())
    assert "presets" not in cfg.to_dict()
    nulls = ChiSettings(**base_cfg(), presets=None)  # an explicit null is kept (files carry them)
    assert nulls.to_dict()["presets"] is None
    assert ChiSettings.from_dict(nulls.to_dict()) == nulls
    assert ChiSettings.from_construction(nulls.construction, nulls.runtime) == nulls
    cfg._replace_construction_in_place(presets={"p": {"slot": "s"}})
    assert cfg.to_dict()["presets"] == {"p": {"slot": "s"}} and cfg.construction.presets == {
        "p": {"slot": "s"}
    }
