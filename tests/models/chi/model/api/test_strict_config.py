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
"""Strict config load: a serialised config with a key this code does not know is REFUSED (``ChiSettings.from_dict``), never dropped (a
fine-tune export carrying a branch-only field loaded with the field dropped and computed 3x-off forces). The model takes current keys
only: an old config is converted before it gets here."""

from __future__ import annotations

import json

import pytest

from nvalchemi_models.models.chi._settings import (
    ChiSettings,
    UnknownConfigKeys,
    check_config_keys,
    unknown_config_keys,
)
from tests.models.chi.conftest import make_tiny_atomistics, set_seed


def _cfg(edit=None) -> dict:
    """The serialised config of the tiny model (as ``config.json`` holds it), optionally edited."""
    set_seed(0)
    model = make_tiny_atomistics()
    cfg = json.loads(json.dumps(model.config.to_dict(), default=str))
    if edit:
        edit(cfg)
    return cfg


def test_a_clean_config_has_no_unknown_keys_and_builds():
    cfg = _cfg()
    assert unknown_config_keys(cfg) == []
    ChiSettings.from_dict(cfg)


def test_an_unknown_key_is_refused():
    cfg = _cfg(edit=lambda c: c.update(not_a_field=0.25))
    assert unknown_config_keys(cfg) == ["not_a_field"]
    with pytest.raises(UnknownConfigKeys, match="not_a_field") as ei:
        ChiSettings.from_dict(cfg)
    assert ei.value.keys == ["not_a_field"]
    with pytest.raises(UnknownConfigKeys):
        check_config_keys(cfg)


def test_serialiser_bookkeeping_keys_are_unknown():
    """A serialiser's bookkeeping keys (``architectures``, ``_name_or_path``) are not this model's: the
    native loader refuses them."""
    cfg = _cfg(edit=lambda c: c.update(architectures=["ChiForAtomisticsBase"]))
    assert unknown_config_keys(cfg) == ["architectures"]
