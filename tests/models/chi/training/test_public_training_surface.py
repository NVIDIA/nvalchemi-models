# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The public training surface: every documented name resolves to the class it documents, or, when its implementation is not part of
the release, raises an ImportError that names it."""

from __future__ import annotations

import importlib
import importlib.util

import pytest

from nvalchemi_models.models.chi import training


def _implementation_present(name: str) -> bool:
    module = training._LAZY_MODULES[name]
    try:
        return importlib.util.find_spec(module) is not None
    except ModuleNotFoundError:
        return False


def test_every_public_name_is_listed_and_documented():
    assert set(training.__all__) == set(training._LAZY_MODULES) | {
        "ChiBatch",
        "ChiForAtomisticsBase",
        "TrainingRoute",
        "prepare_for_training",
    }
    assert all(name in training.__doc__ for name in training.__all__)
    assert sorted(dir(training)) == sorted(training.__all__)


@pytest.mark.parametrize("name", sorted(training._LAZY_MODULES))
def test_a_route_resolves_to_its_class_or_raises_a_clear_import_error(name):
    if _implementation_present(name):
        route = getattr(training, name)
        module = importlib.import_module(training._LAZY_MODULES[name])
        assert route is getattr(module, name)
        assert callable(route)
    else:
        with pytest.raises(ImportError, match=name):
            getattr(training, name)


def test_an_unknown_name_is_an_attribute_error():
    with pytest.raises(AttributeError):
        training.NotARoute


def test_a_missing_implementation_module_names_the_route(monkeypatch):
    monkeypatch.setitem(
        training._LAZY_MODULES, "FusedNorms", "nvalchemi_models.models.chi._absent_route_module"
    )
    monkeypatch.delitem(training.__dict__, "FusedNorms", raising=False)
    with pytest.raises(ImportError, match="FusedNorms"):
        training.FusedNorms


def test_the_always_available_names_come_from_the_training_seam():
    from nvalchemi_models.models.chi._training.routes import TrainingRoute, prepare_for_training

    assert training.TrainingRoute is TrainingRoute
    assert training.prepare_for_training is prepare_for_training
