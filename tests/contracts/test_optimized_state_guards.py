# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Generic frozen-state enforcement does not require a family validator."""

import copy

import pytest
import torch

import nvalchemi_models.compilation as compilation
from nvalchemi_models.execution import prepare_execution
from nvalchemi_models.potentials import PotentialRequest
from nvalchemi_models.runners import make_predictor
from tests.contracts.test_optimized_execution import _batch, _BoundOwner, _execution, _StaticOwner
from tests.contracts.test_prepared_execution import _ToyModel


@pytest.mark.parametrize("complete", (False, True))
def test_optimized_values_are_guarded_without_family_validator(monkeypatch, complete):
    monkeypatch.setattr(_BoundOwner, "_validate_optimized_state", None)
    monkeypatch.setattr(_StaticOwner, "compilation", complete)
    monkeypatch.setattr(compilation, "create_compiled_runner", lambda graph, **kw: graph)
    execution = _execution()
    request = PotentialRequest(("energy", "forces"))
    predictor = make_predictor(
        execution, _batch(), request, compile_derivatives=complete, auto_convert_inputs=True
    )
    predictor(_batch())
    with torch.no_grad():
        predictor._model.packs.model.scale.add_(1)
    with pytest.raises(RuntimeError, match="specialized.*values|frozen.*state"):
        predictor.validate_state()


def test_optimized_deepcopy_rebases_generic_versions(monkeypatch):
    monkeypatch.setattr(_BoundOwner, "_validate_optimized_state", None)
    predictor = make_predictor(
        _execution(), _batch(), PotentialRequest(("energy",)), auto_convert_inputs=True
    )
    copied = copy.deepcopy(predictor._prepared_execution)
    copied._validate_current_state()
    with torch.no_grad():
        copied._call_model.packs.model.offset.add_(1)
    with pytest.raises(RuntimeError, match="specialized.*values|frozen.*state"):
        copied._validate_current_state()
    predictor._prepared_execution._validate_current_state()


def test_canonical_live_values_still_update():
    model = _ToyModel()
    execution = prepare_execution(model, state="live")
    inputs = {"features": torch.ones(2)}
    old = execution(inputs)["energy"].detach().clone()
    with torch.no_grad():
        model.weight.add_(1)
    assert not torch.equal(execution(inputs)["energy"], old)
