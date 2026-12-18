# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Host checks for family-owned predictor selection at the public factory."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from torch import nn

from nvalchemi_models import runners
from nvalchemi_models.execution import _PreparedExecution
from nvalchemi_models.potentials import PotentialRequest


def _prepared_owner(mode, wrap):
    owner = nn.Module()
    owner._wrap_optimized_predictor = wrap
    return _PreparedExecution(owner, owner, SimpleNamespace(mode=mode, state="specialized"), {})


@pytest.mark.parametrize("mode", ["optimized", "canonical"])
def test_make_predictor_selects_wrapper_only_for_optimized_preparation(monkeypatch, mode):
    wrapper = Mock()
    wrap = Mock(return_value=wrapper)
    preparation = _prepared_owner(mode, wrap)
    runner = SimpleNamespace(_optimized=mode == "optimized", _model=nn.Module())
    make_runner = Mock(return_value=runner)
    monkeypatch.setattr(runners, "_ModelRunner", make_runner)
    example = {}
    request = PotentialRequest(("energy", "forces"))
    options = dict(compile_derivatives=True, auto_convert_inputs=True, check_index_values=False)

    predictor = runners.make_predictor(preparation, example, request, **options)

    make_runner.assert_called_once_with(preparation, example, request, training=False, **options)
    if mode == "optimized":
        assert predictor is wrapper
        wrap.assert_called_once_with(preparation, runner, request, **options)
    else:
        assert predictor is runner
        wrap.assert_not_called()


def test_make_predictor_does_not_select_a_wrapper_from_the_bound_model(monkeypatch):
    preparation = _prepared_owner("optimized", None)
    wrap = Mock()
    bound_owner = SimpleNamespace(_wrap_optimized_predictor=wrap)
    runner = SimpleNamespace(_optimized=True, _model=bound_owner)
    monkeypatch.setattr(runners, "_ModelRunner", Mock(return_value=runner))

    assert runners.make_predictor(preparation, {}, PotentialRequest(("energy",))) is runner
    wrap.assert_not_called()


def test_make_predictor_preserves_existing_rebinding_precedence(monkeypatch):
    wrap = Mock()
    preparation = _prepared_owner("optimized", wrap)
    bound_owner = SimpleNamespace(_requires_optimized_rebind=lambda _: False)
    runner = SimpleNamespace(_optimized=True, _model=bound_owner)
    rebound = Mock()
    rebind = Mock(return_value=rebound)
    monkeypatch.setattr(runners, "_ModelRunner", Mock(return_value=runner))
    monkeypatch.setattr(runners, "_RebindingPredictor", rebind)
    example = {}
    request = PotentialRequest(("energy",))

    assert runners.make_predictor(preparation, example, request) is rebound
    rebind.assert_called_once_with(
        preparation,
        runner,
        example,
        request,
        compile_derivatives=False,
        auto_convert_inputs=False,
        check_index_values=True,
    )
    wrap.assert_not_called()
