# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Late complete-calculation tracing must isolate setup from prediction RNG."""

import random

import numpy as np
import pytest
import torch

import nvalchemi_models.compilation as compilation
from nvalchemi_models.potentials import PotentialRequest
from nvalchemi_models.runners import make_predictor
from tests.contracts.test_optimized_rebinding import _Bound, _Packs, _prepared, _raw


@pytest.mark.parametrize("fail", (False, True))
def test_late_optimized_fx_variant_isolates_setup_rng(monkeypatch, fail):
    monkeypatch.setattr(_Packs, "compilation", True)
    # Isolate FX/deepcopy setup from backend compilation; the separate backend
    # contract tests exercise real lazy Dynamo invocation.
    monkeypatch.setattr(compilation, "create_compiled_runner", lambda graph, **kwargs: graph)
    original_copy = _Bound.__deepcopy__
    copies = []

    def randomized_copy(owner, memo):
        copies.append(1)
        torch.rand(7)
        random.random()
        np.random.random()
        if fail and len(copies) == 2:
            raise RuntimeError("late trace setup failed")
        return original_copy(owner, memo)

    monkeypatch.setattr(_Bound, "__deepcopy__", randomized_copy)
    _, execution = _prepared()
    predictor = make_predictor(
        execution,
        _raw(),
        PotentialRequest(("energy", "forces")),
        compile_derivatives=True,
        auto_convert_inputs=True,
    )
    assert len(copies) == 1
    active = predictor._active
    torch_state = torch.random.get_rng_state().clone()
    torch.rand(())  # Exactly one real numerical prediction is permitted.
    expected_torch_state = torch.random.get_rng_state().clone()
    torch.random.set_rng_state(torch_state)
    python_state, numpy_state = random.getstate(), np.random.get_state()

    # Empty edges force a distinct FX variant without changing conditioning or
    # creating a replacement binding. Setup therefore happens after the factory.
    if fail:
        with pytest.raises(RuntimeError, match="late trace setup failed"):
            predictor(_raw(edges=0))
        torch.testing.assert_close(torch.random.get_rng_state(), torch_state)
    else:
        result = predictor(_raw(edges=0))
        assert torch.isfinite(result["energy"]).all()
        torch.testing.assert_close(torch.random.get_rng_state(), expected_torch_state)
    assert len(copies) == 2
    assert predictor._active is active
    assert random.getstate() == python_state
    observed = np.random.get_state()
    assert observed[0] == numpy_state[0]
    np.testing.assert_array_equal(observed[1], numpy_state[1])
    assert observed[2:] == numpy_state[2:]
    if fail:
        # A failed new variant leaves the previously compiled one usable.
        assert torch.isfinite(predictor(_raw())["energy"]).all()
