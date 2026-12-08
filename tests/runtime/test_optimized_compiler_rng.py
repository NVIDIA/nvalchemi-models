# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Lazy backend setup must not consume numerical prediction RNG streams."""

import copy
import random

import numpy as np
import pytest
import torch

import nvalchemi_models._runtime.compile as compiler


class _CopyableBackend:
    def __init__(self):
        self.settings = {"counter": [1]}

    def __call__(self, graph, inputs):
        return graph.forward


def test_rng_preserving_backend_copies_and_preserves_forwarded_metadata():
    wrapped = compiler._RNGPreservingBackend(_CopyableBackend())
    shallow = copy.copy(wrapped)
    deep = copy.deepcopy(wrapped)
    assert shallow.settings is wrapped.settings
    assert deep.settings == wrapped.settings
    assert deep.settings is not wrapped.settings
    assert not hasattr(deep, "nonexistent")


@pytest.fixture(autouse=True)
def _isolate_dynamo_cache():
    torch._dynamo.reset()
    yield
    torch._dynamo.reset()


@pytest.mark.parametrize("fail", (False, True))
def test_lazy_backend_rng_is_restored_without_replaying_prediction(monkeypatch, fail):
    calls = []

    def backend(graph, inputs):
        calls.append(1)
        torch.rand(1)
        random.random()
        np.random.random()
        if fail:
            raise RuntimeError("lazy backend failed")
        return graph.forward

    monkeypatch.setattr(
        compiler, "_default_inductor_backend", lambda options: backend, raising=False
    )
    compiled = compiler.create_compiled_runner(
        lambda values: values + torch.rand_like(values), fullgraph=True, preserve_setup_rng=True
    )
    values = torch.ones(3)
    torch_state = torch.random.get_rng_state().clone()
    expected = values + torch.rand_like(values)
    expected_torch_state = torch.random.get_rng_state().clone()
    torch.random.set_rng_state(torch_state)
    python_state, numpy_state = random.getstate(), np.random.get_state()
    if fail:
        with pytest.raises(Exception, match="lazy backend failed"):
            compiled(values)
        torch.testing.assert_close(torch.random.get_rng_state(), torch_state)
    else:
        torch.testing.assert_close(compiled(values), expected)
        torch.testing.assert_close(torch.random.get_rng_state(), expected_torch_state)
    assert calls == [1]
    assert random.getstate() == python_state
    observed = np.random.get_state()
    np.testing.assert_array_equal(observed[1], numpy_state[1])
    assert observed[2:] == numpy_state[2:]


def test_opt_in_preserves_existing_options_and_default_compiler_kwargs(monkeypatch):
    observed = []
    options_seen = []

    def backend_factory(options):
        options_seen.append(options)
        return lambda graph, inputs: graph.forward

    monkeypatch.setattr(compiler, "_default_inductor_backend", backend_factory, raising=False)
    monkeypatch.setattr(torch, "compile", lambda fn, **kwargs: observed.append(kwargs) or fn)
    options = {"max_autotune": True}
    compiler.create_compiled_runner(lambda x: x, fullgraph=True, compile_options=options)
    assert observed[-1] == {
        "dynamic": True,
        "fullgraph": True,
        "isolate_recompiles": True,
        "options": options,
    }
    compiler.create_compiled_runner(
        lambda x: x, fullgraph=True, compile_options=options, preserve_setup_rng=True
    )
    assert options_seen == [options]
    assert observed[-1]["dynamic"] is True
    assert observed[-1]["fullgraph"] is True
    assert observed[-1]["isolate_recompiles"] is True
    assert callable(observed[-1]["backend"])
    assert options == {"max_autotune": True}


@pytest.mark.compile
def test_opt_in_uses_real_default_inductor_with_options():
    values = torch.tensor([1.0, 2.0, 3.0])
    compiled = compiler.create_compiled_runner(
        lambda x: x.square() + 1,
        fullgraph=True,
        compile_options={"max_autotune": False},
        preserve_setup_rng=True,
    )
    torch.testing.assert_close(compiled(values), values.square() + 1)
