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

"""The direct-step graph route without a GPU: field validation, the gradient-head refusal, state bookkeeping, recovery and the plain
step it returns off CUDA."""

from __future__ import annotations

import pytest
import torch

from nvalchemi_models.models.chi._training import cuda_graph_guard as guard
from nvalchemi_models.models.chi._training import direct_step_graph as dsg
from nvalchemi_models.models.chi._training.direct_step_graph import DirectStepCudaGraph
from tests.models.chi.conftest import make_tiny_atomistics, make_tiny_gradient_heads


@pytest.fixture(autouse=True)
def _fresh_guard():
    saved = dict(guard._KERNEL_SIDE)
    guard.reset()
    guard.register_kernel_side(
        hold_for_process=lambda reason: None, warm_cache_tensors=lambda device: None
    )
    yield
    guard.reset()
    guard._KERNEL_SIDE.update(saved)


@pytest.mark.parametrize("kwargs", [{"pool_ratio": -1.0}, {"margin_gib": -0.5}, {"max_shapes": 0}])
def test_fields_are_validated(kwargs):
    with pytest.raises(ValueError):
        DirectStepCudaGraph(**kwargs)


def test_a_gradient_head_model_is_refused():
    model = make_tiny_atomistics(heads=make_tiny_gradient_heads(), direct_forces=False)
    with pytest.raises(RuntimeError, match="ForceVjpCudaGraph"):
        DirectStepCudaGraph().apply(model)


def test_apply_attaches_state_and_names_itself():
    model = make_tiny_atomistics()
    summary = DirectStepCudaGraph(force=True, max_shapes=3).apply(model)
    assert "on" in summary and "max 3 shapes" in summary and "memory guard skipped" in summary
    assert model.direct_step_graph.route.max_shapes == 3
    assert "off" in DirectStepCudaGraph(enabled=False).apply(model)


def test_prepare_needs_the_route():
    model = make_tiny_atomistics()
    with pytest.raises(RuntimeError, match="apply DirectStepCudaGraph"):
        dsg.prepare(model, lambda batch: {"loss": {}}, batch=None)


def test_off_cuda_prepare_returns_the_plain_compiled_step_and_counts_steps(monkeypatch):
    model = make_tiny_atomistics()
    DirectStepCudaGraph().apply(model)
    compiled = []
    monkeypatch.setattr(torch, "compile", lambda fn, **kw: compiled.append((fn, kw)) or fn)

    def step(batch):
        return {"loss": {"energy": torch.zeros(())}}

    assert dsg.prepare(model, step, batch=None, training=True) is step
    assert dsg.prepare(model, step, batch=None, training=True) is step
    st = model.direct_step_graph
    assert (st.steps, st.graphed) == (2, 0)
    assert (
        len(compiled) == 1 and compiled[0][1]["fullgraph"] is False
    )  # one compiled function per (step, graph flag)
    assert dsg.prepare(model, step, batch=None, training=False) is step
    assert st.steps == 2  # evaluation is not a training step
    assert "0/2 training steps graphed" in dsg.stats_line(model)


def test_recover_switches_off_only_for_a_pool_failure():
    model = make_tiny_atomistics()
    DirectStepCudaGraph().apply(model)
    st = model.direct_step_graph
    assert dsg.recover(model, RuntimeError("cudagraph pool failure")) is False  # not recording yet
    st.record["on"] = True
    assert dsg.recover(model, RuntimeError("something else")) is False
    assert st.record["on"] is True
    assert dsg.recover(model, RuntimeError("tensor not allocated in pool")) is True
    assert st.record["on"] is False


def test_disable_switches_both_routes_off():
    model = make_tiny_atomistics()
    DirectStepCudaGraph().apply(model)
    dsg.disable(model, "gradient accumulation")
    assert model.direct_step_graph.record["on"] is False
    assert guard.state()["on"] is False


def test_shutdown_is_a_noop_when_nothing_was_graphed():
    model = make_tiny_atomistics()
    DirectStepCudaGraph().apply(model)
    dsg.shutdown(model)  # returns before touching CUDA


def test_an_enabled_route_refuses_without_a_registered_kernel_side():
    guard._KERNEL_SIDE.update(hold_for_process=None, warm_cache_tensors=None)
    model = make_tiny_atomistics()
    with pytest.raises(RuntimeError, match="register_kernel_side"):
        DirectStepCudaGraph().apply(model)
    assert "off" in DirectStepCudaGraph(enabled=False).apply(model)
