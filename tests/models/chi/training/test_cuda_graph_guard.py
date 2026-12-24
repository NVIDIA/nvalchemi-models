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

"""The CUDA-graph guard: the shape cap, the shared-step mark, the route's fields and its need for a split, without a GPU."""

from __future__ import annotations

import pytest

from nvalchemi_models.models.chi._training import cuda_graph_guard as guard
from nvalchemi_models.models.chi._training.cuda_graph_guard import ForceVjpCudaGraph


@pytest.fixture(autouse=True)
def _fresh_guard():
    saved = dict(guard._KERNEL_SIDE)
    guard.reset()
    yield
    guard.reset()
    guard._KERNEL_SIDE.update(saved)


@pytest.fixture
def kernel_side():
    calls = []
    guard.register_kernel_side(
        hold_for_process=lambda reason: calls.append(("hold", reason)),
        warm_cache_tensors=lambda device: calls.append(("warm", device)),
    )
    return calls


def test_shape_cap_admits_max_shapes_then_runs_unwarmed_shapes_ungraphed():
    settings = ForceVjpCudaGraph(max_shapes=2)
    prewarmed = []
    for sig in ((1,), (2,)):
        assert guard.admit_shape(settings, sig, lambda s=sig: prewarmed.append(s))
    assert prewarmed == [(1,), (2,)]
    assert guard.admit_shape(
        settings, (1,), lambda: prewarmed.append("again")
    )  # a recorded shape stays graphed, no prewarm
    assert not guard.admit_shape(settings, (3,), lambda: prewarmed.append("never"))
    assert prewarmed == [(1,), (2,)]
    assert guard.state()["shapes"] == 2


def test_disable_is_sticky_and_decide_returns_it():
    guard.disable("gradient accumulation")
    assert guard.state()["on"] is False
    assert (
        guard.decide(ForceVjpCudaGraph(), lambda: pytest.fail("no prewarm once decided"), "x")
        is False
    )


def test_shared_step_marks_once(monkeypatch):
    import torch

    marks = []
    monkeypatch.setattr(torch.compiler, "cudagraph_mark_step_begin", lambda: marks.append(1))
    guard.mark_step()
    guard.mark_step()
    assert len(marks) == 2  # a single model marks before every region
    guard.begin_shared_step()
    guard.mark_step()
    guard.mark_step()
    assert len(marks) == 3  # a composite marks once per step
    guard.begin_shared_step()
    guard.mark_step()
    assert len(marks) == 4


@pytest.mark.parametrize("kwargs", [{"pool_ratio": -1.0}, {"margin_gib": -1.0}, {"max_shapes": 0}])
def test_fields_are_validated(kwargs):
    with pytest.raises(ValueError):
        ForceVjpCudaGraph(**kwargs)


def test_route_needs_a_split_applied_first(kernel_side):
    class Model:
        force_vjp = None

    with pytest.raises(RuntimeError, match="CompiledForceVjp"):
        ForceVjpCudaGraph().apply(Model())


def test_route_attaches_to_the_split_and_summarises(kernel_side):
    class Split:
        graph = "unset"

        def set_cuda_graph(self, settings):
            self.graph = settings

    class Model:
        force_vjp = Split()

    route = ForceVjpCudaGraph(force=True)
    summary = route.apply(Model)
    assert Model.force_vjp.graph is route and "on" in summary and "memory guard skipped" in summary
    assert "off" in ForceVjpCudaGraph(enabled=False).apply(Model)
    assert Model.force_vjp.graph is None


def test_an_enabled_graph_route_refuses_without_a_registered_kernel_side():
    guard._KERNEL_SIDE.update(hold_for_process=None, warm_cache_tensors=None)

    class Split:
        def set_cuda_graph(self, settings):
            pass

    class Model:
        force_vjp = Split()

    with pytest.raises(RuntimeError, match="register_kernel_side"):
        ForceVjpCudaGraph().apply(Model())
    assert "off" in ForceVjpCudaGraph(enabled=False).apply(Model())  # off needs no kernel side


def test_the_registered_hooks_are_what_the_guard_calls(kernel_side):
    guard.hold_for_process("why")
    guard.warm_cache_tensors("cuda:0")
    assert kernel_side == [("hold", "why"), ("warm", "cuda:0")]
