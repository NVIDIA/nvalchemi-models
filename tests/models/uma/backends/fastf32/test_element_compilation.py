# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0
"""Host tracing bridge for real registered element plans and their RBF adjoint.

This exercises a direct registered calculation through the shared compiler.
It does not replay CUDA kernels or qualify the complete optimized UMA predictor.
"""

from __future__ import annotations

import pytest
import torch

import nvalchemi_models.compilation as compilation
from tests.models.uma.backends.fastf32.test_registered_plans import _ElementOwner
from tests.models.uma.kernels import test_radial_element_partials as element_tests


@pytest.fixture
def host_cache():
    return element_tests.host_cache.__wrapped__()


class _ElementCalculation(_ElementOwner):
    def forward(self, batch):
        cache = self.runtime.cache
        edge, message = cache(
            batch["rbf"],
            batch["ids"],
            batch["ids"],
            plan=cache.plan,
            source_parameter=self.model.source,
            target_parameter=self.model.target,
        )
        (gradient,) = torch.autograd.grad(edge.sum() + message.sum(), batch["rbf"])
        return {"edge": edge, "message": message, "gradient": gradient}


def test_real_element_and_adjoint_trace_with_only_registered_plan_state(host_cache, monkeypatch):
    """Missing registrations or broken deepcopy identities must fail capture."""
    owner = _ElementCalculation(*host_cache)
    traced_graphs = []
    observed_state_reads = []
    lift_state = compilation._lift_state

    def inspect_registered_reads(graph, trace_module):
        registered = {id(value) for value in (*trace_module.parameters(), *trace_module.buffers())}
        for node in graph.graph.nodes:
            if node.op != "get_attr":
                continue
            value = graph
            for component in str(node.target).split("."):
                value = getattr(value, component)
            if isinstance(value, torch.Tensor):
                assert id(value) in registered, f"unregistered plan tensor: {node.target}"
                observed_state_reads.append(value)
        return lift_state(graph, trace_module)

    def capture_graph(graph, *, fullgraph):
        traced_graphs.append(graph)
        return graph

    monkeypatch.setattr(compilation, "_lift_state", inspect_registered_reads)
    monkeypatch.setattr(compilation, "create_compiled_runner", capture_graph)
    compilation.compile_calculation(
        owner,
        {
            "rbf": torch.randn(3, 32, requires_grad=True),
            "ids": torch.zeros(3, dtype=torch.int64),
        },
        fullgraph=True,
    )

    assert observed_state_reads
    (graph,) = traced_graphs
    operations = {node.target: node for node in graph.graph.nodes if node.op == "call_function"}
    forward = operations[torch.ops.nvalchemi_models._fastf32_uma_element_w1.default]
    backward = operations[torch.ops.nvalchemi_models._fastf32_uma_rbf_w1_dx.default]
    assert tuple(value.shape for value in forward.meta["val"]) == ((3, 128), (3, 512))
    assert backward.meta["val"].shape == (3, 32)
    owner._validate_optimized_state()
