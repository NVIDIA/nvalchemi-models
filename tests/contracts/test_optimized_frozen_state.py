# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Captured optimized plans retain their own trace state, not live replacements."""

from __future__ import annotations

import gc
import weakref

import pytest
import torch
from torch import nn

from nvalchemi_models import compilation
from nvalchemi_models.execution import _specialized_execution_for_compilation
from nvalchemi_models.geometry import coo_geometry
from nvalchemi_models.potentials import PotentialRequest
from nvalchemi_models.runners import make_predictor
from tests.contracts.test_optimized_execution import _batch, _BoundOwner, _execution, _StaticOwner


class _Calculation(nn.Module):
    def __init__(self, execution):
        super().__init__()
        self.model = execution._call_model
        self.execution = _specialized_execution_for_compilation(execution)
        # Register live state after the captured subtree to exercise index
        # correspondence when some (not all) trace tensors remain constants.
        self.extra = nn.Linear(1, 1, bias=False)
        with torch.no_grad():
            self.extra.weight.fill_(3)

    def forward(self, inputs):
        result = self.execution(inputs)
        return result["energy"] + self.extra.weight.sum()


def test_mixed_live_state_still_updates_and_captured_storage_is_independent(monkeypatch):
    graphs = []

    def compile_graph(graph, **kwargs):
        graphs.append(graph)
        return graph

    monkeypatch.setattr(_StaticOwner, "compilation", True)
    monkeypatch.setattr(compilation, "create_compiled_runner", compile_graph)
    predictor = make_predictor(
        _execution(), _batch(), PotentialRequest(("energy",)), auto_convert_inputs=True
    )
    calculation = _Calculation(predictor._prepared_execution)
    inputs, _ = coo_geometry(_batch())
    compiled = compilation.compile_calculation(calculation, inputs, fullgraph=True)
    before = compiled(inputs)
    with torch.no_grad():
        calculation.extra.weight.add_(2)
    torch.testing.assert_close(compiled(inputs), before + 2)
    graph = graphs[-1]
    assert any(
        node.op == "placeholder" and str(node.target).startswith("live_state_")
        for node in graph.graph.nodes
    )
    constants = (*graph.parameters(), *graph.buffers())
    original = (*calculation.model.parameters(), *calculation.model.buffers())
    assert constants, "captured optimized trace must retain its private tensors"
    assert all(
        left.untyped_storage().data_ptr() != right.untyped_storage().data_ptr()
        for left in constants
        for right in original
        if left.numel() and right.numel()
    )
    with torch.no_grad():
        calculation.model.packs.model.scale.add_(1)
    with pytest.raises(RuntimeError, match="packed weights changed"):
        compiled.validate_state()


def test_captured_trace_writes_rejected_without_changing_original(monkeypatch):
    monkeypatch.setattr(_StaticOwner, "compilation", True)
    monkeypatch.setattr(compilation, "create_compiled_runner", lambda graph, **kw: graph)
    predictor = make_predictor(
        _execution(), _batch(), PotentialRequest(("energy",)), auto_convert_inputs=True
    )

    class MutatingCalculation(_Calculation):
        def forward(self, inputs):
            self.model.packs.model.scale.add_(1)
            return super().forward(inputs)

    calculation = MutatingCalculation(predictor._prepared_execution)
    original = calculation.model.packs.model.scale.detach().clone()
    inputs, _ = coo_geometry(_batch())
    with pytest.raises((RuntimeError, ValueError), match="changed|mutat|state"):
        compilation.compile_calculation(calculation, inputs, fullgraph=True)
    torch.testing.assert_close(calculation.model.packs.model.scale, original)


def test_opaque_plan_allocations_live_for_the_compiled_variant(monkeypatch):
    # An opaque descriptor can reference storage without an FX tensor read.
    original_init = _BoundOwner.__init__
    original_copy = _BoundOwner.__deepcopy__
    allocations = []

    def initialize(owner, packs, batch):
        original_init(owner, packs, batch)
        owner.register_buffer("descriptor_storage", torch.ones(4))

    def copy_owner(owner, memo):
        duplicate = original_copy(owner, memo)
        allocations.append(weakref.ref(duplicate.descriptor_storage))
        return duplicate

    monkeypatch.setattr(_BoundOwner, "__init__", initialize)
    monkeypatch.setattr(_BoundOwner, "__deepcopy__", copy_owner)
    monkeypatch.setattr(_StaticOwner, "compilation", True)
    monkeypatch.setattr(compilation, "create_compiled_runner", lambda graph, **kw: graph)
    predictor = make_predictor(
        _execution(), _batch(), PotentialRequest(("energy",)), auto_convert_inputs=True
    )
    calculation = _Calculation(predictor._prepared_execution)
    inputs, _ = coo_geometry(_batch())
    compiled = compilation.compile_calculation(calculation, inputs, fullgraph=True)
    compiled(inputs)
    gc.collect()
    assert allocations and all(reference() is not None for reference in allocations)


def _offset_inputs(inputs):
    result = dict(inputs)
    values = inputs["edge_vectors"]
    storage = values.new_zeros(values.numel() + 1)
    storage[1:].copy_(values.reshape(-1))
    result["edge_vectors"] = storage[1:].view_as(values)
    return result


def test_legitimate_variants_keep_private_packs_and_reuse_cached_owners(monkeypatch):
    graphs, owners = [], []
    original_copy = _BoundOwner.__deepcopy__

    def copy_owner(owner, memo):
        duplicate = original_copy(owner, memo)
        owners.append(weakref.ref(duplicate))
        return duplicate

    def compile_graph(graph, **kwargs):
        graphs.append(graph)
        return graph

    monkeypatch.setattr(_BoundOwner, "__deepcopy__", copy_owner)
    monkeypatch.setattr(_StaticOwner, "compilation", True)
    monkeypatch.setattr(compilation, "create_compiled_runner", compile_graph)
    predictor = make_predictor(
        _execution(), _batch(), PotentialRequest(("energy",)), auto_convert_inputs=True
    )
    calculation = _Calculation(predictor._prepared_execution)
    inputs, _ = coo_geometry(_batch())
    compiled = compilation.compile_calculation(calculation, inputs, fullgraph=True)
    expected = compiled(inputs)
    torch.testing.assert_close(compiled(_offset_inputs(inputs)), expected)
    torch.testing.assert_close(compiled(inputs), expected)
    gc.collect()
    assert len(graphs) == len(owners) == 2
    assert all(owner() is not None for owner in owners)
    original = calculation.model.packs.model.scale
    captured = [owner().packs.model.scale for owner in owners]
    assert len({tensor.data_ptr() for tensor in (original, *captured)}) == 3


def test_failed_new_variant_cannot_poison_existing_private_graph(monkeypatch):
    monkeypatch.setattr(_StaticOwner, "compilation", True)
    monkeypatch.setattr(compilation, "create_compiled_runner", lambda graph, **kwargs: graph)
    predictor = make_predictor(
        _execution(), _batch(), PotentialRequest(("energy",)), auto_convert_inputs=True
    )

    class MutatingNewVariant(_Calculation):
        def forward(self, inputs):
            if inputs["edge_vectors"].storage_offset():
                self.model.packs.model.scale.add_(1)
            return super().forward(inputs)

    calculation = MutatingNewVariant(predictor._prepared_execution)
    original = calculation.model.packs.model.scale.detach().clone()
    inputs, _ = coo_geometry(_batch())
    compiled = compilation.compile_calculation(calculation, inputs, fullgraph=True)
    expected = compiled(inputs).detach().clone()
    with pytest.raises((RuntimeError, ValueError), match="changed|mutat|state"):
        compiled(_offset_inputs(inputs))
    torch.testing.assert_close(calculation.model.packs.model.scale, original)
    torch.testing.assert_close(compiled(inputs), expected)
    compiled.validate_state()
