# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Input alias admission and registered-state layout through the public compiler."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from torch import nn

import nvalchemi_models.compilation as compilation
from nvalchemi_models.compilation import compile_calculation


class _Product(nn.Module):
    def forward(self, batch):
        return batch["x"] * batch["y"]


@pytest.mark.compile
@pytest.mark.parametrize("initial_shared", (False, True))
def test_real_compiler_selects_input_identity_variants(monkeypatch, initial_shared):
    compiled = []
    create_runner = compilation.create_compiled_runner

    def count_compilation(graph, *, fullgraph=False):
        compiled.append(None)
        return create_runner(graph, fullgraph=fullgraph)

    monkeypatch.setattr(compilation, "create_compiled_runner", count_compilation)

    def inputs(shared, offset=0.0):
        x = torch.full((4,), 2.0 + offset, requires_grad=True)
        y = x if shared else torch.full((4,), 3.0 + offset, requires_grad=True)
        return {"y": y, "x": x}

    run = compile_calculation(_Product(), inputs(initial_shared))
    for shared, offset in (
        (initial_shared, 0.0),
        (not initial_shared, 1.0),
        (True, 2.0),
        (False, 3.0),
    ):
        batch = inputs(shared, offset)
        result = run(batch)
        torch.testing.assert_close(result, batch["x"] * batch["y"])
        if shared:
            result.sum().backward()
            torch.testing.assert_close(batch["x"].grad, 2 * batch["x"])
        else:
            gradients = torch.autograd.grad(result.sum(), (batch["x"], batch["y"]))
            torch.testing.assert_close(gradients[0], batch["y"])
            torch.testing.assert_close(gradients[1], batch["x"])
    assert len(compiled) == 2


@pytest.mark.parametrize("when", ("initial", "later"))
@pytest.mark.parametrize("alias", ("overlap", "disjoint", "detach", "empty", "state", "state_view"))
def test_shared_storage_inputs_are_rejected(monkeypatch, when, alias):
    monkeypatch.setattr(compilation, "create_compiled_runner", lambda graph, **kwargs: graph)
    model = _Product()
    model.register_buffer("state", torch.arange(8.0))
    base = torch.arange(8.0)
    cases = {
        "overlap": {"x": base[:4], "y": base[2:6]},
        "disjoint": {"x": base[:4], "y": base[4:]},
        "detach": {"x": base, "y": base.detach()},
        "empty": {"x": base[:0], "y": base[4:4]},
        "state": {"x": model.state, "y": torch.ones(8)},
        "state_view": {"x": model.state[1:5], "y": torch.ones(4)},
    }
    batch = cases[alias]
    if when == "initial":
        with pytest.raises(ValueError, match="share[s]? storage"):
            compile_calculation(model, batch)
    else:
        run = compile_calculation(model, {"x": torch.ones(4), "y": torch.ones(4)})
        with pytest.raises(ValueError, match="share[s]? storage"):
            run(batch)


def test_independent_empty_allocations_repeated_inputs_and_single_views_are_supported(monkeypatch):
    monkeypatch.setattr(compilation, "create_compiled_runner", lambda graph, **kwargs: graph)
    model = _Product()
    model.register_buffer("empty_state", torch.empty(0))
    x, y = torch.empty(0), torch.empty(0)
    run = compile_calculation(model, {"x": x, "y": y})
    assert run({"x": torch.empty(0), "y": torch.empty(0)}).numel() == 0
    assert run({"x": x, "y": x}).numel() == 0
    view = torch.arange(16.0)[3:11:2]
    torch.testing.assert_close(run({"x": view, "y": torch.ones(4)}), view)
    with pytest.raises(ValueError, match="registered model state"):
        run({"x": model.empty_state, "y": torch.empty(0)})


class _SlicedState(nn.Module):
    def __init__(self, kind, offset):
        super().__init__()
        tensor = torch.arange(25.0).reshape(5, 5).as_strided((2, 2), (10, 2), offset)
        if kind == "parameter":
            self.weight = nn.Parameter(tensor)
            self.tied = self.weight
        else:
            self.register_buffer("weight", tensor.requires_grad_(), persistent=False)
            self.register_buffer("tied", self.weight, persistent=False)
        self.references = [self.weight]
        self.expected_offset = offset

    def forward(self, batch):
        assert self.weight.stride() == (10, 2)
        assert self.weight.storage_offset() == self.expected_offset
        assert self.weight is self.tied and self.references[0] is self.weight
        return (self.weight.reshape(-1) + self.tied.reshape(-1)) * batch["x"]


@pytest.mark.compile
@pytest.mark.parametrize("kind", ("parameter", "buffer"))
@pytest.mark.parametrize("offset", (0, 6))
def test_real_compiler_preserves_sliced_state_layout_gradients_and_live_updates(kind, offset):
    model = _SlicedState(kind, offset)
    weight = model.weight
    storage = weight.untyped_storage()
    x = torch.tensor([1.0, 2.0, 3.0, 4.0], requires_grad=True)
    batch = {"x": x}
    run = compile_calculation(model, batch)
    for update in (False, True):
        if update:
            with torch.no_grad():
                weight.add_(3)
        result = run(batch)
        torch.testing.assert_close(result, model(batch))
        dx, dw = torch.autograd.grad(result.sum(), (x, weight))
        torch.testing.assert_close(dx, 2 * weight.reshape(-1))
        torch.testing.assert_close(dw, 2 * x.reshape(2, 2))
        assert model.weight is weight and model.tied is weight
        assert weight.untyped_storage()._cdata == storage._cdata
        assert weight.stride() == (10, 2) and weight.storage_offset() == offset


class _StorageAliases(nn.Module):
    def __init__(self):
        super().__init__()
        base = torch.arange(12.0)
        self.left = nn.Parameter(base[1:5])
        self.right = nn.Parameter(base[3:7])
        self.register_buffer("tail", base[5:9], persistent=False)

    def forward(self, batch):
        assert self.left is not self.right
        assert torch._C._is_alias_of(self.left, self.right)
        assert torch._C._is_alias_of(self.right, self.tail)
        assert self.left.storage_offset() == 1
        assert self.right.storage_offset() == 3
        assert self.tail.storage_offset() == 5
        return (self.left * self.right + self.tail) * batch["x"]


@pytest.mark.compile
def test_real_compiler_preserves_registered_storage_aliases():
    model = _StorageAliases()
    x = torch.full((4,), 2.0, requires_grad=True)
    run = compile_calculation(model, {"x": x})
    for update in (False, True):
        if update:
            with torch.no_grad():
                model.left.add_(2)
        result = run({"x": x})
        torch.testing.assert_close(result, model({"x": x}))
        dx, dl, dr = torch.autograd.grad(result.sum(), (x, model.left, model.right))
        torch.testing.assert_close(dx, model.left * model.right + model.tail)
        torch.testing.assert_close(dl, x * model.right)
        torch.testing.assert_close(dr, x * model.left)


class _DistinctStorageHandles(nn.Module):
    def __init__(self):
        super().__init__()
        raw = np.arange(8, dtype=np.float32)
        self.left = nn.Parameter(torch.from_numpy(raw[:4]))
        self.right = nn.Parameter(torch.from_numpy(raw))

    def forward(self, batch):
        storage_metadata_matches = (
            self.left.untyped_storage().nbytes() == 16
            and self.right.untyped_storage().nbytes() == 32
            and not torch._C._is_alias_of(self.left, self.right)
        )
        factor = 1 if storage_metadata_matches else 10
        return (self.left + factor * self.right[:4]) * batch["x"]


@pytest.mark.compile
def test_real_compiler_preserves_distinct_storage_handles_sharing_an_allocation():
    model = _DistinctStorageHandles()
    x = torch.ones(4, requires_grad=True)
    run = compile_calculation(model, {"x": x})
    for update in (False, True):
        if update:
            with torch.no_grad():
                model.left.add_(2)
        result = run({"x": x})
        torch.testing.assert_close(result, model({"x": x}))
        dx, dl, dr = torch.autograd.grad(result.sum(), (x, model.left, model.right))
        torch.testing.assert_close(dx, model.left + model.right[:4])
        torch.testing.assert_close(dl, x)
        torch.testing.assert_close(dr, torch.cat((x, torch.zeros_like(x))))


def test_distinct_storage_handle_trace_copy_isolates_failed_mutation(monkeypatch):
    monkeypatch.setattr(compilation, "create_compiled_runner", lambda graph, **kwargs: graph)

    class MutatingHandles(_DistinctStorageHandles):
        def forward(self, batch):
            with torch.no_grad():
                self.right.add_(1)
            return super().forward(batch)

    model = MutatingHandles()
    before = (model.left.detach().clone(), model.right.detach().clone())
    with pytest.raises(ValueError, match="cannot mutate registered parameter or buffer state"):
        compile_calculation(model, {"x": torch.ones(4)})
    for actual, expected in zip((model.left, model.right), before, strict=True):
        torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize("change", ("storage", "offset", "storage_size"))
def test_compiler_rejects_registered_storage_metadata_changes(monkeypatch, change):
    monkeypatch.setattr(compilation, "create_compiled_runner", lambda graph, **kwargs: graph)
    model = _SlicedState("parameter", 0)
    batch = {"x": torch.ones(4)}
    run = compile_calculation(model, batch)
    with torch.no_grad():
        if change == "storage":
            model.weight.data = torch.empty_strided((2, 2), (10, 2))
        elif change == "offset":
            model.weight.set_(model.weight.untyped_storage(), 1, (2, 2), (10, 2))
        else:
            model.weight.untyped_storage().resize_(128)
    with pytest.raises(RuntimeError, match="state, module structure or mode changed"):
        run(batch)


def test_layout_preserving_trace_copy_isolates_failed_mutation(monkeypatch):
    monkeypatch.setattr(compilation, "create_compiled_runner", lambda graph, **kwargs: graph)

    class MutatingState(_StorageAliases):
        def forward(self, batch):
            self.tail.add_(1)
            return super().forward(batch)

    model = MutatingState()
    before = (model.left.detach().clone(), model.right.detach().clone(), model.tail.clone())
    with pytest.raises(ValueError, match="cannot mutate registered parameter or buffer state"):
        compile_calculation(model, {"x": torch.ones(4)})
    for actual, expected in zip((model.left, model.right, model.tail), before, strict=True):
        torch.testing.assert_close(actual, expected)
    assert model.left.storage_offset() == 1
    assert torch._C._is_alias_of(model.left, model.tail)
