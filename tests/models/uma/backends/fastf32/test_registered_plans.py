# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0
"""Real plan records stay registered and guarded through compiler copies."""

from __future__ import annotations

import copy
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from nvalchemi_models._kernels.fastf32.linear.plan import _TensorGuard
from nvalchemi_models.models.uma._backends.fastf32.ownership import (
    OptimizedOwner,
    RegisteredPlans,
    plan_objects,
)
from nvalchemi_models.models.uma._kernels.radial_element_partials import PreparedElementPartials
from tests.models.uma.kernels import test_radial_element_partials as element_tests


@pytest.fixture
def host_cache():
    return element_tests.host_cache.__wrapped__()


class _ElementOwner(OptimizedOwner):
    def __init__(self, cache, canonical):
        super().__init__()
        self.model = nn.Module()
        self.model.register_parameter("source", cache.source_parameter)
        self.model.register_parameter("target", cache.target_parameter)
        self.model.register_buffer("canonical", canonical)
        guards = (*cache.embedding_guards, *cache.table_guards)
        self.runtime = SimpleNamespace(
            cache=cache,
            guards=guards,
            flattened_sources=[guard.source for guard in guards],
            flattened_sentinels=[guard.version_sentinel for guard in guards],
        )
        self.plans = RegisteredPlans(
            self.runtime,
            registered=(*self.model.parameters(), *self.model.buffers()),
        )
        self.eval()
        self._snapshot_state()


def test_real_element_plan_tensors_are_registered(host_cache):
    owner = _ElementOwner(*host_cache)
    registered = {id(value) for value in (*owner.parameters(), *owner.buffers())}
    leaves = [value for _, value in plan_objects(owner.runtime) if isinstance(value, torch.Tensor)]
    assert leaves
    assert all(id(value) in registered for value in leaves)
    owner._validate_optimized_state()


def test_deepcopy_rebases_real_element_guards_without_repreparation(host_cache, monkeypatch):
    owner = _ElementOwner(*host_cache)

    def reject_preparation(*args, **kwargs):
        raise AssertionError("compiler copies must not prepare or bind numerical plans")

    monkeypatch.setattr(PreparedElementPartials, "__init__", reject_preparation)
    monkeypatch.setattr(_ElementOwner, "__init__", reject_preparation)
    clone = copy.deepcopy(owner)
    clone._validate_optimized_state()
    cache = clone.runtime.cache
    assert cache.source_parameter is clone.model.source
    assert cache.target_parameter is clone.model.target
    assert cache.plan is not owner.runtime.cache.plan
    cache.validate(cache.plan, clone.model.source, clone.model.target)
    for guard, source, sentinel in zip(
        clone.runtime.guards,
        clone.runtime.flattened_sources,
        clone.runtime.flattened_sentinels,
        strict=True,
    ):
        assert guard.source is source
        assert guard.version_sentinel is sentinel
        assert source._version == sentinel._version
        guard.check()
    for (_, original), (_, copied) in zip(
        owner.named_buffers(), clone.named_buffers(), strict=True
    ):
        torch.testing.assert_close(copied, original)
        if original.numel():
            assert copied.data_ptr() != original.data_ptr()

    cache.table.add_(1)
    with pytest.raises(RuntimeError, match="changed|modified"):
        clone._validate_optimized_state()
    owner._validate_optimized_state()


@pytest.mark.parametrize("target", ("source", "canonical", "packed", "sentinel"))
def test_copied_owner_rejects_stale_registered_plan_state(host_cache, target):
    original = _ElementOwner(*host_cache)
    owner = copy.deepcopy(original)
    values = {
        "source": owner.model.source,
        "canonical": owner.model.canonical,
        "packed": owner.runtime.cache.plan._forward_big,
        "sentinel": owner.runtime.flattened_sentinels[0],
    }
    torch.autograd.graph.increment_version(values[target])
    with pytest.raises(RuntimeError, match="changed|modified"):
        owner._validate_optimized_state()
    original._validate_optimized_state()


def test_view_guard_metadata_is_rebased_on_copied_storage(host_cache):
    owner = _ElementOwner(*host_cache)
    owner.runtime.view_guard = _TensorGuard.capture("strided_weight", owner.model.canonical.T)
    owner.plans = RegisteredPlans(
        owner.runtime,
        registered=(*owner.model.parameters(), *owner.model.buffers()),
    )
    owner.eval()
    owner._snapshot_state()
    clone = copy.deepcopy(owner)
    clone._validate_optimized_state()
    before, after = owner.runtime.view_guard, clone.runtime.view_guard
    assert before.source.stride() == after.source.stride()
    assert before.source.data_ptr() != after.source.data_ptr()
    after.check()
    after.source.add_(1)
    with pytest.raises(RuntimeError, match="changed|modified"):
        clone._validate_optimized_state()
    owner._validate_optimized_state()


@pytest.mark.parametrize("registered_kind", ("buffer", "parameter"))
def test_copied_view_guard_keeps_registered_root_version_alias(host_cache, registered_kind):
    owner = _ElementOwner(*host_cache)
    root = torch.arange(12, dtype=torch.float32).reshape(3, 4).clone()
    if registered_kind == "parameter":
        owner.model.register_parameter("view_root", nn.Parameter(root, requires_grad=False))
    else:
        owner.model.register_buffer("view_root", root)
    owner.runtime.view_guard = _TensorGuard.capture("registered_view", owner.model.view_root.T)
    owner.plans = RegisteredPlans(
        owner.runtime,
        registered=(*owner.model.parameters(), *owner.model.buffers()),
    )
    owner.eval()
    owner._snapshot_state()
    clone = copy.deepcopy(owner)
    guard = clone.runtime.view_guard
    assert guard.root is clone.model.view_root
    assert (
        guard.source.untyped_storage().data_ptr()
        == clone.model.view_root.untyped_storage().data_ptr()
    )
    clone._validate_optimized_state()
    clone.model.view_root.add_(1)
    with pytest.raises(RuntimeError, match="modified"):
        guard.check()
    owner._validate_optimized_state()
