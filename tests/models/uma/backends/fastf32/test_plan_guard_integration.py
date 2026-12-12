# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0
"""Plan recipes follow registered owners and are rebuilt on compiler copies."""

import copy

import pytest
import torch

from tests.models.uma.backends.fastf32.test_extra_state import _Owner
from tests.models.uma.backends.fastf32.test_registered_plans import _ElementOwner
from tests.models.uma.kernels import test_radial_element_partials as element_tests


def test_owner_uses_plan_recipe_without_rewalking_unchanged_graph(monkeypatch):
    owner = _Owner()
    assert hasattr(owner, "_plan_guard"), "owner does not have a plan-identity recipe"
    assert owner._plan_state is owner._plan_guard.snapshot
    assert owner._plan_guard.fast_supported

    def forbidden(*args, **kwargs):
        pytest.fail("unchanged ordinary plans should use the identity recipe")

    monkeypatch.setattr(owner._plan_guard, "_walker", forbidden)
    owner._validate_optimized_extra_state()
    owner._validate_optimized_state()


def test_real_owner_deepcopy_rebuilds_recipe_without_copying_descriptors(monkeypatch):
    owner = _ElementOwner(*element_tests.host_cache.__wrapped__())
    assert hasattr(owner, "_plan_guard"), "owner does not have a plan-identity recipe"

    def forbidden(*args, **kwargs):
        pytest.fail("owner deepcopy must rebuild its recipe, not copy class descriptors")

    monkeypatch.setattr(type(owner._plan_guard), "__deepcopy__", forbidden, raising=False)
    duplicate = copy.deepcopy(owner)
    assert duplicate._plan_guard is not owner._plan_guard
    assert duplicate._plan_state is duplicate._plan_guard.snapshot
    duplicate._validate_optimized_state()
    duplicate._validate_optimized_extra_state()
    with pytest.raises(RuntimeError, match="plan identity"):
        owner._plan_guard.check(duplicate.runtime)
    torch.autograd.graph.increment_version(duplicate.runtime.guards[0].root)
    with pytest.raises(RuntimeError, match="modified"):
        duplicate._validate_optimized_extra_state()
    owner._validate_optimized_state()
