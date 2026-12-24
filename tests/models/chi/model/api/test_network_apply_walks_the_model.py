# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``network.apply(fn)`` is ``torch.nn.Module.apply``: it calls ``fn`` on every submodule. No module of the model may define an ``apply`` of its own
(the loss-side target transform is ``BatchedTransform.normalize_targets``), or the walk raises on the first such submodule."""

from __future__ import annotations

from torch import nn

from nvalchemi_models.models.chi._heads.stacked import BatchedTransform
from tests.models.chi.conftest import make_tiny_atomistics, set_seed


def test_apply_fn_walks_every_submodule_of_the_model():
    set_seed(0)
    model = make_tiny_atomistics().eval()
    seen = []
    assert model.apply(seen.append) is model
    # apply() walks children() per parent, so a module shared under two names (the tied envelopes) is visited once per name;
    # modules() lists it once. Every module is reached, none outside the model.
    assert len(seen) >= len(list(model.modules()))
    assert {id(m) for m in seen} == {id(m) for m in model.modules()}


def test_no_module_overrides_apply_and_the_target_transform_has_its_own_name():
    set_seed(0)
    model = make_tiny_atomistics().eval()
    transforms = [m for m in model.modules() if isinstance(m, BatchedTransform)]
    assert transforms, "the tiny model has stacked transforms"
    for m in model.modules():
        assert type(m).apply is nn.Module.apply, type(m)
    for t in transforms:
        assert callable(t.normalize_targets) and callable(t.undo)
    assert not hasattr(BatchedTransform, "apply") or BatchedTransform.apply is nn.Module.apply
