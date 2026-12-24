# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``model.dense_periodic`` (plain | image_sum) is a config field; ``image_sum`` is served by the canonical model's exact route and by the optimized
release route on its gated archs (the route data), ``plain`` keeps today's refusal of a periodic sample of a dense dataset."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

import nvalchemi_models.models.chi._kernels._operations as reg
from nvalchemi_models.models.chi._geometry.preprocess import (
    _check_dense_heads_not_periodic,
)


def test_config_knob_registration():
    from nvalchemi_models.models.chi._settings import ChiSettings
    from tests.models.chi.conftest import _tiny_chi_config_kwargs

    assert ChiSettings(**_tiny_chi_config_kwargs()).dense_periodic == "plain"
    with pytest.raises(ValueError, match="dense_periodic"):
        ChiSettings(**_tiny_chi_config_kwargs(dense_periodic="images"))
    assert (
        ChiSettings(**_tiny_chi_config_kwargs(dense_periodic="image_sum")).dense_periodic
        == "image_sum"
    )


def test_routes_are_gated_on_their_archs():
    assert (
        frozenset({(10, 3), (10, 0), (9, 0), (8, 0)}) == reg.PERIODIC_DENSE_RELEASE_ARCHS
    )  # the release route:


def _cfg(mode):
    cfg = SimpleNamespace(head_group_datasets={"mol": [0, 1]}, dense_periodic=mode)
    cfg._dense_head_table = torch.tensor([True])  # dataset 0 runs a dense head
    return cfg


def _batch(pbc):
    return SimpleNamespace(
        pbc=torch.tensor([pbc] * 3, dtype=torch.bool).reshape(1, 3), dataset_id=torch.zeros(1, dtype=torch.long),
        sample_mask=torch.ones(1, dtype=torch.bool), pos=torch.zeros(1, 4, 3),
    )  # fmt: skip


def test_image_sum_passes_the_preprocess_and_plain_keeps_its_refusal():
    _check_dense_heads_not_periodic(_batch(True), _cfg("image_sum"))  # served by the exact route
    with pytest.raises(ValueError, match="molecular-only"):
        _check_dense_heads_not_periodic(_batch(True), _cfg("plain"))
    for mode in ("plain", "image_sum"):  # a molecule passes either way
        _check_dense_heads_not_periodic(_batch(False), _cfg(mode))
