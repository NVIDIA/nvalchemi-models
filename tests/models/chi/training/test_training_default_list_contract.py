# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A network built at the training defaults satisfies the fused list layer's contract, and a narrower list says why it does not."""

from __future__ import annotations

import pytest

from nvalchemi_models.models.chi._network import ChiAttention
from nvalchemi_models.models.chi._settings import ChiSettings
from nvalchemi_models.models.chi.training import (
    FusedListAttention,
    FusedListAttentionRefused,
    build_training_potential,
    training_runtime,
)
from tests.models.chi.conftest import _tiny_chi_config_kwargs
from tests.models.chi.model.api.test_list_fused_attention import _v3_cfg


def _construction():
    return ChiSettings(**_tiny_chi_config_kwargs(**_v3_cfg())).construction


def _layers(net):
    return [m for m in net.modules() if isinstance(m, ChiAttention)]


def test_the_default_training_network_runs_the_fused_list_layer():
    net = build_training_potential(_construction(), device="cpu")
    assert net.config.lattice_max_neighbors == 1024
    assert net.config.list_attn_contract_violation() is None
    layers = _layers(net)
    assert layers and all(m.fused_list_attn for m in layers)


def test_a_narrower_list_takes_the_dense_attention_and_the_route_names_the_reason():
    net = build_training_potential(
        _construction(), training_runtime(lattice_max_neighbors=512), device="cpu"
    )
    layers = _layers(net)
    assert layers and not any(m.fused_list_attn for m in layers)
    line = FusedListAttention(mode="auto").apply(net)
    assert "dense torch attention" in line and "lattice_max_neighbors" in line
    with pytest.raises(FusedListAttentionRefused, match="lattice_max_neighbors"):
        FusedListAttention(mode="kernel").apply(net)
