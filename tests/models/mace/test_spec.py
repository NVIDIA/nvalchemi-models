# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Immutable structural contracts for loaded native MACE models."""

from __future__ import annotations

from dataclasses import FrozenInstanceError, fields, is_dataclass
from types import SimpleNamespace
from typing import Any

import pytest
import torch
from torch import nn

from nvalchemi_models.models.mace import MACEConfig
from nvalchemi_models.models.mace.model import make_spec
from nvalchemi_models.models.mace.spec import (
    MACEMessagePassingSpec,
    MACESpec,
    MACESpecError,
    derive_mace_spec,
)


class _RadialMLP(nn.Module):
    def __init__(self, output_width: int) -> None:
        super().__init__()
        self.hs = [10, 64, 64, 64, output_width]
        self.layer3 = nn.Linear(64, output_width, bias=False)


class _Interaction(nn.Module):
    def __init__(self, output_width: int) -> None:
        super().__init__()
        self.linear = nn.Identity()
        self.linear_up = nn.Identity()
        self.skip_tp = nn.Identity()
        self.conv_tp_weights = _RadialMLP(output_width)
        self.conv_tp = nn.Module()
        self.conv_tp.segmented_polynomial = nn.Identity()


class _Product(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.linear = nn.Identity()
        self.symmetric_contractions = nn.Identity()


class _NativeMACE(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.model_dtype = torch.float32
        self.cueq_config = SimpleNamespace(layout_str="ir_mul")
        self._config = MACEConfig(
            atomic_numbers=(1, 8),
            hidden_irreps="128x0e + 128x1o",
            num_interactions=2,
            correlation=3,
            num_radial_basis=10,
            radial_mlp_hidden_channels=(64, 64, 64),
            distance_transform="Agnesi",
        )
        self.interactions = nn.ModuleList((_Interaction(512), _Interaction(1280)))
        self.products = nn.ModuleList((_Product(), _Product()))
        self._spec = make_spec(self._config)

    @property
    def config(self) -> MACEConfig:
        return self._config

    @property
    def spec(self):
        return self._spec


def _plain_values(value: Any) -> list[Any]:
    if is_dataclass(value):
        values: list[Any] = []
        for field in fields(value):
            values.extend(_plain_values(getattr(value, field.name)))
        return values
    if isinstance(value, tuple):
        values: list[Any] = []
        for item in value:
            values.extend(_plain_values(item))
        return values
    return [value]


def test_derive_mace_spec_extracts_static_structure_without_mutation() -> None:
    model = _NativeMACE()
    modules_before = tuple(model.named_modules())
    parameters_before = tuple(model.named_parameters())

    spec = derive_mace_spec(model)

    assert spec.model_dtype == "float32"
    assert spec.cueq_layout == "ir_mul"
    assert spec.atomic_numbers == (1, 8)
    assert spec.num_interactions == 2
    assert spec.radial_mlp_widths == (
        (10, 64, 64, 64, 512),
        (10, 64, 64, 64, 1280),
    )
    assert spec.radial_output_widths == (512, 1280)
    assert spec.shared_linear_module_names == (
        "interactions.0.linear",
        "interactions.1.linear",
        "interactions.0.linear_up",
        "interactions.1.linear_up",
        "products.0.linear",
        "products.1.linear",
    )
    assert spec.shared_linear_roles == (
        "main",
        "main",
        "auxiliary",
        "auxiliary",
        "auxiliary",
        "auxiliary",
    )
    assert spec.transaction_root_module_names == (
        "interactions.0.conv_tp_weights",
        "interactions.1.conv_tp_weights",
        "interactions.0.conv_tp.segmented_polynomial",
        "interactions.1.conv_tp.segmented_polynomial",
        "products.0.symmetric_contractions",
        "products.1.symmetric_contractions",
    )
    assert tuple(model.named_modules()) == modules_before
    assert tuple(model.named_parameters()) == parameters_before
    assert derive_mace_spec(model) == spec


def test_backend_spec_preserves_scientific_spec_and_uses_native_dtype() -> None:
    model = _NativeMACE()
    scientific_spec = model.spec
    assert not hasattr(model.config, "dtype")
    assert not hasattr(model.config, "max_ell")
    assert not hasattr(model.config, "interaction_normalization")
    backend_spec = derive_mace_spec(model)
    assert model.spec is scientific_spec
    assert model.config is model._config
    assert backend_spec is not scientific_spec
    assert backend_spec.model_dtype == "float32"
    model.model_dtype = torch.float64
    assert derive_mace_spec(model).model_dtype == "float64"


def test_mace_spec_is_frozen_and_contains_only_plain_static_values() -> None:
    spec = derive_mace_spec(_NativeMACE())

    with pytest.raises(FrozenInstanceError):
        spec.num_interactions = 3  # type: ignore[misc]
    assert isinstance(spec.message_passing, MACEMessagePassingSpec)
    with pytest.raises(FrozenInstanceError):
        spec.message_passing.radial_mlp_widths = ()  # type: ignore[misc]

    for field in fields(spec):
        for value in _plain_values(getattr(spec, field.name)):
            assert value is None or isinstance(value, str | int)
            assert not isinstance(value, torch.Tensor | nn.Module)


def test_mace_spec_excludes_system_and_neighbor_graph_state() -> None:
    model = _NativeMACE()
    model.node_count = 12_288
    model.edge_count = 400_346
    model.edge_index = torch.zeros((2, 4), dtype=torch.int64)
    before = derive_mace_spec(model)

    model.node_count = 4
    model.edge_count = 12
    model.edge_index = torch.ones((2, 12), dtype=torch.int64)
    after = derive_mace_spec(model)

    assert after == before
    forbidden = {
        "atom_count",
        "node_count",
        "edge_count",
        "pair_count",
        "edge_index",
        "neighbor_list",
        "system_plan",
        "architecture",
        "device",
    }
    assert forbidden.isdisjoint(field.name for field in fields(MACESpec))


def test_mace_spec_rejects_missing_declared_module() -> None:
    model = _NativeMACE()
    del model.interactions[1].skip_tp

    with pytest.raises(MACESpecError, match="interactions.1.skip_tp"):
        derive_mace_spec(model)


@pytest.mark.parametrize("failure", ("absent", "bad_width", "missing_projection"))
def test_optional_message_passing_structure_fails_closed_without_blocking_base_spec(
    failure: str,
) -> None:
    model = _NativeMACE()
    if failure == "absent":
        del model.interactions[0].conv_tp
    elif failure == "bad_width":
        model.interactions[0].conv_tp_weights.hs[0] = 8
    else:
        del model.interactions[0].conv_tp_weights.layer3

    spec = derive_mace_spec(model)

    assert spec.message_passing is None
    assert spec.radial_mlp_module_names == ()
    assert spec.tensor_product_module_names == ()
    assert spec.shared_linear_module_names == (
        "interactions.0.linear",
        "interactions.1.linear",
        "interactions.0.linear_up",
        "interactions.1.linear_up",
        "products.0.linear",
        "products.1.linear",
    )
