# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Lifecycle tests for direct reciprocal MACE features."""

from __future__ import annotations

from dataclasses import fields, replace
from types import SimpleNamespace

import pytest
import torch
from torch import nn

import nvalchemi_models.models.mace._backends.fastf32.reciprocal_pairs.features as adapter
from nvalchemi_models.models.mace._backends.fastf32.reciprocal_pairs.adapter import (
    _PairRowsFullyConnectedNet,
)
from nvalchemi_models.models.mace._backends.fastf32.tensor_product.adapter import (
    _FastF32TensorProductSegmentedPolynomial,
)


def _blank_module(module_type: type[nn.Module]) -> nn.Module:
    module = module_type.__new__(module_type)
    nn.Module.__init__(module)
    nn.Module.train(module, False)
    return module


class _Conv(nn.Module):
    def __init__(self, descriptor: str) -> None:
        super().__init__()
        self.polynomial = _blank_module(_FastF32TensorProductSegmentedPolynomial)
        object.__setattr__(self.polynomial, "_fastf32_descriptor", descriptor)


class _Interaction(nn.Module):
    def __init__(self, descriptor: str) -> None:
        super().__init__()
        self.radial_weights = _blank_module(_PairRowsFullyConnectedNet)
        self.tensor_product = _Conv(descriptor)


class _Model(nn.Module):
    def __init__(
        self,
        descriptors: tuple[str, str] = ("simple_l3_c128", "mixed_l3_c128"),
    ) -> None:
        super().__init__()
        self.message_blocks = nn.ModuleList(_Interaction(descriptor) for descriptor in descriptors)
        self.radial_module_names = tuple(
            f"message_blocks.{layer}.radial_weights" for layer in range(2)
        )
        self.tensor_product_module_names = tuple(
            f"message_blocks.{layer}.tensor_product.polynomial" for layer in range(2)
        )


@pytest.fixture
def model(monkeypatch: pytest.MonkeyPatch) -> _Model:
    candidate = _Model()
    reciprocal_info = SimpleNamespace(
        mlp_module_names=candidate.radial_module_names,
        segmented_module_names=candidate.tensor_product_module_names,
    )
    tensor_product_info = SimpleNamespace(
        module_names=candidate.tensor_product_module_names,
    )
    monkeypatch.setattr(
        adapter,
        "validate_fastf32_reciprocal_radial",
        lambda _model: reciprocal_info,
    )
    monkeypatch.setattr(
        adapter,
        "validate_fastf32_tensor_products",
        lambda _model: tensor_product_info,
    )
    monkeypatch.setattr(adapter, "_device_capability", lambda _model: (9, 0))
    return candidate


def test_sm90_mixed_c128_install_selects_fused_i1_and_has_no_graph_state(
    model: _Model,
) -> None:
    state_before = dict(model.state_dict(keep_vars=True))

    info = adapter.install_fastf32_reciprocal_features(model)  # type: ignore[arg-type]

    assert adapter.validate_fastf32_reciprocal_features(model) is info  # type: ignore[arg-type]
    assert adapter.reciprocal_features_are_installed(model)
    assert info.layout == "[forward P][reverse P]"
    assert info.direct_pair_features
    assert info.topology_inputs == ()
    assert info.pair_feature_weight_vjp_backend == ("mace_pair_major_direct_pair_weight_vjp")
    assert info.pair_feature_node_edge_vjp_backend == "mace_pair_owned_strict_fp32"
    assert info.i1_forward_backend == "mace_i1_fused_pair_feature_forward_fp32_sm90"
    assert info.radial_module_names == model.radial_module_names
    assert info.tensor_product_module_names == model.tensor_product_module_names
    assert all(not isinstance(getattr(info, field.name), torch.Tensor) for field in fields(info))
    assert dict(model.state_dict(keep_vars=True)) == state_before
    for name in (*model.radial_module_names, *model.tensor_product_module_names):
        assert model.get_submodule(name)._fastf32_direct_pair_features is True
    assert not model.get_submodule(
        model.tensor_product_module_names[0]
    )._fastf32_use_fused_i1_forward
    assert model.get_submodule(model.tensor_product_module_names[1])._fastf32_use_fused_i1_forward


def test_sm90_simple_c96_install_selects_generic_pair_forward(
    model: _Model,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model.message_blocks = nn.ModuleList(
        (_Interaction("simple_l3_c96"), _Interaction("simple_l3_c96"))
    )
    monkeypatch.setattr(
        adapter,
        "_load_sm90_fused_i1_forward",
        lambda: pytest.fail("simple_l3_c96 must not load the fused I1 kernel"),
    )

    info = adapter.install_fastf32_reciprocal_features(model)  # type: ignore[arg-type]

    assert info.i1_forward_backend == "mace_receiver_owned_pair_feature_forward_fp32"
    assert adapter.validate_fastf32_reciprocal_features(model) is info  # type: ignore[arg-type]
    for name in model.tensor_product_module_names:
        module = model.get_submodule(name)
        assert module._fastf32_direct_pair_features is True
        assert module._fastf32_use_fused_i1_forward is False


def test_validation_rejects_fused_flag_on_sm90_simple_c96(model: _Model) -> None:
    model.message_blocks = nn.ModuleList(
        (_Interaction("simple_l3_c96"), _Interaction("simple_l3_c96"))
    )
    adapter.install_fastf32_reciprocal_features(model)  # type: ignore[arg-type]
    object.__setattr__(
        model.get_submodule(model.tensor_product_module_names[1]),
        "_fastf32_use_fused_i1_forward",
        True,
    )

    with pytest.raises(RuntimeError, match="pair-feature forward selection changed"):
        adapter.validate_fastf32_reciprocal_features(model)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("backend", "wrong"),
        ("layout", "wrong"),
        ("direct_pair_features", False),
        ("topology_inputs", ("edge_index",)),
    ],
)
def test_validation_rejects_changed_fixed_record_fields(
    model: _Model,
    field: str,
    value: object,
) -> None:
    info = adapter.install_fastf32_reciprocal_features(model)  # type: ignore[arg-type]
    object.__setattr__(
        model,
        adapter._INSTALL_INFO_ATTRIBUTE,
        replace(info, **{field: value}),
    )

    with pytest.raises(RuntimeError, match="direct-pair tensor-product record changed"):
        adapter.validate_fastf32_reciprocal_features(model)  # type: ignore[arg-type]


def test_sm80_selects_shared_pair_forward_without_i1_fusion(
    model: _Model,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(adapter, "_device_capability", lambda _model: (8, 0))

    info = adapter.install_fastf32_reciprocal_features(model)  # type: ignore[arg-type]

    assert info.i1_forward_backend == "mace_receiver_owned_pair_feature_forward_fp32"
    for name in model.tensor_product_module_names:
        module = model.get_submodule(name)
        assert module._fastf32_direct_pair_features is True
        assert module._fastf32_use_fused_i1_forward is False


def test_failed_preflight_does_not_partially_mark_modules(
    model: _Model,
) -> None:
    model.message_blocks[1].tensor_product.polynomial = nn.Identity()

    with pytest.raises(RuntimeError, match="unexpected tensor-product wrapper"):
        adapter.install_fastf32_reciprocal_features(model)  # type: ignore[arg-type]

    assert not adapter.reciprocal_features_are_installed(model)
    for name in (*model.radial_module_names, *model.tensor_product_module_names[:-1]):
        assert not hasattr(model.get_submodule(name), "_fastf32_direct_pair_features")


@pytest.mark.parametrize(
    "descriptors",
    [
        ("simple_l3_c128", "mixed_l3_c128"),
        ("simple_l3_c96", "simple_l3_c96"),
    ],
    ids=("mixed-c128", "simple-c96"),
)
def test_failed_post_install_validation_restores_every_marker(
    model: _Model,
    monkeypatch: pytest.MonkeyPatch,
    descriptors: tuple[str, str],
) -> None:
    model.message_blocks = nn.ModuleList(_Interaction(descriptor) for descriptor in descriptors)
    for name in model.tensor_product_module_names:
        object.__setattr__(
            model.get_submodule(name),
            "_fastf32_use_fused_i1_forward",
            False,
        )

    def fail_validation(_model: nn.Module) -> None:
        raise RuntimeError("synthetic post-install failure")

    monkeypatch.setattr(adapter, "validate_fastf32_reciprocal_features", fail_validation)

    with pytest.raises(RuntimeError, match="synthetic post-install failure"):
        adapter.install_fastf32_reciprocal_features(model)  # type: ignore[arg-type]

    assert not adapter.reciprocal_features_are_installed(model)
    for name in (*model.radial_module_names, *model.tensor_product_module_names):
        module = model.get_submodule(name)
        assert not hasattr(module, "_fastf32_direct_pair_features")
        if name in model.tensor_product_module_names:
            assert module._fastf32_use_fused_i1_forward is False
        else:
            assert not hasattr(module, "_fastf32_use_fused_i1_forward")


def test_second_install_is_rejected(model: _Model) -> None:
    adapter.install_fastf32_reciprocal_features(model)  # type: ignore[arg-type]

    with pytest.raises(RuntimeError, match="already installed"):
        adapter.install_fastf32_reciprocal_features(model)  # type: ignore[arg-type]
