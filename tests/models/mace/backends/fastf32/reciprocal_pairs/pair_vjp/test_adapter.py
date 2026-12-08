# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU structural contracts for the direct pair-VJP upgrade adapter."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace
from typing import Any

import pytest
import torch
from torch import nn

import nvalchemi_models.models.mace._backends.fastf32.reciprocal_pairs.pair_vjp.adapter as adapter
import nvalchemi_models.models.mace._backends.fastf32.tensor_product.adapter as tp_adapter
from nvalchemi_models.models.mace._backends.fastf32.reciprocal_pairs.adapter import (
    _PairIndexedSegmentedPolynomial,
)
from nvalchemi_models.models.mace._kernels.reciprocal_pairs.pair_vjp.specs import (
    DESCRIPTOR_SPECS,
    LAYER_SPECS,
)
from nvalchemi_models.nn._cueq.ops import BucketedSegmentedPolynomial


class _FakeSegmentedPolynomial(nn.Module):
    """Record the operand seen by the native cuEq position."""

    def __init__(self, descriptor: str) -> None:
        super().__init__()
        self.descriptor = descriptor
        self.scale = nn.Parameter(torch.tensor(1.0), requires_grad=False)
        self.saw_detached_weight = False
        self.last_pair_ids: torch.Tensor | None = None

    def forward(
        self,
        inputs: list[torch.Tensor],
        input_indices: dict[int, torch.Tensor],
        output_shapes: dict[int, torch.Tensor],
        output_indices: dict[int, torch.Tensor],
    ) -> list[torch.Tensor]:
        pair_weights, node_features, edge_features = inputs
        self.saw_detached_weight = not pair_weights.requires_grad
        pair_ids = input_indices[0].to(torch.int64)
        sender = input_indices[1].to(torch.int64)
        receiver = output_indices[0].to(torch.int64)
        self.last_pair_ids = pair_ids
        messages = pair_weights.index_select(0, pair_ids)
        messages = messages + node_features.index_select(0, sender) + edge_features
        output = torch.zeros_like(output_shapes[0])
        return [output.index_add(0, receiver, messages * self.scale)]


class _FakeConv(nn.Module):
    def __init__(self, descriptor: str) -> None:
        super().__init__()
        bucketed = BucketedSegmentedPolynomial(
            _FakeSegmentedPolynomial(descriptor),
            bucket_size=64,
            always_pad=True,
        )
        self.segmented_polynomial = _PairIndexedSegmentedPolynomial.from_source(bucketed)


class _FakeInteraction(nn.Module):
    def __init__(self, descriptor: str) -> None:
        super().__init__()
        self.tensor_product = _FakeConv(descriptor)


class _FakeModel(nn.Module):
    def __init__(
        self,
        descriptors: tuple[str, str] = ("simple_l3_c128", "mixed_l3_c128"),
    ) -> None:
        super().__init__()
        self.inference_mode = "fastf32"
        self.message_blocks = nn.ModuleList(
            _FakeInteraction(descriptor) for descriptor in descriptors
        )
        self.segmented_module_names = tuple(
            f"message_blocks.{layer}.tensor_product.segmented_polynomial" for layer in range(2)
        )
        object.__setattr__(self, "_fastf32_reciprocal_radial_install_info", object())
        nn.Module.train(self, False)


@pytest.fixture
def model(monkeypatch: pytest.MonkeyPatch) -> _FakeModel:
    """Bypass only real-MACE/CUDA and descriptor checks for a CPU shell."""
    candidate = _FakeModel()
    reciprocal_info = SimpleNamespace(
        segmented_module_names=candidate.segmented_module_names,
    )
    monkeypatch.setattr(
        adapter,
        "_validate_prerequisites",
        lambda _model: reciprocal_info,
    )
    monkeypatch.setattr(
        adapter,
        "validate_fastf32_reciprocal_radial",
        lambda _model: reciprocal_info,
    )

    def derive(
        module: _FakeSegmentedPolynomial,
        layer: int | None = None,
        *,
        descriptor: str | None = None,
        channels: int | None = None,
    ):
        spec = DESCRIPTOR_SPECS[module.descriptor]
        if layer is not None:
            assert spec is LAYER_SPECS[layer]
        if descriptor is not None:
            assert descriptor == spec.descriptor
            assert channels == spec.channels
        return spec

    monkeypatch.setattr(adapter, "derive_and_validate_spec", derive)
    return candidate


def _run(
    module: nn.Module,
    *,
    exact_rows: int | None,
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[torch.Tensor, dict[str, Any]]:
    pair_count = 3
    pair_weights = torch.arange(1, pair_count + 1, dtype=torch.float32).unsqueeze(1)
    pair_weights.requires_grad_(True)
    nodes = torch.zeros((3, 1), requires_grad=True)
    edges = torch.zeros((2 * pair_count, 1), requires_grad=True)
    sender = torch.arange(2 * pair_count, dtype=torch.int32).remainder(3)
    receiver = torch.arange(2 * pair_count - 1, -1, -1, dtype=torch.int32).remainder(3)
    captured: dict[str, Any] = {}

    def bridge(
        raw_output: torch.Tensor,
        original_pair_weights: torch.Tensor,
        node_features: torch.Tensor,
        edge_features: torch.Tensor,
        bridge_sender: torch.Tensor,
        bridge_receiver: torch.Tensor,
        descriptor: str,
        channels: int,
    ) -> torch.Tensor:
        captured.update(
            raw_output=raw_output,
            pair_weights=original_pair_weights,
            node_features=node_features,
            edge_features=edge_features,
            sender=bridge_sender,
            receiver=bridge_receiver,
            descriptor=descriptor,
            channels=channels,
        )
        return raw_output

    monkeypatch.setattr(adapter.PairWeightGradientBridge, "apply", staticmethod(bridge))
    kwargs = {} if exact_rows is None else {"_exact_rows": exact_rows}
    output = module(
        [pair_weights, nodes, edges],
        {1: sender},
        {0: nodes},
        {0: receiver},
        **kwargs,
    )[0]
    return output, captured


def test_install_is_atomic_and_retains_checkpoint_state(model: _FakeModel) -> None:
    """Replace only two wrappers and retain every tensor identity and state key."""
    parameters_before = dict(model.named_parameters())
    buffers_before = dict(model.named_buffers())
    keys_before = tuple(model.state_dict())
    children_before = tuple(
        model.get_submodule(name).segmented_polynomial for name in model.segmented_module_names
    )

    info = adapter.install_fastf32_pair_vjp(model)

    assert info.pairs_per_cta_by_layer == (8, 1)
    assert info.descriptor_ids == ("simple_l3_c128", "mixed_l3_c128")
    assert info.channels_by_layer == (128, 128)
    assert tuple(model.state_dict()) == keys_before
    assert dict(model.named_parameters()).keys() == parameters_before.keys()
    assert dict(model.named_buffers()).keys() == buffers_before.keys()
    assert all(
        dict(model.named_parameters())[name] is value for name, value in parameters_before.items()
    )
    assert all(dict(model.named_buffers())[name] is value for name, value in buffers_before.items())
    for layer, (name, child_before) in enumerate(
        zip(model.segmented_module_names, children_before, strict=True)
    ):
        module = model.get_submodule(name)
        assert type(module) is adapter._DirectPairVJPSegmentedPolynomial
        assert module.segmented_polynomial is child_before
        assert module._fastf32_layer == layer
        assert module._fastf32_descriptor == info.descriptor_ids[layer]
        assert module._fastf32_channels == info.channels_by_layer[layer]
    assert not any("graph" in name for name in vars(model) if "fastf32" in name)


@pytest.mark.parametrize("exact_rows", (None, 3))
def test_forward_detaches_only_native_dw_and_preserves_exact_rows(
    model: _FakeModel,
    exact_rows: int | None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Send a detached weight to cuEq and the live weight to the direct bridge."""
    adapter.install_fastf32_pair_vjp(model)
    module = model.get_submodule(model.segmented_module_names[0])
    output, captured = _run(
        module,
        exact_rows=exact_rows,
        monkeypatch=monkeypatch,
    )
    inner = module.segmented_polynomial

    assert output.shape == (3, 1)
    assert inner.saw_detached_weight
    assert captured["pair_weights"].requires_grad
    assert captured["node_features"].requires_grad
    assert captured["edge_features"].requires_grad
    assert captured["descriptor"] == "simple_l3_c128"
    assert captured["channels"] == 128
    torch.testing.assert_close(inner.last_pair_ids, torch.tensor((0, 1, 2, 0, 1, 2)))


def test_descriptor_failure_mutates_nothing(
    model: _FakeModel,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Validate every descriptor-selected path before installing any wrapper."""
    modules_before = tuple(model.get_submodule(name) for name in model.segmented_module_names)

    def fail_second(module: _FakeSegmentedPolynomial):
        if module.descriptor == "mixed_l3_c128":
            raise RuntimeError("descriptor changed")
        return DESCRIPTOR_SPECS[module.descriptor]

    monkeypatch.setattr(adapter, "derive_and_validate_spec", fail_second)
    with pytest.raises(RuntimeError, match="descriptor changed"):
        adapter.install_fastf32_pair_vjp(model)

    assert (
        tuple(model.get_submodule(name) for name in model.segmented_module_names) == modules_before
    )
    assert not adapter.pair_vjp_is_installed(model)


def test_post_commit_validation_failure_rolls_back_every_wrapper(
    model: _FakeModel,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Restore both native wrappers and remove the marker on final rejection."""
    modules_before = tuple(model.get_submodule(name) for name in model.segmented_module_names)

    def reject(_model: nn.Module) -> None:
        raise RuntimeError("synthetic final descriptor rejection")

    monkeypatch.setattr(adapter, "validate_fastf32_pair_vjp", reject)
    with pytest.raises(RuntimeError, match="synthetic final descriptor rejection"):
        adapter.install_fastf32_pair_vjp(model)

    assert tuple(model.get_submodule(name) for name in model.segmented_module_names) == (
        modules_before
    )
    assert not adapter.pair_vjp_is_installed(model)


def test_small_layers_share_one_descriptor_identity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Keep layer ordinals for ownership while sharing one C2 specialization."""
    candidate = _FakeModel(("simple_l3_c96", "simple_l3_c96"))
    reciprocal_info = SimpleNamespace(
        segmented_module_names=candidate.segmented_module_names,
    )
    monkeypatch.setattr(adapter, "_validate_prerequisites", lambda _model: reciprocal_info)
    monkeypatch.setattr(
        adapter,
        "validate_fastf32_reciprocal_radial",
        lambda _model: reciprocal_info,
    )

    def derive(
        module: _FakeSegmentedPolynomial,
        layer: int | None = None,
        *,
        descriptor: str | None = None,
        channels: int | None = None,
    ):
        assert layer is None
        spec = DESCRIPTOR_SPECS[module.descriptor]
        if descriptor is not None:
            assert (descriptor, channels) == (spec.descriptor, spec.channels)
        return spec

    monkeypatch.setattr(adapter, "derive_and_validate_spec", derive)

    info = adapter.install_fastf32_pair_vjp(candidate)

    assert info.pairs_per_cta_by_layer == (8, 8)
    assert info.descriptor_ids == ("simple_l3_c96", "simple_l3_c96")
    assert info.channels_by_layer == (96, 96)
    first, second = (candidate.get_submodule(name) for name in candidate.segmented_module_names)
    assert first._fastf32_layer == 0
    assert second._fastf32_layer == 1
    assert first._fastf32_descriptor == second._fastf32_descriptor
    assert first._fastf32_channels == second._fastf32_channels == 96


def test_replacement_rejects_training(model: _FakeModel) -> None:
    """The custom derivative intentionally supports first-order inference only."""
    adapter.install_fastf32_pair_vjp(model)
    with pytest.raises(RuntimeError, match="cannot enter training mode"):
        model.get_submodule(model.segmented_module_names[0]).train()


def _compose_complete_tensor_products(
    model: _FakeModel,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Build the exact production wrapper chain without requiring CUDA."""
    adapter.install_fastf32_pair_vjp(model)

    def derive(
        module: _FakeSegmentedPolynomial,
        *,
        descriptor: str,
        channels: int,
    ):
        spec = DESCRIPTOR_SPECS[module.descriptor]
        assert (descriptor, channels) == (spec.descriptor, spec.channels)
        return spec

    monkeypatch.setattr(
        tp_adapter,
        "derive_and_validate_spec",
        derive,
    )
    for layer, name in enumerate(model.segmented_module_names):
        parent_name, _, attribute = name.rpartition(".")
        parent = model.get_submodule(parent_name)
        source = model.get_submodule(name)
        replacement = tp_adapter._FastF32TensorProductSegmentedPolynomial.from_source(
            source,
            layer=layer,
        )
        setattr(parent, attribute, replacement)
    object.__setattr__(
        model,
        tp_adapter._INSTALL_INFO_ATTRIBUTE,
        tp_adapter._install_info(model.segmented_module_names),
    )


def test_pair_vjp_validator_accepts_only_exact_complete_tp_composition(
    model: _FakeModel,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Recognize the production wrapper chain without accepting subclasses."""
    _compose_complete_tensor_products(model, monkeypatch)

    assert adapter.validate_fastf32_pair_vjp(model) is model._fastf32_pair_vjp_install_info

    class _UnknownTensorProductSubclass(tp_adapter._FastF32TensorProductSegmentedPolynomial):
        pass

    name = model.segmented_module_names[0]
    parent_name, _, attribute = name.rpartition(".")
    parent = model.get_submodule(parent_name)
    source = model.get_submodule(name)
    unknown = _UnknownTensorProductSubclass.__new__(_UnknownTensorProductSubclass)
    nn.Module.__init__(unknown)
    unknown.add_module("segmented_polynomial", source.segmented_polynomial)
    object.__setattr__(unknown, "_fastf32_layer", 0)
    setattr(parent, attribute, unknown)

    with pytest.raises(RuntimeError, match="replacement is missing"):
        adapter.validate_fastf32_pair_vjp(model)


def test_pair_vjp_validator_rejects_tampered_tensor_product_marker(
    model: _FakeModel,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A look-alike C4 record must not authorize the composed wrapper type."""
    _compose_complete_tensor_products(model, monkeypatch)
    object.__setattr__(
        model,
        tp_adapter._INSTALL_INFO_ATTRIBUTE,
        replace(
            tp_adapter._install_info(model.segmented_module_names),
            backend="tampered",
        ),
    )

    with pytest.raises(RuntimeError, match="install record is inconsistent"):
        adapter.validate_fastf32_pair_vjp(model)
