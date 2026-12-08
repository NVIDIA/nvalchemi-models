# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU lifecycle contracts for the complete FastF32 tensor-product adapter."""

from __future__ import annotations

from dataclasses import fields
from types import SimpleNamespace
from typing import Any

import pytest
import torch
from torch import nn

import nvalchemi_models.models.mace._backends.fastf32.radial.exact_k64.adapter as exact_k64_adapter
import nvalchemi_models.models.mace._backends.fastf32.tensor_product.adapter as adapter
from nvalchemi_models.models.mace._backends.fastf32.reciprocal_pairs.pair_vjp.adapter import (
    FastF32PairVJPInstallInfo,
    _DirectPairVJPSegmentedPolynomial,
)
from nvalchemi_models.models.mace._kernels.reciprocal_pairs.pair_vjp.specs import (
    descriptor_spec,
)
from nvalchemi_models.models.mace._kernels.tensor_product import (
    reciprocal_features as pair_feature_ops,
)


class _FakeSegmentedPolynomial(nn.Module):
    """Small checkpoint-bearing child retained beneath each wrapper."""

    def __init__(self, layer: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(
            torch.tensor([float(layer + 1)]),
            requires_grad=False,
        )
        self.register_buffer("scale", torch.tensor(float(layer + 2)))


def _direct_pair_vjp_wrapper(
    layer: int,
    descriptor: str,
    channels: int,
) -> _DirectPairVJPSegmentedPolynomial:
    wrapper = _DirectPairVJPSegmentedPolynomial.__new__(_DirectPairVJPSegmentedPolynomial)
    nn.Module.__init__(wrapper)
    wrapper.add_module("segmented_polynomial", _FakeSegmentedPolynomial(layer))
    wrapper.bucket_size = 64
    wrapper.always_pad = True
    object.__setattr__(wrapper, "_fastf32_layer", layer)
    object.__setattr__(wrapper, "_fastf32_descriptor", descriptor)
    object.__setattr__(wrapper, "_fastf32_channels", channels)
    nn.Module.train(wrapper, False)
    return wrapper


class _FakeInteraction(nn.Module):
    def __init__(self, layer: int, descriptor: str, channels: int) -> None:
        super().__init__()
        self.tensor_product = nn.Module()
        self.tensor_product.segmented = _direct_pair_vjp_wrapper(
            layer,
            descriptor,
            channels,
        )


class _FakeModel(nn.Module):
    def __init__(
        self,
        descriptors: tuple[str, str] = ("simple_l3_c128", "mixed_l3_c128"),
        channels: tuple[int, int] = (128, 128),
    ) -> None:
        super().__init__()
        self.inference_mode = "fastf32"
        self.message_blocks = nn.ModuleList(
            _FakeInteraction(layer, descriptors[layer], channels[layer]) for layer in range(2)
        )
        self.segmented_module_names = tuple(
            f"message_blocks.{layer}.tensor_product.segmented" for layer in range(2)
        )
        object.__setattr__(
            self,
            "_fastf32_reciprocal_radial_install_info",
            SimpleNamespace(segmented_module_names=self.segmented_module_names),
        )
        object.__setattr__(self, "_fastf32_exact_k64_radial_install_info", object())
        object.__setattr__(
            self,
            "_fastf32_pair_vjp_install_info",
            FastF32PairVJPInstallInfo(
                backend="mace_pair_major_direct_pair_weight_vjp",
                module_names=self.segmented_module_names,
                pairs_per_cta_by_layer=tuple(
                    1 if descriptor == "mixed_l3_c128" else 8 for descriptor in descriptors
                ),
                descriptor_ids=descriptors,
                channels_by_layer=channels,
            ),
        )
        nn.Module.train(self, False)


def _patch_adapter(monkeypatch: pytest.MonkeyPatch, candidate: _FakeModel) -> None:
    """Bypass only the real-MACE, CUDA, and live-cuEq checks."""
    monkeypatch.setattr(
        adapter,
        "_validate_prerequisites",
        lambda _model: candidate._fastf32_reciprocal_radial_install_info,
    )
    monkeypatch.setattr(
        adapter,
        "validate_fastf32_reciprocal_radial",
        lambda candidate: candidate._fastf32_reciprocal_radial_install_info,
    )
    monkeypatch.setattr(
        adapter,
        "validate_fastf32_pair_vjp",
        lambda candidate: candidate._fastf32_pair_vjp_install_info,
    )
    monkeypatch.setattr(adapter, "_validate_exact_k64_if_required", lambda _model: None)
    monkeypatch.setattr(
        adapter,
        "derive_and_validate_spec",
        lambda _module, *, descriptor, channels: descriptor_spec(descriptor, channels),
    )


@pytest.fixture
def model(
    monkeypatch: pytest.MonkeyPatch,
) -> _FakeModel:
    """Return the legacy C128 descriptor pair under host-only validation."""
    candidate = _FakeModel()
    _patch_adapter(monkeypatch, candidate)
    return candidate


def _assert_same_named_objects(
    actual: dict[str, Any],
    expected: dict[str, Any],
) -> None:
    assert actual.keys() == expected.keys()
    assert all(actual[name] is value for name, value in expected.items())


@pytest.mark.parametrize("capability", ((8, 0), (9, 0)))
def test_c3_is_required_before_c4_on_sm80_and_sm90(
    monkeypatch: pytest.MonkeyPatch,
    capability: tuple[int, int],
) -> None:
    """Keep one prerequisite contract for both qualified architectures."""
    model = _FakeModel()
    validated: list[nn.Module] = []
    monkeypatch.setattr(
        exact_k64_adapter,
        "validate_exact_k64_radial_projection",
        validated.append,
    )

    adapter._validate_exact_k64_if_required(model, capability)  # type: ignore[arg-type]

    assert validated == [model]


def test_install_is_atomic_and_preserves_complete_model_lifecycle(
    model: _FakeModel,
) -> None:
    """Replace only two wrappers while retaining every checkpoint identity."""
    modules_before = dict(model.named_modules())
    parameters_before = dict(model.named_parameters())
    buffers_before = dict(model.named_buffers())
    state_before = dict(model.state_dict(keep_vars=True))
    training_before = {name: module.training for name, module in modules_before.items()}
    prerequisites_before = {
        name: getattr(model, name) for name in adapter._PREREQUISITE_INFO_ATTRIBUTES
    }
    sources = {name: model.get_submodule(name) for name in model.segmented_module_names}
    children = {name: source.segmented_polynomial for name, source in sources.items()}

    info = adapter.install_fastf32_tensor_products(model)  # type: ignore[arg-type]

    assert adapter.tensor_products_are_installed(model)
    assert adapter.validate_fastf32_tensor_products(model) is info  # type: ignore[arg-type]
    assert info.backend == "mace_fastf32_complete_tensor_product"
    assert info.layers == (0, 1)
    assert info.forward_backend == "mace_receiver_owned_strict_fp32"
    assert info.weight_vjp_backend == "mace_pair_major_direct_pair_weight_vjp"
    assert info.node_edge_vjp_backend == "mace_edge_owned_strict_fp32"
    assert all(not isinstance(getattr(info, field.name), torch.Tensor) for field in fields(info))

    modules_after = dict(model.named_modules())
    assert modules_after.keys() == modules_before.keys()
    for layer, name in enumerate(model.segmented_module_names):
        replacement = model.get_submodule(name)
        assert type(replacement) is adapter._FastF32TensorProductSegmentedPolynomial
        assert replacement is not sources[name]
        assert replacement.segmented_polynomial is children[name]
        assert replacement._fastf32_layer == layer
        assert (
            replacement._fastf32_descriptor
            == model._fastf32_pair_vjp_install_info.descriptor_ids[layer]
        )
        assert replacement._fastf32_channels == 128
        with pytest.raises(RuntimeError, match="cannot enter training mode"):
            replacement.train()
    _assert_same_named_objects(dict(model.named_parameters()), parameters_before)
    _assert_same_named_objects(dict(model.named_buffers()), buffers_before)
    _assert_same_named_objects(dict(model.state_dict(keep_vars=True)), state_before)
    assert {name: module.training for name, module in modules_after.items()} == training_before
    assert model.inference_mode == "fastf32"
    assert all(getattr(model, name) is value for name, value in prerequisites_before.items())


def test_small_layers_share_simple96_identity_and_never_select_mixed_fusion(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Both OFF23-S layers dispatch by simple96 identity, not layer ordinal."""
    model = _FakeModel(
        descriptors=("simple_l3_c96", "simple_l3_c96"),
        channels=(96, 96),
    )
    _patch_adapter(monkeypatch, model)
    adapter.install_fastf32_tensor_products(model)  # type: ignore[arg-type]
    modules = tuple(model.get_submodule(name) for name in model.segmented_module_names)
    assert {module._fastf32_descriptor for module in modules} == {"simple_l3_c96"}
    assert {module._fastf32_channels for module in modules} == {96}

    second = modules[1]
    object.__setattr__(second, "_fastf32_direct_pair_features", True)
    # The SM90 reciprocal-feature layer currently marks ordinal 1. The C4
    # wrapper must still reject the mixed-only fusion by descriptor identity.
    object.__setattr__(second, "_fastf32_use_fused_i1_forward", True)
    calls: list[tuple[str, int]] = []

    def shared_forward(
        pair_weights: torch.Tensor,
        node_features: torch.Tensor,
        pair_edge_features: torch.Tensor,
        sender: torch.Tensor,
        directed_to_pair: torch.Tensor,
        row_ptr: torch.Tensor,
        edge_ids: torch.Tensor,
        descriptor: str,
        channels: int,
    ) -> torch.Tensor:
        del pair_weights, pair_edge_features, sender, directed_to_pair, row_ptr, edge_ids
        calls.append((descriptor, channels))
        return node_features.new_zeros((node_features.shape[0], channels))

    class _Bridge:
        @staticmethod
        def apply(raw_output: torch.Tensor, *_args: Any) -> torch.Tensor:
            return raw_output

    def forbidden_fused(*_args: Any, **_kwargs: Any) -> torch.Tensor:
        raise AssertionError("simple96 must never enter the mixed-C128 fused path")

    monkeypatch.setattr(adapter, "is_compiler_visible_tracing", lambda: True)
    monkeypatch.setattr(adapter, "pair_feature_tensor_product_forward", shared_forward)
    monkeypatch.setattr(adapter, "i1_fused_pair_feature_forward", forbidden_fused)
    monkeypatch.setattr(adapter, "PairFeatureTensorProductGradientBridge", _Bridge)
    node_features = torch.zeros((3, 96))
    sender = torch.tensor([0, 1, 1, 2], dtype=torch.int32)
    receiver = torch.tensor([1, 2, 0, 1], dtype=torch.int32)
    output = second(
        [torch.zeros((2, 384)), node_features, torch.zeros((2, 16))],
        {1: sender},
        {0: node_features},
        {0: receiver},
        _fastf32_pair_features=True,
    )[0]

    assert output.shape == (3, 96)
    assert calls == [("simple_l3_c96", 96)]


def test_second_descriptor_failure_leaves_both_pair_vjp_wrappers(
    model: _FakeModel,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Stage both fixed MPA descriptors before mutating either live module."""
    modules_before = dict(model.named_modules())
    state_before = dict(model.state_dict(keep_vars=True))

    calls = 0

    def fail_second(
        _module: nn.Module,
        *,
        descriptor: str,
        channels: int,
    ) -> object:
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("synthetic second descriptor failure")
        return descriptor_spec(descriptor, channels)

    monkeypatch.setattr(adapter, "derive_and_validate_spec", fail_second)
    with pytest.raises(RuntimeError, match="synthetic second descriptor failure"):
        adapter.install_fastf32_tensor_products(model)  # type: ignore[arg-type]

    _assert_same_named_objects(dict(model.named_modules()), modules_before)
    _assert_same_named_objects(dict(model.state_dict(keep_vars=True)), state_before)
    assert not adapter.tensor_products_are_installed(model)


def test_commit_failure_restores_both_pair_vjp_wrappers(
    model: _FakeModel,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Roll back both replacements if the post-install identity proof fails."""
    modules_before = dict(model.named_modules())
    state_before = dict(model.state_dict(keep_vars=True))
    real_state_identity = adapter._state_identity
    calls = 0

    def mismatched_after_install(candidate: nn.Module) -> tuple[Any, Any, Any]:
        nonlocal calls
        calls += 1
        parameters, buffers, state = real_state_identity(candidate)
        if calls == 2:
            state = {**state, "synthetic.extra": torch.tensor(0.0)}
        return parameters, buffers, state

    monkeypatch.setattr(adapter, "_state_identity", mismatched_after_install)
    with pytest.raises(RuntimeError, match="changed checkpoint state"):
        adapter.install_fastf32_tensor_products(model)  # type: ignore[arg-type]

    _assert_same_named_objects(dict(model.named_modules()), modules_before)
    _assert_same_named_objects(dict(model.state_dict(keep_vars=True)), state_before)
    assert not adapter.tensor_products_are_installed(model)


def test_live_graph_rows_are_rebuilt_at_exact_dynamic_extents(
    model: _FakeModel,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Pass changed N/E/P directly, with no capacity rows or topology cache."""
    adapter.install_fastf32_tensor_products(model)  # type: ignore[arg-type]
    module = model.get_submodule(model.segmented_module_names[0])
    launches: list[dict[str, Any]] = []

    def fake_forward(
        pair_weights: torch.Tensor,
        node_features: torch.Tensor,
        edge_features: torch.Tensor,
        sender: torch.Tensor,
        directed_to_pair: torch.Tensor,
        row_ptr: torch.Tensor,
        edge_ids: torch.Tensor,
        descriptor: str,
        channels: int,
    ) -> torch.Tensor:
        launches.append(
            {
                "n": node_features.shape[0],
                "e": edge_features.shape[0],
                "p": pair_weights.shape[0],
                "sender": sender.clone(),
                "directed_to_pair": directed_to_pair.clone(),
                "row_ptr": row_ptr.clone(),
                "edge_ids": edge_ids.clone(),
                "descriptor": descriptor,
                "channels": channels,
            }
        )
        return node_features.new_zeros(node_features.shape)

    def fake_bridge(raw_output: torch.Tensor, *_args: Any) -> torch.Tensor:
        return raw_output

    monkeypatch.setattr(adapter, "fastf32_tensor_product_forward", fake_forward)
    monkeypatch.setattr(
        adapter.FastF32TensorProductGradientBridge,
        "apply",
        staticmethod(fake_bridge),
    )

    for node_count, pair_count in ((3, 2), (5, 4)):
        edge_count = 2 * pair_count
        pair_weights = torch.zeros((pair_count, 7), dtype=torch.float32)
        node_features = torch.zeros((node_count, 9), dtype=torch.float32)
        edge_features = torch.zeros((edge_count, 11), dtype=torch.float32)
        sender = torch.arange(edge_count, dtype=torch.int32).remainder(node_count)
        receiver = torch.arange(
            edge_count - 1,
            -1,
            -1,
            dtype=torch.int32,
        ).remainder(node_count)

        output = module(
            [pair_weights, node_features, edge_features],
            {1: sender},
            {0: node_features},
            {0: receiver},
            _exact_rows=node_count,
        )[0]

        assert output.shape == node_features.shape

    assert [(call["n"], call["e"], call["p"]) for call in launches] == [
        (3, 4, 2),
        (5, 8, 4),
    ]
    for call in launches:
        assert call["directed_to_pair"].shape == (call["e"],)
        torch.testing.assert_close(
            call["directed_to_pair"],
            torch.arange(call["p"], dtype=torch.int32).repeat(2),
        )
        assert call["row_ptr"].shape == (call["n"] + 1,)
        assert int(call["row_ptr"][-1]) == call["e"]
        assert call["edge_ids"].shape == (call["e"],)
        assert call["descriptor"] == "simple_l3_c128"
        assert call["channels"] == 128


def test_sm80_direct_pair_interaction_one_uses_shared_forward(
    model: _FakeModel,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Keep the separately qualified interaction-1 fusion disabled on SM80."""
    adapter.install_fastf32_tensor_products(model)  # type: ignore[arg-type]
    module = model.get_submodule(model.segmented_module_names[1])
    object.__setattr__(module, "_fastf32_direct_pair_features", True)
    object.__setattr__(module, "_fastf32_use_fused_i1_forward", False)
    calls: list[tuple[str, int]] = []

    def shared_forward(
        pair_weights: torch.Tensor,
        node_features: torch.Tensor,
        pair_edge_features: torch.Tensor,
        sender: torch.Tensor,
        directed_to_pair: torch.Tensor,
        row_ptr: torch.Tensor,
        edge_ids: torch.Tensor,
        descriptor: str,
        channels: int,
    ) -> torch.Tensor:
        del pair_weights, pair_edge_features, sender, directed_to_pair, row_ptr, edge_ids
        calls.append((descriptor, channels))
        return node_features.new_zeros((node_features.shape[0], 5))

    class _Bridge:
        @staticmethod
        def apply(raw_output: torch.Tensor, *_args: Any) -> torch.Tensor:
            return raw_output

    def forbidden_fused(*_args: Any, **_kwargs: Any) -> torch.Tensor:
        raise AssertionError("SM80 must not use the separately qualified I1 fusion")

    monkeypatch.setattr(adapter, "is_compiler_visible_tracing", lambda: True)
    monkeypatch.setattr(adapter, "pair_feature_tensor_product_forward", shared_forward)
    monkeypatch.setattr(adapter, "i1_fused_pair_feature_forward", forbidden_fused)
    monkeypatch.setattr(adapter, "PairFeatureTensorProductGradientBridge", _Bridge)

    pair_weights = torch.zeros((2, 4))
    node_features = torch.zeros((3, 2))
    pair_edge_features = torch.zeros((2, 3))
    sender = torch.tensor([0, 1, 1, 2], dtype=torch.int32)
    receiver = torch.tensor([1, 2, 0, 1], dtype=torch.int32)
    output = module(
        [pair_weights, node_features, pair_edge_features],
        {1: sender},
        {0: node_features},
        {0: receiver},
        _fastf32_pair_features=True,
    )[0]

    assert output.shape == (3, 5)
    assert calls == [("mixed_l3_c128", 128)]


def test_direct_pair_interaction_one_keeps_fused_forward_and_splits_backward(
    model: _FakeModel,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Use one I1 forward launch and two strict-FP32 operand-gradient launches."""
    adapter.install_fastf32_tensor_products(model)  # type: ignore[arg-type]
    module = model.get_submodule(model.segmented_module_names[1])
    object.__setattr__(module, "_fastf32_direct_pair_features", True)
    object.__setattr__(module, "_fastf32_use_fused_i1_forward", True)
    calls: list[str] = []

    def fused_forward(
        pair_weights: torch.Tensor,
        node_features: torch.Tensor,
        pair_edge_features: torch.Tensor,
        sender: torch.Tensor,
        directed_to_pair: torch.Tensor,
        row_ptr: torch.Tensor,
        edge_ids: torch.Tensor,
    ) -> torch.Tensor:
        del pair_weights, pair_edge_features, sender, directed_to_pair, row_ptr, edge_ids
        calls.append("fused_forward")
        return node_features.new_zeros((node_features.shape[0], 5))

    def forbidden_forward(*_args: Any, **_kwargs: Any) -> torch.Tensor:
        raise AssertionError("interaction 1 must retain its fused forward")

    pair_weights = torch.zeros((2, 4), requires_grad=True)
    node_features = torch.zeros((3, 2), requires_grad=True)
    pair_edge_features = torch.zeros((2, 3), requires_grad=True)

    def node_edge_vjp(
        grad_output: torch.Tensor,
        saved_pair_weights: torch.Tensor,
        saved_node_features: torch.Tensor,
        saved_pair_edge_features: torch.Tensor,
        sender: torch.Tensor,
        receiver: torch.Tensor,
        descriptor: str,
        channels: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        del grad_output, sender, receiver
        assert saved_pair_weights.data_ptr() == pair_weights.data_ptr()
        assert saved_node_features.data_ptr() == node_features.data_ptr()
        assert saved_pair_edge_features.data_ptr() == pair_edge_features.data_ptr()
        assert not any(
            tensor.requires_grad
            for tensor in (
                saved_pair_weights,
                saved_node_features,
                saved_pair_edge_features,
            )
        )
        assert (descriptor, channels) == ("mixed_l3_c128", 128)
        calls.append("node_edge_vjp")
        return torch.full_like(node_features, 2.0), torch.full_like(
            pair_edge_features,
            3.0,
        )

    def weight_vjp(
        grad_output: torch.Tensor,
        saved_node_features: torch.Tensor,
        saved_pair_edge_features: torch.Tensor,
        sender: torch.Tensor,
        receiver: torch.Tensor,
        descriptor: str,
        channels: int,
    ) -> torch.Tensor:
        del grad_output, sender, receiver
        assert saved_node_features.data_ptr() == node_features.data_ptr()
        assert saved_pair_edge_features.data_ptr() == pair_edge_features.data_ptr()
        assert not saved_node_features.requires_grad
        assert not saved_pair_edge_features.requires_grad
        assert (descriptor, channels) == ("mixed_l3_c128", 128)
        calls.append("weight_vjp")
        return torch.full_like(pair_weights, 1.0)

    monkeypatch.setattr(adapter, "is_compiler_visible_tracing", lambda: True)
    monkeypatch.setattr(adapter, "i1_fused_pair_feature_forward", fused_forward)
    monkeypatch.setattr(adapter, "pair_feature_tensor_product_forward", forbidden_forward)
    monkeypatch.setattr(
        adapter,
        "PairFeatureTensorProductGradientBridge",
        pair_feature_ops.PairFeatureTensorProductGradientBridge,
    )
    monkeypatch.setattr(adapter, "fastf32_tensor_product_forward", forbidden_forward)
    monkeypatch.setattr(pair_feature_ops, "pair_feature_node_edge_vjp", node_edge_vjp)
    monkeypatch.setattr(pair_feature_ops, "pair_feature_weight_vjp", weight_vjp)

    sender = torch.tensor([0, 1, 1, 2], dtype=torch.int32)
    receiver = torch.tensor([1, 2, 0, 1], dtype=torch.int32)
    output = module(
        [pair_weights, node_features, pair_edge_features],
        {1: sender},
        {0: node_features},
        {0: receiver},
        _fastf32_pair_features=True,
    )[0]
    output.sum().backward()

    assert calls == ["fused_forward", "node_edge_vjp", "weight_vjp"]
    torch.testing.assert_close(pair_weights.grad, torch.ones_like(pair_weights))
    torch.testing.assert_close(node_features.grad, torch.full_like(node_features, 2.0))
    torch.testing.assert_close(
        pair_edge_features.grad,
        torch.full_like(pair_edge_features, 3.0),
    )
