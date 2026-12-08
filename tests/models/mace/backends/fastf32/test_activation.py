# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Atomic automatic activation contracts for the complete MACE-MPA FastF32 stack."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace
from typing import Any, Literal

import pytest
import torch
from torch import nn

import nvalchemi_models.models.mace._backends.fastf32.activation as mpa_backend
import nvalchemi_models.models.mace._backends.fastf32.base as base_backend
from nvalchemi_models.models.mace.spec import MACESpec, derive_mace_spec


class _RadialRoot(nn.Module):
    def __init__(
        self,
        layer3: nn.Linear | None = None,
        *,
        output_width: int = 512,
    ) -> None:
        super().__init__()
        self.hs = (10, 64, 64, 64, output_width)
        self.layer3 = nn.Linear(1, 1, bias=False) if layer3 is None else layer3


class _SegmentedRoot(nn.Module):
    def __init__(self, operation: nn.Linear | None = None) -> None:
        super().__init__()
        self.segmented_polynomial = nn.Linear(1, 1, bias=False) if operation is None else operation


class _Interaction(nn.Module):
    def __init__(self, index: int) -> None:
        super().__init__()
        self.linear = nn.Linear(1, 1, bias=False)
        self.linear_up = nn.Linear(1, 1, bias=False)
        self.skip_tp = nn.Linear(1, 1, bias=False)
        self.conv_tp_weights = _RadialRoot(output_width=512 if index == 0 else 1280)
        self.conv_tp = nn.Module()
        self.conv_tp.segmented_polynomial = _SegmentedRoot()


class _Product(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.linear = nn.Linear(1, 1, bias=False)
        self.symmetric_contractions = nn.Linear(1, 1, bias=False)


class _BaseFastF32Model(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.interactions = nn.ModuleList((_Interaction(0), _Interaction(1)))
        self.products = nn.ModuleList((_Product(), _Product()))
        self.inference_mode = "fastf32"
        self.model_dtype = torch.float32
        self.cueq_config = SimpleNamespace(layout_str="ir_mul")
        self.config = SimpleNamespace(
            atomic_numbers=(1, 8),
            hidden_irreps="128x0e + 128x1o",
            num_interactions=2,
            correlation=3,
            num_radial_basis=10,
            radial_mlp_hidden_channels=(64, 64, 64),
            distance_transform="Agnesi",
            dtype="float32",
        )
        object.__setattr__(self, "_fastf32_install_info", object())
        object.__setattr__(self, "_fastf32_indexed_skip_install_info", object())
        object.__setattr__(self, "_fastf32_indexed_skip_install_token", object())
        self.requires_grad_(False)
        self.eval()
        object.__setattr__(self, "_fastf32_mace_spec", derive_mace_spec(self))


def _compatibility(
    model: _BaseFastF32Model,
    *,
    supported: bool = True,
    architecture: Literal["sm80", "sm90"] | None = "sm90",
    reason: str | None = None,
) -> mpa_backend._FastF32MPACompatibility:
    return mpa_backend._FastF32MPACompatibility(
        supported=supported,
        mace_spec=model._fastf32_mace_spec,
        architecture=architecture,
        reason=reason,
    )


def _k8_radial_spec(
    model: _BaseFastF32Model,
    *,
    output_widths: tuple[int, int] = (512, 1280),
) -> MACESpec:
    original = model._fastf32_mace_spec
    assert original.message_passing is not None
    radial_widths = tuple((8, 64, 64, 64, output_width) for output_width in output_widths)
    return replace(
        original,
        num_radial_basis=8,
        distance_transform="None",
        message_passing=replace(
            original.message_passing,
            radial_mlp_widths=radial_widths,
        ),
    )


def _alias_linear(source: nn.Linear) -> nn.Linear:
    replacement = nn.Linear(1, 1, bias=False)
    replacement.weight = source.weight
    replacement.eval()
    return replacement


def _fake_component_api(
    events: list[str],
    *,
    fail_at: str | None = None,
) -> mpa_backend._ComponentAPI:
    def fail(label: str) -> None:
        if fail_at == label:
            raise RuntimeError(f"synthetic {label} failure")

    def install_reciprocal(model: _BaseFastF32Model) -> Any:
        events.append("install_reciprocal")
        for interaction in model.interactions:
            radial = interaction.conv_tp_weights
            interaction.conv_tp_weights = _RadialRoot(
                radial.layer3,
                output_width=radial.hs[-1],
            )
            segmented = interaction.conv_tp.segmented_polynomial
            interaction.conv_tp.segmented_polynomial = _SegmentedRoot(
                segmented.segmented_polynomial
            )
        info = SimpleNamespace(backend="fake_reciprocal")
        object.__setattr__(model, "_fastf32_reciprocal_radial_install_info", info)
        fail("install_reciprocal")
        return info

    def install_pair_vjp(model: _BaseFastF32Model) -> Any:
        events.append("install_pair_vjp")
        for interaction in model.interactions:
            segmented = interaction.conv_tp.segmented_polynomial
            interaction.conv_tp.segmented_polynomial = _SegmentedRoot(
                segmented.segmented_polynomial
            )
        info = SimpleNamespace(backend="fake_pair_vjp")
        object.__setattr__(model, "_fastf32_pair_vjp_install_info", info)
        fail("install_pair_vjp")
        return info

    def install_exact_k64(model: _BaseFastF32Model) -> Any:
        events.append("install_exact_k64")
        for interaction in model.interactions:
            source = interaction.conv_tp_weights.layer3
            interaction.conv_tp_weights.layer3 = _alias_linear(source)
        info = SimpleNamespace(backend="fake_exact_k64")
        object.__setattr__(model, "_fastf32_exact_k64_radial_install_info", info)
        fail("install_exact_k64")
        return info

    def install_tensor_products(model: _BaseFastF32Model) -> Any:
        events.append("install_tensor_products")
        for interaction in model.interactions:
            segmented = interaction.conv_tp.segmented_polynomial
            interaction.conv_tp.segmented_polynomial = _SegmentedRoot(
                segmented.segmented_polynomial
            )
        info = SimpleNamespace(backend="fake_tensor_products")
        object.__setattr__(model, "_fastf32_tensor_product_install_info", info)
        fail("install_tensor_products")
        return info

    def install_reciprocal_features(model: _BaseFastF32Model) -> Any:
        events.append("install_reciprocal_features")
        for interaction in model.interactions:
            object.__setattr__(interaction.conv_tp_weights, "_fastf32_direct_pair_features", True)
            object.__setattr__(
                interaction.conv_tp.segmented_polynomial,
                "_fastf32_direct_pair_features",
                True,
            )
        info = SimpleNamespace(
            backend="fake_reciprocal_features",
            i1_forward_backend="fake_i1_forward",
            pair_feature_weight_vjp_backend="fake_pair_feature_weight_vjp",
            pair_feature_node_edge_vjp_backend="fake_pair_feature_node_edge_vjp",
        )
        object.__setattr__(model, "_fastf32_reciprocal_features_install_info", info)
        fail("install_reciprocal_features")
        return info

    def install_full_radial(model: _BaseFastF32Model) -> Any:
        events.append("install_full_radial")
        for interaction in model.interactions:
            radial = interaction.conv_tp_weights
            replacement = _RadialRoot(
                radial.layer3,
                output_width=radial.hs[-1],
            )
            object.__setattr__(replacement, "_fastf32_direct_pair_features", True)
            interaction.conv_tp_weights = replacement
        info = SimpleNamespace(backend="fake_full_radial")
        object.__setattr__(model, "_fastf32_full_radial_install_info", info)
        fail("install_full_radial")
        return info

    def install_symmetric_contractions(model: _BaseFastF32Model) -> Any:
        events.append("install_symmetric_contractions")
        for product in model.products:
            product.symmetric_contractions = _alias_linear(product.symmetric_contractions)
        info = SimpleNamespace(backend="fake_symmetric_contractions")
        object.__setattr__(
            model,
            "_fastf32_symmetric_contraction_install_info",
            info,
        )
        fail("install_symmetric_contractions")
        return info

    def validate(name: str, attribute: str) -> Any:
        def run(model: _BaseFastF32Model) -> Any:
            events.append(name)
            assert not hasattr(model, mpa_backend._INSTALL_INFO_ATTRIBUTE)
            fail(name)
            return getattr(model, attribute)

        return run

    return mpa_backend._ComponentAPI(
        install_reciprocal=install_reciprocal,
        validate_reciprocal=validate(
            "validate_reciprocal",
            "_fastf32_reciprocal_radial_install_info",
        ),
        install_pair_vjp=install_pair_vjp,
        validate_pair_vjp=validate("validate_pair_vjp", "_fastf32_pair_vjp_install_info"),
        install_exact_k64=install_exact_k64,
        validate_exact_k64=validate(
            "validate_exact_k64",
            "_fastf32_exact_k64_radial_install_info",
        ),
        install_tensor_products=install_tensor_products,
        validate_tensor_products=validate(
            "validate_tensor_products",
            "_fastf32_tensor_product_install_info",
        ),
        install_reciprocal_features=install_reciprocal_features,
        validate_reciprocal_features=validate(
            "validate_reciprocal_features",
            "_fastf32_reciprocal_features_install_info",
        ),
        install_full_radial=install_full_radial,
        validate_full_radial=validate(
            "validate_full_radial",
            "_fastf32_full_radial_install_info",
        ),
        install_symmetric_contractions=install_symmetric_contractions,
        validate_symmetric_contractions=validate(
            "validate_symmetric_contractions",
            "_fastf32_symmetric_contraction_install_info",
        ),
    )


def _fake_sm80_component_api(
    events: list[str],
    *,
    fail_at: str | None = None,
) -> mpa_backend._SM80ComponentAPI:
    """Add the split hidden-radial component to the shared fake components."""
    complete = _fake_component_api(events, fail_at=fail_at)

    def fail(label: str) -> None:
        if fail_at == label:
            raise RuntimeError(f"synthetic {label} failure")

    def install_hidden_radial(model: _BaseFastF32Model) -> Any:
        events.append("install_hidden_radial")
        for interaction in model.interactions:
            radial = interaction.conv_tp_weights
            replacement = _RadialRoot(
                radial.layer3,
                output_width=radial.hs[-1],
            )
            object.__setattr__(replacement, "_fastf32_direct_pair_features", True)
            interaction.conv_tp_weights = replacement
        info = SimpleNamespace(backend="fake_hidden_radial")
        object.__setattr__(model, "_fastf32_hidden_radial_install_info", info)
        fail("install_hidden_radial")
        return info

    def validate_hidden_radial(model: _BaseFastF32Model) -> Any:
        events.append("validate_hidden_radial")
        assert not hasattr(model, mpa_backend._INSTALL_INFO_ATTRIBUTE)
        fail("validate_hidden_radial")
        return model._fastf32_hidden_radial_install_info

    return mpa_backend._SM80ComponentAPI(
        install_reciprocal=complete.install_reciprocal,
        validate_reciprocal=complete.validate_reciprocal,
        install_pair_vjp=complete.install_pair_vjp,
        validate_pair_vjp=complete.validate_pair_vjp,
        install_exact_k64=complete.install_exact_k64,
        validate_exact_k64=complete.validate_exact_k64,
        install_tensor_products=complete.install_tensor_products,
        validate_tensor_products=complete.validate_tensor_products,
        install_reciprocal_features=complete.install_reciprocal_features,
        validate_reciprocal_features=complete.validate_reciprocal_features,
        install_hidden_radial=install_hidden_radial,
        validate_hidden_radial=validate_hidden_radial,
    )


def _named_identities(model: nn.Module) -> tuple[dict[str, nn.Module], dict[str, torch.Tensor]]:
    return dict(model.named_modules()), dict(model.state_dict(keep_vars=True))


def _assert_same_identities(actual: dict[str, Any], expected: dict[str, Any]) -> None:
    assert actual.keys() == expected.keys()
    assert all(actual[name] is value for name, value in expected.items())


def test_native_mace_has_no_unreachable_plain_fastf32_installer() -> None:
    assert not hasattr(mpa_backend, "_install_fastf32_plain_if_compatible")


def test_base_validation_rejects_orphaned_aggregate_marker(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An orphaned complete marker must not allow a second component install."""
    from nvalchemi_models.models.mace import model as model_module

    model = _BaseFastF32Model()
    object.__setattr__(model, mpa_backend._INSTALL_INFO_ATTRIBUTE, object())
    monkeypatch.setattr(model_module, "MACEModel", _BaseFastF32Model)
    monkeypatch.setattr(
        _BaseFastF32Model,
        "device",
        property(lambda _model: torch.device("cuda")),
        raising=False,
    )
    monkeypatch.setattr(base_backend, "fastf32_runtime_info", lambda _model: object())

    with pytest.raises(RuntimeError, match="already partially or completely installed"):
        mpa_backend._validate_base_fastf32(model)  # type: ignore[arg-type]


def test_cheap_unsupported_preflight_is_pure_and_skips_full_checks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = _BaseFastF32Model()
    object.__setattr__(
        model,
        "_fastf32_mace_spec",
        replace(model._fastf32_mace_spec, distance_transform="None"),
    )
    modules_before, state_before = _named_identities(model)
    attributes_before = dict(vars(model))
    monkeypatch.setattr(mpa_backend, "_validate_base_fastf32", lambda _model: None)
    monkeypatch.setattr(mpa_backend, "_device_capability", lambda _model: (9, 0))

    def full_check_must_not_run(_model: nn.Module, _spec: MACESpec) -> str | None:
        raise AssertionError("full MPA imports/checks must be skipped")

    monkeypatch.setattr(mpa_backend, "_full_compatibility_reason", full_check_must_not_run)

    result = mpa_backend._preflight_fastf32_mpa(model)  # type: ignore[arg-type]

    assert not result.supported
    assert "distance_transform" in (result.reason or "")
    _assert_same_identities(dict(model.named_modules()), modules_before)
    _assert_same_identities(dict(model.state_dict(keep_vars=True)), state_before)
    assert vars(model).keys() == attributes_before.keys()
    assert all(vars(model)[name] is value for name, value in attributes_before.items())


def test_sm86_preflight_fails_closed_without_running_architecture_checks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Nearby CUDA capabilities must not inherit an SM80 or SM90 stack."""
    model = _BaseFastF32Model()
    monkeypatch.setattr(mpa_backend, "_validate_base_fastf32", lambda _model: None)
    monkeypatch.setattr(mpa_backend, "_device_capability", lambda _model: (8, 6))

    def architecture_check_must_not_run(_model: nn.Module, _spec: MACESpec) -> None:
        raise AssertionError("an unsupported CUDA capability must fail before full checks")

    monkeypatch.setattr(
        mpa_backend,
        "_sm80_compatibility_reason",
        architecture_check_must_not_run,
    )
    monkeypatch.setattr(
        mpa_backend,
        "_full_compatibility_reason",
        architecture_check_must_not_run,
    )

    result = mpa_backend._preflight_fastf32_mpa(model)  # type: ignore[arg-type]

    assert not result.supported
    assert result.architecture is None
    assert result.mace_spec is model._fastf32_mace_spec
    assert "exact SM80 or SM90" in (result.reason or "")


@pytest.mark.parametrize(
    ("capability", "expected_architecture"),
    [((8, 0), "sm80"), ((9, 0), "sm90"), ((8, 6), None)],
)
def test_preflight_queries_one_exact_capability_and_runs_only_its_checks(
    monkeypatch: pytest.MonkeyPatch,
    capability: tuple[int, int],
    expected_architecture: str | None,
) -> None:
    model = _BaseFastF32Model()
    calls = []

    def query(_model):
        calls.append("query")
        return capability

    def check_sm80(_model, _mace_spec):
        calls.append("sm80")

    def check_sm90(_model, _mace_spec):
        calls.append("sm90")

    monkeypatch.setattr(mpa_backend, "_validate_base_fastf32", lambda _model: None)
    monkeypatch.setattr(mpa_backend, "_device_capability", query)
    monkeypatch.setattr(mpa_backend, "_sm80_compatibility_reason", check_sm80)
    monkeypatch.setattr(mpa_backend, "_full_compatibility_reason", check_sm90)

    result = mpa_backend._preflight_fastf32_mpa(model)

    assert result.architecture == expected_architecture
    assert result.supported is (expected_architecture is not None)
    assert calls == ["query", *([expected_architecture] if expected_architecture else [])]


def test_preflight_rejects_equal_but_stale_mace_spec(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Spec equality cannot substitute for the one pre-install object identity."""
    model = _BaseFastF32Model()
    installed_spec = model._fastf32_mace_spec
    stale_spec = replace(installed_spec)
    assert stale_spec == installed_spec
    assert stale_spec is not installed_spec
    monkeypatch.setattr(mpa_backend, "_validate_base_fastf32", lambda _model: None)

    with pytest.raises(RuntimeError, match="pre-install MACESpec"):
        mpa_backend._preflight_fastf32_mpa(  # type: ignore[arg-type]
            model,
            stale_spec,
        )


def test_install_rejects_equal_but_stale_mace_spec() -> None:
    """Installation must consume the exact spec attached by the base backend."""
    model = _BaseFastF32Model()
    installed_spec = model._fastf32_mace_spec
    stale_spec = replace(installed_spec)
    assert stale_spec == installed_spec
    assert stale_spec is not installed_spec

    with pytest.raises(RuntimeError, match="stale MACESpec"):
        mpa_backend._install_fastf32_mpa_if_compatible(  # type: ignore[arg-type]
            model,
            mace_spec=stale_spec,
        )


def test_install_rejects_preflight_returning_another_equal_spec(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The aggregate marker cannot silently switch specs after base install."""
    model = _BaseFastF32Model()
    installed_spec = model._fastf32_mace_spec
    stale_spec = replace(installed_spec)
    monkeypatch.setattr(
        mpa_backend,
        "_preflight_fastf32_mpa",
        lambda _model: mpa_backend._FastF32MPACompatibility(
            supported=True,
            mace_spec=stale_spec,
            architecture="sm90",
        ),
    )

    with pytest.raises(RuntimeError, match="returned another MACESpec"):
        mpa_backend._install_fastf32_mpa_if_compatible(  # type: ignore[arg-type]
            model,
            mace_spec=installed_spec,
        )


def test_only_explicit_compatibility_exceptions_become_unsupported() -> None:
    class _ExpectedMismatch(RuntimeError):
        pass

    def expected() -> None:
        raise _ExpectedMismatch("known mismatch")

    def unexpected() -> None:
        raise RuntimeError("implementation bug")

    assert "known mismatch" in (
        mpa_backend._expected_unsupported_reason("component", expected, _ExpectedMismatch) or ""
    )
    with pytest.raises(RuntimeError, match="implementation bug"):
        mpa_backend._expected_unsupported_reason("component", unexpected, _ExpectedMismatch)


def test_sm80_preflight_selects_architecture(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Inspect the split SM80 radial stack but skip the SM90 full chain."""
    model = _BaseFastF32Model()
    events: list[str] = []
    monkeypatch.setattr(mpa_backend, "_validate_base_fastf32", lambda _model: None)
    monkeypatch.setattr(mpa_backend, "_device_capability", lambda _model: (8, 0))

    def tensor_product_check(_model: nn.Module, _spec: MACESpec) -> None:
        events.append("tensor_product")

    def exact_k64_check(_model: nn.Module, _spec: MACESpec) -> None:
        events.append("exact_k64")

    from nvalchemi_models.models.mace._backends.fastf32.radial.hidden_chain import (
        adapter as fastf32_hidden_radial,
    )

    def hidden_radial_check(name: str, _source: nn.Module, _width: int) -> None:
        events.append(f"hidden_radial:{name}")

    def composable_check_must_not_run(
        _name: str,
        _source: nn.Module,
        _width: int,
    ) -> None:
        raise AssertionError("preflight must inspect the native radial source")

    def complete_check_must_not_run(_model: nn.Module, _spec: MACESpec) -> None:
        raise AssertionError("SM80 must not inspect the SM90-only complete stack")

    monkeypatch.setattr(
        mpa_backend,
        "_tensor_product_compatibility_reason",
        tensor_product_check,
    )
    monkeypatch.setattr(
        mpa_backend,
        "_exact_k64_compatibility_reason",
        exact_k64_check,
    )
    monkeypatch.setattr(
        fastf32_hidden_radial,
        "_validate_native_hidden_layers",
        hidden_radial_check,
    )
    monkeypatch.setattr(
        fastf32_hidden_radial,
        "_validate_hidden_layers",
        composable_check_must_not_run,
    )
    monkeypatch.setattr(mpa_backend, "_full_compatibility_reason", complete_check_must_not_run)

    result = mpa_backend._preflight_fastf32_mpa(model)  # type: ignore[arg-type]

    assert result.supported
    assert result.reason is None
    assert result.architecture == "sm80"
    assert result.mace_spec is model._fastf32_mace_spec
    assert events == [
        "tensor_product",
        "hidden_radial:interactions.0.conv_tp_weights",
        "hidden_radial:interactions.1.conv_tp_weights",
        "exact_k64",
    ]


def test_sm90_preflight_selects_architecture(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Keep the qualified H100 C0+ stack unchanged."""
    model = _BaseFastF32Model()
    events: list[str] = []
    monkeypatch.setattr(mpa_backend, "_validate_base_fastf32", lambda _model: None)
    monkeypatch.setattr(mpa_backend, "_device_capability", lambda _model: (9, 0))

    def tensor_product_check(_model: nn.Module, _spec: MACESpec) -> None:
        events.append("tensor_product")

    def exact_k64_check(_model: nn.Module, _spec: MACESpec) -> None:
        events.append("exact_k64")

    def symmetric_check(_model: nn.Module, _spec: MACESpec) -> None:
        events.append("symmetric")

    from nvalchemi_models.models.mace._backends.fastf32.radial.full_chain import (
        adapter as fastf32_full_radial,
    )

    def full_radial_check(
        name: str,
        _source: nn.Module,
        _widths: tuple[int, ...],
    ) -> None:
        events.append(f"full_radial:{name}")

    def composable_check_must_not_run(
        _name: str,
        _source: nn.Module,
        _widths: tuple[int, ...],
    ) -> None:
        raise AssertionError("preflight must inspect the native radial source")

    monkeypatch.setattr(
        mpa_backend,
        "_tensor_product_compatibility_reason",
        tensor_product_check,
    )
    monkeypatch.setattr(
        mpa_backend,
        "_exact_k64_compatibility_reason",
        exact_k64_check,
    )
    monkeypatch.setattr(
        mpa_backend,
        "_symmetric_contraction_compatibility_reason",
        symmetric_check,
    )
    monkeypatch.setattr(
        fastf32_full_radial,
        "_validate_native_hidden_mlp",
        full_radial_check,
    )
    monkeypatch.setattr(
        fastf32_full_radial,
        "_validate_plain_hidden_mlp",
        composable_check_must_not_run,
    )

    result = mpa_backend._preflight_fastf32_mpa(model)  # type: ignore[arg-type]

    assert result.supported
    assert result.reason is None
    assert result.architecture == "sm90"
    assert result.mace_spec is model._fastf32_mace_spec
    assert events == [
        "tensor_product",
        "full_radial:interactions.0.conv_tp_weights",
        "full_radial:interactions.1.conv_tp_weights",
        "exact_k64",
        "symmetric",
    ]


@pytest.mark.parametrize(
    "output_widths",
    ((512, 1280), (384, 384)),
    ids=("c128", "small-c96"),
)
def test_full_radial_preflight_passes_exact_mace_width_descriptors(
    monkeypatch: pytest.MonkeyPatch,
    output_widths: tuple[int, int],
) -> None:
    from nvalchemi_models.models.mace._backends.fastf32.radial.full_chain import (
        adapter as full_radial,
    )

    model = _BaseFastF32Model()
    mace_spec = _k8_radial_spec(model, output_widths=output_widths)
    calls: list[tuple[str, tuple[int, ...]]] = []

    def validate(name: str, _source: nn.Module, widths: tuple[int, ...]) -> None:
        calls.append((name, widths))

    monkeypatch.setattr(full_radial, "_validate_native_hidden_mlp", validate)

    assert mpa_backend._full_radial_compatibility_reason(model, mace_spec) is None
    assert calls == list(
        zip(
            mace_spec.radial_mlp_module_names,
            mace_spec.radial_mlp_widths,
            strict=True,
        )
    )


@pytest.mark.parametrize(
    "output_widths",
    ((512, 1280), (384, 384)),
    ids=("c128", "small-c96"),
)
def test_symmetric_preflight_reuses_shared_product_targets(
    monkeypatch: pytest.MonkeyPatch,
    output_widths: tuple[int, int],
) -> None:
    from nvalchemi_models.models.mace._backends.fastf32.symmetric_contraction import (
        adapter as symmetric,
    )

    model = _BaseFastF32Model()
    mace_spec = _k8_radial_spec(model, output_widths=output_widths)
    named = dict(model.named_modules())
    calls: list[tuple[str, nn.Module, int]] = []

    def validate(name: str, source: nn.Module, layer: int) -> None:
        calls.append((name, source, layer))

    monkeypatch.setattr(symmetric, "_validate_source", validate)

    assert mpa_backend._symmetric_contraction_compatibility_reason(model, mace_spec) is None
    assert calls == [
        (name, named[name], layer)
        for layer, name in enumerate(mace_spec.symmetric_contraction_module_names)
    ]


def test_sm90_component_api_includes_symmetric_contractions() -> None:
    api = mpa_backend._component_api()

    assert callable(api.install_symmetric_contractions)
    assert callable(api.validate_symmetric_contractions)


@pytest.mark.parametrize(
    ("output_widths", "descriptors"),
    (
        ((384, 384), ("simple_l3_c96", "simple_l3_c96")),
        ((512, 1280), ("simple_l3_c128", "mixed_l3_c128")),
    ),
    ids=("small-c96", "c128"),
)
def test_tensor_product_preflight_derives_supported_descriptors_structurally(
    monkeypatch: pytest.MonkeyPatch,
    output_widths: tuple[int, int],
    descriptors: tuple[str, str],
) -> None:
    from nvalchemi_models.models.mace._kernels.reciprocal_pairs.pair_vjp import (
        specs as pair_specs,
    )

    model = _BaseFastF32Model()
    mace_spec = _k8_radial_spec(model, output_widths=output_widths)
    named = dict(model.named_modules())
    descriptor_by_source = {
        id(named[name].segmented_polynomial): pair_specs.DESCRIPTOR_SPECS[descriptor]
        for name, descriptor in zip(
            mace_spec.tensor_product_module_names,
            descriptors,
            strict=True,
        )
    }
    calls: list[tuple[int | None, str | None, int | None]] = []

    def derive(
        source: nn.Module,
        layer: int | None = None,
        *,
        descriptor: str | None = None,
        channels: int | None = None,
    ) -> Any:
        calls.append((layer, descriptor, channels))
        return descriptor_by_source[id(source)]

    monkeypatch.setattr(mpa_backend, "_reciprocal_compatibility_reason", lambda *_: None)
    monkeypatch.setattr(pair_specs, "derive_and_validate_spec", derive)

    assert (
        mpa_backend._tensor_product_compatibility_reason(  # type: ignore[arg-type]
            model,
            mace_spec,
        )
        is None
    )
    assert calls == [
        (None, descriptors[0], None),
        (None, descriptors[1], None),
    ]


@pytest.mark.parametrize(
    ("output_widths", "descriptors", "expected"),
    (
        (
            (384, 384),
            ("simple_l3_c128", "mixed_l3_c128"),
            "expected simple_l3_c96, got simple_l3_c128",
        ),
        (
            (512, 1280),
            ("mixed_l3_c128", "simple_l3_c128"),
            "expected simple_l3_c128, got mixed_l3_c128",
        ),
    ),
    ids=("small-with-c128", "crossed-c128"),
)
def test_tensor_product_preflight_rejects_crossed_descriptor_profiles(
    monkeypatch: pytest.MonkeyPatch,
    output_widths: tuple[int, int],
    descriptors: tuple[str, str],
    expected: str,
) -> None:
    from nvalchemi_models.models.mace._kernels.reciprocal_pairs.pair_vjp import (
        specs as pair_specs,
    )

    model = _BaseFastF32Model()
    mace_spec = _k8_radial_spec(model, output_widths=output_widths)
    named = dict(model.named_modules())
    descriptor_by_source = {
        id(named[name].segmented_polynomial): pair_specs.DESCRIPTOR_SPECS[descriptor]
        for name, descriptor in zip(
            mace_spec.tensor_product_module_names,
            descriptors,
            strict=True,
        )
    }
    monkeypatch.setattr(mpa_backend, "_reciprocal_compatibility_reason", lambda *_: None)

    def derive(source: nn.Module, *, descriptor: str) -> Any:
        actual = descriptor_by_source[id(source)]
        if actual.descriptor != descriptor:
            raise pair_specs._UnsupportedPairVJPDescriptor(
                f"expected {descriptor}, got {actual.descriptor}"
            )
        return actual

    monkeypatch.setattr(
        pair_specs,
        "derive_and_validate_spec",
        derive,
    )

    reason = mpa_backend._tensor_product_compatibility_reason(  # type: ignore[arg-type]
        model,
        mace_spec,
    )

    assert expected in (reason or "")


def test_tensor_product_preflight_rejects_unsupported_radial_profile(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = _BaseFastF32Model()
    unsupported_spec = _k8_radial_spec(model, output_widths=(640, 640))
    monkeypatch.setattr(mpa_backend, "_reciprocal_compatibility_reason", lambda *_: None)

    assert "unsupported tensor-product radial output widths" in (
        mpa_backend._tensor_product_compatibility_reason(  # type: ignore[arg-type]
            model,
            unsupported_spec,
        )
        or ""
    )


def test_unsupported_model_retains_exact_base_fastf32(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = _BaseFastF32Model()
    modules_before, state_before = _named_identities(model)
    base_attributes = {name: getattr(model, name) for name in mpa_backend._BASE_INFO_ATTRIBUTES}
    monkeypatch.setattr(
        mpa_backend,
        "_preflight_fastf32_mpa",
        lambda _model: _compatibility(
            model,
            supported=False,
            architecture="sm90",
            reason="unsupported test model",
        ),
    )

    def components_must_not_import() -> mpa_backend._ComponentAPI:
        raise AssertionError("unsupported models must not import MPA FastF32 components")

    monkeypatch.setattr(mpa_backend, "_component_api", components_must_not_import)

    assert mpa_backend._install_fastf32_mpa_if_compatible(model) is None  # type: ignore[arg-type]
    _assert_same_identities(dict(model.named_modules()), modules_before)
    _assert_same_identities(dict(model.state_dict(keep_vars=True)), state_before)
    assert all(getattr(model, name) is value for name, value in base_attributes.items())
    assert not mpa_backend._fastf32_mpa_is_installed(model)


def test_complete_activation_sets_marker_only_after_all_validators(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = _BaseFastF32Model()
    parameters_before = dict(model.named_parameters())
    state_before = dict(model.state_dict(keep_vars=True))
    base_attributes = {name: getattr(model, name) for name in mpa_backend._BASE_INFO_ATTRIBUTES}
    events: list[str] = []
    monkeypatch.setattr(
        mpa_backend,
        "_preflight_fastf32_mpa",
        lambda _model: _compatibility(model),
    )
    monkeypatch.setattr(mpa_backend, "_component_api", lambda: _fake_component_api(events))

    info = mpa_backend._install_fastf32_mpa_if_compatible(  # type: ignore[arg-type]
        model,
        mace_spec=model._fastf32_mace_spec,
    )

    assert info is model._fastf32_mpa_install_info
    assert info.backend == "mace_mpa_fastf32"
    assert info.architecture == "sm90"
    assert info.mace_spec is model._fastf32_mace_spec
    assert info.tensor_product_backend == "fake_tensor_products"
    assert info.reciprocal_features_backend == "fake_reciprocal_features"
    assert info.full_radial_backend == "fake_full_radial"
    assert info.hidden_radial_backend is None
    assert info.symmetric_contraction_backend == "fake_symmetric_contractions"
    assert info.i1_forward_backend == "fake_i1_forward"
    assert info.pair_feature_weight_vjp_backend == "fake_pair_feature_weight_vjp"
    assert info.pair_feature_node_edge_vjp_backend == "fake_pair_feature_node_edge_vjp"
    assert mpa_backend._fastf32_mpa_is_installed(model)
    assert not hasattr(model, "_fastf32_hidden_radial_install_info")
    assert events == [
        "install_reciprocal",
        "install_pair_vjp",
        "install_exact_k64",
        "install_tensor_products",
        "install_reciprocal_features",
        "install_full_radial",
        "install_symmetric_contractions",
        "validate_reciprocal",
        "validate_pair_vjp",
        "validate_exact_k64",
        "validate_tensor_products",
        "validate_reciprocal_features",
        "validate_full_radial",
        "validate_symmetric_contractions",
    ]
    _assert_same_identities(dict(model.named_parameters()), parameters_before)
    _assert_same_identities(dict(model.state_dict(keep_vars=True)), state_before)
    assert all(getattr(model, name) is value for name, value in base_attributes.items())
    assert not any("snapshot" in name or "archive" in name for name in vars(model))


def test_sm80_architecture_installs_complete_split_radial_stack(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Install C0-C4, direct pair features, and the split SM80 radial chain."""
    model = _BaseFastF32Model()
    parameters_before = dict(model.named_parameters())
    state_before = dict(model.state_dict(keep_vars=True))
    base_attributes = {name: getattr(model, name) for name in mpa_backend._BASE_INFO_ATTRIBUTES}
    events: list[str] = []
    sm80_api = _fake_sm80_component_api(events)
    monkeypatch.setattr(
        mpa_backend,
        "_preflight_fastf32_mpa",
        lambda _model: _compatibility(model, architecture="sm80"),
    )
    monkeypatch.setattr(
        mpa_backend,
        "_sm80_component_api",
        lambda: sm80_api,
    )

    def complete_api_must_not_import() -> mpa_backend._ComponentAPI:
        raise AssertionError("SM80 must not import the complete SM90 component API")

    monkeypatch.setattr(mpa_backend, "_component_api", complete_api_must_not_import)

    info = mpa_backend._install_fastf32_mpa_if_compatible(  # type: ignore[arg-type]
        model,
        mace_spec=model._fastf32_mace_spec,
    )

    assert info is model._fastf32_mpa_install_info
    assert info.backend == "mace_mpa_fastf32"
    assert info.architecture == "sm80"
    assert info.mace_spec is model._fastf32_mace_spec
    assert info.tensor_product_backend == "fake_tensor_products"
    assert info.reciprocal_features_backend == "fake_reciprocal_features"
    assert info.full_radial_backend is None
    assert info.hidden_radial_backend == "fake_hidden_radial"
    assert info.symmetric_contraction_backend is None
    assert events == [
        "install_reciprocal",
        "install_pair_vjp",
        "install_exact_k64",
        "install_tensor_products",
        "install_reciprocal_features",
        "install_hidden_radial",
        "validate_reciprocal",
        "validate_pair_vjp",
        "validate_exact_k64",
        "validate_tensor_products",
        "validate_reciprocal_features",
        "validate_hidden_radial",
    ]
    assert hasattr(model, "_fastf32_exact_k64_radial_install_info")
    assert hasattr(model, "_fastf32_reciprocal_features_install_info")
    assert hasattr(model, "_fastf32_hidden_radial_install_info")
    assert not hasattr(model, "_fastf32_full_radial_install_info")
    assert not hasattr(model, "_fastf32_symmetric_contraction_install_info")
    assert mpa_backend._fastf32_mpa_is_installed(model)
    _assert_same_identities(dict(model.named_parameters()), parameters_before)
    _assert_same_identities(dict(model.state_dict(keep_vars=True)), state_before)
    assert all(getattr(model, name) is value for name, value in base_attributes.items())


@pytest.mark.parametrize(
    "fail_at",
    (
        "install_reciprocal",
        "install_pair_vjp",
        "install_exact_k64",
        "install_tensor_products",
        "install_reciprocal_features",
        "install_hidden_radial",
        "validate_reciprocal",
        "validate_pair_vjp",
        "validate_exact_k64",
        "validate_tensor_products",
        "validate_reciprocal_features",
        "validate_hidden_radial",
    ),
)
def test_sm80_complete_failure_restores_exact_base_and_reraises(
    monkeypatch: pytest.MonkeyPatch,
    fail_at: str,
) -> None:
    """Roll back every failing boundary in the A100 transaction."""
    model = _BaseFastF32Model()
    modules_before, state_before = _named_identities(model)
    attributes_before = {
        name: getattr(model, name, mpa_backend._MISSING)
        for name in (
            *mpa_backend._BASE_INFO_ATTRIBUTES,
            *mpa_backend._COMPONENT_INFO_ATTRIBUTES,
            mpa_backend._INSTALL_INFO_ATTRIBUTE,
        )
    }
    monkeypatch.setattr(
        mpa_backend,
        "_preflight_fastf32_mpa",
        lambda _model: _compatibility(model, architecture="sm80"),
    )
    monkeypatch.setattr(
        mpa_backend,
        "_sm80_component_api",
        lambda: _fake_sm80_component_api([], fail_at=fail_at),
    )

    with pytest.raises(RuntimeError, match=rf"synthetic {fail_at} failure"):
        mpa_backend._install_fastf32_mpa_if_compatible(model)  # type: ignore[arg-type]

    _assert_same_identities(dict(model.named_modules()), modules_before)
    _assert_same_identities(dict(model.state_dict(keep_vars=True)), state_before)
    for name, previous in attributes_before.items():
        assert getattr(model, name, mpa_backend._MISSING) is previous


@pytest.mark.parametrize(
    "fail_at",
    (
        "install_reciprocal",
        "install_pair_vjp",
        "install_exact_k64",
        "install_tensor_products",
        "install_reciprocal_features",
        "install_full_radial",
        "install_symmetric_contractions",
        "validate_reciprocal",
        "validate_pair_vjp",
        "validate_exact_k64",
        "validate_tensor_products",
        "validate_reciprocal_features",
        "validate_full_radial",
        "validate_symmetric_contractions",
    ),
)
def test_positive_preflight_failure_restores_exact_base_and_reraises(
    monkeypatch: pytest.MonkeyPatch,
    fail_at: str,
) -> None:
    model = _BaseFastF32Model()
    modules_before, state_before = _named_identities(model)
    attributes_before = {
        name: getattr(model, name, mpa_backend._MISSING)
        for name in (
            *mpa_backend._BASE_INFO_ATTRIBUTES,
            *mpa_backend._COMPONENT_INFO_ATTRIBUTES,
            mpa_backend._INSTALL_INFO_ATTRIBUTE,
        )
    }
    mode_before = model.inference_mode
    events: list[str] = []
    monkeypatch.setattr(
        mpa_backend,
        "_preflight_fastf32_mpa",
        lambda _model: _compatibility(model),
    )
    monkeypatch.setattr(
        mpa_backend,
        "_component_api",
        lambda: _fake_component_api(events, fail_at=fail_at),
    )

    with pytest.raises(RuntimeError, match=rf"synthetic {fail_at} failure"):
        mpa_backend._install_fastf32_mpa_if_compatible(model)  # type: ignore[arg-type]

    _assert_same_identities(dict(model.named_modules()), modules_before)
    _assert_same_identities(dict(model.state_dict(keep_vars=True)), state_before)
    assert model.inference_mode == mode_before
    for name, previous in attributes_before.items():
        assert getattr(model, name, mpa_backend._MISSING) is previous
    assert not mpa_backend._fastf32_mpa_is_installed(model)


def test_cancellation_between_components_restores_exact_base(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Do not strand a half-installed model when installation is interrupted."""
    model = _BaseFastF32Model()
    modules_before, state_before = _named_identities(model)
    api = _fake_component_api([])

    def interrupted_pair_install(candidate: _BaseFastF32Model) -> Any:
        api.install_pair_vjp(candidate)
        raise KeyboardInterrupt

    monkeypatch.setattr(
        mpa_backend,
        "_preflight_fastf32_mpa",
        lambda _model: _compatibility(model),
    )
    monkeypatch.setattr(
        mpa_backend,
        "_component_api",
        lambda: replace(api, install_pair_vjp=interrupted_pair_install),
    )

    with pytest.raises(KeyboardInterrupt):
        mpa_backend._install_fastf32_mpa_if_compatible(model)  # type: ignore[arg-type]

    _assert_same_identities(dict(model.named_modules()), modules_before)
    _assert_same_identities(dict(model.state_dict(keep_vars=True)), state_before)
    assert not mpa_backend._fastf32_mpa_is_installed(model)


def test_cancellation_during_reciprocal_feature_install_restores_exact_base(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Do not strand the live MPA model after partial feature attachment."""
    model = _BaseFastF32Model()
    modules_before, state_before = _named_identities(model)
    api = _fake_component_api([])

    def interrupted_feature_install(candidate: _BaseFastF32Model) -> Any:
        api.install_reciprocal_features(candidate)
        raise KeyboardInterrupt

    monkeypatch.setattr(mpa_backend, "_preflight_fastf32_mpa", lambda _model: _compatibility(model))
    monkeypatch.setattr(
        mpa_backend,
        "_component_api",
        lambda: replace(api, install_reciprocal_features=interrupted_feature_install),
    )

    with pytest.raises(KeyboardInterrupt):
        mpa_backend._install_fastf32_mpa_if_compatible(model)  # type: ignore[arg-type]

    _assert_same_identities(dict(model.named_modules()), modules_before)
    _assert_same_identities(dict(model.state_dict(keep_vars=True)), state_before)
    assert all(not hasattr(model, attr) for attr in mpa_backend._COMPONENT_INFO_ATTRIBUTES)
    assert not mpa_backend._fastf32_mpa_is_installed(model)


def test_cancellation_during_full_radial_install_restores_exact_base(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Roll back earlier components when full-radial preparation is interrupted."""
    model = _BaseFastF32Model()
    modules_before, state_before = _named_identities(model)
    attributes_before = {
        name: getattr(model, name, mpa_backend._MISSING)
        for name in (
            *mpa_backend._BASE_INFO_ATTRIBUTES,
            *mpa_backend._COMPONENT_INFO_ATTRIBUTES,
            mpa_backend._INSTALL_INFO_ATTRIBUTE,
        )
    }
    api = _fake_component_api([])

    def interrupted_full_radial_install(candidate: _BaseFastF32Model) -> Any:
        api.install_full_radial(candidate)
        raise KeyboardInterrupt

    monkeypatch.setattr(
        mpa_backend,
        "_preflight_fastf32_mpa",
        lambda _model: _compatibility(model),
    )
    monkeypatch.setattr(
        mpa_backend,
        "_component_api",
        lambda: replace(api, install_full_radial=interrupted_full_radial_install),
    )

    with pytest.raises(KeyboardInterrupt):
        mpa_backend._install_fastf32_mpa_if_compatible(model)  # type: ignore[arg-type]

    _assert_same_identities(dict(model.named_modules()), modules_before)
    _assert_same_identities(dict(model.state_dict(keep_vars=True)), state_before)
    for name, previous in attributes_before.items():
        assert getattr(model, name, mpa_backend._MISSING) is previous
    assert not mpa_backend._fastf32_mpa_is_installed(model)


def test_cancellation_during_symmetric_install_restores_exact_base(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Roll back every SM90 root when the final cached component is interrupted."""
    model = _BaseFastF32Model()
    modules_before, state_before = _named_identities(model)
    attributes_before = {
        name: getattr(model, name, mpa_backend._MISSING)
        for name in (
            *mpa_backend._BASE_INFO_ATTRIBUTES,
            *mpa_backend._COMPONENT_INFO_ATTRIBUTES,
            mpa_backend._INSTALL_INFO_ATTRIBUTE,
        )
    }
    api = _fake_component_api([])

    def interrupted_symmetric_install(candidate: _BaseFastF32Model) -> Any:
        api.install_symmetric_contractions(candidate)
        raise KeyboardInterrupt

    monkeypatch.setattr(
        mpa_backend,
        "_preflight_fastf32_mpa",
        lambda _model: _compatibility(model),
    )
    monkeypatch.setattr(
        mpa_backend,
        "_component_api",
        lambda: replace(
            api,
            install_symmetric_contractions=interrupted_symmetric_install,
        ),
    )

    with pytest.raises(KeyboardInterrupt):
        mpa_backend._install_fastf32_mpa_if_compatible(model)  # type: ignore[arg-type]

    _assert_same_identities(dict(model.named_modules()), modules_before)
    _assert_same_identities(dict(model.state_dict(keep_vars=True)), state_before)
    for name, previous in attributes_before.items():
        assert getattr(model, name, mpa_backend._MISSING) is previous
    assert not mpa_backend._fastf32_mpa_is_installed(model)


def test_cancellation_during_sm80_hidden_radial_install_restores_exact_base(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Roll back the complete SM80 transaction when its final install is interrupted."""
    model = _BaseFastF32Model()
    modules_before, state_before = _named_identities(model)
    attributes_before = {
        name: getattr(model, name, mpa_backend._MISSING)
        for name in (
            *mpa_backend._BASE_INFO_ATTRIBUTES,
            *mpa_backend._COMPONENT_INFO_ATTRIBUTES,
            mpa_backend._INSTALL_INFO_ATTRIBUTE,
        )
    }
    api = _fake_sm80_component_api([])

    def interrupted_hidden_radial_install(candidate: _BaseFastF32Model) -> Any:
        api.install_hidden_radial(candidate)
        raise KeyboardInterrupt

    monkeypatch.setattr(
        mpa_backend,
        "_preflight_fastf32_mpa",
        lambda _model: _compatibility(model, architecture="sm80"),
    )
    monkeypatch.setattr(
        mpa_backend,
        "_sm80_component_api",
        lambda: replace(api, install_hidden_radial=interrupted_hidden_radial_install),
    )

    with pytest.raises(KeyboardInterrupt):
        mpa_backend._install_fastf32_mpa_if_compatible(model)  # type: ignore[arg-type]

    _assert_same_identities(dict(model.named_modules()), modules_before)
    _assert_same_identities(dict(model.state_dict(keep_vars=True)), state_before)
    for name, previous in attributes_before.items():
        assert getattr(model, name, mpa_backend._MISSING) is previous
    assert not mpa_backend._fastf32_mpa_is_installed(model)
