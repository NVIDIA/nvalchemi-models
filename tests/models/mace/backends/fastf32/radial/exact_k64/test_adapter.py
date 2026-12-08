# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU structural contracts for the descriptor-driven exact-K64 adapter."""

from __future__ import annotations

import math
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from torch import nn

import nvalchemi_models.models.mace._backends.fastf32.radial.exact_k64.adapter as adapter
from nvalchemi_models.models.mace._kernels.radial.exact_k64 import (
    BACKEND,
    SUPPORTED_OUTPUT_WIDTHS,
    ExactK64RuntimeInfo,
    prepare_exact_k64_projection,
)
from nvalchemi_models.models.mace.model import MACEModel
from nvalchemi_models.models.mace.spec import MACEMessagePassingSpec, MACESpec
from nvalchemi_models.nn._o3.nonlinear import FullyConnectedNet, _Layer

_RADIAL_NAMES = ("radial_branches.alpha", "radial_branches.omega")
_PROJECTION_NAMES = tuple(f"{name}.layer3" for name in _RADIAL_NAMES)


def test_exact_k64_dispatch_does_not_expose_bucketed_capacity() -> None:
    from nvalchemi_models.models.mace._kernels.radial.exact_k64 import dispatch

    assert callable(dispatch.run_forward)
    assert callable(dispatch.run_dx)
    assert not hasattr(dispatch, "run_forward_bucketed")


def test_exact_k64_twins_use_one_launch_validation_contract() -> None:
    from nvalchemi_models.models.mace._kernels.radial.exact_k64 import _launch
    from nvalchemi_models.models.mace._kernels.sm80 import exact_k64 as sm80
    from nvalchemi_models.models.mace._kernels.sm90 import exact_k64 as sm90

    assert sm80._validate_activation is sm90._validate_activation is _launch._validate_activation
    assert sm80._validate_planes is sm90._validate_planes is _launch._validate_planes
    assert (
        sm80._validate_flattened_range
        is sm90._validate_flattened_range
        is _launch._validate_flattened_range
    )


def _fake_spec(output_widths: tuple[int, int] = (512, 1280)) -> MACESpec:
    radial_widths = tuple((8, 64, 64, 64, width) for width in output_widths)
    return MACESpec(
        model_dtype="float32",
        cueq_layout="ir_mul",
        atomic_numbers=(1, 8),
        hidden_irreps="128x0e + 128x1o",
        num_interactions=2,
        correlation=3,
        num_radial_basis=8,
        radial_mlp_hidden_channels=(64, 64, 64),
        distance_transform="None",
        interaction_module_types=("fake.PlainInteraction", "fake.PlainResidualInteraction"),
        product_module_types=("fake.Product", "fake.Product"),
        shared_linear_module_names=(),
        shared_linear_roles=(),
        indexed_skip_module_names=(),
        message_passing=MACEMessagePassingSpec(
            radial_mlp_module_names=_RADIAL_NAMES,
            radial_projection_module_names=_PROJECTION_NAMES,
            tensor_product_module_names=("unused.tensor_product.0", "unused.tensor_product.1"),
            symmetric_contraction_module_names=("unused.product.0", "unused.product.1"),
            radial_mlp_widths=radial_widths,
        ),
    )


class _FakeMACE(MACEModel):
    def __init__(self, output_widths: tuple[int, int] = (512, 1280)) -> None:
        nn.Module.__init__(self)
        self.inference_mode = "fastf32"
        self.model_dtype = torch.float32
        self.radial_branches = nn.ModuleDict(
            {
                key: FullyConnectedNet(
                    [8, 64, 64, 64, output_width],
                    torch.nn.functional.silu,
                )
                for key, output_width in zip(("alpha", "omega"), output_widths, strict=True)
            }
        )
        self.unrelated = nn.Identity()
        self.requires_grad_(False)
        nn.Module.train(self, False)
        mace_spec = _fake_spec(output_widths)
        object.__setattr__(self, "_fastf32_mace_spec", mace_spec)
        object.__setattr__(
            self,
            "_fastf32_reciprocal_radial_install_info",
            SimpleNamespace(mace_spec=mace_spec),
        )


class _FakeInteraction(nn.Module):
    def __init__(self, output_width: int) -> None:
        super().__init__()
        self.conv_tp_weights = FullyConnectedNet(
            [10, 64, 64, 64, output_width],
            torch.nn.functional.silu,
        )


class _FakeMPAMACE(MACEModel):
    """Retain explicit coverage for the original canonical MPA descriptors."""

    def __init__(self) -> None:
        nn.Module.__init__(self)
        self.inference_mode = "fastf32"
        self.model_dtype = torch.float32
        self.interactions = nn.ModuleList((_FakeInteraction(512), _FakeInteraction(1280)))
        self.requires_grad_(False)
        nn.Module.train(self, False)
        canonical_radial_names = (
            "interactions.0.conv_tp_weights",
            "interactions.1.conv_tp_weights",
        )
        original = _fake_spec()
        assert original.message_passing is not None
        mace_spec = replace(
            original,
            num_radial_basis=10,
            distance_transform="Agnesi",
            message_passing=replace(
                original.message_passing,
                radial_mlp_module_names=canonical_radial_names,
                radial_projection_module_names=tuple(
                    f"{name}.layer3" for name in canonical_radial_names
                ),
                radial_mlp_widths=(
                    (10, 64, 64, 64, 512),
                    (10, 64, 64, 64, 1280),
                ),
            ),
        )
        object.__setattr__(self, "_fastf32_mace_spec", mace_spec)
        object.__setattr__(
            self,
            "_fastf32_reciprocal_radial_install_info",
            SimpleNamespace(mace_spec=mace_spec),
        )


class _FakePlan:
    def __init__(self, output_width: int) -> None:
        self.output_width = output_width

    def runtime_info(self) -> ExactK64RuntimeInfo:
        return ExactK64RuntimeInfo(
            backend=BACKEND,
            prepare_calls=1,
            forward_calls=0,
            backward_calls=0,
            fallback_calls=0,
            input_width=64,
            output_width=self.output_width,
        )

    def __call__(self, source: torch.Tensor) -> torch.Tensor:
        return source.new_empty((source.shape[0], self.output_width))


def _allow_cpu_prerequisites(
    monkeypatch: pytest.MonkeyPatch,
    model: MACEModel,
) -> None:
    """Retain MACESpec identity checks while emulating only a CUDA device."""
    monkeypatch.setattr(
        MACEModel,
        "device",
        property(lambda _model: torch.device("cuda")),
    )

    def validate_reciprocal(
        candidate: MACEModel,
        *,
        mace_spec: MACESpec | None = None,
    ) -> SimpleNamespace:
        assert candidate is model
        info = candidate._fastf32_reciprocal_radial_install_info
        if mace_spec is not None and mace_spec is not info.mace_spec:
            raise RuntimeError("reciprocal radial install record belongs to another MACESpec")
        return info

    monkeypatch.setattr(
        adapter,
        "validate_fastf32_reciprocal_radial",
        validate_reciprocal,
    )


def _allow_cpu_install(
    monkeypatch: pytest.MonkeyPatch,
    model: MACEModel,
) -> None:
    """Retain adapter structure while replacing CUDA validation and preparation."""
    _allow_cpu_prerequisites(monkeypatch, model)

    def validate_plain(name: str, source: _Layer, output_width: int) -> float:
        assert name in model._fastf32_mace_spec.radial_projection_module_names
        assert type(source) is _Layer
        assert not source.training
        assert source.act is None
        assert (source.h_in, source.h_out) == (64, output_width)
        assert source.weight.shape == (64, output_width)
        assert not source.weight.requires_grad
        return math.sqrt(64.0 * float(source.var_in) / float(source.var_out))

    def prepare(
        effective_weight: torch.Tensor,
        *,
        guard_sources: tuple[torch.Tensor, ...],
    ) -> _FakePlan:
        assert guard_sources[0].shape == effective_weight.shape
        return _FakePlan(int(effective_weight.shape[1]))

    monkeypatch.setattr(adapter, "_validate_plain_layer", validate_plain)
    monkeypatch.setattr(adapter, "prepare_exact_k64_projection", prepare)


def test_install_uses_noncanonical_macespec_targets_and_preserves_checkpoint_state(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Select slots from MACESpec without encoding canonical MACE module paths."""
    model = _FakeMACE()
    _allow_cpu_install(monkeypatch, model)
    spec = model._fastf32_mace_spec
    reciprocal_info = model._fastf32_reciprocal_radial_install_info
    modules_before = dict(model.named_modules())
    parameters_before = dict(model.named_parameters())
    state_before = dict(model.state_dict(keep_vars=True))
    sources = {name: model.get_submodule(name) for name in spec.radial_projection_module_names}

    info = adapter.install_exact_k64_radial_projection(model, mace_spec=spec)

    assert info.backend == BACKEND
    assert info.mace_spec is spec
    assert info.module_names == _PROJECTION_NAMES
    assert info.output_widths == (512, 1280)
    assert model._fastf32_reciprocal_radial_install_info is reciprocal_info
    modules_after = dict(model.named_modules())
    assert modules_after.keys() == modules_before.keys()
    for name in info.module_names:
        replacement = model.get_submodule(name)
        assert isinstance(replacement, adapter._ExactK64RadialProjection)
        assert replacement.weight is sources[name].weight
    assert all(
        dict(model.named_parameters())[name] is value for name, value in parameters_before.items()
    )
    state_after = dict(model.state_dict(keep_vars=True))
    assert state_after.keys() == state_before.keys()
    assert all(state_after[name] is value for name, value in state_before.items())
    assert adapter.validate_exact_k64_radial_projection(model, mace_spec=spec) is info
    runtime = adapter.exact_k64_radial_runtime_info(model)
    assert tuple(item.name for item in runtime.modules) == info.module_names


def test_original_mpa_descriptor_targets_remain_supported(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Generalized ownership must not change the original MPA target pair."""
    model = _FakeMPAMACE()
    _allow_cpu_install(monkeypatch, model)

    info = adapter.install_exact_k64_radial_projection(model)

    assert info.mace_spec is model._fastf32_mace_spec
    assert info.module_names == (
        "interactions.0.conv_tp_weights.layer3",
        "interactions.1.conv_tp_weights.layer3",
    )
    assert info.output_widths == (512, 1280)
    assert adapter.validate_exact_k64_radial_projection(model) is info


def test_uniform_384_descriptor_uses_the_shared_exact_k64_adapter(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Install both Small projections without a model-specific target path."""
    assert SUPPORTED_OUTPUT_WIDTHS == frozenset({384, 512, 1280})
    model = _FakeMACE((384, 384))
    _allow_cpu_install(monkeypatch, model)

    info = adapter.install_exact_k64_radial_projection(model)

    assert info.mace_spec is model._fastf32_mace_spec
    assert info.module_names == _PROJECTION_NAMES
    assert info.output_widths == (384, 384)
    assert all(
        isinstance(model.get_submodule(name), adapter._ExactK64RadialProjection)
        for name in info.module_names
    )
    assert adapter.validate_exact_k64_radial_projection(model) is info


def test_unsupported_output_width_rejects_before_plan_preparation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reject an unqualified width before allocating any packed state."""
    model = _FakeMACE((320, 320))
    _allow_cpu_prerequisites(monkeypatch, model)
    calls = 0

    def prepare_must_not_run(*_args: object, **_kwargs: object) -> _FakePlan:
        nonlocal calls
        calls += 1
        raise AssertionError("unsupported widths must fail before preparation")

    monkeypatch.setattr(adapter, "prepare_exact_k64_projection", prepare_must_not_run)

    with pytest.raises(adapter._UnsupportedExactK64Configuration, match="got 320"):
        adapter.install_exact_k64_radial_projection(model)

    assert calls == 0
    assert not hasattr(model, adapter._INSTALL_INFO_ATTRIBUTE)
    assert all(type(model.get_submodule(name)) is _Layer for name in _PROJECTION_NAMES)


def test_second_plan_failure_leaves_every_native_layer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Do not mutate the model until all descriptor-selected plans are prepared."""
    model = _FakeMACE()
    _allow_cpu_install(monkeypatch, model)
    names = model._fastf32_mace_spec.radial_projection_module_names
    sources = {name: model.get_submodule(name) for name in names}
    calls = 0

    def fail_second(
        effective_weight: torch.Tensor,
        *,
        guard_sources: tuple[torch.Tensor, ...],
    ) -> _FakePlan:
        nonlocal calls
        del guard_sources
        calls += 1
        if calls == 2:
            raise RuntimeError("synthetic second-plan failure")
        return _FakePlan(int(effective_weight.shape[1]))

    monkeypatch.setattr(adapter, "prepare_exact_k64_projection", fail_second)
    with pytest.raises(RuntimeError, match="synthetic second-plan failure"):
        adapter.install_exact_k64_radial_projection(model)
    assert all(model.get_submodule(name) is source for name, source in sources.items())
    assert not hasattr(model, adapter._INSTALL_INFO_ATTRIBUTE)


def test_post_commit_validation_failure_restores_every_native_layer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Roll back replacements and the marker when final validation fails."""
    model = _FakeMACE()
    _allow_cpu_install(monkeypatch, model)
    names = model._fastf32_mace_spec.radial_projection_module_names
    sources = {name: model.get_submodule(name) for name in names}

    def fail_validation(*_args: object, **_kwargs: object) -> adapter.ExactK64MACEInstallInfo:
        raise RuntimeError("synthetic final validation failure")

    monkeypatch.setattr(adapter, "validate_exact_k64_radial_projection", fail_validation)
    with pytest.raises(RuntimeError, match="synthetic final validation failure"):
        adapter.install_exact_k64_radial_projection(model)

    assert all(model.get_submodule(name) is source for name, source in sources.items())
    assert not hasattr(model, adapter._INSTALL_INFO_ATTRIBUTE)


def test_explicit_spec_must_match_reciprocal_record_identity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reject an equal but distinct spec returned by a broken prerequisite boundary."""
    model = _FakeMACE()
    monkeypatch.setattr(
        MACEModel,
        "device",
        property(lambda _model: torch.device("cuda")),
    )
    expected = model._fastf32_mace_spec
    stale = replace(expected)
    monkeypatch.setattr(
        adapter,
        "validate_fastf32_reciprocal_radial",
        lambda *_args, **_kwargs: SimpleNamespace(mace_spec=stale),
    )

    with pytest.raises(RuntimeError, match="stale MACESpec"):
        adapter._validate_prerequisites(model, mace_spec=expected)


def test_validation_rejects_install_record_for_another_equal_spec(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Retain object identity, rather than value equality, as the trust boundary."""
    model = _FakeMACE()
    _allow_cpu_install(monkeypatch, model)
    info = adapter.install_exact_k64_radial_projection(model)
    object.__setattr__(
        model,
        adapter._INSTALL_INFO_ATTRIBUTE,
        replace(info, mace_spec=replace(info.mace_spec)),
    )

    with pytest.raises(RuntimeError, match="belongs to another MACESpec"):
        adapter.validate_exact_k64_radial_projection(model)


@pytest.mark.parametrize(
    ("field", "value"),
    (
        ("module_names", tuple(reversed(_PROJECTION_NAMES))),
        ("output_widths", (1280, 512)),
    ),
)
def test_validation_rejects_changed_descriptor_record(
    monkeypatch: pytest.MonkeyPatch,
    field: str,
    value: tuple[object, ...],
) -> None:
    """Reject changed target names or widths against the installed descriptor."""
    model = _FakeMACE()
    _allow_cpu_install(monkeypatch, model)
    info = adapter.install_exact_k64_radial_projection(model)
    object.__setattr__(
        model,
        adapter._INSTALL_INFO_ATTRIBUTE,
        replace(info, **{field: value}),
    )

    with pytest.raises(RuntimeError, match="install record is inconsistent"):
        adapter.validate_exact_k64_radial_projection(model)


def test_prepared_layer_rejects_training_move_and_weight_mutation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Keep frozen packed weights tied to their unchanged native parameter."""
    model = _FakeMACE()
    _allow_cpu_install(monkeypatch, model)
    info = adapter.install_exact_k64_radial_projection(model)
    module = model.get_submodule(info.module_names[0])
    with pytest.raises(RuntimeError, match="cannot enter training mode"):
        module.train()
    with pytest.raises(RuntimeError, match="cannot be moved or converted"):
        module.to(dtype=torch.float64)
    with torch.no_grad():
        module.weight.add_(1.0)
    with pytest.raises(RuntimeError, match="weight changed after preparation"):
        adapter.validate_exact_k64_radial_projection(model)


def test_public_plan_rejects_cpu_weight_without_mutation() -> None:
    """Keep the numerical engine explicitly CUDA-only."""
    weight = torch.randn(64, 512)
    before = weight.clone()
    with pytest.raises(ValueError, match="CUDA tensor"):
        prepare_exact_k64_projection(weight)
    torch.testing.assert_close(weight, before, rtol=0, atol=0)
