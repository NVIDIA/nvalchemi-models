# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Structural contracts for MACE's optional FastF32 backend."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
import torch
from torch import nn

import nvalchemi_models.models.mace._backends.fastf32.base as backend
import nvalchemi_models.models.mace._backends.fastf32.indexed_skip.adapter as indexed_backend
from nvalchemi_models._kernels.fastf32.linear import GroupedLinearRuntimeInfo
from nvalchemi_models._kernels.fastf32.validation import ParameterBinding
from nvalchemi_models.models.mace import MACEConfig, MACEModel
from nvalchemi_models.models.mace.model import make_spec
from nvalchemi_models.models.mace.spec import MACEMessagePassingSpec, MACESpec
from nvalchemi_models.nn._o3.irreps import Irreps
from nvalchemi_models.nn._o3.linear import EquivariantLinear

_SCALAR = "128x0e"
_HIDDEN = "128x0e + 128x1o"
_MAIN_OUTPUT = "128x0e + 128x1o + 128x2e + 128x3o"
_MAIN_SECOND_INPUT = (
    "128x0e + 128x0e + 128x1o + 128x1o + 128x1o + 128x2e + 128x2e + 128x2e + 128x3o + 128x3o"
)
_SHARED_LINEAR_NAMES = (
    "interactions.0.linear",
    "interactions.1.linear",
    "interactions.0.linear_up",
    "interactions.1.linear_up",
    "products.0.linear",
    "products.1.linear",
)
_SHARED_LINEAR_ROLES = (
    "main",
    "main",
    "auxiliary",
    "auxiliary",
    "auxiliary",
    "auxiliary",
)


def _fake_mace_spec() -> MACESpec:
    """Return the immutable model structure consumed by the base adapter."""
    return MACESpec(
        model_dtype="float32",
        cueq_layout="ir_mul",
        atomic_numbers=(1, 8),
        hidden_irreps=_HIDDEN,
        num_interactions=2,
        correlation=3,
        num_radial_basis=10,
        radial_mlp_hidden_channels=(64, 64, 64),
        distance_transform="Agnesi",
        interaction_module_types=("test.Interaction", "test.Interaction"),
        product_module_types=("test.Product", "test.Product"),
        shared_linear_module_names=_SHARED_LINEAR_NAMES,
        shared_linear_roles=_SHARED_LINEAR_ROLES,
        indexed_skip_module_names=(
            "interactions.0.skip_tp",
            "interactions.1.skip_tp",
        ),
        message_passing=MACEMessagePassingSpec(
            radial_mlp_module_names=(
                "interactions.0.conv_tp_weights",
                "interactions.1.conv_tp_weights",
            ),
            radial_projection_module_names=(
                "interactions.0.conv_tp_weights.layer3",
                "interactions.1.conv_tp_weights.layer3",
            ),
            tensor_product_module_names=(
                "interactions.0.conv_tp.segmented_polynomial",
                "interactions.1.conv_tp.segmented_polynomial",
            ),
            symmetric_contraction_module_names=(
                "products.0.symmetric_contractions",
                "products.1.symmetric_contractions",
            ),
            radial_mlp_widths=((10, 64, 64, 64, 512), (10, 64, 64, 64, 1280)),
        ),
    )


class _FakePlan:
    """CPU-only stand-in for an already prepared one-route plan."""

    backend = "fake_fastf32"

    def runtime_info(self) -> GroupedLinearRuntimeInfo:
        return GroupedLinearRuntimeInfo(
            backend=self.backend,
            prepare_calls=1,
            forward_calls=0,
            backward_calls=0,
            fallback_calls=0,
            group_count=1,
            expanded_path_count=1,
            path_width=128,
            block_k=32,
            backward_block_k=32,
            forward_cta_cap_per_sm=1,
            backward_cta_cap_per_sm=1,
        )


def test_no_public_mutating_installer_remains() -> None:
    assert "install_fastf32" not in backend.__all__
    assert not hasattr(backend, "install_fastf32")


def test_private_installer_rejects_non_mace_spec() -> None:
    with pytest.raises(TypeError, match="mace_spec must be a MACESpec"):
        backend._install_fastf32_from_spec(  # type: ignore[arg-type]
            _FakeMACE(),
            mace_spec=object(),
        )


def _linear(irreps_in: str, irreps_out: str) -> EquivariantLinear:
    linear = EquivariantLinear(
        Irreps.parse(irreps_in),
        Irreps.parse(irreps_out),
        layout="ir_mul",
    )
    return linear.eval().requires_grad_(False)


class _FakeMACE(MACEModel):
    """The six relevant MPA-medium slots without unrelated CUDA modules."""

    def __init__(self) -> None:
        nn.Module.__init__(self)
        self.inference_mode = "default"
        self.model_dtype = torch.float32
        self.cueq_config = SimpleNamespace(layout_str="ir_mul")
        self._config = MACEConfig(atomic_numbers=(1, 8), hidden_irreps=_HIDDEN)
        self._spec = make_spec(self._config)

        first = nn.Module()
        first.linear = _linear(_MAIN_OUTPUT, _MAIN_OUTPUT)
        first.linear_up = _linear(_SCALAR, _SCALAR)
        first.skip_tp = nn.Identity()
        second = nn.Module()
        second.linear = _linear(_MAIN_SECOND_INPUT, _MAIN_OUTPUT)
        second.linear_up = _linear(_HIDDEN, _HIDDEN)
        second.skip_tp = nn.Identity()
        self.interactions = nn.ModuleList((first, second))

        first_product = nn.Module()
        first_product.linear = _linear(_HIDDEN, _HIDDEN)
        second_product = nn.Module()
        second_product.linear = _linear(_SCALAR, _SCALAR)
        self.products = nn.ModuleList((first_product, second_product))
        self.eval()


def _fake_stage(target: backend._Target) -> backend._StagedTarget:
    binding = ParameterBinding.capture(target.source.weight, None)
    replacement = backend._FastF32EquivariantLinear.from_prepared(
        target.name,
        target.source,
        _FakePlan(),  # type: ignore[arg-type]
        binding,
    )
    return backend._StagedTarget(target=target, replacement=replacement)


def test_instruction_metadata_derives_all_six_mpa_path_sets(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = _FakeMACE()
    mace_spec = _fake_mace_spec()
    monkeypatch.setattr(backend, "_validate_plain_equivariant_linear", lambda *_: None)
    expected = {
        "interactions.0.linear": (4, 16),
        "interactions.1.linear": (10, 40),
        "interactions.0.linear_up": (1, 1),
        "interactions.1.linear_up": (2, 4),
        "products.0.linear": (2, 4),
        "products.1.linear": (1, 1),
    }

    for target in backend._collect_targets(model, mace_spec):
        weights, paths = backend._paths_from_equivariant_linear(target.name, target.source)
        assert (len(paths), sum(path.repeat_count for path in paths)) == expected[target.name]
        assert len(weights) == len(target.source.instructions)

        flat = target.source.weight.reshape(-1)
        cursor = 0
        input_slices = target.source.irreps_in.slices()
        output_slices = target.source.irreps_out.slices()
        for instruction, weight, path in zip(
            target.source.instructions,
            weights,
            paths,
            strict=True,
        ):
            count = 128 * 128
            torch.testing.assert_close(weight.reshape(-1), flat.narrow(0, cursor, count))
            assert path.input_offset == input_slices[instruction.i_in].start
            assert path.output_offset == output_slices[instruction.i_out].start
            assert path.repeat_count == target.source.irreps_in[instruction.i_in][1].dim
            assert path.coefficient == pytest.approx(instruction.path_weight)
            assert path.path_width == 128
            cursor += count
        assert cursor == target.source.weight.numel()


def test_path_translation_supports_width96_without_model_specific_branches(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(backend, "_validate_plain_equivariant_linear", lambda *_: None)
    linear = EquivariantLinear(
        Irreps.parse("96x0e + 96x1o"),
        Irreps.parse("96x0e + 96x1o"),
        layout="ir_mul",
    )

    weights, paths = backend._paths_from_equivariant_linear("small", linear)

    assert weights
    assert all(tuple(weight.shape) == (96, 96) for weight in weights)
    assert all(path.path_width == 96 for path in paths)
    assert {path.input_offset for path in paths} == {0, 96}
    assert {path.output_offset for path in paths} == {0, 96}


def test_path_translation_rejects_unsupported_or_mixed_blocks_and_bias_paths(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(backend, "_validate_plain_equivariant_linear", lambda *_: None)
    narrow = EquivariantLinear(
        Irreps.parse("64x0e"),
        Irreps.parse("64x0e"),
        layout="ir_mul",
    )
    with pytest.raises(ValueError, match="unsupported path width 64"):
        backend._paths_from_equivariant_linear("narrow", narrow)

    mixed = EquivariantLinear(
        Irreps.parse("96x0e + 128x1o"),
        Irreps.parse("96x0e + 128x1o"),
        layout="ir_mul",
    )
    with pytest.raises(ValueError, match="mixes grouped path widths"):
        backend._paths_from_equivariant_linear("mixed", mixed)

    biased = EquivariantLinear(
        Irreps.parse(_SCALAR),
        Irreps.parse(_SCALAR),
        biases=True,
        layout="ir_mul",
    )
    with pytest.raises(ValueError, match="bias path"):
        backend._paths_from_equivariant_linear("biased", biased)


def test_install_is_atomic_and_preserves_state_and_species_skips(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = _FakeMACE()
    mace_spec = _fake_mace_spec()
    scientific_spec = model.spec
    config = model.config
    parameters_before = dict(model.named_parameters())
    buffers_before = dict(model.named_buffers())
    state_before = tuple(model.state_dict())
    skips_before = tuple(interaction.skip_tp for interaction in model.interactions)
    monkeypatch.setattr(backend, "_validate_model", lambda *_: None)
    monkeypatch.setattr(backend, "_stage_target", _fake_stage)

    installed = backend._install_fastf32_from_spec(  # type: ignore[arg-type]
        model,
        mace_spec=mace_spec,
    )

    assert installed.backend == _FakePlan.backend
    assert model.inference_mode == "fastf32"
    assert model._fastf32_install_info is installed
    assert installed.mace_spec is mace_spec
    assert model._fastf32_mace_spec is mace_spec
    assert model.spec is scientific_spec
    assert model.config is config
    assert installed.module_names == mace_spec.shared_linear_module_names
    assert installed.module_roles == mace_spec.shared_linear_roles
    assert installed.indexed_backend is None
    assert installed.indexed_module_names == ()
    assert tuple(model.state_dict()) == state_before
    assert dict(model.named_parameters()).keys() == parameters_before.keys()
    assert all(
        dict(model.named_parameters())[name] is parameter
        for name, parameter in parameters_before.items()
    )
    assert dict(model.named_buffers()).keys() == buffers_before.keys()
    assert all(
        dict(model.named_buffers())[name] is buffer for name, buffer in buffers_before.items()
    )
    assert tuple(interaction.skip_tp for interaction in model.interactions) == skips_before
    assert all(
        isinstance(model.get_submodule(name), backend._FastF32EquivariantLinear)
        for name in installed.module_names
    )

    # Lifecycle admission belongs to the registered execution owner, not the
    # native captured model. Leaf adapters still reject their own mutations.
    runtime = backend.fastf32_runtime_info(model)  # type: ignore[arg-type]
    assert runtime.backend == _FakePlan.backend
    assert tuple(item.name for item in runtime.modules) == installed.module_names
    assert tuple(item.role for item in runtime.modules) == mace_spec.shared_linear_roles


def test_staging_failure_leaves_every_target_unmodified(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = _FakeMACE()
    mace_spec = _fake_mace_spec()
    targets_before = {
        target.name: target.source for target in backend._collect_targets(model, mace_spec)
    }
    parameters_before = dict(model.named_parameters())
    calls = 0

    def fail_third(target: backend._Target) -> backend._StagedTarget:
        nonlocal calls
        calls += 1
        if calls == 3:
            raise RuntimeError("synthetic packing failure")
        return _fake_stage(target)

    monkeypatch.setattr(backend, "_validate_model", lambda *_: None)
    monkeypatch.setattr(backend, "_stage_target", fail_third)

    with pytest.raises(RuntimeError, match="synthetic packing failure"):
        backend._install_fastf32_from_spec(  # type: ignore[arg-type]
            model,
            mace_spec=mace_spec,
        )

    assert calls == 3
    assert all(model.get_submodule(name) is source for name, source in targets_before.items())
    assert all(
        dict(model.named_parameters())[name] is parameter
        for name, parameter in parameters_before.items()
    )
    assert model.inference_mode == "default"
    assert not hasattr(model, "_fastf32_install_info")


def test_commit_failure_rolls_back_modules_and_lifecycle_state(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = _FakeMACE()
    mace_spec = _fake_mace_spec()
    targets_before = {
        target.name: target.source for target in backend._collect_targets(model, mace_spec)
    }
    parameters_before = dict(model.named_parameters())
    buffers_before = dict(model.named_buffers())
    capture_state = backend._module_state_identity
    captures = 0

    def mismatch_after_replacement(
        current: nn.Module,
    ) -> tuple[dict[str, nn.Parameter], dict[str, torch.Tensor]]:
        nonlocal captures
        captures += 1
        parameters, buffers = capture_state(current)
        if captures == 2:
            parameters = dict(parameters)
            parameters.pop(next(iter(parameters)))
        return parameters, buffers

    monkeypatch.setattr(backend, "_validate_model", lambda *_: None)
    monkeypatch.setattr(backend, "_stage_target", _fake_stage)
    monkeypatch.setattr(backend, "_module_state_identity", mismatch_after_replacement)

    with pytest.raises(RuntimeError, match="changed parameter names or identities"):
        backend._install_fastf32_from_spec(  # type: ignore[arg-type]
            model,
            mace_spec=mace_spec,
        )

    assert captures == 2
    assert all(model.get_submodule(name) is source for name, source in targets_before.items())
    assert all(
        dict(model.named_parameters())[name] is parameter
        for name, parameter in parameters_before.items()
    )
    assert all(
        dict(model.named_buffers())[name] is buffer for name, buffer in buffers_before.items()
    )
    assert model.inference_mode == "default"
    assert not hasattr(model, "_fastf32_install_info")


def test_commit_failure_after_one_replacement_restores_the_exact_model() -> None:
    model = _FakeMACE()
    mace_spec = _fake_mace_spec()

    class _TrackingParent(nn.Module):
        def __init__(self, source: nn.Module) -> None:
            super().__init__()
            self.assignments: list[tuple[str, nn.Module]] = []
            self.linear = source.linear
            self.linear_up = source.linear_up
            self.skip_tp = source.skip_tp
            self.assignments.clear()

        def __setattr__(self, name: str, value: Any) -> None:
            assignments = self.__dict__.get("assignments")
            if assignments is not None and name == "linear":
                assignments.append((name, value))
            super().__setattr__(name, value)

    tracked_parent = _TrackingParent(model.interactions[0])
    model.interactions[0] = tracked_parent
    targets = backend._collect_targets(model, mace_spec)
    staged = tuple(_fake_stage(target) for target in targets)

    modules_before = dict(model.named_modules())
    six_before = {target.name: target.source for target in targets}
    state_before = dict(model.state_dict(keep_vars=True))
    training_before = {name: module.training for name, module in modules_before.items()}
    mode_before = (model.training, model.inference_mode)

    # Commit the first replacement, then fail the second ownership check so
    # rollback has real work to undo.
    second = staged[1]
    inconsistent_target = backend._Target(
        name=second.target.name,
        role=second.target.role,
        parent=second.target.parent,
        attribute=second.target.attribute,
        source=_linear(_MAIN_SECOND_INPUT, _MAIN_OUTPUT),
    )
    inconsistent_staged = (
        staged[0],
        backend._StagedTarget(
            target=inconsistent_target,
            replacement=second.replacement,
        ),
        *staged[2:],
    )
    install_info = backend.FastF32MACEInstallInfo(
        backend=_FakePlan.backend,
        mace_spec=mace_spec,
        module_names=tuple(target.name for target in targets),
        module_roles=tuple(target.role for target in targets),
    )

    with pytest.raises(RuntimeError, match="module changed while preparing"):
        backend._commit_staged(model, inconsistent_staged, install_info)

    assert tracked_parent.assignments == [
        ("linear", staged[0].replacement),
        ("linear", staged[0].target.source),
    ]
    assert all(model.get_submodule(name) is module for name, module in six_before.items())
    modules_after = dict(model.named_modules())
    assert modules_after.keys() == modules_before.keys()
    assert all(modules_after[name] is module for name, module in modules_before.items())
    state_after = dict(model.state_dict(keep_vars=True))
    assert state_after.keys() == state_before.keys()
    assert all(state_after[name] is tensor for name, tensor in state_before.items())
    assert {name: module.training for name, module in modules_after.items()} == training_before
    assert (model.training, model.inference_mode) == mode_before
    assert not hasattr(model, "_fastf32_install_info")
    assert not hasattr(model, "_fastf32_mace_spec")


def test_indexed_commit_failure_rolls_back_dense_and_indexed_replacements() -> None:
    model = _FakeMACE()
    mace_spec = _fake_mace_spec()

    class _TrackingParent(nn.Module):
        def __init__(self, source: nn.Module) -> None:
            super().__init__()
            self.assignments: list[nn.Module] = []
            self.linear = source.linear
            self.linear_up = source.linear_up
            self.skip_tp = source.skip_tp
            self.assignments.clear()

        def __setattr__(self, name: str, value: Any) -> None:
            assignments = self.__dict__.get("assignments")
            if assignments is not None and name == "skip_tp":
                assignments.append(value)
            super().__setattr__(name, value)

    tracked_parent = _TrackingParent(model.interactions[0])
    model.interactions[0] = tracked_parent
    dense_targets = backend._collect_targets(model, mace_spec)
    dense_staged = tuple(_fake_stage(target) for target in dense_targets)
    first_source = model.interactions[0].skip_tp
    second_source = model.interactions[1].skip_tp
    first_replacement = nn.Identity()
    indexed_names = ("interactions.0.skip_tp", "interactions.1.skip_tp")
    indexed_staged = (
        indexed_backend._StagedTarget(
            target=indexed_backend._Target(
                name=indexed_names[0],
                parent=model.interactions[0],
                attribute="skip_tp",
                source=first_source,  # type: ignore[arg-type]
            ),
            replacement=first_replacement,  # type: ignore[arg-type]
        ),
        indexed_backend._StagedTarget(
            target=indexed_backend._Target(
                name=indexed_names[1],
                parent=model.interactions[1],
                attribute="skip_tp",
                source=nn.Identity(),  # type: ignore[arg-type]
            ),
            replacement=nn.Identity(),  # type: ignore[arg-type]
        ),
    )
    indexed_install = indexed_backend._PreparedIndexedSkipInstall(
        staged=indexed_staged,
        info=indexed_backend.FastF32MACEIndexedSkipInstallInfo(
            backend="fake_indexed_sm90",
            module_names=indexed_names,
        ),
        token=object(),
    )
    install_info = backend.FastF32MACEInstallInfo(
        backend=_FakePlan.backend,
        mace_spec=mace_spec,
        module_names=tuple(target.name for target in dense_targets),
        module_roles=tuple(target.role for target in dense_targets),
        indexed_backend=indexed_install.info.backend,
        indexed_module_names=indexed_names,
    )
    modules_before = dict(model.named_modules())
    state_before = dict(model.state_dict(keep_vars=True))
    training_before = {name: module.training for name, module in modules_before.items()}

    with pytest.raises(RuntimeError, match="module changed while preparing"):
        backend._commit_staged(model, dense_staged, install_info, indexed_install)

    assert tracked_parent.assignments == [first_replacement, first_source]
    assert model.interactions[1].skip_tp is second_source
    modules_after = dict(model.named_modules())
    assert modules_after.keys() == modules_before.keys()
    assert all(modules_after[name] is module for name, module in modules_before.items())
    state_after = dict(model.state_dict(keep_vars=True))
    assert state_after.keys() == state_before.keys()
    assert all(state_after[name] is tensor for name, tensor in state_before.items())
    assert {name: module.training for name, module in modules_after.items()} == training_before
    assert model.inference_mode == "default"
    assert not hasattr(model, "_fastf32_install_info")
    assert not hasattr(model, "_fastf32_mace_spec")
    assert not hasattr(model, "_fastf32_indexed_skip_install_info")
    assert not hasattr(model, "_fastf32_indexed_skip_install_token")


def test_prepared_adapter_rejects_training_movement_and_weight_replacement() -> None:
    source = _linear(_SCALAR, _SCALAR)
    binding = ParameterBinding.capture(source.weight, None)
    converted = backend._FastF32EquivariantLinear.from_prepared(
        "products.1.linear",
        source,
        _FakePlan(),  # type: ignore[arg-type]
        binding,
    )

    with pytest.raises(RuntimeError, match="training mode"):
        converted.train()
    with pytest.raises(RuntimeError, match="cannot be moved"):
        converted.to(dtype=torch.float64)

    converted.weight = nn.Parameter(source.weight.detach().clone(), requires_grad=False)
    with pytest.raises(RuntimeError, match="weight was replaced.*reload the checkpoint"):
        converted._validate_prepared_state()


def test_plain_validation_rejects_non_ir_mul_before_runtime_checks() -> None:
    linear = EquivariantLinear(
        Irreps.parse(_SCALAR),
        Irreps.parse(_SCALAR),
        layout="mul_ir",
    ).eval()
    linear.requires_grad_(False)

    with pytest.raises(ValueError, match="ir_mul"):
        backend._validate_plain_equivariant_linear("linear", linear)
