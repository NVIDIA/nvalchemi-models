# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from torch import nn

import nvalchemi_models.models.mace._backends.fastf32.base as base_backend
import nvalchemi_models.models.mace._backends.fastf32.indexed_skip.adapter as indexed_backend
from nvalchemi_models._kernels.fastf32.validation import ParameterBinding
from nvalchemi_models.models.mace.spec import MACESpec
from nvalchemi_models.nn._o3.irreps import Irreps
from nvalchemi_models.nn._o3.linear import SpeciesEquivariantLinear
from nvalchemi_models.nn._species import SpeciesLookup


class _FakeBoundPlan:
    def __init__(self, plan: _FakePreparedPlan, species: torch.Tensor) -> None:
        self.plan = plan
        self.bound_species = species.detach().clone()
        self.rows = int(species.shape[0])

    def runtime_info(self) -> SimpleNamespace:
        return SimpleNamespace(
            backend=self.plan.backend,
            rows=self.rows,
            prepare_calls=1,
            bind_calls=1,
        )


class _FakePreparedPlan:
    backend = "fake_indexed_sm90"

    def bind(self, species: torch.Tensor) -> _FakeBoundPlan:
        return _FakeBoundPlan(self, species)


def _fake_mace_spec() -> MACESpec:
    return MACESpec(
        model_dtype="float32",
        cueq_layout="ir_mul",
        atomic_numbers=(1, 8),
        hidden_irreps="128x0e + 128x1o",
        num_interactions=2,
        correlation=3,
        num_radial_basis=10,
        radial_mlp_hidden_channels=(64, 64, 64),
        distance_transform="Agnesi",
        interaction_module_types=("test.Interaction", "test.Interaction"),
        product_module_types=("test.Product", "test.Product"),
        shared_linear_module_names=(),
        shared_linear_roles=(),
        indexed_skip_module_names=(
            "interactions.0.skip_tp",
            "interactions.1.skip_tp",
        ),
        message_passing=None,
    )


def _installed_skip(name: str) -> indexed_backend._FastF32SpeciesEquivariantLinear:
    source = SpeciesEquivariantLinear(
        Irreps.parse("128x0e"),
        Irreps.parse("128x0e"),
        num_species=2,
        layout="ir_mul",
    ).eval()
    source.requires_grad_(False)
    return indexed_backend._FastF32SpeciesEquivariantLinear.from_prepared(
        name,
        source,
        _FakePreparedPlan(),  # type: ignore[arg-type]
        ParameterBinding.capture(source.weight, None),
    )


def _native_indexed_model(path_width: int) -> nn.Module:
    model = nn.Module()
    model.interactions = nn.ModuleList((nn.Module(), nn.Module()))
    for interaction in model.interactions:
        interaction.skip_tp = SpeciesEquivariantLinear(
            Irreps.parse(f"{path_width}x0e"),
            Irreps.parse(f"{path_width}x0e"),
            num_species=2,
            layout="ir_mul",
        ).eval()
        interaction.skip_tp.requires_grad_(False)
    return model


class _FakeFastF32Model(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.inference_mode = "fastf32"
        self.validate_inputs = False
        self.interactions = nn.ModuleList((nn.Module(), nn.Module()))
        names = (
            "interactions.0.skip_tp",
            "interactions.1.skip_tp",
        )
        for interaction, name in zip(self.interactions, names, strict=True):
            interaction.skip_tp = _installed_skip(name)
        self.species_lookup = SpeciesLookup((1, 8))
        token = object()
        mace_spec = _fake_mace_spec()
        self._fastf32_install_info = base_backend.FastF32MACEInstallInfo(
            backend="fake_dense",
            mace_spec=mace_spec,
            module_names=(),
            module_roles=(),
            indexed_backend="fake_indexed_sm90",
            indexed_module_names=names,
        )
        self._fastf32_mace_spec = mace_spec
        self._fastf32_indexed_skip_install_info = indexed_backend.FastF32MACEIndexedSkipInstallInfo(
            backend="fake_indexed_sm90",
            module_names=names,
        )
        self._fastf32_indexed_skip_install_token = token

    @property
    def device(self) -> torch.device:
        return self.species_lookup.lookup.device


def _batch(atomic_numbers: torch.Tensor) -> dict[str, torch.Tensor]:
    rows = atomic_numbers.shape[0]
    return {
        "atomic_numbers": atomic_numbers,
        "positions": torch.zeros((rows, 3)),
        "neighbor_list": torch.empty((0, 2), dtype=torch.int32),
        "batch_idx": torch.zeros(rows, dtype=torch.int32),
        "batch_ptr": torch.tensor([0, rows], dtype=torch.int32),
    }


def _runtime_tensors(rows: int) -> tuple[torch.Tensor, ...]:
    return (
        torch.empty(rows, dtype=torch.int32),
        torch.empty((rows, 3)),
        torch.empty((2, 0), dtype=torch.int32),
        torch.empty(rows, dtype=torch.int32),
        torch.tensor([0, rows], dtype=torch.int32),
        torch.empty(0),
        torch.empty(0),
        torch.empty((0, 3)),
        torch.empty((0, 3)),
        torch.empty(0),
    )


def test_two_predictors_share_packed_weights_but_keep_independent_system_plans() -> None:
    model = _FakeFastF32Model()
    first_atoms = torch.tensor([1, 8, 1], dtype=torch.int32)
    second_atoms = torch.tensor([8, 8, 1, 1], dtype=torch.int32)
    first = indexed_backend.bind_fastf32_system(model, first_atoms)
    second = indexed_backend.bind_fastf32_system(model, second_atoms)
    assert first is not second
    assert first.rows == 3
    assert second.rows == 4
    for left, right, interaction in zip(
        first.bound_skips, second.bound_skips, model.interactions, strict=True
    ):
        assert left.plan is right.plan is interaction.skip_tp._fastf32_prepared
        assert left is not right
    indexed_backend.validate_fastf32_system_plan(model, first, first_atoms.clone())
    indexed_backend.validate_fastf32_system_plan(model, second, second_atoms.clone())
    with pytest.raises(RuntimeError, match="create a new predictor"):
        indexed_backend.validate_fastf32_system_plan(model, first, second_atoms)


def test_original_atomic_number_tensor_mutation_is_rejected() -> None:
    model = _FakeFastF32Model()
    atomic_numbers = torch.tensor([1, 8, 1], dtype=torch.int32)
    plan = indexed_backend.bind_fastf32_system(model, atomic_numbers)  # type: ignore[arg-type]
    atomic_numbers[0] = 8

    with pytest.raises(RuntimeError, match="create a new predictor"):
        indexed_backend.validate_fastf32_system_plan(
            model,  # type: ignore[arg-type]
            plan,
            atomic_numbers,
        )


def test_unchanged_original_atomic_numbers_validate_from_metadata_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = _FakeFastF32Model()
    atomic_numbers = torch.tensor([1, 8, 1], dtype=torch.int32)
    plan = indexed_backend.bind_fastf32_system(model, atomic_numbers)  # type: ignore[arg-type]
    calls = 0

    def unexpected_value_copy(_tensor: torch.Tensor) -> tuple[int, ...]:
        nonlocal calls
        calls += 1
        raise AssertionError("unchanged source validation must not copy values")

    monkeypatch.setattr(indexed_backend, "_atomic_number_values", unexpected_value_copy)
    indexed_backend.validate_fastf32_system_plan(
        model,  # type: ignore[arg-type]
        plan,
        atomic_numbers,
    )
    assert calls == 0


def test_fresh_value_identical_atomic_numbers_are_accepted() -> None:
    model = _FakeFastF32Model()
    atomic_numbers = torch.tensor([1, 8, 1], dtype=torch.int32)
    plan = indexed_backend.bind_fastf32_system(model, atomic_numbers)  # type: ignore[arg-type]
    fresh_atomic_numbers = atomic_numbers.clone()

    assert fresh_atomic_numbers is not atomic_numbers
    indexed_backend.validate_fastf32_system_plan(
        model,  # type: ignore[arg-type]
        plan,
        fresh_atomic_numbers,
    )


def test_atomic_tensor_without_version_counter_is_value_checked(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(indexed_backend, "_tensor_version", lambda *_: None)
    atomic_numbers = torch.tensor([1, 8, 1], dtype=torch.int32)
    contract = indexed_backend._AtomicNumbersContract.capture(atomic_numbers)
    atomic_numbers[0] = 8

    with pytest.raises(RuntimeError, match="create a new predictor"):
        contract.validate(atomic_numbers)


def test_model_species_lookup_mutation_invalidates_predictor_plan() -> None:
    model = _FakeFastF32Model()
    atomic_numbers = torch.tensor([1, 8, 1], dtype=torch.int32)
    plan = indexed_backend.bind_fastf32_system(model, atomic_numbers)  # type: ignore[arg-type]
    model.species_lookup.lookup[1] = 1

    with pytest.raises(RuntimeError, match="element lookup changed"):
        indexed_backend.validate_fastf32_system_plan(
            model,  # type: ignore[arg-type]
            plan,
            atomic_numbers,
        )


def test_model_species_lookup_replacement_invalidates_predictor_plan() -> None:
    model = _FakeFastF32Model()
    atomic_numbers = torch.tensor([1, 8, 1], dtype=torch.int32)
    plan = indexed_backend.bind_fastf32_system(model, atomic_numbers)  # type: ignore[arg-type]
    model.species_lookup.lookup = model.species_lookup.lookup.clone()

    with pytest.raises(RuntimeError, match="element lookup changed"):
        indexed_backend.validate_fastf32_system_plan(
            model,  # type: ignore[arg-type]
            plan,
            atomic_numbers,
        )


def test_model_species_lookup_module_replacement_is_rejected_even_with_same_buffer() -> None:
    model = _FakeFastF32Model()
    atoms = torch.tensor([1, 8, 1], dtype=torch.int32)
    plan = indexed_backend.bind_fastf32_system(model, atoms)
    replacement = SpeciesLookup((1, 8))
    replacement.lookup = model.species_lookup.lookup
    model.species_lookup = replacement
    with pytest.raises(RuntimeError, match="element lookup changed"):
        indexed_backend.validate_fastf32_system_plan(model, plan, atoms)


@pytest.mark.parametrize("replacement", ("module", "deleted_buffer"))
def test_invalid_lookup_ownership_fails_with_binding_error(replacement) -> None:
    model = _FakeFastF32Model()
    atoms = torch.tensor([1, 8], dtype=torch.int32)
    plan = indexed_backend.bind_fastf32_system(model, atoms)
    if replacement == "module":
        model.species_lookup = nn.Identity()
    else:
        del model.species_lookup.lookup
    with pytest.raises(RuntimeError, match="element lookup changed"):
        indexed_backend.validate_fastf32_system_plan(model, plan, atoms)


@pytest.mark.parametrize("values", ((0, 8), (-1, 8), (2, 8), (1, 9)))
def test_binding_rejects_unknown_species_with_native_validation_disabled(values) -> None:
    model = _FakeFastF32Model()
    assert not model.species_lookup.validate_inputs
    with pytest.raises(ValueError, match="not present"):
        indexed_backend.bind_fastf32_system(model, torch.tensor(values, dtype=torch.int32))


@pytest.mark.parametrize("dtype", (torch.int64, torch.float32, torch.bool))
def test_binding_rejects_species_before_dtype_narrowing(dtype) -> None:
    model = _FakeFastF32Model()
    with pytest.raises(TypeError, match="dtype"):
        indexed_backend.bind_fastf32_system(model, torch.tensor((1, 8), dtype=dtype))


def test_failed_second_binding_leaves_existing_plan_and_packs_intact(monkeypatch) -> None:
    model = _FakeFastF32Model()
    atoms = torch.tensor([1, 8], dtype=torch.int32)
    first = indexed_backend.bind_fastf32_system(model, atoms)
    packs = tuple(interaction.skip_tp._fastf32_prepared for interaction in model.interactions)

    def fail(_species):
        raise RuntimeError("second schedule failed")

    monkeypatch.setattr(packs[1], "bind", fail)
    with pytest.raises(RuntimeError, match="second schedule"):
        indexed_backend.bind_fastf32_system(model, atoms.clone())
    indexed_backend.validate_fastf32_system_plan(model, first, atoms)
    assert (
        tuple(interaction.skip_tp._fastf32_prepared for interaction in model.interactions) == packs
    )
    assert first.bound_skips[0].plan is packs[0]
    assert first.bound_skips[1].plan is packs[1]


def test_width96_indexed_geometry_is_supported_without_mutating_native_skips(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = _native_indexed_model(96)
    sources = tuple(interaction.skip_tp for interaction in model.interactions)
    state = dict(model.state_dict(keep_vars=True))
    monkeypatch.setattr(indexed_backend, "_validate_plain_indexed_skip", lambda *_: None)

    assert indexed_backend._supports_indexed_skip_install(
        model,  # type: ignore[arg-type]
        mace_spec=_fake_mace_spec(),
    )
    assert tuple(interaction.skip_tp for interaction in model.interactions) == sources
    assert all(
        dict(model.state_dict(keep_vars=True))[name] is tensor for name, tensor in state.items()
    )
    assert not hasattr(model, "_fastf32_indexed_skip_install_info")
    descriptors = indexed_backend._describe_indexed_skip_paths(
        "interactions.0.skip_tp",
        model.interactions[0].skip_tp,
    )
    assert descriptors
    assert {descriptor.path_width for descriptor in descriptors} == {96}


def test_width128_indexed_geometry_remains_supported(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = _native_indexed_model(128)
    monkeypatch.setattr(indexed_backend, "_validate_plain_indexed_skip", lambda *_: None)

    assert indexed_backend._supports_indexed_skip_install(
        model,  # type: ignore[arg-type]
        mace_spec=_fake_mace_spec(),
    )


def test_unqualified_indexed_width_still_falls_back(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = _native_indexed_model(64)
    sources = tuple(interaction.skip_tp for interaction in model.interactions)
    monkeypatch.setattr(indexed_backend, "_validate_plain_indexed_skip", lambda *_: None)

    assert not indexed_backend._supports_indexed_skip_install(
        model,  # type: ignore[arg-type]
        mace_spec=_fake_mace_spec(),
    )
    assert tuple(interaction.skip_tp for interaction in model.interactions) == sources


def test_indexed_geometry_preflight_does_not_hide_broken_model_ownership(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = _native_indexed_model(96)
    model.interactions[1].skip_tp = nn.Identity()
    monkeypatch.setattr(indexed_backend, "_validate_plain_indexed_skip", lambda *_: None)

    with pytest.raises(RuntimeError, match="expected native SpeciesEquivariantLinear"):
        indexed_backend._supports_indexed_skip_install(
            model,  # type: ignore[arg-type]
            mace_spec=_fake_mace_spec(),
        )


def test_indexed_geometry_fallback_does_not_hide_nonfinite_coefficients(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = _native_indexed_model(96)
    source = model.interactions[0].skip_tp
    instructions = list(source.linear.instructions)
    instructions[0] = replace(instructions[0], path_weight=float("nan"))
    source.linear.instructions = instructions
    monkeypatch.setattr(indexed_backend, "_validate_plain_indexed_skip", lambda *_: None)

    with pytest.raises(ValueError, match="coefficient must be finite"):
        indexed_backend._supports_indexed_skip_install(
            model,  # type: ignore[arg-type]
            mace_spec=_fake_mace_spec(),
        )


def test_indexed_skips_are_enabled_only_on_exact_device_and_supported_geometry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = SimpleNamespace(device=torch.device("cuda", 0))
    mace_spec = _fake_mace_spec()
    monkeypatch.setattr(
        indexed_backend, "_supports_indexed_skip_install", lambda *_args, **_kwargs: True
    )
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *_: (7, 5))
    assert not base_backend._supports_indexed_skips(model, mace_spec)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *_: (8, 0))
    assert base_backend._supports_indexed_skips(model, mace_spec)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *_: (8, 6))
    assert not base_backend._supports_indexed_skips(model, mace_spec)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *_: (9, 0))
    assert base_backend._supports_indexed_skips(model, mace_spec)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *_: (10, 0))
    assert not base_backend._supports_indexed_skips(model, mace_spec)

    monkeypatch.setattr(
        indexed_backend, "_supports_indexed_skip_install", lambda *_args, **_kwargs: False
    )
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *_: (9, 0))
    assert not base_backend._supports_indexed_skips(model, mace_spec)
