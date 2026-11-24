# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

"""Public UMA specification factory contracts."""

from __future__ import annotations

import pytest
import torch

from nvalchemi_models.models.uma import (
    UMAConfig,
    UMAMergeConditioning,
    UMAModel,
    make_spec,
)
from nvalchemi_models.models.uma.model import __all__ as model_exports
from nvalchemi_models.models.uma.model import make_spec as model_make_spec
from nvalchemi_models.specs import ModelSpec


def _config() -> UMAConfig:
    return UMAConfig(
        element_table_size=10,
        sphere_channels=4,
        hidden_channels=3,
        num_interactions=1,
        num_experts=2,
        lmax=1,
        mmax=1,
        num_radial_basis=4,
        radial_mlp_hidden_channels=(5,),
        task_names=("test",),
        conditioning_slots=("test",),
        public_to_conditioning=(0,),
        readout_slots=("test",),
        public_to_readout=(0,),
        charge_min=-2,
        charge_max=2,
        spin_multiplicity_min=0,
        spin_multiplicity_max=2,
    )


def test_factory_is_exported_from_public_uma_modules() -> None:
    assert make_spec is model_make_spec
    assert "make_spec" in model_exports


def test_factory_builds_spec_without_allocating_a_model(monkeypatch: pytest.MonkeyPatch) -> None:
    def reject_model_allocation(*args: object, **kwargs: object) -> None:
        pytest.fail("make_spec must not construct a UMA model")

    monkeypatch.setattr(UMAModel, "__init__", reject_model_allocation)

    specification = make_spec(_config())

    assert isinstance(specification, ModelSpec)
    assert specification.representation.name == "unmerged"
    assert "unmerged edges are grouped by system in batch_ptr order" in (
        specification.representation.assumptions
    )
    for name in ("charge", "spin"):
        tensor = specification.tensors[name]
        assert tensor.shape == "[B]"
        assert tensor.native_dtype is torch.int32
        assert tensor.convertible_shapes == ("[B,1]",)
        assert tensor.convertible_dtypes == ("int", "real")
    for name in ("atomic_numbers", "batch_idx", "batch_ptr", "edge_index", "task_index"):
        tensor = specification.tensors[name]
        assert tensor.native_dtype is torch.int32
        assert tensor.convertible_shapes == ()
        assert tensor.convertible_dtypes == ("int",)
    for name in ("energy", "atomic_energies"):
        tensor = specification.outputs[name].tensor
        assert tensor.convertible_shapes == ()
        assert tensor.convertible_dtypes == ()


def test_factory_describes_merged_conditioning_and_matches_model_spec() -> None:
    config = _config()
    conditioning = UMAMergeConditioning(
        atomic_numbers=(1, 8),
        counts=(3, 1),
        charge=0,
        spin_multiplicity=1,
        task_index=0,
    )

    merged_spec = make_spec(config, merge_conditioning=conditioning)

    assert merged_spec.representation.name == "merged"
    assert merged_spec.representation.assumptions == (
        "dense routing assumes task_index=0",
        "dense routing assumes charge=0",
        "dense routing assumes spin multiplicity=1",
        "dense routing assumes normalized element fractions=((1, 0.75), (8, 0.25))",
        "merged model parameters are frozen",
    )

    model = UMAModel(config, device="cpu")
    model_spec = model.spec
    assert model.spec is model_spec
    assert model_spec == make_spec(config)
