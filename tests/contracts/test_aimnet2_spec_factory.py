# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

"""Public AIMNet2 specification factory contract."""

from __future__ import annotations

import pytest
import torch

from nvalchemi_models.inputs import prepare_inputs
from nvalchemi_models.models import aimnet2
from nvalchemi_models.models.aimnet2 import AIMNet2Config, AIMNet2Model
from nvalchemi_models.models.aimnet2 import model as aimnet2_model
from nvalchemi_models.specs import DirectOutput


def _config(*, variant: str = "aimnet2-nse") -> AIMNet2Config:
    """Create a compact config suitable for spec and CPU construction checks."""
    return AIMNet2Config(
        variant=variant,
        atomic_numbers=(1, 8),
        element_table_size=16,
        cutoff=3.0,
        short_range_coulomb_cutoff=2.5,
        radial_start=0.5,
        num_radial_basis=2,
        feature_channels=2,
        num_vector_combinations=1,
        interaction_mlp_hidden_channels=((4,), (4,), (4,)),
        aim_channels=3,
        readout_mlp_hidden_channels=(2,),
    )


@pytest.mark.parametrize("variant", ("aimnet2", "aimnet2-nse"))
def test_public_spec_factory_describes_variant_without_model_allocation(
    monkeypatch: pytest.MonkeyPatch, variant: str
) -> None:
    def reject_model_allocation(*args, **kwargs) -> None:
        raise AssertionError("spec construction must not allocate a model")

    monkeypatch.setattr(AIMNet2Model, "__init__", reject_model_allocation)
    config = _config(variant=variant)

    assert aimnet2.make_spec is aimnet2_model.make_spec
    spec = aimnet2.make_spec(config)
    assert spec.representation.name == variant
    assert ("spin" in spec.required_inputs) is (variant == "aimnet2-nse")
    assert ("spin" in spec.optional_inputs) is (variant == "aimnet2")


@pytest.mark.parametrize("variant", ("aimnet2", "aimnet2-nse"))
def test_public_spec_declares_native_dtypes_and_opt_in_conditioning_alternatives(
    variant: str,
) -> None:
    spec = aimnet2.make_spec(_config(variant=variant))

    for name in (
        "atomic_numbers",
        "batch_idx",
        "batch_ptr",
        "neighbor_matrix",
        "num_neighbors",
    ):
        assert spec.tensors[name].native_dtype == torch.int32
        assert spec.tensors[name].convertible_shapes == ()
        assert spec.tensors[name].convertible_dtypes == ("int",)
    for name in ("charge", "spin"):
        tensor = spec.tensors[name]
        assert tensor.native_dtype == torch.float32
        assert tensor.convertible_shapes == ("[B,1]",)
        assert tensor.convertible_dtypes == ("int", "real")
    assert ("spin" in spec.required_inputs) is (variant == "aimnet2-nse")
    assert spec.conditioning["spin"].omission == (
        "forbidden" if variant == "aimnet2-nse" else "none"
    )
    for output in spec.outputs.values():
        if isinstance(output, DirectOutput):
            assert output.tensor.convertible_shapes == ()
            assert output.tensor.convertible_dtypes == ()


def test_public_prepare_inputs_converts_declared_integer_dtypes_without_mutating_batch() -> None:
    model = AIMNet2Model(_config(), device="cpu")
    names = (
        "atomic_numbers",
        "batch_idx",
        "batch_ptr",
        "neighbor_matrix",
        "num_neighbors",
    )
    batch = {
        "atomic_numbers": torch.tensor([1, 8], dtype=torch.int64),
        "batch_idx": torch.zeros(2, dtype=torch.int64),
        "batch_ptr": torch.tensor([0, 2], dtype=torch.int64),
        "neighbor_matrix": torch.tensor([[1], [0]], dtype=torch.int64),
        "num_neighbors": torch.ones(2, dtype=torch.int64),
        "charge": torch.zeros(1, dtype=torch.float32),
        "spin": torch.zeros(1, dtype=torch.float32),
    }
    original_batch = dict(batch)

    prepared = prepare_inputs(model, batch, auto_convert_inputs=True)

    assert prepared is not batch
    for name in names:
        assert prepared[name].dtype == torch.int32
        torch.testing.assert_close(prepared[name], batch[name].to(torch.int32))
        assert batch[name] is original_batch[name]
        assert batch[name].dtype == torch.int64
    assert prepared["charge"] is batch["charge"]
    assert prepared["spin"] is batch["spin"]


def test_cpu_model_uses_the_public_spec_factory(monkeypatch: pytest.MonkeyPatch) -> None:
    config = _config()
    original_factory = aimnet2_model.make_spec
    factory_calls: list[AIMNet2Config] = []
    factory_specs = []

    def record_factory(value: AIMNet2Config):
        factory_calls.append(value)
        spec = original_factory(value)
        factory_specs.append(spec)
        return spec

    monkeypatch.setattr(aimnet2_model, "make_spec", record_factory)
    model = AIMNet2Model(config, device="cpu")

    assert factory_calls == [config]
    assert len(factory_specs) == 1
    assert model.spec is factory_specs[0]
    assert model.spec == original_factory(config)


def test_cpu_checkpoint_helpers_roundtrip_through_registry(tmp_path) -> None:
    model = AIMNet2Model(_config(), device="cpu")
    parameter = next(model.parameters())
    parameter.requires_grad_(False)
    with torch.no_grad():
        parameter.add_(0.125)

    checkpoint = tmp_path / "aimnet2.safetensors"
    model.save_checkpoint(checkpoint)
    restored = AIMNet2Model.from_checkpoint(checkpoint, device="cpu")

    assert type(restored) is AIMNet2Model
    assert restored.training is False
    assert restored.config == model.config
    for name, value in model.state_dict().items():
        torch.testing.assert_close(restored.state_dict()[name], value)
    assert {name: value.requires_grad for name, value in restored.named_parameters()} == {
        name: value.requires_grad for name, value in model.named_parameters()
    }
