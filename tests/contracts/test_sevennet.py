# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Public SevenNet configuration and predictor contracts."""

from __future__ import annotations

import pytest
import torch
from pydantic import ValidationError
from torch.nn import functional as F
from torch.utils._python_dispatch import TorchDispatchMode

from nvalchemi_models import runners as shared_runners
from nvalchemi_models.derivatives import resolve_outputs
from nvalchemi_models.geometry import coo_geometry
from nvalchemi_models.inputs import prepare_inputs
from nvalchemi_models.models._checkpoint import (
    canonical_model_inventory,
    restore_canonical_state,
    write_native_checkpoint,
)
from nvalchemi_models.models.sevennet import SevenNetConfig, SevenNetModel, make_spec
from nvalchemi_models.models.sevennet.checkpoint import SevenNetConstruction
from nvalchemi_models.potentials import PotentialRequest
from tests._support.native_checkpoints import native_state, read_native_file


def _prepared(batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    inputs, _ = coo_geometry(batch)
    return inputs


def _prepared_with_empty_systems() -> dict[str, torch.Tensor]:
    return {
        "atomic_numbers": torch.tensor([1, 8, 1], dtype=torch.int32),
        "batch_idx": torch.tensor([0, 0, 2], dtype=torch.int32),
        "batch_ptr": torch.tensor([0, 2, 2, 3, 3], dtype=torch.int32),
        "edge_index": torch.tensor([[0, 1], [1, 0]], dtype=torch.int32),
        "edge_vectors": torch.tensor([[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]]),
        "edge_distances": torch.tensor([1.0, 1.0]),
    }


def test_config_uses_atomic_numbers_and_validates_angular_limits() -> None:
    config = SevenNetConfig(atomic_numbers=(1, 8), lmax=2, lmax_node=-1, lmax_edge=-1)

    assert config.atomic_numbers == (1, 8)
    assert config.lmax_node == config.lmax_edge == 2
    with pytest.raises(ValidationError):
        SevenNetConfig(atomic_numbers=(1, 8), lmax_node=-2)
    with pytest.raises(ValidationError):
        SevenNetConfig(atomic_numbers=(1, 8), lmax_edge=4)
    assert SevenNetConfig(atomic_numbers=(0, 8)).atomic_numbers == (0, 8)


def test_config_serializes_the_shared_public_vocabulary() -> None:
    config = SevenNetConfig(
        atomic_numbers=(1, 8),
        num_interactions=2,
        num_radial_basis=6,
        energy_scale=(1.5, 0.75),
        atomic_energy_bias=(0.2, -0.1),
        train_energy_scale=True,
        train_atomic_energy_bias=True,
    )

    serialized = SevenNetConstruction(config=config).model_dump(mode="json")["config"]
    assert serialized["num_interactions"] == 2
    assert serialized["num_radial_basis"] == 6
    assert serialized["energy_scale"] == [1.5, 0.75]
    assert serialized["atomic_energy_bias"] == [0.2, -0.1]
    assert serialized["train_energy_scale"] is True
    assert serialized["train_atomic_energy_bias"] is True
    assert {
        "num_convolution_layer",
        "num_bessel",
        "scale_layout",
        "shift_layout",
        "scale",
        "shift",
        "train_scale",
        "train_shift",
    }.isdisjoint(serialized)
    assert config.energy_scale_layout == "atomic_number"
    assert config.atomic_energy_bias_layout == "atomic_number"
    assert len(config.conv_denominators) == config.num_interactions
    assert len(config.self_connection_types) == config.num_interactions


@pytest.mark.parametrize(
    ("obsolete_name", "value"),
    (
        ("num_convolution_layer", 3),
        ("num_bessel", 8),
        ("scale", 1.0),
        ("shift", 0.0),
        ("scale_layout", "scalar"),
        ("shift_layout", "scalar"),
        ("train_scale", True),
        ("train_shift", True),
    ),
)
def test_config_rejects_obsolete_vocabulary(obsolete_name: str, value: object) -> None:
    with pytest.raises(ValidationError):
        SevenNetConfig(atomic_numbers=(1,), **{obsolete_name: value})


def test_config_rejects_unknown_fields() -> None:
    assert "dtype" not in SevenNetConfig.model_fields
    with pytest.raises(ValidationError):
        SevenNetConfig(atomic_numbers=(1, 8), unknown=True)
    with pytest.raises(ValidationError):
        SevenNetConfig(atomic_numbers=(1, 8), use_modal_node_embedding=False)


@pytest.mark.parametrize("dtype", ("float32", "float64"))
def test_config_rejects_removed_dtype_field(dtype: str) -> None:
    with pytest.raises(ValidationError):
        SevenNetConfig(atomic_numbers=(1, 8), dtype=dtype)


def test_model_rejects_negative_edge_angular_limit_at_construction() -> None:
    config = SevenNetConfig(atomic_numbers=(1, 8)).model_copy(update={"lmax_edge": -1})

    with pytest.raises(ValueError, match="max_ell must be non-negative"):
        SevenNetModel(config, device="cpu")


def test_node_embedding_matches_source_gather_outputs_and_gradients() -> None:
    config = SevenNetConfig(atomic_numbers=(1, 8), hidden_channels=4)
    model = SevenNetModel(config, device="cpu")
    indices = torch.tensor([0, 1, 1, 0], dtype=torch.int32)
    weight = model.node_embedding.weight.detach().clone().requires_grad_()

    actual = model.node_embedding(indices)
    actual.sum().backward()
    actual_gradient = model.node_embedding.weight.grad.detach().clone()

    expected = F.embedding(indices, weight) * (len(config.atomic_numbers) ** -0.5)
    expected.sum().backward()

    torch.testing.assert_close(actual, expected.detach())
    torch.testing.assert_close(actual_gradient, weight.grad)


def test_spec_declares_native_int32_and_opt_in_integer_conversion() -> None:
    config = SevenNetConfig(atomic_numbers=(1, 8), task_names=("energy", "forces"))
    spec = make_spec(config)

    for name in ("atomic_numbers", "batch_idx", "batch_ptr", "edge_index", "task_index"):
        tensor = spec.tensors[name]
        assert tensor.native_dtype is torch.int32
        assert tensor.convertible_dtypes == ("int",)
        assert tensor.convertible_shapes == ()
    for name in ("edge_vectors", "edge_distances"):
        assert spec.tensors[name].native_dtype is torch.float32
        assert spec.tensors[name].convertible_dtypes == ()


def test_prepare_inputs_converts_declared_integer_inputs_for_sevennet(
    naive_sevennet_backend: None,
) -> None:
    model = SevenNetModel(SevenNetConfig(atomic_numbers=(1, 8), hidden_channels=4), device="cpu")
    batch = _prepared(
        {
            "atomic_numbers": torch.tensor([1, 8], dtype=torch.int32),
            "positions": torch.tensor([[0.0, 0.0, 0.0], [1.1, 0.3, 0.2]]),
            "edge_index": torch.tensor([[0, 1], [1, 0]], dtype=torch.int32),
            "batch_idx": torch.zeros(2, dtype=torch.int32),
            "batch_ptr": torch.tensor([0, 2], dtype=torch.int32),
        }
    )
    integer_inputs = {
        name for name, spec in model.spec.tensors.items() if spec.native_dtype is torch.int32
    }
    wide_batch = {
        name: value.to(torch.int64) if name in integer_inputs else value
        for name, value in batch.items()
    }

    with pytest.raises(ValueError, match="native dtype"):
        prepare_inputs(model, wide_batch)
    prepared = prepare_inputs(model, wide_batch, auto_convert_inputs=True)

    assert all(prepared[name].dtype is torch.int32 for name in integer_inputs)
    assert all(wide_batch[name].dtype is torch.int64 for name in integer_inputs)
    assert prepared["edge_vectors"] is wide_batch["edge_vectors"]
    expected = model(batch)
    actual = model(prepared)
    for name in expected:
        torch.testing.assert_close(actual[name], expected[name], rtol=0, atol=0)


def test_modal_model_runs_after_declared_task_selector_conversion_and_backpropagates(
    naive_sevennet_backend: None,
) -> None:
    model = SevenNetModel(
        SevenNetConfig(
            atomic_numbers=(1, 8),
            hidden_channels=4,
            task_names=("energy", "forces"),
            use_modal_output_block=True,
        ),
        device="cpu",
        validate_inputs=True,
    )
    inputs = _prepared(
        {
            "atomic_numbers": torch.tensor([1, 8], dtype=torch.int32),
            "positions": torch.tensor([[0.0, 0.0, 0.0], [1.1, 0.3, 0.2]]),
            "edge_index": torch.tensor([[0, 1], [1, 0]], dtype=torch.int32),
            "batch_idx": torch.zeros(2, dtype=torch.int32),
            "batch_ptr": torch.tensor([0, 2], dtype=torch.int32),
            "task_index": torch.tensor(1, dtype=torch.int64),
        }
    )
    with pytest.raises(ValueError, match="native shape"):
        prepare_inputs(
            model,
            {**inputs, "task_index": torch.tensor([1], dtype=torch.int64)},
            auto_convert_inputs=True,
        )
    prepared = prepare_inputs(model, inputs, auto_convert_inputs=True)

    assert prepared["task_index"].shape == torch.Size([])
    assert prepared["task_index"].dtype is torch.int32
    outputs = model(prepared)
    outputs["energy"].sum().backward()

    assert torch.isfinite(outputs["energy"]).all()
    for parameter in model.parameters():
        if parameter.requires_grad:
            assert parameter.grad is not None
            assert torch.isfinite(parameter.grad).all()


@pytest.mark.parametrize("freeze_mode", ("all", "partial"))
def test_native_checkpoint_roundtrip_uses_shared_embedding_state(
    tmp_path, naive_sevennet_backend: None, freeze_mode: str
) -> None:
    config = SevenNetConfig(atomic_numbers=(1, 8), hidden_channels=4)
    model = SevenNetModel(config, device="cpu")
    if freeze_mode == "all":
        model.requires_grad_(False)
    else:
        next(model.parameters()).requires_grad_(False)
    parameters = dict(model.named_parameters())
    inventory = canonical_model_inventory(model, excluded_name_markers=(".f.m.graphs.",))
    checkpoint = tmp_path / "sevennet.safetensors"
    model.save_checkpoint(checkpoint)

    restored = SevenNetModel.from_checkpoint(checkpoint, device="cpu")
    state = model.state_dict()
    restored_state = restored.state_dict()
    metadata, saved_state = read_native_file(checkpoint)
    saved_names = set(saved_state)

    assert "node_embedding.weight" in restored_state
    assert restored.training is False
    assert restored_state.keys() == state.keys()
    assert saved_names == set(metadata["tensor_inventory"])
    assert set(parameters) <= saved_names
    assert "node_embedding.weight" in saved_names
    assert metadata["envelope_version"] == 1
    assert metadata["model_type"] == "sevennet"
    assert metadata["construction"]["config"]["atomic_numbers"] == [1, 8]
    assert "dtype" not in metadata["construction"]["config"]
    invalid_construction = restored.export_construction().model_dump(mode="json")
    invalid_construction["config"]["dtype"] = "float32"
    with pytest.raises(ValidationError):
        SevenNetConstruction.model_validate(invalid_construction)
    for name, value in state.items():
        torch.testing.assert_close(restored_state[name], value)
    for name, value in saved_state.items():
        torch.testing.assert_close(value, state[name])
        inventory = metadata["tensor_inventory"][name]
        assert inventory["shape"] == list(value.shape)
        assert inventory["dtype"] == str(value.dtype).removeprefix("torch.")
        if name in parameters:
            assert inventory["kind"] == "parameter"
            assert inventory["requires_grad"] is parameters[name].requires_grad
        else:
            assert inventory["kind"] == "buffer"
            assert "requires_grad" not in inventory


def test_rejected_checkpoint_inventory_preserves_sevennet_values_and_trainability(
    naive_sevennet_backend: None,
) -> None:
    config = SevenNetConfig(atomic_numbers=(1, 8), hidden_channels=4)
    source = SevenNetModel(config, device="cpu")
    source.requires_grad_(False)
    inventory = canonical_model_inventory(source, excluded_name_markers=(".f.m.graphs.",))
    tensors = native_state(source, excluded_name_markers=(".f.m.graphs.",))
    parameter_name = next(name for name, _ in source.named_parameters())
    original_shape = inventory[parameter_name]["shape"]
    mismatched_shape = (original_shape[0] + 1, *original_shape[1:])
    inventory[parameter_name]["shape"] = mismatched_shape
    tensors[parameter_name] = torch.zeros(mismatched_shape, dtype=tensors[parameter_name].dtype)

    target = SevenNetModel(config, device="cpu")
    next(target.parameters()).requires_grad_(False)
    trainability_before = {
        name: parameter.requires_grad for name, parameter in target.named_parameters()
    }
    state_before = {name: value.detach().clone() for name, value in target.state_dict().items()}

    with pytest.raises(ValueError, match="canonical tensor kind or shape mismatch"):
        restore_canonical_state(target, tensors, inventory, excluded_name_markers=(".f.m.graphs.",))

    assert {
        name: parameter.requires_grad for name, parameter in target.named_parameters()
    } == trainability_before
    for name, value in target.state_dict().items():
        torch.testing.assert_close(value, state_before[name], rtol=0, atol=0)


def test_double_neural_checkpoint_is_rejected_before_state_load(
    tmp_path, naive_sevennet_backend: None
) -> None:
    config = SevenNetConfig(atomic_numbers=(1, 8), hidden_channels=4)
    model = SevenNetModel(config, device="cpu")
    inventory = canonical_model_inventory(model, excluded_name_markers=(".f.m.graphs.",))
    state = native_state(model, excluded_name_markers=(".f.m.graphs.",))
    construction = model.export_construction().model_dump(mode="json")
    assert "dtype" not in construction["config"]
    double_state = {}
    for name, tensor in state.items():
        if tensor.is_floating_point():
            inventory[name]["dtype"] = "float64"
            double_state[name] = (
                tensor.detach().to(torch.float64).requires_grad_(tensor.requires_grad)
            )
        else:
            double_state[name] = tensor.detach()

    path = tmp_path / "double-neural-state.safetensors"
    write_native_checkpoint(
        path,
        model_type="sevennet",
        construction_version=1,
        construction=construction,
        tensors=double_state,
        inventory=inventory,
    )

    with pytest.raises(ValueError, match="canonical tensor dtype mismatch"):
        SevenNetModel.from_checkpoint(path, device="cpu")


def test_cpu_naive_forward_accepts_canonical_int32_neighbors_and_parameter_gradients(
    naive_sevennet_backend: None,
) -> None:
    model = SevenNetModel(
        SevenNetConfig(atomic_numbers=(1, 8), hidden_channels=4),
        device="cpu",
        validate_inputs=True,
    )
    edge_index = torch.tensor([[0, 1], [1, 0]], dtype=torch.int32)
    batch = {
        "atomic_numbers": torch.tensor([1, 8], dtype=torch.int32),
        "positions": torch.tensor([[0.0, 0.0, 0.0], [1.1, 0.3, 0.2]]),
        "edge_index": edge_index,
        "batch_idx": torch.zeros(2, dtype=torch.int32),
        "batch_ptr": torch.tensor([0, 2], dtype=torch.int32),
    }
    inputs, _ = coo_geometry(batch)
    outputs = model(inputs)
    energy = outputs["energy"]

    assert edge_index.dtype == torch.int32
    assert energy.shape == (1, 1)
    assert outputs["atomic_energies"].shape == (2,)
    assert torch.isfinite(energy).all()
    energy.sum().backward()
    for parameter in model.parameters():
        if parameter.requires_grad:
            assert parameter.grad is not None
            assert torch.isfinite(parameter.grad).all()


def test_directed_public_model_changes_only_the_receiving_atom(
    naive_sevennet_backend: None,
) -> None:
    torch.manual_seed(23)
    model = SevenNetModel(
        SevenNetConfig(atomic_numbers=(1, 8), hidden_channels=4), device="cpu"
    ).eval()
    batch = {
        "atomic_numbers": torch.tensor([1, 8, 1], dtype=torch.int32),
        "positions": torch.tensor([[0.0, 0.0, 0.0], [1.1, 0.3, 0.2], [-0.2, 1.2, 0.5]]),
        "batch_idx": torch.zeros(3, dtype=torch.int32),
        "batch_ptr": torch.tensor([0, 3], dtype=torch.int32),
    }
    isolated = model(_prepared({**batch, "edge_index": torch.empty((2, 0), dtype=torch.int32)}))

    for sender, receiver in ((0, 1), (1, 0), (2, 1)):
        directed = model(
            _prepared(
                {**batch, "edge_index": torch.tensor([[sender], [receiver]], dtype=torch.int32)}
            )
        )
        unaffected = torch.arange(3) != receiver
        torch.testing.assert_close(
            directed["atomic_energies"][unaffected],
            isolated["atomic_energies"][unaffected],
            rtol=0,
            atol=0,
        )
        assert not torch.isclose(
            directed["atomic_energies"][receiver], isolated["atomic_energies"][receiver]
        )


@pytest.mark.parametrize("is_parity", (True, False), ids=("o3", "so3"))
def test_public_model_odd_angular_filter_uses_negative_complete_shifted_vector(
    naive_sevennet_backend: None, is_parity: bool
) -> None:
    model = SevenNetModel(
        SevenNetConfig(atomic_numbers=(1, 8), hidden_channels=4, lmax=1, is_parity=is_parity),
        device="cpu",
    )
    batch = {
        "atomic_numbers": torch.tensor([1, 8, 1], dtype=torch.int32),
        "positions": torch.tensor([[0.1, 0.2, 0.3], [1.2, -0.4, 0.5], [0.4, 1.1, -0.2]]),
        "edge_index": torch.tensor([[0, 2], [1, 0]], dtype=torch.int32),
        "edge_shifts": torch.tensor([[1, -1, 0], [0, 1, -1]], dtype=torch.int32),
        "cell": torch.tensor([[[2.0, 0.2, 0.1], [0.1, 1.7, 0.3], [0.2, 0.1, 1.8]]]),
        "batch_idx": torch.zeros(3, dtype=torch.int32),
        "batch_ptr": torch.tensor([0, 3], dtype=torch.int32),
    }
    observed = []
    handle = model.spherical_harmonics.register_forward_hook(
        lambda _module, _inputs, output: observed.append(output.detach())
    )
    try:
        output = model(_prepared(batch))
    finally:
        handle.remove()

    assert torch.isfinite(output["atomic_energies"]).all()
    assert len(observed) == 1
    sender, receiver = batch["edge_index"]
    complete_vectors = (
        batch["positions"][receiver]
        - batch["positions"][sender]
        + batch["edge_shifts"].to(torch.float32) @ batch["cell"][0]
    )
    expected_odd = -(3.0**0.5) * F.normalize(complete_vectors, dim=-1)
    torch.testing.assert_close(observed[0][:, 1:4], expected_odd)
    assert not torch.allclose(observed[0][:, 1:4], -expected_odd)


def test_validated_forward_checks_exact_batch_grouping_and_accepts_empty_systems(
    naive_sevennet_backend: None,
) -> None:
    model = SevenNetModel(
        SevenNetConfig(atomic_numbers=(1, 8), hidden_channels=4),
        device="cpu",
        validate_inputs=True,
    )
    inputs = _prepared_with_empty_systems()
    outputs = model(inputs)

    assert outputs["energy"].shape == (4, 1)
    assert outputs["atomic_energies"].shape == (3,)
    with pytest.raises(ValueError, match="batch_idx must match contiguous groups"):
        model(
            {
                **inputs,
                "batch_idx": torch.tensor([0, 0, 0], dtype=torch.int32),
            }
        )


def test_validated_forward_checks_supplied_edge_distance_norms(
    naive_sevennet_backend: None,
) -> None:
    model = SevenNetModel(
        SevenNetConfig(atomic_numbers=(1, 8), hidden_channels=4),
        device="cpu",
        validate_inputs=True,
    )
    inputs = _prepared_with_empty_systems()

    with pytest.raises(ValueError, match="edge_distances must match edge_vectors norms"):
        model({**inputs, "edge_distances": torch.tensor([100.0, 100.0])})


def test_disabled_value_diagnostics_skip_group_and_distance_checks_without_scalar_reads() -> None:
    class RejectScalarExtraction(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            if func == torch.ops.aten._local_scalar_dense.default:
                raise AssertionError("disabled value diagnostics extracted a tensor scalar")
            return func(*args, **(kwargs or {}))

    model = SevenNetModel(SevenNetConfig(atomic_numbers=(1, 8), hidden_channels=4), device="cpu")
    inputs = _prepared_with_empty_systems()
    inputs["batch_idx"] = torch.zeros(3, dtype=torch.int32)
    inputs["edge_distances"] = torch.full((2,), 100.0)

    with RejectScalarExtraction():
        model.validate_prepared_inputs(inputs, check_values=False)


@pytest.mark.cuda
def test_predictor_accepts_canonical_periodic_graph_batch() -> None:
    model = SevenNetModel(
        SevenNetConfig(atomic_numbers=(1, 8), hidden_channels=4), device="cuda"
    ).eval()
    batch = {
        "atomic_numbers": torch.tensor([1, 8], dtype=torch.int32, device="cuda"),
        "positions": torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], device="cuda"),
        "edge_index": torch.tensor([[0, 1], [1, 0]], dtype=torch.int32, device="cuda"),
        "edge_shifts": torch.zeros((2, 3), dtype=torch.int32, device="cuda"),
        "batch_idx": torch.zeros(2, dtype=torch.int32, device="cuda"),
        "batch_ptr": torch.tensor([0, 2], dtype=torch.int32, device="cuda"),
        "cell": torch.eye(3, device="cuda").unsqueeze(0) * 8,
    }

    outputs = model.make_predictor(batch, PotentialRequest(("stress", "energy", "forces")))(batch)

    assert list(outputs) == ["energy", "forces", "stress"]
    assert outputs["energy"].shape == (1, 1)
    assert outputs["forces"].shape == (2, 3)
    assert outputs["stress"].shape == (1, 3, 3)
    assert outputs["energy"].dtype == torch.float64
    assert outputs["forces"].dtype == outputs["stress"].dtype == batch["positions"].dtype


@pytest.mark.cuda
def test_cuda_predictor_rebuilds_complete_calculation_after_assign_true() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")

    device = torch.device("cuda")
    model = SevenNetModel(
        SevenNetConfig(
            atomic_numbers=(1, 8),
            hidden_channels=4,
            atomic_energy_bias=(0.1, -0.2),
            atomic_energy_bias_layout="atomic_number",
        ),
        device=device,
        validate_inputs=True,
    ).eval()
    batch = {
        "atomic_numbers": torch.tensor([1, 8], dtype=torch.int32, device=device),
        "positions": torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.2, 0.1]], device=device),
        "edge_index": torch.tensor([[0, 1], [1, 0]], dtype=torch.int32, device=device),
        "edge_shifts": torch.zeros((2, 3), dtype=torch.int32, device=device),
        "batch_idx": torch.zeros(2, dtype=torch.int32, device=device),
        "batch_ptr": torch.tensor([0, 2], dtype=torch.int32, device=device),
        "cell": torch.eye(3, device=device).unsqueeze(0) * 8,
        "pbc": torch.ones((1, 3), dtype=torch.bool, device=device),
    }
    request = PotentialRequest(("energy", "forces", "stress"))
    predictor = model.make_predictor(batch, request, compile_derivatives=True)
    previous = predictor(batch)
    original_bias = model.energy_head.bias
    assigned_state = {name: value.detach().clone() for name, value in model.state_dict().items()}
    assigned_state["energy_head.bias"].add_(0.4)
    model.load_state_dict(assigned_state, assign=True)
    assert model.energy_head.bias is not original_bias

    actual = predictor(batch)
    inputs, geometry = coo_geometry(batch, forces=True, stress=True, validate_inputs=True)
    expected = resolve_outputs(
        model(inputs),
        geometry,
        request,
        spec=model.spec,
        create_graph=False,
        inputs=inputs,
        validate_inputs=True,
    )

    for name in ("energy", "forces", "stress"):
        torch.testing.assert_close(actual[name], expected[name], rtol=2e-3, atol=2e-5)
    assert not torch.allclose(previous["energy"], actual["energy"])


@pytest.mark.cuda
def test_mapping_forward_accepts_omitted_shifts_as_nonperiodic_zero_geometry() -> None:
    model = SevenNetModel(
        SevenNetConfig(atomic_numbers=(0, 1), hidden_channels=4),
        device="cuda",
        validate_inputs=True,
    ).eval()
    batch = {
        "atomic_numbers": torch.ones(2, dtype=torch.int32, device="cuda"),
        "positions": torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], device="cuda"),
        "edge_index": torch.tensor([[0, 1], [1, 0]], dtype=torch.int32, device="cuda"),
        "batch_idx": torch.zeros(2, dtype=torch.int32, device="cuda"),
        "batch_ptr": torch.tensor([0, 2], dtype=torch.int32, device="cuda"),
    }

    outputs = model(_prepared(batch))
    energy = outputs["energy"]

    assert energy.shape == (1, 1)
    assert energy.dtype == torch.float64
    assert outputs["atomic_energies"].shape == (2,)
    with pytest.raises(ValueError, match="positive atomic numbers"):
        model(_prepared({**batch, "atomic_numbers": torch.zeros_like(batch["atomic_numbers"])}))


@pytest.mark.cuda
def test_predictor_rejects_missing_batching_and_ambiguous_graph_geometry() -> None:
    model = SevenNetModel(
        SevenNetConfig(atomic_numbers=(1,), hidden_channels=4), device="cuda"
    ).eval()
    batch = {
        "atomic_numbers": torch.ones(2, dtype=torch.int32, device="cuda"),
        "positions": torch.zeros((2, 3), device="cuda"),
        "edge_index": torch.tensor([[0, 1], [1, 0]], dtype=torch.int32, device="cuda"),
        "edge_shifts": torch.zeros((2, 3), device="cuda"),
        "batch_idx": torch.zeros(2, dtype=torch.int32, device="cuda"),
        "batch_ptr": torch.tensor([0, 2], dtype=torch.int32, device="cuda"),
    }
    with pytest.raises(ValueError, match="missing required keys.*batch_idx"):
        model.make_predictor(
            {key: value for key, value in batch.items() if key != "batch_idx"},
            PotentialRequest(),
        )
    with pytest.raises(ValueError):
        model.make_predictor(
            {**batch, "edge_vectors": torch.zeros((2, 3), device="cuda")},
            PotentialRequest(),
        )


@pytest.mark.parametrize("device_name", ("cpu", pytest.param("cuda", marks=pytest.mark.cuda)))
def test_single_task_predictor_rejects_task_index_at_construction_and_reuse(
    device_name: str,
) -> None:
    device = torch.device(device_name)
    model = SevenNetModel(SevenNetConfig(atomic_numbers=(1,), hidden_channels=4), device=device)
    batch = {
        "atomic_numbers": torch.ones(2, dtype=torch.int32, device=device),
        "positions": torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], device=device),
        "edge_index": torch.tensor([[0, 1], [1, 0]], dtype=torch.int32, device=device),
        "edge_shifts": torch.zeros((2, 3), device=device),
        "batch_idx": torch.zeros(2, dtype=torch.int32, device=device),
        "batch_ptr": torch.tensor([0, 2], dtype=torch.int32, device=device),
    }
    request = PotentialRequest(("energy",))
    task_batch = {**batch, "task_index": torch.tensor(0, dtype=torch.int32, device=device)}

    with pytest.raises(ValueError, match="task_index"):
        model.make_predictor(task_batch, request)

    predictor = model.make_predictor(batch, request)
    predictor._runner = lambda *_args: (
        torch.zeros(1, dtype=torch.float64, device=device),
        torch.empty((0, 3), device=device),
        torch.empty((0, 3, 3), device=device),
    )
    with pytest.raises(ValueError, match="task_index"):
        predictor(task_batch)


def test_default_predictor_rejects_malformed_metadata_without_scalar_reads() -> None:
    class RejectScalarExtraction(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            if func == torch.ops.aten._local_scalar_dense.default:
                raise AssertionError("default metadata validation extracted a tensor scalar")
            return func(*args, **(kwargs or {}))

    model = SevenNetModel(SevenNetConfig(atomic_numbers=(1,), hidden_channels=4), device="cpu")
    batch = {
        "atomic_numbers": torch.ones(2, dtype=torch.int32),
        "positions": torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]),
        "edge_index": torch.tensor([[0, 1], [1, 0]], dtype=torch.int32),
        "edge_shifts": torch.zeros((2, 3)),
        "batch_idx": torch.zeros(2, dtype=torch.int32),
        "batch_ptr": torch.tensor([0, 2], dtype=torch.int32),
    }
    predictor = model.make_predictor(batch, PotentialRequest(("energy",)))
    predictor._runner = lambda *_args: pytest.fail("malformed metadata reached the runner")
    malformed = {**batch, "batch_ptr": torch.tensor([[0, 2]], dtype=torch.int32)}

    with RejectScalarExtraction(), pytest.raises(ValueError, match="batch_ptr"):
        predictor(malformed)


@pytest.mark.parametrize("device_name", ("cpu", pytest.param("cuda", marks=pytest.mark.cuda)))
@pytest.mark.parametrize("validate_inputs", (False, True))
@pytest.mark.parametrize("invalid_cell", ("missing", "empty"))
def test_stress_predictor_rejects_missing_or_empty_cell_on_every_call(
    validate_inputs: bool, device_name: str, invalid_cell: str
) -> None:
    device = torch.device(device_name)
    model = SevenNetModel(
        SevenNetConfig(atomic_numbers=(1,), hidden_channels=4),
        device=device,
        validate_inputs=validate_inputs,
    ).eval()
    batch = {
        "atomic_numbers": torch.ones(2, dtype=torch.int32, device=device),
        "positions": torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], device=device),
        "edge_index": torch.tensor([[0, 1], [1, 0]], dtype=torch.int32, device=device),
        "edge_shifts": torch.zeros((2, 3), dtype=torch.int32, device=device),
        "batch_idx": torch.zeros(2, dtype=torch.int32, device=device),
        "batch_ptr": torch.tensor([0, 2], dtype=torch.int32, device=device),
        "cell": torch.eye(3, device=device).unsqueeze(0),
    }
    predictor = model.make_predictor(batch, PotentialRequest(("stress",)))
    predictor._runner = lambda *_args: pytest.fail("invalid stress geometry reached the runner")
    invalid_batch = dict(batch)
    if invalid_cell == "missing":
        invalid_batch.pop("cell")
    else:
        invalid_batch["cell"] = torch.empty((0, 3, 3), device=device)

    with pytest.raises(ValueError, match="geometry mode|cell"):
        predictor(invalid_batch)


@pytest.mark.cuda
def test_multimodal_predictor_checks_task_metadata_and_opt_in_range() -> None:
    model = SevenNetModel(
        SevenNetConfig(atomic_numbers=(1,), hidden_channels=4, task_names=("a", "b")),
        device="cuda",
    ).eval()
    batch = {
        "atomic_numbers": torch.ones(2, dtype=torch.int32, device="cuda"),
        "positions": torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], device="cuda"),
        "edge_index": torch.tensor([[0, 1], [1, 0]], dtype=torch.int32, device="cuda"),
        "edge_shifts": torch.zeros((2, 3), dtype=torch.int32, device="cuda"),
        "batch_idx": torch.zeros(2, dtype=torch.int32, device="cuda"),
        "batch_ptr": torch.tensor([0, 2], dtype=torch.int32, device="cuda"),
        "cell": torch.eye(3, device="cuda").unsqueeze(0),
    }
    request = PotentialRequest(("energy",))
    with pytest.raises(ValueError, match="task_index"):
        model.make_predictor(batch, request)
    checked_model = SevenNetModel(model.config, device="cuda", validate_inputs=True).eval()
    with pytest.raises(ValueError, match="\\[0, num_tasks\\)"):
        checked_model.make_predictor(
            {**batch, "task_index": torch.tensor(2, dtype=torch.int32, device="cuda")},
            request,
        )
    with pytest.raises(ValueError, match="device"):
        model.make_predictor(
            {**batch, "task_index": torch.tensor(0, dtype=torch.int32)},
            request,
        )


def test_multimodal_predictor_keeps_warm_task_values_live_without_scalar_reads(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class RejectScalarExtraction(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            if func == torch.ops.aten._local_scalar_dense.default:
                raise AssertionError("warm predictor extracted a task tensor scalar")
            return func(*args, **(kwargs or {}))

    model = SevenNetModel(
        SevenNetConfig(atomic_numbers=(1,), hidden_channels=4, task_names=("a", "b")),
        device="cpu",
    ).eval()
    batch = {
        "atomic_numbers": torch.ones(2, dtype=torch.int32),
        "positions": torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]),
        "edge_index": torch.tensor([[0, 1], [1, 0]], dtype=torch.int32),
        "edge_shifts": torch.zeros((2, 3)),
        "batch_idx": torch.zeros(2, dtype=torch.int32),
        "batch_ptr": torch.tensor([0, 2], dtype=torch.int32),
        "task_index": torch.tensor(0, dtype=torch.int32),
    }
    request = PotentialRequest()
    monkeypatch.setattr(
        shared_runners,
        "create_compiled_runner",
        lambda _model, *, fullgraph=False: lambda inputs, halo=None: {
            "energy": inputs["task_index"].to(torch.float64).reshape(1, 1)
        },
    )
    with pytest.raises(ValueError, match="task_index"):
        model.make_predictor(
            {key: value for key, value in batch.items() if key != "task_index"}, request
        )
    with pytest.raises(ValueError, match=r"native shape \[\]"):
        model.make_predictor({**batch, "task_index": torch.tensor([0], dtype=torch.int32)}, request)
    with pytest.raises(ValueError, match="device"):
        model.make_predictor(
            {**batch, "task_index": torch.tensor(0, dtype=torch.int32, device="meta")}, request
        )
    checked_model = SevenNetModel(
        SevenNetConfig(atomic_numbers=(1,), hidden_channels=4, task_names=("a", "b")),
        device="cpu",
        validate_inputs=True,
    ).eval()
    with pytest.raises(ValueError, match=r"\[0, num_tasks\)"):
        checked_model.make_predictor(
            {**batch, "task_index": torch.tensor(2, dtype=torch.int32)}, request
        )
    with pytest.raises(ValueError, match=r"\[0, num_tasks\)"):
        checked_model(_prepared({**batch, "task_index": torch.tensor(2, dtype=torch.int32)}))
    checked_predictor = checked_model.make_predictor(batch, request)
    with pytest.raises(ValueError, match=r"\[0, num_tasks\)"):
        checked_predictor({**batch, "task_index": torch.tensor(2, dtype=torch.int32)})
    with RejectScalarExtraction():
        predictor = model.make_predictor(batch, request)
        model.make_predictor({**batch, "task_index": torch.tensor(2, dtype=torch.int32)}, request)

    with RejectScalarExtraction():
        first = predictor(batch)["energy"]
        second = predictor({**batch, "task_index": torch.tensor(1, dtype=torch.int32)})["energy"]

    torch.testing.assert_close(first, torch.tensor([[0.0]], dtype=torch.float64))
    torch.testing.assert_close(second, torch.tensor([[1.0]], dtype=torch.float64))
