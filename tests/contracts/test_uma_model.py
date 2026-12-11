# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

"""Public UMA configuration, execution, and dense-merge contracts."""

from __future__ import annotations

import pytest
import torch

from nvalchemi_models.derivatives import resolve_outputs
from nvalchemi_models.geometry import coo_geometry
from nvalchemi_models.models.uma import UMAConfig, UMAModel
from nvalchemi_models.potentials import PotentialRequest


def _small_config(*, lmax: int = 1, mmax: int = 1) -> UMAConfig:
    return UMAConfig(
        element_table_size=10,
        sphere_channels=4,
        hidden_channels=3,
        num_interactions=1,
        num_experts=2,
        lmax=lmax,
        mmax=mmax,
        num_radial_basis=4,
        radial_mlp_hidden_channels=(5,),
        task_names=("test",),
        conditioning_slots=("unused", "test"),
        public_to_conditioning=(1,),
        readout_slots=("unused", "test"),
        public_to_readout=(1,),
        charge_min=-2,
        charge_max=2,
        charge_index_offset=2,
        spin_multiplicity_min=0,
        spin_multiplicity_max=2,
    )


def _inputs(*, empty_edges: bool = False) -> dict[str, torch.Tensor]:
    edge_pairs = (
        torch.empty((0, 2), dtype=torch.int32)
        if empty_edges
        else torch.tensor([[0, 1], [1, 0]], dtype=torch.int32)
    )
    return {
        "atomic_numbers": torch.tensor([1, 1], dtype=torch.int32),
        "positions": torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]),
        "edge_index": edge_pairs.mT,
        "batch_idx": torch.tensor([0, 0], dtype=torch.int32),
        "batch_ptr": torch.tensor([0, 2], dtype=torch.int32),
        "charge": torch.tensor([0], dtype=torch.int32),
        "spin": torch.tensor([0], dtype=torch.int32),
        "task_index": torch.tensor(0, dtype=torch.int32),
    }


def _prepared(inputs: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Prepare a canonical raw COO fixture through the public geometry helper."""
    mode = "independent_edges" if "edge_vectors" in inputs else "positions"
    core, _geometry = coo_geometry(inputs, mode=mode)
    return core


def _evaluate(
    model: UMAModel, inputs: dict[str, torch.Tensor]
) -> tuple[torch.Tensor, torch.Tensor]:
    """Evaluate the prepared core while retaining the prior tuple-shaped test oracle."""
    outputs = model(_prepared(inputs))
    return outputs["atomic_energies"], outputs["energy"].reshape(-1)


def test_forward_consumes_prepared_coo_mapping_and_returns_direct_energy_outputs() -> None:
    model = UMAModel(_small_config(), device="cpu").eval()
    inputs = _prepared(_inputs())

    outputs = model(inputs)

    assert tuple(outputs) == ("energy", "atomic_energies")
    assert outputs["energy"].shape == (1, 1)
    assert outputs["atomic_energies"].shape == (2,)
    assert "unmerged edges are grouped by system in batch_ptr order" in (
        model.spec.representation.assumptions
    )
    assert model.canonical_transforms.fullgraph_derivatives_required
    with pytest.raises(TypeError, match=r"forward\(\) got an unexpected keyword argument"):
        model(**_inputs())


def test_canonical_predictions_are_invariant_to_edge_roll() -> None:
    config = _small_config(lmax=4, mmax=2).model_copy(update={"num_interactions": 2})
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(23)
        model = UMAModel(config, device="cpu").eval()

    edges = torch.tensor([(i, j) for i in range(4) for j in range(4) if i != j], dtype=torch.int32)
    batch = {
        **_inputs(),
        "atomic_numbers": torch.tensor([1, 6, 8, 1], dtype=torch.int32),
        "positions": torch.tensor(
            [[0.1, 0.2, 0.3], [1.0, 0.4, 0.2], [0.3, 1.4, 0.8], [0.8, 0.7, 1.4]],
            dtype=torch.float32,
        ),
        "edge_index": edges.mT,
        "edge_shifts": torch.zeros((len(edges), 3), dtype=torch.int32),
        "batch_idx": torch.zeros(4, dtype=torch.int32),
        "batch_ptr": torch.tensor([0, 4], dtype=torch.int32),
        "cell": (4 * torch.eye(3, dtype=torch.float32)).unsqueeze(0),
    }
    outputs = ("energy", "forces", "stress")
    request = PotentialRequest(outputs)

    def predict():
        inputs, geometry = coo_geometry(batch, forces=True, stress=True)
        return resolve_outputs(
            model(inputs), geometry, request, spec=model.spec, create_graph=False, inputs=inputs
        )

    zero_roll = predict()

    roll = torch.linspace(0.3, 5.8, len(edges))
    roll_injected = False

    def inject_edge_roll(_rotation, args):
        nonlocal roll_injected
        vectors, gamma = args
        assert gamma is None
        roll_injected = True
        return vectors, roll.to(vectors)

    with model.backbone.wigner_rotation.register_forward_pre_hook(inject_edge_roll):
        nonzero_roll = predict()

    assert roll_injected
    for name in outputs:
        torch.testing.assert_close(nonzero_roll[name], zero_roll[name], rtol=1e-5, atol=1e-6)


def test_config_uses_identity_calibration_and_checks_spectral_relationships() -> None:
    defaults = UMAConfig()
    assert defaults.task_names == ("default",)
    assert defaults.conditioning_slots == ("default",)
    assert defaults.public_to_conditioning == (0,)
    assert defaults.readout_slots == ("default",)
    assert defaults.public_to_readout == (0,)
    assert defaults.energy_scale == ()
    assert defaults.system_energy_offset == ()
    assert defaults.task_index("default") == 0
    with pytest.raises(ValueError, match="unknown UMA task"):
        defaults.task_index("missing")

    config = UMAConfig(
        task_names=("one", "two"),
        conditioning_slots=("one", "two"),
        public_to_conditioning=(0, 1),
        readout_slots=("one", "two"),
        public_to_readout=(0, 1),
    )
    assert config.energy_scale == ()
    assert config.system_energy_offset == ()
    assert UMAConfig.model_validate(config.model_dump(mode="python")) == config
    assert config.composition_dropout == 0.1
    assert config.mole_dropout == 0.05
    assert config.random_gamma is True
    assert config.charge_balanced_channels == (0, 1, 2)
    assert config.task_index("two") == 1
    with pytest.raises(ValueError, match="unknown UMA task"):
        config.task_index("missing")

    with pytest.raises(ValueError, match="mmax"):
        UMAConfig(lmax=1, mmax=2)
    with pytest.raises(ValueError, match="at least 3"):
        UMAConfig(sphere_channels=2)
    unbalanced_config = UMAConfig(charge_balanced_channels=())
    assert unbalanced_config.charge_balanced_channels == ()
    with pytest.raises(ValueError, match=r"empty or \(0, 1, 2\)"):
        UMAConfig(charge_balanced_channels=(1, 2))
    assert UMAConfig(sphere_channels=2, charge_balanced_channels=()).sphere_channels == 2
    with pytest.raises(ValueError, match="Extra inputs are not permitted"):
        UMAConfig(unrecognized_field=True)


def test_config_serializes_the_accepted_vocabulary() -> None:
    config = UMAConfig(
        element_table_size=3,
        num_interactions=5,
        num_radial_basis=7,
        task_names=("one", "two"),
        conditioning_slots=("shared",),
        public_to_conditioning=(0, 0),
        readout_slots=("shared",),
        public_to_readout=(0, 0),
        energy_scale=(1.25, 0.75),
        system_energy_offset=(0.5, -0.25),
        self_atomic_energies=((0.0, 1.0, 2.0), (3.0, 4.0, 5.0)),
    )
    serialized = config.model_dump(mode="python")
    renamed_fields = {
        "element_table_size",
        "num_interactions",
        "num_radial_basis",
        "task_names",
        "energy_scale",
        "system_energy_offset",
        "self_atomic_energies",
    }
    obsolete_fields = {
        "max_num_elements",
        "num_layers",
        "num_distance_basis",
        "public_tasks",
        "output_scales",
        "output_offsets",
        "element_references",
    }

    assert renamed_fields <= serialized.keys()
    assert not obsolete_fields & serialized.keys()
    assert UMAConfig.model_validate(serialized) == config


@pytest.mark.parametrize(
    "obsolete_field",
    (
        "max_num_elements",
        "num_layers",
        "num_distance_basis",
        "public_tasks",
        "output_scales",
        "output_offsets",
        "element_references",
    ),
)
def test_config_rejects_obsolete_field_names(obsolete_field: str) -> None:
    with pytest.raises(ValueError, match="Extra inputs are not permitted"):
        UMAConfig.model_validate({obsolete_field: ()})


def test_radial_endpoint_validates_basis_count_and_constructs_at_boundaries() -> None:
    with pytest.raises(ValueError, match="radial_endpoint='include'.*at least two"):
        UMAConfig(num_radial_basis=1, radial_endpoint="include")

    for endpoint, basis_count in (("include", 2), ("exclude", 1)):
        config = _small_config().model_copy(
            update={"radial_endpoint": endpoint, "num_radial_basis": basis_count}
        )
        assert config.num_radial_basis == basis_count
        assert config.radial_endpoint == endpoint
        model = UMAModel(config, device="cpu")
        assert model.config == config


@pytest.mark.parametrize(
    ("hidden_channels", "num_experts", "router_width"),
    ((128, 32, 64), (7, 3, 6)),
)
def test_routing_width_tracks_expert_count_independently_of_block_width(
    hidden_channels: int, num_experts: int, router_width: int
) -> None:
    config = UMAConfig(
        element_table_size=10,
        sphere_channels=4,
        hidden_channels=hidden_channels,
        num_interactions=1,
        num_experts=num_experts,
        lmax=0,
        mmax=0,
        num_radial_basis=2,
        radial_mlp_hidden_channels=(3,),
    )
    model = UMAModel(config, device="cpu")
    routing_mlp = model.backbone.routing_mlp

    assert routing_mlp is not None
    assert routing_mlp[0].out_features == router_width
    assert routing_mlp[2].in_features == router_width
    assert routing_mlp[2].out_features == router_width
    assert routing_mlp[4].in_features == router_width
    assert routing_mlp[4].out_features == num_experts


@pytest.mark.parametrize("lmax", (2, 4))
def test_model_construction_uses_float32_with_float64_default_dtype(lmax: int) -> None:
    previous_dtype = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.float64)
        config = _small_config().model_copy(
            update={"self_atomic_energies": ((0.0,) * 10,), "system_energy_offset": (0.25,)}
        )
        model = UMAModel(config, device="cpu")
        rank2_config = _small_config(lmax=lmax, mmax=1).model_copy(
            update={"self_atomic_energies": ((0.0,) * 10,), "system_energy_offset": (0.25,)}
        )
        rank2_model = UMAModel(rank2_config, device="cpu")
    finally:
        torch.set_default_dtype(previous_dtype)

    assert torch.get_default_dtype() == previous_dtype
    assert all(parameter.dtype == torch.float32 for parameter in model.parameters())
    assert model.energy_head.reference is not None
    assert model.energy_head.reference.dtype == torch.float64
    assert model.energy_head.graph_offset is not None
    assert model.energy_head.graph_offset.dtype == torch.float64
    assert rank2_model.backbone.wigner_rotation._rank2_basis.dtype == torch.float64


def test_conditioning_defaults_resolve_by_public_task_and_validate_overrides() -> None:
    base = _small_config().model_dump(mode="python")
    task_fields = {
        "task_names": ("omol", "omat", "scratch"),
        "conditioning_slots": ("omol", "omat", "scratch"),
        "public_to_conditioning": (0, 1, 2),
        "readout_slots": ("omol", "omat", "scratch"),
        "public_to_readout": (0, 1, 2),
        "default_charge": (),
        "default_spin_multiplicity": (),
    }
    resolved = UMAConfig(**{**base, **task_fields})
    assert resolved.default_charge == (0, 0, 0)
    assert resolved.default_spin_multiplicity == (1, 0, 0)
    assert resolved.model_dump(mode="json")["default_spin_multiplicity"] == [1, 0, 0]
    for field in ("default_charge", "default_spin_multiplicity"):
        for empty_table in ([], ()):
            empty_resolved = UMAConfig(**{**base, **task_fields, field: empty_table})
            assert len(getattr(empty_resolved, field)) == 3

    overridden = UMAConfig(
        **{
            **base,
            **task_fields,
            "default_charge": (2, -1, 0),
            "default_spin_multiplicity": (2, 1, 0),
        }
    )
    assert overridden.default_charge == (2, -1, 0)
    assert overridden.default_spin_multiplicity == (2, 1, 0)
    with pytest.raises(ValueError, match="one value per public task"):
        UMAConfig(**{**base, **task_fields, "default_charge": (0, 1)})
    with pytest.raises(ValueError, match="default_spin_multiplicity values"):
        UMAConfig(
            **{
                **base,
                **task_fields,
                "default_charge": (0, 0, 0),
                "default_spin_multiplicity": (1, 0, 101),
            }
        )


def test_omitted_conditioning_uses_defaults_while_explicit_zero_remains_zero() -> None:
    config = _small_config().model_copy(
        update={"default_charge": (1,), "default_spin_multiplicity": (2,)}
    )
    model = UMAModel(config, device="cpu").eval()
    omitted = _inputs()
    omitted.pop("charge")
    omitted.pop("spin")

    default_energy = _evaluate(model, omitted)[1]
    zero_energy = _evaluate(
        model,
        {
            **omitted,
            "charge": torch.tensor([0], dtype=torch.int32),
            "spin": torch.tensor([0], dtype=torch.int32),
        },
    )[1]

    assert not torch.equal(default_energy, zero_energy)


@pytest.mark.parametrize("field", ("default_charge", "default_spin_multiplicity"))
@pytest.mark.parametrize("invalid_table", (None, False, 0, "", {}))
def test_conditioning_defaults_reject_non_table_values(field: str, invalid_table: object) -> None:
    with pytest.raises(ValueError):
        UMAConfig(**{**_small_config().model_dump(mode="python"), field: invalid_table})


@pytest.mark.parametrize("field", ("default_charge", "default_spin_multiplicity"))
def test_conditioning_defaults_reject_boolean_entries(field: str) -> None:
    config = _small_config().model_dump(mode="python")
    with pytest.raises(ValueError):
        UMAConfig(**{**config, field: (True,)})


def test_uma_config_caps_spectral_degree_at_four() -> None:
    with pytest.raises(ValueError, match="lmax <= 4"):
        UMAConfig(lmax=5, mmax=1)


def test_public_constructor_starts_unmerged() -> None:
    model = UMAModel(_small_config(), device="cpu")
    assert model.representation == "unmerged"
    assert model.is_merged is False
    assert model.merge_conditioning is None
    with pytest.raises(AttributeError):
        model.representation = "merged"


@pytest.mark.parametrize(("lmax", "mmax"), [(0, 0), (2, 0), (2, 1), (3, 3), (4, 0), (4, 2), (4, 4)])
def test_backbone_supports_zero_and_rectangular_m_layouts(lmax: int, mmax: int) -> None:
    model = UMAModel(_small_config(lmax=lmax, mmax=mmax), device="cpu").eval()
    atomic_energy, total_energy = _evaluate(model, _inputs())
    assert atomic_energy.shape == (2,)
    assert total_energy.shape == (1,)
    assert torch.isfinite(atomic_energy).all()
    assert torch.isfinite(total_energy).all()


def test_charge_balancing_modes_are_observable_and_native_default_is_preserved() -> None:
    balanced_config = _small_config(lmax=0, mmax=0)
    unbalanced_config = balanced_config.model_copy(update={"charge_balanced_channels": ()})
    torch.manual_seed(712)
    balanced_model = UMAModel(balanced_config, device="cpu").eval()
    torch.manual_seed(712)
    unbalanced_model = UMAModel(unbalanced_config, device="cpu").eval()
    inputs = {**_inputs(), "charge": torch.tensor([1], dtype=torch.int32)}

    balanced_energy = _evaluate(balanced_model, inputs)[1]
    unbalanced_energy = _evaluate(unbalanced_model, inputs)[1]

    assert UMAConfig().charge_balanced_channels == (0, 1, 2)
    assert torch.isfinite(balanced_energy).all() and torch.isfinite(unbalanced_energy).all()
    assert not torch.equal(balanced_energy, unbalanced_energy)


def test_prepared_core_requires_canonical_int32_indices() -> None:
    model = UMAModel(_small_config(), device="cpu", validate_inputs=False).eval()
    prepared = _prepared(_inputs())
    prepared["edge_index"] = prepared["edge_index"].to(torch.int64)

    with pytest.raises(ValueError, match="edge_index must be int32"):
        model(prepared)


@pytest.mark.parametrize("dtype", (torch.float32, torch.float64))
def test_position_geometry_rejects_floating_lattice_shifts(dtype: torch.dtype) -> None:
    periodic = _inputs()
    periodic["cell"] = torch.eye(3).reshape(1, 3, 3)
    periodic["edge_shifts"] = torch.zeros((2, 3), dtype=dtype)

    with pytest.raises(ValueError, match="lattice shifts with cell must have an integer dtype"):
        _prepared(periodic)


@pytest.mark.parametrize("field", ("edge_index", "batch_idx", "batch_ptr"))
def test_prepared_core_requires_int32_graph_indices(field: str) -> None:
    model = UMAModel(_small_config(), device="cpu", validate_inputs=True).eval()
    inputs = _inputs()
    inputs[field] = inputs[field].to(torch.int64)

    with pytest.raises(ValueError, match="must be int32"):
        _evaluate(model, inputs)


@pytest.mark.parametrize(
    ("field", "value"),
    (
        ("charge", torch.tensor([0], dtype=torch.int64)),
        ("spin", torch.tensor([0], dtype=torch.float32)),
        ("charge", torch.tensor([[0]], dtype=torch.int32)),
        ("spin", torch.tensor([[0]], dtype=torch.int32)),
    ),
)
def test_prepared_core_requires_native_int32_conditioning(field: str, value: torch.Tensor) -> None:
    model = UMAModel(_small_config(), device="cpu").eval()
    with pytest.raises(ValueError, match=rf"{field} must be int32 \[B\]"):
        _evaluate(model, {**_inputs(), field: value})


def _three_system_inputs(*, edge_pairs: list[list[int]]) -> dict[str, torch.Tensor]:
    return {
        "atomic_numbers": torch.tensor([1, 8, 1, 1, 8, 1], dtype=torch.int32),
        "positions": torch.tensor(
            [
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 0.0, 0.0],
                [1.2, 0.0, 0.0],
                [0.0, 0.0, 0.0],
                [0.9, 0.3, 0.0],
            ]
        ),
        "edge_index": torch.tensor(edge_pairs, dtype=torch.int32).reshape(-1, 2).mT,
        "batch_idx": torch.tensor([0, 0, 1, 1, 2, 2], dtype=torch.int32),
        "batch_ptr": torch.tensor([0, 2, 4, 6], dtype=torch.int32),
        "charge": torch.zeros(3, dtype=torch.int32),
        "spin": torch.zeros(3, dtype=torch.int32),
        "task_index": torch.tensor(0, dtype=torch.int32),
    }


@pytest.mark.parametrize(
    ("edges", "expected_pointer"),
    (
        ([[0, 1], [1, 0], [4, 5], [5, 4]], [0, 2, 2, 4]),
        ([], [0, 0, 0, 0]),
    ),
    ids=("empty_edge_system", "zero_edges"),
)
def test_edge_pointer_is_computed_from_sorted_edges(
    edges: list[list[int]], expected_pointer: list[int]
) -> None:
    model = UMAModel(_small_config(), device="cpu").eval()
    inputs = _three_system_inputs(edge_pairs=edges)
    captured: list[torch.Tensor] = []
    handle = model.backbone.blocks[0].register_forward_pre_hook(
        lambda _module, args: captured.append(args[-1].clone())
    )
    try:
        _evaluate(model, inputs)
    finally:
        handle.remove()

    # Reference: cumulative per-system edge counts, counted on the host.
    sources = inputs["edge_index"][0].tolist()
    systems = inputs["batch_idx"].tolist()
    counts = [sum(systems[source] == system for source in sources) for system in range(3)]
    reference = torch.tensor([0, *torch.tensor(counts).cumsum(0).tolist()], dtype=torch.int32)

    assert len(captured) == 1
    assert captured[0].dtype == torch.int32
    assert captured[0].tolist() == expected_pointer
    assert torch.equal(captured[0], reference)


def test_validate_inputs_rejects_empty_or_nonmonotonic_structure_segments() -> None:
    model = UMAModel(_small_config(), device="cpu", validate_inputs=True).eval()
    empty_first = _inputs()
    empty_first.update(
        batch_ptr=torch.tensor([0, 0, 2], dtype=torch.int32),
        charge=torch.tensor([0, 0], dtype=torch.int32),
        spin=torch.tensor([0, 0], dtype=torch.int32),
    )
    with pytest.raises(ValueError, match="strictly increasing"):
        _evaluate(model, empty_first)

    nonmonotonic = {
        "atomic_numbers": torch.tensor([1, 1, 1, 1], dtype=torch.int32),
        "positions": torch.zeros((4, 3)),
        "edge_index": torch.empty((2, 0), dtype=torch.int32),
        "batch_idx": torch.tensor([0, 0, 2, 2], dtype=torch.int32),
        "batch_ptr": torch.tensor([0, 3, 2, 4], dtype=torch.int32),
        "charge": torch.tensor([0, 0, 0], dtype=torch.int32),
        "spin": torch.tensor([0, 0, 0], dtype=torch.int32),
        "task_index": torch.tensor(0, dtype=torch.int32),
    }
    with pytest.raises(ValueError, match="strictly increasing"):
        _evaluate(model, nonmonotonic)


def test_cheap_shape_check_requires_at_least_one_atom_per_structure() -> None:
    model = UMAModel(_small_config(), device="cpu").eval()
    inputs = {
        "atomic_numbers": torch.tensor([1], dtype=torch.int32),
        "positions": torch.zeros((1, 3)),
        "edge_index": torch.empty((2, 0), dtype=torch.int32),
        "batch_idx": torch.tensor([0], dtype=torch.int32),
        "batch_ptr": torch.tensor([0, 0, 1], dtype=torch.int32),
        "charge": torch.tensor([0, 0], dtype=torch.int32),
        "spin": torch.tensor([0, 0], dtype=torch.int32),
        "task_index": torch.tensor(0, dtype=torch.int32),
    }
    with pytest.raises(ValueError, match="at least one atom per structure"):
        _evaluate(model, inputs)


def test_runner_converts_declared_charge_and_spin_sources_to_native_int32() -> None:
    model = UMAModel(_small_config(), device="cpu", validate_inputs=True).eval()
    base = _inputs()
    request = PotentialRequest(("energy",))
    expected = _evaluate(
        model,
        {
            **base,
            "charge": torch.tensor([2], dtype=torch.int32),
            "spin": torch.tensor([1], dtype=torch.int32),
        },
    )[1]
    raw = {
        **base,
        "charge": torch.tensor([2], dtype=torch.int64),
        "spin": torch.tensor([1], dtype=torch.int32),
    }
    convertible = {
        **base,
        "charge": torch.tensor([[2.0]], dtype=torch.float64),
        "spin": torch.tensor([1], dtype=torch.int64),
    }

    with pytest.raises(ValueError, match="charge must use native dtype"):
        model.make_predictor(base, request, freeze_parameters=False)(raw)

    converted = model.make_predictor(
        base,
        request,
        auto_convert_inputs=True,
        freeze_parameters=False,
    )(convertible)
    torch.testing.assert_close(converted["energy"].reshape(-1), expected)

    trained = model.make_training_runner(base, request, auto_convert_inputs=True)(convertible)
    torch.testing.assert_close(trained["energy"].reshape(-1), expected)
    assert trained["energy"].requires_grad

    for field, value in (("charge", 3), ("spin", 2)):
        with pytest.raises(ValueError, match="outside the configured range"):
            model.make_predictor(base, request, auto_convert_inputs=True)(
                {**base, field: torch.tensor([value], dtype=torch.int64)}
            )


def test_checked_conditioning_rejects_original_fractional_and_nonfinite_values() -> None:
    model = UMAModel(_small_config(), device="cpu", validate_inputs=False).eval()
    base = _inputs()
    predictor = model.make_predictor(base, PotentialRequest(("energy",)), auto_convert_inputs=True)
    for field, value in (("charge", 0.5), ("spin", 0.5), ("charge", float("inf"))):
        with pytest.raises(ValueError, match="integral|finite"):
            predictor({**base, field: torch.tensor([value], dtype=torch.float64)})

    with pytest.raises(ValueError, match="not representable in torch.int32"):
        predictor({**base, "charge": torch.tensor([2**40], dtype=torch.int64)})


def test_uma_execution_rejects_autocast_and_preserves_integer_lattice_shifts() -> None:
    config = _small_config().model_copy(
        update={"self_atomic_energies": ((0.25,) * 10,), "system_energy_offset": (0.5,)}
    )
    model = UMAModel(config, device="cpu").eval()
    assert model.energy_head.reference is not None
    assert model.energy_head.reference.dtype == torch.float64
    assert model.energy_head.graph_offset is not None
    assert model.energy_head.graph_offset.dtype == torch.float64
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        with pytest.raises(RuntimeError, match="does not support autocast"):
            _evaluate(model, _inputs())

    periodic = _inputs()
    periodic["cell"] = torch.eye(3).reshape(1, 3, 3)
    periodic["edge_shifts"] = torch.zeros((2, 3), dtype=torch.int32)
    _, energy = _evaluate(model, periodic)
    assert energy.dtype == torch.float64


def test_cpu_model_ignores_cuda_autocast() -> None:
    model = UMAModel(_small_config(), device="cpu").eval()
    arguments = _inputs()
    expected = _evaluate(model, arguments)
    previous = torch.is_autocast_enabled("cuda")
    try:
        torch.set_autocast_enabled("cuda", True)
        observed = _evaluate(model, arguments)
    finally:
        torch.set_autocast_enabled("cuda", previous)

    for actual, reference in zip(observed, expected, strict=True):
        torch.testing.assert_close(actual, reference, rtol=0, atol=0)


def test_consumed_neural_buffer_cast_is_rejected_before_public_forward() -> None:
    model = UMAModel(_small_config(), device="cpu", validate_inputs=True).eval()
    parameter_dtypes = tuple(parameter.dtype for parameter in model.parameters())
    centers = model.backbone.distance_expansion.centers
    model.backbone.distance_expansion.centers = centers.to(dtype=torch.float64)

    assert tuple(parameter.dtype for parameter in model.parameters()) == parameter_dtypes
    assert model.backbone.distance_expansion.centers.dtype == torch.float64
    with pytest.raises(
        TypeError,
        match="neural buffers require float32.*distance_expansion.centers",
    ):
        _evaluate(model, _inputs())


def test_model_forward_remains_usable_after_rejected_direct_cast() -> None:
    model = UMAModel(_small_config(), device="cpu", validate_inputs=True)
    with pytest.raises(ValueError, match="float32 neural state"):
        model.double()
    _, energy = _evaluate(model, _inputs())
    assert energy.dtype == torch.float64


def test_eval_routes_use_normalized_composition_across_atom_counts_and_batches() -> None:
    model = UMAModel(_small_config(), device="cpu").eval()
    charge = torch.tensor([0], dtype=torch.int32)
    spin_multiplicity = torch.tensor([1], dtype=torch.int32)
    task_index = torch.tensor(0, dtype=torch.int32)
    formulas = (
        torch.tensor([1, 8, 8, 8], dtype=torch.int32),
        torch.tensor([1, 1, 8, 8, 8, 8, 8, 8], dtype=torch.int32),
        torch.tensor([1, 1, 1, 1, *([8] * 12)], dtype=torch.int32),
    )
    routes = [
        model.backbone.merge_coefficients(atoms, charge, spin_multiplicity, task_index)
        for atoms in formulas
    ]
    for route in routes[1:]:
        torch.testing.assert_close(route, routes[0], atol=2e-7, rtol=2e-7)

    two_graphs = torch.cat((formulas[1], formulas[1]))
    batch = torch.arange(2, dtype=torch.int32).repeat_interleave(formulas[1].numel())
    batch_ptr = torch.tensor([0, formulas[1].numel(), two_graphs.numel()], dtype=torch.int32)
    batched_conditioning = model.backbone.system_embedding(
        torch.zeros(2, dtype=torch.int32),
        torch.ones(2, dtype=torch.int32),
        task_index,
    )
    batched_routes = model.backbone.routing_coefficients(
        two_graphs, batch, batch_ptr, batched_conditioning
    )
    torch.testing.assert_close(batched_routes, routes[1].expand(2, -1), atol=2e-7, rtol=2e-7)

    merged = model.merge_mole(
        atomic_numbers=formulas[0],
        charge=torch.tensor(0, dtype=torch.int32),
        spin=torch.tensor(0, dtype=torch.int32),
        task_index=task_index,
    )
    for num_graphs in (1, 2):
        atom_count = formulas[1].numel()
        atomic_numbers = formulas[1].repeat(num_graphs)
        arguments = {
            "atomic_numbers": atomic_numbers,
            "positions": torch.zeros((atomic_numbers.numel(), 3)),
            "edge_index": torch.empty((2, 0), dtype=torch.int32),
            "batch_idx": torch.arange(num_graphs, dtype=torch.int32).repeat_interleave(atom_count),
            "batch_ptr": torch.arange(num_graphs + 1, dtype=torch.int32) * atom_count,
            "charge": torch.zeros(num_graphs, dtype=torch.int32),
            "spin": torch.zeros(num_graphs, dtype=torch.int32),
            "task_index": task_index,
        }
        expected = _evaluate(model, arguments)
        observed = _evaluate(merged, arguments)
        for result, reference in zip(observed, expected, strict=True):
            torch.testing.assert_close(result, reference, atol=2e-6, rtol=2e-6)


def test_composition_dropout_route_matches_seeded_count_reduction_including_empty_group() -> None:
    config = _small_config().model_copy(update={"composition_dropout": 0.5, "mole_dropout": 0.0})
    model = UMAModel(config, device="cpu").train()
    atomic_numbers = torch.tensor([1, 1, 1, 1], dtype=torch.int32)
    batch = torch.tensor([0, 0, 2, 2], dtype=torch.int32)
    batch_ptr = torch.tensor([0, 2, 2, 4], dtype=torch.int32)
    charge = torch.zeros(3, dtype=torch.int32)
    spin = torch.ones(3, dtype=torch.int32)
    task_index = torch.tensor(0, dtype=torch.int32)
    system_embedding = model.backbone.system_embedding(charge, spin, task_index)

    seed = 0
    while True:
        torch.manual_seed(seed)
        keep = torch.rand(atomic_numbers.shape[0]) >= config.composition_dropout
        if bool(keep[:2].any()) != bool(keep[2:].any()):
            break
        seed += 1

    torch.manual_seed(seed)
    actual = model.backbone.routing_coefficients(atomic_numbers, batch, batch_ptr, system_embedding)

    torch.manual_seed(seed)
    expected_keep = (torch.rand(atomic_numbers.shape[0]) >= config.composition_dropout).to(
        system_embedding.dtype
    )
    atom_composition = model.backbone.composition_embedding(atomic_numbers)
    weighted = atom_composition * expected_keep[:, None]
    composition_sum = atom_composition.new_zeros(
        (system_embedding.shape[0], atom_composition.shape[-1])
    )
    composition_sum = composition_sum.index_add(0, batch, weighted)
    denominator = system_embedding.new_zeros((system_embedding.shape[0], 1)).index_add(
        0, batch, expected_keep[:, None]
    )
    composition = composition_sum / denominator.clamp_min(1)
    expected = model.backbone._route_from_composition(composition, system_embedding)

    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert torch.count_nonzero(composition[1]) == 0
    parameters = tuple(model.backbone.composition_embedding.parameters()) + tuple(
        model.backbone.routing_mlp.parameters()
    )
    actual_gradients = torch.autograd.grad(
        actual.square().sum(), parameters, retain_graph=True, allow_unused=True
    )
    expected_gradients = torch.autograd.grad(expected.square().sum(), parameters, allow_unused=True)
    for actual_gradient, expected_gradient in zip(
        actual_gradients, expected_gradients, strict=True
    ):
        if actual_gradient is None or expected_gradient is None:
            assert actual_gradient is expected_gradient
        else:
            torch.testing.assert_close(actual_gradient, expected_gradient, rtol=0, atol=0)


def test_composition_without_dropout_uses_unweighted_means_without_consuming_rng() -> None:
    config = _small_config().model_copy(update={"composition_dropout": 0.0, "mole_dropout": 0.0})
    model = UMAModel(config, device="cpu").train()
    atomic_numbers = torch.tensor([1, 8, 1], dtype=torch.int32)
    batch = torch.tensor([0, 0, 2], dtype=torch.int32)
    batch_ptr = torch.tensor([0, 2, 2, 3], dtype=torch.int32)
    charge = torch.zeros(3, dtype=torch.int32)
    spin = torch.ones(3, dtype=torch.int32)
    task_index = torch.tensor(0, dtype=torch.int32)
    system_embedding = model.backbone.system_embedding(charge, spin, task_index)

    rng_before = torch.get_rng_state()
    actual = model.backbone.routing_coefficients(atomic_numbers, batch, batch_ptr, system_embedding)
    assert torch.equal(torch.get_rng_state(), rng_before)

    atom_composition = model.backbone.composition_embedding(atomic_numbers)
    composition_sum = atom_composition.new_zeros((3, atom_composition.shape[-1]))
    composition_sum = composition_sum.index_add(0, batch, atom_composition)
    denominator = (batch_ptr[1:] - batch_ptr[:-1]).to(system_embedding.dtype)[:, None]
    composition = composition_sum / denominator.clamp_min(1)
    expected = model.backbone._route_from_composition(composition, system_embedding)

    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    parameters = tuple(model.backbone.composition_embedding.parameters()) + tuple(
        model.backbone.routing_mlp.parameters()
    )
    actual_gradients = torch.autograd.grad(
        actual.square().sum(), parameters, retain_graph=True, allow_unused=True
    )
    expected_gradients = torch.autograd.grad(expected.square().sum(), parameters, allow_unused=True)
    for actual_gradient, expected_gradient in zip(
        actual_gradients, expected_gradients, strict=True
    ):
        if actual_gradient is None or expected_gradient is None:
            assert actual_gradient is expected_gradient
        else:
            torch.testing.assert_close(actual_gradient, expected_gradient, rtol=0, atol=0)


@pytest.mark.parametrize("empty_edges", [False, True])
def test_public_forward_returns_finite_fp64_energy_and_force(empty_edges: bool) -> None:
    # Build the ordinary model and specialize it through the public merge API.
    source = UMAModel(_small_config(), device="cpu").eval()
    merged = source.merge_mole(
        atomic_numbers=torch.tensor([1, 1], dtype=torch.int32),
        charge=torch.tensor(0, dtype=torch.int32),
        spin=torch.tensor(0, dtype=torch.int32),
        task_index=torch.tensor(0, dtype=torch.int32),
    )
    args = _inputs(empty_edges=empty_edges)
    args["positions"] = args["positions"].requires_grad_()
    atomic_energy, total_energy = _evaluate(merged, args)

    assert atomic_energy.shape == (2,)
    assert total_energy.shape == (1,)
    assert atomic_energy.dtype == total_energy.dtype == torch.float64
    assert torch.isfinite(atomic_energy).all()
    assert torch.isfinite(total_energy).all()
    forces = -torch.autograd.grad(total_energy.sum(), args["positions"])[0]
    assert forces.shape == (2, 3)
    assert torch.isfinite(forces).all()
    if empty_edges:
        torch.testing.assert_close(forces, torch.zeros_like(forces))


@pytest.mark.parametrize(("lmax", "mmax"), ((1, 1), (4, 2)))
def test_merge_from_training_model_preserves_source_and_matches_eval_route(
    tmp_path, lmax: int, mmax: int
) -> None:
    source = UMAModel(_small_config(lmax=lmax, mmax=mmax), device="cpu").train()
    original_training = source.training
    original_trainability = tuple(parameter.requires_grad for parameter in source.parameters())
    merged = source.merge_mole(
        atomic_numbers=torch.tensor([1, 1], dtype=torch.int32),
        charge=torch.tensor(0, dtype=torch.int32),
        spin=torch.tensor(0, dtype=torch.int32),
        task_index=torch.tensor(0, dtype=torch.int32),
    )

    assert source.training is original_training
    assert (
        tuple(parameter.requires_grad for parameter in source.parameters()) == original_trainability
    )
    assert merged.training is False
    assert all(not parameter.requires_grad for parameter in merged.parameters())
    assert merged.representation == "merged"

    source.eval()
    args = _inputs()
    expected = _evaluate(source, args)
    unmerged_checkpoint = tmp_path / "unmerged-uma.safetensors"
    source.save_checkpoint(unmerged_checkpoint)
    restored = UMAModel.from_checkpoint(unmerged_checkpoint, device="cpu").eval()
    for result, reference in zip(_evaluate(restored, args), expected, strict=True):
        torch.testing.assert_close(result, reference, rtol=0, atol=0)
    observed = _evaluate(merged, args)
    for result, reference in zip(observed, expected, strict=True):
        torch.testing.assert_close(result, reference, rtol=1e-5, atol=1e-6)

    checkpoint = tmp_path / "merged-uma.safetensors"
    merged.save_checkpoint(checkpoint)
    loaded = UMAModel.from_checkpoint(checkpoint, device="cpu")
    assert loaded.representation == "merged"
    assert loaded.training is False
    for result, reference in zip(_evaluate(loaded, args), expected, strict=True):
        torch.testing.assert_close(result, reference, rtol=1e-5, atol=1e-6)


def test_merge_preserves_unmerged_efs_and_parameter_gradients() -> None:
    source = UMAModel(_small_config(), device="cpu").eval()

    def evaluate_source() -> tuple[tuple[torch.Tensor, ...], tuple[torch.Tensor | None, ...]]:
        inputs = _inputs()
        inputs["positions"] = inputs["positions"].clone().requires_grad_()
        inputs["cell"] = torch.eye(3, dtype=torch.float32).unsqueeze(0) * 3
        inputs["edge_shifts"] = torch.zeros((2, 3), dtype=torch.int32)
        prepared, geometry = coo_geometry(inputs, forces=True, stress=True)
        energy = source(prepared)["energy"]
        assert geometry._position_target is not None and geometry._strain_target is not None
        position_gradient, strain_gradient = torch.autograd.grad(
            energy.sum(),
            (geometry._position_target, geometry._strain_target),
            create_graph=True,
            retain_graph=True,
        )
        forces = -position_gradient
        stress = strain_gradient / torch.det(inputs["cell"]).abs().view(-1, 1, 1)
        loss = energy.square().sum() + forces.square().sum() + stress.square().sum()
        parameters = tuple(
            parameter for parameter in source.parameters() if parameter.requires_grad
        )
        gradients = torch.autograd.grad(loss, parameters, allow_unused=True)
        outputs = tuple(value.detach() for value in (energy, forces, stress))
        detached_gradients = tuple(
            None if gradient is None else gradient.detach() for gradient in gradients
        )
        return outputs, detached_gradients

    before, gradients_before = evaluate_source()
    merged = source.merge_mole(
        atomic_numbers=torch.tensor([1, 1], dtype=torch.int32),
        charge=torch.tensor(0, dtype=torch.int32),
        spin=torch.tensor(0, dtype=torch.int32),
        task_index=torch.tensor(0, dtype=torch.int32),
    )
    assert merged.training is False
    assert all(not parameter.requires_grad for parameter in merged.parameters())

    after, gradients_after = evaluate_source()
    for actual, expected in zip(after, before, strict=True):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    for actual, expected in zip(gradients_after, gradients_before, strict=True):
        if actual is None or expected is None:
            assert actual is expected
        else:
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize(
    ("charge", "task_index", "message"),
    [
        (3, 0, "merge conditioning charge is outside the configured range"),
        (0, 1, "task_index is outside the public task table"),
    ],
)
def test_merge_rejects_conditioning_outside_model_config(
    charge: int,
    task_index: int,
    message: str,
) -> None:
    source = UMAModel(_small_config(), device="cpu").eval()
    with pytest.raises(ValueError, match=message):
        source.merge_mole(
            atomic_numbers=torch.tensor([1, 1], dtype=torch.int32),
            charge=torch.tensor(charge, dtype=torch.int32),
            spin=torch.tensor(0, dtype=torch.int32),
            task_index=torch.tensor(task_index, dtype=torch.int32),
        )


@pytest.mark.parametrize(
    ("spin_dtype", "spin_value", "spin_multiplicity_max"),
    (
        (torch.int8, 127, 128),
        (torch.bfloat16, 256, 257),
    ),
)
def test_merge_increments_source_spin_after_conversion_to_metadata_dtype(
    spin_dtype: torch.dtype,
    spin_value: int,
    spin_multiplicity_max: int,
) -> None:
    config = _small_config().model_copy(update={"spin_multiplicity_max": spin_multiplicity_max})
    source = UMAModel(config, device="cpu", validate_inputs=True).eval()
    exemplar = torch.tensor([1, 1], dtype=torch.int32)
    task_index = torch.tensor(0, dtype=torch.int32)

    converted_spin = source.merge_mole(
        atomic_numbers=exemplar,
        charge=torch.tensor(0, dtype=spin_dtype),
        spin=torch.tensor(spin_value, dtype=spin_dtype),
        task_index=task_index,
    )
    native_spin = source.merge_mole(
        atomic_numbers=exemplar,
        charge=torch.tensor(0, dtype=torch.int32),
        spin=torch.tensor(spin_value, dtype=torch.int32),
        task_index=task_index,
    )

    assert converted_spin.merge_conditioning.spin_multiplicity == spin_value + 1
    assert converted_spin.merge_conditioning == native_spin.merge_conditioning


def test_merge_requires_native_int32_exemplar_atomic_numbers() -> None:
    source = UMAModel(_small_config(), device="cpu").eval()
    with pytest.raises(ValueError, match=r"atomic_numbers must be int32 \[N\]"):
        source.merge_mole(
            atomic_numbers=torch.tensor([1, 1], dtype=torch.int64),
            charge=torch.tensor(0, dtype=torch.int32),
            spin=torch.tensor(0, dtype=torch.int32),
            task_index=torch.tensor(0, dtype=torch.int32),
        )


def test_merge_reuses_equal_element_fractions_and_copies_independent_state() -> None:
    reference_row = tuple(
        0.25 if atomic_number == 1 else -0.5 if atomic_number == 8 else 0.0
        for atomic_number in range(10)
    )
    config = _small_config().model_copy(update={"self_atomic_energies": (reference_row,)})
    source = UMAModel(config, device="cpu").eval()
    merged = source.merge_mole(
        atomic_numbers=torch.tensor([1, 8], dtype=torch.int32),
        charge=torch.tensor(0, dtype=torch.int32),
        spin=torch.tensor(0, dtype=torch.int32),
        task_index=torch.tensor(0, dtype=torch.int32),
    )
    assert merged.merge_conditioning.counts == (1, 1)

    one_graph = {
        "atomic_numbers": torch.tensor([1, 8, 1, 8], dtype=torch.int32),
        "positions": torch.tensor(
            [[0.0, 0.0, 0.0], [1.1, 0.0, 0.0], [3.0, 0.0, 0.0], [3.0, 1.2, 0.0]]
        ),
        "edge_index": torch.tensor([[0, 1, 2, 3], [1, 0, 3, 2]], dtype=torch.int32),
        "batch_idx": torch.tensor([0, 0, 0, 0], dtype=torch.int32),
        "batch_ptr": torch.tensor([0, 4], dtype=torch.int32),
        "charge": torch.tensor([0], dtype=torch.int32),
        "spin": torch.tensor([0], dtype=torch.int32),
        "task_index": torch.tensor(0, dtype=torch.int32),
    }
    two_graphs = {
        "atomic_numbers": torch.tensor([1, 8, 1, 1, 8, 8], dtype=torch.int32),
        "positions": torch.tensor(
            [
                [0.0, 0.0, 0.0],
                [0.8, 0.0, 0.0],
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [1.0, 1.0, 0.0],
            ]
        ),
        "edge_index": torch.tensor([[0, 1, 2, 4, 3, 5], [1, 0, 4, 2, 5, 3]], dtype=torch.int32),
        "batch_idx": torch.tensor([0, 0, 1, 1, 1, 1], dtype=torch.int32),
        "batch_ptr": torch.tensor([0, 2, 6], dtype=torch.int32),
        "charge": torch.tensor([0, 0], dtype=torch.int32),
        "spin": torch.tensor([0, 0], dtype=torch.int32),
        "task_index": torch.tensor(0, dtype=torch.int32),
    }

    first_expected = _evaluate(source, one_graph)
    first_merged = _evaluate(merged, one_graph)
    merged_reference = merged.energy_head.reference
    assert merged_reference is not None
    merged_reference_before = merged_reference.clone()
    source_reference = source.energy_head.reference
    assert source_reference is not None
    source_readout_bias = source.energy_readout.energy_block[4].bias
    merged_readout_bias = merged.energy_readout.energy_block[4].bias
    merged_readout_bias_before = merged_readout_bias.clone()

    for args in (one_graph, two_graphs):
        expected = first_expected if args is one_graph else _evaluate(source, args)
        observed = _evaluate(merged, args)
        for result, reference in zip(observed, expected, strict=True):
            torch.testing.assert_close(result, reference, rtol=1e-5, atol=1e-6)

    # Mutating the source reference buffer after merging cannot change the
    # dense copy's reference values or its observable energies.
    with torch.no_grad():
        source_reference[0, 1] += 3.0
        source_reference[0, 8] += 3.0
    assert torch.equal(merged_reference, merged_reference_before)
    merged_after_reference_mutation = _evaluate(merged, one_graph)
    source_after_reference_mutation = _evaluate(source, one_graph)
    for result, reference in zip(merged_after_reference_mutation, first_merged, strict=True):
        torch.testing.assert_close(result, reference, rtol=0.0, atol=0.0)
    assert not torch.allclose(source_after_reference_mutation[1], first_expected[1])

    # The copied learned readout bias also remains independent after merging.
    # Its source mutation changes the source output while merged output stays fixed.
    with torch.no_grad():
        source_readout_bias.add_(5.0)
    assert torch.equal(merged_readout_bias, merged_readout_bias_before)
    merged_after_source_mutation = _evaluate(merged, one_graph)
    changed_source = _evaluate(source, one_graph)
    for result, reference in zip(merged_after_source_mutation, first_merged, strict=True):
        torch.testing.assert_close(result, reference, rtol=0.0, atol=0.0)
    assert not torch.allclose(changed_source[1], source_after_reference_mutation[1])
