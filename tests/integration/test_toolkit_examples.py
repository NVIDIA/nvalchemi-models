# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Focused integration checks for the repository-only Toolkit adapters."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("nvalchemi")

from nvalchemi.data import AtomicData, Batch
from nvalchemi.models.base import NeighborListFormat
from nvalchemi.models.pipeline import PipelineGroup, PipelineModelWrapper

import examples.toolkit_wrappers._common as toolkit_common
from examples.toolkit_wrappers import (
    AIMNet2Wrapper,
    MACEWrapper,
    PETWrapper,
    SevenNetWrapper,
    UMAWrapper,
)
from nvalchemi_models.derivatives import resolve_outputs
from nvalchemi_models.execution import DerivativeSupport, TransformSupport, prepare_execution
from nvalchemi_models.geometry import coo_geometry, matrix_geometry
from nvalchemi_models.models.aimnet2 import AIMNet2Model
from nvalchemi_models.models.mace import MACEModel
from nvalchemi_models.models.pet import PETConfig, PETModel
from nvalchemi_models.models.sevennet import SevenNetModel
from nvalchemi_models.models.uma import UMAConfig, UMAModel
from nvalchemi_models.potentials import PotentialRequest
from nvalchemi_models.specs import (
    ConditioningSpec,
    DirectOutput,
    ForcesFromEnergy,
    ModelSpec,
    NeighborSpec,
    RepresentationSpec,
    StressFromEnergy,
    TensorSpec,
)
from tests._support.families import AIMNET2, FAMILY_CASES, MACE, SEVENNET, UMA
from tests._support.family import FamilyCase
from tests._support.family_test_data import TWO_ATOM_PERIODIC

_WRAPPERS = {
    "aimnet2": AIMNet2Wrapper,
    "mace": MACEWrapper,
    "sevennet": SevenNetWrapper,
    "uma": UMAWrapper,
}


def _to_toolkit(case: FamilyCase, tensors: Mapping[str, torch.Tensor]) -> AtomicData:
    """Encode one canonical fixture as the pinned Toolkit single-system object."""
    values: dict[str, torch.Tensor] = {
        "positions": tensors["positions"],
        "atomic_numbers": tensors["atomic_numbers"].to(torch.int64),
        "cell": tensors["cell"],
        "pbc": torch.tensor(((True, True, True),), device=tensors["positions"].device),
    }
    if case.capabilities.layout == "coo":
        values["neighbor_list"] = tensors["edge_index"].transpose(0, 1).to(torch.int64)
        shifts = tensors.get("edge_shifts")
        if shifts is not None:
            key = "neighbor_list_shifts" if not shifts.is_floating_point() else "shifts"
            values[key] = shifts
    else:
        values["neighbor_matrix"] = tensors["neighbor_matrix"].to(torch.int64)
        values["num_neighbors"] = tensors["num_neighbors"].to(torch.int64)
        shifts = tensors.get("neighbor_matrix_shifts")
        if shifts is not None:
            values["neighbor_matrix_shifts"] = shifts
    for name in ("charge", "spin"):
        if name in tensors:
            values[name] = tensors[name].reshape(1, 1).to(torch.float32)
    if "task_index" in tensors:
        values["task_index"] = tensors["task_index"]
    return AtomicData(**values)


def _reference(case: FamilyCase, model: torch.nn.Module, tensors: Mapping[str, torch.Tensor]):
    """Resolve native outputs from the same public prepared geometry path."""
    prepare = matrix_geometry if case.capabilities.layout == "matrix" else coo_geometry
    inputs, geometry = prepare(tensors, forces=True, stress=True)
    direct = model(inputs)
    return resolve_outputs(
        direct,
        geometry,
        PotentialRequest(model.spec.outputs),
        spec=model.spec,
        create_graph=False,
        inputs=inputs,
    )


def _toy_spec(family: str, layout: str) -> ModelSpec:
    """Describe a small energy model using the public Models contract records."""
    tensors = {
        "atomic_numbers": TensorSpec(
            shape="[N]", native_dtype=torch.int32, quantity="atomic_number", unit=None
        ),
        "batch_idx": TensorSpec(
            shape="[N]", native_dtype=torch.int32, quantity="system_index", unit=None
        ),
        "batch_ptr": TensorSpec(
            shape="[B+1]", native_dtype=torch.int32, quantity="atom_offset", unit=None
        ),
    }
    if layout == "coo":
        tensors.update(
            {
                "edge_index": TensorSpec(
                    shape="[2,E]", native_dtype=torch.int32, quantity="atom_index", unit=None
                ),
                "edge_vectors": TensorSpec(
                    shape="[E,3]",
                    native_dtype=torch.float32,
                    quantity="receiver_minus_sender",
                    unit="Angstrom",
                ),
            }
        )
        neighbor = NeighborSpec(
            name="main",
            layout="coo",
            cutoff=3.0,
            direction="receiver_minus_sender",
            shifts="lattice_or_cartesian",
            padding="none",
        )
        required = {"atomic_numbers", "batch_idx", "batch_ptr", "edge_index", "edge_vectors"}
    else:
        tensors.update(
            {
                "neighbor_matrix": TensorSpec(
                    shape="[N,K]",
                    native_dtype=torch.int32,
                    quantity="neighbor_atom_index",
                    unit=None,
                ),
                "num_neighbors": TensorSpec(
                    shape="[N]",
                    native_dtype=torch.int32,
                    quantity="valid_neighbor_count",
                    unit=None,
                ),
                "matrix_vectors": TensorSpec(
                    shape="[N,K,3]",
                    native_dtype=torch.float32,
                    quantity="neighbor_minus_central",
                    unit="Angstrom",
                ),
            }
        )
        neighbor = NeighborSpec(
            name="main",
            layout="matrix",
            cutoff=3.0,
            direction="neighbor_minus_central",
            shifts="lattice_or_cartesian",
            padding="valid_prefix",
        )
        required = {
            "atomic_numbers",
            "batch_idx",
            "batch_ptr",
            "neighbor_matrix",
            "num_neighbors",
            "matrix_vectors",
        }
    conditioning = {}
    for name in ("charge", "spin"):
        if family in {"aimnet2", "uma"}:
            tensors[name] = TensorSpec(
                shape="[B]",
                native_dtype=torch.float32 if family == "aimnet2" else torch.int32,
                quantity=name,
                unit="e" if name == "charge" else None,
                convertible_dtypes=("int", "real") if family == "uma" else (),
            )
            conditioning[name] = ConditioningSpec(
                meaning=f"synthetic {name}",
                omission=(
                    "forbidden" if family == "aimnet2" and name == "charge" else "model_default"
                ),
                domain="finite test values",
            )
            if family == "aimnet2" and name == "charge":
                required.add(name)
    if family == "uma":
        tensors["task_index"] = TensorSpec(
            shape="[]", native_dtype=torch.int32, quantity="task", unit=None
        )
        required.add("task_index")
    return ModelSpec(
        representation=RepresentationSpec(name="synthetic", assumptions=()),
        neighbors=(neighbor,),
        required_inputs=frozenset(required),
        optional_inputs=frozenset(conditioning)
        - frozenset(name for name in conditioning if name in required),
        tensors={name: tensors[name] for name in required | set(conditioning)},
        conditioning=conditioning,
        outputs={
            "energy": DirectOutput(
                tensor=TensorSpec(
                    shape="[B,1]", native_dtype=torch.float32, quantity="energy", unit="eV"
                )
            ),
            "forces": ForcesFromEnergy(),
            "stress": StressFromEnergy(),
        },
    )


def _small_uma_native(
    *, validate_inputs: bool = False, device: torch.device | str = "cpu"
) -> UMAModel:
    """Build the actual small UMA used by adapter value and derivative checks."""
    config = UMAConfig(
        element_table_size=10,
        sphere_channels=4,
        hidden_channels=4,
        num_interactions=1,
        num_experts=2,
        lmax=1,
        mmax=1,
        num_radial_basis=2,
        radial_mlp_hidden_channels=(4,),
        mole_dropout=0.0,
        composition_dropout=0.0,
        random_gamma=False,
        task_names=("task-a", "task-b"),
        conditioning_slots=("slot-a", "slot-b"),
        public_to_conditioning=(0, 1),
        readout_slots=("readout-a", "readout-b"),
        public_to_readout=(0, 1),
        charge_min=-2,
        charge_max=2,
        charge_index_offset=5,
        spin_multiplicity_min=0,
        spin_multiplicity_max=2,
        default_charge=(0, 0),
        default_spin_multiplicity=(1, 1),
    )
    return UMAModel(config, device=device, validate_inputs=validate_inputs).eval()


class _ToyNative(torch.nn.Module):
    """Methods for concrete-type toy models used by wrapper-boundary checks."""

    canonical_derivatives = DerivativeSupport(
        forward=True,
        input_adjoints=True,
        parameter_gradients=True,
        force_stress_parameter_gradients=True,
    )
    canonical_transforms = TransformSupport(
        dynamic_fx=True,
        compilation=True,
        halo=False,
        fullgraph_forward_required=False,
        fullgraph_derivatives_required=False,
    )

    def __init__(self, family: str = "sevennet", layout: str = "coo") -> None:
        torch.nn.Module.__init__(self)
        self.toy_family = family
        self._spec = _toy_spec(family, layout)
        self._config = _ToyConfig(
            num_tasks=2,
            num_public_tasks=2,
            task_names=("task-a", "task-b"),
            charge_min=-2,
            charge_max=2,
            spin_multiplicity_min=1,
            spin_multiplicity_max=4,
        )
        self._validate_input_flag = False
        self.scale = torch.nn.Parameter(torch.tensor(0.7))

    def export_construction(self):
        """Return the toy construction needed by the public snapshot protocol."""
        return (self.toy_family, self.spec.neighbors[0].layout)

    @classmethod
    def from_construction(cls, construction, *, device=None, validate_inputs=False):
        """Reconstruct independent registered state for ownership checks."""
        result = cls(*construction).to(device)
        result._validate_input_flag = validate_inputs
        return result

    def validate_prepared_inputs(
        self, inputs: Mapping[str, torch.Tensor], *, check_values: bool
    ) -> None:
        """Validate the toy model's public tensor-key contract."""
        del check_values
        missing = self.spec.required_inputs - inputs.keys()
        unknown = inputs.keys() - (self.spec.required_inputs | self.spec.optional_inputs)
        if missing or unknown:
            raise ValueError(
                f"toy prepared inputs mismatch; missing={sorted(missing)}, "
                f"unknown={sorted(unknown)}"
            )

    def forward(
        self, inputs: Mapping[str, torch.Tensor], *, halo: object | None = None
    ) -> dict[str, torch.Tensor]:
        """Return graph energies with connected geometry and trainable scale."""
        batch_size = inputs["batch_ptr"].shape[0] - 1
        if "edge_vectors" in inputs:
            edge_index = inputs["edge_index"].to(torch.long)
            edge_values = inputs["edge_vectors"].square().sum(-1)
            groups = inputs["batch_idx"][edge_index[0]].to(torch.long)
            graph_energy = edge_values.new_zeros(batch_size).index_add(0, groups, edge_values)
        else:
            atom_values = inputs["matrix_vectors"].square().sum(dim=(1, 2))
            graph_energy = atom_values.new_zeros(batch_size).index_add(
                0, inputs["batch_idx"].to(torch.long), atom_values
            )
        energy = (self.scale * graph_energy).reshape(batch_size, 1)
        charge = inputs.get("charge")
        if charge is None:
            energy = energy + 0.25
        else:
            energy = energy + charge.reshape(batch_size, 1).to(energy.dtype) * 0.25
        task_index = inputs.get("task_index")
        if task_index is not None:
            energy = energy + task_index.to(energy.dtype).reshape(1, 1) * 0.5
        return {"energy": energy}


class _ToyConfig(SimpleNamespace):
    """Expose the public task-name lookup used by the native UMA config."""

    def task_index(self, name: str) -> int:
        try:
            return self.task_names.index(name)
        except ValueError as error:
            raise ValueError(f"unknown UMA task: {name}") from error


_TOY_ARCHITECTURES = {
    "aimnet2": AIMNet2Model,
    "mace": MACEModel,
    "sevennet": SevenNetModel,
    "uma": UMAModel,
}
_TOY_MODEL_TYPES = {
    family: type(
        f"_Toy{family.title().replace('_', '')}Model",
        (architecture,),
        {
            "__module__": __name__,
            "__init__": _ToyNative.__init__,
            "canonical_derivatives": _ToyNative.canonical_derivatives,
            "export_construction": _ToyNative.export_construction,
            "from_construction": _ToyNative.__dict__["from_construction"],
            "canonical_transforms": _ToyNative.canonical_transforms,
            "validate_prepared_inputs": _ToyNative.validate_prepared_inputs,
            "forward": _ToyNative.forward,
        },
    )
    for family, architecture in _TOY_ARCHITECTURES.items()
}


def _toy_native(family: str = "sevennet", layout: str = "coo") -> torch.nn.Module:
    """Build a cheap fixture satisfying one wrapper's concrete model boundary."""
    return _TOY_MODEL_TYPES[family](family, layout)


def _toy_data(
    *, family: str = "sevennet", layout: str = "coo", charge: torch.Tensor | None = None
) -> AtomicData:
    """Build a single Toolkit graph for the chosen synthetic family boundary."""
    values: dict[str, torch.Tensor] = {
        "positions": torch.tensor(((0.0, 0.0, 0.0), (1.1, 0.3, 0.2)), dtype=torch.float32),
        "atomic_numbers": torch.tensor((1, 8), dtype=torch.int64),
        "cell": torch.eye(3, dtype=torch.float32).mul(8.0).unsqueeze(0),
        "pbc": torch.tensor(((True, True, True),)),
    }
    if layout == "coo":
        values["neighbor_list"] = torch.tensor(((0, 1), (1, 0)), dtype=torch.int32)
        values["neighbor_list_shifts"] = torch.zeros((2, 3), dtype=torch.int32)
    else:
        values["neighbor_matrix"] = torch.tensor(((1,), (0,)), dtype=torch.int32)
        values["num_neighbors"] = torch.ones(2, dtype=torch.int32)
        values["neighbor_matrix_shifts"] = torch.zeros((2, 1, 3), dtype=torch.int32)
    if charge is not None:
        values["charge"] = charge.reshape(1, 1).to(torch.float32)
    if family in {"aimnet2", "uma"} and charge is None:
        if family == "aimnet2":
            values["charge"] = torch.zeros((1, 1), dtype=torch.float32)
    if family == "uma":
        values["task_index"] = torch.tensor(0, dtype=torch.int32)
    return AtomicData(**values)


@pytest.mark.parametrize("case", FAMILY_CASES, ids=lambda case: case.name)
def test_wrapper_matches_native_energy_force_stress_and_direct_outputs(case: FamilyCase) -> None:
    """Adapt actual family geometry and preserve each native output and derivative."""
    if not torch.cuda.is_available():
        pytest.skip(f"{case.name} numerical operators require a usable CUDA device")
    device = torch.device("cuda:0")
    native = case.make_model(device, validate_inputs=True).eval()
    tensors = case.encode(TWO_ATOM_PERIODIC, device, "lattice_shifts")
    data = _to_toolkit(case, tensors)
    wrapper_type = _WRAPPERS[case.name]
    wrapper = wrapper_type(native, active_outputs=native.spec.outputs).eval()

    expected = _reference(case, native, tensors)
    actual = wrapper(data)

    assert type(actual) is dict
    assert tuple(actual) == tuple(sorted(native.spec.outputs))
    for name in expected:
        torch.testing.assert_close(actual[name], expected[name], rtol=5e-5, atol=5e-6)
    assert wrapper.native is native
    native_parameter = next(native.parameters())
    assert any(parameter is native_parameter for parameter in wrapper.parameters())

    pipeline_wrapper = wrapper_type(native, active_outputs=("energy",)).eval()
    pipeline = PipelineModelWrapper(
        groups=[PipelineGroup(steps=[pipeline_wrapper], use_autograd=True)]
    )
    pipeline.model_config.active_outputs = {"energy", "forces", "stress"}
    pipeline_data = data
    if case.name == "uma":
        pipeline_data = data.model_copy(update={"task_index": data.task_index.reshape(1)})
        pipeline_data = Batch.from_data_list([pipeline_data], field_levels={"task_index": "system"})
    pipeline_actual = pipeline(pipeline_data)
    for name in ("energy", "forces", "stress"):
        torch.testing.assert_close(pipeline_actual[name], expected[name], rtol=5e-5, atol=5e-6)


def test_coo_transpose_view_execution_hook_and_active_outputs() -> None:
    """Keep COO storage and invoke one associated prepared route per call."""

    class RecordingToyNative(_TOY_MODEL_TYPES["sevennet"]):
        def __init__(self) -> None:
            super().__init__()
            self.seen: dict[str, object] = {"calls": 0}

        def forward(
            self, inputs: Mapping[str, torch.Tensor], *, halo: object | None = None
        ) -> dict[str, torch.Tensor]:
            self.seen["calls"] = int(self.seen["calls"]) + 1
            self.seen["halo"] = halo
            self.seen["edge_index"] = inputs["edge_index"]
            return super().forward(inputs, halo=halo)

    native = RecordingToyNative().eval()
    data = _toy_data()
    sentinel = object()
    execution = prepare_execution(native, state="live")
    wrapper = SevenNetWrapper(native, execution=execution, active_outputs=("energy",))
    with pytest.raises(ValueError, match="does not support halo"):
        wrapper(data, halo=sentinel)

    outputs = wrapper(data)
    edge_index = native.seen["edge_index"]
    assert native.seen["halo"] is None
    assert native.seen["calls"] == 1
    assert isinstance(edge_index, torch.Tensor)
    assert edge_index.shape == (2, data.neighbor_list.shape[0])
    assert (
        edge_index.untyped_storage().data_ptr() == data.neighbor_list.untyped_storage().data_ptr()
    )
    assert torch.equal(edge_index, data.neighbor_list.to(torch.int32).transpose(0, 1))
    assert tuple(outputs) == ("energy",)

    wrapper.model_config.active_outputs = {"not_declared"}
    with pytest.raises(ValueError, match="unsupported active outputs"):
        wrapper(data)


def test_prepared_execution_must_be_associated_with_wrapped_native() -> None:
    """Reject a prepared callable whose canonical model differs from the child."""
    native = _toy_native()
    other = _toy_native()
    with pytest.raises(ValueError, match="associated with this exact model"):
        SevenNetWrapper(native, execution=prepare_execution(other, state="live"))


def test_wrapper_requires_its_concrete_model_type_and_declared_layout() -> None:
    """Keep architecture identity and layout guards observable at construction."""
    with pytest.raises(ValueError, match="requires SevenNetModel, got _ToyMaceModel"):
        SevenNetWrapper(_toy_native(family="mace"))
    with pytest.raises(ValueError, match="requires one 'coo' neighbor relation"):
        SevenNetWrapper(_toy_native(layout="matrix"))


def test_nonleaf_energy_composition_retains_parameter_and_position_gradients() -> None:
    """Compose an external energy with one wrapper call and retain its input graph."""
    native = _toy_native().eval()
    data = _toy_data()
    source_positions = data.positions.clone().requires_grad_(True)
    data.positions = source_positions * 1.0
    wrapper = SevenNetWrapper(native, active_outputs=("energy",)).eval()
    parameter = next(parameter for parameter in native.parameters() if parameter.requires_grad)

    energy = wrapper(data)["energy"]
    external = 0.125 * data.positions.square().sum().reshape(1, 1)
    position_gradient, parameter_gradient = torch.autograd.grad(
        (energy + external).sum(), (source_positions, parameter)
    )

    assert data.positions.grad_fn is not None
    assert torch.isfinite(position_gradient).all()
    assert position_gradient.abs().sum() > 0
    assert parameter_gradient is not None and torch.isfinite(parameter_gradient).all()
    assert parameter_gradient.abs().sum() > 0


@pytest.mark.parametrize("family", ("aimnet2", "uma"))
@pytest.mark.parametrize("batched", (False, True), ids=("atomic", "batch"))
@pytest.mark.parametrize("prepared", (False, True), ids=("plain", "live"))
def test_wrapper_converts_only_declared_conditioning(family, batched, prepared) -> None:
    class RecordingNative(_TOY_MODEL_TYPES[family]):
        def __init__(self):
            super().__init__(family=family, layout="matrix" if family == "aimnet2" else "coo")
            self.seen = {}

        def forward(self, inputs, *, halo=None):
            self.seen = {name: inputs[name] for name in ("charge", "spin")}
            if family == "uma":
                self.seen["task_index"] = inputs["task_index"]
            return super().forward(inputs, halo=halo)

    native = RecordingNative().eval()
    data = _toy_data(
        family=family,
        layout="matrix" if family == "aimnet2" else "coo",
        charge=torch.ones(1),
    )
    data.spin = torch.full((1, 1), 2.0)
    if family == "uma":
        data.task_index = torch.ones(1, dtype=torch.int64)
    if batched:
        data = Batch.from_data_list([data], field_levels={"task_index": "system"})
    data.charge.requires_grad_()
    execution = prepare_execution(native, state="live") if prepared else None
    wrapper = _WRAPPERS[family](
        native, execution=execution, active_outputs=("energy", "forces", "stress"), training=True
    )
    outputs = wrapper(data)
    expected_dtype = torch.float32 if family == "aimnet2" else torch.int32
    for name, value in (("charge", 1), ("spin", 2)):
        torch.testing.assert_close(native.seen[name], torch.tensor([value], dtype=expected_dtype))
    assert tuple(outputs) == ("energy", "forces", "stress")
    assert all(torch.isfinite(value).all() for value in outputs.values())
    if family == "aimnet2":
        (charge_gradient,) = torch.autograd.grad(outputs["energy"].sum(), data.charge)
        torch.testing.assert_close(charge_gradient, torch.full_like(data.charge, 0.25))
    else:
        torch.testing.assert_close(native.seen["task_index"], torch.tensor(1, dtype=torch.int32))


def test_wrapper_rejects_undeclared_conditioning_conversion() -> None:
    native = _toy_native(family="uma").eval()
    tensors = dict(native.spec.tensors)
    tensors["charge"] = replace(tensors["charge"], convertible_dtypes=())
    native._spec = replace(native.spec, tensors=tensors)
    wrapper = UMAWrapper(native, active_outputs=("energy",))
    data = _toy_data(family="uma", charge=torch.ones(1))
    with pytest.raises(ValueError, match="charge must use native dtype"):
        wrapper(data)


def test_uma_omission_uses_live_defaults_and_zero_is_explicit() -> None:
    """Distinguish omitted UMA conditioning from explicit neutral values."""
    native = _toy_native(family="uma").eval()
    omitted = _toy_data(family="uma")
    explicit_zero = _toy_data(family="uma", charge=torch.zeros(1, dtype=torch.float32))
    wrapper = UMAWrapper(native, active_outputs=("energy",)).eval()

    default_energy = wrapper(omitted)["energy"]
    zero_energy = wrapper(explicit_zero)["energy"]

    assert default_energy.shape == zero_energy.shape == (1, 1)
    assert not torch.equal(default_energy, zero_energy)


def test_matrix_wrapper_masks_padding_before_geometry() -> None:
    """Adapt AIMNet2 valid prefixes without making padded neighbors address atoms."""
    native = _toy_native(family="aimnet2", layout="matrix").eval()
    data = _toy_data(family="aimnet2", layout="matrix", charge=torch.zeros(1))
    data.neighbor_matrix = torch.tensor(((1, -1), (0, -1)), dtype=torch.int32)
    data.num_neighbors = torch.ones(2, dtype=torch.int32)
    data.neighbor_matrix_shifts = torch.zeros((2, 2, 3), dtype=torch.int32)
    wrapper = AIMNet2Wrapper(native, active_outputs=("energy", "forces", "stress"))

    result = wrapper(data)

    assert tuple(result) == ("energy", "forces", "stress")
    assert all(torch.isfinite(value).all() for value in result.values())


@pytest.mark.parametrize("sizing", ["exact", "capped"])
def test_pet_wrapper_matches_periodic_native_outputs(sizing: str) -> None:
    config = PETConfig(
        atomic_numbers=(1, 8),
        d_pet=16,
        d_node=16,
        d_head=8,
        d_feedforward=32,
        num_heads=2,
        num_attention_layers=1,
        num_gnn_layers=1,
        num_neighbors_adaptive=4,
    )
    native = PETModel(config, adaptive_sizing=sizing, device="cpu", validate_inputs=True).eval()
    request = PotentialRequest(("energy", "forces", "stress", "neighbor_overflow"))
    wrapper = PETWrapper(
        native, execution=prepare_execution(native, state="live"), active_outputs=request.outputs
    )
    assert wrapper.native is native
    neighbor_config = wrapper.model_config.neighbor_config
    assert neighbor_config.format == NeighborListFormat.MATRIX
    assert not neighbor_config.half_list
    assert neighbor_config.cutoff == config.cutoff

    raw = {
        "positions": torch.tensor([[0.1, 0.0, 0.0], [7.0, 0.2, 0.0]]),
        "atomic_numbers": torch.tensor([1, 8], dtype=torch.int32),
        "cell": 8.0 * torch.eye(3).unsqueeze(0),
        "pbc": torch.ones((1, 3), dtype=torch.bool),
        "neighbor_matrix": torch.tensor([[1], [0]], dtype=torch.int32),
        "num_neighbors": torch.ones(2, dtype=torch.int32),
        "neighbor_matrix_shifts": torch.tensor([[[-1, 0, 0]], [[1, 0, 0]]], dtype=torch.int32),
    }
    inputs, geometry = matrix_geometry(
        {
            **raw,
            "batch_idx": torch.zeros(2, dtype=torch.int32),
            "batch_ptr": torch.tensor([0, 2], dtype=torch.int32),
        },
        forces=True,
        stress=True,
    )
    expected = resolve_outputs(
        native(inputs), geometry, request, spec=native.spec, create_graph=False, inputs=inputs
    )
    data = AtomicData(**{**raw, "atomic_numbers": raw["atomic_numbers"].long()})
    torch.testing.assert_close(wrapper(data), expected)

    pipeline_wrapper = PETWrapper(native, active_outputs=("energy",))
    pipeline = PipelineModelWrapper(
        groups=[PipelineGroup(steps=[pipeline_wrapper], use_autograd=True)]
    )
    pipeline.model_config.active_outputs = {"energy", "forces", "stress"}
    pipeline_outputs = pipeline(data)
    for name in ("energy", "forces", "stress"):
        torch.testing.assert_close(pipeline_outputs[name], expected[name])

    if sizing == "capped":
        with pytest.raises(ValueError, match="parameter gradients"):
            PETWrapper(native, training=True, active_outputs=("energy",))
    else:
        training = PETWrapper(native, training=True, active_outputs=("energy",))
        training(data)["energy"].sum().backward()
        assert any(parameter.grad is not None for parameter in native.parameters())


def test_batch_preserves_system_count_and_rejects_mixed_uma_tasks() -> None:
    """Use Toolkit Batch grouping and enforce one eager UMA task selector."""
    native = _toy_native(family="uma").eval()
    first = _toy_data(family="uma")
    second = _toy_data(family="uma")
    first.task_index = torch.tensor((0,), dtype=torch.int32)
    second.task_index = torch.tensor((0,), dtype=torch.int32)
    batch = Batch.from_data_list([first, second], field_levels={"task_index": "system"})
    wrapper = UMAWrapper(native, active_outputs=("energy",))
    outputs = wrapper(batch)

    assert outputs["energy"].shape == (2, 1)
    second.task_index = torch.tensor((1,), dtype=torch.int32)
    mixed = Batch.from_data_list([first, second], field_levels={"task_index": "system"})
    with pytest.raises(ValueError, match="mixed task_index"):
        wrapper(mixed)


def test_uma_task_name_binds_a_nonpersistent_device_aware_selector() -> None:
    """Bind one configured task without requiring per-structure metadata."""
    native = _toy_native(family="uma").eval()
    wrapper = UMAWrapper(native, task_name="task-b", active_outputs=("energy",))
    first = _toy_data(family="uma")
    second = _toy_data(family="uma")
    first.task_index = None
    second.task_index = None
    batch = Batch.from_data_list([first, second])

    outputs = wrapper(batch)

    assert outputs["energy"].shape == (2, 1)
    assert "task_index" not in wrapper.model_config.required_inputs
    assert "task_index" in wrapper.model_config.optional_inputs
    assert wrapper._bound_task_index.dtype == torch.int32
    assert wrapper._bound_task_index.device == native.device
    assert "_bound_task_index" not in wrapper.state_dict()
    torch.testing.assert_close(
        wrapper._bound_task_index,
        torch.tensor(1, dtype=torch.int32, device=native.device),
    )


def test_bound_uma_task_accepts_matching_selector_and_rejects_conflicting_or_mixed() -> None:
    """Keep explicit task admission checks when a task name is bound."""
    native = _toy_native(family="uma").eval()
    wrapper = UMAWrapper(native, task_name="task-b", active_outputs=("energy",))
    matching = _toy_data(family="uma")
    matching.task_index = torch.tensor((1,), dtype=torch.int64)
    assert wrapper(matching)["energy"].shape == (1, 1)

    conflicting = matching.model_copy(update={"task_index": torch.tensor((0,), dtype=torch.int32)})
    with pytest.raises(ValueError, match="conflicts with the wrapper-bound task_name"):
        wrapper(conflicting)

    first = matching
    second = matching.model_copy(update={"task_index": torch.tensor((0,), dtype=torch.int32)})
    mixed = Batch.from_data_list([first, second], field_levels={"task_index": "system"})
    with pytest.raises(ValueError, match="mixed task_index"):
        wrapper(mixed)


def test_uma_task_name_is_resolved_during_construction() -> None:
    """Reject unknown names at wrapper construction rather than model execution."""
    native = _toy_native(family="uma")
    with pytest.raises(ValueError, match="unknown UMA task"):
        UMAWrapper(native, task_name="missing", active_outputs=("energy",))


def test_uma_task_name_uses_live_defaults_and_explicit_zero() -> None:
    """Read UMA defaults on each call and preserve explicitly supplied zero."""
    native = _small_uma_native()
    wrapper = UMAWrapper(native, task_name="task-a", active_outputs=("energy",))
    omitted = _toy_data(family="uma")
    explicit_zero = _toy_data(family="uma", charge=torch.zeros(1))

    initial_default = wrapper(omitted)["energy"]
    with torch.no_grad():
        native._default_charge[0] = 1
    updated_default = wrapper(omitted)["energy"]
    explicit = wrapper(explicit_zero)["energy"]

    assert not torch.equal(initial_default, updated_default)
    torch.testing.assert_close(explicit, initial_default)


def test_uma_task_index_survives_caller_created_pipeline_batch() -> None:
    """Carry one explicit Toolkit system-level task through the energy pipeline."""
    native = _toy_native(family="uma").eval()
    wrapper = UMAWrapper(native, active_outputs=("energy",)).eval()
    pipeline = PipelineModelWrapper(
        groups=[PipelineGroup(steps=[wrapper], use_autograd=True)]
    ).eval()
    pipeline.model_config.active_outputs = {"energy", "forces", "stress"}

    def make_batch(task: int) -> Batch:
        data = _toy_data(family="uma")
        data.task_index = torch.tensor((task,), dtype=torch.int32)
        return Batch.from_data_list([data], field_levels={"task_index": "system"})

    task_zero = make_batch(0)
    task_one = make_batch(1)
    direct_zero = wrapper(task_zero)["energy"]
    direct_one = wrapper(task_one)["energy"]
    pipeline_result = pipeline(task_one)

    assert not torch.equal(direct_zero, direct_one)
    torch.testing.assert_close(pipeline_result["energy"], direct_one)
    assert pipeline_result["forces"].shape == (2, 3)
    assert pipeline_result["stress"].shape == (1, 3, 3)
    assert torch.isfinite(pipeline_result["forces"]).all()
    assert torch.isfinite(pipeline_result["stress"]).all()


def test_single_system_geometry_fields_gain_a_system_axis_as_views() -> None:
    """Normalize Toolkit single-system 2-D cell and 1-D PBC without copying."""
    data = _toy_data()
    raw_cell = data.cell[0]
    raw_pbc = data.pbc[0]
    fields = {
        name: getattr(data, name)
        for name in AtomicData.model_fields
        if getattr(data, name, None) is not None
    }
    fields["cell"] = raw_cell
    fields["pbc"] = raw_pbc
    single = AtomicData.model_construct(**fields)
    wrapper = SevenNetWrapper(_toy_native(), active_outputs=("energy",))

    output = wrapper(single)

    assert output["energy"].shape == (1, 1)
    assert (
        single.cell.unsqueeze(0).untyped_storage().data_ptr()
        == raw_cell.untyped_storage().data_ptr()
    )
    assert (
        single.pbc.unsqueeze(0).untyped_storage().data_ptr() == raw_pbc.untyped_storage().data_ptr()
    )


def test_single_task_family_rejects_task_index() -> None:
    """Do not accept a task selector absent from a single-task spec."""
    data = _toy_data()
    data.task_index = torch.tensor(0, dtype=torch.int32)
    with pytest.raises(ValueError, match="does not accept conditioning field 'task_index'"):
        SevenNetWrapper(_toy_native())(data)


def test_uma_domain_diagnostics_follow_native_flag_and_conversion_remains_safe() -> None:
    """Delegate charge ranges to UMA while retaining declared integer cast safety."""
    out_of_range = _toy_data(family="uma", charge=torch.tensor((-3.0,)))
    unchecked = UMAWrapper(_small_uma_native(validate_inputs=False), active_outputs=("energy",))
    assert unchecked(out_of_range)["energy"].shape == (1, 1)

    checked = UMAWrapper(_small_uma_native(validate_inputs=True), active_outputs=("energy",))
    with pytest.raises(ValueError, match="charge values are outside the configured range"):
        checked(out_of_range)

    fractional = _toy_data(family="uma", charge=torch.tensor((0.5,)))
    with pytest.raises(ValueError, match="charge integer conversion requires integral values"):
        unchecked(fractional)

    invalid_task = _toy_data(family="uma")
    invalid_task.task_index = torch.tensor(2, dtype=torch.int32)
    with pytest.raises(ValueError, match=r"task_index values must lie in \[0, 2\)"):
        unchecked(invalid_task)


def test_derived_forces_and_stress_match_inside_no_grad() -> None:
    """Preserve correct analytical derivatives when the caller disables gradients."""
    native = _toy_native(family="uma").eval()
    data = _toy_data(family="uma")
    wrapper = UMAWrapper(native, active_outputs=("energy", "forces", "stress"))

    expected = wrapper(data)
    with torch.no_grad():
        actual = wrapper(data)
        assert not torch.is_grad_enabled()

    for name in expected:
        torch.testing.assert_close(actual[name], expected[name])
    assert actual["forces"].abs().sum() > 0
    assert actual["stress"].abs().sum() > 0


def test_actual_small_cpu_uma_keeps_standalone_derivatives_under_no_grad() -> None:
    """Exercise real UMA geometry, core evaluation and derivative resolution on CPU."""
    torch.manual_seed(7)
    native = _small_uma_native(validate_inputs=True)
    data = _toy_data(family="uma", charge=torch.zeros(1))
    wrapper = UMAWrapper(
        native,
        active_outputs=("energy", "forces", "stress"),
        training=True,
    )

    expected = wrapper(data)
    with torch.no_grad():
        actual = wrapper(data)

    for name in expected:
        torch.testing.assert_close(actual[name], expected[name])
    assert actual["forces"].abs().sum() > 0
    assert actual["stress"].abs().sum() > 0
    derivative_loss = actual["forces"].square().sum() + actual["stress"].square().sum()
    (parameter_gradient,) = torch.autograd.grad(derivative_loss, next(native.parameters()))
    assert torch.isfinite(parameter_gradient).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA UMA derivative coverage")
def test_actual_small_cuda_uma_bound_task_and_training_derivatives_under_no_grad(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Exercise the real CUDA UMA path with a bound task and retained derivative graph."""
    torch.manual_seed(7)
    device = torch.device("cuda:0")
    native = _small_uma_native(validate_inputs=True, device=device)
    data = _toy_data(family="uma", charge=torch.zeros(1))
    data.task_index = None
    data = data.to(device)
    wrapper = UMAWrapper(
        native,
        task_name="task-a",
        active_outputs=("energy", "forces", "stress"),
        training=True,
    )

    expected = wrapper(data)
    with torch.no_grad():
        actual = wrapper(data)

    for name in expected:
        torch.testing.assert_close(actual[name], expected[name])
    assert actual["forces"].abs().sum() > 0
    assert actual["stress"].abs().sum() > 0

    with pytest.raises(ValueError, match="charge values are outside the configured range"):
        wrapper(_toy_data(family="uma", charge=torch.tensor((-3.0,))).to(device))
    with pytest.raises(ValueError, match="charge integer conversion requires integral values"):
        wrapper(_toy_data(family="uma", charge=torch.tensor((0.5,))).to(device))
    conflict = _toy_data(family="uma", charge=torch.zeros(1))
    conflict.task_index = torch.ones((), dtype=torch.int32)
    with pytest.raises(ValueError, match="conflicts with the wrapper-bound task_name"):
        wrapper(conflict.to(device))

    def unexpected_adaptation(*args: object, **kwargs: object) -> dict[str, torch.Tensor]:
        pytest.fail("input adaptation should not run in inference mode")

    with monkeypatch.context() as patch:
        patch.setattr(toolkit_common, "_toolkit_inputs", unexpected_adaptation)
        with torch.inference_mode(), pytest.raises(RuntimeError, match=r"use torch.no_grad\(\)"):
            wrapper(data)

    loss = actual["forces"].square().sum() + actual["stress"].square().sum()
    (parameter_gradient,) = torch.autograd.grad(loss, next(native.parameters()))
    assert torch.isfinite(parameter_gradient).all()


@pytest.mark.parametrize("enable_grad", (False, True), ids=("no-grad", "enable-grad"))
def test_derivative_requests_reject_inference_mode_before_adaptation(
    monkeypatch: pytest.MonkeyPatch, enable_grad: bool
) -> None:
    """Fail before adaptation because inference mode disables required autograd recording."""
    wrapper = UMAWrapper(_toy_native(family="uma"), active_outputs=("energy", "forces"))

    def unexpected_adaptation(*args: object, **kwargs: object) -> dict[str, torch.Tensor]:
        pytest.fail("input adaptation should not run in inference mode")

    monkeypatch.setattr(toolkit_common, "_toolkit_inputs", unexpected_adaptation)
    gradient_context = torch.enable_grad if enable_grad else torch.no_grad
    with torch.inference_mode(), gradient_context():
        with pytest.raises(RuntimeError, match=r"use torch.no_grad\(\)"):
            wrapper(_toy_data(family="uma"))


def test_energy_only_preserves_caller_context_and_training_derivatives() -> None:
    """Leave energy-only differentiation to Toolkit and keep derivative training graphs."""
    native = _toy_native(family="uma").eval()
    data = _toy_data(family="uma")
    energy_wrapper = UMAWrapper(native, active_outputs=("energy",))
    with torch.no_grad():
        energy = energy_wrapper(data)["energy"]
        assert not energy.requires_grad
    assert torch.is_grad_enabled()

    derivative_wrapper = UMAWrapper(
        native,
        active_outputs=("energy", "forces", "stress"),
        training=True,
    )
    outputs = derivative_wrapper(data)
    loss = outputs["forces"].square().sum() + outputs["stress"].square().sum()
    (scale_gradient,) = torch.autograd.grad(loss, native.scale)

    assert torch.isfinite(scale_gradient)
    assert scale_gradient.abs() > 0


def test_energy_only_training_enables_parameter_gradients_inside_no_grad() -> None:
    """Keep energy-only parameter gradients when the caller disables autograd."""
    native = _toy_native().eval()
    wrapper = SevenNetWrapper(native, active_outputs=("energy",), training=True)

    with torch.no_grad():
        energy = wrapper(_toy_data())["energy"]
        assert energy.requires_grad

    energy.square().sum().backward()
    assert native.scale.grad is not None
    assert torch.isfinite(native.scale.grad)
    assert native.scale.grad.abs() > 0


def test_create_graph_alone_does_not_enable_energy_training_autograd() -> None:
    """Keep create_graph independent from energy-only training intent."""
    native = _toy_native().eval()
    native.canonical_derivatives = replace(
        native.canonical_derivatives,
        parameter_gradients=False,
        force_stress_parameter_gradients=False,
    )
    wrapper = SevenNetWrapper(native, active_outputs=("energy",), create_graph=True)

    with torch.inference_mode():
        energy = wrapper(_toy_data())["energy"]

    assert energy.shape == (1, 1)
    assert not energy.requires_grad


def test_standalone_stress_masks_singular_nonperiodic_system() -> None:
    """Safely normalize a mixed-PBC batch and zero its nonperiodic stress row."""
    native = _toy_native().eval()
    periodic = _toy_data()
    nonperiodic = periodic.model_copy(
        update={
            "cell": torch.zeros_like(periodic.cell),
            "pbc": torch.zeros_like(periodic.pbc),
        }
    )
    batch = Batch.from_data_list([periodic, nonperiodic])
    wrapper = SevenNetWrapper(native, active_outputs=("energy", "forces", "stress"))

    result = wrapper(batch)

    assert result["stress"].shape == (2, 3, 3)
    assert torch.isfinite(result["stress"]).all()
    torch.testing.assert_close(result["stress"][1], torch.zeros((3, 3)))


def test_pipeline_recipe_rejects_direct_and_contributed_derivatives() -> None:
    """Avoid Toolkit pipeline reinterpretation of direct or corrected recipes."""
    native = _toy_native()
    spec = native.spec
    direct = dict(spec.outputs)
    direct["forces"] = DirectOutput(
        tensor=TensorSpec(
            shape="[N,3]", native_dtype=torch.float32, quantity="force", unit="eV/Angstrom"
        )
    )
    native._spec = replace(spec, outputs=direct)
    with pytest.raises(ValueError, match="only uncorrected forces derived from energy"):
        SevenNetWrapper(native)

    corrected = dict(spec.outputs)
    corrected["stress_contribution"] = DirectOutput(
        tensor=TensorSpec(
            shape="[B,3,3]", native_dtype=torch.float32, quantity="stress", unit="eV/Angstrom^3"
        )
    )
    corrected["stress"] = StressFromEnergy(contribution="stress_contribution")
    native._spec = replace(spec, outputs=corrected)
    with pytest.raises(ValueError, match="only uncorrected stress derived from energy"):
        SevenNetWrapper(native)


def test_required_conditioning_and_original_index_range_are_checked() -> None:
    """Reject missing AIMNet2 charge and values that would wrap during narrowing."""
    native = _toy_native(family="aimnet2", layout="matrix").eval()
    missing_charge = _toy_data(family="aimnet2", layout="matrix")
    missing_charge.charge = None
    with pytest.raises(ValueError, match="requires conditioning field 'charge'"):
        AIMNet2Wrapper(native)(missing_charge)

    sevennet = _toy_native().eval()
    invalid = _toy_data()
    invalid.atomic_numbers = torch.tensor([2**32 + 1, 8], dtype=torch.int64)
    with pytest.raises(ValueError, match="fit in int32"):
        SevenNetWrapper(sevennet)(invalid)


def test_int32_toolkit_indices_skip_representability_reductions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Adapt int32 wrapper indices without launching a range-reduction check."""
    data = _toy_data()
    data.atomic_numbers = data.atomic_numbers.to(torch.int32)
    calls: list[torch.Tensor] = []
    tensor_any = torch.Tensor.any

    def record_any(tensor: torch.Tensor, *args: object, **kwargs: object) -> torch.Tensor:
        calls.append(tensor)
        return tensor_any(tensor, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "any", record_any)
    result = SevenNetWrapper(_toy_native(), active_outputs=("energy",))(data)

    assert result["energy"].shape == (1, 1)
    assert calls == []


@pytest.mark.parametrize(
    "dtype",
    (
        torch.int8,
        torch.int16,
        torch.int32,
        torch.int64,
        torch.uint8,
        torch.uint16,
        torch.uint32,
        torch.uint64,
    ),
)
def test_integer_toolkit_indices_are_supported(dtype: torch.dtype) -> None:
    """Accept supported integer Toolkit indices when values fit int32."""
    data = _toy_data()
    data.atomic_numbers = torch.tensor((1, 8), dtype=dtype)
    data.neighbor_list = torch.tensor(((0, 1), (1, 0)), dtype=dtype)
    result = SevenNetWrapper(_toy_native(), active_outputs=("energy",))(data)

    assert tuple(result) == ("energy",)
    assert result["energy"].shape == (1, 1)
    assert torch.isfinite(result["energy"]).all()


@pytest.mark.parametrize(
    ("dtype", "invalid_value"),
    (
        (torch.int64, 2**31),
        (torch.int64, -(2**31) - 1),
        (torch.uint32, 2**31),
        (torch.uint64, 2**64 - 1),
    ),
)
def test_integer_toolkit_indices_reject_values_before_int32_narrowing(
    dtype: torch.dtype, invalid_value: int
) -> None:
    """Reject values outside int32 before a wrapping conversion."""
    data = _toy_data()
    data.neighbor_list = torch.tensor(((invalid_value, 1), (1, 0)), dtype=dtype)

    with pytest.raises(ValueError, match="fit in int32"):
        SevenNetWrapper(_toy_native(), active_outputs=("energy",))(data)


def test_toolkit_pipeline_differentiates_once_then_applies_whole_system_pbc_mask() -> None:
    """Differentiate valid cells once, then mask completed nonperiodic stress."""
    native = _toy_native().eval()
    periodic = _toy_data()
    nonperiodic = periodic.model_copy(update={"pbc": torch.zeros_like(periodic.pbc)})
    data = Batch.from_data_list([periodic, nonperiodic])
    wrapper = SevenNetWrapper(native, active_outputs=("energy",)).eval()
    pipeline = PipelineModelWrapper(groups=[PipelineGroup(steps=[wrapper], use_autograd=True)])
    pipeline.model_config.active_outputs = {"energy", "forces", "stress"}
    result = pipeline(data)

    assert tuple(result) == ("energy", "forces", "stress")
    assert result["energy"].shape == (2, 1)
    assert result["forces"].shape == (4, 3)
    assert result["stress"].shape == (2, 3, 3)
    assert torch.isfinite(result["energy"]).all()
    assert torch.isfinite(result["forces"]).all()
    assert torch.isfinite(result["stress"]).all()
    assert result["stress"][1].abs().sum() > 0

    pbc = data.pbc.reshape(-1, 3)
    mask = pbc.any(-1).to(result["stress"].dtype)
    result["stress"] = result["stress"] * mask[:, None, None]
    assert result["stress"][0].abs().sum() > 0
    torch.testing.assert_close(result["stress"][1], torch.zeros((3, 3)))


def test_distribution_contract_and_teardown_are_truthful() -> None:
    """Declare no distributed spec and reject setup without making teardown stateful."""
    native = _toy_native()
    wrapper = SevenNetWrapper(native)

    assert wrapper.distribution_spec() is None
    with pytest.raises(NotImplementedError, match="does not implement Toolkit distributed"):
        wrapper.distributed_setup(object())
    wrapper.distributed_teardown()
    wrapper.distributed_teardown()


@pytest.mark.parametrize("case", (MACE, SEVENNET, AIMNET2, UMA), ids=lambda case: case.name)
def test_config_uses_spec_cutoff_layout_and_active_outputs(case: FamilyCase) -> None:
    """Build Toolkit declarations from spec records rather than family defaults."""
    device = torch.device("cpu")
    if not case.capabilities.supports_cpu_construction:
        pytest.skip("configuration contract needs no CUDA model construction")
    native = case.make_model(device, validate_inputs=False)
    wrapper = _WRAPPERS[case.name](native, active_outputs=("energy",))
    neighbor = wrapper.model_config.neighbor_config

    assert wrapper.model_config.outputs == frozenset(native.spec.outputs)
    assert wrapper.model_config.required_inputs == frozenset(
        {name for name in native.spec.conditioning if name in native.spec.required_inputs}
        | ({"task_index"} if "task_index" in native.spec.required_inputs else set())
    )
    assert neighbor.cutoff == native.spec.neighbors[0].cutoff
    assert neighbor.format.value == case.capabilities.layout
    assert neighbor.half_list is False and neighbor.skin == 0.0
    assert wrapper.model_config.active_outputs == {"energy"}
