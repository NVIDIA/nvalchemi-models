# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Construction and ownership contracts of immutable scientific specifications."""

from __future__ import annotations

import pytest
import torch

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
from tests._support.model_api import spec, tensor


def test_spec_owns_nested_collections_and_keyword_only_records() -> None:
    required, optional = {"charge"}, {"spin"}
    tensors = {"charge": tensor("[B]", "charge", "e"), "spin": tensor("[B]", "spin", "1")}
    condition = {
        "charge": ConditioningSpec(
            meaning="total",
            omission="forbidden",
            domain="real",
        )
    }
    outputs = {"energy": DirectOutput(tensor=tensor("[B,1]"))}
    assumptions = ["fixed task"]
    representation = RepresentationSpec(name="ordinary", assumptions=assumptions)
    value = ModelSpec(
        representation=representation,
        neighbors=[],
        required_inputs=required,
        optional_inputs=optional,
        tensors=tensors,
        conditioning=condition,
        outputs=outputs,
    )
    required.clear()
    optional.clear()
    tensors.clear()
    condition.clear()
    outputs.clear()
    assumptions.clear()
    assert value.required_inputs == frozenset({"charge"})
    assert value.optional_inputs == frozenset({"spin"})
    assert set(value.tensors) == {"charge", "spin"}
    assert set(value.conditioning) == {"charge"}
    assert set(value.outputs) == {"energy"}
    assert not hasattr(value.conditioning["charge"], "tensor")
    assert not hasattr(value.conditioning["charge"], "required")
    assert value.neighbors == ()
    assert value.representation.assumptions == ("fixed task",)
    with pytest.raises(TypeError):
        value.outputs["extra"] = DirectOutput(tensor=tensor("[B,1]"))
    assert not hasattr(value, "family")
    assert not hasattr(value, "model_type")
    with pytest.raises(TypeError):
        TensorSpec("[B,1]", "float32", "energy", "eV")


@pytest.mark.parametrize("cutoff", [0.0, -1.0, float("nan"), float("inf")])
def test_invalid_neighbor_cutoff(cutoff: float) -> None:
    with pytest.raises(ValueError, match="cutoff"):
        NeighborSpec(
            name="main",
            layout="coo",
            cutoff=cutoff,
            direction="receiver_minus_sender",
            shifts="lattice_or_cartesian",
            padding="none",
        )


def test_input_declarations_must_be_complete_disjoint_and_conditioning_consistent() -> None:
    base = dict(
        representation=RepresentationSpec(name="ordinary", assumptions=()),
        neighbors=(),
        required_inputs={"q"},
        optional_inputs=set(),
        tensors={"q": tensor("[B]")},
        conditioning={},
        outputs={},
    )
    with pytest.raises(ValueError, match="disjoint"):
        ModelSpec(**(base | {"optional_inputs": {"q"}}))
    with pytest.raises(ValueError, match="declarations"):
        ModelSpec(**(base | {"tensors": {}}))
    optional_condition = ConditioningSpec(
        meaning="total",
        omission="model_default",
        domain="real",
    )
    with pytest.raises(ValueError, match="omission"):
        ModelSpec(**(base | {"conditioning": {"q": optional_condition}}))
    with pytest.raises(ValueError, match="accepted input"):
        ModelSpec(**(base | {"conditioning": {"unknown": optional_condition}}))


@pytest.mark.parametrize(
    "outputs",
    [
        {"forces": ForcesFromEnergy()},
        {"energy": DirectOutput(tensor=tensor("[B]")), "forces": ForcesFromEnergy()},
        {
            "energy": DirectOutput(tensor=tensor("[B,1]", "charge", "e")),
            "forces": ForcesFromEnergy(),
        },
        {"energy": ForcesFromEnergy(), "forces": ForcesFromEnergy()},
        {"energy": DirectOutput(tensor=tensor("[B,1]")), "other": StressFromEnergy()},
        {
            "energy": DirectOutput(tensor=tensor("[B,1]")),
            "forces": ForcesFromEnergy(contribution="missing"),
        },
        {
            "energy": DirectOutput(tensor=tensor("[B,1]")),
            "forces": ForcesFromEnergy(contribution="bad"),
            "bad": DirectOutput(tensor=tensor("[N,3]")),
        },
    ],
)
def test_invalid_derivative_relationships_are_rejected(outputs) -> None:
    with pytest.raises(ValueError):
        spec(outputs)


def test_direct_force_stress_spec_needs_no_energy() -> None:
    value = spec(
        {
            "forces": DirectOutput(tensor=tensor("[N,3]", "forces", "eV/Angstrom")),
            "stress": DirectOutput(tensor=tensor("[B,3,3]", "stress", "eV/Angstrom^3")),
        }
    )
    assert set(value.outputs) == {"forces", "stress"}


@pytest.mark.parametrize(
    "destination,shape,unit",
    [("forces", "[N,3]", "eV/Angstrom"), ("stress", "[B,3,3]", "eV/Angstrom^3")],
)
@pytest.mark.parametrize("bad", ["dtype", "shape", "unit"])
def test_contribution_declaration_matches_final_derivative_contract(
    destination, shape, unit, bad
) -> None:
    declaration = dict(shape=shape, native_dtype=torch.float32, quantity=destination, unit=unit)
    declaration.update(
        {
            "dtype": {"native_dtype": torch.float64},
            "shape": {"shape": "[B,1]"},
            "unit": {"unit": "eV"},
        }[bad]
    )
    recipe_type = ForcesFromEnergy if destination == "forces" else StressFromEnergy
    with pytest.raises(ValueError, match="contribution"):
        spec(
            {
                "energy": DirectOutput(tensor=tensor("[B,1]")),
                destination: recipe_type(contribution="term"),
                "term": DirectOutput(tensor=TensorSpec(**declaration)),
            }
        )


@pytest.mark.parametrize("dtype", ["float32", "real", None, 32])
def test_native_dtype_requires_a_concrete_torch_dtype(dtype) -> None:
    with pytest.raises(TypeError, match="native_dtype"):
        TensorSpec(shape="[B]", native_dtype=dtype, quantity="charge", unit="e")


def test_conversion_declarations_are_optional_owned_and_input_only() -> None:
    native = tensor("[B]")
    assert native.native_dtype == torch.float32
    assert native.convertible_shapes == native.convertible_dtypes == ()
    shapes, dtypes = ["[B,1]"], ["int", torch.float64]
    declared = TensorSpec(
        shape="[B]",
        native_dtype=torch.float32,
        quantity="charge",
        unit="e",
        convertible_shapes=shapes,
        convertible_dtypes=dtypes,
    )
    shapes.clear()
    dtypes.clear()
    assert declared.convertible_shapes == ("[B,1]",)
    assert declared.convertible_dtypes == ("int", torch.float64)
    with pytest.raises(ValueError, match="output.*conversion"):
        spec({"charge": DirectOutput(tensor=declared)})


@pytest.mark.parametrize("source", ["float", "integer", "bool", None])
def test_conversion_categories_have_explicit_membership(source) -> None:
    with pytest.raises(ValueError, match="convertible dtype"):
        TensorSpec(
            shape="[B]",
            native_dtype=torch.float32,
            quantity="charge",
            unit="e",
            convertible_dtypes=(source,),
        )
