# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pinned package paths and public export contracts."""

from __future__ import annotations

import importlib
import inspect
from dataclasses import FrozenInstanceError
from pathlib import Path

import pytest

import nvalchemi_models
from nvalchemi_models import potentials
from nvalchemi_models.execution import DerivativeSupport, TransformSupport
from nvalchemi_models.models import NativeModel
from nvalchemi_models.potentials import PotentialRequest

PUBLIC_MODULES = frozenset(
    {
        "nvalchemi_models",
        "nvalchemi_models.registry",
        "nvalchemi_models.potentials",
        "nvalchemi_models.specs",
        "nvalchemi_models.inputs",
        "nvalchemi_models.geometry",
        "nvalchemi_models.derivatives",
        "nvalchemi_models.execution",
        "nvalchemi_models.compilation",
        "nvalchemi_models.runners",
        "nvalchemi_models.models",
        "nvalchemi_models.models.protocols",
        "nvalchemi_models.models.aimnet2",
        "nvalchemi_models.models.aimnet2.config",
        "nvalchemi_models.models.aimnet2.model",
        "nvalchemi_models.models.aimnet2.checkpoint",
        "nvalchemi_models.models.chi",
        "nvalchemi_models.models.chi.config",
        "nvalchemi_models.models.chi.model",
        "nvalchemi_models.models.chi.checkpoint",
        "nvalchemi_models.models.chi.spec",
        "nvalchemi_models.models.chi.training",
        "nvalchemi_models.models.chi.domain_decomposition",
        "nvalchemi_models.models.mace",
        "nvalchemi_models.models.mace.config",
        "nvalchemi_models.models.mace.model",
        "nvalchemi_models.models.mace.checkpoint",
        "nvalchemi_models.models.mace.spec",
        "nvalchemi_models.models.sevennet",
        "nvalchemi_models.models.sevennet.config",
        "nvalchemi_models.models.sevennet.model",
        "nvalchemi_models.models.sevennet.checkpoint",
        "nvalchemi_models.models.uma",
        "nvalchemi_models.models.uma.config",
        "nvalchemi_models.models.uma.model",
        "nvalchemi_models.models.uma.checkpoint",
        "nvalchemi_models.kernels",
        "nvalchemi_models.kernels.uma",
        "nvalchemi_models.nn",
    }
)

MODEL_EXPORTS = (
    "AIMNet2Config",
    "AIMNet2Model",
    "ChiConfig",
    "ChiModel",
    "MACEConfig",
    "MACEModel",
    "NativeModel",
    "SevenNetConfig",
    "SevenNetModel",
    "UMAConfig",
    "UMAModel",
)

FAMILY_EXPORTS = {
    "aimnet2": ("AIMNet2Config", "AIMNet2Model", "make_spec"),
    "mace": ("MACEConfig", "MACEModel", "make_spec"),
    "sevennet": ("SevenNetConfig", "SevenNetModel", "make_spec"),
    "uma": ("UMAConfig", "UMAMergeConditioning", "UMAModel", "make_spec"),
    "chi": ("ChiConfig", "ChiModel", "make_spec"),
}

PUBLIC_COMPONENT_EXPORTS = {
    "nvalchemi_models.specs": {
        "ModelSpec",
        "TensorSpec",
        "NeighborSpec",
        "ConditioningSpec",
        "RepresentationSpec",
        "DirectOutput",
        "ForcesFromEnergy",
        "StressFromEnergy",
    },
    "nvalchemi_models.geometry": {"GeometryContext", "coo_geometry", "matrix_geometry"},
    "nvalchemi_models.derivatives": {"derive", "resolve_outputs"},
    "nvalchemi_models.execution": {
        "DerivativeSupport",
        "OperationBinding",
        "OperationCandidate",
        "OptimizedGraphInputs",
        "TransformSupport",
        "prepare_execution",
        "validate_execution",
    },
    "nvalchemi_models.compilation": {"compile_calculation"},
    "nvalchemi_models.runners": {"make_predictor", "make_training_runner"},
    "nvalchemi_models.inputs": {"normalize_graph_index", "prepare_inputs", "validate_graph_index"},
    "nvalchemi_models.nn": {"FastF32Linear"},
    "nvalchemi_models.models.protocols": {
        "NativeModel",
        "OptimizedFamilyExecution",
        "OptimizedGraphInputs",
    },
}


def _public_modules_on_disk() -> set[str]:
    """Discover public paths without importing private packages."""
    root = Path(nvalchemi_models.__file__).parent
    result = {"nvalchemi_models"}
    for path in root.rglob("*.py"):
        relative = path.relative_to(root)
        directories = relative.parts[:-1]
        filename = relative.name
        if any(part.startswith("_") for part in directories):
            continue
        if filename != "__init__.py" and filename.startswith("_"):
            continue
        module_parts = list(directories)
        if filename != "__init__.py":
            module_parts.append(path.stem)
        if module_parts:
            result.add("nvalchemi_models." + ".".join(module_parts))
    return result


def test_public_module_inventory_and_explicit_exports_are_pinned() -> None:
    assert _public_modules_on_disk() == PUBLIC_MODULES

    for name in sorted(PUBLIC_MODULES):
        module = importlib.import_module(name)
        assert isinstance(module.__all__, tuple), name
        assert all(hasattr(module, export) for export in module.__all__), name


@pytest.mark.parametrize("name", ["backends", "kernels"])
def test_mace_fastf32_implementation_uses_only_private_package_paths(name: str) -> None:
    """The old package paths must not remain as compatibility shims."""
    mace = Path(nvalchemi_models.__file__).parent / "models" / "mace"
    assert not (mace / name).exists()
    assert not (mace / f"{name}.py").exists()
    assert (mace / f"_{name}" / "__init__.py").is_file()
    private_root = f"nvalchemi_models.models.mace._{name}"
    assert not any(
        module == private_root or module.startswith(private_root + ".")
        for module in _public_modules_on_disk()
    )


def test_root_and_models_facades_export_the_approved_types() -> None:
    models = importlib.import_module("nvalchemi_models.models")

    assert nvalchemi_models.__all__ == ("load_model", "save_model")
    assert callable(nvalchemi_models.load_model)
    assert callable(nvalchemi_models.save_model)
    assert models.__all__ == MODEL_EXPORTS
    assert all(hasattr(models, name) for name in MODEL_EXPORTS)
    assert potentials.__all__ == ("PotentialOutputs", "PotentialRequest")
    assert inspect.isclass(NativeModel)


@pytest.mark.parametrize("family, exports", tuple(FAMILY_EXPORTS.items()))
def test_family_facades_export_only_supported_types(family: str, exports: tuple[str, ...]) -> None:
    module = importlib.import_module(f"nvalchemi_models.models.{family}")

    assert module.__all__ == exports
    assert all(hasattr(module, name) for name in exports)


@pytest.mark.parametrize("family, exports", tuple(FAMILY_EXPORTS.items()))
def test_public_configuration_and_model_modules_export_the_same_classes(
    family: str, exports: tuple[str, ...]
) -> None:
    package = importlib.import_module(f"nvalchemi_models.models.{family}")
    config = importlib.import_module(f"nvalchemi_models.models.{family}.config")
    model = importlib.import_module(f"nvalchemi_models.models.{family}.model")

    for name in exports:
        module = model if name.endswith("Model") or name == "make_spec" else config
        assert name in module.__all__
        assert getattr(module, name) is getattr(package, name)


CHECKPOINT_EXPORTS = {
    "aimnet2": ("AIMNet2Construction",),
    "mace": ("MACEConstruction",),
    "sevennet": ("SevenNetConstruction",),
    "uma": ("UMAConstruction",),
}


@pytest.mark.parametrize("family, exports", tuple(CHECKPOINT_EXPORTS.items()))
def test_family_checkpoint_modules_export_only_construction_records(
    family: str, exports: tuple[str, ...]
) -> None:
    module = importlib.import_module(f"nvalchemi_models.models.{family}.checkpoint")

    assert module.__all__ == exports
    assert all(hasattr(module, name) for name in exports)


def test_family_registry_exports_only_explicit_registration() -> None:
    module = importlib.import_module("nvalchemi_models.registry")

    assert module.__all__ == ("register_model_type",)
    assert callable(module.register_model_type)


def test_nn_exports_only_the_supported_fastf32_layer() -> None:
    nn = importlib.import_module("nvalchemi_models.nn")

    assert nn.__all__ == ("FastF32Linear",)
    assert callable(nn.FastF32Linear.from_linear)
    assert not any(name.startswith("nvalchemi_models.nn.") for name in PUBLIC_MODULES)


def test_public_component_names_live_at_their_documented_modules() -> None:
    for module_name, names in PUBLIC_COMPONENT_EXPORTS.items():
        module = importlib.import_module(module_name)
        assert names <= set(module.__all__)
        assert all(hasattr(module, name) for name in names)


def test_potential_request_is_immutable_and_validates_public_output_names() -> None:
    request = PotentialRequest(("stress", "energy", "forces"))

    assert request.outputs == frozenset({"energy", "forces", "stress"})
    assert request.requires("forces")
    assert hash(request) == hash(PotentialRequest(("forces", "energy", "stress")))
    with pytest.raises(ValueError, match="at least one"):
        PotentialRequest(())
    with pytest.raises(ValueError, match="non-empty"):
        PotentialRequest(("",))


def test_potential_request_accepts_iterables_and_rejects_a_bare_string() -> None:
    assert PotentialRequest(("energy",)).outputs == frozenset({"energy"})
    assert PotentialRequest(["energy", "forces"]).outputs == frozenset({"energy", "forces"})
    assert PotentialRequest(name for name in ("energy", "stress")).outputs == frozenset(
        {"energy", "stress"}
    )
    with pytest.raises(TypeError, match=r"not a string.*\('energy',\)"):
        PotentialRequest("energy")


def test_shared_model_api_exports_are_limited_to_supported_workflows() -> None:
    for name in (
        "specs",
        "inputs",
        "geometry",
        "derivatives",
        "execution",
        "compilation",
        "models.protocols",
    ):
        module = importlib.import_module(f"nvalchemi_models.{name}")
        assert set(module.__all__) == PUBLIC_COMPONENT_EXPORTS[module.__name__]


def test_execution_support_records_validate_and_export_only_their_contract() -> None:
    derivatives = DerivativeSupport(
        forward=True,
        input_adjoints=True,
        parameter_gradients=True,
        force_stress_parameter_gradients=True,
    )
    transforms = TransformSupport(
        dynamic_fx=True,
        compilation=True,
        halo=False,
        fullgraph_forward_required=False,
        fullgraph_derivatives_required=True,
    )
    assert derivatives.force_stress_parameter_gradients
    assert transforms.fullgraph_derivatives_required
    with pytest.raises(FrozenInstanceError):
        derivatives.forward = False
    with pytest.raises(TypeError, match="boolean"):
        DerivativeSupport(
            forward=True,
            input_adjoints=1,
            parameter_gradients=False,
            force_stress_parameter_gradients=False,
        )
    with pytest.raises(ValueError, match="forward support"):
        DerivativeSupport(
            forward=False,
            input_adjoints=True,
            parameter_gradients=False,
            force_stress_parameter_gradients=False,
        )
    with pytest.raises(ValueError, match="force/stress parameter gradients"):
        DerivativeSupport(
            forward=True,
            input_adjoints=False,
            parameter_gradients=True,
            force_stress_parameter_gradients=True,
        )
    with pytest.raises(ValueError, match="fullgraph requirements"):
        TransformSupport(
            dynamic_fx=True,
            compilation=False,
            halo=False,
            fullgraph_forward_required=False,
            fullgraph_derivatives_required=True,
        )
