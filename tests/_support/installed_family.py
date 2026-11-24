# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Create an importable external-family package outside the source checkout."""

from __future__ import annotations

from pathlib import Path


def write_external_family_package(site_dir: Path, *, module_name: str, model_type: str) -> Path:
    """Write a minimal native family package into a test-created site directory.

    The generated module imports only the installed public Models API and
    PyTorch. It registers itself on explicit import and supports position-based
    COO geometry, energy-derived forces, typed reconstruction, and checkpoint
    save/load delegation.

    Parameters
    ----------
    site_dir : pathlib.Path
        Temporary site directory placed on the test process's import path.
    module_name : str
        Python package name for the isolated extension.
    model_type : str
        Namespaced ID used by the explicit first-party registration function.

    Returns
    -------
    pathlib.Path
        Path to the generated package's ``__init__.py``.
    """
    if not module_name.isidentifier():
        raise ValueError("module_name must be a Python identifier")
    if not model_type or any(not segment.isidentifier() for segment in model_type.split(".")):
        raise ValueError("model_type must contain non-empty identifier segments")
    package = site_dir / module_name
    package.mkdir(parents=True, exist_ok=True)
    source = '''
import torch
from pydantic import BaseModel, ConfigDict
from torch import nn

from nvalchemi_models import load_model, save_model
from nvalchemi_models.execution import DerivativeSupport, TransformSupport
from nvalchemi_models.registry import register_model_type
from nvalchemi_models.potentials import PotentialOutputs, PotentialRequest
from nvalchemi_models.runners import make_predictor, make_training_runner
from nvalchemi_models.specs import (
    DirectOutput,
    ForcesFromEnergy,
    ModelSpec,
    NeighborSpec,
    RepresentationSpec,
    TensorSpec,
)

MODEL_TYPE = "__MODEL_TYPE__"


class Construction(BaseModel):
    """JSON-safe construction for the external fixture model."""

    model_config = ConfigDict(frozen=True, extra="forbid")
    scale: float = 1.0


_ENERGY = TensorSpec(shape="[B,1]", native_dtype=torch.float64, quantity="energy", unit="eV")
_SPEC = ModelSpec(
    representation=RepresentationSpec(name="ordinary", assumptions=()),
    neighbors=(
        NeighborSpec(
            name="neighbors",
            layout="coo",
            cutoff=2.0,
            direction="receiver_minus_sender",
            shifts="lattice_or_cartesian",
            padding="none",
        ),
    ),
    required_inputs=frozenset(
        {"atomic_numbers", "batch_idx", "batch_ptr", "edge_index", "edge_vectors"}
    ),
    optional_inputs=frozenset(),
    tensors={
        "atomic_numbers": TensorSpec(
            shape="[N]", native_dtype=torch.int32, quantity="atomic number", unit=None
        ),
        "batch_idx": TensorSpec(shape="[N]", native_dtype=torch.int32, quantity="graph index", unit=None),
        "batch_ptr": TensorSpec(shape="[B+1]", native_dtype=torch.int32, quantity="graph offsets", unit=None),
        "edge_index": TensorSpec(shape="[2,E]", native_dtype=torch.int32, quantity="COO indices", unit=None),
        "edge_vectors": TensorSpec(
            shape="[E,3]", native_dtype=torch.float32, quantity="edge displacement", unit="Angstrom"
        ),
    },
    conditioning={},
    outputs={"energy": DirectOutput(tensor=_ENERGY), "forces": ForcesFromEnergy()},
)
_DERIVATIVES = DerivativeSupport(
    forward=True,
    input_adjoints=True,
    parameter_gradients=True,
    force_stress_parameter_gradients=True,
)
_TRANSFORMS = TransformSupport(
    dynamic_fx=True,
    compilation=True,
    halo=False,
    fullgraph_forward_required=True,
    fullgraph_derivatives_required=True,
)


class ExternalModel(nn.Module):
    """Small external model implementing only the documented native protocol."""

    spec = _SPEC
    canonical_derivatives = _DERIVATIVES
    canonical_transforms = _TRANSFORMS

    def __init__(self, construction, *, device=None, validate_inputs=False):
        super().__init__()
        if type(construction) is not Construction:
            raise TypeError("construction must be a Construction record")
        self.config = construction
        self.scale = nn.Parameter(torch.tensor([construction.scale], dtype=torch.float32))
        self.scale_alias = self.scale
        offset = torch.tensor([0.125], dtype=torch.float32)
        self.register_buffer("offset", offset)
        self.register_buffer("offset_alias", offset)
        self.register_buffer("scratch", torch.tensor([4.0]), persistent=False)
        self._validate_inputs = validate_inputs
        self._source_provenance = {}
        if device is not None:
            self.to(device)

    @property
    def device(self):
        return self.scale.device

    @property
    def validate_inputs(self):
        return self._validate_inputs

    def validate_prepared_inputs(self, inputs, *, check_values=False):
        del check_values
        if set(inputs) != _SPEC.required_inputs:
            raise ValueError("invalid external prepared input keys")
        if inputs["edge_vectors"].shape[1:] != (3,):
            raise ValueError("edge_vectors must have shape [E,3]")
        if inputs["edge_vectors"].device != self.device:
            raise ValueError("prepared inputs and external model must share a device")

    def forward(self, inputs, *, halo=None):
        if halo is not None:
            raise ValueError("external fixture does not support halo contexts")
        self.validate_prepared_inputs(inputs)
        energy = self.scale * inputs["edge_vectors"].square().sum()
        energy = energy + self.offset
        return {"energy": energy.to(torch.float64).reshape(1, 1)}

    def export_construction(self):
        return Construction(scale=float(self.config.scale))

    @classmethod
    def from_construction(cls, construction, *, device=None, validate_inputs=False):
        return cls(construction, device=device, validate_inputs=validate_inputs)

    @classmethod
    def from_checkpoint(cls, path, *, device=None, validate_inputs=False):
        model = load_model(path, device=device, validate_inputs=validate_inputs)
        if type(model) is not cls:
            raise ValueError(f"checkpoint model_type does not match {cls.__name__}")
        return model

    def save_checkpoint(self, path):
        return save_model(self, path)

    def make_predictor(self, example_batch, request, *, compile_derivatives=False):
        return make_predictor(
            self, example_batch, request, compile_derivatives=compile_derivatives
        )

    def make_training_runner(self, example_batch, request):
        return make_training_runner(self, example_batch, request)


register_model_type(
    MODEL_TYPE,
    model_class=ExternalModel,
    construction_type=Construction,
    construction_version=1,
)
'''.replace("__MODEL_TYPE__", model_type)
    module_path = package / "__init__.py"
    module_path.write_text(source, encoding="utf-8")
    return module_path
