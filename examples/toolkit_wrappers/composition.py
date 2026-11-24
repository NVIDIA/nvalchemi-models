# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Complete calculations and checked eager pipelines for the pinned Toolkit."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from typing import Any

import torch
from nvalchemi.data import AtomicData, Batch
from nvalchemi.models.base import ModelConfig, NeighborConfig, NeighborListFormat
from nvalchemi.models.pipeline import PipelineModelWrapper
from torch import nn

from nvalchemi_models.derivatives import resolve_outputs
from nvalchemi_models.geometry import coo_geometry, matrix_geometry
from nvalchemi_models.inputs import prepare_inputs
from nvalchemi_models.potentials import PotentialRequest
from nvalchemi_models.specs import (
    DirectOutput,
    ForcesFromEnergy,
    ModelSpec,
    StressFromEnergy,
    TensorSpec,
)

from ._common import ToolkitWrapper, _toolkit_inputs, _validate_live_execution


def _energy(value: torch.Tensor, systems: int, name: str) -> torch.Tensor:
    """Check each energy before addition can absorb accidental broadcasting."""
    if value.shape != (systems, 1):
        raise ValueError(f"{name} energy must have shape [B,1]")
    return value


class CombinedCalculation(nn.Module):
    """Register, compose, and resolve one complete tensor-only calculation.

    Parameters
    ----------
    native : torch.nn.Module
        Native Models module. Its own Coulomb subtraction remains in its energy.
    request : PotentialRequest
        Final output selection, retained independently of Toolkit overrides.
    terms : sequence of torch.nn.Module, optional
        Physics modules called as ``term(batch, geometry, raw_native_outputs)``.
        Each returns energy ``[B,1]`` in eV. A term declaring ``fixed=True``
        supplies both forces ``[N,3]`` and stress ``[B,3,3]`` in final units;
        these derivatives and its energy are independent of trained parameters
        and predicted charges. Other terms supply differentiable energy only.
    execution : prepared execution or None, optional
        The same native module's live prepared execution.
    spec : ModelSpec or None, optional
        Complete output recipes. Without physics, the native recipes apply.
        With physics, default native energy recipes become hybrid recipes using
        ``differentiable_energy``, ``direct_forces``, and ``direct_stress``.
        An explicit spec can select native alternate sources/direct outputs and
        contributions already present in the assembled raw mapping.
    training : bool, default=False
        Explicit parameter-gradient intent; retains derivative graphs without
        changing native layer modes or trainability.

    Notes
    -----
    This example uses position-based COO or matrix geometry.
    Prepare topology outside compilation. Physics adapters consume a separate
    ``physics_neighbor_matrix`` and ``physics_neighbor_matrix_shifts``; these
    must cover each physics cutoff even when the native cutoff is smaller.
    Compile this complete module with ``compile_calculation(..., fullgraph=True)``.
    """

    def __init__(
        self,
        native: nn.Module,
        request: PotentialRequest,
        *,
        terms: Sequence[nn.Module] = (),
        execution: Callable | None = None,
        spec: ModelSpec | None = None,
        training: bool = False,
    ) -> None:
        super().__init__()
        if not isinstance(request, PotentialRequest):
            raise TypeError("request must be a PotentialRequest")
        if type(training) is not bool:
            raise TypeError("training must be boolean")
        if len(native.spec.neighbors) != 1:
            raise ValueError("CombinedCalculation requires one native neighbor relation")
        self.native = native
        self.terms = nn.ModuleList(terms)
        self.request = request
        self.training_intent = training
        self.layout = native.spec.neighbors[0].layout
        if self.layout not in {"coo", "matrix"}:
            raise ValueError("CombinedCalculation supports COO or matrix native geometry")
        object.__setattr__(self, "_execution", execution)
        self._fixed = tuple(bool(getattr(term, "fixed", False)) for term in terms)
        if any(
            fixed and any(p.requires_grad for p in term.parameters())
            for term, fixed in zip(terms, self._fixed, strict=True)
        ):
            raise ValueError("fixed physics terms cannot contain trainable parameters")
        if spec is None and terms:
            ToolkitWrapper._validate_pipeline_recipes(native.spec)
            outputs = dict(native.spec.outputs)
            outputs["differentiable_energy"] = outputs["energy"]
            for name, shape, quantity, unit in (
                ("direct_forces", "[N,3]", "force", "eV/Angstrom"),
                ("direct_stress", "[B,3,3]", "stress", "eV/Angstrom^3"),
            ):
                outputs[name] = DirectOutput(
                    tensor=TensorSpec(
                        shape=shape, native_dtype=torch.float32, quantity=quantity, unit=unit
                    )
                )
            outputs["forces"] = ForcesFromEnergy(
                source="differentiable_energy", contribution="direct_forces"
            )
            outputs["stress"] = StressFromEnergy(
                source="differentiable_energy", contribution="direct_stress"
            )
            spec = replace(native.spec, outputs=outputs)
        self.spec = native.spec if spec is None else spec
        self.canonical_derivatives = native.canonical_derivatives
        self.canonical_transforms = native.canonical_transforms
        ToolkitWrapper._validate_active_outputs(request.outputs, self.spec)
        self.validate_request(request, training=training)

    def validate_request(self, request: PotentialRequest, *, training: bool) -> None:
        """Validate final native derivative requirements before any execution."""
        required = set(request.outputs) & self.native.spec.outputs.keys()
        for name in ("forces", "stress"):
            if name in request.outputs:
                required.add(name)
        if not required:
            required.add("energy")
        _validate_live_execution(
            self.native, PotentialRequest(required), self._execution, training=training
        )
        derived = any(
            name in request.outputs
            and isinstance(self.spec.outputs[name], (ForcesFromEnergy, StressFromEnergy))
            for name in ("forces", "stress")
        )
        report = (
            self.native.canonical_derivatives
            if self._execution is None
            else self._execution.report.derivatives
        )
        if derived and not report.input_adjoints:
            raise ValueError("complete derivative recipes require native input adjoints")
        if derived and training and not report.force_stress_parameter_gradients:
            raise ValueError("complete force/stress training requires mixed parameter gradients")

    def forward(self, batch: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """Prepare one geometry, add terms once, and resolve the final request."""
        needs_derivatives = any(
            name in self.request.outputs
            and isinstance(self.spec.outputs[name], (ForcesFromEnergy, StressFromEnergy))
            for name in ("forces", "stress")
        )
        needs_autograd = needs_derivatives or self.training_intent
        if needs_autograd and torch.is_inference_mode_enabled():
            raise RuntimeError(
                "Energy-derived outputs and training require autograd; "
                "use torch.no_grad() instead of torch.inference_mode()."
            )
        self.validate_request(self.request, training=self.training_intent)
        forces = "forces" in self.request.outputs and isinstance(
            self.spec.outputs["forces"], ForcesFromEnergy
        )
        stress = "stress" in self.request.outputs and isinstance(
            self.spec.outputs["stress"], StressFromEnergy
        )
        prepare = coo_geometry if self.layout == "coo" else matrix_geometry
        allowed = self.native.spec.required_inputs | self.native.spec.optional_inputs
        # Physics topology does not belong to the native mapping contract.
        native_batch = {
            key: value for key, value in batch.items() if not key.startswith("physics_")
        }
        native_batch = prepare_inputs(self.native, native_batch)
        with torch.enable_grad():
            inputs, geometry = prepare(native_batch, forces=forces, stress=stress)
            inputs = {key: value for key, value in inputs.items() if key in allowed}
            execution = self.native if self._execution is None else self._execution
            raw = dict(execution(inputs))
            systems = geometry.batch_ptr.shape[0] - 1
            total = _energy(raw["energy"], systems, "native")
            differentiable = total
            direct_forces = torch.zeros_like(geometry.positions, dtype=torch.float32)
            direct_stress = total.new_zeros((systems, 3, 3), dtype=torch.float32)
            for term, fixed in zip(self.terms, self._fixed, strict=True):
                contribution = term(batch, geometry, raw)
                energy = _energy(contribution["energy"], systems, type(term).__name__)
                if energy.device != total.device:
                    raise ValueError("physics energy must be on the native energy device")
                energy = energy.to(total.dtype)
                if fixed:
                    energy = energy.detach()
                    for name, expected in (("forces", direct_forces), ("stress", direct_stress)):
                        value = contribution[name]
                        if value.shape != expected.shape or value.device != expected.device:
                            raise ValueError(f"fixed {name} must match the complete geometry")
                    direct_forces = direct_forces + contribution["forces"].detach().float()
                    direct_stress = direct_stress + contribution["stress"].detach().float()
                else:
                    if {"forces", "stress"} & contribution.keys():
                        raise ValueError(
                            "model-dependent physics must supply differentiable energy only"
                        )
                    differentiable = differentiable + energy
                total = total + energy
            if self.terms:
                raw.update(
                    energy=total,
                    differentiable_energy=differentiable,
                    direct_forces=direct_forces,
                    direct_stress=direct_stress,
                )
            return resolve_outputs(
                raw,
                geometry,
                self.request,
                spec=self.spec,
                create_graph=self.training_intent,
                retain_graph=self.training_intent,
                inputs=inputs,
            )


class ToolkitCombinedWrapper(ToolkitWrapper):
    """Expose an already-resolved complete calculation as one direct-group step.

    The calculation is registered once. Native and physics parameters retain
    identity with the supplied modules. Toolkit must not differentiate its
    already-composed derivatives again.
    """

    def __init__(self, calculation: CombinedCalculation) -> None:
        nn.Module.__init__(self)
        self.calculation = calculation
        self.expected_layout = calculation.layout
        native_spec = calculation.native.spec
        required = set(native_spec.conditioning) & native_spec.required_inputs
        if "task_index" in native_spec.required_inputs:
            required.add("task_index")
        cutoff = max(
            [native_spec.neighbors[0].cutoff]
            + [float(getattr(term, "cutoff", 0.0)) for term in calculation.terms]
        )
        # A common full-list source may cover all cutoffs. The native models
        # retain their declared cutoff; physics adapters consume the full source.
        self.model_config = ModelConfig(
            outputs=frozenset(calculation.request.outputs),
            active_outputs=set(calculation.request.outputs),
            autograd_outputs=frozenset(),
            autograd_inputs=frozenset(),
            required_inputs=frozenset(required),
            optional_inputs=frozenset({"cell", "pbc"}),
            supports_pbc=True,
            needs_pbc=False,
            neighbor_config=NeighborConfig(
                cutoff=cutoff,
                format=(
                    NeighborListFormat.COO
                    if calculation.layout == "coo"
                    else NeighborListFormat.MATRIX
                ),
                half_list=False,
                skin=0.0,
            ),
        )

    @property
    def native(self) -> nn.Module:
        """Return the sole native module registered inside the calculation."""
        return self.calculation.native

    def direct_derivative_keys(self) -> set[str]:
        """Mark the calculation's resolved derivatives as direct outputs."""
        return {"forces", "stress"} & self.calculation.request.outputs

    def forward(self, data: AtomicData | Batch, **kwargs: Any) -> dict[str, torch.Tensor]:
        """Adapt Toolkit data without changing the calculation's final request."""
        if kwargs:
            raise TypeError("complete-calculation adapters do not accept execution overrides")
        if self.model_config.active_outputs != self.calculation.request.outputs:
            raise ValueError("complete calculation outputs changed; rebuild the adapter/pipeline")
        from .physics import _native_cutoff_inputs, prepare_physics_inputs

        batch = _toolkit_inputs(self.native, data, self.expected_layout)
        if self.calculation.terms:
            batch = prepare_physics_inputs(batch)
            native_cutoff = self.native.spec.neighbors[0].cutoff
            if self.model_config.neighbor_config.cutoff > native_cutoff:
                batch = _native_cutoff_inputs(batch, self.expected_layout, native_cutoff)
        return self.calculation(batch)


def make_toolkit_pipeline_runner(
    pipeline: PipelineModelWrapper, request: PotentialRequest, *, training: bool = False
) -> Callable[[AtomicData | Batch], dict[str, torch.Tensor]]:
    """Validate final requirements and dispatch an ordinary Toolkit pipeline.

    Validation runs at setup and before every call. It never changes active
    outputs, modes, parameters, or prepared state. Training requires the pipeline
    to be in training mode with global gradients enabled; native layers can be
    in evaluation mode. Configure modes before preparing live executions.
    """
    if not isinstance(pipeline, PipelineModelWrapper):
        raise TypeError("pipeline must be a Toolkit PipelineModelWrapper")
    if not isinstance(request, PotentialRequest) or type(training) is not bool:
        raise TypeError("request must be a PotentialRequest and training must be boolean")

    def validate() -> None:
        if pipeline.model_config.active_outputs != request.outputs:
            raise ValueError(
                "pipeline final active outputs differ from request; configure/rebuild the pipeline"
            )
        if training and not (pipeline.training and torch.is_grad_enabled()):
            raise ValueError(
                "training=True requires a training pipeline and globally enabled gradients"
            )
        steps = [step for group in pipeline.groups for step in group.steps]
        if (
            any(isinstance(step.model, ToolkitCombinedWrapper) for step in steps)
            and sum("energy" in step.model.model_config.outputs for step in steps) != 1
        ):
            raise ValueError(
                "put all energy terms inside CombinedCalculation before using its complete direct-group adapter"
            )
        producers: dict[str, int] = {}
        for index, group in enumerate(pipeline.groups):
            for step in group.steps:
                model = step.model
                if isinstance(model, ToolkitCombinedWrapper):
                    if group.use_autograd:
                        raise ValueError(
                            "ToolkitCombinedWrapper requires a direct group to avoid double differentiation"
                        )
                    if model.calculation.request.outputs != request.outputs:
                        raise ValueError(
                            "complete calculation final request differs; rebuild the pipeline"
                        )
                    if training and not model.calculation.training_intent:
                        raise ValueError(
                            "rebuild CombinedCalculation with training=True for parameter training"
                        )
                    model.calculation.validate_request(request, training=training)
                elif isinstance(model, ToolkitWrapper):
                    model._validate_pipeline_recipes(model.native.spec)
                    final = (request.outputs & model.native.spec.outputs.keys()) | (
                        request.outputs & {"forces", "stress"}
                    )
                    _validate_live_execution(
                        model.native, PotentialRequest(final), model._execution, training=training
                    )
                    active = model.model_config.active_outputs
                    selected = model.model_config.outputs if active is None else active
                    missing = (request.outputs & {"forces", "stress"}) - selected
                    if not group.use_autograd and missing:
                        raise ValueError(
                            "direct-group Models steps must request every final force/stress output; "
                            f"configure/rebuild the pipeline (missing: {sorted(missing)})"
                        )
                    if (
                        not group.use_autograd
                        and training
                        and request.outputs & {"forces", "stress"}
                        and not (model.training_intent or model.create_graph)
                    ):
                        raise ValueError(
                            "direct-group force/stress training requires a wrapper with training=True or create_graph=True"
                        )
                if request.outputs & {"forces", "stress"}:
                    for name in model.model_config.required_inputs:
                        if name in producers and (
                            producers[name] != index or not group.use_autograd
                        ):
                            raise ValueError(
                                "dependent energy/charge steps must share an autograd group to preserve geometry response"
                            )
                if training and request.outputs & {"forces", "stress"}:
                    if getattr(model, "hybrid_forces", False):
                        raise ValueError(
                            "hybrid Coulomb direct derivatives do not support force/stress parameter training; use differentiable energy"
                        )
                for name in model.model_config.outputs:
                    producers[step.wire.get(name, name)] = index

    validate()

    def run(data: AtomicData | Batch) -> dict[str, torch.Tensor]:
        validate()
        if "stress" in request.outputs and any(g.use_autograd for g in pipeline.groups):
            cell = getattr(data, "cell", None)
            if (
                cell is None
                or not bool(torch.isfinite(cell).all())
                or not bool((torch.linalg.det(cell).abs() > 0).all())
            ):
                raise ValueError(
                    "Toolkit autograd stress requires finite positive-volume cells for every system"
                )
        result = pipeline(data)
        missing = request.outputs - result.keys()
        if missing:
            raise ValueError(f"pipeline did not produce final requested outputs: {sorted(missing)}")
        selected = {name: result[name] for name in sorted(request.outputs)}
        # Complete calculations already apply the reporting mask. Ordinary
        # Toolkit groups return unmasked stress; apply it once after summation.
        complete = any(
            isinstance(s.model, ToolkitCombinedWrapper) for g in pipeline.groups for s in g.steps
        )
        pbc = getattr(data, "pbc", None)
        if "stress" in selected and pbc is not None and not complete:
            selected["stress"] = selected["stress"] * pbc.reshape(-1, 3).any(-1)[:, None, None]
        return selected

    return run
