# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Complete tensor-only calculations with native models and physics terms."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import replace

import torch
from torch import nn

from nvalchemi_models.derivatives import resolve_outputs
from nvalchemi_models.execution import validate_execution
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


def _validate_live_execution(
    native: nn.Module,
    request: PotentialRequest,
    execution: Callable[..., Mapping[str, torch.Tensor]] | None,
    *,
    training: bool,
) -> None:
    """Check public execution capabilities and require the registered live state."""
    live = execution is None or getattr(getattr(execution, "report", None), "state", None) == "live"
    if not live:
        # Check association through the public API before rejecting ownership;
        # final derivative capabilities cannot make specialized state live.
        validate_execution(native, PotentialRequest(("energy",)), execution=execution)
        if training:
            raise ValueError(
                "Training requires live execution. Pass the native model or prepare it "
                "with state='live'."
            )
        raise ValueError(
            "Toolkit wrappers require live execution; prepare_execution(native, state='live') "
            "or pass the plain native model. Specialized execution is supported by Models runners."
        )
    validate_execution(native, request, execution=execution, training=training)


def _validate_pipeline_recipes(spec: ModelSpec, *, composing: bool = False) -> None:
    """Require uncorrected force and stress recipes derived directly from energy.

    Parameters
    ----------
    spec : ModelSpec
        Public family specification inspected when the wrapper is built.
    composing : bool, default=False
        Select the diagnostic for default physics composition recipes.

    Raises
    ------
    ValueError
        If forces or stress are direct, have contributions, or derive from a source
        other than ``energy``. Either consumer could otherwise differentiate the
        wrong quantity or count a contribution twice.
    """
    for name, recipe in spec.outputs.items():
        if name == "forces":
            supported = isinstance(recipe, ForcesFromEnergy) and recipe.source == "energy"
        elif name == "stress":
            supported = isinstance(recipe, StressFromEnergy) and recipe.source == "energy"
        else:
            continue
        if not supported or recipe.contribution is not None:
            if composing:
                raise ValueError(
                    f"default physics composition requires uncorrected {name} derived from "
                    "energy. Pass an explicit complete ModelSpec through spec= for this recipe."
                )
            raise ValueError(
                f"Toolkit pipeline examples support only uncorrected {name} "
                "derived from energy; use CombinedCalculation and ToolkitCombinedWrapper "
                "in a direct group for this recipe"
            )


def _validate_active_outputs(active: Iterable[str], spec: ModelSpec) -> None:
    """Require a nonempty selection of names declared by the native model.

    Parameters
    ----------
    active : iterable of str
        Output names requested for the current wrapper call.
    spec : ModelSpec
        Specification containing the model's declared output names.

    Raises
    ------
    ValueError
        If ``active`` is empty or includes an undeclared output name.
    """
    if not active:
        raise ValueError("active_outputs must select at least one declared output")
    invalid = set(active) - spec.outputs.keys()
    if invalid:
        raise ValueError(f"unsupported active outputs: {sorted(invalid)}")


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
        A prepared execution associated with the same native module. Live
        execution supports inference and training; specialized execution
        supports inference only when directly callable.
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
        state = getattr(getattr(execution, "report", None), "state", None)
        # Retain the association outside module registration. Deepcopy follows
        # the registered native child through the same memo when tracing.
        object.__setattr__(self, "_specialized_source", native if state == "specialized" else None)
        self._validated_specialized_requests: set[frozenset[str]] = set()
        self._fixed = tuple(bool(getattr(term, "fixed", False)) for term in terms)
        if any(
            fixed and any(p.requires_grad for p in term.parameters())
            for term, fixed in zip(terms, self._fixed, strict=True)
        ):
            raise ValueError("fixed physics terms cannot contain trainable parameters")
        if spec is None and terms:
            _validate_pipeline_recipes(native.spec, composing=True)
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
        _validate_active_outputs(request.outputs, self.spec)
        self.validate_request(request, training=training)

    def _validate_specialized_source(self) -> None:
        """Check the frozen execution's source association without auditing state."""
        if self._specialized_source is not None and self.native is not self._specialized_source:
            raise ValueError(
                "execution is not associated with this exact model; rebuild CombinedCalculation"
            )

    def validate_request(self, request: PotentialRequest, *, training: bool) -> None:
        """Validate final native derivative requirements before any execution."""
        self._validate_specialized_source()
        required = set(request.outputs) & self.native.spec.outputs.keys()
        for name in ("forces", "stress"):
            if name in request.outputs:
                required.add(name)
        if not required:
            required.add("energy")
        execution = self._execution
        state = getattr(getattr(execution, "report", None), "state", None)
        if state == "specialized":
            if training:
                _validate_live_execution(
                    self.native, PotentialRequest(required), execution, training=True
                )
            elif request.outputs not in self._validated_specialized_requests:
                # Validate association, capabilities, and direct callability once
                # per request. The prepared callable performs its lightweight
                # call checks; a full state audit can disrupt FX capture.
                validate_execution(
                    self.native,
                    PotentialRequest(required),
                    execution=execution,
                    require_direct_callable=True,
                )
                self._validated_specialized_requests.add(request.outputs)
        else:
            _validate_live_execution(
                self.native, PotentialRequest(required), execution, training=training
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
