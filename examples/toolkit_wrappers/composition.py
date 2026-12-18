# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Complete calculations and checked eager pipelines for the pinned Toolkit."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch
from nvalchemi.data import AtomicData, Batch
from nvalchemi.models.base import ModelConfig, NeighborConfig, NeighborListFormat
from nvalchemi.models.pipeline import PipelineModelWrapper
from torch import nn

from nvalchemi_models.potentials import PotentialRequest

from ..combined_calculation import CombinedCalculation as CombinedCalculation
from ..combined_calculation import _validate_live_execution
from ._common import ToolkitWrapper, _toolkit_inputs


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
        self.calculation._validate_specialized_source()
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
