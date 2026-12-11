# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0
"""Captured static packs and independent predictor bindings for native UMA."""

from __future__ import annotations

import copy
import weakref
from dataclasses import replace
from functools import reduce
from math import gcd

import torch
from torch import nn

from .ownership import OptimizedOwner, RegisteredPlans


def _activation_options(device, spec):
    from nvalchemi_models.models.uma._kernels._registry import get_backend, require_backend_uma_spec

    if device.type != "cuda":
        raise ValueError("UMA FastF32 requires CUDA parameters")
    backend = get_backend(device)
    require_backend_uma_spec(backend, spec)
    schedule = backend.radial_fc3_schedule
    return {
        "block_k": schedule.forward_block_k,
        "backward_block_k": schedule.backward_block_k,
        "forward_cta_cap_per_sm": schedule.forward_cta_cap_per_sm,
        "backward_cta_cap_per_sm": schedule.backward_cta_cap_per_sm,
    }


def _resolve_spec(model):
    from nvalchemi_models.models.uma._kernels.spec import resolve_uma_spec

    config = model.config
    if config.radial_mlp_hidden_channels != (128, 128):
        raise ValueError("UMA FastF32 requires exactly two 128-channel radial hidden layers")
    return resolve_uma_spec(
        lmax=config.lmax,
        mmax=config.mmax,
        sphere_channels=config.sphere_channels,
        hidden_channels=config.hidden_channels,
        edge_channels=config.sphere_channels,
        num_distance_basis=config.num_radial_basis,
        num_layers=config.num_interactions,
        edge_degree_rescale=config.edge_degree_rescale,
    )


def _validate_native_sources(model):
    """Reject transformed modules/activations before any expensive preparation."""
    from nvalchemi_models.models.uma._layers import EdgeDegreeEmbedding, SO2Convolution
    from nvalchemi_models.nn._mlp import MLP
    from nvalchemi_models.nn._o3 import SO3Gate

    envelope = model.backbone.envelope
    if envelope.factored is not True:
        raise ValueError("UMA FastF32 requires a factored polynomial envelope")
    if not torch.equal(envelope.cutoff, envelope.cutoff.new_tensor(model.config.cutoff)) or (
        not torch.equal(envelope.order, envelope.order.new_tensor(model.config.cutoff_exponent))
    ):
        raise ValueError("UMA FastF32 envelope buffers must match the model configuration")

    edge = model.backbone.edge_degree_embedding
    if type(edge) is not EdgeDegreeEmbedding:
        raise TypeError("UMA FastF32 requires native edge-degree embedding")
    radials = [edge.rad_func]
    for block in model.backbone.blocks:
        first, second, gate = (
            block.edge_wise.so2_conv_1,
            block.edge_wise.so2_conv_2,
            block.edge_wise.act,
        )
        if (
            type(first) is not SO2Convolution
            or type(second) is not SO2Convolution
            or type(gate) is not SO3Gate
        ):
            raise TypeError("UMA FastF32 requires native SO2 convolutions and SO3 gate")
        radials.append(first.rad_func)
    for radial in radials:
        if (
            type(radial) is not MLP
            or len(radial) != 7
            or tuple(type(layer) for layer in radial)
            != (nn.Linear, nn.LayerNorm, nn.SiLU, nn.Linear, nn.LayerNorm, nn.SiLU, nn.Linear)
        ):
            raise TypeError("UMA FastF32 requires native Linear/LayerNorm/SiLU radial MLPs")


def _model_copy(model):
    """Copy module wrappers while sharing immutable captured registered state."""
    memo = {id(value): value for value in (*model.parameters(), *model.buffers())}
    for module in model.modules():
        for name in ("spec", "canonical_derivatives", "canonical_transforms"):
            declaration = getattr(module, name, None)
            if declaration is not None:
                memo[id(declaration)] = declaration
    return copy.deepcopy(model, memo)


def _validate_raw_values(condition, message, *, diagnostics):
    if diagnostics:
        if not bool(condition.item()):
            raise ValueError(message)
    else:
        torch._assert_async(condition, message)


def _raw_graph(model, batch, *, known_systems=None):
    """Check original wide indices before shared geometry can narrow them."""
    from nvalchemi_models._runtime.graph_runtime import resolve_graph_batch_ptr

    z, labels, edges = (batch[name] for name in ("atomic_numbers", "batch_idx", "edge_index"))
    num_systems, ptr = batch.get("num_systems"), batch.get("batch_ptr")
    if num_systems is None and ptr is None:
        num_systems = known_systems
    _, ptr = resolve_graph_batch_ptr(labels, num_systems, ptr, num_atoms=z.shape[0])
    if z.ndim != 1 or labels.shape != z.shape:
        raise ValueError("UMA optimized atomic_numbers and batch_idx must be [N]")
    if ptr.ndim != 1 or ptr.shape[0] < 2:
        raise ValueError("UMA optimized batch_ptr must be [B+1] with nonempty systems")
    if edges.ndim != 2 or edges.shape[0] != 2:
        raise ValueError("UMA optimized edge_index must be [2,E]")
    for name, value, upper in (
        ("atomic_numbers", z, model.config.element_table_size - 1),
        ("batch_idx", labels, ptr.shape[0] - 2),
        ("batch_ptr", ptr, z.shape[0]),
        ("edge_index", edges, z.shape[0] - 1),
    ):
        if value.dtype not in (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8):
            raise ValueError(f"UMA optimized {name} must have an integer dtype")
        if value.device != model.device:
            raise ValueError(f"UMA optimized {name} must be on the model device")
        wide = value if value.dtype in (torch.int32, torch.int64) else value.to(torch.int64)
        _validate_raw_values(
            ((wide >= 0) & (wide <= upper)).all(),
            f"UMA optimized raw {name} contains out-of-range indices",
            diagnostics=model.validate_inputs,
        )
    return z, labels, ptr


def _validate_raw_task_index(model, task):
    """Check declared integer task inputs before any narrowing or table lookup."""
    if not isinstance(task, torch.Tensor):
        raise TypeError("task_index must be a tensor")
    if task.ndim != 0 or task.dtype not in (
        torch.int8,
        torch.int16,
        torch.int32,
        torch.int64,
        torch.uint8,
    ):
        raise ValueError("task_index must be an integer scalar tensor")
    if task.device != model.device:
        raise ValueError("task_index must be on the same device as the model")
    wide = task if task.dtype in (torch.int32, torch.int64) else task.to(torch.int64)
    _validate_raw_values(
        (wide >= 0) & (wide < model.config.num_public_tasks),
        "UMA optimized task_index is outside the public task table",
        diagnostics=model.validate_inputs,
    )


def _validate_public_conditioning(model, batch, batch_size):
    """Keep raw-value checks active without synchronizing stable metadata."""
    from nvalchemi_models._runtime.graph_inputs import flatten_graph_conditioning

    _validate_raw_task_index(model, batch["task_index"])
    for name, minimum, maximum in (
        ("charge", model.config.charge_min, model.config.charge_max),
        ("spin", model.config.spin_multiplicity_min - 1, model.config.spin_multiplicity_max - 1),
    ):
        value = batch.get(name)
        if value is None:
            continue
        numeric = flatten_graph_conditioning(
            value, name=name, batch_size=batch_size, device=model.device
        ).to(torch.float64)
        _validate_raw_values(
            (
                torch.isfinite(numeric)
                & (numeric == numeric.trunc())
                & (numeric >= minimum)
                & (numeric <= maximum)
            ).all(),
            f"UMA optimized {name} values must be finite, integral and within the configured range",
            diagnostics=model.validate_inputs,
        )


def _normalized_batch(model, batch, *, graph=None):
    """Validate public conditioning in its original domain, then convert once."""
    from nvalchemi_models.models.uma._conditioning import normalize_conditioning

    z, labels, ptr = _raw_graph(model, batch) if graph is None else graph
    task = batch["task_index"]
    _validate_raw_task_index(model, task)
    if task.dtype != torch.int32:
        task = task.to(torch.int32)
    charge, spin = normalize_conditioning(
        batch.get("charge"),
        batch.get("spin"),
        task,
        batch_size=ptr.shape[0] - 1,
        device=model.device,
        config=model.config,
        default_charge=model._default_charge,
        default_spin_multiplicity=model._default_spin_multiplicity,
        validate_values=True,
    )
    return z, labels.to(torch.long), ptr, charge, spin, task


def public_batch_metadata(batch):
    """Cache signature reads by the caller's original tensor identities/versions."""
    from nvalchemi_models._kernels.fastf32.validation import (
        parameter_binding_metadata as _parameter_binding_metadata,
    )

    sources = tuple(
        batch.get(name)
        for name in (
            "atomic_numbers",
            "batch_idx",
            "batch_ptr",
            "charge",
            "spin",
            "task_index",
            "num_systems",
        )
    )
    key = []
    for value in sources:
        if isinstance(value, torch.Tensor):
            try:
                version = value._version
            except RuntimeError:
                return sources, None
            key.append(
                (
                    id(value),
                    version,
                    value.shape,
                    value.stride(),
                    value.storage_offset(),
                    value.device,
                    value.dtype,
                    _parameter_binding_metadata(value),
                )
            )
        else:
            key.append((type(value), value))
    return sources, tuple(key)


def public_batch_signature(model, batch):
    """Read normalized ordered composition and conditioning, never neighbors."""
    from .composition import system_signature

    z, labels, ptr, charge, spin, task = _normalized_batch(model, batch)
    return system_signature(z, ptr, charge, spin, task, batch=labels)


def _validate_merged_signature(model, signature):
    conditioning = model.merge_conditioning
    if conditioning is None:
        return
    counts = dict(zip(conditioning.atomic_numbers, conditioning.counts, strict=True))
    divisor = reduce(gcd, counts.values())
    composition = tuple((element, count // divisor) for element, count in sorted(counts.items()))
    expected = (
        composition,
        conditioning.charge,
        conditioning.spin_multiplicity,
        conditioning.task_index,
    )
    if any(system != expected for system in signature):
        raise ValueError("UMA optimized batch differs from the merged checkpoint conditioning")


class OptimizedUMAStatic(OptimizedOwner):
    """Captured source and immutable geometry-independent numerical packs."""

    def __init__(self, model, spec, options):
        from .runtime import NativeFastF32

        super().__init__()
        self.model = model
        self.spec = model.spec
        self.validate_inputs = model.validate_inputs
        self.canonical_derivatives = replace(
            model.canonical_derivatives,
            parameter_gradients=False,
            force_stress_parameter_gradients=False,
        )
        self.canonical_transforms = replace(model.canonical_transforms, halo=False)
        self.runtime = NativeFastF32(model, spec, options)
        self.plan_tensors = RegisteredPlans(
            self.runtime, registered=(*model.parameters(), *model.buffers())
        )
        self.eval()
        self._snapshot_state()

    def validate_prepared_inputs(self, inputs, *, check_values=False):
        self.model.validate_prepared_inputs(inputs, check_values=check_values)

    def _validate_optimized_extra_state(self):
        super()._validate_optimized_extra_state()
        if self.model.backbone.envelope.factored is not True:
            raise RuntimeError("UMA optimized envelope changed; prepare again")
        if (
            self.model.backbone._fastf32_backend is not None
            or self.model.energy_readout._fastf32_backend is not None
        ):
            raise RuntimeError("UMA optimized static dispatch changed; prepare again")

    def _bind_optimized_execution(self, *, example_batch, request):
        self._validate_optimized_state()
        return OptimizedUMABound(self, example_batch, request)


class OptimizedUMABound(OptimizedOwner):
    """Predictor-local routing with private fixed native module dispatch."""

    @property
    def _optimized_num_systems(self):
        """Expose bound sizing so intake need not read graph labels on the host."""
        return len(self.runtime.signature)

    def _inference_derivative_scale(self):
        """Return the frozen scale for the bound public task."""
        return self.model._inference_derivative_scale(self.runtime.signature[0][-1])

    def __init__(self, packs, batch, request):
        super().__init__()
        self.packs = packs
        self.model = _model_copy(packs.model)
        self.spec = packs.spec
        self.validate_inputs = packs.validate_inputs
        self.canonical_derivatives = packs.canonical_derivatives
        self.canonical_transforms = packs.canonical_transforms
        self.runtime = packs.runtime.for_new_batch(self.model)
        self.runtime.bind(self.model, *_normalized_batch(self.model, batch))
        _validate_merged_signature(self.model, self.runtime.signature)
        self.plan_tensors = RegisteredPlans(
            self.runtime, registered=(*self.parameters(), *self.buffers())
        )
        self.model.backbone._fastf32_backend = self.runtime
        self.model.energy_readout._fastf32_backend = self.runtime
        self._optional_presence = tuple(batch.get(name) is not None for name in ("charge", "spin"))
        self._metadata_key = None
        self._metadata_refs = ()
        if self.validate_inputs:
            self._remember_metadata(batch)
        self.eval()
        self._snapshot_state()

    def _snapshot_state(self):
        super()._snapshot_state()
        envelope = self.model.backbone.envelope
        self._envelope_state = (
            envelope.cutoff,
            envelope.cutoff._version,
            envelope.order,
            envelope.order._version,
        )

    def _validate_optimized_context(self):
        OptimizedOwner._validate_optimized_context(self)
        envelope = self.model.backbone.envelope
        cutoff, cutoff_version, order, order_version = self._envelope_state
        if (
            envelope.factored is not True
            or envelope.cutoff is not cutoff
            or envelope.cutoff._version != cutoff_version
            or envelope.order is not order
            or envelope.order._version != order_version
        ):
            raise RuntimeError("UMA optimized envelope changed; prepare again")
        if cutoff.device.type == "cuda" and torch.get_float32_matmul_precision() != "highest":
            raise RuntimeError("UMA FastF32 requires highest float32 matmul precision")

    def _remember_metadata(self, batch):
        sources, self._metadata_key = public_batch_metadata(batch)
        # Weak owners make id reuse detectable without retaining caller tensors
        # as hidden numerical state on the captured module.
        self._metadata_refs = tuple(
            weakref.ref(value) if isinstance(value, torch.Tensor) else value for value in sources
        )

    def _same_metadata(self, batch):
        sources, key = public_batch_metadata(batch)
        return (
            key is not None
            and key == self._metadata_key
            and all(
                value is reference()
                if isinstance(reference, weakref.ReferenceType)
                else value == reference
                for value, reference in zip(sources, self._metadata_refs, strict=True)
            )
        )

    def _requires_optimized_rebind(self, batch):
        """Check raw compatibility without changing this binding or its packs."""
        if (
            tuple(batch.get(name) is not None for name in ("charge", "spin"))
            != self._optional_presence
        ):
            raise ValueError("UMA optimized charge/spin presence changed; rebuild the predictor")
        # Frozen routing is a caller contract in trusted mode. Diagnostics may
        # read values; fresh equivalent tensor objects alone must not do so.
        unchanged = not self.validate_inputs or self._same_metadata(batch)
        _, _, ptr = _raw_graph(
            self.model,
            batch,
            known_systems=len(self.runtime.signature) if unchanged else None,
        )
        _validate_public_conditioning(self.model, batch, ptr.shape[0] - 1)
        if ptr.shape[0] != len(self.runtime.signature) + 1:
            return True
        if unchanged:
            return False
        signature = public_batch_signature(self.model, batch)
        _validate_merged_signature(self.model, signature)
        return signature != self.runtime.signature

    def _validate_optimized_batch(self, batch):
        if self._requires_optimized_rebind(batch):
            raise ValueError(
                "UMA optimized composition or conditioning changed; rebuild the predictor"
            )
        if self.validate_inputs and not self._same_metadata(batch):
            self._remember_metadata(batch)

    def _prepare_optimized_batch(self, batch):
        transformed = dict(batch)
        for name in ("charge", "spin"):
            if transformed.get(name) is None:
                transformed.pop(name, None)
        for name in ("atomic_numbers", "batch_idx", "batch_ptr", "edge_index"):
            if name in transformed:
                transformed[name] = transformed[name].to(dtype=torch.int32, copy=True)
        for name in (
            "edge_shifts",
            "charge",
            "spin",
            "task_index",
            "pbc",
        ):
            if name in transformed:
                transformed[name] = transformed[name].clone()
        return transformed

    def _validate_optimized_raw_inputs(self, batch):
        """Run opt-in canonical diagnostics before conversion or compiled launches."""
        from nvalchemi_models.geometry import coo_geometry
        from nvalchemi_models.inputs import prepare_inputs
        from nvalchemi_models.models.uma._backends.fastf32.activation import (
            _raw_graph as raw_graph,
        )

        _, _, ptr = raw_graph(self.model, batch)
        _validate_public_conditioning(self.model, batch, ptr.shape[0] - 1)
        prepared = prepare_inputs(self.model, batch, auto_convert_inputs=True)
        inputs, _ = coo_geometry(
            prepared,
            mode="independent_edges" if "edge_vectors" in batch else "positions",
            validate_inputs=True,
        )
        self.model.validate_prepared_inputs(inputs, check_values=True)

    def validate_prepared_inputs(self, inputs, *, check_values=False):
        self.model.validate_prepared_inputs(inputs, check_values=check_values)

    def _validate_optimized_extra_state(self):
        super()._validate_optimized_extra_state()
        if (
            self.model.backbone._fastf32_backend is not self.runtime
            or self.model.energy_readout._fastf32_backend is not self.runtime
        ):
            raise RuntimeError("UMA optimized predictor dispatch changed; rebuild the predictor")

    def _energy(self, inputs):
        return self.model(inputs)

    def _build_execution_operations(self, *, mode, state, example_inputs):
        from nvalchemi_models.execution import OperationBinding, OperationCandidate
        from nvalchemi_models.models.uma._kernels.conv1 import PreparedUMASConv1

        if mode != "optimized" or state != "specialized":
            raise ValueError("UMA optimized operations require specialized optimized execution")
        numerical_policy = "BF16x6/3M with FP32 readout and FP64 energy reduction"
        if any(
            isinstance(plan, PreparedUMASConv1)
            and plan.family_operands.native_forward is not None
            and plan.family_operands.native_forward.dtype == torch.float16
            for plan, _ in self.runtime.pairs
        ):
            numerical_policy = (
                "producer-scaled FP16x3/3M Conv1 and radial-Wigner; "
                "remaining BF16x6 operations; FP32 heads/readout and FP64 energy reduction"
            )
        return (
            OperationBinding(
                path="uma",
                canonical_name="native",
                canonical=self._energy,
                alternatives=(
                    OperationCandidate(
                        name="uma.fastf32",
                        operation=self._energy,
                        eligibility="eligible",
                        derivatives=self.canonical_derivatives,
                        transforms=self.canonical_transforms,
                        numerical_policy=numerical_policy,
                        restrictions=(
                            "frozen inference with first input adjoints only",
                            "fixed ordered normalized composition and charge/spin/task binding",
                        ),
                    ),
                ),
            ),
        )

    def _forward_with_operations(self, inputs, *, operation_table, halo=None):
        if halo is not None:
            raise ValueError("UMA optimized execution does not support halo inputs")
        return operation_table["uma"](inputs)


def prepare_optimized_execution(model, *, example_inputs):
    """Prepare immutable numerical packs from the shared captured native owner."""
    spec = _resolve_spec(model)
    options = _activation_options(model.device, spec)
    _validate_native_sources(model)
    model._validate_model_precision()
    model.eval().requires_grad_(False)
    if example_inputs is not None:
        model.validate_prepared_inputs(example_inputs, check_values=True)
    return OptimizedUMAStatic(model, spec, options)
