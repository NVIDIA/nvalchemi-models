# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Route MACE predictions between a fixed binding and live batches."""

from __future__ import annotations

import copy
from collections.abc import Mapping
from dataclasses import replace
from threading import Lock

import torch
from torch import nn

from nvalchemi_models import inputs as graph_inputs
from nvalchemi_models._runtime.state_guard import _PreparedStateGuard
from nvalchemi_models.execution import (
    OptimizedGraphInputs,
    _assemble_execution,
    _validate_optimized_owner,
    _versioned_optimized_setup,
)
from nvalchemi_models.models.mace._backends.fastf32.execution import (
    _FIXED_SYSTEM_FIELDS,
    _GRAPH_INDEX_FIELDS,
    _MACEBoundOwner,
    _tensor_signature,
)
from nvalchemi_models.models.mace._kernels.reciprocal_pairs.paired_graph import (
    canonicalize_reciprocal_full_coo,
)
from nvalchemi_models.runners import _ModelRunner, _preserve_optimized_rng


def _mark_variable_system_axes(batch):
    """Keep system axes symbolic at the variable runner's compile boundary."""
    pointer = batch.get("batch_ptr")
    if pointer is None or pointer.shape[0] <= 2:
        # The singleton already gets a distinct structural variant.
        return batch
    marked = dict(batch)
    for name, rank in (("batch_ptr", 1), ("cell", 3), ("pbc", 2)):
        value = batch.get(name)
        if value is not None and value.ndim == rank:
            # mark_dynamic sets Python attributes on the Tensor itself. Keep
            # caller and fixed-runner inputs unmodified; preserve exact storage,
            # striding, and autograd metadata on a separate tensor handle.
            # Detach ordinary metadata so Dynamo doesn't also inspect an
            # unmarked base view. Preserve any caller-provided cell grad edge.
            alias = torch.ops.aten.alias.default(value) if value.requires_grad else value.detach()
            torch._dynamo.mark_dynamic(alias, 0)
            marked[name] = alias
    return marked


class _VariableRunner(_ModelRunner):
    def _prepare_batch(self, batch):
        prepared = super()._prepare_batch(batch)
        # Strain and energy pooling save these indices for backward. Only
        # inference tensors need a normal, versioned copy for autograd.
        if (self._forces or self._stress) and torch.is_inference(prepared["batch_idx"]):
            prepared["batch_idx"] = prepared["batch_idx"].clone()
        return prepared


class _MarkedVariableRunner(_VariableRunner):
    def _compiler_batch(self, batch):
        # Called on the normalized tensors immediately before the compiler.
        return _mark_variable_system_axes(super()._compiler_batch(batch))


def _matches_fixed_batch(owner, batch):
    """Authenticate fixed metadata by identity/version, never by GPU readback."""
    if not isinstance(batch, Mapping):
        return False
    count = batch.get("num_systems")
    if count is not None:
        if type(count) is not int or count != owner.batch_ptr.shape[0] - 1:
            return False
    for name in _FIXED_SYSTEM_FIELDS:
        if name == "batch_ptr" and name not in batch:
            # Identical authenticated labels still imply the original pointer.
            continue
        contract = owner._input_contracts.get(name)
        if contract is None:
            return False
        original, signature = contract
        if batch.get(name) is not original or signature[2] is None:
            return False
        if _tensor_signature(original) != signature:
            raise RuntimeError("MACE optimized bound species/system input changed")
    return True


class _MACEVariableOwner(_MACEBoundOwner):
    """Share read-only packs; retain no atom order or system partition."""

    _optimized_graph_inputs = OptimizedGraphInputs(wide_indices=frozenset(_GRAPH_INDEX_FIELDS))
    _single_system_geometry = False
    # Inductor's uniform-value fold tried to prove a no-op by specializing B.
    _inductor_compile_options = (("joint_graph_constant_folding", False),)

    def __init__(self, packs):
        # Do not bind or retain a synthetic fixed system through the base owner.
        nn.Module.__init__(self)
        from nvalchemi_models.models.mace._kernels.indexed_skip.variable_schedule import (
            VariableSkipSchedule,
        )

        self.packs = packs
        self.spec = packs.spec
        self.canonical_derivatives = packs.canonical_derivatives
        self.canonical_transforms = packs.canonical_transforms
        self.validate_inputs = packs.validate_inputs
        self.schedule = VariableSkipSchedule(packs.model)
        self._schedule_identity = self._schedule_signature()
        self.eval()
        self._state_guard = _PreparedStateGuard(self, check_storage=True)

    def __deepcopy__(self, memo):
        self._validate_optimized_state()
        # Compiler copies must build a fresh scheduler against their own
        # reconstructed packs, not copy references to the original pack plans.
        duplicate = type(self)(copy.deepcopy(self.packs, memo))
        memo[id(self)] = duplicate
        memo[id(self.schedule)] = duplicate.schedule
        return duplicate

    def _schedule_signature(self):
        schedule = self.schedule
        return tuple(
            id(value)
            for value in (
                schedule,
                schedule.plans,
                schedule.counts,
                schedule.groups,
                schedule.zero_backward,
            )
        )

    def _validate_optimized_state(self):
        self.packs._validate_optimized_state()
        if (
            not self._state_guard.matches(self)
            or self._schedule_signature() != self._schedule_identity
        ):
            raise RuntimeError("MACE optimized variable schedule state changed")

    def _validate_optimized_extra_state(self):
        self.packs._validate_optimized_extra_state()
        if (
            not self._state_guard.storage_matches(self)
            or not self._state_guard.metadata_matches(self)
            or self._schedule_signature() != self._schedule_identity
        ):
            raise RuntimeError("MACE optimized variable schedule state changed")

    def _validate_optimized_batch(self, batch):
        self._validate_raw_graph(batch, reciprocity=self.validate_inputs)
        if "batch_idx" not in batch:
            raise ValueError("MACE optimized variable batches require batch_idx")
        for name in _GRAPH_INDEX_FIELDS:
            raw = batch.get(name)
            if self.validate_inputs and raw is not None and raw.dtype == torch.int64:
                graph_inputs.validate_graph_index(raw, name=name, check_values=True)

    def _prepare_optimized_batch(self, batch):
        # The same canonicalizer as the fixed owner; do not substitute metadata.
        edges = graph_inputs.normalize_graph_index(batch["edge_index"], name="edge_index")
        shifts = batch.get("edge_shifts")
        if shifts is None:
            shifts = edges.new_zeros((edges.shape[1], 3))
        elif not shifts.is_floating_point():
            shifts = graph_inputs.normalize_graph_index(shifts, name="edge_shifts")
        paired = canonicalize_reciprocal_full_coo(edges, shifts, validate_reciprocity=False)
        transformed = {**batch, "edge_index": paired.edge_index}
        if "edge_shifts" in batch:
            transformed["edge_shifts"] = paired.shifts
        return transformed

    def _energy(self, inputs):
        model = self.packs.model
        atoms = inputs["atomic_numbers"]
        prepared = model._prepare_inputs(
            atoms, inputs["batch_idx"], inputs["batch_ptr"].shape[0] - 1
        )
        var_plan = self.schedule.bind(prepared.species_index)
        atomic_energy, total_energy = model._forward_impl(
            inputs["edge_index"],
            prepared,
            inputs["edge_vectors"],
            inputs.get("edge_distances"),
            _fastf32_system_plan=var_plan,
            _fastf32_exact_rows=atoms.shape[0],
            _fastf32_pair_features=True,
        )
        return {"energy": total_energy.unsqueeze(-1), "atomic_energies": atomic_energy}

    def _build_execution_operations(self, *, mode, state, example_inputs):
        (binding,) = super()._build_execution_operations(
            mode=mode, state=state, example_inputs=example_inputs
        )
        (candidate,) = binding.alternatives
        restrictions = (
            "live atom count, species/order, and system partition",
            "first-order derivatives use generic positions/strain geometry",
            *(
                item
                for item in candidate.restrictions
                if not item.startswith(("fixed atom count", "complete first-order single-system"))
            ),
        )
        return (replace(binding, alternatives=(replace(candidate, restrictions=restrictions),)),)


class _MACEBatchPredictor:
    def __init__(
        self,
        prepared,
        fixed,
        request,
        *,
        compile_derivatives,
        auto_convert_inputs=False,
        check_index_values=True,
    ):
        self._prepared = prepared
        self.fixed = fixed
        self._request = request
        self._compile_derivatives = compile_derivatives
        self._auto_convert_inputs = auto_convert_inputs
        self._check_index_values = check_index_values
        self._variable = None
        self._startup_lock = Lock()

    @property
    def report(self):
        """Expose the initialized live runner's report, or the fixed report."""
        return self.fixed.report if self._variable is None else self._variable.report

    @property
    def variable(self):
        """Return the live-batch predictor after its first successful call."""
        return self._variable

    def validate_state(self):
        self.fixed.validate_state()
        if self._variable is not None:
            self._variable.validate_state()

    def _make_variable(self, batch):
        prepared = self._prepared
        prepared._validate_current_state()
        packs = prepared._call_model
        with (
            _versioned_optimized_setup(),
            _preserve_optimized_rng(packs, batch, always_restore=True),
        ):
            owner = _MACEVariableOwner(packs)
            owner._validate_raw_graph(batch, reciprocity=True)
            # Match fixed binding's cold validation before any unsafe lookup.
            atoms = graph_inputs.normalize_graph_index(
                batch["atomic_numbers"], name="atomic_numbers", check_values=True
            )
            lookup = packs.model.species_lookup
            if bool(((atoms <= 0) | (atoms >= lookup.lookup.numel())).any()) or bool(
                (lookup(atoms) < 0).any()
            ):
                raise ValueError("atomic number is not present in config.atomic_numbers")
            _validate_optimized_owner(owner, spec=prepared.spec)
            execution = _assemble_execution(
                prepared._canonical_model,
                owner,
                mode="optimized",
                state="specialized",
                example_inputs=None,
                support_ceiling=(prepared.report.derivatives, prepared.report.transforms),
            )
            prepared._validate_current_state()
            runner_type = _MarkedVariableRunner if self._compile_derivatives else _VariableRunner
            return runner_type(
                execution,
                batch,
                self._request,
                training=False,
                compile_derivatives=self._compile_derivatives,
                auto_convert_inputs=self._auto_convert_inputs,
                check_index_values=self._check_index_values,
            )

    def run(self, batch, *, halo=None):
        if not isinstance(batch, Mapping):
            raise TypeError("runner batch must be a tensor mapping")
        if _matches_fixed_batch(self.fixed._model, batch):
            return self.fixed(batch, halo=halo)
        variable = self._variable
        if variable is None:
            with self._startup_lock:
                variable = self._variable
                if variable is None:
                    self.fixed._validate_grad_context()
                    if halo is not None:
                        raise ValueError("MACE optimized does not support halo contexts")
                    packs = self._prepared._call_model
                    with _preserve_optimized_rng(packs, batch, always_restore=False):
                        variable = self._make_variable(batch)
                        outputs = variable(batch)
                    self._variable = variable
                    return outputs
        return variable(batch, halo=halo)

    __call__ = run
