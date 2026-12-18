# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Private captured MACE packs and predictor-local reciprocal-graph execution.

The executable model owns the captured CUDA state. Compiler clones restore
native state from a CPU record, then build independent packs and schedules.
"""

from __future__ import annotations

import copy
from collections.abc import Mapping
from dataclasses import fields, is_dataclass, replace

import torch
from torch import nn

from nvalchemi_models import geometry
from nvalchemi_models import inputs as graph_inputs
from nvalchemi_models._kernels.fastf32.validation import validate_cuda_autocast_disabled
from nvalchemi_models._runtime.state_guard import _PreparedStateGuard
from nvalchemi_models.execution import (
    OptimizedGraphInputs,
    _OperationBinding,
    _OperationCandidate,
    _optimized_rng_devices,
    _versioned_optimized_setup,
)
from nvalchemi_models.models.mace._backends.fastf32._reconstruction import _MACEReconstruction
from nvalchemi_models.models.mace._backends.fastf32.activation import (
    _install_fastf32_mpa_if_compatible,
    _preflight_fastf32_mpa,
)
from nvalchemi_models.models.mace._backends.fastf32.base import _install_fastf32_from_spec
from nvalchemi_models.models.mace._backends.fastf32.indexed_skip.adapter import (
    bind_fastf32_system,
    validate_fastf32_system_plan,
)
from nvalchemi_models.models.mace._kernels.reciprocal_pairs.paired_graph import (
    _validate_exact_reciprocity,
    canonicalize_reciprocal_full_coo,
)
from nvalchemi_models.models.mace.spec import derive_mace_spec

__all__: tuple[str, ...] = ()

_FIXED_SYSTEM_FIELDS = ("atomic_numbers", "batch_idx", "batch_ptr")
_GRAPH_INDEX_FIELDS = (*_FIXED_SYSTEM_FIELDS, "edge_index")


def _plan_tensors(value, seen):
    """Enumerate tensor state in donor records without traversing module owners."""
    if id(value) in seen:
        return
    seen.add(id(value))
    if isinstance(value, torch.Tensor):
        yield value
    elif isinstance(value, nn.Module) or isinstance(value, type):
        return
    elif isinstance(value, Mapping):
        for item in value.values():
            yield from _plan_tensors(item, seen)
    elif isinstance(value, (tuple, list)):
        for item in value:
            yield from _plan_tensors(item, seen)
    elif is_dataclass(value):
        for field in fields(value):
            yield from _plan_tensors(getattr(value, field.name), seen)
    elif not callable(value) and hasattr(value, "__dict__"):
        for item in vars(value).values():
            yield from _plan_tensors(item, seen)


def _register_plan_tensors(owner, roots):
    """Expose donor's plain-object packs to MR17's registered-state lifting."""
    seen = {id(value) for value in (*owner.parameters(), *owner.buffers())}
    for root in roots:
        for tensor in _plan_tensors(root, seen):
            owner.register_buffer(f"_packed_tensor_{len(owner._buffers)}", tensor, persistent=False)


def _tensor_signature(tensor):
    """Read caller-owned input metadata; inference tensors have no version."""
    try:
        version = tensor._version
    except RuntimeError:
        version = None
    return (
        id(tensor),
        tensor.data_ptr(),
        version,
        tensor.dtype,
        tensor.device,
        tuple(tensor.shape),
        tuple(tensor.stride()),
        tensor.requires_grad,
    )


class _MACEStaticOwner(nn.Module):
    """One immutable captured model and its registered, topology-free packs."""

    def __init__(self, canonical, *, reconstruction=None):
        super().__init__()
        # Capture before the adapters change native module types and state.
        self._reconstruction = (
            _MACEReconstruction.capture(canonical) if reconstruction is None else reconstruction
        )
        self._reconstruction_guard = (
            self._reconstruction,
            copy.deepcopy(self._reconstruction.construction),
            self._reconstruction.state_signature(),
        )
        self.model = canonical
        self.spec = canonical.spec
        self.validate_inputs = bool(getattr(canonical, "validate_inputs", False))
        self.canonical_derivatives = replace(
            canonical.canonical_derivatives,
            parameter_gradients=False,
            force_stress_parameter_gradients=False,
        )
        self.canonical_transforms = canonical.canonical_transforms
        self.mace_spec = derive_mace_spec(self.model)
        self.base_info = _install_fastf32_from_spec(self.model, mace_spec=self.mace_spec)
        self.install_info = _install_fastf32_mpa_if_compatible(self.model, mace_spec=self.mace_spec)
        if self.install_info is None:
            reason = _preflight_fastf32_mpa(self.model, mace_spec=self.mace_spec).reason
            message = "MACE optimized requires the complete supported SM80/SM90 MPA stack"
            if reason is not None:
                message = f"{message}: {reason}"
            raise ValueError(message)
        roots = []
        ownership = []
        for module in self.model.modules():
            for name, value in vars(module).items():
                if name.startswith("_fastf32") or name in (
                    "_full_radial_plan",
                    "_hidden_radial_plan",
                ):
                    roots.append(value)
                    ownership.append((module, name, value))
        self._plan_ownership = tuple(ownership)
        _register_plan_tensors(self, roots)
        self.eval()
        self._state_guard = _PreparedStateGuard(self, check_storage=True)
        self._validate_reconstruction_state()

    def __deepcopy__(self, memo):
        with (
            _versioned_optimized_setup(),
            torch.random.fork_rng(devices=_optimized_rng_devices(self)),
        ):
            self._validate_optimized_state()
            # Validators and installers can run Python callbacks. Check the
            # source both before using it and before publishing the copy.
            self._validate_reconstruction_state()
            reconstruction = self._reconstruction.clone()
            canonical = reconstruction.restore(self.model)
            duplicate = type(self)(canonical, reconstruction=reconstruction)
            self._validate_reconstruction_state()
        memo[id(self)] = duplicate
        memo[id(self.model)] = duplicate.model
        return duplicate

    def validate_prepared_inputs(self, inputs, *, check_values=False):
        self.model.validate_prepared_inputs(inputs, check_values=check_values)

    def _validate_optimized_context(self):
        """Check live execution context without auditing the fixed snapshot."""
        validate_cuda_autocast_disabled()

    def _validate_optimized_state(self):
        if not self._state_guard.matches(self):
            raise RuntimeError("MACE optimized captured weights, packs, or module state changed")
        self._validate_reconstruction_state()
        self._validate_unregistered_state()

    def _validate_optimized_extra_state(self):
        """Add pointer/plan guards to the common registered-state validation."""
        if not self._state_guard.storage_matches(self):
            raise RuntimeError("MACE optimized captured weight or pack storage changed")
        self._validate_unregistered_state()

    def _validate_reconstruction_state(self):
        """Audit the CPU record before reconstruction and during explicit validation."""
        expected, construction, signature = self._reconstruction_guard
        record = self._reconstruction
        if (
            record is not expected
            or record.construction != construction
            or record.state_signature() != signature
        ):
            raise RuntimeError("MACE optimized canonical reconstruction snapshot changed")

    def _validate_unregistered_state(self):
        """Check numerical plans and adapter invariants beyond registered state."""
        if any(
            getattr(module, name, None) is not value for module, name, value in self._plan_ownership
        ):
            raise RuntimeError("MACE optimized prepared plan ownership changed")
        for module in self.model.modules():
            validator = getattr(module, "_validate_prepared_state", None)
            if callable(validator):
                validator()

    def _bind_optimized_execution(self, *, example_batch, request):
        del request
        self._validate_optimized_state()
        return _MACEBoundOwner(self, example_batch)

    def _wrap_optimized_predictor(
        self,
        preparation,
        fixed,
        request,
        *,
        compile_derivatives,
        auto_convert_inputs,
        check_index_values,
    ):
        from nvalchemi_models.models.mace.model import MACEModel

        # The live scheduler uses the actual installed MACE skip descriptors.
        if not isinstance(self.model, MACEModel):
            return fixed
        from .variable_batch import _MACEBatchPredictor

        return _MACEBatchPredictor(
            preparation,
            fixed,
            request,
            compile_derivatives=compile_derivatives,
            auto_convert_inputs=auto_convert_inputs,
            check_index_values=check_index_values,
        )

    def forward(self, inputs):
        del inputs
        raise RuntimeError("MACE optimized execution requires a make_predictor system binding")


class _MACEBoundOwner(nn.Module):
    """Predictor-local fixed system, live edges, and registered numerical method."""

    _optimized_graph_inputs = OptimizedGraphInputs(
        wide_indices=frozenset(_GRAPH_INDEX_FIELDS), fixed_buffers=_FIXED_SYSTEM_FIELDS
    )

    def __init__(self, packs, batch):
        super().__init__()
        self.packs = packs
        self.spec = packs.spec
        self.canonical_derivatives = packs.canonical_derivatives
        self.canonical_transforms = packs.canonical_transforms
        self.validate_inputs = packs.validate_inputs
        self._validate_raw_graph(batch, reciprocity=True)
        for name in ("atomic_numbers", "batch_idx"):
            value = graph_inputs.normalize_graph_index(batch[name], name=name, check_values=True)
            self.register_buffer(name, value.detach().clone())
        if "batch_ptr" in batch:
            pointer = graph_inputs.normalize_graph_index(
                batch["batch_ptr"], name="batch_ptr", check_values=True
            )
        else:
            from nvalchemi_models._runtime.graph_runtime import resolve_graph_batch_ptr

            _, pointer = resolve_graph_batch_ptr(
                self.batch_idx,
                batch.get("num_systems"),
                None,
                num_atoms=self.atomic_numbers.numel(),
            )
        self.register_buffer("batch_ptr", pointer.detach().clone())
        # Authenticate once at binding; geometry never re-reads these values.
        self._single_system_geometry = (
            self.batch_ptr.shape == (2,)
            and self.batch_idx.shape == self.atomic_numbers.shape
            and bool((self.batch_idx == 0).all())
            and torch.equal(
                self.batch_ptr, self.batch_ptr.new_tensor([0, self.atomic_numbers.numel()])
            )
        )
        self.system_plan = bind_fastf32_system(packs.model, self.atomic_numbers)
        self._system_plan_identity = id(self.system_plan)
        _register_plan_tensors(self, (self.system_plan,))
        self._input_contracts = {
            name: (batch[name], _tensor_signature(batch[name]))
            for name in _FIXED_SYSTEM_FIELDS
            if name in batch
        }
        self.eval()
        self._state_guard = _PreparedStateGuard(self, check_storage=True)

    def __deepcopy__(self, memo):
        self._validate_optimized_state()
        packs = copy.deepcopy(self.packs, memo)
        # Only the fixed system is retained. A synthetic reciprocal graph is
        # unnecessary: rebind the independent copied buffers directly.
        duplicate = type(self).__new__(type(self))
        nn.Module.__init__(duplicate)
        memo[id(self)] = duplicate
        duplicate.packs = packs
        duplicate.spec = packs.spec
        duplicate.canonical_derivatives = packs.canonical_derivatives
        duplicate.canonical_transforms = packs.canonical_transforms
        duplicate.validate_inputs = packs.validate_inputs
        for name in _FIXED_SYSTEM_FIELDS:
            duplicate.register_buffer(name, copy.deepcopy(getattr(self, name), memo))
        duplicate.system_plan = bind_fastf32_system(packs.model, duplicate.atomic_numbers)
        duplicate._system_plan_identity = id(duplicate.system_plan)
        _register_plan_tensors(duplicate, (duplicate.system_plan,))
        duplicate._input_contracts = {}
        duplicate._single_system_geometry = self._single_system_geometry
        duplicate.eval()
        duplicate._state_guard = _PreparedStateGuard(duplicate, check_storage=True)
        return duplicate

    def validate_prepared_inputs(self, inputs, *, check_values=False):
        self.packs.validate_prepared_inputs(inputs, check_values=check_values)

    def _validate_optimized_context(self):
        """Keep CUDA autocast fail-closed even when compiled adapters are bypassed."""
        validate_cuda_autocast_disabled()

    def _validate_optimized_state(self):
        self.packs._validate_optimized_state()
        if not self._state_guard.matches(self):
            raise RuntimeError("MACE optimized predictor binding state changed")
        self._validate_system_plan_state()

    def _validate_optimized_extra_state(self):
        """Retain pointer, plan and post-adapter checks beyond the common guard."""
        # This bound guard includes both the static packs and system tensors.
        if not self._state_guard.storage_matches(self):
            raise RuntimeError("MACE optimized predictor binding or pack storage changed")
        self.packs._validate_unregistered_state()
        # Adapter validators are Python callbacks. Preserve the old bound-owner
        # check after those callbacks, including .data metadata/storage changes
        # which need not advance tensor versions. The common wrapper checks
        # versions after this hook, so they need not be enumerated again here.
        if not self._state_guard.metadata_matches(self):
            raise RuntimeError("MACE optimized predictor binding state changed")
        self._validate_system_plan_state()

    def _validate_system_plan_state(self):
        if id(self.system_plan) != self._system_plan_identity:
            raise RuntimeError("MACE optimized system plan ownership changed")
        validate_fastf32_system_plan(self.packs.model, self.system_plan, self.atomic_numbers)

    def _validate_raw_graph(self, batch, *, reciprocity):
        if "edge_vectors" in batch or "edge_distances" in batch:
            raise ValueError("MACE optimized requires positions, not independent edge geometry")
        atoms, edges = batch["atomic_numbers"], batch["edge_index"]
        graph_inputs.validate_graph_index(atoms, name="atomic_numbers")
        graph_inputs.validate_graph_index(edges, name="edge_index")
        if atoms.ndim != 1 or atoms.numel() == 0:
            raise ValueError("MACE optimized requires a nonempty fixed atom system")
        if edges.ndim != 2 or edges.shape[0] != 2:
            raise ValueError("edge_index must have shape [2,E]")
        edge_count = edges.shape[1]
        if edge_count == 0:
            raise ValueError(
                "MACE optimized requires a positive even reciprocal edge count; "
                "zero-edge graphs are unsupported by optimized MACE; "
                "use a canonical (native) predictor"
            )
        if edge_count % 2:
            raise ValueError("MACE optimized requires a positive even reciprocal edge count")
        if atoms.device != edges.device:
            raise ValueError("MACE optimized graph tensors must share one device")
        if reciprocity and bool(((edges < 0) | (edges >= atoms.numel())).any()):
            raise ValueError("MACE optimized edge_index is outside atom bounds")
        for name in ("batch_idx", "batch_ptr"):
            if name in batch:
                graph_inputs.validate_graph_index(batch[name], name=name)
                if batch[name].device != atoms.device:
                    raise ValueError("MACE optimized graph tensors must share one device")
        shifts = batch.get("edge_shifts")
        if shifts is None:
            if not reciprocity:
                return
            shifts = edges.new_zeros((edges.shape[1], 3))
        if not isinstance(shifts, torch.Tensor) or shifts.shape != (edge_count, 3):
            raise ValueError("edge_shifts must have shape [E,3]")
        if shifts.device != edges.device:
            raise ValueError("MACE optimized graph tensors must share one device")
        if shifts.dtype not in (torch.int32, torch.int64) and not shifts.is_floating_point():
            raise TypeError("edge_shifts must be signed int32/int64 or floating point")
        if reciprocity:
            _validate_exact_reciprocity(edges, shifts, require_int32_images=True)

    def _validate_optimized_batch(self, batch):
        """Authenticate cheap metadata; compare fixed values only for diagnostics."""
        self._validate_raw_graph(batch, reciprocity=self.validate_inputs)
        for name in _FIXED_SYSTEM_FIELDS:
            if name not in batch:
                continue
            raw = batch[name]
            contract = self._input_contracts.get(name)
            if contract is not None and raw is contract[0]:
                if _tensor_signature(raw) != contract[1]:
                    raise RuntimeError("MACE optimized bound species/system input changed")
                if not self.validate_inputs and contract[1][2] is not None:
                    continue
            expected = getattr(self, name)
            if raw.shape != expected.shape or raw.device != expected.device:
                raise ValueError(f"MACE optimized fixed {name} shape or device changed")
            if self.validate_inputs and not torch.equal(raw, expected):
                raise ValueError("MACE optimized fixed species/system ordering changed")
        count = batch.get("num_systems")
        if count is not None and (type(count) is not int or count != self.batch_ptr.numel() - 1):
            raise ValueError("MACE optimized fixed system count changed")

    def _prepare_optimized_batch(self, batch):
        # Tensor-only, uncached, and executed exactly once before shared geometry.
        edges = graph_inputs.normalize_graph_index(batch["edge_index"], name="edge_index")
        shifts = batch.get("edge_shifts")
        if shifts is None:
            shifts = edges.new_zeros((edges.shape[1], 3))
        elif not shifts.is_floating_point():
            shifts = graph_inputs.normalize_graph_index(shifts, name="edge_shifts")
        paired = canonicalize_reciprocal_full_coo(edges, shifts, validate_reciprocity=False)
        transformed = dict(batch)
        transformed["edge_index"] = paired.edge_index
        if "edge_shifts" in batch:
            transformed["edge_shifts"] = paired.shifts
        for name in _FIXED_SYSTEM_FIELDS:
            transformed[name] = getattr(self, name)
        return transformed

    def _validate_optimized_raw_inputs(self, batch):
        """Diagnose public source-sorted COO before the trusted pair rewrite.

        Shared and native value checks describe the caller's graph, not the
        private pair-major layout. Keep both validators intact on the raw
        geometry; the runner still checks transformed structure unconditionally.
        This hook is used only for opt-in eager diagnostics.
        """
        inputs, _ = geometry._coo_geometry(
            batch,
            mode="positions",
            forces=False,
            stress=False,
            validate_inputs=True,
            single_system=False,
            edge_derivatives=False,
            position_cell_stress=False,
        )
        for name in _GRAPH_INDEX_FIELDS:
            inputs[name] = graph_inputs.normalize_graph_index(inputs[name], name=name)
        self.packs.validate_prepared_inputs(inputs, check_values=True)

    def _prepare_optimized_geometry(self, batch, *, forces, stress, diagnostics):
        """Prepare authenticated geometry without changing the raw position API."""
        single_system = self._single_system_geometry and batch.get("cell") is not None
        return geometry._coo_geometry(
            batch,
            mode="positions",
            forces=forces,
            stress=stress,
            validate_inputs=diagnostics,
            single_system=single_system,
            edge_derivatives=single_system and stress,
            position_cell_stress=False,
        )

    def _energy(self, inputs):
        model = self.packs.model
        prepared = model._prepare_inputs(
            inputs["atomic_numbers"], inputs["batch_idx"], inputs["batch_ptr"].shape[0] - 1
        )
        atomic_energy, total_energy = model._forward_impl(
            inputs["edge_index"],
            prepared,
            inputs["edge_vectors"],
            inputs.get("edge_distances"),
            _fastf32_system_plan=self.system_plan,
            _fastf32_exact_rows=self.system_plan.rows,
            _fastf32_pair_features=True,
        )
        return {"energy": total_energy.unsqueeze(-1), "atomic_energies": atomic_energy}

    def _build_execution_operations(self, *, mode, state, example_inputs):
        del mode, state, example_inputs
        info = self.packs.install_info
        backends = (
            tuple(
                f"{name}={value}"
                for name, value in vars(info).items()
                if name.endswith("backend") and value is not None
            )
            if not is_dataclass(info)
            else tuple(
                f"{field.name}={getattr(info, field.name)}"
                for field in fields(info)
                if field.name.endswith("backend") and getattr(info, field.name) is not None
            )
        )
        return (
            _OperationBinding(
                path="energy",
                canonical_name="native",
                canonical=self._energy,
                alternatives=(
                    _OperationCandidate(
                        name=f"{info.backend}.{info.architecture}",
                        operation=self._energy,
                        eligibility="eligible",
                        derivatives=self.canonical_derivatives,
                        transforms=self.canonical_transforms,
                        numerical_policy="BF16x6 qualified matrix paths; FP32 residual paths",
                        restrictions=(
                            "captured frozen eval; first-order input derivatives only",
                            "fixed atom count, species/order, and system partition",
                            "positions only; positive even reciprocal full COO required on every call",
                            "trusted full-COO producer; validate_inputs=True checks every original graph",
                            "complete first-order single-system cell geometry may use edge-gradient stress; other routes use positions/strain",
                            f"shared_linear_backend={self.packs.base_info.backend}",
                            *backends,
                        ),
                    ),
                ),
            ),
        )

    def _forward_with_operations(self, inputs, *, operation_table, halo=None):
        if halo is not None:
            raise ValueError("MACE optimized does not support halo contexts")
        return operation_table["energy"](inputs)


def prepare_optimized_mace(model, *, example_inputs):
    """Install complete packs on the runtime-owned captured native model."""
    del example_inputs
    if model.training or any(parameter.requires_grad for parameter in model.parameters()):
        raise RuntimeError("MACE optimized preparation requires captured frozen eval state")
    return _MACEStaticOwner(model)
