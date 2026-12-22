# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Optimized execution owner of native SevenNet: the CuTe engine route.

``prepare_execution(model, mode="optimized")`` builds this owner from the frozen
snapshot the runtime specialized. The canonical ``SevenNetModel.forward`` is not
involved: the owner selects the CuTe energy operator for its ``energy`` call site
and keeps the snapshot's canonical forward as the reported alternative.

The route evaluates energies, atomic energies and their first derivatives with
respect to ``edge_vectors`` in float32 kernels with float64 energy sums. The
numerical variant is a property of this backend: ``"fast"`` or ``"accurate"``,
from ``NVALCHEMI_SEVENNET_CUTE_PRECISION`` at preparation time.
``NVALCHEMI_SEVENNET_CUTE_CUDA_GRAPH=0``, also read at preparation, keeps a
repeated neighbor list on eager kernel launches instead of a CUDA Graph replay.
"""

from __future__ import annotations

import copy
import itertools
import os
import weakref
from collections.abc import Mapping
from dataclasses import replace

import torch
from torch import nn

from nvalchemi_models._runtime.state_guard import _PreparedStateGuard
from nvalchemi_models.execution import _OperationBinding, _OperationCandidate

from .bundle import UnsupportedSevenNetConfig, fold_sevennet, unsupported_reason
from .op import (
    announce_neighbor_list,
    cute_capable_device,
    register_engine,
    sevennet_cute_energy,
)

__all__ = ("prepare_optimized_sevennet",)

_PRECISIONS = ("fast", "accurate")
# What identifies a neighbor list: edge order, periodic images, species and batch assignment.
_NEIGHBOR_LIST_FIELDS = (
    "edge_index",
    "edge_shifts",
    "atomic_numbers",
    "batch_idx",
    "batch_ptr",
    "task_index",
)
_REVISIONS = itertools.count(1)  # unique across owners


def _tensor_revision(tensor: torch.Tensor) -> tuple | None:
    """Identity and version of a caller tensor, or ``None`` when it has no version counter."""
    if tensor.is_inference():
        return None
    return weakref.ref(tensor), tensor._version


_PRECISION_ENV = "NVALCHEMI_SEVENNET_CUTE_PRECISION"
_CUDA_GRAPH_ENV = "NVALCHEMI_SEVENNET_CUTE_CUDA_GRAPH"


def _requested_precision() -> str:
    precision = os.getenv(_PRECISION_ENV, "fast")
    if precision not in _PRECISIONS:
        raise ValueError(f"{_PRECISION_ENV} must be 'fast' or 'accurate', got {precision!r}")
    return precision


class _SevenNetCuteOwner(nn.Module):
    """One frozen SevenNet snapshot evaluated through the CuTe engine."""

    def __init__(self, model: nn.Module, *, precision: str) -> None:
        super().__init__()
        reason = unsupported_reason(model.config)
        if reason is not None:
            raise ValueError(f"SevenNet optimized execution is unavailable: {reason}")
        if not cute_capable_device(model.device):
            raise ValueError(
                "SevenNet optimized execution requires a CUDA device of compute capability "
                f"8.x or 9.x; the model is on {model.device}"
            )
        self.model = model
        self.spec = model.spec
        self.validate_inputs = bool(getattr(model, "validate_inputs", False))
        self.canonical_derivatives = replace(
            model.canonical_derivatives,
            parameter_gradients=False,
            force_stress_parameter_gradients=False,
        )
        self.canonical_transforms = model.canonical_transforms
        self.precision = precision
        # The owner holds what was derived from the snapshot: the folded weights, the kernels
        # and the per-neighbor-list plans all live in the engine. The operator finds it by handle.
        from .engine import FastEngine  # needs the CuTe DSL: imported once a device qualifies

        try:
            bundle = fold_sevennet(model)
        except UnsupportedSevenNetConfig as error:
            raise ValueError(f"SevenNet optimized execution is unavailable: {error}") from error
        self._engine = FastEngine(
            bundle,
            device=model.device,
            precision=precision,
            cuda_graph=os.getenv(_CUDA_GRAPH_ENV, "1") != "0",
        )
        self._handle = register_engine(self._engine)
        self._neighbor_list: tuple | None = None
        self._revision: int | None = None
        self._tasks: tuple | None = None  # (revision, task of every system) of the last direct call
        self.eval()
        self._state_guard = _PreparedStateGuard(self, check_storage=True)

    def __deepcopy__(self, memo: dict) -> _SevenNetCuteOwner:
        """A copy owns a copy of the snapshot and an engine folded from it."""
        self._validate_optimized_state()
        duplicate = type(self)(copy.deepcopy(self.model, memo), precision=self.precision)
        memo[id(self)] = duplicate
        return duplicate

    def _validate_optimized_state(self) -> None:
        """The engine was folded from the snapshot's parameters: they must be unchanged."""
        if not self._state_guard.matches(self):
            raise RuntimeError("SevenNet optimized captured weights or module state changed")

    def _validate_optimized_extra_state(self) -> None:
        if not self._state_guard.storage_matches(self):
            raise RuntimeError("SevenNet optimized captured weight storage changed")

    def _validate_optimized_batch(self, batch: Mapping[str, torch.Tensor | int | None]) -> None:
        """Assign the raw batch its neighbor-list revision; no value is read.

        The revision stays the same while the caller passes the same, unmodified
        neighbor-list tensors: the engine then reuses its plan without comparing the
        topology or reading anything back. Replaced or modified tensors start a new
        revision, which the engine compares once with its cached plan. The revision
        covers the periodic images only when the runner forms the edge vectors from
        positions and ``edge_shifts``; caller-supplied ``edge_vectors`` leave the
        images open and the engine on its per-edge kernels.
        """
        edge_index, atomic_numbers = batch.get("edge_index"), batch.get("atomic_numbers")
        if not isinstance(edge_index, torch.Tensor) or not isinstance(atomic_numbers, torch.Tensor):
            return  # the runner's own validation reports what is missing
        current: list | None = [batch.get("num_systems")]
        for name in _NEIGHBOR_LIST_FIELDS:
            value = batch.get(name)
            if isinstance(value, torch.Tensor):
                value = _tensor_revision(value)
                if value is None:
                    current = None
                    break
            current.append(value)
        if current is None:
            self._neighbor_list = self._revision = None
        else:
            previous = self._neighbor_list
            same = previous is not None and len(previous) == len(current)
            if same:
                for old, new in zip(previous, current, strict=True):
                    if isinstance(old, tuple) and isinstance(new, tuple):
                        same = old[0]() is new[0]() and old[1] == new[1]
                    else:
                        same = type(old) is type(new) and old == new
                    if not same:
                        break
            if not same:
                self._neighbor_list = tuple(current)
                self._revision = next(_REVISIONS)
        announce_neighbor_list(
            self._revision,
            images="edge_vectors" not in batch,
            verify=self.validate_inputs,
            edge_index=edge_index,
            atomic_numbers=atomic_numbers,
        )

    def validate_prepared_inputs(
        self, inputs: Mapping[str, torch.Tensor], *, check_values: bool = False
    ) -> None:
        self.model.validate_prepared_inputs(inputs, check_values=check_values)

    def forward(
        self, inputs: Mapping[str, torch.Tensor], halo: object | None = None
    ) -> Mapping[str, torch.Tensor]:
        return self._energy(inputs)

    def _energy(self, inputs: Mapping[str, torch.Tensor]) -> Mapping[str, torch.Tensor]:
        """Energies ``[B, 1]`` and atomic energies ``[N]`` from the CuTe operator."""
        if inputs["edge_vectors"].dtype != torch.float32:
            raise TypeError("SevenNet optimized execution requires float32 edge_vectors")
        total_energy, atomic_energy = sevennet_cute_energy(self._handle, inputs)
        return {"energy": total_energy.unsqueeze(-1), "atomic_energies": atomic_energy}

    def _direct_predictor(self, request, *, forces: bool, stress: bool):
        """The whole-call route of a predictor (``direct.PositionFrame``), or ``None``.

        The runner offers each call's prepared position-mode batch; the route returns the
        requested outputs, or ``None`` for a batch outside its contract, which the runner then
        evaluates through its generic route and this owner's energy operator.
        """
        from .direct import frame_accepts, frame_outputs_supported, position_outputs
        from .op import _announced

        if not frame_outputs_supported(request):
            return None

        def predict(batch: Mapping[str, torch.Tensor]) -> Mapping[str, torch.Tensor] | None:
            if not frame_accepts(batch, stress=stress):
                return None
            announced = _announced(batch["edge_index"], batch["atomic_numbers"])
            with torch.no_grad():
                return position_outputs(
                    self._engine,
                    batch,
                    announced,
                    self._system_tasks(batch, announced[0]),
                    request=request,
                    forces=forces,
                    stress=stress,
                )

        return predict

    def _system_tasks(
        self, batch: Mapping[str, torch.Tensor], revision: int | None
    ) -> torch.Tensor:
        """Task of every system ``[B]`` (int64); unchanged within a neighbor-list revision."""
        if revision is not None and self._tasks is not None and self._tasks[0] == revision:
            return self._tasks[1]
        task_index = batch.get("task_index")
        device = batch["positions"].device
        task = (
            task_index.reshape(()).long()
            if task_index is not None
            else torch.zeros((), dtype=torch.long, device=device)
        )
        tasks = task.expand(batch["batch_ptr"].shape[0] - 1).contiguous()
        self._tasks = (revision, tasks)
        return tasks

    def _reference_energy(self, inputs: Mapping[str, torch.Tensor]) -> Mapping[str, torch.Tensor]:
        """The snapshot's canonical forward (cuEquivariance route)."""
        return self.model(inputs)

    def _build_execution_operations(
        self,
        *,
        mode: str,
        state: str,
        example_inputs: Mapping[str, torch.Tensor] | None,
    ) -> tuple[_OperationBinding, ...]:
        del mode, state, example_inputs
        return (
            _OperationBinding(
                path="energy",
                canonical_name="sevennet.cuequivariance",
                canonical=self._reference_energy,
                alternatives=(
                    _OperationCandidate(
                        name="sevennet.cute",
                        operation=self._energy,
                        eligibility="eligible",
                        derivatives=self.canonical_derivatives,
                        transforms=self.canonical_transforms,
                        numerical_policy=f"CuTe FP32 kernels ({self.precision}), FP64 energy sums",
                        restrictions=(
                            "CUDA compute capability 8.x or 9.x",
                            "first derivatives with respect to edge_vectors only",
                            "atomic-energy cotangents must be uniform within each system",
                            "edge_distances inputs are not read",
                        ),
                    ),
                ),
            ),
        )

    def _forward_with_operations(
        self,
        inputs: Mapping[str, torch.Tensor],
        *,
        operation_table: Mapping[str, object],
        halo: object | None = None,
    ) -> Mapping[str, torch.Tensor]:
        del halo
        return operation_table["energy"](inputs)


def prepare_optimized_sevennet(
    model: nn.Module, *, example_inputs: Mapping[str, torch.Tensor] | None
) -> nn.Module:
    """Build the CuTe owner for a frozen SevenNet snapshot.

    Raises
    ------
    ValueError
        If the configuration or the device has no CuTe route, or the requested
        precision is unknown.
    """
    del example_inputs
    return _SevenNetCuteOwner(model, precision=_requested_precision())
