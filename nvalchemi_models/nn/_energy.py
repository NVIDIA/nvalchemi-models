# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared atomwise energy calibration and graph reduction."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

import torch
from torch import nn

from nvalchemi_models.nn._graph import resolve_batch_ptr, sum_nodes_by_graph

EnergyLayout = Literal["scalar", "atomic_number", "task", "task_atomic_number"]
EnergyValues = float | Sequence[float] | Sequence[Sequence[float]]

__all__ = ("AtomicEnergyHead", "EnergyLayout")


class AtomicEnergyHead(nn.Module):
    """Calibrate atomic energies and reduce them into float64 graph energies.

    In the general calibration path, the scale, neural energy, optional learned
    bias, and optional model-derived ``atomic_energy_offset`` are combined in
    the neural output's working dtype. The completed atom energy is then upcast
    once, receives its optional fixed float64 reference baseline, and is reduced
    into one energy per graph. ``total_energy`` keeps a no-offset scalar/task
    scale-only fast path that pools the neural values in float64 before applying
    the scale. Optional ``graph_offset`` values are added after float64 pooling.
    For compatibility, ``atomic_and_total_energy`` also distributes each graph
    offset evenly across its atoms; reducing that decomposition need not be
    bitwise equal to the direct graph total because of floating-point rounding.

    ``atomic_numbers`` identify rows in per-element calibration tables.  The
    constructor receives the supported atomic-number vocabulary and stores
    compact configuration values in dense tables indexed by those numbers.

    Parameters
    ----------
    atomic_numbers : Sequence[int]
        Unique, non-negative atomic numbers supported by per-element tables.
    num_tasks : int, default 1
        Number of task rows available to task-dependent layouts.
    scale : EnergyValues, default 1.0
        Multiplicative calibration values, arranged according to
        ``scale_layout``.
    scale_layout : EnergyLayout or str, default ``"scalar"``
        Layout of ``scale``: one scalar, one value per atomic number, one per
        task, or one per task and atomic number.
    bias : EnergyValues or None, optional
        Optional learned additive values, arranged according to
        ``bias_layout``. ``None`` omits the parameter and its forward work.
    bias_layout : EnergyLayout or str, default ``"scalar"``
        Layout of ``bias`` when it is present.
    reference : EnergyValues or None, optional
        Optional fixed reference energies, arranged according to
        ``reference_layout`` and stored in float64.
    reference_layout : EnergyLayout or str, default ``"scalar"``
        Layout of ``reference`` when it is present.
    graph_offset : EnergyValues or None, optional
        Optional graph-level energy added after float64 pooling, arranged
        according to ``graph_offset_layout``.
    graph_offset_layout : {``"scalar"``, ``"task"``}, default ``"scalar"``
        Whether ``graph_offset`` supplies one shared value or one value per task.
    train_scale : bool, default False
        Whether the scale parameter requires gradients.
    train_bias : bool, default True
        Whether a present bias parameter requires gradients.

    Raises
    ------
    ValueError
        If the atomic-number vocabulary, task count, or calibration-table shapes
        are invalid.
    """

    def __init__(
        self,
        *,
        atomic_numbers: Sequence[int],
        num_tasks: int = 1,
        scale: EnergyValues = 1.0,
        scale_layout: EnergyLayout | str = "scalar",
        bias: EnergyValues | None = None,
        bias_layout: EnergyLayout | str = "scalar",
        reference: EnergyValues | None = None,
        reference_layout: EnergyLayout | str = "scalar",
        graph_offset: EnergyValues | None = None,
        graph_offset_layout: Literal["scalar", "task"] | str = "scalar",
        train_scale: bool = False,
        train_bias: bool = True,
    ) -> None:
        """Build calibration tables for the supplied atom vocabulary.

        ``scale`` is always present. ``bias``, ``reference``, and ``graph_offset``
        are optional; passing ``None`` omits their storage and forward-path work.
        """
        super().__init__()
        if not atomic_numbers:
            raise ValueError("atomic_numbers must be non-empty")
        if len(set(atomic_numbers)) != len(atomic_numbers) or min(atomic_numbers) < 0:
            raise ValueError("atomic_numbers must be unique non-negative values")
        if num_tasks < 1:
            raise ValueError("num_tasks must be positive")

        self.num_tasks = num_tasks
        self.register_buffer(
            "supported_atomic_numbers", torch.tensor(tuple(atomic_numbers), dtype=torch.int32)
        )
        self.scale_layout = self._normalize_layout(scale_layout)
        self.bias_layout = self._normalize_layout(bias_layout)
        self.reference_layout = self._normalize_layout(reference_layout)
        if graph_offset_layout not in {"scalar", "task"}:
            raise ValueError("graph_offset_layout must be 'scalar' or 'task'")
        self.graph_offset_layout = graph_offset_layout
        self.scale = nn.Parameter(
            self._table(scale, self.scale_layout, dtype=torch.float32),
            requires_grad=train_scale,
        )
        if bias is None:
            self.register_parameter("bias", None)
        else:
            self.bias = nn.Parameter(
                self._table(bias, self.bias_layout, dtype=torch.float32),
                requires_grad=train_bias,
            )
        if reference is None:
            self.register_buffer("reference", None)
        else:
            self.register_buffer(
                "reference", self._table(reference, self.reference_layout, dtype=torch.float64)
            )
        if graph_offset is None:
            self.register_buffer("graph_offset", None)
        else:
            self.register_buffer(
                "graph_offset",
                self._table(graph_offset, graph_offset_layout, dtype=torch.float64),
            )

    @staticmethod
    def _normalize_layout(layout: EnergyLayout | str) -> EnergyLayout:
        """Validate one calibration-table layout.

        Parameters
        ----------
        layout : EnergyLayout or str
            Requested table layout.

        Returns
        -------
        EnergyLayout
            One of ``"scalar"``, ``"atomic_number"``, ``"task"``, or
            ``"task_atomic_number"``.

        Raises
        ------
        ValueError
            If ``layout`` is not supported.
        """
        if layout not in {"scalar", "atomic_number", "task", "task_atomic_number"}:
            raise ValueError(f"unsupported energy layout {layout!r}")
        return layout  # type: ignore[return-value]

    def _table(
        self, values: EnergyValues, layout: EnergyLayout, *, dtype: torch.dtype
    ) -> torch.Tensor:
        """Construct a dense parameter or buffer table from configuration values.

        Parameters
        ----------
        values : EnergyValues
            Scalar or sequence of calibration values in the selected layout.
        layout : EnergyLayout
            Table organization used to interpret ``values``.
        dtype : torch.dtype
            Storage dtype for the constructed table.

        Returns
        -------
        torch.Tensor
            Scalar, task vector, dense atomic-number vector, or dense
            task-by-atomic-number table.

        Raises
        ------
        ValueError
            If ``values`` has a shape inconsistent with ``layout``.
        """
        source = torch.as_tensor(values, dtype=dtype)
        num_atomic_numbers = int(self.supported_atomic_numbers.numel())
        if layout == "scalar":
            if source.numel() != 1:
                raise ValueError("scalar energy layout requires one value")
            return source.reshape(())
        if layout == "task":
            if source.shape != (self.num_tasks,):
                raise ValueError("task energy layout must have one value per task")
            return source

        dense_size = int(self.supported_atomic_numbers.max().item()) + 1
        if layout == "atomic_number":
            if source.shape != (num_atomic_numbers,):
                raise ValueError("atomic_number energy layout must have one value per element")
            table = torch.zeros(dense_size, dtype=dtype)
            table[self.supported_atomic_numbers] = source
            return table
        if source.shape != (self.num_tasks, num_atomic_numbers):
            raise ValueError("task_atomic_number layout must have one value per task and element")
        table = torch.zeros((self.num_tasks, dense_size), dtype=dtype)
        table[:, self.supported_atomic_numbers] = source
        return table

    @staticmethod
    def _require_atomic_numbers(atomic_numbers: torch.Tensor) -> None:
        """Require the runtime atom-number contract used by calibration lookups.

        Parameters
        ----------
        atomic_numbers : torch.Tensor
            Runtime atomic numbers, required to have shape ``(N,)`` and dtype
            ``torch.int32``.

        Raises
        ------
        ValueError
            If the tensor has an incompatible rank or dtype.
        """
        if atomic_numbers.dtype != torch.int32 or atomic_numbers.ndim != 1:
            raise ValueError("atomic_numbers must have shape (N,) and use int32")

    @staticmethod
    def _require_task_index(task_index: torch.Tensor | None) -> torch.Tensor:
        """Return one scalar task selector or reject a missing/malformed one.

        Parameters
        ----------
        task_index : torch.Tensor or None
            Required selector for task-dependent layouts; it must be an int32
            scalar tensor.

        Returns
        -------
        torch.Tensor
            The validated task selector.

        Raises
        ------
        ValueError
            If the selector is missing or is not an int32 scalar.
        """
        if task_index is None or task_index.dtype != torch.int32 or task_index.ndim != 0:
            raise ValueError("task-dependent energy layouts require an int32 scalar task_index")
        return task_index

    def _select(
        self,
        values: torch.Tensor,
        layout: EnergyLayout,
        atomic_numbers: torch.Tensor,
        task_index: torch.Tensor | None,
    ) -> torch.Tensor:
        """Select calibration values using the requested layout.

        Parameters
        ----------
        values : torch.Tensor
            Scalar or dense table containing calibration values.
        layout : EnergyLayout
            Organization of ``values``.
        atomic_numbers : torch.Tensor
            Runtime atomic numbers with shape ``(N,)`` and dtype
            ``torch.int32``.
        task_index : torch.Tensor or None
            Scalar task selector required for task-dependent layouts.

        Returns
        -------
        torch.Tensor
            A scalar for ``"scalar"`` or ``"task"`` layouts, or one selected
            value per atom for atomic-number layouts.
        """
        if layout == "scalar":
            return values
        if layout == "atomic_number":
            return torch.index_select(values, 0, atomic_numbers)
        task = self._require_task_index(task_index)
        if task.device != values.device:
            raise ValueError("task_index must be on the same device as energy calibration")
        selected = torch.index_select(values, 0, task.reshape(1)).squeeze(0)
        if layout == "task":
            return selected
        return torch.index_select(selected, 0, atomic_numbers)

    def _model_atomic_energy(
        self,
        neural_atomic_energy: torch.Tensor,
        atomic_numbers: torch.Tensor,
        task_index: torch.Tensor | None,
        atomic_energy_offset: torch.Tensor | None,
    ) -> torch.Tensor:
        """Compute ``scale * neural + bias + atomic_energy_offset`` in neural dtype.

        Parameters
        ----------
        neural_atomic_energy : torch.Tensor
            Floating-point neural energies with shape ``(N,)``.
        atomic_numbers : torch.Tensor
            Atomic numbers matching the energy rows, with shape ``(N,)`` and
            dtype ``torch.int32``.
        task_index : torch.Tensor or None
            Scalar int32 selector for task-dependent calibration layouts.
        atomic_energy_offset : torch.Tensor or None
            Optional atomwise model contribution matching the neural energy's
            shape, dtype, and device.

        Returns
        -------
        torch.Tensor
            Model-calibrated atom energies with shape ``(N,)`` and the same
            dtype as ``neural_atomic_energy``. Missing bias and offset terms are
            skipped.
        """
        self._require_atomic_numbers(atomic_numbers)
        if neural_atomic_energy.ndim != 1 or neural_atomic_energy.shape != atomic_numbers.shape:
            raise ValueError("neural_atomic_energy must have shape (N,) matching atomic_numbers")
        if not neural_atomic_energy.is_floating_point():
            raise ValueError("neural_atomic_energy must be floating point")
        if atomic_energy_offset is not None and (
            atomic_energy_offset.shape != neural_atomic_energy.shape
            or atomic_energy_offset.dtype != neural_atomic_energy.dtype
            or atomic_energy_offset.device != neural_atomic_energy.device
        ):
            raise ValueError(
                "atomic_energy_offset must match neural_atomic_energy shape, dtype, and device"
            )
        scale = self._select(self.scale, self.scale_layout, atomic_numbers, task_index)
        model_energy = scale.to(dtype=neural_atomic_energy.dtype) * neural_atomic_energy
        if self.bias is not None:
            bias = self._select(self.bias, self.bias_layout, atomic_numbers, task_index)
            model_energy = model_energy + bias.to(dtype=neural_atomic_energy.dtype)
        if atomic_energy_offset is not None:
            model_energy = model_energy + atomic_energy_offset
        return model_energy

    def _calibrated_atomic_energy(
        self,
        neural_atomic_energy: torch.Tensor,
        atomic_numbers: torch.Tensor,
        task_index: torch.Tensor | None,
        atomic_energy_offset: torch.Tensor | None,
    ) -> torch.Tensor:
        """Return calibrated atom energies with the optional float64 baseline.

        Parameters
        ----------
        neural_atomic_energy : torch.Tensor
            Floating-point neural energies with shape ``(N,)``.
        atomic_numbers : torch.Tensor
            Matching atomic numbers with shape ``(N,)`` and dtype
            ``torch.int32``.
        task_index : torch.Tensor or None
            Scalar int32 selector for task-dependent calibration layouts.
        atomic_energy_offset : torch.Tensor or None
            Optional atomwise term matching the neural energy's shape, dtype,
            and device.

        Returns
        -------
        torch.Tensor
            Float64 calibrated energies with shape ``(N,)``. Model terms are
            combined in the neural dtype and cast once before the optional
            float64 reference is added.
        """
        atomic_energy = self._model_atomic_energy(
            neural_atomic_energy, atomic_numbers, task_index, atomic_energy_offset
        ).to(dtype=torch.float64)
        if self.reference is not None:
            reference = self._select(
                self.reference, self.reference_layout, atomic_numbers, task_index
            )
            atomic_energy = atomic_energy + reference
        return atomic_energy

    def _graph_offset_values(
        self, task_index: torch.Tensor | None, num_graphs: int
    ) -> torch.Tensor | None:
        """Select the scalar or task graph offset for each graph slot.

        Parameters
        ----------
        task_index : torch.Tensor or None
            Scalar int32 selector when ``graph_offset_layout`` is ``"task"``.
        num_graphs : int
            Number of graph slots, including any empty slots.

        Returns
        -------
        torch.Tensor or None
            Float64 offsets with shape ``(num_graphs,)``, or ``None`` when no
            graph offset is configured.
        """
        if self.graph_offset is None:
            return None
        if self.graph_offset_layout == "scalar":
            return self.graph_offset.expand(num_graphs)
        task = self._require_task_index(task_index)
        if task.device != self.graph_offset.device:
            raise ValueError("task_index must be on the same device as energy calibration")
        return (
            torch.index_select(self.graph_offset, 0, task.reshape(1)).squeeze(0).expand(num_graphs)
        )

    def atomic_and_total_energy(
        self,
        neural_atomic_energy: torch.Tensor,
        atomic_numbers: torch.Tensor,
        batch: torch.Tensor,
        num_systems: int | None = None,
        *,
        batch_ptr: torch.Tensor | None = None,
        task_index: torch.Tensor | None = None,
        atomic_energy_offset: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return float64 atomic decomposition and system totals for a batch.

        System totals pool calibrated atomic energies before adding ``graph_offset``.
        The returned atomic decomposition distributes each offset over the atoms
        of its system for compatibility; its reduction can differ from the direct
        system total by floating-point rounding.

        Atoms must be sorted by system, so that ``batch_ptr`` describes them.
        This is not checked.

        Parameters
        ----------
        neural_atomic_energy : torch.Tensor
            Floating-point neural energies with shape ``(N,)``.
        atomic_numbers : torch.Tensor
            Atomic numbers with shape ``(N,)`` and dtype ``torch.int32``.
        batch : torch.Tensor
            System index for each atom with shape ``(N,)``, sorted ascending.
        num_systems : int or None, optional
            Number of systems to return. Taken from ``batch_ptr`` or, when that
            is also omitted, from ``batch[-1]``, which synchronizes with the
            device.
        batch_ptr : torch.Tensor or None, optional
            Cumulative atom counts with shape ``(num_systems + 1,)``. Its
            differences give the atom count of each system when ``graph_offset``
            is configured. Computed from ``batch`` when omitted.
        task_index : torch.Tensor or None, optional
            Scalar int32 selector for task-dependent calibration layouts.
        atomic_energy_offset : torch.Tensor or None, optional
            Optional atomwise model contribution matching the neural energy's
            shape, dtype, and device.

        Returns
        -------
        tuple of torch.Tensor
            Float64 atomic energies with shape ``(N,)`` and system totals with
            shape ``(num_systems,)``. The graph offset is added once to each
            system total; reducing the returned atomic decomposition agrees within
            floating-point rounding.
        """
        if batch_ptr is not None or num_systems is None:
            num_systems, batch_ptr = resolve_batch_ptr(batch, num_systems, batch_ptr)
        atomic_energy = self._calibrated_atomic_energy(
            neural_atomic_energy, atomic_numbers, task_index, atomic_energy_offset
        )
        total_energy = sum_nodes_by_graph(atomic_energy, batch, num_systems, dtype=torch.float64)
        graph_offset = self._graph_offset_values(task_index, num_systems)
        if graph_offset is not None:
            total_energy = total_energy + graph_offset
            if batch_ptr is None:
                _, batch_ptr = resolve_batch_ptr(batch, num_systems)
            graph_index = batch
            atoms_per_system = (batch_ptr[1:] - batch_ptr[:-1]).to(torch.float64)
            graph_offset_by_atom = torch.index_select(graph_offset, 0, graph_index)
            atom_count_by_atom = torch.index_select(atoms_per_system, 0, graph_index).clamp_min(1.0)
            per_atom_offset = graph_offset_by_atom / atom_count_by_atom
            atomic_energy = atomic_energy + per_atom_offset
        return atomic_energy, total_energy

    def total_energy(
        self,
        neural_atomic_energy: torch.Tensor,
        atomic_numbers: torch.Tensor,
        batch: torch.Tensor,
        num_systems: int | None = None,
        *,
        batch_ptr: torch.Tensor | None = None,
        task_index: torch.Tensor | None = None,
        atomic_energy_offset: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return system energies without constructing an atomic offset decomposition.

        The no-offset scalar/task scale-only case retains its FP64 pool-then-scale
        fast path. When ``graph_offset`` is present, calibrated atomic energies
        are pooled first and the graph offset is added afterward.

        Atoms must be sorted by system. This is not checked.

        Parameters
        ----------
        neural_atomic_energy : torch.Tensor
            Floating-point neural energies with shape ``(N,)``.
        atomic_numbers : torch.Tensor
            Atomic numbers with shape ``(N,)`` and dtype ``torch.int32``.
        batch : torch.Tensor
            System index for each atom with shape ``(N,)``, sorted ascending.
        num_systems : int or None, optional
            Number of systems to return. Taken from ``batch_ptr`` or, when that
            is also omitted, from ``batch[-1]``, which synchronizes with the
            device.
        batch_ptr : torch.Tensor or None, optional
            Cumulative atom counts with shape ``(num_systems + 1,)``. Computed
            from ``batch`` when omitted.
        task_index : torch.Tensor or None, optional
            Scalar int32 selector for task-dependent calibration layouts.
        atomic_energy_offset : torch.Tensor or None, optional
            Optional atomwise model contribution matching the neural energy's
            shape, dtype, and device.

        Returns
        -------
        torch.Tensor
            Float64 system energies with shape ``(num_systems,)``. Graph offsets
            are added after pooling each system.
        """
        if batch_ptr is not None or num_systems is None:
            num_systems, _ = resolve_batch_ptr(batch, num_systems, batch_ptr)
        if (
            self.graph_offset is None
            and self.bias is None
            and self.reference is None
            and atomic_energy_offset is None
            and self.scale_layout in {"scalar", "task"}
        ):
            self._require_atomic_numbers(atomic_numbers)
            if neural_atomic_energy.ndim != 1 or neural_atomic_energy.shape != atomic_numbers.shape:
                raise ValueError(
                    "neural_atomic_energy must have shape (N,) matching atomic_numbers"
                )
            scale = self._select(self.scale, self.scale_layout, atomic_numbers, task_index)
            return scale.to(dtype=torch.float64) * sum_nodes_by_graph(
                neural_atomic_energy, batch, num_systems, dtype=torch.float64
            )
        atomic_energy = self._calibrated_atomic_energy(
            neural_atomic_energy, atomic_numbers, task_index, atomic_energy_offset
        )
        total_energy = sum_nodes_by_graph(atomic_energy, batch, num_systems, dtype=torch.float64)
        graph_offset = self._graph_offset_values(task_index, num_systems)
        if graph_offset is not None:
            total_energy = total_energy + graph_offset
        return total_energy

    def _apply(self, fn):
        """Move state while preserving calibration precision and parameter identity.

        Parameters
        ----------
        fn : callable
            Device or dtype conversion applied by ``torch.nn.Module`` to stored
            tensors.

        Returns
        -------
        AtomicEnergyHead
            This module after moving its state. Scale and bias remain float32,
            and fixed references and graph offsets remain float64.
        """
        saved_parameters = {
            name: (parameter, parameter.detach().clone())
            for name in ("scale", "bias")
            if (parameter := getattr(self, name, None)) is not None
        }
        saved_gradients = {
            name: parameter.grad.detach().clone()
            for name, (parameter, _) in saved_parameters.items()
            if parameter.grad is not None
        }
        saved_reference = None if self.reference is None else self.reference.detach().clone()
        saved_graph_offset = (
            None if self.graph_offset is None else self.graph_offset.detach().clone()
        )
        super()._apply(fn)
        for name, (parameter, value) in saved_parameters.items():
            converted = getattr(self, name)
            if converted.device.type == "meta":
                # A Parameter cannot accept a meta tensor through ``.data`` when
                # it retains its CPU storage type. Keep the converted Parameter
                # created by ``Module._apply`` and restore the calibrated dtype
                # on its meta storage; meta tensors carry shape, not values.
                converted.data = converted.data.to(dtype=torch.float32)
                if converted.grad is not None:
                    converted.grad.data = converted.grad.data.to(dtype=torch.float32)
                continue
            parameter.data = value.to(device=converted.device, dtype=torch.float32)
            parameter.grad = (
                saved_gradients[name].to(device=converted.device, dtype=torch.float32)
                if name in saved_gradients
                else None
            )
            self._parameters[name] = parameter
        if saved_reference is not None:
            self.reference = saved_reference.to(device=self.reference.device, dtype=torch.float64)
        if saved_graph_offset is not None:
            self.graph_offset = saved_graph_offset.to(
                device=self.graph_offset.device, dtype=torch.float64
            )
        return self
