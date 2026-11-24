# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CUDA adapter for native SevenNet measurements and upstream reference checks."""

from __future__ import annotations

import copy
import time
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import torch

from ._common import (
    _time_cuda,
    capture_training_state,
    efs_result,
    finite_flat,
    restore_training_state,
    runtime_versions,
)
from ._loss import predictor_request, training_loss
from ._outcomes import _CompileFailed, compile_failure_result, is_cuda_oom
from ._workloads import alpha_quartz_neighbor_graph

_TRAINING_OPTIMIZER_KWARGS = {"lr": 1.0e-3, "weight_decay": 0.0}


def open_session(seed_request: dict[str, Any]) -> _SevenNetSession:
    """Load one SevenNet implementation for multiple benchmark points.

    Parameters
    ----------
    seed_request : dict[str, Any]
        Validated request fixing the checkpoint, implementation, execution mode,
        and CUDA device.

    Returns
    -------
    _SevenNetSession
        Loaded model and prepared wrapper reused by task and shape points.
    """
    _validate(seed_request)
    return _SevenNetSession(seed_request)


class _SevenNetSession:
    """Reuse a SevenNet model for native measurements or upstream reference checks.

    Parameters
    ----------
    seed_request : dict[str, Any]
        Validated request fixing model, checkpoint, implementation, execution mode,
        and device. Task and shape are selected per point.

    Attributes
    ----------
    model : torch.nn.Module
        Loaded native or upstream SevenNet model.
    setup : dict[str, float]
        Native model load/conversion and wrapper times, or ``None`` upstream.
    """

    def __init__(self, seed_request: dict[str, Any]) -> None:
        if not torch.cuda.is_available() or not str(seed_request["device"]).startswith("cuda"):
            raise RuntimeError("SevenNet capacity execution requires CUDA")
        if not Path(seed_request["checkpoint_path"]).is_file():
            raise FileNotFoundError("requested SevenNet checkpoint is missing")
        self.seed_request = copy.deepcopy(seed_request)
        self.device = torch.device(seed_request["device"])
        self.closed = False
        self.training_predictor: Any | None = None
        measure = seed_request["implementation"] == "native"
        started = time.perf_counter() if measure else None
        self._load(seed_request)
        load_convert_wall_ms = (
            (time.perf_counter() - started) * 1000 if started is not None else None
        )
        compile_started = time.perf_counter() if measure else None
        self._prepare_wrapper(seed_request)
        self.setup = {
            "load_convert_wall_ms": load_convert_wall_ms,
            "compile_prepare_wall_ms": (
                (time.perf_counter() - compile_started) * 1000
                if compile_started is not None
                else None
            ),
        }
        self.optimizer = None
        self.pristine_model_state = None
        self.pristine_optimizer_state = None
        if seed_request["mode"] == "training":
            self.optimizer = _make_optimizer(self.model, "training")
            if self.optimizer is None:
                raise RuntimeError("SevenNet training session has no trainable parameters")
            self.pristine_model_state, self.pristine_optimizer_state = capture_training_state(
                self.model, self.optimizer
            )

    def _load(self, request: dict[str, Any]) -> None:
        """Load the requested native checkpoint or upstream calculator model.

        Parameters
        ----------
        request : dict[str, Any]
            Session request with implementation, checkpoint path, task, and device.

        Raises
        ------
        RuntimeError
            If upstream cuEquivariance is unavailable for the reference path.
        FileNotFoundError
            If the checkpoint cannot be loaded by the selected implementation.
        """
        if request["implementation"] == "native":
            from nvalchemi_models.models.sevennet import SevenNetModel

            self.model = SevenNetModel.from_checkpoint(
                request["checkpoint_path"], device=self.device
            ).to(dtype=torch.float32)
            self.cutoff = self.model.config.cutoff
            self.upstream_key = None
            self.atom_graph_data = None
            self.upstream_config = None
            return
        from sevenn import _keys as key
        from sevenn.atom_graph_data import AtomGraphData
        from sevenn.calculator import SevenNetCalculator
        from sevenn.checkpoint import SevenNetCheckpoint
        from sevenn.nn.cue_helper import is_cue_available

        if not is_cue_available():
            raise RuntimeError(
                "SevenNet upstream benchmark requires cuEquivariance; "
                "sync its locked upstream environment before running"
            )
        checkpoint = SevenNetCheckpoint(request["checkpoint_path"])
        calculator = SevenNetCalculator(
            request["checkpoint_path"],
            device=self.device,
            modal=_upstream_task(request, checkpoint.config),
            enable_cueq=True,
        )
        self.model = calculator.model.to(device=self.device, dtype=torch.float32)
        _assert_float32_model_tensors(self.model)
        self.cutoff = calculator.cutoff
        self.upstream_key = key
        self.atom_graph_data = AtomGraphData
        self.upstream_config = checkpoint.config

    def _prepare_wrapper(self, seed_request: dict[str, Any]) -> None:
        """Prepare the predictor or compiled callable from the seed point.

        Parameters
        ----------
        seed_request : dict[str, Any]
            Session request defining mode and execution for wrapper construction.

        Raises
        ------
        _CompileFailed
            If the native training runner or compiled model cannot be built.
        """
        _prepare_model(self.model, seed_request["mode"])
        seed = self._point_inputs(seed_request)
        if seed_request["implementation"] == "native":
            if seed_request["mode"] == "training":
                try:
                    self.training_predictor = self.model.make_training_runner(
                        seed, predictor_request(seed_request["mode"])
                    )
                except Exception as error:
                    raise _CompileFailed(str(error)) from error
                self._seed_input = seed
                return
            self.wrapper = self.model.make_predictor(
                seed,
                predictor_request(seed_request["mode"]),
            )
            self._seed_input = seed
        elif seed_request["execution"] == "compiled":
            try:
                self.wrapper = torch.compile(self.model)
            except Exception as error:
                raise _CompileFailed(str(error)) from error
            self._seed_input = seed
        else:
            self.wrapper = self.model
            self._seed_input = seed

    def _point_inputs(self, request: dict[str, Any]) -> Any:
        """Build the per-point graph in native or upstream SevenNet format.

        Parameters
        ----------
        request : dict[str, Any]
            Point request containing atom count, task, and workload definition.

        Returns
        -------
        Any
            Native predictor batch or upstream ``AtomGraphData`` on the session
            device.

        Raises
        ------
        ValueError
            If task metadata or floating-point inputs violate the model contract.
        """
        dtype = (
            torch.float32
            if request["implementation"] == "upstream"
            else next(self.model.parameters()).dtype
        )
        graph = _periodic_graph(request, self.device, dtype, self.cutoff)
        if request["implementation"] == "native":
            return _native_batch(graph, request, self.model)
        if self.atom_graph_data is None or self.upstream_key is None:
            raise RuntimeError("SevenNet upstream session state is unavailable")
        data = _upstream_data(graph, self.atom_graph_data, self.upstream_key).to(self.device)
        task = _upstream_task(request, self.upstream_config)
        if task is not None and self.upstream_key.DATA_MODALITY not in data:
            data[self.upstream_key.DATA_MODALITY] = task
        _assert_float32_floating_inputs(data)
        return data

    def _restore(self) -> None:
        """Restore pristine state outside timing; each timed training call clears gradients."""
        if self.optimizer is not None:
            if self.pristine_model_state is None or self.pristine_optimizer_state is None:
                raise RuntimeError("SevenNet training session has no pristine state")
            restore_training_state(
                self.model,
                self.optimizer,
                self.pristine_model_state,
                self.pristine_optimizer_state,
                copy_model_state=self.seed_request["implementation"] != "native",
            )

    def _call(self, inputs: Any) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        """Evaluate the prepared wrapper and return energy, optional forces/stress.

        Parameters
        ----------
        inputs : Any
            Native predictor batch or upstream graph data.

        Returns
        -------
        tuple[torch.Tensor, torch.Tensor or None, torch.Tensor or None]
            Energy, optional Cartesian forces, and optional stress tensor.
        """
        if self.upstream_key is None:
            if self.seed_request["mode"] == "training":
                if self.training_predictor is None:
                    raise RuntimeError("SevenNet training predictor is unavailable")
                return efs_result(self.training_predictor(inputs))
            return efs_result(self.wrapper(inputs))
        return _upstream_result(self.wrapper, inputs, self.upstream_key)

    def _run_training(
        self, inputs: Any, atom_count: int, *, validate: bool = False
    ) -> tuple[Any, float | None]:
        """Run a full training update with optional validation.

        Clear gradients, evaluate the model and loss, backpropagate, and step
        the optimizer. Validation checks the loss, gradients, and parameter
        changes. Return model outputs and the scalar loss when validating,
        otherwise model outputs and ``None``.
        """
        if self.optimizer is None:
            raise RuntimeError("SevenNet training session has no optimizer")
        parameters = (
            tuple(parameter for parameter in self.model.parameters() if parameter.requires_grad)
            if validate
            else ()
        )
        before = tuple(parameter.detach().clone() for parameter in parameters) if validate else ()
        self.optimizer.zero_grad(set_to_none=True)
        result = self._call(inputs)
        loss = _loss_tensor(result, atom_count)
        value = None
        if validate:
            if not bool(torch.isfinite(loss)):
                raise ValueError("training_loss is missing or non-finite")
            value = float(loss.detach().cpu())
        loss.backward()
        if validate:
            _validate_training_update(parameters, before)
        self.optimizer.step()
        if validate:
            _validate_training_deltas(parameters, before)
        return result, value

    def run_point(
        self, request: dict[str, Any], validation: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        """Validate an upstream reference or validate and measure one native shape.

        Parameters
        ----------
        request : dict[str, Any]
            Complete point request with task and atom count plus fixed session fields.
        validation : dict[str, Any] or None, optional
            Reference/candidate context controlling whether observables are returned.

        Returns
        -------
        dict[str, Any]
            Fixed point response with status, validation outputs, and runtime
            versions. Native points also include timing, memory, and status details.

        Raises
        ------
        RuntimeError
            If the session is closed.
        ValueError
            If a request does not match the session's fixed model or execution fields.
        """
        if self.closed:
            raise RuntimeError("SevenNet session is closed")
        _validate(request)
        if (
            request["implementation"] != self.seed_request["implementation"]
            or request["checkpoint_path"] != self.seed_request["checkpoint_path"]
            or request["execution"] != self.seed_request["execution"]
            or request["mode"] != self.seed_request["mode"]
            or request["device"] != self.seed_request["device"]
            or request.get("variant") != self.seed_request.get("variant")
        ):
            raise ValueError("SevenNet point does not match the open session")
        try:
            _prepare_model(self.model, request["mode"])
            inputs = self._point_inputs(request)
            self._restore()
            device = torch.device(request["device"])
            torch.cuda.synchronize(device)
            measure = request["implementation"] == "native"
            first_started = time.perf_counter() if measure else None
            try:
                if request["mode"] == "training":
                    result, loss_value = self._run_training(
                        inputs, int(request["atom_count"]), validate=True
                    )
                    if loss_value is None:
                        raise RuntimeError("validated SevenNet training loss is missing")
                    validation_outputs = _training_validation_outputs(result, loss_value)
                else:
                    result = self._call(inputs)
                    validation_outputs = (
                        _validation_outputs(request["mode"], result)
                        if validation is None
                        or validation.get("kind") in {"reference", "candidate"}
                        else None
                    )
            except torch.OutOfMemoryError:
                raise
            except Exception as error:
                if is_cuda_oom(error):
                    torch.cuda.empty_cache()
                    return self._failure("OOM", "CUDA out of memory", device=request["device"])
                if request["execution"] == "compiled":
                    return self._failure("COMPILE_FAILED", str(error), device=request["device"])
                raise
            torch.cuda.synchronize(device)
            first_shape_wall_ms = (
                (time.perf_counter() - first_started) * 1000 if first_started is not None else None
            )

            if request["implementation"] == "upstream":
                self._restore()
                return {
                    "status": "PASS",
                    "validation_outputs": validation_outputs,
                    "samples_ms": [],
                    "median_ms": None,
                    "throughput_atoms_per_s": None,
                    "baseline_allocated_bytes": None,
                    "peak_allocated_bytes": None,
                    "incremental_allocated_bytes": None,
                    "versions": runtime_versions(request["device"]),
                    "error": None,
                    "reason": None,
                    "first_shape_wall_ms": None,
                }

            def run() -> None:
                """Execute one timed iteration for the selected benchmark mode."""
                if request["mode"] == "training":
                    self._run_training(inputs, int(request["atom_count"]), validate=False)
                else:
                    self._call(inputs)

            timing = _time_cuda(
                device,
                run,
                self._restore,
                int(request["atom_count"]),
                request["timing"],
            )
            return {
                "status": "PASS",
                "validation_outputs": validation_outputs,
                **timing,
                "versions": runtime_versions(request["device"]),
                "error": None,
                "reason": None,
                "first_shape_wall_ms": first_shape_wall_ms,
            }
        except torch.OutOfMemoryError:
            torch.cuda.empty_cache()
            return self._failure("OOM", "CUDA out of memory", device=request["device"])
        except RuntimeError as error:
            if is_cuda_oom(error):
                torch.cuda.empty_cache()
                return self._failure("OOM", "CUDA out of memory", device=request["device"])
            if self.seed_request["execution"] == "compiled":
                return self._failure("COMPILE_FAILED", str(error), device=request["device"])
            return self._failure("FAIL", str(error), device=request["device"])
        except Exception as error:  # noqa: BLE001
            return self._failure("FAIL", str(error), device=request["device"])

    @staticmethod
    def _failure(status: str, reason: str, *, device: str | None = None) -> dict[str, Any]:
        """Build one failure response using the SevenNet point schema.

        Parameters
        ----------
        status : str
            Outcome status such as ``OOM``, ``COMPILE_FAILED``, or ``FAIL``.
        reason : str
            Human-readable explanation for the outcome.
        device : str or None, optional
            Requested Torch device used for accelerator identity metadata.

        Returns
        -------
        dict[str, Any]
            Response with empty timing/validation fields and failure details.
        """
        response = {
            "status": status,
            "validation_outputs": None,
            "samples_ms": [],
            "median_ms": None,
            "throughput_atoms_per_s": None,
            "baseline_allocated_bytes": None,
            "peak_allocated_bytes": None,
            "incremental_allocated_bytes": None,
            "versions": runtime_versions(device),
            "error": reason,
            "reason": reason,
            "first_shape_wall_ms": None,
        }
        if status == "COMPILE_FAILED":
            response.update(compile_failure_result(_CompileFailed(reason)))
        return response

    def close(self) -> None:
        """Release the retained prediction and training wrappers."""
        self.closed = True
        self.wrapper = None
        self.training_predictor = None
        self._seed_input = None


def _upstream_result(
    forward: Callable[[Any], Any], data: Any, key: Any
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """Run a prebuilt upstream graph without cloning its tensor inputs.

    Upstream SevenNet populates prediction slots on its input data container.
    A shallow container copy isolates those mutable slots between calls while
    preserving every prebuilt tensor (including the neighbor graph) by identity.

    Parameters
    ----------
    forward : Callable[[Any], Any]
        Upstream model or compiled callable.
    data : Any
        Prebuilt upstream graph container.
    key : Any
        SevenNet key namespace defining prediction output names.

    Returns
    -------
    tuple[torch.Tensor, torch.Tensor or None, torch.Tensor or None]
        Flattened total energy, optional forces, and optional tensile-positive
        Toolkit-convention stress matrix.
    """
    output = forward(copy.copy(data))
    stress = output.get(key.PRED_STRESS)
    return (
        output[key.PRED_TOTAL_ENERGY].reshape(-1),
        output.get(key.PRED_FORCE),
        _upstream_stress_matrix(stress) if stress is not None else None,
    )


def _prepare_model(model: torch.nn.Module, mode: str) -> None:
    """Set training mode and parameter trainability for one benchmark mode.

    Parameters
    ----------
    model : torch.nn.Module
        Native or upstream model to prepare.
    mode : str
        ``training`` enables training mode and gradients; other modes use evaluation.
    """
    training = mode == "training"
    model.train(training)
    for parameter in model.parameters():
        parameter.requires_grad_(training)


def _periodic_graph(
    request: dict[str, Any], device: torch.device, dtype: torch.dtype, cutoff: float
) -> SimpleNamespace:
    """Build the analytic full-directed alpha-quartz graph using its pair cutoff."""
    graph = alpha_quartz_neighbor_graph(
        int(request["atom_count"]), cutoff, device=device, dtype=dtype
    )
    workload = graph.geometry
    batch = torch.zeros(workload.atomic_numbers.shape[0], device=device, dtype=torch.int32)
    batch_ptr = torch.tensor(
        [0, workload.atomic_numbers.shape[0]],
        device=device,
        dtype=torch.int32,
    )
    return SimpleNamespace(
        atomic_numbers=workload.atomic_numbers,
        positions=workload.positions,
        cell=workload.cell,
        batch_idx=batch,
        batch_ptr=batch_ptr,
        edge_index=graph.edge_index,
        lattice_shifts=graph.lattice_shifts,
    )


def _native_batch(
    graph: SimpleNamespace, request: dict[str, Any], model: torch.nn.Module
) -> dict[str, torch.Tensor]:
    """Add model task selection to a graph's canonical native input mapping.

    Parameters
    ----------
    graph : types.SimpleNamespace
        Prepared single-graph geometry and neighbor tensors.
    request : dict[str, Any]
        Point request selecting an optional task.
    model : torch.nn.Module
        Native SevenNet model whose config provides task names and device.

    Returns
    -------
    dict[str, torch.Tensor]
        Predictor inputs with canonical COO connectivity, lattice shifts, and
        an optional task index.
    """
    task_index = _native_task_index(request, model)
    inputs = {
        "atomic_numbers": graph.atomic_numbers,
        "positions": graph.positions,
        "edge_index": graph.edge_index,
        "edge_shifts": graph.lattice_shifts,
        "batch_idx": graph.batch_idx,
        "batch_ptr": graph.batch_ptr,
        "cell": graph.cell,
    }
    if task_index is not None:
        inputs["task_index"] = task_index
    return inputs


def _assert_float32_model_tensors(model: torch.nn.Module) -> None:
    """Require every floating parameter and buffer to use float32.

    Parameters
    ----------
    model : torch.nn.Module
        Upstream SevenNet model to inspect.

    Raises
    ------
    ValueError
        If any floating parameter or buffer is not float32.
    """
    if any(
        tensor.is_floating_point() and tensor.dtype != torch.float32
        for tensor in (*model.parameters(), *model.buffers())
    ):
        raise ValueError("upstream SevenNet model tensors must be float32")


def _assert_float32_floating_inputs(data: Any) -> None:
    """Reject floating input tensors that would promote upstream computation.

    Parameters
    ----------
    data : Any
        Upstream graph container whose values expose the input tensors.

    Raises
    ------
    ValueError
        If a floating input tensor is not float32.
    """
    values = data.values() if hasattr(data, "values") else ()
    if any(
        isinstance(value, torch.Tensor)
        and value.is_floating_point()
        and value.dtype != torch.float32
        for value in values
    ):
        raise ValueError("upstream SevenNet floating inputs must be float32")


def _upstream_data(graph: SimpleNamespace, atom_graph_data: Any, key: Any) -> Any:
    """Build the upstream SevenNet atom-graph data container from a shared graph.

    Parameters
    ----------
    graph : types.SimpleNamespace
        Common geometry and directed COO graph tensors.
    atom_graph_data : Any
        Upstream SevenNet graph-container class.
    key : Any
        Upstream field-name namespace.

    Returns
    -------
    Any
        Upstream graph container with positions, atomic numbers, edge vectors and
        lengths, cell shifts, cell, volume, graph counts, and metadata.
        Center/neighbor rows and their image shifts reverse the canonical
        sender/receiver orientation without changing edge-column order.
    """
    atomic_numbers = graph.atomic_numbers.to(dtype=torch.int64)
    sender, receiver = graph.edge_index
    edge_vectors = (
        torch.index_select(graph.positions, 0, receiver)
        - torch.index_select(graph.positions, 0, sender)
        + graph.lattice_shifts.to(dtype=graph.positions.dtype) @ graph.cell[0]
    )
    return atom_graph_data(
        x=atomic_numbers,
        **{
            key.ATOMIC_NUMBERS: atomic_numbers,
            key.POS: graph.positions,
            # Upstream stores center/neighbor rows and center-to-neighbor vectors.
            key.EDGE_IDX: graph.edge_index.flip(0).to(dtype=torch.int64),
            key.EDGE_VEC: -edge_vectors,
            key.EDGE_LENGTH: torch.linalg.vector_norm(edge_vectors, dim=-1),
            key.CELL_SHIFT: -graph.lattice_shifts.to(dtype=graph.positions.dtype),
            key.CELL: graph.cell[0],
            key.CELL_VOLUME: torch.linalg.det(graph.cell[0]),
            key.NUM_ATOMS: torch.tensor(
                graph.atomic_numbers.shape[0],
                device=graph.positions.device,
            ),
            key.BATCH: graph.batch_idx.to(torch.int64),
            key.INFO: {},
        },
    )


def _requested_task(request: dict[str, Any]) -> str | None:
    """Read the optional task name from a benchmark point request.

    Parameters
    ----------
    request : dict[str, Any]
        Point request containing an optional ``task`` field.

    Returns
    -------
    str or None
        Requested modal task name, or ``None`` when no task is selected.

    Raises
    ------
    ValueError
        If a non-null task value is not a string.
    """
    task = request.get("task")
    if task is not None and not isinstance(task, str):
        raise ValueError("SevenNet task must be a string or null")
    return task


def _native_task_index(request: dict[str, Any], model: torch.nn.Module) -> torch.Tensor | None:
    """Resolve a task name to the native checkpoint's scalar task index.

    Parameters
    ----------
    request : dict[str, Any]
        Point request with an optional task name.
    model : torch.nn.Module
        Native SevenNet model providing task names and parameter device.

    Returns
    -------
    torch.Tensor or None
        Scalar int32 task index on the model device, or ``None`` for a single-task
        model.

    Raises
    ------
    ValueError
        If a task is supplied for a single-task model or is absent from its task table.
    """
    task_names = tuple(getattr(model.config, "task_names", ()))
    if not task_names:
        if _requested_task(request) is not None:
            raise ValueError("single-task SevenNet checkpoint rejects task")
        return None
    task = _requested_task(request) or task_names[0]
    if task not in task_names:
        raise ValueError(f"unknown SevenNet task: {task}")
    return torch.tensor(
        task_names.index(task),
        device=next(model.parameters()).device,
        dtype=torch.int32,
    )


def _upstream_task(request: dict[str, Any], config: dict[str, Any]) -> str | None:
    """Resolve an optional task name against the upstream modal map.

    Parameters
    ----------
    request : dict[str, Any]
        Point request with an optional task name.
    config : dict[str, Any]
        Upstream SevenNet config containing ``_modal_map``.

    Returns
    -------
    str or None
        Requested modality, first checkpoint-defined modality, or ``None`` for a
        single-task checkpoint.

    Raises
    ------
    ValueError
        If the modal map is malformed or the task is not defined.
    """
    modal_map = config.get("_modal_map", {})
    if not modal_map:
        if _requested_task(request) is not None:
            raise ValueError("single-task SevenNet checkpoint rejects task")
        return None
    if not isinstance(modal_map, dict) or any(not isinstance(name, str) for name in modal_map):
        raise ValueError("upstream SevenNet checkpoint has an invalid modal map")
    task = _requested_task(request) or min(modal_map, key=modal_map.__getitem__)
    if task not in modal_map:
        raise ValueError(f"unknown SevenNet task: {task}")
    return task


def _upstream_stress_matrix(stress: torch.Tensor) -> torch.Tensor:
    """Convert compressive-positive Voigt stress to tensile-positive matrix form.

    Parameters
    ----------
    stress : torch.Tensor
        Voigt tensor with final-axis order ``xx, yy, zz, xy, yz, zx``.

    Returns
    -------
    torch.Tensor
        Negated symmetric stress matrix with shape ``(..., 3, 3)``.

    Raises
    ------
    ValueError
        If the final axis does not contain six Voigt components.
    """
    if stress.shape[-1] != 6:
        raise ValueError("upstream SevenNet stress must have six Voigt components")
    xx, yy, zz, xy, yz, zx = stress.unbind(dim=-1)
    return -torch.stack(
        (
            torch.stack((xx, xy, zx), dim=-1),
            torch.stack((xy, yy, yz), dim=-1),
            torch.stack((zx, yz, zz), dim=-1),
        ),
        dim=-2,
    )


def _validation_outputs(
    mode: str,
    result: tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None],
) -> dict[str, Any]:
    """Serialize finite observables selected by the capacity mode.

    Parameters
    ----------
    mode : str
        Mode selecting energy, forces, and stress.
    result : tuple[torch.Tensor, torch.Tensor or None, torch.Tensor or None]
        Model energy and optional derivative tensors.
    Returns
    -------
    dict[str, Any]
        Flattened observable values selected by the inference mode.

    Raises
    ------
    ValueError
        If a requested derivative is absent or any requested output is empty or
        non-finite.
    """
    energy, forces, stress = result
    outputs = {"energy": finite_flat(energy, "energy")}
    if mode in {"EF", "EFS", "training"}:
        if forces is None:
            raise ValueError("forces are missing")
        outputs["forces"] = finite_flat(forces, "forces")
    if mode in {"EFS", "training"}:
        if stress is None:
            raise ValueError("stress is missing")
        outputs["stress"] = finite_flat(stress, "stress")
    return outputs


def _training_validation_outputs(
    result: tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None],
    loss_value: float,
) -> dict[str, Any]:
    """Attach a validated training loss to serialized model observables.

    Parameters
    ----------
    result : tuple[torch.Tensor, torch.Tensor or None, torch.Tensor or None]
        Energy, forces, and stress produced by the training model call.
    loss_value : float
        Finite scalar loss measured during the validated update.

    Returns
    -------
    dict[str, Any]
        Training-mode output mapping with finite flattened observables and loss.
    """
    outputs = _validation_outputs("EFS", result)
    outputs["training_loss"] = loss_value
    return outputs


def _validate_training_update(
    parameters: tuple[torch.nn.Parameter, ...], before: tuple[torch.Tensor, ...]
) -> None:
    """Validate gradients and parameter snapshot before the optimizer step.

    Parameters
    ----------
    parameters : tuple[torch.nn.Parameter, ...]
        Trainable parameters with gradients from the validation loss.
    before : tuple[torch.Tensor, ...]
        Parameter snapshots taken before the validation update.

    Raises
    ------
    ValueError
        If parameter state is empty or inconsistent, or a gradient is missing or
        non-finite.
    """
    if not parameters:
        raise ValueError("training validation has no trainable parameters")
    if len(parameters) != len(before):
        raise ValueError("training validation has an invalid parameter snapshot")
    for parameter in parameters:
        gradient = parameter.grad
        if gradient is None:
            raise ValueError("training validation has a missing parameter gradient")
        if not bool(torch.isfinite(gradient).all()):
            raise ValueError("training validation has a non-finite parameter gradient")


def _validate_training_deltas(
    parameters: tuple[torch.nn.Parameter, ...], before: tuple[torch.Tensor, ...]
) -> None:
    """Validate finite parameter changes after an optimizer step.

    Parameters
    ----------
    parameters : tuple[torch.nn.Parameter, ...]
        Updated trainable parameters.
    before : tuple[torch.Tensor, ...]
        Matching pre-step parameter snapshots.

    Raises
    ------
    ValueError
        If finite parameter entries become invalid, deltas are non-finite, or every
        finite parameter delta is zero.
    """
    has_nonzero_delta = False
    for parameter, original in zip(parameters, before, strict=True):
        updated = parameter.detach()
        finite_before = torch.isfinite(original)
        finite_after = torch.isfinite(updated)
        if bool((finite_before & ~finite_after).any()):
            raise ValueError("training validation has a non-finite parameter delta")
        eligible = finite_before & finite_after
        if bool(eligible.any()):
            delta = updated[eligible] - original[eligible]
            if not bool(torch.isfinite(delta).all()):
                raise ValueError("training validation has a non-finite parameter delta")
            has_nonzero_delta = has_nonzero_delta or bool(torch.count_nonzero(delta))
    if not has_nonzero_delta:
        raise ValueError("training validation parameter deltas are all zero")


def _loss_tensor(
    result: tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None], atom_count: int
) -> torch.Tensor:
    """Compute the differentiable float32 training objective.

    Parameters
    ----------
    result : tuple[torch.Tensor, torch.Tensor or None, torch.Tensor or None]
        Model energy and optional force/stress outputs.
    atom_count : int
        Number of atoms used to normalize energy.

    Returns
    -------
    torch.Tensor
        Scalar float32 loss with gradients retained.
    """
    # Upstream's final energy reduction may be float64, but benchmark training
    # must not propagate float64 loss, gradients, or optimizer state.
    energy, forces, stress = result
    return training_loss(
        energy.to(dtype=torch.float32),
        forces.to(dtype=torch.float32) if forces is not None else None,
        stress.to(dtype=torch.float32) if stress is not None else None,
        atom_count=atom_count,
        mode="training",
    )


def _make_optimizer(model: torch.nn.Module, mode: str) -> torch.optim.Optimizer | None:
    """Create the fixed AdamW optimizer used by SevenNet training benchmarks.

    Parameters
    ----------
    model : torch.nn.Module
        Native or upstream model whose parameters are optimized.
    mode : str
        Benchmark mode; only ``training`` creates an optimizer.

    Returns
    -------
    torch.optim.Optimizer or None
        AdamW with the fixed benchmark settings, or ``None`` for inference modes.
    """
    if mode != "training":
        return None
    return torch.optim.AdamW(model.parameters(), **_TRAINING_OPTIMIZER_KWARGS)


def _validate(request: dict[str, Any]) -> None:
    """Validate SevenNet family, precision, implementation, execution, and mode.

    Parameters
    ----------
    request : dict[str, Any]
        Capacity request mapping containing family, precision, implementation,
        execution, and mode.

    Raises
    ------
    ValueError
        If a field is unsupported or upstream training requests compilation.
    """
    if request["family"] != "sevennet":
        raise ValueError("SevenNet adapter requires family 'sevennet'")
    if request["implementation"] not in {"upstream", "native"}:
        raise ValueError("SevenNet adapter implementation is invalid")
    if request.get("precision") != "float32":
        raise ValueError("SevenNet capacity requires float32 precision")
    if request["execution"] not in {"eager", "compiled"}:
        raise ValueError("SevenNet adapter execution is invalid")
    if request["mode"] not in {"E", "EF", "EFS", "training"}:
        raise ValueError("SevenNet adapter mode is invalid")
    if (
        request["implementation"] == "upstream"
        and request["mode"] == "training"
        and request["execution"] != "eager"
    ):
        raise ValueError("upstream SevenNet training execution must be eager")
