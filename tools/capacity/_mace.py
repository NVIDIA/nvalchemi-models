# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CUDA adapter for native MACE measurements and upstream reference checks."""

from __future__ import annotations

import importlib.metadata
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, cast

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


def open_session(seed_request: dict[str, Any]) -> MaceSession:
    """Open one persistent MACE session seeded by its 576-atom request.

    Parameters
    ----------
    seed_request : dict[str, Any]
        Benchmark request fixing model, implementation, mode, device, and checkpoint.

    Returns
    -------
    MaceSession
        Loaded model and reusable execution wrapper for subsequent benchmark points.

    Raises
    ------
    RuntimeError
        If the requested benchmark device is not available CUDA.
    FileNotFoundError
        If the requested MACE checkpoint is missing.
    """
    _validate(seed_request)
    if not torch.cuda.is_available() or not str(seed_request["device"]).startswith("cuda"):
        raise RuntimeError("MACE capacity execution requires CUDA")
    if not Path(seed_request["checkpoint_path"]).is_file():
        raise FileNotFoundError("requested MACE checkpoint is missing")
    return MaceSession(seed_request)


class MaceSession:
    """Reuse one MACE implementation for native measurements or upstream checks.

    Parameters
    ----------
    seed_request : dict[str, Any]
        Validated request fixing the model, checkpoint, implementation, mode, and
        device for this session.

    Attributes
    ----------
    model : torch.nn.Module
        Loaded native or upstream model used by every point.
    setup : dict[str, float]
        Native conversion and execution preparation durations, when measured.
    """

    def __init__(self, seed_request: dict[str, Any]) -> None:
        self.seed_request = dict(seed_request)
        self.device = torch.device(seed_request["device"])
        self.model: torch.nn.Module
        self.predictor: Any | None = None
        self._optimized_execution: Any | None = None
        self.compiled: Any | None = None
        self.training_predictor: Any | None = None
        self.elements: tuple[int, ...]
        self.cutoff: float
        self.optimizer: torch.optim.AdamW | None = None
        self._compatibility_context: Any | None = None
        self._closed = False
        self.setup: dict[str, float] = {}
        self._setup()

    def _setup(self) -> None:
        measure = self.seed_request["implementation"] == "native"
        started = time.perf_counter() if measure else None
        if self.seed_request["implementation"] == "native":
            from nvalchemi_models.models.mace import MACEModel

            self.model = MACEModel.from_checkpoint(
                self.seed_request["checkpoint_path"], device=self.device
            ).to(dtype=torch.float32)
            self.elements = tuple(self.model.config.atomic_numbers)
            self.cutoff = float(self.model.config.cutoff)
        else:
            model = _load_upstream_model(Path(self.seed_request["checkpoint_path"])).to(
                dtype=torch.float32
            )
            self.model = (
                _convert_upstream_cueq(model, self.device)
                if _uses_upstream_cueq(self.seed_request)
                else model.to(self.device)
            )
            _assert_float32_parameters(self.model)
            self.elements = tuple(
                int(value) for value in self.model.atomic_numbers.detach().cpu().tolist()
            )
            self.cutoff = _upstream_cutoff(self.model)
        if started is not None:
            self.setup["load_convert_wall_ms"] = (time.perf_counter() - started) * 1000

        started = time.perf_counter() if measure else None
        seed_batch = self._build_batch(self.seed_request)
        self._prepare_execution(seed_batch)
        if started is not None:
            self.setup["compile_prepare_wall_ms"] = (time.perf_counter() - started) * 1000
        if self.seed_request["mode"] == "training":
            self.optimizer = _adamw(self.model)
            self.model_state, self.optimizer_state = capture_training_state(
                self.model, self.optimizer
            )
        else:
            self.model_state = None
            self.optimizer_state = None

    def _prepare_execution(self, seed_batch: dict[str, torch.Tensor | int]) -> None:
        """Prepare the native or upstream execution for subsequent points.

        Parameters
        ----------
        seed_batch : dict[str, torch.Tensor or int]
            Prepared 576-atom batch used to specialize compiled execution.

        Raises
        ------
        _CompileFailed
            If construction of a native training runner or compiled upstream model
            fails.
        """
        mode = self.seed_request["mode"]
        if self.seed_request["implementation"] == "native":
            self.model.train(mode == "training")
            for parameter in self.model.parameters():
                parameter.requires_grad_(mode == "training")
            if mode == "training":
                try:
                    self.training_predictor = self.model.make_training_runner(
                        seed_batch, predictor_request(mode)
                    )
                except Exception as error:
                    raise _CompileFailed(str(error)) from error
                return
            if self.seed_request.get("variant") == "fastf32":
                from nvalchemi_models.execution import prepare_execution

                self._optimized_execution = prepare_execution(
                    self.model, mode="optimized", state="specialized"
                )
                return
            self.predictor = self.model.make_predictor(
                seed_batch,
                predictor_request(mode),
            )
            return
        self.model.train(mode == "training")
        if self.seed_request["execution"] != "compiled":
            return
        self.model.eval()
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)
        # Pinned mace-torch==0.3.16 with e3nn==0.4.4 raises
        # ``NotImplementedError`` from ``Irrep.__len__`` while Dynamo builds a
        # sequence-length guard for the converted cuEq model.  The unpatched
        # 576-atom upstream EFS qualification reproduces that failure.  Scope
        # the narrow compatibility shim to this worker and restore the class on
        # close; it is not part of the runtime package or public API.
        compatibility = _e3nn_irrep_len_compatibility()
        compatibility.__enter__()
        self._compatibility_context = compatibility
        try:
            self.compiled = torch.compile(self.model)
        except Exception as error:
            compatibility.__exit__(None, None, None)
            self._compatibility_context = None
            raise _CompileFailed(str(error)) from error

    def _bind_optimized_predictor(self, batch: dict[str, torch.Tensor | int]) -> None:
        """Bind a fresh predictor outside timing; system sizes are not interchangeable."""
        from nvalchemi_models.runners import make_predictor

        if self._optimized_execution is None:
            raise RuntimeError("MACE optimized execution was not prepared")
        self.predictor = make_predictor(
            self._optimized_execution,
            batch,
            predictor_request(self.seed_request["mode"]),
            compile_derivatives=True,
        )
        selected = self.predictor.report.selected_implementations
        if not any("fastf32" in implementation.lower() for implementation in selected):
            raise RuntimeError("MACE capacity did not select FastF32")

    def _build_batch(self, request: dict[str, Any]) -> dict[str, torch.Tensor | int]:
        """Materialize this point's geometry and directed neighbor batch.

        Parameters
        ----------
        request : dict[str, Any]
            Benchmark point request containing atom count and workload definition.

        Returns
        -------
        dict[str, torch.Tensor or int]
            Native-format tensors for atoms, positions, cells, batches, neighbors,
            and integer periodic shifts.
        """
        return _batch(request, self.device, self.elements, torch.float32, cutoff=self.cutoff)

    def _prepare_point_input(self, batch: dict[str, torch.Tensor | int]) -> Any:
        """Convert a native batch to upstream graph inputs when required.

        Parameters
        ----------
        batch : dict[str, torch.Tensor or int]
            Prepared native-format batch for one benchmark point.

        Returns
        -------
        Any
            Upstream MACE input mapping or the original native batch.

        Raises
        ------
        ValueError
            If an upstream floating input does not satisfy the float32 contract.
        """
        if self.seed_request["implementation"] == "upstream":
            prepared = _upstream_batch(batch, self.elements)
            _assert_float32_inputs(prepared)
            return prepared
        return batch

    def _call(
        self, point_input: Any
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        """Evaluate the selected model and return energy, optional forces/stress.

        Parameters
        ----------
        point_input : Any
            Prepared native batch or upstream MACE input mapping.

        Returns
        -------
        tuple[torch.Tensor, torch.Tensor or None, torch.Tensor or None]
            Energy, optional Cartesian forces, and optional stress tensor.
        """
        mode = self.seed_request["mode"]
        if self.seed_request["implementation"] == "native":
            if mode == "training":
                if self.training_predictor is None:
                    raise RuntimeError("MACE training predictor is unavailable")
                return efs_result(self.training_predictor(point_input))
            if self.predictor is None:
                raise RuntimeError("MACE predictor is unavailable")
            return efs_result(self.predictor(point_input))
        if self.compiled is not None:
            return _compiled_upstream_call(self.compiled, point_input, mode=mode)
        output = self.model(
            _upstream_call_input(point_input, derivatives=mode != "E"),
            training=mode == "training",
            compute_force=mode != "E",
            compute_stress=mode in {"EFS", "training"},
        )
        return output["energy"], output.get("forces"), output.get("stress")

    def _restore(self) -> None:
        """Restore pristine model and optimizer state; timed training clears gradients itself."""
        if self.optimizer is None:
            return
        if self.model_state is None or self.optimizer_state is None:
            raise RuntimeError("MACE training session has no pristine state")
        restore_training_state(
            self.model,
            self.optimizer,
            self.model_state,
            self.optimizer_state,
            copy_model_state=self.seed_request["implementation"] != "native",
        )

    def _validation(self, point_input: Any, atom_count: int) -> dict[str, Any]:
        """Collect prediction outputs or perform the validation training update.

        Parameters
        ----------
        point_input : Any
            Prepared input accepted by the selected model wrapper.
        atom_count : int
            Number of atoms used by the training-loss normalization.

        Returns
        -------
        dict[str, Any]
            Finite energy/force/stress observables and, in training mode, loss.
        """
        if self.seed_request["mode"] == "training":
            if self.optimizer is None:
                raise RuntimeError("MACE training session has no optimizer")
            return _training_validation(
                lambda: self._call(point_input), self.model, atom_count, optimizer=self.optimizer
            )
        return _outputs(self._call(point_input), self.seed_request["mode"], atom_count)

    def run_point(
        self, request: dict[str, Any], validation: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        """Validate an upstream reference or validate and time one native shape.

        Parameters
        ----------
        request : dict[str, Any]
            Complete point request; session-defining fields must match the seed.
        validation : dict[str, Any] or None, optional
            Reference/candidate context controlling whether observables are returned.

        Returns
        -------
        dict[str, Any]
            Fixed point response with status, validation outputs, and runtime
            versions. Native points also include timing, memory, and failure data.

        Raises
        ------
        RuntimeError
            If the session has already been closed.
        """
        if self._closed:
            raise RuntimeError("MACE session is closed")
        try:
            _validate(request)
            for name in ("implementation", "execution", "mode", "checkpoint_path", "device"):
                if request[name] != self.seed_request[name]:
                    raise ValueError(f"MACE session point changes {name}")
            if request.get("variant") != self.seed_request.get("variant"):
                raise ValueError("MACE session point changes variant")
            fastf32 = self.seed_request.get("variant") == "fastf32"
            if fastf32:
                # Release the prior point's GPU buffers before allocating the next batch.
                self.predictor = None
            batch = self._build_batch(request)
            if fastf32:
                self._bind_optimized_predictor(batch)
            point_input = self._prepare_point_input(batch)
            self._restore()
            device = torch.device(request["device"])
            torch.cuda.synchronize(device)
            measure = request["implementation"] == "native"
            started = time.perf_counter() if measure else None
            needs_outputs = validation is None or validation.get("kind") in {
                "reference",
                "candidate",
            }
            if self.compiled is not None:
                try:
                    if self.seed_request["mode"] == "training" or needs_outputs:
                        validation_outputs = self._validation(
                            point_input, int(request["atom_count"])
                        )
                    else:
                        self._call(point_input)
                        validation_outputs = None
                except torch.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    return _session_failure(
                        "OOM", "CUDA out of memory", device=self.seed_request.get("device")
                    )
                except RuntimeError as error:
                    if is_cuda_oom(error):
                        torch.cuda.empty_cache()
                        return _session_failure(
                            "OOM", "CUDA out of memory", device=self.seed_request.get("device")
                        )
                    return _session_failure(
                        "COMPILE_FAILED", str(error), device=self.seed_request.get("device")
                    )
            else:
                if self.seed_request["mode"] == "training" or needs_outputs:
                    validation_outputs = self._validation(point_input, int(request["atom_count"]))
                else:
                    self._call(point_input)
                    validation_outputs = None
            torch.cuda.synchronize(device)
            first_shape_wall_ms = (
                (time.perf_counter() - started) * 1000 if started is not None else None
            )
            self._restore()
            if request["implementation"] == "upstream":
                return {
                    "status": "PASS",
                    "validation_outputs": validation_outputs,
                    "samples_ms": [],
                    "median_ms": None,
                    "throughput_atoms_per_s": None,
                    "baseline_allocated_bytes": None,
                    "peak_allocated_bytes": None,
                    "incremental_allocated_bytes": None,
                    "versions": _versions(request["device"]),
                    "error": None,
                    "reason": None,
                    "first_shape_wall_ms": None,
                }
            timing = self._session_timing(request, point_input)
            self._restore()
            return {
                "status": "PASS",
                "validation_outputs": validation_outputs,
                **timing,
                "versions": _versions(request["device"]),
                "error": None,
                "reason": None,
                "first_shape_wall_ms": first_shape_wall_ms,
            }
        except torch.OutOfMemoryError:
            torch.cuda.empty_cache()
            return _session_failure(
                "OOM", "CUDA out of memory", device=self.seed_request.get("device")
            )
        except RuntimeError as error:
            if is_cuda_oom(error):
                torch.cuda.empty_cache()
                return _session_failure(
                    "OOM", "CUDA out of memory", device=self.seed_request.get("device")
                )
            if self.seed_request["execution"] == "compiled":
                return _session_failure(
                    "COMPILE_FAILED", str(error), device=self.seed_request.get("device")
                )
            return _session_failure("FAIL", str(error), device=self.seed_request.get("device"))
        except Exception as error:  # noqa: BLE001
            return _session_failure("FAIL", str(error), device=self.seed_request.get("device"))

    def _session_timing(self, request: dict[str, Any], point_input: Any) -> dict[str, Any]:
        """Measure this point on its requested CUDA stream using the shared timer."""

        def run() -> None:
            if self.seed_request["mode"] == "training":
                if self.optimizer is None:
                    raise RuntimeError("MACE training session has no optimizer")
                self.optimizer.zero_grad(set_to_none=True)
                energy, forces, stress = self._call(point_input)
                loss = training_loss(
                    *_training_tensors_float32((energy, forces, stress)),
                    atom_count=int(request["atom_count"]),
                    mode="training",
                )
                loss.backward()
                self.optimizer.step()
            else:
                self._call(point_input)

        return _time_cuda(
            torch.device(request["device"]),
            run,
            self._restore,
            int(request["atom_count"]),
            request["timing"],
        )

    def close(self) -> None:
        """Release retained wrappers and restore any scoped e3nn compatibility shim."""
        self._closed = True
        self.predictor = None
        self._optimized_execution = None
        self.compiled = None
        self.training_predictor = None
        if self._compatibility_context is not None:
            self._compatibility_context.__exit__(None, None, None)
            self._compatibility_context = None


def _session_failure(status: str, reason: str, *, device: str | None = None) -> dict[str, Any]:
    """Build the fixed result schema for a failed MACE point.

    Parameters
    ----------
    status : str
        Failure status such as ``OOM``, ``COMPILE_FAILED``, or ``FAIL``.
    reason : str
        Human-readable failure description.
    device : str or None, optional
        Requested Torch device used for accelerator identity metadata.

    Returns
    -------
    dict[str, Any]
        Point response with empty measurement fields and the supplied failure data.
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
        "versions": _versions(device),
        "error": reason if status == "FAIL" else None,
        "reason": reason,
        "first_shape_wall_ms": None,
    }
    if status == "COMPILE_FAILED":
        response.update(compile_failure_result(_CompileFailed(reason)))
    return response


def _uses_upstream_cueq(request: dict[str, Any]) -> bool:
    """Identify requests that require the upstream cuEquivariance path.

    Parameters
    ----------
    request : dict[str, Any]
        Capacity request with execution and optional variant fields.

    Returns
    -------
    bool
        Whether execution is compiled or the variant name contains ``cueq``.
    """
    variant = str(request.get("variant", "")).lower()
    return request["execution"] == "compiled" or "cueq" in variant


def _convert_upstream_cueq(model: torch.nn.Module, device: torch.device) -> torch.nn.Module:
    """Convert through MACE's public cuEq API with CUDA fusion enabled.

    Parameters
    ----------
    model : torch.nn.Module
        Upstream MACE model to convert.
    device : torch.device
        Requested CUDA device for conversion and execution.

    Returns
    -------
    torch.nn.Module
        Converted float32 module with verified device placement and cuEq behavior.

    Raises
    ------
    ValueError
        If conversion returns a non-module or does not expose a supported cuEq path.
    """
    from mace.cli.convert_e3nn_cueq import run

    requested_index = device.index if device.index is not None else torch.cuda.current_device()
    with torch.cuda.device(requested_index):
        converted = run(model, device="cuda", return_model=True)
    if not isinstance(converted, torch.nn.Module):
        raise ValueError("MACE cuEq converter did not return a torch module")
    # cuEquivariance builds some graph constants in float64 even when the
    # source model is float32.  Normalize the converted module explicitly so
    # the benchmarked tensor-product body stays float32.
    converted = converted.to(device=device, dtype=torch.float32)
    _assert_model_device(converted, device)
    _assert_float32_parameters(converted)
    _cueq_configuration(converted)
    return converted


def _cueq_configuration(model: torch.nn.Module) -> Any | None:
    """Verify cuEq conversion using retained config or concrete module types.

    Parameters
    ----------
    model : torch.nn.Module
        Converted MACE model to inspect.

    Returns
    -------
    Any or None
        Retained cuEq config when present, or ``None`` when concrete installed
        cuEquivariance modules provide the observable conversion evidence.

    Raises
    ------
    ValueError
        If the model exposes incompatible cuEq settings or no cuEq evidence.
    """
    candidates = [
        getattr(model, "cueq_config", None),
        getattr(getattr(model, "config", None), "cueq_config", None),
    ]
    for candidate in candidates:
        if candidate is not None:
            expected = {
                "enabled": True,
                "optimize_all": True,
                "conv_fusion": True,
            }
            for name, value in expected.items():
                if getattr(candidate, name, None) is not value:
                    raise ValueError(f"converted MACE cuEq config requires {name}={value}")
            return candidate
    # MACE 0.3.16 consumes ``cueq_config`` during construction but does not
    # retain it on the returned model.  In that release the installed public
    # cuEquivariance modules are the observable conversion contract.
    if any(
        type(module).__module__.startswith("cuequivariance_torch.") for module in model.modules()
    ):
        return None
    raise ValueError("converted MACE model does not expose cuEq configuration")


def _assert_model_device(model: torch.nn.Module, device: torch.device) -> None:
    """Require the converted MACE model's first parameter on the requested device.

    Parameters
    ----------
    model : torch.nn.Module
        Converted MACE model to inspect.
    device : torch.device
        Required CUDA device.

    Raises
    ------
    ValueError
        If the model has no parameters or its first parameter is on another device.
    """
    parameter = next(model.parameters(), None)
    if parameter is None or parameter.device != device:
        raise ValueError("converted MACE model is not on the requested CUDA device")


def _assert_float32_parameters(model: torch.nn.Module) -> None:
    """Require all floating MACE parameters and buffers to be float32.

    Parameters
    ----------
    model : torch.nn.Module
        Model whose parameters and buffers are checked.

    Raises
    ------
    ValueError
        If any floating model tensor uses a dtype other than float32.
    """
    floating = (*model.parameters(), *model.buffers())
    if any(value.is_floating_point() and value.dtype != torch.float32 for value in floating):
        raise ValueError("MACE benchmark requires float32 model tensors")


def _assert_float32_inputs(batch: dict[str, torch.Tensor]) -> None:
    """Require all floating MACE batch tensors to be float32.

    Parameters
    ----------
    batch : dict[str, torch.Tensor]
        Prepared model input mapping.

    Raises
    ------
    ValueError
        If a floating tensor uses a dtype other than float32.
    """
    if any(value.is_floating_point() and value.dtype != torch.float32 for value in batch.values()):
        raise ValueError("MACE benchmark requires float32 floating inputs")


def _upstream_call_input(
    prepared: dict[str, torch.Tensor], *, derivatives: bool
) -> dict[str, torch.Tensor]:
    """Create MACE's per-call mapping without copying prepared tensor storage.

    Parameters
    ----------
    prepared : dict[str, torch.Tensor]
        Upstream graph inputs prepared before timing.
    derivatives : bool
        Whether positions must be a new gradient-enabled leaf.

    Returns
    -------
    dict[str, torch.Tensor]
        New input dictionary that shares prepared values except for derivative
        positions, which are detached and marked for gradients.
    """
    data = dict(prepared)
    if derivatives:
        # MACE skips its internal ``requires_grad_`` while Dynamo is tracing.
        # A detached leaf preserves the caller's storage without cloning it and
        # gives force/stress autograd the boundary it expects.
        data["positions"] = prepared["positions"].detach().requires_grad_(True)
    return data


def _compiled_upstream_inference(
    compiled_model: Any,
    prepared: dict[str, torch.Tensor],
    *,
    mode: str,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """Run compiled energy and form requested derivatives outside the compiled model.

    Parameters
    ----------
    compiled_model : Any
        Compiled upstream MACE model.
    prepared : dict[str, torch.Tensor]
        Prepared upstream graph inputs, including lattice shifts and cell.
    mode : str
        Capacity mode selecting energy, forces, and stress.

    Returns
    -------
    tuple[torch.Tensor, torch.Tensor or None, torch.Tensor or None]
        Energy, optional Cartesian forces with shape ``(N, 3)``, and optional
        stress with shape ``(B, 3, 3)``.
    """
    compute_forces = mode in {"EF", "EFS"}
    compute_stress = mode == "EFS"
    data = dict(prepared)
    positions = prepared["positions"]
    position_leaf = positions.detach().requires_grad_(compute_forces or compute_stress)
    strain_leaf: torch.Tensor | None = None
    if compute_stress:
        cell = prepared["cell"]
        batch = prepared["batch"]
        edge_index = prepared["edge_index"]
        unit_shifts = prepared["unit_shifts"]
        strain_leaf = torch.zeros(
            (cell.shape[0], 3, 3),
            dtype=positions.dtype,
            device=positions.device,
            requires_grad=True,
        )
        deformation = torch.eye(3, dtype=positions.dtype, device=positions.device) + 0.5 * (
            strain_leaf + strain_leaf.mT
        )
        data["positions"] = torch.einsum(
            "ni,nij->nj", position_leaf, torch.index_select(deformation, 0, batch)
        )
        deformed_cell = torch.einsum("bij,bjk->bik", cell, deformation)
        edge_batch = torch.index_select(batch, 0, edge_index[0])
        data["shifts"] = torch.einsum(
            "ei,eij->ej",
            unit_shifts,
            torch.index_select(deformed_cell, 0, edge_batch),
        )
    else:
        data["positions"] = position_leaf

    output = compiled_model(
        data,
        training=False,
        compute_force=False,
        compute_stress=False,
    )
    energy = output["energy"]
    if not compute_forces and not compute_stress:
        return energy, None, None

    derivative_inputs: list[torch.Tensor] = [position_leaf]
    if strain_leaf is not None:
        derivative_inputs.append(strain_leaf)
    derivatives = torch.autograd.grad(
        energy.sum(), derivative_inputs, create_graph=False, allow_unused=False
    )
    forces = -derivatives[0]
    stress = None
    if strain_leaf is not None:
        volume = torch.linalg.det(prepared["cell"]).abs().view(-1, 1, 1)
        stress = derivatives[1] / volume
    return energy, forces, stress


def _compiled_upstream_call(
    compiled_model: Any,
    prepared: dict[str, torch.Tensor],
    *,
    mode: str,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """Dispatch compiled MACE inference to the validated derivative boundary.

    Parameters
    ----------
    compiled_model : Any
        Compiled upstream MACE model.
    prepared : dict[str, torch.Tensor]
        Prepared graph inputs reused by the compiled call.
    mode : str
        Capacity mode selecting whether force or stress derivatives are required.

    Returns
    -------
    tuple[torch.Tensor, torch.Tensor or None, torch.Tensor or None]
        Energy, optional Cartesian forces, and optional stress.
    """
    if mode == "EFS":
        # Full upstream compiled stress loses its internal displacement gradient.
        return _compiled_upstream_inference(compiled_model, prepared, mode=mode)
    output = compiled_model(
        _upstream_call_input(prepared, derivatives=mode == "EF"),
        training=False,
        # CUDA parity confirms the upstream nested position derivative is correct for EF.
        compute_force=mode == "EF",
        compute_stress=False,
    )
    return output["energy"], output.get("forces"), output.get("stress")


@contextmanager
def _e3nn_irrep_len_compatibility() -> Any:
    """Let Dynamo query the pinned e3nn ``Irrep`` dimension during compilation.

    The benchmark worker restores the original class attribute when its
    compiled upstream model is released.

    Yields
    ------
    None
        Control while the temporary ``Irrep.__len__`` compatibility method is
        installed.
    """
    from e3nn.o3 import Irrep

    original = getattr(Irrep, "__len__", None)
    Irrep.__len__ = lambda irrep: irrep.dim  # type: ignore[attr-defined]
    try:
        yield
    finally:
        if original is None:
            delattr(Irrep, "__len__")
        else:
            Irrep.__len__ = original  # type: ignore[method-assign]


def _load_upstream_model(checkpoint: Path) -> torch.nn.Module:
    """Load a trusted upstream MACE pickle without native converter imports.

    Parameters
    ----------
    checkpoint : pathlib.Path
        Trusted local upstream MACE pickle.

    Returns
    -------
    torch.nn.Module
        Loaded upstream model, unwrapping the optional ``model`` attribute.

    Raises
    ------
    ValueError
        If the checkpoint does not contain a PyTorch module.
    """
    model = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if hasattr(model, "model"):
        model = model.model
    if not isinstance(model, torch.nn.Module):
        raise ValueError("upstream MACE checkpoint does not contain a torch module")
    return model


def _batch(
    request: dict[str, Any],
    device: torch.device,
    elements: tuple[int, ...],
    dtype: torch.dtype,
    *,
    cutoff: float,
) -> dict[str, torch.Tensor | int]:
    """Build a fresh periodic COO batch for one configured MACE workload point.

    Parameters
    ----------
    request : dict[str, Any]
        Workload request containing the atom count.
    device : torch.device
        Device receiving graph and geometry tensors.
    elements : tuple[int, ...]
        Atomic numbers supported by the selected model.
    dtype : torch.dtype
        Floating dtype for geometry values.
    cutoff : float
        Pair cutoff used to construct the directed neighbor graph.

    Returns
    -------
    dict[str, torch.Tensor or int]
        Native-format batch with atomic numbers, positions, COO neighbors, batch
        pointers, lattice shifts, and cell.

    Raises
    ------
    ValueError
        If the workload contains an element unsupported by the model or is not the
        configured alpha-quartz workload.
    """
    graph = alpha_quartz_neighbor_graph(
        int(request["atom_count"]), cutoff, device=device, dtype=dtype
    )
    geometry = graph.geometry
    source_numbers = geometry.atomic_numbers
    source_positions = geometry.positions
    source_cell = geometry.cell[0]
    if not all(int(number) in elements for number in source_numbers.detach().cpu().tolist()):
        raise ValueError("MACE workload contains an element absent from the model")
    count = int(request["atom_count"])
    positions, numbers, cell = source_positions, source_numbers, source_cell
    batch = torch.zeros(count, device=device, dtype=torch.int32)
    return {
        "atomic_numbers": numbers,
        "positions": positions,
        "edge_index": graph.edge_index,
        "batch_idx": batch,
        "batch_ptr": torch.tensor([0, count], device=device, dtype=torch.int32),
        "edge_shifts": graph.lattice_shifts,
        "cell": cell.unsqueeze(0),
    }


def _upstream_cutoff(model: torch.nn.Module) -> float:
    """Read the upstream model's radial cutoff without native model state.

    Parameters
    ----------
    model : torch.nn.Module
        Upstream model exposing its ``r_max`` cutoff.

    Returns
    -------
    float
        Scalar radial cutoff in the source model's length units.

    Raises
    ------
    ValueError
        If the model does not expose an ``r_max`` cutoff.
    """
    cutoff = getattr(model, "r_max", None)
    if isinstance(cutoff, torch.Tensor):
        return float(cutoff.detach().cpu())
    if cutoff is None:
        raise ValueError("upstream MACE model has no r_max cutoff")
    return float(cutoff)


def _upstream_batch(
    batch: dict[str, torch.Tensor | int], elements: tuple[int, ...]
) -> dict[str, torch.Tensor]:
    """Convert the native batch to upstream MACE inputs.

    Encode species in ``elements`` order, transpose neighbor pairs to edge
    indices, and provide unit-cell and Cartesian image shifts. Graph indices
    use ``torch.long`` and the batch selects head zero.
    """
    numbers = cast(torch.Tensor, batch["atomic_numbers"])
    positions = cast(torch.Tensor, batch["positions"])
    lattice_shifts = cast(torch.Tensor, batch["edge_shifts"])
    node_attrs = torch.stack([(numbers == number) for number in elements], dim=1).to(
        dtype=positions.dtype
    )
    return {
        "positions": positions,
        "node_attrs": node_attrs,
        "edge_index": cast(torch.Tensor, batch["edge_index"]).to(torch.long),
        "shifts": _cartesian_shifts(batch),
        "unit_shifts": lattice_shifts.to(device=positions.device, dtype=positions.dtype),
        "cell": batch["cell"],
        "batch": batch["batch_idx"].to(torch.long),
        "ptr": batch["batch_ptr"].to(torch.long),
        "head": torch.zeros(1, device=numbers.device, dtype=torch.long),
    }


def _cartesian_shifts(batch: dict[str, torch.Tensor | int]) -> torch.Tensor:
    """Convert shared-cell integer image shifts to upstream MACE Cartesian shifts."""
    lattice_shifts = cast(torch.Tensor, batch["edge_shifts"])
    cell = cast(torch.Tensor, batch["cell"])
    return lattice_shifts.to(dtype=cell.dtype).matmul(cell[0])


def _outputs(
    result: tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None],
    mode: str,
    atom_count: int,
) -> dict[str, Any]:
    """Validate and flatten the requested E/F/S outputs, adding training loss.

    Parameters
    ----------
    result : tuple[torch.Tensor, torch.Tensor or None, torch.Tensor or None]
        Energy, optional force, and optional stress values returned by the model.
    mode : str
        Requested observable mode: ``E``, ``EF``, ``EFS``, or ``training``.
    atom_count : int
        Number of atoms used to calculate the training loss.

    Returns
    -------
    dict[str, Any]
        Finite flattened energy and requested force/stress values, with scalar
        ``training_loss`` in training mode.

    Raises
    ------
    ValueError
        If an output or training loss contains non-finite values.
    """
    energy, forces, stress = result
    outputs = {"energy": finite_flat(energy, "energy")}
    if mode in {"EF", "EFS", "training"}:
        if forces is None:
            raise ValueError(f"MACE output is missing requested forces for mode {mode!r}")
        outputs["forces"] = finite_flat(forces, "forces")
    if mode in {"EFS", "training"}:
        if stress is None:
            raise ValueError(f"MACE output is missing requested stress for mode {mode!r}")
        outputs["stress"] = finite_flat(stress, "stress")
    if mode == "training":
        loss = training_loss(*_training_tensors_float32(result), atom_count=atom_count, mode=mode)
        value = float(loss.detach().cpu())
        if not torch.isfinite(torch.tensor(value)):
            raise ValueError("MACE training validation loss is non-finite")
        outputs["training_loss"] = value
    return outputs


def _training_validation(
    call: Any,
    model: torch.nn.Module,
    atom_count: int,
    *,
    optimizer: torch.optim.AdamW | None = None,
) -> dict[str, Any]:
    """Run one AdamW validation update and return finite list-valued observables plus loss."""
    parameters = [
        (name, parameter) for name, parameter in model.named_parameters() if parameter.requires_grad
    ]
    if not parameters:
        raise ValueError("MACE training validation has no trainable parameters")
    before = [(name, parameter.detach().clone()) for name, parameter in parameters]
    optimizer = _adamw(model) if optimizer is None else optimizer
    optimizer.zero_grad(set_to_none=True)
    energy, forces, stress = call()
    loss = training_loss(
        *_training_tensors_float32((energy, forces, stress)), atom_count=atom_count, mode="training"
    )
    if not bool(torch.isfinite(loss)):
        raise ValueError("MACE training validation loss is non-finite")
    loss.backward()
    _validate_training_gradients(parameters)
    optimizer.step()
    _validate_parameter_deltas(parameters, before)
    return _outputs((energy, forces, stress), "training", atom_count)


def _validate_training_gradients(parameters: list[tuple[str, torch.nn.Parameter]]) -> None:
    """Require every trainable MACE parameter to have finite gradients.

    Parameters
    ----------
    parameters : list[tuple[str, torch.nn.Parameter]]
        Named trainable parameters to validate.

    Raises
    ------
    ValueError
        If a gradient is missing or contains non-finite values.
    """
    for name, parameter in parameters:
        gradient = parameter.grad
        if gradient is None:
            raise ValueError(f"MACE training validation gradient is missing for {name}")
        if not bool(torch.isfinite(gradient).all()):
            raise ValueError(f"MACE training validation gradient is non-finite for {name}")


def _validate_parameter_deltas(
    parameters: list[tuple[str, torch.nn.Parameter]],
    before: list[tuple[str, torch.Tensor]],
) -> None:
    """Require the optimizer step to preserve finite entries and change parameters.

    Parameters
    ----------
    parameters : list[tuple[str, torch.nn.Parameter]]
        Named trainable parameters after the optimizer step.
    before : list[tuple[str, torch.Tensor]]
        Corresponding pre-step parameter snapshots.

    Raises
    ------
    ValueError
        If the parameter sets differ, finite values become invalid, deltas are
        non-finite, or no finite parameter entry changes.
    """
    if [name for name, _parameter in parameters] != [name for name, _value in before]:
        raise ValueError("MACE training validation parameter set changed during optimizer step")
    changed = False
    for (name, parameter), (_before_name, initial) in zip(parameters, before, strict=True):
        current = parameter.detach()
        finite_before = torch.isfinite(initial)
        finite_after = torch.isfinite(current)
        if bool((finite_before & ~finite_after).any()):
            raise ValueError(f"MACE training validation parameter became non-finite for {name}")
        eligible = finite_before & finite_after
        delta = current[eligible] - initial[eligible]
        if not bool(torch.isfinite(delta).all()):
            raise ValueError(f"MACE training validation parameter delta is non-finite for {name}")
        changed = changed or bool(torch.count_nonzero(delta))
    if not changed:
        raise ValueError("MACE training validation parameter deltas are all zero")


def _training_tensors_float32(
    result: tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None],
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """Cast trainable energy, force, and stress tensors to float32.

    Parameters
    ----------
    result : tuple[torch.Tensor, torch.Tensor or None, torch.Tensor or None]
        Model energy and optional derivative outputs.

    Returns
    -------
    tuple[torch.Tensor, torch.Tensor or None, torch.Tensor or None]
        Same outputs cast to float32 while preserving optional missing derivatives.
    """
    energy, forces, stress = result
    return (
        energy.to(dtype=torch.float32),
        None if forces is None else forces.to(dtype=torch.float32),
        None if stress is None else stress.to(dtype=torch.float32),
    )


def _adamw(model: torch.nn.Module) -> torch.optim.AdamW:
    """Create the fixed AdamW optimizer used in validation and timed training.

    Parameters
    ----------
    model : torch.nn.Module
        Model whose parameters are optimized.

    Returns
    -------
    torch.optim.AdamW
        Optimizer with the fixed benchmark learning rate and zero weight decay.
    """
    return torch.optim.AdamW(model.parameters(), lr=1.0e-3, weight_decay=0.0)


def _versions(device: str | None = None) -> dict[str, str]:
    """Capture Python, CUDA, GPU, and MACE versions for one benchmark row.

    Returns
    -------
    dict[str, str]
        Runtime package and device identity fields.
    """
    versions = runtime_versions(device)
    versions["mace-torch"] = _version("mace-torch")
    return versions


def _version(package: str) -> str:
    """Return an installed package version or ``unavailable`` when absent.

    Parameters
    ----------
    package : str
        Distribution name queried through package metadata.

    Returns
    -------
    str
        Installed version string or ``"unavailable"``.
    """
    try:
        return importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        return "unavailable"


def _validate(request: dict[str, Any]) -> None:
    """Validate MACE family, precision, implementation, execution, and mode.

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
    if request["family"] != "mace":
        raise ValueError("MACE adapter requires family 'mace'")
    if request["implementation"] not in {"upstream", "native"}:
        raise ValueError("MACE adapter implementation is invalid")
    if request.get("precision") != "float32":
        raise ValueError("MACE capacity requires float32 precision")
    if request["execution"] not in {"eager", "compiled"}:
        raise ValueError("MACE adapter execution is invalid")
    if request["mode"] not in {"E", "EF", "EFS", "training"}:
        raise ValueError("MACE adapter mode is invalid")
    if request.get("variant") == "fastf32" and (
        request["implementation"] != "native"
        or request["mode"] != "EFS"
        or request["execution"] != "compiled"
    ):
        raise ValueError("FastF32 capacity supports native MACE compiled EFS inference only")
    if (
        request["implementation"] == "upstream"
        and request["mode"] == "training"
        and request["execution"] != "eager"
    ):
        raise ValueError("upstream MACE training execution must be eager")
