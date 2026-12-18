# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""AIMNet2 native-measurement and upstream-reference adapter."""

from __future__ import annotations

import copy
import importlib.metadata
import time
from functools import cached_property
from types import SimpleNamespace
from typing import Any

import torch
from torch.nn import functional as F

from tools._aimnet2_qualification import (
    AIMNet2RouteUnavailable,
    aimnet2_runtime,
    configured_interaction_input,
    observe_backend,
    prepare_aimnet2_execution,
)

from ._common import (
    EFSResult,
    _time_cuda,
    efs_result,
    finite_flat,
    require_finite,
    runtime_versions,
)
from ._loss import predictor_request, training_loss
from ._outcomes import _CompileFailed, compile_failure_result, failure_result, is_cuda_oom
from ._protocol import AIMNET2_COMPARISON_VARIANTS
from ._validation import TOLERANCES, compare_outputs
from ._workloads import alpha_quartz_neighbor_graph

_PROBE_EXTRA_SLOTS = 16


def open_session(seed_request: dict[str, Any]) -> _AIMNet2Session:
    """Open a reusable AIMNet2 session seeded at the 576-atom benchmark shape.

    Parameters
    ----------
    seed_request : dict[str, Any]
        Validated benchmark request fixing model, family, implementation, mode,
        device, task, and checkpoint for the session.

    Returns
    -------
    _AIMNet2Session
        Session that reuses one loaded model and execution wrapper across points;
        setup failures are stored on the returned session for per-point reporting.
    """
    _validate(seed_request)
    try:
        return _AIMNet2Session(seed_request)
    except Exception as error:
        session = object.__new__(_AIMNet2Session)
        session.seed_request = dict(seed_request)
        session.closed = False
        session.available = True
        session.setup = {"load_convert_wall_ms": None, "compile_prepare_wall_ms": None}
        session.model = None
        session.calculator = None
        session.predictor = None
        session.training_predictor = None
        session.optimizer = None
        session.model_state = None
        session.optimizer_state = None
        session.setup_failure = error
        if isinstance(error, torch.OutOfMemoryError) or is_cuda_oom(error):
            session.setup_failure_status = "OOM"
        elif isinstance(error, _CompileFailed):
            session.setup_failure_status = "COMPILE_FAILED"
        elif isinstance(error, FileNotFoundError | ModuleNotFoundError):
            session.setup_failure_status = "UNAVAILABLE"
        else:
            session.setup_failure_status = "FAIL"
        return session


class _AIMNet2Session:
    """Reuse a native wrapper for measurements or an upstream calculator for reference checks.

    Parameters
    ----------
    seed_request : dict[str, Any]
        Validated request that fixes the model, execution mode, and device. Session
        points may subsequently vary only the atom count and task.

    Attributes
    ----------
    available : bool
        Whether CUDA is available for the requested device.
    setup : dict[str, float]
        Native model-load and wrapper-construction time, or ``None`` upstream.
    setup_failure : Exception or None
        Captured setup error, reported by :meth:`run_point` for each point.
    """

    nse_interaction_policy: str | None = None

    def __init__(self, seed_request: dict[str, Any]) -> None:
        self.seed_request = dict(seed_request)
        self.closed = False
        self.available = torch.cuda.is_available() and str(seed_request["device"]).startswith(
            "cuda"
        )
        self.setup = {"load_convert_wall_ms": None, "compile_prepare_wall_ms": None}
        self.model: torch.nn.Module | None = None
        self.calculator: Any | None = None
        self.predictor: Any | None = None
        self.training_predictor: Any | None = None
        self.optimizer: torch.optim.Optimizer | None = None
        self.model_state: dict[str, Any] | None = None
        self.optimizer_state: dict[str, Any] | None = None
        self.setup_failure: Exception | None = None
        self.setup_failure_status: str | None = None
        if not self.available:
            return

        device = torch.device(seed_request["device"])
        measure = seed_request["implementation"] == "native"
        load_start = time.perf_counter() if measure else None
        if seed_request["implementation"] == "native":
            from nvalchemi_models.models.aimnet2 import AIMNet2Model

            self.model = AIMNet2Model.from_checkpoint(
                seed_request["checkpoint_path"], device=device
            )
            _assert_native_model_dtypes(self.model)
            self.model.train(seed_request["mode"] == "training")
            for parameter in self.model.parameters():
                parameter.requires_grad_(seed_request["mode"] == "training")
        else:
            self.calculator = _make_upstream_calculator(seed_request, device)
            self.model = self.calculator.model
        if load_start is not None:
            self.setup["load_convert_wall_ms"] = (time.perf_counter() - load_start) * 1000.0

        prepare_start = time.perf_counter() if measure else None
        seed = dict(seed_request)
        seed["atom_count"] = 576
        self._construct_wrapper(seed)
        if prepare_start is not None:
            self.setup["compile_prepare_wall_ms"] = (time.perf_counter() - prepare_start) * 1000.0
        self.optimizer = _make_optimizer(self.model, seed_request["mode"])
        if self.optimizer is not None:
            self.model_state = copy.deepcopy(self.model.state_dict())
            self.optimizer_state = copy.deepcopy(self.optimizer.state_dict())

    def _construct_wrapper(self, seed_request: dict[str, Any]) -> None:
        """Create exactly one native predictor or public upstream calculator wrapper."""
        if self.model is None:
            raise RuntimeError("AIMNet2 session model is unavailable")
        device = torch.device(seed_request["device"])
        if seed_request["implementation"] == "native":
            seed_batch = vars(_build_batch(seed_request, self.model.config.cutoff, device))
            if seed_request["mode"] == "training":
                try:
                    self.training_predictor = self.model.make_training_runner(
                        seed_batch,
                        predictor_request(seed_request["mode"]),
                    )
                except Exception as error:
                    raise _CompileFailed(str(error)) from error
                return

            try:
                request = predictor_request(seed_request["mode"])
                variant = seed_request.get("variant")
                if variant in AIMNET2_COMPARISON_VARIANTS:
                    from nvalchemi_models.runners import make_predictor

                    torch.set_float32_matmul_precision("highest")
                    torch.backends.cuda.matmul.allow_tf32 = False
                    torch.backends.cudnn.allow_tf32 = False
                    torch._inductor.config.triton.cudagraphs = False
                    mode = "optimized" if variant == "aimnet2-cute" else "canonical"
                    try:
                        prepared = prepare_aimnet2_execution(self.model, mode=mode)
                    except AIMNet2RouteUnavailable as error:
                        self.setup_failure = error
                        self.setup_failure_status = "UNAVAILABLE"
                        return
                    self.nse_interaction_policy = configured_interaction_input(
                        self.model.config.variant,
                        prepared.report.selected_implementations,
                        mode=mode,
                    )
                    self.predictor = make_predictor(
                        prepared, seed_batch, request, compile_derivatives=True
                    )
                else:
                    self.predictor = self.model.make_predictor(seed_batch, request)
            except (FileNotFoundError, ModuleNotFoundError, torch.OutOfMemoryError):
                raise
            except Exception as error:
                if seed_request["execution"] == "compiled":
                    raise _CompileFailed(str(error)) from error
                raise
        else:
            if self.calculator is None:
                raise RuntimeError("AIMNet2 upstream calculator is unavailable")
            seed_batch = _build_batch(seed_request, float(self.calculator.cutoff), device)
            _prepare_upstream_inputs(self.calculator, seed_batch)

    def _point_runner(self, request: dict[str, Any]) -> SimpleNamespace:
        """Build point topology outside timing while reusing the session wrapper."""
        if self.model is None:
            raise RuntimeError("AIMNet2 session model is unavailable")
        device = torch.device(request["device"])
        if request["implementation"] == "native":
            if request["mode"] == "training":
                if self.training_predictor is None:
                    raise RuntimeError("AIMNet2 training predictor is unavailable")
                batch = vars(_build_batch(request, self.model.config.cutoff, device))

                def run() -> EFSResult:
                    return efs_result(self.training_predictor(batch))

                return SimpleNamespace(
                    model=self.model,
                    optimizer=self.optimizer,
                    run=run,
                    atom_count=request["atom_count"],
                )
            if self.predictor is None:
                raise RuntimeError("AIMNet2 predictor is unavailable")
            batch = vars(_build_batch(request, self.model.config.cutoff, device))

            def run() -> EFSResult:
                return efs_result(self.predictor(batch))

        else:
            if self.calculator is None:
                raise RuntimeError("AIMNet2 upstream calculator is unavailable")
            batch = _build_batch(request, float(self.calculator.cutoff), device)
            prepared_inputs = _prepare_upstream_inputs(self.calculator, batch)

            def run() -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
                outputs = _run_upstream_core(
                    self.calculator,
                    prepared_inputs,
                    forces=request["mode"] != "E",
                    stress=request["mode"] in {"EFS", "training"},
                )
                return efs_result(outputs)

        return SimpleNamespace(
            model=self.model,
            optimizer=self.optimizer,
            run=run,
            atom_count=request["atom_count"],
            batch=batch,
        )

    def _restore_pristine(self, mode: str) -> None:
        """Restore pristine training state outside measurement; timed calls clear gradients."""
        if mode == "training":
            if self.model is None or self.optimizer is None:
                raise RuntimeError("AIMNet2 training session has no model or optimizer")
            if self.model_state is None or self.optimizer_state is None:
                raise RuntimeError("AIMNet2 training session has no pristine state")
            model_state = (
                self.model_state
                if self.seed_request["implementation"] == "native"
                else copy.deepcopy(self.model_state)
            )
            self.model.load_state_dict(model_state)
            self.optimizer.load_state_dict(copy.deepcopy(self.optimizer_state))

    @cached_property
    def _runtime_record(self) -> tuple[dict[str, str], dict[str, Any]]:
        """Record the compiler environment and prepared layout once per native child."""
        return aimnet2_runtime(nse_interaction_policy=self.nse_interaction_policy)

    def run_point(
        self, point: dict[str, Any], validation: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        """Validate an upstream reference or validate and measure one native point.

        Parameters
        ----------
        point : dict[str, Any]
            Point overrides; only ``atom_count`` and ``task`` may differ from the
            session seed.
        validation : dict[str, Any] or None, optional
            External validation context controlling whether this point's outputs
            are included in the response.

        Returns
        -------
        dict[str, Any]
            Fixed response with status and validation outputs. Native points also
            report timing samples, allocation measurements, versions, and failures.

        Raises
        ------
        RuntimeError
            If the session has already been closed.
        ValueError
            If an override attempts to change an invariant session setting.
        """
        if self.closed:
            raise RuntimeError("AIMNet2 session is closed")
        if any(
            key not in {"atom_count", "task"} and value != self.seed_request.get(key)
            for key, value in point.items()
        ):
            raise ValueError("AIMNet2 session points may vary only atom_count and task")
        request = {**self.seed_request, **point}
        _validate(request)
        response = _session_response_template(request["implementation"], request["device"])
        comparison = request.get("variant") in AIMNET2_COMPARISON_VARIANTS
        if comparison:
            versions, benchmark_runtime = self._runtime_record
            response["versions"].update(versions)
            response["benchmark_runtime"] = benchmark_runtime
        if not self.available:
            response.update(status="UNAVAILABLE", reason="AIMNet2 capacity execution requires CUDA")
            return response
        if self.setup_failure is not None:
            if self.setup_failure_status == "OOM":
                response.update(
                    status="OOM", error=str(self.setup_failure), reason="CUDA out of memory"
                )
            elif self.setup_failure_status == "UNAVAILABLE":
                response.update(status="UNAVAILABLE", reason=str(self.setup_failure))
            elif self.setup_failure_status == "COMPILE_FAILED":
                response.update(compile_failure_result(self.setup_failure))
            else:
                response.update(
                    status="FAIL", error=str(self.setup_failure), reason=str(self.setup_failure)
                )
            return response
        validation_kind = validation.get("kind") if validation is not None else None
        try:
            runner = self._point_runner(request)
            self._restore_pristine(request["mode"])
            device = torch.device(request["device"])
            torch.cuda.synchronize(device)
            measure = request["implementation"] == "native"
            first_start = time.perf_counter() if measure else None
            try:
                first_outputs = runner.run()
            except Exception as error:
                if request["execution"] == "compiled":
                    raise _CompileFailed(str(error)) from error
                raise
            first = (
                _training_validation_outputs(
                    first_outputs,
                    _training_validation_runner(runner, outputs=first_outputs),
                )
                if request["mode"] == "training"
                else first_outputs
            )
            torch.cuda.synchronize(device)
            if first_start is not None:
                response["first_shape_wall_ms"] = (time.perf_counter() - first_start) * 1000.0
            if request["mode"] == "training" or validation_kind in {
                None,
                "reference",
                "candidate",
                "canonical_reference",
                "cross_route_parity",
            }:
                response["validation_outputs"] = (
                    first
                    if request["mode"] == "training"
                    else _validation_outputs(request["mode"], first)
                )
            elif comparison:
                try:
                    for name, value in zip(EFSResult._fields, first, strict=True):
                        require_finite(value, name)
                except ValueError as error:
                    reason = str(error)
                    response.update(
                        error=reason,
                        reason=reason,
                        validation={"status": "FAIL", "kind": "finite_efs", "reason": reason},
                    )
                    return response
                response["validation"] = {"status": "PASS", "kind": "finite_efs"}

            if request["implementation"] == "upstream":
                self._restore_pristine(request["mode"])
                response.update(
                    status="PASS",
                    versions=_versions(request["implementation"], request["device"]),
                    first_shape_wall_ms=None,
                )
                return response

            if validation is not None and "expected" in validation:
                try:
                    metrics = compare_outputs(
                        validation["expected"],
                        response["validation_outputs"],
                        request["mode"],
                        validation["tolerances"],
                    )
                except (TypeError, ValueError) as error:
                    reason = str(error)
                    response.update(
                        error=reason,
                        reason=reason,
                        validation={"status": "FAIL", "kind": validation_kind, "reason": reason},
                    )
                    return response
                response["validation"] = {
                    "status": "PASS",
                    "kind": validation_kind,
                    "metrics": metrics,
                }
            elif validation_kind == "canonical_reference":
                response["validation"] = {"status": "PASS", "kind": validation_kind}

            if validation_kind == "cross_route_parity":
                proof = observe_backend(
                    runner.run,
                    self.predictor.report.selected_implementations,
                    mode="optimized",
                    neighbor_capacity=runner.batch["neighbor_matrix"].shape[1],
                )
                response["execution_proof"] = proof
                if (proof["backend"], proof["fallback"]) != ("cute", False):
                    response.update(
                        status="UNAVAILABLE",
                        reason=f"observed Warp fallback at {request['atom_count']} atoms",
                    )
                    return response

            timing = _time_cuda(
                device,
                lambda: _run_timed_step(runner, request["mode"]),
                lambda: self._restore_pristine(request["mode"]),
                int(request["atom_count"]),
                request["timing"],
            )
            response.update(
                status="PASS",
                **timing,
            )
            if comparison and "execution_proof" not in response:
                mode = "optimized" if request["variant"] == "aimnet2-cute" else "canonical"
                response["execution_proof"] = observe_backend(
                    runner.run,
                    self.predictor.report.selected_implementations,
                    mode=mode,
                    neighbor_capacity=runner.batch["neighbor_matrix"].shape[1],
                )
            if comparison and request["atom_count"] == 576:
                response["neighbor_capacity_probe"] = _probe_neighbor_capacity(
                    runner.batch,
                    self.predictor,
                    request,
                    response["validation_outputs"],
                )
            return response
        except _CompileFailed as error:
            if is_cuda_oom(error):
                torch.cuda.empty_cache()
                response.update(status="OOM", error=str(error), reason="CUDA out of memory")
            else:
                response.update(compile_failure_result(error))
            return response
        except torch.OutOfMemoryError as error:
            torch.cuda.empty_cache()
            response.update(status="OOM", error=str(error), reason="CUDA out of memory")
            return response
        except (OSError, RuntimeError, ValueError) as error:
            if is_cuda_oom(error):
                torch.cuda.empty_cache()
                response.update(status="OOM", error=str(error), reason="CUDA out of memory")
            else:
                response.update(status="FAIL", error=str(error), reason=str(error))
            return response

    def close(self) -> None:
        """Release session references without changing global CUDA state."""
        self.closed = True
        self.predictor = None
        self.training_predictor = None
        self.calculator = None
        self.optimizer = None
        self.model = None


def _probe_neighbor_capacity(
    batch: dict[str, torch.Tensor],
    predictor: Any,
    request: dict[str, Any],
    reference: dict[str, Any],
) -> dict[str, Any]:
    """Measure the first call and warmed CUDA events using wider padding at fixed topology."""
    device = torch.device(request["device"])
    atoms, original_capacity = batch["neighbor_matrix"].shape
    result = {
        "original_neighbor_capacity": original_capacity,
        "neighbor_capacity": original_capacity + _PROBE_EXTRA_SLOTS,
        "timing": dict(request["timing"]),
    }

    def run() -> EFSResult:
        return efs_result(predictor(padded))

    try:
        result["max_valid_neighbors"] = int(batch["num_neighbors"].max().item())
        padded = {
            **batch,
            "neighbor_matrix": F.pad(
                batch["neighbor_matrix"], (0, _PROBE_EXTRA_SLOTS), value=atoms
            ),
            "neighbor_matrix_shifts": F.pad(
                batch["neighbor_matrix_shifts"], (0, 0, 0, _PROBE_EXTRA_SLOTS)
            ),
        }
        torch.cuda.synchronize(device)
        start = time.perf_counter()
        try:
            first = run()
            torch.cuda.synchronize(device)
        except Exception as error:
            raise _CompileFailed(str(error)) from error
        result["first_call_wall_ms"] = (time.perf_counter() - start) * 1000.0
        metrics = compare_outputs(reference, _validation_outputs("EFS", first), "EFS", TOLERANCES)
        result["validation"] = {"status": "PASS", "metrics": metrics}
        timing = _time_cuda(device, run, lambda: None, atoms, request["timing"])
        mode = "optimized" if request["variant"] == "aimnet2-cute" else "canonical"
        result["execution_proof"] = observe_backend(
            run,
            predictor.report.selected_implementations,
            mode=mode,
            neighbor_capacity=padded["neighbor_matrix"].shape[1],
        )
        result.update(
            status="PASS", warm_samples_ms=timing["samples_ms"], warm_median_ms=timing["median_ms"]
        )
    except (OSError, RuntimeError, ValueError) as error:
        if isinstance(error, torch.OutOfMemoryError) or is_cuda_oom(error):
            status = "OOM"
        else:
            status = "COMPILE_FAILED" if isinstance(error, _CompileFailed) else "FAIL"
        result.update(failure_result(str(error), status=status))
        result.pop("validation_outputs")
    return result


def _session_response_template(implementation: str, device: str) -> dict[str, Any]:
    """Create the fixed flat response schema for one session point.

    Parameters
    ----------
    implementation : str
        Selected upstream or native model implementation.
    device : str
        Requested Torch device used for accelerator metadata.

    Returns
    -------
    dict[str, Any]
        Response fields for status, validation, timings, memory, versions, and
        optional error details, initialized to empty or ``None`` values.
    """
    return {
        "status": "FAIL",
        "validation_outputs": None,
        "samples_ms": [],
        "median_ms": None,
        "throughput_atoms_per_s": None,
        "baseline_allocated_bytes": None,
        "peak_allocated_bytes": None,
        "incremental_allocated_bytes": None,
        "versions": _versions(implementation, device),
        "error": None,
        "reason": None,
        "first_shape_wall_ms": None,
    }


def _validate(request: dict[str, Any]) -> None:
    """Validate AIMNet2 family, implementation, precision, execution, and mode.

    Parameters
    ----------
    request : dict[str, Any]
        Capacity request mapping containing family, implementation, precision,
        execution, and mode fields.

    Raises
    ------
    ValueError
        If any field is unsupported or upstream training requests compilation.
    """
    if request["family"] != "aimnet2":
        raise ValueError("AIMNet2 adapter requires family 'aimnet2'")
    if request["implementation"] not in {"upstream", "native"}:
        raise ValueError("AIMNet2 implementation must be upstream or native")
    if request.get("precision") != "float32":
        raise ValueError("AIMNet2 capacity requires float32 precision")
    if request["execution"] not in {"eager", "compiled"}:
        raise ValueError("AIMNet2 execution must be eager or default-compiled")
    if request["mode"] not in {"E", "EF", "EFS", "training"}:
        raise ValueError("AIMNet2 mode must be E, EF, EFS, or training")
    if request.get("variant") in AIMNET2_COMPARISON_VARIANTS and (
        request["implementation"],
        request["mode"],
        request["execution"],
    ) != ("native", "EFS", "compiled"):
        raise ValueError("AIMNet2 route comparison requires compiled native EFS")
    if (
        request["implementation"] == "upstream"
        and request["mode"] == "training"
        and request["execution"] != "eager"
    ):
        raise ValueError("upstream AIMNet2 training execution must be eager")


def _make_upstream_calculator(request: dict[str, Any], device: torch.device) -> Any:
    """Construct AIMNet2Calculator through its public inference interface.

    Parameters
    ----------
    request : dict[str, Any]
        Capacity request selecting checkpoint, execution mode, and train/eval use.
    device : torch.device
        Device used by the upstream calculator.

    Returns
    -------
    Any
        AIMNet2Calculator with a float32 model and validated floating tensors.

    Raises
    ------
    _CompileFailed
        If construction through the requested compiled interface fails.
    """
    from aimnet.calculators import AIMNet2Calculator

    kwargs: dict[str, Any] = {
        "model": request["checkpoint_path"],
        "device": str(device),
        "train": request["mode"] == "training",
    }
    compiled = request["execution"] == "compiled"
    if compiled:
        kwargs["compile_model"] = True
    try:
        calculator = AIMNet2Calculator(**kwargs)
    except (FileNotFoundError, ModuleNotFoundError, torch.OutOfMemoryError):
        raise
    except Exception as error:
        if compiled:
            raise _CompileFailed(str(error)) from error
        raise
    calculator.model = calculator.model.to(dtype=torch.float32)
    _assert_upstream_model_dtypes(calculator.model)
    return calculator


def _run_upstream_core(
    calculator: Any,
    prepared_inputs: dict[str, torch.Tensor],
    *,
    forces: bool,
    stress: bool,
) -> dict[str, torch.Tensor]:
    """Evaluate the released AIMNet core without calculator-added physics.

    Parameters
    ----------
    calculator : Any
        Upstream AIMNet calculator supplying gradient and output helpers.
    prepared_inputs : dict[str, torch.Tensor]
        Calculator-prepared model inputs, including neighbor matrices.
    forces : bool
        Whether to compute Cartesian forces.
    stress : bool
        Whether to compute stress derivatives.

    Returns
    -------
    dict[str, torch.Tensor]
        Processed model outputs containing energy and any requested derivatives.
    """
    data = {name: value.clone() for name, value in prepared_inputs.items()}
    data = calculator.set_grad_tensors(data, forces=forces, stress=stress)
    if isinstance(calculator.model, torch.jit.ScriptModule):
        with torch.jit.optimized_execution(False):
            data = calculator.model(data)
    else:
        data = calculator.model(data)
    data = calculator.get_derivatives(data, forces=forces, stress=stress)
    return calculator.process_output(data)


def _prepare_upstream_inputs(calculator: Any, batch: SimpleNamespace) -> dict[str, torch.Tensor]:
    """Convert a shared graph batch to calculator inputs before timed execution.

    Parameters
    ----------
    calculator : Any
        Upstream AIMNet calculator whose public input-preparation method is used.
    batch : types.SimpleNamespace
        Prepared positions, element IDs, periodic cell, charge, spin, and neighbors.

    Returns
    -------
    dict[str, torch.Tensor]
        Prepared calculator input mapping with floating tensors normalized to
        float32 and index tensors preserved.
    """
    return _float32_floating_tensors(calculator.prepare_input(_upstream_inputs(batch)))


def _make_optimizer(model: torch.nn.Module, mode: str) -> torch.optim.Optimizer | None:
    """Create the fixed AdamW optimizer for training measurements.

    Parameters
    ----------
    model : torch.nn.Module
        Native or upstream model whose trainable parameters are optimized.
    mode : str
        Benchmark mode; only ``training`` creates an optimizer.

    Returns
    -------
    torch.optim.Optimizer or None
        AdamW with the fixed benchmark learning rate and zero weight decay, or
        ``None`` for inference modes.
    """
    if mode != "training":
        return None
    return torch.optim.AdamW(model.parameters(), lr=1.0e-3, weight_decay=0.0)


def _training_validation_runner(
    runner: SimpleNamespace,
    *,
    outputs: EFSResult | None = None,
) -> torch.Tensor:
    """Validate one finite AdamW update for an already-constructed training runner.

    Parameters
    ----------
    runner : types.SimpleNamespace
        Runner with model, optimizer, callable, and ``atom_count`` fields.
    outputs : EFSResult or None, optional
        Outputs from a prior runner call, or ``None`` to evaluate the runner.

    Returns
    -------
    torch.Tensor
        Detached scalar training loss from the validated update.

    Raises
    ------
    ValueError
        If the runner lacks trainable parameters, produces invalid gradients, or
        fails to change any parameter.
    """
    if runner.optimizer is None:
        raise ValueError("training validation requires an optimizer")
    parameters = [parameter for parameter in runner.model.parameters() if parameter.requires_grad]
    if not parameters:
        raise ValueError("training validation has no trainable parameters")
    before = [parameter.detach().clone() for parameter in parameters]
    runner.model.zero_grad(set_to_none=True)
    if outputs is None:
        outputs = runner.run()
    loss = _training_loss_float32(outputs, atom_count=runner.atom_count)
    if not loss.requires_grad or not bool(torch.isfinite(loss)):
        raise ValueError("training_loss is missing or non-finite")
    loss.backward()
    for parameter in parameters:
        gradient = parameter.grad
        if gradient is None:
            raise ValueError("training validation has a missing parameter gradient")
        if not bool(torch.isfinite(gradient).all()):
            raise ValueError("training validation has a non-finite parameter gradient")
    runner.optimizer.step()
    finite_deltas: list[torch.Tensor] = []
    for parameter, initial in zip(parameters, before, strict=True):
        current = parameter.detach()
        initially_finite = torch.isfinite(initial)
        currently_finite = torch.isfinite(current)
        if bool((initially_finite & ~currently_finite).any()):
            raise ValueError("training validation has a non-finite parameter delta")
        stable_finite = initially_finite & currently_finite
        delta = (current - initial)[stable_finite]
        if not bool(torch.isfinite(delta).all()):
            raise ValueError("training validation has a non-finite parameter delta")
        finite_deltas.append(delta)
    if not any(bool(torch.count_nonzero(delta)) for delta in finite_deltas):
        raise ValueError("training validation has all-zero parameter deltas")
    return loss.detach()


def _run_timed_step(
    runner: SimpleNamespace,
    mode: str,
) -> torch.Tensor | EFSResult:
    """Run one measured inference call or complete training update.

    Parameters
    ----------
    runner : types.SimpleNamespace
        Prepared callable, model, optimizer, and atom count for one point.
    mode : str
        Capacity mode; ``training`` computes loss, backward, and optimizer step.

    Returns
    -------
    torch.Tensor or EFSResult
        Training loss for training mode, or the inference outputs returned by the
        prepared runner.
    """
    if mode == "training":
        if runner.optimizer is None:
            raise RuntimeError("AIMNet2 training runner has no optimizer")
        runner.optimizer.zero_grad(set_to_none=True)
    outputs = runner.run()
    if mode != "training":
        return outputs
    loss = _training_loss_float32(outputs, atom_count=runner.atom_count)
    loss.backward()
    runner.optimizer.step()
    return loss


def _training_loss_float32(
    outputs: EFSResult,
    *,
    atom_count: int,
) -> torch.Tensor:
    """Compute the capacity training objective from requested float32 outputs.

    Parameters
    ----------
    outputs : EFSResult
        Requested energy and, when present, force and stress tensors.
    atom_count : int
        Number of atoms used to normalize the energy term.

    Returns
    -------
    torch.Tensor
        Scalar loss in float32 with its backward path retained.
    """
    return training_loss(
        outputs.energy.to(dtype=torch.float32),
        outputs.forces.to(dtype=torch.float32) if outputs.forces is not None else None,
        outputs.stress.to(dtype=torch.float32) if outputs.stress is not None else None,
        atom_count=atom_count,
        mode="training",
    )


def _assert_native_model_dtypes(model: torch.nn.Module) -> None:
    """Require float32 native computation and a float64 atomic reference table.

    Parameters
    ----------
    model : torch.nn.Module
        Native AIMNet2 model whose floating parameters and buffers are inspected.

    Raises
    ------
    ValueError
        If a floating tensor uses a dtype outside the capacity precision contract.
    """
    for name, value in (*model.named_parameters(), *model.named_buffers()):
        if not value.is_floating_point():
            continue
        expected = torch.float64 if name == "energy_head.reference" else torch.float32
        if value.dtype != expected:
            raise ValueError(f"native AIMNet2 tensor {name!r} must use {expected}")


def _assert_upstream_model_dtypes(model: torch.nn.Module) -> None:
    """Require all upstream AIMNet2 floating parameters and buffers to be float32.

    Parameters
    ----------
    model : torch.nn.Module
        Upstream model or compiled wrapper whose original module is inspected.

    Raises
    ------
    ValueError
        If any floating parameter or buffer is not float32.
    """
    base_model = getattr(model, "_orig_mod", model)
    tensors = (*base_model.named_parameters(), *base_model.named_buffers())
    for name, value in tensors:
        if not value.is_floating_point():
            continue
        if value.dtype != torch.float32:
            raise ValueError(f"upstream AIMNet2 tensor {name!r} must be float32")


def _float32_floating_tensors(data: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Cast floating calculator inputs to float32 while preserving index tensors.

    Parameters
    ----------
    data : dict[str, torch.Tensor]
        Prepared calculator input mapping.

    Returns
    -------
    dict[str, torch.Tensor]
        New mapping with each floating tensor cast to float32 and all other tensors
        reused without dtype changes.
    """
    return {
        name: value.to(dtype=torch.float32) if value.is_floating_point() else value
        for name, value in data.items()
    }


def _validation_outputs(
    mode: str,
    result: tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]
    | dict[str, float | list[float]],
) -> dict[str, float | list[float]]:
    """Flatten and validate the observables requested by one benchmark mode.

    Parameters
    ----------
    mode : str
        Capacity mode selecting energy, forces, and stress outputs.
    result : tuple or dict[str, float or list[float]]
        Energy/force/stress tuple for inference, or an already serialized
        training validation mapping returned unchanged.

    Returns
    -------
    dict[str, float or list[float]]
        Finite flattened observables requested by ``mode``.

    Raises
    ------
    ValueError
        If a requested output is absent or any tensor is empty or non-finite.
    """
    if mode == "training":
        if not isinstance(result, dict):
            raise ValueError("training validation outputs are missing")
        return result
    energy, forces, stress = result
    outputs: dict[str, float | list[float]] = {"energy": finite_flat(energy, "energy")}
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
    result: EFSResult, loss: torch.Tensor
) -> dict[str, float | list[float]]:
    """Serialize finite training outputs together with the scalar training loss.

    Parameters
    ----------
    result : EFSResult
        Named observables returned by the native or upstream training runner.
    loss : torch.Tensor
        Scalar loss produced by the validated optimizer update.

    Returns
    -------
    dict[str, float or list[float]]
        Flattened observable values plus the scalar ``training_loss``.

    Raises
    ------
    ValueError
        If any observable is empty or non-finite, or the loss is not a finite scalar.
    """
    outputs = {
        name: finite_flat(value, name)
        for name, value in (
            ("energy", result.energy),
            ("forces", result.forces),
            ("stress", result.stress),
        )
        if value is not None
    }
    if loss.numel() != 1 or not bool(torch.isfinite(loss)):
        raise ValueError("training_loss is missing or non-finite")
    outputs["training_loss"] = float(loss.item())
    return outputs


def _build_batch(request: dict[str, Any], cutoff: float, device: torch.device) -> SimpleNamespace:
    """Build a periodic alpha-quartz graph and its AIMNet neighbor-matrix form.

    Parameters
    ----------
    request : dict[str, Any]
        Point request containing atom count, charge, and optional spin multiplicity
        (at least 1; unset means singlet).
    cutoff : float
        Pair cutoff used to construct the periodic graph.
    device : torch.device
        Device receiving geometry and neighbor tensors.

    Returns
    -------
    types.SimpleNamespace
        Batch containing atom numbers, positions, cell, full-directed padded
        neighbor matrix, image shifts, neighbor counts, graph indices, charge, and
        spin.
    """
    graph = alpha_quartz_neighbor_graph(
        int(request["atom_count"]), cutoff, device=device, dtype=torch.float32
    )
    atomic_numbers, positions, cell = (
        graph.geometry.atomic_numbers,
        graph.geometry.positions,
        graph.geometry.cell,
    )
    neighbor_matrix, neighbor_matrix_shifts, num_neighbors = _coo_to_neighbor_matrix(
        graph.edge_index,
        graph.lattice_shifts,
        request["atom_count"],
    )
    spin_multiplicity = request.get("spin_multiplicity")
    if spin_multiplicity is None:
        spin_multiplicity = 1.0
    if spin_multiplicity < 1:
        raise ValueError(f"spin_multiplicity must be at least 1, got {spin_multiplicity}")
    return SimpleNamespace(
        atomic_numbers=atomic_numbers,
        positions=positions,
        neighbor_matrix=neighbor_matrix,
        neighbor_matrix_shifts=neighbor_matrix_shifts,
        num_neighbors=num_neighbors,
        cell=cell,
        batch_idx=torch.zeros(request["atom_count"], dtype=torch.int32, device=device),
        batch_ptr=torch.tensor([0, request["atom_count"]], dtype=torch.int32, device=device),
        charge=torch.tensor([request["charge"] or 0.0], dtype=torch.float32, device=device),
        spin=torch.tensor([spin_multiplicity - 1.0], dtype=torch.float32, device=device),
    )


def _coo_to_neighbor_matrix(
    coo: torch.Tensor,
    lattice_shifts: torch.Tensor,
    num_atoms: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Convert a full-directed COO graph to AIMNet's padded neighbor representation.

    Parameters
    ----------
    coo : torch.Tensor
        Directed edge indices with source and destination on the first axis.
    lattice_shifts : torch.Tensor
        Integer lattice-image shift for each COO edge.
    num_atoms : int
        Number of graph nodes, used for row count and padding sentinel.

    Returns
    -------
    tuple[torch.Tensor, torch.Tensor, torch.Tensor]
        Neighbor indices with shape ``(N, max_degree)``, matching integer shifts
        with shape ``(N, max_degree, 3)``, and per-atom neighbor counts with shape
        ``(N,)``.
    """
    source = coo[0].to(torch.int64)
    counts = torch.bincount(source, minlength=num_atoms)
    width = int(counts.max().item())
    neighbors = torch.full(
        (num_atoms, width),
        num_atoms,
        dtype=torch.int32,
        device=coo.device,
    )
    shifts = torch.zeros((num_atoms, width, 3), dtype=torch.int32, device=coo.device)
    offsets = torch.cumsum(counts, dim=0) - counts
    slots = torch.arange(source.numel(), device=coo.device) - offsets[source]
    neighbors[source, slots] = coo[1]
    shifts[source, slots] = lattice_shifts
    return neighbors, shifts, counts.to(dtype=torch.int32)


def _upstream_inputs(batch: SimpleNamespace) -> dict[str, torch.Tensor]:
    """Map a prepared periodic graph batch to public upstream AIMNet input keys.

    Parameters
    ----------
    batch : types.SimpleNamespace
        Prepared positions, atomic numbers, charge, spin, cell, and graph indices.

    Returns
    -------
    dict[str, torch.Tensor]
        Calculator input mapping using ``coord``, ``numbers``, ``charge``, ``mult``,
        ``cell``, ``pbc``, and ``mol_idx`` keys.
    """
    return {
        "coord": batch.positions,
        "numbers": batch.atomic_numbers,
        "charge": batch.charge,
        "mult": batch.spin + 1.0,
        "cell": batch.cell,
        "pbc": torch.ones((1, 3), dtype=torch.bool, device=batch.positions.device),
        "mol_idx": batch.batch_idx.to(torch.int64),
    }


def _versions(implementation: str, device: str | None = None) -> dict[str, str]:
    """Collect installed package versions relevant to one implementation path.

    Parameters
    ----------
    implementation : str
        ``upstream`` or ``native`` capacity implementation.
    device : str or None, optional
        Requested Torch device used for accelerator identity metadata.

    Returns
    -------
    dict[str, str]
        Available torch, Toolkit Ops, and selected model-package versions.
    """
    names = ["nvalchemi-toolkit-ops"]
    names.append("aimnet" if implementation == "upstream" else "nvalchemi_models")
    versions = runtime_versions(device)
    for name in names:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            continue
    return versions
