# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

"""Qualify UMA force- and stress-loss parameter gradients on alpha quartz."""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path
from typing import Any

import torch

from nvalchemi_models.models.uma import UMAModel
from nvalchemi_models.nn._geometry import (
    cartesian_shifts,
    deform_positions_and_cell,
    edge_vectors_and_distances,
)
from nvalchemi_models.potentials import PotentialRequest
from tools._qualification_identity import (
    build_qualification_identity,
)
from tools._qualification_report import write_qualification_report
from tools.conversion._uma_source_metadata import (
    qualification_source_provenance,
)
from tools.qualify_uma import (
    _build_fixed_graph,
    _make_fixture_systems,
    _native_input_batch,
)

_EXPECTED_NODES = 9
_EXPECTED_DIRECTED_EDGES = 650
_RTOL = 1.0e-3
_ATOL = 1.0e-5


def parse_args(arguments: list[str] | None = None) -> argparse.Namespace:
    """Parse a native checkpoint, qualification device, and JSON report path.

    Parameters
    ----------
    arguments : list[str] or None, optional
        Command-line arguments; ``None`` parses the process argument vector.

    Returns
    -------
    argparse.Namespace
        Parsed ``checkpoint``, ``device``, and ``output`` options.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args(arguments)


def _fixed_quartz_batch(model: UMAModel, device: torch.device) -> dict[str, torch.Tensor]:
    """Build the fixed nine-atom alpha-quartz batch for the ``omat`` task.

    Parameters
    ----------
    model : UMAModel
        Native model whose cutoff and public task table define the graph input.
    device : torch.device
        Device receiving the fixture and neighbor tensors.

    Returns
    -------
    dict[str, torch.Tensor]
        Canonical single-graph UMA input with nine atoms and the fixed directed
        neighbor graph.

    Raises
    ------
    RuntimeError
        If the fixture's atom or directed-edge counts change.
    ValueError
        If the model does not expose the public ``omat`` task.
    """
    system = _make_fixture_systems(device)["alpha_quartz_9"]
    graph = {**system, **_build_fixed_graph(system, model.config.cutoff)}
    atomic_numbers = graph["atomic_numbers"]
    if atomic_numbers.numel() != _EXPECTED_NODES:
        raise RuntimeError("alpha-quartz fixture must contain exactly nine atoms")
    if graph["edge_index"].shape[1] != _EXPECTED_DIRECTED_EDGES:
        raise RuntimeError(
            "alpha-quartz fixture graph changed: expected "
            f"{_EXPECTED_DIRECTED_EDGES} directed edges, got {graph['edge_index'].shape[1]}"
        )
    try:
        task_index = model.config.task_names.index("omat")
    except ValueError as error:
        raise ValueError("native UMA checkpoint has no public 'omat' task") from error

    batch = _native_input_batch(graph, task_index)
    # Use neutral singlet conditioning with explicit public spin 2S = 0.
    # Source-reference fixtures omit these fields to exercise task defaults.
    batch["charge"] = torch.zeros(1, dtype=torch.int32, device=device)
    batch["spin"] = torch.zeros(1, dtype=torch.int32, device=device)
    return batch


def _eager_conservative_outputs(
    model: UMAModel, batch: dict[str, torch.Tensor]
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute eager conservative energy, forces, and stress with parameter graphs.

    Parameters
    ----------
    model : UMAModel
        Native UMA model evaluated by the independent eager reference path.
    batch : dict[str, torch.Tensor]
        Canonical single-graph periodic UMA input batch.

    Returns
    -------
    tuple[torch.Tensor, torch.Tensor, torch.Tensor]
        Energy with shape ``(B,)``, forces with shape ``(N, 3)``, and stress with
        shape ``(B, 3, 3)``. The derivative graph remains available for parameter
        gradient comparisons.
    """
    positions = batch["positions"].detach().requires_grad_(True)
    strain = torch.zeros(
        (batch["batch_ptr"].shape[0] - 1, 3, 3),
        dtype=positions.dtype,
        device=positions.device,
        requires_grad=True,
    )
    deformed_positions, deformed_cell = deform_positions_and_cell(
        positions, batch["cell"], batch["batch_idx"], strain
    )
    edge_index = batch["edge_index"]
    cartesian = cartesian_shifts(
        batch["edge_shifts"], deformed_cell, edge_index, batch["batch_idx"]
    )
    edge_vectors, edge_distances = edge_vectors_and_distances(
        deformed_positions, edge_index, cartesian
    )
    outputs = model(
        {
            "atomic_numbers": batch["atomic_numbers"],
            "batch_idx": batch["batch_idx"],
            "batch_ptr": batch["batch_ptr"],
            "edge_index": edge_index,
            "edge_vectors": edge_vectors,
            "edge_distances": edge_distances,
            "charge": batch["charge"],
            "spin": batch["spin"],
            "task_index": batch["task_index"],
        }
    )
    energy = outputs["energy"].reshape(-1)
    position_gradient, strain_gradient = torch.autograd.grad(
        energy.sum(), (positions, strain), create_graph=True, retain_graph=True
    )
    forces = -position_gradient
    stress = strain_gradient / torch.det(batch["cell"]).abs().view(-1, 1, 1)
    return energy, forces, stress


def _gradient_comparison(
    compiled: tuple[torch.Tensor | None, ...],
    eager: tuple[torch.Tensor | None, ...],
    named_parameters: tuple[tuple[str, torch.nn.Parameter], ...],
) -> dict[str, Any]:
    """Compare compiled and eager gradients, including unused versus exact zero.

    Parameters
    ----------
    compiled : tuple[torch.Tensor or None, ...]
        Compiled-path gradients in the order of ``named_parameters``.
    eager : tuple[torch.Tensor or None, ...]
        Eager-path reference gradients in the same parameter order.
    named_parameters : tuple[tuple[str, torch.nn.Parameter], ...]
        Trainable parameter names and tensors associated with the compared gradients.

    Returns
    -------
    dict[str, Any]
        Report with the compared tensor count, ``None``/exact-zero equivalences,
        maximum absolute and relative L2 differences, failing parameter names, and
        an overall ``passed`` flag.
    """
    failures: list[dict[str, Any]] = []
    none_zero_equivalences: list[dict[str, str]] = []
    max_abs = 0.0
    squared_difference = 0.0
    squared_reference = 0.0
    compared = 0

    for (name, _parameter), compiled_gradient, eager_gradient in zip(
        named_parameters, compiled, eager, strict=True
    ):
        if compiled_gradient is None and eager_gradient is None:
            continue
        if compiled_gradient is None or eager_gradient is None:
            present = eager_gradient if compiled_gradient is None else compiled_gradient
            if present is not None and not bool(torch.isfinite(present).all()):
                failures.append({"name": name, "reason": "non-finite gradient"})
                continue
            if present is not None and torch.count_nonzero(present).item() == 0:
                none_zero_equivalences.append(
                    {
                        "name": name,
                        "compiled": "none" if compiled_gradient is None else "exact_zero",
                        "eager": "none" if eager_gradient is None else "exact_zero",
                    }
                )
                continue
            failures.append({"name": name, "reason": "None did not match an exact zero"})
            continue

        compiled_finite = bool(torch.isfinite(compiled_gradient).all())
        eager_finite = bool(torch.isfinite(eager_gradient).all())
        if not compiled_finite or not eager_finite:
            failures.append({"name": name, "reason": "non-finite gradient"})
            continue
        difference = (compiled_gradient - eager_gradient).detach().to(torch.float64)
        max_abs = max(max_abs, float(difference.abs().max().item()))
        squared_difference += float(difference.square().sum().item())
        squared_reference += float(eager_gradient.detach().to(torch.float64).square().sum().item())
        compared += 1
        if not torch.allclose(compiled_gradient, eager_gradient, rtol=_RTOL, atol=_ATOL):
            failures.append(
                {
                    "name": name,
                    "max_abs": float(difference.abs().max().item()),
                }
            )

    if not any(gradient is not None for gradient in compiled) or not any(
        gradient is not None for gradient in eager
    ):
        failures.append({"reason": "loss produced no parameter gradients"})
    relative_l2 = (
        math.sqrt(squared_difference / squared_reference)
        if squared_reference > 0.0
        else (0.0 if squared_difference == 0.0 else None)
    )
    return {
        "gradient_tensors_compared": compared,
        "none_exact_zero_equivalences": none_zero_equivalences,
        "max_abs": max_abs,
        "relative_l2": relative_l2,
        "failures": failures,
        "passed": not failures,
    }


def _deterministic_target(output: torch.Tensor) -> torch.Tensor:
    """Build a fixed nonzero MSE target independent of model predictions."""
    indices = torch.arange(1, output.numel() + 1, dtype=output.dtype, device=output.device)
    values = ((indices.remainder(7) - 3.0) * 0.031 + 0.071).reshape(output.shape)
    return values


def _output_comparison(compiled: torch.Tensor, eager: torch.Tensor) -> dict[str, Any]:
    """Check compiled and eager output shape, finiteness, and numerical agreement."""
    failures: list[dict[str, str]] = []
    if compiled.shape != eager.shape:
        failures.append({"reason": "output shape mismatch"})
        return {"max_abs": None, "failures": failures, "passed": False}
    if not bool(torch.isfinite(compiled).all()) or not bool(torch.isfinite(eager).all()):
        failures.append({"reason": "non-finite output"})
        return {"max_abs": None, "failures": failures, "passed": False}
    difference = (compiled.detach() - eager.detach()).abs()
    max_abs = float(difference.max().item()) if difference.numel() else 0.0
    if not torch.allclose(compiled, eager, rtol=_RTOL, atol=_ATOL):
        failures.append({"reason": "output tolerance exceeded", "max_abs": max_abs})
    return {"max_abs": max_abs, "failures": failures, "passed": not failures}


def _variant_comparison(
    compiled_output: torch.Tensor,
    eager_output: torch.Tensor,
    compiled_gradients: tuple[torch.Tensor | None, ...],
    eager_gradients: tuple[torch.Tensor | None, ...],
    named_parameters: tuple[tuple[str, torch.nn.Parameter], ...],
) -> dict[str, Any]:
    """Require both output and parameter-gradient agreement for one property."""
    output = _output_comparison(compiled_output, eager_output)
    gradients = _gradient_comparison(compiled_gradients, eager_gradients, named_parameters)
    return {
        "output": output,
        "gradients": gradients,
        "passed": output["passed"] and gradients["passed"],
    }


def _set_execution_failure(
    report: dict[str, Any], *, stage: str, error: Exception, variant: str | None = None
) -> None:
    """Attach one terminal execution failure while retaining completed work."""
    failure: dict[str, str] = {
        "stage": stage,
        "type": type(error).__name__,
        "message": str(error),
    }
    if variant is not None:
        failure["gradient_variant"] = variant
    report["failure"] = failure
    report["passed"] = False


def _run_qualification(checkpoint: Path, device: torch.device) -> dict[str, Any]:
    """Compare fullgraph force/stress training gradients with the eager model path.

    Parameters
    ----------
    checkpoint : pathlib.Path
        Local native UMA checkpoint to qualify.
    device : torch.device
        Device for model construction, graph execution, and gradient comparison.

    Returns
    -------
    dict[str, Any]
        Qualification report containing output differences, gradient metrics,
        fixture metadata, runtime identity, timing, and pass status.
    """
    report: dict[str, Any] = {
        "checkpoint": str(checkpoint),
        "device": str(device),
        "runner": "UMAModel.make_training_runner",
        "oracle": "eager public UMAModel geometry and autograd path",
        "tolerances": {"rtol": _RTOL, "atol": _ATOL},
        "variants": {},
        "elapsed_seconds": 0.0,
        "peak_allocated_bytes": None,
        "peak_reserved_bytes": None,
        "passed": False,
    }
    stage: str = "runtime_setup"
    variant: str | None = None
    variants: dict[str, Any] = {}
    start: float | None = None
    try:
        report["checkpoint"] = str(checkpoint.resolve())
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.set_float32_matmul_precision("highest")
        report.update(
            {
                "torch_version": torch.__version__,
                "torch_cuda_version": torch.version.cuda,
                "torch_git_version": torch.version.git_version,
            }
        )

        stage = "native_checkpoint_loading"
        model = UMAModel.from_checkpoint(checkpoint, device=device)
        model.eval()

        stage = "qualification_fixture_preparation"
        batch = _fixed_quartz_batch(model, device)
        fixture_identity = {
            "name": "distorted alpha_quartz_primitive",
            "atoms": int(batch["atomic_numbers"].numel()),
            "directed_edges": int(batch["edge_index"].shape[1]),
            "graphs": int(batch["batch_ptr"].numel() - 1),
            "task": "omat",
            "charge": int(batch["charge"].item()),
            "spin": int(batch["spin"].item()),
        }
        provenance = model._source_provenance
        if not isinstance(provenance, dict):
            provenance = {}
        source_identity = qualification_source_provenance(provenance)

        stage = "qualification_identity"
        identity = build_qualification_identity(
            root=Path(__file__).resolve().parents[1],
            checkpoint=checkpoint,
            source=None,
            source_provenance=source_identity,
            device=str(device),
            fixture=fixture_identity,
            tasks={"training": "omat", "properties": ["forces", "stress"]},
            tolerances={"rtol": _RTOL, "atol": _ATOL},
            environment={
                "python": sys.version.split()[0],
                "torch": torch.__version__,
                "torch_cuda_version": torch.version.cuda,
                "torch_git_version": torch.version.git_version,
            },
        )
        report["identity"] = identity
        report["fixture"] = fixture_identity

        stage = "native_device_identity"
        if device.type == "cuda":
            device_index = torch.cuda.current_device() if device.index is None else device.index
            identity["native_device_identity"] = {
                "resolved": f"cuda:{device_index}",
                "name": torch.cuda.get_device_name(device_index),
                "capability": list(torch.cuda.get_device_capability(device_index)),
            }

        stage = "training_admission"
        named_parameters = tuple(
            (name, parameter)
            for name, parameter in model.named_parameters()
            if parameter.requires_grad
        )
        if not named_parameters:
            raise ValueError("native UMA checkpoint has no trainable parameters")
        report.update(
            {
                "device_identity": identity.get("native_device_identity"),
                "model_mode": "eval",
                "tf32": False,
                "float32_matmul_precision": "highest",
                "trainable_parameter_count": len(named_parameters),
                "loss_target": "deterministic nonzero force/stress targets",
            }
        )
        if identity["identity_failures"]:
            return report

        stage = "training_runner_creation"
        training_runner = model.make_training_runner(
            batch,
            PotentialRequest(("forces", "stress")),
        )

        stage = "gradient_runner_setup"
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
        start = time.monotonic()
        for output_index, loss_name in ((1, "forces"), (2, "stress")):
            variant = loss_name
            stage = f"compiled_gradient:{loss_name}"
            compiled_outputs = training_runner(batch)
            compiled_output = compiled_outputs[loss_name]
            compiled_target = _deterministic_target(compiled_output)
            compiled_loss = (compiled_output - compiled_target).square().mean()
            compiled_gradients = torch.autograd.grad(
                compiled_loss,
                tuple(parameter for _, parameter in named_parameters),
                allow_unused=True,
            )

            stage = f"eager_gradient:{loss_name}"
            eager_outputs = _eager_conservative_outputs(model, batch)
            eager_output = eager_outputs[output_index]
            eager_target = _deterministic_target(eager_output)
            eager_loss = (eager_output - eager_target).square().mean()
            eager_gradients = torch.autograd.grad(
                eager_loss,
                tuple(parameter for _, parameter in named_parameters),
                allow_unused=True,
            )

            stage = f"gradient_comparison:{loss_name}"
            variants[loss_name] = _variant_comparison(
                compiled_output,
                eager_output,
                compiled_gradients,
                eager_gradients,
                named_parameters,
            )
            report["variants"] = variants

        variant = None
        stage = "gradient_completion"
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            report["peak_allocated_bytes"] = torch.cuda.max_memory_allocated(device)
            report["peak_reserved_bytes"] = torch.cuda.max_memory_reserved(device)
        report["elapsed_seconds"] = time.monotonic() - start
        report["passed"] = (
            all(result["passed"] for result in variants.values())
            and not identity["identity_failures"]
        )
        return report
    except Exception as error:
        report["variants"] = variants
        if start is not None:
            report["elapsed_seconds"] = time.monotonic() - start
        _set_execution_failure(report, stage=stage, error=error, variant=variant)
        return report


def main(arguments: list[str] | None = None) -> int:
    """Run force/stress gradient qualification and write its machine-readable report.

    Parameters
    ----------
    arguments : list[str] or None, optional
        Command-line arguments; ``None`` parses the process argument vector.

    Returns
    -------
    int
        Zero when both gradient comparisons pass; one otherwise.

    Raises
    ------
    FileNotFoundError
        If the native checkpoint does not exist.
    """
    args = parse_args(arguments)
    if not args.checkpoint.is_file():
        raise FileNotFoundError(args.checkpoint)
    report: dict[str, Any] = {
        "checkpoint": str(args.checkpoint),
        "device": args.device,
        "runner": "UMAModel.make_training_runner",
        "oracle": "eager public UMAModel geometry and autograd path",
        "tolerances": {"rtol": _RTOL, "atol": _ATOL},
        "variants": {},
        "elapsed_seconds": 0.0,
        "peak_allocated_bytes": None,
        "peak_reserved_bytes": None,
        "passed": False,
    }
    try:
        device = torch.device(args.device)
        if device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA qualification requested but unavailable")
        report = _run_qualification(args.checkpoint, device)
    except Exception as error:
        _set_execution_failure(report, stage="runtime_setup", error=error)
    write_qualification_report(args.output, report, allow_nan=False)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
