# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

"""Compare a converted UMA checkpoint with its trusted FairChem source.

Qualification requires public ``omol`` and ``omat`` tasks and stress
supervision for ``omat``. It checks energy and forces for every public task,
including ``omc``, stress only for supervised tasks, and an OMAT strain stencil.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import tempfile
from pathlib import Path
from typing import Any

import torch

from nvalchemi_models.geometry import coo_geometry
from nvalchemi_models.models.uma import UMAModel
from nvalchemi_models.potentials import PotentialRequest
from tools._qualification_identity import (
    build_qualification_identity,
)
from tools._qualification_report import write_qualification_report
from tools._workloads import alpha_quartz_primitive
from tools.conversion._uma_source_metadata import (
    qualification_source_provenance,
    stress_supervised_tasks,
)
from tools.converter._process import run_upstream

_ROOT = Path(__file__).resolve().parents[1]
_REFERENCE_WORKER = _ROOT / "tools" / "conversion" / "_uma_reference_worker.py"
_STRESS_COMPONENT_INDICES = {
    "xx": (0, 0),
    "yy": (1, 1),
    "zz": (2, 2),
    "yz": (1, 2),
    "xz": (0, 2),
    "xy": (0, 1),
}
_STRESS_COMPONENTS = tuple(_STRESS_COMPONENT_INDICES)
_DEFAULT_CONDITIONING_TASKS = ("omol", "omat")
_TOLERANCES = {
    "energy_max_abs": 1.0e-3,
    "energy_rms_abs": 1.0e-3,
    "force_relative_rms": 1.0e-3,
    "near_zero_force_reference_rms": 1.0e-5,
    "near_zero_force_max_abs": 1.0e-5,
    "stress_max_abs": 1.0e-3,
    "stress_rms_abs": 1.0e-4,
    "stress_fd_max_abs": 5.0e-3,
    "stress_fd_rms_abs": 2.0e-3,
}


def parse_args(arguments: list[str] | None = None) -> argparse.Namespace:
    """Parse source/native checkpoints, isolated interpreter, and report options.

    Parameters
    ----------
    arguments : list[str] or None, optional
        Command-line arguments; ``None`` parses the process argument vector.

    Returns
    -------
    argparse.Namespace
        Parsed source, checkpoint, upstream interpreter, device, report, and work
        directory settings.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument(
        "--upstream-python", type=Path, default=Path(".venvs/upstream/uma/bin/python")
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--work-dir", type=Path, default=Path(tempfile.gettempdir()) / "uma-qualification"
    )
    return parser.parse_args(arguments)


def _make_fixture_systems(device: torch.device) -> dict[str, dict[str, torch.Tensor]]:
    """Create the fixed water and distorted alpha-quartz qualification systems.

    Parameters
    ----------
    device : torch.device
        Device receiving the fixture tensors.

    Returns
    -------
    dict[str, dict[str, torch.Tensor]]
        H2O and alpha_quartz_9 with explicit charge 0 and singlet 2S=0. Separate
        default-conditioning cases reuse H2O with charge and spin omitted.
    """
    h2o = {
        "atomic_numbers": torch.tensor((8, 1, 1), dtype=torch.int32),
        "positions": torch.tensor(
            ((0.0, 0.0, 0.0), (0.96, 0.0, 0.0), (-0.24, 0.93, 0.0)),
            dtype=torch.float32,
        ),
        "cell": torch.eye(3, dtype=torch.float32).mul_(20.0),
        "pbc": torch.zeros(3, dtype=torch.bool),
        "charge": torch.tensor(0, dtype=torch.int32),
        "spin": torch.tensor(0, dtype=torch.int32),
    }

    base = alpha_quartz_primitive(device=torch.device("cpu"), dtype=torch.float64)
    displacement = 0.01 * torch.sin(torch.arange(27, dtype=torch.float64).reshape(9, 3) + 1.0)
    quartz = {
        "atomic_numbers": base.atomic_numbers.to(dtype=torch.int32),
        "positions": (base.positions + displacement).to(dtype=torch.float32),
        "cell": base.cell.to(dtype=torch.float32),
        "pbc": torch.ones(3, dtype=torch.bool),
        "charge": torch.tensor(0, dtype=torch.int32),
        "spin": torch.tensor(0, dtype=torch.int32),
    }
    return {
        name: {key: value.to(device=device) for key, value in values.items()}
        for name, values in (("h2o", h2o), ("alpha_quartz_9", quartz))
    }


def _build_fixed_graph(system: dict[str, torch.Tensor], cutoff: float) -> dict[str, torch.Tensor]:
    """Build the fixture's directed neighbor graph through the public Toolkit API.

    Parameters
    ----------
    system : dict[str, torch.Tensor]
        One fixture with atomic numbers, positions, cell, and periodicity.
    cutoff : float
        UMA radial cutoff passed to the Toolkit neighbor-list operation.

    Returns
    -------
    dict[str, torch.Tensor]
        Canonical ``edge_index[2,E]`` and lattice ``shifts[E,3]``.

    Raises
    ------
    RuntimeError
        If the fixed fixture unexpectedly has no directed edges.
    """
    from nvalchemiops.torch.neighbors import neighbor_list
    from nvalchemiops.torch.neighbors.neighbor_utils import (
        get_neighbor_list_from_neighbor_matrix,
    )

    numbers = system["atomic_numbers"]
    positions = system["positions"]
    ptr = torch.tensor((0, numbers.numel()), dtype=torch.int32, device=positions.device)
    matrix, counts, matrix_shifts = neighbor_list(
        positions,
        cutoff,
        cell=system["cell"].unsqueeze(0),
        pbc=system["pbc"].reshape(1, 3),
        batch_ptr=ptr,
        fill_value=numbers.numel(),
        method="batch_naive",
    )
    edges, _neighbor_ptr, shifts = get_neighbor_list_from_neighbor_matrix(
        matrix,
        counts,
        matrix_shifts,
        fill_value=numbers.numel(),
    )
    if edges.shape[1] == 0:
        raise RuntimeError("qualification fixture unexpectedly has no edges")
    return {"edge_index": edges, "shifts": shifts}


def _to_fixture_json(
    systems: dict[str, dict[str, torch.Tensor]],
    cutoff: float,
    config: Any,
    stress_tasks: tuple[str, ...],
) -> tuple[dict[str, Any], dict[str, dict[str, torch.Tensor]]]:
    """Serialize source-worker graphs and retain matching native graph tensors.

    Parameters
    ----------
    systems : dict[str, dict[str, torch.Tensor]]
        Named fixed systems produced by :func:`_make_fixture_systems`.
    cutoff : float
        Radial cutoff used to construct each directed graph.
    config : Any
        Native UMA config providing public-task and stress-task names.

    Returns
    -------
    tuple[dict[str, Any], dict[str, dict[str, torch.Tensor]]]
        JSON-compatible source fixtures, including fixed-graph strain-stencil
        inputs, and native tensors keyed by fixture name.
    """
    graphs: dict[str, Any] = {}
    native: dict[str, dict[str, torch.Tensor]] = {}
    _validate_qualification_prerequisites(config, stress_tasks)
    for graph_name, system in systems.items():
        graph = _build_fixed_graph(system, cutoff)
        edges = graph["edge_index"].to(torch.int32)
        shifts = graph["shifts"].to(torch.int32)
        native[graph_name] = {**system, **graph}
        fixture_graph = {
            "atomic_numbers": system["atomic_numbers"].cpu().tolist(),
            "positions": system["positions"].cpu().tolist(),
            "cell": system["cell"].cpu().tolist(),
            "pbc": system["pbc"].cpu().tolist(),
            "native_edge_index": edges.cpu().tolist(),
            "source_edge_index": edges.flip(0).cpu().tolist(),
            "shifts": shifts.cpu().tolist(),
        }
        fixture_graph.update(
            {name: int(system[name].item()) for name in ("charge", "spin") if name in system}
        )
        graphs[graph_name] = fixture_graph

    fd_graphs: dict[str, dict[str, Any]] = {}
    h = 1.0e-3
    quartz = systems["alpha_quartz_9"]
    base_positions = quartz["positions"]
    base_cell = quartz["cell"]
    identity = torch.eye(3, dtype=base_positions.dtype, device=base_positions.device)
    for component in _STRESS_COMPONENTS:
        i, j = _STRESS_COMPONENT_INDICES[component]
        direction = torch.zeros((3, 3), dtype=base_positions.dtype, device=base_positions.device)
        if i == j:
            direction[i, j] = 1.0
        else:
            direction[i, j] = direction[j, i] = 0.5
        fd_graphs["alpha_quartz_9"] = fd_graphs.get("alpha_quartz_9", {})
        for sign, suffix in ((1.0, "plus"), (-1.0, "minus")):
            deformation = identity + sign * h * direction
            deformed = {
                **quartz,
                "positions": base_positions @ deformation,
                "cell": base_cell @ deformation,
            }
            fd_graph = {
                "atomic_numbers": deformed["atomic_numbers"].cpu().tolist(),
                "positions": deformed["positions"].cpu().tolist(),
                "cell": deformed["cell"].cpu().tolist(),
                "pbc": deformed["pbc"].cpu().tolist(),
                "native_edge_index": graphs["alpha_quartz_9"]["native_edge_index"],
                "source_edge_index": graphs["alpha_quartz_9"]["source_edge_index"],
                "shifts": graphs["alpha_quartz_9"]["shifts"],
            }
            fd_graph.update(
                {
                    name: int(deformed[name].item())
                    for name in ("charge", "spin")
                    if name in deformed
                }
            )
            fd_graphs["alpha_quartz_9"][f"{component}_{suffix}"] = fd_graph

    fixture = {
        "task_names": list(config.task_names),
        "default_conditioning_tasks": list(_DEFAULT_CONDITIONING_TASKS),
        "stress_tasks": list(stress_tasks),
        "finite_difference_task": "omat",
        "graphs": graphs,
        "finite_difference_graphs": fd_graphs,
        "finite_difference_step": h,
    }
    return fixture, native


def _validate_qualification_prerequisites(config: Any, stress_tasks: tuple[str, ...]) -> None:
    """Check the fixed public-task and supervised-stress cases used by this qualifier."""
    missing_default_tasks = tuple(
        task for task in _DEFAULT_CONDITIONING_TASKS if task not in config.task_names
    )
    if missing_default_tasks:
        raise ValueError(
            "UMA qualification requires public tasks "
            f"{_DEFAULT_CONDITIONING_TASKS}; missing {missing_default_tasks}"
        )
    if "omat" not in stress_tasks:
        raise ValueError("UMA qualification requires stress supervision for the 'omat' task")


def _native_input_batch(
    graph: dict[str, torch.Tensor],
    task_index: int,
) -> dict[str, torch.Tensor]:
    """Pack one graph into the public native UMA predictor input mapping.

    Parameters
    ----------
    graph : dict[str, torch.Tensor]
        Fixture system with atomic, periodic, and directed-neighbor tensors.
    task_index : int
        Index of the public task to use for prediction.

    Returns
    -------
    dict[str, torch.Tensor]
        Single-graph native batch with atom pointers, canonical integer shifts,
        cell, any explicit charge or spin fields, and scalar task index.
    """
    numbers = graph["atomic_numbers"].to(torch.int32)
    n_atoms = numbers.numel()
    batch = {
        "atomic_numbers": numbers,
        "positions": graph["positions"],
        "edge_index": graph["edge_index"].to(torch.int32),
        "edge_shifts": graph["shifts"].to(torch.int32),
        "batch_idx": torch.zeros(n_atoms, dtype=torch.int32, device=numbers.device),
        "batch_ptr": torch.tensor((0, n_atoms), dtype=torch.int32, device=numbers.device),
        "cell": graph["cell"].reshape(1, 3, 3),
        "pbc": graph["pbc"].reshape(1, 3),
        "task_index": torch.tensor(task_index, dtype=torch.int32, device=numbers.device),
    }
    for name in ("charge", "spin"):
        if name in graph:
            batch[name] = graph[name].reshape(1).to(torch.int32)
    return batch


def _native_energy(model: UMAModel, graph: dict[str, torch.Tensor], task_index: int) -> float:
    """Evaluate total energy for one fixed graph with gradients disabled.

    Parameters
    ----------
    model : UMAModel
        Native UMA model used by the finite-difference stress stencil.
    graph : dict[str, torch.Tensor]
        Fixed graph and system tensors for one stencil point.
    task_index : int
        Public task index used by the model.

    Returns
    -------
    float
        Scalar total energy for the graph.
    """
    batch = _native_input_batch(graph, task_index)
    with torch.no_grad():
        inputs, _geometry = coo_geometry(batch)
        total_energy = model(inputs)["energy"]
    return float(total_energy.detach().reshape(-1)[0].cpu().item())


def _metric(reference: list[float], actual: torch.Tensor | list[float]) -> dict[str, float]:
    """Measure absolute and relative RMS error between source and native values.

    Parameters
    ----------
    reference : list[float]
        Flattened source output values.
    actual : torch.Tensor or list[float]
        Native output values compared after detaching and flattening.

    Returns
    -------
    dict[str, float]
        ``max_abs``, ``rms_abs``, ``relative_rms``, and ``reference_rms`` metrics.

    Raises
    ------
    ValueError
        If values are nonfinite or their flattened shapes differ.
    """
    target = torch.as_tensor(reference, dtype=torch.float64, device="cpu").reshape(-1)
    observed = torch.as_tensor(actual).detach().to(device="cpu", dtype=torch.float64).reshape(-1)
    if (
        target.shape != observed.shape
        or not torch.isfinite(target).all()
        or not torch.isfinite(observed).all()
    ):
        raise ValueError("source and native outputs must be finite and have matching shapes")
    difference = observed - target
    rms_target = torch.linalg.vector_norm(target) / math.sqrt(max(target.numel(), 1))
    rms_difference = torch.linalg.vector_norm(difference) / math.sqrt(max(target.numel(), 1))
    relative_rms = rms_difference / max(float(rms_target), 1.0e-12)
    return {
        "max_abs": float(difference.abs().max().item()) if difference.numel() else 0.0,
        "rms_abs": float(rms_difference.item()),
        "relative_rms": float(relative_rms),
        "reference_rms": float(rms_target.item()),
    }


def _energy_passes(metric: dict[str, float]) -> bool:
    return (
        metric["max_abs"] <= _TOLERANCES["energy_max_abs"]
        and metric["rms_abs"] <= _TOLERANCES["energy_rms_abs"]
    )


def _force_passes(metric: dict[str, float]) -> bool:
    if metric["reference_rms"] < _TOLERANCES["near_zero_force_reference_rms"]:
        return metric["max_abs"] <= _TOLERANCES["near_zero_force_max_abs"]
    return metric["relative_rms"] <= _TOLERANCES["force_relative_rms"]


def _stress_passes(metric: dict[str, float]) -> bool:
    return (
        metric["max_abs"] <= _TOLERANCES["stress_max_abs"]
        and metric["rms_abs"] <= _TOLERANCES["stress_rms_abs"]
    )


def _fd_stress_passes(metric: dict[str, float]) -> bool:
    return (
        metric["max_abs"] <= _TOLERANCES["stress_fd_max_abs"]
        and metric["rms_abs"] <= _TOLERANCES["stress_fd_rms_abs"]
    )


def _finite_difference_stress(
    values: dict[str, float], *, volume: float, step: float
) -> list[float]:
    """Assemble a symmetric 3 by 3 stress from central energy differences.

    Parameters
    ----------
    values : dict[str, float]
        Plus/minus energies keyed by Voigt component and stencil direction.
    volume : float
        Undeformed cell volume used to convert energy derivatives to stress.
    step : float
        Dimensionless strain magnitude used by each central difference.

    Returns
    -------
    list[float]
        Nine row-major stress components with off-diagonal terms mirrored.
    """
    result = [0.0] * 9
    for name in _STRESS_COMPONENTS:
        derivative = (values[f"{name}_plus"] - values[f"{name}_minus"]) / (2.0 * step * volume)
        i, j = _STRESS_COMPONENT_INDICES[name]
        result[3 * i + j] = derivative
        result[3 * j + i] = derivative
    return result


def _run_reference(
    *, source: Path, python: Path, fixture_path: Path, output_path: Path, device: str
) -> dict[str, Any]:
    """Run the FairChem reference worker in its isolated interpreter.

    Parameters
    ----------
    source : pathlib.Path
        Trusted local FairChem checkpoint.
    python : pathlib.Path
        Isolated interpreter containing the matching FairChem runtime.
    fixture_path : pathlib.Path
        JSON input containing the fixed source/native graph fixtures.
    output_path : pathlib.Path
        Worker output file containing source predictions and runtime identity.
    device : str
        Requested source inference device.

    Returns
    -------
    dict[str, Any]
        Parsed reference output document.

    Raises
    ------
    CalledProcessError
        If the isolated reference worker exits unsuccessfully.
    ValueError
        If the worker output is not valid JSON.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    run_upstream(
        python,
        entry=f"{_REFERENCE_WORKER}:extract",
        job={
            "source": str(source.resolve()),
            "output_dir": str(output_path.parent.resolve()),
            "options": {
                "graphs": str(fixture_path.resolve()),
                "device": device,
                "output_name": output_path.name,
            },
        },
        work_dir=output_path.parent,
    )
    return json.loads(output_path.read_text())


def _write_identity_failure(
    output: Path,
    identity: dict[str, Any],
    *,
    device: torch.device,
    tasks: list[str],
) -> int:
    """Write a machine-readable preflight failure before model execution."""
    report = {
        "identity": identity,
        "device": str(device),
        "task_order": tasks,
        "tolerances": dict(_TOLERANCES),
        "passed": False,
    }
    write_qualification_report(output, report)
    return 1


def _write_execution_failure(
    output: Path,
    report: dict[str, Any],
    *,
    stage: str,
    error: Exception,
    graph: str | None = None,
    task: str | None = None,
    component: str | None = None,
) -> int:
    """Persist a terminal execution or numerical failure with captured identity."""
    failure: dict[str, str] = {
        "stage": stage,
        "type": type(error).__name__,
        "message": str(error),
    }
    failure.update(
        {
            name: value
            for name, value in (("graph", graph), ("task", task), ("component", component))
            if value is not None
        }
    )
    report["failure"] = failure
    report["passed"] = False
    write_qualification_report(output, report)
    return 1


def _build_native_identity(
    model: UMAModel, source: Path, checkpoint: Path, device: torch.device
) -> tuple[dict[str, Any], dict[str, Any], tuple[str, ...]]:
    """Admit the loaded checkpoint identity before creating source fixtures."""
    raw_provenance = model._source_provenance
    if not isinstance(raw_provenance, dict):
        raw_provenance = {}
    source_provenance = qualification_source_provenance(raw_provenance)
    stress_tasks = stress_supervised_tasks(raw_provenance, public_tasks=model.config.task_names)
    source_provenance["stress_supervised_tasks"] = list(stress_tasks)
    native_environment = {
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "torch_cuda_version": torch.version.cuda,
        "torch_git_version": torch.version.git_version,
    }
    identity = build_qualification_identity(
        root=_ROOT,
        checkpoint=checkpoint,
        source=source,
        source_provenance=source_provenance,
        device=str(device),
        fixture={
            "name": "H2O and distorted alpha_quartz_9",
            "cutoff": model.config.cutoff,
            "graphs": {
                "h2o": {"atoms": 3, "pbc": [False, False, False]},
                "alpha_quartz_9": {"atoms": 9, "pbc": [True, True, True]},
            },
            "stress_stencil": {
                "task": "omat",
                "strain_step": 1.0e-3,
                "fixed_graph": True,
            },
        },
        tasks={
            "public": list(model.config.task_names),
            "stress_supervised": list(stress_tasks),
            "conditioning_defaults": list(_DEFAULT_CONDITIONING_TASKS),
        },
        tolerances=_TOLERANCES,
        environment={"native": native_environment},
    )
    return identity, source_provenance, stress_tasks


def _native_device_identity(device: torch.device) -> dict[str, Any] | None:
    """Collect the CUDA device descriptor after checkpoint identity is available."""
    if device.type != "cuda":
        return None
    device_index = torch.cuda.current_device() if device.index is None else device.index
    return {
        "resolved": f"cuda:{device_index}",
        "name": torch.cuda.get_device_name(device_index),
        "capability": list(torch.cuda.get_device_capability(device_index)),
    }


def _execute_reference_stage(
    *,
    args: argparse.Namespace,
    fixture_path: Path,
    reference_path: Path,
    report: dict[str, Any],
    identity: dict[str, Any],
) -> dict[str, Any] | None:
    """Run the isolated FairChem worker and attach its verified runtime identity."""
    try:
        source_output = _run_reference(
            source=args.source,
            python=args.upstream_python,
            fixture_path=fixture_path,
            output_path=reference_path,
            device=args.device,
        )
    except Exception as error:
        _write_execution_failure(
            args.output, report, stage="fairchem_reference_execution", error=error
        )
        return None
    try:
        identity["source_runtime"] = {
            name: source_output.get(name)
            for name in (
                "torch_version",
                "torch_cuda_version",
                "torch_git_version",
                "fairchem_core_version",
            )
        }
        identity["source_device_identity"] = source_output.get("device_identity")
        report.update(
            {
                "source_torch_version": source_output["torch_version"],
                "source_torch_cuda_version": source_output["torch_cuda_version"],
                "source_torch_git_version": source_output["torch_git_version"],
                "source_fairchem_core_version": source_output["fairchem_core_version"],
                "source_device_identity": source_output["device_identity"],
            }
        )
        if source_output.get("source_sha256") != identity["source_artifact"]["sha256"]:
            identity["identity_failures"].append(
                "FairChem reference worker source SHA-256 does not match supplied source identity"
            )
            raise ValueError(identity["identity_failures"][-1])
    except Exception as error:
        _write_execution_failure(
            args.output,
            report,
            stage="fairchem_reference_identity",
            error=error,
        )
        return None
    return source_output


def _compare_native_outputs(
    model: UMAModel,
    native_graphs: dict[str, dict[str, torch.Tensor]],
    source_output: dict[str, Any],
    task_indices: dict[str, int],
    stress_tasks: tuple[str, ...],
    report: dict[str, Any],
    output: Path,
) -> dict[str, dict[str, dict[str, Any]]] | None:
    """Run the fixed native predictor over every graph/task and record comparisons."""
    stage: str = "native_runner_creation"
    graph_name: str | None = None
    task: str | None = None
    try:
        predictor = model.make_predictor(
            _native_input_batch(native_graphs["h2o"], task_indices[model.config.task_names[0]]),
            PotentialRequest(("energy", "forces", "stress")),
        )

        native_results: dict[str, dict[str, dict[str, Any]]] = {}
        for graph_name, graph in native_graphs.items():
            task = None
            stage = f"native_output:{graph_name}:metadata"
            report["graphs"][graph_name] = {
                "atoms": int(graph["atomic_numbers"].numel()),
                "directed_edges": int(graph["edge_index"].shape[1]),
                "tasks": {},
            }
            native_results[graph_name] = {}
            for task in model.config.task_names:
                stage = f"native_output:{graph_name}:{task}:execution"
                outputs = predictor(_native_input_batch(graph, task_indices[task]))
                energy = outputs["energy"].detach().reshape(-1)
                forces = outputs["forces"].detach()
                stress = outputs["stress"].detach().reshape(-1)

                stage = f"native_output:{graph_name}:{task}:reference"
                reference = source_output["graphs"][graph_name][task]
                energy_reference = reference["energy"]

                stage = f"native_output:{graph_name}:{task}:energy"
                energy_metric = _metric(energy_reference, energy)
                energy_metric["passed"] = _energy_passes(energy_metric)
                measured: dict[str, Any] = {"energy": energy_metric}
                report["graphs"][graph_name]["tasks"][task] = measured

                stage = f"native_output:{graph_name}:{task}:forces"
                force_reference = reference["forces"]
                forces_metric = _metric(force_reference, forces)
                forces_metric["passed"] = _force_passes(forces_metric)
                measured["forces"] = forces_metric
                native_results[graph_name][task] = {
                    "energy": energy,
                    "forces": forces,
                    "stress": stress if task in stress_tasks else None,
                }

                if task in stress_tasks:
                    stage = f"native_output:{graph_name}:{task}:stress"
                    if "stress" not in reference:
                        raise ValueError(f"trained stress output is missing for task {task!r}")
                    stress_metric = _metric(reference["stress"], stress)
                    stress_metric["passed"] = _stress_passes(stress_metric)
                    measured["stress"] = stress_metric
        return native_results
    except Exception as error:
        _write_execution_failure(
            output,
            report,
            stage=stage,
            error=error,
            graph=graph_name,
            task=task,
        )
        return None


def _compare_conditioning_defaults(
    model: UMAModel,
    h2o_graph: dict[str, torch.Tensor],
    source_output: dict[str, Any],
    task_indices: dict[str, int],
    device: torch.device,
    report: dict[str, Any],
    output: Path,
) -> bool:
    """Compare native omitted-conditioning behavior with the two source defaults."""
    stage: str = "conditioning_defaults:input_preparation"
    task: str | None = None
    try:
        h2o_defaults = {
            name: value for name, value in h2o_graph.items() if name not in ("charge", "spin")
        }
        defaults_batch = _native_input_batch(h2o_defaults, task_indices["omol"])

        stage = "conditioning_defaults:runner_creation"
        defaults_predictor = model.make_predictor(
            defaults_batch, PotentialRequest(("energy", "forces"))
        )
        for task in _DEFAULT_CONDITIONING_TASKS:
            stage = f"conditioning_defaults:{task}:input_preparation"
            task_batch = {
                **defaults_batch,
                "task_index": torch.tensor(task_indices[task], dtype=torch.int32, device=device),
            }

            stage = f"conditioning_defaults:{task}:execution"
            outputs = defaults_predictor(task_batch)

            stage = f"conditioning_defaults:{task}:outputs"
            reference = source_output["conditioning_defaults"][task]
            energy_reference = reference["energy"]
            energy = outputs["energy"].detach().reshape(-1)

            stage = f"conditioning_defaults:{task}:energy"
            energy_metric = _metric(energy_reference, energy)
            energy_metric["passed"] = _energy_passes(energy_metric)
            measured: dict[str, Any] = {"energy": energy_metric}
            report["conditioning_defaults"][task] = measured

            stage = f"conditioning_defaults:{task}:outputs"
            force_reference = reference["forces"]
            forces = outputs["forces"].detach()

            stage = f"conditioning_defaults:{task}:forces"
            forces_metric = _metric(force_reference, forces)
            forces_metric["passed"] = _force_passes(forces_metric)
            measured["forces"] = forces_metric
        return True
    except Exception as error:
        _write_execution_failure(
            output,
            report,
            stage=stage,
            error=error,
            task=task,
        )
        return False


def _compare_finite_difference_stress(
    model: UMAModel,
    quartz: dict[str, torch.Tensor],
    source_output: dict[str, Any],
    native_results: dict[str, dict[str, dict[str, Any]]],
    task_index: int,
    device: torch.device,
    report: dict[str, Any],
    output: Path,
) -> bool:
    """Run the fixed stress stencil and compare native and source stress paths."""
    stage: str = "finite_difference:reference"
    component: str | None = None
    try:
        fd_reference = source_output["finite_difference"]["alpha_quartz_9"]
        fd_native: dict[str, float] = {}
        for component in _STRESS_COMPONENTS:
            stage = f"finite_difference:{component}:setup"
            i, j = _STRESS_COMPONENT_INDICES[component]
            direction = torch.zeros((3, 3), dtype=quartz["positions"].dtype, device=device)
            if i == j:
                direction[i, j] = 1.0
            else:
                direction[i, j] = direction[j, i] = 0.5
            for sign, suffix in ((1.0, "plus"), (-1.0, "minus")):
                stage = f"finite_difference:{component}_{suffix}"
                deformation = torch.eye(3, dtype=direction.dtype, device=device)
                deformation = deformation + sign * 1.0e-3 * direction
                deformed_graph = {
                    **quartz,
                    "positions": quartz["positions"] @ deformation,
                    "cell": quartz["cell"] @ deformation,
                }
                fd_native[f"{component}_{suffix}"] = _native_energy(
                    model, deformed_graph, task_index
                )

        component = None
        stage = "finite_difference:stress_assembly"
        volume = float(torch.linalg.det(quartz["cell"]).abs().cpu().item())
        source_fd_stress = _finite_difference_stress(fd_reference, volume=volume, step=1.0e-3)
        native_fd_stress = _finite_difference_stress(fd_native, volume=volume, step=1.0e-3)
        native_omat_stress = native_results["alpha_quartz_9"]["omat"]["stress"]
        source_omat_stress = source_output["graphs"]["alpha_quartz_9"]["omat"]["stress"]
        report["finite_difference"] = {
            "task": "omat",
            "strain_step": 1.0e-3,
            "fixed_graph": True,
        }
        for name, reference, actual in (
            ("source_stress_vs_fd", source_fd_stress, source_omat_stress),
            ("native_stress_vs_fd", native_fd_stress, native_omat_stress),
            ("source_fd_vs_native_fd", source_fd_stress, native_fd_stress),
        ):
            stage = f"finite_difference:{name}"
            metric = _metric(reference, actual)
            metric["passed"] = _fd_stress_passes(metric)
            report["finite_difference"][name] = metric
        return True
    except Exception as error:
        _write_execution_failure(
            output,
            report,
            stage=stage,
            error=error,
            graph="alpha_quartz_9",
            task="omat",
            component=component,
        )
        return False


def _complete_report(report: dict[str, Any], identity: dict[str, Any]) -> bool:
    """Aggregate completed native, conditioning, and stress-stencil comparisons."""
    report["tolerances"] = dict(_TOLERANCES)
    checks = [
        value["passed"]
        for graph in report["graphs"].values()
        for task_metrics in graph["tasks"].values()
        for name, value in task_metrics.items()
        if name in {"energy", "forces", "stress"}
    ]
    checks.extend(
        report["finite_difference"][name]["passed"]
        for name in (
            "source_stress_vs_fd",
            "native_stress_vs_fd",
            "source_fd_vs_native_fd",
        )
    )
    checks.extend(
        metric["passed"]
        for task_metrics in report["conditioning_defaults"].values()
        for metric in task_metrics.values()
    )
    report["passed"] = all(checks) and not identity["identity_failures"]
    return bool(report["passed"])


def main(arguments: list[str] | None = None) -> int:
    """Compare source/native UMA predictions and qualify a fixed-graph stress stencil.

    Parameters
    ----------
    arguments : list[str] or None, optional
        Command-line arguments; ``None`` parses the process argument vector.

    Returns
    -------
    int
        Zero when all requested energy, force, stress, and finite-difference checks
        pass; one otherwise.

    Raises
    ------
    FileNotFoundError
        If the source checkpoint, native checkpoint, or isolated interpreter is
        missing.
    """
    args = parse_args(arguments)
    if not args.source.is_file() or not args.checkpoint.is_file():
        raise FileNotFoundError("source and converted checkpoint must both exist")
    if not args.upstream_python.is_file():
        raise FileNotFoundError(args.upstream_python)
    report: dict[str, Any] = {
        "device": args.device,
        "task_order": [],
        "tolerances": dict(_TOLERANCES),
        "passed": False,
    }
    try:
        if args.device.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError("CUDA qualification requested but unavailable")
        torch.backends.cuda.matmul.allow_tf32 = False
        if hasattr(torch.backends, "cudnn"):
            torch.backends.cudnn.allow_tf32 = False
        device = torch.device(args.device)
        report["device"] = str(device)
    except Exception as error:
        return _write_execution_failure(args.output, report, stage="runtime_setup", error=error)

    try:
        model = UMAModel.from_checkpoint(args.checkpoint, device=device)
        model.requires_grad_(False)
        model.eval()
    except Exception as error:
        return _write_execution_failure(
            args.output, report, stage="native_checkpoint_loading", error=error
        )

    try:
        identity, source_provenance, stress_tasks = _build_native_identity(
            model, args.source, args.checkpoint, device
        )
    except Exception as error:
        return _write_execution_failure(
            args.output, report, stage="qualification_identity", error=error
        )
    report["identity"] = identity
    try:
        public_tasks = tuple(model.config.task_names)
        report["task_order"] = list(public_tasks)
    except Exception as error:
        return _write_execution_failure(
            args.output, report, stage="qualification_identity", error=error
        )
    try:
        native_device = _native_device_identity(device)
        if native_device is not None:
            identity["native_device_identity"] = native_device
            report["native_device_identity"] = native_device
    except Exception as error:
        return _write_execution_failure(
            args.output, report, stage="native_device_identity", error=error
        )
    if identity["identity_failures"]:
        return _write_identity_failure(
            args.output, identity, device=device, tasks=list(public_tasks)
        )
    try:
        stress_tasks_value = source_provenance.get("stress_supervised_tasks")
        if not isinstance(stress_tasks_value, list | tuple):
            identity["identity_failures"].append(
                "checkpoint provenance must declare stress_supervised_tasks"
            )
            return _write_identity_failure(
                args.output, identity, device=device, tasks=list(public_tasks)
            )
        stress_tasks = tuple(stress_tasks_value)
        if len(set(stress_tasks)) != len(stress_tasks) or any(
            name not in public_tasks for name in stress_tasks
        ):
            identity["identity_failures"].append(
                "checkpoint provenance stress_supervised_tasks is invalid"
            )
            return _write_identity_failure(
                args.output, identity, device=device, tasks=list(public_tasks)
            )
    except Exception as error:
        return _write_execution_failure(
            args.output, report, stage="qualification_identity", error=error
        )
    try:
        _validate_qualification_prerequisites(model.config, stress_tasks)
        systems = _make_fixture_systems(device)
        fixture, native_graphs = _to_fixture_json(
            systems, model.config.cutoff, model.config, stress_tasks
        )
        task_indices = {name: model.config.task_index(name) for name in public_tasks}
        args.work_dir.mkdir(parents=True, exist_ok=True)
        fixture_path = args.work_dir / "graphs.json"
        reference_path = args.work_dir / "fairchem_outputs.json"
        fixture_path.write_text(json.dumps(fixture, sort_keys=True, separators=(",", ":")))
    except Exception as error:
        return _write_execution_failure(
            args.output, report, stage="qualification_fixture_preparation", error=error
        )
    try:
        identity["fixture"] = {
            **identity["fixture"],
            "graphs": {
                name: {
                    "atoms": int(graph["atomic_numbers"].numel()),
                    "directed_edges": int(graph["edge_index"].shape[1]),
                    "pbc": [bool(value) for value in graph["pbc"].cpu().tolist()],
                }
                for name, graph in native_graphs.items()
            },
        }
    except Exception as error:
        return _write_execution_failure(
            args.output, report, stage="qualification_fixture_preparation", error=error
        )
    try:
        report.update(
            {
                "source_torch_version": None,
                "source_torch_cuda_version": None,
                "source_torch_git_version": None,
                "source_fairchem_core_version": None,
                "source_device_identity": None,
                "native_torch_version": torch.__version__,
                "native_torch_cuda_version": torch.version.cuda,
                "native_torch_git_version": torch.version.git_version,
                "native_device_identity": identity.get("native_device_identity"),
                "device": str(device),
                "tf32": False,
                "cutoff": model.config.cutoff,
                "task_order": list(public_tasks),
                "conditioning_defaults": {},
                "stress_tasks": list(stress_tasks),
                "graphs": {},
            }
        )
    except Exception as error:
        return _write_execution_failure(
            args.output, report, stage="qualification_identity", error=error
        )
    source_output = _execute_reference_stage(
        args=args,
        fixture_path=fixture_path,
        reference_path=reference_path,
        report=report,
        identity=identity,
    )
    if source_output is None:
        return 1

    native_results = _compare_native_outputs(
        model,
        native_graphs,
        source_output,
        task_indices,
        stress_tasks,
        report,
        args.output,
    )
    if native_results is None:
        return 1
    if not _compare_conditioning_defaults(
        model,
        native_graphs["h2o"],
        source_output,
        task_indices,
        device,
        report,
        args.output,
    ):
        return 1
    if not _compare_finite_difference_stress(
        model,
        native_graphs["alpha_quartz_9"],
        source_output,
        native_results,
        task_indices["omat"],
        device,
        report,
        args.output,
    ):
        return 1
    try:
        _complete_report(report, identity)
    except Exception as error:
        return _write_execution_failure(
            args.output, report, stage="qualification_report_completion", error=error
        )
    write_qualification_report(args.output, report)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
