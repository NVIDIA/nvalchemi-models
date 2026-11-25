# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

"""Evaluate trusted FairChem UMA source tasks on prebuilt native graph fixtures."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import sys
from pathlib import Path
from typing import Any

_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(_ROOT))

import torch  # noqa: E402
from _uma_source import (  # noqa: E402
    select_source_outputs,
    source_predictor_configuration,
    source_tasks_for_dataset,
)


def _sha256(path: Path) -> str:
    """Hash one source checkpoint without loading it into memory."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(16 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_json(path: Path) -> dict[str, Any]:
    """Load the top-level object in a qualification fixture JSON file.

    Parameters
    ----------
    path : pathlib.Path
        Input fixture path.

    Returns
    -------
    dict[str, Any]
        Parsed JSON object containing source graph and task data.

    Raises
    ------
    ValueError
        If the JSON document's top-level value is not an object.
    """
    value = json.loads(path.read_text())
    if not isinstance(value, dict):
        raise ValueError("graph fixture must be a JSON object")
    return value


def _atomic_data(graph: dict[str, Any], dataset: str, device: torch.device):
    """Build FairChem ``AtomicData`` from one prebuilt graph fixture.

    Parameters
    ----------
    graph : dict[str, Any]
        Serialized system and source-convention ``edge_index[2, E]`` tensor.
    dataset : str
        Dataset name used by FairChem task selection.
    device : torch.device
        Device receiving the source inference tensors.

    Returns
    -------
    fairchem.core.datasets.atomic_data.AtomicData
        Single-structure source input with the supplied graph topology, cell offsets,
        charge, spin, and dataset label.
    """
    from ase import Atoms
    from fairchem.core.datasets.atomic_data import AtomicData
    from fairchem.core.units.mlip_unit.api.inference import validate_uma_atoms_data

    atoms = Atoms(
        numbers=graph["atomic_numbers"],
        positions=graph["positions"],
        cell=graph["cell"],
        pbc=graph["pbc"],
    )
    if "charge" in graph:
        atoms.info["charge"] = int(graph["charge"])
    if "spin" in graph:
        # Native batch spin is 2S; FairChem AtomicData stores 2S + 1.
        atoms.info["spin"] = int(graph["spin"]) + 1
    validate_uma_atoms_data(atoms, dataset, logger=None)

    positions = torch.tensor(graph["positions"], dtype=torch.float32, device=device)
    numbers = torch.tensor(graph["atomic_numbers"], dtype=torch.long, device=device)
    cell = torch.tensor(graph["cell"], dtype=torch.float32, device=device).reshape(1, 3, 3)
    edges = torch.tensor(graph["source_edge_index"], dtype=torch.long, device=device)
    offsets = torch.tensor(graph["shifts"], dtype=torch.float32, device=device).reshape(-1, 3)
    natoms = numbers.new_tensor([numbers.numel()])
    nedges = numbers.new_tensor([edges.shape[1]])
    return AtomicData(
        pos=positions,
        atomic_numbers=numbers,
        cell=cell,
        pbc=torch.tensor([graph["pbc"]], dtype=torch.bool, device=device),
        natoms=natoms,
        edge_index=edges,
        cell_offsets=offsets,
        nedges=nedges,
        charge=torch.tensor([atoms.info["charge"]], dtype=torch.long, device=device),
        spin=torch.tensor([atoms.info["spin"]], dtype=torch.long, device=device),
        fixed=torch.zeros_like(numbers),
        tags=torch.zeros_like(numbers),
        batch=torch.zeros_like(numbers),
        dataset=dataset,
    )


def _task_for_dataset(tasks: dict[str, Any], dataset: str, property_name: str) -> Any:
    """Select the unique FairChem task for a dataset and property.

    Parameters
    ----------
    tasks : dict[str, Any]
        Task objects from the loaded source inference unit.
    dataset : str
        Dataset name whose task is requested.
    property_name : str
        Property name such as ``energy``, ``forces``, or ``stress``.

    Returns
    -------
    Any
        The matching source task object.

    Raises
    ------
    ValueError
        If zero or multiple tasks match the dataset and property.
    """
    return source_tasks_for_dataset(tasks, dataset, properties=(property_name,))[property_name]


def _prediction_values(
    unit: Any,
    graph: dict[str, Any],
    dataset: str,
    *,
    want_stress: bool,
    device: torch.device,
) -> dict[str, Any]:
    """Return flattened energy, force, and optional stress values for one graph.

    Parameters
    ----------
    unit : Any
        Loaded FairChem inference unit and source model.
    graph : dict[str, Any]
        Serialized prebuilt source graph fixture.
    dataset : str
        Public task dataset name to evaluate.
    want_stress : bool
        Whether the dataset has supervised stress and should return it.
    device : torch.device
        Device used to construct source ``AtomicData`` inputs.

    Returns
    -------
    dict[str, Any]
        Requested outputs as flattened Python float lists, with elemental
        source elemental reference energies restored for energy.

    Raises
    ------
    ValueError
        If the requested task or prediction output is missing or ambiguous.
    """
    prediction = unit.predict(_atomic_data(graph, dataset, device), undo_element_references=True)
    tasks = unit.model.module.tasks
    properties = ("energy", "forces", "stress") if want_stress else ("energy", "forces")
    selected = select_source_outputs(
        prediction, source_tasks_for_dataset(tasks, dataset, properties=properties)
    )
    result: dict[str, Any] = {}
    for property_name, value in selected.items():
        value = value.detach().to(device="cpu", dtype=torch.float64)
        result[property_name] = value.reshape(-1).tolist()
    return result


def _finite(values: Any, *, path: str) -> None:
    """Reject a nested list containing a non-finite reference value.

    Parameters
    ----------
    values : Any
        Scalar or nested list of reference numbers to check.
    path : str
        Output path included in a validation error.

    Raises
    ------
    ValueError
        If any scalar value is not finite.
    """
    if isinstance(values, list):
        for index, value in enumerate(values):
            _finite(value, path=f"{path}[{index}]")
        return
    if not isinstance(values, int | float) or not torch.isfinite(torch.tensor(values)):
        raise ValueError(f"non-finite reference output at {path}")


def _evaluate(source: Path, graphs: Path, output_path: Path, device_name: str) -> dict[str, Any]:
    """Evaluate one trusted source on fixture graphs and write reference outputs."""
    if not source.is_file():
        raise FileNotFoundError(source)
    if device_name.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA reference qualification requested but unavailable")
    torch.backends.cuda.matmul.allow_tf32 = False
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.allow_tf32 = False
    device = torch.device(device_name)
    # FairChem accepts only "cuda" or "cpu" and resolves CUDA from current_device.
    if device.type == "cuda" and device.index is not None:
        torch.cuda.set_device(device)
    fixture = _read_json(graphs)

    from fairchem.core.units.mlip_unit import InferenceSettings, load_predict_unit

    settings = InferenceSettings(
        tf32=False,
        activation_checkpointing=False,
        merge_mole=False,
        compile=False,
        external_graph_gen=True,
        execution_mode="general",
        auto_add_default_untrained_tasks=False,
        base_precision_dtype=torch.float32,
    )
    # One source load serves all tasks, both geometries, and the OMAT FD stencil.
    source_overrides, _, _ = source_predictor_configuration(source)
    unit = load_predict_unit(
        source,
        inference_settings=settings,
        overrides=source_overrides,
        device=device.type,
        seed=41,
    )
    tasks = unit.model.module.tasks
    public_tasks = tuple(fixture["task_names"])
    stress_tasks = tuple(fixture["stress_tasks"])
    for dataset in public_tasks:
        _task_for_dataset(tasks, dataset, "energy")
        _task_for_dataset(tasks, dataset, "forces")
    for dataset in stress_tasks:
        _task_for_dataset(tasks, dataset, "stress")

    output: dict[str, Any] = {
        "source_sha256": _sha256(source),
        "device": str(device),
        "device_identity": None,
        "torch_version": torch.__version__,
        "torch_cuda_version": torch.version.cuda,
        "torch_git_version": torch.version.git_version,
        "fairchem_core_version": importlib.metadata.version("fairchem-core"),
        "graphs": {},
    }
    if device.type == "cuda":
        device_index = torch.cuda.current_device() if device.index is None else device.index
        output["device_identity"] = {
            "resolved": f"cuda:{device_index}",
            "name": torch.cuda.get_device_name(device_index),
            "capability": list(torch.cuda.get_device_capability(device_index)),
        }
    for graph_name, graph in fixture["graphs"].items():
        output["graphs"][graph_name] = {}
        for dataset in public_tasks:
            prediction = _prediction_values(
                unit,
                graph,
                dataset,
                want_stress=dataset in stress_tasks,
                device=device,
            )
            for property_name, value in prediction.items():
                _finite(value, path=f"{graph_name}.{dataset}.{property_name}")
            output["graphs"][graph_name][dataset] = prediction

    default_graph = {
        name: value
        for name, value in fixture["graphs"]["h2o"].items()
        if name not in ("charge", "spin")
    }
    output["conditioning_defaults"] = {}
    for dataset in fixture.get("default_conditioning_tasks", ()):
        if dataset not in public_tasks:
            raise ValueError(
                f"conditioning-default fixture task {dataset!r} is absent from task_names"
            )
        prediction = _prediction_values(
            unit,
            default_graph,
            dataset,
            want_stress=False,
            device=device,
        )
        for property_name, value in prediction.items():
            _finite(value, path=f"conditioning_defaults.{dataset}.{property_name}")
        output["conditioning_defaults"][dataset] = prediction

    fd_graphs = fixture.get("finite_difference_graphs", {})
    if fd_graphs:
        if fixture.get("finite_difference_task") not in stress_tasks:
            raise ValueError("finite-difference fixture must name a trained stress task")
        dataset = fixture["finite_difference_task"]
        output["finite_difference"] = {}
        for graph_name, graph_set in fd_graphs.items():
            output["finite_difference"][graph_name] = {}
            for strain_name, graph in graph_set.items():
                values = _prediction_values(
                    unit,
                    graph,
                    dataset,
                    want_stress=False,
                    device=device,
                )
                energy = values["energy"]
                if len(energy) != 1:
                    raise ValueError("finite-difference energy prediction must be scalar")
                _finite(energy, path=f"finite_difference.{graph_name}.{strain_name}")
                output["finite_difference"][graph_name][strain_name] = energy[0]

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(output, sort_keys=True, separators=(",", ":")))
    return output


def extract(job: dict[str, object]) -> None:
    """Evaluate selected UMA reference graphs and write their JSON predictions.

    Parameters
    ----------
    job : dict[str, object]
        Object containing exactly ``source``, ``output_dir``, and ``options``.
        Paths must be absolute; options declare the absolute graph file, device,
        and contained output filename.

    Returns
    -------
    None
        Writes the selected source predictions to the requested JSON artifact.

    Raises
    ------
    ValueError
        If job fields, paths, options, or the selected output filename are invalid.

    Notes
    -----
    Source evaluation and output errors propagate to the conversion qualifier.
    """
    required = {"source", "output_dir", "options"}
    if not isinstance(job, dict) or set(job) != required:
        raise ValueError(f"UMA reference job must contain exactly {sorted(required)}")
    source, output_dir, options = job["source"], job["output_dir"], job["options"]
    if not isinstance(source, str) or not Path(source).is_absolute():
        raise ValueError("UMA reference source must be an absolute path")
    if not isinstance(output_dir, str) or not Path(output_dir).is_absolute():
        raise ValueError("UMA reference output_dir must be an absolute path")
    if not isinstance(options, dict) or set(options) != {"graphs", "device", "output_name"}:
        raise ValueError("UMA reference options must contain graphs, device, and output_name")
    graphs, device, output_name = options["graphs"], options["device"], options["output_name"]
    if not isinstance(graphs, str) or not Path(graphs).is_absolute():
        raise ValueError("UMA reference graphs must be an absolute path")
    if not isinstance(device, str) or not device:
        raise ValueError("UMA reference device must be a non-empty string")
    if (
        not isinstance(output_name, str)
        or not output_name
        or Path(output_name).name != output_name
        or output_name in {".", ".."}
    ):
        raise ValueError("UMA reference output_name must be a contained filename")
    _evaluate(Path(source), Path(graphs), Path(output_dir) / output_name, device)


def main() -> int:
    """Evaluate one source checkpoint through the standalone qualification CLI."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--graphs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    _evaluate(args.source, args.graphs, args.output, args.device)
    print(f"FairChem source predictions written to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
