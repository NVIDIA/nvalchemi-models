# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Evaluate the fixed E2E systems with one installed upstream model family."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import torch

_WORKER_DIRECTORY = str(Path(__file__).resolve().parent)
sys.path[:] = [entry for entry in sys.path if entry != _WORKER_DIRECTORY]


def _load_systems_as_tensors() -> Any:
    """Load the fixed systems helper without exposing sibling modules on sys.path."""
    helper_directory = Path(_WORKER_DIRECTORY)
    package_name = "_nvalchemi_models_conversion_e2e_helpers"
    package = sys.modules.get(package_name)
    if package is None:
        package = ModuleType(package_name)
        package.__path__ = [str(helper_directory)]  # type: ignore[attr-defined]
        sys.modules[package_name] = package

    module_name = f"{package_name}._e2e_systems"
    spec = importlib.util.spec_from_file_location(module_name, helper_directory / "_e2e_systems.py")
    if spec is None or spec.loader is None:
        raise ImportError("could not load the fixed E2E systems helper")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module.systems_as_tensors


systems_as_tensors = _load_systems_as_tensors()


def _as_list(value: torch.Tensor | Any) -> list[Any]:
    """Detach values, convert them to float64 on CPU, and return nested lists.

    Parameters
    ----------
    value : torch.Tensor or Any
        Tensor-like upstream output.

    Returns
    -------
    list[Any]
        JSON-compatible nested list representation.
    """
    return torch.as_tensor(value).detach().cpu().to(torch.float64).tolist()


def _outputs(
    energies: list[torch.Tensor],
    forces: list[torch.Tensor],
    stresses: list[torch.Tensor],
    charges: list[torch.Tensor] | None = None,
) -> dict[str, list[Any]]:
    """Stack per-system upstream predictions into the E2E JSON output mapping.

    Parameters
    ----------
    energies : list[torch.Tensor]
        One scalar energy for each fixed system.
    forces : list[torch.Tensor]
        Per-atom Cartesian force arrays in system order.
    stresses : list[torch.Tensor]
        Per-system stress matrices.
    charges : list[torch.Tensor] or None, optional
        Optional per-atom charge arrays, used for AIMNet2.

    Returns
    -------
    dict[str, list[Any]]
        JSON-compatible ``energy``, ``forces``, and ``stress`` values, including
        ``charges`` when supplied.
    """
    output: dict[str, list[Any]] = {
        "energy": _as_list(torch.stack(energies)),
        "forces": _as_list(torch.cat(forces)),
        "stress": _as_list(torch.stack(stresses)),
    }
    if charges is not None:
        output["charges"] = _as_list(torch.cat(charges))
    return output


def _aimnet2(source: Path, device: str) -> dict[str, list[Any]]:
    """Evaluate a trusted AIMNet2 model on the fixed E2E systems.

    Parameters
    ----------
    source : pathlib.Path
        Trusted upstream AIMNet2 checkpoint path.
    device : str
        Device identifier passed to the AIMNet2 calculator.

    Returns
    -------
    dict[str, list[Any]]
        Energy, forces, stress, and atomic charges in JSON-compatible lists.
    """
    from aimnet.calculators.calculator import AIMNet2Calculator

    calculator = AIMNet2Calculator(
        str(source), device=device, needs_coulomb=False, needs_dispersion=False
    )
    energies: list[torch.Tensor] = []
    forces: list[torch.Tensor] = []
    stresses: list[torch.Tensor] = []
    charges: list[torch.Tensor] = []
    for numbers, positions, cell in systems_as_tensors(
        device=torch.device("cpu"), dtype=torch.float32
    ):
        result = calculator.eval(
            {
                "coord": positions,
                "numbers": numbers,
                "charge": torch.zeros(1, dtype=torch.float32),
                "mult": torch.ones(1, dtype=torch.float32),
                "cell": cell,
                "pbc": torch.ones(3, dtype=torch.bool),
            },
            forces=True,
            stress=True,
        )
        energies.append(torch.as_tensor(result["energy"]).reshape(-1)[0])
        forces.append(torch.as_tensor(result["forces"]))
        stresses.append(torch.as_tensor(result["stress"]).reshape(3, 3))
        charges.append(torch.as_tensor(result["charges"]).reshape(-1))
    return _outputs(energies, forces, stresses, charges)


def _ase_outputs(calculator: Any) -> dict[str, list[Any]]:
    """Evaluate an ASE calculator on each fixed E2E periodic system.

    Parameters
    ----------
    calculator : Any
        Initialized upstream calculator implementing the ASE calculator protocol.

    Returns
    -------
    dict[str, list[Any]]
        JSON-compatible energy, Cartesian forces, and full stress matrices.
    """
    from ase import Atoms

    energies: list[torch.Tensor] = []
    forces: list[torch.Tensor] = []
    stresses: list[torch.Tensor] = []
    for numbers, positions, cell in systems_as_tensors(
        device=torch.device("cpu"), dtype=torch.float32
    ):
        atoms = Atoms(
            numbers=numbers.numpy(),
            positions=positions.numpy(),
            cell=cell.numpy(),
            pbc=True,
        )
        atoms.calc = calculator
        energies.append(torch.tensor(atoms.get_potential_energy(), dtype=torch.float64))
        forces.append(torch.tensor(atoms.get_forces(), dtype=torch.float64))
        stresses.append(torch.tensor(atoms.get_stress(voigt=False), dtype=torch.float64))
    return _outputs(energies, forces, stresses)


def _mace(source: Path, device: str) -> dict[str, list[Any]]:
    """Load and evaluate an upstream MACE model through its ASE calculator.

    Parameters
    ----------
    source : pathlib.Path
        Trusted upstream MACE checkpoint path.
    device : str
        Device identifier passed to the MACE calculator.

    Returns
    -------
    dict[str, list[Any]]
        JSON-compatible energy, forces, and stress values for fixed systems.
    """
    from mace.calculators import mace_mp

    return _ase_outputs(mace_mp(model=str(source), device=device, default_dtype="float32"))


def _sevennet(source: Path, device: str, modal: str | None) -> dict[str, list[Any]]:
    """Load and evaluate an upstream SevenNet model through ASE.

    Parameters
    ----------
    source : pathlib.Path
        Trusted upstream SevenNet checkpoint path.
    device : str
        Device identifier passed to the SevenNet calculator.
    modal : str or None
        Optional task/modal name for a multimodal checkpoint.

    Returns
    -------
    dict[str, list[Any]]
        JSON-compatible energy, forces, and stress values for fixed systems.
    """
    from sevenn.calculator import SevenNetCalculator

    kwargs: dict[str, Any] = {"device": device}
    if modal is not None:
        kwargs["modal"] = modal
    return _ase_outputs(SevenNetCalculator(str(source), **kwargs))


def _versions(family: str) -> dict[str, str]:
    """Report Python, PyTorch, and selected upstream distribution versions.

    Parameters
    ----------
    family : str
        Upstream family key: ``aimnet2``, ``mace``, or ``sevennet``.

    Returns
    -------
    dict[str, str]
        Runtime and family distribution versions.

    Raises
    ------
    KeyError
        If ``family`` does not select a known upstream distribution.
    importlib.metadata.PackageNotFoundError
        If the selected upstream distribution is not installed.
    """
    distribution = {"aimnet2": "aimnet", "mace": "mace-torch", "sevennet": "sevenn"}[family]
    return {
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        distribution: importlib.metadata.version(distribution),
    }


def _evaluate(source: Path, family: str, device: str, task: str | None) -> dict[str, Any]:
    """Run one upstream family on the fixed periodic E2E systems."""
    if family == "aimnet2":
        outputs = _aimnet2(source, device)
    elif family == "mace":
        outputs = _mace(source, device)
    elif family == "sevennet":
        outputs = _sevennet(source, device, task)
    else:
        raise ValueError(f"unsupported E2E upstream family: {family}")
    digest = hashlib.sha256()
    with source.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return {
        "outputs": outputs,
        "versions": _versions(family),
        "source_sha256": digest.hexdigest(),
    }


def extract(job: dict[str, object]) -> None:
    """Evaluate one upstream model on the fixed E2E systems and write JSON output.

    Parameters
    ----------
    job : dict[str, object]
        Object containing exactly ``source``, ``output_dir``, and ``options``.
        Options select a supported family, device, optional task, and contained
        output filename; source and output paths must be absolute.

    Returns
    -------
    None
        Writes the energy, force, stress, source digest, and version results to a
        JSON artifact below ``output_dir``.

    Raises
    ------
    ValueError
        If the job or one of its paths or options is invalid.

    Notes
    -----
    Upstream model loading, E2E evaluation, and output errors propagate to the
    shared recipe qualifier.
    """
    required = {"source", "output_dir", "options"}
    if not isinstance(job, dict) or set(job) != required:
        raise ValueError(f"E2E reference job must contain exactly {sorted(required)}")
    source, output_dir, options = job["source"], job["output_dir"], job["options"]
    if not isinstance(source, str) or not Path(source).is_absolute():
        raise ValueError("E2E source must be an absolute path")
    if not isinstance(output_dir, str) or not Path(output_dir).is_absolute():
        raise ValueError("E2E output_dir must be an absolute path")
    if not isinstance(options, dict) or set(options) != {
        "family",
        "device",
        "task",
        "output_name",
    }:
        raise ValueError("E2E reference options have an invalid field set")
    family, device = options["family"], options["device"]
    task, output_name = options["task"], options["output_name"]
    if family not in {"aimnet2", "mace", "sevennet"}:
        raise ValueError("E2E reference family is unsupported")
    if not isinstance(device, str) or not device:
        raise ValueError("E2E reference device must be a non-empty string")
    if task is not None and (not isinstance(task, str) or not task):
        raise ValueError("E2E reference task must be null or a non-empty string")
    if (
        not isinstance(output_name, str)
        or not output_name
        or Path(output_name).name != output_name
        or output_name in {".", ".."}
    ):
        raise ValueError("E2E reference output_name must be a contained filename")
    result = _evaluate(Path(source), family, device, task)
    destination = Path(output_dir) / output_name
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(result, sort_keys=True, separators=(",", ":")))


def main(arguments: list[str] | None = None) -> int:
    """Run the selected upstream evaluator and emit one JSON response line."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=("aimnet2", "mace", "sevennet"), required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--modal")
    args = parser.parse_args(arguments)
    print(json.dumps(_evaluate(args.source, args.family, args.device, args.modal), sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
