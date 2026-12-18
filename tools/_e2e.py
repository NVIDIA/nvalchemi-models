# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

"""Fixed-system native evaluation and output comparison for qualification."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch

from nvalchemi_models.potentials import PotentialRequest

from ._e2e_systems import systems_as_tensors


@dataclass(frozen=True)
class _E2ESelection:
    family: str
    task: str | None


def build_periodic_inputs(*, cutoff: float, device: torch.device) -> dict[str, torch.Tensor]:
    """Build batched matrix and COO neighbor inputs for the fixed E2E systems.

    Parameters
    ----------
    cutoff : float
        Strict neighbor distance cutoff in the systems' length units.
    device : torch.device
        Device on which geometry and neighbor tensors are created.

    Returns
    -------
    dict[str, torch.Tensor]
        Concatenated atomic numbers and positions, batch indices and pointers,
        stacked cells, neighbor matrix and its integer shifts/counts, plus COO
        neighbor indices and shifts derived through the toolkit neighbor API.
    """
    from nvalchemiops.torch.neighbors import neighbor_list
    from nvalchemiops.torch.neighbors.neighbor_utils import (
        get_neighbor_list_from_neighbor_matrix,
    )

    systems = systems_as_tensors(device=device, dtype=torch.float32)
    atomic_numbers, positions, cells = zip(*systems, strict=True)
    atom_counts = torch.tensor(
        [numbers.shape[0] for numbers in atomic_numbers], dtype=torch.int32, device=device
    )
    batch_ptr = torch.cat((atom_counts.new_zeros(1), atom_counts.cumsum(dim=0, dtype=torch.int32)))
    batch_idx = torch.repeat_interleave(
        torch.arange(len(systems), dtype=torch.int32, device=device), atom_counts
    )
    all_positions = torch.cat(positions)
    neighbor_matrix, num_neighbors, neighbor_matrix_shifts = neighbor_list(
        all_positions,
        cutoff,
        cell=torch.stack(cells),
        pbc=torch.ones((len(systems), 3), dtype=torch.bool, device=device),
        batch_ptr=batch_ptr,
        fill_value=all_positions.shape[0],
        method="batch_naive",
    )
    edge_index, _neighbor_ptr, lattice_shifts = get_neighbor_list_from_neighbor_matrix(
        neighbor_matrix,
        num_neighbors,
        neighbor_matrix_shifts,
        fill_value=all_positions.shape[0],
    )
    return {
        "atomic_numbers": torch.cat(atomic_numbers),
        "positions": all_positions,
        "batch_idx": batch_idx,
        "batch_ptr": batch_ptr,
        "cell": torch.stack(cells),
        "neighbor_matrix": neighbor_matrix,
        "neighbor_matrix_shifts": neighbor_matrix_shifts,
        "num_neighbors": num_neighbors,
        "edge_index": edge_index,
        "lattice_shifts": lattice_shifts,
    }


def _native_outputs(
    spec: _E2ESelection, checkpoint: Path, device: torch.device
) -> dict[str, torch.Tensor]:
    """Run one native public predictor over the fixed E2E systems.

    Parameters
    ----------
    spec : _E2ESelection
        Model and family selection, including a required task for multimodal
        SevenNet checkpoints.
    checkpoint : pathlib.Path
        Native checkpoint to load through the model's public checkpoint API.
    device : torch.device
        Device on which the model and predictor inputs are created.

    Returns
    -------
    dict[str, torch.Tensor]
        Requested native predictor outputs: energy, forces, stress, and AIMNet2
        charges, with their public batch and atom dimensions.
    """
    if spec.family == "uma":
        raise ValueError("UMA qualification is provided by tools.qualify_uma, not tools.e2e")
    if spec.family == "aimnet2":
        from nvalchemi_models.models.aimnet2 import AIMNet2Model

        model = AIMNet2Model.from_checkpoint(checkpoint, device=device)
        inputs = build_periodic_inputs(cutoff=model.config.cutoff, device=device)
        batch = {
            "atomic_numbers": inputs["atomic_numbers"],
            "positions": inputs["positions"],
            "neighbor_matrix": inputs["neighbor_matrix"],
            "neighbor_matrix_shifts": inputs["neighbor_matrix_shifts"],
            "num_neighbors": inputs["num_neighbors"],
            "cell": inputs["cell"],
            "batch_idx": inputs["batch_idx"],
            "batch_ptr": inputs["batch_ptr"],
            "charge": torch.zeros(2, dtype=torch.float32, device=device),
            "spin": torch.zeros(2, dtype=torch.float32, device=device),
        }
        return model.make_predictor(
            batch,
            PotentialRequest(("energy", "forces", "stress", "charges")),
        )(batch)

    if spec.family == "mace":
        from nvalchemi_models.models.mace import MACEModel
    elif spec.family == "sevennet":
        from nvalchemi_models.models.sevennet import SevenNetModel
    else:
        raise ValueError(f"unsupported E2E native family: {spec.family}")

    model_type = MACEModel if spec.family == "mace" else SevenNetModel
    model = model_type.from_checkpoint(checkpoint, device=device)
    inputs = build_periodic_inputs(cutoff=model.config.cutoff, device=device)
    batch = {
        "atomic_numbers": inputs["atomic_numbers"],
        "positions": inputs["positions"],
        "batch_idx": inputs["batch_idx"],
        "batch_ptr": inputs["batch_ptr"],
        "cell": inputs["cell"],
    }
    if spec.family == "sevennet":
        batch["edge_index"] = inputs["edge_index"]
        batch["edge_shifts"] = inputs["lattice_shifts"]
        if model.config.is_multimodal:
            batch["task_index"] = torch.tensor(
                model.config.task_names.index(spec.task), dtype=torch.int32, device=device
            )
    else:
        batch["edge_index"] = inputs["edge_index"]
        batch["edge_shifts"] = inputs["lattice_shifts"]
    return model.make_predictor(batch, PotentialRequest(("energy", "forces", "stress")))(batch)


def compare_outputs(
    reference: dict[str, torch.Tensor],
    observed: dict[str, torch.Tensor],
    *,
    tolerances: dict[str, float],
) -> tuple[dict[str, dict[str, float | int | list[int] | None]], list[str]]:
    """Measure output parity and collect outputs that exceed their tolerance.

    Parameters
    ----------
    reference : dict[str, torch.Tensor]
        Upstream output tensors keyed by observable name.
    observed : dict[str, torch.Tensor]
        Native tensors keyed by output name.
    tolerances : dict[str, float]
        Canonical per-family limits, with ``<output>_max_abs`` keys and a
        ``force_relative_rms`` threshold.

    Returns
    -------
    tuple[dict[str, dict[str, float | int | list[int] | None]], list[str]]
        Per-output maximum, RMS, relative-RMS, location, and endpoint metrics,
        followed by names whose measured differences exceed the selected limits.

    Raises
    ------
    ValueError
        If the observed native output corresponding to a reference output is
        missing, has a different shape, or contains a non-finite difference.
    KeyError
        If a compared non-force output has no corresponding tolerance.
    """
    metrics: dict[str, dict[str, float | int | list[int] | None]] = {}
    failures: list[str] = []
    for name, expected in reference.items():
        actual = observed.get(name)
        # Upstream calculators conventionally return one energy per structure as
        # ``[B]``.  The native Predictor contract deliberately uses ``[B, 1]``
        # for every family, so normalize only this boundary representation.
        if name == "energy" and expected.ndim == 1 and actual is not None:
            expected = expected.unsqueeze(-1)
        if actual is None or actual.shape != expected.shape:
            raise ValueError(f"{name} shape mismatch")
        error = (actual.detach().cpu().to(torch.float64) - expected.to(torch.float64)).abs()
        if not torch.isfinite(error).all():
            raise ValueError(f"{name} contains non-finite values")
        maximum_index = int(error.argmax())
        location = list(torch.unravel_index(torch.tensor(maximum_index), error.shape))
        location = [int(index) for index in location]
        maximum = float(error.flatten()[maximum_index])
        rms = float(torch.sqrt(error.square().mean()))
        expected_value = float(expected.detach().cpu().to(torch.float64).flatten()[maximum_index])
        actual_value = float(actual.detach().cpu().to(torch.float64).flatten()[maximum_index])
        reference_rms = float(torch.sqrt(expected.detach().cpu().to(torch.float64).square().mean()))
        relative_rms = rms / reference_rms if reference_rms > 0 else None
        metrics[name] = {
            "max_abs": maximum,
            "rms": rms,
            "reference_rms": reference_rms,
            "relative_rms": relative_rms,
            "location": location,
            "upstream": expected_value,
            "native": actual_value,
        }
        if name == "forces":
            if relative_rms is None:
                if rms != 0:
                    failures.append(name)
            elif relative_rms > tolerances["force_relative_rms"]:
                failures.append(name)
        elif maximum > tolerances[f"{name}_max_abs"]:
            failures.append(name)
    return metrics, failures
