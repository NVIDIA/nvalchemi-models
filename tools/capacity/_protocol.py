# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Capacity request types and execution selection protocol."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

MODES = ("EFS", "training")
AIMNET2_NSE_MODEL = "aimnet2-nse-wB97M-member-0"
AIMNET2_COMPARISON_VARIANTS = ("aimnet2-canonical", "aimnet2-cute")
AIMNET2_SAME_SIZE_PARITY_ATOMS = 1125


@dataclass(frozen=True)
class Timing:
    warmups: int
    samples: int
    min_elapsed_ms: float


@dataclass(frozen=True)
class Execution:
    implementation: str
    mode: str
    execution: str
    variant: str


def execution_for(
    family: str, implementation: str, mode: str, *, variant: str | None = None
) -> Execution:
    """Resolve the supported execution path for a family and benchmark curve.

    Parameters
    ----------
    family : str
        Model family identifier (``aimnet2``, ``mace``, ``sevennet``, or ``uma``).
    implementation : str
        ``"upstream"`` reference or ``"native"`` implementation.
    mode : str
        ``"EFS"`` inference or ``"training"`` workload.
    variant : str or None, optional
        Opt into FastF32 for native UMA EFS, or an AIMNet2
        comparison route for native AIMNet2 EFS.

    Returns
    -------
    Execution
        Implementation, mode, execution mode, and variant selected by the
        benchmark contract.

    Raises
    ------
    ValueError
        If the family, implementation, or mode is unsupported.
    """
    if family not in {"aimnet2", "mace", "sevennet", "uma"}:
        raise ValueError(f"unsupported capacity family: {family}")
    if implementation not in {"upstream", "native"}:
        raise ValueError(f"unsupported implementation: {implementation}")
    if mode not in MODES:
        raise ValueError(f"unsupported capacity mode: {mode}")
    if variant in AIMNET2_COMPARISON_VARIANTS:
        if (family, implementation, mode) != ("aimnet2", "native", "EFS"):
            raise ValueError("AIMNet2 route comparison supports native AIMNet2 EFS only")
        return Execution(implementation, mode, "compiled", variant)
    if variant == "fastf32":
        if (family, implementation, mode) != ("uma", "native", "EFS"):
            raise ValueError("FastF32 capacity supports native UMA EFS inference only")
        return Execution(implementation, mode, "compiled", variant)
    if variant is not None:
        raise ValueError(f"unsupported capacity variant: {variant}")
    if family == "uma":
        if implementation == "upstream":
            return Execution(implementation, mode, "eager", "upstream")
        return Execution(implementation, mode, "compiled", "nvalchemi_models")
    if implementation == "upstream" and mode == "training":
        return Execution(implementation, mode, "eager", "upstream")
    if implementation == "upstream":
        return Execution(
            implementation,
            mode,
            "compiled",
            "cueq" if family == "mace" else "upstream",
        )
    return Execution(implementation, mode, "compiled", "nvalchemi_models")


@dataclass(frozen=True)
class BenchmarkRequest:
    model: str
    family: str
    checkpoint_path: str
    task: str | None
    device: str
    timing: Timing
    execution: Execution
    charge: int | float | None = None
    spin_multiplicity: int | None = None
    unpaired_spin: int | None = None
    representation: str | None = None

    def point(self, atom_count: int) -> dict[str, Any]:
        """Serialize one JSON-compatible point request for the isolated child.

        Parameters
        ----------
        atom_count : int
            Number of atoms in the alpha-quartz supercell to prepare and measure.

        Returns
        -------
        dict[str, Any]
            Child protocol record containing model identity, checkpoint, task,
            implementation, execution mode, workload, and timing settings.

        """
        point = {
            "model": self.model,
            "family": self.family,
            "checkpoint_path": self.checkpoint_path,
            "task": self.task,
            "device": self.device,
            "atom_count": atom_count,
            "implementation": self.execution.implementation,
            "mode": self.execution.mode,
            "execution": self.execution.execution,
            "variant": self.execution.variant,
            "precision": "float32",
            "workload_definition": {"kind": "alpha_quartz"},
            "charge": self.charge,
            "spin_multiplicity": self.spin_multiplicity,
            "timing": asdict(self.timing),
        }
        if self.unpaired_spin is not None:
            point["unpaired_spin"] = self.unpaired_spin
        if self.representation is not None:
            point["representation"] = self.representation
        return point
