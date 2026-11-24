# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared training loss for capacity benchmark adapters."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from nvalchemi_models.potentials import PotentialRequest


def predictor_request(mode: str) -> PotentialRequest:
    """Translate a capacity mode into the predictor's requested observables.

    Parameters
    ----------
    mode : str
        Capacity mode: ``E``, ``EF``, ``EFS``, or ``training``.

    Returns
    -------
    PotentialRequest
        Immutable request containing energy and the derivatives required by
        ``mode``.

    Raises
    ------
    ValueError
        If ``mode`` is not supported.
    """
    from nvalchemi_models.potentials import PotentialRequest

    modes = {
        "E": PotentialRequest(),
        "EF": PotentialRequest(("energy", "forces")),
        "EFS": PotentialRequest(("energy", "forces", "stress")),
        "training": PotentialRequest(("energy", "forces", "stress")),
    }
    try:
        return modes[mode]
    except KeyError as error:
        raise ValueError(f"unsupported benchmark mode: {mode!r}") from error


def training_loss(
    energy: torch.Tensor,
    forces: torch.Tensor | None,
    stress: torch.Tensor | None,
    *,
    atom_count: int,
    mode: str,
) -> torch.Tensor:
    """Compute the benchmark energy, force, and stress training loss.

    Parameters
    ----------
    energy : torch.Tensor
        Per-structure energy in eV.
    forces : torch.Tensor or None
        Per-atom Cartesian forces in eV/Å. Required for ``EF``, ``EFS``, and
        ``training`` modes.
    stress : torch.Tensor or None
        Per-structure stress in eV/Å³. Required for ``EFS`` and ``training``
        modes.
    atom_count : int
        Number of atoms in each structure.
    mode : str
        Benchmark mode: ``E``, ``EF``, ``EFS``, or ``training``.

    Returns
    -------
    torch.Tensor
        Scalar loss: mean squared energy per atom plus the requested mean
        squared force and stress terms.
    """
    if atom_count < 1:
        raise ValueError("atom_count must be positive")
    loss = (energy / atom_count).square().mean()
    if mode in {"EF", "EFS", "training"}:
        if forces is None:
            raise ValueError("forces are required for this training loss")
        loss = loss + forces.square().mean()
    if mode in {"EFS", "training"}:
        if stress is None:
            raise ValueError("stress is required for this training loss")
        loss = loss + stress.square().mean()
    return loss
