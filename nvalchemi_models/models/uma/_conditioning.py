# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0
# Developed using fairchem/UMA source as an implementation reference:
# https://github.com/facebookresearch/fairchem
# Upstream provenance and retained notices: .licenses/Third_party_attr_source.txt.

"""UMA public charge and spin normalization."""

from __future__ import annotations

import torch

from nvalchemi_models._runtime.graph_inputs import (
    flatten_graph_conditioning,
    skip_eager_validation,
)
from nvalchemi_models.models.uma.config import UMAConfig, UMAMergeConditioning


def _eager_value_validation(enabled: bool) -> bool:
    return enabled and not skip_eager_validation()


def validate_merge_conditioning_config(
    conditioning: UMAMergeConditioning, config: UMAConfig
) -> None:
    """Validate merged exemplar values against their configured UMA tables."""
    if any(number >= config.element_table_size for number in conditioning.atomic_numbers):
        raise ValueError("merge conditioning atomic number exceeds the UMA element table")
    if not config.charge_min <= conditioning.charge <= config.charge_max:
        raise ValueError("merge conditioning charge is outside the configured range")
    if not (
        config.spin_multiplicity_min
        <= conditioning.spin_multiplicity
        <= config.spin_multiplicity_max
    ):
        raise ValueError("merge conditioning spin multiplicity is outside the configured range")
    if not 0 <= conditioning.task_index < config.num_public_tasks:
        raise ValueError("merge conditioning task_index is outside the public task table")


def _check_values(
    values: torch.Tensor,
    *,
    name: str,
    minimum: int,
    maximum: int,
) -> None:
    # Comparisons on unsigned dtypes differ across backends, and comparing an
    # unsigned value with a negative Python bound can wrap. Float64 preserves
    # the small configured bounds while keeping uint64 values above int64 from
    # wrapping into an apparently valid signed value.
    numeric = values.to(torch.float64)
    if values.is_floating_point():
        if not bool(torch.isfinite(numeric).all()):
            raise ValueError(f"{name} values must be finite")
        if not bool((numeric == numeric.trunc()).all()):
            raise ValueError(f"{name} values must be integral")
    if not bool(((numeric >= minimum) & (numeric <= maximum)).all()):
        raise ValueError(f"{name} values are outside the configured range")


def validate_task_index(
    task_index: torch.Tensor,
    *,
    num_tasks: int,
    device: torch.device,
    validate_values: bool,
) -> None:
    """Check the shared UMA task selector before table lookup."""
    if not isinstance(task_index, torch.Tensor):
        raise TypeError("task_index must be a tensor")
    if task_index.dtype != torch.int32 or task_index.ndim != 0:
        raise ValueError("task_index must be an int32 scalar tensor")
    if task_index.device != device:
        raise ValueError("task_index must be on the same device as the model")
    if _eager_value_validation(validate_values) and not bool(
        ((task_index >= 0) & (task_index < num_tasks)).item()
    ):
        raise ValueError("task_index is outside the public task table")


def validate_original_values(
    charge: torch.Tensor | None,
    spin: torch.Tensor | None,
    *,
    batch_size: int,
    device: torch.device,
    config: UMAConfig,
    validate_values: bool,
) -> None:
    """Validate explicit UMA charge/spin values before any integer conversion."""
    charge_values = (
        None
        if charge is None
        else flatten_graph_conditioning(charge, name="charge", batch_size=batch_size, device=device)
    )
    spin_values = (
        None
        if spin is None
        else flatten_graph_conditioning(spin, name="spin", batch_size=batch_size, device=device)
    )
    if not _eager_value_validation(validate_values):
        return
    if charge_values is not None:
        _check_values(
            charge_values,
            name="charge",
            minimum=config.charge_min,
            maximum=config.charge_max,
        )
    if spin_values is not None:
        _check_values(
            spin_values,
            name="spin",
            minimum=config.spin_multiplicity_min - 1,
            maximum=config.spin_multiplicity_max - 1,
        )


def _select_default(table: torch.Tensor, task_index: torch.Tensor, batch_size: int) -> torch.Tensor:
    """Select one task-conditioned default and broadcast it across the batch."""
    selected = torch.index_select(table, 0, task_index.reshape(1))
    return selected.expand(batch_size)


def normalize_conditioning(
    charge: torch.Tensor | None,
    spin: torch.Tensor | None,
    task_index: torch.Tensor,
    *,
    batch_size: int,
    device: torch.device,
    config: UMAConfig,
    default_charge: torch.Tensor,
    default_spin_multiplicity: torch.Tensor,
    validate_values: bool,
    allow_scalar: bool = False,
    output_dtype: torch.dtype = torch.int32,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Normalize charge and spin, defaulting to the backbone's native int32 dtype."""
    validate_task_index(
        task_index,
        num_tasks=config.num_public_tasks,
        device=device,
        validate_values=validate_values,
    )
    charge_values = (
        _select_default(default_charge, task_index, batch_size)
        if charge is None
        else flatten_graph_conditioning(
            charge,
            name="charge",
            batch_size=batch_size,
            device=device,
            allow_scalar=allow_scalar,
        )
    )
    if spin is None:
        spin_multiplicity = _select_default(default_spin_multiplicity, task_index, batch_size)
    else:
        spin_values = flatten_graph_conditioning(
            spin,
            name="spin",
            batch_size=batch_size,
            device=device,
            allow_scalar=allow_scalar,
        )
        if _eager_value_validation(validate_values):
            _check_values(
                spin_values,
                name="spin",
                minimum=config.spin_multiplicity_min - 1,
                maximum=config.spin_multiplicity_max - 1,
            )
        # Public spin is 2S; the backbone consumes multiplicity 2S + 1.
        spin_multiplicity = spin_values.to(output_dtype) + 1

    if charge is not None and _eager_value_validation(validate_values):
        _check_values(
            charge_values,
            name="charge",
            minimum=config.charge_min,
            maximum=config.charge_max,
        )
    return charge_values.to(output_dtype), spin_multiplicity.to(output_dtype)
