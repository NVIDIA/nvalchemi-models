# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0
# Developed using AIMNetCentral source as an implementation reference:
# https://github.com/isayevlab/aimnetcentral
# Upstream provenance and retained notices: .licenses/Third_party_attr_source.txt.

"""AIMNet2 charge and spin input normalization."""

from __future__ import annotations

import torch


def validate_native_field(
    value: torch.Tensor,
    *,
    name: str,
    batch_size: int,
    device: torch.device,
) -> torch.Tensor:
    """Require one native AIMNet2 conditioning vector without converting it."""
    if not isinstance(value, torch.Tensor):
        raise TypeError(f"{name} must be a tensor")
    if value.shape != (batch_size,):
        raise ValueError(f"{name} must have native shape float32 [B]")
    if value.dtype != torch.float32:
        raise ValueError(f"{name} must use native dtype torch.float32")
    if value.device != device:
        raise ValueError(f"{name} must be on the same device as the model")
    return value


def _normalize_field(
    value: torch.Tensor,
    *,
    name: str,
    batch_size: int,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Validate one public graph field and return its model-dtype vector."""
    native = validate_native_field(
        value,
        name=name,
        batch_size=batch_size,
        device=device,
    )
    return native.to(dtype=dtype)


def normalize_charge_spin(
    charge: torch.Tensor,
    spin: torch.Tensor | None,
    *,
    batch_size: int,
    device: torch.device,
    dtype: torch.dtype,
    variant: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Normalize consumed AIMNet2 fields while preserving base spin omission."""
    charge_values = _normalize_field(
        charge,
        name="charge",
        batch_size=batch_size,
        device=device,
        dtype=dtype,
    )
    if variant == "aimnet2":
        return charge_values, torch.zeros_like(charge_values)
    if spin is None:
        raise ValueError("AIMNet2-NSE requires the spin field")
    spin_values = _normalize_field(
        spin,
        name="spin",
        batch_size=batch_size,
        device=device,
        dtype=dtype,
    )
    return charge_values, spin_values
