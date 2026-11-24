# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Species-index lookup tables for integer atomic numbers."""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import nn

from nvalchemi_models._runtime.graph_inputs import skip_eager_validation

__all__ = ("SpeciesLookup",)


class SpeciesLookup(nn.Module):
    """Map atomic numbers to compact indices in the configured species order.

    Parameters
    ----------
    atomic_numbers : sequence of int
        Species table in the exact order used by the model.
    reserve_zero : bool, default False
        Whether a zero entry is a reserved checkpoint padding slot.
        Atomic number zero remains invalid for runtime atoms.
    validate_inputs : bool, default False
        Whether to check atomic-number values outside compilation and tracing.
        Set this to ``True`` to enable value diagnostics.
    """

    def __init__(
        self,
        atomic_numbers: Sequence[int],
        *,
        reserve_zero: bool = False,
        validate_inputs: bool = False,
    ) -> None:
        super().__init__()
        order = tuple(int(number) for number in atomic_numbers)
        if not order or len(set(order)) != len(order):
            raise ValueError("atomic_numbers must be non-empty and unique")
        if reserve_zero:
            if 0 not in order or any(number < 0 for number in order):
                raise ValueError("a reserved zero slot requires atomic_numbers to include zero")
        elif any(number <= 0 for number in order):
            raise ValueError("atomic_numbers must be positive")
        lookup = torch.full((max(order) + 1,), -1, dtype=torch.int32)
        for index, number in enumerate(order):
            if number > 0:
                lookup[number] = index
        self.atomic_numbers = order
        self.reserve_zero = reserve_zero
        self.validate_inputs = validate_inputs
        self.register_buffer("lookup", lookup, persistent=False)

    def forward(self, atomic_numbers: torch.Tensor) -> torch.Tensor:
        """Map runtime atomic numbers to their configured compact indices.

        Parameters
        ----------
        atomic_numbers : torch.Tensor, shape (N,), dtype int32
            Runtime atomic numbers. Reserved zero padding entries are not valid
            runtime atoms.

        Returns
        -------
        torch.Tensor, shape (N,), dtype int32
            Compact indices in the configured species order.

        Raises
        ------
        ValueError
            If the input rank, dtype, device, positivity, or species membership
            does not match this lookup table.
        """
        if atomic_numbers.ndim != 1 or atomic_numbers.dtype != torch.int32:
            raise ValueError("atomic_numbers must be a one-dimensional int32 tensor")
        if atomic_numbers.device != self.lookup.device:
            raise ValueError("atomic_numbers and species lookup must share a device")
        eager_checks = self.validate_inputs and not skip_eager_validation()
        if eager_checks:
            if atomic_numbers.numel() and int(atomic_numbers.min().item()) < 1:
                raise ValueError("atomic_numbers must contain positive atomic numbers")
            if atomic_numbers.numel() and int(atomic_numbers.max().item()) >= self.lookup.numel():
                raise ValueError("atomic number is not present in config.atomic_numbers")
        indices = torch.index_select(self.lookup, 0, atomic_numbers)
        if eager_checks:
            if bool((indices < 0).any()):
                raise ValueError("atomic number is not present in config.atomic_numbers")
        return indices
