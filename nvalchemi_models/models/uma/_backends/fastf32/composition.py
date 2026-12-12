# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0
"""Native UMA boundary layout adapters; no model or numerical engine copy."""

from __future__ import annotations

from functools import reduce
from math import gcd

import torch
from torch import nn

from nvalchemi_models.nn._linear import ExpertMixtureLinear


def _unique_coefficients(coefficients):
    """Keep exact coefficient rows in first-use order and map systems to routes."""
    if coefficients.shape[0] == 1:
        return coefficients, torch.zeros(1, dtype=torch.int32, device=coefficients.device)
    rows = coefficients.detach().cpu()
    unique, route_ids = [], []
    for index, row in enumerate(rows):
        route = next(
            (route for route, previous in enumerate(unique) if torch.equal(row, rows[previous])),
            None,
        )
        if route is None:
            route = len(unique)
            unique.append(index)
        route_ids.append(route)
    indices = torch.tensor(unique, dtype=torch.long, device=coefficients.device)
    return coefficients.index_select(0, indices), torch.tensor(
        route_ids, dtype=torch.int32, device=coefficients.device
    )


@torch.no_grad()
def canonical_banks(conv, coefficients):
    """Materialize native dense/expert matrices in the kernel complex layout."""

    def effective(layer):
        if type(layer) is nn.Linear:
            return layer.weight.detach().unsqueeze(0)
        if type(layer) is not ExpertMixtureLinear:
            raise TypeError("UMA FastF32 requires native dense or ExpertMixtureLinear weights")
        return torch.einsum("re,eoi->roi", coefficients, layer.weight)

    banks = [effective(conv.fc_m0).mT.contiguous()]
    for mode in conv.so2_m_conv:
        real, imag = effective(mode.fc).split(mode.out_half, dim=1)
        matrix = torch.cat((torch.cat((real, -imag), dim=2), torch.cat((imag, real), dim=2)), dim=1)
        banks.append(matrix.mT.contiguous())
    return tuple(banks)


def system_signature(z, ptr, charge, spin, task, *, batch=None):
    """Equality-safe normalized compositions and conditioning, never edges."""
    z, ptr = z.detach().cpu(), ptr.detach().cpu()
    if ptr.ndim != 1 or ptr.numel() < 2 or int(ptr[0]) != 0 or int(ptr[-1]) != z.numel():
        raise ValueError("UMA FastF32 system boundaries must start at zero and cover all atoms")
    if not bool(torch.all(ptr[1:] > ptr[:-1])):
        raise ValueError("UMA FastF32 requires nonempty contiguous structures")
    if batch is not None:
        expected = torch.searchsorted(ptr[1:].contiguous(), torch.arange(z.numel()), right=True)
        if not torch.equal(batch.detach().cpu(), expected):
            raise ValueError("UMA FastF32 batch labels must match contiguous system boundaries")
    charges, spins = charge.detach().cpu().tolist(), spin.detach().cpu().tolist()
    task = int(task.detach().cpu())
    result = []
    for graph in range(len(ptr) - 1):
        species, counts = torch.unique(
            z[int(ptr[graph]) : int(ptr[graph + 1])], sorted=True, return_counts=True
        )
        if not len(counts):
            raise ValueError("UMA FastF32 requires nonempty structures")
        divisor = reduce(gcd, counts.tolist())
        composition = tuple(zip(species.tolist(), (counts // divisor).tolist(), strict=True))
        result.append((composition, charges[graph], spins[graph], task))
    return tuple(result)
