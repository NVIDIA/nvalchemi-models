# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared validation for prepared source-sorted COO model inputs."""

from __future__ import annotations

from collections.abc import Callable, Mapping

import torch

from nvalchemi_models._runtime.graph_inputs import skip_eager_validation


def _validate_prepared_coo_inputs(
    inputs: Mapping[str, torch.Tensor],
    *,
    family: str,
    required_inputs: frozenset[str],
    optional_inputs: frozenset[str],
    check_values: bool,
    validate_execution: Callable[[], None],
) -> None:
    """Check common prepared COO structure and optional eager value constraints.

    Family-specific conditioning and species checks remain with the caller. The
    supplied family check runs after shared structural checks and before shared
    data-dependent diagnostics.
    """
    if not isinstance(inputs, Mapping):
        raise TypeError(f"{family} inputs must be a tensor mapping")
    missing = required_inputs - inputs.keys()
    unknown = inputs.keys() - (required_inputs | optional_inputs)
    if missing:
        raise ValueError(f"{family} inputs are missing required keys: {sorted(missing)}")
    if unknown:
        raise ValueError(f"{family} inputs contain undeclared keys: {sorted(unknown)}")
    if any(not isinstance(value, torch.Tensor) for value in inputs.values()):
        raise TypeError(f"{family} model inputs must be tensors")

    atomic_numbers = inputs["atomic_numbers"]
    batch_idx = inputs["batch_idx"]
    batch_ptr = inputs["batch_ptr"]
    edge_index = inputs["edge_index"]
    edge_vectors = inputs["edge_vectors"]
    if atomic_numbers.ndim != 1 or atomic_numbers.dtype != torch.int32:
        raise ValueError("atomic_numbers must be int32 [N]")
    if batch_idx.shape != atomic_numbers.shape or batch_idx.dtype != torch.int32:
        raise ValueError("batch_idx must be int32 [N]")
    if batch_ptr.ndim != 1 or batch_ptr.shape[0] < 2 or batch_ptr.dtype != torch.int32:
        raise ValueError("batch_ptr must be int32 [B+1]")
    if edge_index.ndim != 2 or edge_index.shape[0] != 2 or edge_index.dtype != torch.int32:
        raise ValueError("edge_index must be int32 [2,E]")
    num_edges = edge_index.shape[1]
    if edge_vectors.shape != (num_edges, 3) or edge_vectors.dtype != torch.float32:
        raise ValueError("edge_vectors must be float32 [E,3]")
    distances = inputs.get("edge_distances")
    if distances is not None and (
        distances.shape != (num_edges,) or distances.dtype != torch.float32
    ):
        raise ValueError("edge_distances must be float32 [E]")

    validate_execution()
    if not check_values or skip_eager_validation():
        return

    num_atoms = atomic_numbers.shape[0]
    num_systems = batch_ptr.shape[0] - 1
    if (
        int(batch_ptr[0].item()) != 0
        or int(batch_ptr[-1].item()) != num_atoms
        or bool((batch_ptr[1:] < batch_ptr[:-1]).any())
    ):
        raise ValueError("batch_ptr must be monotonic from 0 through num_atoms")
    if batch_idx.numel() and (
        bool((batch_idx < 0).any()) or bool((batch_idx >= num_systems).any())
    ):
        raise ValueError("batch_idx values are outside the graph range")
    if batch_idx.numel() > 1 and bool((batch_idx[1:] < batch_idx[:-1]).any()):
        raise ValueError("batch_idx must be sorted by system")
    expected_batch_idx = torch.repeat_interleave(
        torch.arange(num_systems, dtype=torch.int32, device=batch_idx.device),
        batch_ptr[1:] - batch_ptr[:-1],
        output_size=num_atoms,
    )
    if not torch.equal(batch_idx, expected_batch_idx):
        raise ValueError("batch_idx must match contiguous groups defined by batch_ptr")
    if edge_index.numel():
        if bool((edge_index < 0).any()) or bool((edge_index >= num_atoms).any()):
            raise ValueError("edge_index contains out-of-range atoms")
        if bool((edge_index[0, 1:] < edge_index[0, :-1]).any()):
            raise ValueError("COO source indices in edge_index[0] must be nondecreasing")
        if not torch.equal(batch_idx[edge_index[0]], batch_idx[edge_index[1]]):
            raise ValueError("edge endpoints must belong to the same system")
    if not bool(torch.isfinite(edge_vectors).all()):
        raise ValueError("edge_vectors must be finite")
    if distances is not None:
        if not bool(torch.isfinite(distances).all()) or bool((distances < 0).any()):
            raise ValueError("edge_distances must be finite and non-negative")
        vector_norms = torch.linalg.vector_norm(edge_vectors, dim=1)
        if not torch.allclose(distances, vector_norms, rtol=1e-5, atol=1e-6):
            raise ValueError("edge_distances must match edge_vectors norms")
