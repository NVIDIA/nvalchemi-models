# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

"""Graph sizing and index-value checks used at the public runner boundary."""

from __future__ import annotations

import torch

from nvalchemi_models.nn._graph import resolve_batch_ptr

_INT32_MAX = torch.iinfo(torch.int32).max


def resolve_graph_batch_ptr(
    batch_idx: torch.Tensor,
    num_systems: int | None,
    batch_ptr: torch.Tensor | None,
    *,
    num_atoms: int,
) -> tuple[int, torch.Tensor]:
    """Resolve graph count and pointer before narrowing graph indices.

    Parameters
    ----------
    batch_idx : torch.Tensor
        Original int32 or int64 graph labels.
    num_systems : int or None
        Optional explicit graph count.
    batch_ptr : torch.Tensor or None
        Optional original int32 or int64 graph pointer.
    num_atoms : int
        Atom capacity checked against the compiled index range.

    Returns
    -------
    tuple of int and torch.Tensor
        Graph count and an existing or generated pointer. Supplied int64
        pointers remain int64 until callers finish their diagnostics.

    Raises
    ------
    ValueError
        If capacities exceed the int32 graph-index range, graph count is
        negative, or explicit pointer and count disagree.

    Notes
    -----
    If both sizing inputs are absent, graph count is inferred from the final
    value in the original ``batch_idx`` before any narrowing.
    """
    if num_atoms > _INT32_MAX:
        raise ValueError("graph atom capacity exceeds int32 index range")
    if batch_ptr is not None:
        graph_count = batch_ptr.shape[0] - 1
    elif num_systems is not None:
        graph_count = num_systems
    else:
        graph_count = int(batch_idx[-1]) + 1 if batch_idx.shape[0] else 0
    if graph_count < 0 or graph_count > _INT32_MAX:
        raise ValueError("graph system capacity exceeds int32 index range")
    if num_systems is not None and batch_ptr is not None:
        if batch_ptr.shape[0] != num_systems + 1:
            raise ValueError("batch_ptr must have shape (num_systems + 1,)")
    if batch_ptr is None:
        _, batch_ptr = resolve_batch_ptr(batch_idx, graph_count)
    return graph_count, batch_ptr


def validate_graph_index_values(
    neighbor_list: torch.Tensor,
    batch_idx: torch.Tensor,
    batch_ptr: torch.Tensor,
    *,
    num_atoms: int,
    num_systems: int,
    family_name: str,
) -> None:
    """Check original graph index values before int64 indices are narrowed.

    Parameters
    ----------
    neighbor_list : torch.Tensor
        Neighbor atom indices to validate.
    batch_idx : torch.Tensor
        Graph label for each atom.
    batch_ptr : torch.Tensor
        Cumulative atom counts for each graph.
    num_atoms : int
        Atom capacity used to bound neighbor indices and pointers.
    num_systems : int
        Number of graphs used to bound graph labels.
    family_name : str
        Family label included in diagnostics.

    Raises
    ------
    ValueError
        If any neighbor, graph label, or pointer value lies outside the
        corresponding graph range.
    """
    if neighbor_list.numel() and (
        int(neighbor_list.min().item()) < 0 or int(neighbor_list.max().item()) >= num_atoms
    ):
        raise ValueError(f"{family_name} neighbor_list contains out-of-range atom indices")
    if batch_idx.numel() and (
        int(batch_idx.min().item()) < 0 or int(batch_idx.max().item()) >= num_systems
    ):
        raise ValueError(f"{family_name} batch_idx values are outside the graph range")
    if int(batch_ptr[0].item()) != 0:
        raise ValueError(f"{family_name} batch_ptr must start at 0")
    if int(batch_ptr[-1].item()) != num_atoms:
        raise ValueError(f"{family_name} batch_ptr must end at num_atoms")
    if bool((batch_ptr < 0).any()) or bool((batch_ptr > num_atoms).any()):
        raise ValueError(f"{family_name} batch_ptr contains out-of-range atom boundaries")
