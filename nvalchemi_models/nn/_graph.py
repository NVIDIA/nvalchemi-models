# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Public graph reductions and batch-pointer resolution."""

from __future__ import annotations

import torch

__all__ = ("resolve_batch_ptr", "scatter_sum", "sum_nodes_by_graph")


def scatter_sum(src: torch.Tensor, index: torch.Tensor, dim_size: int) -> torch.Tensor:
    """Sum rows of ``src`` into an output indexed by ``index`` along dim 0.

    Parameters
    ----------
    src : torch.Tensor
        Source tensor of shape ``(N, ...)``.
    index : torch.Tensor
        1-D integer tensor of length ``N`` giving the destination row for each
        source row.
    dim_size : int
        Number of rows in the output (size of dim 0).

    Returns
    -------
    torch.Tensor
        Tensor of shape ``(dim_size, ...)`` where output row ``i`` is the sum of
        all ``src`` rows whose index equals ``i``.

    """
    out = src.new_zeros((dim_size, *src.shape[1:]))
    out.index_add_(0, index, src)
    return out


def sum_nodes_by_graph(
    node_values: torch.Tensor,
    batch: torch.Tensor,
    num_graphs: int,
    *,
    dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Sum per-node scalar values into one value for every graph.

    Parameters
    ----------
    node_values : torch.Tensor
        Per-node scalar values of shape ``(num_nodes,)``.
    batch : torch.Tensor
        Graph index for each node.
    num_graphs : int
        Number of graphs in the batch.
    dtype : torch.dtype or None, optional
        Accumulation dtype. ``None`` retains the input dtype.

    Returns
    -------
    torch.Tensor
        One scalar sum for each graph.

    """
    values = node_values if dtype is None else node_values.to(dtype=dtype)
    return scatter_sum(values.reshape(-1, 1), batch, num_graphs).squeeze(-1)


def resolve_batch_ptr(
    batch_idx: torch.Tensor,
    num_systems: int | None = None,
    batch_ptr: torch.Tensor | None = None,
) -> tuple[int, torch.Tensor]:
    """Resolve the number of systems and the atom pointer of a sorted batch.

    ``batch_idx`` must be sorted by system, so that the atoms of system ``s``
    occupy ``batch_ptr[s]:batch_ptr[s + 1]``. Sortedness and the values of a
    supplied ``batch_ptr`` are not checked.

    Parameters
    ----------
    batch_idx : torch.Tensor
        System index for each atom, with shape ``(N,)``, sorted ascending.
    num_systems : int or None, optional
        Number of systems ``B``. When ``None`` it is taken from ``batch_ptr``
        or, if that is also ``None``, from the last entry of ``batch_idx``.
    batch_ptr : torch.Tensor or None, optional
        Cumulative atom counts with shape ``(B + 1,)``. When ``None`` it is
        computed with ``torch.searchsorted`` over ``batch_idx``.

    Returns
    -------
    tuple of int and torch.Tensor
        ``B`` and the ``int32`` atom pointer with shape ``(B + 1,)``. A supplied
        ``batch_ptr`` is returned unchanged.

    Raises
    ------
    ValueError
        If both ``num_systems`` and ``batch_ptr`` are given and
        ``batch_ptr.shape[0] != num_systems + 1``. No pointer values are read.

    Notes
    -----
    When both ``num_systems`` and ``batch_ptr`` are omitted, ``B`` is read from
    ``batch_idx[-1]``. That is a device-to-host synchronization and cannot be
    traced; pass either argument to avoid it. An empty ``batch_idx`` gives
    ``B = 0``. Systems with no atoms are valid when ``num_systems`` or
    ``batch_ptr`` is supplied, since they cannot be detected from ``batch_idx``.
    """
    if batch_ptr is not None:
        if num_systems is not None and batch_ptr.shape[0] != num_systems + 1:
            raise ValueError("batch_ptr must have shape (num_systems + 1,)")
        return batch_ptr.shape[0] - 1, batch_ptr
    if num_systems is None:
        num_systems = int(batch_idx[-1]) + 1 if batch_idx.shape[0] > 0 else 0
    boundaries = torch.arange(num_systems + 1, device=batch_idx.device, dtype=batch_idx.dtype)
    return num_systems, torch.searchsorted(batch_idx.contiguous(), boundaries, out_int32=True)
