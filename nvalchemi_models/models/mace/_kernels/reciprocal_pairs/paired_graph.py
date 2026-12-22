# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build the pair-major MACE graph used by reciprocal radial FastF32."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import cache

import torch
from torch.fx.experimental.proxy_tensor import get_proxy_mode

from nvalchemi_models.inputs import validate_graph_index

_INT32_PAIR_COUNT_LIMIT = torch.iinfo(torch.int32).max


@dataclass(frozen=True, slots=True)
class ExpandedPairedGraph:
    """A full directed COO graph whose reciprocal relationship is arithmetic.

    For ``P`` input pairs, directed columns ``[:P]`` retain the input order and
    columns ``[P:]`` contain the corresponding reversed edges in the same
    order. Consequently, the first ``P`` directed rows are contiguous radial
    representatives, ``pair_id(edge) == edge % P``, and reciprocal edges are
    separated by exactly ``P`` rows.
    """

    edge_index: torch.Tensor
    shifts: torch.Tensor
    pair_count: int | torch.SymInt


def pair_major_edge_to_pair(
    pair_count: int | torch.SymInt,
    *,
    dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor:
    """Return ``[0..P-1, 0..P-1]`` for pair-major directed rows."""
    pair_ids = torch.arange(pair_count, dtype=dtype, device=device)
    return pair_ids.repeat(2)


def pair_major_pair_to_edges(
    pair_count: int | torch.SymInt,
    *,
    dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor:
    """Return arithmetic reciprocal rows ``[p, P+p]`` for every pair."""
    pair_ids = torch.arange(pair_count, dtype=dtype, device=device)
    return torch.stack((pair_ids, pair_ids + pair_count), dim=1)


def _canonical_orientation_mask(
    edge_index: torch.Tensor,
    shifts: torch.Tensor,
) -> torch.Tensor:
    """Choose one deterministic orientation of every reciprocal edge pair."""
    source, destination = edge_index
    self_edge = source == destination
    positive_self_shift = (shifts[:, 0] > 0) | (
        (shifts[:, 0] == 0) & ((shifts[:, 1] > 0) | ((shifts[:, 1] == 0) & (shifts[:, 2] > 0)))
    )
    return (source < destination) | (self_edge & positive_self_shift)


def _fixed_extent_representatives(
    edge_index: torch.Tensor,
    shifts: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compact canonical rows without a data-dependent output shape.

    ``torch.nonzero(mask)`` exposes the number of selected rows as a runtime
    tensor extent.  That forces a CUDA-to-host size query in eager execution
    and is not suitable for the per-step MD path.  A prefix sum gives every
    selected row a unique destination in ``[0, P)``.  Unselected rows all write
    the unused sentinel row ``P``; slicing it away leaves a fixed-size result.
    Exact validation remains a separate control-plane operation.
    """
    edge_count = edge_index.shape[1]
    pair_count = edge_count // 2
    orientation = _canonical_orientation_mask(edge_index, shifts)
    rank = torch.cumsum(orientation.to(torch.int64), dim=0) - 1
    sentinel = torch.full_like(rank, pair_count)
    destination = torch.where(orientation & (rank < pair_count), rank, sentinel)

    forward_edge_index = edge_index.new_zeros((2, pair_count + 1))
    forward_edge_index.index_copy_(1, destination, edge_index)
    forward_shifts = shifts.new_zeros((pair_count + 1, 3))
    forward_shifts.index_copy_(0, destination, shifts)
    return forward_edge_index[:, :pair_count], forward_shifts[:pair_count]


def _fixed_extent_pair_major_int32(
    edge_index: torch.Tensor,
    shifts: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build exact-size pair-major tensors with aligned contiguous endpoint rows."""
    edge_count = edge_index.shape[1]
    pair_count = edge_count // 2
    orientation = _canonical_orientation_mask(edge_index, shifts)
    rank = torch.cumsum(orientation.to(torch.int32), dim=0, dtype=torch.int32) - 1
    sentinel = torch.full_like(rank, pair_count)
    destination = torch.where(
        orientation & (rank < pair_count),
        rank,
        sentinel,
    ).to(torch.int64)

    # Column P is a disposable sentinel during compaction. Every unselected
    # row may write it, but the reciprocal copy overwrites it before return.
    # Selected rows have unique destinations [0, P), preserving stable order.
    # Use 2P throughout: parity guards alone do not normalize symbolic E to 2P.
    # Keep a dense backing allocation until all mutations finish. Functional
    # index_copy normalizes its output to contiguous storage, so an initially
    # strided [2, 2P] allocation loses its alignment during AOT functionalization.
    # Both row offsets below stay 16-byte aligned for every P. A small storage
    # gap is always present to avoid specializing on odd/even P; it is never an
    # edge and no caller-visible tensor contains dummy rows or columns.
    endpoint_stride = 4 * ((pair_count + 2) // 2)
    # Keep any underfilled slots initialized even for a malformed trusted list.
    paired_storage = edge_index.new_zeros((2, endpoint_stride))
    paired_storage.index_copy_(1, destination, edge_index)
    paired_storage[:, pair_count : 2 * pair_count].copy_(paired_storage[:, :pair_count].flip(0))
    paired_edge_index = paired_storage[:, : 2 * pair_count]
    paired_shifts = shifts.new_zeros((2 * pair_count, 3))
    paired_shifts.index_copy_(0, destination, shifts)
    paired_shifts[pair_count:].copy_(-paired_shifts[:pair_count])
    return paired_edge_index, paired_shifts


@cache
def _compiled_fixed_extent_pair_major_int32() -> Callable[
    [torch.Tensor, torch.Tensor],
    tuple[torch.Tensor, torch.Tensor],
]:
    """Create the one topology-independent dynamic Inductor callable lazily."""
    return torch.compile(
        _fixed_extent_pair_major_int32,
        dynamic=True,
        fullgraph=True,
        options={"triton.cudagraphs": False},
    )


def _fixed_extent_pair_major(
    edge_index: torch.Tensor,
    shifts: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Select the qualified compiled path or preserve the general eager path."""
    if edge_index.is_cuda and shifts.dtype == torch.int32:
        # An enclosing Dynamo/make_fx trace owns compilation. Inline the same
        # qualified int32 operations rather than nesting the cached compiler.
        if torch.compiler.is_compiling() or get_proxy_mode() is not None:
            return _fixed_extent_pair_major_int32(edge_index, shifts)
        return _compiled_fixed_extent_pair_major_int32()(edge_index, shifts)
    forward_edge_index, forward_shifts = _fixed_extent_representatives(
        edge_index,
        shifts,
    )
    return (
        torch.cat(
            (forward_edge_index, forward_edge_index.flip(0)),
            dim=1,
        ).contiguous(),
        torch.cat((forward_shifts, -forward_shifts), dim=0).contiguous(),
    )


def _stable_lexicographic_order(
    edge_index: torch.Tensor,
    shifts: torch.Tensor,
) -> torch.Tensor:
    """Return an exact row ordering without combining unlike column dtypes."""
    order = torch.arange(
        edge_index.shape[1],
        dtype=torch.int64,
        device=edge_index.device,
    )
    columns = (
        edge_index[0],
        edge_index[1],
        shifts[:, 0],
        shifts[:, 1],
        shifts[:, 2],
    )
    for column in reversed(columns):
        relative_order = torch.argsort(
            column.index_select(0, order),
            stable=True,
        )
        order = order.index_select(0, relative_order)
    return order


def _validate_exact_reciprocity(
    edge_index: torch.Tensor, shifts: torch.Tensor, *, require_int32_images: bool = False
) -> None:
    """Check the original-width graph without casting or rebuilding pairs."""
    if shifts.is_floating_point():
        if not bool(torch.isfinite(shifts).all()):
            raise ValueError("floating-point shifts must be finite")
    elif require_int32_images:
        validate_graph_index(
            shifts,
            name="edge_shifts reciprocal",
            check_values=True,
            min_value=-torch.iinfo(torch.int32).max,
        )
    elif bool((shifts == torch.iinfo(shifts.dtype).min).any()):
        raise ValueError("reciprocal shifts contain an integer minimum that cannot be negated")
    pair_count = edge_index.shape[1] // 2
    representative_count = int(_canonical_orientation_mask(edge_index, shifts).sum().item())
    if representative_count != pair_count:
        raise ValueError("full COO does not contain exactly one canonical row per reciprocal pair")

    reverse_edges = edge_index.flip(0)
    reverse_shifts = -shifts
    input_order = _stable_lexicographic_order(edge_index, shifts)
    reverse_order = _stable_lexicographic_order(reverse_edges, reverse_shifts)
    if not torch.equal(
        edge_index.index_select(1, input_order), reverse_edges.index_select(1, reverse_order)
    ) or not torch.equal(
        shifts.index_select(0, input_order), reverse_shifts.index_select(0, reverse_order)
    ):
        raise ValueError("full COO does not contain exact reciprocal endpoints and shifts")


def canonicalize_reciprocal_full_coo(
    edge_index: torch.Tensor,
    shifts: torch.Tensor,
    *,
    validate_reciprocity: bool,
) -> ExpandedPairedGraph:
    """Convert an ordinary reciprocal full COO list to pair-major order.

    The existing neighbor-list implementation remains unchanged. This helper
    selects one deterministic orientation directly from its full directed
    output and appends the arithmetic reverse block consumed by the MACE-only
    reciprocal radial backend. It builds fresh tensors for every input graph
    and retains no topology on the model.

    ``validate_reciprocity=True`` proves that the input and its reverse have
    identical multisets of endpoints and shifts. The exact proof sorts tensor
    columns and synchronizes when CUDA results are converted to a Python
    decision, so production callers use it at predictor construction or in
    explicit input-validation mode rather than on every MD step. The fast path
    therefore has an explicit contract: every later full COO list must come
    from the same exactly reciprocal full-list builder. Set model
    ``validate_inputs=True`` when that producer cannot be trusted.
    """
    if not isinstance(edge_index, torch.Tensor):
        raise TypeError("edge_index must be a torch.Tensor")
    if not isinstance(shifts, torch.Tensor):
        raise TypeError("shifts must be a torch.Tensor")
    if not isinstance(validate_reciprocity, bool):
        raise TypeError("validate_reciprocity must be a bool")
    if edge_index.ndim != 2 or edge_index.shape[0] != 2:
        raise ValueError("edge_index must have shape [2, num_directed_edges]")
    if edge_index.dtype != torch.int32:
        raise TypeError("MACE reciprocal full edge_index must use int32")
    # Keep E and P symbolic inside the complete-calculation make_fx trace.
    # These checks record parity/range/shape predicates, not an exact-E guard.
    edge_count = edge_index.shape[1]
    if edge_count == 0 or edge_count % 2:
        raise ValueError("MACE reciprocal radial requires a positive even edge count")
    if edge_count // 2 > _INT32_PAIR_COUNT_LIMIT:
        raise ValueError("MACE reciprocal radial supports at most int32-max physical pairs")
    if shifts.ndim != 2 or tuple(shifts.shape) != (edge_count, 3):
        raise ValueError("shifts must have shape [num_directed_edges, 3]")
    if shifts.device != edge_index.device:
        raise ValueError("edge_index and shifts must share one device")
    signed_integer_dtypes = (torch.int8, torch.int16, torch.int32, torch.int64)
    if not shifts.is_floating_point() and shifts.dtype not in signed_integer_dtypes:
        raise TypeError("shifts must use a floating-point or signed-integer dtype")
    if validate_reciprocity:
        _validate_exact_reciprocity(edge_index, shifts)
    paired_edge_index, paired_shifts = _fixed_extent_pair_major(
        edge_index,
        shifts,
    )
    return ExpandedPairedGraph(
        edge_index=paired_edge_index,
        shifts=paired_shifts,
        pair_count=edge_count // 2,
    )
