# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Neighbor-matrix preparation shared by every PET layer.

PET starts with a padded neighbor matrix. Each forward pass follows this
path::

    PETModel._forward_with_operations
    |-- _prepare_neighbors
    |   |-- select_adaptive_neighbors (adaptive cutoffs, exact sizing)
    |   |   |-- _adaptive_keep: _valid_slots, _masked_geometry, atomic
    |   |   |   cutoffs and the keep mask on the full list
    |   |   `-- compact kept edges in input order to the data-dependent K' and E
    |   |-- select_adaptive_neighbors_capped (adaptive cutoffs, capped sizing)
    |   |   |-- _adaptive_keep, as above
    |   |   `-- rank kept edges and truncate to the fixed K' and E limits
    |   `-- prepare_neighbor_data
    |       |-- _valid_slots and _masked_geometry on the selected or full list
    |       |-- reverse_neighbor_slots to find surviving reverse edges
    |       |-- permute_rows to gather partner cutoffs (adaptive only)
    |       `-- build cutoff weights and attention bias
    |-- rotate_neighbors (if configured)
    `-- pack_neighbor_data
        `-- pack edge rows, remap reverse indices, and build attention maps

The GNN layers reuse the packed data throughout the forward pass. The
standard edge combination gathers reverse-edge features by packed row.
The optional folded combination uses ``permute_rows`` to move between edge
and pair order.
"""

from __future__ import annotations

__all__ = (
    "adaptive_cutoffs_grid",
    "adaptive_cutoffs_solver",
    "cutoff_bump",
    "cutoff_cosine",
    "pack_neighbor_data",
    "permute_rows",
    "prepare_neighbor_data",
    "reverse_neighbor_slots",
    "select_adaptive_neighbors",
    "select_adaptive_neighbors_capped",
)

from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal, NamedTuple

import torch
import torch._inductor.decomposition as _inductor_decomposition

from nvalchemi_models.models.pet.config import _GRID_MIN_PROBE_CUTOFF

# Floor applied to cutoff factors before taking the log for the attention bias.
# It keeps log() and its gradient finite for tiny positive factors; keys with a
# factor of exactly zero are masked with -inf instead.
_ATTENTION_BIAS_FLOOR = 1e-15

# Added under the square root so padded (zero) vectors keep finite gradients.
_DISTANCE_EPSILON = 1e-15

# Largest squared mismatch, in Angstrom^2, between a slot's vector and the
# negated vector of its reverse candidate. Rounding gives about 1e-10, while a
# different periodic image is off by a whole lattice vector.
_PAIR_MISMATCH_TOLERANCE = 1e-2

# Fixed Newton-bisection iterations of the adaptive-cutoff solver, enough to
# converge to float32 precision.
_SOLVER_ITERATIONS = 10

# Inductor sizes kernels for unbacked sizes from a fallback hint (8192 by
# default), which for K' + 1 squared in the attention backward exceeds the CUDA
# grid. These typical values replace it; they never change results or guards.
_EXACT_TOKENS_HINT = 64
_EXACT_EDGES_HINT = 65_536
# Smallest K' exact sizing uses (empty, masked slots); see exact_adaptive_order.
_EXACT_MIN_SLOTS = 2

# Lower bound of an adaptive cutoff, as a fraction of the maximum cutoff.
_MIN_ADAPTIVE_CUTOFF_FRACTION = 1.0 / 16.0

# ------------------------
# Neighbor data structures
# ------------------------


@dataclass(frozen=True)
class _PreparedNeighbors:
    """Neighbor tensors shared by all PET layers.

    These tensors use the neighbor list's padded ``[N, K]`` layout. Padded slots
    have zero cutoff weight and ``-inf`` attention bias. Their reverse indices
    point to themselves. Flat indices (``j*K + k``) let PET gather reverse-edge
    values in one lookup.

    Attributes
    ----------
    neighbor_species : torch.Tensor, shape (N, K), dtype int32
        Species index of each neighbor.
    cutoff_factors : torch.Tensor, shape (N, K), dtype float32
        Smooth cutoff weights, exactly zero on padded slots and on slots
        without a reverse partner.
    attention_bias : torch.Tensor, shape (N, 1, 1, K+1), dtype float32
        Additive log-cutoff key bias. Slot 0 is the central token (bias 0).
        Keys with a zero cutoff factor (padding, or beyond the cutoff) are
        ``-inf``, so they get exactly zero attention weight.
    geometry_features : torch.Tensor, shape (N, K, 4), dtype float32
        ``(x, y, z, r)`` input of every GNN layer's geometry embedding, zero on
        padded slots.
    reverse_index : torch.Tensor, shape (N*K,), dtype int32
        Flat slot of the reverse pair ``j -> i`` for each slot ``i -> j``.
        Padded slots and slots without a reverse partner point to themselves.
    """

    neighbor_species: torch.Tensor
    cutoff_factors: torch.Tensor
    attention_bias: torch.Tensor
    geometry_features: torch.Tensor
    reverse_index: torch.Tensor


@dataclass(frozen=True)
class _PackedNeighbors:
    """Neighbor tensors shared by all PET layers.

    Edge layers use a flat buffer of ``E`` rows, with unused rows at the end
    to keep its size fixed. Attention uses ``tokens`` to group neighbors by atom.
    The readout uses ``edge_rows`` and ``cutoff_factors`` to sum weighted edge
    energies per atom.

    Attributes
    ----------
    neighbor_species : torch.Tensor, shape (E,), dtype int32
        Species index of each edge row's neighbor.
    geometry_features : torch.Tensor, shape (E, 4), dtype float32
        ``(x, y, z, r)`` of each edge row.
    reverse_index : torch.Tensor, shape (E,), dtype int64
        Edge row of the reverse pair ``j -> i`` for each row ``i -> j``.
        Real rows without a partner map to themselves. Unused rows can point
        to any row.
    cutoff_factors : torch.Tensor, shape (N, K), dtype float32
        Padded cutoff weights from :class:`_PreparedNeighbors`, zero on empty
        slots, used by the readout.
    edge_rows : torch.Tensor, shape (N, K), dtype int64
        Edge row of every padded slot, ``0`` for empty slots (which have a
        zero cutoff factor).
    tokens : _AttentionLayout
        Maps between the packed token buffer and padded attention slots.
    """

    neighbor_species: torch.Tensor
    geometry_features: torch.Tensor
    reverse_index: torch.Tensor
    cutoff_factors: torch.Tensor
    edge_rows: torch.Tensor
    tokens: _AttentionLayout


class _AttentionLayout(NamedTuple):
    """Groups packed tokens by atom for attention.

    Attention updates each atom's central and edge tokens together. Packing
    puts the ``N`` node updates first and the ``E`` edge rows after them, so the
    transformer can split the node and edge features and match residuals to
    the right rows.

    Attributes
    ----------
    attention_bias : torch.Tensor, shape (N, 1, 1, K+1)
        Log-cutoff bias for each key. Slot 0 is the central token. Empty slots
        have bias ``-inf``.
    unpack_indices : torch.Tensor, shape (N, K+1), dtype int64
        For each atom and attention slot, gives the row to read from the
        packed QKV buffer. Empty slots read the atom's central row, and real
        tokens ignore their outputs.
    pack_indices : torch.Tensor, shape (N+E,), dtype int64
        For each packed row, gives the attention output to read back into it.
        The output for atom ``i`` at slot ``s`` has flat index ``i * (K+1) + s``.
    exact_rows : bool
        Whether ``K'`` and ``E`` are the data-dependent sizes of exact sizing.
        Layers then build the ``N+E`` token buffer without ``torch.cat``
        (Inductor can allocate a concatenation before the op that defines
        ``E`` has run), and PyTorch attention uses the explicit softmax.
    """

    attention_bias: torch.Tensor
    unpack_indices: torch.Tensor
    pack_indices: torch.Tensor
    exact_rows: bool = False


# --------------------------
# Cutoff switching functions
# --------------------------


def cutoff_bump(
    distances: torch.Tensor, cutoff: float | torch.Tensor, width: float
) -> torch.Tensor:
    """Evaluate PET's C-infinity bump switching function.

    Parameters
    ----------
    distances : torch.Tensor
        Pair distances in Angstrom.
    cutoff : float or torch.Tensor
        Cutoff radius in Angstrom, scalar or broadcastable per atom.
    width : float
        Width of the switching region in Angstrom.

    Returns
    -------
    torch.Tensor
        One below ``cutoff - width``, zero beyond ``cutoff``.
    """
    scaled = (distances - (cutoff - width)) / width
    # The 1e-6 margin avoids tan() singularities at the region edges.
    clamped = scaled.clamp(1e-6, 1.0 - 1e-6)
    return 0.5 * (1.0 + torch.tanh(1.0 / torch.tan(torch.pi * clamped)))


def cutoff_cosine(
    distances: torch.Tensor, cutoff: float | torch.Tensor, width: float
) -> torch.Tensor:
    """Evaluate PET's width-shifted cosine switching function.

    Parameters
    ----------
    distances : torch.Tensor
        Pair distances in Angstrom.
    cutoff : float or torch.Tensor
        Cutoff radius in Angstrom, scalar or broadcastable per atom.
    width : float
        Width of the switching region in Angstrom.

    Returns
    -------
    torch.Tensor
        One below ``cutoff - width``, zero beyond ``cutoff``.
    """
    scaled = (distances - (cutoff - width)) / width
    return 0.5 * (1.0 + torch.cos(torch.pi * scaled.clamp(0.0, 1.0)))


# ----------------------------------
# Neighbor slot masking and indexing
# ----------------------------------


def _valid_slots(
    neighbor_matrix: torch.Tensor, num_neighbors: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Prepare neighbor indices and a validity mask for N atoms and K slots per atom.

    Parameters
    ----------
    neighbor_matrix : torch.Tensor, shape (N, K)
        Neighbor atom indices, with real neighbors first in each row.
    num_neighbors : torch.Tensor, shape (N,)
        Number of neighbor slots to read from the start of each row.

    Returns
    -------
    padded_neighbors : torch.Tensor, shape (N, K)
        Neighbor indices with slots past each row's count set to ``N``.
        Reverse-pair matching uses ``N`` to identify padding.
    safe_neighbors : torch.Tensor, shape (N, K)
        Same indices as ``padded_neighbors``, with padding set to ``0`` for gathers.
    valid : torch.Tensor, shape (N, K), dtype bool
        True for the first ``num_neighbors`` slots of each row. Use this mask
        to distinguish a real reference to atom ``0`` from padding.
    """
    num_atoms, max_neighbors = neighbor_matrix.shape
    slots = torch.arange(max_neighbors, dtype=torch.int32, device=neighbor_matrix.device)
    valid = slots[None, :] < num_neighbors[:, None]
    padded_neighbors = torch.where(
        valid, neighbor_matrix, torch.full_like(neighbor_matrix, num_atoms)
    )
    safe_neighbors = torch.where(valid, neighbor_matrix, torch.zeros_like(neighbor_matrix))
    return padded_neighbors, safe_neighbors, valid


def _masked_geometry(
    valid: torch.Tensor, matrix_vectors: torch.Tensor, matrix_distances: torch.Tensor | None
) -> tuple[torch.Tensor, torch.Tensor]:
    """Mask geometry for N atoms with K neighbor slots per atom.

    Parameters
    ----------
    valid : torch.Tensor, shape (N, K), dtype bool
        True for slots that refer to real neighbors.
    matrix_vectors : torch.Tensor, shape (N, K, 3)
        Neighbor-minus-central displacement vectors.
    matrix_distances : torch.Tensor or None, shape (N, K) if supplied
        Optional cached neighbor distances.

    Returns
    -------
    vectors : torch.Tensor, shape (N, K, 3)
        Displacement vectors with invalid slots set to zero.
    distances : torch.Tensor, shape (N, K)
        Cached distances with invalid slots set to zero, or distances computed
        from ``vectors`` with a small constant under the square root.
    """
    vectors = torch.where(valid[..., None], matrix_vectors, torch.zeros_like(matrix_vectors))
    if matrix_distances is None:
        distances = torch.sqrt(vectors.square().sum(dim=-1) + _DISTANCE_EPSILON)
    else:
        distances = torch.where(valid, matrix_distances, torch.zeros_like(matrix_distances))
    return vectors, distances


@torch.no_grad()
def reverse_neighbor_slots(
    padded_neighbors: torch.Tensor,
    matrix_vectors: torch.Tensor,
    *,
    append_padding_column: bool = False,
) -> torch.Tensor:
    """Find the flat slot of each neighbor's reverse edge.

    PET uses this map to combine features from opposite edges. For ``i -> j``,
    look in row ``j`` for an edge back to ``i`` whose displacement cancels the
    original within 0.1 Angstrom. This distinguishes periodic images using
    the displacement vectors.

    Parameters
    ----------
    padded_neighbors : torch.Tensor, shape (N, K), dtype int32
        Neighbor atom indices with every padded slot set to ``N``. ``N`` is
        never a real atom index, so padded slots cannot match a real pair.
    matrix_vectors : torch.Tensor, shape (N, K, 3)
        Neighbor-minus-central vectors, zero on padded slots. Only their
        values are used.
    append_padding_column : bool, optional
        Append one padded candidate column so the partner search never
        reduces over an empty dimension. Exact adaptive sizing sets it because
        its ``K`` is data dependent and may be zero, so the ``K == 0`` early
        return cannot be decided while tracing. The result is the same.

    Returns
    -------
    torch.Tensor, shape (N*K,), dtype int32
        For real slot ``(i, k)`` with ``j = padded_neighbors[i, k]``, the flat
        index ``j*K + k'`` of the slot in row ``j`` that points back to ``i``
        through the opposite periodic image. Padded slots
        (``padded_neighbors[i, k] == N``) and real slots whose reverse pair is
        missing map to themselves.
    """
    # TODO: Replace the [N, K, K] vector search with an optional reverse-slot
    # map built from atom indices and integer image shifts at neighbor-list
    # rebuild time. Remap it after adaptive selection.
    num_atoms, max_neighbors = padded_neighbors.shape
    device = padded_neighbors.device
    if not append_padding_column and max_neighbors == 0:
        return torch.empty(0, dtype=torch.int32, device=device)

    # Identify candidate edges that point back to the central atom.
    is_padding = padded_neighbors >= num_atoms
    rows = torch.where(is_padding, torch.zeros_like(padded_neighbors), padded_neighbors)
    flat_rows = rows.flatten()  # [N*K], one row index per neighbor slot.
    # The optional padding column uses atom index N, which never matches.
    candidate_neighbors, candidate_vectors = padded_neighbors, matrix_vectors
    if append_padding_column:
        candidate_neighbors = torch.nn.functional.pad(padded_neighbors, (0, 1), value=num_atoms)
        candidate_vectors = torch.nn.functional.pad(matrix_vectors, (0, 0, 0, 1))
    width = candidate_neighbors.shape[1]
    candidates = candidate_neighbors.index_select(0, flat_rows).view(
        num_atoms, max_neighbors, width
    )
    atoms = torch.arange(num_atoms, dtype=padded_neighbors.dtype, device=device)
    is_reverse_candidate = candidates == atoms[:, None, None]

    # Use the opposite displacement to pick the correct periodic image.
    # Compare one component at a time to avoid an [N, K, K, 3] tensor.
    # Inductor can fuse the [N, K, K] comparison into the reduction.
    mismatch = torch.zeros(
        num_atoms, max_neighbors, width, dtype=matrix_vectors.dtype, device=device
    )
    for component in range(3):
        values = matrix_vectors[..., component]
        candidate_values = candidate_vectors[..., component].index_select(0, flat_rows)
        mismatch += (candidate_values.view_as(mismatch) + values[..., None]).square()
    mismatch = mismatch.masked_fill(~is_reverse_candidate, float("inf"))
    best_mismatch, partner_slots = mismatch.min(dim=-1)
    unpaired = is_padding | ~(best_mismatch <= _PAIR_MISMATCH_TOLERANCE)

    reverse = rows * max_neighbors + partner_slots.to(torch.int32)
    own_slots = torch.arange(num_atoms * max_neighbors, dtype=torch.int32, device=device).view(
        num_atoms, max_neighbors
    )
    return torch.where(unpaired, own_slots, reverse).flatten()


def _masked_rows(source: torch.Tensor, index: torch.Tensor) -> torch.Tensor:
    """Gather ``source[index]`` along dim 0, with zero rows where ``index < 0``."""
    valid = (index >= 0).view(-1, *([1] * (source.ndim - 1)))
    rows = source.index_select(0, index.clamp_min(0))
    return torch.where(valid, rows, torch.zeros((), dtype=source.dtype, device=source.device))


# A custom op rather than an autograd.Function: Dynamo cannot lift the
# symbolic row counts of the predictors' dynamic-shape traces into an
# autograd.Function subgraph. Inductor decomposes the op back into the masked
# gather, so it still fuses with its neighbors.
@torch.library.custom_op("nvalchemi_pet::permute_rows", mutates_args=())
def _permute_rows_op(
    source: torch.Tensor, index: torch.Tensor, inverse: torch.Tensor
) -> torch.Tensor:
    """Gather source rows using the forward index."""
    return _masked_rows(source, index)


@_permute_rows_op.register_fake
def _fake_permute_rows(
    source: torch.Tensor, index: torch.Tensor, inverse: torch.Tensor
) -> torch.Tensor:
    """Tell the compiler the output shape, dtype, and device."""
    return source.new_empty((index.shape[0], *source.shape[1:]))


def _permute_rows_setup_context(ctx, inputs, output) -> None:
    """Save the forward and inverse row maps for backward."""
    _, index, inverse = inputs
    ctx.save_for_backward(index, inverse)


def _permute_rows_backward(ctx, grad: torch.Tensor):
    """Use the inverse map to gather output gradients back to source rows."""
    index, inverse = ctx.saved_tensors
    return torch.ops.nvalchemi_pet.permute_rows(grad, inverse, index), None, None


# Register the inverse-gather backward and expose _masked_rows to Inductor for fusion.
_permute_rows_op.register_autograd(
    _permute_rows_backward, setup_context=_permute_rows_setup_context
)
_inductor_decomposition.register_decomposition(torch.ops.nvalchemi_pet.permute_rows.default)(
    lambda source, index, inverse: _masked_rows(source, index)
)


def permute_rows(
    source: torch.Tensor, index: torch.Tensor, inverse: torch.Tensor | None
) -> torch.Tensor:
    """Gather rows with at most one read per source row.

    Each source row receives at most one gradient contribution, so backward
    can gather it directly using ``inverse``. This skips the scatter-add that
    ``index_select`` uses in backward, avoiding atomic adds on GPU. The
    backward gather is itself differentiable for training on forces and stress.

    Parameters
    ----------
    source : torch.Tensor, shape (S, ...)
        Rows to read.
    index : torch.Tensor, shape (M,), dtype int64
        Source row of each output row, or ``-1`` for a zero output row.
    inverse : torch.Tensor or None, shape (S,), dtype int64
        Output row that reads each source row, or ``-1`` if none does.
        ``None`` when ``index`` is its own inverse (an involution, ``M == S``).

    Returns
    -------
    torch.Tensor, shape (M, ...)
        ``source[index]``, zero where ``index`` is ``-1``.

    Notes
    -----
    ``index`` and ``inverse`` must be inverse partial maps:
    ``inverse[index[m]] == m`` for every ``index[m] >= 0`` and
    ``index[inverse[s]] == s`` for every ``inverse[s] >= 0``. Source rows with
    no reader have ``inverse[s] == -1`` and receive zero gradient.
    """
    return torch.ops.nvalchemi_pet.permute_rows(
        source, index, index if inverse is None else inverse
    )


# --------------------------------
# Neighbor preparation and packing
# --------------------------------


def prepare_neighbor_data(
    species: torch.Tensor,
    neighbor_matrix: torch.Tensor,
    num_neighbors: torch.Tensor,
    matrix_vectors: torch.Tensor,
    matrix_distances: torch.Tensor | None,
    *,
    cutoff: float | torch.Tensor,
    cutoff_width: float,
    cutoff_function: Literal["bump", "cosine"],
    append_padding_column: bool = False,
) -> _PreparedNeighbors:
    """Build the masks, geometry, and biases shared by all PET layers.

    Parameters
    ----------
    species : torch.Tensor, shape (N,), dtype int32
        Species index of each atom.
    neighbor_matrix : torch.Tensor, shape (N, K), dtype int32
        Neighbor atom indices; entries past ``num_neighbors`` are padding.
    num_neighbors : torch.Tensor, shape (N,), dtype int32
        Valid-prefix length of each row.
    matrix_vectors : torch.Tensor, shape (N, K, 3), dtype float32
        Neighbor-minus-central vectors in Angstrom. Gradients flow through
        them to positions and strain.
    matrix_distances : torch.Tensor or None, shape (N, K), dtype float32
        Optional cached norms of ``matrix_vectors``.
    cutoff : float or torch.Tensor
        Cutoff radius in Angstrom: a scalar, a per-slot ``[N, K]`` tensor
        such as the pair cutoffs from :func:`select_adaptive_neighbors_capped`, or a
        per-atom ``[N]`` tensor such as its atomic cutoffs. Per-atom cutoffs
        ``r_i`` give each paired slot ``i -> j`` the pair cutoff
        ``(r_i + r_j) / 2``; unpaired slots are weighted out anyway.
    cutoff_width : float
        Width of the switching region in Angstrom.
    cutoff_function : {"bump", "cosine"}
        Switching function.
    append_padding_column : bool, optional
        Passed to :func:`reverse_neighbor_slots`; set when ``K`` is data
        dependent (exact adaptive sizing).

    Returns
    -------
    _PreparedNeighbors
        Tensors shared by every GNN layer and the readout.
    """
    padded_neighbors, safe_neighbors, valid = _valid_slots(neighbor_matrix, num_neighbors)
    vectors, distances = _masked_geometry(valid, matrix_vectors, matrix_distances)
    # reverse_index has shape (N * K,). Entry i * K + k gives the flat index
    # of the reverse partner for slot (i, k).
    reverse_index = reverse_neighbor_slots(
        padded_neighbors, vectors.detach(), append_padding_column=append_padding_column
    )
    # A slot without a reverse partner maps to itself. It is weighted out like
    # padding, so no message ever crosses an unmatched pair.
    own_slots = torch.arange(
        reverse_index.numel(), dtype=torch.int32, device=padded_neighbors.device
    )
    paired = (reverse_index != own_slots).view_as(valid)
    if isinstance(cutoff, torch.Tensor) and cutoff.ndim == 1:
        # Read the neighbor's radius from its reverse slot. The gather backward
        # requires reciprocal reverse slots. Duplicate (neighbor, image) entries
        # can break reciprocity and give incorrect gradients.
        own_cutoffs = cutoff[:, None].expand_as(paired)
        partner_slots = torch.where(paired.flatten(), reverse_index.long(), -1)
        partner_cutoffs = permute_rows(own_cutoffs.reshape(-1), partner_slots, None)
        cutoff = 0.5 * (own_cutoffs + partner_cutoffs.view_as(own_cutoffs))

    switch = cutoff_bump if cutoff_function == "bump" else cutoff_cosine
    cutoff_factors = torch.where(
        valid & paired, switch(distances, cutoff, cutoff_width), torch.zeros_like(distances)
    )
    # The central token always has weight one. Padding keeps Inductor from
    # writing cutoff_factors into a wider cat buffer with a different row stride
    # than the compiled backward expects for this saved tensor.
    token_factors = torch.nn.functional.pad(cutoff_factors, (1, 0), value=1.0)
    attention_bias = torch.log(token_factors.clamp_min(_ATTENTION_BIAS_FLOOR))
    attention_bias = attention_bias.masked_fill(token_factors <= 0.0, float("-inf"))
    attention_bias = attention_bias[:, None, None, :]

    return _PreparedNeighbors(
        neighbor_species=species[safe_neighbors],
        cutoff_factors=cutoff_factors,
        attention_bias=attention_bias,
        geometry_features=torch.cat((vectors, distances[..., None]), dim=-1),
        reverse_index=reverse_index,
    )


def pack_neighbor_data(
    neighbors: _PreparedNeighbors,
    num_neighbors: torch.Tensor,
    num_rows: int | torch.SymInt,
    *,
    exact_rows: bool = False,
) -> _PackedNeighbors:
    """Pack neighbor slots into ``num_rows`` edge rows and build the attention layout.

    Parameters
    ----------
    neighbors : _PreparedNeighbors
        Padded tensors for ``N`` atoms and ``K`` slots.
    num_neighbors : torch.Tensor, shape (N,), dtype int32
        Valid-prefix length of each row.
    num_rows : int
        Number of edge rows ``E``. Must be at least ``num_neighbors.sum()``;
        :func:`select_adaptive_neighbors_capped` enforces this with its ``num_rows``
        budget, and ``N * K`` always suffices.
    exact_rows : bool, optional
        Whether ``num_rows`` is the exact, data-dependent edge count from
        :func:`select_adaptive_neighbors`. Recorded on the attention
        layout.

    Returns
    -------
    _PackedNeighbors
        Edge rows in atom order, followed by slack rows.
    """
    num_atoms, max_neighbors = neighbors.cutoff_factors.shape
    device = num_neighbors.device
    counts = num_neighbors.long()
    ends = torch.cumsum(counts, dim=0)
    starts = ends - counts
    slots = torch.arange(max_neighbors, device=device)
    valid = slots[None, :] < counts[:, None]
    edge_rows = torch.where(
        valid, starts[:, None] + slots, torch.zeros_like(valid, dtype=torch.long)
    )

    # Atom and slot of every row. Slack rows past the last real edge resolve
    # to the last atom's slots, so they hold finite copies of valid inputs.
    rows = torch.arange(num_rows, device=device)
    row_atoms = torch.searchsorted(ends, rows, right=True).clamp_max(num_atoms - 1)
    row_slots = (rows - starts[row_atoms]).clamp(0, max_neighbors - 1)
    flat_slots = row_atoms * max_neighbors + row_slots

    reverse_slots = neighbors.reverse_index.long().index_select(0, flat_slots)
    atoms = torch.arange(num_atoms, device=device)
    width = max_neighbors + 1
    unpack_indices = torch.cat(
        (atoms[:, None], torch.where(valid, num_atoms + edge_rows, atoms[:, None])), dim=1
    )
    tokens = _AttentionLayout(
        attention_bias=neighbors.attention_bias,
        unpack_indices=unpack_indices,
        pack_indices=torch.cat((atoms * width, row_atoms * width + row_slots + 1)),
        exact_rows=exact_rows,
    )
    return _PackedNeighbors(
        neighbor_species=neighbors.neighbor_species.flatten().index_select(0, flat_slots),
        geometry_features=neighbors.geometry_features.flatten(0, 1).index_select(0, flat_slots),
        reverse_index=edge_rows.flatten().index_select(0, reverse_slots),
        cutoff_factors=neighbors.cutoff_factors,
        edge_rows=edge_rows,
        tokens=tokens,
    )


# ------------------------------
# Adaptive cutoffs and selection
# ------------------------------


def _bump_and_slope(
    distances: torch.Tensor, cutoff: torch.Tensor, width: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """Evaluate :func:`cutoff_bump` and its derivative with respect to ``cutoff``.

    Outside the switching region the value is exactly zero or one and the
    slope is zero.
    """
    scaled = (distances - (cutoff - width)) / width
    active = (scaled > 0.0) & (scaled < 1.0)
    # The same margin as cutoff_bump keeps the slope finite at the region edges.
    angle = torch.pi * scaled.clamp(1e-6, 1.0 - 1e-6)
    sine = torch.sin(angle)
    tanh_cot = torch.tanh(torch.cos(angle) / sine)
    value = torch.where(active, 0.5 * (1.0 + tanh_cot), (scaled <= 0.0).to(distances.dtype))
    slope = (0.5 * torch.pi / width) * (1.0 - tanh_cot.square()) / sine.square()
    return value, torch.where(active, slope, torch.zeros_like(slope))


def adaptive_cutoffs_solver(
    distances: torch.Tensor,
    valid: torch.Tensor,
    *,
    num_neighbors_adaptive: float,
    max_cutoff: float,
    width: float,
) -> torch.Tensor:
    """Solve for each atom's cutoff so that it has a target neighbor count.

    Parameters
    ----------
    distances : torch.Tensor, shape (N, K)
        Neighbor distances in Angstrom. Gradients flow through them.
    valid : torch.Tensor, shape (N, K), dtype bool
        Real neighbor slots.
    num_neighbors_adaptive : float
        Target smoothed neighbor count ``n``.
    max_cutoff : float
        Neighbor-list cutoff ``r_max`` in Angstrom, the largest allowed cutoff.
    width : float
        Width of the bump that smooths the neighbor count, in Angstrom.

    Returns
    -------
    torch.Tensor, shape (N,)
        Per-atom cutoff ``r`` in ``[r_max / 16, r_max]``.

    Notes
    -----
    ``r`` is the root of ``sum_j bump(d_j, r, width) + n (r / r_max)**3 = n``.
    The cubic baseline makes the left side increase monotonically from 0 to at
    least ``n`` over ``[0, r_max]``, so the root is bracketed and unique.

    A fixed number of Newton steps, falling back to bisection whenever a step
    leaves the bracket, runs on detached distances. One implicit-function step
    then attaches the gradient, ``dr/dd_j = -(dcount/dd_j) / (dcount/dr)``,
    without differentiating through the iterations.
    """
    num_atoms = distances.shape[0]
    target = float(num_neighbors_adaptive)
    inverse_max_cutoff = 1.0 / max_cutoff
    # Padded slots lie beyond every candidate cutoff, so they count as zero.
    distances = torch.where(valid, distances, torch.full_like(distances, 2.0 * max_cutoff))
    detached = distances.detach()

    def count_and_slope(cutoff: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        value, slope = _bump_and_slope(detached, cutoff[:, None], width)
        scaled = cutoff * inverse_max_cutoff
        count = value.sum(dim=1) + target * scaled.pow(3)
        return count, slope.sum(dim=1) + 3.0 * target * scaled.square() * inverse_max_cutoff

    low = torch.zeros(num_atoms, dtype=distances.dtype, device=distances.device)
    high = torch.full_like(low, max_cutoff)
    cutoff = 0.5 * high
    for _ in range(_SOLVER_ITERATIONS):
        count, slope = count_and_slope(cutoff)
        residual = count - target
        below = residual <= 0.0
        low = torch.where(below, cutoff, low)
        high = torch.where(below, high, cutoff)
        newton = cutoff - residual / slope.clamp_min(1e-6)
        inside = (newton >= low) & (newton <= high)
        cutoff = torch.where(inside, newton, 0.5 * (low + high))
    _, slope = count_and_slope(cutoff)

    # The residual is zero in value but carries d(count)/d(distances).
    count = cutoff_bump(distances, cutoff[:, None], width).sum(dim=1)
    residual = count + target * (cutoff * inverse_max_cutoff).pow(3) - target
    adapted = cutoff - residual / slope.clamp_min(1e-6)
    return adapted.clamp(max_cutoff * _MIN_ADAPTIVE_CUTOFF_FRACTION, max_cutoff)


def adaptive_cutoffs_grid(
    distances: torch.Tensor,
    valid: torch.Tensor,
    *,
    num_neighbors_adaptive: float,
    max_cutoff: float,
    width: float,
) -> torch.Tensor:
    """Choose each atom's cutoff as a weighted mean over a grid of probe cutoffs.

    Parameters
    ----------
    distances : torch.Tensor, shape (N, K)
        Neighbor distances in Angstrom. Gradients flow through them.
    valid : torch.Tensor, shape (N, K), dtype bool
        Real neighbor slots.
    num_neighbors_adaptive : float
        Target smoothed neighbor count ``n``.
    max_cutoff : float
        Neighbor-list cutoff ``r_max`` in Angstrom; probes stay below it.
    width : float
        Width of the bump that smooths the neighbor count, in Angstrom. Probes
        are spaced ``width / 4`` apart.

    Returns
    -------
    torch.Tensor, shape (N,)
        Per-atom cutoff in Angstrom.

    Notes
    -----
    Probe cutoffs ``p`` run from 0.5 Angstrom up to ``r_max``. Each gets the
    score ``s_p = sum_j bump(d_j, p, width) - n + n x_p**3``, where ``x_p``
    runs linearly from 0 to 1 across the probes, and the Gaussian weight
    ``exp(-s_p**2 / (2 sigma_p**2))``, where ``sigma_p = |ds/dp|`` is the
    finite-difference slope along the grid. The cutoff is the weighted mean
    probe, and it is differentiable throughout.

    The weights are normalized per atom against that atom's largest weight,
    so an atom's cutoff does not depend on the rest of the batch.

    The ``[N, K, P]`` bump values are only stored in eager mode; under
    ``torch.compile`` the sum over neighbors fuses into one reduction.
    """
    target = float(num_neighbors_adaptive)
    probes = torch.arange(
        _GRID_MIN_PROBE_CUTOFF,
        max_cutoff,
        width / 4.0,
        dtype=distances.dtype,
        device=distances.device,
    )
    # Padded slots lie beyond every probe, so they count as zero.
    distances = torch.where(valid, distances, torch.full_like(distances, 2.0 * max_cutoff))
    counts = cutoff_bump(distances[:, :, None], probes, width).sum(dim=1)
    # The cubic baseline pushes the cutoff out when neighbors are sparse and in
    # when they are dense, and keeps the score from going flat over gaps.
    position = torch.linspace(0.0, 1.0, probes.numel(), dtype=probes.dtype, device=probes.device)
    score = counts - target + target * position.pow(3)
    if probes.numel() == 1:
        # One probe has no slope; its weight normalizes to one regardless.
        spread = score.abs() * 0.5 + 1e-12
    else:
        (spread,) = torch.gradient(score, dim=-1)
        spread = spread.abs().clamp_min(1e-12)
    weights = torch.softmax(-0.5 * (score / spread).square(), dim=-1)
    return weights @ probes


_ADAPTIVE_CUTOFF_METHODS: dict[str, Callable[..., torch.Tensor]] = {
    "solver": adaptive_cutoffs_solver,
    "grid": adaptive_cutoffs_grid,
}


class _AdaptiveNeighbors(NamedTuple):
    """Neighbor matrix compacted to the edges inside the adaptive cutoffs.

    Attributes
    ----------
    neighbor_matrix : torch.Tensor, shape (N, K'), dtype int32
        Kept neighbors as a valid prefix of each row.
    num_neighbors : torch.Tensor, shape (N,), dtype int32
        Kept slots per row, at most ``K'``.
    matrix_vectors : torch.Tensor, shape (N, K', 3)
        Kept neighbor-minus-central vectors.
    matrix_distances : torch.Tensor, shape (N, K')
        Kept distances.
    pair_cutoffs : torch.Tensor, shape (N, K')
        Symmetric pair cutoff of each kept slot.
    overflow : torch.Tensor, shape (N,), dtype bool
        Atoms that lost edges to the ``K'`` or ``num_rows`` limit.
    atomic_cutoffs : torch.Tensor, shape (N,)
        Adaptive cutoff of each atom. Passed as the ``cutoff`` of
        :func:`prepare_neighbor_data`, it gives the same pair cutoffs on
        paired slots, with a gradient that needs no scatter-add.
    """

    neighbor_matrix: torch.Tensor
    num_neighbors: torch.Tensor
    matrix_vectors: torch.Tensor
    matrix_distances: torch.Tensor
    pair_cutoffs: torch.Tensor
    overflow: torch.Tensor
    atomic_cutoffs: torch.Tensor


class _AdaptiveKeep(NamedTuple):
    """Adaptive cutoffs and the keep mask on the full ``[N, K]`` list.

    Shared by capped and exact selection, so both keep the same edges.
    """

    padded_neighbors: torch.Tensor
    vectors: torch.Tensor
    distances: torch.Tensor
    pair_cutoffs: torch.Tensor
    atomic_cutoffs: torch.Tensor
    keep: torch.Tensor


def _adaptive_keep(
    neighbor_matrix: torch.Tensor,
    num_neighbors: torch.Tensor,
    matrix_vectors: torch.Tensor,
    matrix_distances: torch.Tensor | None,
    *,
    method: Literal["solver", "grid"],
    num_neighbors_adaptive: float,
    max_cutoff: float,
    width: float,
) -> _AdaptiveKeep:
    """Compute each atom's adaptive cutoff and which slots fall inside their pair cutoff.

    Each atom's cutoff is computed from its full row, since edges in the
    smoothing region beyond the kept ones still shape it and its gradient.
    The pair cutoff ``(r_i + r_j) / 2`` is symmetric, so ``i`` keeps ``j``
    exactly when ``j`` keeps ``i``.
    """
    padded_neighbors, safe_neighbors, valid = _valid_slots(neighbor_matrix, num_neighbors)
    vectors, distances = _masked_geometry(valid, matrix_vectors, matrix_distances)
    atomic_cutoffs = _ADAPTIVE_CUTOFF_METHODS[method](
        distances,
        valid,
        num_neighbors_adaptive=num_neighbors_adaptive,
        max_cutoff=max_cutoff,
        width=width,
    )
    pair_cutoffs = 0.5 * (atomic_cutoffs[:, None] + atomic_cutoffs[safe_neighbors])
    return _AdaptiveKeep(
        padded_neighbors=padded_neighbors,
        vectors=vectors,
        distances=distances,
        pair_cutoffs=pair_cutoffs,
        atomic_cutoffs=atomic_cutoffs,
        keep=valid & (distances <= pair_cutoffs),
    )


# A custom op so Dynamo sees two data-dependent sizes (K' and E) without
# capture_scalar_outputs or capture_dynamic_output_shape_ops, which the shared
# runners do not set. Its fake kernel allocates them as unbacked symbols, so
# one compiled graph serves every K' and E. The real kernel reads both sizes
# back to the host in one copy; that is the only host sync exact sizing adds.
@torch.library.custom_op("nvalchemi_pet::exact_adaptive_order", mutates_args=())
def _exact_adaptive_order(keep: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Compact the keep mask to ``[N, K']`` slot indices and ``[E]`` flat slots.

    ``K'`` is the largest kept count, but at least ``_EXACT_MIN_SLOTS`` (2)
    when the input has that many slots: Inductor tiles a flattened
    ``[N * K']`` loop onto an ``[N, K']`` reduction only if it can prove
    ``N * K' > N`` (it fails with ``CantSplit`` otherwise). The extra slots
    are empty and masked like any other.
    """
    kept = keep.sum(dim=1)
    # The appended zero keeps max() defined for a batch without atoms.
    largest = torch.nn.functional.pad(kept, (0, 1)).max()
    sizes = torch.stack((largest, kept.sum())).cpu()
    largest_kept, num_edges = (int(value) for value in sizes)
    max_kept = min(max(largest_kept, _EXACT_MIN_SLOTS), keep.shape[1])
    # A stable sort moves kept slots first and leaves them in input order.
    gather_slots = torch.argsort((~keep).to(torch.uint8), dim=1, stable=True)[:, :max_kept]
    flat_slots = torch.nonzero_static(keep.flatten(), size=num_edges).squeeze(1)
    return gather_slots.contiguous(), flat_slots


def _optimization_hint(size: int | torch.SymInt, value: int) -> None:
    """Hint a data-dependent size for Inductor (constant ``value``; no-op for ints)."""
    torch._dynamo.override_optimization_hint(size, value)


@_exact_adaptive_order.register_fake
def _fake_exact_adaptive_order(keep: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Declare ``K'`` and ``E`` as data-dependent sizes.

    The optimization hints are set here, not by the caller: they live only in
    the current trace's shape environment, and this function runs again
    whenever a traced graph is retraced (e.g. a predictor's FX graph compiled
    by ``torch.compile``). Without them Inductor sizes kernels for its large
    default fallback, which can exceed the CUDA grid limit.
    """
    ctx = torch.library.get_ctx()
    num_atoms = keep.shape[0]
    # No ``max=K`` bound: predictors trace K as a symbol, and bounds must be static.
    # K' >= min(2, K); a symbolic K is already at least 2.
    width = keep.shape[1]
    minimum = min(width, _EXACT_MIN_SLOTS) if isinstance(width, int) else _EXACT_MIN_SLOTS
    max_kept = ctx.new_dynamic_size(min=minimum)
    _optimization_hint(max_kept, _EXACT_TOKENS_HINT - 1)
    num_edges = ctx.new_dynamic_size()
    _optimization_hint(num_edges, _EXACT_EDGES_HINT)
    return (
        keep.new_empty((num_atoms, max_kept), dtype=torch.long),
        keep.new_empty((num_edges,), dtype=torch.long),
    )


def select_adaptive_neighbors(
    neighbor_matrix: torch.Tensor,
    num_neighbors: torch.Tensor,
    matrix_vectors: torch.Tensor,
    matrix_distances: torch.Tensor | None,
    *,
    method: Literal["solver", "grid"],
    num_neighbors_adaptive: float,
    max_cutoff: float,
    width: float,
) -> tuple[_AdaptiveNeighbors, int | torch.SymInt]:
    """Keep every edge inside the adaptive pair cutoffs, in data-dependent shapes.

    Parameters
    ----------
    neighbor_matrix, num_neighbors, matrix_vectors, matrix_distances
        As for :func:`select_adaptive_neighbors_capped`.
    method, num_neighbors_adaptive, max_cutoff, width
        As for :func:`select_adaptive_neighbors_capped`.

    Returns
    -------
    neighbors : _AdaptiveNeighbors
        The kept edges as a valid prefix of each row, in input order, with
        width ``K'`` equal to the largest kept count (at least ``min(2, K)``). ``overflow`` is all
        false.
    num_rows : int or torch.SymInt
        Total kept edges ``E``, the exact ``num_rows`` for
        :func:`pack_neighbor_data`. Under ``torch.compile`` both ``K'`` and
        ``E`` are unbacked symbols, so changing counts reuse one graph.

    Notes
    -----
    The keep mask is the one :func:`select_adaptive_neighbors_capped` uses, so the
    two keep the same edges whenever the capped limits do not bind. Sizing
    reads ``K'`` and ``E`` back to the host once per call (see
    ``nvalchemi_pet::exact_adaptive_order``). Geometry and cutoffs are gathered
    from the differentiable full-list tensors, as in capped selection. ``K'``
    is at least ``min(2, K)``, with empty, masked slots when fewer edges are
    kept. Pass ``append_padding_column=True`` to :func:`prepare_neighbor_data`.
    """
    padded_neighbors, vectors, distances, pair_cutoffs, atomic_cutoffs, keep = _adaptive_keep(
        neighbor_matrix,
        num_neighbors,
        matrix_vectors,
        matrix_distances,
        method=method,
        num_neighbors_adaptive=num_neighbors_adaptive,
        max_cutoff=max_cutoff,
        width=width,
    )
    gather_slots, flat_slots = torch.ops.nvalchemi_pet.exact_adaptive_order(keep)
    selected = _AdaptiveNeighbors(
        neighbor_matrix=padded_neighbors.gather(1, gather_slots),
        num_neighbors=keep.sum(dim=1, dtype=torch.int32),
        matrix_vectors=vectors.gather(1, gather_slots[..., None].expand(-1, -1, 3)),
        matrix_distances=distances.gather(1, gather_slots),
        pair_cutoffs=pair_cutoffs.gather(1, gather_slots),
        overflow=torch.zeros(keep.shape[0], dtype=torch.bool, device=keep.device),
        atomic_cutoffs=atomic_cutoffs,
    )
    return selected, flat_slots.shape[0]


def select_adaptive_neighbors_capped(
    neighbor_matrix: torch.Tensor,
    num_neighbors: torch.Tensor,
    matrix_vectors: torch.Tensor,
    matrix_distances: torch.Tensor | None,
    *,
    method: Literal["solver", "grid"],
    num_neighbors_adaptive: float,
    max_cutoff: float,
    width: float,
    capacity: int,
    num_rows: int | None = None,
) -> _AdaptiveNeighbors:
    """Keep only the edges inside the adaptive pair cutoffs, in fixed shapes.

    Parameters
    ----------
    neighbor_matrix : torch.Tensor, shape (N, K), dtype int32
        Full neighbor list within ``max_cutoff``; entries past
        ``num_neighbors`` are padding.
    num_neighbors : torch.Tensor, shape (N,), dtype int32
        Valid-prefix length of each row.
    matrix_vectors : torch.Tensor, shape (N, K, 3)
        Neighbor-minus-central vectors in Angstrom.
    matrix_distances : torch.Tensor or None, shape (N, K)
        Optional cached norms of ``matrix_vectors``.
    method : {"solver", "grid"}
        How each atom's cutoff is chosen: :func:`adaptive_cutoffs_solver` or
        :func:`adaptive_cutoffs_grid`.
    num_neighbors_adaptive : float
        Target smoothed neighbor count of each atom.
    max_cutoff : float
        Neighbor-list cutoff in Angstrom.
    width : float
        Width of the bump that smooths the neighbor count, in Angstrom.
    capacity : int
        Kept slots per row, ``K'``. Rows are truncated to ``min(K', K)``.
    num_rows : int or None, optional
        Total kept edges shared by all atoms, the ``E`` of
        :func:`pack_neighbor_data`. Atoms fill it in order, and atoms past it
        keep fewer edges. ``None`` sets no shared limit.

    Returns
    -------
    _AdaptiveNeighbors
        The compacted neighbor matrix, its pair cutoffs, and the per-atom
        overflow flag.

    Notes
    -----
    Each atom's cutoff is computed from its full row, since edges in the
    smoothing region beyond the kept ones still shape it and its gradient.
    The pair cutoff ``(r_i + r_j) / 2`` is symmetric, so ``i`` keeps ``j``
    exactly when ``j`` keeps ``i`` and the reverse slots stay matched.

    The output width is fixed by ``capacity`` rather than by the data, so
    there is no host sync and shapes stay static under ``torch.compile``.
    Kept edges are ranked by how far they lie inside their pair cutoff. When a
    row keeps more than ``K'`` edges, or the shared ``num_rows`` runs out, the
    weakest ones are dropped and ``overflow`` is set. The dropped edges'
    partners then have no reverse slot, and :func:`prepare_neighbor_data`
    weights them out.
    """
    padded_neighbors, vectors, distances, pair_cutoffs, atomic_cutoffs, keep = _adaptive_keep(
        neighbor_matrix,
        num_neighbors,
        matrix_vectors,
        matrix_distances,
        method=method,
        num_neighbors_adaptive=num_neighbors_adaptive,
        max_cutoff=max_cutoff,
        width=width,
    )
    kept = keep.sum(dim=1, dtype=torch.int32)

    capacity = min(capacity, neighbor_matrix.shape[1])
    # Kept slots sort first, deepest inside the cutoff first; dropped slots
    # sort last, so each row of the result is a valid prefix.
    rank = torch.where(keep, distances - pair_cutoffs, torch.full_like(distances, float("inf")))
    gather_slots = torch.topk(rank, capacity, dim=1, largest=False).indices
    num_kept = kept.clamp_max(capacity)
    if num_rows is not None:
        # Atoms take rows in order; once the shared rows run out, later atoms
        # keep only what is left.
        starts = torch.cumsum(num_kept, dim=0, dtype=torch.long) - num_kept
        num_kept = torch.minimum(num_kept, (num_rows - starts).clamp_min(0).to(num_kept.dtype))
    return _AdaptiveNeighbors(
        neighbor_matrix=padded_neighbors.gather(1, gather_slots),
        num_neighbors=num_kept,
        matrix_vectors=vectors.gather(1, gather_slots[..., None].expand(-1, -1, 3)),
        matrix_distances=distances.gather(1, gather_slots),
        pair_cutoffs=pair_cutoffs.gather(1, gather_slots),
        overflow=kept > num_kept,
        atomic_cutoffs=atomic_cutoffs,
    )
