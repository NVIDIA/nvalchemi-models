# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Prepare differentiable COO or padded-matrix geometry for native models."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import torch

from nvalchemi_models._runtime.autograd_context import require_derivative_grad_context
from nvalchemi_models._runtime.graph_inputs import skip_eager_validation
from nvalchemi_models.nn._geometry import deform_positions_and_cell

if TYPE_CHECKING:
    from collections.abc import Mapping

__all__ = ("GeometryContext", "coo_geometry", "matrix_geometry")

_INTEGER_DTYPES = (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8)
_GEOMETRY_KEYS = frozenset(
    {
        "positions",
        "cell",
        "pbc",
        "edge_shifts",
        "neighbor_matrix_shifts",
        "edge_vectors",
        "edge_distances",
        "matrix_vectors",
        "matrix_distances",
    }
)


@dataclass(frozen=True, slots=True, kw_only=True)
class GeometryContext:
    """Retain public forward geometry and private differentiation bookkeeping.

    Attributes
    ----------
    mode : {"positions", "independent_edges", "reporting"}
        Geometry ownership convention selected by its factory.
    positions : torch.Tensor or None
        Float32 coordinates ``[N,3]`` in Angstrom, consistently strained when
        stress is requested. Absent for independent-edge and reporting modes.
    cell : torch.Tensor or None
        Float32 row-lattice matrices ``[B,3,3]`` in Angstrom. Position mode
        strains the cell when stress is requested; independent-edge mode keeps
        the supplied cell unchanged. Absent when no cell was supplied.
    edge_index : torch.Tensor or None
        Integer COO connectivity ``[2,E]`` with nondecreasing source indices.
        Absent for matrix and reporting geometry.
    edge_vectors : torch.Tensor or None
        Float32 receiver-minus-sender COO vectors ``[E,3]`` in Angstrom.
        Absent for matrix and reporting geometry.
    matrix_vectors : torch.Tensor or None
        Float32 neighbor-minus-central vectors ``[N,K,3]`` in Angstrom, with
        zero padding after counted prefixes. Absent for COO/reporting geometry.
    batch_idx : torch.Tensor
        Integer atom-to-system assignments ``[N]`` on the geometry device.
    batch_ptr : torch.Tensor
        Integer contiguous atom boundaries ``[B+1]``, carrying system count.
    pbc : torch.Tensor or None
        Boolean whole-system stress reporting flags ``[B,3]``. Any periodic
        axis retains the full stress tensor; omitted flags apply no mask.

    Notes
    -----
    Obtain contexts from :func:`coo_geometry` or :func:`matrix_geometry` and
    pass them to derivative functions. Direct dataclass construction is not a
    supported interface. Private targets preserve caller graphs and dtypes;
    newly owned derivative targets and all forward geometry use float32.
    """

    mode: Literal["positions", "independent_edges", "reporting"]
    positions: torch.Tensor | None
    cell: torch.Tensor | None
    _position_target: torch.Tensor | None
    _strain_target: torch.Tensor | None
    _edge_target: torch.Tensor | None
    edge_index: torch.Tensor | None
    edge_vectors: torch.Tensor | None
    matrix_vectors: torch.Tensor | None
    batch_idx: torch.Tensor
    batch_ptr: torch.Tensor
    _reference_cell: torch.Tensor | None
    pbc: torch.Tensor | None
    _cell_target: torch.Tensor | None = None
    _derivative_scale: torch.Tensor | None = None
    _derivative_seed: torch.Tensor | None = None
    # Set only by private geometry preparation with an authenticated partition.
    _single_system: bool = False

    @classmethod
    def _reporting(
        cls, batch_idx: torch.Tensor, batch_ptr: torch.Tensor, *, pbc: torch.Tensor | None = None
    ) -> GeometryContext:
        """Create a context for direct outputs without derivative geometry.

        Parameters
        ----------
        batch_idx, batch_ptr : torch.Tensor
            Integer atom groups ``[N]`` and pointers ``[B+1]``.
        pbc : torch.Tensor or None, optional
            Boolean ``[B,3]`` reporting flags; no cell is required.

        Returns
        -------
        GeometryContext
            Context with no positions, cell or derivative targets.

        Raises
        ------
        ValueError
            If grouping or PBC shapes, dtypes or devices are invalid.
        """
        _validate_groups(batch_idx, batch_ptr, pbc)
        return cls(
            mode="reporting",
            positions=None,
            cell=None,
            _position_target=None,
            _strain_target=None,
            _edge_target=None,
            edge_index=None,
            edge_vectors=None,
            matrix_vectors=None,
            batch_idx=batch_idx,
            batch_ptr=batch_ptr,
            _reference_cell=None,
            pbc=pbc,
        )


def _integer(tensor: torch.Tensor, name: str) -> None:
    """Require an integer index tensor without reading its values."""
    if tensor.dtype not in _INTEGER_DTYPES:
        raise ValueError(f"{name} must have an integer dtype")


def _index(value: torch.Tensor) -> torch.Tensor:
    """Keep native index widths, promoting smaller integer helper inputs to int32."""
    return value if value.dtype in (torch.int32, torch.int64) else value.to(torch.int32)


def _validate_groups(
    batch_idx: torch.Tensor, batch_ptr: torch.Tensor, pbc: torch.Tensor | None
) -> None:
    """Validate grouping/PBC structure, shapes, dtypes, and device agreement.

    Value-dependent contiguity checks are handled separately by the opt-in
    eager validation path.

    Parameters
    ----------
    batch_idx : torch.Tensor
        Integer atom-to-system indices with shape ``[N]``.
    batch_ptr : torch.Tensor
        Integer system boundaries with shape ``[B+1]``.
    pbc : torch.Tensor or None
        Optional boolean periodicity flags with shape ``[B,3]``.

    Raises
    ------
    ValueError
        If index dtypes, grouping shapes, devices, or optional PBC metadata are
        incompatible.
    """
    _integer(batch_idx, "batch_idx")
    _integer(batch_ptr, "batch_ptr")
    if batch_idx.ndim != 1 or batch_ptr.ndim != 1 or batch_ptr.shape[0] < 1:
        raise ValueError("batch_idx must be [N] and batch_ptr must be [B+1]")
    if batch_idx.device != batch_ptr.device:
        raise ValueError("batch indices and pointers must share a device")
    if pbc is not None and (
        pbc.shape != (batch_ptr.shape[0] - 1, 3)
        or pbc.dtype != torch.bool
        or pbc.device != batch_idx.device
    ):
        raise ValueError("pbc must be boolean [B,3] on the geometry device")


def _validate_common(batch: Mapping[str, torch.Tensor], *, check_values: bool) -> None:
    """Validate required common graph tensors and optional value diagnostics.

    Parameters
    ----------
    batch : mapping of str to torch.Tensor
        Geometry mapping containing atom numbers and grouping, with optional
        cell and PBC data.
    check_values : bool
        Enable data-dependent group-boundary and atom-to-system consistency
        checks outside symbolic tracing.

    Raises
    ------
    ValueError
        If required tensor shapes, dtypes, devices, or enabled grouping values
        are invalid.

    Notes
    -----
    Structural checks always run. Group-pointer contents and exact contiguous
    grouping checks are opt-in to avoid synchronization in normal execution.
    """
    missing = {"atomic_numbers", "batch_idx", "batch_ptr"} - batch.keys()
    if missing:
        raise ValueError(f"geometry inputs are missing required keys: {sorted(missing)}")
    batch_idx, ptr = batch["batch_idx"], batch["batch_ptr"]
    _validate_groups(batch_idx, ptr, batch.get("pbc"))
    numbers = batch["atomic_numbers"]
    _integer(numbers, "atomic_numbers")
    if numbers.shape != batch_idx.shape:
        raise ValueError("atomic_numbers and batch_idx must both be [N]")
    if any(value.device != batch_idx.device for value in batch.values()):
        raise ValueError("all input tensors must share the geometry device")
    cell = batch.get("cell")
    if cell is not None and (
        cell.shape != (ptr.shape[0] - 1, 3, 3) or not cell.is_floating_point()
    ):
        raise ValueError("cell must be floating [B,3,3]")
    if check_values and not skip_eager_validation():
        if ptr[0].item() != 0 or ptr[-1].item() != numbers.shape[0] or (ptr[1:] < ptr[:-1]).any():
            raise ValueError("batch_ptr must start at zero, be nondecreasing and end at N")
        expected = torch.repeat_interleave(
            torch.arange(ptr.shape[0] - 1, device=ptr.device, dtype=torch.int32),
            _index(ptr)[1:] - _index(ptr)[:-1],
        )
        if not torch.equal(batch_idx, expected):
            raise ValueError("batch_idx must match contiguous batch_ptr groups")


def _target(value: torch.Tensor, needed: bool) -> torch.Tensor:
    """Preserve a caller gradient graph or create a float32 owned derivative leaf."""
    # Preserve an existing caller graph so sibling coordinate branches count.
    # Owned derivative leaves use the same precision as prepared geometry.
    return (
        value.to(dtype=torch.float32, copy=True).requires_grad_(True)
        if needed and not value.requires_grad
        else value
    )


def _position_geometry(
    batch: Mapping[str, torch.Tensor], *, forces: bool, stress: bool
) -> tuple[
    torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None
]:
    """Prepare forward positions/cell, coordinate target, and optional strain.

    Parameters
    ----------
    batch : mapping of str to torch.Tensor
        Common graph inputs with floating ``positions [N,3]`` and optional cell.
    forces, stress : bool
        Whether to prepare a coordinate or strain derivative target.

    Returns
    -------
    tuple
        Forward float32 positions, forward cell, coordinate target, strain
        target, and unstrained reference cell in that order.

    Raises
    ------
    ValueError
        If coordinates have an invalid shape/dtype or stress needs a missing cell.
    """
    original = batch["positions"]
    if original.shape != (batch["atomic_numbers"].shape[0], 3) or not original.is_floating_point():
        raise ValueError("positions must be floating [N,3]")
    target = _target(original, forces)
    positions = target.to(torch.float32)
    cell = batch.get("cell")
    reference = None if cell is None else cell.to(torch.float32)
    cell = reference
    strain = None
    if stress:
        if cell is None:
            raise ValueError("derived stress requires cell, including nonperiodic systems")
        strain = torch.zeros_like(cell, requires_grad=True)
        positions, cell = deform_positions_and_cell(
            positions, cell, _index(batch["batch_idx"]), strain
        )
    return positions, cell, target if forces else None, strain, reference


def _shifts(
    supplied: torch.Tensor | None,
    shape: tuple[int, ...],
    cell: torch.Tensor | None,
    groups: torch.Tensor,
    reference: torch.Tensor,
    *,
    single_system: bool = False,
) -> torch.Tensor:
    """Convert lattice shifts or accept Cartesian shifts in Angstrom.

    Parameters
    ----------
    supplied : torch.Tensor or None
        Integer lattice offsets when a cell is available, or floating Cartesian
        image displacements when there is no cell.
    shape : tuple of int
        Required output shape ending in three Cartesian components.
    cell : torch.Tensor or None
        Per-system cell matrices used to convert integer lattice offsets.
    groups : torch.Tensor
        System index for each shift row.
    reference : torch.Tensor
        Float32 reference tensor that supplies device and dtype for zero shifts.

    Returns
    -------
    torch.Tensor
        Cartesian image displacements in float32 Angstrom.

    Raises
    ------
    ValueError
        If the input shape or lattice/Cartesian dtype convention is invalid.
    """
    if supplied is None:
        return reference.new_zeros(shape)
    if supplied.shape != shape:
        raise ValueError(f"image shifts must have shape {shape}")
    if cell is None:
        if not supplied.is_floating_point():
            raise ValueError("integer lattice shifts require cell")
        return supplied.to(torch.float32)
    _integer(supplied, "lattice shifts with cell")
    if single_system:
        return supplied.to(torch.float32) @ cell[0]
    if len(shape) == 3 and cell.shape[0] == 1:
        # Broadcast one cell across the matrix. Gathering it per slot would
        # scatter-add millions of FP32 contributions into one stress tensor.
        selected = cell.expand(*shape[:-1], 3, 3)
    else:
        selected = cell.index_select(0, _index(groups).reshape(-1)).reshape(*shape[:-1], 3, 3)
    return torch.einsum("...i,...ij->...j", supplied.to(torch.float32), selected)


def _prepared(batch: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Return core inputs after removing geometry-only tensors.

    Parameters
    ----------
    batch : mapping of str to torch.Tensor
        Caller mapping already validated for the selected geometry layout.

    Returns
    -------
    dict of str to torch.Tensor
        New mapping without positions, shifts, or precomputed geometry fields.
    """
    return {key: value for key, value in batch.items() if key not in _GEOMETRY_KEYS}


def coo_geometry(
    batch: Mapping[str, torch.Tensor],
    *,
    mode: Literal["positions", "independent_edges"] = "positions",
    forces: bool = False,
    stress: bool = False,
    validate_inputs: bool = False,
) -> tuple[dict[str, torch.Tensor], GeometryContext]:
    """Prepare receiver-minus-sender COO vectors and graph-preserving targets.

    Parameters
    ----------
    batch : mapping of str to torch.Tensor
        Always supply ``atomic_numbers [N]``, ``batch_idx [N]``,
        ``batch_ptr [B+1]`` and ``edge_index [2,E]``, plus conditioning.
        Integer fields accept int8, int16, int32, int64 and uint8 here;
        native model declarations use int32.

        Position mode requires ``positions [N,3]`` and accepts optional
        ``cell [B,3,3]``, ``pbc [B,3]`` and ``edge_shifts [E,3]``.
        Integer lattice shifts require a cell. Floating Cartesian shifts
        require no cell.

        Independent mode requires ``edge_vectors [E,3]`` and accepts optional
        ``edge_distances [E]``, ``cell`` and ``pbc``. Positions and shifts
        are rejected. Coordinates, cells, vectors and distances accept floating
        tensors; prepared forward geometry uses float32. PBC flags are boolean.
        Lengths are in Angstrom.

        Sources in row 0 must be nondecreasing; destinations within each source
        group may have arbitrary order. Every edge field must remain aligned.
    mode : {"positions", "independent_edges"}, optional
        Differentiate coordinates/strain or independent COO vectors.
    forces, stress : bool, optional
        Prepare only requested derivative targets. Stress requires cell.
    validate_inputs : bool, optional
        Enable eager grouping, index, source-order and finite-value diagnostics.
        Disabling diagnostics does not relax the source-order contract. Inputs
        are never sorted or otherwise reordered.

    Returns
    -------
    inputs : dict of str to torch.Tensor
        Prepared core mapping with float32 vectors and unchanged conditioning.
    geometry : GeometryContext
        Forward geometry and connected differentiation targets.

    Raises
    ------
    ValueError
        If geometry modes are mixed or shapes, shifts or values are invalid.
    RuntimeError
        If force or stress targets are requested with gradient recording disabled
        or inside ``torch.inference_mode()``.

    Notes
    -----
    Caller tensors and their gradients are not mutated. Supplied-distance graph
    consistency belongs to the caller; request diagnostics in resolve_outputs.
    A target that already requires gradients keeps its original dtype and graph;
    newly owned derivative targets use float32, matching prepared geometry.

    Examples
    --------
    A position-based batch contains atom grouping, coordinates, and COO
    connectivity. The returned vectors use receiver-minus-sender orientation:

    >>> import torch
    >>> from nvalchemi_models.geometry import coo_geometry
    >>> batch = {
    ...     "atomic_numbers": torch.tensor([1, 1], dtype=torch.int32),
    ...     "batch_idx": torch.tensor([0, 0], dtype=torch.int32),
    ...     "batch_ptr": torch.tensor([0, 2], dtype=torch.int32),
    ...     "positions": torch.tensor([[0., 0., 0.], [1., 0., 0.]]),
    ...     "edge_index": torch.tensor([[0, 1], [1, 0]], dtype=torch.int32),
    ... }
    >>> inputs, geometry = coo_geometry(batch, forces=True)
    >>> inputs["edge_vectors"].shape
    torch.Size([2, 3])
    """
    return _coo_geometry(
        batch,
        mode=mode,
        forces=forces,
        stress=stress,
        validate_inputs=validate_inputs,
        single_system=False,
        edge_derivatives=False,
    )


def _coo_geometry(
    batch: Mapping[str, torch.Tensor],
    *,
    mode: Literal["positions", "independent_edges"],
    forces: bool,
    stress: bool,
    validate_inputs: bool,
    single_system: bool,
    edge_derivatives: bool,
    position_cell_stress: bool = False,
) -> tuple[dict[str, torch.Tensor], GeometryContext]:
    """Share COO checks while allowing a private, proven inference geometry route."""
    if forces or stress:
        require_derivative_grad_context()
    if mode not in {"positions", "independent_edges"}:
        raise ValueError(f"unknown COO geometry mode {mode!r}")
    forbidden = {
        "matrix_vectors",
        "matrix_distances",
        "neighbor_matrix",
        "num_neighbors",
        "neighbor_matrix_shifts",
    }
    forbidden |= (
        {"edge_vectors", "edge_distances"} if mode == "positions" else {"positions", "edge_shifts"}
    )
    if forbidden & batch.keys():
        raise ValueError(
            f"fields incompatible with {mode} COO geometry: {sorted(forbidden & batch.keys())}"
        )
    _validate_common(batch, check_values=validate_inputs)
    edges, groups, ptr = batch["edge_index"], batch["batch_idx"], batch["batch_ptr"]
    if single_system and ptr.shape[0] != 2:
        raise ValueError("single_system geometry requires exactly one system (B=1)")
    _integer(edges, "edge_index")
    if edges.ndim != 2 or edges.shape[0] != 2:
        raise ValueError("edge_index must be [2,E]")
    if validate_inputs and not skip_eager_validation() and edges.numel():
        if (_index(edges) < 0).any() or (_index(edges) >= groups.shape[0]).any():
            raise ValueError("edge_index contains out-of-range atoms")
        if (_index(edges[0])[1:] < _index(edges[0])[:-1]).any():
            raise ValueError("COO source indices in edge_index[0] must be nondecreasing")
        if not torch.equal(groups[_index(edges[0])], groups[_index(edges[1])]):
            raise ValueError("edge endpoints must belong to the same system")
    prepared = _prepared(batch)
    positions = _position_target = strain = _edge_target = _cell_target = None
    if mode == "positions":
        cell_stress = stress and position_cell_stress
        positions, cell, _position_target, strain, reference = _position_geometry(
            batch,
            forces=(forces or cell_stress) and not edge_derivatives,
            stress=stress and not edge_derivatives and not cell_stress,
        )
        if cell_stress:
            if cell is None:
                raise ValueError("derived stress requires cell, including nonperiodic systems")
            cell = _cell_target = _target(cell, True)
        displacement = _shifts(
            batch.get("edge_shifts"),
            (edges.shape[1], 3),
            cell,
            groups if single_system else groups[_index(edges[0])],
            positions,
            single_system=single_system,
        )
        vectors = positions[_index(edges[1])] - positions[_index(edges[0])] + displacement
        # Energy-only calls may still feed an outer position/strain VJP.
        if edge_derivatives and (forces or stress):
            # Vectors are freshly constructed internal geometry, not caller
            # storage. One owned leaf replaces the position/strain VJP only on
            # the private first-order inference route.
            vectors = vectors.detach().requires_grad_(forces or stress)
            _edge_target = vectors if forces or stress else None
            positions = None
            mode = "independent_edges"
    else:
        original = batch["edge_vectors"]
        if original.shape != (edges.shape[1], 3) or not original.is_floating_point():
            raise ValueError("edge_vectors must be floating [E,3]")
        target = _target(original, forces or stress)
        _edge_target = target if forces or stress else None
        vectors = target.to(torch.float32)
        cell = batch.get("cell")
        reference = cell = None if cell is None else cell.to(torch.float32)
        if stress and cell is None:
            raise ValueError("derived stress requires cell, including nonperiodic systems")
        if "edge_distances" in batch:
            distances = batch["edge_distances"]
            if distances.shape != (edges.shape[1],) or not distances.is_floating_point():
                raise ValueError("edge_distances must be floating [E]")
            prepared["edge_distances"] = distances.to(torch.float32)
    if validate_inputs and not skip_eager_validation() and not torch.isfinite(vectors).all():
        raise ValueError("geometry vectors must be finite")
    prepared["edge_vectors"] = vectors
    return prepared, GeometryContext(
        mode=mode,
        positions=positions,
        cell=cell,
        _position_target=_position_target,
        _strain_target=strain,
        _edge_target=_edge_target,
        edge_index=edges,
        edge_vectors=vectors,
        matrix_vectors=None,
        batch_idx=groups,
        batch_ptr=ptr,
        _reference_cell=reference,
        pbc=batch.get("pbc"),
        _cell_target=_cell_target,
        _single_system=single_system,
    )


def matrix_geometry(
    batch: Mapping[str, torch.Tensor],
    *,
    forces: bool = False,
    stress: bool = False,
    validate_inputs: bool = False,
) -> tuple[dict[str, torch.Tensor], GeometryContext]:
    """Prepare neighbor-minus-central matrix vectors with valid-prefix padding.

    Parameters
    ----------
    batch : mapping of str to torch.Tensor
        Always supply ``atomic_numbers [N]``, ``batch_idx [N]``,
        ``batch_ptr [B+1]``, ``neighbor_matrix [N,K]`` and ``num_neighbors [N]``,
        plus conditioning. Integer fields accept int8, int16, int32, int64
        and uint8 here; native model declarations use int32.

        Supply ``positions [N,3]`` and optional ``cell [B,3,3]``,
        ``pbc [B,3]`` and ``neighbor_matrix_shifts [N,K,3]``. Integer lattice
        shifts require a cell; floating Cartesian shifts require no cell.
        Coordinates and cells accept floating tensors; prepared forward geometry
        uses float32. PBC flags are boolean. Distances and vectors are rejected
        by this position-only helper. Lengths are in Angstrom.
    forces, stress : bool, optional
        Prepare position/strain targets. Stress requires cell.
    validate_inputs : bool, optional
        Enable eager grouping, valid-index, count and finite-value checks.
        The counted prefix must contain valid neighbors, and padding belongs
        only after that prefix, regardless of this setting. Disabling checks
        does not repair or compact invalid values or holes in the prefix.

    Returns
    -------
    inputs : dict of str to torch.Tensor
        Prepared mapping with float32 ``matrix_vectors [N,K,3]`` in Angstrom.
        Entries after each ``num_neighbors`` prefix are padding; their shifts
        and vectors are zeroed before arithmetic. Out-of-range matrix indices
        are replaced by sentinel ``N`` in the prepared mapping. The helper
        defensively masks invalid prefix values before indexing, but such
        inputs are unsupported.
    geometry : GeometryContext
        Connected coordinate/strain targets and forward geometry.

    Raises
    ------
    ValueError
        If shapes, dtypes, image conventions or enabled valid-prefix checks fail.
    RuntimeError
        If force or stress targets are requested with gradient recording disabled
        or inside ``torch.inference_mode()``.

    Examples
    --------
    ``neighbor_matrix`` stores neighbors by central atom and uses only the
    prefix selected by ``num_neighbors``:

    >>> import torch
    >>> from nvalchemi_models.geometry import matrix_geometry
    >>> batch = {
    ...     "atomic_numbers": torch.tensor([1, 1], dtype=torch.int32),
    ...     "batch_idx": torch.tensor([0, 0], dtype=torch.int32),
    ...     "batch_ptr": torch.tensor([0, 2], dtype=torch.int32),
    ...     "positions": torch.tensor([[0., 0., 0.], [1., 0., 0.]]),
    ...     "neighbor_matrix": torch.tensor([[1], [0]], dtype=torch.int32),
    ...     "num_neighbors": torch.tensor([1, 1], dtype=torch.int32),
    ... }
    >>> inputs, geometry = matrix_geometry(batch, forces=True)
    >>> inputs["matrix_vectors"].shape
    torch.Size([2, 1, 3])
    """
    if forces or stress:
        require_derivative_grad_context()
    forbidden = {
        "edge_index",
        "edge_shifts",
        "edge_vectors",
        "edge_distances",
        "matrix_vectors",
        "matrix_distances",
    }
    if forbidden & batch.keys():
        raise ValueError(
            f"fields incompatible with position matrix geometry: {sorted(forbidden & batch.keys())}"
        )
    _validate_common(batch, check_values=validate_inputs)
    matrix, counts = batch["neighbor_matrix"], batch["num_neighbors"]
    _integer(matrix, "neighbor_matrix")
    _integer(counts, "num_neighbors")
    matrix, counts = _index(matrix), _index(counts)
    n = batch["batch_idx"].shape[0]
    if matrix.ndim != 2 or matrix.shape[0] != n or counts.shape != (n,):
        raise ValueError("neighbor_matrix must be [N,K] and num_neighbors must be [N]")
    valid = (
        torch.arange(matrix.shape[1], device=matrix.device, dtype=torch.int32)[None, :]
        < counts[:, None]
    )
    in_range = (matrix >= 0) & (matrix < n)
    valid_neighbors = valid & in_range
    if validate_inputs and not skip_eager_validation():
        if (counts < 0).any() or (counts > matrix.shape[1]).any():
            raise ValueError("num_neighbors must lie in [0,K]")
        if ((matrix < 0) & valid).any() or ((matrix >= n) & valid).any():
            raise ValueError("valid neighbor_matrix entries must lie in [0,N)")
        safe = _index(torch.where(valid, matrix, 0))
        if not torch.equal(
            batch["batch_idx"][safe][valid], batch["batch_idx"][:, None].expand_as(matrix)[valid]
        ):
            raise ValueError("neighbors must belong to the same system")
    safe = _index(torch.where(valid_neighbors, matrix, 0))
    positions, cell, target, strain, reference = _position_geometry(
        batch, forces=forces, stress=stress
    )
    supplied = batch.get("neighbor_matrix_shifts")
    if supplied is not None:
        if supplied.shape != (*matrix.shape, 3):
            raise ValueError("neighbor_matrix_shifts must be [N,K,3]")
        supplied = torch.where(valid_neighbors[..., None], supplied, 0)
    shift = _shifts(
        supplied, (*matrix.shape, 3), cell, batch["batch_idx"][:, None].expand_as(matrix), positions
    )
    vectors = torch.where(
        valid_neighbors[..., None], positions[safe] - positions[:, None, :] + shift, 0
    )
    if validate_inputs and not skip_eager_validation() and not torch.isfinite(vectors).all():
        raise ValueError("valid matrix_vectors must be finite")
    prepared = _prepared(batch)
    prepared["neighbor_matrix"] = torch.where(in_range, matrix, torch.full_like(matrix, n))
    prepared["matrix_vectors"] = vectors
    return prepared, GeometryContext(
        mode="positions",
        positions=positions,
        cell=cell,
        _position_target=target,
        _strain_target=strain,
        _edge_target=None,
        edge_index=None,
        edge_vectors=None,
        matrix_vectors=vectors,
        batch_idx=batch["batch_idx"],
        batch_ptr=batch["batch_ptr"],
        _reference_cell=reference,
        pbc=batch.get("pbc"),
    )
