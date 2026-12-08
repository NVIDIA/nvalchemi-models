# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Differentiate composed energies and resolve explicit model output recipes."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from nvalchemi_models._runtime.autograd_context import require_derivative_grad_context
from nvalchemi_models._runtime.compilation_context import record_derivative_route
from nvalchemi_models._runtime.graph_inputs import skip_eager_validation
from nvalchemi_models.geometry import _index
from nvalchemi_models.specs import DirectOutput

if TYPE_CHECKING:
    from collections.abc import Mapping

    from nvalchemi_models.geometry import GeometryContext
    from nvalchemi_models.potentials import PotentialOutputs, PotentialRequest
    from nvalchemi_models.specs import ModelSpec

__all__ = ("derive", "resolve_outputs")


def _energy_shape(energy: torch.Tensor, geometry: GeometryContext) -> None:
    """Require a floating total-energy tensor ``[B,1]`` on the geometry device."""
    if energy.shape != (geometry.batch_ptr.shape[0] - 1, 1) or not energy.is_floating_point():
        raise ValueError("derivative energy must be floating [B,1], with B from batch_ptr")
    if energy.device != geometry.batch_idx.device:
        raise ValueError("energy and geometry must share a device")


def _volume(geometry: GeometryContext) -> torch.Tensor:
    """Compute stress normalization volumes from reference cells as ``[B,1,1]``.

    A temporary identity cell is used for systems with no active periodic
    directions, so singular placeholders cannot introduce invalid backward
    formulas. The caller's reference cell is unchanged.

    Parameters
    ----------
    geometry : GeometryContext
        Context carrying an unstrained reference cell and optional PBC policy.

    Returns
    -------
    torch.Tensor
        Normalization volume with shape ``[B,1,1]`` in cubic Angstrom. Active
        systems use the absolute reference-cell volume; systems with no active
        periodic directions use unit volume.

    Raises
    ------
    ValueError
        If no reference cell exists or an active system has nonfinite or
        nonpositive volume during eager execution.
    """
    if geometry._reference_cell is None:
        raise ValueError("derived stress requires a reference cell")
    cell = geometry._reference_cell
    active = (
        torch.ones(cell.shape[0], device=cell.device, dtype=torch.bool)
        if geometry.pbc is None
        else geometry.pbc.any(-1)
    )
    # Mask before determinant evaluation, avoiding singular backward formulas for
    # nonperiodic systems while preserving the caller's actual forward geometry.
    safe_cell = torch.where(
        active[:, None, None], cell, torch.eye(3, dtype=cell.dtype, device=cell.device)
    )
    volume = torch.linalg.det(safe_cell).abs()
    if not skip_eager_validation() and (not torch.isfinite(volume).all() or (volume <= 0).any()):
        raise ValueError(
            "derived stress requires finite positive volume for periodic systems (all systems when pbc is omitted)"
        )
    return volume[:, None, None]


def _gradients(
    energy: torch.Tensor,
    targets: tuple[torch.Tensor, ...],
    *,
    create_graph: bool,
    retain_graph: bool | None,
    grad_output: torch.Tensor | None = None,
) -> tuple[torch.Tensor, ...]:
    """Differentiate summed graph energy against targets and normalize unused gradients.

    Parameters
    ----------
    energy : torch.Tensor
        Scalar or graph-batched energy whose total is differentiated.
    targets : tuple of torch.Tensor
        Physical-coordinate or strain targets in requested output order.
    create_graph : bool
        Whether returned gradients remain differentiable.
    retain_graph : bool or None
        Autograd graph-lifetime policy passed to ``torch.autograd.grad``.

    Returns
    -------
    tuple of torch.Tensor
        One gradient per target. Unused targets produce zeros; with
        ``create_graph=True``, constant and zero gradients remain connected.
    """
    gradients = (
        torch.autograd.grad(
            energy.sum(),
            targets,
            grad_outputs=grad_output,
            create_graph=create_graph,
            retain_graph=retain_graph,
            allow_unused=True,
        )
        if energy.requires_grad
        else (None,) * len(targets)
    )
    result = []
    for target, gradient in zip(targets, gradients, strict=True):
        value = torch.zeros_like(target) if gradient is None else gradient
        if create_graph:
            # Also connect constant first derivatives and unused physical targets.
            energy_zero = (energy * 0).sum().to(target.dtype)
            value = value + target * 0 + energy_zero
        result.append(value)
    return tuple(result)


def _edge_virial(geometry: GeometryContext, gradient: torch.Tensor) -> torch.Tensor:
    """Accumulate the same symmetric virial, specializing only a proven system."""
    vectors = geometry.edge_vectors
    if geometry._single_system:
        virial = vectors.mT @ gradient
        return ((virial + virial.mT) * 0.5).unsqueeze(0)
    virial = vectors[:, :, None] * gradient[:, None, :]
    symmetric = (virial + virial.mT) * 0.5
    value = gradient.new_zeros((geometry.batch_ptr.shape[0] - 1, 3, 3))
    return value.index_add(0, _index(geometry.batch_idx[_index(geometry.edge_index[0])]), symmetric)


def _position_cell_virial(
    geometry: GeometryContext, grad_pos: torch.Tensor, grad_cell: torch.Tensor
) -> torch.Tensor:
    """Form FP32 atom products, then accumulate and symmetrize in FP64."""
    per_atom = grad_pos.unsqueeze(2) * geometry.positions.unsqueeze(1)
    flat = torch.zeros(
        (geometry.batch_ptr.shape[0] - 1, 9), dtype=torch.float64, device=grad_pos.device
    )
    flat.index_add_(0, _index(geometry.batch_idx), per_atom.reshape(-1, 9).double())
    pos = flat.view(-1, 3, 3)
    cell = geometry.cell.mT @ grad_cell
    return (pos + pos.mT + cell + cell.mT) / 2


def derive(
    energy: torch.Tensor,
    geometry: GeometryContext,
    *,
    forces: bool,
    stress: bool,
    create_graph: bool,
    retain_graph: bool | None = None,
) -> dict[str, torch.Tensor]:
    """Differentiate a composed energy into forces and tensile-positive stress.

    Parameters
    ----------
    energy : torch.Tensor
        Floating ``[B,1]`` total energies in eV. All actual contributions are
        differentiated, including coordinate/cell terms without any edges.
    geometry : GeometryContext
        Context prepared for the requested targets. Independent COO edges use
        force redistribution and symmetric edge virial only.
    forces, stress : bool
        Select returned derivative keys. Stress requires a reference cell.
    create_graph : bool
        Retain differentiable derivatives, including connected zero derivatives
        for coordinate-independent energies and constant first derivatives.
    retain_graph : bool or None, optional
        Keep the energy graph for another autograd call. ``None`` follows
        ``create_graph``. ``False`` releases saved intermediates after differentiation.

    Returns
    -------
    dict of str to torch.Tensor
        Only requested ``forces [N,3]`` in eV/Angstrom and ``stress [B,3,3]``
        in eV/Angstrom cubed, both float32. Stress has no reporting mask yet.

    Raises
    ------
    ValueError
        If energy shape, required targets or unmasked reference volumes are invalid.
    RuntimeError
        If derivatives are requested with gradient recording disabled or inside
        ``torch.inference_mode()``.

    Notes
    -----
    Neither inputs nor ``.grad`` fields are mutated. This function does not run
    the model, detach results or apply a PBC reporting mask. Callers own graph
    correctness, including supplied distances; use resolve_outputs diagnostics
    before differentiation when such distances are supplied. Keep geometry
    preparation, every differentiable energy contribution, and derivative
    resolution inside the same enabled-gradient scope.

    Examples
    --------
    Given a two-atom position-based system, prepare its coordinate target, form
    a scalar energy from the prepared positions, and obtain forces:

    >>> import torch
    >>> from nvalchemi_models.derivatives import derive
    >>> from nvalchemi_models.geometry import coo_geometry
    >>> batch = {
    ...     "atomic_numbers": torch.tensor([1, 1], dtype=torch.int32),
    ...     "batch_idx": torch.tensor([0, 0], dtype=torch.int32),
    ...     "batch_ptr": torch.tensor([0, 2], dtype=torch.int32),
    ...     "positions": torch.tensor([[0., 0., 0.], [1., 0., 0.]]),
    ...     "edge_index": torch.tensor([[0, 1], [1, 0]], dtype=torch.int32),
    ... }
    >>> _, geometry = coo_geometry(batch, forces=True)
    >>> energy = geometry.positions.square().sum().reshape(1, 1)
    >>> outputs = derive(
    ...     energy, geometry, forces=True, stress=False, create_graph=False
    ... )
    >>> outputs["forces"].shape
    torch.Size([2, 3])
    """
    _energy_shape(energy, geometry)
    if not forces and not stress:
        return {}
    require_derivative_grad_context()
    record_derivative_route()
    volume = _volume(geometry) if stress else None
    result = {}
    if geometry.mode == "independent_edges":
        target, edges, vectors = geometry._edge_target, geometry.edge_index, geometry.edge_vectors
        if target is None or edges is None or vectors is None:
            raise ValueError("independent-edge derivatives require an edge target and connectivity")
        (gradient,) = _gradients(
            energy,
            (target,),
            create_graph=create_graph,
            retain_graph=retain_graph,
            grad_output=geometry._derivative_seed,
        )
        gradient = gradient.to(torch.float32)
        if forces:
            value = gradient.new_zeros((geometry.batch_idx.shape[0], 3))
            value = value.index_add(0, _index(edges[0]), gradient)
            result["forces"] = value.index_add(0, _index(edges[1]), -gradient)
        if stress:
            value = _edge_virial(geometry, gradient)
            result["stress"] = (value / volume).to(torch.float32)
    elif geometry.mode == "positions" and geometry._cell_target is not None:
        if geometry._position_target is None or geometry.positions is None or geometry.cell is None:
            raise ValueError("position/cell virial stress requires position and cell targets")
        grad_pos, grad_cell = _gradients(
            energy,
            (geometry._position_target, geometry._cell_target),
            create_graph=create_graph,
            retain_graph=retain_graph,
            grad_output=geometry._derivative_seed,
        )
        if forces:
            result["forces"] = -grad_pos.to(torch.float32)
        if stress:
            result["stress"] = _position_cell_virial(geometry, grad_pos, grad_cell) / volume
    elif geometry.mode == "positions":
        targets = []
        if forces:
            if geometry._position_target is None:
                raise ValueError("forces require a prepared position target")
            targets.append(geometry._position_target)
        if stress:
            if geometry._strain_target is None:
                raise ValueError("stress requires a prepared strain target")
            targets.append(geometry._strain_target)
        gradients = _gradients(
            energy,
            tuple(targets),
            create_graph=create_graph,
            retain_graph=retain_graph,
            grad_output=geometry._derivative_seed,
        )
        if forces:
            result["forces"] = -gradients[0].to(torch.float32)
        if stress:
            result["stress"] = (gradients[-1] / volume).to(torch.float32)
    else:
        raise ValueError("reporting context has no derivative targets")
    if geometry._derivative_scale is not None:
        result = {name: value * geometry._derivative_scale + 0.0 for name, value in result.items()}
    if stress and geometry._cell_target is not None:
        result["stress"] = result["stress"].to(torch.float32)
    return result


def _distance_diagnostics(
    inputs: Mapping[str, torch.Tensor],
    geometry: GeometryContext,
    *,
    forces: bool,
    stress: bool,
) -> None:
    """Compare finite deterministic distance VJPs with recomputed vector norms.

    Parameters
    ----------
    inputs : mapping of str to torch.Tensor
        Exact prepared core inputs containing optional COO or matrix distances.
    geometry : GeometryContext
        Prepared position, strain, or independent-edge derivative targets.
    forces, stress : bool
        Requested derivative targets whose distance Jacobians are checked.

    Raises
    ------
    ValueError
        If supplied values differ from vector norms or sampled graph gradients
        disagree with recomputed norms.

    Notes
    -----
    Nonuniform cotangents detect common detached and correct-value/zero-gradient
    constructions without requiring a graph edge from vectors to distances.
    These finite probes diagnose common errors; they do not prove full Jacobians.
    """
    if "edge_distances" in inputs:
        distances, vectors = inputs["edge_distances"], inputs["edge_vectors"]
        valid = torch.ones(vectors.shape[:-1], dtype=torch.bool, device=vectors.device)
    elif "matrix_distances" in inputs:
        distances, vectors = inputs["matrix_distances"], inputs["matrix_vectors"]
        valid = (
            torch.arange(vectors.shape[1], device=vectors.device, dtype=torch.int32)[None, :]
            < inputs["num_neighbors"][:, None]
        )
    else:
        return
    if (
        distances.shape != vectors.shape[:-1]
        or distances.dtype != vectors.dtype
        or distances.device != vectors.device
    ):
        raise ValueError("supplied distances must match vector shape, floating dtype and device")
    selected = torch.where(valid, distances, 0)
    # Invalid matrix slots never enter a norm or diagnostic gradient.
    safe_vectors = torch.where(valid[..., None], vectors, torch.ones_like(vectors))
    reference = torch.where(valid, torch.linalg.vector_norm(safe_vectors, dim=-1), 0)
    if not torch.isfinite(selected).all() or not torch.allclose(
        selected, reference, rtol=1e-5, atol=1e-6
    ):
        raise ValueError("supplied distances must be finite norms on valid entries")
    targets = []
    if geometry.mode == "independent_edges":
        if forces or stress:
            targets.append(geometry._edge_target)
    else:
        if forces or (stress and geometry._cell_target is not None):
            targets.append(geometry._position_target)
        if stress:
            targets.append(
                geometry._cell_target
                if geometry._cell_target is not None
                else geometry._strain_target
            )
    cotangent = (
        torch.arange(distances.numel(), device=distances.device, dtype=distances.dtype) + 1
    ).reshape_as(distances)
    cotangent = cotangent / (distances.numel() + 1)
    for target in targets:
        if target is None:
            raise ValueError("distance diagnostics require the requested derivative target")
        (actual,) = _gradients(
            (selected * cotangent).sum(), (target,), create_graph=False, retain_graph=True
        )
        (expected,) = _gradients(
            (reference * cotangent).sum(), (target,), create_graph=False, retain_graph=True
        )
        if not torch.allclose(actual, expected, rtol=1e-4, atol=1e-5):
            raise ValueError(
                "supplied-distance graph is inconsistent with requested geometry target"
            )


def resolve_outputs(
    outputs: Mapping[str, torch.Tensor],
    geometry: GeometryContext,
    request: PotentialRequest,
    *,
    spec: ModelSpec,
    create_graph: bool,
    retain_graph: bool | None = None,
    inputs: Mapping[str, torch.Tensor] | None = None,
    validate_inputs: bool = False,
) -> PotentialOutputs:
    """Complete requested direct or energy-derived outputs using declared recipes.

    Parameters
    ----------
    outputs : mapping of str to torch.Tensor
        Raw direct tensors, including each requested derivative source and
        contribution. Energy sources must be ``[B,1]`` in eV with their declared
        dtype. Contributions must be float32 in final units on the geometry
        device; cast higher-precision terms explicitly before resolution.
    geometry : GeometryContext
        Prepared differentiation targets or a direct-only reporting context.
    request : PotentialRequest
        Exact output selection. An unknown name raises ``KeyError``.
    spec : ModelSpec
        Explicit direct, derivative and contribution relationships. Tensor presence
        never changes a declared recipe.
    create_graph : bool
        Preserve graphs through derivatives, independently of module mode.
    retain_graph : bool or None, optional
        Energy graph lifetime after the final source group; None follows
        create_graph. Earlier groups always retain shared computation.
    inputs : mapping of str to torch.Tensor or None, optional
        Exact core inputs, required for eager supplied-distance diagnostics when
        derivative outputs are requested with validate_inputs=True.
    validate_inputs : bool, optional
        Check supplied distances and target connectivity before differentiating.
        Tracing and compilation skip these checks. With checks off, the caller
        is responsible for graph consistency.

    Returns
    -------
    PotentialOutputs
        A plain dict containing exactly the requested names in sorted order.
        Outputs are not detached; derivative differentiability follows
        ``create_graph``. Direct or constant outputs may have no graph.
        Contributions are added once, in final units.
        Stress gets one per-system PBC mask: a system with no periodic axis
        reports zero, and a system with any periodic axis keeps the full tensor.
        Omitted PBC metadata applies no mask.

    Raises
    ------
    KeyError
        If a requested name is undeclared or a required raw output is missing.
    ValueError
        If source shape, contribution shape/dtype, targets or distances are invalid.
    RuntimeError
        If a requested output derives from energy while gradient recording is
        disabled or inside ``torch.inference_mode()``.

    Notes
    -----
    No model execution, input mutation, parameter updates or detaching occurs.
    External energy terms must each be checked for ``[B,1]`` shape by the caller
    before addition; a combined broadcast result of shape ``[B,B]`` is rejected.

    Examples
    --------
    Given a supported COO mapping-core ``model`` and matching position-based
    ``batch``, prepare the geometry and resolve its energy/force recipes:

        from nvalchemi_models.derivatives import resolve_outputs
        from nvalchemi_models.geometry import coo_geometry
        from nvalchemi_models.potentials import PotentialRequest

        inputs, geometry = coo_geometry(batch, forces=True)
        raw = model(inputs)
        resolved = resolve_outputs(
            raw,
            geometry,
            PotentialRequest(("energy", "forces")),
            spec=model.spec,
            create_graph=False,
        )
    """
    unknown = request.outputs - spec.outputs.keys()
    if unknown:
        raise KeyError(f"unknown requested outputs: {sorted(unknown)}")
    groups: dict[str, list[str]] = {}
    needed = set()
    for name in sorted(request.outputs):
        recipe = spec.outputs[name]
        if isinstance(recipe, DirectOutput):
            needed.add(name)
        else:
            needed.add(recipe.source)
            groups.setdefault(recipe.source, []).append(name)
            if recipe.contribution is not None:
                needed.add(recipe.contribution)
    if groups:
        require_derivative_grad_context()
    missing = needed - outputs.keys()
    if missing:
        raise KeyError(f"missing required raw outputs: {sorted(missing)}")
    for source in groups:
        _energy_shape(outputs[source], geometry)
        if outputs[source].dtype != spec.outputs[source].tensor.native_dtype:
            raise ValueError(f"energy source {source!r} must match its declared dtype")
    for names in groups.values():
        for name in names:
            contribution = spec.outputs[name].contribution
            if contribution is not None:
                term = outputs[contribution]
                expected = (
                    (geometry.batch_idx.shape[0], 3)
                    if name == "forces"
                    else (geometry.batch_ptr.shape[0] - 1, 3, 3)
                )
                if (
                    term.shape != expected
                    or term.dtype != torch.float32
                    or term.device != geometry.batch_idx.device
                ):
                    raise ValueError(
                        f"contribution {contribution!r} must match {name} shape, dtype and device"
                    )
    if groups and validate_inputs and not skip_eager_validation():
        if inputs is None:
            raise ValueError("distance validation requires the exact core inputs mapping")
        names = {name for group in groups.values() for name in group}
        _distance_diagnostics(inputs, geometry, forces="forces" in names, stress="stress" in names)
    result = {
        name: outputs[name]
        for name in request.outputs
        if isinstance(spec.outputs[name], DirectOutput)
    }
    for index, (source, names) in enumerate(groups.items()):
        derivatives = derive(
            outputs[source],
            geometry,
            forces="forces" in names,
            stress="stress" in names,
            create_graph=create_graph,
            retain_graph=True if index < len(groups) - 1 else retain_graph,
        )
        for name in names:
            value = derivatives[name]
            contribution = spec.outputs[name].contribution
            if contribution is not None:
                value = value + outputs[contribution]
            result[name] = value
    if "stress" in result and geometry.pbc is not None:
        result["stress"] = result["stress"] * geometry.pbc.any(-1)[:, None, None].to(
            result["stress"].dtype
        )
    return {name: result[name] for name in sorted(request.outputs)}
