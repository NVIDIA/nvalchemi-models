# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Independent raw-energy references for public family runner integrations."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch

from .family import FamilyCase


def raw_energy_efs(
    case: FamilyCase,
    model: Any,
    batch: Mapping[str, torch.Tensor],
    *,
    create_graph: bool,
    include_extra_outputs: bool = False,
) -> dict[str, torch.Tensor]:
    """Build raw E/F/S and optional adapter outputs, retaining graphs on request."""
    positions = batch["positions"].detach().clone().requires_grad_(True)
    positioned_batch = {**batch, "positions": positions}
    raw_outputs = (
        case.evaluate_outputs(model, positioned_batch)
        if include_extra_outputs
        else {"energy": case.evaluate_energy(model, positioned_batch)}
    )
    energy = raw_outputs["energy"]
    position_gradient = torch.autograd.grad(
        energy.sum(), positions, create_graph=create_graph, allow_unused=True
    )[0]
    zero_dependency = (energy.sum() * 0.0).to(positions.dtype)
    has_edges = _has_edges(batch)
    if position_gradient is None:
        assert not has_edges, "nonempty raw-energy geometry must remain connected"
        forces = positions * 0.0 + zero_dependency
    else:
        forces = -position_gradient
    expected = {"energy": energy.reshape(-1, 1), "forces": forces}
    if include_extra_outputs:
        expected.update({name: raw_outputs[name] for name in case.capabilities.extra_outputs})
    expected = dict(sorted(expected.items()))

    if "cell" not in batch:
        if create_graph:
            return expected
        return {name: value.detach() for name, value in expected.items()}

    cell = batch["cell"]
    batch_index = batch["batch_idx"].to(torch.long)
    strain = torch.zeros_like(cell, requires_grad=True)
    identity = torch.eye(3, dtype=positions.dtype, device=positions.device)
    deformation = identity + 0.5 * (strain + strain.mT)
    deformed_positions = torch.einsum(
        "ni,nij->nj", positions, deformation.index_select(0, batch_index)
    )
    deformed_cell = cell @ deformation
    strained_energy = case.evaluate_energy(
        model, {**batch, "positions": deformed_positions, "cell": deformed_cell}
    )
    strain_gradient = torch.autograd.grad(
        strained_energy.sum(), strain, create_graph=create_graph, allow_unused=True
    )[0]
    if strain_gradient is None:
        assert not has_edges, "nonempty raw-energy strain must remain connected"
        dependency = (strained_energy.sum() * 0.0).to(cell.dtype)
        stress = torch.zeros_like(cell) + dependency
    else:
        volume = torch.linalg.det(cell).abs().view(-1, 1, 1)
        stress = strain_gradient / volume
    expected["stress"] = stress
    expected = dict(sorted(expected.items()))
    if create_graph:
        return expected
    return {name: value.detach() for name, value in expected.items()}


def _has_edges(batch: Mapping[str, torch.Tensor]) -> bool:
    """Return whether the public COO or padded matrix input has any edges."""
    if "edge_index" in batch:
        return batch["edge_index"].shape[1] > 0
    if "neighbor_list" in batch:
        return batch["neighbor_list"].shape[0] > 0
    return bool(torch.count_nonzero(batch["num_neighbors"]))


def compare_outputs(
    actual: Mapping[str, torch.Tensor],
    expected: Mapping[str, torch.Tensor],
    *,
    energy_atol: float | None = None,
    energy_rtol: float | None = None,
) -> None:
    """Compare E/F/S while retaining the calibrated MACE raw-energy allowance."""
    assert tuple(actual) == tuple(expected)
    for name, value in actual.items():
        if name == "energy":
            if energy_atol is None and energy_rtol is None:
                torch.testing.assert_close(value, expected[name])
            else:
                assert energy_atol is not None and energy_rtol is not None
                torch.testing.assert_close(
                    value,
                    expected[name],
                    rtol=energy_rtol,
                    atol=energy_atol,
                )
        else:
            torch.testing.assert_close(value, expected[name])


def assert_extra_outputs(
    outputs: Mapping[str, torch.Tensor],
    case: FamilyCase,
    batch: Mapping[str, torch.Tensor],
) -> None:
    """Check declared atomwise outputs and the SevenNet energy decomposition."""
    for name in case.capabilities.extra_outputs:
        value = outputs[name]
        assert value.shape == (batch["atomic_numbers"].shape[0],)
        assert torch.isfinite(value).all()
        if name == "atomic_energies":
            assert value.dtype is torch.float64
            if case.name == "sevennet":
                batch_idx = batch["batch_idx"].to(torch.long)
                num_systems = batch["batch_ptr"].shape[0] - 1
                summed = torch.zeros_like(outputs["energy"]).index_add(
                    0, batch_idx, value.unsqueeze(-1)
                )
                assert summed.shape == (num_systems, 1)
                torch.testing.assert_close(summed, outputs["energy"], rtol=1e-12, atol=1e-10)
        else:
            geometry = batch.get("positions", batch.get("edge_vectors"))
            assert geometry is not None and value.dtype == geometry.dtype


def compare_parameter_gradients(
    model: torch.nn.Module,
    actual_loss: torch.Tensor,
    expected_loss: torch.Tensor,
    *,
    require_zero: bool = False,
    require_nonzero: bool = False,
    minimum_nonzero_gradient: float = 0.0,
    rtol: float | None = None,
    atol: float | None = None,
    allow_materialized_zero: frozenset[str] = frozenset(),
) -> tuple[torch.Tensor | None, ...]:
    """Compare runner and raw-reference parameter gradients for one fresh loss."""
    named_parameters = tuple(
        (name, parameter) for name, parameter in model.named_parameters() if parameter.requires_grad
    )
    parameters = tuple(parameter for _, parameter in named_parameters)
    actual_gradients = torch.autograd.grad(actual_loss, parameters, allow_unused=True)
    expected_gradients = torch.autograd.grad(expected_loss, parameters, allow_unused=True)
    assert minimum_nonzero_gradient >= 0.0
    if require_nonzero:

        def has_meaningful_finite_gradient(gradients: tuple[torch.Tensor | None, ...]) -> bool:
            """Check for a finite gradient above the caller-selected threshold."""
            return any(
                gradient is not None
                and gradient.numel() > 0
                and bool(torch.isfinite(gradient).all())
                and bool(gradient.abs().max() > minimum_nonzero_gradient)
                for gradient in gradients
            )

        if minimum_nonzero_gradient > 0.0:
            assert has_meaningful_finite_gradient(actual_gradients), (
                "actual parameter gradients must include a meaningful finite gradient"
            )
        assert has_meaningful_finite_gradient(expected_gradients), (
            "reference parameter gradients must include a meaningful finite gradient"
        )
    if require_zero:
        assert any(
            gradient is not None and torch.count_nonzero(gradient) == 0
            for gradient in actual_gradients
        ), "actual empty-geometry gradients must materialize as connected zeros"
        assert any(
            gradient is not None and torch.count_nonzero(gradient) == 0
            for gradient in expected_gradients
        ), "raw-reference empty-geometry gradients must materialize as connected zeros"
    for (name, _), actual, expected in zip(
        named_parameters, actual_gradients, expected_gradients, strict=True
    ):
        if require_zero:
            if actual is not None:
                assert torch.count_nonzero(actual) == 0
            if expected is not None:
                assert torch.count_nonzero(expected) == 0
        if actual is None and expected is None:
            continue
        if actual is None:
            if require_zero:
                assert expected is not None and torch.count_nonzero(expected) == 0, name
            else:
                assert False, f"{name}: runner gradient is unused but reference is materialized"
        elif expected is None:
            assert (require_zero or name in allow_materialized_zero) and torch.count_nonzero(
                actual
            ) == 0, name
        else:
            if rtol is None and atol is None:
                torch.testing.assert_close(actual, expected)
            else:
                assert rtol is not None and atol is not None
                torch.testing.assert_close(actual, expected, rtol=rtol, atol=atol)
    return actual_gradients


def snapshot_batch(
    batch: Mapping[str, torch.Tensor],
) -> dict[
    str,
    tuple[
        torch.Tensor,
        torch.Tensor,
        torch.dtype,
        bool,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.dtype | None,
    ],
]:
    """Retain caller tensor identity, dtype, values, and existing gradients."""
    result = {}
    for name, value in batch.items():
        grad = value.grad if value.is_leaf or value.retains_grad else None
        result[name] = (
            value,
            value.detach().clone(),
            value.dtype,
            value.requires_grad,
            grad,
            None if grad is None else grad.detach().clone(),
            None if grad is None else grad.dtype,
        )
    return result


def assert_batch_unchanged(
    batch: Mapping[str, torch.Tensor],
    snapshot: Mapping[
        str,
        tuple[
            torch.Tensor,
            torch.Tensor,
            torch.dtype,
            bool,
            torch.Tensor | None,
            torch.Tensor | None,
            torch.dtype | None,
        ],
    ],
) -> None:
    """Assert a public runner left caller-owned input tensors untouched."""
    assert tuple(batch) == tuple(snapshot)
    for name, value in batch.items():
        original, original_value, original_dtype, requires_grad, grad, grad_value, grad_dtype = (
            snapshot[name]
        )
        assert value is original
        assert value.dtype == original_dtype
        assert value.requires_grad is requires_grad
        torch.testing.assert_close(value, original_value, rtol=0, atol=0)
        assert value.grad is grad
        if grad is not None:
            assert grad_value is not None and grad_dtype is not None
            assert grad.dtype == grad_dtype
            torch.testing.assert_close(grad, grad_value, rtol=0, atol=0)
