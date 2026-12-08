# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from dataclasses import replace

import pytest
import torch

from nvalchemi_models.models.uma._kernels.common.wigner_conv1_forward import (
    run_wigner_conv1_forward,
)
from nvalchemi_models.models.uma._kernels.spec import UMA_M, UMA_S, UMASpec
from nvalchemi_models.models.uma._kernels.wigner_conv1 import _resolve_producer_spec
from nvalchemi_models.models.uma._kernels.wigner_conv1_layout import make_wigner_conv1_layout


def _rotated_l_order(
    x: torch.Tensor,
    edge_index: torch.Tensor,
    wigner: torch.Tensor,
    spec: UMASpec,
) -> tuple[torch.Tensor, torch.Tensor]:
    source_rows: list[torch.Tensor] = []
    target_rows: list[torch.Tensor] = []
    for degree, (retained_rows, input_rows) in enumerate(spec.compact_wigner_forward_shapes):
        input_start = spec.degree_row_offsets[degree]
        wigner_start = spec.compact_wigner_offsets[degree]
        block = wigner[:, wigner_start : wigner_start + retained_rows * input_rows].view(
            -1, retained_rows, input_rows
        )
        source_rows.append(
            torch.bmm(
                block,
                x[edge_index[0], input_start : input_start + input_rows],
            )
        )
        target_rows.append(
            torch.bmm(
                block,
                x[edge_index[1], input_start : input_start + input_rows],
            )
        )
    return torch.cat(source_rows, dim=1), torch.cat(target_rows, dim=1)


def _reference_pack(
    x: torch.Tensor,
    edge_index: torch.Tensor,
    wigner: torch.Tensor,
    radial: torch.Tensor,
    spec: UMASpec,
) -> tuple[torch.Tensor, ...]:
    source_l, target_l = _rotated_l_order(x, edge_index, wigner, spec)
    source_m = source_l[:, spec.l_to_m_indices]
    target_m = target_l[:, spec.l_to_m_indices]
    paired_m = torch.cat((source_m.unsqueeze(2), target_m.unsqueeze(2)), dim=2)
    radial_parts = radial.split(spec.conv1_radial_split_widths, dim=1)
    outputs: list[torch.Tensor] = []
    row_start = 0
    for mode, row_count in enumerate(spec.m_row_counts):
        packed = paired_m[:, row_start : row_start + row_count].flatten(1)
        if mode:
            packed = (
                packed.view(packed.shape[0], 2, -1) * radial_parts[mode].unsqueeze(1)
            ).flatten(1)
        else:
            packed = packed * radial_parts[mode]
        outputs.append(packed)
        row_start += row_count
    return tuple(outputs)


def _descriptor_pack(
    x: torch.Tensor,
    edge_index: torch.Tensor,
    wigner: torch.Tensor,
    radial: torch.Tensor,
    spec: UMASpec,
) -> tuple[torch.Tensor, ...]:
    layout = make_wigner_conv1_layout(spec)
    radial_rows = radial.view(
        radial.shape[0],
        layout.radial_rows,
        2,
        spec.sphere_channels,
    )
    rows: list[list[torch.Tensor | None]] = [[None] * count for count in spec.m_row_counts]
    for degree in layout.degrees:
        source_x = x[
            edge_index[0],
            degree.input_row_start : degree.input_row_start + degree.input_rows,
        ]
        target_x = x[
            edge_index[1],
            degree.input_row_start : degree.input_row_start + degree.input_rows,
        ]
        for output in degree.outputs_l_order:
            wigner_row = wigner[
                :, output.wigner_row_start : output.wigner_row_start + degree.input_rows
            ].unsqueeze(1)
            endpoints = torch.stack(
                (
                    torch.bmm(wigner_row, source_x).squeeze(1),
                    torch.bmm(wigner_row, target_x).squeeze(1),
                ),
                dim=1,
            )
            rows[output.mode][output.output_row] = endpoints * radial_rows[:, output.radial_row]
    return tuple(
        torch.stack([row for row in mode_rows if row is not None], dim=1).flatten(1)
        for mode_rows in rows
    )


@pytest.mark.parametrize("spec", [UMA_S, UMA_M], ids=lambda spec: spec.key)
def test_wigner_conv1_layout_matches_reference_forward_and_adjoint(
    spec: UMASpec,
) -> None:
    generator = torch.Generator().manual_seed(20260902 + spec.lmax)
    edges = 3
    nodes = 4
    edge_index = torch.randint(nodes, (2, edges), generator=generator)
    reference_inputs = (
        torch.randn(
            (nodes, spec.full_rows, spec.sphere_channels),
            generator=generator,
            dtype=torch.float64,
            requires_grad=True,
        ),
        torch.randn(
            (edges, spec.compact_wigner_width),
            generator=generator,
            dtype=torch.float64,
            requires_grad=True,
        ),
        torch.randn(
            (edges, spec.conv1_radial_width),
            generator=generator,
            dtype=torch.float64,
            requires_grad=True,
        ),
    )
    descriptor_inputs = tuple(
        value.detach().clone().requires_grad_(True) for value in reference_inputs
    )
    reference = _reference_pack(
        reference_inputs[0],
        edge_index,
        reference_inputs[1],
        reference_inputs[2],
        spec,
    )
    descriptor = _descriptor_pack(
        descriptor_inputs[0],
        edge_index,
        descriptor_inputs[1],
        descriptor_inputs[2],
        spec,
    )
    for actual, expected in zip(descriptor, reference, strict=True):
        torch.testing.assert_close(actual, expected, rtol=1.0e-12, atol=1.0e-12)

    grad_outputs = tuple(
        torch.randn(value.shape, generator=generator, dtype=value.dtype) for value in reference
    )
    reference_grads = torch.autograd.grad(reference, reference_inputs, grad_outputs)
    descriptor_grads = torch.autograd.grad(
        descriptor,
        descriptor_inputs,
        grad_outputs,
    )
    for actual, expected in zip(descriptor_grads, reference_grads, strict=True):
        torch.testing.assert_close(actual, expected, rtol=1.0e-12, atol=1.0e-12)


def test_medium_layout_has_expected_packed_rows() -> None:
    layout = make_wigner_conv1_layout(UMA_M)
    assert layout.max_input_rows == 9
    assert layout.max_retained_rows == 5
    assert layout.radial_rows == 12
    assert tuple(
        (output.signed_order, output.mode, output.output_row, output.radial_row)
        for degree in layout.degrees
        for output in degree.outputs_l_order
    ) == (
        (0, 0, 0, 0),
        (-1, 1, 4, 5),
        (0, 0, 1, 1),
        (1, 1, 0, 5),
        (-2, 2, 3, 9),
        (-1, 1, 5, 6),
        (0, 0, 2, 2),
        (1, 1, 1, 6),
        (2, 2, 0, 9),
        (-2, 2, 4, 10),
        (-1, 1, 6, 7),
        (0, 0, 3, 3),
        (1, 1, 2, 7),
        (2, 2, 1, 10),
        (-2, 2, 5, 11),
        (-1, 1, 7, 8),
        (0, 0, 4, 4),
        (1, 1, 3, 8),
        (2, 2, 2, 11),
    )


def test_producer_resolver_infers_registered_medium_geometry() -> None:
    edges = 3
    x_full = torch.empty((4, UMA_M.full_rows, UMA_M.sphere_channels))
    wigner = torch.empty((edges, UMA_M.compact_wigner_width))
    radial = torch.empty((edges, UMA_M.conv1_radial_width))

    assert _resolve_producer_spec(x_full, wigner, radial, None) is UMA_M


def test_producer_resolver_rejects_noncanonical_explicit_spec() -> None:
    edges = 3
    x_full = torch.empty((4, UMA_M.full_rows, UMA_M.sphere_channels))
    wigner = torch.empty((edges, UMA_M.compact_wigner_width))
    radial = torch.empty((edges, UMA_M.conv1_radial_width))
    mismatched = replace(UMA_M, num_layers=UMA_M.num_layers - 1)

    with pytest.raises(ValueError, match="does not match its registered UMA geometry"):
        _resolve_producer_spec(x_full, wigner, radial, mismatched)


def test_low_level_producer_rejects_noncanonical_explicit_spec() -> None:
    edges = 3
    x_full = torch.empty((4, UMA_M.full_rows, UMA_M.sphere_channels))
    edge_index = torch.empty((2, edges), dtype=torch.long)
    wigner = torch.empty((edges, UMA_M.compact_wigner_width))
    radial = torch.empty((edges, UMA_M.conv1_radial_width))
    mismatched = replace(UMA_M, num_layers=UMA_M.num_layers - 1)

    with pytest.raises(ValueError, match="does not match its registered UMA geometry"):
        run_wigner_conv1_forward(
            x_full,
            edge_index,
            wigner,
            radial,
            spec=mismatched,
        )
