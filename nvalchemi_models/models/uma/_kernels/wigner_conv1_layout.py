# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compile-time row mapping for the matched Wigner-to-Conv1 visitors.

The compact Wigner matrices and node features are degree-major, while Conv1
consumes three absolute-order buffers.  This module is the single source of
truth for that permutation and for the radial rows shared by ``+m``/``-m``.
It contains no device code and is shared by the forward and backward kernels.
"""

from __future__ import annotations

from dataclasses import dataclass

from nvalchemi_models.models.uma._kernels.spec import UMASpec, get_uma_spec


@dataclass(frozen=True, slots=True)
class WignerConv1Output:
    """One retained Wigner output and its packed Conv1 destination."""

    retained_row: int
    signed_order: int
    mode: int
    output_row: int
    radial_row: int
    wigner_row_start: int


@dataclass(frozen=True, slots=True)
class WignerConv1RadialGroup:
    """One radial row and the one or two Wigner outputs scaled by it."""

    radial_row: int
    outputs: tuple[WignerConv1Output, ...]


@dataclass(frozen=True, slots=True)
class WignerConv1Degree:
    """All compile-time work for one degree block."""

    degree: int
    input_row_start: int
    input_rows: int
    retained_rows: int
    wigner_start: int
    outputs_l_order: tuple[WignerConv1Output, ...]
    radial_groups: tuple[WignerConv1RadialGroup, ...]


@dataclass(frozen=True, slots=True)
class WignerConv1Layout:
    """Complete generated producer geometry for one registered UMA model."""

    spec: UMASpec
    degrees: tuple[WignerConv1Degree, ...]
    max_input_rows: int
    max_retained_rows: int
    radial_rows: int


def make_wigner_conv1_layout(spec: UMASpec) -> WignerConv1Layout:
    """Build and validate the row descriptors consumed by both CuTe kernels."""
    registered = get_uma_spec(spec.key)
    if registered != spec:
        raise ValueError(f"{spec.key!r} does not match its registered UMA geometry")
    if spec.mmax != 2:
        raise ValueError("the producer ABI requires exactly three |m| buffers")

    radial_offsets: list[int] = []
    radial_offset = 0
    for count in spec.m_degree_counts:
        radial_offsets.append(radial_offset)
        radial_offset += count

    degrees: list[WignerConv1Degree] = []
    reduced_row = 0
    for degree in range(spec.lmax + 1):
        retained_order = min(degree, spec.mmax)
        input_rows = spec.degree_row_counts[degree]
        wigner_start = spec.compact_wigner_offsets[degree]
        outputs: list[WignerConv1Output] = []
        outputs_by_order: dict[int, WignerConv1Output] = {}

        for retained_row, signed_order in enumerate(range(-retained_order, retained_order + 1)):
            mode = abs(signed_order)
            m_row = spec.m_to_l_indices[reduced_row + retained_row]
            output = WignerConv1Output(
                retained_row=retained_row,
                signed_order=signed_order,
                mode=mode,
                output_row=m_row - spec.m_row_offsets[mode],
                radial_row=radial_offsets[mode] + degree - mode,
                wigner_row_start=wigner_start + retained_row * input_rows,
            )
            outputs.append(output)
            outputs_by_order[signed_order] = output

        radial_groups: list[WignerConv1RadialGroup] = []
        zero = outputs_by_order[0]
        radial_groups.append(WignerConv1RadialGroup(radial_row=zero.radial_row, outputs=(zero,)))
        for mode in range(1, retained_order + 1):
            positive = outputs_by_order[mode]
            negative = outputs_by_order[-mode]
            if positive.radial_row != negative.radial_row:
                raise AssertionError("paired signed orders must share a radial row")
            radial_groups.append(
                WignerConv1RadialGroup(
                    radial_row=positive.radial_row,
                    outputs=(positive, negative),
                )
            )

        retained_rows = len(outputs)
        degrees.append(
            WignerConv1Degree(
                degree=degree,
                input_row_start=spec.degree_row_offsets[degree],
                input_rows=input_rows,
                retained_rows=retained_rows,
                wigner_start=wigner_start,
                outputs_l_order=tuple(outputs),
                radial_groups=tuple(radial_groups),
            )
        )
        reduced_row += retained_rows

    layout = WignerConv1Layout(
        spec=spec,
        degrees=tuple(degrees),
        max_input_rows=max(degree.input_rows for degree in degrees),
        max_retained_rows=max(degree.retained_rows for degree in degrees),
        radial_rows=radial_offset,
    )
    if reduced_row != spec.reduced_rows:
        raise AssertionError("producer layout does not cover all retained rows")
    if layout.radial_rows * 2 * spec.sphere_channels != spec.conv1_radial_width:
        raise AssertionError("producer radial layout does not match the model")
    if sum(len(group.outputs) for degree in degrees for group in degree.radial_groups) != (
        spec.reduced_rows
    ):
        raise AssertionError("producer radial groups do not cover every output")
    return layout


__all__ = [
    "WignerConv1Degree",
    "WignerConv1Layout",
    "WignerConv1Output",
    "WignerConv1RadialGroup",
    "make_wigner_conv1_layout",
]
