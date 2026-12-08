# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Spec and matched-algebra checks for the shared CuTe edge-degree path."""

from __future__ import annotations

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode

from nvalchemi_models.models.uma._kernels.common.edge_degree import (
    _CompileKey,
    _geometry_from_spec,
)
from nvalchemi_models.models.uma._kernels.edge_degree import (
    LMAX2_WIDTH,
    M0_COEFFICIENTS,
    RADIAL_WIDTH,
    RESCALE_FACTOR,
    SPHERE_CHANNELS,
    WIGNER_WIDTH,
    edge_degree_segmented_backward_op,
    edge_degree_segmented_op,
)
from nvalchemi_models.models.uma._kernels.spec import UMA_M, UMA_S, UMASpec


@pytest.mark.parametrize(
    ("spec", "expected_indices"),
    [
        (UMA_S, (0, 2, 5, 8, 12, 17, 22, 27, 32)),
        (
            UMA_M,
            (
                0,
                2,
                5,
                8,
                12,
                17,
                22,
                27,
                32,
                37,
                42,
                47,
                52,
                57,
                62,
                67,
                72,
                77,
                82,
                87,
                92,
                97,
                102,
                107,
                112,
            ),
        ),
    ],
    ids=("uma-s", "uma-m"),
)
def test_edge_degree_geometry_selects_exact_compact_m0_columns(
    spec: UMASpec,
    expected_indices: tuple[int, ...],
) -> None:
    geometry = _geometry_from_spec(spec)

    assert geometry.channels == spec.sphere_channels
    assert geometry.full_rows == spec.full_rows
    assert geometry.radial_rows == spec.lmax + 1
    assert geometry.radial_width == spec.edge_degree_radial_width
    assert geometry.wigner_width == spec.compact_wigner_width
    assert geometry.inverse_rescale == pytest.approx(1.0 / spec.edge_degree_rescale)
    assert geometry.degree_row_counts == spec.degree_row_counts
    assert geometry.degree_row_offsets == spec.degree_row_offsets
    assert geometry.m0_wigner_indices == expected_indices


def test_legacy_constants_remain_uma_s_aliases() -> None:
    assert UMA_S.full_rows == LMAX2_WIDTH
    assert UMA_S.lmax + 1 == M0_COEFFICIENTS
    assert UMA_S.edge_degree_radial_width == RADIAL_WIDTH
    assert UMA_S.edge_degree_rescale == RESCALE_FACTOR
    assert UMA_S.sphere_channels == SPHERE_CHANNELS
    assert UMA_S.compact_wigner_width == WIGNER_WIDTH


def test_edge_degree_compile_keys_separate_specs() -> None:
    common = {
        "device_index": 0,
        "architecture": (8, 0),
        "layouts": ((128, 1),),
    }
    small_key = _CompileKey(
        **common,
        spec_cache_key=UMA_S.cache_key,
        geometry=_geometry_from_spec(UMA_S),
    )
    medium_key = _CompileKey(
        **common,
        spec_cache_key=UMA_M.cache_key,
        geometry=_geometry_from_spec(UMA_M),
    )

    assert small_key != medium_key
    assert len({small_key, medium_key}) == 2


def test_medium_custom_op_fake_shapes_and_schema() -> None:
    rows = 7
    edges = 13
    with FakeTensorMode():
        node = torch.empty(
            (rows, UMA_M.full_rows, UMA_M.sphere_channels),
            device="cuda",
        )
        radial = torch.empty(
            (edges, UMA_M.edge_degree_radial_width),
            device="cuda",
        )
        wigner = torch.empty(
            (edges, UMA_M.compact_wigner_width),
            device="cuda",
        )
        row_ptr = torch.empty((rows + 1,), dtype=torch.long, device="cuda")
        targets = torch.empty((edges,), dtype=torch.long, device="cuda")

        output = edge_degree_segmented_op(
            node,
            radial,
            wigner,
            row_ptr,
            targets,
            UMA_M.key,
        )
        grad_radial, grad_wigner = edge_degree_segmented_backward_op(
            node,
            radial,
            wigner,
            targets,
            UMA_M.key,
        )

    assert output.shape == node.shape
    assert grad_radial.shape == radial.shape
    assert grad_wigner.shape == wigner.shape
    assert 'str spec_key="uma-s"' in str(edge_degree_segmented_op._schema)
    assert 'str spec_key="uma-s"' in str(edge_degree_segmented_backward_op._schema)


def _reference_edge_degree(
    node: torch.Tensor,
    radial: torch.Tensor,
    wigner: torch.Tensor,
    scatter_target: torch.Tensor,
    spec: UMASpec,
) -> torch.Tensor:
    geometry = _geometry_from_spec(spec)
    radial_rows = radial.view(-1, geometry.radial_rows, geometry.channels)
    row_degrees = torch.repeat_interleave(
        torch.arange(geometry.radial_rows, device=radial.device),
        torch.tensor(geometry.degree_row_counts, device=radial.device),
    )
    edge_rows = wigner[:, geometry.m0_wigner_indices, None] * radial_rows[:, row_degrees]
    return node.index_add(
        0,
        scatter_target,
        edge_rows / spec.edge_degree_rescale,
    )


@pytest.mark.cuda
@pytest.mark.parametrize("spec", [UMA_S, UMA_M], ids=("uma-s", "uma-m"))
def test_edge_degree_matched_forward_backward_for_registered_specs(
    spec: UMASpec,
) -> None:
    """Compile and compare both CuTe directions when an NVIDIA GPU is present."""
    generator = torch.Generator(device="cuda").manual_seed(20260902)
    counts = torch.tensor([3, 0, 5, 1], device="cuda")
    scatter_target = torch.repeat_interleave(
        torch.arange(counts.numel(), device="cuda"),
        counts,
    )
    edges = int(scatter_target.numel())
    row_ptr = torch.zeros((counts.numel() + 1,), dtype=torch.long, device="cuda")
    row_ptr[1:] = counts.cumsum(0)

    reference_node = torch.randn(
        (counts.numel(), spec.full_rows, spec.sphere_channels),
        device="cuda",
        generator=generator,
        requires_grad=True,
    )
    actual_node = reference_node.detach().clone().requires_grad_(True)
    reference_radial = torch.randn(
        (edges, spec.edge_degree_radial_width),
        device="cuda",
        generator=generator,
        requires_grad=True,
    )
    actual_radial = reference_radial.detach().clone().requires_grad_(True)
    reference_wigner = torch.randn(
        (edges, spec.compact_wigner_width),
        device="cuda",
        generator=generator,
        requires_grad=True,
    )
    actual_wigner = reference_wigner.detach().clone().requires_grad_(True)

    reference = _reference_edge_degree(
        reference_node,
        reference_radial,
        reference_wigner,
        scatter_target,
        spec,
    )
    actual = edge_degree_segmented_op(
        actual_node,
        actual_radial,
        actual_wigner,
        row_ptr,
        scatter_target,
        spec.key,
    )
    torch.testing.assert_close(actual, reference, rtol=2.0e-6, atol=2.0e-6)

    grad_node = torch.randn(actual.shape, device="cuda", generator=generator)
    expected_grads = torch.autograd.grad(
        reference,
        (reference_node, reference_radial, reference_wigner),
        grad_node,
    )
    actual_grads = torch.autograd.grad(
        actual,
        (actual_node, actual_radial, actual_wigner),
        grad_node,
    )
    for actual_grad, expected_grad in zip(
        actual_grads,
        expected_grads,
        strict=True,
    ):
        torch.testing.assert_close(
            actual_grad,
            expected_grad,
            rtol=2.0e-6,
            atol=2.0e-6,
        )
