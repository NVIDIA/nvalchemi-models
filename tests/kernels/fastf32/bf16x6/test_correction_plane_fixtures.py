# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Prove the exact GPU fixtures reject missing BF16x6 products or planes."""

from __future__ import annotations

import pytest
import torch

from tests._support.fastf32_arithmetic import correction_plane_operands

_PRODUCTS = ((2, 0), (1, 1), (0, 2), (1, 0), (0, 1), (0, 0))


def _split(value: torch.Tensor) -> tuple[torch.Tensor, ...]:
    leading = value.bfloat16().float()
    residual = value - leading
    small = residual.bfloat16().float()
    tiny = (residual - small).bfloat16().float()
    return leading, small, tiny


@pytest.mark.parametrize("path_width", (96, 128))
def test_correction_plane_fixture_is_exact_against_float64(path_width: int) -> None:
    source, weight = correction_plane_operands(path_width)
    source_planes, weight_planes = _split(source), _split(weight)
    for plane in source_planes:
        assert bool((plane != 0).all())
    for plane in weight_planes:
        assert bool((plane.diagonal() != 0).all())
        assert torch.count_nonzero(plane).item() == path_width
    torch.testing.assert_close(sum(source_planes), source, rtol=0, atol=0)
    torch.testing.assert_close(sum(weight_planes), weight, rtol=0, atol=0)

    # Every retained scalar term has at most 21 significant binary positions.
    # Missing a term of size >= 2^-20 changes the FP32 result. Omitted BF16x9
    # terms total 2^-28 + 2^-29 + 2^-38 before scaling: below half an FP32 ULP.
    # FP64 holds each full scalar product exactly, supplying an independent
    # reference for the FP32 answer rather than copying kernel association.
    expected64 = source.double() @ weight.double()
    terms64 = tuple(source_planes[a].double() @ weight_planes[b].double() for a, b in _PRODUCTS)
    retained64 = sum(terms64)
    expected = expected64.float()
    torch.testing.assert_close(retained64.float(), expected, rtol=0, atol=0)
    torch.testing.assert_close(retained64, expected.double(), rtol=0, atol=0)
    torch.testing.assert_close(sum(term.float() for term in terms64), expected, rtol=0, atol=0)


@pytest.mark.parametrize("path_width", (96, 128))
@pytest.mark.parametrize("missing_product", _PRODUCTS)
def test_correction_plane_fixture_rejects_each_missing_product(
    path_width: int,
    missing_product: tuple[int, int],
) -> None:
    source, weight = correction_plane_operands(path_width)
    source_planes, weight_planes = _split(source), _split(weight)
    mutated = sum(
        source_planes[a].double() @ weight_planes[b].double()
        for a, b in _PRODUCTS
        if (a, b) != missing_product
    ).float()
    expected = (source.double() @ weight.double()).float()
    assert bool((mutated != expected).all())


@pytest.mark.parametrize("path_width", (96, 128))
@pytest.mark.parametrize("operand", ("source", "weight"))
@pytest.mark.parametrize("missing_plane", (0, 1, 2))
def test_correction_plane_fixture_rejects_each_missing_plane(
    path_width: int,
    operand: str,
    missing_plane: int,
) -> None:
    source, weight = correction_plane_operands(path_width)
    source_planes, weight_planes = _split(source), _split(weight)
    mutated = sum(
        source_planes[a].double() @ weight_planes[b].double()
        for a, b in _PRODUCTS
        if (a if operand == "source" else b) != missing_plane
    ).float()
    expected = (source.double() @ weight.double()).float()
    assert bool((mutated != expected).all())
