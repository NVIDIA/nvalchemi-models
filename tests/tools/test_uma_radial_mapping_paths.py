# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

"""Narrow source-path translations for UMA radial MLPs."""

from __future__ import annotations

import pytest

from tools.conversion.uma import _source_name_to_native


@pytest.mark.parametrize(
    ("source", "native"),
    (
        (
            "backbone.edge_degree_embedding.rad_func.net.0.weight",
            "backbone.edge_degree_embedding.rad_func.0.weight",
        ),
        (
            "backbone.blocks.12.edge_wise.so2_conv_1.rad_func.net.4.bias",
            "backbone.blocks.12.edge_wise.so2_conv_1.rad_func.4.bias",
        ),
    ),
)
def test_converter_removes_wrapper_only_for_supported_radial_mlp_paths(
    source: str, native: str
) -> None:
    assert _source_name_to_native(source) == native


@pytest.mark.parametrize(
    "source",
    (
        "backbone.blocks.0.edge_wise.so2_conv_2.rad_func.net.0.weight",
        "aux.backbone.edge_degree_embedding.rad_func.net.0.weight",
    ),
)
def test_converter_does_not_globally_strip_net_from_other_paths(source: str) -> None:
    assert _source_name_to_native(source) == source
