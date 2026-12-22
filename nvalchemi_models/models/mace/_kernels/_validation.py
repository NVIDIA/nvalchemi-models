# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Host-only flattened-address ABI checks shared by MACE CuTe launchers."""

from __future__ import annotations

from typing import TYPE_CHECKING

from nvalchemi_models._kernels.fastf32.validation import validate_flattened_address_range

if TYPE_CHECKING:
    from .reciprocal_pairs.pair_vjp.specs import UniformPathSpec
    from .tensor_product.specs import EdgeOwnedVJPSpec, InteractionForwardSpec


def _validate_mace_address_ranges(
    *,
    spec: InteractionForwardSpec | EdgeOwnedVJPSpec | UniformPathSpec,
    node_count: int,
    pair_count: int,
    edge_count: int,
    pair_features: bool = False,
    row_pointer_count: int | None = None,
    output_pair_count: int | None = None,
) -> None:
    """Bound every canonical matrix and topology extent without reading tensors.

    Shape, dtype, device, and topology-layout validation remain the launcher's
    responsibility. Widths come from its canonical descriptor; optional CSR
    boundaries and padded dWeight rows have their own ABI extents.
    """
    for rows, width, name in (
        (node_count, spec.node_width, "node features"),
        (node_count, spec.output_width, "node outputs"),
        (pair_count, spec.weight_width, "pair weights"),
        (
            pair_count if pair_features else edge_count,
            spec.edge_width,
            "pair features" if pair_features else "directed edge features",
        ),
        (edge_count, 1, "directed edges"),
    ):
        validate_flattened_address_range(rows=rows, width=width, name=name)
    if row_pointer_count is not None:
        validate_flattened_address_range(rows=row_pointer_count, width=1, name="row pointers")
    if output_pair_count is not None:
        validate_flattened_address_range(
            rows=output_pair_count, width=spec.weight_width, name="pair weight outputs"
        )
