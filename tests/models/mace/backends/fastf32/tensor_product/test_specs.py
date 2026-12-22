# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Host-side contracts for canonical production MACE tensor products."""

from __future__ import annotations

import pytest

from nvalchemi_models.models.mace._kernels.tensor_product.specs import (
    CHANNELS,
    CHANNELS_PER_LANE,
    FORWARD_THREADS,
    INTERACTION0_FORWARD_SPEC,
    INTERACTION0_VJP_SPEC,
    INTERACTION1_FORWARD_SPEC,
    INTERACTION1_VJP_SPEC,
    THREADS,
    derive_interaction_forward_spec,
    derive_interaction_vjp_spec,
    forward_spec_for_descriptor,
    forward_spec_for_layer,
    vjp_spec_for_descriptor,
    vjp_spec_for_layer,
)


def test_locked_specs_are_materialized_once() -> None:
    """The hot paths must reuse immutable algebra for both interactions."""
    assert forward_spec_for_layer(0) is INTERACTION0_FORWARD_SPEC
    assert vjp_spec_for_layer(0) is INTERACTION0_VJP_SPEC
    assert forward_spec_for_layer(1) is INTERACTION1_FORWARD_SPEC
    assert vjp_spec_for_layer(1) is INTERACTION1_VJP_SPEC
    assert derive_interaction_forward_spec(0) is INTERACTION0_FORWARD_SPEC
    assert derive_interaction_vjp_spec(0) is INTERACTION0_VJP_SPEC
    assert derive_interaction_forward_spec(1) is INTERACTION1_FORWARD_SPEC
    assert derive_interaction_vjp_spec(1) is INTERACTION1_VJP_SPEC
    assert forward_spec_for_descriptor("simple_l3_c128", 128) is INTERACTION0_FORWARD_SPEC
    assert vjp_spec_for_descriptor("simple_l3_c128", 128) is INTERACTION0_VJP_SPEC
    assert forward_spec_for_descriptor("mixed_l3_c128", 128) is INTERACTION1_FORWARD_SPEC
    assert vjp_spec_for_descriptor("mixed_l3_c128", 128) is INTERACTION1_VJP_SPEC


@pytest.mark.parametrize(
    ("descriptor", "channels", "algebra", "groups", "band_count"),
    (
        ("simple_l3_c96", 96, "simple_l3", 3, 1),
        ("simple_l3_c128", 128, "simple_l3", 4, 1),
        ("mixed_l3_c128", 128, "mixed_l3", 4, 2),
    ),
)
def test_descriptor_specs_share_source_and_parameterize_only_the_schedule(
    descriptor: str,
    channels: int,
    algebra: str,
    groups: int,
    band_count: int,
) -> None:
    """Cover the shared C96/C128 source contract without model-name forks."""
    forward = forward_spec_for_descriptor(descriptor, channels)
    backward = vjp_spec_for_descriptor(descriptor, channels)

    assert forward.descriptor == backward.descriptor == descriptor
    assert forward.algebra == backward.algebra == algebra
    assert forward.channels == backward.channels == channels
    assert forward.threads == channels
    assert backward.threads == 32
    assert backward.channel_groups == groups
    assert len(forward.bands) == band_count
    assert forward.paths == backward.paths


def test_two_small_layers_reuse_one_canonical_artifact_identity() -> None:
    """Layer order must not split identical simple-L3 C96 compile identities."""
    first_forward = forward_spec_for_descriptor("simple_l3_c96", 96)
    second_forward = forward_spec_for_descriptor("simple_l3_c96", 96)
    first_backward = vjp_spec_for_descriptor("simple_l3_c96", 96)
    second_backward = vjp_spec_for_descriptor("simple_l3_c96", 96)

    assert first_forward is second_forward
    assert first_backward is second_backward


@pytest.mark.parametrize(
    ("layer", "segments", "path_count", "forward_products", "bands"),
    (
        (0, (4, 1, 16, 16), 16, 4, ((0, 16, 0, 4, 16, 4),)),
        (
            1,
            (10, 4, 16, 40),
            86,
            22,
            ((0, 21, 0, 7, 37, 15), (21, 40, 7, 10, 49, 7)),
        ),
    ),
    ids=("interaction0", "interaction1"),
)
def test_forward_and_vjp_specs_match_the_locked_mpa_algebra(
    layer: int,
    segments: tuple[int, int, int, int],
    path_count: int,
    forward_products: int,
    bands: tuple[tuple[int, int, int, int, int, int], ...],
) -> None:
    """Keep forward and backward on exactly the same layer descriptor."""
    forward = forward_spec_for_layer(layer)
    backward = vjp_spec_for_layer(layer)
    weight_segments, node_segments, edge_segments, output_segments = segments

    assert forward.layer == backward.layer == layer
    assert forward.descriptor == backward.descriptor
    assert forward.channels == backward.channels == CHANNELS == 128
    assert THREADS == 32
    assert CHANNELS_PER_LANE == 4
    assert FORWARD_THREADS == 128
    assert (
        forward.weight_segments,
        forward.node_segments,
        forward.edge_segments,
        forward.output_segments,
    ) == segments
    assert (
        backward.weight_segments,
        backward.node_segments,
        backward.edge_segments,
        backward.output_segments,
    ) == segments
    assert forward.paths == backward.paths
    assert forward.path_count == backward.path_count == path_count
    assert forward.product_count == forward_products
    assert backward.product_count == output_segments
    assert len(backward.weight_runs) == weight_segments
    assert {run.weight for run in backward.weight_runs} == set(range(weight_segments))
    assert (forward.weight_width, backward.weight_width) == (weight_segments * CHANNELS,) * 2
    assert (forward.node_width, backward.node_width) == (node_segments * CHANNELS,) * 2
    assert (forward.edge_width, backward.edge_width) == (edge_segments,) * 2
    assert (forward.output_width, backward.output_width) == (output_segments * CHANNELS,) * 2
    assert (
        tuple(
            (
                band.output_start,
                band.output_stop,
                band.weight_start,
                band.weight_stop,
                band.path_count,
                band.product_count,
            )
            for band in forward.bands
        )
        == bands
    )


@pytest.mark.parametrize("layer", (-1, 2, True, 0.0))
def test_public_spec_lookup_rejects_every_non_interaction_layer(layer: object) -> None:
    """Fail closed instead of silently applying MPA algebra to another layer."""
    with pytest.raises(ValueError, match="layer must be 0 or 1"):
        forward_spec_for_layer(layer)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="layer must be 0 or 1"):
        vjp_spec_for_layer(layer)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("descriptor", "channels"),
    (("simple_l3_c96", 128), ("simple_l3_c128", 96), ("unknown", 96)),
)
def test_descriptor_lookup_fails_closed(descriptor: str, channels: int) -> None:
    """Never infer an algebra from a channel width or model layer ordinal."""
    with pytest.raises(ValueError):
        forward_spec_for_descriptor(descriptor, channels)
    with pytest.raises(ValueError):
        vjp_spec_for_descriptor(descriptor, channels)
