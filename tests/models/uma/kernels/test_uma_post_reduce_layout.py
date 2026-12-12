# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU-only checks for canonical UMA post-reduce descriptors."""

from __future__ import annotations

import importlib
from itertools import pairwise

import pytest
import torch

from nvalchemi_models.models.uma._kernels.common.post_reduce_backward_tiled import (
    _gate_source_rows,
    _make_backward_tile_specs,
    _raw_location,
)
from nvalchemi_models.models.uma._kernels.common.post_reduce_forward import (
    _bias_blocks,
)
from nvalchemi_models.models.uma._kernels.common.post_reduce_forward_tiled import (
    _make_forward_tile_specs,
)
from nvalchemi_models.models.uma._kernels.post_reduce import (
    _fake_post_reduce_boundary,
    _fake_post_reduce_boundary_backward,
    _post_reduce_autograd_backward,
    _post_reduce_blocks_and_paths,
    prepare_uma_post_reduce_conv2,
)
from nvalchemi_models.models.uma._kernels.post_reduce_layout import (
    PostReduceLayout,
    make_post_reduce_layout,
)
from nvalchemi_models.models.uma._kernels.spec import UMA_M, UMA_S, UMASpec


def _q_path_signature(
    layout: PostReduceLayout,
) -> tuple[tuple[tuple[int, int, tuple[int, ...]], ...], ...]:
    return tuple(
        tuple(
            (
                mapping.matrix_order,
                mapping.matrix_output_block,
                mapping.matrix_input_blocks,
            )
            for mapping in degree.q_mappings
        )
        for degree in layout.degrees
    )


def test_uma_s_layout_preserves_the_production_29_111_abi() -> None:
    layout = make_post_reduce_layout(UMA_S)

    assert layout.physical_path_count == 29
    assert layout.logical_path_count == 111
    assert tuple(degree.logical_offset for degree in layout.degrees) == (0, 3, 36)
    assert tuple(degree.contribution_count for degree in layout.degrees) == (
        3,
        11,
        15,
    )
    assert tuple(degree.source_rows for degree in layout.degrees) == (
        (0, 1, 2),
        (3, 4, 5, 6, 0, 1, 2),
        (7, 8, 3, 4, 5, 6, 0, 1, 2),
    )
    assert _q_path_signature(layout) == (
        ((0, 0, (0, 1, 2)),),
        (
            (1, 2, (0, 1, 2, 3)),
            (0, 1, (0, 1, 2)),
            (1, 0, (0, 1, 2, 3)),
        ),
        (
            (2, 1, (0, 1)),
            (1, 3, (0, 1, 2, 3)),
            (0, 2, (0, 1, 2)),
            (1, 1, (0, 1, 2, 3)),
            (2, 0, (0, 1)),
        ),
    )


def test_uma_m_layout_has_actual_lmax4_mmax2_geometry() -> None:
    layout = make_post_reduce_layout(UMA_M)

    assert UMA_M.reduced_rows == 19
    assert UMA_M.compact_wigner_width == 115
    assert layout.physical_path_count == 125
    assert layout.logical_path_count == 761
    assert tuple(degree.logical_offset for degree in layout.degrees) == (
        0,
        5,
        68,
        233,
        464,
    )
    assert tuple(degree.contribution_count for degree in layout.degrees) == (
        5,
        21,
        33,
        33,
        33,
    )
    assert tuple(degree.output_row_offset for degree in layout.degrees) == (
        0,
        1,
        4,
        9,
        16,
    )
    assert tuple(degree.wigner_offset for degree in layout.degrees) == (
        0,
        1,
        10,
        35,
        70,
    )


@pytest.mark.parametrize("spec", [UMA_S, UMA_M], ids=("uma-s", "uma-m"))
def test_physical_and_logical_paths_are_complete_and_unique(spec: UMASpec) -> None:
    layout = make_post_reduce_layout(spec)

    expected_weight_keys = {
        (order, output_block, input_block)
        for order, row_count in enumerate(spec.m_row_counts)
        for output_block in range(row_count)
        for input_block in range(row_count)
    }
    assert {path.weight_key for path in layout.physical_paths} == expected_weight_keys
    assert tuple(path.index for path in layout.physical_paths) == tuple(
        range(layout.physical_path_count)
    )
    assert tuple(path.index for path in layout.logical_paths) == tuple(
        range(layout.logical_path_count)
    )

    for physical_path in layout.physical_paths:
        logical_run = layout.logical_paths[
            physical_path.logical_offset : physical_path.logical_offset + physical_path.irrep_dim
        ]
        assert (
            tuple(path.physical_path_index for path in logical_run)
            == (physical_path.index,) * physical_path.irrep_dim
        )
        assert tuple(path.output_row for path in logical_run) == (physical_path.output_rows)
        assert tuple(path.wigner_index for path in logical_run) == (physical_path.wigner_indices)
        assert (
            tuple(path.source_row for path in logical_run)
            == (physical_path.source_row,) * physical_path.irrep_dim
        )


def test_uma_m_signed_q_and_source_rows_follow_m_major_layout() -> None:
    layout = make_post_reduce_layout(UMA_M)
    degree_four = layout.degrees[4]

    assert degree_four.source_rows == tuple(range(13, 19)) + tuple(range(5, 13)) + tuple(range(5))
    assert tuple(mapping.signed_order for mapping in degree_four.q_mappings) == (
        -2,
        -1,
        0,
        1,
        2,
    )
    assert tuple(mapping.matrix_output_block for mapping in degree_four.q_mappings) == (
        5,
        7,
        4,
        3,
        2,
    )
    assert tuple(mapping.source_rows for mapping in degree_four.q_mappings) == (
        tuple(range(13, 19)),
        tuple(range(5, 13)),
        tuple(range(5)),
        tuple(range(5, 13)),
        tuple(range(13, 19)),
    )
    assert tuple(mapping.source_indices for mapping in degree_four.q_mappings) == (
        tuple(range(6)),
        tuple(range(6, 14)),
        tuple(range(14, 19)),
        tuple(range(6, 14)),
        tuple(range(6)),
    )
    assert degree_four.bias_q_column == 2


def test_tiles_keep_degree_order_groups_whole_and_cover_the_layout() -> None:
    small = make_post_reduce_layout(UMA_S)
    assert tuple(tile.logical_path_count for tile in small.forward_tiles) == (111,)
    assert tuple(tile.logical_path_count for tile in small.backward_tiles) == (111,)

    medium = make_post_reduce_layout(UMA_M)
    assert tuple(tile.logical_path_count for tile in medium.forward_tiles) == (
        125,
        128,
        112,
        144,
        144,
        108,
    )
    assert tuple(tile.degree_order_pairs for tile in medium.forward_tiles) == (
        ((0, 0), (1, 0), (2, 0), (3, 0), (4, 0)),
        ((1, 1), (2, 1)),
        ((3, 1),),
        ((4, 1),),
        ((2, 2), (3, 2)),
        ((4, 2),),
    )
    assert tuple(tile.logical_path_count for tile in medium.backward_tiles) == (
        125,
        240,
        144,
        252,
    )
    assert tuple(tile.degree_order_pairs for tile in medium.backward_tiles) == (
        ((0, 0), (1, 0), (2, 0), (3, 0), (4, 0)),
        ((1, 1), (2, 1), (3, 1)),
        ((4, 1),),
        ((2, 2), (3, 2), (4, 2)),
    )
    assert max(tile.fp32_shared_bytes for tile in medium.backward_tiles) == (126 * 1024)

    expected_physical = tuple(range(medium.physical_path_count))
    expected_logical = tuple(range(medium.logical_path_count))
    for tiles in (medium.forward_tiles, medium.backward_tiles):
        assert (
            tuple(sorted(index for tile in tiles for index in tile.physical_path_indices))
            == expected_physical
        )
        assert (
            tuple(sorted(offset for tile in tiles for offset in tile.logical_offsets))
            == expected_logical
        )


def test_medium_forward_tiles_bound_registers_and_cover_every_output() -> None:
    layout = make_post_reduce_layout(UMA_M)
    tiles = _make_forward_tile_specs(layout)

    assert tuple(len(tile.aggregate_offsets) for tile in tiles) == (
        125,
        128,
        112,
        144,
        144,
        108,
    )
    assert tuple(tile.accumulator_count for tile in tiles) == (
        150,
        128,
        112,
        144,
        144,
        108,
    )
    assert tuple(len(tile.source_rows) for tile in tiles) == (5, 8, 8, 8, 6, 6)
    assert tuple(tile.writes_bias for tile in tiles) == (
        True,
        False,
        False,
        False,
        False,
        False,
    )
    assert tuple(sorted(offset for tile in tiles for offset in tile.aggregate_offsets)) == tuple(
        range(layout.logical_path_count)
    )
    assert all(
        len(q_spec.source_indices) == len(q_spec.accumulator_starts)
        for tile in tiles
        for q_spec in tile.q_specs
    )


def test_reduced_bias_blocks_follow_full_l_major_rows() -> None:
    assert _bias_blocks(UMA_S) == (0, 1, 1, 1, 2, 2, 2, 2, 2)
    assert _bias_blocks(UMA_M) == (
        0,
        1,
        1,
        1,
        2,
        2,
        2,
        2,
        2,
        3,
        3,
        3,
        3,
        3,
        3,
        3,
        4,
        4,
        4,
        4,
        4,
        4,
        4,
        4,
        4,
    )


@pytest.mark.parametrize("spec", [UMA_S, UMA_M], ids=("uma-s", "uma-m"))
def test_generated_forward_tiles_preserve_per_output_edge_order(
    spec: UMASpec,
) -> None:
    layout = make_post_reduce_layout(spec)
    tiles = _make_forward_tile_specs(layout)
    generator = torch.Generator().manual_seed(20260902)
    channels = 3
    row_ptr = (0, 3, 3, 7)
    edges = row_ptr[-1]
    source = torch.randn(
        (edges, spec.reduced_rows, channels),
        generator=generator,
        dtype=torch.float32,
    )
    wigner = torch.randn(
        (edges, spec.compact_wigner_width),
        generator=generator,
        dtype=torch.float32,
    )
    actual = torch.empty((3, layout.logical_path_count, channels))
    actual_bias = torch.empty((3, spec.full_rows))

    for node, (edge_begin, edge_end) in enumerate(pairwise(row_ptr)):
        for tile in tiles:
            accumulators = torch.zeros((tile.accumulator_count, channels))
            for edge in range(edge_begin, edge_end):
                source_values = source[edge, list(tile.source_rows)]
                for q_spec in tile.q_specs:
                    for output_row in range(q_spec.output_rows):
                        wigner_value = wigner[
                            edge,
                            q_spec.wigner_start
                            + output_row * q_spec.retained_rows
                            + q_spec.q_column,
                        ]
                        if q_spec.writes_bias:
                            accumulators[
                                tile.bias_accumulator_start + q_spec.output_start + output_row
                            ] += wigner_value
                        for source_index, accumulator_start in zip(
                            q_spec.source_indices,
                            q_spec.accumulator_starts,
                            strict=True,
                        ):
                            accumulators[accumulator_start + output_row] += (
                                wigner_value * source_values[source_index]
                            )
            actual[node, list(tile.aggregate_offsets)] = accumulators[: len(tile.aggregate_offsets)]
            if tile.writes_bias:
                bias_begin = tile.bias_accumulator_start
                actual_bias[node] = accumulators[
                    bias_begin : bias_begin + spec.full_rows,
                    0,
                ]

    expected = torch.zeros_like(actual)
    expected_bias = torch.zeros_like(actual_bias)
    for node, (edge_begin, edge_end) in enumerate(pairwise(row_ptr)):
        for logical_path in layout.logical_paths:
            for edge in range(edge_begin, edge_end):
                expected[node, logical_path.index] += (
                    wigner[edge, logical_path.wigner_index] * source[edge, logical_path.source_row]
                )
        for degree in layout.degrees:
            for degree_output_row in range(degree.output_rows):
                output_row = degree.output_row_offset + degree_output_row
                wigner_index = (
                    degree.wigner_offset
                    + degree_output_row * degree.retained_rows
                    + degree.bias_q_column
                )
                for edge in range(edge_begin, edge_end):
                    expected_bias[node, output_row] += wigner[edge, wigner_index]

    # Exact equality verifies that tiling changes ownership, not the sequence
    # of floating-point updates seen by any aggregate or bias output.
    assert torch.equal(actual, expected)
    assert torch.equal(actual_bias, expected_bias)


def test_tile_cap_cannot_split_a_signed_degree_order_group() -> None:
    with pytest.raises(ValueError, match="needs 144 logical paths"):
        make_post_reduce_layout(UMA_M, forward_logical_tile_cap=143)


def test_medium_grouped_plan_paths_consume_the_canonical_layout() -> None:
    layout = make_post_reduce_layout(UMA_M)
    matrices = tuple(
        torch.arange(width * width, dtype=torch.float32).view(width, width)
        for width in UMA_M.conv2_input_widths
    )
    blocks, paths = _post_reduce_blocks_and_paths(matrices, layout)

    assert len(blocks) == layout.physical_path_count == 125
    assert sum(path.repeat_count for path in paths) == layout.logical_path_count == 761
    assert all(tuple(block.shape) == (128, 128) for block in blocks)
    for block, grouped_path, physical_path in zip(
        blocks,
        paths,
        layout.physical_paths,
        strict=True,
    ):
        assert (
            block[0, 0]
            == matrices[physical_path.matrix_order][
                physical_path.matrix_input_block * 128,
                physical_path.matrix_output_block * 128,
            ]
        )
        assert grouped_path.input_offset == physical_path.logical_offset * 128
        assert grouped_path.output_offset == physical_path.output_row_offset * 128
        assert grouped_path.repeat_count == physical_path.irrep_dim


def test_custom_op_fake_shapes_are_selected_from_registered_spec() -> None:
    import inspect

    edges, nodes = 7, 5
    ignored = torch.empty(0)
    m0 = torch.empty((edges, UMA_M.conv1_input_widths[0]))
    wigner = torch.empty((edges, UMA_M.compact_wigner_width))
    target_row_ptr = torch.empty((nodes + 1,), dtype=torch.long)

    def arguments(function):
        values = {}
        for name, parameter in inspect.signature(function).parameters.items():
            if name == "spec_key":
                values[name] = UMA_M.key
            elif name in ("guard_tensors", "guard_sentinels"):
                values[name] = []
            elif "scheduler_policy" in name:
                values[name] = "balanced"
            elif parameter.annotation in ("int", int):
                values[name] = 1
            else:
                values[name] = ignored
        values.update(wigner=wigner, target_row_ptr=target_row_ptr)
        return values

    kwargs = arguments(_fake_post_reduce_boundary)
    kwargs["m0"] = m0
    node, activated, auxiliary = _fake_post_reduce_boundary(**kwargs)
    assert node.shape == (nodes, UMA_M.full_rows, UMA_M.sphere_channels)
    assert activated.shape == (edges, UMA_M.conv1_activated_width)
    assert auxiliary.shape == (edges, UMA_M.conv1_auxiliary_width)

    kwargs = arguments(_fake_post_reduce_boundary_backward)
    kwargs.update(grad_node=node, activated=activated, auxiliary=auxiliary)
    dm0, dm1, dm2, grad_wigner = _fake_post_reduce_boundary_backward(**kwargs)
    assert tuple(tensor.shape for tensor in (dm0, dm1, dm2)) == tuple(
        (edges, width) for width in UMA_M.conv1_input_widths
    )
    assert grad_wigner.shape == wigner.shape


def test_custom_op_backward_matches_the_forward_schema_arity() -> None:
    import inspect

    class Context:
        guard_count = 2

    gradients = _post_reduce_autograd_backward(Context(), None, None, None)
    parameters = inspect.signature(_fake_post_reduce_boundary).parameters
    assert len(gradients) == len(parameters)
    by_name = dict(zip(parameters, gradients, strict=True))
    assert by_name["guard_tensors"] == [None, None]
    assert by_name["guard_sentinels"] == [None, None]
    for name in ("native_forward", "native_backward_big", "native_backward_small", "row_scale"):
        assert by_name[name] is None


def test_medium_backward_tiles_reuse_raw_outputs_without_atomics() -> None:
    layout = make_post_reduce_layout(UMA_M)
    tiles = _make_backward_tile_specs(layout)

    assert tuple(len(tile.aggregate_offsets) for tile in tiles) == (
        125,
        240,
        144,
        252,
    )
    assert tuple(len(tile.source_rows) for tile in tiles) == (5, 8, 8, 6)
    assert tuple(tile.loads_existing for tile in tiles) == (
        (False,) * 5,
        (False,) * 8,
        (True,) * 8,
        (False,) * 6,
    )
    assert tuple(sorted(offset for tile in tiles for offset in tile.aggregate_offsets)) == tuple(
        range(layout.logical_path_count)
    )
    assert tuple(
        sorted((q_spec.degree, q_spec.q_column) for tile in tiles for q_spec in tile.q_specs)
    ) == tuple(
        sorted(
            (degree.degree, mapping.q_column)
            for degree in layout.degrees
            for mapping in degree.q_mappings
        )
    )


def test_experimental_backward_declares_shared_launch_dependencies() -> None:
    production = importlib.import_module(
        "nvalchemi_models.models.uma._kernels.common.post_reduce_backward"
    )
    experimental = importlib.import_module(
        "nvalchemi_models.models.uma._kernels.common.post_reduce_backward_tiled"
    )
    for name in ("_CTA_THREADS", "_VECTOR_CHANNELS", "_WARPS", "_WARP_THREADS"):
        assert getattr(experimental, name) == getattr(
            production,
            name,
        )


def test_medium_backward_raw_and_gate_ownership_matches_conv1() -> None:
    assert tuple(_raw_location(UMA_M, row) for row in range(UMA_M.reduced_rows)) == (
        *((0, 4 + row) for row in range(5)),
        *((1, row) for row in range(8)),
        *((2, row) for row in range(6)),
    )
    assert _gate_source_rows(UMA_M) == (
        (1, 5, 9),
        (2, 6, 10, 13, 16),
        (3, 7, 11, 14, 17),
        (4, 8, 12, 15, 18),
    )


def test_generated_medium_backward_matches_canonical_adjoint_order() -> None:
    spec = UMA_M
    layout = make_post_reduce_layout(spec)
    tiles = _make_backward_tile_specs(layout)
    generator = torch.Generator().manual_seed(20260903)
    channels = 3
    row_ptr = (0, 3, 3, 7)
    nodes = len(row_ptr) - 1
    edges = row_ptr[-1]
    grad_aggregates = torch.randn(
        (nodes, layout.logical_path_count, channels),
        generator=generator,
        dtype=torch.float32,
    )
    grad_node = torch.randn(
        (nodes, spec.full_rows, channels),
        generator=generator,
        dtype=torch.float32,
    )
    source = torch.randn(
        (edges, spec.reduced_rows, channels),
        generator=generator,
        dtype=torch.float32,
    )
    bias = torch.randn(
        (spec.lmax + 1, channels),
        generator=generator,
        dtype=torch.float32,
    )
    wigner = torch.randn(
        (edges, spec.compact_wigner_width),
        generator=generator,
        dtype=torch.float32,
    )

    actual_source = torch.empty_like(source)
    actual_wigner = torch.empty_like(wigner)
    for node, (edge_begin, edge_end) in enumerate(pairwise(row_ptr)):
        for tile in tiles:
            for edge in range(edge_begin, edge_end):
                grad_sources = torch.zeros((len(tile.source_rows), channels))
                for local_source, load_existing in enumerate(tile.loads_existing):
                    if load_existing:
                        grad_sources[local_source] = actual_source[
                            edge, tile.source_rows[local_source]
                        ]
                for q_spec in tile.q_specs:
                    partials = torch.zeros((q_spec.output_rows,))
                    for source_index, aggregate_start in zip(
                        q_spec.source_indices,
                        q_spec.aggregate_starts,
                        strict=True,
                    ):
                        source_value = source[edge, tile.source_rows[source_index]]
                        for output_row in range(q_spec.output_rows):
                            grad_aggregate = grad_aggregates[
                                node,
                                tile.aggregate_offsets[aggregate_start + output_row],
                            ]
                            wigner_value = wigner[
                                edge,
                                q_spec.wigner_start
                                + output_row * q_spec.retained_rows
                                + q_spec.q_column,
                            ]
                            grad_sources[source_index] += wigner_value * grad_aggregate
                            partials[output_row] += torch.dot(
                                grad_aggregate,
                                source_value,
                            )
                    if q_spec.writes_bias:
                        for output_row in range(q_spec.output_rows):
                            partials[output_row] += torch.dot(
                                grad_node[
                                    node,
                                    q_spec.output_start + output_row,
                                ],
                                bias[q_spec.degree],
                            )
                    for output_row in range(q_spec.output_rows):
                        actual_wigner[
                            edge,
                            q_spec.wigner_start
                            + output_row * q_spec.retained_rows
                            + q_spec.q_column,
                        ] = partials[output_row]
                actual_source[edge, list(tile.source_rows)] = grad_sources

    expected_source = torch.zeros_like(source)
    expected_wigner = torch.zeros_like(wigner)
    for node, (edge_begin, edge_end) in enumerate(pairwise(row_ptr)):
        for edge in range(edge_begin, edge_end):
            for logical_path in layout.logical_paths:
                grad_aggregate = grad_aggregates[node, logical_path.index]
                expected_source[edge, logical_path.source_row] += (
                    wigner[edge, logical_path.wigner_index] * grad_aggregate
                )
                expected_wigner[edge, logical_path.wigner_index] += torch.dot(
                    grad_aggregate,
                    source[edge, logical_path.source_row],
                )
            for degree in layout.degrees:
                for degree_output_row in range(degree.output_rows):
                    expected_wigner[
                        edge,
                        degree.wigner_offset
                        + degree_output_row * degree.retained_rows
                        + degree.bias_q_column,
                    ] += torch.dot(
                        grad_node[
                            node,
                            degree.output_row_offset + degree_output_row,
                        ],
                        bias[degree.degree],
                    )

    assert torch.equal(actual_source, expected_source)
    assert torch.equal(actual_wigner, expected_wigner)


def test_generic_post_reduce_api_rejects_non_spec_before_gpu_preparation() -> None:
    with pytest.raises(TypeError, match="spec must be a UMASpec"):
        prepare_uma_post_reduce_conv2((), torch.empty(0), spec="uma-m")
