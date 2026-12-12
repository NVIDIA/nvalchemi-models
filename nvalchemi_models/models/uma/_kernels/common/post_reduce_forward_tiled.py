# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Descriptor-tiled target aggregation used by the UMA-M production path.

UMA-S keeps its measured one-CTA production visitor. This module contains only
the register-bounded tiled forward path used by larger registered geometries.
"""

from __future__ import annotations

from dataclasses import dataclass

from nvalchemi_models.models.uma._kernels.post_reduce_layout import PostReduceLayout


@dataclass(frozen=True, slots=True)
class _TileQSpec:
    """One q column's updates into a tile-local register arena."""

    output_rows: int
    output_start: int
    wigner_start: int
    retained_rows: int
    q_column: int
    source_indices: tuple[int, ...]
    accumulator_starts: tuple[int, ...]
    writes_bias: bool


@dataclass(frozen=True, slots=True)
class _ForwardTileSpec:
    """Generated register and output mapping for one descriptor tile."""

    index: int
    source_rows: tuple[int, ...]
    aggregate_offsets: tuple[int, ...]
    q_specs: tuple[_TileQSpec, ...]
    bias_accumulator_start: int
    accumulator_count: int

    @property
    def writes_bias(self) -> bool:
        return self.bias_accumulator_start >= 0


def _make_forward_tile_specs(
    layout: PostReduceLayout,
) -> tuple[_ForwardTileSpec, ...]:
    """Generate tile-local indices while retaining canonical global offsets."""
    physical_by_index = {path.index: path for path in layout.physical_paths}
    tile_specs: list[_ForwardTileSpec] = []
    for tile in layout.forward_tiles:
        source_index = {row: index for index, row in enumerate(tile.source_rows)}
        local_logical_index = {offset: index for index, offset in enumerate(tile.logical_offsets)}
        q_specs: list[_TileQSpec] = []
        writes_bias = False
        for degree, order in tile.degree_order_pairs:
            degree_layout = layout.degrees[degree]
            for mapping in degree_layout.q_mappings:
                if mapping.matrix_order != order:
                    continue
                physical_paths = tuple(
                    physical_by_index[index] for index in mapping.physical_path_indices
                )
                q_specs.append(
                    _TileQSpec(
                        output_rows=degree_layout.output_rows,
                        output_start=degree_layout.output_row_offset,
                        wigner_start=degree_layout.wigner_offset,
                        retained_rows=degree_layout.retained_rows,
                        q_column=mapping.q_column,
                        source_indices=tuple(source_index[row] for row in mapping.source_rows),
                        accumulator_starts=tuple(
                            local_logical_index[path.logical_offset] for path in physical_paths
                        ),
                        writes_bias=mapping.signed_order == 0,
                    )
                )
                writes_bias |= mapping.signed_order == 0

        bias_start = tile.logical_path_count if writes_bias else -1
        accumulator_count = tile.logical_path_count
        if writes_bias:
            accumulator_count += layout.spec.full_rows
        tile_specs.append(
            _ForwardTileSpec(
                index=tile.index,
                source_rows=tile.source_rows,
                aggregate_offsets=tile.logical_offsets,
                q_specs=tuple(q_specs),
                bias_accumulator_start=bias_start,
                accumulator_count=accumulator_count,
            )
        )
    return tuple(tile_specs)


try:
    import cutlass
    import cutlass.cute as cute
    from cuda.bindings.driver import CUstream
except Exception as exc:  # pragma: no cover - optional GPU dependency
    CUTE_AVAILABLE = False
    _IMPORT_ERROR: Exception | None = exc
else:
    CUTE_AVAILABLE = True
    _IMPORT_ERROR = None

    class _TiledTargetAggregator:
        """Generated one-launch target visitor for a tiled post-reduce layout."""

        def __init__(self, layout: PostReduceLayout) -> None:
            self.channels = layout.spec.hidden_channels
            self.full_rows = layout.spec.full_rows
            self.tile_specs = _make_forward_tile_specs(layout)
            self.tile_count = len(self.tile_specs)
            self.max_accumulators = max(tile.accumulator_count for tile in self.tile_specs)
            self.max_source_rows = max(len(tile.source_rows) for tile in self.tile_specs)

        @cute.jit
        def __call__(
            self,
            mSource: cute.Tensor,
            mWigner: cute.Tensor,
            mTargetRowPtr: cute.Tensor,
            mAggregates: cute.Tensor,
            mBiasScales: cute.Tensor,
            stream: CUstream,
        ) -> None:
            self.kernel(
                mSource,
                mWigner,
                mTargetRowPtr,
                mAggregates,
                mBiasScales,
            ).launch(
                grid=[mTargetRowPtr.shape[0] - 1, self.tile_count, 1],
                block=[self.channels, 1, 1],
                stream=stream,
            )

        @cute.kernel
        def kernel(
            self,
            mSource: cute.Tensor,
            mWigner: cute.Tensor,
            mTargetRowPtr: cute.Tensor,
            mAggregates: cute.Tensor,
            mBiasScales: cute.Tensor,
        ) -> None:
            node, tile_index, _ = cute.arch.block_idx()
            channel, _, _ = cute.arch.thread_idx()

            # All branches share one bounded register arena. Descriptor tiles
            # keep the medium model below the per-thread register limit.
            accumulators = cute.make_rmem_tensor(
                (self.max_accumulators,),
                cutlass.Float32,
            )
            source_values = cute.make_rmem_tensor(
                (self.max_source_rows,),
                cutlass.Float32,
            )
            accumulators.fill(0.0)

            edge_begin = mTargetRowPtr[(node,)].to(cutlass.Int32)
            edge_end = mTargetRowPtr[(node + 1,)].to(cutlass.Int32)
            for tile_slot in cutlass.range_constexpr(self.tile_count):
                # The constexpr slot specializes the table; grid.y chooses
                # exactly one disjoint output tile at runtime.
                if tile_index == tile_slot:
                    tile = self.tile_specs[tile_slot]
                    for edge_offset in cutlass.range(
                        edge_end - edge_begin,
                        unroll=1,
                    ):
                        edge = edge_begin + edge_offset
                        for source_index in cutlass.range_constexpr(len(tile.source_rows)):
                            source_row = tile.source_rows[source_index]
                            source_values[source_index] = mSource[
                                (edge, source_row * self.channels + channel)
                            ]

                        # Each accumulator sees edges in CSR order exactly as
                        # the untiled visitor; tiles only partition outputs.
                        for q_index in cutlass.range_constexpr(len(tile.q_specs)):
                            q_spec = tile.q_specs[q_index]
                            for output_row in cutlass.range_constexpr(q_spec.output_rows):
                                wigner_value = mWigner[
                                    (
                                        edge,
                                        q_spec.wigner_start
                                        + output_row * q_spec.retained_rows
                                        + q_spec.q_column,
                                    )
                                ]
                                if cutlass.const_expr(q_spec.writes_bias):
                                    bias_accumulator = (
                                        tile.bias_accumulator_start
                                        + q_spec.output_start
                                        + output_row
                                    )
                                    accumulators[bias_accumulator] += wigner_value
                                for path_index in cutlass.range_constexpr(
                                    len(q_spec.source_indices)
                                ):
                                    accumulator = q_spec.accumulator_starts[path_index] + output_row
                                    source_index = q_spec.source_indices[path_index]
                                    accumulators[accumulator] += (
                                        wigner_value * source_values[source_index]
                                    )

                    for local_offset in cutlass.range_constexpr(len(tile.aggregate_offsets)):
                        aggregate_offset = tile.aggregate_offsets[local_offset]
                        mAggregates[(node, aggregate_offset * self.channels + channel)] = (
                            accumulators[local_offset]
                        )

                    if cutlass.const_expr(tile.writes_bias):  # noqa: SIM102
                        # Keep the constexpr and runtime CuTe predicates separate.
                        if channel == 0:
                            for output_row in cutlass.range_constexpr(self.full_rows):
                                mBiasScales[(node, output_row)] = accumulators[
                                    tile.bias_accumulator_start + output_row
                                ]
