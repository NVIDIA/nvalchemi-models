# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Descriptor-tiled post-reduce backward used by the UMA-M production path.

UMA-M uses this matched backward with descriptor-tiled scratch and reduction.
UMA-S retains its specialized one-CTA implementation in post_reduce_backward.
"""

from __future__ import annotations

from dataclasses import dataclass

from nvalchemi_models.models.uma._kernels.common.post_reduce_backward import (
    _CTA_THREADS,
    _VECTOR_CHANNELS,
    _WARP_THREADS,
    _WARPS,
    CUTE_AVAILABLE,
)
from nvalchemi_models.models.uma._kernels.post_reduce_layout import PostReduceLayout
from nvalchemi_models.models.uma._kernels.spec import UMASpec


@dataclass(frozen=True, slots=True)
class _BackwardQSpec:
    """One compact-Wigner column and its tile-local adjoint paths."""

    degree: int
    output_rows: int
    output_start: int
    wigner_start: int
    retained_rows: int
    q_column: int
    source_indices: tuple[int, ...]
    aggregate_starts: tuple[int, ...]
    writes_bias: bool


@dataclass(frozen=True, slots=True)
class _BackwardTileSpec:
    """Generated shared-memory and source-scratch mapping for one tile."""

    index: int
    source_rows: tuple[int, ...]
    aggregate_offsets: tuple[int, ...]
    q_specs: tuple[_BackwardQSpec, ...]
    loads_existing: tuple[bool, ...]
    raw_buffers: tuple[int, ...]
    raw_rows: tuple[int, ...]


def _raw_location(spec: UMASpec, source_row: int) -> tuple[int, int]:
    """Map one M-major activated row to its Conv1 raw value slot."""
    if source_row < spec.m_row_counts[0]:
        return 0, spec.lmax + source_row
    for order in range(1, spec.mmax + 1):
        begin = spec.m_row_offsets[order]
        end = begin + spec.m_row_counts[order]
        if begin <= source_row < end:
            return order, source_row - begin
    raise ValueError(f"source row {source_row} is outside the reduced M-major layout")


def _make_backward_tile_specs(
    layout: PostReduceLayout,
) -> tuple[_BackwardTileSpec, ...]:
    """Project canonical paths into shared-memory tiles and raw scratch slots."""
    physical_by_index = {path.index: path for path in layout.physical_paths}
    previously_written: set[int] = set()
    tile_specs: list[_BackwardTileSpec] = []
    for tile in layout.backward_tiles:
        source_index = {row: index for index, row in enumerate(tile.source_rows)}
        local_logical_index = {offset: index for index, offset in enumerate(tile.logical_offsets)}
        q_specs: list[_BackwardQSpec] = []
        for degree, order in tile.degree_order_pairs:
            degree_layout = layout.degrees[degree]
            for mapping in degree_layout.q_mappings:
                if mapping.matrix_order != order:
                    continue
                physical_paths = tuple(
                    physical_by_index[index] for index in mapping.physical_path_indices
                )
                q_specs.append(
                    _BackwardQSpec(
                        degree=degree,
                        output_rows=degree_layout.output_rows,
                        output_start=degree_layout.output_row_offset,
                        wigner_start=degree_layout.wigner_offset,
                        retained_rows=degree_layout.retained_rows,
                        q_column=mapping.q_column,
                        source_indices=tuple(source_index[row] for row in mapping.source_rows),
                        aggregate_starts=tuple(
                            local_logical_index[path.logical_offset] for path in physical_paths
                        ),
                        writes_bias=mapping.signed_order == 0,
                    )
                )

        locations = tuple(_raw_location(layout.spec, row) for row in tile.source_rows)
        tile_specs.append(
            _BackwardTileSpec(
                index=tile.index,
                source_rows=tile.source_rows,
                aggregate_offsets=tile.logical_offsets,
                q_specs=tuple(q_specs),
                loads_existing=tuple(row in previously_written for row in tile.source_rows),
                raw_buffers=tuple(buffer for buffer, _row in locations),
                raw_rows=tuple(row for _buffer, row in locations),
            )
        )
        previously_written.update(tile.source_rows)

    if previously_written != set(range(layout.spec.reduced_rows)):
        raise RuntimeError("backward tiles must cover every activated source row")
    return tuple(tile_specs)


def _gate_source_rows(spec: UMASpec) -> tuple[tuple[int, ...], ...]:
    """List non-scalar M-major source rows owned by each sigmoid gate."""
    return tuple(
        tuple(
            source_row
            for source_row, gate in enumerate(spec.conv1_gate_index, start=1)
            if gate == gate_index
        )
        for gate_index in range(spec.lmax)
    )


if CUTE_AVAILABLE:
    import cutlass
    import cutlass.cute as cute
    import cutlass.memory
    from cuda.bindings.driver import CUstream

    from nvalchemi_models.models.uma._kernels.common.post_reduce_backward import (
        _load_row_128,
        _make_vector_copy,
        _store_row_128,
    )

    class _TiledPostReduceTargetGateBackward:
        """Sequential shared tiles with raw outputs serving as dSource scratch."""

        def __init__(self, layout: PostReduceLayout) -> None:
            spec = layout.spec
            if spec.mmax != 2:
                raise ValueError("the fused Conv1 adjoint requires exactly mmax=2")
            self.channels = spec.hidden_channels
            self.full_rows = spec.full_rows
            self.reduced_rows = spec.reduced_rows
            self.auxiliary_rows = spec.lmax + 1
            self.raw_rows = tuple(
                width // spec.hidden_channels for width in spec.conv1_raw_output_widths
            )
            self.bias_rows = spec.lmax + 1
            self.tile_specs = _make_backward_tile_specs(layout)
            self.max_logical_paths = max(len(tile.aggregate_offsets) for tile in self.tile_specs)
            self.max_source_rows = max(len(tile.source_rows) for tile in self.tile_specs)
            self.gate_source_rows = _gate_source_rows(spec)
            source_locations = tuple(
                _raw_location(spec, source_row) for source_row in range(spec.reduced_rows)
            )
            self.source_raw_buffers = tuple(buffer for buffer, _row in source_locations)
            self.source_raw_rows = tuple(row for _buffer, row in source_locations)

        @cute.jit
        def __call__(
            self,
            mGradAggregates: cute.Tensor,
            mGradNode: cute.Tensor,
            mSource: cute.Tensor,
            mBias: cute.Tensor,
            mWigner: cute.Tensor,
            mTargetRowPtr: cute.Tensor,
            mAuxiliary: cute.Tensor,
            mRaw0: cute.Tensor,
            mRaw1: cute.Tensor,
            mRaw2: cute.Tensor,
            mGradWigner: cute.Tensor,
            stream: CUstream,
        ) -> None:
            tiled_copy = _make_vector_copy()
            aggregate_layout = cute.make_layout(
                (self.max_logical_paths, self.channels),
                stride=(self.channels, 1),
            )

            @cute.struct
            class SharedStorage:
                grad_aggregates: cute.struct.Align[
                    cute.struct.MemRange[
                        cutlass.Float32,
                        cute.cosize(aggregate_layout),
                    ],
                    16,
                ]

            self.shared_storage = SharedStorage
            self.kernel(
                mGradAggregates,
                mGradNode,
                mSource,
                mBias,
                mWigner,
                mTargetRowPtr,
                mAuxiliary,
                mRaw0,
                mRaw1,
                mRaw2,
                mGradWigner,
                tiled_copy,
                aggregate_layout,
            ).launch(
                grid=[mTargetRowPtr.shape[0] - 1, 1, 1],
                block=[_CTA_THREADS, 1, 1],
                stream=stream,
            )

        @cute.kernel
        def kernel(
            self,
            mGradAggregates: cute.Tensor,
            mGradNode: cute.Tensor,
            mSource: cute.Tensor,
            mBias: cute.Tensor,
            mWigner: cute.Tensor,
            mTargetRowPtr: cute.Tensor,
            mAuxiliary: cute.Tensor,
            mRaw0: cute.Tensor,
            mRaw1: cute.Tensor,
            mRaw2: cute.Tensor,
            mGradWigner: cute.Tensor,
            tiled_copy: cute.TiledCopy,
            aggregate_layout: cute.Layout,
        ) -> None:
            node, _, _ = cute.arch.block_idx()
            thread_idx, _, _ = cute.arch.thread_idx()
            lane_idx = cute.arch.lane_idx()
            warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
            thr_copy = tiled_copy.get_slice(lane_idx)

            allocator = cutlass.memory.SmemAllocator()
            storage = allocator.allocate(self.shared_storage)
            sGradAggregates = storage.grad_aggregates.get_tensor(aggregate_layout)

            grad_node_rows = cute.make_tensor(
                mGradNode.iterator,
                cute.make_layout(
                    (mGradNode.shape[0] * self.full_rows, self.channels),
                    stride=(self.channels, 1),
                ),
            )
            source_rows = cute.make_tensor(
                mSource.iterator,
                cute.make_layout(
                    (mSource.shape[0] * self.reduced_rows, self.channels),
                    stride=(self.channels, 1),
                ),
            )
            auxiliary_rows = cute.make_tensor(
                mAuxiliary.iterator,
                cute.make_layout(
                    (mAuxiliary.shape[0] * self.auxiliary_rows, self.channels),
                    stride=(self.channels, 1),
                ),
            )
            raw0_rows = cute.make_tensor(
                mRaw0.iterator,
                cute.make_layout(
                    (mRaw0.shape[0] * self.raw_rows[0], self.channels),
                    stride=(self.channels, 1),
                ),
            )
            raw1_rows = cute.make_tensor(
                mRaw1.iterator,
                cute.make_layout(
                    (mRaw1.shape[0] * self.raw_rows[1], self.channels),
                    stride=(self.channels, 1),
                ),
            )
            raw2_rows = cute.make_tensor(
                mRaw2.iterator,
                cute.make_layout(
                    (mRaw2.shape[0] * self.raw_rows[2], self.channels),
                    stride=(self.channels, 1),
                ),
            )
            bias_rows = cute.make_tensor(
                mBias.iterator,
                cute.make_layout(
                    (self.bias_rows, self.channels),
                    stride=(self.channels, 1),
                ),
            )

            edge_begin = mTargetRowPtr[(node,)].to(cutlass.Int32)
            edge_end = mTargetRowPtr[(node + 1,)].to(cutlass.Int32)
            edge_batches = cute.ceil_div(edge_end - edge_begin, _WARPS)
            for tile_index in cutlass.range_constexpr(len(self.tile_specs)):
                tile = self.tile_specs[tile_index]
                # Every H entry is loaded exactly once per target node. The
                # CTA barrier makes the tile visible to all edge-owned warps.
                for local_path in cutlass.range_constexpr(len(tile.aggregate_offsets)):
                    aggregate_path = tile.aggregate_offsets[local_path]
                    sGradAggregates[(local_path, thread_idx)] = mGradAggregates[
                        (node, aggregate_path * self.channels + thread_idx)
                    ]
                cute.arch.sync_threads()

                for edge_batch in cutlass.range(edge_batches, unroll=1):
                    edge = edge_begin + edge_batch * _WARPS + warp_idx
                    if edge < edge_end:
                        grad_sources = cute.make_rmem_tensor(
                            (self.max_source_rows, _VECTOR_CHANNELS),
                            cutlass.Float32,
                        )
                        source_base = edge * self.reduced_rows
                        raw_bases = (
                            edge * self.raw_rows[0],
                            edge * self.raw_rows[1],
                            edge * self.raw_rows[2],
                        )

                        for source_index in cutlass.range_constexpr(len(tile.source_rows)):
                            if cutlass.const_expr(tile.loads_existing[source_index]):
                                raw_buffer = tile.raw_buffers[source_index]
                                raw_row = raw_bases[raw_buffer] + tile.raw_rows[source_index]
                                if cutlass.const_expr(raw_buffer == 0):
                                    existing = _load_row_128(
                                        raw0_rows,
                                        raw_row,
                                        thr_copy,
                                        tiled_copy,
                                    )
                                elif cutlass.const_expr(raw_buffer == 1):
                                    existing = _load_row_128(
                                        raw1_rows,
                                        raw_row,
                                        thr_copy,
                                        tiled_copy,
                                    )
                                else:
                                    existing = _load_row_128(
                                        raw2_rows,
                                        raw_row,
                                        thr_copy,
                                        tiled_copy,
                                    )
                                for value in cutlass.range_constexpr(_VECTOR_CHANNELS):
                                    grad_sources[(source_index, value)] = existing[value]
                            else:
                                for value in cutlass.range_constexpr(_VECTOR_CHANNELS):
                                    grad_sources[(source_index, value)] = 0.0

                        grad_node_base = node * self.full_rows
                        for q_index in cutlass.range_constexpr(len(tile.q_specs)):
                            q_spec = tile.q_specs[q_index]
                            partials = cute.make_rmem_tensor(
                                (q_spec.output_rows,),
                                cutlass.Float32,
                            )
                            partials.fill(0.0)

                            for path_index in cutlass.range_constexpr(len(q_spec.source_indices)):
                                source_index = q_spec.source_indices[path_index]
                                source = _load_row_128(
                                    source_rows,
                                    source_base + tile.source_rows[source_index],
                                    thr_copy,
                                    tiled_copy,
                                )
                                aggregate_start = q_spec.aggregate_starts[path_index]
                                for output_row in cutlass.range_constexpr(q_spec.output_rows):
                                    grad_aggregate = _load_row_128(
                                        sGradAggregates,
                                        cutlass.Int32(aggregate_start + output_row),
                                        thr_copy,
                                        tiled_copy,
                                    )
                                    wigner_value = mWigner[
                                        (
                                            edge,
                                            q_spec.wigner_start
                                            + output_row * q_spec.retained_rows
                                            + q_spec.q_column,
                                        )
                                    ]
                                    partial = partials[output_row]
                                    for value in cutlass.range_constexpr(_VECTOR_CHANNELS):
                                        grad_sources[(source_index, value)] += (
                                            wigner_value * grad_aggregate[value]
                                        )
                                        partial += grad_aggregate[value] * source[value]
                                    partials[output_row] = partial

                            if cutlass.const_expr(q_spec.writes_bias):
                                bias = _load_row_128(
                                    bias_rows,
                                    cutlass.Int32(q_spec.degree),
                                    thr_copy,
                                    tiled_copy,
                                )
                                for output_row in cutlass.range_constexpr(q_spec.output_rows):
                                    grad_output = _load_row_128(
                                        grad_node_rows,
                                        grad_node_base + q_spec.output_start + output_row,
                                        thr_copy,
                                        tiled_copy,
                                    )
                                    partial = partials[output_row]
                                    for value in cutlass.range_constexpr(_VECTOR_CHANNELS):
                                        partial += grad_output[value] * bias[value]
                                    partials[output_row] = partial

                            for output_row in cutlass.range_constexpr(q_spec.output_rows):
                                reduced = cute.arch.warp_reduction_sum(
                                    partials[output_row],
                                    threads_in_group=_WARP_THREADS,
                                )
                                if lane_idx == 0:
                                    entry = (
                                        q_spec.wigner_start
                                        + output_row * q_spec.retained_rows
                                        + q_spec.q_column
                                    )
                                    mGradWigner[(edge, entry)] = reduced

                        # Store dSource, not its gated value. A later pass in
                        # this same CTA applies the gate after every tile has
                        # contributed, so raw outputs double as compact scratch.
                        row_fragment = _load_row_128(
                            source_rows,
                            source_base + tile.source_rows[0],
                            thr_copy,
                            tiled_copy,
                        )
                        for source_index in cutlass.range_constexpr(len(tile.source_rows)):
                            for value in cutlass.range_constexpr(_VECTOR_CHANNELS):
                                row_fragment[value] = grad_sources[(source_index, value)]
                            raw_buffer = tile.raw_buffers[source_index]
                            raw_row = raw_bases[raw_buffer] + tile.raw_rows[source_index]
                            if cutlass.const_expr(raw_buffer == 0):
                                _store_row_128(
                                    raw0_rows,
                                    raw_row,
                                    row_fragment,
                                    thr_copy,
                                    tiled_copy,
                                )
                            elif cutlass.const_expr(raw_buffer == 1):
                                _store_row_128(
                                    raw1_rows,
                                    raw_row,
                                    row_fragment,
                                    thr_copy,
                                    tiled_copy,
                                )
                            else:
                                _store_row_128(
                                    raw2_rows,
                                    raw_row,
                                    row_fragment,
                                    thr_copy,
                                    tiled_copy,
                                )
                # No warp may overwrite the shared tile until all edge batches
                # have consumed it and completed their raw-scratch stores.
                cute.arch.sync_threads()

            # Apply the generic Conv1 gate adjoint once the complete dSource is
            # present in raw value slots. Each warp still owns disjoint edges.
            for edge_batch in cutlass.range(edge_batches, unroll=1):
                edge = edge_begin + edge_batch * _WARPS + warp_idx
                if edge < edge_end:
                    source_base = edge * self.reduced_rows
                    auxiliary_base = edge * self.auxiliary_rows
                    raw_bases = (
                        edge * self.raw_rows[0],
                        edge * self.raw_rows[1],
                        edge * self.raw_rows[2],
                    )
                    for gate_index in cutlass.range_constexpr(len(self.gate_source_rows)):
                        gate = _load_row_128(
                            auxiliary_rows,
                            auxiliary_base + gate_index,
                            thr_copy,
                            tiled_copy,
                        )
                        gate_gradient = cute.make_fragment_like(gate)
                        gate_gradient.fill(0.0)
                        gate_sources = self.gate_source_rows[gate_index]
                        for source_index in cutlass.range_constexpr(len(gate_sources)):
                            source_row = gate_sources[source_index]
                            raw_buffer = self.source_raw_buffers[source_row]
                            raw_row = raw_bases[raw_buffer] + self.source_raw_rows[source_row]
                            if cutlass.const_expr(raw_buffer == 0):
                                grad_source = _load_row_128(
                                    raw0_rows,
                                    raw_row,
                                    thr_copy,
                                    tiled_copy,
                                )
                            elif cutlass.const_expr(raw_buffer == 1):
                                grad_source = _load_row_128(
                                    raw1_rows,
                                    raw_row,
                                    thr_copy,
                                    tiled_copy,
                                )
                            else:
                                grad_source = _load_row_128(
                                    raw2_rows,
                                    raw_row,
                                    thr_copy,
                                    tiled_copy,
                                )
                            activated = _load_row_128(
                                source_rows,
                                source_base + source_row,
                                thr_copy,
                                tiled_copy,
                            )
                            for value in cutlass.range_constexpr(_VECTOR_CHANNELS):
                                gate_gradient[value] += grad_source[value] * activated[value]
                                grad_source[value] *= gate[value]
                            if cutlass.const_expr(raw_buffer == 0):
                                _store_row_128(
                                    raw0_rows,
                                    raw_row,
                                    grad_source,
                                    thr_copy,
                                    tiled_copy,
                                )
                            elif cutlass.const_expr(raw_buffer == 1):
                                _store_row_128(
                                    raw1_rows,
                                    raw_row,
                                    grad_source,
                                    thr_copy,
                                    tiled_copy,
                                )
                            else:
                                _store_row_128(
                                    raw2_rows,
                                    raw_row,
                                    grad_source,
                                    thr_copy,
                                    tiled_copy,
                                )
                        for value in cutlass.range_constexpr(_VECTOR_CHANNELS):
                            gate_gradient[value] *= cutlass.Float32(1.0) - gate[value]
                        _store_row_128(
                            raw0_rows,
                            raw_bases[0] + gate_index,
                            gate_gradient,
                            thr_copy,
                            tiled_copy,
                        )

                    scalar_row = self.source_raw_rows[0]
                    scalar_gradient = _load_row_128(
                        raw0_rows,
                        raw_bases[0] + scalar_row,
                        thr_copy,
                        tiled_copy,
                    )
                    scalar_derivative = _load_row_128(
                        auxiliary_rows,
                        auxiliary_base + len(self.gate_source_rows),
                        thr_copy,
                        tiled_copy,
                    )
                    for value in cutlass.range_constexpr(_VECTOR_CHANNELS):
                        scalar_gradient[value] *= scalar_derivative[value]
                    _store_row_128(
                        raw0_rows,
                        raw_bases[0] + scalar_row,
                        scalar_gradient,
                        thr_copy,
                        tiled_copy,
                    )


__all__ = []
