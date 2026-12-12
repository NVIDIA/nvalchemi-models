# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Maintained SM80 UMA-S target/gate adjoint with four private aggregate rows."""

from __future__ import annotations

import cutlass
import cutlass.cute as cute
import cutlass.memory
from cuda.bindings.driver import CUstream

from nvalchemi_models.models.uma._kernels.common.post_reduce_backward import (
    _AUXILIARY_ROWS,
    _CTA_THREADS,
    _RAW_ROWS,
    _SM80_PRIVATE_AGGREGATE_BLOCKS,
    _VECTOR_CHANNELS,
    _WARP_THREADS,
    _WARPS,
    _load_row_128,
    _make_vector_copy,
    _store_row_128,
)
from nvalchemi_models.models.uma._kernels.common.post_reduce_forward import (
    _DEGREE_SPECS,
    AGGREGATE_BLOCKS,
    ANGULAR_ROWS,
    CHANNELS,
)


def _emit_gate_adjoint(
    activated_rows: cute.Tensor,
    auxiliary_rows: cute.Tensor,
    raw0_rows: cute.Tensor,
    raw1_rows: cute.Tensor,
    raw2_rows: cute.Tensor,
    edge: cutlass.Int32,
    grad0: cute.Tensor,
    grad1: cute.Tensor,
    grad2: cute.Tensor,
    grad3: cute.Tensor,
    grad4: cute.Tensor,
    grad5: cute.Tensor,
    grad6: cute.Tensor,
    grad7: cute.Tensor,
    grad8: cute.Tensor,
    thr_copy: cute.ThrCopy,
    tiled_copy: cute.TiledCopy,
    *,
    loc=None,
    ip=None,
) -> None:
    """Convert nine activated gradients into conv1's 5/4/2 raw rows.

    This helper is deliberately expressed only in register fragments and
    vector row loads/stores so an edge-owned inverse-Wigner kernel can
    inline it after computing ``grad0`` through ``grad8``.
    """
    activated_base = edge * ANGULAR_ROWS
    auxiliary_base = edge * _AUXILIARY_ROWS
    raw0_base = edge * _RAW_ROWS[0]
    raw1_base = edge * _RAW_ROWS[1]
    raw2_base = edge * _RAW_ROWS[2]

    # The scalar activated row itself is not needed: its derivative was
    # saved in auxiliary row 2 by conv1's SiLU epilogue.
    gate0 = _load_row_128(
        auxiliary_rows,
        auxiliary_base,
        thr_copy,
        tiled_copy,
        loc=loc,
        ip=ip,
    )
    gate1 = _load_row_128(
        auxiliary_rows,
        auxiliary_base + 1,
        thr_copy,
        tiled_copy,
        loc=loc,
        ip=ip,
    )
    scalar_derivative = _load_row_128(
        auxiliary_rows,
        auxiliary_base + 2,
        thr_copy,
        tiled_copy,
        loc=loc,
        ip=ip,
    )

    gate0_gradient = cute.make_fragment_like(grad0, loc=loc, ip=ip)
    gate1_gradient = cute.make_fragment_like(grad0, loc=loc, ip=ip)
    raw_scalar = cute.make_fragment_like(grad0, loc=loc, ip=ip)
    # These Python tuples expand while tracing; no device loop or extra
    # fragment is introduced.  Keep each gate's row order and first assignment.
    gate_groups = (
        (gate0_gradient, gate0, ((1, grad1), (3, grad3), (5, grad5))),
        (
            gate1_gradient,
            gate1,
            ((2, grad2), (4, grad4), (6, grad6), (7, grad7), (8, grad8)),
        ),
    )
    for group, (gate_gradient, gate, rows) in enumerate(gate_groups):
        for term, (row, grad) in enumerate(rows):
            output = _load_row_128(
                activated_rows,
                activated_base + row,
                thr_copy,
                tiled_copy,
                loc=loc,
                ip=ip,
            )
            for value in range(_VECTOR_CHANNELS):
                if term == 0:
                    gate_gradient[value] = grad[value] * output[value]
                else:
                    gate_gradient[value] += grad[value] * output[value]
                if group == 0 and term == 0:
                    raw_scalar[value] = grad0[value] * scalar_derivative[value]
                if term == len(rows) - 1:
                    gate_gradient[value] *= cutlass.Float32(1.0) - gate[value]

    for row, fragment in enumerate((gate0_gradient, gate1_gradient, raw_scalar)):
        _store_row_128(
            raw0_rows,
            raw0_base if row == 0 else raw0_base + row,
            fragment,
            thr_copy,
            tiled_copy,
            loc=loc,
            ip=ip,
        )

    # Reuse the same two scratch fragments after their unique stores.  Each
    # pair is computed and stored before proceeding to the next pair.
    raw_pairs = (
        (raw0_rows, raw0_base, 3, grad1, gate0, grad2, gate1),
        (raw1_rows, raw1_base, 0, grad3, gate0, grad4, gate1),
        (raw1_rows, raw1_base, 2, grad5, gate0, grad6, gate1),
        (raw2_rows, raw2_base, 0, grad7, gate1, grad8, gate1),
    )
    for (
        rows,
        base,
        row,
        first_grad,
        first_gate,
        second_grad,
        second_gate,
    ) in raw_pairs:
        for value in range(_VECTOR_CHANNELS):
            gate0_gradient[value] = first_grad[value] * first_gate[value]
            gate1_gradient[value] = second_grad[value] * second_gate[value]
        _store_row_128(
            rows,
            base if row == 0 else base + row,
            gate0_gradient,
            thr_copy,
            tiled_copy,
            loc=loc,
            ip=ip,
        )
        _store_row_128(
            rows,
            base + (row + 1),
            gate1_gradient,
            thr_copy,
            tiled_copy,
            loc=loc,
            ip=ip,
        )


class _PostReduceTargetGateBackward:
    """Four edge warps reuse most of H in shared memory and emit raw rows."""

    def __init__(self, *, private_aggregate_blocks: int = 0) -> None:
        if private_aggregate_blocks not in (
            0,
            _SM80_PRIVATE_AGGREGATE_BLOCKS,
        ):
            raise ValueError("unsupported private aggregate-block count")
        self.specs = _DEGREE_SPECS
        self.private_aggregate_blocks = private_aggregate_blocks
        self.shared_aggregate_blocks = AGGREGATE_BLOCKS - private_aggregate_blocks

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
            (self.shared_aggregate_blocks, CHANNELS),
            stride=(CHANNELS, 1),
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
        kernel = self.kernel(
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
        )
        if cutlass.const_expr(self.private_aggregate_blocks == 0):
            kernel.launch(
                grid=[mTargetRowPtr.shape[0] - 1, 1, 1],
                block=[_CTA_THREADS, 1, 1],
                stream=stream,
            )
        else:
            kernel.launch(
                grid=[mTargetRowPtr.shape[0] - 1, 1, 1],
                block=[_CTA_THREADS, 1, 1],
                min_blocks_per_mp=3,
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

        # SM80 keeps logical blocks 107:111 (2,048 B) warp-private. This
        # leaves 54,784 B dynamic shared for three CTAs per SM while
        # preserving the original traversal and arithmetic order.
        for aggregate_block in cutlass.range_constexpr(self.shared_aggregate_blocks):
            sGradAggregates[(aggregate_block, thread_idx)] = mGradAggregates[
                (node, aggregate_block * CHANNELS + thread_idx)
            ]

        if cutlass.const_expr(self.private_aggregate_blocks == _SM80_PRIVATE_AGGREGATE_BLOCKS):
            grad_aggregate_rows = cute.make_tensor(
                mGradAggregates.iterator,
                cute.make_layout(
                    (mGradAggregates.shape[0] * AGGREGATE_BLOCKS, CHANNELS),
                    stride=(CHANNELS, 1),
                ),
            )
            private_block0 = _load_row_128(
                grad_aggregate_rows,
                node * AGGREGATE_BLOCKS + self.shared_aggregate_blocks,
                thr_copy,
                tiled_copy,
            )
            private_block1 = _load_row_128(
                grad_aggregate_rows,
                node * AGGREGATE_BLOCKS + self.shared_aggregate_blocks + 1,
                thr_copy,
                tiled_copy,
            )
            private_block2 = _load_row_128(
                grad_aggregate_rows,
                node * AGGREGATE_BLOCKS + self.shared_aggregate_blocks + 2,
                thr_copy,
                tiled_copy,
            )
            private_block3 = _load_row_128(
                grad_aggregate_rows,
                node * AGGREGATE_BLOCKS + self.shared_aggregate_blocks + 3,
                thr_copy,
                tiled_copy,
            )
        cute.arch.sync_threads()

        grad_node_rows = cute.make_tensor(
            mGradNode.iterator,
            cute.make_layout(
                (mGradNode.shape[0] * ANGULAR_ROWS, CHANNELS),
                stride=(CHANNELS, 1),
            ),
        )
        source_rows = cute.make_tensor(
            mSource.iterator,
            cute.make_layout(
                (mSource.shape[0] * ANGULAR_ROWS, CHANNELS),
                stride=(CHANNELS, 1),
            ),
        )
        auxiliary_rows = cute.make_tensor(
            mAuxiliary.iterator,
            cute.make_layout(
                (mAuxiliary.shape[0] * 3, CHANNELS),
                stride=(CHANNELS, 1),
            ),
        )
        raw0_rows = cute.make_tensor(
            mRaw0.iterator,
            cute.make_layout(
                (mRaw0.shape[0] * _RAW_ROWS[0], CHANNELS),
                stride=(CHANNELS, 1),
            ),
        )
        raw1_rows = cute.make_tensor(
            mRaw1.iterator,
            cute.make_layout(
                (mRaw1.shape[0] * _RAW_ROWS[1], CHANNELS),
                stride=(CHANNELS, 1),
            ),
        )
        raw2_rows = cute.make_tensor(
            mRaw2.iterator,
            cute.make_layout(
                (mRaw2.shape[0] * _RAW_ROWS[2], CHANNELS),
                stride=(CHANNELS, 1),
            ),
        )
        bias_rows = cute.make_tensor(
            mBias.iterator,
            cute.make_layout((3, CHANNELS), stride=(CHANNELS, 1)),
        )

        edge_begin = mTargetRowPtr[(node,)].to(cutlass.Int32)
        edge_end = mTargetRowPtr[(node + 1,)].to(cutlass.Int32)
        edge_batches = cute.ceil_div(edge_end - edge_begin, _WARPS)
        for edge_batch in cutlass.range(edge_batches, unroll=1):
            edge = edge_begin + edge_batch * _WARPS + warp_idx
            if edge < edge_end:
                # Nine float4 fragments are the gate-adjoint inputs. They
                # never leave registers in this fused implementation.
                template = _load_row_128(
                    source_rows,
                    edge * ANGULAR_ROWS,
                    thr_copy,
                    tiled_copy,
                )
                dx0 = cute.make_fragment_like(template)
                dx1 = cute.make_fragment_like(template)
                dx2 = cute.make_fragment_like(template)
                dx3 = cute.make_fragment_like(template)
                dx4 = cute.make_fragment_like(template)
                dx5 = cute.make_fragment_like(template)
                dx6 = cute.make_fragment_like(template)
                dx7 = cute.make_fragment_like(template)
                dx8 = cute.make_fragment_like(template)
                dx0.fill(0.0)
                dx1.fill(0.0)
                dx2.fill(0.0)
                dx3.fill(0.0)
                dx4.fill(0.0)
                dx5.fill(0.0)
                dx6.fill(0.0)
                dx7.fill(0.0)
                dx8.fill(0.0)
                grad_source_fragments = (
                    dx0,
                    dx1,
                    dx2,
                    dx3,
                    dx4,
                    dx5,
                    dx6,
                    dx7,
                    dx8,
                )

                grad_node_base = node * ANGULAR_ROWS
                source_base = edge * ANGULAR_ROWS
                for degree_index in cutlass.range_constexpr(len(self.specs)):
                    spec = self.specs[degree_index]
                    bias = _load_row_128(
                        bias_rows,
                        cutlass.Int32(degree_index),
                        thr_copy,
                        tiled_copy,
                    )

                    for q_column in cutlass.range_constexpr(spec.output_rows):
                        partials = cute.make_rmem_tensor(
                            (spec.output_rows,),
                            cutlass.Float32,
                        )
                        partials.fill(0.0)
                        q_sources = spec.q_source_indices[q_column]
                        contribution_start = spec.q_contribution_starts[q_column]

                        for path_index in cutlass.range_constexpr(len(q_sources)):
                            source_index = q_sources[path_index]
                            source_row = spec.source_rows[source_index]
                            source = _load_row_128(
                                source_rows,
                                source_base + source_row,
                                thr_copy,
                                tiled_copy,
                            )
                            contribution = contribution_start + path_index
                            dx = grad_source_fragments[source_row]

                            for output_row in cutlass.range_constexpr(spec.output_rows):
                                aggregate_block = (
                                    spec.aggregate_start
                                    + contribution * spec.output_rows
                                    + output_row
                                )
                                if cutlass.const_expr(
                                    aggregate_block < self.shared_aggregate_blocks
                                ):
                                    grad_aggregate = _load_row_128(
                                        sGradAggregates,
                                        cutlass.Int32(aggregate_block),
                                        thr_copy,
                                        tiled_copy,
                                    )
                                elif cutlass.const_expr(
                                    aggregate_block == self.shared_aggregate_blocks
                                ):
                                    grad_aggregate = private_block0
                                elif cutlass.const_expr(
                                    aggregate_block == self.shared_aggregate_blocks + 1
                                ):
                                    grad_aggregate = private_block1
                                elif cutlass.const_expr(
                                    aggregate_block == self.shared_aggregate_blocks + 2
                                ):
                                    grad_aggregate = private_block2
                                else:
                                    grad_aggregate = private_block3
                                wigner_value = mWigner[
                                    (
                                        edge,
                                        spec.wigner_start
                                        + output_row * spec.output_rows
                                        + q_column,
                                    )
                                ]
                                partial = partials[output_row]
                                for value in cutlass.range_constexpr(_VECTOR_CHANNELS):
                                    dx[value] += wigner_value * grad_aggregate[value]
                                    partial += grad_aggregate[value] * source[value]
                                partials[output_row] = partial

                        if cutlass.const_expr(q_column == spec.bias_q_column):
                            for output_row in cutlass.range_constexpr(spec.output_rows):
                                grad_output = _load_row_128(
                                    grad_node_rows,
                                    grad_node_base + spec.output_start + output_row,
                                    thr_copy,
                                    tiled_copy,
                                )
                                partial = partials[output_row]
                                for value in cutlass.range_constexpr(_VECTOR_CHANNELS):
                                    partial += grad_output[value] * bias[value]
                                partials[output_row] = partial

                        for output_row in cutlass.range_constexpr(spec.output_rows):
                            reduced = cute.arch.warp_reduction_sum(
                                partials[output_row],
                                threads_in_group=_WARP_THREADS,
                            )
                            if lane_idx == 0:
                                entry = spec.wigner_start + output_row * spec.output_rows + q_column
                                mGradWigner[(edge, entry)] = reduced

                _emit_gate_adjoint(
                    source_rows,
                    auxiliary_rows,
                    raw0_rows,
                    raw1_rows,
                    raw2_rows,
                    edge,
                    dx0,
                    dx1,
                    dx2,
                    dx3,
                    dx4,
                    dx5,
                    dx6,
                    dx7,
                    dx8,
                    thr_copy,
                    tiled_copy,
                )
