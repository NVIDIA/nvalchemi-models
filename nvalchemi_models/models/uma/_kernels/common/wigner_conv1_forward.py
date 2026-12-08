# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# The annotated packed-row selections descend from FairChem's MIT-licensed
# wigner_conv1_fused_fwd_kernel in src/fairchem/core/models/uma/triton/kernels.py.
# Upstream: https://github.com/FAIR-Chem/fairchem
# Release: fairchem_core-2.23.0.
# Source revision: db9b17fc6eff8bd167fc2174fddc8f43bab34629.
# Original FairChem portions remain MIT; NVIDIA modifications are licensed under
# Apache-2.0. NVIDIA CuTe memory operations, layouts,
# and launch schedules retain the file license. See .licenses/FairChem-MIT.txt.

"""CuTe DSL forward producer for UMA Wigner rotation and radial packing.

One warp owns one edge and each lane owns four adjacent FP32 channels. Explicit
128-bit CuTe copies gather the source/target node rows and write the three packed
Conv1 inputs.  UMA-S retains its hand-unrolled visitor; larger registered models
use the same one-launch algebra generated from the shared producer layout.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass
from typing import Any

import torch

from nvalchemi_models._kernels.fastf32._compilation import compile_kernel
from nvalchemi_models._kernels.fastf32.runtime import (
    _ALIGNMENT,
    _unavailable_reason,
    _validate_tensor,
)
from nvalchemi_models.models.uma._kernels._indices import compact_indices
from nvalchemi_models.models.uma._kernels.spec import (
    UMA_S,
    UMASpec,
    canonicalize_uma_spec,
    get_uma_spec,
)
from nvalchemi_models.models.uma._kernels.wigner_conv1_layout import (
    WignerConv1Layout,
    make_wigner_conv1_layout,
)

_CHANNELS = 128
_VECTOR_CHANNELS = 4
_THREADS = 32
_LMAX2_WIDTH = 9


try:
    import cutlass
    import cutlass.cute as cute
    from cuda.bindings.driver import CUstream
    from cutlass.cute.runtime import make_fake_stream, make_fake_tensor
except Exception as exc:  # pragma: no cover - optional GPU dependency
    CUTE_AVAILABLE = False
    _IMPORT_ERROR: Exception | None = exc
else:
    CUTE_AVAILABLE = True
    _IMPORT_ERROR = None


@dataclass(frozen=True, slots=True)
class _CompileKey:
    spec_key: str
    device_index: int
    architecture: tuple[int, int]
    layouts: tuple[tuple[int, ...], ...]


_LOCK = threading.RLock()
_CACHE: dict[_CompileKey, Any] = {}


if CUTE_AVAILABLE:

    @cutlass.dsl_user_op
    def _load_row_128(
        tensor: cute.Tensor,
        row: cutlass.Int32,
        thr_copy: cute.ThrCopy,
        tiled_copy: cute.TiledCopy,
        *,
        loc=None,
        ip=None,
    ) -> cute.Tensor:
        """Load one aligned 128-channel row as one float4 per lane."""
        tile = cute.local_tile(
            tensor,
            (1, _CHANNELS),
            (row, 0),
            loc=loc,
            ip=ip,
        )
        partition = thr_copy.partition_S(tile, loc=loc, ip=ip)
        fragment = cute.make_fragment_like(partition, loc=loc, ip=ip)
        cute.copy(tiled_copy, partition, fragment, loc=loc, ip=ip)
        return fragment

    @cutlass.dsl_user_op
    def _load_packed_row_128(
        tensor: cute.Tensor,
        edge: cutlass.Int32,
        block: int,
        thr_copy: cute.ThrCopy,
        tiled_copy: cute.TiledCopy,
        *,
        loc=None,
        ip=None,
    ) -> cute.Tensor:
        """Load one aligned 128-channel block from an edge-major packed row."""
        tile = cute.local_tile(
            tensor,
            (1, _CHANNELS),
            (edge, block),
            loc=loc,
            ip=ip,
        )
        partition = thr_copy.partition_S(tile, loc=loc, ip=ip)
        fragment = cute.make_fragment_like(partition, loc=loc, ip=ip)
        cute.copy(tiled_copy, partition, fragment, loc=loc, ip=ip)
        return fragment

    @cutlass.dsl_user_op
    def _output_fragments(
        output: cute.Tensor,
        edge: cutlass.Int32,
        output_row: int,
        thr_copy: cute.ThrCopy,
        *,
        loc=None,
        ip=None,
    ) -> tuple[cute.Tensor, cute.Tensor, cute.Tensor, cute.Tensor]:
        source_tile = cute.local_tile(
            output,
            (1, _CHANNELS),
            (edge, 2 * output_row),
            loc=loc,
            ip=ip,
        )
        target_tile = cute.local_tile(
            output,
            (1, _CHANNELS),
            (edge, 2 * output_row + 1),
            loc=loc,
            ip=ip,
        )
        source_partition = thr_copy.partition_D(source_tile, loc=loc, ip=ip)
        target_partition = thr_copy.partition_D(target_tile, loc=loc, ip=ip)
        source_fragment = cute.make_fragment_like(source_partition, loc=loc, ip=ip)
        target_fragment = cute.make_fragment_like(target_partition, loc=loc, ip=ip)
        return (
            source_partition,
            target_partition,
            source_fragment,
            target_fragment,
        )

    def _ordered_rotation(weights, features, value):
        # This is tracing-time Python: preserve the first term and left association.
        result = weights[0] * features[0][value]
        for row in range(1, len(weights)):
            result = result + weights[row] * features[row][value]
        return result

    @cutlass.dsl_user_op
    def _emit_degree(
        output: cute.Tensor,
        radial: cute.Tensor,
        edge: cutlass.Int32,
        output_row: int,
        radial_row: int,
        source_values: tuple[cute.Tensor, ...],
        target_values: tuple[cute.Tensor, ...],
        weights: tuple[cutlass.Float32, ...],
        thr_copy: cute.ThrCopy,
        tiled_copy: cute.TiledCopy,
        *,
        loc=None,
        ip=None,
    ) -> None:
        """Emit one statically sized rotation, retaining scalar operation order."""
        radial_source = _load_packed_row_128(
            radial, edge, 2 * radial_row, thr_copy, tiled_copy, loc=loc, ip=ip
        )
        radial_target = _load_packed_row_128(
            radial, edge, 2 * radial_row + 1, thr_copy, tiled_copy, loc=loc, ip=ip
        )
        out_source, out_target, result_source, result_target = _output_fragments(
            output, edge, output_row, thr_copy, loc=loc, ip=ip
        )
        # dsl_user_op executes these static tuple/loop choices during tracing.
        for value in range(_VECTOR_CHANNELS):
            if len(weights) == 1:
                # Degree zero completes the source product before the target one.
                result_source[value] = weights[0] * source_values[0][value] * radial_source[value]
                result_target[value] = weights[0] * target_values[0][value] * radial_target[value]
            else:
                source_y = _ordered_rotation(weights, source_values, value)
                target_y = _ordered_rotation(weights, target_values, value)
                result_source[value] = source_y * radial_source[value]
                result_target[value] = target_y * radial_target[value]
        cute.copy(tiled_copy, result_source, out_source, loc=loc, ip=ip)
        cute.copy(tiled_copy, result_target, out_target, loc=loc, ip=ip)

    @cutlass.dsl_user_op
    def _emit_degree_pair(
        output: cute.Tensor,
        radial: cute.Tensor,
        edge: cutlass.Int32,
        first_output_row: int,
        second_output_row: int,
        radial_row: int,
        source_values: tuple[cute.Tensor, ...],
        target_values: tuple[cute.Tensor, ...],
        first_weights: tuple[cutlass.Float32, ...],
        second_weights: tuple[cutlass.Float32, ...],
        thr_copy: cute.ThrCopy,
        tiled_copy: cute.TiledCopy,
        *,
        loc=None,
        ip=None,
    ) -> None:
        """Emit two rotations while retaining their shared radial vectors."""
        radial_source = _load_packed_row_128(
            radial, edge, 2 * radial_row, thr_copy, tiled_copy, loc=loc, ip=ip
        )
        radial_target = _load_packed_row_128(
            radial, edge, 2 * radial_row + 1, thr_copy, tiled_copy, loc=loc, ip=ip
        )
        first_source, first_target, first_result_source, first_result_target = _output_fragments(
            output, edge, first_output_row, thr_copy, loc=loc, ip=ip
        )
        second_source, second_target, second_result_source, second_result_target = (
            _output_fragments(output, edge, second_output_row, thr_copy, loc=loc, ip=ip)
        )
        for value in range(_VECTOR_CHANNELS):
            first_source_y = _ordered_rotation(first_weights, source_values, value)
            first_target_y = _ordered_rotation(first_weights, target_values, value)
            second_source_y = _ordered_rotation(second_weights, source_values, value)
            second_target_y = _ordered_rotation(second_weights, target_values, value)
            first_result_source[value] = first_source_y * radial_source[value]
            first_result_target[value] = first_target_y * radial_target[value]
            second_result_source[value] = second_source_y * radial_source[value]
            second_result_target[value] = second_target_y * radial_target[value]
        cute.copy(tiled_copy, first_result_source, first_source, loc=loc, ip=ip)
        cute.copy(tiled_copy, first_result_target, first_target, loc=loc, ip=ip)
        cute.copy(tiled_copy, second_result_source, second_source, loc=loc, ip=ip)
        cute.copy(tiled_copy, second_result_target, second_target, loc=loc, ip=ip)

    @cutlass.dsl_user_op
    def _emit_generated_row(
        output: cute.Tensor,
        wigner: cute.Tensor,
        edge: cutlass.Int32,
        output_row: int,
        wigner_row_start: int,
        input_rows: int,
        source_values: cute.Tensor,
        target_values: cute.Tensor,
        radial_source: cute.Tensor,
        radial_target: cute.Tensor,
        thr_copy: cute.ThrCopy,
        tiled_copy: cute.TiledCopy,
        *,
        loc=None,
        ip=None,
    ) -> None:
        """Emit one generated row with the same left-to-right FP32 sum order."""
        out_source, out_target, result_source, result_target = _output_fragments(
            output, edge, output_row, thr_copy, loc=loc, ip=ip
        )
        weights = cute.make_rmem_tensor((input_rows,), cutlass.Float32)
        # ``dsl_user_op`` bodies execute as Python during tracing, so their
        # compile-time loops use ``range`` rather than the AST-only DSL helper.
        for input_row in range(input_rows):
            weights[input_row] = wigner[(edge, wigner_row_start + input_row)]
        for value in range(_VECTOR_CHANNELS):
            source_y = weights[0] * source_values[(0, value)]
            target_y = weights[0] * target_values[(0, value)]
            for input_row in range(1, input_rows):
                source_y += weights[input_row] * source_values[(input_row, value)]
                target_y += weights[input_row] * target_values[(input_row, value)]
            result_source[value] = source_y * radial_source[value]
            result_target[value] = target_y * radial_target[value]
        cute.copy(tiled_copy, result_source, out_source, loc=loc, ip=ip)
        cute.copy(tiled_copy, result_target, out_target, loc=loc, ip=ip)

    class _WignerConv1ForwardGenerated:
        """One-warp visitor generated from a registered producer layout."""

        def __init__(self, layout: WignerConv1Layout) -> None:
            self.full_rows = layout.spec.full_rows
            self.degrees = layout.degrees
            self.max_input_rows = layout.max_input_rows

        @cute.jit
        def __call__(
            self,
            mX: cute.Tensor,
            mSourceIndex: cute.Tensor,
            mTargetIndex: cute.Tensor,
            mWigner: cute.Tensor,
            mRadial: cute.Tensor,
            mM0: cute.Tensor,
            mM1: cute.Tensor,
            mM2: cute.Tensor,
            stream: CUstream,
        ) -> None:
            vector_atom = cute.make_copy_atom(
                cute.nvgpu.CopyUniversalOp(),
                cutlass.Float32,
                num_bits_per_copy=128,
            )
            tiled_copy = cute.make_tiled_copy_tv(
                vector_atom,
                cute.make_layout((1, 32), stride=(32, 1)),
                cute.make_layout((1, 4), stride=(4, 1)),
            )
            self.kernel(
                mX,
                mSourceIndex,
                mTargetIndex,
                mWigner,
                mRadial,
                mM0,
                mM1,
                mM2,
                tiled_copy,
            ).launch(
                grid=[mM0.shape[0], 1, 1],
                block=[_THREADS, 1, 1],
                stream=stream,
            )

        @cute.kernel
        def kernel(
            self,
            mX: cute.Tensor,
            mSourceIndex: cute.Tensor,
            mTargetIndex: cute.Tensor,
            mWigner: cute.Tensor,
            mRadial: cute.Tensor,
            mM0: cute.Tensor,
            mM1: cute.Tensor,
            mM2: cute.Tensor,
            tiled_copy: cute.TiledCopy,
        ) -> None:
            edge, _, _ = cute.arch.block_idx()
            lane_idx = cute.arch.lane_idx()
            source = mSourceIndex[edge].to(cutlass.Int32)
            target = mTargetIndex[edge].to(cutlass.Int32)
            source_row = source * self.full_rows
            target_row = target * self.full_rows
            x_rows = cute.make_tensor(
                mX.iterator,
                cute.make_layout(
                    (mX.shape[0] * self.full_rows, _CHANNELS),
                    stride=(_CHANNELS, 1),
                ),
            )
            thr_copy = tiled_copy.get_slice(lane_idx)
            source_values = cute.make_rmem_tensor(
                (self.max_input_rows, _VECTOR_CHANNELS),
                cutlass.Float32,
            )
            target_values = cute.make_rmem_tensor(
                (self.max_input_rows, _VECTOR_CHANNELS),
                cutlass.Float32,
            )

            for degree_index in cutlass.range_constexpr(len(self.degrees)):
                degree = self.degrees[degree_index]
                for input_row in cutlass.range_constexpr(degree.input_rows):
                    source_fragment = _load_row_128(
                        x_rows,
                        source_row + degree.input_row_start + input_row,
                        thr_copy,
                        tiled_copy,
                    )
                    target_fragment = _load_row_128(
                        x_rows,
                        target_row + degree.input_row_start + input_row,
                        thr_copy,
                        tiled_copy,
                    )
                    for value in cutlass.range_constexpr(_VECTOR_CHANNELS):
                        source_values[(input_row, value)] = source_fragment[value]
                        target_values[(input_row, value)] = target_fragment[value]

                # A group loads its radial vectors once and emits +m/-m together.
                for group_index in cutlass.range_constexpr(len(degree.radial_groups)):
                    group = degree.radial_groups[group_index]
                    radial_source = _load_packed_row_128(
                        mRadial,
                        edge,
                        2 * group.radial_row,
                        thr_copy,
                        tiled_copy,
                    )
                    radial_target = _load_packed_row_128(
                        mRadial,
                        edge,
                        2 * group.radial_row + 1,
                        thr_copy,
                        tiled_copy,
                    )
                    for output_index in cutlass.range_constexpr(len(group.outputs)):
                        output = group.outputs[output_index]
                        if cutlass.const_expr(output.mode == 0):
                            _emit_generated_row(
                                mM0,
                                mWigner,
                                edge,
                                output.output_row,
                                output.wigner_row_start,
                                degree.input_rows,
                                source_values,
                                target_values,
                                radial_source,
                                radial_target,
                                thr_copy,
                                tiled_copy,
                            )
                        elif cutlass.const_expr(output.mode == 1):
                            _emit_generated_row(
                                mM1,
                                mWigner,
                                edge,
                                output.output_row,
                                output.wigner_row_start,
                                degree.input_rows,
                                source_values,
                                target_values,
                                radial_source,
                                radial_target,
                                thr_copy,
                                tiled_copy,
                            )
                        else:
                            _emit_generated_row(
                                mM2,
                                mWigner,
                                edge,
                                output.output_row,
                                output.wigner_row_start,
                                degree.input_rows,
                                source_values,
                                target_values,
                                radial_source,
                                radial_target,
                                thr_copy,
                                tiled_copy,
                            )

    class _WignerConv1ForwardS:
        """One-warp edge visitor with explicit, coalesced float4 copies."""

        @cute.jit
        def __call__(
            self,
            mX: cute.Tensor,
            mSourceIndex: cute.Tensor,
            mTargetIndex: cute.Tensor,
            mWigner: cute.Tensor,
            mRadial: cute.Tensor,
            mM0: cute.Tensor,
            mM1: cute.Tensor,
            mM2: cute.Tensor,
            stream: CUstream,
        ) -> None:
            vector_atom = cute.make_copy_atom(
                cute.nvgpu.CopyUniversalOp(),
                cutlass.Float32,
                num_bits_per_copy=128,
            )
            # T(lane, value) -> channel = 4 * lane + value.
            tiled_copy = cute.make_tiled_copy_tv(
                vector_atom,
                cute.make_layout((1, 32), stride=(32, 1)),
                cute.make_layout((1, 4), stride=(4, 1)),
            )
            self.kernel(
                mX,
                mSourceIndex,
                mTargetIndex,
                mWigner,
                mRadial,
                mM0,
                mM1,
                mM2,
                tiled_copy,
            ).launch(
                grid=[mM0.shape[0], 1, 1],
                block=[_THREADS, 1, 1],
                stream=stream,
            )

        @cute.kernel
        def kernel(
            self,
            mX: cute.Tensor,
            mSourceIndex: cute.Tensor,
            mTargetIndex: cute.Tensor,
            mWigner: cute.Tensor,
            mRadial: cute.Tensor,
            mM0: cute.Tensor,
            mM1: cute.Tensor,
            mM2: cute.Tensor,
            tiled_copy: cute.TiledCopy,
        ) -> None:
            block_idx, _, _ = cute.arch.block_idx()
            lane_idx = cute.arch.lane_idx()
            edge = block_idx

            if edge < mM0.shape[0]:
                source = mSourceIndex[edge].to(cutlass.Int32)
                target = mTargetIndex[edge].to(cutlass.Int32)
                source_row = source * _LMAX2_WIDTH
                target_row = target * _LMAX2_WIDTH
                x_rows = cute.make_tensor(
                    mX.iterator,
                    cute.make_layout(
                        (mX.shape[0] * _LMAX2_WIDTH, _CHANNELS),
                        stride=(_CHANNELS, 1),
                    ),
                )

                thr_copy = tiled_copy.get_slice(lane_idx)
                x0s = _load_row_128(x_rows, source_row + 0, thr_copy, tiled_copy)
                x1s = _load_row_128(x_rows, source_row + 1, thr_copy, tiled_copy)
                x2s = _load_row_128(x_rows, source_row + 2, thr_copy, tiled_copy)
                x3s = _load_row_128(x_rows, source_row + 3, thr_copy, tiled_copy)
                x4s = _load_row_128(x_rows, source_row + 4, thr_copy, tiled_copy)
                x5s = _load_row_128(x_rows, source_row + 5, thr_copy, tiled_copy)
                x6s = _load_row_128(x_rows, source_row + 6, thr_copy, tiled_copy)
                x7s = _load_row_128(x_rows, source_row + 7, thr_copy, tiled_copy)
                x8s = _load_row_128(x_rows, source_row + 8, thr_copy, tiled_copy)
                x0t = _load_row_128(x_rows, target_row + 0, thr_copy, tiled_copy)
                x1t = _load_row_128(x_rows, target_row + 1, thr_copy, tiled_copy)
                x2t = _load_row_128(x_rows, target_row + 2, thr_copy, tiled_copy)
                x3t = _load_row_128(x_rows, target_row + 3, thr_copy, tiled_copy)
                x4t = _load_row_128(x_rows, target_row + 4, thr_copy, tiled_copy)
                x5t = _load_row_128(x_rows, target_row + 5, thr_copy, tiled_copy)
                x6t = _load_row_128(x_rows, target_row + 6, thr_copy, tiled_copy)
                x7t = _load_row_128(x_rows, target_row + 7, thr_copy, tiled_copy)
                x8t = _load_row_128(x_rows, target_row + 8, thr_copy, tiled_copy)

                w00 = mWigner[(edge, 0)]
                w11, w12, w13 = (
                    mWigner[(edge, 1)],
                    mWigner[(edge, 2)],
                    mWigner[(edge, 3)],
                )
                w21, w22, w23 = (
                    mWigner[(edge, 4)],
                    mWigner[(edge, 5)],
                    mWigner[(edge, 6)],
                )
                w31, w32, w33 = (
                    mWigner[(edge, 7)],
                    mWigner[(edge, 8)],
                    mWigner[(edge, 9)],
                )
                w44, w45, w46, w47, w48 = (
                    mWigner[(edge, 10)],
                    mWigner[(edge, 11)],
                    mWigner[(edge, 12)],
                    mWigner[(edge, 13)],
                    mWigner[(edge, 14)],
                )
                w54, w55, w56, w57, w58 = (
                    mWigner[(edge, 15)],
                    mWigner[(edge, 16)],
                    mWigner[(edge, 17)],
                    mWigner[(edge, 18)],
                    mWigner[(edge, 19)],
                )
                w64, w65, w66, w67, w68 = (
                    mWigner[(edge, 20)],
                    mWigner[(edge, 21)],
                    mWigner[(edge, 22)],
                    mWigner[(edge, 23)],
                    mWigner[(edge, 24)],
                )
                w74, w75, w76, w77, w78 = (
                    mWigner[(edge, 25)],
                    mWigner[(edge, 26)],
                    mWigner[(edge, 27)],
                    mWigner[(edge, 28)],
                    mWigner[(edge, 29)],
                )
                w84, w85, w86, w87, w88 = (
                    mWigner[(edge, 30)],
                    mWigner[(edge, 31)],
                    mWigner[(edge, 32)],
                    mWigner[(edge, 33)],
                    mWigner[(edge, 34)],
                )

                # SPDX-SnippetBegin
                # SPDX-SnippetCopyrightText: Copyright (c) Meta Platforms, Inc. and affiliates.
                # SPDX-SnippetCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
                # SPDX-License-Identifier: MIT AND Apache-2.0
                # Adapted packed M order and radial reuse from the source above;
                # the CuTe emitters retain NVIDIA's memory and execution choices.
                # Packed M order: 0,2,6 | 3,7,1,5 | 8,4.
                _emit_degree(
                    mM0,
                    mRadial,
                    edge,
                    0,
                    0,
                    (x0s,),
                    (x0t,),
                    (w00,),
                    thr_copy,
                    tiled_copy,
                )
                _emit_degree(
                    mM0,
                    mRadial,
                    edge,
                    1,
                    1,
                    (x1s, x2s, x3s),
                    (x1t, x2t, x3t),
                    (w21, w22, w23),
                    thr_copy,
                    tiled_copy,
                )
                _emit_degree(
                    mM0,
                    mRadial,
                    edge,
                    2,
                    2,
                    (x4s, x5s, x6s, x7s, x8s),
                    (x4t, x5t, x6t, x7t, x8t),
                    (w64, w65, w66, w67, w68),
                    thr_copy,
                    tiled_copy,
                )
                _emit_degree_pair(
                    mM1,
                    mRadial,
                    edge,
                    0,
                    2,
                    3,
                    (x1s, x2s, x3s),
                    (x1t, x2t, x3t),
                    (w31, w32, w33),
                    (w11, w12, w13),
                    thr_copy,
                    tiled_copy,
                )
                _emit_degree_pair(
                    mM1,
                    mRadial,
                    edge,
                    1,
                    3,
                    4,
                    (x4s, x5s, x6s, x7s, x8s),
                    (x4t, x5t, x6t, x7t, x8t),
                    (w74, w75, w76, w77, w78),
                    (w54, w55, w56, w57, w58),
                    thr_copy,
                    tiled_copy,
                )
                _emit_degree_pair(
                    mM2,
                    mRadial,
                    edge,
                    0,
                    1,
                    5,
                    (x4s, x5s, x6s, x7s, x8s),
                    (x4t, x5t, x6t, x7t, x8t),
                    (w84, w85, w86, w87, w88),
                    (w44, w45, w46, w47, w48),
                    thr_copy,
                    tiled_copy,
                )
                # SPDX-SnippetEnd


def _availability_reason(device: torch.device) -> str | None:
    if not CUTE_AVAILABLE:
        assert _IMPORT_ERROR is not None  # noqa: S101 - Failed optional import records its original exception.
        return f"CuTe DSL import failed: {type(_IMPORT_ERROR).__name__}: {_IMPORT_ERROR}"
    return _unavailable_reason(device)


def _validate_alignment(
    tensor: torch.Tensor,
    *,
    name: str,
    alignment: int,
) -> None:
    if tensor.data_ptr() % alignment:
        raise ValueError(f"{name} storage must be {alignment}-byte aligned")


def _compile_key(
    tensors: tuple[torch.Tensor, ...],
    spec: UMASpec,
) -> _CompileKey:
    index = tensors[0].device.index
    if index is None:
        index = torch.cuda.current_device()
    return _CompileKey(
        spec_key=spec.key,
        device_index=index,
        architecture=torch.cuda.get_device_capability(index),
        layouts=tuple(tuple(int(stride) for stride in tensor.stride()) for tensor in tensors),
    )


def _fake_tensor(
    dtype: type[Any],
    shape: tuple[Any, ...],
    strides: tuple[int, ...],
    *,
    alignment: int = _ALIGNMENT,
) -> Any:
    return make_fake_tensor(dtype, shape, strides, assumed_align=alignment)


def _get_compiled(key: _CompileKey) -> Any:
    with _LOCK:
        cached = _CACHE.get(key)
        if cached is not None:
            return cached

        spec = get_uma_spec(key.spec_key)
        edges = cute.sym_int32()
        nodes = cute.sym_int32()
        output_widths = spec.conv1_input_widths
        fake_tensors = (
            _fake_tensor(
                cutlass.Float32,
                (nodes, spec.full_rows, spec.sphere_channels),
                key.layouts[0],
            ),
            _fake_tensor(
                cutlass.Int32,
                (edges,),
                key.layouts[1],
                alignment=4,
            ),
            _fake_tensor(
                cutlass.Int32,
                (edges,),
                key.layouts[2],
                alignment=4,
            ),
            _fake_tensor(
                cutlass.Float32,
                (edges, spec.compact_wigner_width),
                key.layouts[3],
            ),
            _fake_tensor(
                cutlass.Float32,
                (edges, spec.conv1_radial_width),
                key.layouts[4],
            ),
            _fake_tensor(cutlass.Float32, (edges, output_widths[0]), key.layouts[5]),
            _fake_tensor(cutlass.Float32, (edges, output_widths[1]), key.layouts[6]),
            _fake_tensor(cutlass.Float32, (edges, output_widths[2]), key.layouts[7]),
        )
        operation = (
            _WignerConv1ForwardS()
            if spec == UMA_S
            else _WignerConv1ForwardGenerated(make_wigner_conv1_layout(spec))
        )
        compiled = compile_kernel(
            cute.compile,
            operation,
            *fake_tensors,
            stream=make_fake_stream(use_tvm_ffi_env_stream=False),
            options="--enable-tvm-ffi",
        )
        _CACHE[key] = compiled
        return compiled


def run_wigner_conv1_forward_out(
    x_full: torch.Tensor,
    edge_index: torch.Tensor,
    wigner_flat: torch.Tensor,
    radial: torch.Tensor,
    m0: torch.Tensor,
    m1: torch.Tensor,
    m2: torch.Tensor,
    *,
    spec: UMASpec = UMA_S,
) -> None:
    """Fill preallocated Conv1 inputs without an edgewise staging tensor."""
    edge_index = compact_indices(edge_index, name="edge_index")
    spec = canonicalize_uma_spec(spec)
    specifications = (
        ("x_full", x_full, torch.float32, 3),
        ("edge_index", edge_index, torch.int32, 2),
        ("wigner_flat", wigner_flat, torch.float32, 2),
        ("radial", radial, torch.float32, 2),
        ("m0", m0, torch.float32, 2),
        ("m1", m1, torch.float32, 2),
        ("m2", m2, torch.float32, 2),
    )
    for name, tensor, dtype, ndim in specifications:
        _validate_tensor(tensor, name=name, dtype=dtype, ndim=ndim)

    edges = int(edge_index.shape[1])
    nodes = int(x_full.shape[0])
    expected_shapes = (
        ("x_full", x_full, (nodes, spec.full_rows, spec.sphere_channels)),
        ("edge_index", edge_index, (2, edges)),
        ("wigner_flat", wigner_flat, (edges, spec.compact_wigner_width)),
        ("radial", radial, (edges, spec.conv1_radial_width)),
        ("m0", m0, (edges, spec.conv1_input_widths[0])),
        ("m1", m1, (edges, spec.conv1_input_widths[1])),
        ("m2", m2, (edges, spec.conv1_input_widths[2])),
    )
    for name, tensor, expected in expected_shapes:
        if tuple(tensor.shape) != expected:
            raise ValueError(f"{name} must have shape {list(expected)}")
    if edges <= 0:
        raise ValueError("the producer forward requires at least one edge")
    if nodes <= 0:
        raise ValueError("x_full must contain at least one node")

    device = x_full.device
    for name, tensor, _, _ in specifications:
        if tensor.device != device:
            raise ValueError("all producer-forward tensors must share a CUDA device")
        _validate_alignment(
            tensor,
            name=name,
            alignment=4 if name == "edge_index" else _ALIGNMENT,
        )

    reason = _availability_reason(device)
    if reason is not None:
        raise RuntimeError(reason)

    # Split the public [2,E] index into zero-copy stride-one views. Keeping the
    # row pitch out of CuTe's layout key lets one artifact serve every edge count.
    source_index, target_index = edge_index.detach().unbind(0)
    runtime_tensors = (
        x_full.detach(),
        source_index,
        target_index,
        wigner_flat.detach(),
        radial.detach(),
        m0,
        m1,
        m2,
    )

    with torch.cuda.device(device):
        compiled = _get_compiled(_compile_key(runtime_tensors, spec))
        stream = torch.cuda.current_stream(device)
        compiled(*runtime_tensors, CUstream(stream.cuda_stream))


def run_wigner_conv1_forward(
    x_full: torch.Tensor,
    edge_index: torch.Tensor,
    wigner_flat: torch.Tensor,
    radial: torch.Tensor,
    *,
    spec: UMASpec = UMA_S,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Allocate outputs for direct kernel benchmarks outside compiled models."""
    spec = canonicalize_uma_spec(spec)
    edges = edge_index.shape[1]
    widths = spec.conv1_input_widths
    m0 = x_full.new_empty((edges, widths[0]))
    m1 = x_full.new_empty((edges, widths[1]))
    m2 = x_full.new_empty((edges, widths[2]))
    run_wigner_conv1_forward_out(
        x_full,
        edge_index,
        wigner_flat,
        radial,
        m0,
        m1,
        m2,
        spec=spec,
    )
    return m0, m1, m2


__all__ = [
    "run_wigner_conv1_forward",
    "run_wigner_conv1_forward_out",
]
