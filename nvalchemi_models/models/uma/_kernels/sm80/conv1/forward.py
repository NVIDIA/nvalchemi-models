# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""SM80 BF16x6 forward kernels for registered UMA Conv1 specs.

UMA-S uses an interleaved HMMA visitor with private queue state and a preceding
queue-reset launch. Frozen plans retain its native weight layout. The generic kernel below retains UMA-M's established
gate-affinity ownership using native Ampere
``mma.sync`` and ``cp.async`` machinery. One persistent CTA owns one 64-row
tile and one gate bundle. It computes the gate first, then only the real and
complex paths that consume that gate, writing the final activated output and
adjoint auxiliary state directly.

The gate and complex Gaussian common terms use lane-private paired shared
scratch. The established float4 epilogue remains unchanged for Ampere's
coalesced stores.
There is no PyTorch, Triton, cuBLAS, or SM90 fallback.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass
from typing import Any

import torch

from nvalchemi_models._kernels.fastf32._compilation import compile_kernel
from nvalchemi_models._kernels.fastf32.runtime import CUTE_AVAILABLE, _validate_tensor
from nvalchemi_models.models.uma._kernels.conv1 import (
    DEFAULT_CONV1_FORWARD_CTA_CAP_PER_SM,
    DEFAULT_CONV1_SCHEDULER_POLICY,
    CTACapPerSM,
    SchedulerPolicy,
)
from nvalchemi_models.models.uma._kernels.sm80.conv1.common import (
    _IMPORT_ERROR,
    _PAIR_SCRATCH_STAGES,
    _PATH_WIDTH,
    _THREADS,
    _TILE_M,
    _TILE_N,
    _device_index,
    _empty_row_tiles,
    _fake_tensor,
    _require_sm80,
    _sm_count,
    _tensor3,
    _validate_bias,
    _validate_row_matrices,
    _validate_runtime_options,
    _validate_spec,
    _validate_weights,
    _weight_views,
)
from nvalchemi_models.models.uma._kernels.spec import UMA_S, UMASpec, get_uma_spec

if CUTE_AVAILABLE and _IMPORT_ERROR is None:
    import cutlass
    import cutlass.cute as cute
    import cutlass.memory
    import cutlass.utils as cutlass_utils
    from cuda.bindings.driver import CUstream
    from cutlass.cute.runtime import make_fake_stream

    from nvalchemi_models._kernels.fastf32.bf16x6.decomposition import (
        split_fp32_pair,
    )
    from nvalchemi_models.models.uma._kernels.sm80.conv1.common import (
        _add_hmma_float2_tile,
        _copy_hmma_float2_tile,
        _Sm80Conv1M0Gemm,
        make_bf16_tiled_mma,
    )


@dataclass(frozen=True, slots=True)
class _CompileKey:
    device_index: int
    architecture: tuple[int, int]
    spec_key: str
    predicated_rows: bool
    route_count: int
    uses_row_descriptors: bool
    all_tiles_full: bool
    max_active_ctas: int
    cta_cap_per_sm: int
    layouts: tuple[tuple[int, ...], ...]


_LOCK = threading.RLock()
_CACHE: dict[_CompileKey, Any] = {}


if CUTE_AVAILABLE and _IMPORT_ERROR is None:

    @cutlass.dsl_user_op
    def _sigmoid(
        value: cutlass.Float32,
        *,
        loc: Any = None,
        ip: Any = None,
    ) -> cutlass.Float32:
        one = cutlass.Float32(1.0)
        return one / (one + cute.math.exp(-value, loc=loc, ip=ip))

    class _Sm80GateBundledConv1Forward(_Sm80Conv1M0Gemm):
        """Persistent BM64 gate-affinity visitor for all Conv1 forward paths."""

        def __init__(
            self,
            *,
            spec: UMASpec = UMA_S,
            predicated_rows: bool,
            route_count: int = 1,
            uses_row_descriptors: bool = False,
            max_active_ctas: int,
            cta_cap_per_sm: int,
        ) -> None:
            super().__init__(
                spec=spec,
                direction="forward",
                predicated_rows=predicated_rows,
                max_active_ctas=max_active_ctas,
                cta_cap_per_sm=cta_cap_per_sm,
            )
            gate_bundles = spec.conv1_gate_bundles
            if not gate_bundles or any(len(tasks) != 4 for tasks in gate_bundles):
                raise ValueError("SM80 Conv1 requires exactly four tasks per gate bundle")

            self.gate_bundles = gate_bundles
            self.stages = _PAIR_SCRATCH_STAGES
            self.route_count = route_count
            self.uses_row_descriptors = uses_row_descriptors
            self.packed_blocks = spec.conv1_packed_weight_blocks
            self.gate_bundle_count = len(gate_bundles)
            self.bundle_task_count = len(gate_bundles[0])
            self.input_widths = spec.conv1_input_widths
            self.raw_output_widths = spec.conv1_raw_output_widths
            self.activated_width = spec.conv1_activated_width
            self.auxiliary_width = spec.conv1_auxiliary_width
            self.m0_input_blocks = self.input_widths[0] // _PATH_WIDTH
            self.raw_block_begins = spec.conv1_raw_block_offsets
            self.complex_input_blocks = tuple(
                width // (2 * _PATH_WIDTH) for width in self.input_widths[1:]
            )
            self.complex_output_blocks = tuple(
                width // (2 * _PATH_WIDTH) for width in self.raw_output_widths[1:]
            )
            self.max_complex_input_blocks = max(self.complex_input_blocks)
            complex_weight_ranges = spec.conv1_weight_block_ranges[1:]
            self.complex_weight_begins = tuple(start for start, _end in complex_weight_ranges)
            self.complex_term_weight_blocks = tuple(
                (end - start) // 3 for start, end in complex_weight_ranges
            )

        def _bundle_scheduler(
            self,
            row_tiles: cutlass.Int32,
        ) -> tuple[
            cutlass_utils.PersistentTileSchedulerParams,
            tuple[Any, ...],
        ]:
            params = cutlass_utils.PersistentTileSchedulerParams(
                (self.gate_bundle_count, row_tiles, 1),
                (1, 1, 1),
            )
            # Each scheduler tile owns one complete gate-affinity bundle.
            work_tiles = row_tiles * self.gate_bundle_count
            visits = cute.ceil_div(work_tiles, self.max_active_ctas)
            grid = (1, 1, cute.ceil_div(work_tiles, visits))
            return params, grid

        @cute.jit
        def __call__(
            self,
            mA0: cute.Tensor,
            mA1: cute.Tensor,
            mA2: cute.Tensor,
            mB0: cute.Tensor,
            mB1: cute.Tensor,
            mB2: cute.Tensor,
            mBias: cute.Tensor,
            mOutput: cute.Tensor,
            mAux: cute.Tensor,
            mRowTiles: cute.Tensor,
            stream: CUstream,
        ) -> None:
            tiled_mma = make_bf16_tiled_mma()
            b_layout, b_swizzle = self._make_smem_layout_b()
            c_layout = self._make_smem_layout_c()
            tiled_copy_b = self._make_gmem_tiled_copy_b()
            tiled_copy_c = self._make_gmem_tiled_copy_c()
            ldmatrix_atom = cute.make_copy_atom(
                cute.nvgpu.warp.LdMatrix8x8x16bOp(False, 4),
                cutlass.BFloat16,
            )
            tiled_copy_s2r_b = cute.make_tiled_copy_B(
                ldmatrix_atom,
                tiled_mma,
            )
            scratch_pairs_per_thread = _TILE_M * _TILE_N // _THREADS // 2
            scratch_pair_layout = cute.make_layout(
                (_THREADS, scratch_pairs_per_thread, 2),
                stride=(2, _THREADS * 2, 1),
            )

            @cute.struct
            class SharedStorageB:
                b0: cute.struct.Align[
                    cute.struct.MemRange[
                        cutlass.BFloat16,
                        cute.cosize(b_layout),
                    ],
                    16,
                ]
                b1: cute.struct.Align[
                    cute.struct.MemRange[
                        cutlass.BFloat16,
                        cute.cosize(b_layout),
                    ],
                    16,
                ]
                b2: cute.struct.Align[
                    cute.struct.MemRange[
                        cutlass.BFloat16,
                        cute.cosize(b_layout),
                    ],
                    16,
                ]
                scratch: cute.struct.Align[
                    cute.struct.MemRange[
                        cutlass.Float32,
                        cute.cosize(scratch_pair_layout),
                    ],
                    16,
                ]

            @cute.struct
            class SharedStorageC:
                c: cute.struct.Align[
                    cute.struct.MemRange[
                        cutlass.Float32,
                        cute.cosize(c_layout),
                    ],
                    16,
                ]

            self.shared_storage_b = SharedStorageB
            self.shared_storage_c = SharedStorageC
            # R=1 uses the original implicit contiguous row schedule.
            if cutlass.const_expr(self.uses_row_descriptors):
                row_tiles = mRowTiles.shape[0]
            else:
                row_tiles = cute.ceil_div(mA0.shape[0], _TILE_M)
            scheduler_params, grid = self._bundle_scheduler(row_tiles)
            self.kernel(
                mA0,
                mA1,
                mA2,
                mB0,
                mB1,
                mB2,
                mBias,
                mOutput,
                mAux,
                mRowTiles,
                tiled_mma,
                tiled_copy_b,
                tiled_copy_c,
                tiled_copy_s2r_b,
                b_layout,
                b_swizzle,
                c_layout,
                scratch_pair_layout,
                scheduler_params,
            ).launch(
                grid=grid,
                block=[_THREADS, 1, 1],
                min_blocks_per_mp=self.cta_cap_per_sm,
                stream=stream,
            )

        @cute.jit
        def _load_shared_tile(
            self,
            tiled_copy_c: cute.TiledCopy,
            sC: cute.Tensor,
        ) -> cute.Tensor:
            """Load the reordered shared tile in coalesced copy ownership."""
            tidx, _, _ = cute.arch.thread_idx()
            thr_copy_c = tiled_copy_c.get_slice(tidx)
            tCsC_epilogue = thr_copy_c.partition_S(sC)
            fragment = cute.make_fragment_like(tCsC_epilogue)
            cute.autovec_copy(tCsC_epilogue, fragment)
            return fragment

        @cute.jit
        def _reorder_tile(
            self,
            tiled_mma: cute.TiledMma,
            tiled_copy_c: cute.TiledCopy,
            sC: cute.Tensor,
            accumulators: cute.Tensor,
        ) -> cute.Tensor:
            """Move MMA-C ownership through shared memory to float4 ownership."""
            tidx, _, _ = cute.arch.thread_idx()
            thr_mma = tiled_mma.get_slice(tidx)
            tCsC_mma = thr_mma.partition_C(sC)
            cute.autovec_copy(accumulators, tCsC_mma)
            cute.arch.sync_threads()
            return self._load_shared_tile(tiled_copy_c, sC)

        @cute.jit
        def _row_predicate(
            self,
            tensor_view: cute.Tensor,
            tiled_copy_c: cute.TiledCopy,
            row_tile: cutlass.Int32,
        ) -> cute.Tensor:
            """Build the tail predicate in coalesced copy ownership."""
            tidx, _, _ = cute.arch.thread_idx()
            thr_copy_c = tiled_copy_c.get_slice(tidx)
            coords = cute.make_identity_tensor(tensor_view.shape)
            coord_tile = cute.local_tile(
                coords,
                self.cta_tiler,
                (row_tile, 0, None, 0),
                proj=(1, 1, None),
            )
            tCc = thr_copy_c.partition_S(coord_tile)
            predicate = cute.make_rmem_tensor(
                cute.make_layout(
                    (
                        tCc.shape[0][1],
                        cute.size(tCc, mode=[1]),
                        cute.size(tCc, mode=[2]),
                    ),
                    stride=(cute.size(tCc, mode=[1]), 1, 0),
                ),
                cutlass.Boolean,
            )
            for rest_v in range(predicate.shape[0]):
                for m_idx in range(predicate.shape[1]):
                    predicate[rest_v, m_idx, 0] = cute.elem_less(
                        tCc[(0, rest_v), m_idx, 0][0],
                        tensor_view.shape[0],
                    )
            return predicate

        @cute.jit
        def _load_row_tile(
            self,
            mSource: cute.Tensor,
            source_block: cutlass.Int32,
            tiled_copy_c: cute.TiledCopy,
            row_tile: cutlass.Int32,
            fragment_template: cute.Tensor,
        ) -> cute.Tensor:
            """Vector-load one contiguous 128-wide row tile."""
            tidx, _, _ = cute.arch.thread_idx()
            thr_copy_c = tiled_copy_c.get_slice(tidx)
            source_offset = source_block * _PATH_WIDTH
            aligned_source_offset = cute.assume(source_offset, divby=4)
            source_view = cute.make_tensor(
                mSource.iterator + aligned_source_offset,
                cute.make_layout(
                    (mSource.shape[0], _TILE_N, 1),
                    stride=(mSource.shape[1], 1, 0),
                ),
            )
            source_tile = cute.local_tile(
                source_view,
                self.cta_tiler,
                (row_tile, 0, None, 0),
                proj=(1, 1, None),
            )
            tCgSource = thr_copy_c.partition_S(source_tile)
            # Arithmetic uses the canonical shared-C epilogue layout.  Global
            # source fragments have a different compact iterator order, so let
            # the tiled copy perform the logical source-to-C permutation.
            fragment = cute.make_fragment_like(fragment_template)
            if cutlass.const_expr(self.predicated_rows):
                fragment.fill(0.0)
                predicate = self._row_predicate(
                    source_view,
                    tiled_copy_c,
                    row_tile,
                )
                for _rest_v in range(predicate.shape[0]):
                    for n_idx in range(predicate.shape[2]):
                        cute.copy(
                            tiled_copy_c,
                            tCgSource[None, None, n_idx],
                            fragment[None, None, n_idx],
                            pred=predicate[None, None, n_idx],
                        )
            else:
                cute.copy(tiled_copy_c, tCgSource, fragment)
            return fragment

        @cute.jit
        def _load_bias_vector(
            self,
            mBias: cute.Tensor,
            raw_output_block: cutlass.Int32,
        ) -> cute.Tensor:
            """Load one float4 bias vector for this copy thread."""
            tidx, _, _ = cute.arch.thread_idx()
            bias_offset = raw_output_block * _PATH_WIDTH
            channel_base = (tidx % (_TILE_N // 4)) * 4
            aligned_bias_offset = cute.assume(
                bias_offset + channel_base,
                divby=4,
            )
            bias = cute.make_rmem_tensor(
                cute.make_layout(4),
                cutlass.Float32,
            )
            for value_idx in cutlass.range_constexpr(4):
                bias[value_idx] = mBias[aligned_bias_offset + value_idx]
            return bias

        @cute.jit
        def _store_copy_tile(
            self,
            mDestination: cute.Tensor,
            destination_block: cutlass.Int32,
            tiled_copy_c: cute.TiledCopy,
            fragment: cute.Tensor,
            row_tile: cutlass.Int32,
        ) -> None:
            """Vector-store one copy-owned fragment with row-tail guards."""
            tidx, _, _ = cute.arch.thread_idx()
            thr_copy_c = tiled_copy_c.get_slice(tidx)

            destination_offset = destination_block * _PATH_WIDTH
            aligned_destination_offset = cute.assume(
                destination_offset,
                divby=4,
            )
            destination_view = cute.make_tensor(
                mDestination.iterator + aligned_destination_offset,
                cute.make_layout(
                    (mDestination.shape[0], _TILE_N, 1),
                    stride=(mDestination.shape[1], 1, 0),
                ),
            )
            destination_coord = (row_tile, 0, None, 0)
            gDestination = cute.local_tile(
                destination_view,
                self.cta_tiler,
                destination_coord,
                proj=(1, 1, None),
            )

            tCgC_epilogue = thr_copy_c.partition_D(gDestination)

            if cutlass.const_expr(self.predicated_rows):
                predicate = self._row_predicate(
                    destination_view,
                    tiled_copy_c,
                    row_tile,
                )
                for _rest_v in range(predicate.shape[0]):
                    for n_idx in range(predicate.shape[2]):
                        cute.copy(
                            tiled_copy_c,
                            fragment[None, None, n_idx],
                            tCgC_epilogue[None, None, n_idx],
                            pred=predicate[None, None, n_idx],
                        )
            else:
                cute.copy(tiled_copy_c, fragment, tCgC_epilogue)

            # The next task may immediately repurpose the B/C shared union.
            cute.arch.sync_threads()

        @cute.jit
        def _store_real_epilogue(
            self,
            mBias: cute.Tensor,
            mOutput: cute.Tensor,
            mAux: cute.Tensor,
            raw_output_block: cutlass.Int32,
            tiled_mma: cute.TiledMma,
            tiled_copy_c: cute.TiledCopy,
            sC: cute.Tensor,
            sScratchPairs: cute.Tensor,
            accumulators: cute.Tensor,
            row_tile: cutlass.Int32,
        ) -> None:
            """Apply biased GateActivation in coalesced copy ownership."""
            tidx, _, _ = cute.arch.thread_idx()
            fragment = self._reorder_tile(
                tiled_mma,
                tiled_copy_c,
                sC,
                accumulators,
            )
            bias = self._load_bias_vector(
                mBias,
                raw_output_block,
            )
            flat_layout = cute.make_layout(cute.size(fragment))
            flat_fragment = cute.make_tensor(fragment.iterator, flat_layout)
            for value_idx in cutlass.range_constexpr(cute.size(flat_fragment)):
                flat_fragment[value_idx] += bias[value_idx % 4]

            if raw_output_block < self.gate_bundle_count:
                for value_idx in cutlass.range_constexpr(cute.size(flat_fragment)):
                    flat_fragment[value_idx] = _sigmoid(flat_fragment[value_idx])
                # The following real task has identical copy ownership, so it
                # can reuse this gate without another global-memory read.
                for pair_idx in cutlass.range_constexpr(cute.size(flat_fragment) // 2):
                    value_idx = pair_idx * 2
                    sScratchPairs[tidx, pair_idx, 0] = flat_fragment[value_idx]
                    sScratchPairs[tidx, pair_idx, 1] = flat_fragment[value_idx + 1]
                self._store_copy_tile(
                    mAux,
                    raw_output_block,
                    tiled_copy_c,
                    fragment,
                    row_tile,
                )
            elif raw_output_block == self.gate_bundle_count:
                # Save the derivative first, then reload the raw accumulator
                # from sC. This avoids keeping a second 64-float fragment live.
                for value_idx in cutlass.range_constexpr(cute.size(flat_fragment)):
                    value = flat_fragment[value_idx]
                    sigmoid = _sigmoid(value)
                    flat_fragment[value_idx] = sigmoid * (
                        cutlass.Float32(1.0) + value * (cutlass.Float32(1.0) - sigmoid)
                    )
                self._store_copy_tile(
                    mAux,
                    cutlass.Int32(self.gate_bundle_count),
                    tiled_copy_c,
                    fragment,
                    row_tile,
                )
                fragment = self._load_shared_tile(tiled_copy_c, sC)
                flat_fragment = cute.make_tensor(
                    fragment.iterator,
                    flat_layout,
                )
                for value_idx in cutlass.range_constexpr(cute.size(flat_fragment)):
                    value = flat_fragment[value_idx] + bias[value_idx % 4]
                    flat_fragment[value_idx] = value * _sigmoid(value)
                self._store_copy_tile(
                    mOutput,
                    cutlass.Int32(0),
                    tiled_copy_c,
                    fragment,
                    row_tile,
                )
            else:
                for pair_idx in cutlass.range_constexpr(cute.size(flat_fragment) // 2):
                    value_idx = pair_idx * 2
                    flat_fragment[value_idx] *= sScratchPairs[tidx, pair_idx, 0]
                    flat_fragment[value_idx + 1] *= sScratchPairs[tidx, pair_idx, 1]
                self._store_copy_tile(
                    mOutput,
                    raw_output_block - self.gate_bundle_count,
                    tiled_copy_c,
                    fragment,
                    row_tile,
                )

        @cute.jit
        def _store_complex_epilogue(
            self,
            mOutput: cute.Tensor,
            mAux: cute.Tensor,
            output_block: cutlass.Int32,
            bundle: cutlass.Int32,
            gaussian_term: cutlass.Int32,
            tiled_mma: cute.TiledMma,
            tiled_copy_c: cute.TiledCopy,
            sC: cute.Tensor,
            sScratchPairs: cute.Tensor,
            accumulators: cute.Tensor,
            row_tile: cutlass.Int32,
        ) -> None:
            """Combine Gaussian common and gate in float4 copy ownership."""
            tidx, _, _ = cute.arch.thread_idx()
            fragment = self._reorder_tile(
                tiled_mma,
                tiled_copy_c,
                sC,
                accumulators,
            )
            flat_layout = cute.make_layout(cute.size(fragment))
            flat_fragment = cute.make_tensor(fragment.iterator, flat_layout)
            for pair_idx in cutlass.range_constexpr(cute.size(flat_fragment) // 2):
                value_idx = pair_idx * 2
                value0 = sScratchPairs[tidx, pair_idx, 0]
                value1 = sScratchPairs[tidx, pair_idx, 1]
                if gaussian_term == 1:
                    value0 -= flat_fragment[value_idx]
                    value1 -= flat_fragment[value_idx + 1]
                else:
                    value0 += flat_fragment[value_idx]
                    value1 += flat_fragment[value_idx + 1]
                flat_fragment[value_idx] = value0
                flat_fragment[value_idx + 1] = value1

            gate = self._load_row_tile(
                mAux,
                bundle,
                tiled_copy_c,
                row_tile,
                fragment,
            )
            flat_gate = cute.make_tensor(gate.iterator, flat_layout)
            for value_idx in cutlass.range_constexpr(cute.size(flat_fragment)):
                flat_fragment[value_idx] *= flat_gate[value_idx]
            self._store_copy_tile(
                mOutput,
                output_block,
                tiled_copy_c,
                fragment,
                row_tile,
            )

        @cute.jit
        def _run_real_task(
            self,
            mA0: cute.Tensor,
            mB0: cute.Tensor,
            mB1: cute.Tensor,
            mB2: cute.Tensor,
            mBias: cute.Tensor,
            mOutput: cute.Tensor,
            mAux: cute.Tensor,
            tiled_mma: cute.TiledMma,
            tiled_copy_b: cute.TiledCopy,
            tiled_copy_c: cute.TiledCopy,
            tiled_copy_s2r_b: cute.TiledCopy,
            sB0: cute.Tensor,
            sB1: cute.Tensor,
            sB2: cute.Tensor,
            sC: cute.Tensor,
            sScratchPairs: cute.Tensor,
            row_tile: cutlass.Int32,
            bundle: cutlass.Int32,
            output_block: cutlass.Int32,
            row_tiles: cutlass.Int32,
        ) -> None:
            """Compute and apply one biased real-m0 output path."""
            tidx, _, _ = cute.arch.thread_idx()
            thr_mma = tiled_mma.get_slice(tidx)
            tCsB0 = thr_mma.partition_B(sB0)
            tCsB1 = thr_mma.partition_B(sB1)
            tCsB2 = thr_mma.partition_B(sB2)
            tCrB0 = tiled_mma.make_fragment_B(tCsB0[None, None, None, 0])
            tCrB1 = tiled_mma.make_fragment_B(tCsB1[None, None, None, 0])
            tCrB2 = tiled_mma.make_fragment_B(tCsB2[None, None, None, 0])

            thr_copy_s2r_b = tiled_copy_s2r_b.get_slice(tidx)
            tCsB0_copy = thr_copy_s2r_b.partition_S(sB0)
            tCsB1_copy = thr_copy_s2r_b.partition_S(sB1)
            tCsB2_copy = thr_copy_s2r_b.partition_S(sB2)
            tCrB0_copy = thr_copy_s2r_b.retile(tCrB0)
            tCrB1_copy = thr_copy_s2r_b.retile(tCrB1)
            tCrB2_copy = thr_copy_s2r_b.retile(tCrB2)

            thr_copy_b = tiled_copy_b.get_slice(tidx)
            tBsB0 = thr_copy_b.partition_D(sB0)
            tBsB1 = thr_copy_b.partition_D(sB1)
            tBsB2 = thr_copy_b.partition_D(sB2)

            source_template = cute.make_tensor(
                mA0.iterator,
                cute.make_layout(
                    (mA0.shape[0], _PATH_WIDTH, 1),
                    stride=(self.input_widths[0], 1, 0),
                ),
            )
            source_template_tile = cute.local_tile(
                source_template,
                self.cta_tiler,
                (0, 0, None, 0),
                proj=(1, None, 1),
            )
            first_source_tile = thr_mma.partition_A(source_template_tile)[(None, None, None, 0)]
            tArA0 = tiled_mma.make_fragment_A(first_source_tile)
            tArA1 = tiled_mma.make_fragment_A(first_source_tile)
            tArA2 = tiled_mma.make_fragment_A(first_source_tile)
            tArA_raw = cute.make_rmem_tensor_like(tArA0, cutlass.Float32)
            num_k_blocks = cute.size(tArA0, mode=[2])

            output_template = cute.make_tensor(
                mOutput.iterator,
                cute.make_layout(
                    (mOutput.shape[0], _TILE_N, 1),
                    stride=(self.activated_width, 1, 0),
                ),
            )
            output_template_tile = cute.local_tile(
                output_template,
                self.cta_tiler,
                (0, 0, None, 0),
                proj=(1, 1, None),
            )
            accumulators = tiled_mma.make_fragment_C(thr_mma.partition_C(output_template_tile))
            accumulators.fill(0.0)

            source_coords = cute.make_identity_tensor(source_template.shape)
            gSource_coords = cute.local_tile(
                source_coords,
                self.cta_tiler,
                (row_tile, 0, None, 0),
                proj=(1, None, 1),
            )
            tApSource = thr_mma.partition_A(gSource_coords)
            prefetch_count = min(self.stages - 1, self.k_tile_count)

            for reduction_block in cutlass.range(
                self.m0_input_blocks,
                unroll=1,
            ):
                source_offset = reduction_block * _PATH_WIDTH
                aligned_source_offset = cute.assume(source_offset, divby=4)
                source_view = cute.make_tensor(
                    mA0.iterator + aligned_source_offset,
                    cute.make_layout(
                        (mA0.shape[0], _PATH_WIDTH, 1),
                        stride=(self.input_widths[0], 1, 0),
                    ),
                )
                gSource = cute.local_tile(
                    source_view,
                    self.cta_tiler,
                    (row_tile, 0, None, 0),
                    proj=(1, None, 1),
                )
                tAgSource = thr_mma.partition_A(gSource)

                weight_index = output_block * self.m0_input_blocks + reduction_block
                group_offset = weight_index * (_PATH_WIDTH * _PATH_WIDTH)
                aligned_group_offset = cute.assume(group_offset, divby=8)
                weight_layout = cute.make_layout(
                    (_PATH_WIDTH, _PATH_WIDTH),
                    stride=(_PATH_WIDTH, 1),
                )
                b0_view = cute.make_tensor(
                    mB0.iterator + aligned_group_offset,
                    weight_layout,
                )
                b1_view = cute.make_tensor(
                    mB1.iterator + aligned_group_offset,
                    weight_layout,
                )
                b2_view = cute.make_tensor(
                    mB2.iterator + aligned_group_offset,
                    weight_layout,
                )
                gB0_all = cute.local_tile(
                    b0_view,
                    self.cta_tiler,
                    (0, 0, None),
                    proj=(None, 1, 1),
                )
                gB1_all = cute.local_tile(
                    b1_view,
                    self.cta_tiler,
                    (0, 0, None),
                    proj=(None, 1, 1),
                )
                gB2_all = cute.local_tile(
                    b2_view,
                    self.cta_tiler,
                    (0, 0, None),
                    proj=(None, 1, 1),
                )
                tBgB0_all = thr_copy_b.partition_S(gB0_all)
                tBgB1_all = thr_copy_b.partition_S(gB1_all)
                tBgB2_all = thr_copy_b.partition_S(gB2_all)

                for prefetch in cutlass.range_constexpr(prefetch_count):
                    cute.copy(
                        tiled_copy_b,
                        tBgB0_all[None, None, None, prefetch],
                        tBsB0[None, None, None, prefetch],
                    )
                    cute.copy(
                        tiled_copy_b,
                        tBgB1_all[None, None, None, prefetch],
                        tBsB1[None, None, None, prefetch],
                    )
                    cute.copy(
                        tiled_copy_b,
                        tBgB2_all[None, None, None, prefetch],
                        tBsB2[None, None, None, prefetch],
                    )
                    cute.arch.cp_async_commit_group()

                next_k_tile = prefetch_count
                read_stage = 0
                write_stage = prefetch_count % self.stages
                for k_tile in cutlass.range_constexpr(self.k_tile_count):
                    if cutlass.const_expr(self.predicated_rows):
                        if row_tile == row_tiles - 1:
                            tArA_raw.fill(0.0)
                            source_tile = tAgSource[(None, None, None, k_tile)]
                            source_coord_tile = tApSource[(None, None, None, k_tile)]
                            for value_idx in cutlass.range_constexpr(cute.size(tArA_raw)):
                                fragment_coord = cute.idx2crd(
                                    value_idx,
                                    tArA_raw.shape,
                                )
                                global_coord = source_coord_tile[fragment_coord]
                                if global_coord[0] < mA0.shape[0]:
                                    tArA_raw[fragment_coord] = source_tile[fragment_coord]
                        else:
                            _copy_hmma_float2_tile(
                                tAgSource[(None, None, None, k_tile)],
                                tArA_raw,
                            )
                    else:
                        _copy_hmma_float2_tile(
                            tAgSource[(None, None, None, k_tile)],
                            tArA_raw,
                        )

                    for k_block in cutlass.range_constexpr(num_k_blocks):
                        a_coord = (None, None, k_block)
                        raw_slice = tArA_raw[a_coord]
                        a0_slice = tArA0[a_coord]
                        a1_slice = tArA1[a_coord]
                        a2_slice = tArA2[a_coord]
                        for pair_idx in cutlass.range_constexpr(cute.size(a0_slice) // 2):
                            value_idx0 = pair_idx * 2
                            value_idx1 = value_idx0 + 1
                            fragment_coord0 = cute.idx2crd(
                                value_idx0,
                                a0_slice.shape,
                            )
                            fragment_coord1 = cute.idx2crd(
                                value_idx1,
                                a0_slice.shape,
                            )
                            p00, p01, p10, p11, p20, p21 = split_fp32_pair(
                                raw_slice[fragment_coord0],
                                raw_slice[fragment_coord1],
                            )
                            a0_slice[fragment_coord0] = p00
                            a0_slice[fragment_coord1] = p01
                            a1_slice[fragment_coord0] = p10
                            a1_slice[fragment_coord1] = p11
                            a2_slice[fragment_coord0] = p20
                            a2_slice[fragment_coord1] = p21

                    pending_groups = min(
                        prefetch_count,
                        self.k_tile_count - k_tile,
                    )
                    cute.arch.cp_async_wait_group(pending_groups - 1)
                    cute.arch.sync_threads()

                    for k_block in cutlass.range_constexpr(num_k_blocks):
                        cute.copy(
                            tiled_copy_s2r_b,
                            tCsB0_copy[
                                None,
                                None,
                                k_block,
                                read_stage,
                            ],
                            tCrB0_copy[None, None, k_block],
                        )
                        cute.copy(
                            tiled_copy_s2r_b,
                            tCsB1_copy[
                                None,
                                None,
                                k_block,
                                read_stage,
                            ],
                            tCrB1_copy[None, None, k_block],
                        )
                        cute.copy(
                            tiled_copy_s2r_b,
                            tCsB2_copy[
                                None,
                                None,
                                k_block,
                                read_stage,
                            ],
                            tCrB2_copy[None, None, k_block],
                        )

                    cute.arch.sync_threads()
                    if next_k_tile < self.k_tile_count:
                        cute.copy(
                            tiled_copy_b,
                            tBgB0_all[
                                None,
                                None,
                                None,
                                next_k_tile,
                            ],
                            tBsB0[None, None, None, write_stage],
                        )
                        cute.copy(
                            tiled_copy_b,
                            tBgB1_all[
                                None,
                                None,
                                None,
                                next_k_tile,
                            ],
                            tBsB1[None, None, None, write_stage],
                        )
                        cute.copy(
                            tiled_copy_b,
                            tBgB2_all[
                                None,
                                None,
                                None,
                                next_k_tile,
                            ],
                            tBsB2[None, None, None, write_stage],
                        )
                        cute.arch.cp_async_commit_group()
                        next_k_tile += 1
                        write_stage = (write_stage + 1) % self.stages

                    for k_block in cutlass.range_constexpr(num_k_blocks):
                        a_coord = (None, None, k_block)
                        # Preserve the production six-product summation order.
                        cute.gemm(
                            tiled_mma,
                            accumulators,
                            tArA2[a_coord],
                            tCrB0[None, None, k_block],
                            accumulators,
                        )
                        cute.gemm(
                            tiled_mma,
                            accumulators,
                            tArA1[a_coord],
                            tCrB1[None, None, k_block],
                            accumulators,
                        )
                        cute.gemm(
                            tiled_mma,
                            accumulators,
                            tArA0[a_coord],
                            tCrB2[None, None, k_block],
                            accumulators,
                        )
                        cute.gemm(
                            tiled_mma,
                            accumulators,
                            tArA1[a_coord],
                            tCrB0[None, None, k_block],
                            accumulators,
                        )
                        cute.gemm(
                            tiled_mma,
                            accumulators,
                            tArA0[a_coord],
                            tCrB1[None, None, k_block],
                            accumulators,
                        )
                        cute.gemm(
                            tiled_mma,
                            accumulators,
                            tArA0[a_coord],
                            tCrB0[None, None, k_block],
                            accumulators,
                        )
                    read_stage = (read_stage + 1) % self.stages

                cute.arch.cp_async_wait_group(0)
                cute.arch.sync_threads()

            accumulators.store(accumulators.load())
            self._store_real_epilogue(
                mBias,
                mOutput,
                mAux,
                output_block,
                tiled_mma,
                tiled_copy_c,
                sC,
                sScratchPairs,
                accumulators,
                row_tile,
            )

        @cute.jit
        def _run_complex_task(
            self,
            mSource: cute.Tensor,
            mB0: cute.Tensor,
            mB1: cute.Tensor,
            mB2: cute.Tensor,
            mOutput: cute.Tensor,
            mAux: cute.Tensor,
            tiled_mma: cute.TiledMma,
            tiled_copy_b: cute.TiledCopy,
            tiled_copy_c: cute.TiledCopy,
            tiled_copy_s2r_b: cute.TiledCopy,
            sB0: cute.Tensor,
            sB1: cute.Tensor,
            sB2: cute.Tensor,
            sC: cute.Tensor,
            sScratchPairs: cute.Tensor,
            row_tile: cutlass.Int32,
            bundle: cutlass.Int32,
            raw_output_block: cutlass.Int32,
            local_output_block: cutlass.Int32,
            input_blocks: cutlass.Int32,
            weight_base: cutlass.Int32,
            term_weight_blocks: cutlass.Int32,
            complex_output_blocks: cutlass.Int32,
            row_tiles: cutlass.Int32,
        ) -> None:
            """Produce one gated real/imaginary pair with Gaussian 3M."""
            tidx, _, _ = cute.arch.thread_idx()
            thr_mma = tiled_mma.get_slice(tidx)
            tCsB0 = thr_mma.partition_B(sB0)
            tCsB1 = thr_mma.partition_B(sB1)
            tCsB2 = thr_mma.partition_B(sB2)
            tCrB0 = tiled_mma.make_fragment_B(tCsB0[None, None, None, 0])
            tCrB1 = tiled_mma.make_fragment_B(tCsB1[None, None, None, 0])
            tCrB2 = tiled_mma.make_fragment_B(tCsB2[None, None, None, 0])

            thr_copy_s2r_b = tiled_copy_s2r_b.get_slice(tidx)
            tCsB0_copy = thr_copy_s2r_b.partition_S(sB0)
            tCsB1_copy = thr_copy_s2r_b.partition_S(sB1)
            tCsB2_copy = thr_copy_s2r_b.partition_S(sB2)
            tCrB0_copy = thr_copy_s2r_b.retile(tCrB0)
            tCrB1_copy = thr_copy_s2r_b.retile(tCrB1)
            tCrB2_copy = thr_copy_s2r_b.retile(tCrB2)

            thr_copy_b = tiled_copy_b.get_slice(tidx)
            tBsB0 = thr_copy_b.partition_D(sB0)
            tBsB1 = thr_copy_b.partition_D(sB1)
            tBsB2 = thr_copy_b.partition_D(sB2)

            source_template = cute.make_tensor(
                mSource.iterator,
                cute.make_layout(
                    (mSource.shape[0], _PATH_WIDTH, 1),
                    stride=(mSource.shape[1], 1, 0),
                ),
            )
            source_template_tile = cute.local_tile(
                source_template,
                self.cta_tiler,
                (0, 0, None, 0),
                proj=(1, None, 1),
            )
            first_source_tile = thr_mma.partition_A(source_template_tile)[(None, None, None, 0)]
            tArA0 = tiled_mma.make_fragment_A(first_source_tile)
            tArA1 = tiled_mma.make_fragment_A(first_source_tile)
            tArA2 = tiled_mma.make_fragment_A(first_source_tile)
            tArA_raw = cute.make_rmem_tensor_like(tArA0, cutlass.Float32)
            num_k_blocks = cute.size(tArA0, mode=[2])

            output_template = cute.make_tensor(
                mOutput.iterator,
                cute.make_layout(
                    (mOutput.shape[0], _TILE_N, 1),
                    stride=(self.activated_width, 1, 0),
                ),
            )
            output_template_tile = cute.local_tile(
                output_template,
                self.cta_tiler,
                (0, 0, None, 0),
                proj=(1, 1, None),
            )
            accumulators = tiled_mma.make_fragment_C(thr_mma.partition_C(output_template_tile))
            source_coords = cute.make_identity_tensor(source_template.shape)
            gSource_coords = cute.local_tile(
                source_coords,
                self.cta_tiler,
                (row_tile, 0, None, 0),
                proj=(1, None, 1),
            )
            tApSource = thr_mma.partition_A(gSource_coords)
            prefetch_count = min(self.stages - 1, self.k_tile_count)

            # Production Gaussian order: common, subtractive, additive.
            for gaussian_term in cutlass.range(3, unroll=1):
                accumulators.fill(0.0)
                for reduction_block in cutlass.range(
                    self.max_complex_input_blocks,
                    unroll=1,
                ):
                    if reduction_block < input_blocks:
                        real_offset = reduction_block * _PATH_WIDTH
                        imag_offset = (input_blocks + reduction_block) * _PATH_WIDTH
                        source_layout = cute.make_layout(
                            (mSource.shape[0], _PATH_WIDTH, 1),
                            stride=(mSource.shape[1], 1, 0),
                        )
                        real_view = cute.make_tensor(
                            mSource.iterator + real_offset,
                            source_layout,
                        )
                        imag_view = cute.make_tensor(
                            mSource.iterator + imag_offset,
                            source_layout,
                        )
                        real_tile = cute.local_tile(
                            real_view,
                            self.cta_tiler,
                            (row_tile, 0, None, 0),
                            proj=(1, None, 1),
                        )
                        imag_tile = cute.local_tile(
                            imag_view,
                            self.cta_tiler,
                            (row_tile, 0, None, 0),
                            proj=(1, None, 1),
                        )
                        tAgReal = thr_mma.partition_A(real_tile)
                        tAgImag = thr_mma.partition_A(imag_tile)

                        weight_index = (
                            weight_base
                            + gaussian_term * term_weight_blocks
                            + local_output_block * input_blocks
                            + reduction_block
                        )
                        group_offset = weight_index * (_PATH_WIDTH * _PATH_WIDTH)
                        aligned_group_offset = cute.assume(
                            group_offset,
                            divby=8,
                        )
                        weight_layout = cute.make_layout(
                            (_PATH_WIDTH, _PATH_WIDTH),
                            stride=(_PATH_WIDTH, 1),
                        )
                        b0_view = cute.make_tensor(
                            mB0.iterator + aligned_group_offset,
                            weight_layout,
                        )
                        b1_view = cute.make_tensor(
                            mB1.iterator + aligned_group_offset,
                            weight_layout,
                        )
                        b2_view = cute.make_tensor(
                            mB2.iterator + aligned_group_offset,
                            weight_layout,
                        )
                        gB0_all = cute.local_tile(
                            b0_view,
                            self.cta_tiler,
                            (0, 0, None),
                            proj=(None, 1, 1),
                        )
                        gB1_all = cute.local_tile(
                            b1_view,
                            self.cta_tiler,
                            (0, 0, None),
                            proj=(None, 1, 1),
                        )
                        gB2_all = cute.local_tile(
                            b2_view,
                            self.cta_tiler,
                            (0, 0, None),
                            proj=(None, 1, 1),
                        )
                        tBgB0_all = thr_copy_b.partition_S(gB0_all)
                        tBgB1_all = thr_copy_b.partition_S(gB1_all)
                        tBgB2_all = thr_copy_b.partition_S(gB2_all)

                        for prefetch in cutlass.range_constexpr(prefetch_count):
                            cute.copy(
                                tiled_copy_b,
                                tBgB0_all[None, None, None, prefetch],
                                tBsB0[None, None, None, prefetch],
                            )
                            cute.copy(
                                tiled_copy_b,
                                tBgB1_all[None, None, None, prefetch],
                                tBsB1[None, None, None, prefetch],
                            )
                            cute.copy(
                                tiled_copy_b,
                                tBgB2_all[None, None, None, prefetch],
                                tBsB2[None, None, None, prefetch],
                            )
                            cute.arch.cp_async_commit_group()

                        next_k_tile = prefetch_count
                        read_stage = 0
                        write_stage = prefetch_count % self.stages
                        for k_tile in cutlass.range_constexpr(self.k_tile_count):
                            if cutlass.const_expr(self.predicated_rows):
                                if row_tile == row_tiles - 1:
                                    tArA_raw.fill(0.0)
                                    real_source_tile = tAgReal[(None, None, None, k_tile)]
                                    imag_source_tile = tAgImag[(None, None, None, k_tile)]
                                    source_coord_tile = tApSource[(None, None, None, k_tile)]
                                    for value_idx in cutlass.range_constexpr(cute.size(tArA_raw)):
                                        fragment_coord = cute.idx2crd(
                                            value_idx,
                                            tArA_raw.shape,
                                        )
                                        global_coord = source_coord_tile[fragment_coord]
                                        if global_coord[0] < mSource.shape[0]:
                                            value = real_source_tile[fragment_coord]
                                            if gaussian_term == 0:
                                                value += imag_source_tile[fragment_coord]
                                            elif gaussian_term == 1:
                                                value = imag_source_tile[fragment_coord]
                                            tArA_raw[fragment_coord] = value
                                else:
                                    if gaussian_term == 1:
                                        _copy_hmma_float2_tile(
                                            tAgImag[(None, None, None, k_tile)],
                                            tArA_raw,
                                        )
                                    else:
                                        _copy_hmma_float2_tile(
                                            tAgReal[(None, None, None, k_tile)],
                                            tArA_raw,
                                        )
                                        if gaussian_term == 0:
                                            _add_hmma_float2_tile(
                                                tAgImag[(None, None, None, k_tile)],
                                                tArA_raw,
                                            )
                            else:
                                if gaussian_term == 1:
                                    _copy_hmma_float2_tile(
                                        tAgImag[(None, None, None, k_tile)],
                                        tArA_raw,
                                    )
                                else:
                                    _copy_hmma_float2_tile(
                                        tAgReal[(None, None, None, k_tile)],
                                        tArA_raw,
                                    )
                                    if gaussian_term == 0:
                                        _add_hmma_float2_tile(
                                            tAgImag[(None, None, None, k_tile)],
                                            tArA_raw,
                                        )

                            for k_block in cutlass.range_constexpr(num_k_blocks):
                                a_coord = (None, None, k_block)
                                raw_slice = tArA_raw[a_coord]
                                a0_slice = tArA0[a_coord]
                                a1_slice = tArA1[a_coord]
                                a2_slice = tArA2[a_coord]
                                for pair_idx in cutlass.range_constexpr(cute.size(a0_slice) // 2):
                                    value_idx0 = pair_idx * 2
                                    value_idx1 = value_idx0 + 1
                                    fragment_coord0 = cute.idx2crd(
                                        value_idx0,
                                        a0_slice.shape,
                                    )
                                    fragment_coord1 = cute.idx2crd(
                                        value_idx1,
                                        a0_slice.shape,
                                    )
                                    p00, p01, p10, p11, p20, p21 = split_fp32_pair(
                                        raw_slice[fragment_coord0],
                                        raw_slice[fragment_coord1],
                                    )
                                    a0_slice[fragment_coord0] = p00
                                    a0_slice[fragment_coord1] = p01
                                    a1_slice[fragment_coord0] = p10
                                    a1_slice[fragment_coord1] = p11
                                    a2_slice[fragment_coord0] = p20
                                    a2_slice[fragment_coord1] = p21

                            pending_groups = min(
                                prefetch_count,
                                self.k_tile_count - k_tile,
                            )
                            cute.arch.cp_async_wait_group(pending_groups - 1)
                            cute.arch.sync_threads()

                            for k_block in cutlass.range_constexpr(num_k_blocks):
                                cute.copy(
                                    tiled_copy_s2r_b,
                                    tCsB0_copy[
                                        None,
                                        None,
                                        k_block,
                                        read_stage,
                                    ],
                                    tCrB0_copy[None, None, k_block],
                                )
                                cute.copy(
                                    tiled_copy_s2r_b,
                                    tCsB1_copy[
                                        None,
                                        None,
                                        k_block,
                                        read_stage,
                                    ],
                                    tCrB1_copy[None, None, k_block],
                                )
                                cute.copy(
                                    tiled_copy_s2r_b,
                                    tCsB2_copy[
                                        None,
                                        None,
                                        k_block,
                                        read_stage,
                                    ],
                                    tCrB2_copy[None, None, k_block],
                                )

                            cute.arch.sync_threads()
                            if next_k_tile < self.k_tile_count:
                                cute.copy(
                                    tiled_copy_b,
                                    tBgB0_all[
                                        None,
                                        None,
                                        None,
                                        next_k_tile,
                                    ],
                                    tBsB0[None, None, None, write_stage],
                                )
                                cute.copy(
                                    tiled_copy_b,
                                    tBgB1_all[
                                        None,
                                        None,
                                        None,
                                        next_k_tile,
                                    ],
                                    tBsB1[None, None, None, write_stage],
                                )
                                cute.copy(
                                    tiled_copy_b,
                                    tBgB2_all[
                                        None,
                                        None,
                                        None,
                                        next_k_tile,
                                    ],
                                    tBsB2[None, None, None, write_stage],
                                )
                                cute.arch.cp_async_commit_group()
                                next_k_tile += 1
                                write_stage = (write_stage + 1) % self.stages

                            for k_block in cutlass.range_constexpr(num_k_blocks):
                                a_coord = (None, None, k_block)
                                cute.gemm(
                                    tiled_mma,
                                    accumulators,
                                    tArA2[a_coord],
                                    tCrB0[None, None, k_block],
                                    accumulators,
                                )
                                cute.gemm(
                                    tiled_mma,
                                    accumulators,
                                    tArA1[a_coord],
                                    tCrB1[None, None, k_block],
                                    accumulators,
                                )
                                cute.gemm(
                                    tiled_mma,
                                    accumulators,
                                    tArA0[a_coord],
                                    tCrB2[None, None, k_block],
                                    accumulators,
                                )
                                cute.gemm(
                                    tiled_mma,
                                    accumulators,
                                    tArA1[a_coord],
                                    tCrB0[None, None, k_block],
                                    accumulators,
                                )
                                cute.gemm(
                                    tiled_mma,
                                    accumulators,
                                    tArA0[a_coord],
                                    tCrB1[None, None, k_block],
                                    accumulators,
                                )
                                cute.gemm(
                                    tiled_mma,
                                    accumulators,
                                    tArA0[a_coord],
                                    tCrB0[None, None, k_block],
                                    accumulators,
                                )
                            read_stage = (read_stage + 1) % self.stages

                        cute.arch.cp_async_wait_group(0)
                        cute.arch.sync_threads()

                accumulators.store(accumulators.load())
                paired_raw_block = raw_output_block
                if gaussian_term == 2:
                    paired_raw_block += complex_output_blocks
                final_output_block = paired_raw_block - self.gate_bundle_count

                if gaussian_term == 0:
                    common = self._reorder_tile(
                        tiled_mma,
                        tiled_copy_c,
                        sC,
                        accumulators,
                    )
                    flat_common = cute.make_tensor(
                        common.iterator,
                        cute.make_layout(cute.size(common)),
                    )
                    # Retain one common tile instead of writing and rereading
                    # two provisional global output tiles.
                    tidx, _, _ = cute.arch.thread_idx()
                    for pair_idx in cutlass.range_constexpr(cute.size(flat_common) // 2):
                        value_idx = pair_idx * 2
                        sScratchPairs[tidx, pair_idx, 0] = flat_common[value_idx]
                        sScratchPairs[tidx, pair_idx, 1] = flat_common[value_idx + 1]
                    # All lanes must finish reading the shared reorder tile
                    # before the next cp.async stage reuses that base region.
                    cute.arch.sync_threads()
                else:
                    self._store_complex_epilogue(
                        mOutput,
                        mAux,
                        final_output_block,
                        bundle,
                        gaussian_term,
                        tiled_mma,
                        tiled_copy_c,
                        sC,
                        sScratchPairs,
                        accumulators,
                        row_tile,
                    )

        @cute.kernel
        def kernel(
            self,
            mA0: cute.Tensor,
            mA1: cute.Tensor,
            mA2: cute.Tensor,
            mB0: cute.Tensor,
            mB1: cute.Tensor,
            mB2: cute.Tensor,
            mBias: cute.Tensor,
            mOutput: cute.Tensor,
            mAux: cute.Tensor,
            mRowTiles: cute.Tensor,
            tiled_mma: cute.TiledMma,
            tiled_copy_b: cute.TiledCopy,
            tiled_copy_c: cute.TiledCopy,
            tiled_copy_s2r_b: cute.TiledCopy,
            b_layout: cute.Layout,
            b_swizzle: cute.Swizzle,
            c_layout: cute.ComposedLayout,
            scratch_pair_layout: cute.Layout,
            scheduler_params: cutlass_utils.PersistentTileSchedulerParams,
        ) -> None:
            allocator = cutlass.memory.SmemAllocator()
            storage = allocator.allocate(
                max(
                    self.shared_storage_b.size_in_bytes(),
                    self.shared_storage_c.size_in_bytes(),
                ),
                byte_alignment=16,
            )
            storage_b = self.shared_storage_b(storage)
            sB0 = storage_b.b0.get_tensor(b_layout, swizzle=b_swizzle)
            sB1 = storage_b.b1.get_tensor(b_layout, swizzle=b_swizzle)
            sB2 = storage_b.b2.get_tensor(b_layout, swizzle=b_swizzle)
            sScratchPairs = storage_b.scratch.get_tensor(scratch_pair_layout)
            sC = self.shared_storage_c(storage).c.get_tensor(c_layout)

            tile_scheduler = cutlass_utils.StaticPersistentTileScheduler.create(
                scheduler_params,
                cute.arch.block_idx(),
                cute.arch.grid_dim(),
            )
            work_tile = tile_scheduler.initial_work_tile_info()
            row_tiles = cute.ceil_div(mA0.shape[0], _TILE_M)

            while work_tile.is_valid_tile:
                bundle = work_tile.tile_idx[0]
                row_tile = work_tile.tile_idx[1]

                if cutlass.const_expr(self.uses_row_descriptors):
                    row_begin = cute.arch.make_warp_uniform(mRowTiles[(row_tile, 0)])
                    valid_rows = cute.arch.make_warp_uniform(mRowTiles[(row_tile, 1)])
                    route = cute.arch.make_warp_uniform(mRowTiles[(row_tile, 2)])
                    local_rows = valid_rows
                    if local_rows == 0:
                        # CuTe layouts stay well-formed for inactive fixed-
                        # capacity descriptor slots; the task loop below is
                        # skipped before any memory or HMMA work is issued.
                        local_rows = cutlass.Int32(1)
                    a0_offset = cute.assume(row_begin * self.input_widths[0], divby=4)
                    a1_offset = cute.assume(row_begin * self.input_widths[1], divby=4)
                    a2_offset = cute.assume(row_begin * self.input_widths[2], divby=4)
                    output_offset = cute.assume(row_begin * self.activated_width, divby=4)
                    auxiliary_offset = cute.assume(row_begin * self.auxiliary_width, divby=4)
                    a0 = cute.make_tensor(
                        mA0.iterator + a0_offset,
                        cute.make_layout(
                            (local_rows, self.input_widths[0], 1),
                            stride=(self.input_widths[0], 1, 0),
                        ),
                    )
                    a1 = cute.make_tensor(
                        mA1.iterator + a1_offset,
                        cute.make_layout(
                            (local_rows, self.input_widths[1], 1),
                            stride=(self.input_widths[1], 1, 0),
                        ),
                    )
                    a2 = cute.make_tensor(
                        mA2.iterator + a2_offset,
                        cute.make_layout(
                            (local_rows, self.input_widths[2], 1),
                            stride=(self.input_widths[2], 1, 0),
                        ),
                    )
                    output = cute.make_tensor(
                        mOutput.iterator + output_offset,
                        cute.make_layout(
                            (local_rows, self.activated_width, 1),
                            stride=(self.activated_width, 1, 0),
                        ),
                    )
                    auxiliary = cute.make_tensor(
                        mAux.iterator + auxiliary_offset,
                        cute.make_layout(
                            (local_rows, self.auxiliary_width, 1),
                            stride=(self.auxiliary_width, 1, 0),
                        ),
                    )
                    route_offset = route * self.packed_blocks * (_PATH_WIDTH * _PATH_WIDTH)
                    route_offset = cute.assume(route_offset, divby=8)
                    route_weight_layout = cute.make_layout(
                        (_PATH_WIDTH, _PATH_WIDTH, self.packed_blocks),
                        stride=(_PATH_WIDTH, 1, _PATH_WIDTH * _PATH_WIDTH),
                    )
                    b0 = cute.make_tensor(mB0.iterator + route_offset, route_weight_layout)
                    b1 = cute.make_tensor(mB1.iterator + route_offset, route_weight_layout)
                    b2 = cute.make_tensor(mB2.iterator + route_offset, route_weight_layout)
                    task_row_tile = cutlass.Int32(0)
                    task_row_tiles = cutlass.Int32(1)
                else:
                    # These aliases compile to the original R=1 kernel body.
                    a0, a1, a2 = mA0, mA1, mA2
                    b0, b1, b2 = mB0, mB1, mB2
                    output, auxiliary = mOutput, mAux
                    task_row_tile = row_tile
                    task_row_tiles = row_tiles

                if cutlass.const_expr(self.uses_row_descriptors):
                    task_count = cutlass.Int32(self.bundle_task_count)
                    if valid_rows == 0:
                        task_count = cutlass.Int32(0)
                else:
                    # Preserve the established R=1 loop bound as a compile-
                    # time Python constant.
                    task_count = self.bundle_task_count

                # The gate always comes first. Every later task in the bundle
                # consumes only the gate aux tile written by this CTA.
                for bundle_position in cutlass.range(
                    task_count,
                    unroll=1,
                ):
                    raw_output_block = cutlass.Int32(0)
                    for candidate_bundle in cutlass.range_constexpr(self.gate_bundle_count):
                        if bundle == candidate_bundle:
                            for candidate_position in cutlass.range_constexpr(
                                self.bundle_task_count
                            ):
                                if bundle_position == candidate_position:
                                    raw_output_block = cutlass.Int32(
                                        self.gate_bundles[candidate_bundle][candidate_position]
                                    )

                    if raw_output_block < self.raw_block_begins[1]:
                        self._run_real_task(
                            a0,
                            b0,
                            b1,
                            b2,
                            mBias,
                            output,
                            auxiliary,
                            tiled_mma,
                            tiled_copy_b,
                            tiled_copy_c,
                            tiled_copy_s2r_b,
                            sB0,
                            sB1,
                            sB2,
                            sC,
                            sScratchPairs,
                            task_row_tile,
                            bundle,
                            raw_output_block,
                            task_row_tiles,
                        )
                    elif raw_output_block < self.raw_block_begins[2]:
                        self._run_complex_task(
                            a1,
                            b0,
                            b1,
                            b2,
                            output,
                            auxiliary,
                            tiled_mma,
                            tiled_copy_b,
                            tiled_copy_c,
                            tiled_copy_s2r_b,
                            sB0,
                            sB1,
                            sB2,
                            sC,
                            sScratchPairs,
                            task_row_tile,
                            bundle,
                            raw_output_block,
                            raw_output_block - self.raw_block_begins[1],
                            cutlass.Int32(self.complex_input_blocks[0]),
                            cutlass.Int32(self.complex_weight_begins[0]),
                            cutlass.Int32(self.complex_term_weight_blocks[0]),
                            cutlass.Int32(self.complex_output_blocks[0]),
                            task_row_tiles,
                        )
                    else:
                        self._run_complex_task(
                            a2,
                            b0,
                            b1,
                            b2,
                            output,
                            auxiliary,
                            tiled_mma,
                            tiled_copy_b,
                            tiled_copy_c,
                            tiled_copy_s2r_b,
                            sB0,
                            sB1,
                            sB2,
                            sC,
                            sScratchPairs,
                            task_row_tile,
                            bundle,
                            raw_output_block,
                            raw_output_block - self.raw_block_begins[2],
                            cutlass.Int32(self.complex_input_blocks[1]),
                            cutlass.Int32(self.complex_weight_begins[1]),
                            cutlass.Int32(self.complex_term_weight_blocks[1]),
                            cutlass.Int32(self.complex_output_blocks[1]),
                            task_row_tiles,
                        )

                tile_scheduler.advance_to_next_work()
                work_tile = tile_scheduler.get_current_work()


def _compile_key(
    tensors: tuple[torch.Tensor, ...],
    *,
    spec: UMASpec,
    route_count: int,
    all_tiles_full: bool,
    cta_cap_per_sm: int,
) -> _CompileKey:
    device = tensors[0].device
    index = _device_index(device)
    return _CompileKey(
        device_index=index,
        architecture=torch.cuda.get_device_capability(index),
        spec_key=spec.key,
        predicated_rows=(
            not all_tiles_full if route_count > 1 else bool(tensors[0].shape[0] % _TILE_M)
        ),
        route_count=route_count,
        uses_row_descriptors=route_count > 1,
        all_tiles_full=all_tiles_full,
        max_active_ctas=_sm_count(device) * cta_cap_per_sm,
        cta_cap_per_sm=cta_cap_per_sm,
        layouts=tuple(tuple(int(stride) for stride in tensor.stride()) for tensor in tensors),
    )


def _get_compiled(key: _CompileKey) -> Any:
    if not CUTE_AVAILABLE or _IMPORT_ERROR is not None:
        raise RuntimeError("CuTe DSL is unavailable")
    with _LOCK:
        cached = _CACHE.get(key)
        if cached is not None:
            return cached

        spec = get_uma_spec(key.spec_key)
        rows = cute.sym_int32()
        fake_a0 = _fake_tensor(
            cutlass.Float32,
            (rows, spec.conv1_input_widths[0], 1),
            key.layouts[0],
        )
        fake_a1 = _fake_tensor(
            cutlass.Float32,
            (rows, spec.conv1_input_widths[1], 1),
            key.layouts[1],
        )
        fake_a2 = _fake_tensor(
            cutlass.Float32,
            (rows, spec.conv1_input_widths[2], 1),
            key.layouts[2],
        )
        fake_weights = tuple(
            _fake_tensor(
                cutlass.BFloat16,
                (
                    _PATH_WIDTH,
                    _PATH_WIDTH,
                    key.route_count * spec.conv1_packed_weight_blocks,
                ),
                key.layouts[index],
            )
            for index in range(3, 6)
        )
        fake_bias = _fake_tensor(
            cutlass.Float32,
            (spec.conv1_raw_output_widths[0],),
            key.layouts[6],
        )
        fake_output = _fake_tensor(
            cutlass.Float32,
            (rows, spec.conv1_activated_width, 1),
            key.layouts[7],
        )
        fake_aux = _fake_tensor(
            cutlass.Float32,
            (rows, spec.conv1_auxiliary_width, 1),
            key.layouts[8],
        )
        row_tiles = cute.sym_int32()
        fake_row_tiles = _fake_tensor(
            cutlass.Int32,
            (row_tiles, 4),
            key.layouts[9],
        )
        operation = _Sm80GateBundledConv1Forward(
            spec=spec,
            predicated_rows=key.predicated_rows,
            route_count=key.route_count,
            uses_row_descriptors=key.uses_row_descriptors,
            max_active_ctas=key.max_active_ctas,
            cta_cap_per_sm=key.cta_cap_per_sm,
        )
        compiled = compile_kernel(
            cute.compile,
            operation,
            fake_a0,
            fake_a1,
            fake_a2,
            *fake_weights,
            fake_bias,
            fake_output,
            fake_aux,
            fake_row_tiles,
            stream=make_fake_stream(use_tvm_ffi_env_stream=False),
            options="--enable-tvm-ffi",
        )
        _CACHE[key] = compiled
        return compiled


def run_conv1_forward(
    m0: torch.Tensor,
    m1: torch.Tensor,
    m2: torch.Tensor,
    weight_big_gnk: torch.Tensor,
    weight_small_gnk: torch.Tensor,
    bias: torch.Tensor,
    row_tiles: torch.Tensor | None = None,
    *,
    route_count: int = 1,
    spec: UMASpec = UMA_S,
    block_k: int,
    scheduler_policy: SchedulerPolicy = DEFAULT_CONV1_SCHEDULER_POLICY,
    forward_cta_cap_per_sm: CTACapPerSM = DEFAULT_CONV1_FORWARD_CTA_CAP_PER_SM,
    all_tiles_full: bool = False,
    native_forward: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run SM80 Conv1 for one or more routes without reading device routing data."""
    _validate_spec(spec)
    rows, device = _validate_row_matrices(
        (
            ("m0", m0, spec.conv1_input_widths[0]),
            ("m1", m1, spec.conv1_input_widths[1]),
            ("m2", m2, spec.conv1_input_widths[2]),
        )
    )
    _validate_weights(
        weight_big_gnk,
        weight_small_gnk,
        device=device,
        spec=spec,
        route_count=route_count,
    )
    _validate_bias(bias, device=device, spec=spec)
    _validate_runtime_options(
        block_k=block_k,
        scheduler_policy=scheduler_policy,
        cta_cap_per_sm=forward_cta_cap_per_sm,
        cta_cap_name="forward_cta_cap_per_sm",
    )
    _require_sm80(device)
    assert isinstance(forward_cta_cap_per_sm, int)  # noqa: S101 - Runtime option validation establishes integer type.
    if isinstance(route_count, bool) or not isinstance(route_count, int):
        raise TypeError("route_count must be an integer")
    if route_count <= 0:
        raise ValueError("route_count must be positive")
    if not isinstance(all_tiles_full, bool):
        raise TypeError("all_tiles_full must be a bool")
    if route_count > 1:
        if row_tiles is None:
            raise ValueError("row_tiles is required when route_count is greater than 1")
        _validate_tensor(row_tiles, name="row_tiles", dtype=torch.int32, ndim=2)
        if (
            row_tiles.device != device
            or int(row_tiles.shape[0]) <= 0
            or tuple(row_tiles.shape[1:]) != (4,)
        ):
            raise ValueError("row_tiles must be non-empty CUDA int32 [tile_count, 4]")
    elif row_tiles is not None:
        _validate_tensor(row_tiles, name="row_tiles", dtype=torch.int32, ndim=2)
        if row_tiles.device != device or tuple(row_tiles.shape[1:]) != (4,):
            raise ValueError("row_tiles must be CUDA int32 [tile_count, 4]")

    output = torch.empty(
        (rows, spec.conv1_activated_width),
        dtype=torch.float32,
        device=device,
    )
    auxiliary = torch.empty(
        (rows, spec.conv1_auxiliary_width),
        dtype=torch.float32,
        device=device,
    )
    if spec.key == UMA_S.key:
        from nvalchemi_models.models.uma._kernels.sm80.conv1.scheduled_forward import (  # noqa: PLC0415 - optional CuTe dependency
            run_scheduled_forward,
        )

        # The tuned UMA-S visitor shares the existing packed weights and gate ABI.
        run_scheduled_forward(
            m0,
            m1,
            m2,
            weight_big_gnk,
            weight_small_gnk,
            bias,
            _empty_row_tiles(device) if row_tiles is None else row_tiles,
            output,
            auxiliary,
            route_count=route_count,
            cta_cap_per_sm=forward_cta_cap_per_sm,
            packed_weights=native_forward,
        )
        return output, auxiliary

    b0, b1, b2 = _weight_views(
        weight_big_gnk,
        weight_small_gnk,
        block_begin=0,
        block_count=route_count * spec.conv1_packed_weight_blocks,
        spec=spec,
        route_count=route_count,
    )
    # The R=1 specialization keeps this descriptor compile-time dead.
    row_tiles_arg = _empty_row_tiles(device) if row_tiles is None else row_tiles
    runtime_tensors = (
        _tensor3(m0),
        _tensor3(m1),
        _tensor3(m2),
        b0,
        b1,
        b2,
        bias.detach(),
        _tensor3(output),
        _tensor3(auxiliary),
        row_tiles_arg,
    )
    with torch.cuda.device(device):
        compiled = _get_compiled(
            _compile_key(
                runtime_tensors,
                spec=spec,
                route_count=route_count,
                all_tiles_full=all_tiles_full,
                cta_cap_per_sm=forward_cta_cap_per_sm,
            )
        )
        stream = torch.cuda.current_stream(device)
        compiled(*runtime_tensors, CUstream(stream.cuda_stream))
    return output, auxiliary


__all__ = ["run_conv1_forward"]
