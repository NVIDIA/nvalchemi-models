# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Matched SM90 dual radial W1 with BF16x6 BK32 partial sums.

Both directions use a three-term BF16 register-sourced A decomposition and
three TMA-sourced BF16 B terms.  Six native BF16 RS-WGMMA K16 products are
issued smallest residual band first.  Forward visits five 128-channel
destinations and reduces the logical K=288 as 128 + 128 + 32; the last
contribution issues one BK32 tile rather than padded K work.  Backward visits
three source-gradient destinations.  Its final WGMMA tile is physically
BN64, but only the 32 logical columns are written.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass
from typing import Any

import torch

from nvalchemi_models._kernels.fastf32._compilation import compile_kernel
from nvalchemi_models._kernels.fastf32.sm90.grouped_gemm import (
    _ALIGNMENT,
    _unavailable_reason,
    _validate_tensor,
)
from nvalchemi_models.models.uma._kernels._indices import compact_indices
from nvalchemi_models.models.uma._kernels.common.dual_radial_host import (
    as_rank3 as _as_rank3,
)
from nvalchemi_models.models.uma._kernels.common.dual_radial_host import (
    as_three_nkg as _as_three_nkg,
)
from nvalchemi_models.models.uma._kernels.common.dual_radial_host import (
    forward_fake_tensors,
)
from nvalchemi_models.models.uma._kernels.common.dual_radial_host import (
    validate_packed_weights as _validate_packed_weights,
)
from nvalchemi_models.models.uma._kernels.spec import UMA_S, UMASpec, canonicalize_uma_spec

_TILE_M = 64
_TILE_N = 128
_BACKWARD_TILE_N = 64
_BLOCK_K = 32
_STAGES = 1
_THREADS = 128
_INPUT_WIDTH = 288
_EDGE_WIDTH = 128
_MESSAGE_WIDTH = 512
_OUTPUT_WIDTH = _EDGE_WIDTH + _MESSAGE_WIDTH
_PATH_WIDTH = 128
_INPUT_BLOCKS = 3
_OUTPUT_BLOCKS = 5
_PACKED_WEIGHT_BLOCKS = _INPUT_BLOCKS * _OUTPUT_BLOCKS
_FULL_K_TILES = _PATH_WIDTH // _BLOCK_K
_TAIL_WIDTH = _INPUT_WIDTH - 2 * _PATH_WIDTH


try:
    import cutlass
    import cutlass.cute as cute
    import cutlass.memory
    import cutlass.pipeline as pipeline
    import cutlass.tensor_utils
    import cutlass.utils.hopper_helpers as sm90_utils
    from cuda.bindings.driver import CUstream
    from cutlass.cute.runtime import make_fake_stream, make_fake_tensor
    from cutlass.pipeline import pipeline_init_arrive, pipeline_init_wait
except Exception as exc:  # pragma: no cover - optional GPU dependency
    CUTE_AVAILABLE = False
    _IMPORT_ERROR: Exception | None = exc
else:
    from nvalchemi_models._kernels.fastf32.bf16x6.decomposition import (
        split_fp32,
    )
    from nvalchemi_models._kernels.fastf32.bf16x6.mma import accumulate_bf16x6_tile
    from nvalchemi_models._kernels.fastf32.sm90 import make_bf16_tiled_mma

    CUTE_AVAILABLE = True
    _IMPORT_ERROR = None


@dataclass(frozen=True, slots=True)
class _CompileKey:
    device_index: int
    architecture: tuple[int, int]
    predicated_rows: bool
    layouts: tuple[tuple[int, ...], ...]


_LOCK = threading.RLock()
_FORWARD_CACHE: dict[_CompileKey, Any] = {}
_BACKWARD_CACHE: dict[tuple[_CompileKey, int], Any] = {}


if CUTE_AVAILABLE:

    class _DualRadialW1Base:
        """Common one-stage BF16x6 RS-WGMMA/TMA-B machinery."""

        cta_tiler = (_TILE_M, _TILE_N, _BLOCK_K)

        def __init__(self, *, predicated_rows: bool) -> None:
            self.predicated_rows = predicated_rows

        def _make_tma_atom(
            self,
            tensor: cute.Tensor,
            smem_layout_staged: cute.ComposedLayout,
        ) -> tuple[cute.CopyAtom, cute.Tensor]:
            smem_layout = cute.slice_(smem_layout_staged, (None, None, 0))
            return cute.nvgpu.cpasync.make_tiled_tma_atom(
                cute.nvgpu.cpasync.CopyBulkTensorTileG2SOp(),
                tensor,
                smem_layout,
                (self.cta_tiler[1], _BLOCK_K),
            )

    class _DualRadialW1Forward(_DualRadialW1Base):
        """One launch producing independent contiguous edge/message outputs."""

        def __init__(self, *, predicated_rows: bool, partial_index: int = -2) -> None:
            super().__init__(predicated_rows=predicated_rows)
            if partial_index not in range(-2, 9):
                raise ValueError("W1 mode must be full -2, RBF+elements -1, or raw chain0..8")
            self.partial_index = partial_index
            self.source_width = 32 if partial_index == -1 else _INPUT_WIDTH

        @cute.jit
        def __call__(
            self,
            mSource: cute.Tensor,
            mWeightP0: cute.Tensor,
            mWeightP1: cute.Tensor,
            mWeightP2: cute.Tensor,
            mEdgeOutput: cute.Tensor,
            mMessageOutput: cute.Tensor,
            mBias: cute.Tensor,
            stream: CUstream,
        ) -> None:
            self._launch(
                mSource,
                mWeightP0,
                mWeightP1,
                mWeightP2,
                mEdgeOutput,
                mMessageOutput,
                mBias,
                None,
                None,
                None,
                stream,
            )

        @cute.jit
        def element(
            self,
            mSource: cute.Tensor,
            mWeightP0: cute.Tensor,
            mWeightP1: cute.Tensor,
            mWeightP2: cute.Tensor,
            mEdgeOutput: cute.Tensor,
            mMessageOutput: cute.Tensor,
            mBias: cute.Tensor,
            mSourceIds: cute.Tensor,
            mTargetIds: cute.Tensor,
            mPartials: cute.Tensor,
            stream: CUstream,
        ) -> None:
            self._launch(
                mSource,
                mWeightP0,
                mWeightP1,
                mWeightP2,
                mEdgeOutput,
                mMessageOutput,
                mBias,
                mSourceIds,
                mTargetIds,
                mPartials,
                stream,
            )

        @cute.jit
        def _launch(
            self,
            mSource: cute.Tensor,
            mWeightP0: cute.Tensor,
            mWeightP1: cute.Tensor,
            mWeightP2: cute.Tensor,
            mEdgeOutput: cute.Tensor,
            mMessageOutput: cute.Tensor,
            mBias: cute.Tensor,
            mSourceIds: cute.Tensor | None,
            mTargetIds: cute.Tensor | None,
            mPartials: cute.Tensor | None,
            stream: CUstream,
        ) -> None:
            tiled_mma = make_bf16_tiled_mma(_TILE_M, _TILE_N)
            b_layout = sm90_utils.make_smem_layout_b(
                cutlass.tensor_utils.LayoutEnum.ROW_MAJOR,
                self.cta_tiler,
                cutlass.BFloat16,
                _STAGES,
            )
            tma_p0, tma_tensor_p0 = self._make_tma_atom(mWeightP0, b_layout)
            tma_p1, tma_tensor_p1 = self._make_tma_atom(mWeightP1, b_layout)
            tma_p2, tma_tensor_p2 = self._make_tma_atom(mWeightP2, b_layout)

            @cute.struct
            class SharedStorage:
                pipeline_barriers: cute.struct.MemRange[
                    cutlass.Int64,
                    _STAGES * 2,
                ]
                b_p0: cute.struct.Align[
                    cute.struct.MemRange[
                        cutlass.BFloat16,
                        cute.cosize(b_layout),
                    ],
                    1024,
                ]
                b_p1: cute.struct.Align[
                    cute.struct.MemRange[
                        cutlass.BFloat16,
                        cute.cosize(b_layout),
                    ],
                    1024,
                ]
                b_p2: cute.struct.Align[
                    cute.struct.MemRange[
                        cutlass.BFloat16,
                        cute.cosize(b_layout),
                    ],
                    1024,
                ]

            self.shared_storage = SharedStorage
            row_tiles = cute.ceil_div(mSource.shape[0], _TILE_M)
            self.kernel(
                mSource,
                tma_p0,
                tma_tensor_p0,
                tma_p1,
                tma_tensor_p1,
                tma_p2,
                tma_tensor_p2,
                mEdgeOutput,
                mMessageOutput,
                mBias,
                mSourceIds,
                mTargetIds,
                mPartials,
                tiled_mma,
                b_layout,
            ).launch(
                grid=[row_tiles, _OUTPUT_BLOCKS, 1],
                block=[_THREADS, 1, 1],
                cluster=(1, 1, 1),
                stream=stream,
            )

        @cute.kernel
        def kernel(
            self,
            mSource: cute.Tensor,
            tma_p0: cute.CopyAtom,
            mWeightP0: cute.Tensor,
            tma_p1: cute.CopyAtom,
            mWeightP1: cute.Tensor,
            tma_p2: cute.CopyAtom,
            mWeightP2: cute.Tensor,
            mEdgeOutput: cute.Tensor,
            mMessageOutput: cute.Tensor,
            mBias: cute.Tensor,
            mSourceIds: cute.Tensor | None,
            mTargetIds: cute.Tensor | None,
            mPartials: cute.Tensor | None,
            tiled_mma: cute.TiledMma,
            b_layout: cute.ComposedLayout,
        ) -> None:
            tidx, _, _ = cute.arch.thread_idx()
            row_tile, output_block, _ = cute.arch.block_idx()
            warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
            output_block = cute.arch.make_warp_uniform(output_block)
            if warp_idx == 0:
                cute.nvgpu.cpasync.prefetch_descriptor(tma_p0)
                cute.nvgpu.cpasync.prefetch_descriptor(tma_p1)
                cute.nvgpu.cpasync.prefetch_descriptor(tma_p2)

            allocator = cutlass.memory.SmemAllocator()
            storage = allocator.allocate(self.shared_storage)
            sB_p0 = storage.b_p0.get_tensor(
                b_layout.outer,
                swizzle=b_layout.inner,
            )
            sB_p1 = storage.b_p1.get_tensor(
                b_layout.outer,
                swizzle=b_layout.inner,
            )
            sB_p2 = storage.b_p2.get_tensor(
                b_layout.outer,
                swizzle=b_layout.inner,
            )
            mainloop_pipeline = pipeline.PipelineTmaAsync.create(
                barrier_storage=storage.pipeline_barriers.data_ptr(),
                num_stages=_STAGES,
                producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
                consumer_group=pipeline.CooperativeGroup(
                    pipeline.Agent.Thread,
                    _THREADS // 32,
                ),
                tx_count=(
                    cute.size_in_bytes(
                        cutlass.BFloat16,
                        cute.slice_(b_layout, (None, None, 0)),
                    )
                    * 3
                ),
                cta_layout_vmnk=cute.make_layout((1, 1, 1, 1)),
                defer_sync=True,
            )
            pipeline_init_arrive(cluster_shape_mn=(1, 1), is_relaxed=True)

            thr_mma = tiled_mma.get_slice(tidx)
            tBsB_p0 = tiled_mma.make_fragment_B(thr_mma.partition_B(sB_p0))
            tBsB_p1 = tiled_mma.make_fragment_B(thr_mma.partition_B(sB_p1))
            tBsB_p2 = tiled_mma.make_fragment_B(thr_mma.partition_B(sB_p2))
            gB_p0_all = cute.local_tile(
                mWeightP0,
                cute.slice_(self.cta_tiler, (0, None, None)),
                (None, None, None),
            )
            gB_p1_all = cute.local_tile(
                mWeightP1,
                cute.slice_(self.cta_tiler, (0, None, None)),
                (None, None, None),
            )
            gB_p2_all = cute.local_tile(
                mWeightP2,
                cute.slice_(self.cta_tiler, (0, None, None)),
                (None, None, None),
            )
            tBsB_p0_tma, tBgB_p0_all = cute.nvgpu.cpasync.tma_partition(
                tma_p0,
                0,
                cute.make_layout(1),
                cute.group_modes(sB_p0, 0, 2),
                cute.group_modes(gB_p0_all, 0, 2),
            )
            tBsB_p1_tma, tBgB_p1_all = cute.nvgpu.cpasync.tma_partition(
                tma_p1,
                0,
                cute.make_layout(1),
                cute.group_modes(sB_p1, 0, 2),
                cute.group_modes(gB_p1_all, 0, 2),
            )
            tBsB_p2_tma, tBgB_p2_all = cute.nvgpu.cpasync.tma_partition(
                tma_p2,
                0,
                cute.make_layout(1),
                cute.group_modes(sB_p2, 0, 2),
                cute.group_modes(gB_p2_all, 0, 2),
            )

            a_template = cute.make_tensor(
                mSource.iterator,
                cute.make_layout(
                    (mSource.shape[0], _PATH_WIDTH, 1),
                    stride=(self.source_width, 1, 0),
                ),
            )
            gA_template = cute.local_tile(
                a_template,
                self.cta_tiler,
                (row_tile, 0, None, 0),
                proj=(1, None, 1),
            )
            tAgA_template = thr_mma.partition_A(gA_template)
            first_a_tile = tAgA_template[(None, None, None, 0)]
            a_fragment_template = tiled_mma.make_fragment_A(first_a_tile)
            num_k_blocks = cute.size(a_fragment_template, mode=[2])
            a_k16_template = a_fragment_template[(None, None, 0)]
            # Each completed K16 group releases this one register fragment.
            tArA_p0 = cute.make_rmem_tensor_like(a_k16_template)
            tArA_p1 = cute.make_rmem_tensor_like(a_k16_template)
            tArA_p2 = cute.make_rmem_tensor_like(a_k16_template)
            tArA_raw = cute.make_rmem_tensor_like(tArA_p0, cutlass.Float32)
            flat_layout = cute.make_layout(cute.size(tArA_p0))
            flat_a_raw = cute.make_tensor(tArA_raw.iterator, flat_layout)
            flat_a_p0 = cute.make_tensor(tArA_p0.iterator, flat_layout)
            flat_a_p1 = cute.make_tensor(tArA_p1.iterator, flat_layout)
            flat_a_p2 = cute.make_tensor(tArA_p2.iterator, flat_layout)

            c_template = cute.make_tensor(
                mEdgeOutput.iterator,
                cute.make_layout(
                    (mEdgeOutput.shape[0], _PATH_WIDTH, 1),
                    stride=(_EDGE_WIDTH, 1, 0),
                ),
            )
            c_template_tile = cute.local_tile(
                c_template,
                self.cta_tiler,
                (row_tile, 0, None, 0),
                proj=(1, 1, None),
            )
            tCgTemplate = thr_mma.partition_C(c_template_tile)
            accumulators = cute.make_rmem_tensor(tCgTemplate.shape, cutlass.Float32)
            partial = cute.make_rmem_tensor(tCgTemplate.shape, cutlass.Float32)
            c_coords = cute.make_identity_tensor(c_template.shape)
            gC_coords = cute.local_tile(
                c_coords,
                self.cta_tiler,
                (row_tile, 0, None, 0),
                proj=(1, 1, None),
            )
            tCpC = thr_mma.partition_C(gC_coords)

            if cutlass.const_expr(self.predicated_rows):
                a_coords = cute.make_identity_tensor(a_template.shape)
                gA_coords = cute.local_tile(
                    a_coords,
                    self.cta_tiler,
                    (row_tile, 0, None, 0),
                    proj=(1, None, 1),
                )
                tApA = thr_mma.partition_A(gA_coords)

            pipeline_init_wait(cluster_shape_mn=(1, 1))
            producer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Producer,
                _STAGES,
            )
            consumer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer,
                _STAGES,
            )
            tiled_mma.set(cute.nvgpu.warpgroup.Field.ACCUMULATE, True)
            accumulators.fill(0.0)
            row_tiles = cute.ceil_div(mSource.shape[0], _TILE_M)

            for input_block in cutlass.range_constexpr(_INPUT_BLOCKS):
                input_offset = input_block * _PATH_WIDTH
                a_view = cute.make_tensor(
                    mSource.iterator + cute.assume(input_offset, divby=4),
                    cute.make_layout(
                        (mSource.shape[0], _PATH_WIDTH, 1),
                        stride=(self.source_width, 1, 0),
                    ),
                )
                gA = cute.local_tile(
                    a_view,
                    self.cta_tiler,
                    (row_tile, 0, None, 0),
                    proj=(1, None, 1),
                )
                tAgA = thr_mma.partition_A(gA)
                group_idx = cute.arch.make_warp_uniform(output_block * _INPUT_BLOCKS + input_block)
                tBgB_p0 = tBgB_p0_all[(None, 0, None, group_idx)]
                tBgB_p1 = tBgB_p1_all[(None, 0, None, group_idx)]
                tBgB_p2 = tBgB_p2_all[(None, 0, None, group_idx)]
                valid_k_tiles = cutlass.Int32(_FULL_K_TILES)
                if cutlass.const_expr(input_block == _INPUT_BLOCKS - 1):
                    valid_k_tiles = cutlass.Int32(1)

                for k_tile in cutlass.range_constexpr(_FULL_K_TILES):
                    if k_tile < valid_k_tiles:
                        if cutlass.const_expr(
                            self.partial_index == -2
                            or input_block * 4 + k_tile == max(0, self.partial_index)
                        ):
                            partial.fill(0.0)
                            if warp_idx == 0:
                                mainloop_pipeline.producer_acquire(producer_state)
                                barrier = mainloop_pipeline.producer_get_barrier(producer_state)
                                cute.copy(
                                    tma_p0,
                                    tBgB_p0[(None, k_tile)],
                                    tBsB_p0_tma[(None, producer_state.index)],
                                    tma_bar_ptr=barrier,
                                )
                                cute.copy(
                                    tma_p1,
                                    tBgB_p1[(None, k_tile)],
                                    tBsB_p1_tma[(None, producer_state.index)],
                                    tma_bar_ptr=barrier,
                                )
                                cute.copy(
                                    tma_p2,
                                    tBgB_p2[(None, k_tile)],
                                    tBsB_p2_tma[(None, producer_state.index)],
                                    tma_bar_ptr=barrier,
                                )
                                mainloop_pipeline.producer_commit(producer_state)
                                producer_state.advance()

                            ready = mainloop_pipeline.consumer_try_wait(consumer_state)
                            for k_block in cutlass.range_constexpr(num_k_blocks):
                                if cutlass.const_expr(self.predicated_rows):
                                    if row_tile == row_tiles - 1:
                                        tArA_raw.fill(0.0)
                                        a_tile = tAgA[(None, None, k_block, k_tile)]
                                        a_coord_tile = tApA[(None, None, k_block, k_tile)]
                                        for value_idx in cutlass.range_constexpr(
                                            cute.size(tArA_raw)
                                        ):
                                            fragment_coord = cute.idx2crd(
                                                value_idx,
                                                tArA_raw.shape,
                                            )
                                            global_coord = a_coord_tile[fragment_coord]
                                            if global_coord[0] < mSource.shape[0]:
                                                tArA_raw[fragment_coord] = a_tile[fragment_coord]
                                    else:
                                        tArA_raw.store(tAgA[(None, None, k_block, k_tile)].load())
                                else:
                                    tArA_raw.store(tAgA[(None, None, k_block, k_tile)].load())
                                for value_idx in cutlass.range_constexpr(cute.size(tArA_p0)):
                                    p0, p1, p2 = split_fp32(flat_a_raw[value_idx])
                                    flat_a_p0[value_idx] = p0
                                    flat_a_p1[value_idx] = p1
                                    flat_a_p2[value_idx] = p2

                                if cutlass.const_expr(k_block == 0):
                                    mainloop_pipeline.consumer_wait(consumer_state, ready)
                                cute.nvgpu.warpgroup.fence()
                                b_coord = (None, None, k_block, consumer_state.index)
                                accumulate_bf16x6_tile(
                                    tiled_mma,
                                    partial,
                                    tArA_p0,
                                    tArA_p1,
                                    tArA_p2,
                                    tBsB_p0[b_coord],
                                    tBsB_p1[b_coord],
                                    tBsB_p2[b_coord],
                                )
                                cute.nvgpu.warpgroup.commit_group()
                                # The next half overwrites A, so its WGMMA reads must retire first.
                                cute.nvgpu.warpgroup.wait_group(0)
                            if cutlass.const_expr(self.partial_index >= 0):
                                # Preserve the raw partial, including its zero sign.
                                accumulators.store(partial.load())
                            else:
                                # Finish this BK32 chain; FP32 owns the longer sum.
                                for index in cutlass.range_constexpr(cute.size(accumulators)):
                                    accumulators[index] = cute.math.add(
                                        accumulators[index],
                                        partial[index],
                                        rounding=cute.math.RoundingMode.NEAREST_EVEN,
                                        ftz=False,
                                    )
                            mainloop_pipeline.consumer_release(consumer_state)
                            consumer_state.advance()

            accumulators.store(accumulators.load())
            if cutlass.const_expr(self.partial_index == -2):
                bias_offset = output_block * _PATH_WIDTH
                for bias_value_idx in cutlass.range_constexpr(cute.size(accumulators)):
                    bias_fragment_coord = cute.idx2crd(bias_value_idx, accumulators.shape)
                    bias_global_coord = tCpC[bias_fragment_coord]
                    accumulators[bias_fragment_coord] += mBias[bias_offset + bias_global_coord[1]]
            if cutlass.const_expr(self.partial_index == -1):
                # Actual CuTe M64N128 C layout is ((2,2,16),1,1), with
                # coordinate strides((1@N,8@M,8@N),0,0). The first mode
                # is therefore an adjacent column pair, the second owns two rows.
                for owned_row in cutlass.range_constexpr(2):
                    row_fragment_coord = ((0, owned_row, 0), 0, 0)
                    row_global_coord = tCpC[row_fragment_coord]
                    if row_global_coord[0] < mSource.shape[0]:
                        row_source_id = mSourceIds[row_global_coord[0]]
                        row_target_id = mTargetIds[row_global_coord[0]]
                        if (
                            row_source_id >= 0
                            and row_source_id < mPartials.shape[0]
                            and row_target_id >= 0
                            and row_target_id < mPartials.shape[0]
                        ):
                            row_column = cutlass.Int64(
                                output_block * _PATH_WIDTH + row_global_coord[1]
                            )
                            source_offset = cute.assume(
                                row_source_id * (8 * 640) + row_column, divby=2
                            )
                            target_offset = cute.assume(
                                row_target_id * (8 * 640) + 4 * 640 + row_column, divby=2
                            )
                            source_pairs = cute.make_tensor(
                                mPartials.iterator + source_offset,
                                cute.make_layout((2, 4, 16), stride=(1, 640, 8)),
                            )
                            target_pairs = cute.make_tensor(
                                mPartials.iterator + target_offset,
                                cute.make_layout((2, 4, 16), stride=(1, 640, 8)),
                            )
                            bias_pairs = cute.make_tensor(
                                mBias.iterator + cute.assume(row_column, divby=2),
                                cute.make_layout((2, 16), stride=(1, 8)),
                            )
                            for n_group in cutlass.range_constexpr(16):
                                pair_coord0 = ((0, owned_row, n_group), 0, 0)
                                pair_coord1 = ((1, owned_row, n_group), 0, 0)
                                pair_acc0 = accumulators[pair_coord0]
                                pair_acc1 = accumulators[pair_coord1]
                                for source_chain in cutlass.range_constexpr(4):
                                    source_pair = source_pairs[(None, source_chain, n_group)].load()
                                    pair_acc0 = cute.math.add(
                                        pair_acc0,
                                        source_pair[0],
                                        rounding=cute.math.RoundingMode.NEAREST_EVEN,
                                        ftz=False,
                                    )
                                    pair_acc1 = cute.math.add(
                                        pair_acc1,
                                        source_pair[1],
                                        rounding=cute.math.RoundingMode.NEAREST_EVEN,
                                        ftz=False,
                                    )
                                for target_chain in cutlass.range_constexpr(4):
                                    target_pair = target_pairs[(None, target_chain, n_group)].load()
                                    pair_acc0 = cute.math.add(
                                        pair_acc0,
                                        target_pair[0],
                                        rounding=cute.math.RoundingMode.NEAREST_EVEN,
                                        ftz=False,
                                    )
                                    pair_acc1 = cute.math.add(
                                        pair_acc1,
                                        target_pair[1],
                                        rounding=cute.math.RoundingMode.NEAREST_EVEN,
                                        ftz=False,
                                    )
                                bias_pair = bias_pairs[(None, n_group)].load()
                                accumulators[pair_coord0] = pair_acc0 + bias_pair[0]
                                accumulators[pair_coord1] = pair_acc1 + bias_pair[1]
                        else:
                            # The previous explicit invalid-ID contract is unchanged.
                            for invalid_n in cutlass.range_constexpr(16):
                                accumulators[((0, owned_row, invalid_n), 0, 0)] = cutlass.Float32(
                                    float("nan")
                                )
                                accumulators[((1, owned_row, invalid_n), 0, 0)] = cutlass.Float32(
                                    float("nan")
                                )

            if output_block == 0:
                edge_view = cute.make_tensor(
                    mEdgeOutput.iterator,
                    cute.make_layout(
                        (mEdgeOutput.shape[0], _PATH_WIDTH, 1),
                        stride=(_EDGE_WIDTH, 1, 0),
                    ),
                )
                gC = cute.local_tile(
                    edge_view,
                    self.cta_tiler,
                    (row_tile, 0, None, 0),
                    proj=(1, 1, None),
                )
                tCgC = thr_mma.partition_C(gC)
                if cutlass.const_expr(self.predicated_rows):
                    if row_tile == row_tiles - 1:
                        for value_idx in cutlass.range_constexpr(cute.size(accumulators)):
                            fragment_coord = cute.idx2crd(
                                value_idx,
                                accumulators.shape,
                            )
                            global_coord = tCpC[fragment_coord]
                            if global_coord[0] < mEdgeOutput.shape[0]:
                                tCgC[fragment_coord] = accumulators[fragment_coord]
                    else:
                        cute.autovec_copy(accumulators, tCgC)
                else:
                    cute.autovec_copy(accumulators, tCgC)
            else:
                message_offset = (output_block - 1) * _PATH_WIDTH
                message_view = cute.make_tensor(
                    mMessageOutput.iterator + cute.assume(message_offset, divby=4),
                    cute.make_layout(
                        (mMessageOutput.shape[0], _PATH_WIDTH, 1),
                        stride=(_MESSAGE_WIDTH, 1, 0),
                    ),
                )
                gC = cute.local_tile(
                    message_view,
                    self.cta_tiler,
                    (row_tile, 0, None, 0),
                    proj=(1, 1, None),
                )
                tCgC = thr_mma.partition_C(gC)
                if cutlass.const_expr(self.predicated_rows):
                    if row_tile == row_tiles - 1:
                        for value_idx in cutlass.range_constexpr(cute.size(accumulators)):
                            fragment_coord = cute.idx2crd(
                                value_idx,
                                accumulators.shape,
                            )
                            global_coord = tCpC[fragment_coord]
                            if global_coord[0] < mMessageOutput.shape[0]:
                                tCgC[fragment_coord] = accumulators[fragment_coord]
                    else:
                        cute.autovec_copy(accumulators, tCgC)
                else:
                    cute.autovec_copy(accumulators, tCgC)

            if warp_idx == 0:
                mainloop_pipeline.producer_tail(producer_state)

    class _DualRadialW1Backward(_DualRadialW1Base):
        """One-launch source adjoint consuming both contiguous output grads."""

        # Narrow RBF derivatives use one physical N32 tile.

        def __init__(self, *, predicated_rows: bool, output_width: int = _INPUT_WIDTH) -> None:
            super().__init__(predicated_rows=predicated_rows)
            if output_width not in (32, _INPUT_WIDTH):
                raise ValueError("W1 adjoint width must be RBF32 or full288")
            self.output_width = output_width
            self.tile_n = 32 if output_width == 32 else _BACKWARD_TILE_N
            self.cta_tiler = (_TILE_M, self.tile_n, _BLOCK_K)

        @cute.jit
        def __call__(
            self,
            mGradEdge: cute.Tensor,
            mGradMessage: cute.Tensor,
            mWeightP0: cute.Tensor,
            mWeightP1: cute.Tensor,
            mWeightP2: cute.Tensor,
            mGradSource: cute.Tensor,
            stream: CUstream,
        ) -> None:
            tiled_mma = make_bf16_tiled_mma(_TILE_M, self.tile_n)
            b_layout = sm90_utils.make_smem_layout_b(
                cutlass.tensor_utils.LayoutEnum.ROW_MAJOR,
                self.cta_tiler,
                cutlass.BFloat16,
                _STAGES,
            )
            tma_p0, tma_tensor_p0 = self._make_tma_atom(mWeightP0, b_layout)
            tma_p1, tma_tensor_p1 = self._make_tma_atom(mWeightP1, b_layout)
            tma_p2, tma_tensor_p2 = self._make_tma_atom(mWeightP2, b_layout)

            @cute.struct
            class SharedStorage:
                pipeline_barriers: cute.struct.MemRange[
                    cutlass.Int64,
                    _STAGES * 2,
                ]
                b_p0: cute.struct.Align[
                    cute.struct.MemRange[
                        cutlass.BFloat16,
                        cute.cosize(b_layout),
                    ],
                    1024,
                ]
                b_p1: cute.struct.Align[
                    cute.struct.MemRange[
                        cutlass.BFloat16,
                        cute.cosize(b_layout),
                    ],
                    1024,
                ]
                b_p2: cute.struct.Align[
                    cute.struct.MemRange[
                        cutlass.BFloat16,
                        cute.cosize(b_layout),
                    ],
                    1024,
                ]

            self.shared_storage = SharedStorage
            row_tiles = cute.ceil_div(mGradEdge.shape[0], _TILE_M)
            self.kernel(
                mGradEdge,
                mGradMessage,
                tma_p0,
                tma_tensor_p0,
                tma_p1,
                tma_tensor_p1,
                tma_p2,
                tma_tensor_p2,
                mGradSource,
                tiled_mma,
                b_layout,
            ).launch(
                grid=[row_tiles, cute.ceil_div(self.output_width, self.tile_n), 1],
                block=[_THREADS, 1, 1],
                cluster=(1, 1, 1),
                stream=stream,
            )

        @cute.kernel
        def kernel(
            self,
            mGradEdge: cute.Tensor,
            mGradMessage: cute.Tensor,
            tma_p0: cute.CopyAtom,
            mWeightP0: cute.Tensor,
            tma_p1: cute.CopyAtom,
            mWeightP1: cute.Tensor,
            tma_p2: cute.CopyAtom,
            mWeightP2: cute.Tensor,
            mGradSource: cute.Tensor,
            tiled_mma: cute.TiledMma,
            b_layout: cute.ComposedLayout,
        ) -> None:
            tidx, _, _ = cute.arch.thread_idx()
            row_tile, output_tile, _ = cute.arch.block_idx()
            destination_block = output_tile // (_PATH_WIDTH // self.tile_n)
            n_half = cute.arch.make_warp_uniform(output_tile % (_PATH_WIDTH // self.tile_n))
            warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
            destination_block = cute.arch.make_warp_uniform(destination_block)
            if warp_idx == 0:
                cute.nvgpu.cpasync.prefetch_descriptor(tma_p0)
                cute.nvgpu.cpasync.prefetch_descriptor(tma_p1)
                cute.nvgpu.cpasync.prefetch_descriptor(tma_p2)

            allocator = cutlass.memory.SmemAllocator()
            storage = allocator.allocate(self.shared_storage)
            sB_p0 = storage.b_p0.get_tensor(
                b_layout.outer,
                swizzle=b_layout.inner,
            )
            sB_p1 = storage.b_p1.get_tensor(
                b_layout.outer,
                swizzle=b_layout.inner,
            )
            sB_p2 = storage.b_p2.get_tensor(
                b_layout.outer,
                swizzle=b_layout.inner,
            )
            mainloop_pipeline = pipeline.PipelineTmaAsync.create(
                barrier_storage=storage.pipeline_barriers.data_ptr(),
                num_stages=_STAGES,
                producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
                consumer_group=pipeline.CooperativeGroup(
                    pipeline.Agent.Thread,
                    _THREADS // 32,
                ),
                tx_count=(
                    cute.size_in_bytes(
                        cutlass.BFloat16,
                        cute.slice_(b_layout, (None, None, 0)),
                    )
                    * 3
                ),
                cta_layout_vmnk=cute.make_layout((1, 1, 1, 1)),
                defer_sync=True,
            )
            pipeline_init_arrive(cluster_shape_mn=(1, 1), is_relaxed=True)

            thr_mma = tiled_mma.get_slice(tidx)
            tBsB_p0 = tiled_mma.make_fragment_B(thr_mma.partition_B(sB_p0))
            tBsB_p1 = tiled_mma.make_fragment_B(thr_mma.partition_B(sB_p1))
            tBsB_p2 = tiled_mma.make_fragment_B(thr_mma.partition_B(sB_p2))
            gB_p0_all = cute.local_tile(
                mWeightP0,
                cute.slice_(self.cta_tiler, (0, None, None)),
                (None, None, None),
            )
            gB_p1_all = cute.local_tile(
                mWeightP1,
                cute.slice_(self.cta_tiler, (0, None, None)),
                (None, None, None),
            )
            gB_p2_all = cute.local_tile(
                mWeightP2,
                cute.slice_(self.cta_tiler, (0, None, None)),
                (None, None, None),
            )
            tBsB_p0_tma, tBgB_p0_all = cute.nvgpu.cpasync.tma_partition(
                tma_p0,
                0,
                cute.make_layout(1),
                cute.group_modes(sB_p0, 0, 2),
                cute.group_modes(gB_p0_all, 0, 2),
            )
            tBsB_p1_tma, tBgB_p1_all = cute.nvgpu.cpasync.tma_partition(
                tma_p1,
                0,
                cute.make_layout(1),
                cute.group_modes(sB_p1, 0, 2),
                cute.group_modes(gB_p1_all, 0, 2),
            )
            tBsB_p2_tma, tBgB_p2_all = cute.nvgpu.cpasync.tma_partition(
                tma_p2,
                0,
                cute.make_layout(1),
                cute.group_modes(sB_p2, 0, 2),
                cute.group_modes(gB_p2_all, 0, 2),
            )

            a_template = cute.make_tensor(
                mGradEdge.iterator,
                cute.make_layout(
                    (mGradEdge.shape[0], _PATH_WIDTH, 1),
                    stride=(_EDGE_WIDTH, 1, 0),
                ),
            )
            gA_template = cute.local_tile(
                a_template,
                self.cta_tiler,
                (row_tile, 0, None, 0),
                proj=(1, None, 1),
            )
            tAgA_template = thr_mma.partition_A(gA_template)
            first_a_tile = tAgA_template[(None, None, None, 0)]
            tArA_p0 = tiled_mma.make_fragment_A(first_a_tile)
            tArA_p1 = tiled_mma.make_fragment_A(first_a_tile)
            tArA_p2 = tiled_mma.make_fragment_A(first_a_tile)
            tArA_raw = cute.make_rmem_tensor_like(tArA_p0, cutlass.Float32)
            flat_layout = cute.make_layout(cute.size(tArA_p0))
            flat_a_raw = cute.make_tensor(tArA_raw.iterator, flat_layout)
            flat_a_p0 = cute.make_tensor(tArA_p0.iterator, flat_layout)
            flat_a_p1 = cute.make_tensor(tArA_p1.iterator, flat_layout)
            flat_a_p2 = cute.make_tensor(tArA_p2.iterator, flat_layout)
            num_k_blocks = cute.size(tArA_p0, mode=[2])

            c_view = cute.make_tensor(
                mGradSource.iterator + cute.assume(destination_block * _PATH_WIDTH, divby=4),
                cute.make_layout(
                    (mGradSource.shape[0], _PATH_WIDTH, 1),
                    stride=(self.output_width, 1, 0),
                ),
            )
            gC = cute.local_tile(
                c_view,
                self.cta_tiler,
                (row_tile, n_half, None, 0),
                proj=(1, 1, None),
            )
            tCgC = thr_mma.partition_C(gC)
            accumulators = cute.make_rmem_tensor(tCgC.shape, cutlass.Float32)
            partial = cute.make_rmem_tensor(tCgC.shape, cutlass.Float32)
            c_coords = cute.make_identity_tensor(c_view.shape)
            gC_coords = cute.local_tile(
                c_coords,
                self.cta_tiler,
                (row_tile, n_half, None, 0),
                proj=(1, 1, None),
            )
            tCpC = thr_mma.partition_C(gC_coords)

            if cutlass.const_expr(self.predicated_rows):
                a_coords = cute.make_identity_tensor(a_template.shape)
                gA_coords = cute.local_tile(
                    a_coords,
                    self.cta_tiler,
                    (row_tile, 0, None, 0),
                    proj=(1, None, 1),
                )
                tApA = thr_mma.partition_A(gA_coords)

            pipeline_init_wait(cluster_shape_mn=(1, 1))
            producer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Producer,
                _STAGES,
            )
            consumer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer,
                _STAGES,
            )
            tiled_mma.set(cute.nvgpu.warpgroup.Field.ACCUMULATE, True)
            accumulators.fill(0.0)
            row_tiles = cute.ceil_div(mGradEdge.shape[0], _TILE_M)

            for source_block in cutlass.range_constexpr(_OUTPUT_BLOCKS):
                if cutlass.const_expr(source_block == 0):
                    a_view = cute.make_tensor(
                        mGradEdge.iterator,
                        cute.make_layout(
                            (mGradEdge.shape[0], _PATH_WIDTH, 1),
                            stride=(_EDGE_WIDTH, 1, 0),
                        ),
                    )
                else:
                    source_offset = (source_block - 1) * _PATH_WIDTH
                    a_view = cute.make_tensor(
                        mGradMessage.iterator + cute.assume(source_offset, divby=4),
                        cute.make_layout(
                            (mGradMessage.shape[0], _PATH_WIDTH, 1),
                            stride=(_MESSAGE_WIDTH, 1, 0),
                        ),
                    )
                gA = cute.local_tile(
                    a_view,
                    self.cta_tiler,
                    (row_tile, 0, None, 0),
                    proj=(1, None, 1),
                )
                tAgA = thr_mma.partition_A(gA)
                group_idx = cute.arch.make_warp_uniform(
                    source_block * _INPUT_BLOCKS + destination_block
                )
                tBgB_p0 = tBgB_p0_all[(None, n_half, None, group_idx)]
                tBgB_p1 = tBgB_p1_all[(None, n_half, None, group_idx)]
                tBgB_p2 = tBgB_p2_all[(None, n_half, None, group_idx)]

                for k_tile in cutlass.range_constexpr(_FULL_K_TILES):
                    partial.fill(0.0)
                    if warp_idx == 0:
                        mainloop_pipeline.producer_acquire(producer_state)
                        barrier = mainloop_pipeline.producer_get_barrier(producer_state)
                        cute.copy(
                            tma_p0,
                            tBgB_p0[(None, k_tile)],
                            tBsB_p0_tma[(None, producer_state.index)],
                            tma_bar_ptr=barrier,
                        )
                        cute.copy(
                            tma_p1,
                            tBgB_p1[(None, k_tile)],
                            tBsB_p1_tma[(None, producer_state.index)],
                            tma_bar_ptr=barrier,
                        )
                        cute.copy(
                            tma_p2,
                            tBgB_p2[(None, k_tile)],
                            tBsB_p2_tma[(None, producer_state.index)],
                            tma_bar_ptr=barrier,
                        )
                        mainloop_pipeline.producer_commit(producer_state)
                        producer_state.advance()

                    if cutlass.const_expr(self.predicated_rows):
                        if row_tile == row_tiles - 1:
                            tArA_raw.fill(0.0)
                            a_tile = tAgA[(None, None, None, k_tile)]
                            a_coord_tile = tApA[(None, None, None, k_tile)]
                            for value_idx in cutlass.range_constexpr(cute.size(tArA_raw)):
                                fragment_coord = cute.idx2crd(
                                    value_idx,
                                    tArA_raw.shape,
                                )
                                global_coord = a_coord_tile[fragment_coord]
                                if global_coord[0] < mGradEdge.shape[0]:
                                    tArA_raw[fragment_coord] = a_tile[fragment_coord]
                        else:
                            tArA_raw.store(tAgA[(None, None, None, k_tile)].load())
                    else:
                        tArA_raw.store(tAgA[(None, None, None, k_tile)].load())
                    for value_idx in cutlass.range_constexpr(cute.size(tArA_p0)):
                        p0, p1, p2 = split_fp32(flat_a_raw[value_idx])
                        flat_a_p0[value_idx] = p0
                        flat_a_p1[value_idx] = p1
                        flat_a_p2[value_idx] = p2

                    ready = mainloop_pipeline.consumer_try_wait(consumer_state)
                    mainloop_pipeline.consumer_wait(consumer_state, ready)
                    cute.nvgpu.warpgroup.fence()
                    for k_block in cutlass.range(
                        num_k_blocks,
                        unroll_full=True,
                    ):
                        a_coord = (None, None, k_block)
                        b_coord = (
                            None,
                            None,
                            k_block,
                            consumer_state.index,
                        )
                        accumulate_bf16x6_tile(
                            tiled_mma,
                            partial,
                            tArA_p0[a_coord],
                            tArA_p1[a_coord],
                            tArA_p2[a_coord],
                            tBsB_p0[b_coord],
                            tBsB_p1[b_coord],
                            tBsB_p2[b_coord],
                        )
                    cute.nvgpu.warpgroup.commit_group()
                    cute.nvgpu.warpgroup.wait_group(0)
                    # Finish this BK32 chain; FP32 owns the longer sum.
                    for index in cutlass.range_constexpr(cute.size(accumulators)):
                        accumulators[index] = cute.math.add(
                            accumulators[index],
                            partial[index],
                            rounding=cute.math.RoundingMode.NEAREST_EVEN,
                            ftz=False,
                        )
                    mainloop_pipeline.consumer_release(consumer_state)
                    consumer_state.advance()

            accumulators.store(accumulators.load())
            if (
                cutlass.const_expr(self.output_width == 32)
                or destination_block == _INPUT_BLOCKS - 1
            ):
                # The final N64 tile contains only 32 logical columns.
                # Scalar predication prevents stores from crossing row bounds.
                for value_idx in cutlass.range_constexpr(cute.size(accumulators)):
                    fragment_coord = cute.idx2crd(value_idx, accumulators.shape)
                    global_coord = tCpC[fragment_coord]
                    if global_coord[0] < mGradSource.shape[0] and global_coord[1] < _TAIL_WIDTH:
                        tCgC[fragment_coord] = accumulators[fragment_coord]
            else:
                if cutlass.const_expr(self.predicated_rows):
                    if row_tile == row_tiles - 1:
                        for value_idx in cutlass.range_constexpr(cute.size(accumulators)):
                            fragment_coord = cute.idx2crd(
                                value_idx,
                                accumulators.shape,
                            )
                            global_coord = tCpC[fragment_coord]
                            if global_coord[0] < mGradSource.shape[0]:
                                tCgC[fragment_coord] = accumulators[fragment_coord]
                    else:
                        cute.autovec_copy(accumulators, tCgC)
                else:
                    cute.autovec_copy(accumulators, tCgC)

            if warp_idx == 0:
                mainloop_pipeline.producer_tail(producer_state)


def _availability_reason(device: torch.device) -> str | None:
    if not CUTE_AVAILABLE:
        assert _IMPORT_ERROR is not None  # noqa: S101 - Failed optional import records its original exception.
        return f"CuTe DSL import failed: {type(_IMPORT_ERROR).__name__}: {_IMPORT_ERROR}"
    return _unavailable_reason(device)


def _compile_key(tensors: tuple[torch.Tensor, ...]) -> _CompileKey:
    index = tensors[0].device.index
    if index is None:
        index = torch.cuda.current_device()
    return _CompileKey(
        device_index=index,
        architecture=torch.cuda.get_device_capability(index),
        predicated_rows=bool(tensors[0].shape[0] % _TILE_M),
        layouts=tuple(tuple(int(stride) for stride in tensor.stride()) for tensor in tensors),
    )


def _get_forward_compiled(key: _CompileKey) -> Any:
    with _LOCK:
        cached = _FORWARD_CACHE.get(key)
        if cached is not None:
            return cached

        fake_tensors = forward_fake_tensors(
            key.layouts,
            input_width=_INPUT_WIDTH,
            edge_width=_EDGE_WIDTH,
            message_width=_MESSAGE_WIDTH,
            output_width=_OUTPUT_WIDTH,
            packed_weight_blocks=_PACKED_WEIGHT_BLOCKS,
        )
        compiled = compile_kernel(
            cute.compile,
            _DualRadialW1Forward(predicated_rows=key.predicated_rows),
            *fake_tensors,
            stream=make_fake_stream(use_tvm_ffi_env_stream=False),
            options="--enable-tvm-ffi",
        )
        _FORWARD_CACHE[key] = compiled
        return compiled


def _get_backward_compiled(key: _CompileKey, *, output_width: int = _INPUT_WIDTH) -> Any:
    with _LOCK:
        cached = _BACKWARD_CACHE.get((key, output_width))
        if cached is not None:
            return cached

        rows = cute.sym_int32()
        fake_tensors = (
            make_fake_tensor(
                cutlass.Float32,
                (rows, _EDGE_WIDTH, 1),
                key.layouts[0],
                assumed_align=_ALIGNMENT,
            ),
            make_fake_tensor(
                cutlass.Float32,
                (rows, _MESSAGE_WIDTH, 1),
                key.layouts[1],
                assumed_align=_ALIGNMENT,
            ),
            make_fake_tensor(
                cutlass.BFloat16,
                (_PATH_WIDTH, _PATH_WIDTH, _PACKED_WEIGHT_BLOCKS),
                key.layouts[2],
                assumed_align=_ALIGNMENT,
            ),
            make_fake_tensor(
                cutlass.BFloat16,
                (_PATH_WIDTH, _PATH_WIDTH, _PACKED_WEIGHT_BLOCKS),
                key.layouts[3],
                assumed_align=_ALIGNMENT,
            ),
            make_fake_tensor(
                cutlass.BFloat16,
                (_PATH_WIDTH, _PATH_WIDTH, _PACKED_WEIGHT_BLOCKS),
                key.layouts[4],
                assumed_align=_ALIGNMENT,
            ),
            make_fake_tensor(
                cutlass.Float32,
                (rows, output_width, 1),
                key.layouts[5],
                assumed_align=_ALIGNMENT,
            ),
        )
        compiled = compile_kernel(
            cute.compile,
            _DualRadialW1Backward(predicated_rows=key.predicated_rows, output_width=output_width),
            *fake_tensors,
            stream=make_fake_stream(use_tvm_ffi_env_stream=False),
            options="--enable-tvm-ffi",
        )
        _BACKWARD_CACHE[(key, output_width)] = compiled
        return compiled


def _require_uma_s(spec: UMASpec) -> None:
    if canonicalize_uma_spec(spec) is not UMA_S:
        raise ValueError("SM90 dual-radial W1 currently supports only UMA-S")


def run_dual_radial_w1_forward(
    source: torch.Tensor,
    weight_big: torch.Tensor,
    weight_small: torch.Tensor,
    bias: torch.Tensor,
    *,
    spec: UMASpec = UMA_S,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Launch the fused 288-to-(128,512) forward on the current stream."""
    _require_uma_s(spec)
    _validate_tensor(source, name="source", dtype=torch.float32, ndim=2)
    if tuple(source.shape[1:]) != (_INPUT_WIDTH,):
        raise ValueError(f"source must have shape [edges, {_INPUT_WIDTH}]")
    if source.requires_grad:
        raise ValueError("the CuTe forward source must be detached from autograd")
    if source.data_ptr() % _ALIGNMENT:
        raise ValueError(f"source must be {_ALIGNMENT}-byte aligned")
    _validate_packed_weights(
        weight_big,
        weight_small,
        device=source.device,
        packed_weight_blocks=_PACKED_WEIGHT_BLOCKS,
    )
    _validate_tensor(bias, name="bias", dtype=torch.float32, ndim=1)
    if tuple(bias.shape) != (_OUTPUT_WIDTH,):
        raise ValueError(f"bias must have shape [{_OUTPUT_WIDTH}]")
    if bias.device != source.device:
        raise ValueError("bias and source must share a CUDA device")
    if bias.requires_grad:
        raise ValueError("bias must be frozen")
    if bias.data_ptr() % _ALIGNMENT:
        raise ValueError(f"bias must be {_ALIGNMENT}-byte aligned")

    rows = int(source.shape[0])
    edge_output = torch.empty(
        (rows, _EDGE_WIDTH),
        dtype=torch.float32,
        device=source.device,
    )
    message_output = torch.empty(
        (rows, _MESSAGE_WIDTH),
        dtype=torch.float32,
        device=source.device,
    )
    if rows == 0:
        return edge_output, message_output

    source3 = _as_rank3(source.detach())
    p0_nkg, p1_nkg, p2_nkg = _as_three_nkg(
        weight_big, weight_small, packed_weight_blocks=_PACKED_WEIGHT_BLOCKS
    )
    edge_output3 = _as_rank3(edge_output)
    message_output3 = _as_rank3(message_output)
    runtime_tensors = (
        source3,
        p0_nkg,
        p1_nkg,
        p2_nkg,
        edge_output3,
        message_output3,
        bias,
    )
    reason = _availability_reason(source.device)
    if reason is not None:
        raise RuntimeError(reason)
    with torch.cuda.device(source.device):
        compiled = _get_forward_compiled(_compile_key(runtime_tensors))
        stream = torch.cuda.current_stream(source.device)
        compiled(*runtime_tensors, CUstream(stream.cuda_stream))
    return edge_output, message_output


def _run_backward(
    grad_edge: torch.Tensor,
    grad_message: torch.Tensor,
    weight_big: torch.Tensor,
    weight_small: torch.Tensor,
    *,
    spec: UMASpec = UMA_S,
    output_width: int,
) -> torch.Tensor:
    """Launch the one-kernel shared source adjoint on the current stream."""
    _require_uma_s(spec)
    if output_width not in (32, _INPUT_WIDTH):
        raise ValueError("W1 adjoint width must be RBF32 or full288")
    _validate_tensor(grad_edge, name="grad_edge", dtype=torch.float32, ndim=2)
    _validate_tensor(
        grad_message,
        name="grad_message",
        dtype=torch.float32,
        ndim=2,
    )
    rows = int(grad_edge.shape[0])
    if tuple(grad_edge.shape) != (rows, _EDGE_WIDTH):
        raise ValueError(f"grad_edge must have shape [edges, {_EDGE_WIDTH}]")
    if tuple(grad_message.shape) != (rows, _MESSAGE_WIDTH):
        raise ValueError(f"grad_message must have shape [edges, {_MESSAGE_WIDTH}]")
    if grad_edge.requires_grad or grad_message.requires_grad:
        raise ValueError("CuTe adjoint inputs must be detached from autograd")
    if grad_message.device != grad_edge.device:
        raise ValueError("both dual-radial gradients must share a device")
    for name, tensor in (
        ("grad_edge", grad_edge),
        ("grad_message", grad_message),
    ):
        if tensor.data_ptr() % _ALIGNMENT:
            raise ValueError(f"{name} must be {_ALIGNMENT}-byte aligned")
    _validate_packed_weights(
        weight_big,
        weight_small,
        device=grad_edge.device,
        packed_weight_blocks=_PACKED_WEIGHT_BLOCKS,
    )

    grad_source = torch.empty(
        (rows, output_width),
        dtype=torch.float32,
        device=grad_edge.device,
    )
    if rows == 0:
        return grad_source

    grad_edge3 = _as_rank3(grad_edge.detach())
    grad_message3 = _as_rank3(grad_message.detach())
    p0_nkg, p1_nkg, p2_nkg = _as_three_nkg(
        weight_big, weight_small, packed_weight_blocks=_PACKED_WEIGHT_BLOCKS
    )
    grad_source3 = _as_rank3(grad_source)
    runtime_tensors = (
        grad_edge3,
        grad_message3,
        p0_nkg,
        p1_nkg,
        p2_nkg,
        grad_source3,
    )
    reason = _availability_reason(grad_edge.device)
    if reason is not None:
        raise RuntimeError(reason)
    with torch.cuda.device(grad_edge.device):
        compiled = _get_backward_compiled(_compile_key(runtime_tensors), output_width=output_width)
        stream = torch.cuda.current_stream(grad_edge.device)
        compiled(*runtime_tensors, CUstream(stream.cuda_stream))
    return grad_source


def run_dual_radial_w1_backward(
    grad_edge: torch.Tensor,
    grad_message: torch.Tensor,
    weight_big: torch.Tensor,
    weight_small: torch.Tensor,
    *,
    spec: UMASpec = UMA_S,
) -> torch.Tensor:
    """Preserve the generic full288 source-derivative contract."""
    return _run_backward(
        grad_edge, grad_message, weight_big, weight_small, spec=spec, output_width=_INPUT_WIDTH
    )


def run_rbf_backward(
    grad_edge: torch.Tensor,
    grad_message: torch.Tensor,
    weight_big: torch.Tensor,
    weight_small: torch.Tensor,
    *,
    spec: UMASpec = UMA_S,
) -> torch.Tensor:
    """Explicit frozen-inference derivative of only the first32 RBF inputs."""
    return _run_backward(
        grad_edge, grad_message, weight_big, weight_small, spec=spec, output_width=32
    )


__all__ = [
    "CUTE_AVAILABLE",
    "run_dual_radial_w1_backward",
    "run_rbf_backward",
    "run_dual_radial_w1_forward",
]


_ELEMENT_FORWARD_CACHE: dict[tuple[_CompileKey, int, int], Any] = {}


def _get_element_forward_compiled(key: _CompileKey, partial_index: int, species_count: int) -> Any:
    cache_key = (key, partial_index, species_count)
    with _LOCK:
        cached = _ELEMENT_FORWARD_CACHE.get(cache_key)
        if cached is not None:
            return cached
        rows = cute.sym_int32()
        source_width = 32 if partial_index == -1 else _INPUT_WIDTH
        shapes = (
            (rows, source_width, 1),
            (128, 128, 15),
            (128, 128, 15),
            (128, 128, 15),
            (rows, 128, 1),
            (rows, 512, 1),
            (640,),
            (rows,),
            (rows,),
            (species_count, 8, 640),
        )
        dtypes = (
            cutlass.Float32,
            cutlass.BFloat16,
            cutlass.BFloat16,
            cutlass.BFloat16,
            cutlass.Float32,
            cutlass.Float32,
            cutlass.Float32,
            cutlass.Int32,
            cutlass.Int32,
            cutlass.Float32,
        )
        tensors = tuple(
            make_fake_tensor(dtype, shape, layout, assumed_align=_ALIGNMENT)
            for dtype, shape, layout in zip(dtypes, shapes, key.layouts, strict=True)
        )
        leaf = _DualRadialW1Forward(
            predicated_rows=key.predicated_rows, partial_index=partial_index
        )
        compiled = compile_kernel(
            cute.compile,
            leaf.element,
            *tensors,
            stream=make_fake_stream(use_tvm_ffi_env_stream=False),
            options="--enable-tvm-ffi",
        )
        _ELEMENT_FORWARD_CACHE[cache_key] = compiled
        return compiled


def run_element_forward(
    source, source_ids, target_ids, partials, weight_big, weight_small, bias, *, partial_index=-1
):
    """RBF plus eight cached chains, or one raw chain for frozen preparation.

    This is an internal no-autograd launch. The full288 public forward is unchanged.
    Invalid atomic IDs produce a nonfinite row without accessing outside the table.
    """
    source_ids = compact_indices(source_ids, name="source_ids")
    target_ids = compact_indices(target_ids, name="target_ids")
    if partial_index not in range(-1, 9):
        raise ValueError("Expected runtime -1 or one raw BK32 chain in 0..8")
    source_width = 32 if partial_index == -1 else _INPUT_WIDTH
    for name, value, dtype, rank in (
        ("source", source, torch.float32, 2),
        ("source_ids", source_ids, torch.int32, 1),
        ("target_ids", target_ids, torch.int32, 1),
        ("partials", partials, torch.float32, 3),
        ("bias", bias, torch.float32, 1),
    ):
        _validate_tensor(value, name=name, dtype=dtype, ndim=rank)
        if value.device != source.device or value.requires_grad or value.data_ptr() % _ALIGNMENT:
            raise ValueError(f"{name} must be frozen and aligned on the source device")
    rows = source.shape[0]
    if (
        source.shape[1] != source_width
        or tuple(partials.shape[1:]) != (8, 640)
        or partials.shape[0] < 1
    ):
        raise ValueError("Unexpected source width or element-partial table shape")
    if source_ids.shape != (rows,) or target_ids.shape != (rows,) or bias.shape != (640,):
        raise ValueError("Unexpected atomic-ID or bias shape")
    _validate_packed_weights(
        weight_big,
        weight_small,
        device=source.device,
        packed_weight_blocks=_PACKED_WEIGHT_BLOCKS,
    )
    reason = _availability_reason(source.device)
    if reason is not None:
        raise RuntimeError(reason)
    edge = source.new_empty((rows, _EDGE_WIDTH))
    message = source.new_empty((rows, _MESSAGE_WIDTH))
    if rows == 0:
        return edge, message
    p0, p1, p2 = _as_three_nkg(weight_big, weight_small, packed_weight_blocks=_PACKED_WEIGHT_BLOCKS)
    tensors = (
        _as_rank3(source),
        p0,
        p1,
        p2,
        _as_rank3(edge),
        _as_rank3(message),
        bias,
        source_ids,
        target_ids,
        partials,
    )
    with torch.cuda.device(source.device):
        compiled = _get_element_forward_compiled(
            _compile_key(tensors), partial_index, partials.shape[0]
        )
        compiled(*tensors, CUstream(torch.cuda.current_stream(source.device).cuda_stream))
    return edge, message
