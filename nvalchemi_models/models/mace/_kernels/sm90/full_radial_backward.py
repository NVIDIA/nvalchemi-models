# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""One-launch dX for the complete supported MACE radial MLP on SM90.

This evaluates ``{384,512,1280}->64->64->64->{8,10}``.  One CTA owns one 64-row
tile throughout.  The exact-K64 final-projection adjoint is accumulated first,
written to a 64x64 FP32 shared tile, multiplied by the saved normalized-SiLU
derivative, and consumed immediately by the three-layer hidden adjoint.  No
``P x 64`` value is written to global memory.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, replace
from typing import Any

import torch

from nvalchemi_models._kernels.fastf32.runtime import compile_kernel, current_cuda_stream_handle
from nvalchemi_models._kernels.fastf32.validation import (
    INT32_MAX as _INT32_MAX,
)
from nvalchemi_models._kernels.fastf32.validation import (
    TENSOR_ALIGNMENT as _ALIGNMENT,
)
from nvalchemi_models.models.mace._kernels.radial.full_chain.shapes import (
    SUPPORTED_INPUT_WIDTHS,
    SUPPORTED_OUTPUT_WIDTHS,
)

_TILE_M = 64
_TILE_N = 64
_EXACT_BLOCK_K = 64
_HIDDEN_BLOCK_K = 16
_STAGES = 1
_THREADS = 128
_HIDDEN_WIDTH = 64
_HIDDEN_LAYERS = 3

BACKEND = "mace_full_radial_chain_dx_bf16x6_sm90"

try:
    import cutlass
    import cutlass.cute as cute
    import cutlass.pipeline as pipeline
    import cutlass.utils.hopper_helpers as sm90_utils
    from cuda.bindings.driver import CUstream
    from cutlass.cute.runtime import make_fake_stream, make_fake_tensor
    from cutlass.memory import SmemAllocator
    from cutlass.pipeline import pipeline_init_arrive, pipeline_init_wait
    from cutlass.tensor_utils import LayoutEnum

    from nvalchemi_models._kernels.fastf32.bf16x6 import split_fp32_pair
    from nvalchemi_models._kernels.fastf32.sm90 import (
        accumulate_bf16x6_tile,
        make_bf16_tiled_mma,
    )
except Exception as exc:  # pragma: no cover - optional H100 dependency
    CUTE_AVAILABLE = False
    _IMPORT_ERROR: Exception | None = exc
else:
    CUTE_AVAILABLE = True
    _IMPORT_ERROR = None


@dataclass(frozen=True, slots=True)
class _CompileKey:
    device_index: int
    architecture: tuple[int, int]
    predicated_rows: bool
    input_width: int
    grad_width: int
    layouts: tuple[tuple[int, ...], ...]


_LOCK = threading.RLock()
_CACHE: dict[_CompileKey, Any] = {}


if CUTE_AVAILABLE:

    @cutlass.dsl_user_op
    def _split_fragment(
        raw: cute.Tensor,
        big: cute.Tensor,
        small: cute.Tensor,
        tiny: cute.Tensor,
        *,
        loc: Any = None,
        ip: Any = None,
    ) -> None:
        """Preserve the qualified adjacent-pair RNE BF16x6 split order."""
        for pair_idx in range(cute.size(big) // 2):
            index0 = pair_idx * 2
            index1 = index0 + 1
            coord0 = cute.idx2crd(index0, big.shape, loc=loc, ip=ip)
            coord1 = cute.idx2crd(index1, big.shape, loc=loc, ip=ip)
            p00, p01, p10, p11, p20, p21 = split_fp32_pair(raw[coord0], raw[coord1], loc=loc, ip=ip)
            big[coord0] = p00
            big[coord1] = p01
            small[coord0] = p10
            small[coord1] = p11
            tiny[coord0] = p20
            tiny[coord1] = p21

    class _Sm90FullRadialDxBF16x6:
        """BM64/BN64 row-owned exact-K64 plus hidden-chain adjoint."""

        def __init__(
            self,
            *,
            predicated_rows: bool,
            input_width: int,
            grad_width: int,
        ) -> None:
            self.predicated_rows = predicated_rows
            self.input_width = input_width
            self.grad_width = grad_width
            self.exact_k_tiles = grad_width // _EXACT_BLOCK_K
            self.exact_tiler = (_TILE_M, _TILE_N, _EXACT_BLOCK_K)
            self.hidden_tiler = (_TILE_M, _TILE_N, _HIDDEN_BLOCK_K)

        def _make_tma_atom(
            self,
            tensor: cute.Tensor,
            smem_layout_staged: cute.ComposedLayout,
            tile_shape: tuple[int, int],
        ) -> tuple[cute.CopyAtom, cute.Tensor]:
            smem_layout = cute.slice_(smem_layout_staged, (None, None, 0))
            return cute.nvgpu.cpasync.make_tiled_tma_atom(
                cute.nvgpu.cpasync.CopyBulkTensorTileG2SOp(),
                tensor,
                smem_layout,
                tile_shape,
            )

        @cute.jit
        def __call__(
            self,
            mGradOutput: cute.Tensor,
            mDerivative: cute.Tensor,
            mExactB0: cute.Tensor,
            mExactB1: cute.Tensor,
            mExactB2: cute.Tensor,
            mHiddenB0: cute.Tensor,
            mHiddenB1: cute.Tensor,
            mHiddenB2: cute.Tensor,
            mGradInput: cute.Tensor,
            stream: CUstream,
        ) -> None:
            tiled_mma = make_bf16_tiled_mma(_TILE_M, _TILE_N)
            exact_b_layout = sm90_utils.make_smem_layout_b(
                LayoutEnum.ROW_MAJOR,
                self.exact_tiler,
                cutlass.BFloat16,
                _STAGES,
            )
            hidden_b_layout = sm90_utils.make_smem_layout_b(
                LayoutEnum.ROW_MAJOR,
                self.hidden_tiler,
                cutlass.BFloat16,
                _STAGES,
            )
            scratch_layout = cute.make_layout(
                (_TILE_M, _HIDDEN_WIDTH, 1),
                stride=(_HIDDEN_WIDTH, 1, 0),
            )
            exact_tma0, exact_tensor0 = self._make_tma_atom(
                mExactB0, exact_b_layout, (_TILE_N, _EXACT_BLOCK_K)
            )
            exact_tma1, exact_tensor1 = self._make_tma_atom(
                mExactB1, exact_b_layout, (_TILE_N, _EXACT_BLOCK_K)
            )
            exact_tma2, exact_tensor2 = self._make_tma_atom(
                mExactB2, exact_b_layout, (_TILE_N, _EXACT_BLOCK_K)
            )
            hidden_tma0, hidden_tensor0 = self._make_tma_atom(
                mHiddenB0, hidden_b_layout, (_TILE_N, _HIDDEN_BLOCK_K)
            )
            hidden_tma1, hidden_tensor1 = self._make_tma_atom(
                mHiddenB1, hidden_b_layout, (_TILE_N, _HIDDEN_BLOCK_K)
            )
            hidden_tma2, hidden_tensor2 = self._make_tma_atom(
                mHiddenB2, hidden_b_layout, (_TILE_N, _HIDDEN_BLOCK_K)
            )

            @cute.struct
            class SharedStorage:
                exact_barriers: cute.struct.MemRange[cutlass.Int64, _STAGES * 2]
                hidden_barriers: cute.struct.MemRange[cutlass.Int64, _STAGES * 2]
                scratch: cute.struct.Align[
                    cute.struct.MemRange[cutlass.Float32, cute.cosize(scratch_layout)],
                    16,
                ]
                # The hidden B views use only the prefix of these exact-K64
                # allocations after the exact pipeline is fully drained.
                b0: cute.struct.Align[
                    cute.struct.MemRange[cutlass.BFloat16, cute.cosize(exact_b_layout)],
                    1024,
                ]
                b1: cute.struct.Align[
                    cute.struct.MemRange[cutlass.BFloat16, cute.cosize(exact_b_layout)],
                    1024,
                ]
                b2: cute.struct.Align[
                    cute.struct.MemRange[cutlass.BFloat16, cute.cosize(exact_b_layout)],
                    1024,
                ]

            self.shared_storage = SharedStorage
            self.kernel(
                mGradOutput,
                mDerivative,
                exact_tma0,
                exact_tensor0,
                exact_tma1,
                exact_tensor1,
                exact_tma2,
                exact_tensor2,
                hidden_tma0,
                hidden_tensor0,
                hidden_tma1,
                hidden_tensor1,
                hidden_tma2,
                hidden_tensor2,
                mGradInput,
                tiled_mma,
                exact_b_layout,
                hidden_b_layout,
                scratch_layout,
            ).launch(
                grid=(cute.ceil_div(mGradOutput.shape[0], _TILE_M), 1, 1),
                block=[_THREADS, 1, 1],
                cluster=(1, 1, 1),
                stream=stream,
            )

        @cute.kernel
        def kernel(
            self,
            mGradOutput: cute.Tensor,
            mDerivative: cute.Tensor,
            exact_tma0: cute.CopyAtom,
            mExactB0: cute.Tensor,
            exact_tma1: cute.CopyAtom,
            mExactB1: cute.Tensor,
            exact_tma2: cute.CopyAtom,
            mExactB2: cute.Tensor,
            hidden_tma0: cute.CopyAtom,
            mHiddenB0: cute.Tensor,
            hidden_tma1: cute.CopyAtom,
            mHiddenB1: cute.Tensor,
            hidden_tma2: cute.CopyAtom,
            mHiddenB2: cute.Tensor,
            mGradInput: cute.Tensor,
            tiled_mma: cute.TiledMma,
            exact_b_layout: cute.ComposedLayout,
            hidden_b_layout: cute.ComposedLayout,
            scratch_layout: cute.Layout,
        ) -> None:
            tidx, _, _ = cute.arch.thread_idx()
            row_tile, _, _ = cute.arch.block_idx()
            row_tile = cute.arch.make_warp_uniform(row_tile)
            warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
            if warp_idx == 0:
                cute.nvgpu.cpasync.prefetch_descriptor(exact_tma0)
                cute.nvgpu.cpasync.prefetch_descriptor(exact_tma1)
                cute.nvgpu.cpasync.prefetch_descriptor(exact_tma2)
                cute.nvgpu.cpasync.prefetch_descriptor(hidden_tma0)
                cute.nvgpu.cpasync.prefetch_descriptor(hidden_tma1)
                cute.nvgpu.cpasync.prefetch_descriptor(hidden_tma2)

            allocator = SmemAllocator()
            storage = allocator.allocate(self.shared_storage)
            sScratch = storage.scratch.get_tensor(scratch_layout)
            sExactB0 = storage.b0.get_tensor(exact_b_layout.outer, swizzle=exact_b_layout.inner)
            sExactB1 = storage.b1.get_tensor(exact_b_layout.outer, swizzle=exact_b_layout.inner)
            sExactB2 = storage.b2.get_tensor(exact_b_layout.outer, swizzle=exact_b_layout.inner)
            sHiddenB0 = storage.b0.get_tensor(hidden_b_layout.outer, swizzle=hidden_b_layout.inner)
            sHiddenB1 = storage.b1.get_tensor(hidden_b_layout.outer, swizzle=hidden_b_layout.inner)
            sHiddenB2 = storage.b2.get_tensor(hidden_b_layout.outer, swizzle=hidden_b_layout.inner)

            exact_pipeline = pipeline.PipelineTmaAsync.create(
                barrier_storage=storage.exact_barriers.data_ptr(),
                num_stages=_STAGES,
                producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
                consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, _THREADS // 32),
                tx_count=(
                    cute.size_in_bytes(
                        cutlass.BFloat16, cute.slice_(exact_b_layout, (None, None, 0))
                    )
                    * 3
                ),
                cta_layout_vmnk=cute.make_layout((1, 1, 1, 1)),
                defer_sync=True,
            )
            hidden_pipeline = pipeline.PipelineTmaAsync.create(
                barrier_storage=storage.hidden_barriers.data_ptr(),
                num_stages=_STAGES,
                producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
                consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, _THREADS // 32),
                tx_count=(
                    cute.size_in_bytes(
                        cutlass.BFloat16, cute.slice_(hidden_b_layout, (None, None, 0))
                    )
                    * 3
                ),
                cta_layout_vmnk=cute.make_layout((1, 1, 1, 1)),
                defer_sync=True,
            )
            pipeline_init_arrive(cluster_shape_mn=(1, 1), is_relaxed=True)

            thr_mma = tiled_mma.get_slice(tidx)
            eBsB0 = tiled_mma.make_fragment_B(thr_mma.partition_B(sExactB0))
            eBsB1 = tiled_mma.make_fragment_B(thr_mma.partition_B(sExactB1))
            eBsB2 = tiled_mma.make_fragment_B(thr_mma.partition_B(sExactB2))
            hBsB0 = tiled_mma.make_fragment_B(thr_mma.partition_B(sHiddenB0))
            hBsB1 = tiled_mma.make_fragment_B(thr_mma.partition_B(sHiddenB1))
            hBsB2 = tiled_mma.make_fragment_B(thr_mma.partition_B(sHiddenB2))

            eB0All = cute.local_tile(
                mExactB0, cute.slice_(self.exact_tiler, (0, None, None)), (None, None, None)
            )
            eB1All = cute.local_tile(
                mExactB1, cute.slice_(self.exact_tiler, (0, None, None)), (None, None, None)
            )
            eB2All = cute.local_tile(
                mExactB2, cute.slice_(self.exact_tiler, (0, None, None)), (None, None, None)
            )
            eBsB0Tma, eBgB0All = cute.nvgpu.cpasync.tma_partition(
                exact_tma0,
                0,
                cute.make_layout(1),
                cute.group_modes(sExactB0, 0, 2),
                cute.group_modes(eB0All, 0, 2),
            )
            eBsB1Tma, eBgB1All = cute.nvgpu.cpasync.tma_partition(
                exact_tma1,
                0,
                cute.make_layout(1),
                cute.group_modes(sExactB1, 0, 2),
                cute.group_modes(eB1All, 0, 2),
            )
            eBsB2Tma, eBgB2All = cute.nvgpu.cpasync.tma_partition(
                exact_tma2,
                0,
                cute.make_layout(1),
                cute.group_modes(sExactB2, 0, 2),
                cute.group_modes(eB2All, 0, 2),
            )

            hB0All = cute.local_tile(
                mHiddenB0, cute.slice_(self.hidden_tiler, (0, None, None)), (None, None, None)
            )
            hB1All = cute.local_tile(
                mHiddenB1, cute.slice_(self.hidden_tiler, (0, None, None)), (None, None, None)
            )
            hB2All = cute.local_tile(
                mHiddenB2, cute.slice_(self.hidden_tiler, (0, None, None)), (None, None, None)
            )
            hBsB0Tma, hBgB0All = cute.nvgpu.cpasync.tma_partition(
                hidden_tma0,
                0,
                cute.make_layout(1),
                cute.group_modes(sHiddenB0, 0, 2),
                cute.group_modes(hB0All, 0, 2),
            )
            hBsB1Tma, hBgB1All = cute.nvgpu.cpasync.tma_partition(
                hidden_tma1,
                0,
                cute.make_layout(1),
                cute.group_modes(sHiddenB1, 0, 2),
                cute.group_modes(hB1All, 0, 2),
            )
            hBsB2Tma, hBgB2All = cute.nvgpu.cpasync.tma_partition(
                hidden_tma2,
                0,
                cute.make_layout(1),
                cute.group_modes(sHiddenB2, 0, 2),
                cute.group_modes(hB2All, 0, 2),
            )

            gExactA = cute.local_tile(
                mGradOutput, self.exact_tiler, (row_tile, 0, None, 0), proj=(1, None, 1)
            )
            eAgA = thr_mma.partition_A(gExactA)
            exact_a_coords = cute.make_identity_tensor(mGradOutput.shape)
            gExactACoords = cute.local_tile(
                exact_a_coords,
                self.exact_tiler,
                (row_tile, 0, None, 0),
                proj=(1, None, 1),
            )
            eApA = thr_mma.partition_A(gExactACoords)

            sScratchCExact = cute.local_tile(
                sScratch, self.exact_tiler, (0, 0, None, 0), proj=(1, 1, None)
            )
            eCsScratch = thr_mma.partition_C(sScratchCExact)
            eArA0 = tiled_mma.make_fragment_A(eAgA[(None, None, None, 0)])
            eArA1 = tiled_mma.make_fragment_A(eAgA[(None, None, None, 0)])
            eArA2 = tiled_mma.make_fragment_A(eAgA[(None, None, None, 0)])
            eArRaw = cute.make_rmem_tensor_like(eArA0, cutlass.Float32)
            exact_num_k_blocks = cute.size(eArA0, mode=[2])
            exact_accum = cute.make_rmem_tensor(eCsScratch.shape, cutlass.Float32)

            pipeline_init_wait(cluster_shape_mn=(1, 1))
            exact_producer = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Producer, _STAGES
            )
            exact_consumer = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, _STAGES
            )
            tiled_mma.set(cute.nvgpu.warpgroup.Field.ACCUMULATE, True)
            exact_accum.fill(0.0)
            input_row_tiles = cute.ceil_div(mGradOutput.shape[0], _TILE_M)

            for k_tile in cutlass.range_constexpr(self.exact_k_tiles):
                if warp_idx == 0:
                    exact_pipeline.producer_acquire(exact_producer)
                    barrier = exact_pipeline.producer_get_barrier(exact_producer)
                    cute.copy(
                        exact_tma0,
                        eBgB0All[(None, 0, k_tile, 0)],
                        eBsB0Tma[(None, exact_producer.index)],
                        tma_bar_ptr=barrier,
                    )
                    cute.copy(
                        exact_tma1,
                        eBgB1All[(None, 0, k_tile, 0)],
                        eBsB1Tma[(None, exact_producer.index)],
                        tma_bar_ptr=barrier,
                    )
                    cute.copy(
                        exact_tma2,
                        eBgB2All[(None, 0, k_tile, 0)],
                        eBsB2Tma[(None, exact_producer.index)],
                        tma_bar_ptr=barrier,
                    )
                    exact_pipeline.producer_commit(exact_producer)
                    exact_producer.advance()

                if cutlass.const_expr(self.predicated_rows):
                    if row_tile >= input_row_tiles - 1:
                        eArRaw.fill(0.0)
                        a_tile = eAgA[(None, None, None, k_tile)]
                        coord_tile = eApA[(None, None, None, k_tile)]
                        for value_idx in cutlass.range_constexpr(cute.size(eArRaw)):
                            coord = cute.idx2crd(value_idx, eArRaw.shape)
                            global_coord = coord_tile[coord]
                            if global_coord[0] < mGradOutput.shape[0]:
                                eArRaw[coord] = a_tile[coord]
                    else:
                        eArRaw.store(eAgA[(None, None, None, k_tile)].load())
                else:
                    eArRaw.store(eAgA[(None, None, None, k_tile)].load())

                ready = exact_pipeline.consumer_try_wait(exact_consumer)
                for k_block in cutlass.range_constexpr(exact_num_k_blocks):
                    a_coord = (None, None, k_block)
                    b_coord = (None, None, k_block, exact_consumer.index)
                    _split_fragment(eArRaw[a_coord], eArA0[a_coord], eArA1[a_coord], eArA2[a_coord])
                    if cutlass.const_expr(k_block == 0):
                        exact_pipeline.consumer_wait(exact_consumer, ready)
                    cute.nvgpu.warpgroup.fence()
                    accumulate_bf16x6_tile(
                        tiled_mma,
                        exact_accum,
                        eArA0[a_coord],
                        eArA1[a_coord],
                        eArA2[a_coord],
                        eBsB0[b_coord],
                        eBsB1[b_coord],
                        eBsB2[b_coord],
                    )
                    cute.nvgpu.warpgroup.commit_group()
                cute.nvgpu.warpgroup.wait_group(0)
                exact_pipeline.consumer_release(exact_consumer)
                exact_consumer.advance()

            exact_accum.store(exact_accum.load())
            cute.autovec_copy(exact_accum, eCsScratch)
            if warp_idx == 0:
                exact_pipeline.producer_tail(exact_producer)
            cute.arch.sync_threads()

            # The exact B buffers are now dead. Their prefixes become the
            # one-stage hidden B buffers while the shared FP32 result is live.
            hAsScratch = thr_mma.partition_A(
                cute.local_tile(sScratch, self.hidden_tiler, (0, 0, None, 0), proj=(1, None, 1))
            )
            hCsScratch = thr_mma.partition_C(
                cute.local_tile(sScratch, self.hidden_tiler, (0, 0, None, 0), proj=(1, 1, None))
            )
            grad_input_view = cute.make_tensor(
                mGradInput.iterator,
                cute.make_layout(
                    (mGradInput.shape[0], _HIDDEN_WIDTH, 1),
                    stride=(self.input_width, 1, 0),
                ),
            )
            gHiddenOutput = cute.local_tile(
                grad_input_view, self.hidden_tiler, (row_tile, 0, None, 0), proj=(1, 1, None)
            )
            hCgOutput = thr_mma.partition_C(gHiddenOutput)
            hidden_output_coords = cute.make_identity_tensor(grad_input_view.shape)
            hCpOutput = thr_mma.partition_C(
                cute.local_tile(
                    hidden_output_coords,
                    self.hidden_tiler,
                    (row_tile, 0, None, 0),
                    proj=(1, 1, None),
                )
            )
            hArA0 = tiled_mma.make_fragment_A(hAsScratch[(None, None, None, 0)])
            hArA1 = tiled_mma.make_fragment_A(hAsScratch[(None, None, None, 0)])
            hArA2 = tiled_mma.make_fragment_A(hAsScratch[(None, None, None, 0)])
            hArRaw = cute.make_rmem_tensor_like(hArA0, cutlass.Float32)
            hidden_num_k_blocks = cute.size(hArA0, mode=[2])
            hidden_accum = cute.make_rmem_tensor(hCgOutput.shape, cutlass.Float32)
            hidden_producer = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Producer, _STAGES
            )
            hidden_consumer = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, _STAGES
            )

            for chain_step in cutlass.range_constexpr(_HIDDEN_LAYERS):
                layer = _HIDDEN_LAYERS - 1 - chain_step
                derivative_view = cute.make_tensor(
                    mDerivative.iterator + layer * _HIDDEN_WIDTH,
                    cute.make_layout(
                        (mDerivative.shape[0], _HIDDEN_WIDTH, 1),
                        stride=(_HIDDEN_LAYERS * _HIDDEN_WIDTH, 1, 0),
                    ),
                )
                hAgDerivative = thr_mma.partition_A(
                    cute.local_tile(
                        derivative_view,
                        self.hidden_tiler,
                        (row_tile, 0, None, 0),
                        proj=(1, None, 1),
                    )
                )
                derivative_coords = cute.make_identity_tensor(derivative_view.shape)
                hApDerivative = thr_mma.partition_A(
                    cute.local_tile(
                        derivative_coords,
                        self.hidden_tiler,
                        (row_tile, 0, None, 0),
                        proj=(1, None, 1),
                    )
                )
                hidden_accum.fill(0.0)
                for k_tile in cutlass.range_constexpr(4):
                    if warp_idx == 0:
                        hidden_pipeline.producer_acquire(hidden_producer)
                        barrier = hidden_pipeline.producer_get_barrier(hidden_producer)
                        cute.copy(
                            hidden_tma0,
                            hBgB0All[(None, 0, k_tile, layer)],
                            hBsB0Tma[(None, hidden_producer.index)],
                            tma_bar_ptr=barrier,
                        )
                        cute.copy(
                            hidden_tma1,
                            hBgB1All[(None, 0, k_tile, layer)],
                            hBsB1Tma[(None, hidden_producer.index)],
                            tma_bar_ptr=barrier,
                        )
                        cute.copy(
                            hidden_tma2,
                            hBgB2All[(None, 0, k_tile, layer)],
                            hBsB2Tma[(None, hidden_producer.index)],
                            tma_bar_ptr=barrier,
                        )
                        hidden_pipeline.producer_commit(hidden_producer)
                        hidden_producer.advance()

                    hArRaw.fill(0.0)
                    raw_source = hAsScratch[(None, None, None, k_tile)]
                    derivative_tile = hAgDerivative[(None, None, None, k_tile)]
                    derivative_coord_tile = hApDerivative[(None, None, None, k_tile)]
                    for value_idx in cutlass.range_constexpr(cute.size(hArRaw)):
                        coord = cute.idx2crd(value_idx, hArRaw.shape)
                        global_coord = derivative_coord_tile[coord]
                        if cutlass.const_expr(self.predicated_rows):
                            if global_coord[0] < mGradOutput.shape[0]:
                                hArRaw[coord] = raw_source[coord] * derivative_tile[coord]
                        else:
                            hArRaw[coord] = raw_source[coord] * derivative_tile[coord]

                    ready = hidden_pipeline.consumer_try_wait(hidden_consumer)
                    for k_block in cutlass.range_constexpr(hidden_num_k_blocks):
                        a_coord = (None, None, k_block)
                        b_coord = (None, None, k_block, hidden_consumer.index)
                        _split_fragment(
                            hArRaw[a_coord], hArA0[a_coord], hArA1[a_coord], hArA2[a_coord]
                        )
                        if cutlass.const_expr(k_block == 0):
                            hidden_pipeline.consumer_wait(hidden_consumer, ready)
                        cute.nvgpu.warpgroup.fence()
                        accumulate_bf16x6_tile(
                            tiled_mma,
                            hidden_accum,
                            hArA0[a_coord],
                            hArA1[a_coord],
                            hArA2[a_coord],
                            hBsB0[b_coord],
                            hBsB1[b_coord],
                            hBsB2[b_coord],
                        )
                        cute.nvgpu.warpgroup.commit_group()
                    cute.nvgpu.warpgroup.wait_group(0)
                    hidden_pipeline.consumer_release(hidden_consumer)
                    hidden_consumer.advance()

                hidden_accum.store(hidden_accum.load())
                if cutlass.const_expr(self.predicated_rows):
                    for value_idx in cutlass.range_constexpr(cute.size(hidden_accum)):
                        coord = cute.idx2crd(value_idx, hidden_accum.shape)
                        global_coord = hCpOutput[coord]
                        if global_coord[0] >= mGradOutput.shape[0]:
                            hidden_accum[coord] = cutlass.Float32(0.0)

                if cutlass.const_expr(chain_step < _HIDDEN_LAYERS - 1):
                    cute.autovec_copy(hidden_accum, hCsScratch)
                    cute.arch.sync_threads()
                else:
                    for value_idx in cutlass.range_constexpr(cute.size(hidden_accum)):
                        coord = cute.idx2crd(value_idx, hidden_accum.shape)
                        global_coord = hCpOutput[coord]
                        if global_coord[0] < mGradInput.shape[0]:
                            if global_coord[1] < self.input_width:
                                hCgOutput[coord] = hidden_accum[coord]

            if warp_idx == 0:
                hidden_pipeline.producer_tail(hidden_producer)


def _unavailable_reason(device: torch.device) -> str | None:
    if not CUTE_AVAILABLE:
        assert _IMPORT_ERROR is not None  # noqa: S101 - import-failure invariant
        return f"CuTe DSL import failed: {type(_IMPORT_ERROR).__name__}: {_IMPORT_ERROR}"
    if not torch.cuda.is_available():
        return "PyTorch reports that CUDA is unavailable"
    try:
        capability = torch.cuda.get_device_capability(device)
    except Exception as exc:  # pragma: no cover - runtime dependent
        return f"CUDA capability query failed: {type(exc).__name__}: {exc}"
    if capability != (9, 0):
        return (
            f"SM90 WGMMA requires compute capability 9.0, found sm_{capability[0]}{capability[1]}"
        )
    return None


def _validate_matrix(
    tensor: torch.Tensor, *, name: str, width: int, rows: int | None = None
) -> int:
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor")
    if tensor.dtype != torch.float32:
        raise TypeError(f"{name} must have dtype torch.float32")
    if tensor.ndim != 2 or int(tensor.shape[1]) != width:
        raise ValueError(f"{name} must have shape [rows, {width}]")
    observed = int(tensor.shape[0])
    if observed <= 0 or (rows is not None and observed != rows):
        raise ValueError(f"{name} has an invalid row extent")
    if not tensor.is_cuda or not tensor.is_contiguous() or tensor.requires_grad:
        raise ValueError(f"{name} must be detached contiguous CUDA storage")
    if tensor.data_ptr() % _ALIGNMENT:
        raise ValueError(f"{name} must be {_ALIGNMENT}-byte aligned")
    return observed


def _validate_derivatives(tensor: torch.Tensor, *, rows: int) -> None:
    if tensor.dtype != torch.float32 or tuple(tensor.shape) != (rows, 3, 64):
        raise ValueError(f"derivatives must be FP32 [{rows}, 3, 64]")
    if not tensor.is_cuda or not tensor.is_contiguous() or tensor.requires_grad:
        raise ValueError("derivatives must be detached contiguous CUDA storage")


def _validate_planes(
    planes: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    *,
    shape: tuple[int, ...],
    device: torch.device,
    name: str,
) -> None:
    for index, plane in enumerate(planes):
        if plane.dtype != torch.bfloat16 or tuple(plane.shape) != shape:
            raise ValueError(f"{name}_p{index} must be BF16 with shape {list(shape)}")
        if not plane.is_cuda or plane.device != device or not plane.is_contiguous():
            raise ValueError(f"{name}_p{index} must be contiguous on the source device")
        if plane.requires_grad or plane.data_ptr() % _ALIGNMENT:
            raise ValueError(f"{name}_p{index} must be frozen and aligned")


def _as_matrix3(tensor: torch.Tensor) -> torch.Tensor:
    rows, width = (int(value) for value in tensor.shape)
    return tensor.as_strided((rows, width, 1), (*tensor.stride(), 0))


def _as_derivative3(tensor: torch.Tensor) -> torch.Tensor:
    rows = int(tensor.shape[0])
    return tensor.as_strided(
        (rows, _HIDDEN_WIDTH, _HIDDEN_LAYERS),
        (tensor.stride(0), tensor.stride(2), tensor.stride(1)),
    )


def _as_hidden_weight3(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.permute(1, 2, 0)


def _compile_key(
    tensors: tuple[torch.Tensor, ...],
    input_width: int,
    grad_width: int,
) -> _CompileKey:
    index = tensors[0].device.index
    if index is None:
        index = torch.cuda.current_device()
    return _CompileKey(
        device_index=index,
        architecture=torch.cuda.get_device_capability(index),
        predicated_rows=bool(tensors[0].shape[0] % _TILE_M),
        input_width=input_width,
        grad_width=grad_width,
        layouts=tuple(tuple(int(stride) for stride in tensor.stride()) for tensor in tensors),
    )


def _get_compiled(key: _CompileKey) -> Any:
    with _LOCK:
        cached = _CACHE.get(key)
        if cached is not None:
            return cached
        dynamic_rows = cute.sym_int32()
        fake_grad = make_fake_tensor(
            cutlass.Float32,
            (dynamic_rows, key.grad_width, 1),
            key.layouts[0],
            assumed_align=_ALIGNMENT,
        )
        fake_derivative = make_fake_tensor(
            cutlass.Float32,
            (dynamic_rows, _HIDDEN_WIDTH, _HIDDEN_LAYERS),
            key.layouts[1],
            assumed_align=_ALIGNMENT,
        )
        fake_exact = tuple(
            make_fake_tensor(
                cutlass.BFloat16,
                (_HIDDEN_WIDTH, key.grad_width, 1),
                layout,
                assumed_align=_ALIGNMENT,
            )
            for layout in key.layouts[2:5]
        )
        fake_hidden = tuple(
            make_fake_tensor(
                cutlass.BFloat16,
                (_HIDDEN_WIDTH, _HIDDEN_WIDTH, _HIDDEN_LAYERS),
                layout,
                assumed_align=_ALIGNMENT,
            )
            for layout in key.layouts[5:8]
        )
        fake_output = make_fake_tensor(
            cutlass.Float32,
            (dynamic_rows, key.input_width, 1),
            key.layouts[8],
            assumed_align=_ALIGNMENT,
        )
        operation = _Sm90FullRadialDxBF16x6(
            predicated_rows=key.predicated_rows,
            input_width=key.input_width,
            grad_width=key.grad_width,
        )
        compiled = compile_kernel(
            cute.compile,
            operation,
            fake_grad,
            fake_derivative,
            *fake_exact,
            *fake_hidden,
            fake_output,
            stream=make_fake_stream(use_tvm_ffi_env_stream=False),
            options="--enable-tvm-ffi",
        )
        _CACHE[key] = compiled
        # Prepare both symbolic-M boundary schedules during initial warmup.
        # Later neighbor-list changes can then switch divisibility without a
        # new CuTe compilation or capacity padding.
        companion = replace(key, predicated_rows=not key.predicated_rows)
        try:
            if companion not in _CACHE:
                _get_compiled(companion)
        except BaseException:
            _CACHE.pop(key, None)
            raise
        return compiled


def run_dx_into(
    grad_output: torch.Tensor,
    derivatives: torch.Tensor,
    exact_p0: torch.Tensor,
    exact_p1: torch.Tensor,
    exact_p2: torch.Tensor,
    hidden_p0: torch.Tensor,
    hidden_p1: torch.Tensor,
    hidden_p2: torch.Tensor,
    grad_input: torch.Tensor,
) -> torch.Tensor:
    """Run radial-chain dX into a caller-owned output tensor."""
    rows = _validate_matrix(grad_output, name="grad_output", width=int(grad_output.shape[1]))
    grad_width = int(grad_output.shape[1])
    if grad_width not in SUPPORTED_OUTPUT_WIDTHS:
        raise ValueError("grad_output width must be 384, 512, or 1280")
    _validate_derivatives(derivatives, rows=rows)
    _validate_planes(
        (exact_p0, exact_p1, exact_p2),
        shape=(_HIDDEN_WIDTH, grad_width),
        device=grad_output.device,
        name="exact",
    )
    _validate_planes(
        (hidden_p0, hidden_p1, hidden_p2),
        shape=(_HIDDEN_LAYERS, _HIDDEN_WIDTH, _HIDDEN_WIDTH),
        device=grad_output.device,
        name="hidden",
    )
    if not isinstance(grad_input, torch.Tensor):
        raise TypeError("grad_input must be a torch.Tensor")
    if grad_input.ndim != 2:
        raise ValueError("grad_input must have shape [rows, input_width]")
    input_width = int(grad_input.shape[1])
    if input_width not in SUPPORTED_INPUT_WIDTHS:
        raise ValueError("grad_input width must be 8 or 10")
    _validate_matrix(grad_input, name="grad_input", width=input_width, rows=rows)
    if rows > _INT32_MAX // grad_width:
        raise ValueError("flattened address range exceeds signed int32")
    reason = _unavailable_reason(grad_output.device)
    if reason is not None:
        raise RuntimeError(reason)
    runtime = (
        _as_matrix3(grad_output.detach()),
        _as_derivative3(derivatives.detach()),
        *tuple(_as_matrix3(p) for p in (exact_p0, exact_p1, exact_p2)),
        *tuple(_as_hidden_weight3(p) for p in (hidden_p0, hidden_p1, hidden_p2)),
        _as_matrix3(grad_input),
    )
    key = _compile_key(runtime, input_width, grad_width)
    with torch.cuda.device(grad_output.device):
        compiled = _get_compiled(key)
        stream = current_cuda_stream_handle(grad_output.device)
        compiled(*runtime, CUstream(stream))
    return grad_input


def run_dx(
    grad_output: torch.Tensor,
    derivatives: torch.Tensor,
    exact_p0: torch.Tensor,
    exact_p1: torch.Tensor,
    exact_p2: torch.Tensor,
    hidden_p0: torch.Tensor,
    hidden_p1: torch.Tensor,
    hidden_p2: torch.Tensor,
    *,
    input_width: int = 10,
) -> torch.Tensor:
    """Allocate and return radial-chain input gradients."""
    if input_width not in SUPPORTED_INPUT_WIDTHS:
        raise ValueError("input_width must be 8 or 10")
    output = torch.empty(
        (grad_output.shape[0], input_width),
        dtype=torch.float32,
        device=grad_output.device,
    )
    return run_dx_into(
        grad_output,
        derivatives,
        exact_p0,
        exact_p1,
        exact_p2,
        hidden_p0,
        hidden_p1,
        hidden_p2,
        output,
    )


def compiled_artifact_count() -> int:
    """Return the number of process-local dX schedule artifacts."""
    with _LOCK:
        return len(_CACHE)


__all__ = (
    "BACKEND",
    "CUTE_AVAILABLE",
    "compiled_artifact_count",
    "run_dx",
    "run_dx_into",
)
