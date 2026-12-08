# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""One-launch MACE radial MLP forward kernel for SM90.

The kernel evaluates ``{8,10} -> 64 -> 64 -> 64 -> {384,512,1280}`` with the same
three-piece/six-product BF16x6 order as the qualified hidden-chain and exact-K64
kernels.  Normalized SiLU and its saved derivative remain FP32.  A row-major
``64 x 64`` FP32 shared tile joins the hidden chain to the final projection, so
the hidden output is never materialized in global memory.

One CTA owns one 64-row tile.  It walks the three, four, or ten final BN128
output tiles after the hidden chain, matching the already-qualified
row-persistent exact-K64 schedule.  ``M`` is symbolic; no topology, capacity,
padding, graph, or cache state enters the ABI.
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
from nvalchemi_models._kernels.fastf32.validation import (
    cuda_autocast_enabled,
)
from nvalchemi_models.models.mace._kernels.radial.full_chain.shapes import (
    SUPPORTED_INPUT_WIDTHS,
    SUPPORTED_OUTPUT_WIDTHS,
)
from nvalchemi_models.nn._o3.nonlinear import _SILU_NORMALIZE2MOM as SILU_NORMALIZE2MOM

BACKEND = "mace_full_radial_chain_forward_bf16x6_sm90"

_TILE_M = 64
_HIDDEN_TILE_N = 64
_HIDDEN_BLOCK_K = 16
_FINAL_TILE_N = 128
_FINAL_BLOCK_K = 64
_STAGES = 1
_THREADS = 128
_HIDDEN_WIDTH = 64
_HIDDEN_LAYERS = 3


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
    """Static choices and layouts defining one compiled artifact."""

    device_index: int
    architecture: tuple[int, int]
    predicated_rows: bool
    input_width: int
    output_width: int
    layouts: tuple[tuple[int, ...], ...]


_LOCK = threading.RLock()
_CACHE: dict[_CompileKey, Any] = {}


if CUTE_AVAILABLE:

    @cutlass.dsl_user_op
    def _silu_and_derivative(
        value: cutlass.Float32,
        *,
        loc: Any = None,
        ip: Any = None,
    ) -> tuple[cutlass.Float32, cutlass.Float32]:
        one = cutlass.Float32(1.0)
        scale = cutlass.Float32(SILU_NORMALIZE2MOM)
        sigmoid = one / (one + cute.math.exp(-value, loc=loc, ip=ip))
        activated = value * sigmoid * scale
        derivative = sigmoid * (one + value * (one - sigmoid)) * scale
        return activated, derivative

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
            p00, p01, p10, p11, p20, p21 = split_fp32_pair(
                raw[coord0],
                raw[coord1],
                loc=loc,
                ip=ip,
            )
            big[coord0] = p00
            big[coord1] = p01
            small[coord0] = p10
            small[coord1] = p11
            tiny[coord0] = p20
            tiny[coord1] = p21

    class _Sm90FullRadialForwardBF16x6:
        """BM64 hidden chain followed by row-persistent BN128 exact-K64."""

        def __init__(
            self,
            *,
            predicated_rows: bool,
            input_width: int,
            output_width: int,
        ) -> None:
            self.predicated_rows = predicated_rows
            self.input_width = input_width
            self.output_width = output_width
            self.output_tile_count = output_width // _FINAL_TILE_N
            self.hidden_tiler = (_TILE_M, _HIDDEN_TILE_N, _HIDDEN_BLOCK_K)
            self.final_tiler = (_TILE_M, _FINAL_TILE_N, _FINAL_BLOCK_K)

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
            mSource: cute.Tensor,
            mDerivative: cute.Tensor,
            mHiddenB0: cute.Tensor,
            mHiddenB1: cute.Tensor,
            mHiddenB2: cute.Tensor,
            mFinalB0: cute.Tensor,
            mFinalB1: cute.Tensor,
            mFinalB2: cute.Tensor,
            mOutput: cute.Tensor,
            stream: CUstream,
        ) -> None:
            hidden_mma = make_bf16_tiled_mma(_TILE_M, _HIDDEN_TILE_N)
            final_mma = make_bf16_tiled_mma(_TILE_M, _FINAL_TILE_N)
            hidden_b_layout = sm90_utils.make_smem_layout_b(
                LayoutEnum.ROW_MAJOR,
                self.hidden_tiler,
                cutlass.BFloat16,
                _STAGES,
            )
            final_b_layout = sm90_utils.make_smem_layout_b(
                LayoutEnum.ROW_MAJOR,
                self.final_tiler,
                cutlass.BFloat16,
                _STAGES,
            )
            scratch_layout = cute.make_layout(
                (_TILE_M, _HIDDEN_WIDTH, 1),
                stride=(_HIDDEN_WIDTH, 1, 0),
            )

            hidden_tma0, hidden_tensor0 = self._make_tma_atom(
                mHiddenB0,
                hidden_b_layout,
                (_HIDDEN_TILE_N, _HIDDEN_BLOCK_K),
            )
            hidden_tma1, hidden_tensor1 = self._make_tma_atom(
                mHiddenB1,
                hidden_b_layout,
                (_HIDDEN_TILE_N, _HIDDEN_BLOCK_K),
            )
            hidden_tma2, hidden_tensor2 = self._make_tma_atom(
                mHiddenB2,
                hidden_b_layout,
                (_HIDDEN_TILE_N, _HIDDEN_BLOCK_K),
            )
            final_tma0, final_tensor0 = self._make_tma_atom(
                mFinalB0,
                final_b_layout,
                (_FINAL_TILE_N, _FINAL_BLOCK_K),
            )
            final_tma1, final_tensor1 = self._make_tma_atom(
                mFinalB1,
                final_b_layout,
                (_FINAL_TILE_N, _FINAL_BLOCK_K),
            )
            final_tma2, final_tensor2 = self._make_tma_atom(
                mFinalB2,
                final_b_layout,
                (_FINAL_TILE_N, _FINAL_BLOCK_K),
            )

            @cute.struct
            class SharedStorage:
                hidden_barriers: cute.struct.MemRange[cutlass.Int64, _STAGES * 2]
                final_barriers: cute.struct.MemRange[cutlass.Int64, _STAGES * 2]
                scratch: cute.struct.Align[
                    cute.struct.MemRange[
                        cutlass.Float32,
                        cute.cosize(scratch_layout),
                    ],
                    16,
                ]
                # Each final buffer is 16 KiB.  The hidden 2-KiB view aliases
                # its prefix and is dead before the final pipeline overwrites it.
                b0: cute.struct.Align[
                    cute.struct.MemRange[cutlass.BFloat16, cute.cosize(final_b_layout)],
                    1024,
                ]
                b1: cute.struct.Align[
                    cute.struct.MemRange[cutlass.BFloat16, cute.cosize(final_b_layout)],
                    1024,
                ]
                b2: cute.struct.Align[
                    cute.struct.MemRange[cutlass.BFloat16, cute.cosize(final_b_layout)],
                    1024,
                ]

            self.shared_storage = SharedStorage
            self.kernel(
                mSource,
                mDerivative,
                hidden_tma0,
                hidden_tensor0,
                hidden_tma1,
                hidden_tensor1,
                hidden_tma2,
                hidden_tensor2,
                final_tma0,
                final_tensor0,
                final_tma1,
                final_tensor1,
                final_tma2,
                final_tensor2,
                mOutput,
                hidden_mma,
                final_mma,
                hidden_b_layout,
                final_b_layout,
                scratch_layout,
            ).launch(
                grid=(cute.ceil_div(mSource.shape[0], _TILE_M), 1, 1),
                block=[_THREADS, 1, 1],
                cluster=(1, 1, 1),
                stream=stream,
            )

        @cute.kernel
        def kernel(
            self,
            mSource: cute.Tensor,
            mDerivative: cute.Tensor,
            hidden_tma0: cute.CopyAtom,
            mHiddenB0: cute.Tensor,
            hidden_tma1: cute.CopyAtom,
            mHiddenB1: cute.Tensor,
            hidden_tma2: cute.CopyAtom,
            mHiddenB2: cute.Tensor,
            final_tma0: cute.CopyAtom,
            mFinalB0: cute.Tensor,
            final_tma1: cute.CopyAtom,
            mFinalB1: cute.Tensor,
            final_tma2: cute.CopyAtom,
            mFinalB2: cute.Tensor,
            mOutput: cute.Tensor,
            hidden_mma: cute.TiledMma,
            final_mma: cute.TiledMma,
            hidden_b_layout: cute.ComposedLayout,
            final_b_layout: cute.ComposedLayout,
            scratch_layout: cute.Layout,
        ) -> None:
            tidx, _, _ = cute.arch.thread_idx()
            row_tile, _, _ = cute.arch.block_idx()
            row_tile = cute.arch.make_warp_uniform(row_tile)
            warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())

            if warp_idx == 0:
                cute.nvgpu.cpasync.prefetch_descriptor(hidden_tma0)
                cute.nvgpu.cpasync.prefetch_descriptor(hidden_tma1)
                cute.nvgpu.cpasync.prefetch_descriptor(hidden_tma2)
                cute.nvgpu.cpasync.prefetch_descriptor(final_tma0)
                cute.nvgpu.cpasync.prefetch_descriptor(final_tma1)
                cute.nvgpu.cpasync.prefetch_descriptor(final_tma2)

            allocator = SmemAllocator()
            storage = allocator.allocate(self.shared_storage)
            sScratch = storage.scratch.get_tensor(scratch_layout)

            # Two non-overlapping lifetimes view the same three allocations.
            sHiddenB0 = storage.b0.get_tensor(
                hidden_b_layout.outer,
                swizzle=hidden_b_layout.inner,
            )
            sHiddenB1 = storage.b1.get_tensor(
                hidden_b_layout.outer,
                swizzle=hidden_b_layout.inner,
            )
            sHiddenB2 = storage.b2.get_tensor(
                hidden_b_layout.outer,
                swizzle=hidden_b_layout.inner,
            )
            sFinalB0 = storage.b0.get_tensor(
                final_b_layout.outer,
                swizzle=final_b_layout.inner,
            )
            sFinalB1 = storage.b1.get_tensor(
                final_b_layout.outer,
                swizzle=final_b_layout.inner,
            )
            sFinalB2 = storage.b2.get_tensor(
                final_b_layout.outer,
                swizzle=final_b_layout.inner,
            )

            hidden_pipeline = pipeline.PipelineTmaAsync.create(
                barrier_storage=storage.hidden_barriers.data_ptr(),
                num_stages=_STAGES,
                producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
                consumer_group=pipeline.CooperativeGroup(
                    pipeline.Agent.Thread,
                    _THREADS // 32,
                ),
                tx_count=(
                    cute.size_in_bytes(
                        cutlass.BFloat16,
                        cute.slice_(hidden_b_layout, (None, None, 0)),
                    )
                    * 3
                ),
                cta_layout_vmnk=cute.make_layout((1, 1, 1, 1)),
                defer_sync=True,
            )
            final_pipeline = pipeline.PipelineTmaAsync.create(
                barrier_storage=storage.final_barriers.data_ptr(),
                num_stages=_STAGES,
                producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
                consumer_group=pipeline.CooperativeGroup(
                    pipeline.Agent.Thread,
                    _THREADS // 32,
                ),
                tx_count=(
                    cute.size_in_bytes(
                        cutlass.BFloat16,
                        cute.slice_(final_b_layout, (None, None, 0)),
                    )
                    * 3
                ),
                cta_layout_vmnk=cute.make_layout((1, 1, 1, 1)),
                defer_sync=True,
            )
            pipeline_init_arrive(cluster_shape_mn=(1, 1), is_relaxed=True)

            # Hidden-weight TMA partitions.
            hidden_thr = hidden_mma.get_slice(tidx)
            hBsB0 = hidden_mma.make_fragment_B(hidden_thr.partition_B(sHiddenB0))
            hBsB1 = hidden_mma.make_fragment_B(hidden_thr.partition_B(sHiddenB1))
            hBsB2 = hidden_mma.make_fragment_B(hidden_thr.partition_B(sHiddenB2))
            hGB0 = cute.local_tile(
                mHiddenB0,
                cute.slice_(self.hidden_tiler, (0, None, None)),
                (None, None, None),
            )
            hGB1 = cute.local_tile(
                mHiddenB1,
                cute.slice_(self.hidden_tiler, (0, None, None)),
                (None, None, None),
            )
            hGB2 = cute.local_tile(
                mHiddenB2,
                cute.slice_(self.hidden_tiler, (0, None, None)),
                (None, None, None),
            )
            hBsB0_tma, hBgB0 = cute.nvgpu.cpasync.tma_partition(
                hidden_tma0,
                0,
                cute.make_layout(1),
                cute.group_modes(sHiddenB0, 0, 2),
                cute.group_modes(hGB0, 0, 2),
            )
            hBsB1_tma, hBgB1 = cute.nvgpu.cpasync.tma_partition(
                hidden_tma1,
                0,
                cute.make_layout(1),
                cute.group_modes(sHiddenB1, 0, 2),
                cute.group_modes(hGB1, 0, 2),
            )
            hBsB2_tma, hBgB2 = cute.nvgpu.cpasync.tma_partition(
                hidden_tma2,
                0,
                cute.make_layout(1),
                cute.group_modes(sHiddenB2, 0, 2),
                cute.group_modes(hGB2, 0, 2),
            )

            # The logical input is K8 or K10.  A physical K64 view supplies guarded
            # zeros to the one K16 first-layer tile and serves all later K64 tiles.
            source_view = cute.make_tensor(
                mSource.iterator,
                cute.make_layout(
                    (mSource.shape[0], _HIDDEN_WIDTH, 1),
                    stride=(self.input_width, 1, 0),
                ),
            )
            hGSource = cute.local_tile(
                source_view,
                self.hidden_tiler,
                (row_tile, 0, None, 0),
                proj=(1, None, 1),
            )
            hAgSource = hidden_thr.partition_A(hGSource)
            source_coords = cute.make_identity_tensor(source_view.shape)
            hGSourceCoords = cute.local_tile(
                source_coords,
                self.hidden_tiler,
                (row_tile, 0, None, 0),
                proj=(1, None, 1),
            )
            hApSource = hidden_thr.partition_A(hGSourceCoords)

            hScratchA = cute.local_tile(
                sScratch,
                self.hidden_tiler,
                (0, 0, None, 0),
                proj=(1, None, 1),
            )
            hScratchC = cute.local_tile(
                sScratch,
                self.hidden_tiler,
                (0, 0, None, 0),
                proj=(1, 1, None),
            )
            hAsScratch = hidden_thr.partition_A(hScratchA)
            hCsScratch = hidden_thr.partition_C(hScratchC)
            first_hidden_a = hAgSource[(None, None, None, 0)]
            hArA0 = hidden_mma.make_fragment_A(first_hidden_a)
            hArA1 = hidden_mma.make_fragment_A(first_hidden_a)
            hArA2 = hidden_mma.make_fragment_A(first_hidden_a)
            hArRaw = cute.make_rmem_tensor_like(hArA0, cutlass.Float32)
            hidden_k_blocks = cute.size(hArA0, mode=[2])
            hidden_accum = cute.make_rmem_tensor(hCsScratch.shape, cutlass.Float32)

            pipeline_init_wait(cluster_shape_mn=(1, 1))
            hidden_producer = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Producer,
                _STAGES,
            )
            hidden_consumer = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer,
                _STAGES,
            )
            hidden_mma.set(cute.nvgpu.warpgroup.Field.ACCUMULATE, True)

            for layer in cutlass.range_constexpr(_HIDDEN_LAYERS):
                derivative_view = cute.make_tensor(
                    mDerivative.iterator + layer * _HIDDEN_WIDTH,
                    cute.make_layout(
                        (mDerivative.shape[0], _HIDDEN_WIDTH, 1),
                        stride=(_HIDDEN_LAYERS * _HIDDEN_WIDTH, 1, 0),
                    ),
                )
                hGDerivative = cute.local_tile(
                    derivative_view,
                    self.hidden_tiler,
                    (row_tile, 0, None, 0),
                    proj=(1, 1, None),
                )
                hCgDerivative = hidden_thr.partition_C(hGDerivative)
                derivative_coords = cute.make_identity_tensor(derivative_view.shape)
                hGDerivativeCoords = cute.local_tile(
                    derivative_coords,
                    self.hidden_tiler,
                    (row_tile, 0, None, 0),
                    proj=(1, 1, None),
                )
                hCpDerivative = hidden_thr.partition_C(hGDerivativeCoords)

                hidden_accum.fill(0.0)
                k_tile_count = cutlass.Int32(4)
                if cutlass.const_expr(layer == 0):
                    k_tile_count = cutlass.Int32(1)

                for k_tile in cutlass.range_constexpr(4):
                    if k_tile < k_tile_count:
                        if warp_idx == 0:
                            hidden_pipeline.producer_acquire(hidden_producer)
                            barrier = hidden_pipeline.producer_get_barrier(hidden_producer)
                            cute.copy(
                                hidden_tma0,
                                hBgB0[(None, 0, k_tile, layer)],
                                hBsB0_tma[(None, hidden_producer.index)],
                                tma_bar_ptr=barrier,
                            )
                            cute.copy(
                                hidden_tma1,
                                hBgB1[(None, 0, k_tile, layer)],
                                hBsB1_tma[(None, hidden_producer.index)],
                                tma_bar_ptr=barrier,
                            )
                            cute.copy(
                                hidden_tma2,
                                hBgB2[(None, 0, k_tile, layer)],
                                hBsB2_tma[(None, hidden_producer.index)],
                                tma_bar_ptr=barrier,
                            )
                            hidden_pipeline.producer_commit(hidden_producer)
                            hidden_producer.advance()

                        hArRaw.fill(0.0)
                        if layer == 0:
                            source_tile = hAgSource[(None, None, None, k_tile)]
                            coord_tile = hApSource[(None, None, None, k_tile)]
                            for value_idx in cutlass.range_constexpr(cute.size(hArRaw)):
                                coord = cute.idx2crd(value_idx, hArRaw.shape)
                                global_coord = coord_tile[coord]
                                if global_coord[0] < mSource.shape[0]:
                                    if global_coord[1] < self.input_width:
                                        hArRaw[coord] = source_tile[coord]
                        else:
                            hArRaw.store(hAsScratch[(None, None, None, k_tile)].load())

                        ready = hidden_pipeline.consumer_try_wait(hidden_consumer)
                        for k_block in cutlass.range_constexpr(hidden_k_blocks):
                            a_coord = (None, None, k_block)
                            b_coord = (
                                None,
                                None,
                                k_block,
                                hidden_consumer.index,
                            )
                            _split_fragment(
                                hArRaw[a_coord],
                                hArA0[a_coord],
                                hArA1[a_coord],
                                hArA2[a_coord],
                            )
                            if cutlass.const_expr(k_block == 0):
                                hidden_pipeline.consumer_wait(hidden_consumer, ready)
                            cute.nvgpu.warpgroup.fence()
                            accumulate_bf16x6_tile(
                                hidden_mma,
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
                for value_idx in cutlass.range_constexpr(cute.size(hidden_accum)):
                    coord = cute.idx2crd(value_idx, hidden_accum.shape)
                    global_coord = hCpDerivative[coord]
                    activated, derivative = _silu_and_derivative(hidden_accum[coord])
                    if cutlass.const_expr(self.predicated_rows):
                        if global_coord[0] < mSource.shape[0]:
                            hCgDerivative[coord] = derivative
                        else:
                            activated = cutlass.Float32(0.0)
                    else:
                        hCgDerivative[coord] = derivative
                    hidden_accum[coord] = activated

                # This store is the only hidden/final handoff.  It stays on chip.
                cute.autovec_copy(hidden_accum, hCsScratch)
                cute.arch.sync_threads()

            if warp_idx == 0:
                hidden_pipeline.producer_tail(hidden_producer)
            cute.arch.sync_threads()

            # Final-weight TMA partitions reuse the dead hidden B storage.
            final_thr = final_mma.get_slice(tidx)
            fBsB0 = final_mma.make_fragment_B(final_thr.partition_B(sFinalB0))
            fBsB1 = final_mma.make_fragment_B(final_thr.partition_B(sFinalB1))
            fBsB2 = final_mma.make_fragment_B(final_thr.partition_B(sFinalB2))
            fGB0 = cute.local_tile(
                mFinalB0,
                cute.slice_(self.final_tiler, (0, None, None)),
                (None, None, None),
            )
            fGB1 = cute.local_tile(
                mFinalB1,
                cute.slice_(self.final_tiler, (0, None, None)),
                (None, None, None),
            )
            fGB2 = cute.local_tile(
                mFinalB2,
                cute.slice_(self.final_tiler, (0, None, None)),
                (None, None, None),
            )
            fBsB0_tma, fBgB0 = cute.nvgpu.cpasync.tma_partition(
                final_tma0,
                0,
                cute.make_layout(1),
                cute.group_modes(sFinalB0, 0, 2),
                cute.group_modes(fGB0, 0, 2),
            )
            fBsB1_tma, fBgB1 = cute.nvgpu.cpasync.tma_partition(
                final_tma1,
                0,
                cute.make_layout(1),
                cute.group_modes(sFinalB1, 0, 2),
                cute.group_modes(fGB1, 0, 2),
            )
            fBsB2_tma, fBgB2 = cute.nvgpu.cpasync.tma_partition(
                final_tma2,
                0,
                cute.make_layout(1),
                cute.group_modes(sFinalB2, 0, 2),
                cute.group_modes(fGB2, 0, 2),
            )

            fScratchA = cute.local_tile(
                sScratch,
                self.final_tiler,
                (0, 0, None, 0),
                proj=(1, None, 1),
            )
            fAsScratch = final_thr.partition_A(fScratchA)
            first_final_a = fAsScratch[(None, None, None, 0)]
            fArA0 = final_mma.make_fragment_A(first_final_a)
            fArA1 = final_mma.make_fragment_A(first_final_a)
            fArA2 = final_mma.make_fragment_A(first_final_a)
            fArRaw = cute.make_rmem_tensor_like(fArA0, cutlass.Float32)
            final_k_blocks = cute.size(fArA0, mode=[2])
            fArRaw.store(first_final_a.load())
            for k_block in cutlass.range_constexpr(final_k_blocks):
                a_coord = (None, None, k_block)
                _split_fragment(
                    fArRaw[a_coord],
                    fArA0[a_coord],
                    fArA1[a_coord],
                    fArA2[a_coord],
                )

            output_template = cute.local_tile(
                mOutput,
                self.final_tiler,
                (row_tile, 0, None, 0),
                proj=(1, 1, None),
            )
            fCgTemplate = final_thr.partition_C(output_template)
            final_accum = cute.make_rmem_tensor(fCgTemplate.shape, cutlass.Float32)
            if cutlass.const_expr(self.predicated_rows):
                output_coords = cute.make_identity_tensor(mOutput.shape)

            final_producer = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Producer,
                _STAGES,
            )
            final_consumer = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer,
                _STAGES,
            )
            final_mma.set(cute.nvgpu.warpgroup.Field.ACCUMULATE, True)

            for output_tile in cutlass.range_constexpr(self.output_tile_count):
                output = cute.local_tile(
                    mOutput,
                    self.final_tiler,
                    (row_tile, output_tile, None, 0),
                    proj=(1, 1, None),
                )
                fCgOutput = final_thr.partition_C(output)
                if cutlass.const_expr(self.predicated_rows):
                    output_coord_tile = cute.local_tile(
                        output_coords,
                        self.final_tiler,
                        (row_tile, output_tile, None, 0),
                        proj=(1, 1, None),
                    )
                    fCpOutput = final_thr.partition_C(output_coord_tile)

                if warp_idx == 0:
                    final_pipeline.producer_acquire(final_producer)
                    barrier = final_pipeline.producer_get_barrier(final_producer)
                    cute.copy(
                        final_tma0,
                        fBgB0[(None, output_tile, 0, 0)],
                        fBsB0_tma[(None, final_producer.index)],
                        tma_bar_ptr=barrier,
                    )
                    cute.copy(
                        final_tma1,
                        fBgB1[(None, output_tile, 0, 0)],
                        fBsB1_tma[(None, final_producer.index)],
                        tma_bar_ptr=barrier,
                    )
                    cute.copy(
                        final_tma2,
                        fBgB2[(None, output_tile, 0, 0)],
                        fBsB2_tma[(None, final_producer.index)],
                        tma_bar_ptr=barrier,
                    )
                    final_pipeline.producer_commit(final_producer)
                    final_producer.advance()

                final_accum.fill(0.0)
                ready = final_pipeline.consumer_try_wait(final_consumer)
                for k_block in cutlass.range_constexpr(final_k_blocks):
                    a_coord = (None, None, k_block)
                    b_coord = (
                        None,
                        None,
                        k_block,
                        final_consumer.index,
                    )
                    if cutlass.const_expr(k_block == 0):
                        final_pipeline.consumer_wait(final_consumer, ready)
                    cute.nvgpu.warpgroup.fence()
                    accumulate_bf16x6_tile(
                        final_mma,
                        final_accum,
                        fArA0[a_coord],
                        fArA1[a_coord],
                        fArA2[a_coord],
                        fBsB0[b_coord],
                        fBsB1[b_coord],
                        fBsB2[b_coord],
                    )
                    cute.nvgpu.warpgroup.commit_group()
                cute.nvgpu.warpgroup.wait_group(0)
                final_pipeline.consumer_release(final_consumer)
                final_consumer.advance()

                final_accum.store(final_accum.load())
                if cutlass.const_expr(self.predicated_rows):
                    for value_idx in cutlass.range_constexpr(cute.size(final_accum)):
                        coord = cute.idx2crd(value_idx, final_accum.shape)
                        global_coord = fCpOutput[coord]
                        if global_coord[0] < mOutput.shape[0]:
                            fCgOutput[coord] = final_accum[coord]
                else:
                    cute.autovec_copy(final_accum, fCgOutput)

            if warp_idx == 0:
                final_pipeline.producer_tail(final_producer)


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
        observed = f"sm_{capability[0]}{capability[1]}"
        return f"SM90 WGMMA requires compute capability 9.0, found {observed}"
    return None


def _validate_matrix(
    tensor: torch.Tensor,
    *,
    name: str,
    width: int,
    rows: int | None = None,
) -> int:
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor")
    if tensor.dtype != torch.float32:
        raise TypeError(f"{name} must have dtype torch.float32")
    if tensor.ndim != 2 or int(tensor.shape[1]) != width:
        raise ValueError(f"{name} must have shape [rows, {width}]")
    observed = int(tensor.shape[0])
    if observed <= 0:
        raise ValueError(f"{name} must contain at least one row")
    if rows is not None and observed != rows:
        raise ValueError(f"{name} row count must equal {rows}")
    if not tensor.is_cuda or not tensor.is_contiguous():
        raise ValueError(f"{name} must be a contiguous CUDA tensor")
    if tensor.requires_grad:
        raise ValueError(f"{name} must be detached from autograd")
    if tensor.data_ptr() % _ALIGNMENT:
        raise ValueError(f"{name} must be {_ALIGNMENT}-byte aligned")
    return observed


def _validate_derivatives(tensor: torch.Tensor, *, rows: int) -> None:
    if tensor.dtype != torch.float32:
        raise TypeError("derivatives must have dtype torch.float32")
    if tuple(tensor.shape) != (rows, _HIDDEN_LAYERS, _HIDDEN_WIDTH):
        raise ValueError(f"derivatives must have shape [{rows}, 3, 64]")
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
    output_width: int,
) -> _CompileKey:
    index = tensors[0].device.index
    if index is None:
        index = torch.cuda.current_device()
    return _CompileKey(
        device_index=index,
        architecture=torch.cuda.get_device_capability(index),
        predicated_rows=bool(tensors[0].shape[0] % _TILE_M),
        input_width=input_width,
        output_width=output_width,
        layouts=tuple(tuple(int(stride) for stride in tensor.stride()) for tensor in tensors),
    )


def _get_compiled(key: _CompileKey) -> Any:
    with _LOCK:
        cached = _CACHE.get(key)
        if cached is not None:
            return cached

        dynamic_rows = cute.sym_int32()
        fake_source = make_fake_tensor(
            cutlass.Float32,
            (dynamic_rows, key.input_width, 1),
            key.layouts[0],
            assumed_align=_ALIGNMENT,
        )
        fake_derivative = make_fake_tensor(
            cutlass.Float32,
            (dynamic_rows, _HIDDEN_WIDTH, _HIDDEN_LAYERS),
            key.layouts[1],
            assumed_align=_ALIGNMENT,
        )
        fake_hidden = tuple(
            make_fake_tensor(
                cutlass.BFloat16,
                (_HIDDEN_WIDTH, _HIDDEN_WIDTH, _HIDDEN_LAYERS),
                layout,
                assumed_align=_ALIGNMENT,
            )
            for layout in key.layouts[2:5]
        )
        fake_final = tuple(
            make_fake_tensor(
                cutlass.BFloat16,
                (key.output_width, _HIDDEN_WIDTH, 1),
                layout,
                assumed_align=_ALIGNMENT,
            )
            for layout in key.layouts[5:8]
        )
        fake_output = make_fake_tensor(
            cutlass.Float32,
            (dynamic_rows, key.output_width, 1),
            key.layouts[8],
            assumed_align=_ALIGNMENT,
        )
        operation = _Sm90FullRadialForwardBF16x6(
            predicated_rows=key.predicated_rows,
            input_width=key.input_width,
            output_width=key.output_width,
        )
        compiled = compile_kernel(
            cute.compile,
            operation,
            fake_source,
            fake_derivative,
            *fake_hidden,
            *fake_final,
            fake_output,
            stream=make_fake_stream(use_tvm_ffi_env_stream=False),
            options="--enable-tvm-ffi",
        )
        _CACHE[key] = compiled
        # M is symbolic, but full tiles and tail tiles intentionally use two
        # schedules.  Compile the companion schedule during the first warmup so
        # an MD neighbor-list update cannot trigger compilation later.
        companion = replace(key, predicated_rows=not key.predicated_rows)
        try:
            if companion not in _CACHE:
                _get_compiled(companion)
        except BaseException:
            _CACHE.pop(key, None)
            raise
        return compiled


def run_forward_into(
    source: torch.Tensor,
    derivatives: torch.Tensor,
    hidden_p0: torch.Tensor,
    hidden_p1: torch.Tensor,
    hidden_p2: torch.Tensor,
    final_p0: torch.Tensor,
    final_p1: torch.Tensor,
    final_p2: torch.Tensor,
    output: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Evaluate one full radial MLP into caller-owned FP32 storage."""
    if cuda_autocast_enabled():
        raise RuntimeError("CUDA autocast must be disabled for full radial BF16x6")
    if not isinstance(source, torch.Tensor):
        raise TypeError("source must be a torch.Tensor")
    if source.ndim != 2:
        raise ValueError("source must have shape [rows, input_width]")
    input_width = int(source.shape[1])
    if input_width not in SUPPORTED_INPUT_WIDTHS:
        raise ValueError("source width must be 8 or 10")
    rows = _validate_matrix(source, name="source", width=input_width)
    _validate_derivatives(derivatives, rows=rows)
    _validate_planes(
        (hidden_p0, hidden_p1, hidden_p2),
        shape=(_HIDDEN_LAYERS, _HIDDEN_WIDTH, _HIDDEN_WIDTH),
        device=source.device,
        name="hidden",
    )
    if final_p0.ndim != 2 or int(final_p0.shape[1]) != _HIDDEN_WIDTH:
        raise ValueError("final_p0 must have shape [output_width, 64]")
    output_width = int(final_p0.shape[0])
    if output_width not in SUPPORTED_OUTPUT_WIDTHS:
        raise ValueError("final output width must be 384, 512, or 1280")
    _validate_planes(
        (final_p0, final_p1, final_p2),
        shape=(output_width, _HIDDEN_WIDTH),
        device=source.device,
        name="final",
    )
    _validate_matrix(output, name="output", width=output_width, rows=rows)
    if rows > _INT32_MAX // output_width:
        raise ValueError("flattened output address range exceeds signed int32")
    reason = _unavailable_reason(source.device)
    if reason is not None:
        raise RuntimeError(reason)

    runtime = (
        _as_matrix3(source.detach()),
        _as_derivative3(derivatives.detach()),
        *tuple(_as_hidden_weight3(p) for p in (hidden_p0, hidden_p1, hidden_p2)),
        *tuple(_as_matrix3(p) for p in (final_p0, final_p1, final_p2)),
        _as_matrix3(output),
    )
    key = _compile_key(runtime, input_width, output_width)
    with torch.cuda.device(source.device):
        compiled = _get_compiled(key)
        stream = current_cuda_stream_handle(source.device)
        compiled(*runtime, CUstream(stream))
    return output, derivatives


def run_forward(
    source: torch.Tensor,
    hidden_p0: torch.Tensor,
    hidden_p1: torch.Tensor,
    hidden_p2: torch.Tensor,
    final_p0: torch.Tensor,
    final_p1: torch.Tensor,
    final_p2: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Allocate fresh output/derivative state and evaluate one radial MLP."""
    rows = int(source.shape[0])
    output_width = int(final_p0.shape[0])
    output = torch.empty((rows, output_width), dtype=torch.float32, device=source.device)
    derivatives = torch.empty(
        (rows, _HIDDEN_LAYERS, _HIDDEN_WIDTH),
        dtype=torch.float32,
        device=source.device,
    )
    return run_forward_into(
        source,
        derivatives,
        hidden_p0,
        hidden_p1,
        hidden_p2,
        final_p0,
        final_p1,
        final_p2,
        output,
    )


def compiled_artifact_count() -> int:
    """Return the number of process-local forward schedule artifacts."""
    with _LOCK:
        return len(_CACHE)


__all__ = (
    "BACKEND",
    "CUTE_AVAILABLE",
    "compiled_artifact_count",
    "run_forward",
    "run_forward_into",
)
