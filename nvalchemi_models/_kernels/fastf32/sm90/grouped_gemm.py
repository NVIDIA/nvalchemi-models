# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Hopper grouped RS-WGMMA for model-neutral FastF32.

The one-stage BM64 Hopper mainloop decomposes each FP32 register-sourced
A value into three unscaled RNE BF16 pieces. B arrives pre-split through three
TMA buffers. Six products with component indices ``i + j <= 2`` accumulate into
short FP32 partials, from the smallest residual band to the leading product.
Completed K16/BK32 partials fold into the long sum with FP32 RN/no-FTZ addition.
A static reduction table assigns one CTA to each row tile and path-width destination block. Forward
and dX use the same operation with direction-specific packed weights and reversed
tables. Route count one retains the original contiguous-row visitor; multiple
routes use compact row ownership descriptors in the same operation.

Adaptive FP16x3 reuses the routed visitor with two FP16 pieces per operand.
It scales each live row independently and reverses the scale in the epilogue.
"""

from __future__ import annotations

import math
import threading
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch

from nvalchemi_models._kernels.fastf32.runtime import (
    cached_kernel,
    compile_kernel,
)
from nvalchemi_models._kernels.fastf32.runtime import (
    current_cuda_stream_handle as _current_cuda_stream_handle,
)
from nvalchemi_models._kernels.fastf32.runtime import (
    resolve_scheduler_policy as _resolve_scheduler_policy,
)
from nvalchemi_models._kernels.fastf32.runtime import (
    validate_cuda_tensor as _validate_tensor,
)
from nvalchemi_models._kernels.fastf32.validation import TENSOR_ALIGNMENT as _ALIGNMENT

if TYPE_CHECKING:
    from nvalchemi_models._kernels.fastf32.linear.plan import SchedulerPolicy

__all__ = ()  # Raw work-table entry points are internal to prepared dispatch.

_TILE_M = 64
_DEFAULT_PATH_WIDTH = 128
_SUPPORTED_PATH_WIDTHS = frozenset({96, _DEFAULT_PATH_WIDTH})
_STAGES = 1
_THREADS = 128


try:
    import cutlass
    import cutlass.cute as cute
    import cutlass.pipeline as pipeline
    import cutlass.utils as cutlass_utils
    import cutlass.utils.hopper_helpers as sm90_utils
    from cuda.bindings.driver import CUstream
    from cutlass.cute.nvgpu.warpgroup import mma as warpgroup_mma
    from cutlass.cute.runtime import make_fake_stream, make_fake_tensor
    from cutlass.memory import SmemAllocator
    from cutlass.pipeline import pipeline_init_arrive, pipeline_init_wait
    from cutlass.tensor_utils import LayoutEnum

    from nvalchemi_models._kernels.fastf32.bf16x6 import split_fp32_pair
    from nvalchemi_models._kernels.fastf32.sm90 import (
        accumulate_bf16x6_tile,
        make_bf16_tiled_mma,
    )
    from nvalchemi_models._kernels.fastf32.sm90._grouped_row_scale import scale_rows
except Exception as exc:  # pragma: no cover - optional GPU dependency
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
    route_count: int
    route_group_stride: int
    block_k: int
    group_count: int
    work_count: int
    max_contributions: int
    path_width: int
    input_width: int
    output_width: int
    has_bias: bool
    fp16x3: bool
    scheduler_policy: SchedulerPolicy | None
    max_active_clusters: int
    cta_cap_per_sm: int
    layouts: tuple[tuple[int, ...], ...]


_LOCK = threading.RLock()
_CACHE: dict[_CompileKey, Any] = {}
_SM_COUNT_CACHE: dict[int, int] = {}


def _validate_group_address_range(
    route_count: int,
    route_group_stride: int,
    path_width: int = _DEFAULT_PATH_WIDTH,
) -> None:
    """Keep each packed square-weight offset representable by the Int32 ABI."""
    packed_groups = route_count * route_group_stride
    maximum_packed_groups = (2**31 - 1) // (path_width * path_width)
    if packed_groups > maximum_packed_groups:
        raise ValueError(
            "route_count * route_group_stride exceeds the safe int32 packed-weight "
            f"address range ({maximum_packed_groups} groups)"
        )


if CUTE_AVAILABLE:

    @cutlass.dsl_user_op
    def _make_fp16_tiled_mma(tile_m: int, tile_n: int, *, loc=None, ip=None):
        major = cute.nvgpu.OperandMajorMode.K
        op = warpgroup_mma.MmaF16BF16Op(
            cutlass.Float16,
            cutlass.Float32,
            (64, tile_n, 16),
            warpgroup_mma.OperandSource.RMEM,
            major,
            major,
        )
        return cute.make_tiled_mma(
            cute.make_mma_atom(op, loc=loc, ip=ip),
            (tile_m // 64, 1, 1),
            loc=loc,
            ip=ip,
        )

    class _Sm90BF16x6GroupedRsGemm:
        """Grouped RS-A/TMA-B with BF16x6 or adaptive two-plane FP16x3."""

        def __init__(
            self,
            *,
            predicated_rows: bool,
            route_count: int,
            route_group_stride: int,
            block_k: int,
            group_count: int,
            work_count: int,
            max_contributions: int,
            path_width: int,
            input_width: int,
            output_width: int,
            has_bias: bool,
            fp16x3: bool,
            scheduler_policy: SchedulerPolicy | None,
            max_active_clusters: int,
            cta_cap_per_sm: int,
        ) -> None:
            self.predicated_rows = predicated_rows
            self.route_count = route_count
            self.route_group_stride = route_group_stride
            self.block_k = block_k
            self.group_count = group_count
            self.work_count = work_count
            self.max_contributions = max_contributions
            self.path_width = path_width
            self.input_width = input_width
            self.output_width = output_width
            self.has_bias = has_bias
            self.fp16x3 = fp16x3
            self.scheduler_policy = scheduler_policy
            self.max_active_clusters = max_active_clusters
            self.cta_cap_per_sm = cta_cap_per_sm
            self.cta_tiler = (_TILE_M, path_width, block_k)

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
                (self.path_width, self.block_k),
            )

        def _scheduler(
            self,
            row_tiles: cutlass.Int32,
        ) -> tuple[cutlass_utils.PersistentTileSchedulerParams, tuple[Any, ...]]:
            # Destination is fastest so neighboring CTAs share one row tile's
            # source data in L2 while visiting the heterogeneous reductions.
            params = cutlass_utils.PersistentTileSchedulerParams(
                (self.work_count, row_tiles, 1),
                (1, 1, 1),
            )
            if cutlass.const_expr(self.scheduler_policy is None):
                return params, (1, 1, self.work_count * row_tiles)

            grid_cap = self.max_active_clusters
            if cutlass.const_expr(self.scheduler_policy == "balanced"):
                # Avoid an SM-count stride that aliases only a subset of the
                # routes with unequal destination reductions.
                while math.gcd(grid_cap, self.work_count) != 1:
                    grid_cap -= 1
            grid = cutlass_utils.StaticPersistentTileScheduler.get_grid_shape(
                params,
                grid_cap,
            )
            return params, grid

        @cute.jit
        def __call__(
            self,
            mA_root: cute.Tensor,
            mB0: cute.Tensor,
            mB1: cute.Tensor,
            mB2: cute.Tensor | None,
            mC_root: cute.Tensor,
            mWork: cute.Tensor,
            mRowTiles: cute.Tensor,
            mBias: cute.Tensor,
            stream: CUstream,
            mRowScale: cute.Tensor | None,
        ) -> None:
            """Launch the routed ABI, which owns an explicit row table."""
            self._launch(
                mA_root,
                mB0,
                mB1,
                mB2,
                mC_root,
                mWork,
                mRowTiles,
                mBias,
                stream,
                mRowScale,
            )

        @cute.jit
        def run_dense(
            self,
            mA_root: cute.Tensor,
            mB0: cute.Tensor,
            mB1: cute.Tensor,
            mB2: cute.Tensor | None,
            mC_root: cute.Tensor,
            mWork: cute.Tensor,
            mBias: cute.Tensor,
            stream: CUstream,
        ) -> None:
            """Launch the legacy one-route ABI without a row-table argument."""
            self._launch(
                mA_root,
                mB0,
                mB1,
                mB2,
                mC_root,
                mWork,
                None,
                mBias,
                stream,
                None,
            )

        @cute.jit
        def _launch(
            self,
            mA_root: cute.Tensor,
            mB0: cute.Tensor,
            mB1: cute.Tensor,
            mB2: cute.Tensor | None,
            mC_root: cute.Tensor,
            mWork: cute.Tensor,
            mRowTiles: cute.Tensor | None,
            mBias: cute.Tensor,
            stream: CUstream,
            mRowScale: cute.Tensor | None,
        ) -> None:
            if cutlass.const_expr(self.fp16x3):
                tiled_mma = _make_fp16_tiled_mma(_TILE_M, self.path_width)
                weight_dtype = cutlass.Float16
            else:
                tiled_mma = make_bf16_tiled_mma(_TILE_M, self.path_width)
                weight_dtype = cutlass.BFloat16
            b_layout = sm90_utils.make_smem_layout_b(
                LayoutEnum.ROW_MAJOR,
                self.cta_tiler,
                weight_dtype,
                _STAGES,
            )
            tma_b0, tma_tensor_b0 = self._make_tma_atom(mB0, b_layout)
            tma_b1, tma_tensor_b1 = self._make_tma_atom(mB1, b_layout)
            tma_b2, tma_tensor_b2 = None, None
            b2_size = 0
            if cutlass.const_expr(not self.fp16x3):
                tma_b2, tma_tensor_b2 = self._make_tma_atom(mB2, b_layout)
                b2_size = cute.cosize(b_layout)

            @cute.struct
            class SharedStorage:
                pipeline_barriers: cute.struct.MemRange[
                    cutlass.Int64,
                    _STAGES * 2,
                ]
                b0: cute.struct.Align[
                    cute.struct.MemRange[
                        weight_dtype,
                        cute.cosize(b_layout),
                    ],
                    1024,
                ]
                b1: cute.struct.Align[
                    cute.struct.MemRange[
                        weight_dtype,
                        cute.cosize(b_layout),
                    ],
                    1024,
                ]
                b2: cute.struct.Align[
                    cute.struct.MemRange[
                        weight_dtype,
                        b2_size,
                    ],
                    1024,
                ]

            self.shared_storage = SharedStorage
            # Route count is a compile-time specialization. The one-route
            # artifact keeps the original row scheduler and never reads the
            # descriptor table.
            if cutlass.const_expr(self.route_count == 1):
                row_tiles = cute.ceil_div(mA_root.shape[0], _TILE_M)
            else:
                assert mRowTiles is not None  # noqa: S101 - CuTe compile-time invariant
                row_tiles = mRowTiles.shape[0]
            tile_sched_params, grid = self._scheduler(row_tiles)
            if cutlass.const_expr(self.route_count == 1):
                kernel = self.kernel_dense(
                    mA_root,
                    tma_b0,
                    tma_tensor_b0,
                    tma_b1,
                    tma_tensor_b1,
                    tma_b2,
                    tma_tensor_b2,
                    mC_root,
                    mWork,
                    mBias,
                    tiled_mma,
                    b_layout,
                    tile_sched_params,
                )
            else:
                assert mRowTiles is not None  # noqa: S101 - CuTe compile-time invariant
                kernel = self.kernel_routed(
                    mA_root,
                    tma_b0,
                    tma_tensor_b0,
                    tma_b1,
                    tma_tensor_b1,
                    tma_b2,
                    tma_tensor_b2,
                    mC_root,
                    mWork,
                    mRowTiles,
                    mBias,
                    tiled_mma,
                    b_layout,
                    tile_sched_params,
                    mRowScale,
                )
            if cutlass.const_expr(self.scheduler_policy is None):
                kernel.launch(
                    grid=grid,
                    block=[_THREADS, 1, 1],
                    cluster=(1, 1, 1),
                    stream=stream,
                )
            else:
                kernel.launch(
                    grid=grid,
                    block=[_THREADS, 1, 1],
                    cluster=(1, 1, 1),
                    min_blocks_per_mp=self.cta_cap_per_sm,
                    stream=stream,
                )

        @cute.kernel
        def kernel_dense(
            self,
            mA_root: cute.Tensor,
            tma_b0: cute.CopyAtom,
            mB0: cute.Tensor,
            tma_b1: cute.CopyAtom,
            mB1: cute.Tensor,
            tma_b2: cute.CopyAtom | None,
            mB2: cute.Tensor | None,
            mC_root: cute.Tensor,
            mWork: cute.Tensor,
            mBias: cute.Tensor,
            tiled_mma: cute.TiledMma,
            b_layout: cute.ComposedLayout,
            tile_sched_params: cutlass_utils.PersistentTileSchedulerParams,
        ) -> None:
            self._kernel_body(
                mA_root,
                tma_b0,
                mB0,
                tma_b1,
                mB1,
                tma_b2,
                mB2,
                mC_root,
                mWork,
                None,
                mBias,
                tiled_mma,
                b_layout,
                tile_sched_params,
                None,
            )

        @cute.kernel
        def kernel_routed(
            self,
            mA_root: cute.Tensor,
            tma_b0: cute.CopyAtom,
            mB0: cute.Tensor,
            tma_b1: cute.CopyAtom,
            mB1: cute.Tensor,
            tma_b2: cute.CopyAtom | None,
            mB2: cute.Tensor | None,
            mC_root: cute.Tensor,
            mWork: cute.Tensor,
            mRowTiles: cute.Tensor,
            mBias: cute.Tensor,
            tiled_mma: cute.TiledMma,
            b_layout: cute.ComposedLayout,
            tile_sched_params: cutlass_utils.PersistentTileSchedulerParams,
            mRowScale: cute.Tensor | None,
        ) -> None:
            self._kernel_body(
                mA_root,
                tma_b0,
                mB0,
                tma_b1,
                mB1,
                tma_b2,
                mB2,
                mC_root,
                mWork,
                mRowTiles,
                mBias,
                tiled_mma,
                b_layout,
                tile_sched_params,
                mRowScale,
            )

        @cute.jit
        def _kernel_body(
            self,
            mA_root: cute.Tensor,
            tma_b0: cute.CopyAtom,
            mB0: cute.Tensor,
            tma_b1: cute.CopyAtom,
            mB1: cute.Tensor,
            tma_b2: cute.CopyAtom | None,
            mB2: cute.Tensor | None,
            mC_root: cute.Tensor,
            mWork: cute.Tensor,
            mRowTiles: cute.Tensor | None,
            mBias: cute.Tensor,
            tiled_mma: cute.TiledMma,
            b_layout: cute.ComposedLayout,
            tile_sched_params: cutlass_utils.PersistentTileSchedulerParams,
            mRowScale: cute.Tensor | None,
        ) -> None:
            tidx, _, _ = cute.arch.thread_idx()
            warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
            if warp_idx == 0:
                cute.nvgpu.cpasync.prefetch_descriptor(tma_b0)
                cute.nvgpu.cpasync.prefetch_descriptor(tma_b1)
                if cutlass.const_expr(not self.fp16x3):
                    cute.nvgpu.cpasync.prefetch_descriptor(tma_b2)

            allocator = SmemAllocator()
            storage = allocator.allocate(self.shared_storage)
            sB0 = storage.b0.get_tensor(
                b_layout.outer,
                swizzle=b_layout.inner,
            )
            sB1 = storage.b1.get_tensor(
                b_layout.outer,
                swizzle=b_layout.inner,
            )
            if cutlass.const_expr(not self.fp16x3):
                sB2 = storage.b2.get_tensor(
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
                        cutlass.Float16 if cutlass.const_expr(self.fp16x3) else cutlass.BFloat16,
                        cute.slice_(b_layout, (None, None, 0)),
                    )
                    * (2 if cutlass.const_expr(self.fp16x3) else 3)
                ),
                cta_layout_vmnk=cute.make_layout((1, 1, 1, 1)),
                defer_sync=True,
            )
            pipeline_init_arrive(cluster_shape_mn=(1, 1), is_relaxed=True)

            thr_mma = tiled_mma.get_slice(tidx)
            tBsB0 = tiled_mma.make_fragment_B(thr_mma.partition_B(sB0))
            tBsB1 = tiled_mma.make_fragment_B(thr_mma.partition_B(sB1))
            if cutlass.const_expr(not self.fp16x3):
                tBsB2 = tiled_mma.make_fragment_B(thr_mma.partition_B(sB2))
            gB0_all = cute.local_tile(
                mB0,
                cute.slice_(self.cta_tiler, (0, None, None)),
                (None, None, None),
            )
            gB1_all = cute.local_tile(
                mB1,
                cute.slice_(self.cta_tiler, (0, None, None)),
                (None, None, None),
            )
            if cutlass.const_expr(not self.fp16x3):
                gB2_all = cute.local_tile(
                    mB2,
                    cute.slice_(self.cta_tiler, (0, None, None)),
                    (None, None, None),
                )
            tBsB0_tma, tBgB0_all = cute.nvgpu.cpasync.tma_partition(
                tma_b0,
                0,
                cute.make_layout(1),
                cute.group_modes(sB0, 0, 2),
                cute.group_modes(gB0_all, 0, 2),
            )
            tBsB1_tma, tBgB1_all = cute.nvgpu.cpasync.tma_partition(
                tma_b1,
                0,
                cute.make_layout(1),
                cute.group_modes(sB1, 0, 2),
                cute.group_modes(gB1_all, 0, 2),
            )
            if cutlass.const_expr(not self.fp16x3):
                tBsB2_tma, tBgB2_all = cute.nvgpu.cpasync.tma_partition(
                    tma_b2,
                    0,
                    cute.make_layout(1),
                    cute.group_modes(sB2, 0, 2),
                    cute.group_modes(gB2_all, 0, 2),
                )

            a_template = cute.make_tensor(
                mA_root.iterator,
                cute.make_layout(
                    (mA_root.shape[0], self.path_width, 1),
                    stride=(self.input_width, 1, 0),
                ),
            )
            gA_template = cute.local_tile(
                a_template,
                self.cta_tiler,
                (0, 0, None, 0),
                proj=(1, None, 1),
            )
            tAgA_template = thr_mma.partition_A(gA_template)
            first_a_tile = tAgA_template[(None, None, None, 0)]
            tArA0 = tiled_mma.make_fragment_A(first_a_tile)
            tArA1 = tiled_mma.make_fragment_A(first_a_tile)
            if cutlass.const_expr(not self.fp16x3):
                tArA2 = tiled_mma.make_fragment_A(first_a_tile)
            tArA_raw = cute.make_rmem_tensor_like(
                tArA0,
                cutlass.Float32,
            )
            num_k_blocks = cute.size(tArA0, mode=[2])

            c_template = cute.make_tensor(
                mC_root.iterator,
                cute.make_layout(
                    (mC_root.shape[0], self.path_width, 1),
                    stride=(self.output_width, 1, 0),
                ),
            )
            c_template_tile = cute.local_tile(
                c_template,
                self.cta_tiler,
                (0, 0, None, 0),
                proj=(1, 1, None),
            )
            tCgTemplate = thr_mma.partition_C(c_template_tile)
            accumulators = cute.make_rmem_tensor(tCgTemplate.shape, cutlass.Float32)
            partial = cute.make_rmem_tensor(tCgTemplate.shape, cutlass.Float32)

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

            tile_sched = cutlass_utils.StaticPersistentTileScheduler.create(
                tile_sched_params,
                cute.arch.block_idx(),
                cute.arch.grid_dim(),
            )
            work_tile = tile_sched.initial_work_tile_info()
            row_tiles = cute.ceil_div(mA_root.shape[0], _TILE_M)
            while work_tile.is_valid_tile:
                work_idx = work_tile.tile_idx[0]
                output_offset = cute.arch.make_warp_uniform(mWork[(work_idx, 0)])
                contribution_count = cute.arch.make_warp_uniform(mWork[(work_idx, 1)])

                if cutlass.const_expr(self.route_count == 1):
                    # Preserve the original contiguous-row address arithmetic.
                    atom_tile = work_tile.tile_idx[1]
                    c_view = cute.make_tensor(
                        mC_root.iterator + cute.assume(output_offset, divby=4),
                        cute.make_layout(
                            (mC_root.shape[0], self.path_width, 1),
                            stride=(self.output_width, 1, 0),
                        ),
                    )
                    output_tile_coord = (atom_tile, 0, None, 0)
                else:
                    row_tile_idx = work_tile.tile_idx[1]
                    row_begin = cute.arch.make_warp_uniform(mRowTiles[(row_tile_idx, 0)])
                    valid_rows = cute.arch.make_warp_uniform(mRowTiles[(row_tile_idx, 1)])
                    route_idx = cute.arch.make_warp_uniform(mRowTiles[(row_tile_idx, 2)])
                    if valid_rows == 0:
                        contribution_count = cutlass.Int32(0)
                    c_linear_offset = cute.assume(
                        row_begin * self.output_width + output_offset,
                        divby=4,
                    )
                    c_view = cute.make_tensor(
                        mC_root.iterator + c_linear_offset,
                        cute.make_layout(
                            (_TILE_M, self.path_width, 1),
                            stride=(self.output_width, 1, 0),
                        ),
                    )
                    output_tile_coord = (0, 0, None, 0)
                gC = cute.local_tile(
                    c_view,
                    self.cta_tiler,
                    output_tile_coord,
                    proj=(1, 1, None),
                )
                tCgC = thr_mma.partition_C(gC)
                if cutlass.const_expr(self.predicated_rows or self.has_bias or self.fp16x3):
                    c_coords = cute.make_identity_tensor(c_view.shape)
                    gC_coords = cute.local_tile(
                        c_coords,
                        self.cta_tiler,
                        output_tile_coord,
                        proj=(1, 1, None),
                    )
                    tCpC = thr_mma.partition_C(gC_coords)

                    a_coords = cute.make_identity_tensor(a_template.shape)
                    gA_coords = cute.local_tile(
                        a_coords,
                        self.cta_tiler,
                        output_tile_coord,
                        proj=(1, None, 1),
                    )
                    tApA = thr_mma.partition_A(gA_coords)

                if cutlass.const_expr(self.fp16x3):
                    a_scales = cute.make_rmem_tensor_like(tArA_raw, cutlass.Float32)
                    a_coordinates = tApA[(None, None, None, 0)]
                    for index in cutlass.range_constexpr(cute.size(a_scales)):
                        coordinate = cute.idx2crd(index, a_scales.shape)
                        row = cutlass.min(
                            row_begin + a_coordinates[coordinate][0], mA_root.shape[0] - 1
                        )
                        a_scales[coordinate] = mRowScale[row]

                accumulators.fill(0.0)
                for contribution in cutlass.range_constexpr(self.max_contributions):
                    if contribution < contribution_count:
                        local_group_idx = cute.arch.make_warp_uniform(
                            mWork[(work_idx, 2 + contribution * 2)]
                        )
                        if cutlass.const_expr(self.route_count == 1):
                            group_idx = local_group_idx
                        else:
                            group_idx = route_idx * self.route_group_stride + local_group_idx
                        input_offset = cute.arch.make_warp_uniform(
                            mWork[(work_idx, 3 + contribution * 2)]
                        )
                        if cutlass.const_expr(self.route_count == 1):
                            a_view = cute.make_tensor(
                                mA_root.iterator + cute.assume(input_offset, divby=4),
                                cute.make_layout(
                                    (mA_root.shape[0], self.path_width, 1),
                                    stride=(self.input_width, 1, 0),
                                ),
                            )
                        else:
                            a_linear_offset = cute.assume(
                                row_begin * self.input_width + input_offset,
                                divby=4,
                            )
                            a_view = cute.make_tensor(
                                mA_root.iterator + a_linear_offset,
                                cute.make_layout(
                                    (_TILE_M, self.path_width, 1),
                                    stride=(self.input_width, 1, 0),
                                ),
                            )
                        gA = cute.local_tile(
                            a_view,
                            self.cta_tiler,
                            output_tile_coord,
                            proj=(1, None, 1),
                        )
                        tAgA = thr_mma.partition_A(gA)

                        tBgB0 = tBgB0_all[(None, 0, None, group_idx)]
                        tBgB1 = tBgB1_all[(None, 0, None, group_idx)]
                        if cutlass.const_expr(not self.fp16x3):
                            tBgB2 = tBgB2_all[(None, 0, None, group_idx)]

                        for k_tile in cutlass.range_constexpr(self.path_width // self.block_k):
                            partial.fill(0.0)
                            if warp_idx == 0:
                                mainloop_pipeline.producer_acquire(producer_state)
                                barrier = mainloop_pipeline.producer_get_barrier(producer_state)
                                cute.copy(
                                    tma_b0,
                                    tBgB0[(None, k_tile)],
                                    tBsB0_tma[(None, producer_state.index)],
                                    tma_bar_ptr=barrier,
                                )
                                cute.copy(
                                    tma_b1,
                                    tBgB1[(None, k_tile)],
                                    tBsB1_tma[(None, producer_state.index)],
                                    tma_bar_ptr=barrier,
                                )
                                if cutlass.const_expr(not self.fp16x3):
                                    cute.copy(
                                        tma_b2,
                                        tBgB2[(None, k_tile)],
                                        tBsB2_tma[(None, producer_state.index)],
                                        tma_bar_ptr=barrier,
                                    )
                                mainloop_pipeline.producer_commit(producer_state)
                                producer_state.advance()

                            if cutlass.const_expr(self.predicated_rows):
                                if cutlass.const_expr(self.route_count == 1):
                                    if atom_tile == row_tiles - 1:
                                        # Zero inactive lanes of the single
                                        # contiguous-row tail tile.
                                        tArA_raw.fill(0.0)
                                        a_tile = tAgA[(None, None, None, k_tile)]
                                        a_coord_tile = tApA[(None, None, None, k_tile)]
                                        for value_idx in cutlass.range_constexpr(
                                            cute.size(tArA_raw)
                                        ):
                                            fragment_coord = cute.idx2crd(
                                                value_idx,
                                                tArA_raw.shape,
                                            )
                                            global_coord = a_coord_tile[fragment_coord]
                                            if global_coord[0] < mA_root.shape[0]:
                                                tArA_raw[fragment_coord] = a_tile[fragment_coord]
                                    else:
                                        tArA_raw.store(tAgA[(None, None, None, k_tile)].load())
                                else:
                                    if valid_rows < _TILE_M:
                                        # Every route owns its system-local tail.
                                        tArA_raw.fill(0.0)
                                        a_tile = tAgA[(None, None, None, k_tile)]
                                        a_coord_tile = tApA[(None, None, None, k_tile)]
                                        for value_idx in cutlass.range_constexpr(
                                            cute.size(tArA_raw)
                                        ):
                                            fragment_coord = cute.idx2crd(
                                                value_idx,
                                                tArA_raw.shape,
                                            )
                                            local_coord = a_coord_tile[fragment_coord]
                                            if local_coord[0] < valid_rows:
                                                tArA_raw[fragment_coord] = a_tile[fragment_coord]
                                    else:
                                        tArA_raw.store(tAgA[(None, None, None, k_tile)].load())
                            else:
                                tArA_raw.store(tAgA[(None, None, None, k_tile)].load())
                            ready = mainloop_pipeline.consumer_try_wait(consumer_state)
                            # Disjoint K16 slices form the A-register ring.
                            for k_block in cutlass.range_constexpr(num_k_blocks):
                                a_coord = (None, None, k_block)
                                b_coord = (
                                    None,
                                    None,
                                    k_block,
                                    consumer_state.index,
                                )
                                a_raw_slice = tArA_raw[a_coord]
                                a0_slice = tArA0[a_coord]
                                a1_slice = tArA1[a_coord]
                                if cutlass.const_expr(self.fp16x3):
                                    values = a_raw_slice.load() * a_scales[a_coord].load()
                                    leading = values.to(cutlass.Float16)
                                    a0_slice.store(leading)
                                    residual = (values - leading.to(cutlass.Float32)).to(
                                        cutlass.Float16
                                    )
                                    a1_slice.store(residual)
                                else:
                                    a2_slice = tArA2[a_coord]
                                    # Pack each BF16 residual band in value pairs.
                                    for pair_idx in cutlass.range_constexpr(
                                        cute.size(a0_slice) // 2
                                    ):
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
                                        (
                                            p00,
                                            p01,
                                            p10,
                                            p11,
                                            p20,
                                            p21,
                                        ) = split_fp32_pair(
                                            a_raw_slice[fragment_coord0],
                                            a_raw_slice[fragment_coord1],
                                        )
                                        a0_slice[fragment_coord0] = p00
                                        a0_slice[fragment_coord1] = p01
                                        a1_slice[fragment_coord0] = p10
                                        a1_slice[fragment_coord1] = p11
                                        a2_slice[fragment_coord0] = p20
                                        a2_slice[fragment_coord1] = p21
                                if cutlass.const_expr(k_block == 0):
                                    mainloop_pipeline.consumer_wait(
                                        consumer_state,
                                        ready,
                                    )
                                cute.nvgpu.warpgroup.fence()
                                if cutlass.const_expr(self.fp16x3):
                                    cute.gemm(
                                        tiled_mma, partial, tArA1[a_coord], tBsB0[b_coord], partial
                                    )
                                    cute.gemm(
                                        tiled_mma, partial, tArA0[a_coord], tBsB1[b_coord], partial
                                    )
                                    cute.gemm(
                                        tiled_mma, partial, tArA0[a_coord], tBsB0[b_coord], partial
                                    )
                                else:
                                    accumulate_bf16x6_tile(
                                        tiled_mma,
                                        partial,
                                        tArA0[a_coord],
                                        tArA1[a_coord],
                                        tArA2[a_coord],
                                        tBsB0[b_coord],
                                        tBsB1[b_coord],
                                        tBsB2[b_coord],
                                    )
                                cute.nvgpu.warpgroup.commit_group()
                                # BK32 transport folds each K16; BK64 folds each K32.
                                if cutlass.const_expr(
                                    (self.block_k == 32 and k_block == 0)
                                    or (self.block_k == 64 and k_block == 1)
                                ):
                                    cute.nvgpu.warpgroup.wait_group(0)
                                    for index in cutlass.range_constexpr(cute.size(accumulators)):
                                        accumulators[index] = cute.math.add(
                                            accumulators[index],
                                            partial[index],
                                            rounding=cute.math.RoundingMode.NEAREST_EVEN,
                                            ftz=False,
                                        )
                                    partial.fill(0.0)
                            cute.nvgpu.warpgroup.wait_group(0)
                            # Retire all WGMMA before reading or reusing the partial.
                            for index in cutlass.range_constexpr(cute.size(accumulators)):
                                accumulators[index] = cute.math.add(
                                    accumulators[index],
                                    partial[index],
                                    rounding=cute.math.RoundingMode.NEAREST_EVEN,
                                    ftz=False,
                                )
                            mainloop_pipeline.consumer_release(consumer_state)
                            consumer_state.advance()

                if cutlass.const_expr(self.fp16x3):
                    for index in cutlass.range_constexpr(cute.size(accumulators)):
                        coordinate = cute.idx2crd(index, accumulators.shape)
                        row = cutlass.min(row_begin + tCpC[coordinate][0], mC_root.shape[0] - 1)
                        scale_bits = mRowScale[row].bitcast(cutlass.Uint32)
                        # Frozen weights use x256. Undo both powers of two together.
                        inverse = (cutlass.Uint32(0x7B000000) - scale_bits).bitcast(cutlass.Float32)
                        accumulators[coordinate] *= inverse
                else:
                    accumulators.store(accumulators.load())
                if cutlass.const_expr(self.has_bias):
                    for bias_value_idx in cutlass.range_constexpr(cute.size(accumulators)):
                        bias_fragment_coord = cute.idx2crd(
                            bias_value_idx,
                            accumulators.shape,
                        )
                        bias_global_coord = tCpC[bias_fragment_coord]
                        channel = bias_global_coord[1]
                        accumulators[bias_fragment_coord] += mBias[output_offset + channel]
                if cutlass.const_expr(self.predicated_rows):
                    if cutlass.const_expr(self.route_count == 1):
                        if atom_tile == row_tiles - 1:
                            # Complete tiles retain the vectorized store; only
                            # the global tail pays scalar row predication.
                            for store_value_idx in cutlass.range_constexpr(cute.size(accumulators)):
                                store_fragment_coord = cute.idx2crd(
                                    store_value_idx,
                                    accumulators.shape,
                                )
                                store_global_coord = tCpC[store_fragment_coord]
                                if store_global_coord[0] < mC_root.shape[0]:
                                    tCgC[store_fragment_coord] = accumulators[store_fragment_coord]
                        else:
                            cute.autovec_copy(accumulators, tCgC)
                    else:
                        if valid_rows < _TILE_M:
                            for store_value_idx in cutlass.range_constexpr(cute.size(accumulators)):
                                store_fragment_coord = cute.idx2crd(
                                    store_value_idx,
                                    accumulators.shape,
                                )
                                store_local_coord = tCpC[store_fragment_coord]
                                if store_local_coord[0] < valid_rows:
                                    tCgC[store_fragment_coord] = accumulators[store_fragment_coord]
                        else:
                            cute.autovec_copy(accumulators, tCgC)
                else:
                    if cutlass.const_expr(self.route_count > 1):
                        # A fixed-capacity descriptor may end with inactive
                        # sentinels even when every active tile is full.
                        if valid_rows > 0:
                            cute.autovec_copy(accumulators, tCgC)
                    else:
                        cute.autovec_copy(accumulators, tCgC)

                tile_sched.advance_to_next_work()
                work_tile = tile_sched.get_current_work()

            # Complete the final empty mbarrier arrival before the producer
            # warp exits, matching NVIDIA's persistent GEMM lifecycle.
            if warp_idx == 0:
                mainloop_pipeline.producer_tail(producer_state)


def _unavailable_reason(device: torch.device) -> str | None:
    if not CUTE_AVAILABLE:
        assert _IMPORT_ERROR is not None  # noqa: S101 - paired import-state invariant
        return f"CuTe DSL import failed: {type(_IMPORT_ERROR).__name__}: {_IMPORT_ERROR}"
    if not torch.cuda.is_available():
        return "PyTorch reports that CUDA is unavailable"
    try:
        major, minor = torch.cuda.get_device_capability(device)
    except Exception as exc:  # pragma: no cover - runtime dependent
        return f"CUDA capability query failed: {type(exc).__name__}: {exc}"
    if (major, minor) != (9, 0):
        return f"SM90 WGMMA requires compute capability 9.0, found sm_{major}{minor}"
    return None


def _sm_count(device: torch.device) -> int:
    index = device.index
    if index is None:
        index = torch.cuda.current_device()
    # A warm launch key must not wait for an unrelated cold CuTe compile.
    cached = _SM_COUNT_CACHE.get(index)
    if cached is not None:
        return cached
    with _LOCK:
        cached = _SM_COUNT_CACHE.get(index)
        if cached is not None:
            return cached
        result = int(torch.cuda.get_device_properties(index).multi_processor_count)
        if result <= 0:
            raise RuntimeError("CUDA reported no active SM90 multiprocessors")
        _SM_COUNT_CACHE[index] = result
        return result


def _compile_key(
    source3: torch.Tensor,
    b0_nkg: torch.Tensor,
    b1_nkg: torch.Tensor,
    b2_nkg: torch.Tensor | None,
    output3: torch.Tensor,
    work_table: torch.Tensor,
    row_tiles: torch.Tensor | None,
    bias: torch.Tensor,
    *,
    block_k: int,
    route_count: int,
    groups_per_route: int,
    route_group_stride: int,
    all_tiles_full: bool,
    max_contributions: int,
    path_width: int,
    input_width: int,
    output_width: int,
    has_bias: bool,
    scheduler_policy: SchedulerPolicy | None,
    cta_cap_per_sm: int,
) -> _CompileKey:
    index = source3.device.index
    if index is None:
        index = torch.cuda.current_device()
    major, minor = torch.cuda.get_device_capability(index)
    tensors = (
        source3,
        b0_nkg,
        b1_nkg,
        b1_nkg if b2_nkg is None else b2_nkg,
        output3,
        work_table,
        *((row_tiles,) if row_tiles is not None else ()),
        bias,
    )
    return _CompileKey(
        device_index=index,
        architecture=(major, minor),
        predicated_rows=(
            bool(source3.shape[0] % _TILE_M) if route_count == 1 else not all_tiles_full
        ),
        route_count=route_count,
        route_group_stride=route_group_stride,
        block_k=block_k,
        group_count=int(b0_nkg.shape[2]),
        work_count=int(work_table.shape[0]),
        max_contributions=max_contributions,
        path_width=path_width,
        input_width=input_width,
        output_width=output_width,
        has_bias=has_bias,
        fp16x3=b2_nkg is None,
        scheduler_policy=scheduler_policy,
        max_active_clusters=(
            _sm_count(source3.device) * cta_cap_per_sm if scheduler_policy is not None else 0
        ),
        cta_cap_per_sm=cta_cap_per_sm,
        layouts=tuple(tuple(int(stride) for stride in tensor.stride()) for tensor in tensors),
    )


@cached_kernel(_CACHE, _LOCK)
def _get_compiled(key: _CompileKey) -> Any:
    dynamic_rows = cute.sym_int32()
    fake_a = make_fake_tensor(
        cutlass.Float32,
        (dynamic_rows, key.input_width, 1),
        key.layouts[0],
        assumed_align=_ALIGNMENT,
    )
    weight_dtype = cutlass.Float16 if key.fp16x3 else cutlass.BFloat16
    fake_b0 = make_fake_tensor(
        weight_dtype,
        (key.path_width, key.path_width, key.group_count),
        key.layouts[1],
        assumed_align=_ALIGNMENT,
    )
    fake_b1 = make_fake_tensor(
        weight_dtype,
        (key.path_width, key.path_width, key.group_count),
        key.layouts[2],
        assumed_align=_ALIGNMENT,
    )
    fake_b2 = None
    if not key.fp16x3:
        fake_b2 = make_fake_tensor(
            cutlass.BFloat16,
            (key.path_width, key.path_width, key.group_count),
            key.layouts[3],
            assumed_align=_ALIGNMENT,
        )
    fake_c = make_fake_tensor(
        cutlass.Float32,
        (dynamic_rows, key.output_width, 1),
        key.layouts[4],
        assumed_align=_ALIGNMENT,
    )
    fake_work = make_fake_tensor(
        cutlass.Int32,
        (key.work_count, 2 + 2 * key.max_contributions),
        key.layouts[5],
        assumed_align=_ALIGNMENT,
    )
    uses_row_descriptors = key.route_count > 1
    bias_layout_index = 7 if uses_row_descriptors else 6
    fake_bias = make_fake_tensor(
        cutlass.Float32,
        (key.output_width,),
        key.layouts[bias_layout_index],
        assumed_align=_ALIGNMENT,
    )
    operation = _Sm90BF16x6GroupedRsGemm(
        predicated_rows=key.predicated_rows,
        route_count=key.route_count,
        route_group_stride=key.route_group_stride,
        block_k=key.block_k,
        group_count=key.group_count,
        work_count=key.work_count,
        max_contributions=key.max_contributions,
        path_width=key.path_width,
        input_width=key.input_width,
        output_width=key.output_width,
        has_bias=key.has_bias,
        fp16x3=key.fp16x3,
        scheduler_policy=key.scheduler_policy,
        max_active_clusters=key.max_active_clusters,
        cta_cap_per_sm=key.cta_cap_per_sm,
    )
    if uses_row_descriptors:
        dynamic_row_tiles = cute.sym_int32()
        fake_row_tiles = make_fake_tensor(
            cutlass.Int32,
            (dynamic_row_tiles, 4),
            key.layouts[6],
            assumed_align=_ALIGNMENT,
        )
        fake_scale = (
            make_fake_tensor(cutlass.Float32, (dynamic_rows,), (1,), assumed_align=_ALIGNMENT)
            if key.fp16x3
            else None
        )
        return compile_kernel(
            cute.compile,
            operation,
            fake_a,
            fake_b0,
            fake_b1,
            fake_b2,
            fake_c,
            fake_work,
            fake_row_tiles,
            fake_bias,
            mRowScale=fake_scale,
            stream=make_fake_stream(use_tvm_ffi_env_stream=False),
            options="--enable-tvm-ffi",
        )
    return compile_kernel(
        cute.compile,
        operation.run_dense,
        fake_a,
        fake_b0,
        fake_b1,
        fake_b2,
        fake_c,
        fake_work,
        fake_bias,
        stream=make_fake_stream(use_tvm_ffi_env_stream=False),
        options="--enable-tvm-ffi",
    )


def run_direction(
    source: torch.Tensor,
    weight_big_gnk: torch.Tensor,
    weight_small_gnk: torch.Tensor,
    work_table: torch.Tensor,
    row_tiles: torch.Tensor | None = None,
    *,
    block_k: int,
    groups_per_route: int | None = None,
    route_count: int = 1,
    route_group_stride: int | None = None,
    max_contributions: int,
    output_width: int,
    path_width: int = _DEFAULT_PATH_WIDTH,
    bias: torch.Tensor | None = None,
    scheduler_policy: SchedulerPolicy | None = None,
    cta_cap_per_sm: int = 1,
    all_tiles_full: bool = False,
    input_scales: torch.Tensor | None = None,
) -> torch.Tensor:
    """Run a prepared direction on PyTorch's current CUDA stream.

    Adaptive FP16x3 accepts scales from a fused operand producer or computes
    them on the current stream. BF16x6 never consumes row scales.
    """
    _validate_tensor(source, name="source", dtype=torch.float32, ndim=2)
    fp16x3 = weight_big_gnk.dtype == torch.float16
    weight_dtype = torch.float16 if fp16x3 else torch.bfloat16
    if input_scales is not None:
        if not fp16x3:
            raise ValueError("row scales require adaptive FP16x3")
        _validate_tensor(input_scales, name="input_scales", dtype=torch.float32, ndim=1)
        if input_scales.shape[0] != source.shape[0] or input_scales.device != source.device:
            raise ValueError("input_scales must supply one scale per source row on the same device")
        if input_scales.requires_grad or input_scales.data_ptr() % _ALIGNMENT:
            raise ValueError("input_scales must be detached and aligned")
    _validate_tensor(
        weight_big_gnk,
        name="weight_big_gnk",
        dtype=weight_dtype,
        ndim=3,
    )
    _validate_tensor(
        weight_small_gnk,
        name="weight_small_gnk",
        dtype=weight_dtype,
        ndim=3,
    )
    _validate_tensor(
        work_table,
        name="work_table",
        dtype=torch.int32,
        ndim=2,
    )
    if row_tiles is not None:
        _validate_tensor(
            row_tiles,
            name="row_tiles",
            dtype=torch.int32,
            ndim=2,
        )
    if source.requires_grad:
        raise ValueError("the CuTe direction input must be detached from autograd")
    if weight_big_gnk.requires_grad or weight_small_gnk.requires_grad:
        raise ValueError("grouped packed weights must be frozen")
    if isinstance(max_contributions, bool) or not isinstance(
        max_contributions,
        int,
    ):
        raise TypeError("max_contributions must be an integer")
    if max_contributions <= 0:
        raise ValueError("max_contributions must be positive")
    if isinstance(route_count, bool) or not isinstance(route_count, int):
        raise TypeError("route_count must be an integer")
    if route_count <= 0:
        raise ValueError("route_count must be positive")
    if isinstance(block_k, bool) or not isinstance(block_k, int):
        raise TypeError("block_k must be an integer")
    if block_k not in (32, 64):
        raise ValueError("block_k must be 32 or 64")
    if isinstance(path_width, bool) or not isinstance(path_width, int):
        raise TypeError("path_width must be an integer")
    if path_width not in _SUPPORTED_PATH_WIDTHS:
        raise ValueError("path_width must be 96 or 128")
    if path_width % block_k:
        raise ValueError("block_k must divide path_width")
    if isinstance(output_width, bool) or not isinstance(output_width, int):
        raise TypeError("output_width must be an integer")
    if output_width <= 0 or output_width % path_width:
        raise ValueError("output_width must be a positive multiple of path_width")
    if scheduler_policy not in (None, "nvidia", "balanced"):
        raise ValueError("scheduler_policy must be None, 'nvidia', or 'balanced'")
    if isinstance(cta_cap_per_sm, bool) or not isinstance(cta_cap_per_sm, int):
        raise TypeError("cta_cap_per_sm must be an integer")
    if cta_cap_per_sm not in (1, 2, 3, 4):
        raise ValueError("cta_cap_per_sm must be between 1 and 4")
    if not isinstance(all_tiles_full, bool):
        raise TypeError("all_tiles_full must be a bool")

    rows, input_width = (int(value) for value in source.shape)
    if rows <= 0:
        raise ValueError("source must contain at least one row")
    if input_width <= 0 or input_width % path_width:
        raise ValueError("source width must be a positive multiple of path_width")
    if tuple(weight_big_gnk.shape[1:]) != (path_width, path_width):
        raise ValueError(f"weight_big_gnk must have shape [groups, {path_width}, {path_width}]")
    groups = int(weight_big_gnk.shape[0])
    if groups <= 0:
        raise ValueError("at least one weight group is required")
    if groups_per_route is None:
        if groups % route_count:
            raise ValueError("packed group count must be divisible by route_count")
        groups_per_route = groups // route_count
    if isinstance(groups_per_route, bool) or not isinstance(groups_per_route, int):
        raise TypeError("groups_per_route must be an integer")
    if groups_per_route <= 0:
        raise ValueError("groups_per_route must be positive")
    if route_group_stride is None:
        route_group_stride = groups_per_route
    if isinstance(route_group_stride, bool) or not isinstance(route_group_stride, int):
        raise TypeError("route_group_stride must be an integer")
    if route_group_stride < groups_per_route:
        raise ValueError("route_group_stride must cover every local group")
    _validate_group_address_range(route_count, route_group_stride, path_width)
    if groups != route_count * route_group_stride:
        raise ValueError("packed weights must contain route_count * route_group_stride groups")
    if fp16x3 and (route_count < 2 or path_width != 128):
        raise ValueError("adaptive grouped FP16x3 requires routed 128-wide paths")
    expected_small_shape = (groups if fp16x3 else 2 * groups, path_width, path_width)
    if tuple(weight_small_gnk.shape) != expected_small_shape:
        raise ValueError(f"weight_small_gnk must have shape {list(expected_small_shape)}")
    expected_work_shape = (
        output_width // path_width,
        2 + 2 * max_contributions,
    )
    if tuple(work_table.shape) != expected_work_shape:
        raise ValueError(f"work_table must have shape {list(expected_work_shape)}")

    # CUDA limits grid.y/grid.z to 65,535 blocks. Large edge batches use the
    # existing static persistent visitor instead of emitting an invalid grid.
    if route_count == 1:
        scheduler_policy = _resolve_scheduler_policy(
            rows,
            int(work_table.shape[0]),
            scheduler_policy,
        )
    elif scheduler_policy is None:
        scheduler_policy = "balanced"

    if route_count > 1:
        if row_tiles is None:
            raise ValueError("multiple routes require a row_tiles descriptor")
        if int(row_tiles.shape[0]) <= 0 or tuple(row_tiles.shape[1:]) != (4,):
            raise ValueError("row_tiles must have non-zero shape [tile_count, 4]")
    elif row_tiles is not None:
        raise ValueError("row_tiles is only valid when route_count is greater than 1")

    if bias is not None:
        _validate_tensor(bias, name="bias", dtype=torch.float32, ndim=1)
        if tuple(bias.shape) != (output_width,):
            raise ValueError(f"bias must have shape [{output_width}]")
        if bias.requires_grad:
            raise ValueError("bias must be frozen")

    prepared = (weight_big_gnk, weight_small_gnk, work_table)
    if row_tiles is not None:
        prepared = (*prepared, row_tiles)
    if any(tensor.device != source.device for tensor in prepared):
        raise ValueError("all tensors must be on the same CUDA device")
    if bias is not None and bias.device != source.device:
        raise ValueError("bias and source must share a CUDA device")
    aligned_tensors = [
        ("source", source),
        ("weight_big_gnk", weight_big_gnk),
        ("weight_small_gnk", weight_small_gnk),
        ("work_table", work_table),
    ]
    if row_tiles is not None:
        aligned_tensors.append(("row_tiles", row_tiles))
    if bias is not None:
        aligned_tensors.append(("bias", bias))
    for name, tensor in aligned_tensors:
        if tensor.data_ptr() % _ALIGNMENT:
            raise ValueError(f"{name} must be {_ALIGNMENT}-byte aligned")

    reason = _unavailable_reason(source.device)
    if reason is not None:
        raise RuntimeError(reason)

    output = torch.empty(
        (rows, output_width),
        dtype=torch.float32,
        device=source.device,
    )
    weight_nkg_shape = (path_width, path_width, groups)
    weight_nkg_stride = (
        path_width,
        1,
        path_width * path_width,
    )
    b0_nkg = weight_big_gnk.as_strided(
        weight_nkg_shape,
        weight_nkg_stride,
    )
    if fp16x3:
        b1_nkg = weight_small_gnk.as_strided(weight_nkg_shape, weight_nkg_stride)
        b2_nkg = None
    else:
        weight_p1_gnk, weight_p2_gnk = weight_small_gnk.split(groups, dim=0)
        b1_nkg = weight_p1_gnk.as_strided(weight_nkg_shape, weight_nkg_stride)
        b2_nkg = weight_p2_gnk.as_strided(weight_nkg_shape, weight_nkg_stride)
    source3 = source.detach().as_strided(
        (rows, input_width, 1),
        (*source.stride(), 0),
    )
    output3 = output.as_strided(
        (rows, output_width, 1),
        (*output.stride(), 0),
    )
    # The no-bias specialization never reads this aligned alias. Keeping one
    # runtime signature preserves a single cache path without an allocation.
    bias_arg = bias if bias is not None else output.reshape(-1)[:output_width]
    key = _compile_key(
        source3,
        b0_nkg,
        b1_nkg,
        b2_nkg,
        output3,
        work_table,
        row_tiles,
        bias_arg,
        block_k=block_k,
        route_count=route_count,
        groups_per_route=groups_per_route,
        route_group_stride=route_group_stride,
        all_tiles_full=all_tiles_full,
        max_contributions=max_contributions,
        path_width=path_width,
        input_width=input_width,
        output_width=output_width,
        has_bias=bias is not None,
        scheduler_policy=scheduler_policy,
        cta_cap_per_sm=cta_cap_per_sm,
    )

    with torch.cuda.device(source.device):
        compiled = _get_compiled(key)
        stream = CUstream(_current_cuda_stream_handle(source.device))
        if row_tiles is None:
            compiled(
                source3,
                b0_nkg,
                b1_nkg,
                b2_nkg,
                output3,
                work_table,
                bias_arg,
                stream,
            )
        else:
            scales = input_scales
            if fp16x3 and scales is None:
                scales = scale_rows(source, stream)
            compiled(
                source3,
                b0_nkg,
                b1_nkg,
                b2_nkg,
                output3,
                work_table,
                row_tiles,
                bias_arg,
                stream,
                scales,
            )
    return output
