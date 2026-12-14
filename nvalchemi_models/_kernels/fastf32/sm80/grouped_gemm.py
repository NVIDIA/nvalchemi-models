# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Ampere grouped BF16x6 GEMM for the model-neutral FastF32 backend.

FP32 activations are decomposed directly in the A register-fragment layout.
Three pre-split BF16 weight planes move through a three-stage shared-memory
ring, then ``ldmatrix`` loads their B fragments for six BF16 tensor-core
products. Each K16 slice combines a short residual and leading-product partial
before folding into the long FP32 sum. The grouped work table is shared with
the SM90 backend; partial-fold granularity is architecture specific.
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
_NARROW_C_LAYOUT_ATOM = (32, 32)
_STAGES = 3
_THREADS = 128


try:
    import cutlass
    import cutlass.cute as cute
    import cutlass.utils as cutlass_utils
    from cuda.bindings.driver import CUstream
    from cutlass.cute.runtime import make_fake_stream, make_fake_tensor
    from cutlass.memory import SmemAllocator

    from nvalchemi_models._kernels.fastf32.bf16x6 import (
        accumulate_bf16x6_residual,
        split_fp32_pair,
    )
    from nvalchemi_models._kernels.fastf32.sm80 import make_bf16_smem_layout_b, make_bf16_tiled_mma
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
    groups_per_route: int
    uses_row_descriptors: bool
    all_tiles_full: bool
    block_k: int
    group_count: int
    work_count: int
    max_contributions: int
    path_width: int
    input_width: int
    output_width: int
    has_bias: bool
    scheduler_policy: SchedulerPolicy | None
    max_active_ctas: int
    cta_cap_per_sm: int
    layouts: tuple[tuple[int, ...], ...]


_LOCK = threading.RLock()
_CACHE: dict[_CompileKey, Any] = {}
_SM_COUNT_CACHE: dict[int, int] = {}


def _validate_persistent_resource_request(
    *,
    block_k: int,
    scheduler_policy: SchedulerPolicy | None,
    cta_cap_per_sm: int,
) -> None:
    """Reject SM80 persistent launch bounds that cannot fit on one SM."""
    if scheduler_policy is None:
        return
    # BK64 shared storage permits one resident CTA; BK32 permits two.
    maximum_cap = 1 if block_k == 64 else 2
    if cta_cap_per_sm > maximum_cap:
        raise ValueError(
            "SM80 persistent grouped BF16x6 with "
            f"block_k={block_k} supports cta_cap_per_sm <= {maximum_cap}; "
            f"got {cta_cap_per_sm}"
        )


def _validate_group_address_range(
    route_count: int,
    groups_per_route: int,
    path_width: int = _DEFAULT_PATH_WIDTH,
) -> None:
    """Keep each packed square-weight offset representable by the Int32 ABI."""
    packed_groups = route_count * groups_per_route
    maximum_packed_groups = (2**31 - 1) // (path_width * path_width)
    if packed_groups > maximum_packed_groups:
        raise ValueError(
            "route_count * groups_per_route exceeds the safe int32 packed-weight "
            f"address range ({maximum_packed_groups} groups)"
        )


if CUTE_AVAILABLE:

    class _Sm80BF16x6GroupedGemm:
        """Grouped BF16x6 operation using generated A and staged B fragments."""

        def __init__(
            self,
            *,
            predicated_rows: bool,
            route_count: int,
            groups_per_route: int,
            uses_row_descriptors: bool,
            block_k: int,
            group_count: int,
            work_count: int,
            max_contributions: int,
            path_width: int,
            input_width: int,
            output_width: int,
            has_bias: bool,
            scheduler_policy: SchedulerPolicy | None,
            max_active_ctas: int,
            cta_cap_per_sm: int,
        ) -> None:
            self.predicated_rows = predicated_rows
            self.route_count = route_count
            self.groups_per_route = groups_per_route
            self.uses_row_descriptors = uses_row_descriptors
            self.block_k = block_k
            self.group_count = group_count
            self.work_count = work_count
            self.max_contributions = max_contributions
            self.path_width = path_width
            self.input_width = input_width
            self.output_width = output_width
            self.has_bias = has_bias
            self.scheduler_policy = scheduler_policy
            self.max_active_ctas = max_active_ctas
            self.cta_cap_per_sm = cta_cap_per_sm
            self.cta_tiler = (_TILE_M, path_width, block_k)
            self.k_tile_count = path_width // block_k

        def _make_smem_layout_b(self) -> tuple[cute.Layout, cute.Swizzle]:
            return make_bf16_smem_layout_b(self.path_width, self.block_k, _STAGES)

        def _make_gmem_tiled_copy_b(self) -> cute.TiledCopy:
            copy_bits = 128
            copy_elements = copy_bits // cutlass.BFloat16.width
            k_vectors = self.block_k // copy_elements
            copy_atom = cute.make_copy_atom(
                cute.nvgpu.cpasync.CopyG2SOp(cache_mode=cute.nvgpu.LoadCacheMode.GLOBAL),
                cutlass.BFloat16,
                num_bits_per_copy=copy_bits,
            )
            thread_layout = cute.make_layout(
                (_THREADS // k_vectors, k_vectors),
                stride=(k_vectors, 1),
            )
            value_layout = cute.make_layout((1, copy_elements))
            return cute.make_tiled_copy_tv(
                copy_atom,
                thread_layout,
                value_layout,
            )

        def _make_smem_layout_c(self) -> cute.ComposedLayout:
            """Lay out FP32 output tiles for coalesced 128-bit global stores."""
            # The established width-128 path uses one compact 8x128 swizzle
            # atom. A 96-column extent cannot itself be a swizzle atom because
            # its non-power-of-two mode makes CuTe's inverse layout abort while
            # partitioning C. Use a power-of-two 32x32 atom as the narrow
            # storage descriptor. Keep width 128 byte-for-byte.
            atom_shape = (
                (8, self.path_width)
                if self.path_width == _DEFAULT_PATH_WIDTH
                else _NARROW_C_LAYOUT_ATOM
            )
            outer = cute.make_layout(
                atom_shape,
                stride=(atom_shape[1], 1),
            )
            atom = cute.make_composed_layout(
                cute.make_swizzle(3, 3, 4),
                0,
                outer,
            )
            return cute.tile_to_shape(atom, (_TILE_M, self.path_width), (0, 1))

        def _make_gmem_tiled_copy_c(self) -> cute.TiledCopy:
            copy_bits = 128
            copy_elements = copy_bits // cutlass.Float32.width
            n_vectors = self.path_width // copy_elements
            # Use all 128 threads while keeping the per-thread copy tile an
            # exact divisor of both qualified widths (96 and 128).
            thread_n_vectors = math.gcd(_THREADS, n_vectors)
            copy_atom = cute.make_copy_atom(
                cute.nvgpu.CopyUniversalOp(),
                cutlass.Float32,
                num_bits_per_copy=copy_bits,
            )
            thread_layout = cute.make_layout(
                (_THREADS // thread_n_vectors, thread_n_vectors),
                stride=(thread_n_vectors, 1),
            )
            value_layout = cute.make_layout((1, copy_elements))
            return cute.make_tiled_copy_tv(
                copy_atom,
                thread_layout,
                value_layout,
            )

        def _scheduler(
            self,
            row_tiles: cutlass.Int32,
        ) -> tuple[cutlass_utils.PersistentTileSchedulerParams, tuple[Any, ...]]:
            # Destination is fastest so neighboring CTAs reuse source rows in L2.
            params = cutlass_utils.PersistentTileSchedulerParams(
                (self.work_count, row_tiles, 1),
                (1, 1, 1),
            )
            if cutlass.const_expr(self.scheduler_policy is None):
                return params, (1, 1, self.work_count * row_tiles)

            grid_cap = self.max_active_ctas
            if cutlass.const_expr(self.scheduler_policy == "balanced"):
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
            mB2: cute.Tensor,
            mC_root: cute.Tensor,
            mWork: cute.Tensor,
            mRowTiles: cute.Tensor,
            mBias: cute.Tensor,
            stream: CUstream,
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
            )

        @cute.jit
        def run_dense(
            self,
            mA_root: cute.Tensor,
            mB0: cute.Tensor,
            mB1: cute.Tensor,
            mB2: cute.Tensor,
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
            )

        @cute.jit
        def _launch(
            self,
            mA_root: cute.Tensor,
            mB0: cute.Tensor,
            mB1: cute.Tensor,
            mB2: cute.Tensor,
            mC_root: cute.Tensor,
            mWork: cute.Tensor,
            mRowTiles: cute.Tensor | None,
            mBias: cute.Tensor,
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
            tiled_copy_s2r_b = cute.make_tiled_copy_B(ldmatrix_atom, tiled_mma)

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
            # A single route retains the original implicit contiguous schedule.
            if cutlass.const_expr(self.uses_row_descriptors):
                assert mRowTiles is not None  # noqa: S101 - CuTe compile-time invariant
                row_tiles = mRowTiles.shape[0]
            else:
                row_tiles = cute.ceil_div(mA_root.shape[0], _TILE_M)
            scheduler_params, grid = self._scheduler(row_tiles)
            if cutlass.const_expr(self.uses_row_descriptors):
                assert mRowTiles is not None  # noqa: S101 - CuTe compile-time invariant
                kernel = self.kernel_routed(
                    mA_root,
                    mB0,
                    mB1,
                    mB2,
                    mC_root,
                    mWork,
                    mRowTiles,
                    mBias,
                    tiled_mma,
                    tiled_copy_b,
                    tiled_copy_c,
                    tiled_copy_s2r_b,
                    b_layout,
                    b_swizzle,
                    c_layout,
                    scheduler_params,
                )
            else:
                kernel = self.kernel_dense(
                    mA_root,
                    mB0,
                    mB1,
                    mB2,
                    mC_root,
                    mWork,
                    mBias,
                    tiled_mma,
                    tiled_copy_b,
                    tiled_copy_c,
                    tiled_copy_s2r_b,
                    b_layout,
                    b_swizzle,
                    c_layout,
                    scheduler_params,
                )
            if cutlass.const_expr(self.scheduler_policy is None):
                kernel.launch(
                    grid=grid,
                    block=[_THREADS, 1, 1],
                    stream=stream,
                )
            else:
                kernel.launch(
                    grid=grid,
                    block=[_THREADS, 1, 1],
                    min_blocks_per_mp=self.cta_cap_per_sm,
                    stream=stream,
                )

        @cute.kernel
        def kernel_dense(
            self,
            mA_root: cute.Tensor,
            mB0: cute.Tensor,
            mB1: cute.Tensor,
            mB2: cute.Tensor,
            mC_root: cute.Tensor,
            mWork: cute.Tensor,
            mBias: cute.Tensor,
            tiled_mma: cute.TiledMma,
            tiled_copy_b: cute.TiledCopy,
            tiled_copy_c: cute.TiledCopy,
            tiled_copy_s2r_b: cute.TiledCopy,
            b_layout: cute.Layout,
            b_swizzle: cute.Swizzle,
            c_layout: cute.ComposedLayout,
            scheduler_params: cutlass_utils.PersistentTileSchedulerParams,
        ) -> None:
            self._kernel_body(
                mA_root,
                mB0,
                mB1,
                mB2,
                mC_root,
                mWork,
                None,
                mBias,
                tiled_mma,
                tiled_copy_b,
                tiled_copy_c,
                tiled_copy_s2r_b,
                b_layout,
                b_swizzle,
                c_layout,
                scheduler_params,
            )

        @cute.kernel
        def kernel_routed(
            self,
            mA_root: cute.Tensor,
            mB0: cute.Tensor,
            mB1: cute.Tensor,
            mB2: cute.Tensor,
            mC_root: cute.Tensor,
            mWork: cute.Tensor,
            mRowTiles: cute.Tensor,
            mBias: cute.Tensor,
            tiled_mma: cute.TiledMma,
            tiled_copy_b: cute.TiledCopy,
            tiled_copy_c: cute.TiledCopy,
            tiled_copy_s2r_b: cute.TiledCopy,
            b_layout: cute.Layout,
            b_swizzle: cute.Swizzle,
            c_layout: cute.ComposedLayout,
            scheduler_params: cutlass_utils.PersistentTileSchedulerParams,
        ) -> None:
            self._kernel_body(
                mA_root,
                mB0,
                mB1,
                mB2,
                mC_root,
                mWork,
                mRowTiles,
                mBias,
                tiled_mma,
                tiled_copy_b,
                tiled_copy_c,
                tiled_copy_s2r_b,
                b_layout,
                b_swizzle,
                c_layout,
                scheduler_params,
            )

        @cute.jit
        def _kernel_body(
            self,
            mA_root: cute.Tensor,
            mB0: cute.Tensor,
            mB1: cute.Tensor,
            mB2: cute.Tensor,
            mC_root: cute.Tensor,
            mWork: cute.Tensor,
            mRowTiles: cute.Tensor | None,
            mBias: cute.Tensor,
            tiled_mma: cute.TiledMma,
            tiled_copy_b: cute.TiledCopy,
            tiled_copy_c: cute.TiledCopy,
            tiled_copy_s2r_b: cute.TiledCopy,
            b_layout: cute.Layout,
            b_swizzle: cute.Swizzle,
            c_layout: cute.ComposedLayout,
            scheduler_params: cutlass_utils.PersistentTileSchedulerParams,
        ) -> None:
            tidx, _, _ = cute.arch.thread_idx()
            allocator = SmemAllocator()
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
            sC = self.shared_storage_c(storage).c.get_tensor(c_layout)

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

            tCsC_mma = thr_mma.partition_C(sC)
            thr_copy_c = tiled_copy_c.get_slice(tidx)
            tCsC_epilogue = thr_copy_c.partition_S(sC)

            thr_copy_b = tiled_copy_b.get_slice(tidx)
            tBsB0 = thr_copy_b.partition_D(sB0)
            tBsB1 = thr_copy_b.partition_D(sB1)
            tBsB2 = thr_copy_b.partition_D(sB2)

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
            tArA2 = tiled_mma.make_fragment_A(first_a_tile)
            tArA_raw = cute.make_rmem_tensor_like(tArA0, cutlass.Float32)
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
            tCg_template = thr_mma.partition_C(c_template_tile)
            accumulators = tiled_mma.make_fragment_C(tCg_template)
            # Reuse one N-repeat partial; retain the native B-fragment storage.
            partial = cute.make_rmem_tensor_like(cute.append_ones(accumulators[(None, None, 0)]))

            tile_scheduler = cutlass_utils.StaticPersistentTileScheduler.create(
                scheduler_params,
                cute.arch.block_idx(),
                cute.arch.grid_dim(),
            )
            work_tile = tile_scheduler.initial_work_tile_info()
            row_tiles = cute.ceil_div(mA_root.shape[0], _TILE_M)
            prefetch_count = min(_STAGES - 1, self.k_tile_count)

            while work_tile.is_valid_tile:
                work_idx = work_tile.tile_idx[0]
                row_tile = work_tile.tile_idx[1]
                if cutlass.const_expr(self.uses_row_descriptors):
                    row_begin = cute.arch.make_warp_uniform(mRowTiles[(row_tile, 0)])
                    valid_rows = cute.arch.make_warp_uniform(mRowTiles[(row_tile, 1)])
                    route_idx = cute.arch.make_warp_uniform(mRowTiles[(row_tile, 2)])
                output_offset = cute.arch.make_warp_uniform(mWork[(work_idx, 0)])
                contribution_count = cute.arch.make_warp_uniform(mWork[(work_idx, 1)])
                if cutlass.const_expr(self.uses_row_descriptors) and valid_rows == 0:
                    # Fixed-capacity route tables end in zero-row sentinels.
                    # Keep those records in the visitor, but do not issue any
                    # cp.async or HMMA work for them.
                    contribution_count = cutlass.Int32(0)

                if cutlass.const_expr(self.uses_row_descriptors):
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
                    output_coord = (0, 0, None, 0)
                else:
                    # Keep the route-count-one address path literally identical.
                    c_view = cute.make_tensor(
                        mC_root.iterator + cute.assume(output_offset, divby=4),
                        cute.make_layout(
                            (mC_root.shape[0], self.path_width, 1),
                            stride=(self.output_width, 1, 0),
                        ),
                    )
                    output_coord = (row_tile, 0, None, 0)
                gC = cute.local_tile(
                    c_view,
                    self.cta_tiler,
                    output_coord,
                    proj=(1, 1, None),
                )

                if cutlass.const_expr(self.predicated_rows or self.has_bias):
                    c_coords = cute.make_identity_tensor(c_view.shape)
                    gC_coords = cute.local_tile(
                        c_coords,
                        self.cta_tiler,
                        output_coord,
                        proj=(1, 1, None),
                    )
                    tCpC = thr_mma.partition_C(gC_coords)

                    if cutlass.const_expr(self.uses_row_descriptors):
                        a_coords = cute.make_identity_tensor((_TILE_M, self.path_width, 1))
                        gA_coords = cute.local_tile(
                            a_coords,
                            self.cta_tiler,
                            (0, 0, None, 0),
                            proj=(1, None, 1),
                        )
                    else:
                        a_coords = cute.make_identity_tensor(a_template.shape)
                        gA_coords = cute.local_tile(
                            a_coords,
                            self.cta_tiler,
                            (row_tile, 0, None, 0),
                            proj=(1, None, 1),
                        )
                    tApA = thr_mma.partition_A(gA_coords)

                accumulators.fill(0.0)
                # Keep contributions in device IR instead of expanding the full mainloop.
                for contribution in cutlass.range(
                    self.max_contributions,
                    unroll_full=(self.max_contributions <= 16),
                    unroll=1,
                ):
                    if contribution < contribution_count:
                        if cutlass.const_expr(self.uses_row_descriptors):
                            local_group_idx = cute.arch.make_warp_uniform(
                                mWork[(work_idx, 2 + contribution * 2)]
                            )
                            group_idx = route_idx * self.groups_per_route + local_group_idx
                        else:
                            group_idx = cute.arch.make_warp_uniform(
                                mWork[(work_idx, 2 + contribution * 2)]
                            )
                        input_offset = cute.arch.make_warp_uniform(
                            mWork[(work_idx, 3 + contribution * 2)]
                        )

                        if cutlass.const_expr(self.uses_row_descriptors):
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
                                (0, 0, None, 0),
                                proj=(1, None, 1),
                            )
                        else:
                            a_view = cute.make_tensor(
                                mA_root.iterator + cute.assume(input_offset, divby=4),
                                cute.make_layout(
                                    (mA_root.shape[0], self.path_width, 1),
                                    stride=(self.input_width, 1, 0),
                                ),
                            )
                            gA = cute.local_tile(
                                a_view,
                                self.cta_tiler,
                                (row_tile, 0, None, 0),
                                proj=(1, None, 1),
                            )
                        tAgA = thr_mma.partition_A(gA)

                        group_offset = group_idx * (self.path_width * self.path_width)
                        aligned_group_offset = cute.assume(group_offset, divby=8)
                        b_layout_root = cute.make_layout(
                            (self.path_width, self.path_width),
                            stride=(self.path_width, 1),
                        )
                        b0_view = cute.make_tensor(
                            mB0.iterator + aligned_group_offset,
                            b_layout_root,
                        )
                        b1_view = cute.make_tensor(
                            mB1.iterator + aligned_group_offset,
                            b_layout_root,
                        )
                        b2_view = cute.make_tensor(
                            mB2.iterator + aligned_group_offset,
                            b_layout_root,
                        )
                        # Retain K-tile as a tensor mode, matching NVIDIA's
                        # Ampere copy partition.  Partitioning an already
                        # sliced 2-D tile drops one N-repeat in this DSL build.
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

                        # Prime the shared-memory ring with the first B tiles.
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
                        write_stage = prefetch_count % _STAGES
                        for k_tile in cutlass.range_constexpr(self.k_tile_count):
                            if cutlass.const_expr(self.predicated_rows):
                                if cutlass.const_expr(self.uses_row_descriptors):
                                    if valid_rows < _TILE_M:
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
                                    if row_tile == row_tiles - 1:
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
                                tArA_raw.store(tAgA[(None, None, None, k_tile)].load())

                            # Convert A while the corresponding B tile is in flight.
                            for k_block in cutlass.range_constexpr(num_k_blocks):
                                a_coord = (None, None, k_block)
                                a_raw_slice = tArA_raw[a_coord]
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

                            # All warps have consumed the read stage.  Fill the
                            # next free ring slot while HMMA uses registers.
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
                                write_stage = (write_stage + 1) % _STAGES

                            for k_block in cutlass.range_constexpr(num_k_blocks):
                                a_coord = (None, None, k_block)
                                for n_repeat in cutlass.range_constexpr(
                                    cute.size(accumulators, mode=[2])
                                ):
                                    # Singleton N modes preserve the MMA fragment ranks.
                                    partial.fill(0.0)
                                    accumulate_bf16x6_residual(
                                        tiled_mma,
                                        partial,
                                        tArA0[a_coord],
                                        tArA1[a_coord],
                                        tArA2[a_coord],
                                        cute.append_ones(tCrB0[None, n_repeat, k_block]),
                                        cute.append_ones(tCrB1[None, n_repeat, k_block]),
                                        cute.append_ones(tCrB2[None, n_repeat, k_block]),
                                    )
                                    # Warp MMA is synchronous: save the residual before
                                    # computing the leading product in a zeroed partial.
                                    low = partial.load()
                                    partial.fill(0.0)
                                    cute.gemm(
                                        tiled_mma,
                                        partial,
                                        tArA0[a_coord],
                                        cute.append_ones(tCrB0[None, n_repeat, k_block]),
                                        partial,
                                    )
                                    partial.store(
                                        cute.math.add(
                                            low,
                                            partial.load(),
                                            fastmath=False,
                                            ftz=False,
                                        )
                                    )
                                    total = cute.append_ones(accumulators[(None, None, n_repeat)])
                                    for value_idx in cutlass.range_constexpr(cute.size(partial)):
                                        coord = cute.idx2crd(value_idx, partial.shape)
                                        total[coord] = cute.math.add(
                                            total[coord],
                                            partial[coord],
                                            rounding=cute.math.RoundingMode.NEAREST_EVEN,
                                            ftz=False,
                                        )
                            read_stage = (read_stage + 1) % _STAGES

                        cute.arch.cp_async_wait_group(0)
                        cute.arch.sync_threads()

                accumulators.store(accumulators.load())
                if cutlass.const_expr(self.has_bias):
                    for value_idx in cutlass.range_constexpr(cute.size(accumulators)):
                        bias_fragment_coord = cute.idx2crd(
                            value_idx,
                            accumulators.shape,
                        )
                        channel = tCpC[bias_fragment_coord][1]
                        accumulators[bias_fragment_coord] += mBias[output_offset + channel]

                # The warp-MMA accumulator layout is not globally coalesced.
                # Reorder it through shared memory before a 128-bit store.
                if cutlass.const_expr(self.path_width == _DEFAULT_PATH_WIDTH):
                    # Preserve the established width-128 vectorized path exactly.
                    cute.autovec_copy(accumulators, tCsC_mma)
                else:
                    # CuTe's auto-vectorizer cannot currently take the inverse
                    # of this tiled ComposedLayout. The tensors have the same
                    # MMA-C ownership, so write each static fragment coordinate
                    # directly while retaining the bank-conflict-free swizzle.
                    for value_idx in cutlass.range_constexpr(cute.size(accumulators)):
                        fragment_coord = cute.idx2crd(value_idx, accumulators.shape)
                        tCsC_mma[fragment_coord] = accumulators[fragment_coord]
                cute.arch.sync_threads()
                tCrC_epilogue = cute.make_fragment_like(tCsC_epilogue)
                cute.autovec_copy(tCsC_epilogue, tCrC_epilogue)
                tCgC_epilogue = thr_copy_c.partition_D(gC)

                if cutlass.const_expr(self.predicated_rows):
                    c_coords = cute.make_identity_tensor(c_view.shape)
                    gC_coords_epilogue = cute.local_tile(
                        c_coords,
                        self.cta_tiler,
                        output_coord,
                        proj=(1, 1, None),
                    )
                    tCcC_epilogue = thr_copy_c.partition_S(gC_coords_epilogue)
                    tCpC_epilogue = cute.make_rmem_tensor(
                        cute.make_layout(
                            (
                                tCgC_epilogue.shape[0][1],
                                cute.size(tCgC_epilogue, mode=[1]),
                                cute.size(tCgC_epilogue, mode=[2]),
                            ),
                            stride=(
                                cute.size(tCgC_epilogue, mode=[1]),
                                1,
                                0,
                            ),
                        ),
                        cutlass.Boolean,
                    )
                    for rest_v in range(tCpC_epilogue.shape[0]):
                        for m_idx in range(tCpC_epilogue.shape[1]):
                            if cutlass.const_expr(self.uses_row_descriptors):
                                tCpC_epilogue[rest_v, m_idx, 0] = cute.elem_less(
                                    tCcC_epilogue[(0, rest_v), m_idx, 0][0],
                                    valid_rows,
                                )
                            else:
                                tCpC_epilogue[rest_v, m_idx, 0] = cute.elem_less(
                                    tCcC_epilogue[(0, rest_v), m_idx, 0][0],
                                    mC_root.shape[0],
                                )
                    for _rest_v in range(tCpC_epilogue.shape[0]):
                        for n_idx in range(tCpC_epilogue.shape[2]):
                            cute.copy(
                                tiled_copy_c,
                                tCrC_epilogue[None, None, n_idx],
                                tCgC_epilogue[None, None, n_idx],
                                pred=tCpC_epilogue[None, None, n_idx],
                            )
                else:
                    if cutlass.const_expr(self.uses_row_descriptors):
                        # ``all_tiles_full`` removes row predicates for active
                        # routed tiles, but fixed-capacity tables may still end
                        # in zero-row sentinels. Never let those slots overwrite
                        # the first output tile (their row_begin is zero).
                        if valid_rows > 0:
                            cute.copy(tiled_copy_c, tCrC_epilogue, tCgC_epilogue)
                    else:
                        cute.copy(tiled_copy_c, tCrC_epilogue, tCgC_epilogue)

                # Shared storage is overlaid with the next tile's B pipeline.
                cute.arch.sync_threads()

                tile_scheduler.advance_to_next_work()
                work_tile = tile_scheduler.get_current_work()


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
    if (major, minor) != (8, 0):
        return f"SM80 HMMA requires compute capability 8.0, found sm_{major}{minor}"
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
            raise RuntimeError("CUDA reported no active SM80 multiprocessors")
        _SM_COUNT_CACHE[index] = result
        return result


def _compile_key(
    source3: torch.Tensor,
    b0_nkg: torch.Tensor,
    b1_nkg: torch.Tensor,
    b2_nkg: torch.Tensor,
    output3: torch.Tensor,
    work_table: torch.Tensor,
    row_tiles: torch.Tensor | None,
    bias: torch.Tensor,
    *,
    route_count: int,
    groups_per_route: int,
    all_tiles_full: bool,
    block_k: int,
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
    uses_row_descriptors = route_count > 1
    tensors = (
        source3,
        b0_nkg,
        b1_nkg,
        b2_nkg,
        output3,
        work_table,
        *((row_tiles,) if row_tiles is not None else ()),
        bias,
    )
    return _CompileKey(
        device_index=index,
        architecture=torch.cuda.get_device_capability(index),
        predicated_rows=(
            not all_tiles_full if uses_row_descriptors else bool(source3.shape[0] % _TILE_M)
        ),
        route_count=route_count,
        groups_per_route=groups_per_route,
        uses_row_descriptors=uses_row_descriptors,
        all_tiles_full=all_tiles_full,
        block_k=block_k,
        group_count=int(b0_nkg.shape[2]),
        work_count=int(work_table.shape[0]),
        max_contributions=max_contributions,
        path_width=path_width,
        input_width=input_width,
        output_width=output_width,
        has_bias=has_bias,
        scheduler_policy=scheduler_policy,
        max_active_ctas=(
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
    fake_b0 = make_fake_tensor(
        cutlass.BFloat16,
        (key.path_width, key.path_width, key.group_count),
        key.layouts[1],
        assumed_align=_ALIGNMENT,
    )
    fake_b1 = make_fake_tensor(
        cutlass.BFloat16,
        (key.path_width, key.path_width, key.group_count),
        key.layouts[2],
        assumed_align=_ALIGNMENT,
    )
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
    bias_layout_index = 7 if key.uses_row_descriptors else 6
    fake_bias = make_fake_tensor(
        cutlass.Float32,
        (key.output_width,),
        key.layouts[bias_layout_index],
        assumed_align=_ALIGNMENT,
    )
    operation = _Sm80BF16x6GroupedGemm(
        predicated_rows=key.predicated_rows,
        route_count=key.route_count,
        groups_per_route=key.groups_per_route,
        uses_row_descriptors=key.uses_row_descriptors,
        block_k=key.block_k,
        group_count=key.group_count,
        work_count=key.work_count,
        max_contributions=key.max_contributions,
        path_width=key.path_width,
        input_width=key.input_width,
        output_width=key.output_width,
        has_bias=key.has_bias,
        scheduler_policy=key.scheduler_policy,
        max_active_ctas=key.max_active_ctas,
        cta_cap_per_sm=key.cta_cap_per_sm,
    )
    if key.uses_row_descriptors:
        dynamic_row_tiles = cute.sym_int32()
        fake_row_tiles = make_fake_tensor(
            cutlass.Int32,
            (dynamic_row_tiles, 4),
            key.layouts[6],
            assumed_align=_ALIGNMENT,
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
    route_count: int = 1,
    groups_per_route: int | None = None,
    block_k: int,
    max_contributions: int,
    output_width: int,
    path_width: int = _DEFAULT_PATH_WIDTH,
    bias: torch.Tensor | None = None,
    scheduler_policy: SchedulerPolicy | None = None,
    cta_cap_per_sm: int = 1,
    all_tiles_full: bool = False,
    input_scales: torch.Tensor | None = None,
) -> torch.Tensor:
    """Run one 1..R-route BF16x6 direction on the current SM80 stream."""
    if input_scales is not None:
        raise ValueError("row scales require adaptive FP16x3 on SM90")
    _validate_tensor(source, name="source", dtype=torch.float32, ndim=2)
    _validate_tensor(
        weight_big_gnk,
        name="weight_big_gnk",
        dtype=torch.bfloat16,
        ndim=3,
    )
    _validate_tensor(
        weight_small_gnk,
        name="weight_small_gnk",
        dtype=torch.bfloat16,
        ndim=3,
    )
    _validate_tensor(work_table, name="work_table", dtype=torch.int32, ndim=2)
    if source.requires_grad:
        raise ValueError("the CuTe direction input must be detached from autograd")
    if weight_big_gnk.requires_grad or weight_small_gnk.requires_grad:
        raise ValueError("BF16x6 packed weights must be frozen")
    if isinstance(max_contributions, bool) or not isinstance(max_contributions, int):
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
            raise ValueError("packed groups must divide evenly across routes")
        groups_per_route = groups // route_count
    if isinstance(groups_per_route, bool) or not isinstance(groups_per_route, int):
        raise TypeError("groups_per_route must be an integer")
    if groups_per_route <= 0:
        raise ValueError("groups_per_route must be positive")
    _validate_group_address_range(route_count, groups_per_route, path_width)
    if groups != route_count * groups_per_route:
        raise ValueError("weight_big_gnk must contain route_count * groups_per_route groups")
    expected_small_shape = (2 * groups, path_width, path_width)
    if tuple(weight_small_gnk.shape) != expected_small_shape:
        raise ValueError(
            f"weight_small_gnk must contain cat(p1, p2) with shape {list(expected_small_shape)}"
        )
    expected_work_shape = (
        output_width // path_width,
        2 + 2 * max_contributions,
    )
    if tuple(work_table.shape) != expected_work_shape:
        raise ValueError(f"work_table must have shape {list(expected_work_shape)}")
    if not isinstance(all_tiles_full, bool):
        raise TypeError("all_tiles_full must be a bool")
    if route_count > 1:
        if row_tiles is None:
            raise ValueError("row_tiles is required when route_count is greater than 1")
        _validate_tensor(row_tiles, name="row_tiles", dtype=torch.int32, ndim=2)
        if int(row_tiles.shape[0]) <= 0 or tuple(row_tiles.shape[1:]) != (4,):
            raise ValueError("row_tiles must have non-zero shape [tile_count, 4]")
    elif row_tiles is not None:
        raise ValueError("row_tiles is only valid when route_count is greater than 1")

    # Preserve the original one-route ABI. Only routed kernels receive the
    # descriptor tensor as a runtime launch argument.
    row_tiles_arg = row_tiles

    # Routed launches visit descriptor capacity, including zero-row sentinels.
    # Match that launch size when deciding whether grid.z requires persistence.
    rows_for_guard = int(row_tiles_arg.shape[0]) * _TILE_M if route_count > 1 else rows
    scheduler_policy = _resolve_scheduler_policy(
        rows_for_guard,
        int(work_table.shape[0]),
        scheduler_policy,
    )
    _validate_persistent_resource_request(
        block_k=block_k,
        scheduler_policy=scheduler_policy,
        cta_cap_per_sm=cta_cap_per_sm,
    )
    if bias is not None:
        _validate_tensor(bias, name="bias", dtype=torch.float32, ndim=1)
        if tuple(bias.shape) != (output_width,):
            raise ValueError(f"bias must have shape [{output_width}]")
        if bias.requires_grad:
            raise ValueError("bias must be frozen")

    prepared = (weight_big_gnk, weight_small_gnk, work_table)
    if row_tiles_arg is not None:
        prepared = (*prepared, row_tiles_arg)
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
    if row_tiles_arg is not None:
        aligned_tensors.append(("row_tiles", row_tiles_arg))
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
    weight_nkg_stride = (path_width, 1, path_width * path_width)
    b0_nkg = weight_big_gnk.as_strided(weight_nkg_shape, weight_nkg_stride)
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
    bias_arg = bias if bias is not None else output.reshape(-1)[:output_width]
    key = _compile_key(
        source3,
        b0_nkg,
        b1_nkg,
        b2_nkg,
        output3,
        work_table,
        row_tiles_arg,
        bias_arg,
        route_count=route_count,
        groups_per_route=groups_per_route,
        all_tiles_full=all_tiles_full,
        block_k=block_k,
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
        stream = _current_cuda_stream_handle(source.device)
        if row_tiles_arg is None:
            compiled(
                source3,
                b0_nkg,
                b1_nkg,
                b2_nkg,
                output3,
                work_table,
                bias_arg,
                CUstream(stream),
            )
        else:
            compiled(
                source3,
                b0_nkg,
                b1_nkg,
                b2_nkg,
                output3,
                work_table,
                row_tiles_arg,
                bias_arg,
                CUstream(stream),
            )
    return output
