# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Native SM80 BF16x6 kernels for spec-specialized UMA Conv1.

The real ``m=0`` pair and complex ``m=1``/``m=2`` pairs derive their matrix
widths and contiguous packed-weight ranges from ``UMASpec``. FP32 activations
are decomposed directly in warp-MMA A fragments. The real path uses a
three-stage ``cp.async``/``ldmatrix`` ring; paired complex paths use two stages
plus lane-private shared scratch. All paths preserve the six-product BF16x6
order. Forward uses a coalesced shared-memory FP32 reorder, while dX stores
adjacent HMMA-C pairs directly.

The public forward routes to the gate-bundled one-launch kernel, which writes
the activated output and adjoint state directly. Backward composes the shared
CuTe gate adjoint with the three native dX GEMMs and returns one packed
source-gradient allocation. There is no PyTorch, Triton, cuBLAS, or SM90
fallback.
"""

from __future__ import annotations

import math
import threading
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

import torch

from nvalchemi_models._kernels.fastf32._compilation import compile_kernel
from nvalchemi_models._kernels.fastf32.runtime import (
    _ALIGNMENT,
    CUTE_AVAILABLE,
    _validate_tensor,
)
from nvalchemi_models.models.uma._kernels.spec import UMA_S, UMASpec, get_uma_spec

if TYPE_CHECKING:
    from nvalchemi_models.models.uma._kernels.conv1 import CTACapPerSM, SchedulerPolicy

_Direction = Literal["forward", "dx"]
_Mode = Literal["m0", "m1", "m2"]
_ComplexMode = Literal["m1", "m2"]

_TILE_M = 64
_TILE_N = 128
_BLOCK_K = 32
_PATH_WIDTH = 128
_STAGES = 3
_PAIR_SCRATCH_STAGES = 2
_THREADS = 128

# Compatibility constants retained for focused UMA-S tests and legacy imports.
_M0_INPUT_WIDTH = UMA_S.conv1_input_widths[0]
_M0_OUTPUT_WIDTH = UMA_S.conv1_raw_output_widths[0]
_M0_INPUT_BLOCKS = _M0_INPUT_WIDTH // _PATH_WIDTH
_M0_OUTPUT_BLOCKS = _M0_OUTPUT_WIDTH // _PATH_WIDTH
_M0_WEIGHT_BLOCKS = _M0_INPUT_BLOCKS * _M0_OUTPUT_BLOCKS
_M1_INPUT_WIDTH = UMA_S.conv1_input_widths[1]
_M1_OUTPUT_WIDTH = UMA_S.conv1_raw_output_widths[1]
_M1_COMPLEX_INPUT_BLOCKS = _M1_INPUT_WIDTH // (2 * _PATH_WIDTH)
_M1_COMPLEX_OUTPUT_BLOCKS = _M1_OUTPUT_WIDTH // (2 * _PATH_WIDTH)
_M1_TERM_WEIGHT_BLOCKS = _M1_COMPLEX_INPUT_BLOCKS * _M1_COMPLEX_OUTPUT_BLOCKS
_M1_WEIGHT_BEGIN = _M0_WEIGHT_BLOCKS
_M1_WEIGHT_BLOCKS = 3 * _M1_TERM_WEIGHT_BLOCKS
_M2_INPUT_WIDTH = UMA_S.conv1_input_widths[2]
_M2_OUTPUT_WIDTH = UMA_S.conv1_raw_output_widths[2]
_M2_COMPLEX_INPUT_BLOCKS = _M2_INPUT_WIDTH // (2 * _PATH_WIDTH)
_M2_COMPLEX_OUTPUT_BLOCKS = _M2_OUTPUT_WIDTH // (2 * _PATH_WIDTH)
_M2_TERM_WEIGHT_BLOCKS = _M2_COMPLEX_INPUT_BLOCKS * _M2_COMPLEX_OUTPUT_BLOCKS
_M2_WEIGHT_BEGIN = _M1_WEIGHT_BEGIN + _M1_WEIGHT_BLOCKS
_M2_WEIGHT_BLOCKS = 3 * _M2_TERM_WEIGHT_BLOCKS
_SM80_CAPABILITY = (8, 0)


try:
    import cutlass
    import cutlass.cute as cute
    import cutlass.memory
    import cutlass.utils as cutlass_utils
    from cuda.bindings.driver import CUstream  # noqa: TCH002 - CuTe runtime schema
    from cutlass.cute.runtime import make_fake_stream, make_fake_tensor
except Exception as exc:  # pragma: no cover - optional GPU dependency
    _IMPORT_ERROR: Exception | None = exc
else:
    from nvalchemi_models._kernels.fastf32.bf16x6.decomposition import (
        split_fp32_pair,
    )
    from nvalchemi_models._kernels.fastf32.sm80._layouts import make_bf16_smem_layout_b

    _IMPORT_ERROR = None


@dataclass(frozen=True, slots=True)
class _CompileKey:
    device_index: int
    architecture: tuple[int, int]
    spec_key: str
    mode: _Mode
    direction: _Direction
    predicated_rows: bool
    route_count: int
    uses_row_descriptors: bool
    all_tiles_full: bool
    max_active_ctas: int
    cta_cap_per_sm: int
    layouts: tuple[tuple[int, ...], ...]


_LOCK = threading.RLock()
_CACHE: dict[_CompileKey, Any] = {}
_SM_COUNT_CACHE: dict[int, int] = {}
_EMPTY_ROW_TILES_CACHE: dict[int, torch.Tensor] = {}


@dataclass(frozen=True, slots=True)
class _ModeShape:
    input_width: int
    output_width: int
    input_blocks: int
    output_blocks: int
    weight_begin: int
    weight_blocks: int
    term_weight_blocks: int


def _validate_spec(spec: UMASpec) -> None:
    if not isinstance(spec, UMASpec):
        raise TypeError("spec must be a UMASpec")
    if spec.mmax != 2:
        raise ValueError("the three-matrix SM80 Conv1 path requires mmax=2")


def _mode_shape(spec: UMASpec, mode: _Mode) -> _ModeShape:
    """Derive one mode's compile-time geometry from the shared model spec."""
    _validate_spec(spec)
    mode_index = ("m0", "m1", "m2").index(mode)
    input_width = spec.conv1_input_widths[mode_index]
    output_width = spec.conv1_raw_output_widths[mode_index]
    weight_begin, weight_end = spec.conv1_weight_block_ranges[mode_index]
    if mode_index == 0:
        input_blocks = input_width // _PATH_WIDTH
        output_blocks = output_width // _PATH_WIDTH
        term_weight_blocks = weight_end - weight_begin
    else:
        input_blocks = input_width // (2 * _PATH_WIDTH)
        output_blocks = output_width // (2 * _PATH_WIDTH)
        term_weight_blocks = (weight_end - weight_begin) // 3
    return _ModeShape(
        input_width=input_width,
        output_width=output_width,
        input_blocks=input_blocks,
        output_blocks=output_blocks,
        weight_begin=weight_begin,
        weight_blocks=weight_end - weight_begin,
        term_weight_blocks=term_weight_blocks,
    )


if CUTE_AVAILABLE and _IMPORT_ERROR is None:
    from nvalchemi_models._kernels.fastf32.sm80 import make_bf16_tiled_mma

    @cutlass.dsl_user_op
    def _load_hmma_float2_pair(
        source: cute.Tensor,
        source_coord: Any,
        *,
        loc: Any = None,
        ip: Any = None,
    ) -> tuple[cutlass.Float32, cutlass.Float32]:
        """Load one aligned FP32 pair from an Ampere HMMA-A partition."""
        source_pointer = source.iterator + source.layout(
            source_coord,
            loc=loc,
            ip=ip,
        )
        source_pointer = cute.make_ptr(
            cutlass.Float32,
            source_pointer.toint(loc=loc, ip=ip),
            source_pointer.memspace,
            assumed_align=8,
            loc=loc,
            ip=ip,
        )
        pair_layout = cute.make_layout(2, loc=loc, ip=ip)
        pair_values = cute.make_rmem_tensor(
            pair_layout,
            cutlass.Float32,
            loc=loc,
            ip=ip,
        )
        copy_atom = cute.make_copy_atom(
            cute.nvgpu.CopyUniversalOp(),
            cutlass.Float32,
            num_bits_per_copy=64,
            loc=loc,
            ip=ip,
        )
        cute.copy(
            copy_atom,
            cute.make_tensor(source_pointer, pair_layout),
            pair_values,
            loc=loc,
            ip=ip,
        )
        return pair_values[0], pair_values[1]

    @cutlass.dsl_user_op
    def _copy_hmma_float2_tile(
        source: cute.Tensor,
        destination: cute.Tensor,
        *,
        loc: Any = None,
        ip: Any = None,
    ) -> None:
        """Load a complete HMMA-A tile with aligned FP32x2 copies."""
        # The m16n8k16 A layout owns adjacent values within each K-block slice;
        # flattening across K blocks does not preserve that adjacency.
        num_k_blocks = cute.size(destination, mode=[2])
        for k_block in range(num_k_blocks):
            a_coord = (None, None, k_block)
            source_slice = source[a_coord]
            destination_slice = destination[a_coord]
            for pair_idx in range(cute.size(destination_slice) // 2):
                value_idx0 = pair_idx * 2
                coord0 = cute.idx2crd(
                    value_idx0,
                    destination_slice.shape,
                    loc=loc,
                    ip=ip,
                )
                coord1 = cute.idx2crd(
                    value_idx0 + 1,
                    destination_slice.shape,
                    loc=loc,
                    ip=ip,
                )
                value0, value1 = _load_hmma_float2_pair(
                    source_slice,
                    coord0,
                    loc=loc,
                    ip=ip,
                )
                destination_slice[coord0] = value0
                destination_slice[coord1] = value1

    @cutlass.dsl_user_op
    def _add_hmma_float2_tile(
        source: cute.Tensor,
        destination: cute.Tensor,
        *,
        loc: Any = None,
        ip: Any = None,
    ) -> None:
        """Accumulate a complete HMMA-A tile with aligned FP32x2 copies."""
        num_k_blocks = cute.size(destination, mode=[2])
        for k_block in range(num_k_blocks):
            a_coord = (None, None, k_block)
            source_slice = source[a_coord]
            destination_slice = destination[a_coord]
            for pair_idx in range(cute.size(destination_slice) // 2):
                value_idx0 = pair_idx * 2
                coord0 = cute.idx2crd(
                    value_idx0,
                    destination_slice.shape,
                    loc=loc,
                    ip=ip,
                )
                coord1 = cute.idx2crd(
                    value_idx0 + 1,
                    destination_slice.shape,
                    loc=loc,
                    ip=ip,
                )
                value0, value1 = _load_hmma_float2_pair(
                    source_slice,
                    coord0,
                    loc=loc,
                    ip=ip,
                )
                destination_slice[coord0] += value0
                destination_slice[coord1] += value1

    @cutlass.dsl_user_op
    def _store_hmma_float2_pair(
        source: cute.Tensor,
        destination: cute.Tensor,
        coord0: Any,
        coord1: Any,
        *,
        loc: Any = None,
        ip: Any = None,
    ) -> None:
        """Store one naturally adjacent HMMA-C pair as FP32x2."""
        destination_pointer = destination.iterator + destination.layout(
            coord0,
            loc=loc,
            ip=ip,
        )
        destination_pointer = cute.make_ptr(
            cutlass.Float32,
            destination_pointer.toint(loc=loc, ip=ip),
            destination_pointer.memspace,
            assumed_align=8,
            loc=loc,
            ip=ip,
        )
        pair_layout = cute.make_layout(2, loc=loc, ip=ip)
        pair_values = cute.make_rmem_tensor(
            pair_layout,
            cutlass.Float32,
            loc=loc,
            ip=ip,
        )
        pair_values[0] = source[coord0]
        pair_values[1] = source[coord1]
        copy_atom = cute.make_copy_atom(
            cute.nvgpu.CopyUniversalOp(),
            cutlass.Float32,
            num_bits_per_copy=64,
            loc=loc,
            ip=ip,
        )
        cute.copy(
            copy_atom,
            pair_values,
            cute.make_tensor(destination_pointer, pair_layout),
            loc=loc,
            ip=ip,
        )

    @cutlass.dsl_user_op
    def _store_hmma_float2_fragment(
        source: cute.Tensor,
        destination: cute.Tensor,
        *,
        loc: Any = None,
        ip: Any = None,
    ) -> None:
        """Store Ampere HMMA accumulator pairs as aligned FP32x2 values."""
        # m16n8k16 C registers d0/d1 and d2/d3 own adjacent N columns.
        # The tiled-MMA value layout repeats those atoms without splitting a pair.
        for pair_idx in range(cute.size(source) // 2):
            value_idx0 = pair_idx * 2
            coord0 = cute.idx2crd(value_idx0, source.shape, loc=loc, ip=ip)
            coord1 = cute.idx2crd(value_idx0 + 1, source.shape, loc=loc, ip=ip)
            _store_hmma_float2_pair(
                source,
                destination,
                coord0,
                coord1,
                loc=loc,
                ip=ip,
            )

    class _Sm80Conv1M0Gemm:
        """One persistent raw-m0 forward or matched dX operation."""

        def __init__(
            self,
            *,
            spec: UMASpec = UMA_S,
            direction: _Direction,
            predicated_rows: bool,
            route_count: int = 1,
            uses_row_descriptors: bool = False,
            max_active_ctas: int,
            cta_cap_per_sm: int,
        ) -> None:
            if direction not in ("forward", "dx"):
                raise ValueError("direction must be 'forward' or 'dx'")
            shape = _mode_shape(spec, "m0")
            self.spec_key = spec.key
            self.direction = direction
            self.predicated_rows = predicated_rows
            self.route_count = route_count
            self.uses_row_descriptors = uses_row_descriptors
            self.route_weight_blocks = spec.conv1_packed_weight_blocks
            self.weight_begin = shape.weight_begin
            self.max_active_ctas = max_active_ctas
            self.cta_cap_per_sm = cta_cap_per_sm
            self.source_width = shape.input_width if direction == "forward" else shape.output_width
            self.output_width = shape.output_width if direction == "forward" else shape.input_width
            self.destination_blocks = (
                shape.output_blocks if direction == "forward" else shape.input_blocks
            )
            self.reduction_blocks = (
                shape.input_blocks if direction == "forward" else shape.output_blocks
            )
            self.canonical_input_blocks = shape.input_blocks
            self.has_bias = direction == "forward"
            self.uses_pair_scratch = False
            self.stages = _STAGES
            self.cta_tiler = (_TILE_M, _TILE_N, _BLOCK_K)
            self.k_tile_count = _PATH_WIDTH // _BLOCK_K

        def _make_smem_layout_b(self) -> tuple[cute.Layout, cute.Swizzle]:
            return make_bf16_smem_layout_b(_TILE_N, _BLOCK_K, self.stages)

        def _make_gmem_tiled_copy_b(self) -> cute.TiledCopy:
            """Assign aligned 16-byte B copies across all CTA threads."""
            copy_bits = 128
            copy_elements = copy_bits // cutlass.BFloat16.width
            k_vectors = _BLOCK_K // copy_elements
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
            """Lay out FP32 accumulators for coalesced 16-byte global stores."""
            outer = cute.make_layout(
                (8, _TILE_N),
                stride=(_TILE_N, 1),
            )
            atom = cute.make_composed_layout(
                cute.make_swizzle(3, 3, 4),
                0,
                outer,
            )
            return cute.tile_to_shape(atom, (_TILE_M, _TILE_N), (0, 1))

        def _make_gmem_tiled_copy_c(self) -> cute.TiledCopy:
            copy_bits = 128
            copy_elements = copy_bits // cutlass.Float32.width
            n_vectors = _TILE_N // copy_elements
            copy_atom = cute.make_copy_atom(
                cute.nvgpu.CopyUniversalOp(),
                cutlass.Float32,
                num_bits_per_copy=copy_bits,
            )
            thread_layout = cute.make_layout(
                (_THREADS // n_vectors, n_vectors),
                stride=(n_vectors, 1),
            )
            value_layout = cute.make_layout((1, copy_elements))
            return cute.make_tiled_copy_tv(
                copy_atom,
                thread_layout,
                value_layout,
            )

        @cute.jit
        def _store_direct_output_tile(
            self,
            mOutput: cute.Tensor,
            tiled_mma: cute.TiledMma,
            accumulators: cute.Tensor,
            row_tile: cutlass.Int32,
            output_block: cutlass.Int32,
            row_bound: cutlass.Int32,
        ) -> None:
            """Store one dX tile directly in native HMMA-C ownership."""
            tidx, _, _ = cute.arch.thread_idx()
            thr_mma = tiled_mma.get_slice(tidx)
            output_offset = output_block * _PATH_WIDTH
            output_view = cute.make_tensor(
                mOutput.iterator + cute.assume(output_offset, divby=4),
                cute.make_layout(
                    (mOutput.shape[0], _TILE_N, 1),
                    stride=(self.output_width, 1, 0),
                ),
            )
            output_tile = cute.local_tile(
                output_view,
                self.cta_tiler,
                (row_tile, 0, None, 0),
                proj=(1, 1, None),
            )
            tCgOutput = thr_mma.partition_C(output_tile)

            if cutlass.const_expr(self.predicated_rows):
                tile_row_begin = row_tile * _TILE_M
                if tile_row_begin + _TILE_M <= row_bound:
                    _store_hmma_float2_fragment(accumulators, tCgOutput)
                elif tile_row_begin < row_bound:
                    output_coords = cute.make_identity_tensor(output_view.shape)
                    output_coord_tile = cute.local_tile(
                        output_coords,
                        self.cta_tiler,
                        (row_tile, 0, None, 0),
                        proj=(1, 1, None),
                    )
                    tCpOutput = thr_mma.partition_C(output_coord_tile)
                    # A natural pair shares one row, so one predicate keeps
                    # the 64-bit store for the only partial CTA.
                    for pair_idx in cutlass.range_constexpr(cute.size(accumulators) // 2):
                        value_idx0 = pair_idx * 2
                        coord0 = cute.idx2crd(
                            value_idx0,
                            accumulators.shape,
                        )
                        coord1 = cute.idx2crd(
                            value_idx0 + 1,
                            accumulators.shape,
                        )
                        if tCpOutput[coord0][0] < row_bound:
                            _store_hmma_float2_pair(
                                accumulators,
                                tCgOutput,
                                coord0,
                                coord1,
                            )
            elif cutlass.const_expr(self.uses_row_descriptors):
                if row_bound > 0:
                    _store_hmma_float2_fragment(accumulators, tCgOutput)
            else:
                _store_hmma_float2_fragment(accumulators, tCgOutput)

        def _scheduler(
            self,
            row_tiles: cutlass.Int32,
        ) -> tuple[cutlass_utils.PersistentTileSchedulerParams, tuple[Any, ...]]:
            params = cutlass_utils.PersistentTileSchedulerParams(
                (self.destination_blocks, row_tiles, 1),
                (1, 1, 1),
            )
            # A coprime visitor stride distributes the five forward or six dX
            # destinations evenly across persistent CTAs.
            grid_cap = self.max_active_ctas
            while math.gcd(grid_cap, self.destination_blocks) != 1:
                grid_cap -= 1
            grid = cutlass_utils.StaticPersistentTileScheduler.get_grid_shape(
                params,
                grid_cap,
            )
            return params, grid

        @cute.jit
        def __call__(
            self,
            mSource: cute.Tensor,
            mB0: cute.Tensor,
            mB1: cute.Tensor,
            mB2: cute.Tensor,
            mBiasOrOutput: cute.Tensor,
            mOutput: cute.Tensor,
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
            tiled_copy_s2r_b = cute.make_tiled_copy_B(ldmatrix_atom, tiled_mma)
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

            @cute.struct
            class SharedStorageBWithScratch:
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

            if cutlass.const_expr(self.uses_pair_scratch):
                self.shared_storage_b = SharedStorageBWithScratch
            else:
                self.shared_storage_b = SharedStorageB
            self.shared_storage_c = SharedStorageC
            # R=1 retains the original implicit contiguous schedule.
            if cutlass.const_expr(self.uses_row_descriptors):
                row_tiles = mRowTiles.shape[0]
            else:
                row_tiles = cute.ceil_div(mSource.shape[0], _TILE_M)
            scheduler_params, grid = self._scheduler(row_tiles)
            self.kernel(
                mSource,
                mB0,
                mB1,
                mB2,
                mBiasOrOutput,
                mOutput,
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

        @cute.kernel
        def kernel(
            self,
            mSource: cute.Tensor,
            mB0: cute.Tensor,
            mB1: cute.Tensor,
            mB2: cute.Tensor,
            mBiasOrOutput: cute.Tensor,
            mOutput: cute.Tensor,
            mRowTiles: cute.Tensor,
            tiled_mma: cute.TiledMma,
            tiled_copy_b: cute.TiledCopy,
            tiled_copy_c: cute.TiledCopy,
            tiled_copy_s2r_b: cute.TiledCopy,
            b_layout: cute.Layout,
            b_swizzle: cute.Swizzle,
            c_layout: cute.ComposedLayout,
            _scratch_pair_layout: cute.Layout,
            scheduler_params: cutlass_utils.PersistentTileSchedulerParams,
        ) -> None:
            tidx, _, _ = cute.arch.thread_idx()
            allocator = cutlass.memory.SmemAllocator()
            # Forward reorders output only after cp.async drains; dX stores
            # directly. The B storage and optional C view therefore safely
            # share this dynamic allocation.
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

            source_template = cute.make_tensor(
                mSource.iterator,
                cute.make_layout(
                    (mSource.shape[0], _PATH_WIDTH, 1),
                    stride=(self.source_width, 1, 0),
                ),
            )
            source_template_tile = cute.local_tile(
                source_template,
                self.cta_tiler,
                (0, 0, None, 0),
                proj=(1, None, 1),
            )
            tAgSource_template = thr_mma.partition_A(source_template_tile)
            first_source_tile = tAgSource_template[(None, None, None, 0)]
            tArA0 = tiled_mma.make_fragment_A(first_source_tile)
            tArA1 = tiled_mma.make_fragment_A(first_source_tile)
            tArA2 = tiled_mma.make_fragment_A(first_source_tile)
            tArA_raw = cute.make_rmem_tensor_like(tArA0, cutlass.Float32)
            num_k_blocks = cute.size(tArA0, mode=[2])

            output_template = cute.make_tensor(
                mOutput.iterator,
                cute.make_layout(
                    (mOutput.shape[0], _TILE_N, 1),
                    stride=(self.output_width, 1, 0),
                ),
            )
            output_template_tile = cute.local_tile(
                output_template,
                self.cta_tiler,
                (0, 0, None, 0),
                proj=(1, 1, None),
            )
            tCgTemplate = thr_mma.partition_C(output_template_tile)
            accumulators = tiled_mma.make_fragment_C(tCgTemplate)

            tile_scheduler = cutlass_utils.StaticPersistentTileScheduler.create(
                scheduler_params,
                cute.arch.block_idx(),
                cute.arch.grid_dim(),
            )
            work_tile = tile_scheduler.initial_work_tile_info()
            row_tiles = cute.ceil_div(mSource.shape[0], _TILE_M)
            prefetch_count = min(self.stages - 1, self.k_tile_count)

            while work_tile.is_valid_tile:
                destination_block = work_tile.tile_idx[0]
                row_tile = work_tile.tile_idx[1]
                if cutlass.const_expr(self.uses_row_descriptors):
                    row_begin = cute.arch.make_warp_uniform(mRowTiles[(row_tile, 0)])
                    valid_rows = cute.arch.make_warp_uniform(mRowTiles[(row_tile, 1)])
                    route = cute.arch.make_warp_uniform(mRowTiles[(row_tile, 2)])
                    local_rows = valid_rows
                    if local_rows == 0:
                        local_rows = cutlass.Int32(1)
                    source_base = cute.assume(row_begin * self.source_width, divby=4)
                    output_base = cute.assume(row_begin * self.output_width, divby=4)
                    source = cute.make_tensor(
                        mSource.iterator + source_base,
                        cute.make_layout(
                            (local_rows, self.source_width, 1),
                            stride=(self.source_width, 1, 0),
                        ),
                    )
                    output = cute.make_tensor(
                        mOutput.iterator + output_base,
                        cute.make_layout(
                            (local_rows, self.output_width, 1),
                            stride=(self.output_width, 1, 0),
                        ),
                    )
                    task_row_tile = cutlass.Int32(0)
                    task_row_tiles = cutlass.Int32(1)
                else:
                    source = mSource
                    output = mOutput
                    task_row_tile = row_tile
                    task_row_tiles = row_tiles
                output_offset = destination_block * _PATH_WIDTH
                aligned_output_offset = cute.assume(output_offset, divby=4)
                output_view = cute.make_tensor(
                    output.iterator + aligned_output_offset,
                    cute.make_layout(
                        (output.shape[0], _TILE_N, 1),
                        stride=(self.output_width, 1, 0),
                    ),
                )
                output_coord = (task_row_tile, 0, None, 0)
                gOutput = cute.local_tile(
                    output_view,
                    self.cta_tiler,
                    output_coord,
                    proj=(1, 1, None),
                )

                if cutlass.const_expr(self.predicated_rows or self.has_bias):
                    output_coords = cute.make_identity_tensor(output_view.shape)
                    gOutput_coords = cute.local_tile(
                        output_coords,
                        self.cta_tiler,
                        output_coord,
                        proj=(1, 1, None),
                    )
                    tCpOutput = thr_mma.partition_C(gOutput_coords)

                    if cutlass.const_expr(self.uses_row_descriptors):
                        source_coords = cute.make_identity_tensor((local_rows, _PATH_WIDTH, 1))
                    else:
                        source_coords = cute.make_identity_tensor(source_template.shape)
                    gSource_coords = cute.local_tile(
                        source_coords,
                        self.cta_tiler,
                        (task_row_tile, 0, None, 0),
                        proj=(1, None, 1),
                    )
                    tApSource = thr_mma.partition_A(gSource_coords)

                accumulators.fill(0.0)
                if cutlass.const_expr(self.uses_row_descriptors):
                    active_reduction_blocks = cutlass.Int32(self.reduction_blocks)
                    if valid_rows == 0:
                        # Sentinel records participate in the persistent
                        # visitor but issue neither cp.async nor HMMA work.
                        active_reduction_blocks = cutlass.Int32(0)
                else:
                    active_reduction_blocks = self.reduction_blocks
                # Keep one path body resident while preserving serial reduction order.
                for reduction_block in cutlass.range(
                    active_reduction_blocks,
                    unroll=1,
                ):
                    source_offset = reduction_block * _PATH_WIDTH
                    aligned_source_offset = cute.assume(source_offset, divby=4)
                    source_view = cute.make_tensor(
                        source.iterator + aligned_source_offset,
                        cute.make_layout(
                            (source.shape[0], _PATH_WIDTH, 1),
                            stride=(self.source_width, 1, 0),
                        ),
                    )
                    gSource = cute.local_tile(
                        source_view,
                        self.cta_tiler,
                        (task_row_tile, 0, None, 0),
                        proj=(1, None, 1),
                    )
                    tAgSource = thr_mma.partition_A(gSource)

                    weight_index = reduction_block * self.canonical_input_blocks + destination_block
                    if cutlass.const_expr(self.direction == "forward"):
                        weight_index = (
                            destination_block * self.canonical_input_blocks + reduction_block
                        )
                    if cutlass.const_expr(self.uses_row_descriptors):
                        weight_index += route * self.route_weight_blocks + self.weight_begin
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
                            if task_row_tile == task_row_tiles - 1:
                                tArA_raw.fill(0.0)
                                source_tile = tAgSource[(None, None, None, k_tile)]
                                source_coord_tile = tApSource[(None, None, None, k_tile)]
                                for value_idx in cutlass.range_constexpr(cute.size(tArA_raw)):
                                    fragment_coord = cute.idx2crd(
                                        value_idx,
                                        tArA_raw.shape,
                                    )
                                    global_coord = source_coord_tile[fragment_coord]
                                    if global_coord[0] < source.shape[0]:
                                        tArA_raw[fragment_coord] = source_tile[fragment_coord]
                            else:
                                tArA_raw.store(tAgSource[(None, None, None, k_tile)].load())
                        else:
                            tArA_raw.store(tAgSource[(None, None, None, k_tile)].load())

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
                                (
                                    p00,
                                    p01,
                                    p10,
                                    p11,
                                    p20,
                                    p21,
                                ) = split_fp32_pair(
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
                            # Match production from the least-significant retained
                            # band through the leading product.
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
                if cutlass.const_expr(self.has_bias):
                    for value_idx in cutlass.range_constexpr(cute.size(accumulators)):
                        fragment_coord = cute.idx2crd(
                            value_idx,
                            accumulators.shape,
                        )
                        channel = tCpOutput[fragment_coord][1]
                        accumulators[fragment_coord] += mBiasOrOutput[output_offset + channel]

                if cutlass.const_expr(self.direction == "dx"):
                    row_bound = output.shape[0]
                    if cutlass.const_expr(self.uses_row_descriptors):
                        row_bound = valid_rows
                    self._store_direct_output_tile(
                        output,
                        tiled_mma,
                        accumulators,
                        task_row_tile,
                        destination_block,
                        row_bound,
                    )
                else:
                    cute.autovec_copy(accumulators, tCsC_mma)
                    cute.arch.sync_threads()
                    tCrC_epilogue = cute.make_fragment_like(tCsC_epilogue)
                    cute.autovec_copy(tCsC_epilogue, tCrC_epilogue)
                    tCgC_epilogue = thr_copy_c.partition_D(gOutput)

                    if cutlass.const_expr(self.predicated_rows):
                        output_coords = cute.make_identity_tensor(output_view.shape)
                        gOutput_coords_epilogue = cute.local_tile(
                            output_coords,
                            self.cta_tiler,
                            output_coord,
                            proj=(1, 1, None),
                        )
                        tCcC_epilogue = thr_copy_c.partition_S(gOutput_coords_epilogue)
                        tPOutput_epilogue = cute.make_rmem_tensor(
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
                        for rest_v in range(tPOutput_epilogue.shape[0]):
                            for m_idx in range(tPOutput_epilogue.shape[1]):
                                if cutlass.const_expr(self.uses_row_descriptors):
                                    tPOutput_epilogue[rest_v, m_idx, 0] = cute.elem_less(
                                        tCcC_epilogue[(0, rest_v), m_idx, 0][0],
                                        valid_rows,
                                    )
                                else:
                                    tPOutput_epilogue[rest_v, m_idx, 0] = cute.elem_less(
                                        tCcC_epilogue[(0, rest_v), m_idx, 0][0],
                                        output.shape[0],
                                    )
                        for _rest_v in range(tPOutput_epilogue.shape[0]):
                            for n_idx in range(tPOutput_epilogue.shape[2]):
                                cute.copy(
                                    tiled_copy_c,
                                    tCrC_epilogue[None, None, n_idx],
                                    tCgC_epilogue[None, None, n_idx],
                                    pred=tPOutput_epilogue[None, None, n_idx],
                                )
                    else:
                        if cutlass.const_expr(self.uses_row_descriptors):
                            # Sentinels alias row zero but must not store.
                            if valid_rows > 0:
                                cute.copy(tiled_copy_c, tCrC_epilogue, tCgC_epilogue)
                        else:
                            cute.copy(tiled_copy_c, tCrC_epilogue, tCgC_epilogue)

                    # Forward still reads the shared reorder before B reuses it.
                    cute.arch.sync_threads()
                tile_scheduler.advance_to_next_work()
                work_tile = tile_scheduler.get_current_work()

    class _Sm80Conv1ComplexGemm(_Sm80Conv1M0Gemm):
        """Gaussian three-multiply for raw complex-m1/m2 forward or dX."""

        def __init__(
            self,
            *,
            spec: UMASpec = UMA_S,
            mode: _ComplexMode,
            direction: _Direction,
            predicated_rows: bool,
            route_count: int = 1,
            uses_row_descriptors: bool = False,
            max_active_ctas: int,
            cta_cap_per_sm: int,
        ) -> None:
            if mode not in ("m1", "m2"):
                raise ValueError("complex mode must be 'm1' or 'm2'")
            if direction not in ("forward", "dx"):
                raise ValueError("direction must be 'forward' or 'dx'")
            shape = _mode_shape(spec, mode)
            self.spec_key = spec.key
            self.mode = mode
            self.direction = direction
            self.predicated_rows = predicated_rows
            self.route_count = route_count
            self.uses_row_descriptors = uses_row_descriptors
            self.route_weight_blocks = spec.conv1_packed_weight_blocks
            self.weight_begin = shape.weight_begin
            self.max_active_ctas = max_active_ctas
            self.cta_cap_per_sm = cta_cap_per_sm
            input_width = shape.input_width
            output_width = shape.output_width
            complex_input_blocks = shape.input_blocks
            complex_output_blocks = shape.output_blocks
            self.term_weight_blocks = shape.term_weight_blocks
            self.source_width = input_width if direction == "forward" else output_width
            self.output_width = output_width if direction == "forward" else input_width
            self.destination_blocks = (
                complex_output_blocks if direction == "forward" else complex_input_blocks
            )
            self.reduction_blocks = (
                complex_input_blocks if direction == "forward" else complex_output_blocks
            )
            self.has_bias = False
            self.uses_pair_scratch = True
            self.stages = _PAIR_SCRATCH_STAGES
            self.cta_tiler = (_TILE_M, _TILE_N, _BLOCK_K)
            self.k_tile_count = _PATH_WIDTH // _BLOCK_K

        @cute.jit
        def _store_output_tile(
            self,
            mOutput: cute.Tensor,
            tiled_copy_c: cute.TiledCopy,
            thr_copy_c: cute.ThrCopy,
            accumulators: cute.Tensor,
            tCsC_mma: cute.Tensor,
            tCsC_epilogue: cute.Tensor,
            row_tile: cutlass.Int32,
            output_block: cutlass.Int32,
        ) -> None:
            """Reorder one accumulator tile and store it with tail guards."""
            output_offset = output_block * _PATH_WIDTH
            aligned_output_offset = cute.assume(output_offset, divby=4)
            output_view = cute.make_tensor(
                mOutput.iterator + aligned_output_offset,
                cute.make_layout(
                    (mOutput.shape[0], _TILE_N, 1),
                    stride=(self.output_width, 1, 0),
                ),
            )
            output_coord = (row_tile, 0, None, 0)
            gOutput = cute.local_tile(
                output_view,
                self.cta_tiler,
                output_coord,
                proj=(1, 1, None),
            )

            cute.autovec_copy(accumulators, tCsC_mma)
            cute.arch.sync_threads()
            tCrC_epilogue = cute.make_fragment_like(tCsC_epilogue)
            cute.autovec_copy(tCsC_epilogue, tCrC_epilogue)
            tCgC_epilogue = thr_copy_c.partition_D(gOutput)

            if cutlass.const_expr(self.predicated_rows):
                output_coords = cute.make_identity_tensor(output_view.shape)
                gOutput_coords = cute.local_tile(
                    output_coords,
                    self.cta_tiler,
                    output_coord,
                    proj=(1, 1, None),
                )
                tCcC_epilogue = thr_copy_c.partition_S(gOutput_coords)
                tPOutput_epilogue = cute.make_rmem_tensor(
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
                for rest_v in range(tPOutput_epilogue.shape[0]):
                    for m_idx in range(tPOutput_epilogue.shape[1]):
                        tPOutput_epilogue[rest_v, m_idx, 0] = cute.elem_less(
                            tCcC_epilogue[(0, rest_v), m_idx, 0][0],
                            mOutput.shape[0],
                        )
                for _rest_v in range(tPOutput_epilogue.shape[0]):
                    for n_idx in range(tPOutput_epilogue.shape[2]):
                        cute.copy(
                            tiled_copy_c,
                            tCrC_epilogue[None, None, n_idx],
                            tCgC_epilogue[None, None, n_idx],
                            pred=tPOutput_epilogue[None, None, n_idx],
                        )
            else:
                cute.copy(tiled_copy_c, tCrC_epilogue, tCgC_epilogue)

            # The next Gaussian term reuses the B/C shared-memory union.
            cute.arch.sync_threads()

        @cute.kernel
        def kernel(
            self,
            mSource: cute.Tensor,
            mB0: cute.Tensor,
            mB1: cute.Tensor,
            mB2: cute.Tensor,
            mUnused: cute.Tensor,
            mOutput: cute.Tensor,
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
            tidx, _, _ = cute.arch.thread_idx()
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

            source_template = cute.make_tensor(
                mSource.iterator,
                cute.make_layout(
                    (mSource.shape[0], _PATH_WIDTH, 1),
                    stride=(self.source_width, 1, 0),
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
                    stride=(self.output_width, 1, 0),
                ),
            )
            output_template_tile = cute.local_tile(
                output_template,
                self.cta_tiler,
                (0, 0, None, 0),
                proj=(1, 1, None),
            )
            accumulators = tiled_mma.make_fragment_C(thr_mma.partition_C(output_template_tile))

            tile_scheduler = cutlass_utils.StaticPersistentTileScheduler.create(
                scheduler_params,
                cute.arch.block_idx(),
                cute.arch.grid_dim(),
            )
            work_tile = tile_scheduler.initial_work_tile_info()
            row_tiles = cute.ceil_div(mSource.shape[0], _TILE_M)
            prefetch_count = min(self.stages - 1, self.k_tile_count)

            while work_tile.is_valid_tile:
                destination_block = work_tile.tile_idx[0]
                row_tile = work_tile.tile_idx[1]

                if cutlass.const_expr(self.uses_row_descriptors):
                    row_begin = cute.arch.make_warp_uniform(mRowTiles[(row_tile, 0)])
                    valid_rows = cute.arch.make_warp_uniform(mRowTiles[(row_tile, 1)])
                    route = cute.arch.make_warp_uniform(mRowTiles[(row_tile, 2)])
                    local_rows = valid_rows
                    if local_rows == 0:
                        local_rows = cutlass.Int32(1)
                    source_base = cute.assume(row_begin * self.source_width, divby=4)
                    output_base = cute.assume(row_begin * self.output_width, divby=4)
                    source = cute.make_tensor(
                        mSource.iterator + source_base,
                        cute.make_layout(
                            (local_rows, self.source_width, 1),
                            stride=(self.source_width, 1, 0),
                        ),
                    )
                    output = cute.make_tensor(
                        mOutput.iterator + output_base,
                        cute.make_layout(
                            (local_rows, self.output_width, 1),
                            stride=(self.output_width, 1, 0),
                        ),
                    )
                    task_row_tile = cutlass.Int32(0)
                    task_row_tiles = cutlass.Int32(1)
                else:
                    source = mSource
                    output = mOutput
                    task_row_tile = row_tile
                    task_row_tiles = row_tiles

                if cutlass.const_expr(self.uses_row_descriptors):
                    source_coords = cute.make_identity_tensor((local_rows, _PATH_WIDTH, 1))
                else:
                    source_coords = cute.make_identity_tensor(source_template.shape)
                gSource_coords = cute.local_tile(
                    source_coords,
                    self.cta_tiler,
                    (task_row_tile, 0, None, 0),
                    proj=(1, None, 1),
                )
                tApSource = thr_mma.partition_A(gSource_coords)

                # Production 3M order: common, subtractive term, additive term.
                if cutlass.const_expr(self.uses_row_descriptors):
                    gaussian_terms = cutlass.Int32(3)
                    if valid_rows == 0:
                        # The whole Gaussian task, including its epilogue, is
                        # dead for fixed-capacity sentinel records.
                        gaussian_terms = cutlass.Int32(0)
                else:
                    gaussian_terms = 3
                for gaussian_term in cutlass.range(gaussian_terms, unroll=1):
                    accumulators.fill(0.0)
                    for reduction_block in cutlass.range_constexpr(self.reduction_blocks):
                        real_offset = reduction_block * _PATH_WIDTH
                        imag_offset = (self.reduction_blocks + reduction_block) * _PATH_WIDTH
                        source_layout = cute.make_layout(
                            (source.shape[0], _PATH_WIDTH, 1),
                            stride=(self.source_width, 1, 0),
                        )
                        real_view = cute.make_tensor(
                            source.iterator + real_offset,
                            source_layout,
                        )
                        imag_view = cute.make_tensor(
                            source.iterator + imag_offset,
                            source_layout,
                        )
                        real_tile = cute.local_tile(
                            real_view,
                            self.cta_tiler,
                            (task_row_tile, 0, None, 0),
                            proj=(1, None, 1),
                        )
                        imag_tile = cute.local_tile(
                            imag_view,
                            self.cta_tiler,
                            (task_row_tile, 0, None, 0),
                            proj=(1, None, 1),
                        )
                        tAgReal = thr_mma.partition_A(real_tile)
                        tAgImag = thr_mma.partition_A(imag_tile)

                        weight_index = (
                            gaussian_term * self.term_weight_blocks
                            + reduction_block * self.destination_blocks
                            + destination_block
                        )
                        if cutlass.const_expr(self.direction == "forward"):
                            weight_index = (
                                gaussian_term * self.term_weight_blocks
                                + destination_block * self.reduction_blocks
                                + reduction_block
                            )
                        if cutlass.const_expr(self.uses_row_descriptors):
                            weight_index += route * self.route_weight_blocks + self.weight_begin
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
                            use_imag = gaussian_term == 1
                            if cutlass.const_expr(self.direction == "dx"):
                                use_imag = gaussian_term == 2

                            if cutlass.const_expr(self.predicated_rows):
                                if task_row_tile == task_row_tiles - 1:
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
                                        if global_coord[0] < source.shape[0]:
                                            value = real_source_tile[fragment_coord]
                                            if use_imag:
                                                value = imag_source_tile[fragment_coord]
                                            elif gaussian_term == 0:
                                                value += imag_source_tile[fragment_coord]
                                            tArA_raw[fragment_coord] = value
                                else:
                                    if use_imag:
                                        tArA_raw.store(tAgImag[(None, None, None, k_tile)].load())
                                    else:
                                        tArA_raw.store(tAgReal[(None, None, None, k_tile)].load())
                                        if gaussian_term == 0:
                                            for value_idx in cutlass.range_constexpr(
                                                cute.size(tArA_raw)
                                            ):
                                                fragment_coord = cute.idx2crd(
                                                    value_idx,
                                                    tArA_raw.shape,
                                                )
                                                tArA_raw[fragment_coord] += tAgImag[
                                                    (None, None, None, k_tile)
                                                ][fragment_coord]
                            else:
                                if use_imag:
                                    tArA_raw.store(tAgImag[(None, None, None, k_tile)].load())
                                else:
                                    tArA_raw.store(tAgReal[(None, None, None, k_tile)].load())
                                    if gaussian_term == 0:
                                        for value_idx in cutlass.range_constexpr(
                                            cute.size(tArA_raw)
                                        ):
                                            fragment_coord = cute.idx2crd(
                                                value_idx,
                                                tArA_raw.shape,
                                            )
                                            tArA_raw[fragment_coord] += tAgImag[
                                                (None, None, None, k_tile)
                                            ][fragment_coord]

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
                                    (
                                        p00,
                                        p01,
                                        p10,
                                        p11,
                                        p20,
                                        p21,
                                    ) = split_fp32_pair(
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
                                # Preserve production BF16x6 summation order.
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
                    if gaussian_term == 0:
                        # Keep the Gaussian common term lane-private until
                        # both real and imaginary results consume it.
                        for value_idx in cutlass.range_constexpr(cute.size(accumulators)):
                            fragment_coord = cute.idx2crd(
                                value_idx,
                                accumulators.shape,
                            )
                            pair_idx = value_idx // 2
                            pair_lane = value_idx % 2
                            sScratchPairs[tidx, pair_idx, pair_lane] = accumulators[fragment_coord]
                        # Force the common fragment into shared memory before
                        # the next Gaussian term starts a new HMMA live range.
                        cute.arch.sync_threads()
                    else:
                        for value_idx in cutlass.range_constexpr(cute.size(accumulators)):
                            fragment_coord = cute.idx2crd(
                                value_idx,
                                accumulators.shape,
                            )
                            pair_idx = value_idx // 2
                            pair_lane = value_idx % 2
                            value = sScratchPairs[tidx, pair_idx, pair_lane]
                            if gaussian_term == 1:
                                value -= accumulators[fragment_coord]
                            else:
                                value += accumulators[fragment_coord]
                            accumulators[fragment_coord] = value

                        target_block = destination_block
                        if cutlass.const_expr(self.direction == "forward"):
                            if gaussian_term == 2:
                                target_block += self.destination_blocks
                        elif gaussian_term == 1:
                            target_block += self.destination_blocks
                        if cutlass.const_expr(self.direction == "dx"):
                            row_bound = output.shape[0]
                            if cutlass.const_expr(self.uses_row_descriptors):
                                row_bound = valid_rows
                            self._store_direct_output_tile(
                                output,
                                tiled_mma,
                                accumulators,
                                task_row_tile,
                                target_block,
                                row_bound,
                            )
                        else:
                            self._store_output_tile(
                                output,
                                tiled_copy_c,
                                thr_copy_c,
                                accumulators,
                                tCsC_mma,
                                tCsC_epilogue,
                                task_row_tile,
                                target_block,
                            )

                tile_scheduler.advance_to_next_work()
                work_tile = tile_scheduler.get_current_work()


def _unavailable_reason(device: torch.device) -> str | None:
    if not CUTE_AVAILABLE:
        return "CuTe DSL is unavailable"
    if _IMPORT_ERROR is not None:
        return f"CuTe DSL import failed: {type(_IMPORT_ERROR).__name__}: {_IMPORT_ERROR}"
    if not torch.cuda.is_available():
        return "PyTorch reports that CUDA is unavailable"
    try:
        capability = torch.cuda.get_device_capability(device)
    except Exception as exc:  # pragma: no cover - runtime dependent
        return f"CUDA capability query failed: {type(exc).__name__}: {exc}"
    if capability != _SM80_CAPABILITY:
        major, minor = capability
        return f"the Conv1 SM80 kernels require sm80, found sm_{major}{minor}"
    return None


def _device_index(device: torch.device) -> int:
    index = device.index
    if index is None:
        index = torch.cuda.current_device()
    return index


def _empty_row_tiles(device: torch.device) -> torch.Tensor:
    """Return the cached compile-time-dead descriptor for the R=1 ABI."""
    index = _device_index(device)
    with _LOCK:
        cached = _EMPTY_ROW_TILES_CACHE.get(index)
        if cached is None:
            cached = torch.empty((0, 4), dtype=torch.int32, device=device)
            _EMPTY_ROW_TILES_CACHE[index] = cached
        return cached


def _sm_count(device: torch.device) -> int:
    index = _device_index(device)
    with _LOCK:
        cached = _SM_COUNT_CACHE.get(index)
        if cached is not None:
            return cached
        result = int(torch.cuda.get_device_properties(index).multi_processor_count)
        if result <= 0:
            raise RuntimeError("CUDA reported no active SM80 multiprocessors")
        _SM_COUNT_CACHE[index] = result
        return result


def _validate_alignment(tensor: torch.Tensor, *, name: str) -> None:
    if tensor.data_ptr() % _ALIGNMENT:
        raise ValueError(f"{name} storage must be {_ALIGNMENT}-byte aligned")


def _validate_matrix(
    tensor: torch.Tensor,
    *,
    name: str,
    rows: int | None,
    width: int,
    device: torch.device | None,
) -> tuple[int, torch.device]:
    _validate_tensor(tensor, name=name, dtype=torch.float32, ndim=2)
    _validate_alignment(tensor, name=name)
    if tensor.requires_grad:
        raise ValueError(f"{name} must be detached from autograd")
    observed_rows, observed_width = (int(value) for value in tensor.shape)
    if observed_rows <= 0:
        raise ValueError(f"{name} must contain at least one row")
    if observed_width != width:
        raise ValueError(f"{name} must have shape [rows, {width}]")
    if rows is not None and observed_rows != rows:
        raise ValueError("source and output must have the same row count")
    if device is not None and tensor.device != device:
        raise ValueError("all Conv1 raw tensors must share a CUDA device")
    return observed_rows, tensor.device


def _validate_weights(
    weight_big_gnk: torch.Tensor,
    weight_small_gnk: torch.Tensor,
    *,
    device: torch.device,
    spec: UMASpec = UMA_S,
    route_count: int = 1,
) -> None:
    _validate_spec(spec)
    for name, tensor in (
        ("weight_big_gnk", weight_big_gnk),
        ("weight_small_gnk", weight_small_gnk),
    ):
        _validate_tensor(tensor, name=name, dtype=torch.bfloat16, ndim=3)
        _validate_alignment(tensor, name=name)
        if tensor.requires_grad:
            raise ValueError("BF16x6 packed weights must be frozen")
        if tensor.device != device:
            raise ValueError("weights and Conv1 raw tensors must share a device")
    if isinstance(route_count, bool) or not isinstance(route_count, int):
        raise TypeError("route_count must be an integer")
    if route_count <= 0:
        raise ValueError("route_count must be positive")
    packed_blocks = route_count * spec.conv1_packed_weight_blocks
    expected_big = (packed_blocks, _PATH_WIDTH, _PATH_WIDTH)
    expected_small = (
        2 * packed_blocks,
        _PATH_WIDTH,
        _PATH_WIDTH,
    )
    if tuple(weight_big_gnk.shape) != expected_big:
        raise ValueError(f"weight_big_gnk must have shape {expected_big}")
    if tuple(weight_small_gnk.shape) != expected_small:
        raise ValueError(f"weight_small_gnk must have shape {expected_small}")


def _weight_views(
    weight_big_gnk: torch.Tensor,
    weight_small_gnk: torch.Tensor,
    *,
    block_begin: int,
    block_count: int,
    spec: UMASpec = UMA_S,
    route_count: int = 1,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return NKG views of one contiguous production-pack block range."""
    if route_count > 1:
        # Routed Conv1 is stored route-major; dX selects its mode in-kernel.
        block_begin = 0
        block_count = route_count * spec.conv1_packed_weight_blocks
    block_end = block_begin + block_count
    shape = (_PATH_WIDTH, _PATH_WIDTH, block_count)
    stride = (_PATH_WIDTH, 1, _PATH_WIDTH * _PATH_WIDTH)
    p0 = weight_big_gnk[block_begin:block_end]
    p1 = weight_small_gnk[block_begin:block_end]
    plane_blocks = route_count * spec.conv1_packed_weight_blocks
    p2 = weight_small_gnk[plane_blocks + block_begin : plane_blocks + block_end]
    return tuple(plane.as_strided(shape, stride) for plane in (p0, p1, p2))  # type: ignore[return-value]


def _tensor3(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.detach().as_strided(
        (*tensor.shape, 1),
        (*tensor.stride(), 0),
    )


def _compile_key(
    tensors: tuple[torch.Tensor, ...],
    *,
    spec: UMASpec,
    mode: _Mode,
    direction: _Direction,
    route_count: int = 1,
    all_tiles_full: bool = False,
    cta_cap_per_sm: int,
) -> _CompileKey:
    device = tensors[0].device
    index = _device_index(device)
    return _CompileKey(
        device_index=index,
        architecture=torch.cuda.get_device_capability(index),
        spec_key=spec.key,
        mode=mode,
        direction=direction,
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


def _fake_tensor(
    dtype: type[Any],
    shape: tuple[Any, ...],
    strides: tuple[int, ...],
) -> Any:
    return make_fake_tensor(
        dtype,
        shape,
        strides,
        assumed_align=_ALIGNMENT,
    )


def _get_compiled(key: _CompileKey) -> Any:
    if not CUTE_AVAILABLE or _IMPORT_ERROR is not None:
        raise RuntimeError("CuTe DSL is unavailable")
    with _LOCK:
        cached = _CACHE.get(key)
        if cached is not None:
            return cached

        rows = cute.sym_int32()
        spec = get_uma_spec(key.spec_key)
        shape = _mode_shape(spec, key.mode)
        source_width = shape.input_width if key.direction == "forward" else shape.output_width
        output_width = shape.output_width if key.direction == "forward" else shape.input_width
        weight_blocks = (
            key.route_count * spec.conv1_packed_weight_blocks
            if key.uses_row_descriptors
            else shape.weight_blocks
        )
        fake_source = _fake_tensor(
            cutlass.Float32,
            (rows, source_width, 1),
            key.layouts[0],
        )
        fake_weights = tuple(
            _fake_tensor(
                cutlass.BFloat16,
                (_PATH_WIDTH, _PATH_WIDTH, weight_blocks),
                key.layouts[index],
            )
            for index in range(1, 4)
        )
        if key.mode == "m0" and key.direction == "forward":
            fake_bias_or_output = _fake_tensor(
                cutlass.Float32,
                (shape.output_width,),
                key.layouts[4],
            )
        else:
            # dX aliases this compile-time-unused argument with its output.
            fake_bias_or_output = _fake_tensor(
                cutlass.Float32,
                (rows, output_width, 1),
                key.layouts[4],
            )
        fake_output = _fake_tensor(
            cutlass.Float32,
            (rows, output_width, 1),
            key.layouts[5],
        )
        row_tiles = cute.sym_int32()
        fake_row_tiles = _fake_tensor(
            cutlass.Int32,
            (row_tiles, 4),
            key.layouts[6],
        )
        if key.mode == "m0":
            operation = _Sm80Conv1M0Gemm(
                spec=spec,
                direction=key.direction,
                predicated_rows=key.predicated_rows,
                route_count=key.route_count,
                uses_row_descriptors=key.uses_row_descriptors,
                max_active_ctas=key.max_active_ctas,
                cta_cap_per_sm=key.cta_cap_per_sm,
            )
        else:
            operation = _Sm80Conv1ComplexGemm(
                spec=spec,
                mode=key.mode,
                direction=key.direction,
                predicated_rows=key.predicated_rows,
                route_count=key.route_count,
                uses_row_descriptors=key.uses_row_descriptors,
                max_active_ctas=key.max_active_ctas,
                cta_cap_per_sm=key.cta_cap_per_sm,
            )
        compiled = compile_kernel(
            cute.compile,
            operation,
            fake_source,
            *fake_weights,
            fake_bias_or_output,
            fake_output,
            fake_row_tiles,
            stream=make_fake_stream(use_tvm_ffi_env_stream=False),
            options="--enable-tvm-ffi",
        )
        _CACHE[key] = compiled
        return compiled


def _validate_cta_cap(cta_cap_per_sm: int) -> None:
    if isinstance(cta_cap_per_sm, bool) or not isinstance(cta_cap_per_sm, int):
        raise TypeError("cta_cap_per_sm must be an integer")
    if cta_cap_per_sm not in (1, 2):
        raise ValueError("cta_cap_per_sm must be 1 or 2")


def _validate_runtime_options(
    *,
    block_k: int,
    scheduler_policy: SchedulerPolicy,
    cta_cap_per_sm: CTACapPerSM,
    cta_cap_name: str,
) -> None:
    """Reject options that the tuned SM80 implementation cannot honor."""
    if isinstance(block_k, bool) or not isinstance(block_k, int):
        raise TypeError("block_k must be an integer")
    if block_k != _BLOCK_K:
        raise ValueError("SM80 Conv1 requires block_k=32")
    if scheduler_policy != "balanced":
        raise ValueError("SM80 Conv1 requires scheduler_policy='balanced'")
    if isinstance(cta_cap_per_sm, bool) or not isinstance(cta_cap_per_sm, int):
        raise TypeError(f"{cta_cap_name} must be an integer")
    if cta_cap_per_sm not in (1, 2):
        raise ValueError(f"{cta_cap_name} must be 1 or 2")


def _validate_row_matrices(
    tensors: tuple[tuple[str, torch.Tensor, int], ...],
) -> tuple[int, torch.device]:
    rows: int | None = None
    device: torch.device | None = None
    for name, tensor, width in tensors:
        rows, device = _validate_matrix(
            tensor,
            name=name,
            rows=rows,
            width=width,
            device=device,
        )
    assert rows is not None  # noqa: S101 - Nonempty validated tensor tuple establishes rows/device.
    assert device is not None  # noqa: S101 - Nonempty validated tensor tuple establishes rows/device.
    return rows, device


def _require_sm80(device: torch.device) -> None:
    reason = _unavailable_reason(device)
    if reason is not None:
        raise RuntimeError(reason)


def _validate_bias(
    bias: torch.Tensor,
    *,
    device: torch.device,
    spec: UMASpec = UMA_S,
) -> None:
    _validate_tensor(bias, name="bias", dtype=torch.float32, ndim=1)
    _validate_alignment(bias, name="bias")
    width = spec.conv1_raw_output_widths[0]
    if tuple(bias.shape) != (width,):
        raise ValueError(f"bias must have shape [{width}]")
    if bias.requires_grad:
        raise ValueError("bias must be frozen")
    if bias.device != device:
        raise ValueError("bias and Conv1 tensors must share a CUDA device")


def _allocate_contiguous_row_tensors(
    rows: int,
    widths: tuple[int, int, int],
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Create three aligned row matrices from one CUDA allocation."""
    element_counts = tuple(rows * width for width in widths)
    storage = torch.empty(
        (sum(element_counts),),
        dtype=torch.float32,
        device=device,
    )
    first, second, third = storage.split(element_counts)
    return (
        first.view(rows, widths[0]),
        second.view(rows, widths[1]),
        third.view(rows, widths[2]),
    )
