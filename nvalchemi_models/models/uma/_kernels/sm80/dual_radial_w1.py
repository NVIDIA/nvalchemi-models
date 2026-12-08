# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""SM80 CuTe DSL kernels for the matched UMA dual radial W1 operation.

The forward and source-adjoint kernels retain the production BF16x6
decomposition and summation order.  Ampere stages the three BF16 weight planes
with ``cp.async``, loads them with ``ldmatrix``, and issues six HMMA products
against register-generated activation fragments.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass
from typing import Any

import torch

from nvalchemi_models._kernels.fastf32._compilation import compile_kernel
from nvalchemi_models._kernels.fastf32.runtime import (
    _ALIGNMENT,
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
from nvalchemi_models.models.uma._kernels.spec import BF16X6_PATH_WIDTH, UMA_S, UMASpec

_TILE_M = 64
_TILE_N = 128
_BLOCK_K = 32
_STAGES = 3
_THREADS = 128
_PATH_WIDTH = BF16X6_PATH_WIDTH
_FULL_K_TILES = _PATH_WIDTH // _BLOCK_K


@dataclass(frozen=True, slots=True)
class _DualRadialW1Geometry:
    """Compile-time widths and block counts for one immutable UMA spec."""

    input_width: int
    edge_width: int
    message_width: int
    output_width: int
    input_blocks: int
    output_blocks: int
    packed_weight_blocks: int
    input_tail: int
    input_k_tiles: tuple[int, ...]

    @property
    def full_input_blocks(self) -> int:
        return self.input_blocks - int(bool(self.input_tail))

    @property
    def backward_launches(self) -> int:
        return 1 + int(bool(self.input_tail))


def _geometry_from_spec(spec: UMASpec) -> _DualRadialW1Geometry:
    """Validate and lower model geometry to the SM80 block contract."""
    if not isinstance(spec, UMASpec):
        raise TypeError("spec must be a UMASpec")

    input_width = spec.dual_radial_w1_input_width
    edge_width = spec.dual_radial_w1_edge_width
    message_width = spec.dual_radial_w1_message_width
    output_width = spec.dual_radial_w1_output_width
    input_blocks = spec.dual_radial_w1_input_blocks
    output_blocks = spec.dual_radial_w1_output_blocks
    packed_weight_blocks = spec.dual_radial_w1_packed_weight_blocks
    input_tail = spec.dual_radial_w1_input_tail

    if edge_width != _PATH_WIDTH:
        raise ValueError(f"dual-radial edge width must equal {_PATH_WIDTH}, got {edge_width}")
    if output_width % _PATH_WIDTH:
        raise ValueError(
            f"dual-radial output width must be divisible by {_PATH_WIDTH}, got {output_width}"
        )
    if input_tail % _BLOCK_K:
        raise ValueError(
            f"dual-radial input tail must be divisible by BK={_BLOCK_K}, got {input_tail}"
        )

    tail_k_tiles = input_tail // _BLOCK_K
    input_k_tiles = (_FULL_K_TILES,) * input_blocks
    if input_tail:
        input_k_tiles = (*input_k_tiles[:-1], tail_k_tiles)
    return _DualRadialW1Geometry(
        input_width=input_width,
        edge_width=edge_width,
        message_width=message_width,
        output_width=output_width,
        input_blocks=input_blocks,
        output_blocks=output_blocks,
        packed_weight_blocks=packed_weight_blocks,
        input_tail=input_tail,
        input_k_tiles=input_k_tiles,
    )


try:
    import cutlass
    import cutlass.cute as cute
    import cutlass.memory
    from cuda.bindings.driver import CUstream
    from cutlass.cute.runtime import make_fake_stream, make_fake_tensor
except Exception as exc:  # pragma: no cover - optional GPU dependency
    CUTE_AVAILABLE = False
    _IMPORT_ERROR: Exception | None = exc
else:
    from nvalchemi_models._kernels.fastf32.bf16x6.decomposition import (
        split_fp32_fragment,
    )
    from nvalchemi_models._kernels.fastf32.bf16x6.mma import accumulate_bf16x6_tile
    from nvalchemi_models._kernels.fastf32.sm80 import make_bf16_tiled_mma
    from nvalchemi_models._kernels.fastf32.sm80._layouts import make_bf16_smem_layout_b
    from nvalchemi_models._kernels.fastf32.sm80.grouped_gemm import (
        _Sm80BF16x6GroupedGemm,
    )
    from nvalchemi_models._kernels.fastf32.sm80.grouped_gemm import (
        _unavailable_reason as _sm80_unavailable_reason,
    )

    CUTE_AVAILABLE = True
    _IMPORT_ERROR = None


@dataclass(frozen=True, slots=True)
class _CompileKey:
    device_index: int
    architecture: tuple[int, int]
    predicated_rows: bool
    layouts: tuple[tuple[int, ...], ...]
    spec_cache_key: tuple[int | float, ...]
    geometry: _DualRadialW1Geometry


_LOCK = threading.RLock()
_FORWARD_CACHE: dict[_CompileKey, Any] = {}
_BACKWARD_CACHE: dict[Any, tuple[Any, Any | None]] = {}


if CUTE_AVAILABLE:

    class _DualRadialW1Base(_Sm80BF16x6GroupedGemm):
        """Reuse the proven SM80 HMMA, copy, and shared-layout factories."""

        def __init__(
            self,
            *,
            predicated_rows: bool,
            geometry: _DualRadialW1Geometry,
        ) -> None:
            self.edge_width = geometry.edge_width
            self.message_width = geometry.message_width
            self.input_blocks = geometry.input_blocks
            self.output_blocks = geometry.output_blocks
            self.packed_weight_blocks = geometry.packed_weight_blocks
            self.input_tail = geometry.input_tail
            self.input_k_tiles = geometry.input_k_tiles
            super().__init__(
                predicated_rows=predicated_rows,
                route_count=1,
                groups_per_route=geometry.packed_weight_blocks,
                uses_row_descriptors=False,
                block_k=_BLOCK_K,
                group_count=geometry.packed_weight_blocks,
                work_count=geometry.output_blocks,
                max_contributions=geometry.output_blocks,
                path_width=_PATH_WIDTH,
                input_width=geometry.input_width,
                output_width=geometry.output_width,
                has_bias=False,
                scheduler_policy=None,
                max_active_ctas=0,
                cta_cap_per_sm=1,
            )

    class _DualRadialW1Forward(_DualRadialW1Base):
        """One launch producing independent contiguous edge/message outputs."""

        def __init__(
            self, *, predicated_rows: bool, geometry: _DualRadialW1Geometry, partial_index: int = -2
        ) -> None:
            super().__init__(predicated_rows=predicated_rows, geometry=geometry)
            if partial_index not in range(-2, 9):
                raise ValueError("W1 mode must be full -2, RBF+elements -1, or raw chain0..8")
            self.partial_index = partial_index
            self.source_width = 32 if partial_index == -1 else geometry.input_width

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
            row_tiles = cute.ceil_div(mSource.shape[0], _TILE_M)
            self.kernel(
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
                tiled_mma,
                tiled_copy_b,
                tiled_copy_c,
                tiled_copy_s2r_b,
                b_layout,
                b_swizzle,
                c_layout,
            ).launch(
                grid=[row_tiles, self.output_blocks, 1],
                block=[_THREADS, 1, 1],
                stream=stream,
            )

        @cute.kernel
        def kernel(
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
            tiled_mma: cute.TiledMma,
            tiled_copy_b: cute.TiledCopy,
            tiled_copy_c: cute.TiledCopy,
            tiled_copy_s2r_b: cute.TiledCopy,
            b_layout: cute.Layout,
            b_swizzle: cute.Swizzle,
            c_layout: cute.ComposedLayout,
        ) -> None:
            tidx, _, _ = cute.arch.thread_idx()
            row_tile, output_block, _ = cute.arch.block_idx()
            output_block = cute.arch.make_warp_uniform(output_block)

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

            thr_copy_b = tiled_copy_b.get_slice(tidx)
            tBsB0 = thr_copy_b.partition_D(sB0)
            tBsB1 = thr_copy_b.partition_D(sB1)
            tBsB2 = thr_copy_b.partition_D(sB2)
            tCsC_mma = thr_mma.partition_C(sC)
            thr_copy_c = tiled_copy_c.get_slice(tidx)
            tCsC_epilogue = thr_copy_c.partition_S(sC)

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
            tArA0 = tiled_mma.make_fragment_A(first_a_tile)
            tArA1 = tiled_mma.make_fragment_A(first_a_tile)
            tArA2 = tiled_mma.make_fragment_A(first_a_tile)
            tArA_raw = cute.make_rmem_tensor_like(tArA0, cutlass.Float32)
            num_k_blocks = cute.size(tArA0, mode=[2])

            c_template = cute.make_tensor(
                mEdgeOutput.iterator,
                cute.make_layout(
                    (mEdgeOutput.shape[0], _PATH_WIDTH, 1),
                    stride=(self.edge_width, 1, 0),
                ),
            )
            output_coord = (row_tile, 0, None, 0)
            c_template_tile = cute.local_tile(
                c_template,
                self.cta_tiler,
                output_coord,
                proj=(1, 1, None),
            )
            tCg_template = thr_mma.partition_C(c_template_tile)
            accumulators = tiled_mma.make_fragment_C(tCg_template)
            # Reuse one N slice for a K32 partial, not a second full C bank.
            partial = cute.make_rmem_tensor_like(cute.append_ones(accumulators[(None, None, 0)]))
            c_coords = cute.make_identity_tensor(c_template.shape)
            gC_coords = cute.local_tile(
                c_coords,
                self.cta_tiler,
                output_coord,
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

            accumulators.fill(0.0)
            row_tiles = cute.ceil_div(mSource.shape[0], _TILE_M)
            b_layout_root = cute.make_layout(
                (_PATH_WIDTH, _PATH_WIDTH),
                stride=(_PATH_WIDTH, 1),
            )

            input_count = self.input_blocks if self.partial_index == -2 else 1
            for input_iteration in cutlass.range_constexpr(input_count):
                input_block = (
                    input_iteration if self.partial_index == -2 else max(0, self.partial_index) // 4
                )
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

                group_idx = cute.arch.make_warp_uniform(
                    output_block * self.input_blocks + input_block
                )
                group_offset = group_idx * (_PATH_WIDTH * _PATH_WIDTH)
                aligned_group_offset = cute.assume(group_offset, divby=8)
                b0_view = cute.make_tensor(
                    mWeightP0.iterator + aligned_group_offset,
                    b_layout_root,
                )
                b1_view = cute.make_tensor(
                    mWeightP1.iterator + aligned_group_offset,
                    b_layout_root,
                )
                b2_view = cute.make_tensor(
                    mWeightP2.iterator + aligned_group_offset,
                    b_layout_root,
                )
                # Preserve the K-tile tensor mode used by the SM80 copy partition.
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

                first_k_tile = 0 if self.partial_index == -2 else max(0, self.partial_index) % 4
                active_k_tiles = self.input_k_tiles[input_block] if self.partial_index == -2 else 1
                prefetch_count = min(_STAGES - 1, active_k_tiles)
                for prefetch in cutlass.range_constexpr(_STAGES - 1):
                    if cutlass.const_expr(prefetch < active_k_tiles):
                        cute.copy(
                            tiled_copy_b,
                            tBgB0_all[None, None, None, first_k_tile + prefetch],
                            tBsB0[None, None, None, prefetch],
                        )
                        cute.copy(
                            tiled_copy_b,
                            tBgB1_all[None, None, None, first_k_tile + prefetch],
                            tBsB1[None, None, None, prefetch],
                        )
                        cute.copy(
                            tiled_copy_b,
                            tBgB2_all[None, None, None, first_k_tile + prefetch],
                            tBsB2[None, None, None, prefetch],
                        )
                        cute.arch.cp_async_commit_group()

                next_k_tile = prefetch_count
                read_stage = 0
                write_stage = prefetch_count % _STAGES
                for k_tile in cutlass.range_constexpr(_FULL_K_TILES):
                    if cutlass.const_expr(k_tile < active_k_tiles):
                        if cutlass.const_expr(self.predicated_rows):
                            if row_tile == row_tiles - 1:
                                tArA_raw.fill(0.0)
                                a_tile = tAgA[(None, None, None, first_k_tile + k_tile)]
                                a_coord_tile = tApA[(None, None, None, first_k_tile + k_tile)]
                                for value_idx in cutlass.range_constexpr(cute.size(tArA_raw)):
                                    fragment_coord = cute.idx2crd(
                                        value_idx,
                                        tArA_raw.shape,
                                    )
                                    global_coord = a_coord_tile[fragment_coord]
                                    if global_coord[0] < mSource.shape[0]:
                                        tArA_raw[fragment_coord] = a_tile[fragment_coord]
                            else:
                                tArA_raw.store(
                                    tAgA[(None, None, None, first_k_tile + k_tile)].load()
                                )
                        else:
                            tArA_raw.store(tAgA[(None, None, None, first_k_tile + k_tile)].load())

                        for k_block in cutlass.range_constexpr(num_k_blocks):
                            a_coord = (None, None, k_block)
                            a_raw_slice = tArA_raw[a_coord]
                            a0_slice = tArA0[a_coord]
                            a1_slice = tArA1[a_coord]
                            a2_slice = tArA2[a_coord]
                            split_fp32_fragment(a_raw_slice, a0_slice, a1_slice, a2_slice)

                        pending_groups = min(
                            prefetch_count,
                            active_k_tiles - k_tile,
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

                        # Refill the consumed ring slot while HMMA reads registers.
                        cute.arch.sync_threads()
                        if next_k_tile < active_k_tiles:
                            cute.copy(
                                tiled_copy_b,
                                tBgB0_all[None, None, None, first_k_tile + next_k_tile],
                                tBsB0[None, None, None, write_stage],
                            )
                            cute.copy(
                                tiled_copy_b,
                                tBgB1_all[None, None, None, first_k_tile + next_k_tile],
                                tBsB1[None, None, None, write_stage],
                            )
                            cute.copy(
                                tiled_copy_b,
                                tBgB2_all[None, None, None, first_k_tile + next_k_tile],
                                tBsB2[None, None, None, write_stage],
                            )
                            cute.arch.cp_async_commit_group()
                            next_k_tile += 1
                            write_stage = (write_stage + 1) % _STAGES

                        for k_group in cutlass.range_constexpr(num_k_blocks // 2):
                            for n_repeat in cutlass.range_constexpr(
                                cute.size(accumulators, mode=[2])
                            ):
                                partial.fill(0.0)
                                for k_sub in cutlass.range_constexpr(2):
                                    k_block = 2 * k_group + k_sub
                                    a_coord = (None, None, k_block)
                                    # All six products retain their order in each K16.
                                    accumulate_bf16x6_tile(
                                        tiled_mma,
                                        partial,
                                        tArA0[a_coord],
                                        tArA1[a_coord],
                                        tArA2[a_coord],
                                        cute.append_ones(tCrB0[None, n_repeat, k_block]),
                                        cute.append_ones(tCrB1[None, n_repeat, k_block]),
                                        cute.append_ones(tCrB2[None, n_repeat, k_block]),
                                    )
                                total = cute.append_ones(accumulators[(None, None, n_repeat)])
                                for value_idx in cutlass.range_constexpr(cute.size(partial)):
                                    coord = cute.idx2crd(value_idx, partial.shape)
                                    if cutlass.const_expr(self.partial_index >= 0):
                                        # Raw preparation preserves the partial, including zero sign.
                                        total[coord] = partial[coord]
                                    else:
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
            bias_offset = output_block * _PATH_WIDTH
            if cutlass.const_expr(self.partial_index == -2):
                for value_idx in cutlass.range_constexpr(cute.size(accumulators)):
                    fragment_coord = cute.idx2crd(value_idx, accumulators.shape)
                    channel = tCpC[fragment_coord][1]
                    accumulators[fragment_coord] += mBias[bias_offset + channel]
            if cutlass.const_expr(self.partial_index == -1):
                # SM80 C is ((2,2),2,8): adjacent columns, rows +8/+32, columns +16.
                for m_repeat in cutlass.range_constexpr(cute.size(accumulators, mode=[1])):
                    for owned_row in cutlass.range_constexpr(2):
                        row_coord = ((0, owned_row), m_repeat, 0)
                        global_coord = tCpC[row_coord]
                        row = global_coord[0]
                        if row < mSource.shape[0]:
                            source_id, target_id = mSourceIds[row], mTargetIds[row]
                            if (
                                (source_id >= 0)
                                & (source_id < mPartials.shape[0])
                                & (target_id >= 0)
                                & (target_id < mPartials.shape[0])
                            ):
                                column = cutlass.Int64(bias_offset + global_coord[1])
                                source_offset = cute.assume(source_id * (8 * 640) + column, divby=2)
                                target_offset = cute.assume(
                                    target_id * (8 * 640) + 4 * 640 + column, divby=2
                                )
                                source_pairs = cute.make_tensor(
                                    mPartials.iterator + source_offset,
                                    cute.make_layout(
                                        (2, 4, cute.size(accumulators, mode=[2])),
                                        stride=(1, 640, 16),
                                    ),
                                )
                                target_pairs = cute.make_tensor(
                                    mPartials.iterator + target_offset,
                                    cute.make_layout(
                                        (2, 4, cute.size(accumulators, mode=[2])),
                                        stride=(1, 640, 16),
                                    ),
                                )
                                bias_pairs = cute.make_tensor(
                                    mBias.iterator + cute.assume(column, divby=2),
                                    cute.make_layout(
                                        (2, cute.size(accumulators, mode=[2])), stride=(1, 16)
                                    ),
                                )
                                for n_repeat in cutlass.range_constexpr(
                                    cute.size(accumulators, mode=[2])
                                ):
                                    coord0 = ((0, owned_row), m_repeat, n_repeat)
                                    coord1 = ((1, owned_row), m_repeat, n_repeat)
                                    value0, value1 = accumulators[coord0], accumulators[coord1]
                                    for chain in cutlass.range_constexpr(4):
                                        pair = source_pairs[(None, chain, n_repeat)].load()
                                        value0 = cute.math.add(
                                            value0,
                                            pair[0],
                                            rounding=cute.math.RoundingMode.NEAREST_EVEN,
                                            ftz=False,
                                        )
                                        value1 = cute.math.add(
                                            value1,
                                            pair[1],
                                            rounding=cute.math.RoundingMode.NEAREST_EVEN,
                                            ftz=False,
                                        )
                                    for chain in cutlass.range_constexpr(4):
                                        pair = target_pairs[(None, chain, n_repeat)].load()
                                        value0 = cute.math.add(
                                            value0,
                                            pair[0],
                                            rounding=cute.math.RoundingMode.NEAREST_EVEN,
                                            ftz=False,
                                        )
                                        value1 = cute.math.add(
                                            value1,
                                            pair[1],
                                            rounding=cute.math.RoundingMode.NEAREST_EVEN,
                                            ftz=False,
                                        )
                                    pair = bias_pairs[(None, n_repeat)].load()
                                    accumulators[coord0] = value0 + pair[0]
                                    accumulators[coord1] = value1 + pair[1]
                            else:
                                for n_repeat in cutlass.range_constexpr(
                                    cute.size(accumulators, mode=[2])
                                ):
                                    accumulators[((0, owned_row), m_repeat, n_repeat)] = (
                                        cutlass.Float32(float("nan"))
                                    )
                                    accumulators[((1, owned_row), m_repeat, n_repeat)] = (
                                        cutlass.Float32(float("nan"))
                                    )

            # HMMA accumulator lanes are reordered for coalesced float4 stores.
            cute.autovec_copy(accumulators, tCsC_mma)
            cute.arch.sync_threads()
            tCrC_epilogue = cute.make_fragment_like(tCsC_epilogue)
            cute.autovec_copy(tCsC_epilogue, tCrC_epilogue)

            if output_block == 0:
                c_view = cute.make_tensor(
                    mEdgeOutput.iterator,
                    cute.make_layout(
                        (mEdgeOutput.shape[0], _PATH_WIDTH, 1),
                        stride=(self.edge_width, 1, 0),
                    ),
                )
                gC = cute.local_tile(
                    c_view,
                    self.cta_tiler,
                    output_coord,
                    proj=(1, 1, None),
                )
                tCgC_epilogue = thr_copy_c.partition_D(gC)
                if cutlass.const_expr(self.predicated_rows):
                    c_coords_epilogue = cute.make_identity_tensor(c_view.shape)
                    gC_coords_epilogue = cute.local_tile(
                        c_coords_epilogue,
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
                            tCpC_epilogue[rest_v, m_idx, 0] = cute.elem_less(
                                tCcC_epilogue[(0, rest_v), m_idx, 0][0],
                                mEdgeOutput.shape[0],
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
                    cute.copy(tiled_copy_c, tCrC_epilogue, tCgC_epilogue)
            else:
                message_offset = (output_block - 1) * _PATH_WIDTH
                c_view = cute.make_tensor(
                    mMessageOutput.iterator + cute.assume(message_offset, divby=4),
                    cute.make_layout(
                        (mMessageOutput.shape[0], _PATH_WIDTH, 1),
                        stride=(self.message_width, 1, 0),
                    ),
                )
                gC = cute.local_tile(
                    c_view,
                    self.cta_tiler,
                    output_coord,
                    proj=(1, 1, None),
                )
                tCgC_epilogue = thr_copy_c.partition_D(gC)
                if cutlass.const_expr(self.predicated_rows):
                    c_coords_epilogue = cute.make_identity_tensor(c_view.shape)
                    gC_coords_epilogue = cute.local_tile(
                        c_coords_epilogue,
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
                            tCpC_epilogue[rest_v, m_idx, 0] = cute.elem_less(
                                tCcC_epilogue[(0, rest_v), m_idx, 0][0],
                                mMessageOutput.shape[0],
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
                    cute.copy(tiled_copy_c, tCrC_epilogue, tCgC_epilogue)

    class _DualRadialW1Backward(_DualRadialW1Base):
        """Source adjoint specialized for one contiguous destination range."""

        def __init__(
            self,
            *,
            predicated_rows: bool,
            geometry: _DualRadialW1Geometry,
            destination_width: int,
            destination_block_begin: int,
            destination_block_count: int,
            output_row_stride: int | None = None,
        ) -> None:
            super().__init__(
                predicated_rows=predicated_rows,
                geometry=geometry,
            )
            self.destination_width = destination_width
            self.output_row_stride = (
                geometry.input_width if output_row_stride is None else output_row_stride
            )
            self.destination_block_begin = destination_block_begin
            self.destination_block_count = destination_block_count
            self.cta_tiler = (_TILE_M, destination_width, _BLOCK_K)

        def _make_smem_layout_b(self) -> tuple[cute.Layout, cute.Swizzle]:
            return make_bf16_smem_layout_b(self.destination_width, _BLOCK_K, _STAGES)

        def _make_smem_layout_c(self) -> cute.ComposedLayout:
            outer = cute.make_layout(
                (8, self.destination_width),
                stride=(self.destination_width, 1),
            )
            # With BN32 the MMA partition owns the whole N tile, so a nonzero
            # swizzle remains in each thread's C fragment.  Use the identity
            # swizzle there so CuTe can form the normal-layout right inverse
            # required by the vectorized RMEM -> SMEM epilogue copy.
            swizzle_bits = 0 if self.destination_width < _PATH_WIDTH else 3
            atom = cute.make_composed_layout(
                cute.make_swizzle(swizzle_bits, 3, 4),
                0,
                outer,
            )
            return cute.tile_to_shape(
                atom,
                (_TILE_M, self.destination_width),
                (0, 1),
            )

        def _make_gmem_tiled_copy_c(self) -> cute.TiledCopy:
            copy_bits = 128
            copy_elements = copy_bits // cutlass.Float32.width
            n_vectors = self.destination_width // copy_elements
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
            row_tiles = cute.ceil_div(mGradEdge.shape[0], _TILE_M)
            self.kernel(
                mGradEdge,
                mGradMessage,
                mWeightP0,
                mWeightP1,
                mWeightP2,
                mGradSource,
                tiled_mma,
                tiled_copy_b,
                tiled_copy_c,
                tiled_copy_s2r_b,
                b_layout,
                b_swizzle,
                c_layout,
            ).launch(
                grid=[row_tiles, self.destination_block_count, 1],
                block=[_THREADS, 1, 1],
                stream=stream,
            )

        @cute.kernel
        def kernel(
            self,
            mGradEdge: cute.Tensor,
            mGradMessage: cute.Tensor,
            mWeightP0: cute.Tensor,
            mWeightP1: cute.Tensor,
            mWeightP2: cute.Tensor,
            mGradSource: cute.Tensor,
            tiled_mma: cute.TiledMma,
            tiled_copy_b: cute.TiledCopy,
            tiled_copy_c: cute.TiledCopy,
            tiled_copy_s2r_b: cute.TiledCopy,
            b_layout: cute.Layout,
            b_swizzle: cute.Swizzle,
            c_layout: cute.ComposedLayout,
        ) -> None:
            tidx, _, _ = cute.arch.thread_idx()
            row_tile, local_destination_block, _ = cute.arch.block_idx()
            destination_block = cute.arch.make_warp_uniform(
                local_destination_block + self.destination_block_begin
            )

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

            thr_copy_b = tiled_copy_b.get_slice(tidx)
            tBsB0 = thr_copy_b.partition_D(sB0)
            tBsB1 = thr_copy_b.partition_D(sB1)
            tBsB2 = thr_copy_b.partition_D(sB2)
            tCsC_mma = thr_mma.partition_C(sC)
            thr_copy_c = tiled_copy_c.get_slice(tidx)
            tCsC_epilogue = thr_copy_c.partition_S(sC)

            a_template = cute.make_tensor(
                mGradEdge.iterator,
                cute.make_layout(
                    (mGradEdge.shape[0], _PATH_WIDTH, 1),
                    stride=(self.edge_width, 1, 0),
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
            tArA0 = tiled_mma.make_fragment_A(first_a_tile)
            tArA1 = tiled_mma.make_fragment_A(first_a_tile)
            tArA2 = tiled_mma.make_fragment_A(first_a_tile)
            tArA_raw = cute.make_rmem_tensor_like(tArA0, cutlass.Float32)
            num_k_blocks = cute.size(tArA0, mode=[2])

            c_view = cute.make_tensor(
                mGradSource.iterator + cute.assume(destination_block * _PATH_WIDTH, divby=4),
                cute.make_layout(
                    (mGradSource.shape[0], self.destination_width, 1),
                    stride=(self.output_row_stride, 1, 0),
                ),
            )
            output_coord = (row_tile, 0, None, 0)
            gC = cute.local_tile(
                c_view,
                self.cta_tiler,
                output_coord,
                proj=(1, 1, None),
            )
            tCgC = thr_mma.partition_C(gC)
            accumulators = tiled_mma.make_fragment_C(tCgC)
            if cutlass.const_expr(self.output_row_stride == 32):
                partial = cute.make_rmem_tensor_like(accumulators)

            if cutlass.const_expr(self.predicated_rows):
                a_coords = cute.make_identity_tensor(a_template.shape)
                gA_coords = cute.local_tile(
                    a_coords,
                    self.cta_tiler,
                    (row_tile, 0, None, 0),
                    proj=(1, None, 1),
                )
                tApA = thr_mma.partition_A(gA_coords)

            accumulators.fill(0.0)
            row_tiles = cute.ceil_div(mGradEdge.shape[0], _TILE_M)
            b_layout_root = cute.make_layout(
                (_PATH_WIDTH, _PATH_WIDTH),
                stride=(_PATH_WIDTH, 1),
            )
            prefetch_count = _STAGES - 1

            for source_block in cutlass.range_constexpr(self.output_blocks):
                if cutlass.const_expr(source_block == 0):
                    a_view = cute.make_tensor(
                        mGradEdge.iterator,
                        cute.make_layout(
                            (mGradEdge.shape[0], _PATH_WIDTH, 1),
                            stride=(self.edge_width, 1, 0),
                        ),
                    )
                else:
                    source_offset = (source_block - 1) * _PATH_WIDTH
                    a_view = cute.make_tensor(
                        mGradMessage.iterator + cute.assume(source_offset, divby=4),
                        cute.make_layout(
                            (mGradMessage.shape[0], _PATH_WIDTH, 1),
                            stride=(self.message_width, 1, 0),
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
                    source_block * self.input_blocks + destination_block
                )
                group_offset = group_idx * (_PATH_WIDTH * _PATH_WIDTH)
                aligned_group_offset = cute.assume(group_offset, divby=8)
                b0_view = cute.make_tensor(
                    mWeightP0.iterator + aligned_group_offset,
                    b_layout_root,
                )
                b1_view = cute.make_tensor(
                    mWeightP1.iterator + aligned_group_offset,
                    b_layout_root,
                )
                b2_view = cute.make_tensor(
                    mWeightP2.iterator + aligned_group_offset,
                    b_layout_root,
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
                write_stage = prefetch_count % _STAGES
                for k_tile in cutlass.range_constexpr(_FULL_K_TILES):
                    if cutlass.const_expr(self.output_row_stride == 32):
                        partial.fill(0.0)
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

                    for k_block in cutlass.range_constexpr(num_k_blocks):
                        a_coord = (None, None, k_block)
                        a_raw_slice = tArA_raw[a_coord]
                        a0_slice = tArA0[a_coord]
                        a1_slice = tArA1[a_coord]
                        a2_slice = tArA2[a_coord]
                        split_fp32_fragment(a_raw_slice, a0_slice, a1_slice, a2_slice)

                    pending_groups = min(
                        prefetch_count,
                        _FULL_K_TILES - k_tile,
                    )
                    cute.arch.cp_async_wait_group(pending_groups - 1)
                    cute.arch.sync_threads()

                    for k_block in cutlass.range_constexpr(num_k_blocks):
                        cute.copy(
                            tiled_copy_s2r_b,
                            tCsB0_copy[None, None, k_block, read_stage],
                            tCrB0_copy[None, None, k_block],
                        )
                        cute.copy(
                            tiled_copy_s2r_b,
                            tCsB1_copy[None, None, k_block, read_stage],
                            tCrB1_copy[None, None, k_block],
                        )
                        cute.copy(
                            tiled_copy_s2r_b,
                            tCsB2_copy[None, None, k_block, read_stage],
                            tCrB2_copy[None, None, k_block],
                        )

                    cute.arch.sync_threads()
                    if next_k_tile < _FULL_K_TILES:
                        cute.copy(
                            tiled_copy_b,
                            tBgB0_all[None, None, None, next_k_tile],
                            tBsB0[None, None, None, write_stage],
                        )
                        cute.copy(
                            tiled_copy_b,
                            tBgB1_all[None, None, None, next_k_tile],
                            tBsB1[None, None, None, write_stage],
                        )
                        cute.copy(
                            tiled_copy_b,
                            tBgB2_all[None, None, None, next_k_tile],
                            tBsB2[None, None, None, write_stage],
                        )
                        cute.arch.cp_async_commit_group()
                        next_k_tile += 1
                        write_stage = (write_stage + 1) % _STAGES

                    for k_block in cutlass.range_constexpr(num_k_blocks):
                        a_coord = (None, None, k_block)
                        if cutlass.const_expr(self.output_row_stride == 32):
                            chain = partial
                        else:
                            chain = accumulators
                        accumulate_bf16x6_tile(
                            tiled_mma,
                            chain,
                            tArA0[a_coord],
                            tArA1[a_coord],
                            tArA2[a_coord],
                            tCrB0[None, None, k_block],
                            tCrB1[None, None, k_block],
                            tCrB2[None, None, k_block],
                        )
                    if cutlass.const_expr(self.output_row_stride == 32):
                        # Match the compact SM90 adjoint: BK32 zero-origin chain,
                        # then FP32 RN owns the longer sum across tiles/groups.
                        for index in cutlass.range_constexpr(cute.size(accumulators)):
                            accumulators[index] = cute.math.add(
                                accumulators[index],
                                partial[index],
                                rounding=cute.math.RoundingMode.NEAREST_EVEN,
                                ftz=False,
                            )
                    read_stage = (read_stage + 1) % _STAGES

                cute.arch.cp_async_wait_group(0)
                cute.arch.sync_threads()

            accumulators.store(accumulators.load())
            cute.autovec_copy(accumulators, tCsC_mma)
            cute.arch.sync_threads()
            tCrC_epilogue = cute.make_fragment_like(tCsC_epilogue)
            cute.autovec_copy(tCsC_epilogue, tCrC_epilogue)
            tCgC_epilogue = thr_copy_c.partition_D(gC)
            if cutlass.const_expr(self.predicated_rows):
                c_coords_epilogue = cute.make_identity_tensor(c_view.shape)
                gC_coords_epilogue = cute.local_tile(
                    c_coords_epilogue,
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
                        tCpC_epilogue[rest_v, m_idx, 0] = cute.elem_less(
                            tCcC_epilogue[(0, rest_v), m_idx, 0][0],
                            mGradSource.shape[0],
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
                cute.copy(tiled_copy_c, tCrC_epilogue, tCgC_epilogue)


def _availability_reason(device: torch.device) -> str | None:
    if not CUTE_AVAILABLE:
        assert _IMPORT_ERROR is not None  # noqa: S101 - Failed optional import records its original exception.
        return f"CuTe DSL import failed: {type(_IMPORT_ERROR).__name__}: {_IMPORT_ERROR}"
    return _sm80_unavailable_reason(device)


def _compile_key(
    tensors: tuple[torch.Tensor, ...],
    *,
    spec: UMASpec,
) -> _CompileKey:
    index = tensors[0].device.index
    if index is None:
        index = torch.cuda.current_device()
    return _CompileKey(
        device_index=index,
        architecture=torch.cuda.get_device_capability(index),
        predicated_rows=bool(tensors[0].shape[0] % _TILE_M),
        layouts=tuple(tuple(int(stride) for stride in tensor.stride()) for tensor in tensors),
        spec_cache_key=spec.cache_key,
        geometry=_geometry_from_spec(spec),
    )


def _get_forward_compiled(key: _CompileKey) -> Any:
    with _LOCK:
        cached = _FORWARD_CACHE.get(key)
        if cached is not None:
            return cached

        geometry = key.geometry
        fake_tensors = forward_fake_tensors(
            key.layouts,
            input_width=geometry.input_width,
            edge_width=geometry.edge_width,
            message_width=geometry.message_width,
            output_width=geometry.output_width,
            packed_weight_blocks=geometry.packed_weight_blocks,
        )
        compiled = compile_kernel(
            cute.compile,
            _DualRadialW1Forward(
                predicated_rows=key.predicated_rows,
                geometry=geometry,
            ),
            *fake_tensors,
            stream=make_fake_stream(use_tvm_ffi_env_stream=False),
            options="--enable-tvm-ffi",
        )
        _FORWARD_CACHE[key] = compiled
        return compiled


def _get_backward_compiled(key: _CompileKey, *, rbf_only: bool = False) -> tuple[Any, Any | None]:
    cache_key = (key, "rbf32") if rbf_only else key
    with _LOCK:
        cached = _BACKWARD_CACHE.get(cache_key)
        if cached is not None:
            return cached

        rows = cute.sym_int32()
        geometry = key.geometry
        fake_tensors = (
            make_fake_tensor(
                cutlass.Float32,
                (rows, geometry.edge_width, 1),
                key.layouts[0],
                assumed_align=_ALIGNMENT,
            ),
            make_fake_tensor(
                cutlass.Float32,
                (rows, geometry.message_width, 1),
                key.layouts[1],
                assumed_align=_ALIGNMENT,
            ),
            make_fake_tensor(
                cutlass.BFloat16,
                (_PATH_WIDTH, _PATH_WIDTH, geometry.packed_weight_blocks),
                key.layouts[2],
                assumed_align=_ALIGNMENT,
            ),
            make_fake_tensor(
                cutlass.BFloat16,
                (_PATH_WIDTH, _PATH_WIDTH, geometry.packed_weight_blocks),
                key.layouts[3],
                assumed_align=_ALIGNMENT,
            ),
            make_fake_tensor(
                cutlass.BFloat16,
                (_PATH_WIDTH, _PATH_WIDTH, geometry.packed_weight_blocks),
                key.layouts[4],
                assumed_align=_ALIGNMENT,
            ),
            make_fake_tensor(
                cutlass.Float32,
                (rows, 32 if rbf_only else geometry.input_width, 1),
                key.layouts[5],
                assumed_align=_ALIGNMENT,
            ),
        )
        compiled_full = compile_kernel(
            cute.compile,
            _DualRadialW1Backward(
                predicated_rows=key.predicated_rows,
                geometry=geometry,
                destination_width=32 if rbf_only else _PATH_WIDTH,
                destination_block_begin=0,
                destination_block_count=1 if rbf_only else geometry.full_input_blocks,
                output_row_stride=32 if rbf_only else None,
            ),
            *fake_tensors,
            stream=make_fake_stream(use_tvm_ffi_env_stream=False),
            options="--enable-tvm-ffi",
        )
        compiled_tail = None
        if geometry.input_tail and not rbf_only:
            # Compile only the physical tail width instead of a masked BN128 CTA.
            compiled_tail = compile_kernel(
                cute.compile,
                _DualRadialW1Backward(
                    predicated_rows=key.predicated_rows,
                    geometry=geometry,
                    destination_width=geometry.input_tail,
                    destination_block_begin=geometry.full_input_blocks,
                    destination_block_count=1,
                ),
                *fake_tensors,
                stream=make_fake_stream(use_tvm_ffi_env_stream=False),
                options="--enable-tvm-ffi",
            )
        compiled = (compiled_full, compiled_tail)
        _BACKWARD_CACHE[cache_key] = compiled
        return compiled


def run_dual_radial_w1_forward(
    source: torch.Tensor,
    weight_big: torch.Tensor,
    weight_small: torch.Tensor,
    bias: torch.Tensor,
    *,
    spec: UMASpec = UMA_S,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Launch the spec-specialized dual-radial forward."""
    geometry = _geometry_from_spec(spec)
    _validate_tensor(source, name="source", dtype=torch.float32, ndim=2)
    if tuple(source.shape[1:]) != (geometry.input_width,):
        raise ValueError(f"source must have shape [edges, {geometry.input_width}]")
    if source.requires_grad:
        raise ValueError("the CuTe forward source must be detached from autograd")
    if source.data_ptr() % _ALIGNMENT:
        raise ValueError(f"source must be {_ALIGNMENT}-byte aligned")
    _validate_packed_weights(
        weight_big,
        weight_small,
        device=source.device,
        packed_weight_blocks=geometry.packed_weight_blocks,
    )
    _validate_tensor(bias, name="bias", dtype=torch.float32, ndim=1)
    if tuple(bias.shape) != (geometry.output_width,):
        raise ValueError(f"bias must have shape [{geometry.output_width}]")
    if bias.device != source.device:
        raise ValueError("bias and source must share a CUDA device")
    if bias.requires_grad:
        raise ValueError("bias must be frozen")
    if bias.data_ptr() % _ALIGNMENT:
        raise ValueError(f"bias must be {_ALIGNMENT}-byte aligned")

    rows = int(source.shape[0])
    edge_output = torch.empty(
        (rows, geometry.edge_width),
        dtype=torch.float32,
        device=source.device,
    )
    message_output = torch.empty(
        (rows, geometry.message_width),
        dtype=torch.float32,
        device=source.device,
    )
    if rows == 0:
        return edge_output, message_output

    source3 = _as_rank3(source.detach())
    p0_nkg, p1_nkg, p2_nkg = _as_three_nkg(
        weight_big,
        weight_small,
        packed_weight_blocks=geometry.packed_weight_blocks,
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
        compiled = _get_forward_compiled(_compile_key(runtime_tensors, spec=spec))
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
    rbf_only: bool = False,
) -> torch.Tensor:
    """Launch the shared source adjoint on the current stream."""
    geometry = _geometry_from_spec(spec)
    _validate_tensor(grad_edge, name="grad_edge", dtype=torch.float32, ndim=2)
    _validate_tensor(
        grad_message,
        name="grad_message",
        dtype=torch.float32,
        ndim=2,
    )
    rows = int(grad_edge.shape[0])
    if tuple(grad_edge.shape) != (rows, geometry.edge_width):
        raise ValueError(f"grad_edge must have shape [edges, {geometry.edge_width}]")
    if tuple(grad_message.shape) != (rows, geometry.message_width):
        raise ValueError(f"grad_message must have shape [edges, {geometry.message_width}]")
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
        packed_weight_blocks=geometry.packed_weight_blocks,
    )

    grad_source = torch.empty(
        (rows, 32 if rbf_only else geometry.input_width),
        dtype=torch.float32,
        device=grad_edge.device,
    )
    if rows == 0:
        return grad_source

    grad_edge3 = _as_rank3(grad_edge.detach())
    grad_message3 = _as_rank3(grad_message.detach())
    p0_nkg, p1_nkg, p2_nkg = _as_three_nkg(
        weight_big,
        weight_small,
        packed_weight_blocks=geometry.packed_weight_blocks,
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
        compiled_full, compiled_tail = _get_backward_compiled(
            _compile_key(runtime_tensors, spec=spec), rbf_only=rbf_only
        )
        stream = torch.cuda.current_stream(grad_edge.device)
        cuda_stream = CUstream(stream.cuda_stream)
        compiled_full(*runtime_tensors, cuda_stream)
        if compiled_tail is not None:
            compiled_tail(*runtime_tensors, cuda_stream)
    return grad_source


__all__ = [
    "CUTE_AVAILABLE",
    "run_dual_radial_w1_backward",
    "run_dual_radial_w1_forward",
    "run_element_forward",
    "run_rbf_backward",
]


_ELEMENT_FORWARD_CACHE: dict[tuple[_CompileKey, int, int], Any] = {}


def _get_element_forward_compiled(key: _CompileKey, partial_index: int, species_count: int) -> Any:
    cache_key = (key, partial_index, species_count)
    with _LOCK:
        cached = _ELEMENT_FORWARD_CACHE.get(cache_key)
        if cached is not None:
            return cached
        rows = cute.sym_int32()
        source_width = 32 if partial_index == -1 else key.geometry.input_width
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
            predicated_rows=key.predicated_rows, geometry=key.geometry, partial_index=partial_index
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
    """Internal UMA-S RBF32+element cache, or raw SM80 K32 chain for preparation."""
    source_ids = compact_indices(source_ids, name="source_ids")
    target_ids = compact_indices(target_ids, name="target_ids")
    if partial_index not in range(-1, 9):
        raise ValueError("Expected runtime -1 or one raw BK32 chain in0..8")
    geometry = _geometry_from_spec(UMA_S)
    source_width = 32 if partial_index == -1 else geometry.input_width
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
    rows = int(source.shape[0])
    if (
        source.shape[1] != source_width
        or tuple(partials.shape[1:]) != (8, 640)
        or partials.shape[0] < 1
        or source_ids.shape != (rows,)
        or target_ids.shape != (rows,)
        or bias.shape != (640,)
    ):
        raise ValueError("Unexpected RBF/atomic-ID/element-table shape")
    _validate_packed_weights(
        weight_big,
        weight_small,
        device=source.device,
        packed_weight_blocks=geometry.packed_weight_blocks,
    )
    reason = _availability_reason(source.device)
    if reason is not None:
        raise RuntimeError(reason)
    edge, message = source.new_empty((rows, 128)), source.new_empty((rows, 512))
    if rows == 0:
        return edge, message
    p0, p1, p2 = _as_three_nkg(
        weight_big, weight_small, packed_weight_blocks=geometry.packed_weight_blocks
    )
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
            _compile_key(tensors, spec=UMA_S), partial_index, int(partials.shape[0])
        )
        compiled(*tensors, CUstream(torch.cuda.current_stream(source.device).cuda_stream))
    return edge, message


def run_dual_radial_w1_backward(grad_edge, grad_message, weight_big, weight_small, *, spec=UMA_S):
    """Preserve the generic full-input source-adjoint ABI."""
    return _run_backward(grad_edge, grad_message, weight_big, weight_small, spec=spec)


def run_rbf_backward(grad_edge, grad_message, weight_big, weight_small, *, spec=UMA_S):
    """Return only the first32 source columns using the existing BN32 body."""
    if spec.cache_key != UMA_S.cache_key:
        raise ValueError("Element/RBF inference supports UMA-S only")
    return _run_backward(
        grad_edge, grad_message, weight_big, weight_small, spec=spec, rbf_only=True
    )
