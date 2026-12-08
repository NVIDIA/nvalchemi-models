# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""SM80 indexed-row BF16x6 direction kernel for MACE FastF32.

One CTA owns one ``64 x path_width`` destination tile. Its five int32 task fields are::

    (sorted_start, valid_rows, output_offset, group_index, input_offset)

``permutation[sorted_start + local_row]`` maps one species-grouped logical row
back to the original atom row. The kernel gathers FP32 A directly through that
mapping, decomposes it in registers, and uses the shared SM80 BF16x6 HMMA
composition. Three pre-split BF16 B planes move through a three-stage
``cp.async`` ring. The HMMA accumulator is reordered through shared memory
before being scattered back through the same permutation.

Forward and dX share this entry point with direction-specific packed matrices
and task tables. Runtime row and task counts are symbolic compile arguments.
"""

from __future__ import annotations

import math
import threading
from dataclasses import dataclass
from typing import Any

import torch

from nvalchemi_models._kernels.fastf32.runtime import (
    cached_kernel,
    compile_kernel,
    current_cuda_stream_handle,
)
from nvalchemi_models._kernels.fastf32.runtime import (
    validate_cuda_tensor as _validate_tensor,
)
from nvalchemi_models._kernels.fastf32.validation import (
    INT32_MAX as _INT32_MAX,
)
from nvalchemi_models._kernels.fastf32.validation import (
    TENSOR_ALIGNMENT as _ALIGNMENT,
)

_TILE_M = 64
_DEFAULT_PATH_WIDTH = 128
_SUPPORTED_PATH_WIDTHS = frozenset({96, _DEFAULT_PATH_WIDTH})
_NARROW_C_LAYOUT_ATOM = (32, 32)
_STAGES = 3
_THREADS = 128
_TASK_COLUMNS = 5
_SUPPORTED_BLOCK_K = frozenset({32})


try:
    import cutlass
    import cutlass.cute as cute
    from cuda.bindings.driver import CUstream
    from cutlass.cute.runtime import make_fake_stream, make_fake_tensor
    from cutlass.memory import SmemAllocator

    from nvalchemi_models._kernels.fastf32.bf16x6 import split_fp32_pair
    from nvalchemi_models._kernels.fastf32.sm80 import (
        accumulate_bf16x6_tile,
        make_bf16_smem_layout_b,
        make_bf16_tiled_mma,
    )
except Exception as exc:  # pragma: no cover - optional GPU dependency
    CUTE_AVAILABLE = False
    _IMPORT_ERROR: Exception | None = exc
else:
    CUTE_AVAILABLE = True
    _IMPORT_ERROR = None


@dataclass(frozen=True, slots=True)
class _CompileKey:
    """Static properties that change generated SM80 code."""

    device_index: int
    architecture: tuple[int, int]
    all_tiles_full: bool
    block_k: int
    group_count: int
    path_width: int
    input_width: int
    output_width: int
    layouts: tuple[tuple[int, ...], ...]


_LOCK = threading.RLock()
_CACHE: dict[_CompileKey, Any] = {}


if CUTE_AVAILABLE:

    class _Sm80IndexedBF16x6Gemm:
        """Direct-grid indexed BF16x6 operation using Ampere warp HMMA."""

        def __init__(
            self,
            *,
            all_tiles_full: bool,
            block_k: int,
            group_count: int,
            path_width: int,
            input_width: int,
            output_width: int,
        ) -> None:
            self.all_tiles_full = all_tiles_full
            self.block_k = block_k
            self.group_count = group_count
            self.path_width = path_width
            self.input_width = input_width
            self.output_width = output_width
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
            return cute.make_tiled_copy_tv(copy_atom, thread_layout, value_layout)

        def _make_smem_layout_c(self) -> cute.ComposedLayout:
            """Reorder the SM80 accumulator for channel-coalesced output stores."""
            # Preserve the established width-128 atom exactly. A 96-column
            # swizzle atom has a non-power-of-two mode that CuTe cannot invert,
            # so tile a qualified power-of-two atom over the narrow output.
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
            return cute.make_tiled_copy_tv(copy_atom, thread_layout, value_layout)

        @cute.jit
        def __call__(
            self,
            mA_root: cute.Tensor,
            mB0: cute.Tensor,
            mB1: cute.Tensor,
            mB2: cute.Tensor,
            mC_root: cute.Tensor,
            mPermutation: cute.Tensor,
            mTasks: cute.Tensor,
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
            self.kernel(
                mA_root,
                mB0,
                mB1,
                mB2,
                mC_root,
                mPermutation,
                mTasks,
                tiled_mma,
                tiled_copy_b,
                tiled_copy_c,
                tiled_copy_s2r_b,
                b_layout,
                b_swizzle,
                c_layout,
            ).launch(
                grid=[mTasks.shape[0], 1, 1],
                block=[_THREADS, 1, 1],
                stream=stream,
            )

        @cute.kernel
        def kernel(
            self,
            mA_root: cute.Tensor,
            mB0: cute.Tensor,
            mB1: cute.Tensor,
            mB2: cute.Tensor,
            mC_root: cute.Tensor,
            mPermutation: cute.Tensor,
            mTasks: cute.Tensor,
            tiled_mma: cute.TiledMma,
            tiled_copy_b: cute.TiledCopy,
            tiled_copy_c: cute.TiledCopy,
            tiled_copy_s2r_b: cute.TiledCopy,
            b_layout: cute.Layout,
            b_swizzle: cute.Swizzle,
            c_layout: cute.ComposedLayout,
        ) -> None:
            tidx, _, _ = cute.arch.thread_idx()
            task_idx, _, _ = cute.arch.block_idx()

            sorted_start = cute.arch.make_warp_uniform(mTasks[(task_idx, 0)])
            if cutlass.const_expr(self.all_tiles_full):
                valid_rows = cutlass.Int32(_TILE_M)
            else:
                valid_rows = cute.arch.make_warp_uniform(mTasks[(task_idx, 1)])
            output_offset = cute.arch.make_warp_uniform(mTasks[(task_idx, 2)])
            group_idx = cute.arch.make_warp_uniform(mTasks[(task_idx, 3)])
            input_offset = cute.arch.make_warp_uniform(mTasks[(task_idx, 4)])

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

            # A's logical layout supplies the HMMA register fragment shape. The
            # values themselves are gathered explicitly through the species
            # permutation below, so no route-sorted feature tensor is made.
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

            a_coords = cute.make_identity_tensor(a_template.shape)
            gA_coords = cute.local_tile(
                a_coords,
                self.cta_tiler,
                (0, 0, None, 0),
                proj=(1, None, 1),
            )
            tApA = thr_mma.partition_A(gA_coords)

            # Derive the accumulator fragment from a real FP32 memory tensor,
            # matching the qualified SM80 grouped mainloop. Coordinate tensors
            # describe ownership below, but are not valid inputs to
            # ``make_fragment_C`` in CuTe DSL.
            c_template = cute.make_tensor(
                mC_root.iterator,
                cute.make_layout(
                    (mC_root.shape[0], self.path_width, 1),
                    stride=(self.output_width, 1, 0),
                ),
            )
            gC_template = cute.local_tile(
                c_template,
                self.cta_tiler,
                (0, 0, None, 0),
                proj=(1, 1, None),
            )
            tCgC_template = thr_mma.partition_C(gC_template)
            accumulators = tiled_mma.make_fragment_C(tCgC_template)

            # Keep an independent coordinate partition in the epilogue copy
            # layout so each reordered value can be scattered through the
            # species permutation to its original row.
            c_coords = cute.make_identity_tensor((_TILE_M, self.path_width, 1))
            gC_coords = cute.local_tile(
                c_coords,
                self.cta_tiler,
                (0, 0, None, 0),
                proj=(1, 1, None),
            )
            tCpC_epilogue = thr_copy_c.partition_S(gC_coords)
            accumulators.fill(0.0)

            group_offset = group_idx * (self.path_width * self.path_width)
            aligned_group_offset = cute.assume(group_offset, divby=8)
            b_layout_root = cute.make_layout(
                (self.path_width, self.path_width),
                stride=(self.path_width, 1),
            )
            b0_view = cute.make_tensor(mB0.iterator + aligned_group_offset, b_layout_root)
            b1_view = cute.make_tensor(mB1.iterator + aligned_group_offset, b_layout_root)
            b2_view = cute.make_tensor(mB2.iterator + aligned_group_offset, b_layout_root)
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

            prefetch_count = min(_STAGES - 1, self.k_tile_count)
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
                a_coord_tile = tApA[(None, None, None, k_tile)]
                for value_idx in cutlass.range_constexpr(cute.size(tArA_raw)):
                    fragment_coord = cute.idx2crd(value_idx, tArA_raw.shape)
                    source_coord = a_coord_tile[fragment_coord]
                    value = cutlass.Float32(0.0)
                    original_row = cutlass.Int32(0)
                    if cutlass.const_expr(self.all_tiles_full):
                        original_row = mPermutation[sorted_start + source_coord[0]]
                        value = mA_root[
                            original_row,
                            input_offset + source_coord[1],
                            0,
                        ]
                    else:
                        if source_coord[0] < valid_rows:
                            original_row = mPermutation[sorted_start + source_coord[0]]
                            value = mA_root[
                                original_row,
                                input_offset + source_coord[1],
                                0,
                            ]
                    tArA_raw[fragment_coord] = value

                # Convert A while the matching B stage is in flight.
                for k_block in cutlass.range_constexpr(num_k_blocks):
                    a_coord = (None, None, k_block)
                    a_raw_slice = tArA_raw[a_coord]
                    a0_slice = tArA0[a_coord]
                    a1_slice = tArA1[a_coord]
                    a2_slice = tArA2[a_coord]
                    for pair_idx in cutlass.range_constexpr(cute.size(a0_slice) // 2):
                        value_idx0 = pair_idx * 2
                        value_idx1 = value_idx0 + 1
                        fragment_coord0 = cute.idx2crd(value_idx0, a0_slice.shape)
                        fragment_coord1 = cute.idx2crd(value_idx1, a0_slice.shape)
                        p00, p01, p10, p11, p20, p21 = split_fp32_pair(
                            a_raw_slice[fragment_coord0],
                            a_raw_slice[fragment_coord1],
                        )
                        a0_slice[fragment_coord0] = p00
                        a0_slice[fragment_coord1] = p01
                        a1_slice[fragment_coord0] = p10
                        a1_slice[fragment_coord1] = p11
                        a2_slice[fragment_coord0] = p20
                        a2_slice[fragment_coord1] = p21

                pending_groups = min(prefetch_count, self.k_tile_count - k_tile)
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

                # Every warp has consumed the current stage before it is reused.
                cute.arch.sync_threads()
                if next_k_tile < self.k_tile_count:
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
                    accumulate_bf16x6_tile(
                        tiled_mma,
                        accumulators,
                        tArA0[a_coord],
                        tArA1[a_coord],
                        tArA2[a_coord],
                        tCrB0[None, None, k_block],
                        tCrB1[None, None, k_block],
                        tCrB2[None, None, k_block],
                    )
                read_stage = (read_stage + 1) % _STAGES

            cute.arch.cp_async_wait_group(0)
            cute.arch.sync_threads()

            # Ampere's warp-MMA accumulator layout is not suitable for the
            # indexed scatter. First reorder through shared memory so each
            # thread owns adjacent channels, then scatter those scalar values
            # through the per-species row permutation.
            accumulators.store(accumulators.load())
            if cutlass.const_expr(self.path_width == _DEFAULT_PATH_WIDTH):
                cute.autovec_copy(accumulators, tCsC_mma)
            else:
                # CuTe cannot invert this tiled ComposedLayout for autovec.
                # The source and destination retain identical MMA-C ownership,
                # so store every static fragment coordinate directly.
                for value_idx in cutlass.range_constexpr(cute.size(accumulators)):
                    fragment_coord = cute.idx2crd(value_idx, accumulators.shape)
                    tCsC_mma[fragment_coord] = accumulators[fragment_coord]
            cute.arch.sync_threads()
            tCrC_epilogue = cute.make_fragment_like(tCsC_epilogue)
            cute.autovec_copy(tCsC_epilogue, tCrC_epilogue)
            for value_idx in cutlass.range_constexpr(cute.size(tCrC_epilogue)):
                fragment_coord = cute.idx2crd(value_idx, tCrC_epilogue.shape)
                coordinate_coord = cute.idx2crd(value_idx, tCpC_epilogue.shape)
                destination_coord = tCpC_epilogue[coordinate_coord]
                original_row = cutlass.Int32(0)
                if cutlass.const_expr(self.all_tiles_full):
                    original_row = mPermutation[sorted_start + destination_coord[0]]
                    mC_root[
                        original_row,
                        output_offset + destination_coord[1],
                        0,
                    ] = tCrC_epilogue[fragment_coord]
                else:
                    if destination_coord[0] < valid_rows:
                        original_row = mPermutation[sorted_start + destination_coord[0]]
                        mC_root[
                            original_row,
                            output_offset + destination_coord[1],
                            0,
                        ] = tCrC_epilogue[fragment_coord]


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
    if capability != (8, 0):
        return f"SM80 HMMA requires compute capability 8.0, found sm_{capability[0]}{capability[1]}"
    return None


def _validate_flattened_address_range(rows: int, width: int) -> None:
    if rows > _INT32_MAX // width:
        raise ValueError("source/output flattened address range exceeds int32")


def _compile_key(
    source3: torch.Tensor,
    b0_nkg: torch.Tensor,
    b1_nkg: torch.Tensor,
    b2_nkg: torch.Tensor,
    output3: torch.Tensor,
    permutation: torch.Tensor,
    tasks: torch.Tensor,
    *,
    block_k: int,
    all_tiles_full: bool,
    input_width: int,
    output_width: int,
    path_width: int,
) -> _CompileKey:
    index = source3.device.index
    if index is None:
        index = torch.cuda.current_device()
    tensors = (source3, b0_nkg, b1_nkg, b2_nkg, output3, permutation, tasks)
    return _CompileKey(
        device_index=index,
        architecture=torch.cuda.get_device_capability(index),
        all_tiles_full=all_tiles_full,
        block_k=block_k,
        group_count=int(b0_nkg.shape[2]),
        path_width=path_width,
        input_width=input_width,
        output_width=output_width,
        layouts=tuple(tuple(int(stride) for stride in tensor.stride()) for tensor in tensors),
    )


@cached_kernel(_CACHE, _LOCK)
def _get_compiled(key: _CompileKey) -> Any:
    dynamic_rows = cute.sym_int32()
    dynamic_tasks = cute.sym_int32()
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
    fake_permutation = make_fake_tensor(
        cutlass.Int32,
        (dynamic_rows,),
        key.layouts[5],
        assumed_align=4,
    )
    fake_tasks = make_fake_tensor(
        cutlass.Int32,
        (dynamic_tasks, _TASK_COLUMNS),
        key.layouts[6],
        assumed_align=_ALIGNMENT,
    )
    operation = _Sm80IndexedBF16x6Gemm(
        all_tiles_full=key.all_tiles_full,
        block_k=key.block_k,
        group_count=key.group_count,
        path_width=key.path_width,
        input_width=key.input_width,
        output_width=key.output_width,
    )
    compiled = compile_kernel(
        cute.compile,
        operation,
        fake_a,
        fake_b0,
        fake_b1,
        fake_b2,
        fake_c,
        fake_permutation,
        fake_tasks,
        stream=make_fake_stream(use_tvm_ffi_env_stream=False),
        options="--enable-tvm-ffi",
    )
    return compiled


def run_direction(
    source: torch.Tensor,
    weight_big_gnk: torch.Tensor,
    weight_small_gnk: torch.Tensor,
    permutation: torch.Tensor,
    tasks: torch.Tensor,
    *,
    block_k: int,
    output_width: int,
    path_width: int = _DEFAULT_PATH_WIDTH,
    all_tiles_full: bool = False,
    zero_initialize_output: bool = False,
) -> torch.Tensor:
    """Run one indexed BF16x6 forward or input-adjoint launch on SM80."""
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
    _validate_tensor(permutation, name="permutation", dtype=torch.int32, ndim=1)
    _validate_tensor(tasks, name="tasks", dtype=torch.int32, ndim=2)

    if source.requires_grad:
        raise ValueError("the CuTe direction input must be detached from autograd")
    if weight_big_gnk.requires_grad or weight_small_gnk.requires_grad:
        raise ValueError("BF16x6 packed weights must be frozen")
    if isinstance(block_k, bool) or not isinstance(block_k, int):
        raise TypeError("block_k must be an integer")
    if block_k not in _SUPPORTED_BLOCK_K:
        raise ValueError("SM80 indexed BF16x6 requires block_k=32")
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
    if not isinstance(all_tiles_full, bool):
        raise TypeError("all_tiles_full must be a bool")
    if not isinstance(zero_initialize_output, bool):
        raise TypeError("zero_initialize_output must be a bool")

    rows, input_width = (int(value) for value in source.shape)
    if rows <= 0:
        raise ValueError("source must contain at least one row")
    if input_width <= 0 or input_width % path_width:
        raise ValueError("source width must be a positive multiple of path_width")
    _validate_flattened_address_range(rows, max(input_width, output_width))

    if tuple(weight_big_gnk.shape[1:]) != (path_width, path_width):
        raise ValueError("weight_big_gnk must have shape [groups, path_width, path_width]")
    groups = int(weight_big_gnk.shape[0])
    if groups <= 0:
        raise ValueError("at least one packed weight group is required")
    maximum_packed_groups = _INT32_MAX // (path_width * path_width)
    if groups > maximum_packed_groups:
        raise ValueError("packed group count exceeds the safe int32 address range")
    expected_residual_shape = (2 * groups, path_width, path_width)
    if tuple(weight_small_gnk.shape) != expected_residual_shape:
        raise ValueError(
            f"weight_small_gnk must contain cat(p1, p2) with shape {list(expected_residual_shape)}"
        )
    if tuple(permutation.shape) != (rows,):
        raise ValueError(f"permutation must have shape [{rows}]")
    if int(tasks.shape[0]) <= 0 or tuple(tasks.shape[1:]) != (_TASK_COLUMNS,):
        raise ValueError("tasks must have non-empty shape [task_count, 5]")
    if int(tasks.shape[0]) > _INT32_MAX:
        raise ValueError("task count exceeds the int32 launch range")

    prepared = (weight_big_gnk, weight_small_gnk, permutation, tasks)
    if any(tensor.device != source.device for tensor in prepared):
        raise ValueError("source and all prepared tensors must share a CUDA device")
    for name, tensor, alignment in (
        ("source", source, _ALIGNMENT),
        ("weight_big_gnk", weight_big_gnk, _ALIGNMENT),
        ("weight_small_gnk", weight_small_gnk, _ALIGNMENT),
        ("permutation", permutation, 4),
        ("tasks", tasks, _ALIGNMENT),
    ):
        if tensor.data_ptr() % alignment:
            raise ValueError(f"{name} must be {alignment}-byte aligned")

    reason = _unavailable_reason(source.device)
    if reason is not None:
        raise RuntimeError(reason)

    output_factory = torch.zeros if zero_initialize_output else torch.empty
    output = output_factory((rows, output_width), dtype=torch.float32, device=source.device)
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
    key = _compile_key(
        source3,
        b0_nkg,
        b1_nkg,
        b2_nkg,
        output3,
        permutation,
        tasks,
        block_k=block_k,
        all_tiles_full=all_tiles_full,
        input_width=input_width,
        output_width=output_width,
        path_width=path_width,
    )

    with torch.cuda.device(source.device):
        compiled = _get_compiled(key)
        stream = current_cuda_stream_handle(source.device)
        compiled(
            source3,
            b0_nkg,
            b1_nkg,
            b2_nkg,
            output3,
            permutation,
            tasks,
            CUstream(stream),
        )
    return output


__all__ = ["CUTE_AVAILABLE", "run_direction"]
