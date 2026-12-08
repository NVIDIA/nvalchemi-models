# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exact-K64 BF16x6 radial projection kernels for qualified MACE shapes on SM80.

The model-facing packing, guards, autograd, and adapter are shared with SM90.
This file supplies only the Ampere dense rectangular mainloop:

* forward: ``[M, 64] @ [64, N] -> [M, N]`` with BM64 x BN128 x BK32;
* input dX: ``[M, N] @ [N, 64] -> [M, 64]`` with BM64 x BN64 x BK32.

Activations are split in registers. Three pre-split BF16 weight planes use a
three-stage ``cp.async`` ring and the shared six-product HMMA composition.
Outputs remain FP32, M is symbolic, and no padded K/N tensor is materialized.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass
from typing import Any, Literal

import torch

from nvalchemi_models._kernels.fastf32.runtime import (
    cached_kernel,
    compile_kernel,
    current_cuda_stream_handle,
)
from nvalchemi_models._kernels.fastf32.validation import (
    TENSOR_ALIGNMENT as _ALIGNMENT,
)
from nvalchemi_models._kernels.fastf32.validation import (
    cuda_autocast_enabled,
)
from nvalchemi_models.models.mace._kernels.radial.exact_k64 import shapes
from nvalchemi_models.models.mace._kernels.radial.exact_k64._launch import (
    _as_rank3,
    _validate_activation,
    _validate_flattened_range,
    _validate_planes,
)

BACKEND = "mace_bf16x6_exact_k64_hmma_cpasync_sm80"

_TILE_M = 64
_FORWARD_TILE_N = 128
_DX_TILE_N = 64
_BLOCK_K = 32
_STAGES = 3
_THREADS = 128

_Direction = Literal["forward", "dx"]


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
except Exception as exc:  # pragma: no cover - optional A100 dependency
    CUTE_AVAILABLE = False
    _IMPORT_ERROR: Exception | None = exc
else:
    CUTE_AVAILABLE = True
    _IMPORT_ERROR = None


@dataclass(frozen=True, slots=True)
class _CompileKey:
    """Static choices affecting one compiled SM80 TVM-FFI artifact."""

    direction: _Direction
    device_index: int
    architecture: tuple[int, int]
    input_width: int
    output_width: int
    tile_n: int
    layouts: tuple[tuple[int, ...], ...]


_LOCK = threading.RLock()
_CACHE: dict[_CompileKey, Any] = {}


if CUTE_AVAILABLE:

    class _Sm80ExactK64BF16x6:
        """Dense rectangular BF16x6 GEMM using Ampere warp HMMA."""

        def __init__(
            self,
            *,
            input_width: int,
            output_width: int,
            tile_n: int,
        ) -> None:
            self.input_width = input_width
            self.output_width = output_width
            self.tile_n = tile_n
            self.cta_tiler = (_TILE_M, tile_n, _BLOCK_K)
            self.k_tile_count = input_width // _BLOCK_K
            self.output_tile_count = output_width // tile_n

        def _make_smem_layout_b(self) -> tuple[cute.Layout, cute.Swizzle]:
            return make_bf16_smem_layout_b(self.tile_n, _BLOCK_K, _STAGES)

        def _make_gmem_tiled_copy_b(self) -> cute.TiledCopy:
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
            return cute.make_tiled_copy_tv(copy_atom, thread_layout, value_layout)

        def _make_smem_layout_c(self) -> cute.ComposedLayout:
            outer = cute.make_layout((8, self.tile_n), stride=(self.tile_n, 1))
            atom = cute.make_composed_layout(cute.make_swizzle(3, 3, 4), 0, outer)
            return cute.tile_to_shape(atom, (_TILE_M, self.tile_n), (0, 1))

        def _make_gmem_tiled_copy_c(self) -> cute.TiledCopy:
            copy_bits = 128
            copy_elements = copy_bits // cutlass.Float32.width
            n_vectors = self.tile_n // copy_elements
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
            return cute.make_tiled_copy_tv(copy_atom, thread_layout, value_layout)

        @cute.jit
        def __call__(
            self,
            mA: cute.Tensor,
            mB0: cute.Tensor,
            mB1: cute.Tensor,
            mB2: cute.Tensor,
            mC: cute.Tensor,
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
                    cute.struct.MemRange[cutlass.BFloat16, cute.cosize(b_layout)],
                    16,
                ]
                b1: cute.struct.Align[
                    cute.struct.MemRange[cutlass.BFloat16, cute.cosize(b_layout)],
                    16,
                ]
                b2: cute.struct.Align[
                    cute.struct.MemRange[cutlass.BFloat16, cute.cosize(b_layout)],
                    16,
                ]

            @cute.struct
            class SharedStorageC:
                c: cute.struct.Align[
                    cute.struct.MemRange[cutlass.Float32, cute.cosize(c_layout)],
                    16,
                ]

            self.shared_storage_b = SharedStorageB
            self.shared_storage_c = SharedStorageC
            self.kernel(
                mA,
                mB0,
                mB1,
                mB2,
                mC,
                tiled_mma,
                tiled_copy_b,
                tiled_copy_c,
                tiled_copy_s2r_b,
                b_layout,
                b_swizzle,
                c_layout,
            ).launch(
                grid=(
                    self.output_tile_count,
                    cute.ceil_div(mC.shape[0], _TILE_M),
                    1,
                ),
                block=[_THREADS, 1, 1],
                stream=stream,
            )

        @cute.kernel
        def kernel(
            self,
            mA: cute.Tensor,
            mB0: cute.Tensor,
            mB1: cute.Tensor,
            mB2: cute.Tensor,
            mC: cute.Tensor,
            tiled_mma: cute.TiledMma,
            tiled_copy_b: cute.TiledCopy,
            tiled_copy_c: cute.TiledCopy,
            tiled_copy_s2r_b: cute.TiledCopy,
            b_layout: cute.Layout,
            b_swizzle: cute.Swizzle,
            c_layout: cute.ComposedLayout,
        ) -> None:
            tidx, _, _ = cute.arch.thread_idx()
            output_tile, row_tile, _ = cute.arch.block_idx()
            output_tile = cute.arch.make_warp_uniform(output_tile)
            row_tile = cute.arch.make_warp_uniform(row_tile)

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

            thr_copy_b = tiled_copy_b.get_slice(tidx)
            tBsB0 = thr_copy_b.partition_D(sB0)
            tBsB1 = thr_copy_b.partition_D(sB1)
            tBsB2 = thr_copy_b.partition_D(sB2)

            gA = cute.local_tile(
                mA,
                self.cta_tiler,
                (row_tile, 0, None, 0),
                proj=(1, None, 1),
            )
            tAgA = thr_mma.partition_A(gA)
            first_a_tile = tAgA[(None, None, None, 0)]
            tArA0 = tiled_mma.make_fragment_A(first_a_tile)
            tArA1 = tiled_mma.make_fragment_A(first_a_tile)
            tArA2 = tiled_mma.make_fragment_A(first_a_tile)
            tArA_raw = cute.make_rmem_tensor_like(tArA0, cutlass.Float32)
            num_k_blocks = cute.size(tArA0, mode=[2])

            a_coords = cute.make_identity_tensor(mA.shape)
            gA_coords = cute.local_tile(
                a_coords,
                self.cta_tiler,
                (row_tile, 0, None, 0),
                proj=(1, None, 1),
            )
            tApA = thr_mma.partition_A(gA_coords)

            gC = cute.local_tile(
                mC,
                self.cta_tiler,
                (row_tile, output_tile, None, 0),
                proj=(1, 1, None),
            )
            tCgC_mma = thr_mma.partition_C(gC)
            accumulators = tiled_mma.make_fragment_C(tCgC_mma)
            accumulators.fill(0.0)

            tCsC_mma = thr_mma.partition_C(sC)
            thr_copy_c = tiled_copy_c.get_slice(tidx)
            tCsC_epilogue = thr_copy_c.partition_S(sC)

            b_offset = output_tile * self.tile_n * self.input_width
            aligned_b_offset = cute.assume(b_offset, divby=8)
            b_root_layout = cute.make_layout(
                (self.tile_n, self.input_width),
                stride=(self.input_width, 1),
            )
            b0_view = cute.make_tensor(mB0.iterator + aligned_b_offset, b_root_layout)
            b1_view = cute.make_tensor(mB1.iterator + aligned_b_offset, b_root_layout)
            b2_view = cute.make_tensor(mB2.iterator + aligned_b_offset, b_root_layout)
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

            input_row_tiles = cute.ceil_div(mA.shape[0], _TILE_M)
            next_k_tile = prefetch_count
            read_stage = 0
            write_stage = prefetch_count % _STAGES
            for k_tile in cutlass.range_constexpr(self.k_tile_count):
                if row_tile >= input_row_tiles - 1:
                    tArA_raw.fill(0.0)
                    a_tile = tAgA[(None, None, None, k_tile)]
                    a_coord_tile = tApA[(None, None, None, k_tile)]
                    for value_idx in cutlass.range_constexpr(cute.size(tArA_raw)):
                        fragment_coord = cute.idx2crd(value_idx, tArA_raw.shape)
                        global_coord = a_coord_tile[fragment_coord]
                        if global_coord[0] < mA.shape[0]:
                            tArA_raw[fragment_coord] = a_tile[fragment_coord]
                else:
                    tArA_raw.store(tAgA[(None, None, None, k_tile)].load())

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

            accumulators.store(accumulators.load())
            if cutlass.const_expr(self.tile_n == _DX_TILE_N):
                # The qualified BN128 accumulator reorder uses a composed
                # layout that is not invertible for BN64 in this CuTe build.
                # dX owns exactly 64 destination columns, so store its MMA
                # fragment directly with only the symbolic row predicate.
                c_coords = cute.make_identity_tensor(mC.shape)
                gC_coords = cute.local_tile(
                    c_coords,
                    self.cta_tiler,
                    (row_tile, output_tile, None, 0),
                    proj=(1, 1, None),
                )
                tCpC = thr_mma.partition_C(gC_coords)
                for value_idx in cutlass.range_constexpr(cute.size(accumulators)):
                    fragment_coord = cute.idx2crd(value_idx, accumulators.shape)
                    global_coord = tCpC[fragment_coord]
                    if global_coord[0] < mC.shape[0]:
                        tCgC_mma[fragment_coord] = accumulators[fragment_coord]
            else:
                cute.autovec_copy(accumulators, tCsC_mma)
                cute.arch.sync_threads()
                tCrC_epilogue = cute.make_fragment_like(tCsC_epilogue)
                cute.autovec_copy(tCsC_epilogue, tCrC_epilogue)
                tCgC_epilogue = thr_copy_c.partition_D(gC)

                c_coords = cute.make_identity_tensor(mC.shape)
                gC_coords = cute.local_tile(
                    c_coords,
                    self.cta_tiler,
                    (row_tile, output_tile, None, 0),
                    proj=(1, 1, None),
                )
                tCcC_epilogue = thr_copy_c.partition_S(gC_coords)
                tCpC_epilogue = cute.make_rmem_tensor(
                    cute.make_layout(
                        (
                            tCgC_epilogue.shape[0][1],
                            cute.size(tCgC_epilogue, mode=[1]),
                            cute.size(tCgC_epilogue, mode=[2]),
                        ),
                        stride=(cute.size(tCgC_epilogue, mode=[1]), 1, 0),
                    ),
                    cutlass.Boolean,
                )
                for rest_v in range(tCpC_epilogue.shape[0]):
                    for m_idx in range(tCpC_epilogue.shape[1]):
                        tCpC_epilogue[rest_v, m_idx, 0] = cute.elem_less(
                            tCcC_epilogue[(0, rest_v), m_idx, 0][0],
                            mC.shape[0],
                        )
                for _rest_v in range(tCpC_epilogue.shape[0]):
                    for n_idx in range(tCpC_epilogue.shape[2]):
                        cute.copy(
                            tiled_copy_c,
                            tCrC_epilogue[None, None, n_idx],
                            tCgC_epilogue[None, None, n_idx],
                            pred=tCpC_epilogue[None, None, n_idx],
                        )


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


def _compile_key(
    direction: _Direction,
    source3: torch.Tensor,
    planes3: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    output3: torch.Tensor,
    *,
    tile_n: int,
) -> _CompileKey:
    index = source3.device.index
    if index is None:
        index = torch.cuda.current_device()
    tensors = (source3, *planes3, output3)
    return _CompileKey(
        direction=direction,
        device_index=index,
        architecture=torch.cuda.get_device_capability(index),
        input_width=int(source3.shape[1]),
        output_width=int(output3.shape[1]),
        tile_n=tile_n,
        layouts=tuple(tuple(int(stride) for stride in tensor.stride()) for tensor in tensors),
    )


@cached_kernel(_CACHE, _LOCK)
def _get_compiled(key: _CompileKey) -> Any:
    dynamic_input_rows = cute.sym_int32()
    dynamic_output_rows = cute.sym_int32()
    fake_a = make_fake_tensor(
        cutlass.Float32,
        (dynamic_input_rows, key.input_width, 1),
        key.layouts[0],
        assumed_align=_ALIGNMENT,
    )
    fake_planes = tuple(
        make_fake_tensor(
            cutlass.BFloat16,
            (key.output_width, key.input_width, 1),
            layout,
            assumed_align=_ALIGNMENT,
        )
        for layout in key.layouts[1:4]
    )
    fake_c = make_fake_tensor(
        cutlass.Float32,
        (dynamic_output_rows, key.output_width, 1),
        key.layouts[4],
        assumed_align=_ALIGNMENT,
    )
    operation = _Sm80ExactK64BF16x6(
        input_width=key.input_width,
        output_width=key.output_width,
        tile_n=key.tile_n,
    )
    compiled = compile_kernel(
        cute.compile,
        operation,
        fake_a,
        *fake_planes,
        fake_c,
        stream=make_fake_stream(use_tvm_ffi_env_stream=False),
        options="--enable-tvm-ffi",
    )
    return compiled


def _run(
    direction: _Direction,
    source: torch.Tensor,
    planes: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    *,
    input_width: int,
    output_width: int,
    tile_n: int,
) -> torch.Tensor:
    if cuda_autocast_enabled():
        raise RuntimeError("CUDA autocast must be disabled for exact-K64 BF16x6")
    rows = _validate_activation(source, name=direction, width=input_width)
    _validate_planes(planes, shape=(output_width, input_width), device=source.device)
    _validate_flattened_range(rows, input_width, output_width)
    reason = _unavailable_reason(source.device)
    if reason is not None:
        raise RuntimeError(reason)

    output = torch.empty(
        (rows, output_width),
        dtype=torch.float32,
        device=source.device,
    )
    source3 = _as_rank3(source.detach())
    planes3 = tuple(_as_rank3(plane) for plane in planes)
    output3 = _as_rank3(output)
    key = _compile_key(direction, source3, planes3, output3, tile_n=tile_n)

    with torch.cuda.device(source.device):
        compiled = _get_compiled(key)
        stream = current_cuda_stream_handle(source.device)
        compiled(source3, *planes3, output3, CUstream(stream))
    return output


def run_forward(
    source: torch.Tensor,
    weight_p0: torch.Tensor,
    weight_p1: torch.Tensor,
    weight_p2: torch.Tensor,
) -> torch.Tensor:
    """Run exact ``[M,64] @ [64,N]`` BF16x6 on SM80."""
    if not isinstance(weight_p0, torch.Tensor) or weight_p0.ndim != 2:
        raise ValueError("weight_p0 must have shape [output_width, 64]")
    output_width = int(weight_p0.shape[0])
    if output_width not in shapes.SUPPORTED_OUTPUT_WIDTHS:
        choices = ", ".join(str(width) for width in sorted(shapes.SUPPORTED_OUTPUT_WIDTHS))
        raise ValueError(f"forward output width must be one of: {choices}")
    return _run(
        "forward",
        source,
        (weight_p0, weight_p1, weight_p2),
        input_width=shapes.INPUT_WIDTH,
        output_width=output_width,
        tile_n=_FORWARD_TILE_N,
    )


def run_dx(
    grad_output: torch.Tensor,
    weight_p0: torch.Tensor,
    weight_p1: torch.Tensor,
    weight_p2: torch.Tensor,
) -> torch.Tensor:
    """Run exact ``[M,N] @ [N,64]`` BF16x6 input adjoint on SM80."""
    if not isinstance(grad_output, torch.Tensor) or grad_output.ndim != 2:
        raise ValueError("grad_output must have shape [rows, output_width]")
    input_width = int(grad_output.shape[1])
    if input_width not in shapes.SUPPORTED_OUTPUT_WIDTHS:
        choices = ", ".join(str(width) for width in sorted(shapes.SUPPORTED_OUTPUT_WIDTHS))
        raise ValueError(f"dX input width must be one of: {choices}")
    return _run(
        "dx",
        grad_output,
        (weight_p0, weight_p1, weight_p2),
        input_width=input_width,
        output_width=shapes.INPUT_WIDTH,
        tile_n=_DX_TILE_N,
    )


__all__ = (
    "BACKEND",
    "CUTE_AVAILABLE",
    "run_dx",
    "run_forward",
)
