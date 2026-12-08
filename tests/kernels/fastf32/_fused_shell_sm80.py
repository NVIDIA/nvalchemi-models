# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Test-only SM80 proof of one-launch model fusion around shared BF16x6.

The fixed operation mirrors the SM90 proof's model math while retaining the
real Ampere mainloop: three staged ``cp.async`` weight planes, register-sourced
BF16x6 HMMA, and the shared-memory output reorder required for coalesced stores.
It is deliberately outside the installed package and production dispatch.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass
from typing import Any

import torch

from nvalchemi_models._kernels.fastf32.bf16x6 import pack_bf16x6_weights

_TILE_M = 64
_TILE_N = 128
_TILE_K = 32
_FULL_K = 128
_STAGES = 3
_THREADS = 128
_ALIGNMENT = 16
INPUT_SCALE = 0.75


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
    device_index: int
    architecture: tuple[int, int]
    layouts: tuple[tuple[int, ...], ...]


_LOCK = threading.RLock()
_CACHE: dict[_CompileKey, Any] = {}


if CUTE_AVAILABLE:

    @cutlass.dsl_user_op
    def _silu(
        value: cutlass.Float32,
        *,
        loc: Any = None,
        ip: Any = None,
    ) -> cutlass.Float32:
        """Apply the model-owned SiLU epilogue in the caller's registers."""
        one = cutlass.Float32(1.0)
        sigmoid = one / (one + cute.math.exp(-value, loc=loc, ip=ip))
        return value * sigmoid

    class _Sm80ModelFusedShell:
        """One complete Ampere model-style kernel around shared BF16x6."""

        cta_tiler = (_TILE_M, _TILE_N, _TILE_K)
        k_tile_count = _FULL_K // _TILE_K

        def _make_smem_layout_b(self) -> tuple[cute.Layout, cute.Swizzle]:
            return make_bf16_smem_layout_b(_TILE_N, _TILE_K, _STAGES)

        def _make_gmem_tiled_copy_b(self) -> cute.TiledCopy:
            copy_bits = 128
            copy_elements = copy_bits // cutlass.BFloat16.width
            k_vectors = _TILE_K // copy_elements
            copy_atom = cute.make_copy_atom(
                cute.nvgpu.cpasync.CopyG2SOp(cache_mode=cute.nvgpu.LoadCacheMode.GLOBAL),
                cutlass.BFloat16,
                num_bits_per_copy=copy_bits,
            )
            thread_layout = cute.make_layout(
                (_THREADS // k_vectors, k_vectors),
                stride=(k_vectors, 1),
            )
            return cute.make_tiled_copy_tv(
                copy_atom,
                thread_layout,
                cute.make_layout((1, copy_elements)),
            )

        def _make_smem_layout_c(self) -> cute.ComposedLayout:
            outer = cute.make_layout((8, _TILE_N), stride=(_TILE_N, 1))
            atom = cute.make_composed_layout(cute.make_swizzle(3, 3, 4), 0, outer)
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
            return cute.make_tiled_copy_tv(
                copy_atom,
                thread_layout,
                cute.make_layout((1, copy_elements)),
            )

        @cute.jit
        def __call__(
            self,
            mA: cute.Tensor,
            mB0: cute.Tensor,
            mB1: cute.Tensor,
            mB2: cute.Tensor,
            mBias: cute.Tensor,
            mOutput: cute.Tensor,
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
            kernel = self.kernel(
                mA,
                mB0,
                mB1,
                mB2,
                mBias,
                mOutput,
                tiled_mma,
                tiled_copy_b,
                tiled_copy_c,
                tiled_copy_s2r_b,
                b_layout,
                b_swizzle,
                c_layout,
            )
            kernel.launch(
                grid=[1, 1, 1],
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
            mBias: cute.Tensor,
            mOutput: cute.Tensor,
            tiled_mma: cute.TiledMma,
            tiled_copy_b: cute.TiledCopy,
            tiled_copy_c: cute.TiledCopy,
            tiled_copy_s2r_b: cute.TiledCopy,
            b_layout: cute.Layout,
            b_swizzle: cute.Swizzle,
            c_layout: cute.ComposedLayout,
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

            gA = cute.local_tile(
                mA,
                self.cta_tiler,
                (0, 0, None, 0),
                proj=(1, None, 1),
            )
            tAgA = thr_mma.partition_A(gA)
            first_a_tile = tAgA[(None, None, None, 0)]
            tArA0 = tiled_mma.make_fragment_A(first_a_tile)
            tArA1 = tiled_mma.make_fragment_A(first_a_tile)
            tArA2 = tiled_mma.make_fragment_A(first_a_tile)
            tArA_raw = cute.make_rmem_tensor_like(tArA0, cutlass.Float32)
            num_k_blocks = cute.size(tArA0, mode=[2])

            gOutput = cute.local_tile(
                mOutput,
                self.cta_tiler,
                (0, 0, None, 0),
                proj=(1, 1, None),
            )
            output_coords = cute.make_identity_tensor(mOutput.shape)
            gOutputCoords = cute.local_tile(
                output_coords,
                self.cta_tiler,
                (0, 0, None, 0),
                proj=(1, 1, None),
            )
            tCpOutput = thr_mma.partition_C(gOutputCoords)
            tCgOutput = thr_copy_c.partition_D(gOutput)
            accumulators = tiled_mma.make_fragment_C(thr_mma.partition_C(gOutput))
            accumulators.fill(0.0)

            b_layout_root = cute.make_layout(
                (_TILE_N, _FULL_K),
                stride=(_FULL_K, 1),
            )
            b0_view = cute.make_tensor(mB0.iterator, b_layout_root)
            b1_view = cute.make_tensor(mB1.iterator, b_layout_root)
            b2_view = cute.make_tensor(mB2.iterator, b_layout_root)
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
                # Model-owned prologue: transform each loaded FP32 value in
                # registers, with no global [M,K] intermediate.
                a_tile = tAgA[(None, None, None, k_tile)]
                for value_idx in cutlass.range_constexpr(cute.size(tArA_raw)):
                    fragment_coord = cute.idx2crd(value_idx, tArA_raw.shape)
                    tArA_raw[fragment_coord] = a_tile[fragment_coord] * cutlass.Float32(INPUT_SCALE)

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

            # Model-owned epilogue runs before Ampere's required shared-memory
            # output reorder, then the final tensor is stored exactly once.
            accumulators.store(accumulators.load())
            for value_idx in cutlass.range_constexpr(cute.size(accumulators)):
                fragment_coord = cute.idx2crd(value_idx, accumulators.shape)
                channel = tCpOutput[fragment_coord][1]
                value = accumulators[fragment_coord] + mBias[channel]
                accumulators[fragment_coord] = _silu(value)

            cute.autovec_copy(accumulators, tCsC_mma)
            cute.arch.sync_threads()
            tCrC_epilogue = cute.make_fragment_like(tCsC_epilogue)
            cute.autovec_copy(tCsC_epilogue, tCrC_epilogue)
            cute.copy(tiled_copy_c, tCrC_epilogue, tCgOutput)
            cute.arch.sync_threads()


def _unavailable_reason(device: torch.device) -> str | None:
    if not CUTE_AVAILABLE:
        assert _IMPORT_ERROR is not None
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


def _validate_matrix(tensor: torch.Tensor, *, name: str) -> None:
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor")
    if tensor.dtype != torch.float32:
        raise TypeError(f"{name} must have dtype torch.float32")
    if not tensor.is_cuda:
        raise ValueError(f"{name} must be a CUDA tensor")
    if tensor.ndim != 2:
        raise ValueError(f"{name} must be rank 2")
    if not tensor.is_contiguous():
        raise ValueError(f"{name} must be contiguous")
    if tensor.data_ptr() % _ALIGNMENT:
        raise ValueError(f"{name} must be {_ALIGNMENT}-byte aligned")


def _compile_key(tensors: tuple[torch.Tensor, ...]) -> _CompileKey:
    device = tensors[0].device
    index = device.index
    if index is None:
        index = torch.cuda.current_device()
    return _CompileKey(
        device_index=index,
        architecture=torch.cuda.get_device_capability(index),
        layouts=tuple(tuple(int(stride) for stride in tensor.stride()) for tensor in tensors),
    )


def _get_compiled(key: _CompileKey) -> Any:
    with _LOCK:
        cached = _CACHE.get(key)
        if cached is not None:
            return cached

        fake_a = make_fake_tensor(
            cutlass.Float32,
            (_TILE_M, _FULL_K, 1),
            key.layouts[0],
            assumed_align=_ALIGNMENT,
        )
        fake_b0 = make_fake_tensor(
            cutlass.BFloat16,
            (_TILE_N, _FULL_K, 1),
            key.layouts[1],
            assumed_align=_ALIGNMENT,
        )
        fake_b1 = make_fake_tensor(
            cutlass.BFloat16,
            (_TILE_N, _FULL_K, 1),
            key.layouts[2],
            assumed_align=_ALIGNMENT,
        )
        fake_b2 = make_fake_tensor(
            cutlass.BFloat16,
            (_TILE_N, _FULL_K, 1),
            key.layouts[3],
            assumed_align=_ALIGNMENT,
        )
        fake_bias = make_fake_tensor(
            cutlass.Float32,
            (_TILE_N,),
            key.layouts[4],
            assumed_align=_ALIGNMENT,
        )
        fake_output = make_fake_tensor(
            cutlass.Float32,
            (_TILE_M, _TILE_N, 1),
            key.layouts[5],
            assumed_align=_ALIGNMENT,
        )
        compiled = cute.compile(
            _Sm80ModelFusedShell(),
            fake_a,
            fake_b0,
            fake_b1,
            fake_b2,
            fake_bias,
            fake_output,
            stream=make_fake_stream(use_tvm_ffi_env_stream=False),
            options="--enable-tvm-ffi",
        )
        _CACHE[key] = compiled
        return compiled


@dataclass(frozen=True, slots=True)
class PreparedFusedShellSM80:
    """Frozen test fixture whose warm ``run_into`` call launches one kernel."""

    weight_big: torch.Tensor
    weight_residuals: torch.Tensor
    bias: torch.Tensor

    def run_into(self, source: torch.Tensor, output: torch.Tensor) -> torch.Tensor:
        """Write the fused result into preallocated final output storage."""
        _validate_matrix(source, name="source")
        _validate_matrix(output, name="output")
        if tuple(source.shape) != (_TILE_M, _FULL_K):
            raise ValueError(f"source must have shape [{_TILE_M}, {_FULL_K}]")
        if tuple(output.shape) != (_TILE_M, _TILE_N):
            raise ValueError(f"output must have shape [{_TILE_M}, {_TILE_N}]")
        if source.device != self.bias.device or output.device != self.bias.device:
            raise ValueError("source, packed weights, bias, and output must share a device")

        reason = _unavailable_reason(source.device)
        if reason is not None:
            raise RuntimeError(reason)

        b1_gnk, b2_gnk = self.weight_residuals.split(1, dim=0)
        weight_shape = (_TILE_N, _FULL_K, 1)
        weight_stride = (_FULL_K, 1, _TILE_N * _FULL_K)
        b0 = self.weight_big.as_strided(weight_shape, weight_stride)
        b1 = b1_gnk.as_strided(weight_shape, weight_stride)
        b2 = b2_gnk.as_strided(weight_shape, weight_stride)
        source3 = source.as_strided(
            (_TILE_M, _FULL_K, 1),
            (*source.stride(), 0),
        )
        output3 = output.as_strided(
            (_TILE_M, _TILE_N, 1),
            (*output.stride(), 0),
        )
        tensors = (source3, b0, b1, b2, self.bias, output3)
        key = _compile_key(tensors)
        with torch.cuda.device(source.device):
            compiled = _get_compiled(key)
            stream = torch.cuda.current_stream(source.device)
            compiled(*tensors, CUstream(stream.cuda_stream))
        return output

    def __call__(self, source: torch.Tensor) -> torch.Tensor:
        """Allocate only the final output, then execute the fused shell."""
        output = torch.empty(
            (_TILE_M, _TILE_N),
            dtype=torch.float32,
            device=source.device,
        )
        return self.run_into(source, output)


def prepare_fused_shell_sm80(
    weight: torch.Tensor,
    bias: torch.Tensor,
) -> PreparedFusedShellSM80:
    """Pack a fixed logical ``[K,N]`` weight for the test-only fused kernel."""
    _validate_matrix(weight, name="weight")
    if tuple(weight.shape) != (_FULL_K, _TILE_N):
        raise ValueError(f"weight must have shape [{_FULL_K}, {_TILE_N}]")
    if weight.requires_grad:
        raise ValueError("weight must be frozen")
    if not isinstance(bias, torch.Tensor):
        raise TypeError("bias must be a torch.Tensor")
    if bias.dtype != torch.float32:
        raise TypeError("bias must have dtype torch.float32")
    if not bias.is_cuda or bias.device != weight.device:
        raise ValueError("bias and weight must share a CUDA device")
    if bias.ndim != 1 or tuple(bias.shape) != (_TILE_N,):
        raise ValueError(f"bias must have shape [{_TILE_N}]")
    if bias.requires_grad:
        raise ValueError("bias must be frozen")

    with torch.inference_mode(False):
        packed = pack_bf16x6_weights(
            weight.transpose(0, 1).contiguous().unsqueeze(0),
            name="fused-shell weight",
        )
        packed_bias = bias.contiguous().clone()
    return PreparedFusedShellSM80(
        weight_big=packed.leading,
        weight_residuals=packed.residuals,
        bias=packed_bias,
    )


__all__ = (
    "CUTE_AVAILABLE",
    "INPUT_SCALE",
    "PreparedFusedShellSM80",
    "prepare_fused_shell_sm80",
)
