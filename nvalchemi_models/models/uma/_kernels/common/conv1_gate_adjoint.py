# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Architecture-neutral matched adjoint for UMA Conv1's fused gate."""

from __future__ import annotations

import threading
from dataclasses import dataclass
from typing import Any

import torch

from nvalchemi_models._kernels.fastf32._compilation import compile_kernel
from nvalchemi_models._kernels.fastf32.runtime import (
    _ALIGNMENT,
    CUTE_AVAILABLE,
    _validate_tensor,
)
from nvalchemi_models._kernels.fastf32.runtime import (
    _unavailable_reason as _common_unavailable_reason,
)
from nvalchemi_models.models.uma._kernels.spec import UMA_S, UMASpec, canonicalize_uma_spec

_PATH_WIDTH = 128
_THREADS = 256
_ROWS_PER_CTA = _THREADS // _PATH_WIDTH


if CUTE_AVAILABLE:
    try:
        import cutlass
        import cutlass.cute as cute
        from cuda.bindings.driver import CUstream
        from cutlass.cute.runtime import make_fake_stream, make_fake_tensor
    except Exception as exc:  # pragma: no cover - optional GPU dependency
        _IMPORT_ERROR: Exception | None = exc
    else:
        _IMPORT_ERROR = None
        from cutlass.memory import SmemAllocator

        from .row_scaling import row_scale_from_amax
else:
    _IMPORT_ERROR = None


@dataclass(frozen=True, slots=True)
class _CompileKey:
    device_index: int
    architecture: tuple[int, int]
    spec_key: str
    layouts: tuple[tuple[int, ...], ...]


_LOCK = threading.RLock()
_CACHE: dict[_CompileKey, Any] = {}


def _validate_spec(spec: UMASpec) -> UMASpec:
    spec = canonicalize_uma_spec(spec)
    if spec.mmax != 2:
        raise ValueError("the three-matrix Conv1 gate adjoint requires mmax=2")
    return spec


if CUTE_AVAILABLE and _IMPORT_ERROR is None:

    class _UMASConv1GateAdjoint:
        """Materialize GateActivation's complete raw adjoint in one launch."""

        def __init__(self, spec: UMASpec, emit_row_scale: bool = False) -> None:
            self.emit_row_scale = emit_row_scale
            self.lmax = spec.lmax
            self.activated_blocks = spec.reduced_rows
            self.gate_index = spec.conv1_gate_index
            self.m_row_counts = spec.m_row_counts
            self.m_row_offsets = spec.m_row_offsets

        @cute.jit
        def __call__(
            self,
            mGrad: cute.Tensor,
            mOutput: cute.Tensor,
            mAux: cute.Tensor,
            mRaw0: cute.Tensor,
            mRaw1: cute.Tensor,
            mRaw2: cute.Tensor,
            stream: CUstream,
            mRowScale=None,
        ) -> None:
            self.kernel(
                mGrad,
                mOutput,
                mAux,
                mRaw0,
                mRaw1,
                mRaw2,
                mRowScale,
            ).launch(
                grid=[cute.ceil_div(mGrad.shape[0], 2), 1, 1],
                block=[256, 1, 1],
                stream=stream,
            )

        @cute.kernel
        def kernel(
            self,
            mGrad: cute.Tensor,
            mOutput: cute.Tensor,
            mAux: cute.Tensor,
            mRaw0: cute.Tensor,
            mRaw1: cute.Tensor,
            mRaw2: cute.Tensor,
            mRowScale,
        ) -> None:
            tidx, _, _ = cute.arch.thread_idx()
            bidx, _, _ = cute.arch.block_idx()
            local_row = tidx // _PATH_WIDTH
            row = bidx * 2 + local_row
            channel = tidx - local_row * _PATH_WIDTH
            row_max_bits = cutlass.Uint32(0)
            if cutlass.const_expr(self.emit_row_scale):
                sMax = SmemAllocator().allocate_tensor(cutlass.Uint32, cute.make_layout((8,)), 16)
            if row < mGrad.shape[0]:
                gradients = cute.make_rmem_tensor(
                    cute.make_layout((self.activated_blocks,)),
                    cutlass.Float32,
                )
                for block in cutlass.range_constexpr(self.activated_blocks):
                    gradients[block] = mGrad[(row, block * _PATH_WIDTH + channel, 0)]

                # Each thread owns one row/channel pair, so all contributions to
                # every sigmoid gate are reduced deterministically in registers.
                for gate_block in cutlass.range_constexpr(self.lmax):
                    gate_gradient = cutlass.Float32(0.0)
                    for block in cutlass.range_constexpr(1, self.activated_blocks):
                        if cutlass.const_expr(self.gate_index[block - 1] == gate_block):
                            gate_gradient += (
                                gradients[block] * mOutput[(row, block * _PATH_WIDTH + channel, 0)]
                            )
                    gate = mAux[(row, gate_block * _PATH_WIDTH + channel, 0)]
                    raw_gate = gate_gradient * (cutlass.Float32(1.0) - gate)
                    mRaw0[(row, gate_block * _PATH_WIDTH + channel, 0)] = raw_gate
                    if cutlass.const_expr(self.emit_row_scale):
                        row_max_bits = cutlass.max(
                            row_max_bits,
                            raw_gate.bitcast(cutlass.Uint32) & cutlass.Uint32(0x7FFFFFFF),
                        )

                # The scalar value uses SiLU; every other value uses its saved
                # sigmoid gate. Raw M-major rows follow the same order as output.
                raw_scalar = gradients[0] * mAux[(row, self.lmax * _PATH_WIDTH + channel, 0)]
                mRaw0[(row, self.lmax * _PATH_WIDTH + channel, 0)] = raw_scalar
                if cutlass.const_expr(self.emit_row_scale):
                    row_max_bits = cutlass.max(
                        row_max_bits,
                        raw_scalar.bitcast(cutlass.Uint32) & cutlass.Uint32(0x7FFFFFFF),
                    )
                for block in cutlass.range_constexpr(1, self.activated_blocks):
                    gate_block = self.gate_index[block - 1]
                    value = gradients[block] * mAux[(row, gate_block * _PATH_WIDTH + channel, 0)]
                    if cutlass.const_expr(self.emit_row_scale):
                        row_max_bits = cutlass.max(
                            row_max_bits, value.bitcast(cutlass.Uint32) & cutlass.Uint32(0x7FFFFFFF)
                        )
                    if cutlass.const_expr(block < self.m_row_counts[0]):
                        raw_block = self.lmax + block
                        mRaw0[(row, raw_block * _PATH_WIDTH + channel, 0)] = value
                    elif cutlass.const_expr(block < self.m_row_offsets[2]):
                        raw_block = block - self.m_row_offsets[1]
                        mRaw1[(row, raw_block * _PATH_WIDTH + channel, 0)] = value
                    else:
                        raw_block = block - self.m_row_offsets[2]
                        mRaw2[(row, raw_block * _PATH_WIDTH + channel, 0)] = value

            if cutlass.const_expr(self.emit_row_scale):
                for offset in (16, 8, 4, 2, 1):
                    row_max_bits = cutlass.max(
                        row_max_bits, cute.arch.shuffle_sync_bfly(row_max_bits, offset=offset)
                    )
                if tidx % 32 == 0:
                    sMax[tidx // 32] = row_max_bits
                cute.arch.sync_threads()
                if channel == 0 and row < mGrad.shape[0]:
                    edge_max = cutlass.Uint32(0)
                    for w in cutlass.range_constexpr(4):
                        edge_max = cutlass.max(edge_max, sMax[local_row * 4 + w])
                    mRowScale[row] = row_scale_from_amax(edge_max.bitcast(cutlass.Float32))


def _unavailable_reason(device: torch.device) -> str | None:
    reason = _common_unavailable_reason(device)
    if reason is not None:
        return reason
    if _IMPORT_ERROR is not None:
        return f"CuTe gate imports failed: {type(_IMPORT_ERROR).__name__}: {_IMPORT_ERROR}"
    return None


def _device_index(device: torch.device) -> int:
    index = device.index
    if index is None:
        index = torch.cuda.current_device()
    return index


def _validate_alignment(tensor: torch.Tensor, *, name: str) -> None:
    if tensor.data_ptr() % _ALIGNMENT:
        raise ValueError(f"{name} storage must be {_ALIGNMENT}-byte aligned")


def _validate_row_tensors(
    tensors: tuple[tuple[str, torch.Tensor, int], ...],
) -> tuple[int, torch.device]:
    rows: int | None = None
    device: torch.device | None = None
    for name, tensor, width in tensors:
        _validate_tensor(tensor, name=name, dtype=torch.float32, ndim=2)
        _validate_alignment(tensor, name=name)
        if tensor.requires_grad:
            raise ValueError(f"{name} must be detached from autograd")
        observed_rows, observed_width = (int(value) for value in tensor.shape)
        if observed_rows <= 0:
            raise ValueError(f"{name} must contain at least one row")
        if observed_width != width:
            raise ValueError(f"{name} must have shape [rows, {width}]")
        if rows is None:
            rows = observed_rows
            device = tensor.device
        elif observed_rows != rows:
            raise ValueError("all Conv1 gate tensors must share a row count")
        if tensor.device != device:
            raise ValueError("all Conv1 gate tensors must share a CUDA device")

    assert rows is not None  # noqa: S101 - Nonempty validated tensor tuple establishes rows/device.
    assert device is not None  # noqa: S101 - Nonempty validated tensor tuple establishes rows/device.
    return rows, device


def _tensor3(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.detach().as_strided(
        (*tensor.shape, 1),
        (*tensor.stride(), 0),
    )


def _compile_key(tensors: tuple[torch.Tensor, ...], spec: UMASpec) -> _CompileKey:
    device = tensors[0].device
    index = _device_index(device)
    return _CompileKey(
        device_index=index,
        architecture=torch.cuda.get_device_capability(index),
        spec_key=spec.key,
        layouts=tuple(tuple(int(stride) for stride in tensor.stride()) for tensor in tensors),
    )


def _fake_tensor(
    shape: tuple[Any, ...],
    strides: tuple[int, ...],
) -> Any:
    return make_fake_tensor(
        cutlass.Float32,
        shape,
        strides,
        assumed_align=_ALIGNMENT,
    )


def _get_compiled(key: _CompileKey) -> Any:
    with _LOCK:
        cached = _CACHE.get(key)
        if cached is not None:
            return cached

        rows = cute.sym_int32()
        from nvalchemi_models.models.uma._kernels.spec import get_uma_spec

        spec = get_uma_spec(key.spec_key)
        widths = (
            spec.conv1_activated_width,
            spec.conv1_activated_width,
            spec.conv1_auxiliary_width,
            *spec.conv1_raw_output_widths,
        )
        emit_row_scale = len(key.layouts) == 7
        operation = _UMASConv1GateAdjoint(spec, emit_row_scale=emit_row_scale)
        fake_tensors = tuple(
            _fake_tensor(
                (rows, width, 1),
                key.layouts[index],
            )
            for index, width in enumerate(widths)
        )
        compiled = compile_kernel(
            cute.compile,
            operation,
            *fake_tensors,
            stream=make_fake_stream(use_tvm_ffi_env_stream=False),
            mRowScale=_fake_tensor((rows,), (1,)) if emit_row_scale else None,
            options="--enable-tvm-ffi",
        )
        _CACHE[key] = compiled
        return compiled


def run_conv1_gate_adjoint_out(
    grad_output: torch.Tensor,
    output: torch.Tensor,
    auxiliary: torch.Tensor,
    raw0: torch.Tensor,
    raw1: torch.Tensor,
    raw2: torch.Tensor,
    *,
    spec: UMASpec = UMA_S,
    row_scale: torch.Tensor | None = None,
) -> None:
    """Materialize GateActivation's raw adjoint into caller-owned buffers."""
    spec = _validate_spec(spec)
    _, device = _validate_row_tensors(
        (
            ("grad_output", grad_output, spec.conv1_activated_width),
            ("output", output, spec.conv1_activated_width),
            ("auxiliary", auxiliary, spec.conv1_auxiliary_width),
            ("raw0", raw0, spec.conv1_raw_output_widths[0]),
            ("raw1", raw1, spec.conv1_raw_output_widths[1]),
            ("raw2", raw2, spec.conv1_raw_output_widths[2]),
        )
    )
    reason = _unavailable_reason(device)
    if reason is not None:
        raise RuntimeError(reason)

    runtime_tensors = tuple(
        _tensor3(tensor) for tensor in (grad_output, output, auxiliary, raw0, raw1, raw2)
    )
    if row_scale is not None:
        _validate_tensor(row_scale, name="row_scale", dtype=torch.float32, ndim=1)
        _validate_alignment(row_scale, name="row_scale")
        if (
            row_scale.device != device
            or row_scale.shape != (grad_output.shape[0],)
            or not row_scale.is_contiguous()
        ):
            raise ValueError("row_scale must be contiguous FP32[rows] on the input device")
    key = _compile_key(runtime_tensors + ((row_scale,) if row_scale is not None else ()), spec)
    with torch.cuda.device(device):
        compiled = _get_compiled(key)
        stream = torch.cuda.current_stream(device)
        if row_scale is None:
            compiled(*runtime_tensors, CUstream(stream.cuda_stream))
        else:
            compiled(*runtime_tensors, CUstream(stream.cuda_stream), row_scale)


def run_conv1_gate_adjoint(
    grad_output: torch.Tensor,
    output: torch.Tensor,
    auxiliary: torch.Tensor,
    *,
    spec: UMASpec = UMA_S,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Allocate and return the three raw Conv1 gradient matrices."""
    spec = _validate_spec(spec)
    rows, device = _validate_row_tensors(
        (
            ("grad_output", grad_output, spec.conv1_activated_width),
            ("output", output, spec.conv1_activated_width),
            ("auxiliary", auxiliary, spec.conv1_auxiliary_width),
        )
    )
    element_counts = tuple(rows * width for width in spec.conv1_raw_output_widths)
    storage = torch.empty(
        (sum(element_counts),),
        dtype=torch.float32,
        device=device,
    )
    raw0, raw1, raw2 = (
        part.view(rows, width)
        for part, width in zip(
            storage.split(element_counts),
            spec.conv1_raw_output_widths,
            strict=True,
        )
    )
    run_conv1_gate_adjoint_out(
        grad_output,
        output,
        auxiliary,
        raw0,
        raw1,
        raw2,
        spec=spec,
    )
    return raw0, raw1, raw2


__all__ = [
    "run_conv1_gate_adjoint",
    "run_conv1_gate_adjoint_out",
]
