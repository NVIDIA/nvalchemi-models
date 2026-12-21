# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Hopper (sm90) fused PET attention backend: FP32 FFMA and WGMMA kernels in CuTe DSL.

Implements the backend contract of :mod:`nvalchemi_models.models.pet._kernels.attention._backends`
(the front end has already validated shapes, dtypes, contiguity and alignment):

- ``core_forward`` / ``core_dx``: per-atom attention core of the split path:
  exact FP32 (the register-tiled FFMA kernels of
  :mod:`...common.attention.core_fp32_tiled`, compiled for sm90), or the WGMMA emulations of
  :mod:`._core`.

One kernel is compiled per ``(kind, device, d_model, head_dim, math)`` for WGMMA cores; the
atom count ``N``, the slot count ``K' + 1`` and the buffer row count ``N + E``
are runtime values, so MD steps never recompile. The target architecture is
passed to ``cute.compile`` (no process-wide ``CUTE_DSL_ARCH``), so other
architectures' CuTe DSL kernels can be compiled in the same process.
"""

from __future__ import annotations

__all__ = (
    "core_dx",
    "core_forward",
    "unavailable_reason",
)

import functools
import threading
from typing import Any

import torch
from torch import Tensor

from nvalchemi_models._kernels.fastf32._compilation import cached_kernel
from nvalchemi_models.models.pet._kernels.attention._ops import (
    ALIGNMENT,
    NUM_HEADS,
    core_math_unsupported_reason,
)

_COMPILE_OPTIONS = "--enable-tvm-ffi --gpu-arch sm_90a"
_FFMA = "fp32"
_LOCK = threading.RLock()
_CACHE: dict[tuple[Any, ...], Any] = {}


def unavailable_reason() -> str | None:
    """Why this backend's kernels cannot be built in this environment, or ``None``."""
    from nvalchemi_models.models.pet._kernels.sm90.attention import _common

    if not _common.CUTE_AVAILABLE:
        return f"fused PET attention needs nvidia-cutlass-dsl and FastF32: {_common.IMPORT_ERROR}"
    return None


@functools.cache
def _capability(index: int) -> tuple[int, int]:
    """Device ``index``'s compute capability (fixed for the process; queried once)."""
    return tuple(torch.cuda.get_device_capability(index))  # type: ignore[return-value]


def _compiled(
    kind: str,
    d_model: int,
    head_dim: int,
    device: torch.device,
    math: str,
) -> Any:
    index = device.index if device.index is not None else torch.cuda.current_device()
    key = (kind, index, _capability(index), d_model, head_dim, math)
    return _compile_for_key(key)


@cached_kernel(_CACHE, _LOCK)
def _compile_for_key(key: tuple[Any, ...]) -> Any:
    kind, index, _arch, d_model, head_dim, math = key
    reason = core_math_unsupported_reason(math, torch.device("cuda", index), head_dim=head_dim)
    if reason is not None:
        raise ValueError(reason)

    import cutlass
    import cutlass.cute as cute
    from cutlass.cute.runtime import make_fake_stream, make_fake_tensor

    rows, atoms, slots = cute.sym_int32(), cute.sym_int32(), cute.sym_int32()
    d = d_model

    def fake(dtype, shape, stride, align=ALIGNMENT):
        return make_fake_tensor(dtype, shape, stride, assumed_align=align)

    f32, i64 = cutlass.Float32, cutlass.Int64
    unpack = fake(i64, (atoms, slots), (slots, 1), 8)
    bias = fake(f32, (atoms, slots), (slots, 1), 4)
    out = fake(f32, (rows, d), (d, 1))
    stream = make_fake_stream(use_tvm_ffi_env_stream=False)
    scale = cutlass.Float32(1.0)
    if kind == "core_fwd":
        from nvalchemi_models.models.pet._kernels.sm90.attention._core import (
            AttentionCoreForwardSm90,
        )

        pack = fake(i64, (rows,), (1,), 8)
        qkv = fake(f32, (rows, 3 * d), (3 * d, 1))
        bqkv = fake(f32, (3 * d,), (1,))
        op = AttentionCoreForwardSm90(d, head_dim, _scheme(math))
        args = (qkv, bqkv, unpack, bias, pack, out, scale)
    elif kind == "core_dx":
        from nvalchemi_models.models.pet._kernels.sm90.attention._core import AttentionCoreGradSm90

        pack = fake(i64, (rows,), (1,), 8)
        qkv = fake(f32, (rows, 3 * d), (3 * d, 1))
        dqkv = fake(f32, (rows, 3 * d), (3 * d, 1))
        dbias = fake(f32, (atoms, NUM_HEADS, slots), (NUM_HEADS * slots, slots, 1), 4)
        bqkv = fake(f32, (3 * d,), (1,))
        op = AttentionCoreGradSm90(d, head_dim, _scheme(math))
        args = (qkv, bqkv, out, unpack, bias, pack, dqkv, dbias, scale)
    else:
        raise ValueError(f"unknown attention core kernel {kind!r}")
    with torch.cuda.device(index):
        return cute.compile(op, *args, stream=stream, options=_COMPILE_OPTIONS)


def _scheme(math: str) -> Any:
    from nvalchemi_models.models.pet._kernels.sm90.attention._common import SCHEMES

    scheme = SCHEMES.get(math)
    if scheme is None:
        raise ValueError(f"WGMMA attention core math must be one of {tuple(SCHEMES)}, got {math!r}")
    return scheme


def _stream(device: torch.device) -> Any:
    from cuda.bindings.driver import CUstream

    return CUstream(torch.cuda.current_stream(device).cuda_stream)


def _bias_grad_buffer(unpack: Tensor) -> Tensor:
    """Per-head bias gradient ``[N, H, K'+1]``; one (atom, head) owner writes each row."""
    return torch.empty(
        (unpack.shape[0], NUM_HEADS, unpack.shape[1]), dtype=torch.float32, device=unpack.device
    )


def core_forward(
    qkv: Tensor,
    b_qkv: Tensor,
    unpack: Tensor,
    bias: Tensor,
    pack: Tensor,
    scale: float,
    head_dim: int,
    *,
    math: str,
) -> Tensor:
    """Compute attention for packed QKV rows and return ``[rows, d_model]``.

    ``unpack`` maps atom slots to packed rows, and ``pack`` maps rows back to slots.
    ``b_qkv`` is the projection bias, and ``bias`` is added to the scaled attention
    scores. Unused packed rows in the output are zero.
    """
    if math == _FFMA:
        from nvalchemi_models.models.pet._kernels.common.attention import runtime

        return runtime.core_forward(qkv, b_qkv, unpack, bias, pack, scale, head_dim, math=math)
    d_model = int(qkv.shape[1]) // 3
    out = qkv.new_empty((qkv.shape[0], d_model))
    compiled = _compiled("core_fwd", d_model, head_dim, qkv.device, math)
    with torch.cuda.device(qkv.device):
        compiled(qkv, b_qkv, unpack, bias, pack, out, scale, _stream(qkv.device))
    return out


def core_dx(
    qkv: Tensor,
    b_qkv: Tensor,
    d_o: Tensor,
    unpack: Tensor,
    bias: Tensor,
    pack: Tensor,
    scale: float,
    head_dim: int,
    *,
    math: str,
) -> tuple[Tensor, Tensor]:
    """Compute gradients from the packed attention output gradient ``d_o``.

    Return the packed QKV gradient ``[rows, 3 * d_model]`` and the attention bias
    gradient ``[atoms, heads, slots]``. The caller sums the bias gradient over
    heads. Unused packed rows in the QKV gradient are zero.
    """
    if math == _FFMA:
        from nvalchemi_models.models.pet._kernels.common.attention import runtime

        return runtime.core_dx(qkv, b_qkv, d_o, unpack, bias, pack, scale, head_dim, math=math)
    d_model = int(d_o.shape[1])
    out = torch.empty_like(qkv)
    dbias = _bias_grad_buffer(unpack)
    compiled = _compiled("core_dx", d_model, head_dim, qkv.device, math)
    with torch.cuda.device(qkv.device):
        compiled(qkv, b_qkv, d_o, unpack, bias, pack, out, dbias, scale, _stream(qkv.device))
    return out, dbias
