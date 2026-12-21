# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared split-path PET attention launch runtime.

SM80 and SM120 use the per-row FP32 kernels.
SM90 uses register-tiled FP32 kernels when the layout supports the shape
and per-row FP32 kernels otherwise. Projection GEMMs run separately.

One kernel is compiled per (kind, device, d_model, head_dim, slot_pad).
Slot capacity is rounded up to 16, or to 8 for the tiled FP32 kernels. Atom
count, exact slot count and buffer row count remain runtime values. The
actual device architecture is passed to cute.compile, so the shared kernels
can be compiled for multiple architectures in the same process.
"""

from __future__ import annotations

__all__ = ("core_dx", "core_forward", "unavailable_reason")

import threading
from typing import Any

import torch
from torch import Tensor

from nvalchemi_models._kernels.fastf32._compilation import cached_kernel
from nvalchemi_models.models.pet._kernels.attention._ops import ALIGNMENT, NUM_HEADS

_COMPILE_OPTIONS = "--enable-tvm-ffi --gpu-arch sm_{}{}"  # the device's arch (sm_80, sm_90, sm_120)
_LOCK = threading.RLock()
_CACHE: dict[tuple[Any, ...], Any] = {}


def unavailable_reason() -> str | None:
    """Report whether the shared attention kernels can be built.

    Returns
    -------
    str or None
        The dependency error, or ``None`` when CuTe is available.
    """
    from nvalchemi_models.models.pet._kernels.common.attention import core_fp32 as _core

    if not _core.CUTE_AVAILABLE:
        return f"fused PET attention needs nvidia-cutlass-dsl: {_core.IMPORT_ERROR}"
    return None


# Compiled kernel per call signature (with an explicit device index), so the
# per-call path skips the capability query and the kernel plan.
_BY_CALL: dict[tuple[Any, ...], Any] = {}


def _compiled(kind: str, d_model: int, head_dim: int, n_slots: int, device: torch.device) -> Any:
    call_key = (kind, device, d_model, head_dim, n_slots)
    compiled = _BY_CALL.get(call_key)
    if compiled is None:
        compiled = _build(kind, d_model, head_dim, n_slots, device)
        if device.index is not None:
            _BY_CALL[call_key] = compiled
    return compiled


def _build(kind: str, d_model: int, head_dim: int, n_slots: int, device: torch.device) -> Any:
    from nvalchemi_models.models.pet._kernels.common.attention import core_fp32_tiled as _core_tiled
    from nvalchemi_models.models.pet._kernels.common.attention.core_fp32 import slot_pad

    index = device.index if device.index is not None else torch.cuda.current_device()
    arch = torch.cuda.get_device_capability(index)
    # sm90: register-tiled FFMA kernels (``K'+1`` rounded up to 8); else the per-row ones.
    tiled = _core_tiled.plan(kind, head_dim, n_slots) if _tiled(arch) else None
    cap = tiled[0] if tiled else slot_pad(n_slots)
    key = (kind, index, arch, d_model, head_dim, cap)
    return _compile_for_key(key)


@cached_kernel(_CACHE, _LOCK)
def _compile_for_key(key: tuple[Any, ...]) -> Any:
    kind, index, arch, d_model, head_dim, cap = key
    import cutlass
    import cutlass.cute as cute
    from cutlass.cute.runtime import make_fake_stream, make_fake_tensor

    from nvalchemi_models.models.pet._kernels.common.attention import core_fp32 as _core
    from nvalchemi_models.models.pet._kernels.common.attention import core_fp32_tiled as _core_tiled

    # The padded capacity also determines the tiled layout on a cache miss.
    tiled = _core_tiled.plan(kind, head_dim, cap) if _tiled(arch) else None
    rows, atoms, slots = cute.sym_int32(), cute.sym_int32(), cute.sym_int32()
    d = d_model

    def fake(dtype, shape, stride, align=ALIGNMENT):
        return make_fake_tensor(dtype, shape, stride, assumed_align=align)

    f32, i64 = cutlass.Float32, cutlass.Int64
    qkv = fake(f32, (rows, 3 * d), (3 * d, 1))
    bqkv = fake(f32, (3 * d,), (1,))
    unpack = fake(i64, (atoms, slots), (slots, 1), 8)
    bias = fake(f32, (atoms, slots), (slots, 1), 4)
    pack = fake(i64, (rows,), (1,), 8)
    stream = make_fake_stream(use_tvm_ffi_env_stream=False)
    scale = cutlass.Float32(1.0)
    if kind == "core_fwd":
        out = fake(f32, (rows, d), (d, 1))
        if tiled:
            op = _core_tiled.AttentionCoreForwardTiled(d, head_dim, cap, rows=tiled[1])
        else:
            op = _core.AttentionCoreForwardMma(d, head_dim, cap)
        args = (qkv, bqkv, unpack, bias, pack, out, scale)
    else:
        d_o = fake(f32, (rows, d), (d, 1))
        dqkv = fake(f32, (rows, 3 * d), (3 * d, 1))
        dbias = fake(f32, (atoms, NUM_HEADS, slots), (NUM_HEADS * slots, slots, 1), 4)
        if tiled:
            op = _core_tiled.AttentionCoreGradTiled(d, head_dim, cap, rows=tiled[1])
        else:
            op = _core.AttentionCoreGradMma(d, head_dim, cap)
        args = (qkv, bqkv, d_o, unpack, bias, pack, dqkv, dbias, scale)
    with torch.cuda.device(index):
        options = _COMPILE_OPTIONS.format(*arch)
        return cute.compile(op, *args, stream=stream, options=options)


def _tiled(arch: tuple[int, int]) -> bool:
    """Whether the FP32 core uses the register-tiled kernels (sm90; :mod:`.core_fp32_tiled`)."""
    return arch[0] == 9


def _stream(device: torch.device) -> Any:
    from cuda.bindings.driver import CUstream

    return CUstream(torch.cuda.current_stream(device).cuda_stream)


def core_forward(
    qkv: Tensor,
    b_qkv: Tensor,
    unpack: Tensor,
    bias: Tensor,
    pack: Tensor,
    scale: float,
    head_dim: int,
) -> Tensor:
    """Compute attention for packed QKV rows.

    Parameters
    ----------
    qkv : Tensor
        Packed queries, keys, and values before projection bias, shape ``(rows, 3 * d_model)``.
    b_qkv : Tensor
        QKV projection bias, shape ``(3 * d_model,)``.
    unpack : Tensor
        Map from atom slots to packed rows, shape ``(atoms, slots)``.
    bias : Tensor
        Bias added to attention scores, shape ``(atoms, slots)``.
    pack : Tensor
        Map from packed rows to flattened atom slots, shape ``(rows,)``.
    scale : float
        Multiplier for query-key dot products.
    head_dim : int
        Number of features per attention head.

    Returns
    -------
    out : Tensor
        Packed attention output, shape ``(rows, d_model)``. Unused rows are zero.
    """
    d_model = int(qkv.shape[1]) // 3
    out = qkv.new_empty((qkv.shape[0], d_model))
    compiled = _compiled("core_fwd", d_model, head_dim, int(unpack.shape[1]), qkv.device)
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
) -> tuple[Tensor, Tensor]:
    """Compute packed QKV and per-head attention bias gradients.

    Parameters
    ----------
    qkv : Tensor
        Packed queries, keys, and values before projection bias, shape ``(rows, 3 * d_model)``.
    b_qkv : Tensor
        QKV projection bias, shape ``(3 * d_model,)``.
    d_o : Tensor
        Packed gradient of the attention output, shape ``(rows, d_model)``.
    unpack : Tensor
        Map from atom slots to packed rows, shape ``(atoms, slots)``.
    bias : Tensor
        Bias added to attention scores, shape ``(atoms, slots)``.
    pack : Tensor
        Map from packed rows to flattened atom slots, shape ``(rows,)``.
    scale : float
        Multiplier for query-key dot products.
    head_dim : int
        Number of features per attention head.

    Returns
    -------
    dqkv : Tensor
        Packed QKV gradient, shape ``(rows, 3 * d_model)``. Unused rows are zero.
    dbias : Tensor
        Attention bias gradient, shape ``(atoms, heads, slots)``. The caller sums over heads.
    """
    d_model = int(d_o.shape[1])
    out = torch.empty_like(qkv)
    # Per-head bias gradient [N, H, K'+1]; one (atom, head) CTA writes each row.
    dbias = torch.empty(
        (unpack.shape[0], NUM_HEADS, unpack.shape[1]), dtype=torch.float32, device=unpack.device
    )
    compiled = _compiled("core_dx", d_model, head_dim, int(unpack.shape[1]), qkv.device)
    with torch.cuda.device(qkv.device):
        compiled(qkv, b_qkv, d_o, unpack, bias, pack, out, dbias, scale, _stream(qkv.device))
    return out, dbias
