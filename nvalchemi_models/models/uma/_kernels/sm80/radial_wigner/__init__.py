# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Matched SM80 radial-FC3 / Wigner boundary.

The forward emits only Conv1's m0/m1/m2 inputs. The backward generates radial
gradients and recomputes radial values in bounded shared-memory tiles; neither
direction materializes an edge-by-1536 radial or grad-radial tensor. BF16x6
retains all six HMMA products, while the Wigner arithmetic remains FP32.

Only immutable compiled code is cached. Shapes, pointers, and the current CUDA
stream are supplied for every call, including neighbor-list rebuilds. These
functions do not install themselves in a model or enable CUDA graphs.
"""

from __future__ import annotations

import threading
from typing import Any

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass.cute.runtime import make_fake_compact_tensor
from cutlass.runtime import make_fake_stream

from nvalchemi_models._kernels.fastf32._compilation import compile_kernel
from nvalchemi_models.models.uma._kernels._indices import compact_indices

from . import backward, forward

_COMPILED: dict[tuple[Any, ...], Any] = {}
_COMPILE_LOCK = threading.Lock()


def _check_tensor(tensor, shape, dtype, device, name):
    if tensor.device != device or tensor.dtype != dtype:
        raise ValueError(f"{name} must have dtype {dtype} on {device}")
    if tuple(tensor.shape) != tuple(shape) or not tensor.is_contiguous():
        raise ValueError(f"{name} must be contiguous with shape {tuple(shape)}")
    if tensor.numel() and tensor.data_ptr() % 16:
        raise ValueError(f"{name} must be 16-byte aligned")


def _validate_common(source, weight_big, weight_small, bias, x_full, edge_index, wigner):
    if not source.is_cuda or source.ndim != 2 or source.shape[1] != 128:
        raise ValueError("source must be a CUDA tensor with shape (edges, 128)")
    if x_full.ndim != 3:
        raise ValueError("x_full must have shape (nodes, 9, 128)")
    rows, nodes = source.shape[0], x_full.shape[0]
    device = source.device
    if rows and not nodes:
        raise ValueError("nonempty edges require at least one node")
    # Global row offsets are Int64; compact edge/node IDs remain Int32.
    if rows + 127 >= 1 << 31 or nodes >= 1 << 31:
        raise ValueError("radial-Wigner tensor dimensions exceed SM80 index bounds")
    for tensor, shape, dtype, name in (
        (source, (rows, 128), torch.float32, "source"),
        (weight_big, (12, 128, 128), torch.bfloat16, "weight_big"),
        (weight_small, (24, 128, 128), torch.bfloat16, "weight_small"),
        (bias, (1536,), torch.float32, "bias"),
        (x_full, (nodes, 9, 128), torch.float32, "x_full"),
        (edge_index, (2, rows), torch.int32, "edge_index"),
        (wigner, (rows, 35), torch.float32, "wigner"),
    ):
        _check_tensor(tensor, shape, dtype, device, name)
    capability = torch.cuda.get_device_capability(device)
    if capability != (8, 0):
        raise ValueError("this radial-Wigner implementation requires SM80")
    return rows, nodes, device, capability


def _check_modes(modes, rows, device):
    for mode, width, name in zip(modes, (768, 1024, 512), ("m0", "m1", "m2"), strict=True):
        _check_tensor(mode, (rows, width), torch.float32, device, name)


def _forward_fake_tensors():
    rows, nodes = cute.SymInt(32), cute.SymInt(32)

    def fake(dtype, shape):
        return make_fake_compact_tensor(
            dtype,
            shape,
            stride_order=tuple(reversed(range(len(shape)))),
            assumed_align=16,
        )

    return (
        fake(cutlass.Float32, (rows, 128)),
        fake(cutlass.BFloat16, (12, 128, 128)),
        fake(cutlass.BFloat16, (24, 128, 128)),
        fake(cutlass.Float32, (1536,)),
        fake(cutlass.Float32, (nodes, 9, 128)),
        fake(cutlass.Int32, (2, rows)),
        fake(cutlass.Float32, (rows, 35)),
        fake(cutlass.Float32, (rows, 768)),
        fake(cutlass.Float32, (rows, 1024)),
        fake(cutlass.Float32, (rows, 512)),
    )


def _get_forward(device, capability):
    key = (device.index, capability, "forward")
    with _COMPILE_LOCK:
        fn = _COMPILED.get(key)
        if fn is None:
            fn = compile_kernel(
                cute.compile,
                forward.fused_fwd,
                *_forward_fake_tensors(),
                *(cutlass.Int32(1) for _ in range(4)),
                make_fake_stream(use_tvm_ffi_env_stream=True),
                options="--enable-tvm-ffi",
            )
            _COMPILED[key] = fn
    return fn


def _get_backward(device, capability, stream):
    key = (device.index, capability, "backward")
    with _COMPILE_LOCK:
        compiled = _COMPILED.get(key)
        if compiled is None:
            source_gradient = compile_kernel(
                cute.compile,
                backward.launch_source_gradient,
                *(cutlass.Int64(0) for _ in range(9)),
                cutlass.Int32(0),
                cutlass.Int32(0),
                stream,
            )
            wigner_gradient = compile_kernel(
                cute.compile,
                backward.launch_wigner_gradient,
                *(cutlass.Int64(0) for _ in range(12)),
                cutlass.Int32(0),
                cutlass.Int32(0),
                stream,
            )
            compiled = source_gradient, wigner_gradient
            _COMPILED[key] = compiled
    return compiled


@torch.no_grad()
def run_forward_out(
    source,
    forward_big,
    forward_small,
    bias,
    x_full,
    edge_index,
    wigner,
    m0,
    m1,
    m2,
):
    """Write all three Conv1 modes without allocating a full radial tensor."""
    edge_index = compact_indices(edge_index, name="edge_index")
    rows, _nodes, device, capability = _validate_common(
        source, forward_big, forward_small, bias, x_full, edge_index, wigner
    )
    _check_modes((m0, m1, m2), rows, device)
    if not rows:
        return
    tiles = (rows + 95) // 96
    sms = torch.cuda.get_device_properties(device).multi_processor_count
    arguments = (sms, *forward._tail_schedule(tiles, sms))
    with torch.cuda.device(device):
        fn = _get_forward(device, capability)
        # TVM-FFI resolves this device's current PyTorch stream at each launch.
        fn(
            source,
            forward_big,
            forward_small,
            bias,
            x_full,
            edge_index,
            wigner,
            m0,
            m1,
            m2,
            *arguments,
        )


@torch.no_grad()
def run_backward_out(
    dm0,
    dm1,
    dm2,
    source,
    forward_big,
    forward_small,
    bias,
    backward_big,
    backward_small,
    x_full,
    edge_index,
    wigner,
    grad_source,
    grad_wigner,
    grad_x,
):
    """Overwrite source/Wigner gradients and accumulate into pre-zeroed grad_x.

    Transposed backward weight packs must match the forward packs. Node indices
    may be shuffled, repeated, or span heterogeneous disconnected systems; this
    boundary's radial FC3 weights are shared across those systems.
    """
    edge_index = compact_indices(edge_index, name="edge_index")
    rows, nodes, device, capability = _validate_common(
        source, forward_big, forward_small, bias, x_full, edge_index, wigner
    )
    _check_modes((dm0, dm1, dm2), rows, device)
    for tensor, shape, dtype, name in (
        (backward_big, (12, 128, 128), torch.bfloat16, "backward_big"),
        (backward_small, (24, 128, 128), torch.bfloat16, "backward_small"),
        (grad_source, (rows, 128), torch.float32, "grad_source"),
        (grad_wigner, (rows, 35), torch.float32, "grad_wigner"),
        (grad_x, (nodes, 9, 128), torch.float32, "grad_x"),
    ):
        _check_tensor(tensor, shape, dtype, device, name)
    if not rows:
        return

    def pointer(tensor):
        return cutlass.Int64(tensor.data_ptr())

    with torch.cuda.device(device):
        stream = cuda.CUstream(torch.cuda.current_stream(device).cuda_stream)
        source_fn, wigner_fn = _get_backward(device, capability, stream)
        source_fn(
            *(
                pointer(t)
                for t in (
                    dm0,
                    dm1,
                    dm2,
                    wigner,
                    x_full,
                    edge_index,
                    backward_big,
                    backward_small,
                    grad_source,
                )
            ),
            cutlass.Int32(rows),
            cutlass.Int32((rows + backward.DX_TILE - 1) // backward.DX_TILE),
            stream,
        )
        wigner_fn(
            *(
                pointer(t)
                for t in (
                    dm0,
                    dm1,
                    dm2,
                    source,
                    forward_big,
                    forward_small,
                    bias,
                    wigner,
                    x_full,
                    edge_index,
                    grad_x,
                    grad_wigner,
                )
            ),
            cutlass.Int32(rows),
            cutlass.Int32((rows + backward.WG_TILE - 1) // backward.WG_TILE),
            stream,
        )
