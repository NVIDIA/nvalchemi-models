# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""SM90 launch/runtime layer for the matched fused radial–Wigner pair.

The public UMA wrapper owns validation, autograd, and output allocation. This
module owns only CuTe compilation, current-device streams, and the small
backward partition workspace; no full radial/grad-radial arena is allocated.
"""

from __future__ import annotations

import threading
from typing import Any

import torch
from torch import Tensor

from nvalchemi_models._kernels.fastf32._compilation import compile_kernel
from nvalchemi_models.models.uma._kernels._indices import compact_indices

_PATH = 128
_RADIAL_WIDTH = 1536
_ALIGNMENT = 16


def _device_index(device: torch.device) -> int:
    if device.type != "cuda":
        raise ValueError("fused radial–Wigner requires CUDA tensors")
    return int(device.index if device.index is not None else torch.cuda.current_device())


def _architecture(device: torch.device) -> tuple[int, int]:
    properties = torch.cuda.get_device_properties(_device_index(device))
    architecture = (int(properties.major), int(properties.minor))
    if architecture != (9, 0):
        raise ValueError("the SM90 fused radial–Wigner schedule requires SM90")
    return architecture


class _Runtime:
    """Per-device compilation and current-stream launches for the SM90 schedules."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._forward: dict[tuple[int, tuple[int, int]], Any] = {}
        self._backward: dict[tuple[int, tuple[int, int], bool], Any] = {}
        self._partitions: dict[tuple[int, tuple[int, int], int], tuple[Any, Any]] = {}
        self._sm_counts: dict[int, int] = {}

    def _key(self, device: torch.device) -> tuple[int, tuple[int, int]]:
        return _device_index(device), _architecture(device)

    def _sm_count(self, device: torch.device) -> int:
        index = _device_index(device)
        with self._lock:
            count = self._sm_counts.get(index)
            if count is None:
                count = int(torch.cuda.get_device_properties(index).multi_processor_count)
                self._sm_counts[index] = count
            return count

    @staticmethod
    def _dyn(tensor: Tensor, leading_dim: int, alignment: int = _ALIGNMENT):
        from cutlass.cute.runtime import from_dlpack

        return from_dlpack(
            tensor.detach(),
            assumed_align=alignment,
            enable_tvm_ffi=True,
        ).mark_layout_dynamic(leading_dim=leading_dim)

    @staticmethod
    def _stat(tensor: Tensor):
        from cutlass.cute.runtime import from_dlpack

        return from_dlpack(
            tensor.detach(),
            assumed_align=_ALIGNMENT,
            enable_tvm_ffi=True,
        )

    def run_forward(
        self,
        source: Tensor,
        forward_big: Tensor,
        forward_small: Tensor,
        bias: Tensor,
        x_full: Tensor,
        edge_index: Tensor,
        wigner: Tensor,
        m0: Tensor,
        m1: Tensor,
        m2: Tensor,
    ) -> None:
        from cuda.bindings.driver import CUstream
        from cutlass.cute.runtime import from_dlpack

        from . import forward as leaf

        key = self._key(source.device)
        index = key[0]
        with torch.cuda.device(index):
            stream = CUstream(torch.cuda.current_stream(index).cuda_stream)
            # DLPack views are opaque to autograd; detach aliases, never storage.
            views = (
                from_dlpack(source.detach(), assumed_align=_ALIGNMENT).mark_layout_dynamic(
                    leading_dim=1
                ),
                from_dlpack(
                    forward_big.view(_RADIAL_WIDTH, _PATH).detach(), assumed_align=_ALIGNMENT
                ),
                from_dlpack(
                    forward_small.view(2 * _RADIAL_WIDTH, _PATH).detach(),
                    assumed_align=_ALIGNMENT,
                ),
                from_dlpack(bias.detach(), assumed_align=_ALIGNMENT),
                from_dlpack(x_full.detach(), assumed_align=_ALIGNMENT).mark_layout_dynamic(
                    leading_dim=2
                ),
                from_dlpack(edge_index.detach(), assumed_align=_ALIGNMENT).mark_layout_dynamic(
                    leading_dim=1
                ),
                from_dlpack(wigner.detach(), assumed_align=_ALIGNMENT).mark_layout_dynamic(
                    leading_dim=1
                ),
                from_dlpack(m0.detach(), assumed_align=_ALIGNMENT).mark_layout_dynamic(
                    leading_dim=1
                ),
                from_dlpack(m1.detach(), assumed_align=_ALIGNMENT).mark_layout_dynamic(
                    leading_dim=1
                ),
                from_dlpack(m2.detach(), assumed_align=_ALIGNMENT).mark_layout_dynamic(
                    leading_dim=1
                ),
            )
            n_sm = leaf.cutlass.Int32(self._sm_count(source.device))
            compiled = self._forward.get(key)
            if compiled is None:
                with self._lock:
                    compiled = self._forward.get(key)
                    if compiled is None:
                        compiled = compile_kernel(
                            leaf.cute.compile,
                            leaf.RadialWignerFused(),
                            *views,
                            n_sm,
                            stream,
                        )
                        self._forward[key] = compiled
            compiled(*views, n_sm, stream)

    def _partition_kernels(
        self,
        passes: int,
        edge_index: Tensor,
        counts: Tensor,
        permutation: Tensor,
        pass_offsets: Tensor,
    ) -> tuple[Any, Any]:
        from cutlass.runtime import make_fake_stream

        from . import backward as leaf

        device_key = self._key(edge_index.device)
        key = (*device_key, passes)
        compiled = self._partitions.get(key)
        if compiled is not None:
            return compiled
        with self._lock:
            compiled = self._partitions.get(key)
            if compiled is None:
                operation = leaf.EdgePartition(passes)
                options = "--enable-tvm-ffi"
                fake_stream = make_fake_stream(use_tvm_ffi_env_stream=True)
                count_kernel = compile_kernel(
                    leaf.cute.compile,
                    operation.count,
                    self._dyn(edge_index, 1),
                    self._dyn(counts, 1, 4),
                    leaf.cutlass.Int32(8),
                    leaf.cutlass.Int32(1),
                    leaf.cutlass.Int32(1),
                    fake_stream,
                    options=options,
                )
                scatter_kernel = compile_kernel(
                    leaf.cute.compile,
                    operation.scatter,
                    self._dyn(edge_index, 1),
                    self._dyn(counts, 1, 4),
                    self._dyn(permutation, 0, 4),
                    self._dyn(pass_offsets, 0, 4),
                    leaf.cutlass.Int32(8),
                    leaf.cutlass.Int32(1),
                    leaf.cutlass.Int32(1),
                    fake_stream,
                    options=options,
                )
                compiled = (count_kernel, scatter_kernel)
                self._partitions[key] = compiled
        return compiled

    def run_backward(
        self,
        gm0: Tensor,
        gm1: Tensor,
        gm2: Tensor,
        source: Tensor,
        forward_big: Tensor,
        forward_small: Tensor,
        bias: Tensor,
        backward_big: Tensor,
        backward_small: Tensor,
        wigner: Tensor,
        x_full: Tensor,
        edge_index: Tensor,
        grad_x: Tensor,
        grad_source: Tensor,
        grad_wigner: Tensor,
        workspace: Tensor,
    ) -> None:
        from cutlass.runtime import make_fake_stream

        from . import backward as leaf

        edges = int(source.shape[0])
        nodes = int(x_full.shape[0])
        passes = max(
            1,
            min(
                leaf.MAX_PASSES,
                -(-(nodes * leaf.NODE_BYTES) // leaf.PASS_BYTES),
            ),
        )
        use_permutation = passes > 1
        base_tiles = (edges + leaf.TILE_M - 1) // leaf.TILE_M
        index, architecture = self._key(source.device)

        with torch.cuda.device(index):
            current_stream = torch.cuda.current_stream(index)
            if use_permutation:
                partition_blocks = (edges + leaf.PART_CHUNK - 1) // leaf.PART_CHUNK
                permutation = workspace[:edges]
                count_end = edges + partition_blocks * passes
                counts = workspace[edges:count_end].view(partition_blocks, passes)
                pass_offsets = workspace[count_end : count_end + passes + 1]
                count_kernel, scatter_kernel = self._partition_kernels(
                    passes,
                    edge_index,
                    counts,
                    permutation,
                    pass_offsets,
                )
                edge_view = self._dyn(edge_index, 1)
                with torch.cuda.stream(current_stream):
                    count_kernel(
                        edge_view,
                        self._dyn(counts, 1, 4),
                        edges,
                        nodes,
                        partition_blocks,
                    )
                    scatter_kernel(
                        edge_view,
                        self._dyn(counts, 1, 4),
                        self._dyn(permutation, 0, 4),
                        self._dyn(pass_offsets, 0, 4),
                        edges,
                        nodes,
                        partition_blocks,
                    )
                num_tiles = base_tiles + passes
            else:
                permutation = workspace[:8]
                pass_offsets = workspace[8:10]
                num_tiles = base_tiles

            grid = min(num_tiles, self._sm_count(source.device))
            grid = max(grid, -(-num_tiles // leaf.MAXK))
            arguments = (
                gm0,
                gm1,
                gm2,
                source,
                forward_big.view(_RADIAL_WIDTH, _PATH),
                forward_small.view(2 * _RADIAL_WIDTH, _PATH),
                bias,
                backward_big.view(_RADIAL_WIDTH, _PATH),
                backward_small.view(2 * _RADIAL_WIDTH, _PATH),
                wigner,
                x_full,
                edge_index,
                grad_x,
                grad_source,
                grad_wigner,
                permutation,
                pass_offsets,
            )
            arguments = tuple(tensor.detach() for tensor in arguments)
            key = (index, architecture, use_permutation)
            compiled = self._backward.get(key)
            if compiled is None:
                with self._lock:
                    compiled = self._backward.get(key)
                    if compiled is None:
                        operation = leaf.FusedRadialWigner(use_permutation)
                        compiled = compile_kernel(
                            leaf.cute.compile,
                            operation,
                            *(self._dyn(tensor, 1) for tensor in arguments[:4]),
                            *(self._stat(tensor) for tensor in arguments[4:9]),
                            self._dyn(arguments[9], 1, 4),
                            self._dyn(arguments[10], 2),
                            self._dyn(arguments[11], 1),
                            self._dyn(arguments[12], 2),
                            self._dyn(arguments[13], 1),
                            self._dyn(arguments[14], 1, 4),
                            self._dyn(arguments[15], 0, 4),
                            self._dyn(arguments[16], 0, 4),
                            leaf.cutlass.Int32(edges),
                            leaf.cutlass.Int32(nodes),
                            leaf.cutlass.Int32(passes),
                            leaf.cutlass.Int32(num_tiles),
                            leaf.cutlass.Int32(grid),
                            make_fake_stream(use_tvm_ffi_env_stream=True),
                            options="--enable-tvm-ffi",
                        )
                        self._backward[key] = compiled
            with torch.cuda.stream(current_stream):
                compiled(
                    *arguments,
                    edges,
                    nodes,
                    passes,
                    num_tiles,
                    grid,
                )


_RUNTIME = _Runtime()


def run_forward_out(
    source: Tensor,
    big: Tensor,
    small: Tensor,
    bias: Tensor,
    x: Tensor,
    edges: Tensor,
    wigner: Tensor,
    m0: Tensor,
    m1: Tensor,
    m2: Tensor,
) -> None:
    """Write all three Conv1 inputs without materializing radial-FC3 output."""
    edges = compact_indices(edges, name="edges")
    if source.shape[0] == 0:
        return
    _RUNTIME.run_forward(source, big, small, bias, x, edges, wigner, m0, m1, m2)


def run_backward_out(
    gm0: Tensor,
    gm1: Tensor,
    gm2: Tensor,
    source: Tensor,
    fwd_big: Tensor,
    fwd_small: Tensor,
    bias: Tensor,
    bwd_big: Tensor,
    bwd_small: Tensor,
    x: Tensor,
    edges: Tensor,
    wigner: Tensor,
    grad_source: Tensor,
    grad_wigner: Tensor,
    grad_x: Tensor,
) -> None:
    """Overwrite source/Wigner gradients and add node gradients to zeroed grad_x."""
    edges = compact_indices(edges, name="edges")
    edge_count = int(source.shape[0])
    if edge_count == 0:
        return
    from . import backward as leaf

    node_count = int(x.shape[0])
    passes = max(1, min(leaf.MAX_PASSES, -(-(node_count * leaf.NODE_BYTES) // leaf.PASS_BYTES)))
    partition_blocks = (edge_count + leaf.PART_CHUNK - 1) // leaf.PART_CHUNK
    workspace_size = edge_count + partition_blocks * passes + passes + 1 if passes > 1 else 10
    workspace = torch.empty(workspace_size, device=source.device, dtype=torch.int32)
    _RUNTIME.run_backward(
        gm0,
        gm1,
        gm2,
        source,
        fwd_big,
        fwd_small,
        bias,
        bwd_big,
        bwd_small,
        wigner,
        x,
        edges,
        grad_x,
        grad_source,
        grad_wigner,
        workspace,
    )
