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
_NODE_BYTES = 9 * _PATH * 4
_BUCKET_BYTES = 8 << 20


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
        self._forward: dict[tuple[int, tuple[int, int], str, bool], Any] = {}
        self._split: dict[tuple[int, tuple[int, int], int, bool], Any] = {}
        self._backward: dict[tuple[int, tuple[int, int], bool], Any] = {}
        self._partitions: dict[tuple[int, tuple[int, int], int], tuple[Any, Any]] = {}
        self._sm_counts: dict[int, int] = {}
        self._clusters: dict[tuple[int, int], int] = {}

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

    def _cluster_ctas(self, device: torch.device, cluster: int) -> int:
        """Co-resident CTAs for one-CTA-per-SM clusters (immutable hardware metadata)."""
        index = _device_index(device)
        key = (index, cluster)
        with self._lock:
            count = self._clusters.get(key)
            if count is None:
                if cluster == 1:
                    count = self._sm_count(device)
                else:
                    from cutlass.utils import HardwareInfo

                    count = cluster * int(HardwareInfo(index).get_max_active_clusters(cluster))
                    count = max(cluster, min(count, self._sm_count(device)))
                self._clusters[key] = count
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
        row_scale: Tensor | None = None,
        source_row_scale: Tensor | None = None,
    ) -> None:
        from cutlass.runtime import make_fake_stream

        from . import split as split_leaf

        key = self._key(source.device)
        index = key[0]
        edges = int(source.shape[0])
        nodes = int(x_full.shape[0])
        # Shape-only choice: visit edges in source-node ranges whose feature
        # rows (about 8 MiB each) stay warm in L2 while their edges run.
        buckets = min(split_leaf.MAX_BUCKETS, -(-(nodes * _NODE_BYTES) // _BUCKET_BYTES))
        use_perm = buckets > 1
        # A general working-set specialization, independent of edge count,
        # topology and numerical values. The existing8MiB bucket threshold
        # separates the two measured memory/compute schedules.
        if not use_perm:
            from . import forward_small as leaf

            schedule = "register_high_three_stage"
        else:
            from . import forward as leaf

            schedule = "register_high_peer16_packed_three_stage"
        with torch.cuda.device(index):
            n_sm = self._sm_count(source.device)
            if use_perm:
                perm = torch.empty(edges, dtype=torch.int32, device=source.device)
                chunks = (edges + split_leaf.SPLIT_CHUNK - 1) // split_leaf.SPLIT_CHUNK
                # Bound each scatter CTA's redundant histogram scan to32KiB.
                # Every count entry is written; no zero/memset launch is needed.
                fused_prefix = chunks <= 1024
                counts = torch.empty((buckets, chunks), dtype=torch.int32, device=source.device)
                skey = (*key, buckets, fused_prefix)
                kernels = self._split.get(skey)
                if kernels is None:
                    with self._lock:
                        kernels = self._split.get(skey)
                        if kernels is None:
                            operation = split_leaf.EdgeBuckets(buckets, fused_prefix)
                            fake_stream = make_fake_stream(use_tvm_ffi_env_stream=True)
                            count_kernel = compile_kernel(
                                split_leaf.cute.compile,
                                operation.count,
                                self._dyn(edge_index, 1),
                                self._dyn(counts, 1, 4),
                                split_leaf.cutlass.Int32(nodes),
                                fake_stream,
                                options="--enable-tvm-ffi",
                            )
                            prefix_kernel = None
                            if not fused_prefix:
                                prefix_kernel = compile_kernel(
                                    split_leaf.cute.compile,
                                    operation.prefix,
                                    self._dyn(counts, 1, 4),
                                    fake_stream,
                                    options="--enable-tvm-ffi",
                                )
                            scatter_kernel = compile_kernel(
                                split_leaf.cute.compile,
                                operation.scatter,
                                self._dyn(edge_index, 1),
                                self._dyn(perm, 0, 4),
                                self._dyn(counts, 1, 4),
                                split_leaf.cutlass.Int32(nodes),
                                fake_stream,
                                options="--enable-tvm-ffi",
                            )
                            kernels = (count_kernel, prefix_kernel, scatter_kernel)
                            self._split[skey] = kernels
                kernels[0](edge_index, counts, nodes)
                if not fused_prefix:
                    kernels[1](counts)
                kernels[2](edge_index, perm, counts, nodes)
            else:
                # Unused by the identity-order kernel; any int32 vector will do.
                perm = edge_index[0]
            arguments = (
                source,
                forward_big.view(_RADIAL_WIDTH, _PATH),
                forward_small.view(_RADIAL_WIDTH, _PATH),
                bias,
                x_full,
                edge_index,
                wigner,
                perm,
                m0,
                m1,
                m2,
            )
            fkey = (*key, schedule, use_perm, row_scale is not None, source_row_scale is not None)
            compiled = self._forward.get(fkey)
            if compiled is None:
                with self._lock:
                    compiled = self._forward.get(fkey)
                    if compiled is None:
                        # Only compilation needs DLPack descriptors; TVM-FFI takes
                        # the live tensors on each current-stream call.
                        views = (
                            self._dyn(arguments[0], 1),
                            *(self._stat(tensor) for tensor in arguments[1:4]),
                            self._dyn(arguments[4], 2),
                            self._dyn(arguments[5], 1),
                            self._dyn(arguments[6], 1),
                            self._dyn(arguments[7], 0, 4),
                            *(self._dyn(tensor, 1) for tensor in arguments[8:]),
                        )
                        compiled = compile_kernel(
                            leaf.cute.compile,
                            leaf.RadialWignerFused(
                                use_perm,
                                emit_row_scale=row_scale is not None,
                                scale_source=source_row_scale is not None,
                            ),
                            *views,
                            leaf.cutlass.Int32(n_sm),
                            make_fake_stream(use_tvm_ffi_env_stream=True),
                            mRowScale=self._dyn(row_scale, 0) if row_scale is not None else None,
                            mSourceScale=self._dyn(source_row_scale, 0)
                            if source_row_scale is not None
                            else None,
                            options="--enable-tvm-ffi",
                        )
                        self._forward[fkey] = compiled
            # CuTe keeps optional Python argument slots, including a leading None.
            if source_row_scale is not None:
                scales = (row_scale, source_row_scale)
            else:
                scales = () if row_scale is None else (row_scale,)
            compiled(*arguments, n_sm, *scales)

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
        source_row_scale: Tensor | None = None,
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

            # clusters of CLUSTER_M CTAs share the multicast weight stream; keep every cluster co-resident
            grid = min(num_tiles, self._cluster_ctas(source.device, leaf.CLUSTER_M))
            grid = max(grid, -(-num_tiles // leaf.MAXK))
            grid = -(-grid // leaf.CLUSTER_M) * leaf.CLUSTER_M
            arguments = (
                gm0,
                gm1,
                gm2,
                source,
                forward_big.view(_RADIAL_WIDTH, _PATH),
                forward_small.view(_RADIAL_WIDTH, _PATH),
                bias,
                backward_big.view(_RADIAL_WIDTH, _PATH),
                backward_small.view(_RADIAL_WIDTH, _PATH),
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
            key = (index, architecture, use_permutation, source_row_scale is not None)
            compiled = self._backward.get(key)
            if compiled is None:
                with self._lock:
                    compiled = self._backward.get(key)
                    if compiled is None:
                        operation = leaf.FusedRadialWigner(
                            use_permutation,
                            scale_source=source_row_scale is not None,
                            scale_grad_radial=source_row_scale is not None,
                        )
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
                            mSourceScale=self._dyn(source_row_scale, 0)
                            if source_row_scale is not None
                            else None,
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
                    *((source_row_scale,) if source_row_scale is not None else ()),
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
    *,
    row_scale: Tensor | None = None,
    source_row_scale: Tensor | None = None,
) -> None:
    """Write all three Conv1 inputs without materializing radial-FC3 output."""
    edges = compact_indices(edges, name="edges")
    if source.shape[0] == 0:
        return
    _RUNTIME.run_forward(
        source, big, small, bias, x, edges, wigner, m0, m1, m2, row_scale, source_row_scale
    )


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
    *,
    source_row_scale: Tensor | None = None,
) -> None:
    """Overwrite source/Wigner gradients and add node gradients to grad_x.

    Autograd supplies zeroed storage; lower-level callers may supply an accumulator."""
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
        source_row_scale,
    )
