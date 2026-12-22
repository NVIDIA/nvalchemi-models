# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CuTe task emitter for the live indexed-skip schedule."""

from dataclasses import dataclass
from threading import RLock
from typing import Any

import cutlass
import cutlass.cute as cute
import torch
from cuda.bindings.driver import CUstream
from cutlass.cute.runtime import make_fake_stream, make_fake_tensor

from nvalchemi_models._kernels.fastf32.runtime import (
    cached_kernel,
    compile_kernel,
    current_cuda_stream_handle,
    device_capability,
)
from nvalchemi_models._kernels.fastf32.validation import TENSOR_ALIGNMENT

from .plan import TILE_ROWS

_WARP_SIZE = 32
_DIRECTIONS = 4


@dataclass(frozen=True, slots=True)
class _CompileKey:
    """Per-model geometry and device, shared across live batch sizes."""

    device_index: int
    architecture: tuple[int, int]
    route_count: int
    component_width: int
    counts: tuple[int, ...]
    groups: tuple[int, ...]


_CACHE: dict[_CompileKey, Any] = {}
_LOCK = RLock()


class _EmitTasks:
    def __init__(self, key: _CompileKey):
        self.route_count = key.route_count
        self.counts = key.counts
        self.groups = key.groups

    @cute.jit
    def __call__(
        self,
        offsets: cute.Tensor,
        components: cute.Tensor,
        forward0: cute.Tensor,
        backward0: cute.Tensor,
        forward1: cute.Tensor,
        backward1: cute.Tensor,
        rows: cutlass.Int32,
        stream: CUstream,
    ):
        chunks = cute.ceil_div(rows, TILE_ROWS * _WARP_SIZE)
        tensors = (offsets, components, forward0, backward0, forward1, backward1)
        if chunks == 1:
            # Keep all four directions together when every route fits one chunk.
            self.kernel(*tensors, 1).launch(
                grid=(1, self.route_count, 1),
                block=(_WARP_SIZE, _DIRECTIONS, 1),
                stream=stream,
            )
        else:
            # Give forward and backward work separate CTAs on larger batches.
            self.kernel(*tensors, 2).launch(
                grid=(2, self.route_count, chunks),
                block=(_WARP_SIZE, _DIRECTIONS // 2, 1),
                stream=stream,
            )

    @cute.kernel
    def kernel(
        self,
        offsets: cute.Tensor,
        components: cute.Tensor,
        forward0: cute.Tensor,
        backward0: cute.Tensor,
        forward1: cute.Tensor,
        backward1: cute.Tensor,
        direction_groups: cutlass.Constexpr,
    ):
        direction_group, route, chunk = cute.arch.block_idx()
        lane, warp, _ = cute.arch.thread_idx()
        direction = direction_group + direction_groups * warp
        start = offsets[route]
        end = offsets[route + 1]
        route_tiles = cute.ceil_div(end - start, TILE_ROWS)
        chunk_start = chunk * _WARP_SIZE
        if chunk_start < route_tiles:
            # Each lane counts the tiles of earlier routes in its column.
            tiles_before = cutlass.Int32(0)
            for base in cutlass.range_constexpr(0, self.route_count - 1, _WARP_SIZE):
                earlier = base + lane
                if earlier < route:
                    tiles_before += cute.ceil_div(
                        offsets[earlier + 1] - offsets[earlier], TILE_ROWS
                    )
            prefix = cute.arch.warp_redux_sync(tiles_before, "add")

            tile = chunk_start + lane
            if tile < route_tiles:
                tables = (forward0, backward0, forward1, backward1)
                tile_start = start + tile * TILE_ROWS
                valid_rows = cutlass.min(TILE_ROWS, end - tile_start)
                for index in cutlass.range_constexpr(_DIRECTIONS):
                    if direction == index:
                        table = tables[index]
                        count = self.counts[index]
                        group_base = route * self.groups[index]
                        for component in cutlass.range(count):
                            row = prefix * count + component * route_tiles + tile
                            table[row, 0] = tile_start
                            table[row, 1] = valid_rows
                            table[row, 2] = components[index, component, 1]
                            table[row, 3] = group_base + components[index, component, 2]
                            table[row, 4] = components[index, component, 0]


@cached_kernel(_CACHE, _LOCK)
def _get_compiled(key: _CompileKey):
    offsets = make_fake_tensor(cutlass.Int32, (key.route_count + 1,), (1,), assumed_align=4)
    components = make_fake_tensor(
        cutlass.Int32,
        (_DIRECTIONS, key.component_width, 3),
        (key.component_width * 3, 3, 1),
        assumed_align=TENSOR_ALIGNMENT,
    )
    tables = tuple(
        make_fake_tensor(
            cutlass.Int32, (cute.sym_int32(), 5), (5, 1), assumed_align=TENSOR_ALIGNMENT
        )
        for _ in range(_DIRECTIONS)
    )
    return compile_kernel(
        cute.compile,
        _EmitTasks(key),
        offsets,
        components,
        *tables,
        cutlass.Int32(0),
        stream=make_fake_stream(use_tvm_ffi_env_stream=False),
        options="--enable-tvm-ffi",
    )


def emit_tasks(
    offsets: torch.Tensor,
    components: torch.Tensor,
    tables: tuple[torch.Tensor, ...],
    rows: int,
    counts: tuple[int, ...],
    groups: tuple[int, ...],
) -> None:
    """Fill the active prefix of each padded table on the caller's CUDA stream."""
    device = offsets.device
    key = _CompileKey(
        device.index,
        device_capability(device),
        offsets.shape[0] - 1,
        components.shape[1],
        counts,
        groups,
    )
    with torch.cuda.device(device):
        compiled = _get_compiled(key)
        stream = current_cuda_stream_handle(device)
        compiled(offsets, components, *tables, rows, CUstream(stream))
