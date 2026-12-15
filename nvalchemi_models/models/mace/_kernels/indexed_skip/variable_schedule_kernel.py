# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Padded GPU task emitter for the live indexed-skip schedule."""

import triton
import triton.language as tl


@triton.jit
def emit_tasks(
    offsets,
    components,
    forward0,
    backward0,
    forward1,
    backward1,
    ROUTES: tl.constexpr,
    ROUTE_BLOCK: tl.constexpr,
    TILE: tl.constexpr,
    TILE_BLOCK: tl.constexpr,
    COMPONENTS: tl.constexpr,
    GROUPS: tl.constexpr,
    COMPONENT_WIDTH: tl.constexpr,
):
    route = tl.program_id(0)
    direction = tl.program_id(1)
    chunk = tl.program_id(2)
    start = tl.load(offsets + route)
    end = tl.load(offsets + route + 1)
    route_tiles = tl.cdiv(end - start, TILE)
    if chunk * TILE_BLOCK < route_tiles:
        earlier = tl.arange(0, ROUTE_BLOCK)
        mask = (earlier < route) & (earlier < ROUTES)
        counts = tl.load(offsets + earlier + 1, mask, other=0) - tl.load(
            offsets + earlier, mask, other=0
        )
        prefix = tl.sum(tl.cdiv(counts, TILE), 0)
        tile = chunk * TILE_BLOCK + tl.arange(0, TILE_BLOCK)
        active = tile < route_tiles
        tile_start = start + tile * TILE
        valid_rows = tl.minimum(TILE, end - tile_start)

        # Keep schedule ABI and fixed kernels intact. Every table has its own
        # aligned base and every unfilled descriptor is already a safe zero row.
        for index in tl.static_range(4):
            if direction == index:
                if index == 0:
                    table = forward0
                elif index == 1:
                    table = backward0
                elif index == 2:
                    table = forward1
                else:
                    table = backward1
                for component in range(COMPONENTS[index]):
                    entry = components + (index * COMPONENT_WIDTH + component) * 3
                    row = table + (prefix * COMPONENTS[index] + component * route_tiles + tile) * 5
                    tl.store(row + 0, tile_start, active)
                    tl.store(row + 1, valid_rows, active)
                    tl.store(row + 2, tl.load(entry + 1), active)
                    tl.store(row + 3, route * GROUPS[index] + tl.load(entry + 2), active)
                    tl.store(row + 4, tl.load(entry), active)
