# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Architecture-neutral layout for UMA's reordered Conv2 contraction.

The post-reduce boundary first rotates and reduces edge rows into node-owned
logical GEMM inputs.  Each physical 128x128 Conv2 weight block is reused for
all ``2 * degree + 1`` output rows of its irrep.  This module describes that
mapping without importing Torch, CuTe, or an architecture-specific backend.
"""

from __future__ import annotations

import functools
from dataclasses import dataclass

from nvalchemi_models.models.uma._kernels.spec import BF16X6_PATH_WIDTH, UMA_M, UMA_S, UMASpec

# These caps keep a degree/order group intact.  Forward limits per-thread FP32
# accumulators; backward limits the node-owned FP32 aggregate slab to 126 KiB
# for the current 128-channel specs.  Backends remain free to request a smaller
# cap when another resource competes for registers or shared memory.
DEFAULT_FORWARD_LOGICAL_TILE_CAP = 144
DEFAULT_BACKWARD_LOGICAL_TILE_CAP = 252


@dataclass(frozen=True, slots=True)
class PostReduceQMapping:
    """One signed-q column of a compact inverse-Wigner degree block."""

    degree: int
    signed_order: int
    q_column: int
    matrix_order: int
    matrix_output_block: int
    matrix_input_blocks: tuple[int, ...]
    source_rows: tuple[int, ...]
    source_indices: tuple[int, ...]
    contribution_start: int
    physical_path_indices: tuple[int, ...]

    @property
    def contribution_count(self) -> int:
        """Return the contribution count metadata for this kernel contract."""
        return len(self.matrix_input_blocks)


@dataclass(frozen=True, slots=True)
class PostReduceDegreeLayout:
    """Canonical source cache and q traversal for one output degree."""

    degree: int
    output_row_offset: int
    wigner_offset: int
    logical_offset: int
    source_rows: tuple[int, ...]
    q_mappings: tuple[PostReduceQMapping, ...]
    bias_q_column: int

    @property
    def output_rows(self) -> int:
        """Return the output rows metadata for this kernel contract."""
        return 2 * self.degree + 1

    @property
    def retained_rows(self) -> int:
        """Return the retained rows metadata for this kernel contract."""
        return len(self.q_mappings)

    @property
    def contribution_count(self) -> int:
        """Return the contribution count metadata for this kernel contract."""
        return sum(mapping.contribution_count for mapping in self.q_mappings)

    @property
    def logical_path_count(self) -> int:
        """Return the logical path count metadata for this kernel contract."""
        return self.output_rows * self.contribution_count

    @property
    def physical_path_indices(self) -> tuple[int, ...]:
        """Return the physical path indices metadata for this kernel contract."""
        return tuple(
            path_index
            for mapping in self.q_mappings
            for path_index in mapping.physical_path_indices
        )


@dataclass(frozen=True, slots=True)
class PostReducePhysicalPath:
    """One unique 128x128 Conv2 weight block and its logical irrep run."""

    index: int
    degree: int
    signed_order: int
    q_column: int
    matrix_order: int
    matrix_output_block: int
    matrix_input_block: int
    source_row: int
    output_row_offset: int
    wigner_offset: int
    logical_offset: int
    irrep_dim: int
    retained_rows: int

    @property
    def weight_key(self) -> tuple[int, int, int]:
        """``(matrix, output block, input block)`` physical identity."""
        return (
            self.matrix_order,
            self.matrix_output_block,
            self.matrix_input_block,
        )

    @property
    def logical_offsets(self) -> tuple[int, ...]:
        """Return the logical offsets metadata for this kernel contract."""
        return tuple(range(self.logical_offset, self.logical_offset + self.irrep_dim))

    @property
    def output_rows(self) -> tuple[int, ...]:
        """Return the output rows metadata for this kernel contract."""
        return tuple(range(self.output_row_offset, self.output_row_offset + self.irrep_dim))

    @property
    def wigner_indices(self) -> tuple[int, ...]:
        """Compact inverse-Wigner entries paired with this logical run."""
        return tuple(
            self.wigner_offset + row * self.retained_rows + self.q_column
            for row in range(self.irrep_dim)
        )


@dataclass(frozen=True, slots=True)
class PostReduceLogicalPath:
    """One materialized aggregate block within a physical path's irrep."""

    index: int
    physical_path_index: int
    degree_output_row: int
    output_row: int
    wigner_index: int
    source_row: int


@dataclass(frozen=True, slots=True)
class PostReduceTile:
    """Whole degree/order groups that may be processed by one safe tile."""

    index: int
    degree_order_pairs: tuple[tuple[int, int], ...]
    physical_path_indices: tuple[int, ...]
    logical_offsets: tuple[int, ...]
    source_rows: tuple[int, ...]
    channels: int

    @property
    def logical_path_count(self) -> int:
        """Return the logical path count metadata for this kernel contract."""
        return len(self.logical_offsets)

    @property
    def fp32_shared_bytes(self) -> int:
        """Storage for the tile's node-owned aggregate slab."""
        return self.logical_path_count * self.channels * 4

    @property
    def degrees(self) -> tuple[int, ...]:
        """Return the degrees metadata for this kernel contract."""
        return tuple(dict.fromkeys(degree for degree, _order in self.degree_order_pairs))

    @property
    def matrix_orders(self) -> tuple[int, ...]:
        """Return the matrix orders metadata for this kernel contract."""
        return tuple(dict.fromkeys(order for _degree, order in self.degree_order_pairs))


@dataclass(frozen=True, slots=True)
class PostReduceLayout:
    """Complete canonical post-reduce descriptor for one :class:`UMASpec`."""

    spec: UMASpec
    degrees: tuple[PostReduceDegreeLayout, ...]
    physical_paths: tuple[PostReducePhysicalPath, ...]
    logical_paths: tuple[PostReduceLogicalPath, ...]
    forward_tiles: tuple[PostReduceTile, ...]
    backward_tiles: tuple[PostReduceTile, ...]
    forward_logical_tile_cap: int
    backward_logical_tile_cap: int

    @property
    def physical_path_count(self) -> int:
        """Return the physical path count metadata for this kernel contract."""
        return len(self.physical_paths)

    @property
    def logical_path_count(self) -> int:
        """Return the logical path count metadata for this kernel contract."""
        return len(self.logical_paths)


def _validate_spec(spec: UMASpec) -> None:
    if not isinstance(spec, UMASpec):
        raise TypeError("spec must be a UMASpec")
    if spec.hidden_channels != BF16X6_PATH_WIDTH or spec.sphere_channels != BF16X6_PATH_WIDTH:
        raise ValueError(
            "post-reduce layouts currently require exactly one 128-channel block per spherical row"
        )


def _degree_source_rows(spec: UMASpec, degree: int) -> tuple[int, ...]:
    """Cache each needed M-major order once, in first-q-use order."""
    seen_orders: set[int] = set()
    source_rows: list[int] = []
    for signed_order in spec.post_reduce_signed_orders[degree]:
        order = abs(signed_order)
        if order in seen_orders:
            continue
        seen_orders.add(order)
        start = spec.m_row_offsets[order]
        source_rows.extend(range(start, start + spec.m_row_counts[order]))
    return tuple(source_rows)


def _matrix_output_block(spec: UMASpec, degree: int, signed_order: int) -> int:
    order = abs(signed_order)
    block = degree - order
    if signed_order < 0:
        # Nonzero-order matrices store positive rows followed by negative rows.
        block += spec.m_degree_counts[order]
    return block


def _make_canonical_paths(
    spec: UMASpec,
) -> tuple[
    tuple[PostReduceDegreeLayout, ...],
    tuple[PostReducePhysicalPath, ...],
    tuple[PostReduceLogicalPath, ...],
]:
    degrees: list[PostReduceDegreeLayout] = []
    physical_paths: list[PostReducePhysicalPath] = []
    logical_paths: list[PostReduceLogicalPath] = []

    for degree, signed_orders in enumerate(spec.post_reduce_signed_orders):
        output_rows = spec.degree_row_counts[degree]
        retained_rows = spec.retained_degree_row_counts[degree]
        output_row_offset = spec.degree_row_offsets[degree]
        wigner_offset = spec.compact_wigner_offsets[degree]
        degree_logical_offset = spec.post_reduce_aggregate_offsets[degree]
        cached_source_rows = _degree_source_rows(spec, degree)
        cached_source_indices = {
            source_row: index for index, source_row in enumerate(cached_source_rows)
        }

        q_mappings: list[PostReduceQMapping] = []
        contribution = 0
        for q_column, signed_order in enumerate(signed_orders):
            matrix_order = abs(signed_order)
            source_start = spec.m_row_offsets[matrix_order]
            source_count = spec.m_row_counts[matrix_order]
            source_rows = tuple(range(source_start, source_start + source_count))
            source_indices = tuple(cached_source_indices[source_row] for source_row in source_rows)
            input_blocks = tuple(range(source_count))
            output_block = _matrix_output_block(spec, degree, signed_order)
            first_path = len(physical_paths)

            for input_block, source_row in zip(
                input_blocks,
                source_rows,
                strict=True,
            ):
                physical_index = len(physical_paths)
                logical_offset = degree_logical_offset + contribution * output_rows
                physical_path = PostReducePhysicalPath(
                    index=physical_index,
                    degree=degree,
                    signed_order=signed_order,
                    q_column=q_column,
                    matrix_order=matrix_order,
                    matrix_output_block=output_block,
                    matrix_input_block=input_block,
                    source_row=source_row,
                    output_row_offset=output_row_offset,
                    wigner_offset=wigner_offset,
                    logical_offset=logical_offset,
                    irrep_dim=output_rows,
                    retained_rows=retained_rows,
                )
                physical_paths.append(physical_path)
                for degree_output_row, (
                    logical_index,
                    output_row,
                    wigner_index,
                ) in enumerate(
                    zip(
                        physical_path.logical_offsets,
                        physical_path.output_rows,
                        physical_path.wigner_indices,
                        strict=True,
                    )
                ):
                    logical_paths.append(
                        PostReduceLogicalPath(
                            index=logical_index,
                            physical_path_index=physical_index,
                            degree_output_row=degree_output_row,
                            output_row=output_row,
                            wigner_index=wigner_index,
                            source_row=source_row,
                        )
                    )
                contribution += 1

            q_mappings.append(
                PostReduceQMapping(
                    degree=degree,
                    signed_order=signed_order,
                    q_column=q_column,
                    matrix_order=matrix_order,
                    matrix_output_block=output_block,
                    matrix_input_blocks=input_blocks,
                    source_rows=source_rows,
                    source_indices=source_indices,
                    contribution_start=contribution - len(input_blocks),
                    physical_path_indices=tuple(range(first_path, len(physical_paths))),
                )
            )

        degrees.append(
            PostReduceDegreeLayout(
                degree=degree,
                output_row_offset=output_row_offset,
                wigner_offset=wigner_offset,
                logical_offset=degree_logical_offset,
                source_rows=cached_source_rows,
                q_mappings=tuple(q_mappings),
                bias_q_column=signed_orders.index(0),
            )
        )

    # Logical indices are the externally visible aggregate-block ABI.
    logical_paths.sort(key=lambda path: path.index)
    return tuple(degrees), tuple(physical_paths), tuple(logical_paths)


def _make_tile(
    index: int,
    degree_order_pairs: tuple[tuple[int, int], ...],
    physical_paths: tuple[PostReducePhysicalPath, ...],
    channels: int,
) -> PostReduceTile:
    selected = set(degree_order_pairs)
    paths = tuple(path for path in physical_paths if (path.degree, path.matrix_order) in selected)
    return PostReduceTile(
        index=index,
        degree_order_pairs=degree_order_pairs,
        physical_path_indices=tuple(path.index for path in paths),
        logical_offsets=tuple(
            logical_offset for path in paths for logical_offset in path.logical_offsets
        ),
        source_rows=tuple(sorted({path.source_row for path in paths})),
        channels=channels,
    )


def _partition_tiles(
    spec: UMASpec,
    physical_paths: tuple[PostReducePhysicalPath, ...],
    *,
    logical_cap: int,
) -> tuple[PostReduceTile, ...]:
    if type(logical_cap) is not int:
        raise TypeError("logical tile cap must be an int")
    if logical_cap < 1:
        raise ValueError("logical tile cap must be positive")

    if spec.post_reduce_logical_paths <= logical_cap:
        all_pairs = tuple(
            (degree, order)
            for degree in range(spec.lmax + 1)
            for order in range(min(degree, spec.mmax) + 1)
        )
        return (_make_tile(0, all_pairs, physical_paths, spec.sphere_channels),)

    # Preserve both signs of a nonzero order and all inputs feeding one degree.
    # Keeping those atomic groups together lets a kernel reuse the same cached
    # source rows and avoids partial reductions at tile boundaries.
    groups: list[tuple[tuple[int, int], int]] = []
    for order in range(spec.mmax + 1):
        sign_count = 1 if order == 0 else 2
        input_blocks = spec.m_row_counts[order]
        for degree in range(order, spec.lmax + 1):
            logical_count = sign_count * input_blocks * spec.degree_row_counts[degree]
            groups.append(((degree, order), logical_count))

    tiles: list[PostReduceTile] = []
    current_pairs: list[tuple[int, int]] = []
    current_count = 0
    current_order = 0
    for pair, logical_count in groups:
        _degree, order = pair
        if logical_count > logical_cap:
            raise ValueError(
                f"degree/order group {pair} needs {logical_count} logical "
                f"paths, exceeding tile cap {logical_cap}"
            )
        if current_pairs and (
            order != current_order or current_count + logical_count > logical_cap
        ):
            tiles.append(
                _make_tile(
                    len(tiles),
                    tuple(current_pairs),
                    physical_paths,
                    spec.sphere_channels,
                )
            )
            current_pairs = []
            current_count = 0
        current_order = order
        current_pairs.append(pair)
        current_count += logical_count

    if current_pairs:
        tiles.append(
            _make_tile(
                len(tiles),
                tuple(current_pairs),
                physical_paths,
                spec.sphere_channels,
            )
        )
    return tuple(tiles)


def _validate_layout(layout: PostReduceLayout) -> None:
    spec = layout.spec
    if layout.physical_path_count != spec.post_reduce_physical_paths:
        raise RuntimeError("physical post-reduce path count disagrees with UMASpec")
    if layout.logical_path_count != spec.post_reduce_logical_paths:
        raise RuntimeError("logical post-reduce path count disagrees with UMASpec")
    if tuple(path.index for path in layout.logical_paths) != tuple(
        range(layout.logical_path_count)
    ):
        raise RuntimeError("logical post-reduce offsets must be contiguous")
    weight_keys = tuple(path.weight_key for path in layout.physical_paths)
    if len(set(weight_keys)) != len(weight_keys):
        raise RuntimeError("every physical Conv2 block must have one canonical path")

    expected_counts = {
        UMA_S.cache_key: (29, 111),
        UMA_M.cache_key: (125, 761),
    }
    expected = expected_counts.get(spec.cache_key)
    actual = (layout.physical_path_count, layout.logical_path_count)
    if expected is not None and actual != expected:
        raise RuntimeError(f"{spec.key} post-reduce layout changed from {expected} to {actual}")

    expected_indices = tuple(range(layout.physical_path_count))
    expected_offsets = tuple(range(layout.logical_path_count))
    for direction, tiles, cap in (
        ("forward", layout.forward_tiles, layout.forward_logical_tile_cap),
        ("backward", layout.backward_tiles, layout.backward_logical_tile_cap),
    ):
        path_indices = tuple(index for tile in tiles for index in tile.physical_path_indices)
        logical_offsets = tuple(offset for tile in tiles for offset in tile.logical_offsets)
        if tuple(sorted(path_indices)) != expected_indices:
            raise RuntimeError(f"{direction} tiles must cover every physical path once")
        if tuple(sorted(logical_offsets)) != expected_offsets:
            raise RuntimeError(f"{direction} tiles must cover every logical path once")
        if any(tile.logical_path_count > cap for tile in tiles):
            raise RuntimeError(f"{direction} tile exceeds its logical-path cap")


@functools.cache
def make_post_reduce_layout(
    spec: UMASpec,
    *,
    forward_logical_tile_cap: int = DEFAULT_FORWARD_LOGICAL_TILE_CAP,
    backward_logical_tile_cap: int = DEFAULT_BACKWARD_LOGICAL_TILE_CAP,
) -> PostReduceLayout:
    """Generate the immutable reordered-Conv2 descriptor for ``spec``."""
    _validate_spec(spec)
    degrees, physical_paths, logical_paths = _make_canonical_paths(spec)
    layout = PostReduceLayout(
        spec=spec,
        degrees=degrees,
        physical_paths=physical_paths,
        logical_paths=logical_paths,
        forward_tiles=_partition_tiles(
            spec,
            physical_paths,
            logical_cap=forward_logical_tile_cap,
        ),
        backward_tiles=_partition_tiles(
            spec,
            physical_paths,
            logical_cap=backward_logical_tile_cap,
        ),
        forward_logical_tile_cap=forward_logical_tile_cap,
        backward_logical_tile_cap=backward_logical_tile_cap,
    )
    _validate_layout(layout)
    return layout


__all__ = [
    "DEFAULT_BACKWARD_LOGICAL_TILE_CAP",
    "DEFAULT_FORWARD_LOGICAL_TILE_CAP",
    "PostReduceDegreeLayout",
    "PostReduceLayout",
    "PostReduceLogicalPath",
    "PostReducePhysicalPath",
    "PostReduceQMapping",
    "PostReduceTile",
    "make_post_reduce_layout",
]
