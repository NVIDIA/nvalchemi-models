# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Coverage for padded MACE indexed-skip schedules."""

from collections import Counter
from types import SimpleNamespace

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode

from nvalchemi_models.models.mace._kernels.indexed_skip.plan import TILE_ROWS, _task_rows
from nvalchemi_models.models.mace._kernels.indexed_skip.variable_schedule import _build_skip_tables


def _components_and_groups():
    """Use distinct source/destination offsets and groups in every direction."""
    descriptors = (
        ((7, 0, 1), (19, 64, 0)),
        ((83, 128, 2),),
        ((131, 192, 0), (211, 256, 1)),
        ((307, 320, 1),),
    )
    width = max(map(len, descriptors))
    components = torch.tensor(
        [items + ((0, 0, 0),) * (width - len(items)) for items in descriptors],
        dtype=torch.int32,
        device="cuda",
    )
    groups = (3, 4, 2, 5)
    counts = tuple(map(len, descriptors))
    return descriptors, components, counts, groups


def _assert_tables_match_task_rows(actual, species, descriptors, counts, groups, *, route_count=4):
    species_list = species.tolist()
    route_histogram = Counter(species_list)
    route_counts = tuple(route_histogram[route] for route in range(route_count))
    assert actual[0].tolist() == sorted(range(len(species_list)), key=species_list.__getitem__)
    assert actual[0].dtype == torch.int32
    assert len({table.untyped_storage().data_ptr() for table in actual[1:]}) == 4
    capacity = (len(species_list) + (TILE_ROWS - 1) * route_count) // TILE_ROWS
    for descriptor, component_count, group_count, table in zip(
        descriptors, counts, groups, actual[1:], strict=True
    ):
        kwargs = tuple(
            SimpleNamespace(source_offset=src, destination_offset=dst, local_group=group)
            for src, dst, group in descriptor
        )
        expected, _ = _task_rows(route_counts, kwargs, groups_per_route=group_count)
        assert [tuple(row) for row in table[: len(expected)].tolist()] == expected
        assert table.shape == (capacity * component_count, 5)
        assert table.dtype == torch.int32 and table.is_contiguous()
        assert table.data_ptr() % 16 == 0
        assert not table[len(expected) :].count_nonzero().item()


def test_variable_task_capacity_depends_only_on_metadata_under_fake_tensor():
    with FakeTensorMode():
        for rows in (63, 131, 259):
            routes = torch.empty(rows, device="cuda", dtype=torch.int32)
            boundaries = torch.empty(5, device="cuda", dtype=torch.int32)
            components = torch.empty((4, 2, 3), device="cuda", dtype=torch.int32)
            permutation, f0, b0, f1, b1 = _build_skip_tables(
                routes, boundaries, components, [2, 2, 1, 1], [2, 2, 1, 1]
            )
            capacity = (rows + 63 * 4) // 64
            assert permutation.shape == (rows,)
            assert [t.shape for t in (f0, b0, f1, b1)] == [(capacity * n, 5) for n in (2, 2, 1, 1)]
            assert all(t.dtype == torch.int32 for t in (permutation, f0, b0, f1, b1))


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_variable_real_prefix_and_safe_padding_for_changed_orders():
    flat = ((0, 0, 0), (64, 64, 1))
    narrow = ((0, 0, 0),)
    components = torch.tensor(
        [flat, flat, narrow + ((0, 0, 0),), narrow + ((0, 0, 0),)],
        device="cuda",
        dtype=torch.int32,
    )
    boundaries = torch.arange(5, device="cuda", dtype=torch.int32)
    inputs = ([3, 0] * 65 + [3], [1] * 61 + [3] * 63 + [0, 2, 3, 0, 2, 3, 0])
    snapshots = []
    for values in inputs:
        routes = torch.tensor(values, device="cuda", dtype=torch.int32)
        actual = _build_skip_tables(routes, boundaries, components, [2, 2, 1, 1], [2, 2, 1, 1])
        expected_perm = sorted(range(len(values)), key=values.__getitem__)
        assert actual[0].tolist() == expected_perm
        counts = tuple(values.count(route) for route in range(4))
        for desc, groups, table in zip(
            (flat, flat, narrow, narrow), (2, 2, 1, 1), actual[1:], strict=True
        ):
            kwargs = tuple(
                SimpleNamespace(source_offset=src, destination_offset=dst, local_group=group)
                for src, dst, group in desc
            )
            expected, _ = _task_rows(counts, kwargs, groups_per_route=groups)
            assert list(map(tuple, table[: len(expected)].tolist())) == expected
            assert not table[len(expected) :].count_nonzero().item()
        snapshots.append((actual, [t.clone() for t in actual]))
    for actual, frozen in snapshots:
        assert all(torch.equal(a, b) for a, b in zip(actual, frozen, strict=True))


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_variable_tables_match_cpu_tasks_for_skew_empty_routes_and_large_prefixes():
    descriptors, components, counts, groups = _components_and_groups()
    boundaries = torch.arange(5, device="cuda", dtype=torch.int32)
    # Route 1 is empty, and the occupied routes have skewed, partial tails.
    species = torch.tensor([0] * 130 + [2] * 130 + [3], device="cuda", dtype=torch.int32)

    actual = _build_skip_tables(species, boundaries, components, list(counts), list(groups))

    _assert_tables_match_task_rows(actual, species, descriptors, counts, groups)


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_variable_tables_handle_route_prefixes_beyond_32_and_64_routes():
    descriptors, components, counts, groups = _components_and_groups()
    route_count = 80
    boundaries = torch.arange(route_count + 1, device="cuda", dtype=torch.int32)
    # Route 70 follows a prefix larger than 64 route indices. Route 79 tests
    # another prefix after route 70 has contributed a partial tile.
    species = torch.tensor([0] * 65 + [70] * 65 + [79], device="cuda", dtype=torch.int32)

    actual = _build_skip_tables(species, boundaries, components, list(counts), list(groups))

    _assert_tables_match_task_rows(
        actual, species, descriptors, counts, groups, route_count=route_count
    )


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_variable_emitter_reuses_compiled_key_across_symbolic_row_sizes():
    from nvalchemi_models.models.mace._kernels.indexed_skip.variable_schedule_kernel import (
        _get_compiled,
    )

    descriptors, components, counts, _ = _components_and_groups()
    boundaries = torch.arange(5, device="cuda", dtype=torch.int32)
    groups = (101, 103, 107, 109)
    cache_size = _get_compiled.cache_info().currsize

    for rows in (TILE_ROWS, TILE_ROWS * 32, TILE_ROWS * 32 + 1):
        species = torch.zeros(rows, device="cuda", dtype=torch.int32)
        actual = _build_skip_tables(species, boundaries, components, list(counts), list(groups))
        _assert_tables_match_task_rows(actual, species, descriptors, counts, groups)
        assert _get_compiled.cache_info().currsize == cache_size + 1


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_empty_variable_schedule_does_not_launch_emitter(monkeypatch):
    from nvalchemi_models.models.mace._kernels.indexed_skip import (
        variable_schedule_kernel,
    )

    def unexpected_launch(*args):
        pytest.fail("an empty schedule must not launch the task emitter")

    monkeypatch.setattr(variable_schedule_kernel, "emit_tasks", unexpected_launch)
    _, components, counts, groups = _components_and_groups()
    boundaries = torch.arange(5, device="cuda", dtype=torch.int32)
    species = torch.empty(0, device="cuda", dtype=torch.int32)

    actual = _build_skip_tables(species, boundaries, components, list(counts), list(groups))

    capacity = (TILE_ROWS - 1) * (boundaries.numel() - 1) // TILE_ROWS
    assert actual[0].shape == (0,)
    assert all(
        table.shape == (capacity * count, 5)
        for table, count in zip(actual[1:], counts, strict=True)
    )
    assert all(not table.count_nonzero().item() for table in actual[1:])


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_variable_schedule_runs_on_non_default_cuda_stream():
    descriptors, components, counts, groups = _components_and_groups()
    boundaries = torch.arange(5, device="cuda", dtype=torch.int32)
    species = torch.tensor([3, 1, 1, 0, 2, 1, 0, 3, 2], device="cuda", dtype=torch.int32)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())

    with torch.cuda.stream(stream):
        actual = _build_skip_tables(species, boundaries, components, list(counts), list(groups))
    stream.synchronize()

    _assert_tables_match_task_rows(actual, species, descriptors, counts, groups)


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_variable_schedule_cuda_graph_replay_observes_changed_species():
    descriptors, components, counts, groups = _components_and_groups()
    boundaries = torch.arange(5, device="cuda", dtype=torch.int32)
    species = torch.tensor([0, 1, 2, 3, 0, 1, 2, 3], device="cuda", dtype=torch.int32)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    graph = torch.cuda.CUDAGraph()

    with torch.cuda.stream(stream):
        _build_skip_tables(species, boundaries, components, list(counts), list(groups))
    stream.synchronize()
    with torch.cuda.graph(graph, stream=stream):
        actual = _build_skip_tables(species, boundaries, components, list(counts), list(groups))
    with torch.cuda.stream(stream):
        graph.replay()
    stream.synchronize()
    _assert_tables_match_task_rows(actual, species, descriptors, counts, groups)

    # Keep N and storage fixed while changing both the route counts and order.
    species.copy_(torch.tensor([3, 3, 3, 0, 0, 2, 2, 2], device="cuda", dtype=torch.int32))
    torch.cuda.current_stream().synchronize()
    with torch.cuda.stream(stream):
        graph.replay()
    stream.synchronize()

    _assert_tables_match_task_rows(actual, species, descriptors, counts, groups)
