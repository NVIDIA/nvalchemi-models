# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU/fake-device qualification of the actual shared route-table builder."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensor, FakeTensorMode
from torch.fx.experimental.proxy_tensor import make_fx
from torch.fx.experimental.symbolic_shapes import ShapeEnv

from nvalchemi_models._kernels.fastf32.linear import route_schedule as routes
from nvalchemi_models._kernels.fastf32.linear.custom_ops import _check_guard_versions
from nvalchemi_models._kernels.fastf32.linear.plan import PreparedGroupedLinear


def _inputs(rows: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return (
        torch.tensor((0, 63, 127, rows), dtype=torch.int32),
        torch.tensor((1, 0, 1), dtype=torch.int32),
        torch.empty(rows),
    )


def _table(row_ptr, route_ids, source, *, tile_rows):
    return routes._build_route_row_table(
        row_ptr,
        route_ids,
        rows=source.shape[0],
        row_capacity=source.shape[0],
        route_count=2,
        tile_rows=tile_rows,
    )


@pytest.mark.parametrize("tile_rows", (64, 128))
def test_cpu_shared_table_preserves_system_tails_and_route_order(tile_rows: int) -> None:
    table, sentinel = _table(*_inputs(192), tile_rows=tile_rows)
    expected = (
        ((63, 64, 0, 0), (0, 63, 1, 0), (127, 64, 1, 0), (191, 1, 1, 0), (0, 0, 0, 0))
        if tile_rows == 64
        else ((63, 64, 0, 0), (0, 63, 1, 0), (127, 65, 1, 0), (0, 0, 0, 0))
    )
    torch.testing.assert_close(table, torch.tensor(expected, dtype=torch.int32))
    assert table._version == sentinel._version == 0


@pytest.mark.parametrize("tile_rows", (64, 128))
@pytest.mark.parametrize("dtype", (torch.int32, torch.int64))
def test_shared_table_matches_independent_reference_with_empty_systems_and_capacity(
    tile_rows: int,
    dtype: torch.dtype,
) -> None:
    boundaries = (0, 0, 127, 255, 384, 384)
    route_ids = (1, 1, 0, 1, 0)
    capacity = 512
    descriptors = []
    for begin, end, route in zip(boundaries[:-1], boundaries[1:], route_ids, strict=True):
        descriptors.extend(
            (start, min(tile_rows, end - start), route, 0) for start in range(begin, end, tile_rows)
        )
    descriptors.sort(key=lambda item: item[2])
    table_capacity = (capacity + tile_rows - 1) // tile_rows + len(route_ids) - 1
    descriptors.extend([(0, 0, 0, 0)] * (table_capacity - len(descriptors)))
    actual, sentinel = routes._build_route_row_table(
        torch.tensor(boundaries, dtype=dtype),
        torch.tensor(route_ids, dtype=dtype),
        rows=384,
        row_capacity=capacity,
        route_count=2,
        tile_rows=tile_rows,
    )
    torch.testing.assert_close(actual, torch.tensor(descriptors, dtype=torch.int32))
    _check_guard_versions([actual], [sentinel])


@pytest.mark.parametrize("tile_rows", (64, 128))
def test_public_builder_symbolic_make_fx_uses_dynamic_row_capacity(tile_rows: int) -> None:
    def call(row_ptr, route_ids, source):
        schedule = routes.build_route_row_schedule_device(
            row_ptr,
            route_ids,
            rows=source.shape[0],
            row_capacity=source.shape[0],
            route_count=2,
            tile_rows=tile_rows,
        )
        return schedule._guard_state()

    mode = FakeTensorMode(shape_env=ShapeEnv())
    source_shape = mode.from_tensor(torch.empty(192), static_shapes=False).shape
    source = FakeTensor(mode, torch.empty(source_shape, device="meta"), torch.device("cuda", 0))
    with mode:
        row_ptr = torch.empty(4, dtype=torch.int32, device="cuda")
        route_ids = torch.empty(3, dtype=torch.int32, device="cuda")
        graph = make_fx(call, tracing_mode="symbolic")(row_ptr, route_ids, source)
        for rows in (192, 258):
            result, sentinel = graph(row_ptr, route_ids, torch.empty(rows, device="cuda"))
            assert result.shape == ((rows + tile_rows - 1) // tile_rows + 2, 4)
            assert sentinel.shape == (0,)
    assert any(node.target == torch.ops.aten.sym_size.int for node in graph.graph.nodes)


@pytest.mark.parametrize("tile_rows", (64, 128))
def test_shared_builder_dynamic_compile_rebuilds_table_for_each_call(tile_rows: int) -> None:
    graphs = []

    def backend(graph, example_inputs):
        graphs.append(graph)
        return graph.forward

    compiled = torch.compile(
        lambda ptr, ids, source: _table(ptr, ids, source, tile_rows=tile_rows),
        backend=backend,
        fullgraph=True,
        dynamic=True,
    )
    try:
        for rows in (192, 258, 385):
            inputs = _inputs(rows)
            actual = compiled(*inputs)
            expected = _table(*inputs, tile_rows=tile_rows)
            torch.testing.assert_close(actual, expected)
            assert actual[0]._version == actual[1]._version == 0
        assert len(graphs) == 1
    finally:
        torch.compiler.reset()


def test_public_prepared_schedule_still_rejects_mutation_and_grouped_bm128() -> None:
    with FakeTensorMode():
        schedule = routes.build_route_row_schedule_device(
            torch.empty(4, dtype=torch.int32, device="cuda"),
            torch.empty(3, dtype=torch.int32, device="cuda"),
            rows=192,
            row_capacity=192,
            route_count=2,
            tile_rows=128,
        )
        schedule.check()
        operands = schedule.operands()
        assert schedule.operands() is operands
        assert operands.table is schedule._table
        assert operands.version_sentinel is schedule._version_sentinel
        with pytest.raises(ValueError, match="tile_rows must equal 64"):
            PreparedGroupedLinear._validate_route_schedule(SimpleNamespace(route_count=2), schedule)
        schedule._table.add_(1)
        with pytest.raises(RuntimeError, match="modified after preparation"):
            schedule.check()


def test_cpu_tensor_builder_retains_guards_in_outer_inference_mode() -> None:
    with torch.inference_mode():
        table, sentinel = _table(*_inputs(192), tile_rows=128)
    assert table._version == sentinel._version == 0


@pytest.mark.parametrize("backend", ("eager", "aot_eager"))
def test_compiled_fresh_schedule_retains_mutation_guards_under_no_grad(backend: str) -> None:
    compiled = torch.compile(
        lambda ptr, ids, source: _table(ptr, ids, source, tile_rows=128),
        backend=backend,
        fullgraph=True,
        dynamic=True,
    )
    try:
        with torch.no_grad():
            table, sentinel = compiled(*_inputs(192))
        assert table._version == sentinel._version == 0
        schedule = routes.PreparedRouteSchedule(
            table,
            sentinel,
            rows=192,
            row_capacity=192,
            route_count=2,
            tile_rows=128,
            token=routes._CONSTRUCTION_TOKEN,
        )
        schedule._check_unchanged()
        table.add_(1)
        with pytest.raises(RuntimeError, match="modified after preparation"):
            schedule._check_unchanged()
    finally:
        torch.compiler.reset()


def test_consumers_reject_unversioned_compiled_inference_mode_schedules() -> None:
    compiled = torch.compile(
        lambda ptr, ids, source: _table(ptr, ids, source, tile_rows=128),
        backend="aot_eager",
        fullgraph=True,
        dynamic=True,
    )
    try:
        with torch.inference_mode():
            table, sentinel = compiled(*_inputs(192))
        schedule = routes.PreparedRouteSchedule(
            table,
            sentinel,
            rows=192,
            row_capacity=192,
            route_count=2,
            tile_rows=128,
            token=routes._CONSTRUCTION_TOKEN,
        )
        with pytest.raises(ValueError, match="torch.no_grad"):
            schedule._check_unchanged()
        # The real shared/UMA custom-op consumer executes this guard before
        # dispatching the CuTe implementation, including inside compiled calls.
        with pytest.raises(RuntimeError, match="no longer has a version counter"):
            _check_guard_versions([table], [sentinel])
    finally:
        torch.compiler.reset()


def test_make_fx_rejects_outer_inference_mode_with_no_grad_guidance() -> None:
    inputs = _inputs(192)
    with torch.inference_mode(), pytest.raises(RuntimeError, match="torch.no_grad"):
        make_fx(lambda *args: _table(*args, tile_rows=128))(*inputs)


def test_public_builder_keeps_cuda_only_contract() -> None:
    ptr, ids, source = _inputs(192)
    with pytest.raises(ValueError, match="share a CUDA device"):
        routes.build_route_row_schedule_device(
            ptr,
            ids,
            rows=source.shape[0],
            row_capacity=source.shape[0],
            route_count=2,
        )
