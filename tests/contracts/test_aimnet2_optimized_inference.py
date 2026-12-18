# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

"""Test AIMNet2 optimized inference setup, route selection, and compile caches."""

from __future__ import annotations

import builtins
from concurrent.futures import ThreadPoolExecutor
from threading import Event, Lock
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from nvalchemi_models._kernels.fastf32 import runtime
from nvalchemi_models.execution import prepare_execution
from nvalchemi_models.models.aimnet2._cute import _dispatch
from nvalchemi_models.models.aimnet2._cute._dispatch import (
    _AIMNet2OptimizedRouteUnavailable,
    select_route,
    supports_shape,
)
from tests._support.families import AIMNET2
from tests._support.families.aimnet2 import make_optimized_aimnet2, require_optimized_aimnet2


def test_optimized_aimnet2_rejects_unsupported_models_at_preparation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runtime_check = Mock(side_effect=AssertionError("CPU must not check the CuTe runtime"))
    monkeypatch.setattr(runtime, "require_cute_runtime", runtime_check)
    device = torch.device("cpu")
    model = make_optimized_aimnet2(device)
    assert prepare_execution(model, mode="canonical").report.selected_implementations == ()
    with pytest.raises(ValueError, match="requires a CUDA device"):
        prepare_execution(model, mode="optimized")
    with pytest.raises(ValueError, match=r"model\.eval\(\)"):
        prepare_execution(model.train(), mode="optimized")
    with pytest.raises(ValueError, match="C16/R16/V12"):
        prepare_execution(AIMNET2.model_factory(device, False).eval(), mode="optimized")
    runtime_check.assert_not_called()


def test_aimnet2_gpu_gate_reports_missing_expected_route(monkeypatch: pytest.MonkeyPatch) -> None:
    properties = SimpleNamespace(
        name="NVIDIA H100 80GB HBM3", major=9, minor=0, multi_processor_count=132
    )
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda device: properties)
    monkeypatch.setattr(_dispatch, "select_route", lambda *args, **kwargs: None)
    with pytest.raises(AssertionError, match="missing expected aimnet2-nse CuTe route"):
        require_optimized_aimnet2(torch.device("cuda"), variant="aimnet2-nse")


@pytest.mark.parametrize(
    "properties",
    (
        SimpleNamespace(name="NVIDIA H100 80GB HBM3", major=9, minor=0, multi_processor_count=114),
        SimpleNamespace(name="Unlisted GPU", major=7, minor=5, multi_processor_count=80),
    ),
)
def test_aimnet2_gpu_gate_skips_unsupported_hardware(
    monkeypatch: pytest.MonkeyPatch, properties: SimpleNamespace
) -> None:
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda device: properties)
    with pytest.raises(pytest.skip.Exception, match="AIMNet2"):
        require_optimized_aimnet2(torch.device("cuda"), variant="aimnet2-nse")


@pytest.mark.cuda
@pytest.mark.parametrize("failure", ("unsupported_device", "missing_runtime", "backend_import"))
def test_optimized_aimnet2_runtime_admission(monkeypatch: pytest.MonkeyPatch, failure: str) -> None:
    model = make_optimized_aimnet2(torch.device("cuda"))
    select = Mock(
        return_value=None if failure == "unsupported_device" else _dispatch.InferenceRoute()
    )
    monkeypatch.setattr(_dispatch, "select_route", select)
    runtime_import = Mock(return_value=ModuleNotFoundError("simulated missing cutlass"))
    monkeypatch.setattr(runtime, "_load_cute_runtime", runtime_import)

    backend_error = ImportError("simulated internal AIMNet2 backend error")
    import_original = builtins.__import__
    backend_import = Mock(side_effect=backend_error)

    def intercept_backend(name, globals=None, locals=None, fromlist=(), level=0):
        if (name, level) == ("_cute._backend", 1):
            return backend_import()
        return import_original(name, globals, locals, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", intercept_backend)
    if failure == "unsupported_device":
        with pytest.raises(_AIMNet2OptimizedRouteUnavailable, match="no CUDA route"):
            prepare_execution(model, mode="optimized")
        runtime_import.assert_not_called()
        backend_import.assert_not_called()
    elif failure == "missing_runtime":
        with pytest.raises(RuntimeError, match="CuTe DSL import failed.*simulated missing cutlass"):
            prepare_execution(model, mode="optimized")
        runtime_import.assert_called_once_with()
        backend_import.assert_not_called()
    else:
        require_runtime = Mock()
        monkeypatch.setattr(runtime, "require_cute_runtime", require_runtime)
        with pytest.raises(ImportError, match="simulated internal AIMNet2 backend error") as error:
            prepare_execution(model, mode="optimized")
        assert error.value is backend_error
        require_runtime.assert_called_once_with(model.device)
        backend_import.assert_called_once_with()
    select.assert_called_once()


def test_aimnet2_route_selection_preserves_sku_overrides_and_capability_defaults() -> None:
    ampere = select_route("NVIDIA A10", (8, 6), 2)
    assert ampere is not None
    assert select_route("GeForce RTX 3090", (8, 6), 2) == ampere
    sku = select_route("NVIDIA L40S", (8, 9), 2)
    default = select_route("Unlisted Ada GPU", (8, 9), 2)
    assert sku is not None and sku.paired_fused_reverse_edges == 0
    assert default is not None and default.paired_fused_reverse_edges == 16
    assert select_route("NVIDIA H100 80GB HBM3", (9, 0), 1, multiprocessor_count=132)
    assert select_route("NVIDIA H100 80GB HBM3", (9, 0), 1, multiprocessor_count=114) is None
    assert select_route("NVIDIA L40S", (8, 6), 2) is None
    assert select_route("Unlisted GPU", (10, 7), 2) is None


def test_aimnet2_h100_hbm3_nse_route_requires_sm90_and_132_sms() -> None:
    name = "NVIDIA H100 80GB HBM3"
    route = select_route(name, (9, 0), 2, multiprocessor_count=132)
    assert route is not None and route.paired_radial_pitch == 18
    assert route.initial_geometry_threads == 128
    assert route.paired_counted and route.paired_fused_reverse_edges == 8
    assert select_route(name, (9, 0), 2, multiprocessor_count=114) is None
    assert select_route(name, (10, 3), 2, multiprocessor_count=132) is None


@pytest.mark.parametrize(
    "device_name",
    (
        "NVIDIA H100 PCIe",
        "NVIDIA H100 NVL",
        "NVIDIA GH200 480GB",
        "Unlisted GPU",
    ),
)
def test_aimnet2_sm90_default_profile_routes_base_and_nse(device_name: str) -> None:
    base = select_route(device_name, (9, 0), 1)
    nse = select_route(device_name, (9, 0), 2)
    assert base is not None and nse is not None
    assert base.initial_geometry_threads == nse.initial_geometry_threads == 128
    assert base.paired_radial_pitch == 16
    assert nse.paired_radial_pitch == 18


def test_aimnet2_nse_retains_h200_and_blackwell_ultra_routes() -> None:
    h200 = select_route("NVIDIA H200", (9, 0), 2)
    assert h200 is not None and h200.paired_fused_reverse_edges == 4
    assert select_route("NVIDIA H200 NVL", (9, 0), 2) == h200
    b300 = select_route("NVIDIA B300 SXM6 AC", (10, 3), 2)
    assert b300 is not None and b300.paired_radial_pitch == 18
    assert b300.paired_counted and b300.paired_fused_reverse_edges == 8
    assert select_route("Unlisted Blackwell Ultra GPU", (10, 3), 2) == b300


def test_aimnet2_shape_envelope_guards_shared_memory_and_empty_matrices() -> None:
    route = select_route("NVIDIA A10", (8, 6), 1)
    assert route is not None
    shared_memory_limit = 48 * 1024
    assert supports_shape((2, 576), route, shared_memory_limit)
    assert not supports_shape((2, 576), route, shared_memory_limit - 1)
    assert not supports_shape((2, 577), route, shared_memory_limit)
    assert not supports_shape((2, 0), route, shared_memory_limit)
    assert not supports_shape((0, 2), route, shared_memory_limit)


@pytest.mark.parametrize("charge_channels", (1, 2))
def test_aimnet2_shape_envelope_accepts_flat_tensors_over_int32(charge_channels: int) -> None:
    route = select_route("NVIDIA B200", (10, 0), charge_channels)
    assert route is not None
    shared_memory_limit = 48 * 1024
    # The moment gradient has 1,024 elements per atom and directions have three per slot.
    assert supports_shape((2_097_152, 64), route, shared_memory_limit)
    assert supports_shape((1_398_102, 512), route, shared_memory_limit)
    # Both the feature and edge offsets cross INT32_MAX at this shape.
    assert supports_shape((8_388_609, 256), route, shared_memory_limit)


def test_aimnet2_shape_envelope_bounds_projection_block_count() -> None:
    route = select_route("NVIDIA B200", (10, 0), 1)
    assert route is not None
    shared_memory_limit = 48 * 1024
    max_rows = ((1 << 31) - 1) // 2

    assert supports_shape((max_rows, 1), route, shared_memory_limit)
    assert not supports_shape((max_rows + 1, 1), route, shared_memory_limit)


@pytest.mark.parametrize(
    ("device_name", "capability", "edges_per_block"),
    (("NVIDIA H200", (9, 0), 4), ("NVIDIA L40S", (8, 9), 8)),
)
def test_aimnet2_shape_envelope_bounds_geometry_block_count(
    device_name: str, capability: tuple[int, int], edges_per_block: int
) -> None:
    route = select_route(device_name, capability, 2)
    assert route is not None
    shared_memory_limit = 48 * 1024
    max_rows = (((1 << 31) - 1) * edges_per_block) // 512

    assert supports_shape((max_rows, 512), route, shared_memory_limit)
    assert not supports_shape((max_rows + 1, 512), route, shared_memory_limit)


def test_aimnet2_projection_cotangent_accepts_wide_strided_spans() -> None:
    pytest.importorskip("cutlass.cute")
    from nvalchemi_models.models.aimnet2._cute._ops import _prepare_projection_cotangent

    # Meta tensors exercise multi-gigabyte spans without allocating storage.
    limit = (1 << 31) - 1
    for rows, stride, expected_stride, expected_span in (
        (2, limit - 448, limit - 448, limit),
        (2, limit - 447, limit - 447, limit + 1),
        (3, limit, limit, 2 * limit + 448),
        (1, limit + 1, 448, 448),
    ):
        grad = torch.empty_strided((rows, 448), (stride, 1), device="meta")
        storage, row_stride = _prepare_projection_cotangent(grad, direct_packing=True)
        assert row_stride == expected_stride
        assert storage.shape == (expected_span,)

    with pytest.raises(ValueError, match="448"):
        _prepare_projection_cotangent(torch.empty(2, 447), direct_packing=True)


@pytest.mark.parametrize("direct_packing", (False, True))
def test_aimnet2_projection_cotangent_preserves_sliced_values(direct_packing: bool) -> None:
    pytest.importorskip("cutlass.cute")
    from nvalchemi_models.models.aimnet2._cute._ops import _prepare_projection_cotangent

    grad = torch.arange(3 * 762, dtype=torch.float32).view(3, 762)[:, 256:704]
    storage, stride = _prepare_projection_cotangent(grad, direct_packing=direct_packing)
    assert stride == (762 if direct_packing else 448)
    assert storage.numel() == 2 * stride + 448
    torch.testing.assert_close(storage.as_strided(grad.shape, (stride, 1)), grad)


@pytest.mark.parametrize(("capacity", "elements_per_row"), ((64, 1024), (512, 1536)))
def test_aimnet2_offset_type_switches_at_moment_or_direction_count(
    capacity: int, elements_per_row: int
) -> None:
    pytest.importorskip("cutlass.cute")
    import cutlass

    from nvalchemi_models.models.aimnet2._cute._compile import select_offset_type

    int32_limit = (1 << 31) - 1
    max_rows = int32_limit // elements_per_row
    assert select_offset_type(max_rows, capacity) is cutlass.Int32
    assert select_offset_type(max_rows + 1, capacity) is cutlass.Int64


def test_aimnet2_projection_vjp_caches_offset_classes_and_passes_rows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("cutlass.cute")
    import cutlass

    from nvalchemi_models.models.aimnet2._cute import _inference_invariants_kernels as kernels
    from nvalchemi_models.models.aimnet2._cute._ops import _prepare_projection_cotangent

    compile_types = []
    launches = []

    def compile_fake(launcher, *operands, **kwargs):
        assert launcher.__name__ == "_projected_vjp_launcher"
        offset_type = type(operands[0])
        compile_types.append(offset_type)
        handle = len(compile_types) - 1

        def launch(*args):
            launches.append((handle, args[0]))

        return launch

    cached_compile = runtime.cached_kernel({}, Lock())(kernels._compile_for_key.__wrapped__)
    monkeypatch.setattr(kernels, "_compile_for_key", cached_compile)
    monkeypatch.setattr(kernels.cute, "compile", compile_fake)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (8, 9))
    monkeypatch.setattr(kernels, "current_stream", lambda: 91)

    int32_limit = (1 << 31) - 1
    grad_environment = torch.empty_strided((3, 448), (int32_limit, 1), device="meta")
    wide_storage, wide_stride = _prepare_projection_cotangent(grad_environment, direct_packing=True)
    assert wide_storage.numel() > int32_limit
    wide_rows = int32_limit // 1024 + 1
    for rows, storage, row_stride in (
        (1, torch.empty((448,), device="meta"), 448),
        (wide_rows, torch.empty((wide_rows * 448,), device="meta"), 448),
        (3, wide_storage, wide_stride),
        (2, torch.empty((896,), device="meta"), 448),
    ):
        kernels.launch_projected_vjp(
            torch.empty((16, rows * 3, 12), device="meta"),
            torch.empty((16, 16, 12), device="meta"),
            storage,
            torch.empty((rows, 16, 16, 4), device="meta"),
            channels=16,
            grad_output_row_stride=row_stride,
            schedule="lane_p",
            threads=128,
        )

    assert compile_types == [cutlass.Int32, cutlass.Int64]
    assert launches == [(0, 1), (1, wide_rows), (1, 3), (0, 2)]


def test_aimnet2_projected_kernel_cache_distinguishes_capacity_and_radial_pitch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("cutlass.cute")
    from nvalchemi_models.models.aimnet2._cute import _inference_projected_kernels as kernels

    handles = []

    def compile_fake(*args, **kwargs):
        handle = object()
        handles.append(handle)
        return handle

    cached_compile = runtime.cached_kernel({}, Lock())(kernels._compile_for_key.__wrapped__)
    monkeypatch.setattr(kernels, "_compile_for_key", cached_compile)
    monkeypatch.setattr(kernels.cute, "compile", compile_fake)
    results = [
        kernels.compile_kernel(
            capacity, (8, 0), trusted_counts=True, consumer_unroll=1, radial_pitch=pitch
        )
        for capacity, pitch in ((48, 16), (48, 18), (80, 16)) * 2
    ]
    assert len(handles) == 3
    assert results == handles * 2


def test_aimnet2_projected_kernel_cache_compiles_once_for_concurrent_requests(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("cutlass.cute")
    from nvalchemi_models.models.aimnet2._cute import _inference_projected_kernels as kernels

    compile_started = Event()
    release_compile = Event()
    contender_waiting = Event()
    handles = []
    lock = Lock()

    class ObservedLock:
        def __enter__(self):
            if not lock.acquire(blocking=False):
                contender_waiting.set()
                lock.acquire()

        def __exit__(self, *exc):
            lock.release()

    # Use the original projected compile body with an isolated cache and a
    # lock whose contended acquisition can be observed before releasing it.
    cached_compile = runtime.cached_kernel({}, ObservedLock())(kernels._compile_for_key.__wrapped__)
    monkeypatch.setattr(kernels, "_compile_for_key", cached_compile)

    def compile_fake(*args, **kwargs):
        handle = object()
        handles.append(handle)
        if len(handles) == 1:
            compile_started.set()
            assert release_compile.wait(10), "cold compilation was not released"
        return handle

    def request_kernel():
        return kernels.compile_kernel(3, (8, 0), trusted_counts=True, consumer_unroll=1)

    monkeypatch.setattr(kernels.cute, "compile", compile_fake)
    with ThreadPoolExecutor(max_workers=2) as workers:
        first = workers.submit(request_kernel)
        try:
            assert compile_started.wait(5), "cold compilation did not start"
            second = workers.submit(request_kernel)
            assert contender_waiting.wait(5), "second cold caller never contended for the lock"
            assert not first.done() and not second.done()
        finally:
            release_compile.set()
        assert first.result(timeout=5) is second.result(timeout=5)
    assert handles == [request_kernel()]
