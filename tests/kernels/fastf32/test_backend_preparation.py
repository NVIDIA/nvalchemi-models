# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import importlib
import logging
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensor, FakeTensorMode

import nvalchemi_models._kernels.fastf32.linear.plan as plan_api
import nvalchemi_models._kernels.fastf32.runtime as runtime_api
from nvalchemi_models._kernels.fastf32._backend_contract import GroupedGemmBackendSpec
from nvalchemi_models._kernels.fastf32.linear import custom_ops as custom_ops_api
from nvalchemi_models._kernels.fastf32.registry import SM80, SM90


def test_exact_shared_registry_does_not_import_fallbacks() -> None:
    from nvalchemi_models._kernels.fastf32 import registry
    from nvalchemi_models._kernels.fastf32.sm80 import backend

    modules = {SM80: backend.__name__}
    assert (
        registry.load_backend_spec(SM80, modules, GroupedGemmBackendSpec, export="GROUPED_GEMM")
        is backend.GROUPED_GEMM
    )
    with pytest.raises(RuntimeError, match="no native backend for sm_86"):
        registry.load_backend_spec((8, 6), modules, GroupedGemmBackendSpec)
    with pytest.raises(RuntimeError, match=r"declares \(8, 0\), expected \(9, 0\)"):
        registry.load_backend_spec(
            SM90, {SM90: backend.__name__}, GroupedGemmBackendSpec, export="GROUPED_GEMM"
        )


def test_kernel_compile_cache_logs_only_successive_cold_attempts(caplog) -> None:
    from nvalchemi_models._kernels.fastf32._compilation import cached_kernel, compile_kernel

    results = iter((None, object()))

    def compiler(operation, argument, *, options):
        assert argument == "operand"
        assert options == "target"
        return operation()

    def build():
        result = next(results)
        if result is None:
            raise ValueError("transient compilation failure")
        return result

    @cached_kernel({}, threading.RLock())
    def for_key(key: str):
        return compile_kernel(compiler, build, key, options="target")

    with caplog.at_level(logging.INFO, logger="nvalchemi_models._kernels.fastf32"):
        with pytest.raises(ValueError, match="transient compilation failure"):
            for_key("operand")
        compiled = for_key("operand")
        assert for_key("operand") is compiled
    messages = caplog.messages
    assert len(messages) == 2
    assert all("Compiling FastF32" in message and "build" in message for message in messages)


def test_warm_kernel_cache_hit_does_not_wait_behind_unrelated_cold_compile() -> None:
    from nvalchemi_models._kernels.fastf32._compilation import cached_kernel

    cold_started = threading.Event()
    release_cold = threading.Event()
    compiled_keys = []

    @cached_kernel({}, threading.RLock())
    def for_key(key: str):
        compiled_keys.append(key)
        if key == "cold":
            cold_started.set()
            assert release_cold.wait(10), "cold compilation was not released"
        return object()

    warm_kernel = for_key("warm")
    with ThreadPoolExecutor(max_workers=3) as workers:
        first = workers.submit(for_key, "cold")
        try:
            assert cold_started.wait(5), "cold compilation did not begin"
            duplicate_cold = workers.submit(for_key, "cold")
            warm_hit = workers.submit(for_key, "warm")
            assert warm_hit.result(timeout=3) is warm_kernel
            assert not first.done()
        finally:
            release_cold.set()
        assert first.result(timeout=5) is duplicate_cold.result(timeout=5)
    assert compiled_keys == ["warm", "cold"]


def test_public_kernel_cache_reports_current_size_without_materializing_entries() -> None:
    @runtime_api.cached_kernel({}, threading.RLock())
    def for_key(key: str):
        return key.upper()

    assert for_key.cache_info().currsize == 0
    assert for_key("key") == "KEY"
    assert for_key("key") == "KEY"
    assert for_key.cache_info().currsize == 1


def test_public_kernel_cache_clear_is_explicit_and_local() -> None:
    @runtime_api.cached_kernel({}, threading.RLock())
    def first(key: str):
        return object()

    @runtime_api.cached_kernel({}, threading.RLock())
    def second(key: str):
        return object()

    original = first("key")
    unrelated = second("key")
    assert first("key") is original

    first.clear()
    assert first.cache_info().currsize == 0
    assert second.cache_info().currsize == 1
    assert second("key") is unrelated
    assert first("key") is not original
    assert first.cache_info().currsize == 1


@pytest.mark.parametrize(
    ("name", "capability", "scheduler_limit"),
    (
        ("sm80", SM80, "max_active_ctas"),
        ("sm90", SM90, "max_active_clusters"),
    ),
    ids=("sm80", "sm90"),
)
def test_warm_routed_launch_key_does_not_wait_behind_cold_compile(
    monkeypatch, name, capability, scheduler_limit
) -> None:
    """A warm scheduler key and compiled handle remain available during a miss."""
    native = importlib.import_module(f"nvalchemi_models._kernels.fastf32.{name}.grouped_gemm")
    monkeypatch.setattr(native, "_SM_COUNT_CACHE", {})
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _index: capability)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda _index: SimpleNamespace(multi_processor_count=72),
    )
    mode = FakeTensorMode()
    device = torch.device("cuda", 0)

    def fake_tensor(*shape):
        return FakeTensor(mode, torch.empty(shape, device="meta"), device)

    source = fake_tensor(65, 128, 1)
    plane = fake_tensor(128, 128, 2)
    work = fake_tensor(1, 4)
    row_tiles = fake_tensor(2, 4)
    bias = fake_tensor(128)
    architecture_kwargs = {"route_group_stride": 1} if name == "sm90" else {}

    def build_key():
        return native._compile_key(
            source,
            plane,
            plane,
            plane,
            source,
            work,
            row_tiles,
            bias,
            route_count=2,
            groups_per_route=1,
            all_tiles_full=False,
            block_k=32,
            max_contributions=1,
            path_width=128,
            input_width=128,
            output_width=128,
            has_bias=False,
            scheduler_policy="balanced",
            cta_cap_per_sm=2,
            **architecture_kwargs,
        )

    warm_key = build_key()
    assert getattr(warm_key, scheduler_limit) == 144
    warm_handle = object()
    monkeypatch.setitem(native._CACHE, warm_key, warm_handle)
    cold_key = replace(warm_key, block_k=64)
    monkeypatch.setitem(native._CACHE, cold_key, None)

    cold_started = threading.Event()
    release_cold = threading.Event()

    # Substitute only the slow device compiler. Both requests still use the
    # real architecture cache/lock and the warm request builds its native key.
    @runtime_api.cached_kernel(native._CACHE, native._LOCK)
    def compile_cold(_key):
        cold_started.set()
        assert release_cold.wait(10), "cold compilation was not released"
        return object()

    def warm_lookup():
        return native._get_compiled(build_key())

    with ThreadPoolExecutor(max_workers=2) as workers:
        cold = workers.submit(compile_cold, cold_key)
        try:
            assert cold_started.wait(5), "cold compilation did not begin"
            warm = workers.submit(warm_lookup)
            assert warm.result(timeout=3) is warm_handle
            assert not cold.done()
        finally:
            release_cold.set()


def _backend(
    *,
    name: str = "test",
    persistent_cta_caps: tuple[tuple[int, int], ...] = ((32, 2), (64, 1)),
) -> GroupedGemmBackendSpec:
    return GroupedGemmBackendSpec(
        name=name,
        capability=SM80,
        grouped_gemm_module="test.grouped_gemm",
        grouped_gemm_runtime_name="test_runtime",
        persistent_cta_caps=persistent_cta_caps,
    )


def test_backend_declares_block_k_specific_persistent_limits() -> None:
    backend = _backend()

    assert backend.maximum_persistent_cta_cap(32) == 2
    assert backend.maximum_persistent_cta_cap(64) == 1
    with pytest.raises(ValueError, match="does not support block_k=128"):
        backend.maximum_persistent_cta_cap(128)


@pytest.mark.parametrize(
    ("persistent_cta_caps", "message"),
    (
        ((), "positive"),
        (((32, 0),), "positive"),
        (((32, 1), (32, 2)), "each block_k once"),
    ),
)
def test_backend_rejects_invalid_resource_metadata(
    persistent_cta_caps: tuple[tuple[int, int], ...],
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        _backend(persistent_cta_caps=persistent_cta_caps)


@pytest.mark.parametrize(
    ("block_k", "forward_cap", "backward_cap", "message"),
    (
        (32, 3, 1, "forward.*<= 2"),
        (64, 1, 2, "backward.*<= 1"),
    ),
)
def test_architecture_resource_limits_are_rejected_during_preparation(
    monkeypatch: pytest.MonkeyPatch,
    block_k: int,
    forward_cap: int,
    backward_cap: int,
    message: str,
) -> None:
    monkeypatch.setattr(plan_api, "get_backend", lambda _device: _backend(name="sm80"))

    with pytest.raises(ValueError, match=message):
        plan_api._validate_backend_tuning(
            torch.device("cuda", 0),
            block_k=block_k,
            backward_block_k=block_k,
            forward_cta_cap_per_sm=forward_cap,
            backward_cta_cap_per_sm=backward_cap,
        )


def test_preparation_imports_and_validates_selected_complete_kernel(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    imported: list[tuple[GroupedGemmBackendSpec, str]] = []
    backend = _backend()
    monkeypatch.setattr(plan_api, "get_backend", lambda _device: backend)
    monkeypatch.setattr(runtime_api, "require_cute_runtime", lambda _device: None)

    def import_component(spec: GroupedGemmBackendSpec, attribute: str) -> SimpleNamespace:
        imported.append((spec, attribute))
        return SimpleNamespace(CUTE_AVAILABLE=True, run_direction=lambda: None)

    monkeypatch.setattr(plan_api, "import_backend_component", import_component)

    plan_api._load_grouped_backend(torch.device("cuda", 0))

    assert imported == [(backend, "grouped_gemm_module")]


def test_preparation_rejects_backend_with_failed_cute_import(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    backend = _backend()
    import_error = ImportError("unsupported CuTe API")
    monkeypatch.setattr(plan_api, "get_backend", lambda _device: backend)
    monkeypatch.setattr(runtime_api, "require_cute_runtime", lambda _device: None)
    monkeypatch.setattr(
        plan_api,
        "import_backend_component",
        lambda _backend, _attribute: SimpleNamespace(
            CUTE_AVAILABLE=False,
            _IMPORT_ERROR=import_error,
            run_direction=lambda: None,
        ),
    )

    with pytest.raises(RuntimeError, match="could not load.*unsupported CuTe API") as caught:
        plan_api._load_grouped_backend(torch.device("cuda", 0))

    assert caught.value.__cause__ is import_error


def test_preparation_rejects_backend_without_complete_kernel_entry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    backend = _backend()
    monkeypatch.setattr(plan_api, "get_backend", lambda _device: backend)
    monkeypatch.setattr(runtime_api, "require_cute_runtime", lambda _device: None)
    monkeypatch.setattr(
        plan_api,
        "import_backend_component",
        lambda _backend, _attribute: SimpleNamespace(CUTE_AVAILABLE=True),
    )

    with pytest.raises(RuntimeError, match="does not export callable run_direction"):
        plan_api._load_grouped_backend(torch.device("cuda", 0))


def test_flattened_address_range_has_an_explicit_boundary() -> None:
    width = 1280
    maximum_rows = plan_api._INT32_MAX // width

    plan_api._validate_flattened_address_range(
        rows=maximum_rows,
        width=width,
        name="source",
    )
    with pytest.raises(ValueError, match="int32 flattened-address range"):
        plan_api._validate_flattened_address_range(
            rows=maximum_rows + 1,
            width=width,
            name="source",
        )


def test_packed_group_offsets_have_an_explicit_boundary() -> None:
    groups_per_route = 17
    maximum_groups = plan_api._INT32_MAX // (plan_api.PATH_WIDTH * plan_api.PATH_WIDTH)
    maximum_routes = maximum_groups // groups_per_route

    plan_api._validate_packed_group_range(
        route_count=maximum_routes,
        groups_per_route=groups_per_route,
    )
    with pytest.raises(ValueError, match="int32 packed-group range"):
        plan_api._validate_packed_group_range(
            route_count=maximum_routes + 1,
            groups_per_route=groups_per_route,
        )


def test_width96_packed_group_offsets_use_their_actual_matrix_size() -> None:
    groups_per_route = 17
    maximum_groups = plan_api._INT32_MAX // (96 * 96)
    maximum_routes = maximum_groups // groups_per_route

    plan_api._validate_packed_group_range(
        route_count=maximum_routes,
        groups_per_route=groups_per_route,
        path_width=96,
    )
    with pytest.raises(ValueError, match="int32 packed-group range"):
        plan_api._validate_packed_group_range(
            route_count=maximum_routes + 1,
            groups_per_route=groups_per_route,
            path_width=96,
        )


@pytest.mark.parametrize(
    ("weight_metadata", "bias_metadata", "expected_metadata_gradients"),
    (
        ([], [], ([], [])),
        ([1, 2], [], (None, [])),
        ([], [3], ([], None)),
        ([1, 2], [3], (None, None)),
    ),
)
def test_custom_op_backward_preserves_metadata_argument_structure(
    monkeypatch: pytest.MonkeyPatch,
    weight_metadata: list[int],
    bias_metadata: list[int],
    expected_metadata_gradients: tuple[list[None] | None, list[None] | None],
) -> None:
    class Context:
        def save_for_backward(self, *tensors: torch.Tensor) -> None:
            self.saved_tensors = tensors

    source = torch.empty(2, 128)
    packed = torch.empty(1)
    work = torch.empty(1, dtype=torch.int32)
    guards = [torch.empty(0), torch.empty(0)]
    sentinels = [torch.empty(0), torch.empty(0)]
    inputs = (
        source,
        packed,
        packed,
        work,
        packed,
        packed,
        work,
        None,
        None,
        None,
        None,
        weight_metadata,
        bias_metadata,
        32,
        32,
        1,
        1,
        128,
        128,
        128,
        "",
        1,
        1,
        1,
        1,
        guards,
        sentinels,
    )
    context = Context()
    custom_ops_api._grouped_linear_setup_context(context, inputs, source)
    assert context.path_width == 128
    monkeypatch.setattr(
        custom_ops_api,
        "fastf32_grouped_linear_dx",
        lambda *args: args[0],
    )

    gradients = custom_ops_api._grouped_linear_backward(context, source)

    assert len(gradients) == len(inputs)
    assert gradients[11:13] == expected_metadata_gradients
    assert gradients[25] == [None, None]
    assert gradients[26] == [None, None]


@pytest.mark.parametrize("architecture", ("sm80", "sm90"))
def test_native_packed_group_address_range_has_an_explicit_boundary(
    architecture: str,
) -> None:
    module = importlib.import_module(
        f"nvalchemi_models._kernels.fastf32.{architecture}.grouped_gemm"
    )
    maximum_groups = (2**31 - 1) // (128 * 128)

    module._validate_group_address_range(1, maximum_groups, 128)
    with pytest.raises(ValueError, match="safe int32 packed-weight address range"):
        module._validate_group_address_range(1, maximum_groups + 1, 128)


@pytest.mark.parametrize(
    ("descriptor_slots", "exception", "message"),
    (
        (32_767, RuntimeError, "host test stopped before CUDA"),
        (32_768, ValueError, "block_k=64 supports cta_cap_per_sm <= 1"),
    ),
)
def test_sm80_auto_persistence_guards_descriptor_capacity_including_sentinels(
    monkeypatch: pytest.MonkeyPatch,
    descriptor_slots: int,
    exception: type[Exception],
    message: str,
) -> None:
    from nvalchemi_models._kernels.fastf32.sm80 import grouped_gemm

    # Only the unavailable CUDA boundary is replaced. Exercise the real host
    # validation, policy resolution, and persistent resource guard on CPU.
    monkeypatch.setattr(grouped_gemm, "_validate_tensor", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(
        grouped_gemm, "_unavailable_reason", lambda _device: "host test stopped before CUDA"
    )
    with pytest.raises(exception, match=message):
        grouped_gemm.run_direction(
            torch.empty((1, 128)),
            torch.empty((2, 128, 128), dtype=torch.bfloat16),
            torch.empty((4, 128, 128), dtype=torch.bfloat16),
            torch.zeros((2, 4), dtype=torch.int32),
            torch.zeros((descriptor_slots, 4), dtype=torch.int32),
            route_count=2,
            groups_per_route=1,
            block_k=64,
            max_contributions=1,
            output_width=256,
            cta_cap_per_sm=2,
        )
