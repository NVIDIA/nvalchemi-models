# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch

import nvalchemi_models._kernels.fastf32.linear.plan as plan_api
from nvalchemi_models._kernels.fastf32.linear.custom_ops import _check_guard_versions


def _stream_handle_helper():
    import nvalchemi_models._kernels.fastf32.runtime as runtime

    helper = getattr(runtime, "current_cuda_stream_handle", None)
    assert callable(helper), "FastF32 must expose the live CUDA stream-handle helper"
    assert "current_cuda_stream_handle" in runtime.__all__
    assert runtime._current_cuda_stream_handle is helper
    assert "_current_cuda_stream_handle" not in runtime.__all__
    return helper


def test_public_validation_reuses_the_frozen_parameter_binding() -> None:
    from nvalchemi_models._kernels.fastf32 import validation
    from nvalchemi_models._kernels.fastf32.linear.module import _ParameterBinding

    weight = torch.nn.Parameter(torch.ones(3), requires_grad=False)
    binding = validation.ParameterBinding.capture(weight, None)
    assert validation.ParameterBinding is _ParameterBinding
    assert binding.weight_binding_metadata == validation.parameter_binding_metadata(weight)
    binding.check_tensors(weight, None, adapter_name="Example", rebuild="rebuild Example")
    weight.add_(1)
    with pytest.raises(RuntimeError, match="weight changed after preparation"):
        binding.check_tensors(weight, None, adapter_name="Example", rebuild="rebuild Example")

    with pytest.raises(ValueError, match="flattened-address range"):
        validation.validate_flattened_address_range(
            rows=validation.INT32_MAX // 128 + 1, width=128, name="source"
        )


def test_shared_validation_owns_the_prepared_tensor_guard_and_state() -> None:
    from nvalchemi_models._kernels.fastf32 import validation

    assert "TensorGuard" in validation.__all__
    assert "custom_op_guard_state" in validation.__all__
    assert "CallCounters" in validation.__all__
    assert validation.TensorGuard is plan_api._TensorGuard
    assert validation.CallCounters is plan_api._CallCounters
    root = torch.ones(4)
    root.add_(1)
    source = root[1:]
    guard = validation.TensorGuard.capture("packed view", source)
    tensors, sentinels = validation.custom_op_guard_state((guard,))
    assert tensors[0] is source
    assert sentinels[0] is guard.version_sentinel
    validation.check_guard_versions(tensors, sentinels)
    guard.check()
    root.add_(1)
    with pytest.raises(RuntimeError, match="modified after preparation"):
        guard.check()
    with pytest.raises(RuntimeError, match="modified after preparation"):
        validation.check_guard_versions(tensors, sentinels)


def test_shared_block_k_validation_rejects_invalid_tuning() -> None:
    from nvalchemi_models._kernels.fastf32 import validation

    assert "validate_block_k" in validation.__all__
    assert validation.validate_block_k(32) == 32
    assert validation.validate_block_k(64) == 64
    with pytest.raises(TypeError, match="must be an integer"):
        validation.validate_block_k(True)
    with pytest.raises(ValueError, match="backward_block_k must be 32 or 64"):
        validation.validate_block_k(16, name="backward_block_k")


@pytest.mark.parametrize("index", (0, 3))
def test_stream_handle_queries_live_native_state_for_explicit_cuda_device(monkeypatch, index):
    helper = _stream_handle_helper()
    calls, handles = [], iter((10, 99))

    def native(device_index):
        calls.append(device_index)
        return next(handles)

    def forbidden_public(device):
        raise AssertionError("initialized explicit CUDA device should not construct a Stream")

    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    monkeypatch.setattr(torch._C, "_cuda_getCurrentRawStream", native, raising=False)
    monkeypatch.setattr(torch.cuda, "current_stream", forbidden_public)
    device = torch.device("cuda", index)
    assert helper(device) == 10
    assert helper(device) == 99
    assert calls == [index, index]


@pytest.mark.parametrize("symbol", ("missing", None, 17))
def test_stream_handle_missing_or_noncallable_native_symbol_uses_public(monkeypatch, symbol):
    helper = _stream_handle_helper()
    device, calls = torch.device("cuda:0"), []
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    if symbol == "missing":
        monkeypatch.delattr(torch._C, "_cuda_getCurrentRawStream", raising=False)
    else:
        monkeypatch.setattr(torch._C, "_cuda_getCurrentRawStream", symbol, raising=False)

    def public(argument):
        calls.append(argument)
        return SimpleNamespace(cuda_stream=55)

    monkeypatch.setattr(torch.cuda, "current_stream", public)
    assert helper(device) == 55
    assert calls == [device]


@pytest.mark.parametrize("device", (None, torch.device("cuda"), torch.device("cpu"), 0, "cuda:3"))
def test_stream_handle_other_device_forms_preserve_public_semantics(monkeypatch, device):
    helper = _stream_handle_helper()
    calls = []

    def forbidden_native(index):
        raise AssertionError("implicit/non-CUDA/non-device argument must use public resolution")

    def public(argument):
        calls.append(argument)
        return SimpleNamespace(cuda_stream=77)

    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    monkeypatch.setattr(torch._C, "_cuda_getCurrentRawStream", forbidden_native, raising=False)
    monkeypatch.setattr(torch.cuda, "current_stream", public)
    assert helper(device) == 77
    assert calls == [device]


def test_stream_handle_uninitialized_cuda_preserves_lazy_public_path(monkeypatch):
    helper = _stream_handle_helper()
    device, calls = torch.device("cuda:0"), []
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: False)
    monkeypatch.setattr(
        torch._C,
        "_cuda_getCurrentRawStream",
        lambda index: pytest.fail("raw access before initialization"),
        raising=False,
    )

    def public(argument):
        calls.append(argument)
        return SimpleNamespace(cuda_stream=88)

    monkeypatch.setattr(torch.cuda, "current_stream", public)
    assert helper(device) == 88
    assert calls == [device]


def test_stream_handle_bad_fork_reaches_public_error_not_native(monkeypatch):
    helper = _stream_handle_helper()
    failure = RuntimeError("Cannot re-initialize CUDA in forked subprocess")
    monkeypatch.setattr(torch.cuda, "_initialized", True)
    monkeypatch.setattr(torch.cuda, "_is_in_bad_fork", lambda: True)
    monkeypatch.setattr(
        torch._C,
        "_cuda_getCurrentRawStream",
        lambda index: pytest.fail("raw access in bad fork"),
        raising=False,
    )

    def public(argument):
        raise failure

    monkeypatch.setattr(torch.cuda, "current_stream", public)
    assert not torch.cuda.is_initialized()
    with pytest.raises(RuntimeError) as caught:
        helper(torch.device("cuda:0"))
    assert caught.value is failure


def test_stream_handle_native_errors_propagate_without_public_retry(monkeypatch):
    helper = _stream_handle_helper()
    failure = RuntimeError("native stream failure")

    def native(index):
        raise failure

    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    monkeypatch.setattr(torch._C, "_cuda_getCurrentRawStream", native, raising=False)
    monkeypatch.setattr(
        torch.cuda, "current_stream", lambda device: pytest.fail("native error was swallowed")
    )
    with pytest.raises(RuntimeError) as caught:
        helper(torch.device("cuda:0"))
    assert caught.value is failure


def test_stream_handle_does_not_cache_native_function_or_initialization_state(monkeypatch):
    helper = _stream_handle_helper()
    initialized = [False]
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: initialized[0])
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device: SimpleNamespace(cuda_stream=1))
    monkeypatch.setattr(torch._C, "_cuda_getCurrentRawStream", lambda index: 2, raising=False)
    device = torch.device("cuda:0")
    assert helper(device) == 1
    initialized[0] = True
    assert helper(device) == 2
    monkeypatch.setattr(torch._C, "_cuda_getCurrentRawStream", lambda index: 3)
    assert helper(device) == 3


@pytest.mark.cuda
def test_stream_handle_follows_cuda_stream_contexts():
    helper = _stream_handle_helper()
    device = torch.device("cuda", torch.cuda.current_device())
    original = torch.cuda.current_stream(device)
    default = torch.cuda.default_stream(device)
    nondefault = torch.cuda.Stream(device=device)
    assert default.cuda_stream != nondefault.cuda_stream

    for stream in (default, nondefault, original):
        with torch.cuda.stream(stream):
            assert helper(device) == stream.cuda_stream
            assert helper(torch.device("cuda")) == stream.cuda_stream
            assert torch.cuda.current_stream(device).cuda_stream == stream.cuda_stream
    assert torch.cuda.current_stream(device).cuda_stream == original.cuda_stream


def test_top_level_api_is_small_and_lazily_resolved() -> None:
    script = """
import sys
import nvalchemi_models

baseline_modules = set(sys.modules)
import nvalchemi_models.nn as nn

assert nn.__all__ == ("FastF32Linear",)
assert "FastF32Linear" in dir(nn)
assert "torch" not in sys.modules.keys() - baseline_modules
assert "nvalchemi_models._kernels.fastf32" not in sys.modules

from nvalchemi_models.nn import FastF32Linear

assert FastF32Linear is nn.FastF32Linear
assert callable(FastF32Linear.from_linear)
assert "cutlass" not in sys.modules.keys() - baseline_modules
"""
    subprocess.run([sys.executable, "-c", script], check=True)  # noqa: S603 - trusted test script


def test_bf16x6_namespace_is_lazy_until_one_api_is_requested() -> None:
    script = """
import sys
import nvalchemi_models
baseline_modules = set(sys.modules)
import nvalchemi_models._kernels.fastf32.bf16x6 as bf16x6

assert not any(
    name == "torch" or name.startswith("torch.")
    for name in set(sys.modules) - baseline_modules
)
assert "cutlass" not in sys.modules
assert "nvalchemi_models._kernels.fastf32.bf16x6.packed_weights" not in sys.modules
assert "nvalchemi_models._kernels.fastf32.bf16x6.decomposition" not in sys.modules
assert bf16x6.__all__ == (
    "PackedBF16x6Weights",
    "accumulate_bf16x6_tile",
    "accumulate_bf16x6_residual",
    "pack_bf16x6_weights",
    "split_fp32",
    "split_fp32_pair",
    "split_fp32_vector",
    "split_fp32_fragment",
    "split_fp32_tensor",
)
"""
    subprocess.run([sys.executable, "-c", script], check=True)  # noqa: S603 - trusted test script


def test_architecture_namespaces_are_lazy_until_one_api_is_requested() -> None:
    script = """
import sys
import nvalchemi_models
baseline_modules = set(sys.modules)
import nvalchemi_models._kernels.fastf32.sm80 as sm80
import nvalchemi_models._kernels.fastf32.sm90 as sm90

assert not any(
    name == "torch" or name.startswith("torch.")
    for name in set(sys.modules) - baseline_modules
)
assert "cutlass" not in sys.modules
assert "nvalchemi_models._kernels.fastf32.bf16x6.mma" not in sys.modules
assert "nvalchemi_models._kernels.fastf32.sm80.mma" not in sys.modules
assert "nvalchemi_models._kernels.fastf32.sm90.wgmma" not in sys.modules
assert sm80.__all__ == ("accumulate_bf16x6_tile", "make_bf16_smem_layout_b", "make_bf16_tiled_mma")
assert sm90.__all__ == ("accumulate_bf16x6_tile", "make_bf16_tiled_mma")
"""
    subprocess.run([sys.executable, "-c", script], check=True)  # noqa: S603 - trusted test script


def test_raw_table_dispatch_is_internal_and_does_not_load_cute() -> None:
    script = """
import sys
from nvalchemi_models._kernels.fastf32.linear import _dispatch

assert _dispatch.__all__ == ()
assert not hasattr(_dispatch, "run_direction")
assert callable(_dispatch._run_prepared_direction)
assert "cutlass" not in sys.modules
"""
    subprocess.run([sys.executable, "-c", script], check=True)  # noqa: S603 - trusted test script


def test_host_packer_does_not_load_the_cute_dsl() -> None:
    script = """
import sys
import nvalchemi_models._kernels.fastf32.bf16x6 as bf16x6

packer = bf16x6.pack_bf16x6_weights
assert callable(packer)
assert "torch" in sys.modules
assert "cutlass" not in sys.modules
assert "nvalchemi_models._kernels.fastf32.bf16x6.packed_weights" in sys.modules
assert "nvalchemi_models._kernels.fastf32.bf16x6.decomposition" not in sys.modules
"""
    subprocess.run([sys.executable, "-c", script], check=True)  # noqa: S603 - trusted test script


@pytest.mark.parametrize(
    "statement",
    (
        "from nvalchemi_models._kernels.fastf32.bf16x6 import split_fp32_pair",
        "from nvalchemi_models._kernels.fastf32.bf16x6 import accumulate_bf16x6_residual",
        "from nvalchemi_models._kernels.fastf32.sm90 import make_bf16_tiled_mma",
    ),
)
def test_missing_cute_extra_has_an_actionable_error(statement: str) -> None:
    script = f"""
import importlib.abc
import sys

class BlockCutlass(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "cutlass" or fullname.startswith("cutlass."):
            raise ModuleNotFoundError("No module named 'cutlass'", name="cutlass")
        return None

for module_name in tuple(sys.modules):
    if module_name == "cutlass" or module_name.startswith("cutlass."):
        del sys.modules[module_name]
sys.meta_path.insert(0, BlockCutlass())

try:
    {statement}
except ModuleNotFoundError as error:
    assert "nvalchemi-models[cu12]" in str(error)
    assert isinstance(error.__cause__, ModuleNotFoundError)
    assert error.__cause__.name == "cutlass"
else:
    raise AssertionError("the missing FastF32 extra was not reported")
"""
    subprocess.run([sys.executable, "-c", script], check=True)  # noqa: S603 - trusted test script


@pytest.mark.parametrize(
    "missing_name",
    (
        "cutlass",
        "cutlass.cute",
        "tvm_ffi",
        "tvm_ffi._ffi",
        "cuda",
        "cuda.bindings.driver",
        "cuda_bindings",
        "cuda_core",
    ),
)
def test_partial_fastf32_install_has_an_actionable_error(
    monkeypatch: pytest.MonkeyPatch,
    missing_name: str,
) -> None:
    from nvalchemi_models._kernels.fastf32.bf16x6 import _optional

    original_error = ModuleNotFoundError(
        f"No module named {missing_name!r}",
        name=missing_name,
    )

    def fail_import(module_name: str) -> None:
        del module_name
        raise original_error

    monkeypatch.setattr(_optional, "import_module", fail_import)
    with pytest.raises(ModuleNotFoundError, match=r"nvalchemi-models\[cu12\]") as caught:
        _optional.import_cute_symbol("example", "symbol")

    assert caught.value.__cause__ is original_error
    assert missing_name in str(caught.value)


def test_cute_import_does_not_mask_unrelated_missing_modules(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from nvalchemi_models._kernels.fastf32.bf16x6 import _optional

    original_error = ModuleNotFoundError(
        "No module named 'unrelated_dependency'", name="unrelated_dependency"
    )

    def fail_import(module_name: str) -> None:
        del module_name
        raise original_error

    monkeypatch.setattr(_optional, "import_module", fail_import)
    with pytest.raises(ModuleNotFoundError) as caught:
        _optional.import_cute_symbol("example", "symbol")

    assert caught.value is original_error


def test_grouped_path_uses_model_neutral_repeat_count() -> None:
    path = plan_api.GroupedLinearPath(
        input_offset=128,
        output_offset=256,
        repeat_count=3,
        coefficient=0.5,
    )

    assert path.repeat_count == 3
    assert not hasattr(path, "irrep_dim")
    with pytest.raises(TypeError, match="repeat_count must be an integer"):
        plan_api.GroupedLinearPath(0, 0, repeat_count=True)


@pytest.mark.parametrize(
    ("options", "message"),
    (
        ({"scheduler_policy": "invalid"}, "scheduler_policy"),
        ({"forward_cta_cap_per_sm": 0}, "forward_cta_cap_per_sm"),
        ({"backward_cta_cap_per_sm": 5}, "backward_cta_cap_per_sm"),
    ),
)
def test_tuning_is_rejected_before_path_or_weight_preparation(
    monkeypatch: pytest.MonkeyPatch,
    options: dict[str, object],
    message: str,
) -> None:
    reached_path_validation = False

    def fail_if_called(*args: object, **kwargs: object) -> None:
        del args, kwargs
        nonlocal reached_path_validation
        reached_path_validation = True

    monkeypatch.setattr(plan_api, "_validate_paths", fail_if_called)
    with pytest.raises((TypeError, ValueError), match=message):
        plan_api._finish_grouped_linear_preparation(
            (),
            (),
            128,
            128,
            32,
            32,
            **options,
        )

    assert not reached_path_validation


def test_preparation_buffers_remain_normal_inside_inference_mode() -> None:
    source = torch.randn(2, 128, 128)
    paths = (plan_api.GroupedLinearPath(0, 0),)

    with torch.inference_mode():
        packed = plan_api._pack_weights((source,), paths)
        work_table, _ = plan_api._make_work_table(
            paths,
            backward=False,
            destination_width=128,
            device=source.device,
        )
        guard = plan_api._TensorGuard.capture("source", source)

    assert all(not tensor.is_inference() for tensor in packed)
    assert not work_table.is_inference()
    assert not guard.version_sentinel.is_inference()


def test_tensor_guard_capture_does_not_replay_source_edit_history(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = torch.arange(8.0)
    torch._C._autograd._unsafe_set_version_counter([source], [1_000_000])

    def reject_replay(_tensor: torch.Tensor) -> None:
        raise AssertionError("capture replayed historical edits in Python")

    monkeypatch.setattr(torch.autograd.graph, "increment_version", reject_replay)
    with torch.inference_mode():
        guard = plan_api._TensorGuard.capture("source", source)

    assert source._version == guard.version_sentinel._version == 1_000_000
    assert guard.source_version == guard.root_version == 1_000_000
    assert guard.version_sentinel is not source
    assert guard.version_sentinel.numel() == 0
    assert not guard.version_sentinel.is_inference()
    guard.check()
    _check_guard_versions([source], [guard.version_sentinel])
    source.add_(1)
    assert guard.version_sentinel._version == 1_000_000
    with pytest.raises(RuntimeError, match="modified after preparation"):
        guard.check()
    with pytest.raises(RuntimeError, match="modified after preparation"):
        _check_guard_versions([source], [guard.version_sentinel])


@pytest.mark.parametrize("setter_behavior", ("missing", "raises", "no_effect"))
def test_tensor_guard_capture_falls_back_when_version_setter_is_unavailable(
    monkeypatch: pytest.MonkeyPatch,
    setter_behavior: str,
) -> None:
    source = torch.arange(8.0)
    source.add_(1)
    source.mul_(2)
    source_view = source[::2]

    def unavailable(*_args: object) -> None:
        raise RuntimeError("version setter unavailable")

    def no_effect(*_args: object) -> None:
        pass

    if setter_behavior == "missing":
        monkeypatch.delattr(torch._C._autograd, "_unsafe_set_version_counter")
    else:
        monkeypatch.setattr(
            torch._C._autograd,
            "_unsafe_set_version_counter",
            unavailable if setter_behavior == "raises" else no_effect,
        )
    guard = plan_api._TensorGuard.capture("source view", source_view)

    assert source._version == source_view._version == guard.version_sentinel._version == 2
    assert guard.root is source
    guard.check()
    _check_guard_versions([source_view], [guard.version_sentinel])
    source.add_(1)
    assert guard.version_sentinel._version == 2
    with pytest.raises(RuntimeError, match="modified after preparation"):
        guard.check()
    with pytest.raises(RuntimeError, match="modified after preparation"):
        _check_guard_versions([source_view], [guard.version_sentinel])
