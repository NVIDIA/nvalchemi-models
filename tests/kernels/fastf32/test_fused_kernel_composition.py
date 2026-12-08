# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import ast
import inspect
import math
from pathlib import Path

import pytest
import torch
from torch.nn import functional as F

from tests.kernels.fastf32 import _fused_shell_sm80 as fused_shell_sm80
from tests.kernels.fastf32 import _fused_shell_sm90 as fused_shell_sm90

_WIDTH = 128
_ROWS = 64
_RELATIVE_L2_TOLERANCE = 2.0e-5
_MAX_ABS_TOLERANCE = 1.5e-4
_STATIC_SHELLS = (
    pytest.param(
        fused_shell_sm80,
        "PreparedFusedShellSM80",
        "cute.copy(tiled_copy_c, tCrC_epilogue, tCgOutput)",
        id="sm80",
    ),
    pytest.param(
        fused_shell_sm90,
        "PreparedFusedShellSM90",
        "cute.autovec_copy(accumulators, tCgOutput)",
        id="sm90",
    ),
)
_RUNTIME_SHELLS = (
    pytest.param(
        fused_shell_sm80,
        (8, 0),
        "prepare_fused_shell_sm80",
        id="sm80",
        marks=pytest.mark.exact_capability(8, 0),
    ),
    pytest.param(
        fused_shell_sm90,
        (9, 0),
        "prepare_fused_shell_sm90",
        id="sm90",
        marks=pytest.mark.exact_capability(9, 0),
    ),
)


def _source_text(module) -> str:
    source_path = Path(inspect.getfile(module))
    return source_path.read_text(encoding="utf-8")


@pytest.mark.parametrize("module,prepared_name,final_store_text", _STATIC_SHELLS)
def test_fused_shell_is_one_complete_kernel_around_shared_device_functions(
    module,
    prepared_name: str,
    final_store_text: str,
) -> None:
    """Keep the composition boundary visible even without a CUDA installation."""
    source = _source_text(module)
    tree = ast.parse(source)
    kernel_functions = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef)
        and any(
            isinstance(decorator, ast.Attribute)
            and isinstance(decorator.value, ast.Name)
            and decorator.value.id == "cute"
            and decorator.attr == "kernel"
            for decorator in node.decorator_list
        )
    ]
    assert len(kernel_functions) == 1
    kernel = kernel_functions[0]
    assert kernel.name == "kernel"

    kernel_arguments = {argument.arg for argument in kernel.args.args}
    assert {"mA", "mB0", "mB1", "mB2", "mBias", "mOutput"} <= kernel_arguments
    assert not any("intermediate" in argument.lower() for argument in kernel_arguments)

    prologue = source.index("a_tile[fragment_coord] * cutlass.Float32(INPUT_SCALE)")
    split = source.index("split_fp32_pair(", prologue)
    shared_mma = source.index("accumulate_bf16x6_tile(", split)
    epilogue = source.index("accumulators[fragment_coord] = _silu(value)", shared_mma)
    final_store = source.index(final_store_text, epilogue)
    assert prologue < split < shared_mma < epilogue < final_store

    # One launch site and no invocation of the complete generic grouped kernel.
    assert source.count("kernel.launch(") == 1
    assert "run_direction" not in source
    assert "prepare_dense_linear" not in source
    assert hasattr(module, prepared_name)


@pytest.mark.parametrize("module,prepared_name,_final_store_text", _STATIC_SHELLS)
def test_preallocated_execution_path_does_not_allocate_a_gemm_intermediate(
    module,
    prepared_name: str,
    _final_store_text: str,
) -> None:
    """The profiled path accepts final storage and contains no tensor allocation."""
    prepared_type = getattr(module, prepared_name)
    run_into_source = inspect.getsource(prepared_type.run_into)
    assert "torch.empty" not in run_into_source
    assert "torch.zeros" not in run_into_source
    assert "torch.mm" not in run_into_source
    assert "compiled(*tensors" in run_into_source


def _require_architecture(module, expected: tuple[int, int]) -> torch.device:
    if not torch.cuda.is_available():
        pytest.skip("requires a usable CUDA device")
    device = torch.device("cuda", torch.cuda.current_device())
    try:
        capability = torch.cuda.get_device_capability(device)
    except RuntimeError as error:
        pytest.skip(f"CUDA capability query failed: {error}")
    if capability != expected:
        pytest.skip(
            f"requires exact sm{expected[0]}{expected[1]}, found sm_{capability[0]}{capability[1]}"
        )
    if not module.CUTE_AVAILABLE:
        pytest.skip("requires the optional CuTe DSL runtime")
    return device


def _strict_fp32(function):
    old_allow_tf32 = torch.backends.cuda.matmul.allow_tf32
    old_precision = torch.get_float32_matmul_precision()
    try:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.set_float32_matmul_precision("highest")
        return function()
    finally:
        torch.set_float32_matmul_precision(old_precision)
        torch.backends.cuda.matmul.allow_tf32 = old_allow_tf32


@pytest.mark.cuda
@pytest.mark.parametrize("module,capability,prepare_name", _RUNTIME_SHELLS)
def test_fused_shell_matches_fp32_and_profiles_as_exactly_one_kernel_launch(
    module,
    capability: tuple[int, int],
    prepare_name: str,
) -> None:
    """Run scale -> BF16x6 GEMM -> bias/SiLU -> final store on A100 or H100."""
    device = _require_architecture(module, capability)
    generator = torch.Generator(device=device).manual_seed(20_260_930 + capability[0])
    source = torch.randn((_ROWS, _WIDTH), device=device, generator=generator)
    weight = torch.randn((_WIDTH, _WIDTH), device=device, generator=generator) / math.sqrt(_WIDTH)
    bias = torch.randn((_WIDTH,), device=device, generator=generator) * 0.25
    prepared = getattr(module, prepare_name)(weight, bias)

    expected = _strict_fp32(
        lambda: F.silu(torch.mm(source * module.INPUT_SCALE, weight).add_(bias))
    )
    output = torch.empty_like(expected)

    # Compile and initialize every lazy CUDA component before observing the
    # second call. The observed path receives preallocated final storage.
    prepared.run_into(source, output)
    torch.cuda.synchronize(device)
    output_pointer = output.data_ptr()

    with torch.profiler.profile(
        activities=(torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA)
    ) as profile:
        returned = prepared.run_into(source, output)
        torch.cuda.synchronize(device)

    assert returned is output
    assert output.data_ptr() == output_pointer
    delta = output.double() - expected.double()
    relative_l2 = torch.linalg.vector_norm(delta) / torch.linalg.vector_norm(
        expected.double()
    ).clamp_min(1.0e-300)
    assert float(relative_l2) <= _RELATIVE_L2_TOLERANCE
    assert float(delta.abs().max()) <= _MAX_ABS_TOLERANCE

    cuda_events = [
        event for event in profile.events() if event.device_type == torch.autograd.DeviceType.CUDA
    ]
    assert len(cuda_events) == 1, [event.name for event in cuda_events]
