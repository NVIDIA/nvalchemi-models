# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""H100 numerical, tail, autograd, and compile checks for exact K64."""

from __future__ import annotations

import math

import pytest
import torch

from nvalchemi_models._kernels.fastf32.bf16x6.packed_weights import split_fp32_tensor
from nvalchemi_models.models.mace._kernels.radial.exact_k64 import (
    BACKEND,
    prepare_exact_k64_projection,
)
from nvalchemi_models.models.mace._kernels.sm90 import (
    exact_k64 as exact_k64_cute,
)
from nvalchemi_models.models.mace._kernels.sm90.exact_k64 import (
    run_dx,
    run_forward,
)


def _require_h100() -> torch.device:
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    device = torch.device("cuda", torch.cuda.current_device())
    if torch.cuda.get_device_capability(device) != (9, 0):
        pytest.skip("an exact SM90 GPU is required")
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if torch.is_autocast_enabled("cuda"):
        raise RuntimeError("CUDA autocast must be disabled")
    return device


def _fixture(
    rows: int,
    output_width: int,
    *,
    device: torch.device,
) -> tuple[torch.Tensor, ...]:
    generator = torch.Generator(device=device).manual_seed(rows * 1009 + output_width)
    weight = torch.randn(
        (64, output_width),
        dtype=torch.float32,
        device=device,
        generator=generator,
    ).div_(math.sqrt(64.0))
    source = torch.randn(
        (rows, 64),
        dtype=torch.float32,
        device=device,
        generator=generator,
    )
    grad_output = torch.randn(
        (rows, output_width),
        dtype=torch.float32,
        device=device,
        generator=generator,
    ).div_(math.sqrt(float(output_width)))
    leading, small, tiny = split_fp32_tensor(weight.mT.contiguous())
    return weight, source, grad_output, leading, small, tiny


@pytest.mark.cuda
@pytest.mark.exact_capability(9, 0)
@pytest.mark.parametrize("rows", (1, 63, 64, 65))
@pytest.mark.parametrize("output_width", (384, 512, 1280))
def test_exact_k64_forward_and_dx_cover_full_and_tail_tiles(
    rows: int,
    output_width: int,
) -> None:
    """Match strict FP32 at every qualified width and M-tail boundary."""
    device = _require_h100()
    weight, source, grad_output, leading, small, tiny = _fixture(
        rows,
        output_width,
        device=device,
    )
    actual_forward = run_forward(source, leading, small, tiny)
    actual_dx = run_dx(
        grad_output,
        leading.mT.contiguous(),
        small.mT.contiguous(),
        tiny.mT.contiguous(),
    )
    torch.cuda.synchronize(device)
    torch.testing.assert_close(
        actual_forward,
        source @ weight,
        rtol=2.0e-5,
        atol=2.0e-4,
    )
    torch.testing.assert_close(
        actual_dx,
        grad_output @ weight.mT,
        rtol=2.0e-5,
        atol=2.0e-4,
    )


@pytest.mark.cuda
@pytest.mark.exact_capability(9, 0)
@pytest.mark.parametrize("rows", (1, 64, 65))
@pytest.mark.parametrize("output_width", (384, 512, 1280))
def test_prepared_projection_uses_matched_bf16x6_forward_and_dx(
    rows: int,
    output_width: int,
) -> None:
    """Exercise the public plan and its registered source adjoint."""
    device = _require_h100()
    weight, source, grad_output, *_ = _fixture(rows, output_width, device=device)
    plan = prepare_exact_k64_projection(weight, name=f"test_64x{output_width}")
    source = source.requires_grad_(True)
    actual_forward = plan(source)
    (actual_dx,) = torch.autograd.grad(actual_forward, source, grad_output)
    torch.cuda.synchronize(device)
    torch.testing.assert_close(
        actual_forward,
        source.detach() @ weight,
        rtol=2.0e-5,
        atol=2.0e-4,
    )
    torch.testing.assert_close(
        actual_dx,
        grad_output @ weight.mT,
        rtol=2.0e-5,
        atol=2.0e-4,
    )
    runtime = plan.runtime_info()
    assert runtime.backend == BACKEND
    assert runtime.forward_calls == 1
    assert runtime.backward_calls == 1
    assert runtime.fallback_calls == 0


@pytest.mark.cuda
@pytest.mark.exact_capability(9, 0)
@pytest.mark.parametrize("output_width", (384, 512, 1280))
def test_a_b_a_rows_reuse_each_compiled_tail_artifact(
    output_width: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Do not specialize CuTe binaries on the exact positive tail-row count."""
    device = _require_h100()
    lookup = exact_k64_cute._get_compiled
    torch.cuda.synchronize(device)
    lookup.clear()
    requests = set()

    def observe_lookup(key):
        requests.add((key.direction, key.predicated_rows))
        return lookup(key)

    monkeypatch.setattr(exact_k64_cute, "_get_compiled", observe_lookup)
    _, source_a, grad_a, leading, small, tiny = _fixture(65, output_width, device=device)
    _, source_b, grad_b, *_ = _fixture(71, output_width, device=device)
    dx_planes = (
        leading.mT.contiguous(),
        small.mT.contiguous(),
        tiny.mT.contiguous(),
    )
    for source, grad_output in (
        (source_a, grad_a),
        (source_b, grad_b),
        (source_a, grad_a),
    ):
        run_forward(source, leading, small, tiny)
        run_dx(grad_output, *dx_planes)
    torch.cuda.synchronize(device)
    assert lookup.cache_info().currsize == 2
    assert requests == {("forward", True), ("dx", True)}


@pytest.mark.cuda
@pytest.mark.exact_capability(9, 0)
@pytest.mark.compile
@pytest.mark.slow
@pytest.mark.parametrize("output_width", (384, 512))
def test_compiled_projection_contains_matched_forward_and_dx_custom_ops(
    output_width: int,
) -> None:
    """Prevent a compiled candidate from silently mixing precision directions."""
    device = _require_h100()
    weight, source, grad_output, *_ = _fixture(65, output_width, device=device)
    plan = prepare_exact_k64_projection(weight, name=f"compiled_64x{output_width}")

    @torch.compile(fullgraph=True, dynamic=True)
    def compiled_projection(value: torch.Tensor) -> torch.Tensor:
        return plan(value)

    source = source.requires_grad_(True)
    compiled_projection(source)
    torch.cuda.synchronize(device)
    with torch.profiler.profile(
        activities=(
            torch.profiler.ProfilerActivity.CPU,
            torch.profiler.ProfilerActivity.CUDA,
        )
    ) as profile:
        output = compiled_projection(source)
        (actual_dx,) = torch.autograd.grad(output, source, grad_output)
        torch.cuda.synchronize(device)

    torch.testing.assert_close(output, source.detach() @ weight, rtol=2.0e-5, atol=2.0e-4)
    torch.testing.assert_close(actual_dx, grad_output @ weight.mT, rtol=2.0e-5, atol=2.0e-4)
    event_keys = {event.key for event in profile.key_averages()}
    assert any(
        "mace_fastf32_exact_k64" in key and "mace_fastf32_exact_k64_dx" not in key
        for key in event_keys
    )
    assert any("mace_fastf32_exact_k64_dx" in key for key in event_keys)
