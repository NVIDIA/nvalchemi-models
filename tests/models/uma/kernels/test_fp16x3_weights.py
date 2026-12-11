# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

"""Numerical and ownership checks for frozen UMA FP16x3 weight planes."""

import pytest
import torch

from nvalchemi_models._kernels.fastf32.linear.plan import GroupedLinearPath
from nvalchemi_models._kernels.fastf32.validation import TensorGuard
from nvalchemi_models.models.uma._kernels import _fp16x3


def test_scaled_fp16_split_preserves_small_residuals_and_transposed_values():
    values = torch.tensor(
        [[0.0, 1.0, -1.000123, 2**-24], [255.875, -255.875, 0.1234567, -(2**-30)]],
        dtype=torch.float32,
    ).T
    high, low = _fp16x3._split_scaled_fp16(values)
    restored = (high.double() + low.double()) / _fp16x3.OPERAND_SCALE
    torch.testing.assert_close(restored, values.double(), atol=2**-33, rtol=2**-22)
    assert high.is_contiguous() and low.is_contiguous()
    assert high.dtype == low.dtype == torch.float16
    assert low.abs().sum() > 0


@pytest.mark.parametrize("value", [255.9375, -255.9375, float("inf"), float("nan")])
def test_scaled_fp16_weights_reject_overflow_and_nonfinite_values(value):
    with pytest.raises(ValueError, match="finite and fit"):
        _fp16x3._split_scaled_fp16(torch.tensor([value], dtype=torch.float32))


def test_scaled_fp16_weights_reject_trainable_or_non_fp32_inputs():
    with pytest.raises(TypeError, match="float32"):
        _fp16x3._split_scaled_fp16(torch.ones(1, dtype=torch.float64))
    with pytest.raises(ValueError, match="frozen"):
        _fp16x3._split_scaled_fp16(torch.ones(1, requires_grad=True))


@pytest.mark.parametrize("retain_sources", [True, False])
def test_fp16x3_route_packing_owns_planes_and_keeps_mutation_guards(monkeypatch, retain_sources):
    # Only replace the shared CUDA metadata check. Packing and guards stay real.
    def cpu_weight_metadata(weights, *, path_width):
        assert path_width == 128
        guards = tuple(TensorGuard.capture(f"weights[{i}]", w) for i, w in enumerate(weights))
        return tuple(weights), 2, guards

    monkeypatch.setattr(_fp16x3, "_validate_weights", cpu_weight_metadata)
    generator = torch.Generator().manual_seed(1941)
    weights = tuple(torch.randn((2, 128, 128), generator=generator) * 0.1 for _ in range(2))
    paths = (GroupedLinearPath(0, 0), GroupedLinearPath(0, 128, coefficient=-0.5))
    with torch.inference_mode():
        pack = _fp16x3.prepare_fp16x3_weights(weights, paths, retain_source_guards=retain_sources)
    assert pack.route_count == 2
    for route in range(2):
        for group, path in enumerate(paths):
            index = route * 2 + group
            restored = (
                pack.backward_big[index].double() + pack.backward_small[index].double()
            ) / 256
            expected = weights[group][route].double() * path.coefficient
            torch.testing.assert_close(restored, expected, atol=2**-33, rtol=2**-22)
    torch.testing.assert_close(
        pack.forward_big, pack.backward_big.transpose(-2, -1), atol=0, rtol=0
    )
    torch.testing.assert_close(
        pack.forward_small, pack.backward_small.transpose(-2, -1), atol=0, rtol=0
    )
    assert pack.forward_big.is_contiguous() and pack.forward_small.is_contiguous()
    assert all(not tensor.is_inference() for tensor in (pack.forward_big, pack.backward_big))
    assert bool(pack.source_guards) == retain_sources
    saved = pack.backward_big.clone()
    weights[0].add_(1)
    torch.testing.assert_close(pack.backward_big, saved, atol=0, rtol=0)
    if retain_sources:
        with pytest.raises(RuntimeError, match="modified"):
            pack.check()
    else:
        pack.check()
    pack.backward_small.add_(1)
    with pytest.raises(RuntimeError, match="modified"):
        pack.check()
