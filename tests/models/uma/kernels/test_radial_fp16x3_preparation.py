# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise radial conversion and guards without requiring a CUDA device."""

from types import SimpleNamespace

import pytest
import torch

import nvalchemi_models.models.uma._kernels.radial_wigner as radial
from nvalchemi_models._kernels.fastf32.bf16x6.packed_weights import pack_bf16x6_weights
from nvalchemi_models._kernels.fastf32.linear.plan import GroupedLinearPath
from nvalchemi_models._kernels.fastf32.validation import TensorGuard, custom_op_guard_state


def test_radial_fp32_factory_rejects_wrong_model_shape():
    with pytest.raises(ValueError, match="1536, 128"):
        radial.PreparedRadialWigner.from_fp32_weight(torch.zeros(128, 128), torch.zeros(1536))


@pytest.fixture
def cpu_preparation(monkeypatch):
    # CUDA metadata is the only unavailable part of one-time preparation here.
    # Keep the real tensor arithmetic and all version guards in the test.
    from nvalchemi_models.models.uma._kernels import _fp16x3

    def validate(weights, *, path_width):
        weights = tuple(weights)
        assert all(t.dtype == torch.float32 and not t.requires_grad for t in weights)
        assert all(tuple(t.shape) == (path_width, path_width) for t in weights)
        return (
            tuple(t.unsqueeze(0) for t in weights),
            1,
            tuple(TensorGuard.capture(f"weights[{i}]", t) for i, t in enumerate(weights)),
        )

    def bias_prepare(bias, *, output_width, device, **_kwargs):
        assert bias.device == device and tuple(bias.shape) == (output_width,)
        copied = bias.clone()
        return copied, (
            TensorGuard.capture("source bias", bias),
            TensorGuard.capture("bias", copied),
        )

    monkeypatch.setattr(_fp16x3, "_validate_weights", validate)
    monkeypatch.setattr(radial, "_prepare_bias", bias_prepare)
    monkeypatch.setattr(
        radial,
        "get_backend",
        lambda _device: SimpleNamespace(name="sm90", radial_wigner_module="sm90.radial_wigner"),
    )


def _grouped_plan(weight, bias, *, retain_source):
    canonical = weight.reshape(12, 128, 128).transpose(-1, -2).contiguous()
    backward = pack_bf16x6_weights(canonical)
    forward = backward.transpose_last_two()
    forward_work = torch.zeros(12, 4, dtype=torch.int32)
    backward_work = torch.zeros(1, 26, dtype=torch.int32)
    tensors = [
        forward.leading,
        forward.residuals,
        backward.leading,
        backward.residuals,
        bias,
        forward_work,
        backward_work,
    ]
    if retain_source:
        tensors.append(weight)
    guards = tuple(TensorGuard.capture(f"plan[{i}]", value) for i, value in enumerate(tensors))
    guard_tensors, guard_sentinels = custom_op_guard_state(guards)

    def check():
        for guard in guards:
            guard.check()

    operands = SimpleNamespace(
        forward_big=forward.leading,
        forward_small=forward.residuals,
        backward_big=backward.leading,
        backward_small=backward.residuals,
        bias=bias,
        forward_work=forward_work,
        backward_work=backward_work,
        guard_tensors=guard_tensors,
        guard_sentinels=guard_sentinels,
    )
    return SimpleNamespace(
        check=check,
        route_count=1,
        input_width=128,
        output_width=1536,
        has_bias=True,
        paths=tuple(GroupedLinearPath(0, i * 128) for i in range(12)),
        operands=lambda: operands,
    )


@pytest.mark.parametrize("retain_source", [True, False])
def test_grouped_conversion_matches_direct_signed_fp32_weights(cpu_preparation, retain_source):
    generator = torch.Generator().manual_seed(4817)
    weight = torch.randn(1536, 128, generator=generator) * 0.125
    weight.view(-1)[:10] = torch.tensor(
        [
            -255.875,
            -128.03125,
            -1.00048828125,
            -0.000030517578125,
            -0.0,
            0.0,
            0.000030517578125,
            1.00048828125,
            128.03125,
            255.875,
        ]
    )
    bias = torch.linspace(-0.25, 0.25, 1536)
    direct = radial.PreparedRadialWigner.from_fp32_weight(weight, bias)
    converted = radial.PreparedRadialWigner.from_grouped_plan(
        _grouped_plan(weight, bias, retain_source=retain_source)
    )
    for name in ("forward_big", "forward_small", "backward_big", "backward_small"):
        actual, expected = getattr(converted, name), getattr(direct, name)
        assert actual.dtype == torch.float16 and tuple(actual.shape) == (12, 128, 128)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(converted.bias, bias, rtol=0, atol=0)


@pytest.mark.parametrize("mutated", ["source", "old_forward", "old_backward", "bias", "new_pack"])
def test_sm90_grouped_conversion_retains_source_and_pack_guards(cpu_preparation, mutated):
    weight, bias = torch.zeros(1536, 128), torch.zeros(1536)
    plan = _grouped_plan(weight, bias, retain_source=True)
    prepared = radial.PreparedRadialWigner.from_grouped_plan(plan)
    tensors = {
        "source": weight,
        "old_forward": plan.operands().forward_big,
        "old_backward": plan.operands().backward_small,
        "bias": bias,
        "new_pack": prepared.forward_small,
    }
    radial.check_guard_versions(prepared.guards, prepared.sentinels)
    tensors[mutated].add_(1)
    with pytest.raises(RuntimeError, match="modified after preparation"):
        radial.check_guard_versions(prepared.guards, prepared.sentinels)


@pytest.mark.parametrize("mutated", ["weight", "bias", "packed"])
def test_direct_fp32_preparation_rejects_mutation(cpu_preparation, mutated):
    weight, bias = torch.zeros(1536, 128), torch.zeros(1536)
    prepared = radial.PreparedRadialWigner.from_fp32_weight(weight, bias)
    {"weight": weight, "bias": bias, "packed": prepared.backward_big}[mutated].add_(1)
    with pytest.raises(RuntimeError, match="modified after preparation"):
        radial.check_guard_versions(prepared.guards, prepared.sentinels)


def test_direct_fp32_preparation_requires_radial_bias(cpu_preparation):
    with pytest.raises(ValueError, match="bias"):
        radial.PreparedRadialWigner.from_fp32_weight(torch.zeros(1536, 128), None)


def test_sm90_empty_runtime_skips_device_imports_and_launches(monkeypatch):
    from nvalchemi_models.models.uma._kernels.sm90.radial_wigner import runtime

    # Empty graphs require no leaf imports or compiled handles on either path.
    monkeypatch.setattr(runtime, "_RUNTIME", object())
    source = torch.empty(0, 128)
    edges = torch.empty(2, 0, dtype=torch.int32)
    runtime.run_forward_out(source, None, None, None, None, edges, None, None, None, None)
    runtime.run_backward_out(
        None,
        None,
        None,
        source,
        None,
        None,
        None,
        None,
        None,
        None,
        edges,
        None,
        None,
        None,
        None,
    )
