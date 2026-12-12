# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Host-side structural checks for the fail-closed CUDA autocast contract."""

from __future__ import annotations

from collections.abc import Callable

import pytest
import torch

import nvalchemi_models._kernels.fastf32.linear.custom_ops as custom_ops_api
import nvalchemi_models._kernels.fastf32.linear.module as module_api
import nvalchemi_models._kernels.fastf32.linear.plan as plan_api
from nvalchemi_models._kernels.fastf32.linear._validation import (
    _validate_cuda_autocast_disabled,
)

_MESSAGE = "CUDA autocast is unsupported for FastF32"


def _reject() -> None:
    raise RuntimeError(_MESSAGE)


def test_autocast_validation_queries_only_cuda_state(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    requested_devices: list[str] = []

    def is_enabled(device_type: str) -> bool:
        requested_devices.append(device_type)
        return True

    monkeypatch.setattr(torch, "is_autocast_enabled", is_enabled)

    with pytest.raises(RuntimeError, match=_MESSAGE):
        _validate_cuda_autocast_disabled()

    assert requested_devices == ["cuda"]


def test_cpu_autocast_does_not_trigger_cuda_rejection() -> None:
    with torch.autocast("cpu"):
        _validate_cuda_autocast_disabled()


def test_adapter_checks_autocast_before_touching_input_or_plan(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(module_api, "_validate_cuda_autocast_disabled", _reject)

    with pytest.raises(RuntimeError, match=_MESSAGE):
        module_api.FastF32Linear.forward(object(), torch.empty(0))


@pytest.mark.parametrize("direction", ("forward", "dx"))
def test_eager_plan_checks_autocast_before_touching_prepared_state(
    monkeypatch: pytest.MonkeyPatch,
    direction: str,
) -> None:
    monkeypatch.setattr(plan_api, "_validate_cuda_autocast_disabled", _reject)
    monkeypatch.setattr(plan_api.torch.compiler, "is_compiling", lambda: False)

    with pytest.raises(RuntimeError, match=_MESSAGE):
        if direction == "forward":
            plan_api.PreparedGroupedLinear._call(object(), torch.empty(1), None, None)
        else:
            plan_api._GroupedLinearAutograd.backward(object(), torch.empty(1))


def _custom_op_arguments(direction: str) -> tuple[object, ...]:
    source = torch.empty((1, 128))
    packed = torch.empty(1)
    work = torch.empty((1, 4), dtype=torch.int32)
    if direction == "forward":
        return (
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
            [],
            [],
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
            [],
            [],
        )
    return (
        source,
        packed,
        packed,
        work,
        None,
        32,
        1,
        128,
        128,
        "",
        1,
        1,
        1,
        [],
        [],
    )


@pytest.mark.parametrize(
    ("implementation", "direction"),
    (
        (custom_ops_api.fastf32_grouped_linear._init_fn, "forward"),
        (custom_ops_api.fastf32_grouped_linear_dx._init_fn, "dx"),
    ),
)
def test_custom_op_checks_autocast_before_guard_or_native_dispatch(
    monkeypatch: pytest.MonkeyPatch,
    implementation: Callable[..., torch.Tensor],
    direction: str,
) -> None:
    guard_checked = False

    def unexpected_guard_check(*args: object) -> None:
        del args
        nonlocal guard_checked
        guard_checked = True

    monkeypatch.setattr(custom_ops_api, "_validate_cuda_autocast_disabled", _reject)
    monkeypatch.setattr(custom_ops_api, "_check_guard_versions", unexpected_guard_check)

    with pytest.raises(RuntimeError, match=_MESSAGE):
        implementation(*_custom_op_arguments(direction))

    assert not guard_checked
