# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0
"""Compact storage must preserve every supported signed index bit."""

import pytest
import torch

from nvalchemi_models.models.uma._kernels._indices import compact_indices


def test_native_indices_are_a_noop_without_value_checks(monkeypatch):
    indices = torch.tensor([0, 1, 5], dtype=torch.int32)

    def forbidden(*_args, **_kwargs):
        pytest.fail("native compact indices must not copy or launch value checks")

    monkeypatch.setattr(torch, "_assert_async", forbidden)
    monkeypatch.setattr(torch.Tensor, "to", forbidden)
    assert compact_indices(indices, name="indices") is indices


@pytest.mark.parametrize("values", [[], [-(1 << 31), -1, 0, (1 << 31) - 1]])
def test_legacy_indices_narrow_without_changing_values(values):
    indices = torch.tensor(values, dtype=torch.int64)
    result = compact_indices(indices, name="indices")
    assert result.dtype == torch.int32
    torch.testing.assert_close(result.to(torch.int64), indices, atol=0, rtol=0)


@pytest.mark.parametrize("value", [-(1 << 31) - 1, 1 << 31])
def test_legacy_overflow_is_rejected_before_narrowing(value):
    with pytest.raises(RuntimeError, match="indices exceeds the int32 index range"):
        compact_indices(torch.tensor([value], dtype=torch.int64), name="indices")


def test_non_integer_indices_are_rejected():
    with pytest.raises(ValueError, match="int32 or int64"):
        compact_indices(torch.ones(2), name="indices")
