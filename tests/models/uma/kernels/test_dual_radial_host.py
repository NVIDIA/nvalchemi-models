# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

"""Shared dual-radial tensor views preserve the native memory contract."""

import pytest
import torch


@pytest.mark.parametrize("blocks", [1, 15, 30])
def test_shared_dual_radial_views_keep_storage_order(blocks):
    from nvalchemi_models.models.uma._kernels.common.dual_radial_host import (
        as_rank3,
        as_three_nkg,
    )

    big = torch.arange(blocks * 128 * 128).view(blocks, 128, 128)
    small = torch.arange(2 * big.numel()).view(2 * blocks, 128, 128)
    planes = as_three_nkg(big, small, packed_weight_blocks=blocks)
    for plane, source in zip(planes, (big, small[:blocks], small[blocks:]), strict=True):
        torch.testing.assert_close(plane, source.permute(1, 2, 0), atol=0, rtol=0)
        assert plane.stride() == (128, 1, 128 * 128)
        assert plane.untyped_storage()._cdata == source.untyped_storage()._cdata
    source = torch.arange(3 * 288).view(3, 288)
    view = as_rank3(source)
    assert view.stride() == (288, 1, 0)
    torch.testing.assert_close(view[..., 0], source, atol=0, rtol=0)


def test_dual_radial_family_operands_are_cached_and_read_only():
    from dataclasses import FrozenInstanceError

    from nvalchemi_models.models.uma._kernels._prepared import CallCounters
    from nvalchemi_models.models.uma._kernels.dual_radial_w1 import PreparedUMADualRadialW1
    from nvalchemi_models.models.uma._kernels.spec import UMA_S

    big = torch.empty((15, 128, 128), dtype=torch.bfloat16)
    small = torch.empty((30, 128, 128), dtype=torch.bfloat16)
    plan = PreparedUMADualRadialW1(
        UMA_S,
        big,
        small,
        big,
        small,
        torch.empty(640),
        (),
        (),
        CallCounters(),
    )
    operands = plan.family_operands
    assert operands is plan.family_operands
    assert operands.forward_big is big
    assert operands.backward_small is small
    assert operands.bias is plan._bias
    with pytest.raises(FrozenInstanceError):
        operands.bias = torch.empty_like(operands.bias)
