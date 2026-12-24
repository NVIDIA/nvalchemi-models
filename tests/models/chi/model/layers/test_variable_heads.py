# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Variable head count on the fused list layer: H = 2 HL (dense heads == list heads), HL % 4 == 0, 4 <= HL <= 16 (the minimum over the
optimized backend's fwd / bwd / dbl-bwd kernels)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from nvalchemi_models.models.chi import _settings as cn
from nvalchemi_models.models.chi._layers.attention import state as lfa
from nvalchemi_models.models.chi._layers.attention.list_attention import (
    fused_list_attention_reference,
)
from nvalchemi_models.models.chi._settings import ChiSettings
from tests.models.chi._v3_builders import base_cfg, v3_cfg


def _base():
    return {
        **base_cfg(),
        **v3_cfg(
            SimpleNamespace(
                hidden=256,
                intermediate=512,
                layers=1,
                n_padded=64,
                list_slots=None,
                mode="molecule",
            )
        ),
    }


def _cfg(heads, groups=None, **kw):
    groups = groups or [heads // 2, heads - heads // 2]
    return ChiSettings(
        **{**_base(), "num_attention_heads": heads, "head_group_sizes": groups, **kw}
    )


def test_limits_agree_between_config_and_kernel_wrapper():
    assert cn.LIST_ATTN_MIN_LIST_HEADS == lfa.LIST_ATTN_MIN_LIST_HEADS
    assert cn.LIST_ATTN_MAX_LIST_HEADS == lfa.LIST_ATTN_MAX_LIST_HEADS
    assert cn.LIST_ATTN_LIST_HEAD_STEP == lfa.LIST_ATTN_LIST_HEAD_STEP
    assert sorted(cn.LIST_ATTN_KERNEL_HEADS) == [8, 16, 24, 32]


@pytest.mark.parametrize("hl", (4, 8, 12, 16))
def test_config_accepts_every_supported_list_head_count(hl):
    cfg = _cfg(2 * hl)
    assert cfg.num_attention_heads == 2 * hl
    assert cfg.attn_radial_gate_groups == hl  # one gate per list head, derived from the config


@pytest.mark.parametrize("heads", (4, 12, 20, 36, 40, 48))
def test_out_of_envelope_heads_take_the_dense_attention_and_name_the_limit(heads):
    cfg = _cfg(heads)
    assert not cfg.uses_list_attention()
    assert "HL a multiple of 4 with 4 <= HL <= 16" in cfg.list_attn_contract_violation()


def test_unequal_dense_and_list_heads_take_the_dense_attention():
    cfg = _cfg(32, groups=[12, 20])
    assert not cfg.uses_list_attention()
    assert "dense heads == list heads" in cfg.list_attn_contract_violation()


@pytest.mark.parametrize(("heads", "hl", "ok"), [(24, 12, True), (8, 4, True), (32, 16, True), (24, 8, False),
                                                  (40, 20, False), (12, 6, False), (16, 4, False)])  # fmt: skip
def test_wrapper_head_contract(heads, hl, ok):
    why = lfa.list_head_geometry_reason(heads, hl)
    assert (why is None) is ok
    if not ok:
        assert "dense heads must equal list heads" in why or "[4, 16]" in why


def test_fused_list_layer_refuses_a_wrong_head_split():
    hl, h = 8, 16
    z = torch.zeros
    with pytest.raises(ValueError, match="list_attn kernels"):
        fused_list_attention_reference(
            z(1, h, 128, 128), z(1, h, 128, 128), z(1, h, 128, 128), z(1, 128, 4, 3), z(1, 128, 4), z(1, 128, 4),
            z(1, 128, hl + 4, 64), z(1, 128, hl + 4, 64), None, z(2, 4), None, 0.1,
            list_cutoff=6.0, dv_cubic_scale=0.25, tile_csr=(z(1, 2, dtype=torch.int32), z(1, 1, dtype=torch.int32)),
            delta=0.5, kernel_precision="bf16", list_capacity=1024,
        )  # fmt: skip
