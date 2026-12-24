# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Graph-parallel M2b: key columns different from the owned rows in the release layer plan (``cols``), the exchanged key-side buffer, the operand views over it, and the key of the pipeline plan."""

from __future__ import annotations

import pytest
import torch

from nvalchemi_models.models.chi._backends.cute.gemm.spec import NB
from nvalchemi_models.models.chi._backends.cute.layers.stage import (
    _dims,
    _operand_views,
    _scratch_requests,
)
from nvalchemi_models.models.chi._backends.cute.planning import (
    ARCH_SM103A,
    BundleUnsupported,
    layer_fwd_plan,
)
from tests.models.chi.backends.cute.planning.test_layer import DH, HL, SPEC, H


def _plan(**kw):
    return layer_fwd_plan(SPEC, "default", ARCH_SM103A, rows=64, slots=96, **kw)


def test_square_plan_is_unchanged_by_the_cols_field():
    sq, none = _plan(), _plan(cols=0)
    assert sq.cols == 0 and sq.workspace == none.workspace and "f.kvg" not in sq.workspace
    assert _plan(cols=64).workspace == sq.workspace  # cols == rows: no key-side buffer
    d = _dims(sq)
    assert d.NC == d.N == 64


def test_rect_plan_adds_exactly_the_exchanged_key_side():
    sq, rect = _plan(), _plan(cols=192)
    d = _dims(rect)
    assert d.NC == 192 and d.N == 64 and d.WK == 2 * H * DH + HL * NB
    extra = {k: v for k, v in rect.workspace.items() if sq.workspace.get(k) != v}
    assert set(extra) == {"f.kvg"} and extra["f.kvg"] == 192 * d.WK * 2  # default: bf16
    assert {k: v for k, v in rect.workspace.items() if k != "f.kvg"} == dict(sq.workspace)
    assert "f.kvg" in _scratch_requests(rect, d)


def test_cols_needs_a_single_pack():
    with pytest.raises(BundleUnsupported):
        layer_fwd_plan(SPEC, "default", ARCH_SM103A, rows=64, packs=2, slots=96, cols=192)


def test_operand_views_over_the_exchanged_buffer():
    d = _dims(_plan(cols=192))
    qkv = torch.arange(d.M * d.W, dtype=torch.float32).reshape(d.M, d.W)
    kvg = torch.arange(d.NC * d.WK, dtype=torch.float32).reshape(d.NC, d.WK)
    q, k, v, gq, gk = _operand_views(qkv, d, kvg)
    assert q.shape == (1, H, 64, DH) and gq.shape == (1, 64, HL, NB)  # owned rows
    assert k.shape == v.shape == (1, H, 192, DH) and gk.shape == (1, 192, HL, NB)  # key columns
    # the local [k | v | gk] block of qkv is the layout of one kvg row: the exchange can gather it as is
    local = qkv[:, H * DH + d.GW :]
    assert local.shape == (d.M, d.WK)
    assert torch.equal(k[0, 1, 5], kvg[5, DH : 2 * DH])
    assert torch.equal(gk[0, 7], kvg[7, 2 * H * DH :].view(HL, NB))
    # square call: unchanged views of qkv
    ks = _operand_views(qkv, _dims(_plan()))[1]
    assert ks.shape == (1, H, 64, DH)
