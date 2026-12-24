# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``tests/_v3_builders``: the shipped-dims model (the fused FUSED_EMBEDDING embedding's gate) and the production-route guard; the default model keeps the tests' small dims."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

import tests.models.chi._v3_builders as vb


def _args():
    return vb.builder_args(
        hidden=128,
        intermediate=256,
        layers=1,
        num_heads=8,
        n_atoms=16,
        mode="molecule",
        n_padded=64,
    )


def test_default_model_keeps_the_small_test_dims():
    cfg = vb.build_model(_args()).config
    assert cfg.max_num_elements == 20
    assert cfg.pairwise_disp_hidden_size != 512


def test_shipped_model_has_the_fused_embedding_gate_dims():
    cfg = vb.build_shipped_model(_args()).config
    for k, v in vb.SHIPPED_EMBED_DIMS.items():
        got = getattr(cfg, k)
        assert (list(got) if isinstance(got, tuple) else got) == v, k


def _rt(impl: dict, miss=None):
    plan = SimpleNamespace(
        stage_plans={
            "embedding_fwd": SimpleNamespace(
                options={"impl": impl, "fused_embedding_miss": miss}, notes=("fused_embedding: x",)
            )
        }
    )
    return SimpleNamespace(_buckets={"k": SimpleNamespace(plan=plan)})


def test_require_fused_embedding_fused_passes_on_fused_embedding_and_raises_on_the_unfused_route():
    rows = vb.require_fused_embedding_fused(
        _rt({"geom_prep": "native", "fused_embedding": "fused_embedding_fused"})
    )
    assert rows[0]["impl"]["fused_embedding"] == "fused_embedding_fused"
    with pytest.raises(RuntimeError, match="NOT on the fused FUSED_EMBEDDING"):
        vb.require_fused_embedding_fused(
            _rt(
                {"geom_prep": "native", "moments": "native", "readout": "gemm-core-x6"},
                "out_of_gated_range",
            )
        )
    with pytest.raises(RuntimeError, match="NOT on the fused FUSED_EMBEDDING"):
        vb.require_fused_embedding_fused(
            SimpleNamespace(_buckets={})
        )  # no plan yet: never a silent pass
