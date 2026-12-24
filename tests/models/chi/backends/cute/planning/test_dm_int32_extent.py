# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The dm bundles bind the flattened image list as an int32 extent: past 2^31 - 1 elements the release plan refuses the native moments rows (the reference row serves)."""

from __future__ import annotations

import pytest

import nvalchemi_models.models.chi._backends.cute.planning as R
from nvalchemi_models.models.chi._backends.cute.embedding import stage as emb

INT32_MAX = (1 << 31) - 1


def _facts(rows: int, slots: int) -> dict:
    return {
        "device": "cpu",
        "rows": rows,
        "slots": slots,
        "embed_groups": emb.DM_GROUPS,
        "rbf_count": emb.DM_NB,
    }


@pytest.mark.parametrize("rows", [INT32_MAX // (160 * 3) + 1, 5_000_000])
def test_fwd_plan_refuses_past_the_extent(rows):
    why = emb._dm_native_avail(_facts(rows, 160))
    assert why is not None and "2^31" in why


@pytest.mark.parametrize("rows", [INT32_MAX // (1024 * 3) + 1, 5_000_000])
def test_bwd_plan_refuses_past_the_extent_at_any_slots(rows):
    why = emb._dm_bwd_avail(
        _facts(rows, 160)
    )  # the list gradient is (rows, 1024, 3) whatever the plan's slots
    assert why is not None and "2^31" in why


_SPEC = R.ModelSpec(
    hidden=64, heads=8, head_dim=32, layers=2, mlp_dim=512, cutoff_caps=(6.0,), num_elements=128
)
_HIGH_PRECISION = R.PrecisionClass.HIGH_PRECISION


@pytest.mark.parametrize("plan", ["embedding_fwd_plan", "embedding_bwd_plan"])
def test_unchunked_plan_above_the_extent_raises_and_names_layer_chunk_rows(plan):
    rows = (INT32_MAX // (1024 * 3) // 16 + 8) * 16
    with pytest.raises(R.BundleUnsupported, match="layer_chunk_rows") as e:
        getattr(emb, plan)(
            _SPEC,
            _HIGH_PRECISION,
            (10, 3),
            rows=rows,
            slots=1024,
            readout_hidden=512,
            rbf_count=128,
        )
    assert "2^31" in e.value.reason
    # the chunked path (per-chunk rows) is unaffected
    getattr(emb, plan)(
        _SPEC, _HIGH_PRECISION, (10, 3), rows=65536, slots=1024, readout_hidden=512, rbf_count=128
    )


def test_plans_do_not_refuse_inside_the_extent():
    for avail in (emb._dm_native_avail, emb._dm_bwd_avail):
        why = avail(_facts(4096, 160))
        assert (
            why is None or "2^31" not in why
        )  # a device / arch reason may remain on a CPU host, never the extent
