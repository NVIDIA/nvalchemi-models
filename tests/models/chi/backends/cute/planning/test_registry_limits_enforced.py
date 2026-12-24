# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Every hard limit the release registry declares (``registry.InternalSpec`` rows, ``contracts.MAX_ROWS`` / ``MAX_SLOTS`` / ``SUPPORTED_HEADS``, the ``gemm_core`` row predicates) is enforced by the function that decides native vs reference AT EXECUTION, not only by ``contracts.route_plan``: the layer bundle replaces route_plan's stage plans with its own resolution, so a limit only route_plan honoured was declared but never applied."""

from __future__ import annotations

import pytest
import torch

from nvalchemi_models.models.chi._backends.cute import gemm as gc
from nvalchemi_models.models.chi._backends.cute.attention import stage as attn_mod
from nvalchemi_models.models.chi._backends.cute.embedding import fused as FUSED_EMBEDDING
from nvalchemi_models.models.chi._backends.cute.embedding import stage as E
from nvalchemi_models.models.chi._backends.cute.gemm.spec import Precision
from nvalchemi_models.models.chi._backends.cute.geometry import prep as GP
from nvalchemi_models.models.chi._backends.cute.layers.stage import layer_fwd_plan
from nvalchemi_models.models.chi._backends.cute.output_heads.stage import head_fwd_plan
from nvalchemi_models.models.chi._backends.cute.planning import kernel_table as REG
from nvalchemi_models.models.chi._backends.cute.planning.contracts import (
    MAX_ROWS,
    MAX_SLOTS,
    BundleUnsupported,
    ModelSpec,
    PrecisionClass,
    route_plan,
)
from nvalchemi_models.models.chi._backends.cute.planning.kernel_table import (
    ARCH_SM80,
    ARCH_SM90,
    ARCH_SM103A,
    Bundle,
    Internal,
    internal_spec,
)
from tests.models.chi._optimized import class_id

DEFAULT, HIGH_PRECISION = PrecisionClass.DEFAULT, PrecisionClass.HIGH_PRECISION
OVER = "exceeds the kernel limit"  # contracts._stage's wording for a registry-row limit
PORTED = (ARCH_SM90, ARCH_SM80)

# a v3-shaped model inside the kernel shape table (two head groups, DH = 128, H in SUPPORTED_HEADS)
LAYER_SPEC = ModelSpec(
    hidden=256,
    heads=8,
    head_dim=128,
    layers=2,
    mlp_dim=512,
    cutoff_caps=(6.0, 30.0),
    group_heads=(4, 4),
)
EMB_SPEC = ModelSpec(
    hidden=256, heads=8, head_dim=32, layers=2, mlp_dim=512, cutoff_caps=(6.0,), num_elements=128
)
HEAD_SPEC = ModelSpec(
    hidden=768,
    heads=24,
    head_dim=32,
    layers=10,
    mlp_dim=3072,
    head_slots=3,
    num_elements=100,
    num_datasets=5,
)


def _stage_reason(plan, internal: Internal) -> str:
    st = next(s for s in plan.stages if s.internal is internal)
    return st.reason or ""


# ------------------------------------------------------------------------------------------------ attention (select_attention)
@pytest.mark.parametrize("arch", PORTED)
def test_ported_attention_max_slots(arch):
    cap = internal_spec(Internal.ATTN_FWD, arch).max_slots
    impl, why = attn_mod.select_attention(LAYER_SPEC, DEFAULT, arch, rows=256, slots=cap + 32)
    assert not impl.native and any(f"attention limit {cap}" in s for s in why), why
    _, why = attn_mod.select_attention(LAYER_SPEC, DEFAULT, arch, rows=256, slots=cap)
    assert not any("attention limit" in s for s in why), why


@pytest.mark.parametrize("prec", [DEFAULT, HIGH_PRECISION], ids=class_id)
def test_blackwell_attention_max_slots(prec):
    """The Blackwell rows' 8192 (= ``contracts.MAX_SLOTS``): select_attention refuses past it itself (route_plan refuses first in a plan)."""
    internal = Internal.ATTN_FWD if prec is DEFAULT else Internal.ATTN_FWD_HIGH_PRECISION
    cap = internal_spec(internal, ARCH_SM103A).max_slots
    assert cap == MAX_SLOTS == 8192
    impl, why = attn_mod.select_attention(LAYER_SPEC, prec, ARCH_SM103A, rows=256, slots=cap + 32)
    assert not impl.native and any(f"attention limit {cap}" in s for s in why), why
    _, why = attn_mod.select_attention(LAYER_SPEC, prec, ARCH_SM103A, rows=256, slots=cap)
    assert not any("attention limit" in s for s in why), why


# ------------------------------------------------------------------------------------------------ contracts.MAX_SLOTS / MAX_ROWS
def test_contract_max_slots_and_max_rows_are_refused_by_every_bundle_plan():
    """route_plan is the first call of every bundle plan (layer / embedding / head): past the release scope it refuses."""
    with pytest.raises(BundleUnsupported) as e:
        layer_fwd_plan(LAYER_SPEC, DEFAULT, ARCH_SM103A, rows=64, slots=MAX_SLOTS + 32)
    assert e.value.code == "slots_above_max"
    with pytest.raises(BundleUnsupported) as e:
        layer_fwd_plan(LAYER_SPEC, DEFAULT, ARCH_SM103A, rows=MAX_ROWS + 16, slots=96)
    assert e.value.code == "rows_above_max"
    route_plan(
        Bundle.LAYER_FWD, LAYER_SPEC, DEFAULT, ARCH_SM103A, rows=MAX_ROWS, slots=MAX_SLOTS
    )  # at the caps: no refusal


# ------------------------------------------------------------------------------------------------ SUPPORTED_HEADS / D % 128 (FIXED)
_OUT_OF_TABLE = ModelSpec(
    hidden=768,
    heads=12,
    head_dim=128,
    layers=2,
    mlp_dim=512,
    cutoff_caps=(6.0, 30.0),
    group_heads=(6, 6),
)


def test_shape_table_routes_the_layer_attention_to_the_reference():
    impl, why = attn_mod.select_attention(_OUT_OF_TABLE, DEFAULT, ARCH_SM103A, rows=64, slots=96)
    assert not impl.native and any("shape table" in s and "heads=12" in s for s in why), why
    _, why = attn_mod.select_attention(LAYER_SPEC, DEFAULT, ARCH_SM103A, rows=64, slots=96)
    assert not any("shape table" in s for s in why), why


def test_shape_table_routes_every_layer_stage_to_the_reference():
    """layer._resolve replaces route_plan's stages: a model outside the shape table ran native GEMMs / attention there before."""
    p = layer_fwd_plan(_OUT_OF_TABLE, DEFAULT, ARCH_SM103A, rows=64, slots=96)
    assert not p.native
    for st in p.stages:
        assert st.impl == "reference" and "shape table" in (st.reason or ""), st
    assert not any(pl_.native for pl_ in p.runtime.plans.values())
    q = layer_fwd_plan(LAYER_SPEC, DEFAULT, ARCH_SM103A, rows=64, slots=96)
    assert not any("shape table" in (st.reason or "") for st in q.stages), q.stages


# ------------------------------------------------------------------------------------------------ geom_prep / list_images max_slots 2048
@pytest.mark.parametrize("arch", PORTED)
def test_geom_prep_max_slots_in_the_embedding_plan(arch):
    """The embedding runs ``plan.options['impl']``: a route_plan stage on the reference forces the reference row (embedding_fwd_plan)."""
    cap = internal_spec(Internal.GEOM_PREP, arch).max_slots
    assert cap == 2048
    over = E.embedding_fwd_plan(EMB_SPEC, DEFAULT, arch, rows=64, slots=2080)
    assert over.options["impl"][
        "geom_prep"
    ] == "reference" and f"slots=2080 {OVER} {cap}" in _stage_reason(over, Internal.GEOM_PREP)
    at = E.embedding_fwd_plan(
        EMB_SPEC, DEFAULT, arch, rows=64, slots=2048
    )  # the largest list capacity (multiple of 32) <= 2048
    assert OVER not in _stage_reason(at, Internal.GEOM_PREP)


def _as_device_of(monkeypatch, module, arch):
    monkeypatch.setattr(
        module, "native_ok", lambda internal, device: REG.kernel_usable(internal, arch)
    )
    monkeypatch.setattr(module, "device_arch", lambda device=None: arch)


@pytest.mark.parametrize("arch", PORTED)
def test_geom_prep_native_reason_max_slots(monkeypatch, arch):
    _as_device_of(monkeypatch, GP, arch)
    dev = torch.device("cuda")
    why = GP.native_reason(dev, rows=64, packs=1, samples=1, slots=2080)
    assert why is not None and "limit 2048" in why
    why = GP.native_reason(dev, rows=64, packs=1, samples=1, slots=2048)
    assert why is None or "limit 2048" not in why


@pytest.mark.parametrize("arch", PORTED)
def test_list_call_rows_max_slots(monkeypatch, arch):
    from nvalchemi_models.models.chi._backends.cute.periodic_dense import step as PDS
    from nvalchemi_models.models.chi._backends.cute.planning import kernel_table as K

    monkeypatch.setattr(K, "native_ok", lambda internal, device: REG.kernel_usable(internal, arch))
    monkeypatch.setattr(REG, "device_arch", lambda device=None: arch)
    per_call, why = PDS.list_call_rows(torch.device("cuda"), 2080)
    assert per_call is None and why is not None and "limit 2048" in why
    _, why = PDS.list_call_rows(torch.device("cuda"), 2048)
    assert why is None


def test_geom_prep_max_samples(monkeypatch):
    """``max_samples`` 2^20 (every native row; cell_geometry's global table): route_plan's stage and native_reason's ``_S_MAX``."""
    cap = internal_spec(Internal.GEOM_PREP, ARCH_SM103A).max_samples
    assert cap == 1 << 20
    _as_device_of(monkeypatch, GP, ARCH_SM103A)
    dev = torch.device("cuda")
    why = GP.native_reason(dev, rows=64, packs=1, samples=cap + 1, slots=96)
    assert why is not None and f"samples={cap + 1}" in why
    why = GP.native_reason(dev, rows=64, packs=1, samples=cap, slots=96)
    assert why is None or "samples=" not in why


# ------------------------------------------------------------------------------------------------ moments max_slots 1024
@pytest.mark.parametrize("arch", [ARCH_SM103A, ARCH_SM90])
def test_moments_fwd_max_slots(arch):
    cap = internal_spec(Internal.MOMENTS_FWD, arch).max_slots
    assert cap == 1024
    over = E.embedding_fwd_plan(
        EMB_SPEC, DEFAULT, arch, rows=64, slots=cap + 32, fused_embedding=False
    )
    assert over.options["impl"]["moments"] == "reference"
    assert f"slots={cap + 32} {OVER} {cap}" in _stage_reason(over, Internal.MOMENTS_FWD)
    at = E.embedding_fwd_plan(EMB_SPEC, DEFAULT, arch, rows=64, slots=cap, fused_embedding=False)
    assert OVER not in _stage_reason(at, Internal.MOMENTS_FWD)


@pytest.mark.parametrize("arch", [ARCH_SM103A, ARCH_SM80])
def test_moments_bwd_max_slots(arch):
    cap = internal_spec(Internal.MOMENTS_BWD, arch).max_slots
    assert cap == 1024
    over = E.embedding_bwd_plan(
        EMB_SPEC, DEFAULT, arch, rows=64, slots=cap + 32, fused_embedding=False
    )
    assert over.options["impl"]["moments_bwd"] == "reference"
    assert f"slots={cap + 32} {OVER} {cap}" in _stage_reason(over, Internal.MOMENTS_BWD)
    at = E.embedding_bwd_plan(EMB_SPEC, DEFAULT, arch, rows=64, slots=cap, fused_embedding=False)
    assert OVER not in _stage_reason(at, Internal.MOMENTS_BWD)


# ------------------------------------------------------------------------------------------------ FUSED_EMBEDDING rows (Blackwell's)
def _fused_embedding_facts(**over):
    base = {
        "fused_embedding": True, "device": "cuda", "embed_groups": 2, "rbf_count": 128, "readout_hidden": 512, "d": 2048, "rows": 2048,
        "n": 1024, "packs": 2, "slots": 256, "samples": 8, "dense_cutoff": 30.0,
        "spec": ModelSpec(hidden=2048, heads=24, head_dim=128, layers=4, mlp_dim=8192, cutoff_caps=(6.0, 30.0),
                          group_heads=(12, 12), num_elements=128),
    }  # fmt: skip
    base.update(over)
    return base


@pytest.mark.parametrize(
    ("internal", "arch"),
    [
        (Internal.FUSED_EMBEDDING_EMBED_FWD, ARCH_SM90),
        (Internal.FUSED_EMBEDDING_EMBED_FWD, ARCH_SM80),
        (Internal.FUSED_EMBEDDING_EMBED_BWD, ARCH_SM80),
    ],
)
def test_fused_embedding_ported_rows_are_blackwells(monkeypatch, internal, arch):
    """The H / A FUSED_EMBEDDING rows carry Blackwell's limits (no row / pack cap of their own); ``fused._reason`` admits the largest packs."""
    row, bw = internal_spec(internal, arch), internal_spec(internal, ARCH_SM103A)
    assert (row.max_rows, row.max_pack_rows) == (bw.max_rows, bw.max_pack_rows) == (None, None)
    _as_device_of(monkeypatch, FUSED_EMBEDDING, arch)
    fn = (
        FUSED_EMBEDDING.fwd_available
        if internal is Internal.FUSED_EMBEDDING_EMBED_FWD
        else FUSED_EMBEDDING.bwd_available
    )
    for rows, n, packs in ((131072, 65536, 2), (131072, 131072, 1), (262144, 65536, 4)):
        why = fn(_fused_embedding_facts(rows=rows, n=n, packs=packs))
        assert why is None or OVER not in why, (rows, n, packs, why)


# ------------------------------------------------------------------------------------------------ postlayer_mid (the head)
@pytest.mark.parametrize("arch", PORTED)
def test_postlayer_mid_ported_rows_are_blackwells(arch):
    """head._plan applies the ``postlayer_mid`` row through ``contracts._stage``; H / A carry Blackwell's 131072 rows and no pack cap."""
    row = internal_spec(Internal.POSTLAYER_MID, arch)
    bw = internal_spec(Internal.POSTLAYER_MID, ARCH_SM103A)
    assert (row.max_rows, row.max_pack_rows) == (bw.max_rows, bw.max_pack_rows) == (131072, None)
    p = head_fwd_plan(HEAD_SPEC, DEFAULT, arch, rows=131072 + 64, packs=4)
    assert (
        p.route == "reference"
        and f"rows={131072 + 64} outside the head kernel scope" in p.stages[0].reason
    )
    for rows, packs in ((131072, 1), (131072, 2), (65536, 1)):
        p = head_fwd_plan(HEAD_SPEC, DEFAULT, arch, rows=rows, packs=packs)
        assert OVER not in (p.stages[0].reason or ""), (rows, packs)


def test_postlayer_mid_blackwell_max_rows():
    """The Blackwell row's 131072 (the head contract): past it the head plan keeps the real rows and routes to the reference."""
    assert internal_spec(Internal.POSTLAYER_MID, ARCH_SM103A).max_rows == 131072
    p = head_fwd_plan(HEAD_SPEC, DEFAULT, ARCH_SM103A, rows=131072 + 16)
    assert p.route == "reference" and "outside the head kernel scope" in p.stages[0].reason
    p = head_fwd_plan(HEAD_SPEC, DEFAULT, ARCH_SM103A, rows=131072)
    assert "outside the head kernel scope" not in (p.stages[0].reason or "") and OVER not in (
        p.stages[0].reason or ""
    )


# ------------------------------------------------------------------------------------------------ gemm_core row predicates
def test_gemm_ported_max_rows_in_gc_plan():
    """``GemmImpl.max_rows_default`` (sm_90 / sm_80 ports: Blackwell's 131072) is applied by ``gc.plan`` (layer._resolve's call)."""
    spec = gc.instances.mlp_gate_up(Precision.BF16, 256, 512)
    p = gc.plan(spec, 131072 + 16, None, None, arch=ARCH_SM90)
    assert any(
        "kernel-small-m-fwd-sm90: rows=131088 above the gated limit 131072" in n for n in p.notes
    ), p.notes
    assert not p.native or p.name != "kernel-small-m-fwd-sm90"
    p = gc.plan(spec, 131072, None, None, arch=ARCH_SM90)
    assert not any("above the gated limit" in n for n in p.notes), p.notes


def _impl(instance: str, name: str):
    return next(i for i in gc.impls_for(instance) if i.name == name)


def test_gemm_windows_and_min_rows():
    """``GemmImpl.windows`` (the high_precision mlp_down_backward large-M rows) and ``min_rows`` (the high_precision three_term row's 64-row floor): the predicate ``gc.plan`` calls."""
    b7 = gc.instances.mlp_down_backward(Precision.THREE_TERM, 256, 512)
    lm = _impl("mlp_down_backward", "kernel-large-m-high_precision-sm90")
    lo, hi = lm.windows["mlp_down_backward"]
    assert "outside the measured-win window" in lm.reason(b7, lo - 16, ARCH_SM90, None)
    assert "outside the measured-win window" not in (lm.reason(b7, lo, ARCH_SM90, None) or "")
    high_precision = _impl("mlp_down_backward", "kernel-three_term-high_precision")
    assert "below the 64-row floor" in high_precision.reason(
        b7, high_precision.min_rows - 16, ARCH_SM103A, None
    )
    assert "row floor" not in (
        high_precision.reason(b7, high_precision.min_rows, ARCH_SM103A, None) or ""
    )


@pytest.mark.parametrize("arch", PORTED)
def test_gemm_core_ported_row_serves_every_bundle(arch):
    """The ported gemm_core rows serve all five bundles: the layer ones (small-M families) and the embedding / head ones (the x6 family,
    ``gemm_core_head_embed_x6``: kernel/sm90 + kernel/sm80), so route_plan's stage is native for each."""
    from nvalchemi_models.models.chi._backends.cute.planning.contracts import _stage

    assert internal_spec(Internal.GEMM_CORE, arch).bundles == (
        Bundle.LAYER_FWD,
        Bundle.LAYER_BWD,
        Bundle.EMBEDDING_FWD,
        Bundle.EMBEDDING_BWD,
        Bundle.HEAD_FWD,
    )
    for bundle in (Bundle.LAYER_FWD, Bundle.EMBEDDING_FWD, Bundle.EMBEDDING_BWD, Bundle.HEAD_FWD):
        assert _stage(Internal.GEMM_CORE, arch, {}, bundle).impl == "native", bundle
