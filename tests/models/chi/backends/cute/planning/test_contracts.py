# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU tests of ``release.contracts``: ModelSpec validation, plan routing and refusal reasons, errors, I/O keys."""

from __future__ import annotations

import pytest
import torch

from nvalchemi_models.models.chi._backends.cute.planning import (
    ARCH_SM80,
    ARCH_SM90,
    ARCH_SM103A,
    Bundle,
    BundleUnsupported,
    CapacityOverflow,
    Internal,
    ModelSpec,
    PrecisionClass,
    route_plan,
    validate_geom,
)
from nvalchemi_models.models.chi._backends.cute.planning import contracts as C
from nvalchemi_models.models.chi._backends.cute.planning.arena import ArenaLayout
from tests.models.chi._optimized import class_id

DEFAULT, HIGH_PRECISION = PrecisionClass.DEFAULT, PrecisionClass.HIGH_PRECISION


def spec(**kw) -> ModelSpec:
    base = {"hidden": 768, "heads": 24, "head_dim": 32, "layers": 10, "mlp_dim": 3072}
    base.update(kw)
    return ModelSpec(**base)


# ---- ModelSpec ----------------------------------------------------------------------------------------------------


def test_model_spec_defaults_and_frozen():
    s = spec()
    assert s.group_heads == (24,) and s.num_groups == 1 and s.head_outputs == 4
    assert (
        spec(with_stress=True).head_outputs == 10 and spec(head_kind="gradient").head_outputs == 1
    )
    with pytest.raises(AttributeError):
        s.hidden = 1  # type: ignore[misc]
    assert hash(s) == hash(spec())


def test_model_spec_cutoff_groups():
    s = spec(cutoff_caps=(6, 12, 30), group_heads=(12, 8, 4))
    assert s.cutoff_caps == (6.0, 12.0, 30.0) and s.num_groups == 3


@pytest.mark.parametrize(
    "kw",
    [
        {"hidden": 0},
        {"heads": -1},
        {"layers": True},
        {"cutoff_caps": ()},
        {"cutoff_caps": (12, 6)},
        {"cutoff_caps": (6, 6)},
        {"cutoff_caps": (0.0,)},
        {"cutoff_caps": (6, 12), "group_heads": (24,)},
        {"cutoff_caps": (6, 12), "group_heads": (10, 10)},
        {"head_kind": "foo"},
        {"energy_transform": "tanh"},
    ],
)
def test_model_spec_rejects(kw):
    with pytest.raises(ValueError):
        spec(**kw)


def test_shape_table_reason():
    assert spec().shape_table_reason() is None
    assert "128" in spec(hidden=100).shape_table_reason()
    assert "heads" in spec(heads=12, head_dim=64).shape_table_reason()


def test_class_modes():
    assert (DEFAULT.linear_mode, DEFAULT.attention_mode, DEFAULT.head_mode) == (
        "bf16",
        "bf16",
        "six_term",
    )
    assert (
        HIGH_PRECISION.linear_mode,
        HIGH_PRECISION.attention_mode,
        HIGH_PRECISION.head_mode,
    ) == ("three_term", "six_term", "six_term")
    assert PrecisionClass("default") is DEFAULT


# ---- plan routing -------------------------------------------------------------------------------------------------


def kw(**o):
    d = {"rows": 1024, "packs": 1, "samples": 1, "slots": 256}
    d.update(o)
    return d


def test_layer_fwd_native_b300_picks_class_attention():
    p = route_plan(Bundle.LAYER_FWD, spec(), DEFAULT, ARCH_SM103A, **kw())
    assert p.internals == (Internal.GEMM_CORE, Internal.ATTN_FWD, Internal.ROWS) and p.native
    p = route_plan(Bundle.LAYER_FWD, spec(), HIGH_PRECISION, ARCH_SM103A, **kw())
    assert Internal.ATTN_FWD_HIGH_PRECISION in p.internals and Internal.ATTN_FWD not in p.internals
    assert p.attention_terms == 6


def test_layer_bwd_chain_at_the_release_slot_ceiling():
    # the bf16 reach backward kernel takes up to 8192 slots, but the RELEASE envelope stops at 1024 on every arch:
    # plans above it are refused (``slots_above_max``), see ``test_release_envelope_slots_refused``
    p = route_plan(Bundle.LAYER_BWD, spec(), DEFAULT, ARCH_SM103A, **kw(slots=1024))
    stage = {s.internal: s for s in p.stages}
    assert stage[Internal.ATTN_BWD].impl == "native" and p.native
    assert stage[Internal.GEMM_CORE].impl == "native"
    for slots in (2048, 8224):
        with pytest.raises(BundleUnsupported):
            route_plan(Bundle.LAYER_BWD, spec(), DEFAULT, ARCH_SM103A, **kw(slots=slots))
    high_precision = route_plan(
        Bundle.LAYER_BWD, spec(), HIGH_PRECISION, ARCH_SM103A, **kw(slots=1024)
    )
    assert high_precision.native


def test_require_native_turns_reference_into_refusal():
    with pytest.raises(BundleUnsupported) as e:
        route_plan(
            Bundle.LAYER_FWD, spec(), DEFAULT, (12, 0), require_native=True, **kw()
        )  # an arch with no registry row at all (sm_80 / sm_90 have every layer-fwd internal since the ROWS row)
    assert e.value.code == "native" and "sm_120" in e.value.reason
    with pytest.raises(BundleUnsupported) as e:
        route_plan(
            Bundle.LAYER_FWD, spec(hidden=100), DEFAULT, ARCH_SM103A, require_native=True, **kw()
        )
    assert e.value.code == "shape_table"


def test_other_arch_and_no_device_use_reference_with_reason():
    for arch in (
        (12, 0),
        None,
    ):  # sm_80 / sm_90 are fully native for the default layer fwd since the per-op ROWS row
        p = route_plan(Bundle.LAYER_FWD, spec(), DEFAULT, arch, **kw())
        ported: set = set()
        assert (
            all(s.impl == "reference" for s in p.stages if s.internal not in ported)
            and p.skip_reason
        )


def test_shape_table_falls_back_with_reason_not_silently():
    p = route_plan(Bundle.LAYER_FWD, spec(heads=12, head_dim=64), DEFAULT, ARCH_SM103A, **kw())
    assert not p.native and "shape table" in p.skip_reason and "heads=12" in p.skip_reason


@pytest.mark.parametrize("rows", [8, 24, 1000, 131072 + 8])
def test_row_granule_refused(rows):
    with pytest.raises(BundleUnsupported) as e:
        route_plan(Bundle.LAYER_FWD, spec(), DEFAULT, ARCH_SM103A, **kw(rows=rows))
    assert e.value.code in ("rows", "rows_below_min", "rows_above_max")
    if rows == 1000:
        assert e.value.code == "rows"  # in the envelope but not a multiple of 16


ARCHS = [ARCH_SM103A, ARCH_SM90, ARCH_SM80]
BUNDLES = [
    Bundle.LAYER_FWD,
    Bundle.LAYER_BWD,
    Bundle.EMBEDDING_FWD,
    Bundle.EMBEDDING_BWD,
    Bundle.HEAD_FWD,
]


def _slots_for(bundle, slots):
    return {} if bundle is Bundle.HEAD_FWD else {"slots": slots}


@pytest.mark.parametrize("arch", ARCHS)
@pytest.mark.parametrize("bundle", BUNDLES)
@pytest.mark.parametrize("rows", [0, 16, 32, 48])
def test_release_envelope_rows_below_min_refused(arch, bundle, rows):
    """rows < 64 (the padded M = P * N) is a typed refusal on every arch."""
    with pytest.raises(BundleUnsupported) as e:
        route_plan(bundle, spec(), DEFAULT, arch, rows=rows, **_slots_for(bundle, 256))
    assert e.value.code == "rows_below_min" and "64" in e.value.reason


@pytest.mark.parametrize("arch", ARCHS)
@pytest.mark.parametrize("bundle", BUNDLES)
def test_release_envelope_rows_above_max_refused(arch, bundle):
    for rows in (131072 + 16, 131328):
        with pytest.raises(BundleUnsupported) as e:
            route_plan(bundle, spec(), DEFAULT, arch, rows=rows, **_slots_for(bundle, 256))
        assert e.value.code == "rows_above_max" and "131072" in e.value.reason


@pytest.mark.parametrize("arch", ARCHS)
@pytest.mark.parametrize(
    "bundle", [Bundle.LAYER_FWD, Bundle.LAYER_BWD, Bundle.EMBEDDING_FWD, Bundle.EMBEDDING_BWD]
)
@pytest.mark.parametrize("precision", [DEFAULT, HIGH_PRECISION], ids=class_id)
def test_release_envelope_slots_refused(arch, bundle, precision):
    """list slots > 1024 on EVERY arch (sm100 / sm90 / sm80) and both classes; 1024 itself is the edge that stays served."""
    for slots in (1056, 2048, 8192):
        with pytest.raises(BundleUnsupported) as e:
            route_plan(bundle, spec(), precision, arch, rows=1024, slots=slots)
        assert e.value.code == "slots_above_max" and "1024" in e.value.reason
    route_plan(bundle, spec(), precision, arch, rows=1024, slots=1024)


@pytest.mark.parametrize("arch", ARCHS)
@pytest.mark.parametrize("bundle", BUNDLES)
def test_release_envelope_edges_accepted(arch, bundle):
    route_plan(bundle, spec(), DEFAULT, arch, rows=64, **_slots_for(bundle, 1024))
    route_plan(bundle, spec(), DEFAULT, arch, rows=131072, packs=64, **_slots_for(bundle, 1024))


def test_release_envelope_codes_are_stable_and_listed():
    assert C.ENVELOPE_CODES == ("rows_below_min", "rows_above_max", "slots_above_max")
    assert (C.RELEASE_MIN_ROWS, C.MAX_ROWS, C.RELEASE_MAX_SLOTS) == (64, 131072, 1024)


@pytest.mark.parametrize("slots", [None, 0, 16, 33])
def test_slots_refused_for_list_bundles(slots):
    with pytest.raises(BundleUnsupported) as e:
        route_plan(Bundle.LAYER_FWD, spec(), DEFAULT, ARCH_SM103A, **kw(slots=slots))
    assert e.value.code == "slots"


def test_head_takes_no_slots_and_packs_must_divide_rows():
    with pytest.raises(BundleUnsupported):
        route_plan(Bundle.HEAD_FWD, spec(), DEFAULT, ARCH_SM103A, **kw())
    with pytest.raises(BundleUnsupported) as e:
        route_plan(Bundle.HEAD_FWD, spec(), DEFAULT, ARCH_SM103A, rows=1024, packs=3)
    assert e.value.code == "packs"
    with pytest.raises(BundleUnsupported):
        route_plan(Bundle.HEAD_FWD, spec(), DEFAULT, ARCH_SM103A, rows=1024, samples=0)


def test_attention_terms_three_reserved_and_single_term():
    with pytest.raises(BundleUnsupported) as e:
        route_plan(Bundle.LAYER_FWD, spec(), HIGH_PRECISION, ARCH_SM103A, attention_terms=3, **kw())
    assert e.value.code == "attention_terms" and "reserved" in e.value.reason
    with pytest.raises(BundleUnsupported):
        route_plan(Bundle.LAYER_FWD, spec(), DEFAULT, ARCH_SM103A, attention_terms=6, **kw())
    assert route_plan(Bundle.LAYER_FWD, spec(), DEFAULT, ARCH_SM103A, **kw()).attention_terms == 1
    assert (
        route_plan(
            Bundle.LAYER_FWD, spec(), HIGH_PRECISION, ARCH_SM103A, attention_terms=6, **kw()
        ).attention_terms
        == 6
    )


def test_embedding_has_no_fast_path_and_refuses_windows():
    p = route_plan(Bundle.EMBEDDING_FWD, spec(), DEFAULT, ARCH_SM103A, **kw())
    assert (
        p.internals == (Internal.GEOM_PREP, Internal.MOMENTS_FWD, Internal.GEMM_CORE)
        and not p.notes
    )
    p = route_plan(
        Bundle.EMBEDDING_FWD,
        spec(),
        DEFAULT,
        ARCH_SM103A,
        want_saved=True,
        **kw(),
    )
    assert p.internals == (Internal.GEOM_PREP, Internal.MOMENTS_FWD, Internal.GEMM_CORE)


def test_embedding_bwd_chain():
    p = route_plan(
        Bundle.EMBEDDING_BWD,
        spec(),
        HIGH_PRECISION,
        ARCH_SM103A,
        **kw(rows=8192, samples=8, packs=8),
    )
    assert set(p.internals) == {Internal.GEMM_CORE, Internal.MOMENTS_BWD, Internal.COL_SEGSUM}
    assert not p.want_saved


def test_head_routes():
    g = spec(head_kind="gradient")
    p = route_plan(Bundle.HEAD_FWD, g, HIGH_PRECISION, ARCH_SM103A, rows=1024)
    assert p.internals == (
        Internal.GEMM_CORE,
    )  # every size takes the gemm_core / postlayer_mid row
    p = route_plan(
        Bundle.HEAD_FWD,
        g,
        HIGH_PRECISION,
        ARCH_SM103A,
        rows=4096,
        packs=2,
        samples=2,
        want_saved=True,
    )
    assert p.internals == (Internal.GEMM_CORE,) and p.want_saved
    with pytest.raises(BundleUnsupported) as e:
        route_plan(Bundle.HEAD_FWD, spec(), HIGH_PRECISION, ARCH_SM103A, rows=1024, want_saved=True)
    assert e.value.code == "head_kind"


def test_head_is_class_independent():
    a = route_plan(Bundle.HEAD_FWD, spec(), DEFAULT, ARCH_SM103A, rows=4096, packs=2, samples=2)
    b = route_plan(
        Bundle.HEAD_FWD, spec(), HIGH_PRECISION, ARCH_SM103A, rows=4096, packs=2, samples=2
    )
    assert a.internals == b.internals


def test_plan_is_immutable_and_reports_shape():
    p = route_plan(
        Bundle.LAYER_FWD, spec(), DEFAULT, ARCH_SM103A, **kw(rows=1024, packs=4, samples=4)
    )
    assert p.rows_per_pack == 256 and p.max_samples == 4
    with pytest.raises(AttributeError):
        p.max_rows = 1  # type: ignore[misc]
    assert p.workspace == {} and ArenaLayout.from_requests(p.workspace).total_bytes == 0


def test_bundle_arg_type():
    with pytest.raises(TypeError):
        route_plan("layer_fwd", spec(), DEFAULT, ARCH_SM103A, **kw())  # type: ignore[arg-type]


# ---- errors -------------------------------------------------------------------------------------------------------


def test_capacity_overflow_bitmask():
    words = torch.tensor([0b101, -(2**31)], dtype=torch.int32)  # int32 sign bit = bit 63
    assert (
        C.overflow_mask_words(33) == 2
        and C.overflow_mask_words(32) == 1
        and C.overflow_mask_words(1) == 1
    )
    CapacityOverflow.check(torch.zeros(2, dtype=torch.int32), 64)
    CapacityOverflow.check(None, 64)
    with pytest.raises(CapacityOverflow) as e:
        CapacityOverflow.check(words, 64)
    assert e.value.samples == (0, 2, 63)
    # bits past S_max are ignored
    CapacityOverflow.check(torch.tensor([1 << 5], dtype=torch.int32), 4)


def test_memory_budget_is_a_bundle_unsupported():
    assert issubclass(C.MemoryBudgetExceeded, BundleUnsupported)
    assert C.MemoryBudgetExceeded("x").code == "memory_budget"


# ---- geometry dict / stubs ----------------------------------------------------------------------------------------


def test_validate_geom_keys():
    g = {k: torch.zeros(1) for k in C.GEOM_BASE_KEYS}
    validate_geom(g)
    with pytest.raises(KeyError):
        validate_geom({})


def test_rows_stage_is_plain_native_on_hopper_ampere_and_partial_when_an_op_lacks_a_kernel(
    monkeypatch,
):
    """ROWS on sm_90 / sm_80 carries a kernel for every entry (rows_last, input_norm_bwd_rows, the p3 rows): the stage is plain 'native' with no empty-torch-twin 'partial' reason (that reason made the graph-parallel
    step report two served gaps on H/A). A row that DOES lack an entry stays per-op truth: 'native-partial' naming the torch twin."""
    import dataclasses

    for arch in (ARCH_SM80, ARCH_SM90):
        for bundle in (Bundle.LAYER_FWD, Bundle.LAYER_BWD):
            p = route_plan(bundle, spec(), DEFAULT, arch, **kw())
            st = next(s for s in p.stages if s.internal is Internal.ROWS)
            assert st.impl == "native" and st.reason is None
        assert C.partial_ops_reason(Internal.ROWS, arch) is None
        real = C.internal_spec
        monkeypatch.setattr(
            C,
            "internal_spec",
            lambda i, a, _r=real: (
                dataclasses.replace(_r(i, a), native_ops=("run_input_norm_bwd",))
                if i is Internal.ROWS
                else _r(i, a)
            ),
        )
        for bundle in (Bundle.LAYER_FWD, Bundle.LAYER_BWD):
            p = route_plan(bundle, spec(), DEFAULT, arch, **kw())
            st = next(s for s in p.stages if s.internal is Internal.ROWS)
            assert st.impl == "native-partial" and not p.native
            assert "run_residual_norms" in st.reason and "torch twin" in st.reason
        monkeypatch.undo()
    # Blackwell: every row op is native, the stage is plain 'native'
    p = route_plan(Bundle.LAYER_FWD, spec(), DEFAULT, ARCH_SM103A, **kw())
    assert next(s for s in p.stages if s.internal is Internal.ROWS).impl == "native"


@pytest.mark.parametrize("precision", [DEFAULT, HIGH_PRECISION])
@pytest.mark.parametrize("bundle", [Bundle.LAYER_FWD, Bundle.LAYER_BWD])
def test_layer_plan_keeps_exactly_its_own_class_attention(bundle, precision):
    """Every layer plan carries ONE attention internal, of its own precision class (a class-name scheme change once dropped the
    default class's attention stage, and with it the plan's attention refusals)."""
    p = route_plan(bundle, spec(), precision, ARCH_SM103A, **kw())
    attn = [i for i in p.internals if i.value.startswith("attn_")]
    assert len(attn) == 1, (bundle, precision, p.internals)
    assert C._other_class(attn[0], precision) is False
    other = HIGH_PRECISION if precision is DEFAULT else DEFAULT
    assert C._other_class(attn[0], other) is True


def test_default_layer_plan_refuses_slots_above_the_release_envelope():
    """The default class's attention stage enforces the slot ceiling at plan time (the planted control of the class-suffix bug)."""
    with pytest.raises(BundleUnsupported):
        route_plan(Bundle.LAYER_BWD, spec(), DEFAULT, ARCH_SM103A, **kw(slots=2048))
