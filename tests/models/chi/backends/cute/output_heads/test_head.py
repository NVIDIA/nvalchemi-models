# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``head_fwd`` (unit seed only; ``head_bwd`` and the torch chain were deleted): table helper, torch reference vs the MODEL's head group, routing (small / kernel_mid / reference), P >= 1 batching, padding."""

from __future__ import annotations

import math

import pytest
import torch

from nvalchemi_models.models.chi._backends.cute.output_heads.stage import head_outputs_alloc
from nvalchemi_models.models.chi._backends.cute.output_heads.torch_stages import head_fwd_reference
from nvalchemi_models.models.chi._backends.cute.output_heads.weights import (
    HEAD_TABLE_KEYS,
    head_tables_from_state_dict,
    prepare_head_weights,
)
from nvalchemi_models.models.chi._backends.cute.planning import (
    ARCH_SM80,
    ARCH_SM90,
    ARCH_SM103A,
    BundleUnsupported,
    HeadFwdInputs,
    MemoryBudgetExceeded,
    ModelSpec,
    PrecisionClass,
    head_fwd_plan,
    head_fwd_run,
)
from tests.models.chi.backends.cute.output_heads.head_fixture import (
    EPS,
    NAMES,
    K,
    build,
    oracle_predict,
    oracle_seed,
)

DEFAULT = PrecisionClass.DEFAULT


def rel(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a - b).abs().max() / (b.abs().max() + 1e-12))


def pack(c, down_mult=None):
    t = head_tables_from_state_dict(
        c.state_dict, c.spec, c.slots, NAMES, group="g", eps=EPS, head_down_mult=down_mult
    )
    return t, prepare_head_weights(t, c.spec)


CASES = [
    ("direct", "linear", "arcsinh_norm", "arcsinh", True),
    ("direct", "arcsinh_atom", "arcsinh", "linear", True),
    ("direct", "linear", "linear", "linear", False),
    ("direct", "arcsinh_atom", "arcsinh_norm", "linear", False),
    ("gradient", "linear", "linear", "linear", False),
    ("gradient", "arcsinh_atom", "linear", "linear", False),
]


# ---- the table helper --------------------------------------------------------------------------------------------------


def test_tables_keys_and_shapes():
    c = build("direct", "arcsinh_atom", "arcsinh_norm", "arcsinh", True)
    t, w = pack(c)
    assert set(t) == set(HEAD_TABLE_KEYS)
    assert t["dataset_to_slot"].tolist() == [0, 1, 2, 0] and w.slot_of == (0, 1, 2, 0)
    assert (t["e_transform"], t["f_transform"], t["s_transform"]) == (
        "arcsinh_atom",
        "arcsinh_norm",
        "arcsinh",
    )
    assert w.e_refs_small.shape == (K, 4, 110) and w.refs_base.flatten().tolist() == [
        0,
        4 * 10,
        8 * 10,
    ]
    assert w.hidden == 24 and w.inter == 48 and w.out == 10


def test_tables_down_scale_and_identity_branches():
    c = build("gradient", "linear")
    t = head_tables_from_state_dict(
        c.state_dict,
        c.spec,
        c.slots,
        NAMES,
        group="g",
        head_down_mult=2.0,
        head_down_mult_ref_fan_in=4096,
    )
    assert t["down_scale"] == pytest.approx(2.0 * 4096 / 48)
    assert (
        (t["f_mean"] == 0).all() and (t["f_std"] == 1).all() and t["f_transform"] == "linear"
    )  # no forces branch


def test_tables_errors():
    c = build("direct")
    with pytest.raises(KeyError):
        head_tables_from_state_dict({}, c.spec, c.slots, NAMES, group="g")
    bad = [dict(s) for s in c.slots]
    bad[1] = {**bad[1], "datasets": ["a"]}  # a claimed twice
    with pytest.raises(ValueError, match="claimed"):
        head_tables_from_state_dict(c.state_dict, c.spec, bad, NAMES, group="g")
    with pytest.raises(ValueError, match="slot specs"):
        head_tables_from_state_dict(c.state_dict, c.spec, c.slots[:2], NAMES, group="g")
    odd = [
        dict(s, energy_normalizer={"transform": "arcsinh", "dataset_stats": {}}) for s in c.slots
    ]
    with pytest.raises(ValueError, match="contract"):
        head_tables_from_state_dict(c.state_dict, c.spec, odd, NAMES, group="g")
    t, _ = pack(c)
    t["w_gate"] = t["w_gate"][:, :, :-1]
    with pytest.raises(ValueError):
        prepare_head_weights(t, c.spec)


def test_ownership_falls_back_to_stats():
    c = build("direct")
    slots = [
        {
            "energy_normalizer": {
                "transform": "linear",
                "dataset_stats": {n: {} for n in s["datasets"]},
            }
        }
        for s in c.slots
    ]
    t = head_tables_from_state_dict(c.state_dict, c.spec, slots, NAMES, group="g")
    assert t["dataset_to_slot"].tolist() == [0, 1, 2, 0]


# ---- reference vs the model ----------------------------------------------------------------------------------------------


@pytest.mark.parametrize("kind,e_tr,f_tr,s_tr,stress", CASES)
@pytest.mark.parametrize("down_mult", [None, 0.7])
def test_reference_matches_model(kind, e_tr, f_tr, s_tr, stress, down_mult):
    c = build(kind, e_tr, f_tr, s_tr, stress, down_mult=down_mult)
    t, w = pack(c)
    t["down_scale"] = 1.0 if down_mult is None else down_mult
    w = prepare_head_weights(t, c.spec)
    o = head_fwd_reference(c.spec, w, c.inputs, want_saved=kind == "gradient")
    e, f, s = oracle_predict(c)
    assert rel(o.energy[:3], e.t()[:3]) < 2e-6
    assert (o.energy[3] == 0).all()  # the empty sample slot
    if kind == "direct":
        real = (c.batch.sample_id >= 0).reshape(-1)
        f_ref = f.reshape(16, K, 3)[real]
        # The forces undo is sinh (arcsinh / arcsinh_norm): a relative error eps * |y| in the fp32 normalised output y becomes ~ eps * |y| * coth|y|
        # ~ eps * |y| in the force, and this fixture's outputs reach |y| ~ 20-40 (forces 1e8..1e16). Both fp32 sides sit that far from the fp64
        # oracle (measured: reference 1.4e-7..6.4e-6, model 2.2e-6..5.1e-6 relative), so the bound grows with the transform: 8 eps32 |y|max
        # (|y|max <= asinh(max|F| / min std), min std 0.5), never below the linear 2e-6.
        tol = (
            2e-6
            if f_tr == "linear"
            else max(2e-6, 8 * 6e-8 * math.asinh(float(f_ref.abs().max()) / 0.5))
        )
        assert rel(o.forces[0][real], f_ref) < tol
        assert (o.forces[0][~real] == 0).all()  # padding rows are exact zeros
        if stress:
            assert rel(o.stress[:, :3], s[:, :3]) < 2e-5
            assert (o.stress[:, 3] == 0).all()
    else:
        g = oracle_seed(c)
        assert g.abs().sum() > 1
        assert rel(o.d_energy_d_h, g) < 2e-5
        assert (o.d_energy_d_h[7] == 0).all()  # padding row


def test_padding_garbage_nan_does_not_leak():
    c = build("direct", "arcsinh_atom", "linear", "linear", True)
    _, w = pack(c)
    base = head_fwd_reference(c.spec, w, c.inputs)
    x = c.x.clone()
    x[7] = float("nan")
    nan = head_fwd_reference(
        c.spec,
        w,
        HeadFwdInputs(x, c.inputs.sample_id, c.inputs.atomic_numbers, c.inputs.dataset_id),
    )
    assert torch.equal(nan.energy, base.energy) and torch.equal(nan.forces, base.forces)
    assert torch.equal(nan.stress, base.stress)


def test_gradient_padding_nan_and_out_of_range_ids():
    c = build("gradient", "arcsinh_atom")
    _, w = pack(c)
    base = head_fwd_reference(c.spec, w, c.inputs, want_saved=True)
    x = c.x.clone()
    x[7] = float("nan")
    sid = c.inputs.sample_id.clone()
    sid[0, 7] = 9  # an id >= S is padding too
    o = head_fwd_reference(
        c.spec,
        w,
        HeadFwdInputs(x, sid, c.inputs.atomic_numbers, c.inputs.dataset_id),
        want_saved=True,
    )
    assert torch.equal(o.energy, base.energy) and torch.equal(o.d_energy_d_h, base.d_energy_d_h)


def test_batched_equals_stacked_singles():
    """P >= 1: a packed batch == its samples run alone (energy per sample; forces / seed per row)."""
    c = build("gradient", "arcsinh_atom")
    _, w = pack(c)
    full = head_fwd_reference(c.spec, w, c.inputs, want_saved=True)
    sid, z = c.inputs.sample_id.reshape(-1), c.inputs.atomic_numbers.reshape(-1)
    for s in (0, 1, 2):
        rows = (sid == s).nonzero().flatten()
        n = 16
        xs = torch.zeros(n, 24)
        xs[: len(rows)] = c.x[rows]
        ss = torch.full((1, n), -1)
        ss[0, : len(rows)] = 0
        zs = torch.ones((1, n), dtype=torch.long)
        zs[0, : len(rows)] = z[rows]
        one = head_fwd_reference(
            c.spec, w, HeadFwdInputs(xs, ss, zs, c.inputs.dataset_id[s : s + 1]), want_saved=True
        )
        assert rel(one.energy[0], full.energy[s]) < 1e-12
        assert rel(one.d_energy_d_h[: len(rows)], full.d_energy_d_h[rows]) < 1e-6


# ---- routing -------------------------------------------------------------------------------------------------------------


def spec(**kw):
    base = {
        "hidden": 768,
        "heads": 24,
        "head_dim": 32,
        "layers": 10,
        "mlp_dim": 3072,
        "head_slots": 3,
        "num_elements": 100,
        "num_datasets": 5,
    }
    base.update(kw)
    return ModelSpec(**base)


def test_route_small_mid_reference():
    p = head_fwd_plan(spec(), DEFAULT, ARCH_SM103A, rows=512)  # postlayer_mid serves every size
    assert (
        (p.route, p.native, p.inter) == ("kernel_mid", True, 1536)
        and "kernel_ws" in p.workspace
        and "z64" not in p.workspace
    )
    p = head_fwd_plan(spec(), DEFAULT, ARCH_SM103A, rows=4096)
    assert (
        p.route == "kernel_mid"
        and p.native
        and "kernel_ws" in p.workspace
        and any("output_heads" in n for n in p.notes)
    )
    assert p.workspace["kernel_ws"] == 4096 * (8 * 768 + 8 * 1536 + 256 * 3 + 512)
    # no torch chain on the native path: a shape the kernels do not serve runs the reference, with the reason
    p = head_fwd_plan(spec(), DEFAULT, ARCH_SM103A, rows=4096, mid_kernel=False)
    assert (
        p.route == "reference"
        and not p.native
        and p.workspace == {}
        and "mid_kernel=False" in p.skip_reason
    )
    p = head_fwd_plan(spec(), DEFAULT, ARCH_SM103A, rows=512, packs=4, samples=4)
    assert p.route == "kernel_mid"
    p = head_fwd_plan(
        spec(head_slots=9), DEFAULT, ARCH_SM103A, rows=4096
    )  # K > 8: out of the kernels' scope
    assert p.route == "reference" and "slots" in p.skip_reason
    with pytest.raises(BundleUnsupported) as e:
        head_fwd_plan(spec(head_slots=9), DEFAULT, ARCH_SM103A, rows=4096, require_native=True)
    assert e.value.code == "native"
    p = head_fwd_plan(
        spec(), DEFAULT, ARCH_SM80, rows=512
    )  # sm_80: the ported head row (mid systems)
    assert p.route == "kernel_mid" and p.native
    p = head_fwd_plan(spec(), DEFAULT, None, rows=512)  # no device: the reference
    assert p.route == "reference" and p.workspace == {} and p.skip_reason


def test_route_hopper_mid_scope():
    """sm_90: the ported head serves mid systems (rows <= 131072, Blackwell's row limit, no pack cap); anything larger runs the reference with the registry's reason."""
    p = head_fwd_plan(spec(), DEFAULT, ARCH_SM90, rows=512)
    assert p.route == "kernel_mid" and p.native and "kernel_ws" in p.workspace
    assert (
        head_fwd_plan(spec(), DEFAULT, ARCH_SM90, rows=2048, packs=2, samples=2).route
        == "kernel_mid"
    )
    assert (
        head_fwd_plan(spec(), DEFAULT, ARCH_SM90, rows=16384, packs=2, samples=2).route
        == "kernel_mid"
    )  # item 5: P2 x N8192
    assert (
        head_fwd_plan(spec(), DEFAULT, ARCH_SM90, rows=131072).route == "kernel_mid"
    )  # one pack of 131072 rows
    p = head_fwd_plan(spec(), DEFAULT, ARCH_SM90, rows=131072 + 64, packs=4, samples=4)
    assert p.route == "reference" and "rows=131136" in p.skip_reason
    with pytest.raises(BundleUnsupported):
        head_fwd_plan(
            spec(), DEFAULT, ARCH_SM90, rows=131072 + 64, packs=4, samples=4, require_native=True
        )


def test_route_small_scope_falls_back_with_reason():
    for kw, why in (
        ({"num_elements": 120}, "table"),
        ({"hidden": 128, "heads": 8, "head_dim": 16}, "hidden"),
    ):
        p = head_fwd_plan(spec(**kw), DEFAULT, ARCH_SM103A, rows=512)
        assert p.route == "reference" and why in p.skip_reason, (kw, p.skip_reason)
    p = head_fwd_plan(spec(head_slots=9), DEFAULT, ARCH_SM103A, rows=512)  # K > 8
    assert p.route == "reference" and "slots" in p.skip_reason
    p = head_fwd_plan(spec(), DEFAULT, ARCH_SM103A, rows=512, head_intermediate=1000)
    assert p.route == "reference" and "intermediate" in p.skip_reason
    # D not a multiple of 8 for the six_term GEMM: reference with the reason (D % 128 already routes the shape table there)
    p = head_fwd_plan(spec(hidden=100, heads=2, head_dim=50), DEFAULT, ARCH_SM103A, rows=512)
    assert p.route == "reference" and "128" in p.skip_reason
    with pytest.raises(BundleUnsupported) as e:
        head_fwd_plan(
            spec(),
            DEFAULT,
            ARCH_SM103A,
            rows=4096,
            packs=1,
            samples=1,
            require_native=True,
            head_intermediate=1001,
        )
    assert e.value.code == "native"


def test_route_gradient_runs_the_mid_kernel():
    g = spec(head_kind="gradient")
    p = head_fwd_plan(
        g, DEFAULT, ARCH_SM103A, rows=512, want_saved=True
    )  # the kernel derives the owning slot per row
    assert p.route == "kernel_mid" and p.seed
    p = head_fwd_plan(g, DEFAULT, ARCH_SM103A, rows=512)  # energy only: no seed
    assert not p.seed and p.route == "kernel_mid"
    out = head_outputs_alloc(
        head_fwd_plan(g, DEFAULT, ARCH_SM103A, rows=512, want_saved=True), "cpu"
    )
    assert (
        out.d_energy_d_h is not None
    )  # the unit seed, fused into the forward; no saved state exists


def test_route_refusals():
    with pytest.raises(BundleUnsupported) as e:
        head_fwd_plan(
            spec(), DEFAULT, ARCH_SM103A, rows=512, want_saved=True
        )  # direct head: no seed
    assert e.value.code == "head_kind"
    with pytest.raises(BundleUnsupported) as e:
        head_fwd_plan(spec(energy_transform="arcsinh"), DEFAULT, ARCH_SM103A, rows=512)
    assert e.value.code == "energy_transform"
    for rows in (
        8,
        16,
        32,
        100,
        262144,
    ):  # outside the kernel scope (rows % 16 == 0 in [48, 131072]): the torch reference serves them, require_native refuses
        p = head_fwd_plan(spec(), DEFAULT, ARCH_SM103A, rows=rows)
        assert p.route == "reference" and p.max_rows == rows
        with pytest.raises(BundleUnsupported) as e:
            head_fwd_plan(spec(), DEFAULT, ARCH_SM103A, rows=rows, require_native=True)
        assert e.value.code == "rows"
    with pytest.raises(MemoryBudgetExceeded):
        head_fwd_plan(
            spec(), DEFAULT, ARCH_SM103A, rows=131072, packs=64, workspace_budget_bytes=1 << 20
        )


def test_the_numerics_class_is_a_noop_for_the_head():
    a = head_fwd_plan(spec(), PrecisionClass.DEFAULT, ARCH_SM103A, rows=4096)
    b = head_fwd_plan(spec(), PrecisionClass.HIGH_PRECISION, ARCH_SM103A, rows=4096)
    assert a.workspace == b.workspace and a.route == b.route


# ---- the reference route's run entry ---------------------------------------------------------------------------------------


@pytest.fixture
def torch_gemms(monkeypatch):
    monkeypatch.setattr(
        ModelSpec, "shape_table_reason", lambda self: None
    )  # the tiny test model is off the kernel table


def test_head_fwd_run_reference_route_and_checks(torch_gemms):
    c = build("direct", "linear", "linear", "linear", False)
    _, w = pack(c)
    plan = head_fwd_plan(c.spec, DEFAULT, None, rows=16, packs=2, samples=4, head_intermediate=48)
    assert plan.route == "reference"
    outs = head_outputs_alloc(plan, "cpu")
    head_fwd_run(plan, c.inputs, outs, w, None)
    assert torch.equal(outs.energy, head_fwd_reference(c.spec, w, c.inputs).energy)
    with pytest.raises(ValueError, match="x_last"):
        head_fwd_run(
            plan,
            HeadFwdInputs(
                c.x[:8], c.inputs.sample_id, c.inputs.atomic_numbers, c.inputs.dataset_id
            ),
            outs,
            w,
            None,
        )
