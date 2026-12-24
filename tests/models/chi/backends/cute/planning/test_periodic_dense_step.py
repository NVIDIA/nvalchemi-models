# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``periodic_dense_step`` on CPU (reference routes, tiny model): the step machinery of ``PeriodicDenseStep`` (``ExternalGeometryStep``) run over the
square geometry of ``periodic_dense.build_home_geometry`` equals the ``OptimizedPipeline`` step on the same system (direct heads, padded rows), its
``grad_save='recompute'`` gradient step equals the ``full`` one, and the step's helpers (stress pooling, the list cutoff, the save-mode memo, the
column bound, the wide-group FUSED_EMBEDDING options, the wrap, the option checks)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

import nvalchemi_models.models.chi._backends.cute.planning as R
from nvalchemi_models.models.chi._backends.cute.layers.stage import (
    SaveNeeds,
    layer_save_needs,
    resolve_save,
)
from nvalchemi_models.models.chi._backends.cute.periodic_dense import step as S
from nvalchemi_models.models.chi._backends.cute.planning.contracts import BundleUnsupported
from nvalchemi_models.models.chi._geometry.tiles.boxes import morton_perm
from tests.models.chi.backends.cute.planning.test_pipeline import DSPEC, SPEC, _pipe, _weights

N, A = 1024, 2.2
GIB = 2**30


def _system():
    """A 16 x 8 x 8 rattled simple-cubic crystal of ``N`` atoms (spacing ``A``), Morton-sorted."""
    g = torch.Generator().manual_seed(0)
    ix = torch.stack(
        torch.meshgrid(torch.arange(16), torch.arange(8), torch.arange(8), indexing="ij"), -1
    ).reshape(-1, 3)
    pos = (ix.float() + 0.5) * A + 0.2 * (torch.rand(N, 3, generator=g) - 0.5)
    pos = pos[morton_perm(pos, 2.0)].contiguous()
    cell = torch.diag(torch.tensor([16 * A, 8 * A, 8 * A]))
    z = torch.randint(1, 8, (N,), generator=g)
    return pos, cell, z


def _pipeline(spec=DSPEC):
    """The tiny test pipeline of ``spec`` on a crystal (the dense head group and the dense embedding group off)."""
    _, w = _weights(spec)
    emb = dict(w.embedding)
    hm = emb["dataset_head_mask"].clone()
    hm[:, spec.group_heads[0] :] = 0
    emb["dataset_head_mask"] = hm
    gm = emb["dataset_embed_group_mask"].clone()
    gm[..., 1:] = 0
    emb["dataset_embed_group_mask"] = gm
    return _pipe(spec, R.PipelineWeights(emb, w.layers, w.head))


class _Step(S.ExternalGeometryStep):
    def _long_range_shortcut(self, pbc):
        return False  # the wide group is masked off in these pipelines


def _prepared(step, pos, cell, pbc, z, sid):
    """The prepared call of ``step`` over the square reference geometry (``periodic_dense.build_home_geometry``, torch builders)."""
    from nvalchemi_models.models.chi._backends.cute.periodic_dense.route import build_home_geometry

    pipe = step.pipe
    n = int(pos.shape[0])
    hm = pipe.embedding_w["dataset_head_mask"][0].reshape(1, -1).expand(n, -1).float()
    geo = build_home_geometry(
        pos, cell, pbc, sid, hm, list_cutoff=S.list_cutoff_eff(pipe), dense_cutoff=float(pipe.spec.cutoff_caps[-1]), slots=step.slots,
        native=False, live_capacity=False,
    )  # fmt: skip
    step._check_lists(geo)
    return SimpleNamespace(geo=geo, nr=n, owned_pos=pos, owned_z=z.long(), owned_sid=sid)


def test_direct_step_matches_the_pipeline_with_padded_rows():
    """The direct step over the square geometry equals the single-rank pipeline on the same padded input (``sid = -1`` rows: no neighbours, no
    energy, zero forces); the head's stress too. ``exact`` (the reference attention's bf16 operand rounding off, on both sides)."""
    from nvalchemi_models.models.chi._layers.attention import list_attention as lar

    npad = 24
    was = lar._ROUND_BF16
    lar.set_operand_rounding(False)
    try:
        pipe = _pipeline()
        pos, cell, z = _system()
        sid64 = torch.zeros(1, N, dtype=torch.int64)
        sid64[0, N - npad :] = -1
        inp = R.EmbeddingFwdInputs(
            pos=pos[None], cell=cell[None], pbc=torch.ones(1, 3, dtype=torch.bool), atomic_numbers=z[None], sample_id=sid64,
            dataset_id=torch.zeros(1, dtype=torch.int64), charge=torch.zeros(1), spin=torch.ones(1),
        )  # fmt: skip
        ref = pipe.run(inp, pipe.plan(N, 1, 1, 128, False, dense_dead=True))
        e_ref, f_ref = ref.energy.clone(), ref.forces[0].clone()
        step = _Step(pipe, slots=128)
        pbc = torch.ones(3, dtype=torch.bool)
        P = _prepared(step, pos, cell, pbc, z, sid64[0].to(torch.int32))
        out = step._forward(P, cell, pbc, torch.zeros(1, dtype=torch.int64), None, None)
    finally:
        lar.set_operand_rounding(was)
    assert float((out.energy - e_ref).abs().max() / e_ref.abs().max()) < 1e-5
    assert float((out.forces - f_ref).abs().max() / f_ref.abs().max()) < 1e-4
    assert float(out.forces[N - npad :].abs().max()) == 0.0
    assert out.stress is not None and out.stress.shape == ref.stress.shape
    assert (
        float((out.stress - ref.stress).abs().max() / ref.stress.abs().max().clamp_min(1e-12))
        < 1e-4
    )


@pytest.mark.parametrize("save,full_layers", [("recompute", 0), ("recompute", 1)])
def test_recompute_gradient_step_matches_the_full_saved_sets(save, full_layers):
    """``grad_save='recompute'`` (each layer's input only; the backward re-runs the layer forward; ``grad_full_layers`` keeps the last k layers' full
    sets) equals the ``full`` gradient step."""
    pipe = _pipeline(SPEC)
    pos, cell, z = _system()
    pbc = torch.ones(3, dtype=torch.bool)
    sid = torch.zeros(N, dtype=torch.int32)

    def run(sv, fl):
        step = _Step(pipe, slots=128, grad_save=sv, grad_full_layers=fl)
        P = _prepared(step, pos, cell, pbc, z, sid)
        return step._forward_grad(P, cell, pbc, torch.zeros(1, dtype=torch.int64), None, None)

    ref, got = run("full", 0), run(save, full_layers)
    assert float((ref.energy - got.energy).abs().max() / ref.energy.abs().max()) < 1e-5
    assert float((ref.forces - got.forces).norm() / ref.forces.norm()) < 1e-4


@pytest.mark.parametrize("transform", ["linear", "arcsinh"])
def test_pool_stress_matches_the_one_call_head(transform):
    """``_pool_stress`` of per-call head outputs (one call with 0 live atoms, no host counts) equals the head's own mean-then-undo over all atoms
    (head_torch._stress: mean of the raw output, optional sinh, ``* std + mean``)."""
    g = torch.Generator().manual_seed(3)
    k, n = 2, 300
    raw = torch.randn(n, k, 6, generator=g)
    live = torch.ones(n, dtype=torch.bool)
    live[200:] = False  # the last call has no live atom
    sg, mu = torch.rand(k, 1) + 0.5, torch.randn(k, 1)

    def head(rows):
        m = live[rows]
        mean = (raw[rows] * m[:, None, None]).sum(0) / m.sum().clamp_min(1)  # (K, 6)
        mean = torch.sinh(mean) if transform == "arcsinh" else mean
        out = (mean * sg + mu)[:, None, :]  # (K, 1, 6)
        return out.masked_fill(m.sum() == 0, 0.0)

    me = SimpleNamespace(
        pipe=SimpleNamespace(head_w=SimpleNamespace(s_mean32=mu, s_std32=sg, s_transform=transform))
    )
    chunks = [slice(0, 128), slice(128, 256), slice(256, 300)]
    parts = [(head(c), live[c].sum(dtype=torch.float64)) for c in chunks]
    got = S.ExternalGeometryStep._pool_stress(me, parts, torch.zeros(1, dtype=torch.int64))
    want = head(slice(0, n))
    assert float((got - want).abs().max() / want.abs().max()) < 1e-5


# ---------------------------------------------------------------------------------------------------------------------
# the list cutoff of a wide group past the list
# ---------------------------------------------------------------------------------------------------------------------
LONG_RANGE_CUT = 4.5  # a trained-model wide cutoff (4.1 - 5.5 A) inside the 6 A list
LONG_RANGE_CUT_OVER = 6.244  # the shipped small students' wide cutoff: past the 6 A list (the step builds its list at list_cutoff_eff = 6.254 A)


def _pipeline_shortcut(spec=SPEC, cut=LONG_RANGE_CUT):
    """The wide-live model with every wide group's clamped cutoff set to ``cut``."""
    _, w = _weights(spec)
    emb = dict(w.embedding)
    ep = emb["env_params"].clone()
    ep[1:, 0] = cut
    emb["env_params"] = ep
    return _pipe(spec, R.PipelineWeights(emb, w.layers, w.head))


def test_list_cutoff_eff_widens_only_past_the_list_cutoff():
    """``list_cutoff_eff``: the spec list cutoff while every wide clamped cutoff is inside it (the step's embedding options are then the pipeline's own,
    untouched: those models are unchanged), the widest wide cutoff + LONG_RANGE_LIST_MARGIN at or past it; the periodic dense step uses the same helper."""
    from nvalchemi_models.models.chi._backends.cute.periodic_dense import route as pd

    inside, over = _pipeline_shortcut(), _pipeline_shortcut(cut=LONG_RANGE_CUT_OVER)
    assert S.list_cutoff_eff(inside) == float(inside.layers[0].list_cutoff) == 6.0
    assert S.list_cutoff_eff(over) == pytest.approx(LONG_RANGE_CUT_OVER + S.LONG_RANGE_LIST_MARGIN)
    assert S.list_cutoff_eff(_pipeline_shortcut(cut=6.0)) == pytest.approx(
        6.0 + S.LONG_RANGE_LIST_MARGIN
    )  # at the cutoff: widened (the shortcut needs <)
    assert (
        pd.pd_list_cutoff is S.list_cutoff_eff
        and pd.LONG_RANGE_LIST_MARGIN == S.LONG_RANGE_LIST_MARGIN
    )
    assert _Step(inside, slots=128)._embedding_options() == dict(inside._embedding_options())
    assert _Step(over, slots=128)._embedding_options()["list_cutoff"] == pytest.approx(
        LONG_RANGE_CUT_OVER + S.LONG_RANGE_LIST_MARGIN
    )


# ---------------------------------------------------------------------------------------------------------------------
# small helpers and refusals
# ---------------------------------------------------------------------------------------------------------------------
def test_one_sample_dataset_id_keeps_its_identity():
    """The capture-time group-mask check finds the eager warm-up's answer by TENSOR IDENTITY: the step must hand the embedding the same ``(1,)``
    dataset-id object every call (a ``reshape(1)`` view is a new object: a graphed gradient step raised at its first captured call)."""
    ds = torch.zeros(1, dtype=torch.int64)
    assert S._ds1(ds) is ds
    assert S._ds1(ds) is S._ds1(ds)
    two = torch.zeros(1, 1, dtype=torch.int64)
    assert tuple(S._ds1(two).shape) == (1,)


def test_column_count_past_the_bound_is_refused():
    """The step refuses a column count past ``list_cols_limit`` (the one source of the bound: dense-live reach forwards capped, list-only unlimited, a
    backward at its validated count) BEFORE any launch."""
    from nvalchemi_models.models.chi._backends.cute.attention import list_attention as lfa

    def fake(prec):
        return SimpleNamespace(
            pipe=SimpleNamespace(precision=SimpleNamespace(value=prec), device="cpu")
        )

    check = S.ExternalGeometryStep._check_columns
    cap = lfa.LIST_ATTN_FWD_REACH_DENSE_MAX_COLS
    for prec in ("default", "high_precision"):
        with pytest.raises(S.ColumnCapacityExceeded, match="attention columns") as ei:
            check(fake(prec), cap + 1, True)
        assert ei.value.code == "column_capacity" and ei.value.cols == cap + 1
        check(fake(prec), cap, True)  # at the bound: allowed
        check(
            fake(prec), cap + 1, False
        )  # list heads only: no forward limit (validated far beyond)
    bwd = lfa.list_cols_limit("six_term", True, False)
    with pytest.raises(S.ColumnCapacityExceeded, match="forward \\+ backward"):
        check(
            fake("high_precision"), bwd + 1, False, will_backward=True
        )  # the gradient step: the backward's validated count


def test_step_options_are_checked():
    """An unknown keyword is a TypeError; ``grad_save`` takes its named modes only."""
    pipe = _pipeline()
    with pytest.raises(TypeError, match="nonsense"):
        _Step(pipe, slots=128, nonsense=1)
    with pytest.raises(ValueError, match="grad_save"):
        _Step(pipe, slots=128, grad_save="lean")


@pytest.mark.parametrize("n_cells", [1, 10])
def test_wrap_moves_an_internal_copy_into_the_home_cell(n_cells):
    """``_wrapped``: atoms translated by lattice vectors (up to 10 cells away) come back to the home cell in fp64; the caller's positions are never
    moved; a non-periodic system is returned as is."""
    pos, cell, _ = _system()
    shift = torch.randint(
        -n_cells, n_cells + 1, (N, 3), generator=torch.Generator().manual_seed(1)
    ).float()
    far = pos + shift @ cell
    keep = far.clone()
    got = S._wrapped(far, cell, torch.ones(3, dtype=torch.bool))
    assert torch.equal(far, keep)
    assert float((got - pos).abs().max()) < 1e-3
    free = torch.zeros(3, dtype=torch.bool)
    assert S._wrapped(far, cell, free) is far


# ---------------------------------------------------------------------------------------------------------------------
# the gradient save mode (``layer.resolve_save``, memoised per bucket on the step)
# ---------------------------------------------------------------------------------------------------------------------
_MSPEC = R.ModelSpec(
    hidden=128,
    heads=4,
    head_dim=8,
    layers=2,
    mlp_dim=256,
    cutoff_caps=(6.0, 12.0),
    group_heads=(2, 2),
)


def _needs(full_gib, rc_gib=40.0, budget_gib=138.31):
    return SaveNeeds(
        full=int(full_gib * GIB),
        recompute=int(rc_gib * GIB),
        budget=int(budget_gib * GIB),
        set_bytes=1,
    )


def test_resolve_save_is_the_layer_rule():
    assert resolve_save("auto", _needs(100)) is R.SaveMode.FULL
    assert (
        resolve_save("auto", _needs(150)) is R.SaveMode.RECOMPUTE
    )  # full over budget, recompute fits
    assert resolve_save("recompute", _needs(100)) is R.SaveMode.RECOMPUTE
    with pytest.raises(R.MemoryBudgetExceeded):
        resolve_save("full", _needs(150))
    with pytest.raises(R.MemoryBudgetExceeded):
        resolve_save("auto", _needs(150, rc_gib=200))


@pytest.mark.parametrize("full_layers", [0, 1])
def test_layer_save_needs_matches_the_plan(full_layers):
    """The host-only needs equal what the layer planner compares: auto resolves the same way at each side of the full / recompute thresholds."""
    kw = {"rows": 64, "slots": 96}
    n = layer_save_needs(
        _MSPEC, "high_precision", None, workspace_budget_mb=4096, full_layers=full_layers, **kw
    )
    assert n.set_bytes > 0
    if not full_layers:  # the hybrid keeps full sets for its last layers: on the 2-layer toy it can need more than full
        assert n.recompute < n.full
    for mb, want in (
        ((n.full >> 20) + 1, R.SaveMode.FULL),
        ((n.full >> 20) - 1, R.SaveMode.RECOMPUTE),
    ):
        if want is R.SaveMode.RECOMPUTE and (n.recompute >> 20) + 1 > mb:
            continue  # the toy shape's two needs are within 1 MiB
        p = R.layer_fwd_plan(
            _MSPEC,
            "high_precision",
            None,
            want_saved=True,
            save="auto",
            workspace_budget_mb=mb,
            full_layers=full_layers,
            **kw,
        )
        assert p.resolved_save is want
        assert (
            resolve_save(
                "auto",
                layer_save_needs(
                    _MSPEC,
                    "high_precision",
                    None,
                    workspace_budget_mb=mb,
                    full_layers=full_layers,
                    **kw,
                ),
            )
            is want
        )


def test_resolve_save_is_memoised_per_bucket():
    step = SimpleNamespace(grad_save="full", grad_full_layers=0)
    step._save_needs = lambda bucket: _needs(100)
    assert S.ExternalGeometryStep._resolve_save(step, {"rows": 1024}) == "full"
    step._save_needs = lambda bucket: (_ for _ in ()).throw(AssertionError("memoised"))
    assert S.ExternalGeometryStep._resolve_save(step, {"rows": 1024}) == "full"


def test_save_needs_memo_key_is_every_per_call_input():
    """``_save_needs`` memoises ``bundle.save_needs(**bucket, full_layers)`` per bucket. Its only per-call inputs are the bucket fields; the rest
    (spec / precision / arch / budget / device / head kind / full_layers) are fixed per step object (its bundle and constructor). Every bucket field
    changes the entry; an equal bucket hits; the bundle sees exactly the bucket (plus full_layers), nothing else per call."""
    calls = []

    def save_needs(**kw):
        calls.append(kw)
        return _needs(10)

    step = SimpleNamespace(grad_full_layers=2, bundle=SimpleNamespace(save_needs=save_needs))
    base = {
        "rows": 32768,
        "packs": 1,
        "samples": 1,
        "slots": 256,
        "dense_dead": True,
        "cols": 40000,
    }
    S.ExternalGeometryStep._save_needs(step, dict(base))
    S.ExternalGeometryStep._save_needs(step, dict(base))
    assert len(calls) == 1 and calls[0] == {**base, "full_layers": 2}
    for field, other in (
        ("rows", 32640),
        ("packs", 2),
        ("samples", 2),
        ("slots", 224),
        ("dense_dead", False),
        ("cols", 40128),
    ):
        S.ExternalGeometryStep._save_needs(step, {**base, field: other})
    assert len(calls) == 7  # each field: its own entry (two shapes in one bucket never share)
    assert len({tuple(sorted(c.items())) for c in calls}) == 7


# ---------------------------------------------------------------------------------------------------------------------
# the direct embedding's wide group inside the fused FUSED_EMBEDDING rows (``_long_range_fused_embedding_options``)
# ---------------------------------------------------------------------------------------------------------------------
def _opt_step(arch=None):
    pipe = SimpleNamespace(spec=None, precision=None, arch=arch, device="cpu")
    return SimpleNamespace(
        pipe=pipe, slots_eff=128, route_report=SimpleNamespace(note_by_design=lambda k: None)
    )


def test_long_range_fused_embedding_options_engage(monkeypatch):
    seen = {}
    monkeypatch.setattr(S, "embedding_fwd_plan", lambda *a, **k: seen.update(k))
    base = {"fused_embedding": False, "long_range_via_list": True, "list_cutoff": 6.25}
    alt = S.ExternalGeometryStep._long_range_fused_embedding_options(_opt_step(), base, 64)
    assert alt == {
        "fused_embedding": True,
        "fused_embedding_long_range_from_list": True,
        "list_cutoff": 6.25,
    }
    assert (
        seen["fused_embedding"] is True
        and seen["fused_embedding_long_range_from_list"] is True
        and "long_range_via_list" not in seen
        and seen["rows"] == 64
        and seen["want_saved"] is False
    )


@pytest.mark.parametrize("arch", ["sm_90a", "sm_80"])
def test_long_range_fused_embedding_options_refusal_falls_back_or_raises_typed_when_strict(
    monkeypatch, arch
):
    """Strict: the TYPED plan refusal ``BundleUnsupported(code='fused_embedding_long_range_from_list')`` (the gradient embedding's class and code for the same rows),
    the plan's ValueError as its cause; not strict: ``None`` (the unfused shortcut serves, logged)."""

    def refuse(*a, **k):
        raise ValueError(
            "fused_embedding_long_range_from_list: the FUSED_EMBEDDING forward row cannot serve this call (fused_embedding_fused: compiled for G=2, NB=128, HD=512 (got 2, 128, 128))"
        )

    monkeypatch.setattr(S, "embedding_fwd_plan", refuse)
    monkeypatch.setattr(S, "_route_strict", lambda *a, **k: False)
    assert (
        S.ExternalGeometryStep._long_range_fused_embedding_options(
            _opt_step(arch), {"fused_embedding": False}, 64
        )
        is None
    )
    monkeypatch.setattr(S, "_route_strict", lambda *a, **k: True)
    with pytest.raises(BundleUnsupported, match="no torch fallback") as ei:
        S.ExternalGeometryStep._long_range_fused_embedding_options(
            _opt_step(arch), {"fused_embedding": False}, 64
        )
    assert (
        ei.value.code
        == S.FUSED_EMBEDDING_LONG_RANGE_FROM_LIST
        == "fused_embedding_long_range_from_list"
        and isinstance(ei.value.__cause__, ValueError)
    )
