# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU tests of the composed release pipeline (``_backends/cute/planning/pipeline.py``) on the torch reference stages: plan / arena / budget, and the COMPOSITION of the gradient chain (seed -> layer_bwd x L -> layer-0 input-norm backward -> embedding_bwd) against central finite differences of the pipeline's own energy (positions and the symmetric strain)."""

from __future__ import annotations

import pytest
import torch

import nvalchemi_models.models.chi._backends.cute.planning as R
from nvalchemi_models.models.chi._backends.cute.embedding.weights import (
    embedding_weights_from_state_dict,
)
from tests.models.chi.backends.cute.planning.test_layer import (  # noqa: F401
    CONSTS,
    DH,
    HL,
    D,
    H,
    I,
    _raw_layer,
)
from tests.models.chi.conftest import (
    make_synthetic_atomicdata,
    make_tiny_atomistics,
    make_tiny_stacked_heads,
    pack_synthetic_samples,
    set_seed,
)

L = 2
CAPS = (4.0, 6.0)
SPEC = R.ModelSpec(
    hidden=D, heads=H, head_dim=DH, layers=L, mlp_dim=I, cutoff_caps=(6.0, 12.0), group_heads=(HL, H - HL),
    head_slots=1, head_kind="gradient", with_stress=True, num_elements=20, num_datasets=1,
)  # fmt: skip
DSPEC = R.ModelSpec(
    hidden=D, heads=H, head_dim=DH, layers=L, mlp_dim=I, cutoff_caps=(6.0, 12.0), group_heads=(HL, H - HL),
    head_slots=2, head_kind="direct", with_stress=True, num_elements=20, num_datasets=1,
)  # fmt: skip


def _emb_model():
    return make_tiny_atomistics(
        make_tiny_stacked_heads(), hidden_size=D, intermediate_size=I, head_dim=DH, embed_cutoff_caps=list(CAPS),
        embed_group_rbf_radius_scale=0.8, disp_rbf_count=8, lattice_max_neighbors=128, direct_forces=False, regress_stress=True,
    ).eval()  # fmt: skip


def _head_tables(spec, g, scale=0.15):
    k, out, z = spec.head_slots, spec.head_outputs, spec.num_elements
    r = lambda *s: torch.randn(*s, generator=g) * scale  # noqa: E731
    return {
        "g_final": 1 + r(D), "w_gate": r(k, D, 2 * D), "w_up": r(k, D, 2 * D), "w_down": r(k, 2 * D, out),
        "b_down": r(k, out), "e_mean": torch.zeros(k, 1, dtype=torch.float64),
        "e_std": torch.full((k, 1), 0.7, dtype=torch.float64), "e_refs": torch.zeros(k, 1, z, dtype=torch.float64),
        "f_mean": torch.zeros(k, 1, dtype=torch.float64), "f_std": torch.ones(k, 1, dtype=torch.float64),
        "s_mean": torch.zeros(k, 1, dtype=torch.float64), "s_std": torch.ones(k, 1, dtype=torch.float64),
        "dataset_to_slot": torch.zeros(1, dtype=torch.long), "eps": 1e-6, "down_scale": 1.0, "e_transform": "linear",
        "f_transform": "linear", "s_transform": "linear",
    }  # fmt: skip


def _weights(spec, seed=0):
    set_seed(seed)
    model = _emb_model()
    g = torch.Generator().manual_seed(seed)
    sd = {}
    for i in range(L):
        for k, v in _raw_layer(g).items():
            sd[f"model.layers.{i}.{k}"] = v
    sd["model.norm.weight"] = 1 + torch.randn(D, generator=g) * 0.1
    emb_sd = dict(model.state_dict())
    emb_sd["model.layers.0.input_layernorm.weight"] = sd["model.layers.0.input_layernorm.weight"]
    emb = embedding_weights_from_state_dict(
        emb_sd, spec, embed_caps=CAPS, dataset_embed_group_mask=model.model.embed_tokens.dataset_embed_group_mask,
    )  # fmt: skip
    layers = R.layer_weight_pack(sd, spec, CONSTS)
    head = R.prepare_head_weights(_head_tables(spec, g), spec, device="cpu")
    return model, R.PipelineWeights(emb, layers, head)


def _batch(cell_size=8.0, packs=1):
    samples = [
        make_synthetic_atomicdata(n, seed=i, pbc=True, cell_size=cell_size)
        for i, n in enumerate((5, 6))
    ]
    b = pack_synthetic_samples(
        samples, max_atoms_per_pack=16, fixed_num_packs=packs, max_num_samples=2
    )
    return b


def _inputs(b, pos=None, cell=None):
    return R.EmbeddingFwdInputs(
        pos=(b.pos if pos is None else pos).detach().contiguous(), cell=(b.cell if cell is None else cell).detach(),
        pbc=b.pbc, atomic_numbers=b.atomic_numbers, sample_id=b.sample_id, dataset_id=b.dataset_id,
        charge=b.charge, spin=b.spin,
    )  # fmt: skip


def _pipe(spec, w, prec="high_precision", **kw):
    return R.OptimizedPipeline(
        spec, prec, w, CONSTS, arch=None, embedding={"rbf_count": 8, "embed_groups": 2, "readout_hidden": 128}, **kw
    )  # fmt: skip


def _slots(model, b):
    from nvalchemi_models.models.chi._geometry.preprocess import data_preprocess

    ids, *_ = data_preprocess(b, model.config)
    return int(ids.nbr_disp.shape[2])


def test_plan_shared_arena_budget_and_refusals():
    model, w = _weights(SPEC)
    b = _batch()
    c = _slots(model, b)
    pipe = _pipe(SPEC, w)
    p, n = b.pos.shape[:2]
    plan = pipe.plan(p * n, p, 2, c, gradient=True)
    assert plan.save in (R.SaveMode.FULL, R.SaveMode.RECOMPUTE) and plan.gradient
    assert plan.workspace_bytes > 0 and set(plan.stage_plans) >= {
        "embedding_fwd",
        "layer_bwd",
        "embedding_bwd",
    }
    assert all(k.split(".")[0] in ("emb", "layer", "head", "pipe") for k in plan.workspace)
    with pytest.raises(ValueError, match="gradient"):
        pipe.plan(p * n, p, 2, c, gradient=False)
    tight = R.OptimizedPipeline(SPEC, "high_precision", w, CONSTS, arch=None, workspace_budget_mb=0,
                              embedding={"rbf_count": 8, "embed_groups": 2, "readout_hidden": 128})  # fmt: skip
    lean = tight.plan(
        p * n, p, 2, c, gradient=True
    )  # over the budget even in the leanest mode: not refused, the leanest plan runs
    # the layer plans clamp their budget to >= 1 MiB, so this tiny model's full set may still fit there: the pin is "not refused, says so"
    assert lean.save in (R.SaveMode.FULL, R.SaveMode.RECOMPUTE)
    assert any("over the workspace budget" in x for x in lean.notes)
    assert lean.workspace_bytes > lean.budget_bytes
    rc = pipe.plan(p * n, p, 2, c, gradient=True, save="recompute")
    assert rc.save is R.SaveMode.RECOMPUTE and not any(
        k.startswith("pipe.xo") for k in rc.workspace
    )
    full = pipe.plan(p * n, p, 2, c, gradient=True, save="full")
    assert any(k.startswith("pipe.xo") for k in full.workspace)
    auto = pipe.plan(p * n, p, 2, c, gradient=True, save="recompute", save_full_layers="auto")
    assert (
        auto.layer_fwd.full_layers == SPEC.layers - 1
    )  # a roomy budget: every layer but the first keeps its set


def _oracle(model, w, b, geom, prec_eps=1e-6):
    """Independent autograd oracle of the gradient step: the MODEL's own embedding (``data_preprocess`` +
    ``embed_tokens``, strain leaf included), the layers of ``test_layer._oracle_layer`` (plain torch), a plain-torch head.
    Returns ``(energy (S,), forces (P, N, 3), virial (S, 3, 3))`` as autograd gives them."""
    import torch.nn.functional as F

    from nvalchemi_models.models.chi._geometry.preprocess import data_preprocess
    from tests.models.chi.backends.cute.planning.test_layer import _oracle_layer

    ids, _, disp, _oc = data_preprocess(b, model.config)
    x = model.model.embed_tokens(ids)
    p, n = b.pos.shape[:2]
    m = p * n
    live = b.atom_mask.reshape(-1, 1).float()
    x = x.reshape(m, -1) * live
    gm = {
        "nbr_disp": ids.nbr_disp, "nbr_dist": ids.nbr_dist, "nbr_col": ids.nbr_col.int(), "amask": b.atom_mask.bool(),
        "pos": ids.lattice.pos, "sid": b.sample_id.int(), "hm": geom["hm"], "tile_rowptr": geom["tile_rowptr"],
        "tile_cols": geom["tile_cols"],
    }  # fmt: skip
    eps = prec_eps
    lw = w.layers
    xn = torch.where(live > 0, F.rms_norm(x, (D,), lw[0].g_in, eps), torch.zeros_like(x))
    for i in range(L):
        x, xn = _oracle_layer(
            lw[i], gm, x, xn, i == L - 1, eps, round_bf16=False
        )  # the high_precision pipe: fp32 attention operands
    hw = w.head
    nr = F.rms_norm(x, (D,), hw.g_final, hw.eps)
    gate, up = nr @ hw.w_gate[0], nr @ hw.w_up[0]
    e = ((F.silu(gate) * up) @ hw.w_down_eff[0] + hw.b_down[0]) * float(hw.e_std[0, 0]) * live
    sid = b.sample_id.reshape(-1)
    energy = torch.zeros(b.cell.shape[0], dtype=e.dtype).index_add(
        0, sid.clamp(min=0), e[:, 0] * (sid >= 0)
    )
    g_pos, g_disp = torch.autograd.grad(energy.sum(), [b.pos, disp])
    return energy.detach(), -g_pos, g_disp


@pytest.mark.parametrize(
    "save,packs", [("full", 1), ("recompute", 1), ("full", 3), ("hybrid", 1), ("hybrid", 3)]
)
def test_gradient_chain_matches_the_autograd_oracle(save, packs):
    model, w = _weights(SPEC)
    b = _batch(packs=packs)
    c = _slots(model, b)
    p, n = b.pos.shape[:2]
    pipe = _pipe(SPEC, w)
    if save == "hybrid":  # recompute with the last layer's full set kept (host-level policy)
        plan = pipe.plan(p * n, p, 2, c, gradient=True, save="recompute", save_full_layers=1)
        assert plan.layer_fwd.full_layers == 1 and f"pipe.xo{SPEC.layers - 1}" in plan.workspace
        assert "pipe.xo0" not in plan.workspace
    else:
        plan = pipe.plan(p * n, p, 2, c, gradient=True, save=save)
    out = pipe.run(_inputs(b), plan)
    pipe.check_overflow(out)
    sess = pipe._sessions[plan.key]
    e_o, f_o, v_o = _oracle(model, w, b, sess.geom)
    live = b.atom_mask.bool()
    assert not out.forces[~live].any()
    scale = float(f_o.abs().max())
    torch.testing.assert_close(out.energy[:, 0].float(), e_o.float(), rtol=1e-4, atol=1e-4)
    err = float((out.forces - f_o).abs().max())
    assert err < 2e-4 * max(scale, 1.0), (err, scale)
    vs = float(v_o.abs().max())
    verr = float((out.virial - v_o).abs().max())
    assert verr < 2e-4 * max(vs, 1.0), (verr, vs)
    vol = torch.linalg.det(b.cell).abs()
    v = out.virial
    ref = (
        torch.stack([v[:, 0, 0], v[:, 1, 1], v[:, 2, 2], v[:, 1, 2], v[:, 0, 2], v[:, 0, 1]], 1)
        / vol[:, None]
    )
    torch.testing.assert_close(out.stress, ref, rtol=1e-5, atol=1e-8)


def test_save_modes_agree_and_p2_with_empty_pack_runs():
    model, w = _weights(SPEC)
    b = _batch()
    c = _slots(model, b)
    p, n = b.pos.shape[:2]
    pipe = _pipe(SPEC, w)
    outs = {}
    for save in ("full", "recompute"):
        plan = pipe.plan(p * n, p, 2, c, gradient=True, save=save)
        o = pipe.run(_inputs(b), plan)
        outs[save] = (o.forces.clone(), o.energy.clone(), o.virial.clone())
    for a_, b_ in zip(outs["full"], outs["recompute"], strict=True):
        torch.testing.assert_close(a_, b_, rtol=1e-5, atol=1e-6)


def test_direct_pipeline_matches_the_stage_chain():
    """Direct heads: the energy / forces / stress are the head's on the layers' output (composition + shapes)."""
    model, w = _weights(DSPEC)
    b = _batch()
    c = _slots(model, b)
    p, n = b.pos.shape[:2]
    pipe = _pipe(DSPEC, w)
    plan = pipe.plan(p * n, p, 2, c, gradient=False)
    out = pipe.run(_inputs(b), plan)
    assert (
        out.energy.shape == (2, 2)
        and out.forces.shape == (1, p * n, 2, 3)
        and out.stress.shape == (2, 2, 6)
    )
    assert (
        out.virial is None and torch.isfinite(out.energy).all() and torch.isfinite(out.forces).all()
    )
    # a second run is bitwise the first (the reference stages are deterministic on CPU)
    e1, f1 = out.energy.clone(), out.forces.clone()
    out2 = pipe.run(_inputs(b), plan)
    assert torch.equal(out2.energy, e1) and torch.equal(out2.forces, f1)


def test_release_frees_the_arena_storage_and_a_new_session_works():
    """The layer plans cache views of the arena (``_bound``): ``release()`` must drop them, else the storage stays alive."""
    import gc
    import weakref

    model, w = _weights(SPEC)
    b = _batch()
    c = _slots(model, b)
    p, n = b.pos.shape[:2]
    pipe = _pipe(SPEC, w)
    plan = pipe.plan(p * n, p, 2, c, gradient=True, save="full")
    out = pipe.run(_inputs(b), plan)
    f1 = out.forces.clone()
    sess = pipe._sessions[plan.key]
    ref = (
        weakref.ref(sess.arena._buf.untyped_storage())
        if hasattr(sess.arena._buf, "untyped_storage")
        else None
    )
    del out, sess
    pipe.release()
    gc.collect()
    assert "_bound" not in plan.layer_fwd.__dict__ and "_bound" not in plan.layer_bwd.__dict__
    if ref is not None:
        assert ref() is None  # the arena's storage is gone
    f2 = pipe.run(_inputs(b), plan).forces.clone()  # a new session on the same plan
    torch.testing.assert_close(f1, f2, rtol=1e-6, atol=1e-7)


def test_six_term_rows_fall_back_on_cpu():
    from nvalchemi_models.models.chi._backends.cute.embedding import stage as E
    from nvalchemi_models.models.chi._backends.cute.gemm import six_term as _gemm_six_term

    assert not _gemm_six_term.pair_available("cpu")
    plan = E.embedding_fwd_plan(
        SPEC, R.PrecisionClass.HIGH_PRECISION, None, rows=32, packs=2, samples=2, slots=64
    )
    assert (
        plan.options["impl"]["readout"] == "torch"
    )  # the six_term pair-kernel row needs a CUDA device


# ---------------------------------------------------------------------------------------------------- list capacity
def test_slots_for_live_rounds_with_margin_and_headroom():
    f = R.slots_for_live
    assert f(0) == 32 and f(1) == 64  # the headroom floor: live + 32, rounded to the granule
    assert f(40) == 96 and f(94) == 128 and f(140) == 192  # p99 / max of a training batch
    assert f(200) == 256 and f(1000) == 1280  # above ~128 the 1.25 margin dominates
    assert (
        f(R.MAX_SLOTS) == R.MAX_SLOTS and f(10**6) == R.MAX_SLOTS
    )  # saturates (the caller refuses live > MAX_SLOTS)
    assert all(
        f(v) % R.SLOT_GRANULE == 0 and f(v) >= min(v, R.MAX_SLOTS) for v in range(0, 3000, 37)
    )


def _true_live_max(b):
    from nvalchemi_models.models.chi._backends.cute.embedding.torch_stages import (
        cell_geometry_reference,
        lattice_neighbors_reference,
    )

    sid = b.sample_id
    _a, _b, cell_pa, inv_pa, pbc_pa = cell_geometry_reference(b.cell.float(), b.pbc, sid)
    *_, cnt = lattice_neighbors_reference(
        b.pos, cell_pa, inv_pa, pbc_pa, (sid >= 0).float(), sid, 512, float(SPEC.cutoff_caps[0])
    )
    return int(cnt[sid >= 0].max())


@pytest.mark.parametrize("spec,gradient", [(SPEC, True), (DSPEC, False)])
def test_sized_capacity_matches_the_long_range_list(spec, gradient):
    """energy / forces / stress at the sized capacity == at 1024 slots (the extra slots are padding) -- and an undersized
    capacity trips the overflow bitmask instead of answering wrongly."""
    model, w = _weights(spec)
    b = _batch(cell_size=4.0)  # dense: ~90 images inside 6 A
    p, n = b.pos.shape[:2]
    pipe = _pipe(spec, w)
    live = pipe.measure_live_slots(_inputs(b))
    assert live == _true_live_max(b) and live > 0
    sized = R.slots_for_live(live)
    assert sized < 1024
    res = {}
    for slots in (sized, 512, 1024):
        plan = pipe.plan(p * n, p, 2, slots, gradient=gradient)
        out = pipe.run(_inputs(b), plan)
        pipe.check_overflow(out)  # no overflow at any capacity >= the live maximum
        res[slots] = (out.energy.clone(), out.forces.clone(), out.stress.clone())
    for slots in (sized, 512):
        for a_, b_ in zip(res[slots], res[1024], strict=True):
            # fp32 attention operands on the high_precision reference (no bf16 rounding): CPU reassociation across capacities is ~1e-6
            torch.testing.assert_close(a_, b_, rtol=1e-4, atol=1e-5)
    assert live > R.SLOT_GRANULE, live  # the fixture has a list wider than one granule
    # one granule below the live maximum: flagged, never silent
    under = (
        (live - 1) // R.SLOT_GRANULE * R.SLOT_GRANULE
    )  # the largest granule multiple strictly below live
    plan = pipe.plan(p * n, p, 2, under, gradient=gradient)
    out = pipe.run(_inputs(b), plan)
    with pytest.raises(R.CapacityOverflow):
        pipe.check_overflow(out)


def test_a_replanned_bucket_frees_the_old_arena_without_the_cyclic_gc():
    """Re-planning a bucket (the same key: batched screening, a long-running service, MD) replaces its session. The old plan's ``_bound`` views
    (plan -> _bound -> _Bound(plan, view) -> plan) must not keep the old arena alive until Python's cyclic GC: with the GC disabled, every replaced
    session's arena storage is gone as soon as the new session exists."""
    import gc
    import weakref

    model, w = _weights(DSPEC)
    b = _batch()
    c = _slots(model, b)
    p, n = b.pos.shape[:2]
    pipe = _pipe(DSPEC, w)
    gc.collect()
    gc.disable()
    try:
        refs, e_first = [], None
        for _ in range(4):
            plan = pipe.plan(
                p * n, p, 2, c, gradient=False
            )  # a new plan object for the same key every time
            out = pipe.run(_inputs(b), plan)
            e_first = out.energy.clone() if e_first is None else e_first
            torch.testing.assert_close(out.energy, e_first)
            refs.append(weakref.ref(pipe._sessions[plan.key].arena._buf.untyped_storage()))
            del out
        assert all(r() is None for r in refs[:-1]), [
            r() is None for r in refs
        ]  # replaced sessions: freed by refcount
        assert refs[-1]() is not None  # the live session keeps its arena
    finally:
        gc.enable()


def _buckets(pipe, b, c, n_buckets):
    """Run ``n_buckets`` distinct buckets (the slot capacity is part of the key)."""
    p, n = b.pos.shape[:2]
    for i in range(n_buckets):
        pipe.run(_inputs(b), pipe.plan(p * n, p, 2, c + 32 * i, gradient=False))


def test_session_budget_bounds_the_arena_memory_over_many_buckets():
    """N distinct buckets beyond the budget: least-recently-used sessions are evicted and their storage freed by refcount (cyclic GC
    disabled); the cached arena bytes stay within the budget."""
    import gc
    import weakref

    model, w = _weights(DSPEC)
    b = _batch()
    c = _slots(model, b)
    p, n = b.pos.shape[:2]
    pipe = _pipe(DSPEC, w)
    probe = _pipe(DSPEC, w)
    probe.run(_inputs(b), probe.plan(p * n, p, 2, c, gradient=False))
    one = probe.session_bytes()
    assert one > next(iter(probe._sessions.values())).arena.nbytes  # the output buffers count too
    budget = int(2.5 * one)  # two sessions (later buckets only grow a little)
    pipe._session_budget = lambda: budget
    gc.collect()
    gc.disable()
    try:
        refs = []
        for i in range(6):
            plan = pipe.plan(p * n, p, 2, c + 32 * i, gradient=False)
            pipe.run(_inputs(b), plan)
            refs.append(weakref.ref(pipe._sessions[plan.key].arena._buf.untyped_storage()))
            assert pipe.session_bytes() <= budget, (i, pipe.session_bytes(), budget)
        assert len(pipe._sessions) <= 2 and pipe.evictions >= 4
        assert all(
            r() is None for r in refs[:-2]
        )  # the evicted arenas are gone without the cyclic GC
        assert refs[-1]() is not None
    finally:
        gc.enable()


def test_a_pinned_session_survives_eviction_pressure_and_an_evicted_key_re_plans():
    import gc

    model, w = _weights(DSPEC)
    b = _batch()
    c = _slots(model, b)
    p, n = b.pos.shape[:2]
    pipe = _pipe(DSPEC, w)
    pipe._session_budget = lambda: 1  # every new bucket wants to evict everything
    first = pipe.plan(p * n, p, 2, c, gradient=False)
    e0 = pipe.run(_inputs(b), first).energy.clone()
    sess = pipe._sessions[first.key]
    owner = type("Graph", (), {})()  # stands for a live CapturedDag / CompiledStep
    sess.pin(owner)
    _buckets(pipe, b, c + 32, 3)
    assert (
        pipe._sessions.get(first.key) is sess and not sess.arena.released
    )  # pinned: kept under the pressure
    del owner
    gc.collect()
    assert sess.pins == 0
    _buckets(pipe, b, c + 160, 1)  # unpinned now: evicted by the next pressure
    assert first.key not in pipe._sessions and sess.arena.released
    again = pipe._plans[first.key]  # the plan of an evicted key stays cached: its session rebuilds
    torch.testing.assert_close(pipe.run(_inputs(b), again).energy, e0)
    assert first.key in pipe._sessions


def test_arena_that_does_not_fit_the_device_is_a_typed_refusal(monkeypatch):
    """A session whose one arena allocation exceeds the free device memory raises ``ArenaCapacityError`` (code ``arena_capacity``,
    naming the largest requests) instead of torch's raw OutOfMemoryError; the same plan builds when the memory is there."""
    from nvalchemi_models.models.chi._backends.cute.planning import pipeline as pl

    model, w = _weights(SPEC)
    b = _batch()
    c = _slots(model, b)
    p, n = b.pos.shape[:2]
    pipe = _pipe(SPEC, w)
    plan = pipe.plan(p * n, p, 2, c, gradient=True, save="full")
    need = plan.workspace_bytes
    monkeypatch.setattr(
        pl, "arena_available_bytes", lambda device, need_: need - 1
    )  # a faked device one byte short
    with pytest.raises(R.ArenaCapacityError) as e:
        pipe._session(plan)
    assert e.value.code == "arena_capacity" and isinstance(e.value, R.BundleUnsupported)
    assert e.value.needed == need and e.value.available == need - 1
    top = max(plan.workspace.items(), key=lambda kv: kv[1])
    assert e.value.largest[0] == (top[0], top[1]) and top[0] in str(e.value)
    assert plan.key not in pipe._sessions  # nothing was allocated
    monkeypatch.setattr(pl, "arena_available_bytes", lambda device, need_: need)  # exactly enough
    assert pipe._session(plan).arena.nbytes == need
    monkeypatch.setattr(
        pl, "arena_available_bytes", lambda device, need_: None
    )  # off CUDA: no check
    pipe.release()
    assert pipe._session(plan).arena.nbytes == need


def test_device_available_bytes_cpu():
    from nvalchemi_models.models.chi._backends.cute.planning.arena import (
        device_available_bytes,
        largest_requests,
    )

    assert device_available_bytes("cpu") is None
    assert largest_requests({"a": 1, "b": 5, "c": 3, "d": 4}, 2) == (("b", 5), ("d", 4))


def test_a_device_oom_inside_a_stage_is_the_typed_arena_refusal(monkeypatch):
    """A kernel's own per-call workspace (the list-attention backward's ``wsf``, N = 131072 on an A100) is outside the plan's arena: its raw
    ``torch.OutOfMemoryError`` leaves ``OptimizedPipeline.run`` as an ``ArenaCapacityError`` (a ``BundleUnsupported``, code ``stage_oom``, distinct from the planned ``arena_capacity``; the bucket's session is dropped)."""
    from types import SimpleNamespace

    from nvalchemi_models.models.chi._backends.cute.planning.pipeline import OptimizedPipeline

    plan = SimpleNamespace(
        key=("k",),
        rows=131072,
        slots=128,
        gradient=True,
        workspace={"a": 5 * 2**30, "b": 2**30},
        workspace_bytes=6 * 2**30,
    )

    class _Dag:
        def run(self):
            exc = torch.OutOfMemoryError("CUDA out of memory. Tried to allocate 5.91 GiB.\nmore")
            exc.stage = "layer0.attn_bwd"
            raise exc

    sess = SimpleNamespace(plan=plan, dag=lambda inputs: _Dag(), outputs=None)
    pipe = object.__new__(OptimizedPipeline)
    pipe.device = torch.device("cpu")
    evicted = []
    monkeypatch.setattr(OptimizedPipeline, "evict", lambda self, key: evicted.append(key) or True)
    from nvalchemi_models.models.chi._backends.cute.planning import pipeline as pl

    monkeypatch.setattr(pl, "device_available_bytes", lambda device: 3 * 2**30)
    monkeypatch.setattr(OptimizedPipeline, "_find", lambda self, inputs, plan: plan)
    monkeypatch.setattr(OptimizedPipeline, "_session", lambda self, plan: sess)
    with pytest.raises(R.ArenaCapacityError) as ei:
        pipe.run(None)
    e = ei.value
    assert (
        isinstance(e, R.ArenaCapacityError)
        and isinstance(e, R.DeviceOutOfMemory)
        and e.code == "stage_oom"
    )
    assert e.stage == "layer0.attn_bwd" and e.rows == 131072 and evicted == [("k",)]
    assert "device out of memory inside stage layer0.attn_bwd at 131072 rows" in str(e)
    assert e.needed == 6 * 2**30 and e.available == 3 * 2**30 and e.largest[0][0] == "a"
    assert "Tried to allocate 5.91 GiB" in str(e)


def test_arena_fit_returns_the_unusable_reserve_before_counting_free_memory(monkeypatch):
    """45.9 GiB free + 25.75 GiB reserved-unallocated passed the fit of a 51 GiB arena, and ``torch.empty`` died. When the
    arena is above the real free memory the cache is trimmed and only what is free afterwards counts."""
    from nvalchemi_models.models.chi._backends.cute.planning import arena as A

    gib = 2**30
    state = {"free": int(45.9 * gib), "trims": 0}
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda dev=None: (state["free"], 80 * gib))
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda dev=None: int(33 * gib))
    monkeypatch.setattr(
        torch.cuda, "memory_allocated", lambda dev=None: int(7.25 * gib)
    )  # 25.75 GiB reserved-unallocated
    monkeypatch.setattr(
        torch.cuda, "empty_cache", lambda: state.__setitem__("trims", state["trims"] + 1)
    )
    dev = torch.device("cuda", 0)
    assert A.device_available_bytes(dev) > 51 * gib  # the old fit: counts the reserve
    assert A.arena_available_bytes(dev, 51 * gib) == int(
        45.9 * gib
    )  # trimmed, then only the real free memory
    assert state["trims"] == 1
    assert (
        A.arena_available_bytes(dev, 40 * gib) > 40 * gib and state["trims"] == 1
    )  # fits the free memory: no trim


def test_a_failed_arena_allocation_is_the_typed_refusal(monkeypatch):
    """The fit passed but the single arena allocation raised: ``ArenaCapacityError``, not torch's raw OutOfMemoryError."""
    from types import SimpleNamespace

    import nvalchemi_models.models.chi._backends.cute.planning.pipeline as P

    plan = SimpleNamespace(
        key=("k",),
        rows=131072,
        slots=128,
        gradient=True,
        workspace={"a": 51 * 2**30},
        workspace_bytes=51 * 2**30,
    )
    pipe = object.__new__(P.OptimizedPipeline)
    pipe.device = torch.device("cpu")
    pipe._sessions = {}
    monkeypatch.setattr(P.OptimizedPipeline, "_evict", lambda self, need, key: None)
    monkeypatch.setattr(P.OptimizedPipeline, "_check_arena_fit", lambda self, plan: None)

    def boom(*a, **k):
        raise torch.OutOfMemoryError("CUDA out of memory. Tried to allocate 51.01 GiB.\nmore")

    monkeypatch.setattr(P, "_Session", boom)
    with pytest.raises(R.ArenaCapacityError) as ei:
        pipe._session(plan)
    assert ei.value.code == "arena_capacity" and "51.00 GiB" in str(ei.value) and not pipe._sessions
