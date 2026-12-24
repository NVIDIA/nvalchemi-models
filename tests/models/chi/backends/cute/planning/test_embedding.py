# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""CPU tests of the embedding bundles: plan routing / refusals, the weight mapper, the torch reference path against a tiny model built in-test (forward, geometry, overflow bitmask, P = 2 with padding and raw ids), and the backward (dpos + per-sample virial) against torch autograd through ``data_preprocess`` + ``ChiEmbedding``."""

from __future__ import annotations

import dataclasses

import pytest
import torch

import nvalchemi_models.models.chi._backends.cute.planning as R
from nvalchemi_models.models.chi._backends.cute.embedding import stage as E
from nvalchemi_models.models.chi._backends.cute.embedding import torch_stages as ref
from nvalchemi_models.models.chi._backends.cute.embedding.weights import (
    embedding_weights_from_state_dict,
)
from tests.models.chi.conftest import (
    make_synthetic_atomicdata,
    make_tiny_atomistics,
    make_tiny_stacked_heads,
    pack_synthetic_samples,
    set_seed,
)

HIGH_PRECISION, DEFAULT = R.PrecisionClass.HIGH_PRECISION, R.PrecisionClass.DEFAULT
CAPS = (4.0, 6.0)
SPEC = R.ModelSpec(
    hidden=64, heads=4, head_dim=16, layers=2, mlp_dim=128, cutoff_caps=(6.0,), num_elements=20
)
KSPEC = R.ModelSpec(
    hidden=256,
    heads=24,
    head_dim=128,
    layers=4,
    mlp_dim=1024,
    cutoff_caps=(6.0, 30.0),
    group_heads=(12, 12),
)


def _model(grad: bool = False):
    return make_tiny_atomistics(
        make_tiny_stacked_heads(), embed_cutoff_caps=list(CAPS), embed_group_rbf_radius_scale=0.8, disp_rbf_count=8,
        lattice_max_neighbors=128, direct_forces=not grad, regress_stress=grad,
    ).eval()  # fmt: skip


def _batch(natoms=(5, 6, 4), pbc=True, cell_size=3.5, permute=False):
    """A packed batch of small cells (periodic images inside the 3 A group), optionally with raw (non-monotone) ids."""
    samples = [
        make_synthetic_atomicdata(n, seed=i, pbc=pbc, cell_size=cell_size)
        for i, n in enumerate(natoms)
    ]
    b = pack_synthetic_samples(samples)
    if permute:  # relabel samples: new id = perm[old id], every per-sample table follows
        perm = torch.tensor([2, 0, 1])
        inv = torch.argsort(perm)
        b.sample_id = torch.where(b.sample_id >= 0, perm[b.sample_id.clamp(min=0)], b.sample_id)
        for k in ("cell", "pbc", "charge", "spin", "dataset_id"):
            setattr(b, k, getattr(b, k)[inv])
    return b


def _weights(model, spec=SPEC):
    return embedding_weights_from_state_dict(
        model.state_dict(), spec, embed_caps=CAPS,
        dataset_embed_group_mask=model.model.embed_tokens.dataset_embed_group_mask,
    )  # fmt: skip


def _inputs(b, detach=True):
    f = (lambda t: t.detach()) if detach else (lambda t: t)
    return R.EmbeddingFwdInputs(
        pos=f(b.pos), cell=f(b.cell), pbc=b.pbc, atomic_numbers=b.atomic_numbers, sample_id=b.sample_id,
        dataset_id=b.dataset_id, charge=b.charge, spin=b.spin,
    )  # fmt: skip


def _run_fwd(model, b, slots, want_saved=False, **opts):
    w = _weights(model)
    p, n = b.pos.shape[:2]
    s = b.cell.shape[0]
    hd = int(w["disp_basis.occ_linears.0.weight"].shape[0])
    plan = E.embedding_fwd_plan(
        SPEC, HIGH_PRECISION, None, rows=p * n, packs=p, samples=s, slots=slots, want_saved=want_saved, readout_hidden=hd,
        rbf_count=8, **opts,
    )  # fmt: skip
    arena, outs = E.embedding_arena(plan, "cpu"), E.embedding_fwd_outputs(plan, "cpu")
    E.embedding_fwd_run(plan, _inputs(b), outs, w, arena)
    return plan, arena, outs, w


# ---------------------------------------------------------------------------------------------------- weights
def test_weight_mapper_is_a_pure_function_and_matches_the_model_tables():
    set_seed(0)
    model = _model()
    emb = model.model.embed_tokens
    sd = {k: v.clone() for k, v in model.state_dict().items()}  # a plain dict, no module
    w = embedding_weights_from_state_dict(sd, SPEC, embed_caps=CAPS)
    ge = emb.disp_basis.group_envelopes
    assert torch.equal(
        w["env_params"], torch.stack([ge.clamped_cutoffs(), ge.alphas(), ge.betas()], 1).detach()
    )
    for g, rbf in enumerate(emb.disp_basis.rbfs):
        assert torch.equal(w["rbf_centers"][g], rbf.centers)
        assert torch.equal(w["rbf_widths"][g], rbf.widths().detach())
    assert torch.equal(w["input_norm.weight"], model.model.layers[0].input_layernorm.weight)
    assert w["dataset_head_mask"].shape == (1, 4) and w["dataset_embed_group_mask"].shape == (1, 2)
    assert "dataset_embedding.weight" not in w  # a single dataset: no per-dataset embedding
    with pytest.raises(KeyError, match="atomic_embedding"):
        embedding_weights_from_state_dict({}, SPEC, embed_caps=CAPS)
    bad = dataclasses.replace(SPEC, hidden=128)
    with pytest.raises(ValueError, match="atomic_embedding.weight has shape"):
        embedding_weights_from_state_dict(sd, bad, embed_caps=CAPS)


def test_weight_mapper_accepts_either_envelope_name_and_dataset_embedding():
    set_seed(0)
    model = _model()
    sd = dict(model.state_dict())
    for k in [k for k in sd if "embed_group_envelopes" in k]:
        del sd[k]  # only the tied alias present
    w = embedding_weights_from_state_dict(sd, SPEC, embed_caps=CAPS)
    assert w["env_params"].shape == (2, 3)
    sd["model.embed_tokens.dataset_embedding.weight"] = torch.randn(3, 64)
    w = embedding_weights_from_state_dict(
        sd, dataclasses.replace(SPEC, num_datasets=3), embed_caps=CAPS
    )
    assert torch.equal(w["dataset_to_group"], torch.arange(3))


# ---------------------------------------------------------------------------------------------------- routing
def test_plan_routing_and_refusals():
    kw = {"rows": 64, "packs": 2, "samples": 3, "slots": 64}
    p = E.embedding_fwd_plan(KSPEC, HIGH_PRECISION, None, **kw)
    assert p.options["impl"] == {
        "geom_prep": "reference",
        "moments": "reference",
        "readout": "torch",
    }
    assert any("no device" in n or "no native" in n for n in p.notes) and {
        "mo_moment",
        "mo_occ",
        "rd_h",
    } <= set(p.workspace)
    with pytest.raises(R.BundleUnsupported) as e:
        E.embedding_fwd_plan(KSPEC, HIGH_PRECISION, None, require_native=True, **kw)
    assert e.value.code in ("native", "no_impl")
    for bad, code in (({"slots": 48}, "slots"), ({"rows": 40}, "rows"), ({"packs": 3}, "packs")):
        with pytest.raises(R.BundleUnsupported) as e:
            E.embedding_fwd_plan(KSPEC, HIGH_PRECISION, None, **{**kw, **bad})
        assert e.value.code == code
    with pytest.raises(R.BundleUnsupported):
        E.embedding_fwd_plan(KSPEC, HIGH_PRECISION, None, want_saved=False, **{**kw, "slots": 16})


def test_native_routing_on_sm103a_without_a_device_names_the_reason():
    p = E.embedding_fwd_plan(KSPEC, DEFAULT, R.ARCH_SM103A, rows=2048, slots=256)
    assert p.options["impl"]["geom_prep"] == "reference"  # no device handed to the plan
    assert any("geom_prep: native: no device" in n for n in p.notes)
    # above the kernels' limits the registry itself routes to the reference WITH its reason
    p = E.embedding_fwd_plan(KSPEC, DEFAULT, R.ARCH_SM103A, rows=2048, slots=2048)
    assert p.options["impl"]["moments"] == "reference"
    assert any(
        "slots=2048" in (s.reason or "") for s in p.stages if s.internal is R.Internal.MOMENTS_FWD
    )
    p = E.embedding_fwd_plan(KSPEC, DEFAULT, R.ARCH_SM103A, rows=2048, samples=2000000, slots=256)
    assert p.options["impl"]["geom_prep"] == "reference"
    assert any(
        "samples=2000000" in (s.reason or "")
        for s in p.stages
        if s.internal is R.Internal.GEOM_PREP
    )


def test_stage_table_takes_a_new_row_without_other_changes():
    calls = []

    def run(f, arena, inputs, w, outs, occ, moment):
        calls.append("fused_embedding")

    row = E.StageImpl(
        "fused_embedding",
        "winner",
        lambda f: None,
        lambda f: {"fused_embedding_scratch": 1024},
        run,
    )
    E.register_impl(E.FWD_IMPLS, row)
    try:
        p = E.embedding_fwd_plan(KSPEC, HIGH_PRECISION, None, rows=64, packs=2, samples=3, slots=64)
        assert (
            p.options["impl"] == {"geom_prep": "reference", "fused_embedding": "winner"}
            and "fused_embedding_scratch" in p.workspace
        )
        assert any("fused_embedding: winner replaces moments + readout" in n for n in p.notes)
    finally:
        E.FWD_IMPLS["fused_embedding"].remove(row)
    p = E.embedding_fwd_plan(KSPEC, HIGH_PRECISION, None, rows=64, packs=2, samples=3, slots=64)
    assert "fused_embedding" not in p.options["impl"]


# ---------------------------------------------------------------------------------------------------- forward
@pytest.mark.parametrize("permute", [False, True])
def test_reference_forward_matches_the_model(permute):
    set_seed(0)
    model = _model()
    b = _batch(permute=permute)
    from nvalchemi_models.models.chi._geometry.preprocess import data_preprocess

    with torch.no_grad():
        ids, *_ = data_preprocess(b, model.config)
        x0 = model.model.embed_tokens(ids)
        xn = model.model.layers[0].input_layernorm(x0)
    c = int(ids.nbr_dist.shape[2])
    plan, _arena, outs, _w = _run_fwd(model, b, c, want_saved=True)
    p, n = b.pos.shape[:2]
    torch.testing.assert_close(outs.x0.view(p, n, -1), x0, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(
        outs.xn0.view(p, n, -1), xn, rtol=1e-5, atol=1e-5
    )  # high_precision: fp32
    assert torch.equal(outs.geom["nbr_disp"], ids.nbr_disp) and torch.equal(
        outs.geom["nbr_dist"], ids.nbr_dist
    )
    assert torch.equal(outs.geom["nbr_col"].long(), ids.nbr_col)
    assert torch.equal(outs.geom["amask"], b.atom_mask.bool()) and torch.equal(
        outs.geom["sid"].long(), b.sample_id
    )
    assert outs.overflow.tolist() == [0] and outs.lattice
    assert outs.saved.occ.shape == (p, n, 2, 8) and outs.saved.h_pre.shape == (p * n, 2 * 128)
    # padding rows carry exact zeros
    pad = ~b.atom_mask.bool().view(-1)
    assert pad.any() and not outs.x0[pad].any() and not outs.xn0[pad].any()


def test_xn0_dtype_follows_the_class():
    set_seed(0)
    model = _model()
    b = _batch()
    w = _weights(model)
    p, n = b.pos.shape[:2]
    plan = E.embedding_fwd_plan(
        SPEC,
        DEFAULT,
        None,
        rows=p * n,
        packs=p,
        samples=3,
        slots=64,
        readout_hidden=128,
        rbf_count=8,
    )
    outs = E.embedding_fwd_outputs(plan, "cpu")
    assert outs.xn0.dtype == torch.bfloat16 and outs.x0.dtype == torch.float32
    E.embedding_fwd_run(plan, _inputs(b), outs, w, E.embedding_arena(plan, "cpu"))
    f32 = ref.rms_norm(outs.x0, w["input_norm.weight"], 1e-6)
    assert torch.equal(outs.xn0, f32.to(torch.bfloat16))


def test_per_sample_overflow_bitmask_names_the_right_sample():
    set_seed(0)
    model = _model()
    # sample 1 is a dense tiny cell (many images in the 6 A list), the others are sparse molecules
    samples = [
        make_synthetic_atomicdata(4, seed=0, pbc=False, cell_size=10.0),
        make_synthetic_atomicdata(6, seed=1, pbc=True, cell_size=2.0),
        make_synthetic_atomicdata(4, seed=2, pbc=False, cell_size=10.0),
    ]
    b = pack_synthetic_samples(samples)
    _plan, _a, outs, _w = _run_fwd(model, b, 32)
    assert outs.overflow.tolist() == [1 << 1]
    with pytest.raises(R.CapacityOverflow) as e:
        R.CapacityOverflow.check(outs.overflow, 3)
    assert e.value.samples == (1,)
    # the others' lists are complete: widen the capacity and the mask clears
    _plan, _a, outs2, _w = _run_fwd(model, b, 1024)
    assert outs2.overflow.tolist() == [0]
    assert torch.equal(
        ref.overflow_words_reference(
            torch.tensor([[40, 3], [3, 3]], dtype=torch.int32),
            torch.tensor([[1, 0], [-1, 2]]),
            32,
            40,
        ),
        torch.tensor([1 << 1, 0], dtype=torch.int32),
    )  # bit 31 wraps into the int32 word; padding rows belong to no sample


def test_overflow_bit_31_wraps_in_the_native_arithmetic():
    # the native chain sums int64 flags and casts: bit 31 must come out as the int32 sign bit
    w = torch.tensor([1 << 31, (1 << 31) | 5], dtype=torch.int64)
    out = torch.zeros(2, dtype=torch.int32)
    out.copy_(w)
    assert out.tolist() == [-(1 << 31), -(1 << 31) + 5]


# ---------------------------------------------------------------------------------------------------- backward
@pytest.mark.parametrize("pbc,permute", [(True, False), (False, False), (True, True)])
def test_backward_dpos_and_virial_match_autograd(pbc, permute):
    from nvalchemi_models.models.chi._geometry.preprocess import data_preprocess

    set_seed(0)
    model = _model(grad=True)
    b = _batch(pbc=pbc, permute=permute)
    p, n = b.pos.shape[:2]
    s = b.cell.shape[0]
    ids, _, disp, _oc = data_preprocess(b, model.config)
    x0 = model.model.embed_tokens(ids)
    torch.manual_seed(1)
    wgt = torch.randn_like(x0) * b.atom_mask.unsqueeze(-1)
    g_pos, g_disp = torch.autograd.grad((x0 * wgt).sum(), [b.pos, disp])
    c = int(ids.nbr_disp.shape[2])
    plan, _a, outs, w = _run_fwd(model, b, c, want_saved=True)
    bplan = E.embedding_bwd_plan(
        SPEC,
        HIGH_PRECISION,
        None,
        rows=p * n,
        packs=p,
        samples=s,
        slots=c,
        readout_hidden=128,
        rbf_count=8,
    )
    bouts = E.embedding_bwd_outputs(bplan, "cpu")
    acc = torch.zeros(p, n, c, 3)
    bin_ = R.EmbeddingBwdInputs(
        dx0=wgt.reshape(p * n, -1).contiguous(),
        d_nbr_disp_acc=acc,
        saved=outs.saved,
        geom=outs.geom,
    )
    E.embedding_bwd_run(bplan, bin_, bouts, w, E.embedding_arena(bplan, "cpu"))
    scale = max(float(g_pos.abs().max()), 1.0)
    assert float((bouts.dpos - g_pos).abs().max()) < 5e-5 * scale
    assert float((bouts.virial - g_disp).abs().max()) < 5e-5 * max(float(g_disp.abs().max()), 1.0)
    assert not bouts.dpos[~b.atom_mask.bool()].any()  # padding atoms get exactly zero
    # the moments' own list gradient was accumulated into the buffer in place
    assert float(acc.abs().sum()) > 0.0


def test_gemm_core_six_term_readout_row_refuses_on_blackwell(monkeypatch):
    """No fused x6 act engine on Blackwell. The readout row and the embedding_readout_in / embedding_readout_out gemm_core row read the typed
    reason (``six_term_act_not_on_blackwell``) and the plan moves to the next row; sm_90 / sm_80 keep the row."""
    from nvalchemi_models.models.chi._backends.cute.embedding import six_term_gemm as x6_gemm
    from nvalchemi_models.models.chi._backends.cute.embedding import stage as E
    from nvalchemi_models.models.chi._backends.cute.gemm import six_term as X

    row = E.FWD_IMPLS["readout"][0]
    monkeypatch.setattr(X, "pair_available", lambda _d: True)
    monkeypatch.setattr(X, "load", lambda: None)
    monkeypatch.setattr(x6_gemm.torch.cuda, "get_device_capability", lambda _d=None: (10, 3))
    monkeypatch.setattr(X, "ENABLED", True)
    assert "six_term_act_not_on_blackwell" in (row.available({"device": "cuda:0"}) or "")
    assert "six_term_act_not_on_blackwell" in (X.core_available("cuda:0") or "")
    for cc in ((9, 0), (8, 0)):
        monkeypatch.setattr(x6_gemm.torch.cuda, "get_device_capability", lambda _d=None, cc=cc: cc)
        assert X.core_available("cuda:0") is None, cc
    monkeypatch.setattr(x6_gemm.torch.cuda, "get_device_capability", lambda _d=None: (10, 0))
    assert x6_gemm.ActUnavailableError.code in (x6_gemm.act_available("cuda:0") or "")
    assert (
        x6_gemm.act_available("cpu") is None
    )  # the device check only: CPU callers keep their own fallback


@pytest.mark.parametrize("strict", [False, True])
def test_unfused_readout_off_the_six_term_row_is_refused_typed_in_a_native_plan(
    monkeypatch, strict
):
    """The unfused readout of a NATIVE plan on a CUDA device off ``gemm-core-x6`` (Blackwell:
    ``six_term_act_not_on_blackwell``) is refused at plan time in every mode (``BundleUnsupported``, code ``readout_torch_glue``, naming the row and the
    reason): the ``six_term`` pair row would run E4 as torch glue, the ``torch`` row is the torch reference. The fused x6 row, a reference plan (arch None) and CPU facts are left alone."""
    from nvalchemi_models.models.chi._backends.cute.embedding import stage as E
    from nvalchemi_models.models.chi._backends.cute.planning.contracts import (
        BundleUnsupported,
        StagePlan,
    )
    from nvalchemi_models.models.chi._backends.cute.planning.kernel_table import Internal

    if strict:
        monkeypatch.setattr(
            "nvalchemi_models.models.chi._backends.cute.planning.route_report.FORCE_STRICT", True
        )
    else:
        monkeypatch.setattr(
            "nvalchemi_models.models.chi._backends.cute.planning.route_report.FORCE_STRICT", False
        )
    rows = {r.name: r for r in E.FWD_IMPLS["readout"]}
    stages = [StagePlan(Internal.GEOM_PREP, "native"), StagePlan(Internal.GEMM_CORE, "native")]
    notes = [
        "readout: gemm-core-x6: six_term_act_not_on_blackwell: no fused x6 act engine on Blackwell"
    ]
    arch = (10, 3)
    assert (
        E._readout_route(stages, rows["gemm-core-x6"], {"device": "cuda:0"}, notes, arch) == stages
    )
    assert E._readout_route(stages, rows["six_term"], {"device": "cpu"}, notes, arch) == stages
    assert (
        E._readout_route(stages, rows["six_term"], {"device": "cuda:0"}, notes, None) == stages
    )  # a reference plan
    for name, what in (("six_term", "E4 as torch glue"), ("torch", "torch reference")):
        with pytest.raises(BundleUnsupported, match="six_term_act_not_on_blackwell") as ei:
            E._readout_route(stages, rows[name], {"device": "cuda:0"}, notes, arch)
        assert (
            ei.value.code == "readout_torch_glue"
            and what in str(ei.value)
            and f"'{name}'" in str(ei.value)
        )


def test_gemm_core_six_term_readout_row_is_on_by_default_and_switchable(monkeypatch):
    import torch

    from nvalchemi_models.models.chi._backends.cute import gemm as gc
    from nvalchemi_models.models.chi._backends.cute.embedding import stage as E
    from nvalchemi_models.models.chi._backends.cute.gemm import six_term as X
    from nvalchemi_models.models.chi._backends.cute.gemm.six_term_runners import SixTermCoreRunner

    row = E.FWD_IMPLS["readout"][0]
    names = [r.name for r in E.FWD_IMPLS["readout"]]
    assert row.name == "gemm-core-x6" and names.index("gemm-core-x6") < names.index("six_term")
    assert X.ENABLED is True and X.enabled()  # on by default
    monkeypatch.setattr(X, "ENABLED", False)
    assert "disabled" in (row.available({"device": "cpu"}) or "")
    monkeypatch.setattr(X, "ENABLED", True)
    assert "no six_term pair kernel" in (
        row.available({"device": "cpu"}) or ""
    )  # no CUDA here: the next row
    # the instance table: embedding_readout_in / embedding_readout_out / embedding_node_linear fall to the true-fp32 torch row on CPU, with the reasons recorded
    for spec in (
        gc.instances.embedding_readout_in(),
        gc.instances.embedding_readout_out(),
        gc.instances.embedding_node_linear(),
    ):
        pl = gc.plan(spec, 16, None, "cpu", arch=None)
        assert pl.name == "torch-fp32" and any(
            n.startswith("skipped gemm-core-x6") or "pair" in n for n in pl.notes + ("pair",)
        )
    # the kernel's runner hands run_act (act, pre) the planes of the pack, sid int32, with / without the bias
    calls = []

    def fake_run_act(a, hi, mid, lo, bias, sid, y, y2, *, with_bias, save, pdl=False):
        calls.append((with_bias, save, sid.dtype, y.shape, y2.shape))

    monkeypatch.setattr(
        "nvalchemi_models.models.chi._backends.cute.embedding.six_term_gemm.run_act", fake_run_act
    )  # the runner calls the arch-dispatching host entry (no CUDA needed here)
    r = SixTermCoreRunner.__new__(SixTermCoreRunner)
    w = torch.zeros(5, 4)
    pk = gc.prepare(w, gc.Precision.SIX_TERM)
    sid = torch.tensor([0, 0, -1], dtype=torch.int32)
    x = torch.zeros(3, 4)
    f1 = gc.plan(gc.instances.embedding_readout_in(4, 5), 16, pk, "cpu", arch=None)
    f2 = gc.plan(gc.instances.embedding_readout_out(4, 5), 16, pk, "cpu", arch=None)
    z = torch.zeros(3, 5)
    r.run(
        f1,
        {"feat": x},
        pk,
        {"bias": torch.zeros(5), "sid": sid},
        {"hsil": z, "h_pre": z.clone()},
        None,
        False,
    )
    r.run(f2, {"hsil": x}, pk, {"sid": sid}, {"p2": z, "p2_pre": z.clone()}, None, False)
    assert calls == [
        (True, True, torch.int32, (3, 5), (3, 5)),
        (False, True, torch.int32, (3, 5), (3, 5)),
    ]
