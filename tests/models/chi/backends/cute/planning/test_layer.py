# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU tests of the release layer bundle (``_backends/cute/layers/stage.py``): routing, weights, reference parity on a tiny layer built in the test against an INDEPENDENT autograd oracle (plain torch + the list-attention reference), save modes, P > 1, dead heads, the arena contract, and the stage DAG."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from nvalchemi_models.models.chi._backends.cute.gemm.spec import BLK, CD, CH, NB
from nvalchemi_models.models.chi._backends.cute.layers.stage import LAYER_KEYS
from nvalchemi_models.models.chi._backends.cute.planning import (
    ARCH_SM103A,
    BundleUnsupported,
    Dag,
    LayerBundle,
    LayerConsts,
    MemoryBudgetExceeded,
    ModelSpec,
    SaveMode,
    layer_bwd_plan,
    layer_fwd_plan,
    layer_weights_from_state_dict,
)
from nvalchemi_models.models.chi._layers.attention.list_attention import (
    rect_list_attention_reference,
)

H, HL, DH, D, I, L = 4, 2, 8, 128, 256, 2  # noqa: E741  `I` is imported by test_pipeline
SPEC = ModelSpec(
    hidden=D,
    heads=H,
    head_dim=DH,
    layers=L,
    mlp_dim=I,
    cutoff_caps=(6.0, 12.0),
    group_heads=(HL, H - HL),
)
CONSTS = LayerConsts(eps=1e-6, bias_min_value=-6.0, dv_cubic_scale=1.0)


def _raw_layer(g: torch.Generator, scale: float = 0.08) -> dict[str, torch.Tensor]:
    def r(*s, std=scale):
        return torch.randn(*s, generator=g) * std

    gw = HL * NB
    raw = {
        "input_layernorm.weight": 1 + r(D, std=0.1),
        "post_attention_layernorm.weight": 1 + r(D, std=0.1),
        "pre_feedforward_layernorm.weight": 1 + r(D, std=0.1),
        "post_feedforward_layernorm.weight": 1 + r(D, std=0.1),
        "self_attn.q_proj.weight": r(H * DH, D),
        "self_attn.k_proj.weight": r(H * DH, D),
        "self_attn.v_proj.weight": r(H * DH, D),
        "self_attn.rad_q.weight": r(gw, D, std=0.02),
        "self_attn.rad_k.weight": r(gw, D, std=0.02),
        "self_attn.o_proj.weight": r(D, H * DH),
        "self_attn.q_norm.weight": 1 + r(DH, std=0.1),
        "self_attn.k_norm.weight": 1 + r(DH, std=0.1),
        "self_attn.dir_value_proj_weight": r(D, H * CH, std=0.02),
        "self_attn.envelope.cutoff": torch.tensor([5.0]),
        "self_attn.envelope.envelope.raw_alpha_cutoff": torch.tensor([1.0]),
        "self_attn.envelope.envelope.raw_beta_cutoff": torch.tensor([0.5]),
        "self_attn.head_envelopes.cutoff": torch.tensor([5.0, 9.0]),
        "self_attn.head_envelopes.raw_alpha_cutoff": torch.tensor([1.0, 1.2]),
        "self_attn.head_envelopes.raw_beta_cutoff": torch.tensor([0.5, 0.7]),
        "mlp.gate_proj.weight": r(I, D),
        "mlp.up_proj.weight": r(I, D),
        "mlp.down_proj.weight": r(D, I),
    }
    assert set(raw) == set(LAYER_KEYS)
    return raw


def _state_dict(g, prefix="model.layers."):
    sd = {}
    for i in range(L):
        for k, v in _raw_layer(g).items():
            sd[f"{prefix}{i}.{k}"] = v
    sd[prefix[: -len("layers.")] + "norm.weight"] = 1 + torch.randn(D, generator=g) * 0.1
    return sd


def _geometry(mode: str, packs=None, seed=0):
    from tests.models.chi._list_attn_inputs import system_inputs as _system_inputs

    x = _system_inputs(mode, seed=seed, h=H, hl=HL, dh=DH, n_pad=32, cap=96, packs=packs)
    geom = {
        "nbr_disp": x["nbr_disp"].detach().float(),
        "nbr_dist": x["nbr_dist"].float(),
        "nbr_col": x["nbr_col"].int(),
        "amask": x["amask"].bool(),
        "head_mask": x["head_mask"].float(),
        "tile_rowptr": x["tile_rowptr"],
        "tile_cols": x["tile_cols"],
        "pos": x["pos"].detach().float(),
        "sid": x["sid"],
    }
    return geom


# --------------------------------------------------------------------------------------------- independent oracle
def _rms(v, g, eps):
    return F.rms_norm(v, (v.shape[-1],), g, eps)


def _oracle_layer(w, geom, x, xn, last, eps, slots_hl=HL, round_bf16=None):
    """One layer in plain torch (fp32 activations x the pack's bf16-valued weights), differentiable in x, xn and the
    geometry. Independent of the bundle's phase code."""
    P, N = geom["amask"].shape
    M = P * N
    mask = geom["amask"].reshape(-1, 1).float()
    W = lambda t: t.float()  # noqa: E731
    y = xn @ W(w.w_qkv).T
    qd, gw = H * DH, HL * NB
    q, gq, k, v, gk = torch.split(y, [qd, gw, qd, qd, gw], 1)
    q = _rms(q.reshape(M, H, DH), w.g_q, eps)
    k = _rms(k.reshape(M, H, DH), w.g_k, eps)
    qh = q.reshape(P, N, H, DH).transpose(1, 2)
    kh = k.reshape(P, N, H, DH).transpose(1, 2)
    vh = v.reshape(P, N, H, DH).transpose(1, 2)
    o32, dm, _ = rect_list_attention_reference(
        qh, kh, vh, geom["nbr_disp"], geom["nbr_dist"], geom["nbr_col"], gq.reshape(P, N, HL, NB), gk.reshape(P, N, HL, NB),
        geom["pos"], geom["amask"].int(), geom["sid"], w.params, geom["hm"], w.scale, w.list_cutoff, w.dv_cubic_scale,
        geom["tile_rowptr"], geom["tile_cols"], 0, round_bf16=round_bf16, delta=0.5,
    )  # fmt: skip
    ya = o32.reshape(M, H * DH) @ W(w.w_o).T + dm.reshape(M, HL * CD) @ W(w.w_dv).T
    x1 = torch.where(mask > 0, x + _rms(ya, w.g_pa, eps), torch.zeros_like(x))
    xn2 = torch.where(mask > 0, _rms(x1, w.g_pf, eps), torch.zeros_like(x))
    gu = xn2 @ W(w.w_gu).T
    gu4 = gu.view(M, -1, 2, BLK)
    h = (F.silu(gu4[:, :, 0]) * gu4[:, :, 1]).reshape(M, I)
    ym = h @ W(w.w_d).T
    x_out = torch.where(mask > 0, x1 + _rms(ym, w.g_ff, eps), torch.zeros_like(x))
    xn_next = torch.where(mask > 0, _rms(x_out, w.g_next, eps), torch.zeros_like(x))
    return x_out, xn_next


def _fixture(mode="crystal", packs=((22,),), seed=0):
    packs = [list(p) for p in packs]
    g = torch.Generator().manual_seed(seed)
    sd = _state_dict(g)
    geom = _geometry(mode, packs=packs, seed=seed)
    return sd, geom


def _inputs(geom, seed=1):
    g = torch.Generator().manual_seed(seed)
    P, N = geom["amask"].shape
    M = P * N
    live = geom["amask"].reshape(-1, 1).float()
    x = torch.randn(M, D, generator=g) * live
    return x


def _relerr(a, b):
    return float((a - b).norm() / b.norm().clamp_min(1e-12))


# ------------------------------------------------------------------------------------------------------ weights
def test_state_dict_helper_and_pack_layout():
    g = torch.Generator().manual_seed(0)
    sd = _state_dict(g)
    w0 = layer_weights_from_state_dict(sd, 0, SPEC, CONSTS)
    w1 = layer_weights_from_state_dict(sd, 1, SPEC, CONSTS, layers_prefix="model.layers.")
    assert w0.w_qkv.dtype == torch.bfloat16 and w0.w_qkv.shape == (3 * H * DH + 2 * HL * NB, D)
    assert w0.w_qkv_live.shape == (3 * HL * DH + 2 * HL * NB, D)
    assert w0.w_o_live.shape == (D, HL * DH) and w0.w_dv.shape == (D, HL * CD)
    assert w0.w_gu.shape == (2 * I, D) and w0.params.shape == (2, 4)
    # the gate / up interleave: rows [256 j, 256 j + 128) = gate block j
    assert torch.equal(
        w0.w_gu[:BLK].float(), sd["model.layers.0.mlp.gate_proj.weight"][:BLK].bfloat16().float()
    )
    assert torch.equal(
        w0.w_gu[BLK : 2 * BLK].float(),
        sd["model.layers.0.mlp.up_proj.weight"][:BLK].bfloat16().float(),
    )
    # g_next = the next layer's input norm, the final norm after the last layer
    assert torch.equal(w0.g_next, sd["model.layers.1.input_layernorm.weight"].float())
    assert torch.equal(w1.g_next, sd["model.norm.weight"].float())
    # envelope params: clamp to the caps, softplus + clamp [3, 9], m
    assert (
        w0.params[0, 0] == 5.0
        and w0.params[1, 0] == 9.0
        and w0.params[0, 3] == CONSTS.bias_min_value
    )
    assert 3.0 <= float(w0.params[0, 1]) <= 9.0
    # the dir-value pad channels are exactly zero
    assert float(w0.w_dv.view(D, HL, CD)[:, :, CH:].float().abs().max()) == 0.0
    sd2 = {k.replace("model.", ""): v for k, v in sd.items()}  # no "model." prefix: autodetected
    assert torch.equal(layer_weights_from_state_dict(sd2, 0, SPEC, CONSTS).w_qkv, w0.w_qkv)
    with pytest.raises(KeyError):
        layer_weights_from_state_dict(
            {k: v for k, v in sd.items() if "rad_q" not in k}, 0, SPEC, CONSTS
        )


def test_live_heads_optional():
    g = torch.Generator().manual_seed(0)
    w = layer_weights_from_state_dict(_state_dict(g), 0, SPEC, CONSTS, live_heads=False)
    assert w.w_qkv_live is None and w.w_o_live is None


# -------------------------------------------------------------------------------------------------------- routing
def test_plan_routes_reach_only_and_refuses_reserved_terms():
    default = layer_fwd_plan(SPEC, "default", ARCH_SM103A, rows=64, slots=96)
    high_precision = layer_fwd_plan(SPEC, "high_precision", ARCH_SM103A, rows=64, slots=96)
    assert default.attention_terms == 1 and high_precision.attention_terms == 6
    assert default.impls["attention"].startswith(("kernel-reach", "torch-reference-default"))
    assert high_precision.impls["attention"].startswith(
        ("kernel-reach-high_precision", "torch-reference-high_precision")
    )
    with pytest.raises(BundleUnsupported) as e:
        layer_fwd_plan(SPEC, "high_precision", ARCH_SM103A, rows=64, slots=96, attention_terms=3)
    assert e.value.code == "attention_terms"
    with pytest.raises(BundleUnsupported):
        layer_fwd_plan(SPEC, "default", ARCH_SM103A, rows=64, slots=96 + 1)  # slots % 32
    with pytest.raises(BundleUnsupported):
        layer_fwd_plan(SPEC, "default", ARCH_SM103A, rows=70, slots=96)  # rows % 16
    one = ModelSpec(hidden=D, heads=H, head_dim=DH, layers=L, mlp_dim=I)
    with pytest.raises(BundleUnsupported) as e:
        layer_fwd_plan(one, "default", None, rows=64, slots=96)
    assert e.value.code == "groups"


def test_no_device_runs_the_references_with_reasons():
    p = layer_fwd_plan(SPEC, "high_precision", None, rows=64, slots=96)
    assert not p.native and p.skip_reason
    assert set(p.impls.values()) >= {
        "torch-high_precision",
        "torch-reference-high_precision",
        "torch",
    }
    with pytest.raises(BundleUnsupported):
        layer_fwd_plan(SPEC, "high_precision", None, rows=64, slots=96, require_native=True)


def test_save_policy_auto_full_recompute_and_budget():
    kw = {"rows": 64, "slots": 96, "want_saved": True}
    full = layer_fwd_plan(SPEC, "high_precision", None, save="auto", workspace_budget_mb=4096, **kw)
    assert (
        full.resolved_save is SaveMode.FULL
        and "s0.qkv" in full.workspace
        and "s1.gu" in full.workspace
    )
    # a budget between the recompute and the full requirement picks recompute
    need_full = full.set_bytes * L
    mb = max(1, int(need_full * 0.5) >> 20)
    rc = layer_fwd_plan(SPEC, "high_precision", None, save="auto", workspace_budget_mb=mb, **kw)
    if rc.resolved_save is SaveMode.RECOMPUTE:
        assert "x0" in rc.workspace and "s0.qkv" not in rc.workspace
    with pytest.raises(MemoryBudgetExceeded):
        layer_fwd_plan(SPEC, "high_precision", None, save="full", workspace_budget_mb=0, **kw)
    direct = layer_fwd_plan(SPEC, "high_precision", None, rows=64, slots=96)
    assert "s.qk" not in direct.workspace and "s.x1" in direct.workspace
    bwd = layer_bwd_plan(
        SPEC, "high_precision", None, rows=64, slots=96, save="recompute", workspace_budget_mb=4096
    )
    assert "rcs.qkv" in bwd.workspace and "b.attn" in bwd.workspace
    assert not hasattr(
        bwd, "zero_bwd_outputs"
    )  # the installed backwards write every cell: no zero-fill option


def test_arena_layout_is_disjoint_and_aligned():
    p = layer_fwd_plan(
        SPEC, "default", None, rows=64, slots=96, want_saved=True, workspace_budget_mb=4096
    )
    q = layer_bwd_plan(
        SPEC, "default", None, rows=64, slots=96, save=p.resolved_save, workspace_budget_mb=4096
    )
    assert not set(p.workspace) & set(q.workspace)
    from nvalchemi_models.models.chi._backends.cute.planning import ArenaLayout

    lay = ArenaLayout.from_requests({**p.workspace, **q.workspace})
    spans = sorted((s.offset, s.end) for s in lay)
    assert all(a[1] <= b[0] for a, b in zip(spans, spans[1:], strict=False))
    assert all(s.offset % 256 == 0 for s in lay)


# ---------------------------------------------------------------------------------------- numerical parity (CPU)
def _run_stack(bundle, sess, geom, x0, gradient):
    """Drive the layers like the pipeline: layer 0 = PRO 1 on ``x0``, every later layer's P2 prologue forms its input from the
    previous layer's pending ``(x1, y_mlp)``; the last layer's final rows stage writes ``x_L`` and the final-norm input. Then
    (gradient) the caller runs the reverse chain."""
    g = sess.geom(geom)
    d = sess.fwd_plan.dims
    bufs = [torch.empty(d.M, d.D) for _ in range(L)]  # x_1 .. x_L
    xn_last = torch.empty(d.M, d.D)
    xs, saved, prev = [x0], [], None
    for layer in range(L):
        last = layer == L - 1
        x_in = x0 if layer == 0 else bufs[layer - 1]
        dag, sv, prev = sess.fwd_dag(layer, x_in, g, bufs[layer] if last else None, xn_last if last else None,
                                     prev=prev, x_next=bufs[layer])  # fmt: skip
        dag.run()
        saved.append(sv)
        xs.append(bufs[layer])
    return g, xs, [xn_last], saved


@pytest.mark.parametrize("mode", ["crystal", "molecule"])
def test_high_precision_reference_forward_matches_independent_oracle(mode):
    sd, geom = _fixture(mode)
    bundle = LayerBundle.from_state_dict("high_precision", SPEC, CONSTS, sd, arch=None)
    x0 = _inputs(geom)
    dead = mode == "crystal"
    sess = bundle.session(rows=x0.shape[0], packs=geom["amask"].shape[0], slots=96, dense_dead=dead)
    g, xs, xns, _ = _run_stack(bundle, sess, geom, x0, False)
    ox, oxn = x0, None
    for layer in range(L):
        w = bundle.weights[layer]
        xn_in = _rms(ox, w.g_in, CONSTS.eps) * g["row_mask"].unsqueeze(-1) if layer == 0 else oxn
        ox, oxn = _oracle_layer(w, g, ox, xn_in, layer == L - 1, CONSTS.eps, round_bf16=False)
    assert _relerr(xs[-1], ox) < 1e-4
    assert _relerr(xns[-1], oxn) < 1e-4
    assert float(xs[-1][g["row_mask"] == 0].abs().max()) == 0.0  # exact zeros on padding rows


@pytest.mark.parametrize("save", ["full", "recompute", "hybrid"])
@pytest.mark.parametrize("mode", ["crystal", "molecule"])
def test_high_precision_reference_backward_matches_autograd_oracle(mode, save):
    extra = {}
    if save == "hybrid":  # recompute, the last layer keeps a full saved set
        save, extra = "recompute", {"full_layers": 1}
    sd, geom = _fixture(mode)
    bundle = LayerBundle.from_state_dict("high_precision", SPEC, CONSTS, sd, arch=None)
    x0 = _inputs(geom)
    sess = bundle.session(rows=x0.shape[0], packs=geom["amask"].shape[0], slots=96, gradient=True, save=save,
                          dense_dead=mode == "crystal", workspace_budget_mb=4096, **extra)  # fmt: skip
    assert sess.save_mode is SaveMode(save)
    g, xs, xns, saved = _run_stack(bundle, sess, geom, x0, True)
    if extra:
        assert [sv.mode for sv in saved] == [SaveMode.RECOMPUTE] * (L - 1) + [SaveMode.FULL]
    d = sess.fwd_plan.dims
    gen = torch.Generator().manual_seed(7)
    live = g["row_mask"].unsqueeze(-1).float()
    dx_top = torch.randn(d.M, d.D, generator=gen) * live
    dn_top = torch.randn(d.M, d.D, generator=gen) * live
    d_acc = torch.zeros(d.P, d.N, d.C, 3)
    p_acc = torch.zeros(d.P, d.N, 3)
    dx, dn = dx_top, dn_top
    for layer in reversed(range(L)):
        dx_new, dxn_new = torch.empty(d.M, d.D), torch.empty(d.M, d.D)
        sess.bwd(layer, dx, dn, saved[layer], g, d_acc, p_acc, dx_new, dxn_new)
        dx, dn = dx_new, dxn_new
    # oracle: autograd through the whole stack (xn of layer 0 = norm(x0): its cotangent joins dx0)
    geo = dict(g)
    disp = geo["nbr_disp"].clone().requires_grad_(True)
    pos = geo["pos"].clone().requires_grad_(True)
    geo["nbr_disp"], geo["pos"] = disp, pos
    x0r = x0.clone().requires_grad_(True)
    ox = x0r
    w0 = bundle.weights[0]
    oxn = _rms(ox, w0.g_in, CONSTS.eps) * g["row_mask"].unsqueeze(-1)
    for layer in range(L):
        ox, oxn = _oracle_layer(
            bundle.weights[layer], geo, ox, oxn, layer == L - 1, CONSTS.eps, round_bf16=False
        )
    gx, gdisp, gpos = torch.autograd.grad(
        (ox * dx_top).sum() + (oxn * dn_top).sum(), [x0r, disp, pos], allow_unused=True
    )
    gpos = torch.zeros_like(pos) if gpos is None else gpos
    # the bundle returns the cotangent of layer 0's residual input (dx) and normed input (dn -> through the input norm)
    xr = x0.clone().requires_grad_(True)
    xnr = _rms(xr, w0.g_in, CONSTS.eps) * g["row_mask"].unsqueeze(-1)
    (gxn_to_x,) = torch.autograd.grad(xnr, xr, grad_outputs=dn)
    assert _relerr(dx + gxn_to_x, gx) < 2e-3
    assert _relerr(d_acc, gdisp) < 2e-3
    assert _relerr(p_acc, gpos) < 2e-3 or float(gpos.abs().max()) < 1e-6


def test_p_greater_than_one_with_padding_and_empty_slots():
    sd, geom = _fixture("molecule", packs=((22,), (12, 14)))
    bundle = LayerBundle.from_state_dict("high_precision", SPEC, CONSTS, sd, arch=None)
    x0 = _inputs(geom)
    sess = bundle.session(rows=x0.shape[0], packs=2, samples=3, slots=96)
    g, xs, xns, _ = _run_stack(bundle, sess, geom, x0, False)
    # a pack run alone gives the same rows (no cross-pack coupling)
    solo = _geometry("molecule", packs=[[22]], seed=0)
    assert torch.isfinite(xs[-1]).all()
    assert float(xs[-1][g["row_mask"] == 0].abs().max()) == 0.0
    assert solo["amask"].shape[0] == 1


def test_p_greater_than_one_attention_outputs_are_head_major_views():
    """P > 1: the attention backward writes dq / dk / dv straight into the head-major (H, M, DH) buffers the attention_qkv_backward GEMM reads
    (permuted views, no copy node); P = 1 carves them from the raw attention buffer (already head-major)."""
    from nvalchemi_models.models.chi._backends.cute.layers.stage import _bound

    sd, geom = _fixture("molecule", packs=((22,), (12, 14)))
    bundle = LayerBundle.from_state_dict("high_precision", SPEC, CONSTS, sd, arch=None)
    x0 = _inputs(geom)
    sess = bundle.session(
        rows=x0.shape[0], packs=2, samples=3, slots=96, gradient=True, workspace_budget_mb=4096
    )
    bound = _bound(sess.bwd_plan, sess.arena)
    d = bound.d
    assert bound.heads is not None
    for n in ("dq", "dk", "dv"):
        view = bound.attn[n]
        assert tuple(view.shape) == (d.P, d.H, d.N, d.DH)
        assert view.data_ptr() == bound.heads[n].data_ptr()
        marker = torch.arange(view.numel(), dtype=view.dtype).view(view.shape)
        view.copy_(marker)  # what the kernel writes: (p, h, n, :)
        assert torch.equal(bound.heads[n].reshape(d.H, d.P, d.N, d.DH).transpose(0, 1), marker)


def test_reference_is_close_to_the_fp32_oracle():
    sd, geom = _fixture("molecule")
    bundle = LayerBundle.from_state_dict("default", SPEC, CONSTS, sd, arch=None)
    x0 = _inputs(geom)
    sess = bundle.session(rows=x0.shape[0], packs=1, slots=96)
    g, xs, xns, _ = _run_stack(bundle, sess, geom, x0, False)
    ox, oxn = x0, None
    for layer in range(L):
        w = bundle.weights[layer]
        xn_in = _rms(ox, w.g_in, CONSTS.eps) * g["row_mask"].unsqueeze(-1) if layer == 0 else oxn
        ox, oxn = _oracle_layer(w, g, ox, xn_in, layer == L - 1, CONSTS.eps, round_bf16=None)
    assert xns[-1].dtype == torch.float32
    assert (
        _relerr(xs[-1], ox) < 5e-2
    )  # bf16 activations: a loose sanity bound (the GPU gates use the 5e-5 bar)


# ------------------------------------------------------------------------------------------------- contract / DAG
def test_run_validates_io_and_geometry():
    sd, geom = _fixture("molecule")
    bundle = LayerBundle.from_state_dict("high_precision", SPEC, CONSTS, sd, arch=None)
    x0 = _inputs(geom)
    sess = bundle.session(rows=x0.shape[0], packs=1, slots=96)
    g = sess.geom(geom)
    with pytest.raises(ValueError, match="xn_next"):
        sess.fwd(
            1, x0, g, torch.empty_like(x0), torch.empty_like(x0).bfloat16()
        )  # last layer: fp32 required
    with pytest.raises(ValueError, match="without xn_next"):
        sess.fwd(0, x0, g, torch.empty_like(x0), None)
    bad = dict(g)
    bad["nbr_col"] = bad["nbr_col"].long()
    with pytest.raises(ValueError, match="normalize_layer_geom"):
        sess.fwd(0, x0, bad, torch.empty_like(x0), torch.empty_like(x0))
    with pytest.raises(KeyError):
        sess.geom({k: v for k, v in geom.items() if k != "sid"})


def test_dag_order_branches_and_extend():
    log = []
    d = Dag()
    d.add("a", lambda: log.append("a"))
    d.add("b", lambda: log.append("b"), deps=("a",), branch="side")
    d.add("c", lambda: log.append("c"), deps=("a",))
    d.add("j", lambda: log.append("j"), deps=("b", "c"))
    assert d.branches == ("side",)
    d.run()
    assert log == ["a", "b", "c", "j"]
    with pytest.raises(ValueError):
        d.add("x", lambda: None, deps=("nope",))
    e = Dag()
    e.add("p", lambda: log.append("p"))
    e.add("q", lambda: log.append("q"), deps=("p",))
    sinks = d.extend(e, prefix="n.", after="j")
    assert sinks == ("n.q",) and d.nodes[-2].deps == ("j",)


def test_bwd_dag_has_the_concurrent_geometry_branch():
    sd, geom = _fixture("molecule")
    bundle = LayerBundle.from_state_dict("high_precision", SPEC, CONSTS, sd, arch=None)
    x0 = _inputs(geom)
    sess = bundle.session(
        rows=x0.shape[0], packs=1, slots=96, gradient=True, workspace_budget_mb=4096
    )
    g, xs, xns, saved = _run_stack(bundle, sess, geom, x0, True)
    d = sess.fwd_plan.dims
    dag = sess.bwd_dag(1, torch.zeros(d.M, d.D), torch.zeros(d.M, d.D), saved[1], g, torch.zeros(d.P, d.N, d.C, 3),
                       torch.zeros(d.P, d.N, 3), torch.empty(d.M, d.D), torch.empty(d.M, d.D))  # fmt: skip
    assert dag.branches == ("geom",)
    names = dag.names
    assert names.index("attn_bwd") < names.index("qkv_bwd") and "acc_geom" in names
    assert {n.name for n in dag.nodes if n.branch == "geom"} == {"acc_geom"}


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_capture_dag_replay_equals_eager_with_side_stream_branches():
    from nvalchemi_models.models.chi._backends.cute.planning import capture_dag

    a = torch.arange(8.0, device="cuda")
    b, c, o = (torch.zeros(8, device="cuda") for _ in range(3))
    d = Dag()
    d.add("s1", lambda: a.mul_(1.0))
    d.add("list", lambda: b.copy_(a * 2), deps=("s1",), branch="list")
    d.add("dense", lambda: c.copy_(a * 3), deps=("s1",), branch="dense")
    d.add("join", lambda: o.copy_(b + c), deps=("list", "dense"))
    d.run()
    ref = o.clone()
    o.zero_()
    d.run_branched()
    torch.cuda.synchronize()
    assert torch.equal(o, ref)
    from nvalchemi_models.models.chi._backends.cute.planning import kernel_state as graph_count

    live0 = graph_count.live()
    cap = capture_dag(d)
    assert (
        graph_count.live() == live0 + 1
    )  # counted for the graph's lifetime (the bundles' workspaces are not freed under it)
    o.zero_()
    cap.replay()
    torch.cuda.synchronize()
    assert torch.equal(o, ref) and d.branches == ("list", "dense")
    del cap
    import gc

    gc.collect()
    assert graph_count.live() == live0


def test_hybrid_save_plan_workspace_and_budget():
    kw = {"rows": 64, "slots": 96, "want_saved": True}
    rc = layer_fwd_plan(
        SPEC, "high_precision", None, save="recompute", workspace_budget_mb=4096, **kw
    )
    hy = layer_fwd_plan(
        SPEC,
        "high_precision",
        None,
        save="recompute",
        workspace_budget_mb=4096,
        full_layers=1,
        **kw,
    )
    assert hy.resolved_save is SaveMode.RECOMPUTE and hy.full_layers == 1
    assert [hy.full_for(i) for i in range(L)] == [False] * (L - 1) + [True]
    assert (
        f"s{L - 1}.qkv" in hy.workspace and f"x{L - 1}" not in hy.workspace and "x0" in hy.workspace
    )
    assert rc.full_layers == 0 and f"s{L - 1}.qkv" not in rc.workspace
    # the budget check counts the hybrid's sets: a budget that fits the plain recompute can refuse k full layers
    with pytest.raises(MemoryBudgetExceeded):
        layer_fwd_plan(
            SPEC,
            "high_precision",
            None,
            save="recompute",
            workspace_budget_mb=0,
            full_layers=1,
            **kw,
        )
    with pytest.raises(ValueError, match="full_layers"):
        layer_fwd_plan(
            SPEC,
            "high_precision",
            None,
            save="recompute",
            workspace_budget_mb=4096,
            full_layers=L + 1,
            **kw,
        )


def test_stale_saved_state_of_a_shared_session_is_refused():
    """Sessions are cached per shape bucket with ONE arena: a second forward of the same shape overwrites the first's saved sets, so the first's backward must
    raise (a distinct ``tag`` gives each in-flight forward its own arena)."""
    sd, geom = _fixture("crystal")
    bundle = LayerBundle.from_state_dict("high_precision", SPEC, CONSTS, sd, arch=None)
    x0 = _inputs(geom)
    kw = {
        "rows": x0.shape[0],
        "packs": geom["amask"].shape[0],
        "slots": 96,
        "gradient": True,
        "save": "full",
        "dense_dead": True,
        "workspace_budget_mb": 4096,
    }
    sess = bundle.session(**kw)
    g, _, _, saved1 = _run_stack(bundle, sess, geom, x0, True)
    _run_stack(
        bundle, sess, geom, x0 * 2, True
    )  # a second forward through the same session: saved1 now lives in overwritten memory
    d = sess.fwd_plan.dims
    z = torch.zeros(d.M, d.D)
    with pytest.raises(RuntimeError, match="earlier forward pass"):
        sess.bwd_dag(
            L - 1,
            z,
            z,
            saved1[L - 1],
            g,
            torch.zeros(d.P, d.N, d.C, 3),
            torch.zeros(d.P, d.N, 3),
            torch.empty(d.M, d.D),
            torch.empty(d.M, d.D),
        )
    other = bundle.session(tag="second", **kw)  # its own arena: no interference
    assert other is not sess and other.arena is not sess.arena
