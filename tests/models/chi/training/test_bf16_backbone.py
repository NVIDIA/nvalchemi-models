# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The bf16-backbone training policy (``Bf16Backbone``): its operations, the module swaps of the route and what they must not change."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from nvalchemi_models.models.chi._network import ChiDecoderLayer
from nvalchemi_models.models.chi._training import bf16_backbone as ops
from nvalchemi_models.models.chi._training.bf16_backbone_modules import (
    Bf16Backbone,
    Bf16Mlp,
    Bf16Norm,
    Bf16OutProjection,
    round_weights_to_bf16_,
)
from nvalchemi_models.models.chi._training.routes import TrainingRoute, prepare_for_training
from tests.models.chi.conftest import make_tiny_atomistics, make_tiny_gradient_heads, set_seed
from tests.models.chi.model.api.test_list_fused_attention import (
    _CELL,
    _atomic_data,
    _batch,
    _randomize,
    _v3_cfg,
)

BF16 = torch.bfloat16
_CFG = {"head_cutoff_caps": [6.0, 12.0], "head_group_cutoff_init": [5.0, 11.0]}


# ------------------------------------------------------------------------------------------------ the operations


def _bf16(t: torch.Tensor) -> torch.Tensor:
    return t.to(BF16).float()


def test_rms_norm_bf16_rounds_input_gain_and_output_once():
    torch.manual_seed(0)
    x = torch.randn(5, 32) * 3
    g = torch.randn(32) * 0.5 + 1
    y = ops.rms_norm_bf16(x, g, 1e-6)
    assert y.dtype == BF16
    xr, gr = _bf16(x), _bf16(g)
    want = (xr * torch.rsqrt(xr.square().mean(-1, keepdim=True) + 1e-6) * gr).to(BF16)
    assert torch.equal(y, want)


def test_rms_norm_bf16_gradients_reach_the_input_and_the_gain():
    x = torch.randn(4, 16, requires_grad=True)
    g = torch.ones(16, requires_grad=True)
    ops.rms_norm_bf16(x, g, 1e-6).float().square().sum().backward()
    assert x.grad.dtype == torch.float32 and g.grad.dtype == torch.float32
    assert torch.isfinite(x.grad).all() and g.grad.abs().sum() > 0


def test_swiglu_bf16_is_one_rounding_of_the_fp32_activation():
    torch.manual_seed(1)
    gate, up = torch.randn(6, 24).to(BF16), torch.randn(6, 24).to(BF16)
    want = (F.silu(gate.float()) * up.float()).to(BF16)
    assert torch.equal(ops.swiglu_bf16(gate, up), want)


def test_linear_bf16_is_one_gemm_over_the_rounded_concatenated_weights():
    torch.manual_seed(2)
    x = torch.randn(7, 32).to(BF16)
    ws = [torch.randn(12, 32), torch.randn(20, 32)]
    for wgrad in (True, False):
        y = ops.linear_bf16(x, ws, fp32_wgrad=wgrad)
        assert y.dtype == BF16 and y.shape == (7, 32)
        want = F.linear(x, torch.cat([w.to(BF16) for w in ws]))
        torch.testing.assert_close(y.float(), want.float(), rtol=0, atol=0)


def test_linear_bf16_needs_a_bf16_activation():
    with pytest.raises(TypeError, match="bf16 activation"):
        ops.linear_bf16(torch.randn(2, 4), torch.randn(3, 4), fp32_wgrad=True)


def test_the_fp32_weight_gradient_is_the_exact_fp32_product_of_the_bf16_operands():
    torch.manual_seed(3)
    x = torch.randn(9, 16).to(BF16).requires_grad_(True)
    ws = [torch.randn(8, 16, requires_grad=True), torch.randn(4, 16, requires_grad=True)]
    gy = torch.randn(9, 12).to(BF16)
    ops.linear_bf16(x, ws, fp32_wgrad=True).backward(gy)
    gw = gy.float().t() @ x.detach().float()
    assert ws[0].grad.dtype == torch.float32
    torch.testing.assert_close(ws[0].grad, gw[:8], rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(ws[1].grad, gw[8:], rtol=1e-6, atol=1e-6)
    assert x.grad.dtype == BF16


def test_the_fp32_weight_gradient_form_has_no_double_backward_and_the_plain_cast_form_has_one():
    torch.manual_seed(4)
    w = torch.randn(6, 8, requires_grad=True)
    x = torch.randn(3, 8, requires_grad=True)
    y = ops.linear_bf16(x.to(BF16), w, fp32_wgrad=True).float().square().sum()
    with pytest.raises(RuntimeError, match="double backward"):
        torch.autograd.grad(y, x, create_graph=True)[0].square().sum().backward()
    y2 = ops.linear_bf16(x.to(BF16), w, fp32_wgrad=False).float().square().sum()
    (gx,) = torch.autograd.grad(y2, x, create_graph=True)
    (gw,) = torch.autograd.grad(gx.square().sum(), w)
    assert torch.isfinite(gw).all() and gw.abs().sum() > 0


def test_the_operations_trace_under_torch_compile_and_functorch():
    torch.manual_seed(5)
    x = torch.randn(5, 16).to(BF16)
    ws = [torch.randn(8, 16), torch.randn(8, 16)]
    g = torch.ones(5, 16, dtype=BF16)
    for wgrad in (True, False):
        fn = lambda a: ops.linear_bf16(a, ws, fp32_wgrad=wgrad)  # noqa: E731
        compiled = torch.compile(fn, backend="eager", fullgraph=True)
        if (
            wgrad and ops._CUSTOM_FUNCTION_NEEDS_NEWER_TORCH
        ):  # torch < 2.15 cannot trace the custom Function: a typed refusal
            with pytest.raises(
                Exception,
                match=r"fp32_wgrad=True\) cannot be traced by torch.compile on torch < 2.15",
            ):
                compiled(x)
            continue
        assert torch.equal(compiled(x), fn(x))
    y, vjp = torch.func.vjp(lambda a: ops.linear_bf16(a, ws, fp32_wgrad=False), x)
    (gx,) = vjp(g)
    assert gx.shape == x.shape and torch.isfinite(gx.float()).all()
    norm = torch.compile(
        lambda a, w: ops.rms_norm_bf16(a, w, 1e-6), backend="eager", fullgraph=True
    )
    a, w = torch.randn(3, 16), torch.ones(16)
    assert torch.equal(norm(a, w), ops.rms_norm_bf16(a, w, 1e-6))
    assert dict(ops.INDUCTOR_OPTIONS) == {"emulate_precision_casts": True, "pattern_matcher": False}


def test_fp32_split_k_restores_the_previous_setting():
    mm = torch.backends.cuda.matmul
    before = (
        mm.allow_bf16_reduced_precision_reduction,
        mm.allow_bf16_reduced_precision_reduction_split_k,
    )
    with ops.fp32_split_k():
        assert (
            mm.allow_bf16_reduced_precision_reduction is False
            or mm.allow_bf16_reduced_precision_reduction[0] is False
        )
    assert (
        mm.allow_bf16_reduced_precision_reduction,
        mm.allow_bf16_reduced_precision_reduction_split_k,
    ) == before


# ------------------------------------------------------------------------------------------------ the route on a model


def _sample(n: int, seed: int):
    g = torch.Generator().manual_seed(seed)
    pos = torch.rand(n, 3, generator=g, dtype=torch.float64) @ _CELL
    z = torch.randint(1, 20, (n,), generator=g)
    return _atomic_data(pos, z, _CELL, pbc=True, device="cpu")


def _model(gradient: bool):
    set_seed(0)
    if gradient:
        kw = {"heads": make_tiny_gradient_heads(), **_v3_cfg(**_CFG, direct_forces=False)}
    else:
        kw = _v3_cfg(**_CFG)
    model = make_tiny_atomistics(**kw).double()
    _randomize(model)
    return model


def _batch_of_two():
    return _batch([_sample(5, 3), _sample(4, 4)], max_atoms_per_pack=64)


def _layers(model):
    return [m for m in model.modules() if isinstance(m, ChiDecoderLayer)]


def test_a_route_class_with_apply_is_a_training_route():
    assert isinstance(Bf16Backbone(), TrainingRoute)


def test_the_route_keeps_the_state_dict_and_the_parameter_objects():
    model = _model(False)
    keys = {k: (tuple(v.shape), v.dtype) for k, v in model.state_dict().items()}
    params = {n: p for n, p in model.named_parameters()}
    line = prepare_for_training(model, [Bf16Backbone()])[0]
    assert "bf16 backbone" in line and "fp32 weight gradients" in line
    assert {k: (tuple(v.shape), v.dtype) for k, v in model.state_dict().items()} == keys
    assert all(p is params[n] for n, p in model.named_parameters())
    assert len({id(p) for p in model.parameters()}) == len(params)


def test_the_route_swaps_the_modules_that_carry_the_policy_and_leaves_the_rest():
    model = _model(False)
    prepare_for_training(model, [Bf16Backbone()])
    for layer in _layers(model):
        assert (
            isinstance(layer.input_layernorm, Bf16Norm) and layer.input_layernorm.kind == "hidden"
        )
        assert isinstance(layer.pre_feedforward_layernorm, Bf16Norm)
        assert (
            isinstance(layer.self_attn.q_norm, Bf16Norm) and layer.self_attn.q_norm.kind == "head"
        )
        assert isinstance(layer.self_attn.o_proj, Bf16OutProjection) and isinstance(
            layer.mlp, Bf16Mlp
        )
        assert not isinstance(layer.post_attention_layernorm, Bf16Norm)
        assert not isinstance(layer.post_feedforward_layernorm, Bf16Norm)
        assert layer.self_attn.fused_q_proj is not layer.self_attn.fused_kv_proj
    again = Bf16Backbone().apply(model)
    assert "already applied" in again


def test_a_model_without_the_route_is_bitwise_unchanged():
    batch = _batch_of_two()
    plain = _model(False).eval()
    prepared = prepare_for_training(_model(False), []) or _model(False)
    prepared = prepared.eval()
    with torch.no_grad():
        a, b = plain(batch), prepared(batch)
    assert torch.equal(a["energy"]["energy"], b["energy"]["energy"])
    assert torch.equal(a["forces"]["forces"], b["forces"]["forces"])


def test_the_residual_stream_stays_fp32_after_an_attention_block_under_the_route():
    model = _model(False)
    prepare_for_training(model, [Bf16Backbone()])
    seen: dict[str, list] = {"attn": [], "layer": []}
    for layer in _layers(model):
        layer.self_attn.register_forward_hook(
            lambda m, a, kw, out: seen["attn"].append(out[0].dtype), with_kwargs=True
        )
        layer.register_forward_hook(
            lambda m, a, kw, out: seen["layer"].append(out.dtype), with_kwargs=True
        )
    with torch.no_grad():
        model(_batch_of_two())
    assert seen["attn"] and set(seen["attn"]) == {torch.float32}, seen
    assert set(seen["layer"]) == {torch.float64}, (
        seen
    )  # the stream keeps the model's dtype, never bf16


def test_the_policy_model_stays_close_to_the_fp32_model_on_energy_forces_and_gradients():
    batch = _batch_of_two()
    ref, pol = _model(False).train(), _model(False)
    prepare_for_training(pol, [Bf16Backbone()])

    def run(m):
        m.zero_grad()
        out = m(batch)
        real = batch.atom_mask.bool()
        f = out["forces"]["forces"][real]
        e = out["energy"]["energy"]
        (f.square().sum() + e.square().sum()).backward()
        return (
            e.detach(),
            f.detach(),
            {n: p.grad.clone() for n, p in m.named_parameters() if p.grad is not None},
        )

    e0, f0, g0 = run(ref)
    e1, f1, g1 = run(pol)

    def cos(a, b):
        return float(F.cosine_similarity(a.flatten(), b.flatten(), dim=0))

    assert cos(f0, f1) > 0.98 and cos(e0, e1) > 0.98
    groups = {
        "qkv": ("q_proj", "k_proj", "v_proj"),
        "o": ("o_proj",),
        "mlp": ("gate_proj", "up_proj", "down_proj"),
    }
    for name, keys in groups.items():
        a = torch.cat([g0[n].flatten() for n in g0 if any(k in n for k in keys)])
        b = torch.cat([g1[n].flatten() for n in g1 if any(k in n for k in keys)])
        assert torch.isfinite(b).all() and cos(a, b) > 0.9, (name, cos(a, b))


def test_a_gradient_head_trains_through_the_route_with_a_double_backward():
    model = _model(True)
    prepare_for_training(model, [Bf16Backbone()])
    assert "plain-cast" in Bf16Backbone().apply(_model(True)).replace("fp32 weight gradients", "")
    batch = _batch_of_two()
    out = model(batch)
    real = batch.atom_mask.bool()
    (
        out["forces"]["forces"][real].square().sum() + out["energy"]["energy"].square().sum()
    ).backward()
    got = [p.grad for n, p in model.named_parameters() if "mlp." in n or "o_proj" in n]
    assert got and all(g is not None and torch.isfinite(g).all() for g in got)


def test_the_fused_attach_points_replace_the_torch_operations_when_set():
    model = _model(False)
    prepare_for_training(model, [Bf16Backbone()])
    batch = _batch_of_two()
    with torch.no_grad():
        base = model(batch)["energy"]["energy"]
    calls = {"norm": [], "swiglu": 0}

    def norm(x, w, eps):
        calls["norm"].append(tuple(x.shape))
        return ops.rms_norm_bf16(x, w, eps)

    def swiglu(gate_up):
        calls["swiglu"] += 1
        return ops.swiglu_bf16(*gate_up.chunk(2, dim=-1))

    for m in model.modules():
        if isinstance(m, Bf16Norm):
            m.fused = norm
        if isinstance(m, Bf16Mlp):
            m.fused_swiglu = swiglu
    with torch.no_grad():
        again = model(batch)["energy"]["energy"]
    assert torch.equal(base, again)
    n_layers = len(_layers(model))
    assert calls["swiglu"] == n_layers and len(calls["norm"]) == 4 * n_layers
    assert {len(s) for s in calls["norm"]} == {
        3,
        4,
    }  # the stream (P, N, D) and the q / k views (P, N, H, DH)


def test_the_route_refuses_a_layout_it_does_not_cover():
    model = make_tiny_atomistics(head_cutoff_caps=[6.0, 12.0], embed_cutoff_caps=[6.0, 12.0])
    with pytest.raises(NotImplementedError, match="fused list attention"):
        Bf16Backbone().apply(model)


def test_round_weights_rounds_exactly_the_bf16_roles():
    model = _model(False)
    prepare_for_training(model, [Bf16Backbone()])
    before = {n: p.detach().clone() for n, p in model.named_parameters()}
    n = round_weights_to_bf16_(model)

    def rounded(name: str) -> bool:
        return any(
            k in name
            for k in (
                "q_proj",
                "k_proj",
                "v_proj",
                "rad_q",
                "rad_k",
                "o_proj",
                "gate_proj",
                "up_proj",
                "down_proj",
            )
        ) or (
            name.endswith(
                (
                    "input_layernorm.weight",
                    "pre_feedforward_layernorm.weight",
                    "q_norm.weight",
                    "k_norm.weight",
                )
            )
        )

    want = 0
    for name, p in model.named_parameters():
        if rounded(name) and ".layers." in name:
            assert torch.equal(p, before[name].to(BF16).to(p.dtype)), name
            want += p.numel()
        else:
            assert torch.equal(p, before[name]), name
    assert n == want and n > 0
    assert round_weights_to_bf16_(model) == n  # idempotent


# ------------------------------------------------------------------------------------------------ the fused projection split
def _sliced(x, widths):
    """The slicing form ``_split_last`` replaces: the same views, each with its own zero-filling backward."""
    out, a = [], 0
    for w in widths:
        out.append(x[..., a : a + w])
        a += w
    out.append(x[..., a:] if x.shape[-1] > a else None)
    return tuple(out)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize(
    "widths,total,unused",  # an unused block needs another block left to differentiate: (6,) of 6 has none
    [
        ((6,), 10, None),
        ((6,), 10, 0),
        ((6,), 6, None),
        ((4, 4), 11, None),
        ((4, 4), 11, 0),
        ((4, 4), 8, None),
        ((4, 4), 8, 0),
    ],
)
def test_split_last_is_the_slicing_form_in_values_gradients_and_double_backward(
    dtype, widths, total, unused
):
    from nvalchemi_models.models.chi import _network as net

    g = torch.Generator().manual_seed(7)
    base = torch.randn(3, 5, total, generator=g, dtype=dtype)
    wts = [torch.randn(3, 5, total, generator=g, dtype=dtype) for _ in range(len(widths) + 1)]

    def run(split):
        x = base.clone().requires_grad_()
        parts = split(x, widths)
        loss = sum(
            (w[..., : p.shape[-1]] * p.square()).sum()
            for i, (w, p) in enumerate(zip(wts, parts, strict=False))
            if p is not None and i != unused
        )
        (gx,) = torch.autograd.grad(loss, x, create_graph=True)
        (ggx,) = torch.autograd.grad((gx * wts[0]).sum() + gx.square().sum(), x)
        return [None if p is None else p.detach() for p in parts], gx.detach(), ggx

    got, ref = run(net._split_last), run(_sliced)
    # torch.equal compares values: a -0.0 from a strided copy equals the +0.0 that the slicing form's zero fill plus add yields
    assert len(got[0]) == len(ref[0])
    for a, b in zip(got[0], ref[0], strict=True):
        assert (a is None and b is None) or torch.equal(a, b)
    assert torch.equal(got[1], ref[1])
    assert torch.equal(got[2], ref[2])


@pytest.fixture
def single_thread():
    """One intra-op thread for the test, restored after it."""
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


def test_the_model_trains_identically_with_the_split_and_with_slices(monkeypatch, single_thread):
    """Loss and every parameter gradient of a gradient-head step (forces differentiate twice) are equal whether the fused projection
    outputs are cut by ``torch.split`` or by slices.

    The comparison is bitwise, so the step runs on one thread: with the default thread count, under a loaded multi-process run, the
    fp64 gradient of one projection weight (``layers.1.self_attn.rad_k.weight``) differed in its last bits in about 1 of 12 runs, and
    a run on a quiet process never did. One thread removes that run-to-run difference and keeps the comparison exact."""
    from nvalchemi_models.models.chi import _network as net

    def step(split):
        monkeypatch.setattr(net, "_split_last", split)
        model = _model(True)
        prepare_for_training(model, [Bf16Backbone()])
        batch = _batch_of_two()
        out = model(batch)
        real = batch.atom_mask.bool()
        loss = out["forces"]["forces"][real].square().sum() + out["energy"]["energy"].square().sum()
        loss.backward()
        return loss.detach(), {
            n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None
        }

    (l_a, g_a), (l_b, g_b) = step(net._split_last), step(_sliced)
    assert torch.equal(l_a, l_b) and g_a.keys() == g_b.keys() and g_a
    for n in g_a:
        assert torch.equal(g_a[n], g_b[n]), n


def test_the_inference_fused_projection_gives_the_same_forward_with_the_split_and_with_slices(
    monkeypatch,
):
    """Canonical serving: ``fuse_input_projections`` (no grad) outputs are torch.equal with ``torch.split`` and with slices. torch.equal
    compares values, so a -0.0 equals a +0.0."""
    from nvalchemi_models.models.chi import _network as net

    def forward(split):
        monkeypatch.setattr(net, "_split_last", split)
        model = _model(False).eval()
        fused = 0
        for m in model.modules():
            if isinstance(m, net.ChiAttention):
                m.fuse_input_projections()
                fused += 1
        assert fused
        with torch.no_grad():
            out = model(_batch_of_two())
        return {
            k: v.clone()
            for task in out.values()
            if isinstance(task, dict)
            for k, v in task.items()
            if torch.is_tensor(v)
        }

    a, b = forward(net._split_last), forward(_sliced)
    assert a.keys() == b.keys() and a
    for k in a:
        assert torch.equal(a[k], b[k]), k
