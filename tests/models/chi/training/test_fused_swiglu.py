# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``FusedSwiglu``: the MLP activation ``silu(gate) * up`` on the fused twice-differentiable SwiGLU kernels.

CPU tests: the route protocol, mode validation, ``apply`` on models the kernels cannot serve (nothing changes, the report says why; a
direct-force model keeps its plain MLPs on the canonical chain and its bf16-backbone MLPs reach the kernel check), and
the per-call admission (a call outside the kernels' contract stays canonical in ``auto`` and raises in ``kernel``). CUDA tests: forward,
backward and double backward of both kernels (bf16 and fp32) against the fp64 torch activation, the module-level route, and a short
force-style training run, fused against canonical; a direct-heads bf16-backbone model trained four steps fused against canonical, with the
launches counted where the kernel runs; and no added recompiles under ``CompiledForceVjp`` and ``DirectStepCudaGraph``.
"""

from __future__ import annotations

import copy
import gc

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from nvalchemi_models.models.chi._backends.cute.training import fused_swiglu as fs
from nvalchemi_models.models.chi._backends.cute.training.fused_swiglu import FusedSwiglu
from nvalchemi_models.models.chi._kernels._operations import kernel_usable
from nvalchemi_models.models.chi._training.routes import TrainingRoute, prepare_for_training
from tests.models.chi.training._compile_counts import compile_counts, reset_compile_counts

_HAS_CUDA = torch.cuda.is_available()
gpu = pytest.mark.skipif(not _HAS_CUDA, reason="needs a CUDA device")


class _TinyMlp(nn.Module):
    """A gated MLP with the attribute names the route looks for."""

    def __init__(self, width=128, inter=256, dtype=torch.float32, device="cpu"):
        super().__init__()
        self.gate_proj = nn.Linear(width, inter, bias=False, dtype=dtype, device=device)
        self.up_proj = nn.Linear(width, inter, bias=False, dtype=dtype, device=device)
        self.down_proj = nn.Linear(inter, width, bias=False, dtype=dtype, device=device)
        self.act_fn = F.silu

    def forward(self, x):
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))


class _Wrapper(nn.Module):
    def __init__(self, mlp, direct_forces=None):
        super().__init__()
        self.mlp = mlp
        if direct_forces is not None:
            self.config = type("Config", (), {"direct_forces": direct_forces})()


@pytest.fixture
def kernels():
    """Skip unless both SwiGLU kernels load on the current device."""
    if not _HAS_CUDA:
        pytest.skip("needs a CUDA device")
    dev = torch.device("cuda", torch.cuda.current_device())
    for op in fs._OPS.values():
        if not kernel_usable(op, dev):
            pytest.skip(f"kernel {op} does not load on {dev}")


# ----------------------------------------------------------------------------------------------------------- CPU
def test_route_satisfies_the_training_route_protocol():
    assert isinstance(FusedSwiglu(), TrainingRoute)


@pytest.mark.parametrize("mode", ["auto", "kernel"])
def test_valid_modes_construct(mode):
    assert FusedSwiglu(mode=mode).mode == mode


@pytest.mark.parametrize("mode", ["off", "Auto", "", None])
def test_invalid_mode_is_a_value_error(mode):
    with pytest.raises(ValueError, match="mode"):
        FusedSwiglu(mode=mode)


def test_apply_on_a_cpu_model_reports_canonical_and_changes_nothing():
    torch.manual_seed(0)
    model = _Wrapper(_TinyMlp())
    x = torch.randn(7, 128)
    before = model.mlp(x)
    line = FusedSwiglu().apply(model)
    assert "not CUDA" in line and "canonical" in line
    assert "forward" not in vars(model.mlp)
    assert torch.equal(model.mlp(x), before)


def test_apply_in_kernel_mode_on_a_cpu_model_reports_and_does_not_raise():
    line = FusedSwiglu(mode="kernel").apply(_Wrapper(_TinyMlp()))
    assert "not CUDA" in line


def test_apply_leaves_a_direct_force_model_alone():
    model = _Wrapper(_TinyMlp(), direct_forces=True)
    line = FusedSwiglu().apply(model)
    assert "direct-force" in line and "forward" not in vars(model.mlp)


def _bf16_model(device):
    """A direct-heads model on the v3 list layer (hidden 128: the MLP width 128 is inside the kernels' range)."""
    from tests.models.chi.conftest import make_tiny_atomistics, set_seed
    from tests.models.chi.model.api.test_list_fused_attention import _v3_cfg

    set_seed(0)
    cfg = _v3_cfg(head_cutoff_caps=[6.0, 12.0], head_group_cutoff_init=[5.0, 11.0], hidden_size=128)
    return make_tiny_atomistics(**cfg).to(device)


def test_a_direct_force_model_with_bf16_backbone_mlps_is_accepted():
    from nvalchemi_models.models.chi._training.bf16_backbone_modules import Bf16Backbone, Bf16Mlp

    model = _bf16_model("cpu")
    assert model.config.direct_forces
    prepare_for_training(model, [Bf16Backbone()])
    assert any(isinstance(m, Bf16Mlp) for m in model.modules())
    line = FusedSwiglu().apply(model)
    assert (
        "not CUDA" in line and "direct-force" not in line
    )  # past the direct-force check, at the device check


def test_a_direct_force_model_without_the_policy_still_refuses_precision_bf16():
    with pytest.raises(fs.FusedSwigluRefused, match="Bf16Backbone"):
        FusedSwiglu(precision="bf16").apply(_Wrapper(_TinyMlp(), direct_forces=True))


def test_apply_without_a_gated_mlp_or_parameters():
    assert "no gated MLP" in FusedSwiglu().apply(nn.Linear(4, 4))
    empty = _Wrapper(_TinyMlp())
    for name in ("gate_proj", "up_proj", "down_proj"):
        setattr(empty.mlp, name, type(name, (nn.Module,), {})())
    assert "without parameters" in FusedSwiglu().apply(empty)


def test_prepare_for_training_runs_the_route():
    model = _Wrapper(_TinyMlp()).eval()
    lines = prepare_for_training(model, [FusedSwiglu()])
    assert model.training and len(lines) == 1 and lines[0].startswith("FusedSwiglu")


def test_a_cpu_call_stays_canonical_in_auto_mode():
    a = torch.randn(5, 128, requires_grad=True)
    u = torch.randn(5, 128, requires_grad=True)
    y = fs._activate(a, u, F.silu, "auto", fs._OPS)
    assert torch.equal(y, F.silu(a) * u)


def test_a_cpu_call_raises_in_kernel_mode_with_autograd_and_not_without():
    a, u = torch.randn(5, 128, requires_grad=True), torch.randn(5, 128)
    with pytest.raises(ValueError, match="outside the kernels' contract"):
        fs._activate(a, u, F.silu, "kernel", fs._OPS)
    with torch.no_grad():
        y = fs._activate(a, u, F.silu, "kernel", fs._OPS)
    assert torch.equal(y, F.silu(a) * u)


@pytest.mark.parametrize(
    "shape,dtype,why",
    [
        ((4, 4), torch.float64, "dtype"),
        ((4, 6), torch.float32, "not a CUDA tensor"),
    ],
)
def test_admission_reasons_without_a_device(shape, dtype, why):
    import re

    reason = fs._admission_reason(torch.empty(shape, dtype=dtype))
    assert reason is not None and re.search(why, reason), reason


# ----------------------------------------------------------------------------------------------------------- CUDA
# relative L2 bars (fp32 kernel: 2e-6 / 5e-6 / 5e-5; bf16 kernel: one output rounding)
_BARS = {torch.float32: (2e-6, 5e-6, 5e-5), torch.bfloat16: (8e-3, 8e-3, 1.5e-2)}


def _rel(a, ref):
    d = (a.detach().double() - ref.detach()).norm().item()
    n = ref.detach().norm().item()
    return d / n if n > 0 else d


def _act(a, u):
    return F.silu(a) * u


def _step(fn, a, u, w):
    """Forward, the first backward under ``create_graph`` (the force leg), then the outer backward through it."""
    h = fn(a, u)
    da, du = torch.autograd.grad((h * w[0]).sum(), (a, u), create_graph=True)
    outer = (da * w[1]).sum() + (du * w[2]).sum() + (h * w[3]).sum()
    ga, gu = torch.autograd.grad(outer, (a, u))
    return h, da, du, ga, gu


def _operands(m, i, dtype, seed):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    a, u = (torch.randn(m, i, device="cuda", generator=gen).to(dtype) for _ in range(2))
    w = tuple(torch.randn(m, i, device="cuda", generator=gen).to(dtype) for _ in range(4))
    return a.requires_grad_(), u.requires_grad_(), w


@gpu
@pytest.mark.cuda
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("m", [1, 128, 2048])
@pytest.mark.parametrize("i", [3072, 4096])
def test_forward_backward_and_double_backward_match_the_fp64_activation(kernels, i, m, dtype):
    a, u, w = _operands(m, i, dtype, seed=m + i)
    got = _step(lambda x, y: fs._activate(x, y, F.silu, "kernel", fs._OPS), a, u, w)
    a64 = a.detach().double().requires_grad_()
    u64 = u.detach().double().requires_grad_()
    ref = _step(_act, a64, u64, tuple(t.double() for t in w))
    bars = _BARS[dtype]
    names = ("forward", "backward da", "backward du", "double backward da", "double backward du")
    tols = (bars[0], bars[1], bars[1], bars[2], bars[2])
    for name, x, r, tol in zip(names, got, ref, tols, strict=True):
        assert x.dtype == dtype and x.shape == r.shape, name
        assert torch.isfinite(x).all(), name
        assert _rel(x, r) <= tol, (name, _rel(x, r))


@gpu
@pytest.mark.cuda
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_saturated_gates_stay_finite(kernels, dtype):
    a = torch.linspace(-60, 60, 128 * 128, device="cuda").reshape(128, 128).to(dtype)
    u = torch.randn(128, 128, device="cuda").to(dtype)
    a.requires_grad_()
    u.requires_grad_()
    h = fs._activate(a, u, F.silu, "kernel", fs._OPS)
    da, du = torch.autograd.grad(h.sum(), (a, u), create_graph=True)
    (g,) = torch.autograd.grad(da.sum() + du.sum(), (a,))
    assert all(torch.isfinite(t).all() for t in (h, da, du, g))


@gpu
@pytest.mark.cuda
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_leading_dims_keep_their_shape(kernels, dtype):
    a = torch.randn(2, 3, 128, device="cuda").to(dtype).requires_grad_()
    u = torch.randn(2, 3, 128, device="cuda").to(dtype).requires_grad_()
    y = fs._activate(a, u, F.silu, "kernel", fs._OPS)
    assert y.shape == a.shape
    assert _rel(y, _act(a.detach().double(), u.detach().double())) <= _BARS[dtype][0]


@gpu
@pytest.mark.cuda
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_zero_rows_return_empty_results(kernels, dtype):
    a = torch.empty(0, 128, device="cuda", dtype=dtype, requires_grad=True)
    u = torch.empty(0, 128, device="cuda", dtype=dtype, requires_grad=True)
    y = fs._activate(a, u, F.silu, "kernel", fs._OPS)
    assert y.shape == (0, 128)
    ga, gu = torch.autograd.grad(y.sum(), (a, u))
    assert ga.shape == a.shape and gu.shape == u.shape


@gpu
@pytest.mark.cuda
def test_calls_outside_the_contract_follow_the_mode(kernels):
    a = torch.randn(8, 192, device="cuda", requires_grad=True)  # I = 192 is not a multiple of 128
    u = torch.randn(8, 192, device="cuda", requires_grad=True)
    y = fs._activate(a, u, F.silu, "auto", fs._OPS)
    assert torch.equal(y, F.silu(a) * u)
    with pytest.raises(ValueError, match="outside the kernels' range"):
        fs._activate(a, u, F.silu, "kernel", fs._OPS)
    mixed = torch.randn(8, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    with pytest.raises(ValueError, match="dtypes"):
        fs._activate(
            mixed, torch.randn(8, 128, device="cuda", requires_grad=True), F.silu, "kernel", fs._OPS
        )


@gpu
@pytest.mark.cuda
def test_no_grad_calls_run_the_canonical_chain(kernels):
    a, u = torch.randn(8, 128, device="cuda"), torch.randn(8, 128, device="cuda")
    with torch.no_grad():
        assert torch.equal(fs._activate(a, u, F.silu, "kernel", fs._OPS), F.silu(a) * u)


@gpu
@pytest.mark.cuda
def test_apply_installs_the_fused_forward_and_eval_is_unchanged(kernels):
    torch.manual_seed(0)
    model = _Wrapper(_TinyMlp(device="cuda"))
    x = torch.randn(32, 128, device="cuda")
    model.eval()
    with torch.no_grad():
        before = model.mlp(x)
    line = FusedSwiglu().apply(model)
    assert "1 MLP activations" in line and "mlp_swiglu" in line
    assert "forward" in vars(model.mlp)
    with torch.no_grad():
        assert torch.equal(model.mlp(x), before)
    assert "1 MLP activations" in FusedSwiglu().apply(
        model
    )  # a second apply keeps the original activation
    assert model.mlp._swiglu_original_act_fn is F.silu


@gpu
@pytest.mark.cuda
def test_training_step_losses_match_canonical_for_four_steps(kernels, monkeypatch):
    """A force-style step (gradient of an energy under ``create_graph``, then the outer backward), fused against canonical, four SGD steps."""
    calls = []
    real = fs._SwigluFunction

    class _Counting:
        @staticmethod
        def apply(*args):
            calls.append(1)
            return real.apply(*args)

    canon = _Wrapper(_TinyMlp(device="cuda"))
    for p in canon.parameters():
        nn.init.normal_(p, std=0.1)
    fused = copy.deepcopy(canon)
    FusedSwiglu(mode="kernel").apply(fused)
    monkeypatch.setattr(fs, "_SwigluFunction", _Counting)
    models = (canon, fused)
    opts = [torch.optim.SGD(m.parameters(), lr=1e-2) for m in models]
    gen = torch.Generator(device="cuda").manual_seed(5)
    losses = ([], [])
    for _ in range(4):
        x0 = torch.randn(64, 128, device="cuda", generator=gen)
        for m, opt, out in zip(models, opts, losses, strict=True):
            m.train()
            x = x0.clone().requires_grad_()
            energy = m.mlp(x).pow(2).sum()
            (force,) = torch.autograd.grad(energy, x, create_graph=True)
            loss = force.pow(2).mean() + 1e-3 * energy
            opt.zero_grad()
            loss.backward()
            opt.step()
            out.append(loss.item())
    assert len(calls) == 4, "the fused model did not run the kernels once per step"
    for a, b in zip(*losses, strict=True):
        assert abs(a - b) <= 1e-4 * abs(a), losses
    for (n, p), q in zip(canon.named_parameters(), fused.parameters(), strict=True):
        assert (p - q).norm() <= 1e-4 * p.norm(), n


# ----------------------------------------------------------------------------------------------- direct heads, bf16 backbone
def _direct_loss(out):
    return sum(
        t.float().square().sum()
        for task in out.values()
        if isinstance(task, dict)
        for t in task.values()
        if torch.is_tensor(t) and t.is_floating_point() and t.requires_grad
    )


def _bf16_batch():
    from tests.models.chi.conftest import make_synthetic_packed_batch

    return make_synthetic_packed_batch(device="cuda", pbc=True)


@gpu
@pytest.mark.cuda
def test_a_direct_heads_bf16_backbone_model_trains_four_steps_like_canonical(kernels):
    """The bf16-backbone MLPs of a direct-force model take the hook: plain MLPs stay out, the kernels launch once per layer and step
    (forward and one backward, no double backward), and four SGD steps match the canonical chain (loss and parameters, 1e-4 relative)."""
    from nvalchemi_models.models.chi._training.bf16_backbone_modules import Bf16Backbone, Bf16Mlp

    canon, fused = _bf16_model("cuda"), _bf16_model("cuda")
    for model in (canon, fused):
        prepare_for_training(model, [Bf16Backbone()])
    for (n, p), q in zip(canon.named_parameters(), fused.parameters(), strict=True):
        assert torch.equal(p, q), n
    line = FusedSwiglu(mode="kernel", precision="bf16").apply(fused)
    n_mlp = sum(isinstance(m, Bf16Mlp) for m in fused.modules())
    assert n_mlp and f"{n_mlp} MLP activations ({n_mlp} bf16-backbone)" in line, line
    assert all(m.fused_swiglu is not None for m in fused.modules() if isinstance(m, Bf16Mlp))
    assert all(m.fused_swiglu is None for m in canon.modules() if isinstance(m, Bf16Mlp))
    batch = _bf16_batch()
    losses = ([], [])
    opts = [torch.optim.SGD(m.parameters(), lr=1e-3) for m in (canon, fused)]
    launched = None
    for _ in range(4):
        for k, (m, opt, out) in enumerate(zip((canon, fused), opts, losses, strict=True)):
            m.train()
            opt.zero_grad(set_to_none=True)
            before = list(fs._LAUNCHES)
            loss = _direct_loss(m(batch))
            loss.backward()
            torch.cuda.synchronize()
            if k == 1:
                launched = [a - b for a, b in zip(fs._LAUNCHES, before, strict=True)]
                assert launched == [n_mlp, n_mlp, 0], launched
            opt.step()
            out.append(loss.item())
    for a, b in zip(*losses, strict=True):
        assert abs(a - b) <= 1e-4 * abs(a), losses
    for (n, p), q in zip(canon.named_parameters(), fused.parameters(), strict=True):
        assert (p - q).norm() <= 1e-4 * p.norm().clamp_min(1e-12), n


def _force_vjp_arm(route):
    from nvalchemi_models.models.chi._training.bf16_backbone_modules import Bf16Backbone
    from nvalchemi_models.models.chi.training import CompiledForceVjp
    from tests.models.chi.conftest import make_tiny_atomistics, make_tiny_gradient_heads, set_seed
    from tests.models.chi.model.api.test_list_fused_attention import _v3_cfg

    set_seed(0)
    cfg = _v3_cfg(
        head_cutoff_caps=[6.0, 12.0],
        head_group_cutoff_init=[5.0, 11.0],
        direct_forces=False,
        linear_gemm_impl="torch",
        hidden_size=128,
    )
    model = make_tiny_atomistics(heads=make_tiny_gradient_heads(), **cfg).to("cuda").train()
    routes = [Bf16Backbone(), CompiledForceVjp(compile=True, head_in_region="auto")]
    if route:
        routes.insert(1, FusedSwiglu(mode="kernel", precision="bf16"))
    prepare_for_training(model, routes)
    return model, None


def _direct_step_arm(route):
    from nvalchemi_models.models.chi._backends.cute.training import (
        graph_kernel_side,  # noqa: F401  (registers the graph hooks)
    )
    from nvalchemi_models.models.chi._training.bf16_backbone_modules import Bf16Backbone
    from nvalchemi_models.models.chi.training import DirectStepCudaGraph

    model = _bf16_model("cuda").train()
    routes = [Bf16Backbone(), DirectStepCudaGraph(force=True)]
    if route:
        routes.append(FusedSwiglu(mode="kernel", precision="bf16"))
    prepare_for_training(model, routes)
    return model, True


def _run_compiled(arm, route):
    from nvalchemi_models.models.chi._training import direct_step_graph as dsg

    torch._dynamo.reset()
    reset_compile_counts()
    # compiled kernel modules of earlier tests unload when collected: collect them now, not inside the step's graph capture
    gc.collect()
    torch.cuda.synchronize()
    fs._LAUNCHES[:] = [0, 0, 0]
    model, direct = arm(route)
    batch = _bf16_batch()
    after_first = None
    for _ in range(10):
        model.zero_grad(set_to_none=True)
        if direct:
            dsg.prepare(model, lambda _a: {"loss": {"outputs": _direct_loss(model(batch))}}, batch)(
                batch
            )["loss"]["outputs"].backward()
        else:
            _direct_loss(model(batch)).backward()
        after_first = after_first or compile_counts()
    torch.cuda.synchronize()
    return compile_counts(), after_first, list(fs._LAUNCHES)


@gpu
@pytest.mark.cuda
@pytest.mark.parametrize(
    "arm", [_force_vjp_arm, _direct_step_arm], ids=["compiled_force_vjp", "direct_step_graph"]
)
def test_the_route_adds_no_recompiles_under_compile_and_still_launches(
    kernels, arm, record_property
):
    (rc_off, g_off), first_off, launched_off = _run_compiled(arm, False)
    (rc_on, g_on), first_on, launched_on = _run_compiled(arm, True)
    print(
        f"RECOMPILES {arm.__name__}: route off {rc_off} recompiles / {g_off} graphs (after step 1: {first_off[1]}), "
        f"route on {rc_on} / {g_on} (after step 1: {first_on[1]}), launches off {launched_off} on {launched_on}"
    )
    for name, value in (
        ("recompiles_off", rc_off),
        ("graphs_off", g_off),
        ("recompiles_on", rc_on),
        ("graphs_on", g_on),
        ("graphs_on_after_step_1", first_on[1]),
        ("launches_on", str(launched_on)),
    ):
        record_property(
            name, value
        )  # the junit report keeps these when the printed line is not captured
    assert launched_off == [0, 0, 0]
    assert g_off >= 1, "nothing was compiled: the arm is vacuous"
    assert rc_on <= rc_off and g_on <= g_off, ((rc_off, g_off), (rc_on, g_on))
    assert (rc_off, g_off) == first_off and (rc_on, g_on) == first_on, (
        first_off,
        (rc_off, g_off),
        first_on,
        (rc_on, g_on),
    )
    assert launched_on[0] > 0 and launched_on[1] > 0, launched_on
