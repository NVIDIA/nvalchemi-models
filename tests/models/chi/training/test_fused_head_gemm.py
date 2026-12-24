# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``FusedHeadGemm``: the stacked head's GEMMs on the CuTe six_term GEMM against the torch reference product.

Bars (``E`` is the max-abs error over the max-abs of the exact value, the exact value an fp64 product):

* products (forward, dgrad, wgrad of the head shapes, 16 to 2048 rows): ``E(route) <= 2e-6`` and the relative Frobenius error of the route
  against fp64 ``<= 4 x`` that of true-fp32 cuBLAS (TF32 off) on the same operands ``+ 1e-7`` (the criterion ``test_six_term_gemm.py`` holds
  the kernel to); the reference's error is printed, not asserted;
* the stacked MLP at 16 and 64 rows (the smallest padded sizes): the gradient of the loss on the input and on every weight against the
  same loss on an fp64 copy (the exact derivative), ``E <= 5e-5``; the derivative along a random direction against a central difference of
  the route's own forward along a seeded direction of the input, of ``gate_W`` and of ``down_W`` (step 1e-2 on tensors of scale 0.1),
  ``|rel| <= 5e-3`` and within ``5e-3`` of the same central difference of the fp64 copy (which separates the route's error from the
  difference's truncation error); the gradient of the squared input gradient on every weight (the double backward) against the fp64
  copy, ``E <= 1e-4``. Every measured value is printed (run with ``-s`` or read the captured stdout of ``-rA``);
* a training step on a gradient-head model, route against the torch reference, same weights: loss relative error ``<= 1e-5``, forces
  relative L2 ``<= 1e-4``, every parameter gradient relative L2 ``<= 1e-3``; eager and under ``CompiledForceVjp``;
* engagement: the route's ``served()`` counts are above zero in the routed arm and empty in the unrouted one; the six_term family runs
  (``x6_family`` > 0) where the shapes are in its range; ``fallbacks()`` is empty;
* recompiles: over 10 compiled steps (past Dynamo's recompile limit of 8) the route adds 0 recompiles and 0 graphs to the same steps without
  it, on ``CompiledForceVjp`` and on ``DirectStepCudaGraph`` (counted with ``torch._dynamo.utils.counters``, not the warnings); the route's
  ``served()`` counts are above zero after those compiled steps (they are made inside the launch, at execution);
* several models: any number of models can be applied in one process; each is served in its own ``mode`` (a product reads the mode of the
  head that is running), re-applying a model replaces only its own marks, ``clear(model)`` stops serving that model only, the counts sum
  until ``clear()``, and with two models applied each one's training step matches its single-model result and engages the route;
* scope: a model the route was not applied to, and an applied model in evaluation mode, keep the torch reference: the head stack alone is
  ``torch.equal`` before / after ``apply``; model outputs are ``torch.equal`` where three control calls agree bitwise and within
  ``max(4 x the control spread, 2 ulp)`` elsewhere; ``served()`` and ``fallbacks()`` stay empty and every hook call returns None. The step arms set ``_SMALL_GEMM = "0"`` (the six_term family wherever it admits the shape, so the kernel runs on the tiny
  model's short reductions): they test the kernel's wiring, not the production routing rule, which the products and the MLP tests use.
"""

from __future__ import annotations

import pytest
import torch

from nvalchemi_models.models.chi._heads.stacked import _dense_slot_mlp
from nvalchemi_models.models.chi._layers.linear import six_term_matmul as st
from nvalchemi_models.models.chi._layers.linear.six_term_matmul import six_term_matmul_reference
from nvalchemi_models.models.chi.training import FusedHeadGemm, FusedHeadGemmRefused
from tests.models.chi.training._compile_counts import (
    compile_counts,
    counter_recompiles,
    logged_recompiles,
    reset_compile_counts,
)

needs_gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")


@pytest.fixture(autouse=True)
def _clean():
    FusedHeadGemm.clear()
    yield
    FusedHeadGemm.clear()


def _fro(x: torch.Tensor, exact: torch.Tensor) -> float:
    """Relative Frobenius error against the fp64 product."""
    return float((x.double() - exact).norm() / exact.norm().clamp_min(1e-30))


def _err(x: torch.Tensor, exact: torch.Tensor) -> float:
    return float((x.double() - exact).abs().max() / exact.abs().max().clamp_min(1e-30))


# ------------------------------------------------------------------------------------------------ CPU: the contract


def test_the_hook_is_unset_until_apply():
    assert st.six_term_matmul_fn is None


def test_a_bad_mode_is_refused():
    with pytest.raises(ValueError, match="mode"):
        FusedHeadGemm(mode="fast")


def test_a_cpu_model_stays_on_the_reference_in_auto_and_is_refused_in_kernel_mode():
    from tests.models.chi.training.test_force_vjp import _two_slot_model

    model = _two_slot_model("cpu")
    line = FusedHeadGemm().apply(model)
    assert "left on the torch reference" in line and "cpu" in line
    assert st.six_term_matmul_fn is None
    with pytest.raises(FusedHeadGemmRefused, match="cpu"):
        FusedHeadGemm(mode="kernel").apply(model)
    assert st.six_term_matmul_fn is None


def test_a_model_without_a_stacked_head_is_refused_in_kernel_mode():
    model = torch.nn.Linear(2, 2)
    assert "no stacked head" in FusedHeadGemm().apply(model)
    with pytest.raises(FusedHeadGemmRefused, match="no stacked head"):
        FusedHeadGemm(mode="kernel").apply(model)


def test_a_package_without_the_hook_is_refused(monkeypatch):
    monkeypatch.delattr(st, "six_term_matmul_fn")
    with pytest.raises(FusedHeadGemmRefused, match="no six_term product hook"):
        FusedHeadGemm().apply(torch.nn.Linear(2, 2))


def test_clear_restores_the_hook_and_the_counts():
    st.six_term_matmul_fn = lambda a, b: None
    FusedHeadGemm.clear()
    assert (
        st.six_term_matmul_fn is None
        and FusedHeadGemm.fallbacks() == {}
        and FusedHeadGemm.served() == {}
    )


def test_a_product_outside_an_applied_training_head_is_not_the_routes():
    from nvalchemi_models.models.chi._backends.cute.training import fused_head_gemm as fh

    a, b = torch.randn(8, 16), torch.randn(16, 4)
    assert fh._ACTIVE[0] == 0
    assert fh._product("kernel", a, b) is None  # not even refused: it is not the route's product
    assert FusedHeadGemm.fallbacks() == {} and FusedHeadGemm.served() == {}


def test_a_cpu_product_through_the_hook_stays_on_the_reference_in_auto_and_counts_the_reason():
    from nvalchemi_models.models.chi._backends.cute.training import fused_head_gemm as fh

    a, b = torch.randn(8, 16), torch.randn(16, 4)
    expected = st.six_term_matmul(a, b)
    fh._ACTIVE[0] = 1
    st.six_term_matmul_fn = lambda x, y: fh._product("auto", x, y)
    assert torch.equal(st.six_term_matmul(a, b), expected)
    assert list(FusedHeadGemm.fallbacks().values()) == [1] and FusedHeadGemm.served() == {}
    st.six_term_matmul_fn = lambda x, y: fh._product("kernel", x, y)
    with pytest.raises(FusedHeadGemmRefused, match="cpu"):
        st.six_term_matmul(a, b)


# ------------------------------------------------------------------------------------------------ GPU: the products


def _route_on(mode="auto"):
    from nvalchemi_models.models.chi._backends.cute.training import fused_head_gemm as fh
    from tests.models.chi.training.test_force_vjp import _two_slot_model

    FusedHeadGemm(mode=mode).apply(_two_slot_model("cuda"))
    assert st.six_term_matmul_fn is not None, "the route did not install its hook"
    # the products below are called directly, outside a head's forward: this stands for a training-mode head call in flight (the step and
    # scope tests run real head forwards; the autouse fixture's clear() resets it)
    fh._ACTIVE[0] = 1


def _path(a: torch.Tensor, b: torch.Tensor) -> str:
    from nvalchemi_models.models.chi._backends.cute.training.fused_head_gemm import _kind

    return _kind(a, b)


@pytest.mark.cuda
@needs_gpu
@pytest.mark.parametrize("rows", [16, 32, 64, 2048])
@pytest.mark.parametrize(
    ("k", "n"), [(2048, 4096), (4096, 2048), (256, 128), (128, 16), (128, 3)], ids=str
)
def test_a_product_matches_the_exact_product_as_well_as_the_reference_does(rows, k, n):
    """Forward ``x @ W``, dgrad ``g @ W^T`` and wgrad ``x^T @ g`` of the head shapes."""
    g = torch.Generator().manual_seed(1)
    x = (torch.randn(rows, k, generator=g) * 0.1).cuda()
    w = (torch.randn(k, n, generator=g) * 0.02).cuda()
    gr = (torch.randn(rows, n, generator=g) * 0.1).cuda()
    cases = {"fwd": (x, w), "dgrad": (gr, w.t()), "wgrad": (x.t(), gr)}
    _route_on()
    for name, (p, q) in cases.items():
        exact = p.double() @ q.double()
        got = st.six_term_matmul(p, q)
        ref = six_term_matmul_reference(p, q)
        e_route, e_ref = _err(got, exact), _err(ref, exact)
        prev = torch.backends.cuda.matmul.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = False
        try:
            fp32 = (
                p @ q
            )  # true fp32 cuBLAS: the accuracy the inference tests of the same GEMM compare against
        finally:
            torch.backends.cuda.matmul.allow_tf32 = prev
        f_route, f_fp32 = _fro(got, exact), _fro(fp32, exact)
        print(
            f"PRODUCT rows={rows} k={k} n={n} {name}: path {_path(p, q)} E route {e_route:.2e} reference {e_ref:.2e} "
            f"fp32 {_err(fp32, exact):.2e}; fro route {f_route:.2e} fp32 {f_fp32:.2e} (route/fp32 {f_route / max(f_fp32, 1e-30):.2f})"
        )
        assert e_route <= 2e-6, f"{name}: route error {e_route:.2e} above the 2e-6 bar"
        assert f_route <= 4 * f_fp32 + 1e-7, (
            f"{name}: route fro {f_route:.2e} vs true fp32 {f_fp32:.2e}"
        )
    served = FusedHeadGemm.served()
    assert sum(served.values()) == 3 and FusedHeadGemm.fallbacks() == {}


# ------------------------------------------------------------------------------------------------ GPU: FD, derivatives


def _head_case(rows, device, dtype=torch.float32):
    g = torch.Generator().manual_seed(0)
    k, h, i, o = 2, 256, 128, 16
    r = lambda *s: (torch.randn(*s, generator=g) * 0.1).to(device=device, dtype=dtype)  # noqa: E731
    return [r(1, rows, h), r(k, h, i), r(k, h, i), r(k, i, o)]


def _loss(x, gate, up, down):
    return _dense_slot_mlp(x, gate, up, down, torch.nn.functional.silu).square().sum()


def _derivatives(case):
    ins = [t.detach().clone().requires_grad_(True) for t in case]
    grads = torch.autograd.grad(_loss(*ins), ins, create_graph=True)
    second = torch.autograd.grad(grads[0].square().sum(), ins[1:], allow_unused=True)
    return [t.detach() for t in grads], [None if s is None else s.detach() for s in second]


def _direction(t: torch.Tensor, seed: int) -> torch.Tensor:
    d = torch.randn(t.shape, generator=torch.Generator().manual_seed(seed), dtype=torch.float64)
    return (d / d.norm()).to(device=t.device, dtype=t.dtype)


def _central(case, which, direction, h):
    """``(L(t + h d) - L(t - h d)) / 2h`` for input ``which`` of ``case``."""

    def at(s):
        ins = [t.detach().clone() for t in case]
        ins[which] = ins[which] + s * h * direction
        return float(_loss(*ins))

    return (at(1) - at(-1)) / (2 * h)


@pytest.mark.cuda
@needs_gpu
@pytest.mark.parametrize("rows", [16, 64])
def test_the_stacked_mlp_derivatives_match_the_exact_ones_and_a_central_difference(rows):
    case = _head_case(rows, "cuda")
    oracle = [t.double() for t in case]  # fp64: the head multiplies exactly, no hook
    g_exact, gg_exact = _derivatives(oracle)
    _route_on()
    g_route, gg_route = _derivatives(case)
    for name, got, exact in zip(("x", "gate", "up", "down"), g_route, g_exact, strict=True):
        e = _err(got, exact)
        print(f"MLP rows={rows} d loss / d {name}: route vs exact {e:.2e}")
        assert e <= 5e-5, f"d loss / d {name}: {e:.2e}"
    for name, got, exact in zip(("gate", "up", "down"), gg_route, gg_exact, strict=True):
        assert got is not None, f"double backward: no gradient on {name}"
        e = _err(got, exact)
        print(f"MLP rows={rows} double backward on {name}: route vs exact {e:.2e}")
        assert e <= 1e-4, f"double backward on {name}: {e:.2e}"
    # central differences of the route's own forward along seeded directions of the input and of two weights; the fp64 copy's difference
    # shows how much of any gap is the difference's truncation
    h = 1e-2
    for which, label in ((0, "x"), (1, "gate"), (3, "down")):
        d = _direction(case[which], seed=11 + which)
        fd_route = _central(case, which, d, h)
        fd_exact = _central(oracle, which, d.double(), h)
        analytic = float((g_route[which] * d).sum())
        scale = max(abs(analytic), 1e-6)
        print(
            f"MLP rows={rows} FD along {label}: route fd {fd_route:.6e} fp64 fd {fd_exact:.6e} autograd {analytic:.6e} "
            f"(route fd vs autograd {abs(fd_route - analytic) / scale:.2e}, vs fp64 fd {abs(fd_route - fd_exact) / scale:.2e})"
        )
        assert abs(fd_route - analytic) <= 5e-3 * scale, (
            f"FD along {label}: {fd_route:.6e} vs autograd {analytic:.6e}"
        )
        assert abs(fd_route - fd_exact) <= 5e-3 * scale, (
            f"FD along {label}: route {fd_route:.6e} vs fp64 {fd_exact:.6e}"
        )
    served = FusedHeadGemm.served()
    print(f"MLP rows={rows} served {served} fallbacks {FusedHeadGemm.fallbacks()}")
    assert served.get("x6_family", 0) > 0 and FusedHeadGemm.fallbacks() == {}, served


# ------------------------------------------------------------------------------------------------ GPU: a training step


def _step_model():
    from tests.models.chi.training.test_force_vjp import _two_slot_model

    return _two_slot_model("cuda").train()


def _batch():
    from tests.models.chi.conftest import make_synthetic_packed_batch

    return make_synthetic_packed_batch(device="cuda")


def _outputs_loss(out):
    return sum(
        t.float().square().sum()
        for task in out.values()
        if isinstance(task, dict)
        for t in task.values()
        if torch.is_tensor(t) and t.is_floating_point() and t.requires_grad
    )


def _flat(out):
    return torch.cat(
        [
            t.detach().float().flatten()
            for k, task in sorted(out.items())
            if isinstance(task, dict)
            for _, t in sorted(task.items())
            if torch.is_tensor(t) and t.is_floating_point()
        ]
    )


def _one_step(route, compiled, monkeypatch):
    from nvalchemi_models.models.chi._backends.cute.gemm import six_term_matmul as g
    from nvalchemi_models.models.chi.training import CompiledForceVjp

    FusedHeadGemm.clear()
    model = _step_model()
    if compiled:
        CompiledForceVjp(compile=True, head_in_region="auto").apply(model)
    if route:
        # the tiny head has short reductions: take the family wherever it admits the shape, so the kernel runs in this step
        monkeypatch.setattr(g, "_SMALL_GEMM", "0")
        FusedHeadGemm(mode="kernel").apply(model)
    out = model(_batch())
    loss = _outputs_loss(out)
    loss.backward()
    grads = {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None}
    return float(loss), _flat(out), grads, FusedHeadGemm.served(), FusedHeadGemm.fallbacks()


@pytest.mark.cuda
@needs_gpu
@pytest.mark.parametrize("compiled", [False, True], ids=["eager", "compiled_force_vjp"])
def test_a_training_step_matches_the_reference_and_the_route_engages(compiled, monkeypatch):
    base = _one_step(False, compiled, monkeypatch)
    routed = _one_step(True, compiled, monkeypatch)
    assert base[3] == {}, "the unrouted arm counted route products"
    assert sum(routed[3].values()) > 0 and routed[4] == {}, (routed[3], routed[4])
    assert abs(routed[0] - base[0]) <= 1e-5 * max(abs(base[0]), 1e-12), (routed[0], base[0])
    rel = lambda a, b: float((a - b).norm() / b.norm().clamp_min(1e-30))  # noqa: E731
    assert rel(routed[1], base[1]) <= 1e-4, rel(routed[1], base[1])
    assert routed[2].keys() == base[2].keys()
    worst = max(rel(routed[2][n], base[2][n]) for n in base[2])
    print(
        f"STEP compiled={compiled}: loss rel {abs(routed[0] - base[0]) / max(abs(base[0]), 1e-12):.2e} forces/outputs rel L2 "
        f"{rel(routed[1], base[1]):.2e} worst param grad rel L2 {worst:.2e} served {routed[3]}"
    )
    assert worst <= 1e-3, f"worst parameter gradient relative L2 {worst:.2e}"


@pytest.mark.cuda
@needs_gpu
def test_the_reference_comes_back_after_the_reference_switch_in_auto_and_kernel_mode_refuses():
    from nvalchemi_models.models.chi._kernels import _operations

    a = (torch.randn(64, 256) * 0.1).cuda()
    b = (torch.randn(256, 128) * 0.1).cuda()
    expected = six_term_matmul_reference(a, b).contiguous()
    _route_on("auto")
    _operations.set_kernel_impl("reference")
    assert torch.equal(st.six_term_matmul(a, b), expected)
    assert list(FusedHeadGemm.fallbacks().values()) == [1]
    _operations.set_kernel_impl("auto")
    _route_on("kernel")
    _operations.set_kernel_impl("reference")
    with pytest.raises(FusedHeadGemmRefused, match="kernel_impl is reference"):
        st.six_term_matmul(a, b)


def _eval_outputs(model, batch) -> dict[str, torch.Tensor]:
    out = model(batch)
    return {
        f"{task}.{k}": t.detach().clone()
        for task, d in sorted(out.items())
        if isinstance(d, dict)
        for k, t in sorted(d.items())
        if torch.is_tensor(t) and t.is_floating_point()
    }


def _maxdiff(a: dict, b: dict) -> dict[str, float]:
    return {k: float((a[k].double() - b[k].double()).abs().max()) for k in a}


def _stack_output(model) -> torch.Tensor:
    """The head stack alone on fixed fp32 inputs, evaluation mode, no backward: a bitwise repeatable operand."""
    from nvalchemi_models.models.chi._heads.stacked import BatchedHeadStack

    head = next(m for m in model.modules() if isinstance(m, BatchedHeadStack))
    x = torch.randn(1, 32, head.gate_W.shape[1], generator=torch.Generator().manual_seed(3)).cuda()
    with torch.no_grad():
        return head(x).clone()


@pytest.mark.cuda
@needs_gpu
def test_a_canonical_call_and_an_eval_head_run_unchanged_after_the_route_is_applied(monkeypatch):
    """The route's hook is process-wide, its products are not: a model it was not applied to (a canonical call in the same process) and an
    applied model in evaluation mode compute what they computed before. The head stack alone is bitwise (``torch.equal``). The model outputs
    carry forces from the autograd backward, whose kernels accumulate in fp32 atomics: those are not asserted bitwise because they are not
    repeatable run to run even without the route, so the test measures that control itself (the spread over three eval calls before
    ``apply``): a force / stress output must stay within ``max(4 x spread, 2 ulp of its max)`` of its pre-apply value, always (three control
    calls that agree prove nothing about a 1-ulp noise); every output that involves no backward kernel (energies) must stay ``torch.equal``.
    The route must have served nothing and every call into its hook must have returned None."""
    from nvalchemi_models.models.chi._backends.cute.gemm import six_term_matmul as g

    batch = _batch()
    applied, canonical = _step_model().eval(), _step_model().eval()
    pre = {}
    for name, model in (("canonical", canonical), ("applied", applied)):
        runs = [_eval_outputs(model, batch) for _ in range(3)]  # the first is the pre-apply output
        spread = {
            k: max(_maxdiff(runs[i], runs[j])[k] for i in range(3) for j in range(i + 1, 3))
            for k in runs[0]
        }
        pre[name] = (runs[0], spread, _stack_output(model))
        print(f"SCOPE {name} control spread (3 eval calls, no route): {spread}")
    monkeypatch.setattr(g, "_SMALL_GEMM", "0")
    FusedHeadGemm(mode="kernel").apply(applied)
    hook = st.six_term_matmul_fn
    results = []

    def spy(a, b):
        results.append(hook(a, b))
        return results[-1]

    st.six_term_matmul_fn = spy
    for name, model in (("canonical", canonical), ("applied", applied)):
        base, spread, stack0 = pre[name]
        after = _eval_outputs(model, batch)
        d1 = _maxdiff(base, after)
        print(f"SCOPE {name} after apply vs before: {d1}")
        assert torch.equal(_stack_output(model), stack0), (
            f"the {name} head stack changed after the route was applied"
        )
        for k, d in d1.items():
            if not k.endswith((".forces", ".stress")):  # no backward kernel in the output: bitwise
                assert d == 0, (
                    f"{name} {k}: differs by {d:.3e} after apply (an output without an autograd backward is bitwise)"
                )
            else:
                top = base[k].abs().max()
                ulp = float(torch.nextafter(top, torch.full_like(top, float("inf"))) - top)
                assert d <= max(4 * spread[k], 2 * ulp), (
                    f"{name} {k}: {d:.3e} after apply vs control spread {spread[k]:.3e} (2 ulp {2 * ulp:.3e})"
                )
    print(
        f"SCOPE served {FusedHeadGemm.served()} fallbacks {FusedHeadGemm.fallbacks()} hook calls {len(results)}"
    )
    assert FusedHeadGemm.served() == {} and FusedHeadGemm.fallbacks() == {}
    assert all(r is None for r in results), (
        "a call into the hook outside a training-mode head returned a product"
    )
    applied.train()
    _eval_outputs(applied, batch)
    assert sum(FusedHeadGemm.served().values()) > 0, (
        "the applied model in training mode did not use the route"
    )


# ------------------------------------------------------------------------------------------------ GPU: recompiles under compile

_N_STEPS = 10  # more than torch._dynamo.config.recompile_limit (8): a guard that changes every call hits the limit inside this loop


def test_the_recompile_count_sees_a_recompile(record_property):
    """Control: a function compiled for one shape and called with another recompiles; the count must see it (a count that is always
    zero proves nothing)."""

    @torch.compile(backend="eager", dynamic=False)
    def f(x):
        return x * 2

    torch._dynamo.reset()
    reset_compile_counts()
    f(torch.ones(3))
    f(torch.ones(4))
    recompiles, graphs = compile_counts()
    record_property("recompile_events", logged_recompiles())
    record_property("recompiles_counter", counter_recompiles())
    record_property("unique_graphs", graphs)
    assert logged_recompiles() >= 1 and recompiles >= 1 and graphs >= 2, (
        logged_recompiles(),
        counter_recompiles(),
        graphs,
    )


def _force_vjp_arm(route, monkeypatch):
    from nvalchemi_models.models.chi._backends.cute.gemm import six_term_matmul as g
    from nvalchemi_models.models.chi.training import CompiledForceVjp

    FusedHeadGemm.clear()
    torch._dynamo.reset()
    reset_compile_counts()
    model = _step_model()
    CompiledForceVjp(compile=True, head_in_region="auto").apply(model)
    if route:
        monkeypatch.setattr(g, "_SMALL_GEMM", "0")
        FusedHeadGemm(mode="kernel").apply(model)
    batch = _batch()
    after_first = None
    for _ in range(_N_STEPS):
        model.zero_grad(set_to_none=True)
        _outputs_loss(model(batch)).backward()
        after_first = after_first or compile_counts()
    torch.cuda.synchronize()
    return compile_counts(), after_first, FusedHeadGemm.served(), FusedHeadGemm.fallbacks()


def _direct_step_arm(route, monkeypatch):
    from nvalchemi_models.models.chi._backends.cute.gemm import six_term_matmul as g
    from nvalchemi_models.models.chi._backends.cute.training import (
        graph_kernel_side,  # noqa: F401  (registers the graph hooks)
    )
    from nvalchemi_models.models.chi._training import direct_step_graph as dsg
    from nvalchemi_models.models.chi._training.routes import prepare_for_training
    from nvalchemi_models.models.chi.training import DirectStepCudaGraph
    from tests.models.chi.conftest import make_tiny_atomistics

    FusedHeadGemm.clear()
    torch._dynamo.reset()
    reset_compile_counts()
    model = make_tiny_atomistics().to("cuda")
    routes = [DirectStepCudaGraph(force=True)]
    if route:
        monkeypatch.setattr(g, "_SMALL_GEMM", "0")
        routes.append(FusedHeadGemm(mode="kernel"))
    prepare_for_training(model, routes)
    batch = _batch()

    def train_step(
        _adapted,
    ):  # the route's step contract: the forward, returning {"loss": {task: tensor}}; the caller runs the backward
        return {"loss": {"outputs": _outputs_loss(model(batch))}}

    after_first = None
    for _ in range(_N_STEPS):
        model.zero_grad(set_to_none=True)
        dsg.prepare(model, train_step, batch)(batch)["loss"]["outputs"].backward()
        after_first = after_first or compile_counts()
    torch.cuda.synchronize()
    return compile_counts(), after_first, FusedHeadGemm.served(), FusedHeadGemm.fallbacks()


@pytest.mark.cuda
@needs_gpu
@pytest.mark.parametrize(
    "arm", [_force_vjp_arm, _direct_step_arm], ids=["compiled_force_vjp", "direct_step_graph"]
)
def test_the_route_adds_no_recompiles_under_compile_and_still_counts(
    arm, monkeypatch, record_property
):
    (rc_off, graphs_off), first_off, served_off, _ = arm(False, monkeypatch)
    (rc_on, graphs_on), first_on, served_on, fallbacks_on = arm(True, monkeypatch)
    print(
        f"RECOMPILES {arm.__name__}: route off {rc_off} recompiles / {graphs_off} graphs (after step 1: {first_off[1]}), "
        f"route on {rc_on} / {graphs_on} (after step 1: {first_on[1]}), served {served_on} fallbacks {fallbacks_on}"
    )
    for name, value in (
        ("recompiles_off", rc_off),
        ("graphs_off", graphs_off),
        ("recompiles_on", rc_on),
        ("graphs_on", graphs_on),
        ("graphs_on_after_step_1", first_on[1]),
        ("served_on", str(served_on)),
    ):
        record_property(
            name, value
        )  # the junit report keeps these when the printed line is not captured
    assert served_off == {}
    assert rc_on <= rc_off and graphs_on <= graphs_off, ((rc_off, graphs_off), (rc_on, graphs_on))
    # stable after the first step: no step after it compiles anything, route on or off (a recompile or a new graph per step is the defect)
    assert (rc_off, graphs_off) == first_off and (rc_on, graphs_on) == first_on, (
        first_off,
        (rc_off, graphs_off),
        first_on,
        (rc_on, graphs_on),
    )
    assert sum(served_on.values()) > 0 and fallbacks_on == {}, (served_on, fallbacks_on)


# ------------------------------------------------------------------------------------------------ several applied models


def _tiny_head_models(n):
    from tests.models.chi.training.test_force_vjp import _two_slot_model

    return [_two_slot_model("cpu").train() for _ in range(n)]


def _apply_cpu(monkeypatch, models, modes):
    """Apply the route to CPU models as if the device were served (the hooks are what is under test). The product is replaced by a
    recorder that returns None (the reference) and keeps what the route's scope looked like at the call: ``(mode, running head calls,
    their modes)``."""
    from nvalchemi_models.models.chi._backends.cute.training import fused_head_gemm as fh

    monkeypatch.setattr(fh, "_device_reason", lambda device: None)
    seen = []

    def record(mode, a, b):
        seen.append((mode, fh._ACTIVE[0], list(fh._MODES)))
        return None

    monkeypatch.setattr(fh, "_product", record)
    for model, mode in zip(models, modes, strict=True):
        FusedHeadGemm(mode=mode).apply(model)
    return seen


def _scope_inside_the_heads(model, seen):
    """For each stacked head of ``model``: call the process-wide product hook from inside the head's forward (after the route's own
    hooks ran) and return what the recorder saw."""
    from nvalchemi_models.models.chi._heads.stacked import BatchedHeadStack

    out, handles = [], []

    def probe(module, args):
        n = len(seen)
        st.six_term_matmul_fn(torch.ones(2, 3), torch.ones(3, 2))
        out.append(seen[n])

    heads = [m for m in model.modules() if isinstance(m, BatchedHeadStack)]
    handles.extend(head.register_forward_pre_hook(probe) for head in heads)
    for head in heads:
        head(torch.ones(1, 32, head.gate_W.shape[1]))
    for h in handles:
        h.remove()
    assert out, "the model has no stacked head"
    return out


def test_each_applied_model_is_served_in_its_own_mode_and_a_third_is_not(monkeypatch):
    from nvalchemi_models.models.chi._backends.cute.training import fused_head_gemm as fh

    a, b, c = _tiny_head_models(3)
    seen = _apply_cpu(monkeypatch, [a, b], ["auto", "kernel"])
    for model, mode in ((a, "auto"), (b, "kernel")):
        assert all(s == (mode, 1, [mode]) for s in _scope_inside_the_heads(model, seen)), mode
    assert all(s[1:] == (0, []) for s in _scope_inside_the_heads(c, seen)), (
        "a model the route was not applied to ran inside the route's scope"
    )
    assert fh._ACTIVE[0] == 0 and fh._MODES == []


def test_applying_a_model_again_replaces_only_its_own_marks(monkeypatch):
    from nvalchemi_models.models.chi._backends.cute.training import fused_head_gemm as fh

    a, b = _tiny_head_models(2)
    seen = _apply_cpu(monkeypatch, [a, b], ["auto", "auto"])
    assert len(fh._GLOBAL_HANDLES) == 2
    FusedHeadGemm(mode="kernel").apply(a)
    assert len(fh._GLOBAL_HANDLES) == 2, "a second apply stacked module hooks"
    for model, mode in ((a, "kernel"), (b, "auto")):
        assert all(s == (mode, 1, [mode]) for s in _scope_inside_the_heads(model, seen)), mode


def test_clear_of_one_model_leaves_the_others_and_the_last_clear_restores_the_reference(
    monkeypatch,
):
    from nvalchemi_models.models.chi._backends.cute.training import fused_head_gemm as fh

    a, b = _tiny_head_models(2)
    seen = _apply_cpu(monkeypatch, [a, b], ["auto", "auto"])
    FusedHeadGemm.clear(a)
    assert st.six_term_matmul_fn is not None
    assert not any(hasattr(m, fh._MODE_ATTR) for m in a.modules()), (
        "the model keeps the route's mode"
    )
    assert all(s[1:] == (0, []) for s in _scope_inside_the_heads(a, seen))
    assert all(s == ("auto", 1, ["auto"]) for s in _scope_inside_the_heads(b, seen))
    FusedHeadGemm.clear(a)  # not applied any more: ignored
    assert st.six_term_matmul_fn is not None
    FusedHeadGemm.clear(b)
    assert st.six_term_matmul_fn is None and fh._GLOBAL_HANDLES == []


def test_the_counts_sum_over_the_applied_models_until_clear(monkeypatch):
    from nvalchemi_models.models.chi._backends.cute.training import fused_head_gemm as fh

    a, b = _tiny_head_models(2)
    _apply_cpu(monkeypatch, [a], ["auto"])
    fh._SERVED["x6_family"] = 3
    fh._FALLBACKS["a reason"] = 2
    FusedHeadGemm(mode="auto").apply(b)
    assert FusedHeadGemm.served() == {"x6_family": 3}
    assert FusedHeadGemm.fallbacks() == {"a reason": 2}
    FusedHeadGemm.clear()
    assert FusedHeadGemm.served() == {} and FusedHeadGemm.fallbacks() == {}


def test_a_refused_apply_leaves_the_models_already_applied_served(monkeypatch):
    a, b = _tiny_head_models(2)
    _apply_cpu(monkeypatch, [a], ["auto"])
    monkeypatch.undo()  # b is a CPU model: the real device check refuses it in kernel mode
    with pytest.raises(FusedHeadGemmRefused, match="cpu"):
        FusedHeadGemm(mode="kernel").apply(b)
    assert st.six_term_matmul_fn is not None


def _step(model, monkeypatch=None):
    out = model(_batch())
    loss = _outputs_loss(out)
    loss.backward()
    return float(loss)


@pytest.mark.cuda
@needs_gpu
def test_two_applied_models_each_match_their_single_model_step_and_each_engages(monkeypatch):
    from nvalchemi_models.models.chi._backends.cute.gemm import six_term_matmul as g

    monkeypatch.setattr(g, "_SMALL_GEMM", "0")
    FusedHeadGemm.clear()
    alone = _step_model()
    FusedHeadGemm(mode="kernel").apply(alone)
    want = _step(alone)
    FusedHeadGemm.clear()

    first, second = _step_model(), _step_model()
    FusedHeadGemm(mode="kernel").apply(first)
    FusedHeadGemm(mode="kernel").apply(second)
    before = sum(FusedHeadGemm.served().values())
    got_first = _step(first)
    after_first = sum(FusedHeadGemm.served().values())
    got_second = _step(second)
    after_second = sum(FusedHeadGemm.served().values())
    assert after_first > before, "the model applied first was not served after a second apply"
    assert after_second > after_first, "the model applied last was not served"
    # the reference product differs from the route's by ~1e-5 relative: a model that silently took it would miss this bar
    assert abs(got_first - want) <= 1e-7 * abs(want), (got_first, want)
    assert abs(got_second - want) <= 1e-7 * abs(want), (got_second, want)


def _two_model_arm(route, monkeypatch):
    from nvalchemi_models.models.chi._backends.cute.gemm import six_term_matmul as g
    from nvalchemi_models.models.chi.training import CompiledForceVjp

    FusedHeadGemm.clear()
    torch._dynamo.reset()
    reset_compile_counts()
    models = [_step_model(), _step_model()]
    for model in models:
        CompiledForceVjp(compile=True, head_in_region="auto").apply(model)
    if route:
        monkeypatch.setattr(g, "_SMALL_GEMM", "0")
        for model in models:
            FusedHeadGemm(mode="kernel").apply(model)
    batch = _batch()
    after_first = None
    for _ in range(_N_STEPS):
        for model in models:
            model.zero_grad(set_to_none=True)
            _outputs_loss(model(batch)).backward()
        after_first = after_first or compile_counts()
    torch.cuda.synchronize()
    return compile_counts(), after_first, FusedHeadGemm.served(), FusedHeadGemm.fallbacks()


@pytest.mark.cuda
@needs_gpu
def test_two_applied_models_add_no_recompiles_under_compile(monkeypatch, record_property):
    (rc_off, graphs_off), first_off, served_off, _ = _two_model_arm(False, monkeypatch)
    record_property("torch", str(torch.__version__))
    if graphs_off == 0:
        pytest.skip(
            f"the step compiled no graph on torch {torch.__version__} (it runs eagerly here): "
            "a recompile count of zero would pass for nothing"
        )
    (rc_on, graphs_on), first_on, served_on, fallbacks_on = _two_model_arm(True, monkeypatch)
    print(
        f"RECOMPILES two models: route off {rc_off} recompiles / {graphs_off} graphs (after step 1: {first_off[1]}), "
        f"route on {rc_on} / {graphs_on} (after step 1: {first_on[1]}), served {served_on} fallbacks {fallbacks_on}"
    )
    for name, value in (
        ("recompiles_off", rc_off),
        ("graphs_off", graphs_off),
        ("recompiles_on", rc_on),
        ("graphs_on", graphs_on),
        ("graphs_on_after_step_1", first_on[1]),
        ("served_on", str(served_on)),
    ):
        record_property(name, value)
    assert served_off == {}
    assert rc_on <= rc_off and graphs_on <= graphs_off, ((rc_off, graphs_off), (rc_on, graphs_on))
    assert (rc_off, graphs_off) == first_off and (rc_on, graphs_on) == first_on, (
        first_off,
        (rc_off, graphs_off),
        first_on,
        (rc_on, graphs_on),
    )
    assert sum(served_on.values()) > 0 and fallbacks_on == {}, (served_on, fallbacks_on)


def test_the_last_clear_removes_the_process_wide_module_hooks(monkeypatch):
    import torch.nn.modules.module as nm

    dicts = (
        nm._global_forward_pre_hooks,
        nm._global_forward_hooks,
        nm._global_forward_hooks_always_called,
    )
    before = [len(d) for d in dicts]
    a, b = _tiny_head_models(2)
    _apply_cpu(monkeypatch, [a, b], ["auto", "auto"])
    assert [len(d) for d in dicts] == [n + 1 for n in before], (
        "one pair of module hooks for every model"
    )
    FusedHeadGemm.clear(a)
    assert [len(d) for d in dicts] == [n + 1 for n in before], "b is still applied"
    FusedHeadGemm.clear(b)
    assert [len(d) for d in dicts] == before
    _apply_cpu(monkeypatch, [a], ["auto"])
    FusedHeadGemm.clear()
    assert [len(d) for d in dicts] == before
