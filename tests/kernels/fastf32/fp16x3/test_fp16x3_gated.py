# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Gated (SwiGLU-family) FP16x3 output operations: every gate activation on every backend.

The ``mma.sync`` kernel (sm80, sm120) uses only instructions that sm90 also
runs, so on an sm90 GPU its backends are simulated by compiling it for
``sm_90`` with each backend's fold width; on sm80/sm120 hardware the device's
own backend runs instead.
"""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from nvalchemi_models._kernels.fastf32._backend_contract import GemmBackendSpec
from nvalchemi_models._kernels.fastf32.fp16x3 import _backends, pack_fp16x3_weights
from nvalchemi_models._kernels.fastf32.registry import SM80, SM90, SM120

CUDA = torch.cuda.is_available()
CAPABILITY = torch.cuda.get_device_capability() if CUDA else None
ACTIVATIONS = ("sigmoid", "silu", "gelu_tanh")
_PACKAGE = "nvalchemi_models._kernels.fastf32"


def _simulated_mma(fold_k: int | None = None) -> GemmBackendSpec:
    """The ``mma.sync`` backend compiled for sm90: the sm80 options (default fold
    width) or, with ``fold_k=32``, sm120's."""
    options = {"gpu_arch": "sm_90"} if fold_k is None else {"gpu_arch": "sm_90", "fold_k": fold_k}
    return GemmBackendSpec(
        "fp16x3_mma_sm90" if fold_k is None else f"fp16x3_mma_sm90_fold{fold_k}",
        SM90,
        f"{_PACKAGE}.common.mma_fp16x3",
        "gemm_fp16x3_mma",
        options=options,
        gated=f"{_PACKAGE}.common.mma_fp16x3_swiglu",
    )


def _backend_cases() -> list:
    if not CUDA:
        return []
    cases = []
    own = _backends.BACKENDS.get(CAPABILITY)
    if own is not None and own.enabled and own.gated is not None:
        cases.append(pytest.param(own, id=own.name))
    if CAPABILITY == SM90:
        cases += [
            pytest.param(_simulated_mma(), id="mma_sm90_as_sm80"),
            pytest.param(_simulated_mma(32), id="mma_sm90_as_sm120"),
        ]
    return cases


BACKEND_CASES = _backend_cases()


def _gelu_tanh(t: torch.Tensor) -> torch.Tensor:
    """``F.gelu(t, approximate="tanh")`` as ``t * sigmoid(2 u)``: equal, but without
    the cancellation of ``1 + tanh(u)`` (FP64 returns 0 there for ``t < -6``)."""
    return t * torch.sigmoid(2 * (2 / torch.pi) ** 0.5 * (t + 0.044715 * t**3))


# FP64 references of the gates.
_GATES = {"sigmoid": torch.sigmoid, "silu": F.silu, "gelu_tanh": _gelu_tanh}


def test_gelu_tanh_reference():
    t = torch.linspace(-6, 6, 1001, dtype=torch.float64)
    torch.testing.assert_close(_gelu_tanh(t), F.gelu(t, approximate="tanh"), rtol=1e-12, atol=1e-14)


def _gate64(name: str, g: torch.Tensor):
    """``f(g)``, ``f'(g)``, ``f''(g)`` and the sigmoid argument ``x`` and ``dx/dg``, in FP64."""
    g = g.detach().double().requires_grad_(True)
    f = _GATES[name](g)
    (df,) = torch.autograd.grad(f.sum(), g, create_graph=True)
    (d2f,) = torch.autograd.grad(df.sum(), g)
    g = g.detach()
    if name == "gelu_tanh":
        k0 = 2.0 * (2.0 / torch.pi) ** 0.5
        x, dx = g * (k0 + k0 * 0.044715 * g**2), k0 + 3 * k0 * 0.044715 * g**2
    else:
        x, dx = g, torch.ones_like(g)
    return f.detach(), df.detach(), d2f, x, dx


def _check(result, reference, bound, what, tol=2e-6):
    error = float(((result.double() - reference).abs() / (bound + 1e-300)).max())
    assert error < tol, f"{what}: {error:.3g}"


@pytest.mark.cuda
@pytest.mark.parametrize("backend", BACKEND_CASES)
@pytest.mark.parametrize("activation", ACTIVATIONS)
@pytest.mark.parametrize("save", [False, True], ids=["nosave", "save"])
@pytest.mark.parametrize(("d_model", "d_ff"), [(384, 768), (96, 192)])
def test_forward_output_ops_matches_fp64(backend, activation, save, d_model, d_ff):
    gated = backend.load_gated()
    torch.manual_seed(0)
    w_in = torch.randn(2 * d_ff, d_model, device="cuda") / d_model**0.5
    b_in = torch.randn(2 * d_ff, device="cuda")
    perm = gated.row_permutation(d_ff, "cuda")
    planes = pack_fp16x3_weights(w_in[perm])
    for rows in (0, 1, 2, 300, 777):
        # Row scales up to 10 saturate the gates; small ones probe the center.
        x = torch.randn(rows, d_model, device="cuda")
        x *= torch.logspace(-3, 1, rows, device="cuda")[:, None].float()
        h, saved = gated.forward(x, *planes, b_in[perm], save, activation)
        assert h.shape == (rows, d_ff) and len(saved) == (2 if save else 0)
        if rows == 0:
            continue
        hidden = x.double() @ w_in.double().T + b_in.double()
        v, g = hidden.chunk(2, dim=-1)
        scale_v, scale_g = (x.double().abs() @ w_in.double().abs().T + b_in.double().abs()).chunk(
            2, dim=-1
        )
        f, df, d2f, arg, darg = _gate64(activation, g)
        # The GEMM's errors (relative to its scale) propagated through the gate,
        # plus the activation's own approximation error (see _gated) and flushes
        # (sigmoids below 2**-126 are zero; f' scales them by up to |g| dx/dg).
        tiny = 2.0**-100
        approx = 1 + arg.abs()
        _check(
            h,
            v * f,
            f.abs() * scale_v + (v * df).abs() * scale_g + (v * f).abs() * approx + v.abs() * tiny,
            "h",
        )
        if not save:
            continue
        if activation == "sigmoid":
            assert saved[0].data_ptr() == h.data_ptr()  # h itself
            _check(saved[1], f, df.abs() * scale_g + f * approx + tiny, "s")
        else:
            assert saved[0].data_ptr() != h.data_ptr()
            s = torch.sigmoid(arg)
            df_scale = s * (1 + g.abs() * (1 - s) * darg)
            _check(saved[0], f, df.abs() * scale_g + f.abs() * approx + tiny, "f(g)")
            _check(
                saved[1],
                v * df,
                df.abs() * scale_v
                + (v * d2f).abs() * scale_g
                + (v * df_scale).abs() * approx
                + v.abs() * (1 + g.abs() * darg) * tiny,
                "v f'(g)",
            )


@pytest.mark.cuda
@pytest.mark.parametrize("backend", BACKEND_CASES)
@pytest.mark.parametrize("activation", ACTIVATIONS)
@pytest.mark.parametrize(("d_model", "d_ff"), [(384, 768), (64, 160)])
def test_grad_output_ops_matches_fp64(backend, activation, d_model, d_ff):
    gated = backend.load_gated()
    torch.manual_seed(1)
    w_out = torch.randn(d_model, d_ff, device="cuda") / d_ff**0.5
    planes = pack_fp16x3_weights(w_out.T)
    for rows in (0, 1, 2, 300, 777):
        dy = torch.randn(rows, d_model, device="cuda") * 1e3
        a = torch.randn(rows, d_ff, device="cuda")
        b = torch.rand(rows, d_ff, device="cuda")  # s in (0, 1) for the sigmoid gate
        result = gated.grad(dy, *planes, (a, b), activation)
        assert result.shape == (rows, 2 * d_ff)
        if rows == 0:
            continue
        dh = dy.double() @ w_out.double()
        bound = dy.double().abs() @ w_out.double().abs() + dh.abs()
        a64, b64 = a.double(), b.double()
        # sigmoid saves (h, s); the others the partials (f(g), v f'(g)).
        dv_factor, dg_factor = (b64, a64 * (1 - b64)) if activation == "sigmoid" else (a64, b64)
        dv, dg = result.double().chunk(2, dim=-1)
        _check(dv, dh * dv_factor, bound * dv_factor.abs(), "dv")
        _check(dg, dh * dg_factor, bound * dg_factor.abs(), "dg")


@pytest.mark.exact_capability(9, 0)
@pytest.mark.parametrize("fold_k", [64, 32])
@pytest.mark.parametrize("bias", [False, True], ids=["no_bias", "bias"])
def test_mma_linear_matches_fp64_on_sm90(fold_k, bias):
    """The linear ``mma.sync`` kernel (sm80, sm120) behind its output operations interface."""
    from nvalchemi_models._kernels.fastf32.common.mma_fp16x3 import gemm_fp16x3_mma

    torch.manual_seed(2)
    w = torch.randn(288, 640, device="cuda")
    b = torch.randn(288, device="cuda") if bias else None
    planes = pack_fp16x3_weights(w)
    for rows in (1, 2, 777):
        a = torch.randn(rows, 640, device="cuda")
        a *= torch.logspace(-8, 8, 640, device="cuda").float()
        c = gemm_fp16x3_mma(a, *planes, b, fold_k=fold_k, gpu_arch="sm_90")
        exact = a.double() @ w.double().T
        scale = a.double().abs() @ w.double().abs().T
        if bias:
            exact, scale = exact + b.double(), scale + b.double().abs()
        assert float(((c.double() - exact).abs() / scale).max()) < 5e-7


def _linears(d_model: int, d_ff: int, seed: int = 0) -> tuple[nn.Linear, nn.Linear]:
    torch.manual_seed(seed)
    w_in = nn.Linear(d_model, 2 * d_ff, device="cuda").eval().requires_grad_(False)
    w_out = nn.Linear(d_ff, d_model, device="cuda").eval().requires_grad_(False)
    with torch.no_grad():
        w_in.bias.normal_()
        w_out.bias.normal_()
    return w_in, w_out


def _reference(w_in, w_out, activation, x, dy):
    x64 = x.detach().double().requires_grad_(True)
    value, gate = (x64 @ w_in.weight.double().T + w_in.bias.double()).chunk(2, dim=-1)
    y = (value * _GATES[activation](gate)) @ w_out.weight.double().T + w_out.bias.double()
    (dx,) = torch.autograd.grad(y, x64, dy.double())
    return y.detach(), dx


def _max_rel(result: torch.Tensor, reference: torch.Tensor) -> float:
    return float((result.double() - reference).abs().max() / reference.abs().max())


@pytest.mark.cuda
@pytest.mark.parametrize("backend", BACKEND_CASES)
@pytest.mark.parametrize("activation", ACTIVATIONS)
def test_module_forward_and_input_gradient(monkeypatch, backend, activation):
    from nvalchemi_models._kernels.fastf32.fp16x3.gated_feed_forward import FP16x3GatedFeedForward

    monkeypatch.setattr(_backends, "BACKENDS", {**_backends.BACKENDS, CAPABILITY: backend})
    w_in, w_out = _linears(256, 512)
    block = FP16x3GatedFeedForward.from_linears(w_in, w_out, activation)
    assert block.backend_name == backend.name and block.activation == activation
    assert block.backend == f"{backend.name}_gated_{activation}"
    for rows in (1, 5, 777):
        x = torch.randn(2, rows, 256, device="cuda").requires_grad_(True)
        y = block(x)
        assert y.shape == x.shape
        dy = torch.randn_like(y) * 1e4
        (dx,) = torch.autograd.grad(y, x, dy)
        y_ref, dx_ref = _reference(w_in, w_out, activation, x, dy)
        assert _max_rel(y, y_ref) < 1e-6
        assert _max_rel(dx, dx_ref) < 1e-6
        with torch.no_grad():  # nothing saved, same result
            torch.testing.assert_close(block(x), y, rtol=0, atol=0)


@pytest.mark.cuda
@pytest.mark.compile
@pytest.mark.skipif(not BACKEND_CASES, reason="no FP16x3 gated backend on this device")
@pytest.mark.parametrize("activation", ["silu", "gelu_tanh"])
def test_module_compiles_fullgraph(activation):
    from nvalchemi_models._kernels.fastf32.fp16x3.gated_feed_forward import FP16x3GatedFeedForward

    torch._dynamo.reset()
    w_in, w_out = _linears(128, 256, seed=3)
    block = FP16x3GatedFeedForward.from_linears(w_in, w_out, activation)
    run = torch.compile(block, fullgraph=True, dynamic=True)
    for rows in (5, 300):
        x = torch.randn(rows, 128, device="cuda").requires_grad_(True)
        y = run(x)
        dy = torch.randn_like(y)
        (dx,) = torch.autograd.grad(y, x, dy)
        y_eager = block(x)
        (dx_eager,) = torch.autograd.grad(y_eager, x, dy)
        torch.testing.assert_close(y, y_eager, rtol=0, atol=0)
        torch.testing.assert_close(dx, dx_eager, rtol=0, atol=0)


@pytest.mark.exact_capability(9, 0)
def test_prepared_block_runs_only_on_its_backend(monkeypatch):
    from nvalchemi_models._kernels.fastf32.fp16x3.gated_feed_forward import FP16x3GatedFeedForward

    block = FP16x3GatedFeedForward.from_linears(*_linears(128, 256), "silu")
    monkeypatch.setattr(_backends, "BACKENDS", {**_backends.BACKENDS, SM90: _simulated_mma()})
    with pytest.raises(RuntimeError, match="prepared for fp16x3_wgmma_sm90"):
        block(torch.randn(4, 128, device="cuda"))


@pytest.mark.cuda
@pytest.mark.skipif(not BACKEND_CASES, reason="no FP16x3 gated backend on this device")
def test_from_linears_fails_closed():
    from nvalchemi_models._kernels.fastf32.fp16x3.gated_feed_forward import FP16x3GatedFeedForward

    w_in, w_out = _linears(64, 128)
    with pytest.raises(ValueError, match="unknown gate activation"):
        FP16x3GatedFeedForward.from_linears(w_in, w_out, "relu")
    with pytest.raises(ValueError, match="2 \\* d_ff"):
        FP16x3GatedFeedForward.from_linears(w_out, w_in)
    with pytest.raises(RuntimeError, match="eval mode"):
        FP16x3GatedFeedForward.from_linears(w_in.train(), w_out)
    w_in.eval()
    with pytest.raises(RuntimeError, match="frozen"):
        FP16x3GatedFeedForward.from_linears(w_in, w_out.requires_grad_(True))
    with pytest.raises(RuntimeError, match="d_ff=96"):
        FP16x3GatedFeedForward.from_linears(*_linears(64, 96))


# --------------------------------------------------------------------------
# Backend gating (simulated capabilities; no GPU of the architecture needed)
# --------------------------------------------------------------------------
def _simulate(monkeypatch, capability):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(_backends, "_capability", lambda device=None: capability)


def test_gated_output_ops_on_every_registered_backend(monkeypatch):
    pytest.importorskip("cutlass.cute")
    from nvalchemi_models._kernels.fastf32.fp16x3.gated_feed_forward import (
        fp16x3_swiglu_unsupported_reason,
    )

    modules = {
        SM80: "mma_fp16x3_swiglu",
        SM90: "wgmma_fp16x3_swiglu",
        SM120: "mma_fp16x3_swiglu",
    }
    assert {c: b.gated.rpartition(".")[2] for c, b in _backends.BACKENDS.items()} == modules
    for capability in (SM80, SM90):
        _simulate(monkeypatch, capability)
        assert fp16x3_swiglu_unsupported_reason(384, 768) is None
        assert "d_ff=96" in fp16x3_swiglu_unsupported_reason(384, 96)
        assert "d_model=48" in fp16x3_swiglu_unsupported_reason(48, 768)
        gated = _backends.backend_for().load_gated()
        assert gated.block == 64
        perm = gated.row_permutation(192)
        assert sorted(perm.tolist()) == list(range(384))
        assert (perm.view(-1, 128)[:, 64:] == perm.view(-1, 128)[:, :64] + 192).all()


def test_sm120_gated_output_ops_are_opt_in(monkeypatch):
    pytest.importorskip("cutlass.cute")
    from nvalchemi_models._kernels.fastf32.fp16x3.gated_feed_forward import (
        fp16x3_swiglu_unsupported_reason,
    )

    backend = _backends.BACKENDS[SM120]
    _simulate(monkeypatch, SM120)
    monkeypatch.delenv(backend.opt_in, raising=False)
    reason = fp16x3_swiglu_unsupported_reason(384, 768)
    assert reason is not None and "no backend for sm120" in reason and backend.opt_in in reason
    monkeypatch.setenv(backend.opt_in, "1")
    assert fp16x3_swiglu_unsupported_reason(384, 768) is None
    gated = backend.load_gated()
    # The sm120 options (compile target, 32-wide folds for its 99 KB of shared
    # memory) are bound to the gated entries too.
    assert gated.forward.keywords == gated.grad.keywords == backend.options


def test_backend_without_gated_output_ops_has_a_reason(monkeypatch):
    pytest.importorskip("cutlass.cute")
    import dataclasses

    from nvalchemi_models._kernels.fastf32.fp16x3.gated_feed_forward import (
        fp16x3_swiglu_unsupported_reason,
    )

    plain = dataclasses.replace(_backends.BACKENDS[SM80], gated=None)
    monkeypatch.setattr(_backends, "BACKENDS", {SM80: plain})
    _simulate(monkeypatch, SM80)
    assert "no FP16x3 gated" in fp16x3_swiglu_unsupported_reason(384, 768)
    with pytest.raises(RuntimeError, match="no gated output operations"):
        plain.load_gated()


@pytest.mark.parametrize(("gpu_arch", "fold_k"), [("sm_80", 64), ("sm_120", 32)])
def test_mma_gated_output_ops_compile_for_their_targets(gpu_arch, fold_k):
    """Compile only (no GPU of the architecture needed): the heaviest gate, forward and grad."""
    pytest.importorskip("cutlass.cute")
    from nvalchemi_models._kernels.fastf32.common.gated import GELU_TANH
    from nvalchemi_models._kernels.fastf32.common.mma_fp16x3 import _compiled
    from nvalchemi_models._kernels.fastf32.common.mma_fp16x3_swiglu import (
        _forward_output_ops,
        _grad_output_ops,
    )

    assert _compiled(256, 768, fold_k, gpu_arch, _forward_output_ops(GELU_TANH, True, True))
    assert _compiled(256, 384, fold_k, gpu_arch, _grad_output_ops(GELU_TANH))
