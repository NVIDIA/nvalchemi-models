# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``FusedNorms``: the fp32 RMSNorm training route on the fused twice-differentiable kernels.

CPU tests: the route protocol, mode validation, ``apply`` on a model the kernels cannot serve (nothing changes, the report says why),
the strict mode's refusal, and the typed shape errors that need no device. CUDA tests: the ``hidden`` and ``query_key`` kernels against
the fp64 torch norm, entry by entry (forward, force-leg backward, outer backward, double backward), over the admitted width / row
tables, the strided fused-projection view, zero rows, and the module-level route on a CUDA model.
"""

from __future__ import annotations

import copy
import re

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from nvalchemi_models.models.chi._backends.cute.training import fused_norm_functions as fnf
from nvalchemi_models.models.chi._backends.cute.training.fused_norms import (
    FusedNorms,
    FusedNormShapeError,
    FusedNormsRefused,
)
from nvalchemi_models.models.chi._kernels._operations import kernel_usable
from nvalchemi_models.models.chi._training.routes import TrainingRoute, prepare_for_training

EPS = 1e-6

_HAS_CUDA = torch.cuda.is_available()
gpu = pytest.mark.skipif(not _HAS_CUDA, reason="needs a CUDA device")


class _TinyNormModel(nn.Module):
    """A hidden norm, per-head query / key norms and a linear: the norm modules of a decoder layer, on any device."""

    def __init__(self, width: int = 256, head_dim: int = 128, dtype=torch.float32, device="cpu"):
        super().__init__()
        self.norm = nn.RMSNorm(width, eps=EPS, dtype=dtype, device=device)
        self.q_norm = nn.RMSNorm(head_dim, eps=EPS, dtype=dtype, device=device)
        self.k_norm = nn.RMSNorm(head_dim, eps=EPS, dtype=dtype, device=device)
        self.proj = nn.Linear(width, width, dtype=dtype, device=device)
        for p in self.parameters():
            nn.init.normal_(p, std=0.5)

    def forward(self, x: torch.Tensor, qk: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.proj(self.norm(x)), self.q_norm(qk) + self.k_norm(qk)


@pytest.fixture
def runtime():
    """A registered norm runtime (the registry holds it weakly: keep the object alive for the test)."""
    rt = fnf.NormRuntime()
    fnf.register_runtime(rt)
    return rt


@pytest.fixture
def kernels():
    """Skip unless every kernel the route needs loads on the current device."""
    if not _HAS_CUDA:
        pytest.skip("needs a CUDA device")
    dev = torch.device("cuda", torch.cuda.current_device())
    for op in (*fnf.KIND_OPS.values(), fnf.DOUBLE_BACKWARD_OP):
        if not kernel_usable(op, dev):
            pytest.skip(f"kernel {op} does not load on {dev}")


# ----------------------------------------------------------------------------------------------------------- CPU
def test_route_satisfies_the_training_route_protocol():
    assert isinstance(FusedNorms(), TrainingRoute)
    assert isinstance(FusedNorms(mode="kernel"), TrainingRoute)


@pytest.mark.parametrize("mode", ["auto", "kernel"])
def test_valid_modes_construct(mode):
    assert FusedNorms(mode=mode).mode == mode


@pytest.mark.parametrize("mode", ["off", "Auto", "", None, 1])
def test_invalid_mode_is_a_value_error(mode):
    with pytest.raises(ValueError, match="mode"):
        FusedNorms(mode=mode)


def test_route_is_frozen():
    with pytest.raises(AttributeError):
        FusedNorms().mode = "kernel"  # type: ignore[misc]


def test_apply_on_a_cpu_model_reports_canonical_and_changes_nothing():
    torch.manual_seed(0)
    model = _TinyNormModel()
    classes = {n: type(m) for n, m in model.named_modules()}
    keys = list(model.state_dict())
    x, qk = torch.randn(5, 256), torch.randn(5, 4, 128)
    before = model(x, qk)
    line = FusedNorms().apply(model)
    assert "fused norms [auto]" in line and "fused none" in line
    assert "canonical" in line and "cpu" in line
    assert {n: type(m) for n, m in model.named_modules()} == classes
    assert list(model.state_dict()) == keys
    for a, b in zip(before, model(x, qk), strict=True):
        assert torch.equal(a, b)


def test_apply_names_each_reason_a_norm_stays_canonical():
    model = _TinyNormModel(dtype=torch.float64)
    line = FusedNorms().apply(model)
    assert "hidden: weight torch.float64" in line
    assert "query_key: weight torch.float64" in line
    odd = nn.Sequential(nn.RMSNorm(100, eps=EPS))
    assert "hidden width 100" in FusedNorms().apply(odd)
    assert "eps is None" in FusedNorms().apply(nn.Sequential(nn.RMSNorm(256)))


def test_apply_without_a_norm_module_reports_none_fused():
    line = FusedNorms().apply(nn.Sequential(nn.Linear(4, 4)))
    assert "fused none" in line and "canonical" not in line


def test_prepare_for_training_runs_the_route_and_sets_training_mode():
    model = _TinyNormModel().eval()
    lines = prepare_for_training(model, [FusedNorms()])
    assert model.training and len(lines) == 1 and lines[0].startswith("fused norms")


def test_kernel_mode_refuses_a_cpu_model_and_names_the_norms():
    with pytest.raises(FusedNormsRefused, match="not every norm can run on the kernels") as ei:
        FusedNorms(mode="kernel").apply(_TinyNormModel())
    msg = str(ei.value)
    assert "hidden" in msg and "query_key" in msg


def test_kernel_mode_refuses_a_model_without_norms():
    with pytest.raises(FusedNormsRefused, match="no RMSNorm module"):
        FusedNorms(mode="kernel").apply(nn.Linear(4, 4))


def test_refusal_is_a_value_error():
    assert issubclass(FusedNormsRefused, ValueError)
    assert issubclass(FusedNormShapeError, ValueError)


def test_a_cpu_tensor_is_a_typed_shape_error():
    x, g = torch.randn(4, 128), torch.ones(128)
    with pytest.raises(FusedNormShapeError, match="needs a CUDA tensor"):
        fnf.fused_rmsnorm(x, g, 0, EPS, kind="hidden")


def test_an_unknown_kind_is_a_value_error():
    with pytest.raises(ValueError, match="kind"):
        fnf.fused_rmsnorm(torch.randn(4, 128), torch.ones(128), 0, EPS, kind="bogus")


@pytest.mark.parametrize(
    "shape,dtype,why",
    [
        ((4, 128), torch.bfloat16, "fp32 only"),
        ((4, 100), torch.float32, "outside the table"),
        ((4, 64), torch.float32, "outside the table"),
        ((4, 8192), torch.float32, "outside the table"),
        ((4, 3, 128), torch.float32, r"must be \(M, D\)"),
    ],
)
def test_hidden_layout_validation(shape, dtype, why):
    x = torch.empty(shape, dtype=dtype)
    g = torch.ones(shape[-1], dtype=torch.float32)
    reason = fnf.validate_hidden_layout(x, g)
    assert reason is not None and re.search(why, reason), reason


def test_hidden_layout_validation_accepts_the_table_and_refuses_a_strided_view():
    g = torch.ones(256)
    assert fnf.validate_hidden_layout(torch.empty(8, 256), g) is None
    assert "contiguous" in fnf.validate_hidden_layout(torch.empty(256, 8).t(), g)


@pytest.mark.parametrize("dh,h", [(64, 1), (64, 64), (128, 1), (128, 16)])
def test_query_key_layout_accepts_the_table(dh, h):
    assert fnf.validate_query_key_layout(torch.empty(5, h, dh), torch.ones(dh)) is None


@pytest.mark.parametrize(
    "shape,why",
    [
        ((5, 4, 96), "not in"),
        ((5, 65, 128), "outside"),
        ((5, 0, 128), "outside"),
        ((5, 128), "must be"),
    ],
)
def test_query_key_layout_refuses_outside_the_table(shape, why):
    reason = fnf.validate_query_key_layout(torch.empty(shape))
    assert reason is not None and why in reason


def test_query_key_layout_refuses_a_misstrided_view():
    buf = torch.empty(6000)
    assert "multiples of 4" in fnf.validate_query_key_layout(
        buf.as_strided((5, 4, 128), (601, 130, 1))
    )
    assert "inner stride" in fnf.validate_query_key_layout(
        buf.as_strided((5, 4, 128), (1024, 256, 2))
    )


# ----------------------------------------------------------------------------------------------------------- CUDA
def _rel(a: torch.Tensor, ref: torch.Tensor) -> float:
    """Relative L2 error of ``a`` against the fp64 oracle ``ref`` (1.0 for a zero oracle with a non-zero ``a``)."""
    d = (a.detach().double() - ref.detach()).norm().item()
    n = ref.detach().norm().item()
    return d / n if n > 0 else d


def _canonical(x: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
    return F.rms_norm(x, (x.shape[-1],), g, EPS)


def _weights(shape_x, n, device, dtype, seed):
    gen = torch.Generator(device=device).manual_seed(seed)
    return tuple(
        torch.randn(s, generator=gen, device=device, dtype=dtype)
        for s in (shape_x, shape_x, (n,), shape_x)
    )


def _force_step(fn, x, g, w):
    """Forward, a force-leg backward under ``create_graph``, then the outer backward through all of it (the double backward)."""
    w1, w2, w3, w4 = w
    y = fn(x, g)
    dx, dg = torch.autograd.grad((y * w1).sum(), (x, g), create_graph=True)
    # the gain gradient ``dg`` is returned for the check but does not enter the outer loss: a cotangent on it is a third derivative
    # through the gain, which the fused double backward refuses
    outer = (dx * w2).sum() + (y * w4).sum()
    gx, gg = torch.autograd.grad(outer, (x, g))
    return y, dx, dg, gx, gg


def _scaled_rows(m, shape, seed):
    """Rows (``m`` of them) with spread magnitudes (per-row scale exp(N(0, 1))), so a row-reduction error cannot hide in uniform data."""
    gen = torch.Generator(device="cuda").manual_seed(seed)
    scale = torch.exp(torch.randn((*shape[:-1], 1), generator=gen, device="cuda"))
    return torch.randn(shape, generator=gen, device="cuda") * scale


def _check_step(fused_fn, x32, g32, tol_first=5e-6, tol_second=3e-5):
    x64 = x32.detach().double().contiguous().requires_grad_()
    g64 = g32.detach().double().requires_grad_()
    w = _weights(tuple(x32.shape), g32.shape[0], "cuda", torch.float32, seed=7)
    got = _force_step(fused_fn, x32, g32, w)
    ref = _force_step(_canonical, x64, g64, tuple(t.double() for t in w))
    names = (
        "forward",
        "force backward dx",
        "force backward dg",
        "double backward dx",
        "double backward dg",
    )
    tols = (tol_first, tol_first, tol_first, tol_second, tol_second)
    for name, a, b, tol in zip(names, got, ref, tols, strict=True):
        assert a.shape == b.shape, name
        assert torch.isfinite(a).all(), name
        assert _rel(a, b) <= tol, (name, _rel(a, b))


@gpu
@pytest.mark.cuda
@pytest.mark.parametrize("m", [1, 127, 128, 2047, 2048, 8193])
@pytest.mark.parametrize("d", [768, 1024, 1280, 2048])
def test_hidden_matches_the_fp64_norm_through_the_double_backward(kernels, runtime, d, m):
    x = _scaled_rows(m, (m, d), seed=1).requires_grad_()
    g = torch.randn(
        d, device="cuda", generator=torch.Generator(device="cuda").manual_seed(2)
    ).requires_grad_()
    _check_step(lambda a, b: fnf.fused_rmsnorm(a, b, runtime.rid, EPS, kind="hidden"), x, g)


@gpu
@pytest.mark.cuda
def test_hidden_zero_padding_rows_are_finite(kernels, runtime):
    x = _scaled_rows(130, (130, 1024), seed=3)
    x[[0, 64, 129]] = 0.0  # a padded row: rstd = eps^-1/2, no NaN
    x = x.requires_grad_()
    g = torch.ones(1024, device="cuda", requires_grad=True)
    _check_step(lambda a, b: fnf.fused_rmsnorm(a, b, runtime.rid, EPS, kind="hidden"), x, g)


@gpu
@pytest.mark.cuda
def test_hidden_leading_dims_merge_without_a_copy(kernels, runtime):
    x = _scaled_rows(6, (2, 3, 768), seed=4).requires_grad_()
    g = torch.ones(768, device="cuda", requires_grad=True)
    y = fnf.fused_rmsnorm(x, g, runtime.rid, EPS, kind="hidden")
    assert y.shape == x.shape
    assert _rel(y, _canonical(x.detach().double(), g.detach().double())) <= 5e-6


@gpu
@pytest.mark.cuda
def test_hidden_rows_above_one_chunk_sum_the_gain_gradient(kernels, runtime):
    """More rows than one kernel call takes (the wrapper cuts row chunks and sums the gain gradients)."""
    m = fnf.MAX_ROWS + 1000
    x = _scaled_rows(m, (m, 128), seed=5).requires_grad_()
    g = torch.randn(
        128, device="cuda", generator=torch.Generator(device="cuda").manual_seed(6)
    ).requires_grad_()
    _check_step(lambda a, b: fnf.fused_rmsnorm(a, b, runtime.rid, EPS, kind="hidden"), x, g)


def _fused_view(m, h, dh, extra=8, seed=0):
    """``(m, h, dh)`` fp32 leaf inside a fused-projection-like buffer (row stride 3 h dh + extra, head stride 3 dh)."""
    rs, hs = 3 * h * dh + extra, 3 * dh
    buf = _scaled_rows(m, (m, rs), seed=seed)
    return buf.as_strided((m, h, dh), (rs, hs, 1))


@gpu
@pytest.mark.cuda
@pytest.mark.parametrize("m", [1, 127, 128, 2047, 2048, 8193])
@pytest.mark.parametrize("h", [1, 16, 64])
def test_query_key_strided_view_matches_the_fp64_norm(kernels, runtime, h, m):
    dh = 128
    x = _fused_view(m, h, dh, seed=h).requires_grad_()
    assert not x.is_contiguous() or h == 1
    g = torch.randn(
        dh, device="cuda", generator=torch.Generator(device="cuda").manual_seed(9)
    ).requires_grad_()
    _check_step(lambda a, b: fnf.fused_rmsnorm(a, b, runtime.rid, EPS, kind="query_key"), x, g)


@gpu
@pytest.mark.cuda
def test_query_key_head_dim_64(kernels, runtime):
    x = _fused_view(300, 8, 64, seed=11).requires_grad_()
    g = torch.randn(
        64, device="cuda", generator=torch.Generator(device="cuda").manual_seed(12)
    ).requires_grad_()
    _check_step(lambda a, b: fnf.fused_rmsnorm(a, b, runtime.rid, EPS, kind="query_key"), x, g)


@gpu
@pytest.mark.cuda
def test_query_key_four_dim_packed_view_keeps_its_shape(kernels, runtime):
    """``(P, N, H, DH)`` rows of a fused projection: the leading dims merge through the view, the output keeps the shape."""
    p, n, h, dh = 2, 64, 8, 128
    rs, hs = 3 * h * dh + 8, 3 * dh
    buf = _scaled_rows(p * n, (p, n, rs), seed=13)
    x = buf.as_strided((p, n, h, dh), (n * rs, rs, hs, 1)).requires_grad_()
    g = torch.ones(dh, device="cuda", requires_grad=True)
    y = fnf.fused_rmsnorm(x, g, runtime.rid, EPS, kind="query_key")
    assert y.shape == x.shape
    assert _rel(y, _canonical(x.detach().double(), g.detach().double())) <= 5e-6
    w = torch.randn(y.shape, device="cuda", generator=torch.Generator("cuda").manual_seed(3))
    dx, dg = torch.autograd.grad((y * w).sum(), (x, g))
    ref_x = x.detach().double().requires_grad_()
    ref_g = g.detach().double().requires_grad_()
    rdx, rdg = torch.autograd.grad((_canonical(ref_x, ref_g) * w.double()).sum(), (ref_x, ref_g))
    assert _rel(dx, rdx) <= 5e-6 and _rel(dg, rdg) <= 5e-6


@gpu
@pytest.mark.cuda
@pytest.mark.parametrize("kind", ["hidden", "query_key"])
def test_zero_rows_return_empty_results(kernels, runtime, kind):
    """M == 0: the wrapper returns the empty result (and a zero gain gradient) instead of raising."""
    x = torch.empty(
        (0, 128) if kind == "hidden" else (0, 4, 128), device="cuda", requires_grad=True
    )
    g = torch.ones(128, device="cuda", requires_grad=True)
    y = fnf.fused_rmsnorm(x, g, runtime.rid, EPS, kind=kind)
    assert y.shape == x.shape and y.numel() == 0
    dx, dg = torch.autograd.grad(y.sum(), (x, g))
    assert dx.shape == x.shape and dx.numel() == 0
    assert dg.shape == g.shape and not dg.any()


@gpu
@pytest.mark.cuda
@pytest.mark.parametrize(
    "kind,shape,dtype,why",
    [
        ("hidden", (8, 100), torch.float32, "outside the table"),
        ("hidden", (8, 64), torch.float32, "outside the table"),
        ("hidden", (8, 8192), torch.float32, "outside the table"),
        ("hidden", (8, 128), torch.bfloat16, "fp32 only"),
        ("hidden", (8, 128), torch.float64, "fp32 only"),
        ("hidden", (128,), torch.float32, "needs >= 2 dims"),
        ("query_key", (8, 4, 96), torch.float32, "not in"),
        ("query_key", (8, 65, 128), torch.float32, "outside"),
        ("query_key", (8, 4, 128), torch.bfloat16, "must be fp32"),
        ("query_key", (8, 128), torch.float32, "needs >= 3 dims"),
    ],
)
def test_input_outside_the_table_raises_the_typed_error(runtime, kind, shape, dtype, why):
    x = torch.randn(shape, device="cuda").to(dtype)
    g = torch.ones(shape[-1], device="cuda")
    with pytest.raises(FusedNormShapeError, match=why):
        fnf.fused_rmsnorm(x, g, runtime.rid, EPS, kind=kind)


@gpu
@pytest.mark.cuda
def test_a_non_contiguous_hidden_input_is_a_typed_error(runtime):
    x = torch.randn(768, 8, device="cuda").t()
    with pytest.raises(FusedNormShapeError, match="contiguous"):
        fnf.fused_rmsnorm(x, torch.ones(768, device="cuda"), runtime.rid, EPS, kind="hidden")


@gpu
@pytest.mark.cuda
def test_a_gain_of_the_wrong_width_is_a_typed_error(runtime):
    x = torch.randn(8, 256, device="cuda")
    with pytest.raises(FusedNormShapeError, match="gain"):
        fnf.fused_rmsnorm(x, torch.ones(128, device="cuda"), runtime.rid, EPS, kind="hidden")


def _cuda_model(**kw):
    torch.manual_seed(0)
    return _TinyNormModel(device="cuda", **kw)


@gpu
@pytest.mark.cuda
def test_apply_fuses_the_admitted_norms_and_keeps_parameters(kernels):
    model = _cuda_model()
    keys = list(model.state_dict())
    weights = {n: p.data_ptr() for n, p in model.named_parameters()}
    line = FusedNorms().apply(model)
    assert "fused 1 hidden" in line and "2 query_key" in line and "canonical" not in line
    assert list(model.state_dict()) == keys
    assert {n: p.data_ptr() for n, p in model.named_parameters()} == weights
    assert type(model.norm).__name__ == "FusedRMSNorm" and isinstance(model.norm, nn.RMSNorm)
    again = FusedNorms().apply(model)  # a second apply reuses the installed modules
    assert "fused 1 hidden" in again and "2 query_key" in again
    assert type(model.norm).__mro__[1].__name__ == "_FusedNormMixin"


@gpu
@pytest.mark.cuda
def test_fused_module_matches_canonical_in_training_and_is_unchanged_in_eval(kernels):
    canon = _cuda_model()
    fused = copy.deepcopy(canon)
    FusedNorms(mode="kernel").apply(fused)
    gen = torch.Generator(device="cuda").manual_seed(3)
    x = torch.randn(64, 256, device="cuda", generator=gen)
    qk = _fused_view(64, 4, 128, seed=3)
    fused.train()
    canon.train()
    for a, b in zip(fused(x, qk), canon(x, qk), strict=True):
        assert (a - b).norm() <= 5e-6 * b.norm()
    fused.eval()
    canon.eval()
    with torch.no_grad():
        for a, b in zip(fused(x, qk), canon(x, qk), strict=True):
            assert torch.equal(a, b)


@gpu
@pytest.mark.cuda
def test_fused_module_training_step_matches_canonical_for_three_steps(kernels):
    """A force-style loss (gradient of an energy with ``create_graph``) over three SGD steps: losses and weights track the canonical model."""
    canon = _cuda_model()
    fused = copy.deepcopy(canon)
    FusedNorms().apply(fused)
    models = (canon, fused)
    opts = [torch.optim.SGD(m.parameters(), lr=1e-2) for m in models]
    gen = torch.Generator(device="cuda").manual_seed(4)
    losses = ([], [])
    for _ in range(3):
        x0 = torch.randn(64, 256, device="cuda", generator=gen)
        qk0 = torch.randn(64, 4, 128, device="cuda", generator=gen)
        for m, opt, out in zip(models, opts, losses, strict=True):
            m.train()
            x = x0.clone().requires_grad_()
            h, qkn = m(x, qk0)
            energy = h.pow(2).sum() + qkn.pow(2).sum()
            (force,) = torch.autograd.grad(energy, x, create_graph=True)
            loss = force.pow(2).mean() + 1e-3 * energy
            opt.zero_grad()
            loss.backward()
            opt.step()
            out.append(loss.item())
    for a, b in zip(*losses, strict=True):
        assert abs(a - b) <= 1e-4 * abs(a), losses
    for (n, p), q in zip(canon.named_parameters(), fused.parameters(), strict=True):
        assert (p - q).norm() <= 1e-4 * p.norm().clamp_min(1.0), n


@gpu
@pytest.mark.cuda
def test_kernel_mode_refuses_a_model_with_a_norm_outside_the_table(kernels):
    model = _cuda_model(dtype=torch.float32)
    model.extra = nn.RMSNorm(100, eps=EPS, device="cuda")
    with pytest.raises(FusedNormsRefused, match="hidden width 100"):
        FusedNorms(mode="kernel").apply(model)
    line = FusedNorms(mode="auto").apply(model)
    assert "hidden width 100" in line and "canonical" in line and "fused 1 hidden" in line


@gpu
@pytest.mark.cuda
def test_apply_leaves_a_non_fp32_cuda_model_canonical(kernels):
    model = _cuda_model(dtype=torch.bfloat16)
    line = FusedNorms().apply(model)
    assert "fused none" in line and "weight torch.bfloat16" in line
    assert type(model.norm) is nn.RMSNorm
