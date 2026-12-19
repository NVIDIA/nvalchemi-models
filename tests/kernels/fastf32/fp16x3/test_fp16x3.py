# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import pytest
import torch
from torch import nn

from nvalchemi_models._kernels.fastf32.fp16x3 import (
    fp16x3_unsupported_reason,
    gemm_fp16x3,
    pack_fp16x3_weights,
)

CUDA = torch.cuda.is_available()
UNSUPPORTED = fp16x3_unsupported_reason() if CUDA else "FP16x3 needs CUDA"
# Every registered backend must pass the tests marked ``backend``.
backend = pytest.mark.skipif(UNSUPPORTED is not None, reason=str(UNSUPPORTED))


def _relative_error(result: torch.Tensor, a: torch.Tensor, w: torch.Tensor) -> float:
    """Max componentwise error against FP64, relative to sum |a| |w| (the FP32 bound's scale)."""
    exact = a.double() @ w.double().T
    scale = a.double().abs() @ w.double().abs().T
    return float(((result.double() - exact).abs() / scale.clamp_min(1e-300)).max())


@pytest.mark.cuda
@backend
@pytest.mark.parametrize("rows", [0, 1, 2, 300, pytest.param(4097, marks=pytest.mark.slow)])
@pytest.mark.parametrize("fan", [(384, 384), (768, 1152), (96, 64)])
def test_gemm_matches_fp64_across_magnitudes(rows, fan):
    torch.manual_seed(0)
    fan_in, fan_out = fan
    # Row magnitudes from 1e-30 to 1e30 and a k-varying profile exercise the
    # per-row, per-k-tile scales well beyond FP16's range in both directions.
    a = torch.randn(rows, fan_in, device="cuda")
    a *= torch.logspace(-30, 30, rows, device="cuda")[:, None].float()
    a[:, : fan_in // 3] *= 1e-4
    w = torch.randn(fan_out, fan_in, device="cuda")
    w *= torch.logspace(-4, 2, fan_out, device="cuda")[:, None].float()
    result = gemm_fp16x3(a, *pack_fp16x3_weights(w))
    assert result.shape == (rows, fan_out)
    if rows == 0:
        return
    assert torch.isfinite(result).all()
    assert _relative_error(result, a, w) < 5e-7


@pytest.mark.exact_capability(9, 0)
@pytest.mark.parametrize("fold_k", [32, 64])
@pytest.mark.parametrize("max_ctas", [None, 3])
def test_gemm_bias_fold_widths_and_persistent_tiles(fold_k, max_ctas):
    from nvalchemi_models._kernels.fastf32.sm90.wgmma_fp16x3 import gemm_fp16x3_wgmma

    torch.manual_seed(1)
    # 777 rows: a partial row tile; 288 columns: a partial column tile; with
    # three CTAs every CTA walks several tiles.
    a = torch.randn(777, 640, device="cuda")
    a *= torch.logspace(-8, 8, 640, device="cuda").float()  # k-varying magnitudes
    w = torch.randn(288, 640, device="cuda")
    bias = torch.randn(288, device="cuda")
    planes = pack_fp16x3_weights(w)
    plain = gemm_fp16x3_wgmma(a, *planes, fold_k=fold_k, max_ctas=max_ctas)
    biased = gemm_fp16x3_wgmma(a, *planes, bias, fold_k=fold_k, max_ctas=max_ctas)
    assert _relative_error(plain, a, w) < 5e-7
    torch.testing.assert_close(biased, plain + bias, rtol=0, atol=0)


@pytest.mark.cuda
@backend
def test_gemm_bias():
    torch.manual_seed(2)
    a = torch.randn(300, 256, device="cuda")
    w = torch.randn(96, 256, device="cuda")
    bias = torch.randn(96, device="cuda")
    planes = pack_fp16x3_weights(w)
    torch.testing.assert_close(
        gemm_fp16x3(a, *planes, bias), gemm_fp16x3(a, *planes) + bias, rtol=0, atol=0
    )


@pytest.mark.cuda
@backend
def test_gemm_propagates_nonfinite_rows():
    a = torch.randn(130, 64, device="cuda")
    a[3, 5] = float("nan")
    a[100, 63] = float("inf")
    a[7] = 0.0
    result = gemm_fp16x3(a, *pack_fp16x3_weights(torch.randn(32, 64, device="cuda")))
    finite = torch.isfinite(result)
    assert not finite[3].any() and not finite[100].any()
    assert finite[[i for i in range(130) if i not in (3, 100)]].all()
    assert (result[7] == 0).all()


@pytest.mark.cuda
@backend
@pytest.mark.parametrize("bias", [True, False], ids=["bias", "no_bias"])
@pytest.mark.parametrize(
    "compiled",
    [
        pytest.param(False, id="eager"),
        pytest.param(True, marks=pytest.mark.compile, id="compiled"),
    ],
)
def test_linear_forward_and_input_gradient(compiled, bias):
    from nvalchemi_models._kernels.fastf32.fp16x3 import FP16x3Linear

    torch.manual_seed(0)
    source = nn.Linear(256, 384, bias=bias, device="cuda").eval().requires_grad_(False)
    layer = FP16x3Linear.from_linear(source)
    assert set(layer.state_dict()) == ({"weight", "bias"} if bias else {"weight"})
    run = torch.compile(layer, fullgraph=True, dynamic=True) if compiled else layer
    for rows in (5, 777):
        x = (torch.randn(rows, 256, device="cuda") * 1e-3).requires_grad_(True)
        y = run(x)
        dy = torch.randn_like(y) * 1e4
        (dx,) = torch.autograd.grad(y, x, dy)
        y_ref = x.double() @ source.weight.double().T
        if bias:
            y_ref = y_ref + source.bias.double()
        dx_ref = dy.double() @ source.weight.double()
        assert float((y - y_ref).abs().max() / y_ref.abs().max()) < 1e-6
        assert float((dx - dx_ref).abs().max() / dx_ref.abs().max()) < 1e-6


@pytest.mark.cuda
@backend
def test_from_linear_fails_closed():
    from nvalchemi_models._kernels.fastf32.fp16x3 import FP16x3Linear

    with pytest.raises(ValueError, match="divisible by 32"):
        FP16x3Linear.from_linear(nn.Linear(4, 32, device="cuda").eval().requires_grad_(False))
    with pytest.raises(RuntimeError, match="eval mode"):
        FP16x3Linear.from_linear(nn.Linear(32, 32, device="cuda").requires_grad_(False))
    with pytest.raises(RuntimeError, match="frozen"):
        FP16x3Linear.from_linear(nn.Linear(32, 32, device="cuda").eval())
    source = nn.Linear(32, 32, device="cuda").eval().requires_grad_(False)
    layer = FP16x3Linear.from_linear(source)
    with pytest.raises(RuntimeError, match="inference-only"):
        layer.train()
    source.weight.add_(1.0)
    with pytest.raises(RuntimeError, match="weight changed"):
        layer(torch.randn(4, 32, device="cuda"))


def test_packing_is_exact_split_with_power_of_two_scales():
    torch.manual_seed(3)
    bt = torch.randn(64, 96) * torch.logspace(-20, 20, 64)[:, None].float()
    bt[5] = 0.0
    hi, lo, inv = pack_fp16x3_weights(bt)
    assert hi.dtype == lo.dtype == torch.float16 and inv.dtype == torch.float32
    mantissa, _ = torch.frexp(inv)
    assert (mantissa == 0.5).all()  # exact powers of two
    scaled = bt / inv[:, None]
    assert float(scaled.abs().max()) < 2.0**15
    rebuilt = (hi.double() + lo.double()) * inv.double()[:, None]
    row_max = bt.double().abs().amax(dim=1, keepdim=True).clamp_min(1e-300)
    error = (rebuilt - bt.double()).abs() / row_max
    assert float(error.max()) < 2.0**-21
    assert (hi[5] == 0).all() and (lo[5] == 0).all()


def test_unregistered_architecture_has_a_reason(monkeypatch):
    from nvalchemi_models._kernels.fastf32.fp16x3 import _backends

    if not CUDA:
        assert fp16x3_unsupported_reason() == "FP16x3 needs CUDA"
        return
    monkeypatch.setattr(_backends, "BACKENDS", {})
    reason = _backends.fp16x3_unsupported_reason()
    assert reason is not None and "no backend for sm" in reason
    with pytest.raises(RuntimeError, match="no backend"):
        _backends.backend_for()


def test_opt_in_backend_is_disabled_until_enabled(monkeypatch):
    pytest.importorskip("cutlass.cute")
    from nvalchemi_models._kernels.fastf32.fp16x3 import _backends

    backend = _backends.BACKENDS[(12, 0)]
    assert backend.opt_in is not None
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(_backends, "_capability", lambda device=None: (12, 0))
    monkeypatch.delenv(backend.opt_in, raising=False)
    reason = _backends.fp16x3_unsupported_reason()
    # The "no backend for sm" wording is what callers' fail-closed checks match.
    assert reason is not None and "no backend for sm120" in reason and backend.opt_in in reason
    assert "sm120" not in reason.split("supported:")[1].split(")")[0]
    with pytest.raises(RuntimeError, match="no backend"):
        _backends.backend_for()
    monkeypatch.setenv(backend.opt_in, "1")
    assert _backends.fp16x3_unsupported_reason() is None
    assert _backends.backend_for() is backend


def test_backend_options_are_bound_to_the_entry():
    pytest.importorskip("cutlass.cute")
    from nvalchemi_models._kernels.fastf32.fp16x3 import _backends

    for backend in _backends.BACKENDS.values():
        entry = backend.load()
        assert getattr(entry, "keywords", {}) == backend.options
    # sm120 reuses the mma.sync kernel with its own compile target; fold_k=64
    # does not fit sm120's shared memory per block.
    assert _backends.BACKENDS[(12, 0)].options == {"gpu_arch": "sm_120", "fold_k": 32}
