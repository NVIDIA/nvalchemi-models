# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""FP16x3 output operations (:mod:`nvalchemi_models._kernels.fastf32.common.output_ops`).

Steps run on both GEMMs: the sm90 WGMMA kernel and the ``mma.sync`` kernel
(compiled for ``sm_90`` on an sm90 GPU, like ``test_fp16x3_gated``). The
residual and output-buffer options of the Linear and gated feed-forward
modules run on the device's backend.
"""

from __future__ import annotations

from functools import lru_cache

import pytest
import torch
from torch import nn

from nvalchemi_models._kernels.fastf32.fp16x3 import (
    FP16x3Linear,
    fp16x3_unsupported_reason,
    gemm_fp16x3,
    pack_fp16x3_weights,
)

CUDA = torch.cuda.is_available()
UNSUPPORTED = fp16x3_unsupported_reason() if CUDA else "FP16x3 needs CUDA"
backend = pytest.mark.skipif(UNSUPPORTED is not None, reason=str(UNSUPPORTED))
KERNELS = ("wgmma", "mma64", "mma32")


def _compiled_kernel(kernel: str, output_ops, a, planes):
    """The compiled GEMM ``kernel`` with ``output_ops`` for these operands (sm90 GPU)."""
    if kernel == "wgmma":
        from nvalchemi_models._kernels.fastf32.sm90 import wgmma_fp16x3 as _wgmma

        return _wgmma._kernel(output_ops, a, *planes, 128, None, None, None, 2, None)
    from nvalchemi_models._kernels.fastf32.common import mma_fp16x3 as _mma

    return _mma._kernel(output_ops, a, *planes, int(kernel[3:]), "sm_90")


@lru_cache(maxsize=None)
def _every_step():
    """One instance for the session: output operations instances key the compile caches."""
    from nvalchemi_models._kernels.fastf32.common.output_ops import (
        AddInput,
        Bias,
        ColumnScale,
        OutputOps,
        RowScale,
        Store,
    )

    return OutputOps(
        ColumnScale(), Store("plain"), RowScale("scale"), Bias(), AddInput("residual"), Store()
    )


def test_output_ops_declarations():
    pytest.importorskip("cutlass.cute")
    from nvalchemi_models._kernels.fastf32.common.output_ops import (
        LINEAR,
        AddInput,
        Bias,
        ColumnScale,
        OutputOps,
        RowScale,
        Store,
        linear_operands,
        linear_output_ops,
    )

    assert LINEAR is linear_output_ops() and linear_output_ops(True, True) is linear_output_ops(
        True, True
    )
    assert LINEAR.names == ("col_inv", "out")
    assert linear_output_ops(True, True).names == ("col_inv", "bias", "residual", "out")
    assert linear_operands("i", "b", None, "o") == ("i", "b", "o")
    assert linear_operands("i", None, "r", "o") == ("i", "r", "o")
    # Operands in order of first use; a name shared by two steps is one operand.
    output_ops = OutputOps(ColumnScale(), Store("pre"), RowScale("s"), AddInput("x"), AddInput("x"))
    assert output_ops.names == ("col_inv", "pre", "s", "x")
    assert [op.kind for op in output_ops.operands] == ["column", "matrix", "row", "matrix"]
    assert [op.output for op in output_ops.operands] == [False, True, False, False]
    with pytest.raises(AssertionError, match="must store"):
        OutputOps(ColumnScale(), Bias())
    with pytest.raises(AssertionError, match="declared twice"):
        OutputOps(ColumnScale("v"), AddInput("v"), Store())


@pytest.mark.exact_capability(9, 0)
@pytest.mark.parametrize("kernel", KERNELS)
@pytest.mark.parametrize("rows", [2, 300, pytest.param(4097, marks=pytest.mark.slow)])
@pytest.mark.parametrize("width", [384, 96])
def test_steps_match_fp64(kernel, rows, width):
    """Every step kind, two stores, full and ragged tiles (``N = 96``: one ragged column tile)."""
    torch.manual_seed(rows + width)
    k = 256
    a = torch.randn(rows, k, device="cuda") * torch.logspace(-3, 3, rows, device="cuda")[:, None]
    w = torch.randn(width, k, device="cuda")
    planes = pack_fp16x3_weights(w)
    scale = torch.randn(rows, device="cuda")
    bias = torch.randn(width, device="cuda")
    residual = torch.randn(rows, width, device="cuda") * 100
    fn = _compiled_kernel(kernel, _every_step(), a, planes)
    plain = torch.full((rows, width), float("nan"), device="cuda")
    out = torch.full((rows, width), float("nan"), device="cuda")
    # Declared order: col_inv, plain, scale, bias, residual, out.
    fn(a, planes[0], planes[1], (planes[2], plain, scale, bias, residual, out))

    exact = a.double() @ w.double().T
    magnitude = a.double().abs() @ w.double().abs().T
    assert float(((plain.double() - exact).abs() / magnitude).max()) < 5e-7
    # The later steps on the kernel's own FP32 result: a few roundings each.
    expected = plain.double() * scale.double()[:, None] + bias.double() + residual.double()
    terms = (plain.double() * scale.double()[:, None]).abs() + bias.abs() + residual.abs()
    assert float(((out.double() - expected).abs() / terms).max()) < 2**-22


@pytest.mark.cuda
@backend
@pytest.mark.parametrize("rows", [0, 1, 2, 300])
@pytest.mark.parametrize("bias", [False, True], ids=["no_bias", "bias"])
def test_gemm_residual_and_output_buffer(rows, bias):
    """The residual is one more FP32 add after the bias; ``out`` may be a row slice."""
    torch.manual_seed(rows)
    a = torch.randn(rows, 384, device="cuda")
    w = torch.randn(96, 384, device="cuda")
    b = torch.randn(96, device="cuda") if bias else None
    residual = torch.randn(rows, 96, device="cuda")
    planes = pack_fp16x3_weights(w)
    expected = gemm_fp16x3(a, *planes, b) + residual
    torch.testing.assert_close(
        gemm_fp16x3(a, *planes, b, residual=residual), expected, rtol=0, atol=0
    )
    buffer = torch.full((5 + rows, 96), -1.0, device="cuda")
    result = gemm_fp16x3(a, *planes, b, residual=residual, out=buffer[5:])
    assert result.data_ptr() == buffer[5:].data_ptr()
    torch.testing.assert_close(buffer[5:], expected, rtol=0, atol=0)
    assert bool((buffer[:5] == -1.0).all())
    plain = torch.empty(rows, 96, device="cuda")
    gemm_fp16x3(a, *planes, b, out=plain)
    torch.testing.assert_close(plain, gemm_fp16x3(a, *planes, b), rtol=0, atol=0)


@pytest.mark.exact_capability(9, 0)
@pytest.mark.parametrize("fold_k", [64, 32])
def test_mma_residual_and_output_buffer_on_sm90(fold_k):
    from nvalchemi_models._kernels.fastf32.common.mma_fp16x3 import gemm_fp16x3_mma

    torch.manual_seed(3)
    a = torch.randn(300, 256, device="cuda")
    w = torch.randn(160, 256, device="cuda")
    b = torch.randn(160, device="cuda")
    residual = torch.randn(300, 160, device="cuda")
    planes = pack_fp16x3_weights(w)
    options = {"fold_k": fold_k, "gpu_arch": "sm_90"}
    expected = gemm_fp16x3_mma(a, *planes, b, **options) + residual
    buffer = torch.empty(301, 160, device="cuda")
    gemm_fp16x3_mma(a, *planes, b, residual=residual, out=buffer[1:], **options)
    torch.testing.assert_close(buffer[1:], expected, rtol=0, atol=0)


def _grads(fn, inputs, grad):
    out = fn(*inputs)
    return out, torch.autograd.grad(out, inputs, grad)


@pytest.mark.cuda
@backend
@pytest.mark.parametrize(
    "compiled",
    [
        pytest.param(False, id="eager"),
        pytest.param(True, marks=pytest.mark.compile, id="compiled"),
    ],
)
def test_linear_residual_and_prefix(compiled):
    torch.manual_seed(4)
    source = nn.Linear(256, 96, device="cuda").eval().requires_grad_(False)
    layer = FP16x3Linear.from_linear(source)
    x = torch.randn(300, 256, device="cuda", requires_grad=True)
    residual = torch.randn(300, 96, device="cuda", requires_grad=True)
    prefix = torch.randn(7, 96, device="cuda", requires_grad=True)
    grad = torch.randn(307, 96, device="cuda")

    def fused(x, residual, prefix):
        return layer(x, residual, prefix=prefix)

    def unfused(x, residual, prefix):
        return torch.cat((prefix, residual + layer(x)))

    run = torch.compile(fused, fullgraph=True, dynamic=True) if compiled else fused
    out, grads = _grads(run, (x, residual, prefix), grad)
    out_ref, grads_ref = _grads(unfused, (x, residual, prefix), grad)
    torch.testing.assert_close(out, out_ref, rtol=0, atol=0)
    for g, g_ref in zip(grads, grads_ref, strict=True):
        torch.testing.assert_close(g, g_ref, rtol=0, atol=0)
    # Residual only, any leading shape.
    y = layer(x.detach().view(3, 100, 256), residual.detach().view(3, 100, 96))
    torch.testing.assert_close(y.view(300, 96), out_ref[7:].detach(), rtol=0, atol=0)


@pytest.mark.cuda
@backend
@pytest.mark.parametrize(
    "compiled",
    [
        pytest.param(False, id="eager"),
        pytest.param(True, marks=pytest.mark.compile, id="compiled"),
    ],
)
def test_gated_feedforward_residual_and_prefix(compiled):
    from nvalchemi_models._kernels.fastf32.fp16x3.gated_feed_forward import (
        FP16x3GatedFeedForward,
        fp16x3_swiglu_unsupported_reason,
    )

    reason = fp16x3_swiglu_unsupported_reason(128, 256)
    if reason is not None:
        pytest.skip(reason)
    torch.manual_seed(5)
    w_in = nn.Linear(128, 512, device="cuda").eval().requires_grad_(False)
    w_out = nn.Linear(256, 128, device="cuda").eval().requires_grad_(False)
    block = FP16x3GatedFeedForward.from_linears(w_in, w_out, "sigmoid")
    x = torch.randn(300, 128, device="cuda", requires_grad=True)
    residual = torch.randn(300, 128, device="cuda", requires_grad=True)
    prefix = torch.randn(9, 128, device="cuda", requires_grad=True)
    grad = torch.randn(309, 128, device="cuda")

    def fused(x, residual, prefix):
        return block(x, residual, prefix=prefix)

    def unfused(x, residual, prefix):
        return torch.cat((prefix, residual + block(x)))

    run = torch.compile(fused, fullgraph=True, dynamic=True) if compiled else fused
    out, grads = _grads(run, (x, residual, prefix), grad)
    out_ref, grads_ref = _grads(unfused, (x, residual, prefix), grad)
    torch.testing.assert_close(out, out_ref, rtol=0, atol=0)
    for g, g_ref in zip(grads, grads_ref, strict=True):
        torch.testing.assert_close(g, g_ref, rtol=0, atol=0)
    # Without grad the forward saves nothing; one-row inputs pad internally.
    with torch.no_grad():
        y = block(x[:1], residual[:1], prefix=prefix)
    torch.testing.assert_close(y, out_ref[:10].detach(), rtol=0, atol=0)


@lru_cache(maxsize=None)
def _mapped_steps():
    """Gathered and scattered matrices among the other step kinds, in any order."""
    from nvalchemi_models._kernels.fastf32.common.output_ops import (
        AddInput,
        Bias,
        ColumnScale,
        OutputOps,
        RowScale,
        Store,
    )

    return OutputOps(
        ColumnScale(),
        Store("plain"),
        Bias(),
        AddInput("gathered", rows="src"),
        AddInput("residual"),
        RowScale("scale"),
        Store("out", rows="dst"),
    )


def _row_map(rows: int, targets: int, generator: torch.Generator) -> torch.Tensor:
    """int32 ``[rows]``: distinct rows of ``targets`` (a random part), ``-1`` for every fifth."""
    picked = torch.randperm(max(rows, targets), generator=generator)[:rows] % max(targets, 1)
    picked[::5] = -1
    return picked.to(torch.int32).cuda()


def test_row_mapped_declarations():
    pytest.importorskip("cutlass.cute")
    from nvalchemi_models._kernels.fastf32.common.output_ops import (
        AddInput,
        OutputOps,
        Store,
        scatter_operands,
        scatter_output_ops,
    )

    output_ops = _mapped_steps()
    assert output_ops.mapped and not _every_step().mapped
    assert output_ops.names == (
        "col_inv", "plain", "bias", "src", "gathered", "residual", "scale", "dst", "out"
    )  # fmt: skip
    kinds = {op.name: (op.kind, op.rows) for op in output_ops.operands}
    assert kinds["src"] == ("index", None) and kinds["gathered"] == ("matrix", "src")
    assert kinds["out"] == ("matrix", "dst") and kinds["plain"] == ("matrix", None)
    assert scatter_output_ops(True, 2).names == (
        "col_inv", "bias", "rows", "residual0", "residual1", "out"
    )  # fmt: skip
    assert scatter_operands("i", None, "r", ("a",), "o") == ("i", "r", "a", "o")
    with pytest.raises(AssertionError, match="declared twice"):
        OutputOps(AddInput("x", rows="m"), Store(rows="x"))


@pytest.mark.exact_capability(9, 0)
@pytest.mark.parametrize("kernel", KERNELS)
@pytest.mark.parametrize("rows", [2, 300, pytest.param(4097, marks=pytest.mark.slow)])
@pytest.mark.parametrize("width", [384, 96])
def test_row_mapped_steps_match_fp64(kernel, rows, width):
    """Gathers and scatters through row maps with skipped rows, on full and ragged tiles."""
    generator = torch.Generator().manual_seed(rows + width)
    torch.manual_seed(rows + width)
    k = 256
    a = torch.randn(rows, k, device="cuda") * torch.logspace(-3, 3, rows, device="cuda")[:, None]
    w = torch.randn(width, k, device="cuda")
    planes = pack_fp16x3_weights(w)
    num_sources, num_targets = rows + 37, rows + 5
    src = _row_map(rows, num_sources, generator)
    dst = _row_map(rows, num_targets, generator)
    ops = {
        "col_inv": planes[2],
        "plain": torch.full((rows, width), float("nan"), device="cuda"),
        "bias": torch.randn(width, device="cuda"),
        "src": src,
        "gathered": torch.randn(num_sources, width, device="cuda") * 100,
        "residual": torch.randn(rows, width, device="cuda"),
        "scale": torch.randn(rows, device="cuda"),
        "dst": dst,
        "out": torch.full((num_targets, width), float("nan"), device="cuda"),
    }
    output_ops = _mapped_steps()
    fn = _compiled_kernel(kernel, output_ops, a, planes)
    fn(a, planes[0], planes[1], tuple(ops[name] for name in output_ops.names))

    from nvalchemi_models._kernels.fastf32.common.output_ops import LINEAR

    plain = ops["plain"]
    plain_ref = torch.empty_like(plain)
    _compiled_kernel(kernel, LINEAR, a, planes)(a, planes[0], planes[1], (planes[2], plain_ref))
    torch.testing.assert_close(plain, plain_ref, rtol=0, atol=0)

    gathered = torch.where(
        (src >= 0)[:, None], ops["gathered"].double()[src.long().clamp_min(0)], 0.0
    )
    terms = (plain.double() + ops["bias"].double(), gathered, ops["residual"].double())
    expected = (terms[0] + terms[1] + terms[2]) * ops["scale"].double()[:, None]
    magnitude = sum(t.abs() for t in terms) * ops["scale"].double().abs()[:, None]
    live = dst >= 0
    out = ops["out"][dst[live].long()].double()
    assert float(((out - expected[live]).abs() / magnitude[live]).max()) < 2**-21
    written = torch.zeros(num_targets, dtype=torch.bool, device="cuda")
    written[dst[live].long()] = True
    assert bool(ops["out"][~written].isnan().all())


def _scatter_reference(planes, a, bias, rows, residuals):
    """The row-mapped GEMM from the plain one: ``out[rows] = (C + r0[rows]) + r1[rows] ...``."""
    product = gemm_fp16x3(a, *planes, bias)
    live = rows >= 0
    target = rows[live].long()
    value = product[live]
    for term in residuals:
        value = value + term[target]
    out = torch.full((residuals[0].shape[0], product.shape[1]), float("nan"), device="cuda")
    out[target] = value
    return out


@pytest.mark.cuda
@backend
@pytest.mark.parametrize("rows", [0, 1, 2, 300])
@pytest.mark.parametrize("bias", [False, True], ids=["no_bias", "bias"])
def test_gemm_row_map(rows, bias):
    """``rows`` on the device's backend: the plain GEMM's rows plus the residuals, bitwise."""
    generator = torch.Generator().manual_seed(rows)
    torch.manual_seed(rows)
    a = torch.randn(rows, 384, device="cuda")
    w = torch.randn(96, 384, device="cuda")
    b = torch.randn(96, device="cuda") if bias else None
    planes = pack_fp16x3_weights(w)
    targets = rows + 3
    dst = _row_map(rows, targets, generator)
    residuals = (torch.randn(targets, 96, device="cuda"), torch.randn(targets, 96, device="cuda"))
    for count in (1, 2):
        out = torch.full((targets, 96), float("nan"), device="cuda")
        result = gemm_fp16x3(a, *planes, b, residual=residuals[:count], out=out, rows=dst)
        assert result is out
        expected = _scatter_reference(planes, a, b, dst, residuals[:count])
        torch.testing.assert_close(out, expected, rtol=0, atol=0, equal_nan=True)


@pytest.mark.exact_capability(9, 0)
@pytest.mark.parametrize("fold_k", [64, 32])
@pytest.mark.parametrize("rows", [1, 300])
def test_mma_row_map_on_sm90(fold_k, rows):
    from nvalchemi_models._kernels.fastf32.common.mma_fp16x3 import gemm_fp16x3_mma

    generator = torch.Generator().manual_seed(rows)
    a = torch.randn(rows, 256, device="cuda")
    w = torch.randn(160, 256, device="cuda")
    b = torch.randn(160, device="cuda")
    planes = pack_fp16x3_weights(w)
    dst = _row_map(rows, rows + 2, generator)
    residual = torch.randn(rows + 2, 160, device="cuda")
    options = {"fold_k": fold_k, "gpu_arch": "sm_90"}
    out = torch.full((rows + 2, 160), float("nan"), device="cuda")
    gemm_fp16x3_mma(a, *planes, b, residual=(residual,), out=out, rows=dst, **options)
    live = dst >= 0
    expected = gemm_fp16x3_mma(a, *planes, b, **options)[live] + residual[dst[live].long()]
    torch.testing.assert_close(out[dst[live].long()], expected, rtol=0, atol=0)


@pytest.mark.cuda
@backend
@pytest.mark.parametrize(
    "compiled",
    [
        pytest.param(False, id="eager"),
        pytest.param(True, marks=pytest.mark.compile, id="compiled"),
    ],
)
def test_linear_row_map(compiled):
    """A permuted output with two residuals: forward and gradients bitwise like the unfused ops."""
    torch.manual_seed(6)
    source = nn.Linear(256, 96, device="cuda").eval().requires_grad_(False)
    layer = FP16x3Linear.from_linear(source)
    num_rows, spare = 301, 4
    # Every output row is hit once; the spare input rows are dropped.
    rows = torch.cat((torch.randperm(num_rows), torch.full((spare,), -1)))
    rows = rows[torch.randperm(num_rows + spare)].to(torch.int32).cuda()
    x = torch.randn(num_rows + spare, 256, device="cuda", requires_grad=True)
    r0 = torch.randn(num_rows, 96, device="cuda", requires_grad=True)
    r1 = torch.randn(num_rows, 96, device="cuda", requires_grad=True)
    grad = torch.randn(num_rows, 96, device="cuda")
    source_of = torch.empty(num_rows, dtype=torch.long, device="cuda")
    live = rows >= 0
    source_of[rows[live].long()] = torch.arange(num_rows + spare, device="cuda")[live]

    def fused(x, r0, r1):
        return layer._forward_mapped(x, rows, (r0, r1))

    def unfused(x, r0, r1):
        return (layer(x)[source_of] + r0) + r1

    run = torch.compile(fused, fullgraph=True, dynamic=True) if compiled else fused
    out, grads = _grads(run, (x, r0, r1), grad)
    out_ref, grads_ref = _grads(unfused, (x, r0, r1), grad)
    torch.testing.assert_close(out, out_ref, rtol=0, atol=0)
    for g, g_ref in zip(grads, grads_ref, strict=True):
        torch.testing.assert_close(g, g_ref, rtol=0, atol=0)
    with pytest.raises(ValueError, match="int32"):
        layer._forward_mapped(x, rows.long(), (r0,))


@pytest.mark.parametrize("kernel", ["wgmma", "mma"])
def test_empty_destination_skips_scatter_kernel(monkeypatch, kernel):
    pytest.importorskip("cutlass.cute")
    if kernel == "wgmma":
        from nvalchemi_models._kernels.fastf32.sm90 import wgmma_fp16x3 as module

        gemm = module.gemm_fp16x3_wgmma
    else:
        from nvalchemi_models._kernels.fastf32.common import mma_fp16x3 as module

        gemm = module.gemm_fp16x3_mma

    def unexpected_kernel(*args, **kwargs):
        pytest.fail("An empty destination must not compile or launch a scatter kernel")

    monkeypatch.setattr(module, "_kernel", unexpected_kernel)
    x = torch.zeros(2, 128)
    planes = pack_fp16x3_weights(torch.zeros(128, 128))
    rows = torch.full((2,), -1, dtype=torch.int32)
    residual = torch.empty(0, 128)
    out = torch.empty_like(residual)
    assert gemm(x, *planes, residual=(residual,), out=out, rows=rows) is out


def test_gathered_rows_empty_source():
    from nvalchemi_models._kernels.fastf32.fp16x3.linear import gathered_rows

    source = torch.empty(0, 128)
    rows = torch.full((2,), -1, dtype=torch.int32)
    torch.testing.assert_close(gathered_rows(source, rows), torch.zeros(2, 128))


@pytest.mark.cuda
@backend
def test_linear_row_map_empty_destination():
    source = nn.Linear(128, 128, device="cuda").eval().requires_grad_(False)
    layer = FP16x3Linear.from_linear(source)
    x = torch.randn(2, 128, device="cuda", requires_grad=True)
    rows = torch.full((2,), -1, dtype=torch.int32, device="cuda")
    residual = torch.empty(0, 128, device="cuda", requires_grad=True)

    out = layer._forward_mapped(x, rows, (residual,))
    assert out.shape == residual.shape
    grad_x, grad_residual = torch.autograd.grad(out.sum(), (x, residual))
    torch.cuda.synchronize()
    torch.testing.assert_close(grad_x, torch.zeros_like(x))
    torch.testing.assert_close(grad_residual, torch.empty_like(residual))
