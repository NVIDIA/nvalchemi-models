# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``x6_gemm.run_presplit`` with an output whose row stride is not a multiple of 8 floats."""

from __future__ import annotations

import subprocess
import sys
import textwrap

import pytest
import torch

from nvalchemi_models.models.chi._backends.cute.embedding import six_term_gemm as x6_gemm
from nvalchemi_models.models.chi._backends.cute.gemm import six_term_matmul as B
from tests.models.chi._arch import arch_skip_reason


@pytest.mark.parametrize("n", [4, 12, 68, 76, 100])
def test_out_view_never_stores_a_row_stride_off_8_floats(n):
    c = torch.empty((64, n), dtype=torch.float32)
    y, tmp = x6_gemm._out_view(c)
    assert (
        tmp is not None and y.stride(0) % 16 == 0 and y.shape[1] >= n
    )  # a ceil16(N) store layout; the caller copies y[:, :n]


@pytest.mark.parametrize("n", [8, 72, 80, 128])
def test_out_view_keeps_a_contiguous_8_multiple_output(n):
    c = torch.empty((64, n), dtype=torch.float32)
    y, tmp = x6_gemm._out_view(c)
    assert tmp is None and y is c


def test_out_view_keeps_the_arena_slice():
    base = torch.empty((64, 80), dtype=torch.float32)
    y, tmp = x6_gemm._out_view(base[:, :76])
    assert tmp is None and y.stride() == (80, 1)


_CASE = textwrap.dedent(
    """
    import sys, torch
    from nvalchemi_models.models.chi._backends.cute.embedding import six_term_gemm as x6_gemm
    from nvalchemi_models.models.chi._backends.cute.gemm import six_term_matmul as B
    m, k, n, ldc = (int(x) for x in sys.argv[1:5])
    torch.manual_seed(0)
    a = torch.randn(m, k, device="cuda")
    w = torch.randn(n, k, device="cuda") * 0.05
    bh, bm, bl = B._presplit_b(w)
    c = torch.empty((m, ldc or n), device="cuda")
    x6_gemm.run_presplit(a, bh, bm, bl, c[:, :n])
    torch.cuda.synchronize()
    ref = a.double() @ w.double().t()
    err = ((c[:, :n].double() - ref).pow(2).mean().sqrt() / ref.pow(2).mean().sqrt()).item()
    assert err < 1e-5, err
    """
)


@pytest.mark.skipif(
    not B.six_term_kernel_available(),
    reason="needs a CUDA device and the CuTe DSL (nvidia-cutlass-dsl 4.9)",
)
@pytest.mark.parametrize(
    "m,k,n,ldc",
    [
        (19950, 768, 76, 80),  # M % 4 = 2 takes the M-tail path
        (19952, 768, 76, 0),  # contiguous rows of stride 76, no M tail
        (16384, 768, 68, 0),
        (19952, 768, 20, 0),
        (19950, 768, 20, 32),
        (19952, 256, 76, 0),
        (19952, 1536, 76, 0),
    ],
)
def test_presplit_unaligned_n_at_large_m(m, k, n, ldc):
    p = subprocess.run(  # noqa: S603  fixed argv, no untrusted input
        [sys.executable, "-c", _CASE, str(m), str(k), str(n), str(ldc)],
        capture_output=True,
        text=True,
    )
    assert p.returncode == 0, (p.stdout + p.stderr)[-1500:]


@pytest.mark.skipif(
    not B.six_term_kernel_available(),
    reason="needs a CUDA device and the CuTe DSL (nvidia-cutlass-dsl 4.9)",
)
@pytest.mark.parametrize("n,ldc", [(76, 76), (68, 68), (76, 79)])
def test_persistent_engine_refuses_an_unaligned_output_stride(n, ldc):
    """The engine entry raises a typed error instead of faulting (any caller, present or future)."""
    mod = x6_gemm.family()
    if not hasattr(mod, "plain"):
        pytest.skip(arch_skip_reason("sm10x", reason="no tcgen05 persistent engine on this arch"))
    a = torch.randn(256, 64, device="cuda")
    w = torch.randn(n, 64, device="cuda").to(torch.bfloat16)
    y = (
        torch.empty((256, ldc), device="cuda")[:, :n]
        if ldc != n
        else torch.empty((256, n), device="cuda")
    )
    with pytest.raises(mod.plain.OutputStrideError, match="multiples of 8"):
        mod.plain.gemm(a, w, w, w, y, n, 0, True)


_ENTRY_CASE = textwrap.dedent(
    """
    import sys, torch
    from nvalchemi_models.models.chi._backends.cute.embedding import six_term_gemm as x6_gemm
    from nvalchemi_models.models.chi._backends.cute.gemm import six_term_matmul as B
    from nvalchemi_models.models.chi._layers.linear import six_term_matmul as G
    from nvalchemi_models.models.chi._backends.cute.gemm import six_term as R
    entry = sys.argv[1]
    m, k, n = (int(x) for x in sys.argv[2:5])
    torch.manual_seed(0)
    a = torch.randn(m, k, device="cuda")
    w = torch.randn(n, k, device="cuda") * 0.05
    if entry == "run0":  # x6_gemm.run trans 0: y = a W^T, contiguous (m, n)
        y = torch.empty((m, n), device="cuda")
        x6_gemm.run(a, *G.three_term_split(w), 0, y)
        ref = a.double() @ w.double().t()
    elif entry == "run1":  # trans 1: y = a W, a (m, n), W (n, k) -> (m, k) contiguous
        a1 = torch.randn(m, n, device="cuda")
        y = torch.empty((m, k), device="cuda")
        x6_gemm.run(a1, *G.three_term_split(w), 1, y)
        ref = a1.double() @ w.double()
    elif entry == "mm_cuda":  # the x6 host's GEMM (ldc-padded arena rows)
        y = B.six_term_mm_cuda(a, w.t().contiguous())
        ref = a.double() @ w.double().t()
    else:
        y = torch.empty((m, n), device="cuda")
        R.linear(a, w, None, y)
        ref = a.double() @ w.double().t()
    torch.cuda.synchronize()
    err = ((y.double() - ref).pow(2).mean().sqrt() / ref.pow(2).mean().sqrt()).item()
    assert err < 1e-5, err
    """
)


@pytest.mark.skipif(
    not B.six_term_kernel_available(),
    reason="needs a CUDA device and the CuTe DSL (nvidia-cutlass-dsl 4.9)",
)
@pytest.mark.parametrize("entry", ["run0", "run1", "mm_cuda", "linear_contig"])
@pytest.mark.parametrize(
    "m,k,n",
    [
        (12288, 768, 76),  # the students' direction-value width at a large pack, no M tail
        (19950, 768, 76),  # M % 4 = 2: the M-tail path
        (19951, 768, 76),  # M odd
        (16384, 768, 228),  # the teacher's 12-head groups
        (19950, 768, 228),
    ],
)
def test_six_term_entries_serve_n_off_8_at_large_m(entry, m, k, n):
    """Every wrapper / release entry into the x6 family, contiguous and arena outputs, N % 8 = 4 at M >= 12288 (M % 4 != 0 included): correct against fp64, never a fault."""
    p = subprocess.run(  # noqa: S603  fixed argv, no untrusted input
        [sys.executable, "-c", _ENTRY_CASE, entry, str(m), str(k), str(n)],
        capture_output=True,
        text=True,
    )
    assert p.returncode == 0, (p.stdout + p.stderr)[-1500:]
