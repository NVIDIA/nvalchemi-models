# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``nvalchemi_models.models.chi._backends.cute.gemm.kernels``: the direct cuBLASLt bf16 GEMM (destination passing, strided views, accumulate, graph replay)."""

import pytest
import torch

from nvalchemi_models.models.chi._backends.cute.gemm import kernels as LT

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or LT.available() is not None, reason="needs CUDA + cuBLASLt"
)


def _ref(a, w, nt):
    return a.double() @ (w.double().t() if nt else w.double())


@pytest.mark.parametrize(
    "m,k,n", [(16, 256, 128), (64, 768, 3584), (1000, 1024, 608), (4096, 2048, 2048)]
)
@pytest.mark.parametrize("nt", [True, False])
@pytest.mark.parametrize("out_dtype", [torch.float32, torch.bfloat16])
def test_mm_matches_fp64(m, k, n, nt, out_dtype):
    g = torch.Generator(device="cuda").manual_seed(0)
    a = torch.randn(m, k, device="cuda", generator=g).bfloat16()
    w = torch.randn(*((n, k) if nt else (k, n)), device="cuda", generator=g).bfloat16()
    out = torch.empty(m, n, device="cuda", dtype=out_dtype)
    LT.mm(a, w, out, nt=nt)
    ref = _ref(a, w, nt)
    rel = ((out.double() - ref).norm() / ref.norm()).item()
    assert rel < (1e-5 if out_dtype == torch.float32 else 5e-3), rel


def test_mm_strided_out_accumulate_and_untouched_columns():
    g = torch.Generator(device="cuda").manual_seed(1)
    m, k, n, wide = 128, 512, 256, 384
    a_big = torch.randn(m, k + 64, device="cuda", generator=g).bfloat16()
    a = a_big[:, :k]  # row-strided A
    w = torch.randn(k, n, device="cuda", generator=g).bfloat16()
    buf = torch.full((m, wide), 7.0, device="cuda", dtype=torch.bfloat16)
    LT.mm(a, w, buf[:, :n], nt=False)  # the dead-head column slice of a full-width buffer
    assert bool((buf[:, n:] == 7.0).all())
    torch.testing.assert_close(buf[:, :n].float(), (a.float() @ w.float()), rtol=1e-2, atol=1e-1)
    acc = torch.randn(m, n, device="cuda", generator=g)
    want = acc + a.float() @ w.float()
    LT.mm(a, w, acc, nt=False, accumulate=True)
    torch.testing.assert_close(acc, want, rtol=1e-4, atol=1e-3)


def test_mm_graph_capture_replays():
    g = torch.Generator(device="cuda").manual_seed(2)
    a = torch.randn(256, 768, device="cuda", generator=g).bfloat16()
    w = torch.randn(1024, 768, device="cuda", generator=g).bfloat16()
    out = torch.empty(256, 1024, device="cuda")
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        LT.mm(a, w, out)  # warm-up: plan + workspace outside the capture
        torch.cuda.synchronize()
        gr = torch.cuda.CUDAGraph()
        with torch.cuda.graph(gr, stream=s):
            LT.mm(a, w, out)
    out.zero_()
    a.copy_(torch.randn(256, 768, device="cuda", generator=g).bfloat16())
    gr.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(out, a.float() @ w.float().t(), rtol=1e-4, atol=1e-3)


def test_mm_rejects_non_bf16_operands():
    a = torch.randn(16, 32, device="cuda")
    w = torch.randn(32, 32, device="cuda").bfloat16()
    with pytest.raises(TypeError):
        LT.mm(a, w, torch.empty(16, 32, device="cuda"))
