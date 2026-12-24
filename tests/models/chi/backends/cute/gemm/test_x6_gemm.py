# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The x6 family host entry (``nvalchemi_models.models.chi._backends.cute.embedding.six_term_gemm``): scope / chunk logic on CPU, kernels on B300 / GB300 (skipped elsewhere)."""

from __future__ import annotations

import pytest
import torch

from nvalchemi_models.models.chi._backends.cute.embedding import six_term_gemm as X
from nvalchemi_models.models.chi._backends.cute.gemm import six_term_matmul as B
from nvalchemi_models.models.chi._layers.linear import six_term_matmul as G
from tests.models.chi._arch import requires_arch

# an sm_80 / sm_90 run skips these by design (the marker: tests/_arch.py, read by the release gate); on sm100 (B200 / GB200 / B300 / GB300) a missing DSL stays a plain (bad) skip
requires_six_term = requires_arch(
    "sm10x",
    reason="needs sm100 (B200 / GB200 / B300 / GB300) and the CuTe DSL (nvidia-cutlass-dsl 4.9)",
    available=torch.cuda.is_available() and B.six_term_kernel_available(),
)


def test_impl_for_is_none_off_cuda():
    assert X.impl_for("cpu") == "none"


def test_k_chunks_are_balanced_and_64_aligned():
    assert X._k_chunks(16384) == ((0, 16384),)
    ch = X._k_chunks(20352)
    assert ch[0][0] == 0 and ch[-1][1] == 20352 and all(k0 % 64 == 0 for k0, _ in ch)
    assert max(k1 - k0 for k0, k1 in ch) <= X.K_MAX
    ch = X._k_chunks(32768)
    assert len(ch) == 2 and ch[0][1] == 16384


def test_admits_scope():
    assert X.admits(20300, 3072, 2048) and X.admits(16, 16, 64) and X.admits(131072, 1000, 2048)
    assert (
        not X.admits(8, 128, 256)
        and not X.admits(1024, 8, 256)
        and not X.admits(131072 * 4, 16384, 2048)
    )


def _check(c, a, bt, tol=2e-6):
    """``c`` vs the fp64 product ``a @ bt`` (relative Frobenius error under the x6 class bar)."""
    ref = a.double() @ bt.double()
    err = (c.double() - ref).norm() / ref.norm()
    assert err < tol, float(err)


@requires_six_term
def test_split_is_bitwise_three_term_split():
    g = torch.Generator(device="cpu").manual_seed(1)
    x = torch.randn(1 << 16, generator=g) * torch.exp2(
        torch.randint(-20, 21, (1 << 16,), generator=g).float()
    )
    x[:8] = torch.tensor([0.0, -0.0, 1.0, -1.0, 3.4e38, -3.4e38, 1e-38, 6.1e-5])
    x[8:12] = torch.tensor([float("inf"), float("-inf"), float("nan"), 1.00390625])  # a bf16 tie
    x = x.cuda()
    pieces = tuple(torch.empty(x.shape, dtype=torch.bfloat16, device="cuda") for _ in range(3))
    X.split(x, *pieces)
    ref = G.three_term_split(x)
    for got, want in zip(pieces, ref, strict=True):
        assert torch.equal(got.view(torch.int16), want.view(torch.int16))


@requires_six_term
@pytest.mark.parametrize(
    "m,k,n",
    [
        (256, 512, 384),
        (20300, 2048, 768),
        (1000, 2048, 1000),
        (130, 320, 264),
        (37, 192, 128),
        (4100, 4160, 1032),
    ],
)
@pytest.mark.parametrize("a_t,b_t", [(False, False), (False, True), (True, True), (True, False)])
def test_run_presplit_layouts(m, k, n, a_t, b_t):
    g = torch.Generator(device="cpu").manual_seed(m + k + n)
    a = torch.randn(m, k, generator=g).cuda()
    w = torch.randn(n, k, generator=g).cuda()
    if a_t:
        a = a.t().contiguous().t()  # M-major view of a (K, M) buffer
    hi, mid, lo = G.three_term_split(w)
    if b_t:
        hi, mid, lo = (
            p.t().contiguous().t() for p in (hi, mid, lo)
        )  # N-major views of (K, N) buffers
    c = torch.empty(m, n, device="cuda")
    X.run_presplit(a, hi, mid, lo, c)
    _check(c, a, w.t())


@requires_six_term
def test_run_presplit_padded_output_rows_and_m_tail():
    g = torch.Generator(device="cpu").manual_seed(3)
    for m, n in [(1000, 1000), (2051, 3080), (18, 264)]:
        a = torch.randn(m, 2048, generator=g).cuda()
        w = torch.randn(n, 2048, generator=g).cuda()
        ldc = -(-n // 16) * 16
        buf = torch.full((m, ldc), float("nan"), device="cuda")
        X.run_presplit(a, *G.three_term_split(w), buf[:, :n])
        _check(buf[:, :n], a, w.t())


@requires_six_term
@pytest.mark.parametrize("trans", [0, 1, 2])
@pytest.mark.parametrize("r", [20300, 32768, 4160, 200])
def test_large_m_contract_forms(trans, r):
    g = torch.Generator(device="cpu").manual_seed(r + trans)
    m, n = 2048, 1024
    if trans == 0:  # y = a W^T, a (M=r, K=n), W (N=m, K)
        a = torch.randn(r, n, generator=g).cuda()
        w = torch.randn(m, n, generator=g).cuda()
        y = torch.empty(r, m, device="cuda")
        X.run(a, *G.three_term_split(w), 0, y)
        _check(y, a, w.t())
    elif trans == 1:  # y = a W, W (K, N)
        a = torch.randn(r, m, generator=g).cuda()
        w = torch.randn(m, n, generator=g).cuda()
        y = torch.empty(r, n, device="cuda")
        X.run(a, *G.three_term_split(w), 1, y)
        _check(y, a, w)
    else:  # y = a^T X: a = dY (R, M), X (R, N): the weight gradient, any R
        a = torch.randn(r, m, generator=g).cuda()
        xx = torch.randn(r, n, generator=g).cuda()
        y = torch.empty(m, n, device="cuda")
        X.run(a, *G.three_term_split(xx), 2, y)
        _check(y, a.t(), xx)


@requires_six_term
@pytest.mark.parametrize("m,k,n", [(256, 768, 4096), (1024, 768, 4096), (64, 2048, 3072)])
def test_two_streams_alternating_are_bitwise_the_single_stream_result(m, k, n):
    """Eager calls alternating between two CUDA streams, route cache warm, give bitwise the single-stream results (no cross-stream reuse hazard)."""
    g = torch.Generator(device="cpu").manual_seed(m + k + n)
    a = torch.randn(m, k, generator=g).cuda()
    w = torch.randn(n, k, generator=g).cuda()
    hi, mid, lo = G.three_term_split(w)
    ref = torch.empty(m, n, device="cuda")
    X.run_presplit(a, hi, mid, lo, ref)
    X.run_presplit(a, hi, mid, lo, ref)  # warm: route decided
    torch.cuda.synchronize()
    s1, s2 = torch.cuda.Stream(), torch.cuda.Stream()
    outs = []
    for i in range(8):
        st = s1 if i % 2 == 0 else s2
        st.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(st):
            y = torch.empty(m, n, device="cuda")
            X.run_presplit(a, hi, mid, lo, y)
        outs.append((st, y))
    torch.cuda.synchronize()
    for _st, y in outs:
        assert torch.equal(y, ref)


def _expected_route_kind(m: int, k: int, n: int) -> int:
    """The bundle's ``run_plain`` routing for a K-major call: one engine (2, the persistent plain engine)."""
    return 2


@requires_six_term
@pytest.mark.parametrize(
    ("m", "k", "n"),
    [
        (64, 512, 2048),
        (256, 768, 4096),
        (256, 2048, 3072),
        (256, 1024, 3200),
        (1024, 768, 4096),
        (20300, 512, 2048),
        (2048, 1024, 4096),
    ],
)
def test_route_cache_is_bitwise_the_bundle_route(m, k, n):
    """A route-cache hit calls the engine the bundle's own ``run_plain`` would pick: bitwise the same output, and the cached kind is the
    expected engine (2, the persistent plain engine)."""
    g = torch.Generator(device="cpu").manual_seed(m + k + n)
    a = torch.randn(m, k, generator=g).cuda()
    w = torch.randn(n, k, generator=g).cuda()
    hi, mid, lo = G.three_term_split(w)
    c = torch.empty(m, n, device="cuda")
    X.run_presplit(a, hi, mid, lo, c)
    ref = torch.empty(m, n, device="cuda")
    X.family().run_plain(a, hi, mid, lo, 6, ref)
    assert torch.equal(c, ref)
    X.run_presplit(a, hi, mid, lo, c)  # the cache hit
    assert torch.equal(c, ref)
    assert X._route_kind(X.family(), a, hi, mid, lo, c) == _expected_route_kind(m, k, n)


@requires_six_term
@pytest.mark.parametrize("r", [19950, 9975, 4162, 203])
def test_trans2_odd_reduction_is_native_and_bitwise_its_reference(r, monkeypatch):
    """The M-major weight gradient with R % 4 != 0 (the high-precision training rows, 19950 = 57 packs x 350): no zero-padded operand copies, the engines' own K
    tail, within the fp64 bar, and BITWISE equal to a reference that takes the SAME engine configuration:
    * R > 320: the padded route (K-major zero-padded copies; both routes promote the fp32 accumulator every 64 k and chunk the reduction at the
      same boundaries), zero K padding adds exact zeros;
    * R <= 320: the M-major engine promotes every 32 k (the short-K MN-major class, ``plain.gemm``: ``pr = 1 if a_mn and kk <= 320``) while a
      K-major padded copy promotes every 64 k, so the padded route is a DIFFERENT (less accurate) engine configuration there and is not a valid bitwise
      reference: the reference is the same M-major call on the rows zero-padded to a multiple of 4 (still M-major, still pr = 1)."""
    g = torch.Generator(device="cpu").manual_seed(r)
    m, n = 2048, 1024
    a = torch.randn(r, m, generator=g).cuda()  # (R, M) row-major, read M-major in place
    w = torch.randn(r, n, generator=g).cuda()  # (R, N) row-major planes
    pieces = G.three_term_split(w)
    y = torch.empty(m, n, device="cuda")
    X.run(a, *pieces, 2, y)
    _check(y, a.t(), w)
    ref = torch.empty(m, n, device="cuda")
    if r > 320:
        monkeypatch.setattr(X, "_k_free", lambda *_: False)  # the padded route: zero-pad K
        X.run(a, *pieces, 2, ref)
    else:
        rp = -(-r // 4) * 4
        ap = torch.zeros(rp, m, device="cuda")
        ap[:r] = a
        wp = torch.zeros(rp, n, device="cuda")
        wp[:r] = w
        X.run(ap, *G.three_term_split(wp), 2, ref)
    assert torch.equal(y, ref)


@requires_six_term
@pytest.mark.parametrize("trans", [0, 1, 2])
def test_misaligned_contiguous_operands_are_copied_not_faulted(trans):
    """A contiguous activation / plane view at an odd storage offset (16-byte base violated) must reach the engines as an aligned copy: the engines'
    TMA loads fault on it (cudaErrorMisalignedAddress)."""
    g = torch.Generator(device="cpu").manual_seed(trans)
    m, k, n = 2304, 512, 1024

    def odd(shape):
        n_el = 1
        for d in shape:
            n_el *= d
        buf = torch.randn(n_el + 1, generator=g).cuda()
        return buf[1:].view(shape)  # contiguous, base 4 bytes past a 16-byte boundary

    if trans == 0:
        a, w = odd((m, k)), torch.randn(n, k, generator=g).cuda()
        planes = tuple(q.contiguous() for q in G.three_term_split(w))
        ref_a, ref_w = a, w.t()
    elif trans == 1:
        a, w = odd((m, k)), torch.randn(k, n, generator=g).cuda()
        planes = tuple(q.contiguous() for q in G.three_term_split(w))
        ref_a, ref_w = a, w
    else:
        a, w = odd((k, m)), torch.randn(k, n, generator=g).cuda()
        planes = tuple(q.contiguous() for q in G.three_term_split(w))
        ref_a, ref_w = a.t(), w
    assert a.data_ptr() % 16 != 0
    y = torch.empty(m, n, device="cuda")
    X.run(a, *planes, trans, y)
    _check(y, ref_a, ref_w)


def _six_term_any_arch() -> bool:
    return torch.cuda.is_available() and X.impl_for(torch.device("cuda")) != "none"


@pytest.mark.skipif(
    not _six_term_any_arch(), reason="needs an x6 engine (tcgen05 / sm_90 / sm_80) and the CuTe DSL"
)
@pytest.mark.parametrize("m", [33, 64, 128, 256])
@pytest.mark.parametrize("k", [2048, 8192])
def test_run_presplit_output_width_not_a_multiple_of_8(m, k):
    """N = 228 (the gradient head's embedding output width; high-precision grad molecule N = 100 gives M = 128): the sm_80 split-K path compiled a STATIC ldc = 228 under
    ``cute.assume(ldc, divby=8)`` and raised ``Expected 228 to be divisible by 8`` at compile. Every arch must take (or refuse) the shape and match the fp64 product."""
    n = 228
    g = torch.Generator(device="cpu").manual_seed(m + k)
    a = torch.randn(m, k, generator=g).cuda()
    w = torch.randn(n, k, generator=g).cuda()
    c = torch.empty(m, n, device="cuda")
    X.run_presplit(a, *G.three_term_split(w), c)
    _check(c, a, w.t())


@pytest.mark.skipif(
    not _six_term_any_arch(), reason="needs an x6 engine (tcgen05 / sm_90 / sm_80) and the CuTe DSL"
)
@pytest.mark.parametrize(
    "m,k,n",
    [
        (128, 228, 2048),
        (128, 2048, 228),
        (128, 228, 228),
        (33, 228, 768),
        (256, 228, 4096),
        (4100, 228, 768),
    ],
)
@pytest.mark.parametrize("a_t,b_t", [(False, False), (False, True), (True, True), (True, False)])
def test_run_presplit_dimension_228_all_layouts(m, k, n, a_t, b_t):
    """The gradient head's 228-wide embedding in either role of the product (K = 228 in the backward) and every operand layout, against the fp64 product."""
    g = torch.Generator(device="cpu").manual_seed(m + k + n)
    a = torch.randn(m, k, generator=g).cuda()
    w = torch.randn(n, k, generator=g).cuda()
    if a_t:
        a = a.t().contiguous().t()
    hi, mid, lo = G.three_term_split(w)
    if b_t:
        hi, mid, lo = (p.t().contiguous().t() for p in (hi, mid, lo))
    c = torch.empty(m, n, device="cuda")
    X.run_presplit(a, hi, mid, lo, c)
    _check(c, a, w.t())


@pytest.mark.skipif(
    not _six_term_any_arch(), reason="needs an x6 engine (tcgen05 / sm_90 / sm_80) and the CuTe DSL"
)
@pytest.mark.parametrize("trans", [0, 1, 2])
@pytest.mark.parametrize(
    "r,m,n",
    [
        (128, 2048, 228),
        (228, 2048, 1024),
        (128, 228, 1024),
        (4100, 228, 768),
        (128, 768, 228),
        (33, 228, 228),
    ],
)
def test_run_contract_forms_with_a_228_dimension(trans, r, m, n):
    """``X.run`` (the forward / dgrad / wgrad forms of the model's linears) with a 228-wide dimension in each role, against the fp64 product."""
    g = torch.Generator(device="cpu").manual_seed(r + m + n + trans)
    if trans == 0:  # y = a W^T, a (r, n), W (m, n)
        a = torch.randn(r, n, generator=g).cuda()
        w = torch.randn(m, n, generator=g).cuda()
        y = torch.empty(r, m, device="cuda")
        X.run(a, *G.three_term_split(w), 0, y)
        _check(y, a, w.t())
    elif trans == 1:  # y = a W, a (r, m), W (m, n)
        a = torch.randn(r, m, generator=g).cuda()
        w = torch.randn(m, n, generator=g).cuda()
        y = torch.empty(r, n, device="cuda")
        X.run(a, *G.three_term_split(w), 1, y)
        _check(y, a, w)
    else:  # y = a^T X: the weight gradient over r rows
        a = torch.randn(r, m, generator=g).cuda()
        xx = torch.randn(r, n, generator=g).cuda()
        y = torch.empty(m, n, device="cuda")
        X.run(a, *G.three_term_split(xx), 2, y)
        _check(y, a.t(), xx)


@pytest.mark.skipif(
    not _six_term_any_arch(), reason="needs an x6 engine (tcgen05 / sm_90 / sm_80) and the CuTe DSL"
)
@pytest.mark.parametrize("m", [33, 128, 256, 4100])
@pytest.mark.parametrize("k", [192, 2048])
@pytest.mark.parametrize("n", [228, 264, 232])
def test_run_presplit_arena_slice_output(m, k, n):
    """The x6 host's GEMM (``six_term_mm.six_term_mm_cuda``): the output is the first ``n`` columns of an ``(m, ceil16(n))`` buffer, so the engine stores
    rows of stride ``ldc != n`` (n = 228 -> ldc 240). Checked against the fp64 product on every arch (the padded-rows test above runs on tcgen05 only)."""
    g = torch.Generator(device="cpu").manual_seed(m + k + n)
    a = torch.randn(m, k, generator=g).cuda()
    w = torch.randn(n, k, generator=g).cuda()
    ldc = -(-n // 16) * 16
    buf = torch.full((m, ldc), float("nan"), device="cuda")
    X.run_presplit(a, *G.three_term_split(w), buf[:, :n])
    _check(buf[:, :n], a, w.t())


@pytest.mark.skipif(
    not _six_term_any_arch(), reason="needs an x6 engine (tcgen05 / sm_90 / sm_80) and the CuTe DSL"
)
@pytest.mark.parametrize(
    "m,k,n", [(128, 512, 128), (64, 512, 128), (256, 256, 256), (128, 2048, 128)]
)
@pytest.mark.parametrize("a_form", ["row_slice", "row_slice_offset", "m_major_slice"])
def test_run_presplit_a_view_with_a_wider_stride(m, k, n, a_form):
    """A is a column slice of a wider buffer (row stride 4096 > K; the A100 high-precision grad path's embedding-readout operand): the sm_80 engines assumed a dense
    A (stride K, or M when M-major) and read garbage (relerr 1.4 vs fp64). Every arch must match the fp64 product."""
    g = torch.Generator(device="cpu").manual_seed(m + k + n)
    if a_form == "m_major_slice":
        a = torch.randn(k, 4096, generator=g).cuda()[:, :m].t()
        if m * 4 % 16 and a.stride(1) % 4:
            pytest.skip("unaligned")
    else:
        off = 8 if a_form == "row_slice_offset" else 0
        a = torch.randn(m, 4096, generator=g).cuda()[:, off : off + k]
    w = torch.randn(n, k, generator=g).cuda()
    c = torch.full((m, n), float("nan"), device="cuda")
    X.run_presplit(a, *G.three_term_split(w), c)
    _check(c, a, w.t())


@requires_six_term
def test_run_act_refuses_on_blackwell():
    """No fused act engine on Blackwell: ``run_act`` raises the typed
    :class:`ActUnavailableError` before touching the bundle, and the release readout row reads the same reason (the next row serves)."""
    from nvalchemi_models.models.chi._backends.cute.gemm import six_term as RX

    a = torch.zeros(64, 256, device="cuda")
    w = torch.zeros(256, 256, device="cuda")
    hi, mid, lo = G.three_term_split(w)
    sid = torch.zeros(64, dtype=torch.int32, device="cuda")
    y = torch.empty(64, 256, device="cuda")
    with pytest.raises(X.ActUnavailableError, match="six_term_act_not_on_blackwell"):
        X.run_act(
            a,
            hi,
            mid,
            lo,
            torch.zeros(256, device="cuda"),
            sid,
            y,
            y.clone(),
            with_bias=True,
            save=True,
        )
    assert "six_term_act_not_on_blackwell" in (X.act_available("cuda") or "")
    assert "six_term_act_not_on_blackwell" in (RX.core_available("cuda") or "")
    assert not hasattr(X.family(), "run_act")
