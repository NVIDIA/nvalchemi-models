# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The strided_copy bundle against the torch ops it replaces: every copy bitwise (one dtype conversion per element), the virial within fp32 reduction order, the kernel route actually taken (ROUTES)."""

from __future__ import annotations

import pytest
import torch

from nvalchemi_models.models.chi._backends.cute.layers import strided_copy as SC


def _need_kernel(which: str):
    if not torch.cuda.is_available():
        pytest.skip("CUDA only")
    if SC.load(which) is None:
        pytest.skip(f"strided_copy {which} does not load here: {SC._MOD.get(which + '_error')}")


def _routes():
    return dict(SC.ROUTES)


@pytest.mark.parametrize(
    ("src_dt", "dst_dt"),
    [
        (torch.float32, torch.float32),
        (torch.float32, torch.bfloat16),
        (torch.bfloat16, torch.float32),
        (torch.float64, torch.float32),
    ],
)
def test_copy_matches_torch_on_strided_views(src_dt, dst_dt):
    _need_kernel("elem")
    g = torch.Generator(device="cuda").manual_seed(0)
    base = torch.randn(2, 7, 24, 130, device="cuda", generator=g).to(src_dt)
    src = base[:, 1:6, 3:20:2, 1:129].transpose(1, 2)  # non-contiguous, odd sizes
    dst_store = torch.full((2, 9, 5, 140), float("nan"), device="cuda", dtype=dst_dt)
    dst = dst_store[:, :, :, 3:131]
    ref = dst.clone()
    ref.copy_(src)
    r0 = _routes()
    SC.copy_(dst, src)
    assert SC.ROUTES["kernel"] == r0["kernel"] + 1
    assert torch.equal(dst, ref)
    assert (
        torch.isnan(dst_store[:, :, :, :3]).all() and torch.isnan(dst_store[:, :, :, 131:]).all()
    )  # nothing outside the view written


def test_copy_small_pos_cell():
    _need_kernel("elem")
    pos = torch.randn(1000, 3, device="cuda", dtype=torch.float64)
    buf = torch.zeros(1024, 3, device="cuda")
    SC.copy_(buf[:1000], pos)
    assert torch.equal(buf[:1000], pos.float()) and not buf[1000:].any()


@pytest.mark.parametrize("hd0", [4, 8, 12])
@pytest.mark.parametrize("rnd", [None, torch.bfloat16])
def test_put3_get3_match_torch(hd0, rnd):
    _need_kernel("rows")
    n, dh, h = 384, 128, 24
    g = torch.Generator(device="cuda").manual_seed(1)
    qkv = torch.randn(1, n, 3 * h, dh, device="cuda", generator=g).permute(
        0, 2, 1, 3
    )  # (P, 3H, N, DH): the packed QKV head slices
    src = (qkv[:, h - hd0 : h], qkv[:, 2 * h - hd0 : 2 * h], qkv[:, 3 * h - hd0 : 3 * h])
    dtype = rnd or torch.float32
    buf = torch.zeros(3, 1, 12, n, dh, device="cuda", dtype=dtype)
    ref = buf.clone()
    for i, s in enumerate(src):
        ref[i, :, :hd0].copy_(s.to(dtype))
    r0 = _routes()
    SC.put3(buf[:, :, :hd0], src, rnd)
    assert SC.ROUTES["kernel"] == r0["kernel"] + 1
    assert torch.equal(buf, ref)
    outs = tuple(torch.zeros(1, hd0, n, dh, device="cuda") for _ in range(3))
    SC.get3(outs, buf[:, :, :hd0])
    for i, o in enumerate(outs):
        assert torch.equal(o, buf[i, :, :hd0].float())


def test_rows_on_transposed_o_layout():
    _need_kernel("rows")
    n, h, dh = 512, 24, 128
    o32 = torch.randn(1, n, h, dh, device="cuda")
    o16 = torch.zeros(1, n, h, dh, device="cuda", dtype=torch.bfloat16)
    SC.rows_(o16[:, :, 12:].permute(0, 2, 1, 3), o32[:, :, 12:].permute(0, 2, 1, 3))
    assert (
        torch.equal(o16[:, :, 12:], o32[:, :, 12:].to(torch.bfloat16)) and not o16[:, :, :12].any()
    )


@pytest.mark.parametrize("src_dt", [torch.float32, torch.float64])
def test_gather_rows_matches_torch_scatter(src_dt):
    """The release front end's refill: packed[f2p[t]] = caller[t] == packed[r] = caller[p2f[r]] with the p2f = -1 (padding) rows untouched."""
    _need_kernel("elem")
    g = torch.Generator(device="cuda").manual_seed(3)
    t, r = 1000, 1100
    src = torch.randn(t, 3, device="cuda", generator=g).to(src_dt)
    f2p = torch.randperm(r, device="cuda", generator=g)[:t]
    p2f = torch.full((r,), -1, device="cuda", dtype=torch.int32)
    p2f[f2p] = torch.arange(t, device="cuda", dtype=torch.int32)
    base = torch.randn(1, r, 3, device="cuda", generator=g)
    ref = base.clone()
    ref.view(-1, 3)[f2p] = src.to(ref.dtype)
    r0 = _routes()
    SC.gather_rows_(base.view(-1, 3), src, p2f)
    assert SC.ROUTES["kernel"] == r0["kernel"] + 1
    assert torch.equal(base, ref)
    g2 = torch.cuda.CUDAGraph()
    out = torch.zeros(r, 3, device="cuda")
    with torch.cuda.graph(g2):
        SC.gather_rows_(out, src, p2f)
    src.mul_(2.0)
    g2.replay()
    want = torch.zeros(r, 3, device="cuda")
    want[f2p] = src.float()
    assert torch.equal(out, want)


@pytest.mark.parametrize("pos_dt", [torch.float32, torch.float64])
@pytest.mark.parametrize("with_cell", [True, False])
def test_refill_one_launch_matches_two_copies(pos_dt, with_cell):
    """The captured step's per-call refill: pos + cell in ONE launch == the two copy_ it replaces, also under a CUDA-graph capture."""
    _need_kernel("elem")
    g = torch.Generator(device="cuda").manual_seed(4)
    n, cap = 517, 640
    pos_buf = torch.full((cap, 3), float("nan"), device="cuda")
    cell_buf = torch.zeros(3, 3, device="cuda")
    pos = torch.randn(n, 3, device="cuda", generator=g).to(pos_dt)
    cell = torch.randn(3, 3, device="cuda", generator=g).to(pos_dt)
    r0 = _routes()
    SC.refill_(pos_buf[:n], pos, cell_buf if with_cell else None, cell if with_cell else None)
    assert SC.ROUTES["kernel"] == r0["kernel"] + 1 and SC.ROUTES["torch"] == r0["torch"]
    assert torch.equal(pos_buf[:n], pos.float()) and torch.isnan(pos_buf[n:]).all()
    assert torch.equal(cell_buf, cell.float()) if with_cell else not cell_buf.any()
    gr = torch.cuda.CUDAGraph()
    with torch.cuda.graph(gr):
        SC.refill_(pos_buf[:n], pos, cell_buf if with_cell else None, cell if with_cell else None)
    pos.mul_(-3.0)
    cell.mul_(-3.0)
    gr.replay()
    assert torch.equal(pos_buf[:n], pos.float()) and (
        torch.equal(cell_buf, cell.float()) if with_cell else not cell_buf.any()
    )


@pytest.mark.parametrize("layers", [1, 6, 20])
def test_virial_flush_matches_torch(layers):
    _need_kernel("elem")
    g = torch.Generator(device="cuda").manual_seed(2)
    cell = torch.randn(3, 3, device="cuda", generator=g)
    stack = torch.randn(layers, 1, 3, 3, device="cuda", generator=g)
    vir = torch.randn(3, 3, device="cuda", generator=g)
    ref = vir + cell.t() @ stack.sum(0)[0]
    SC.virial_flush(vir, cell, stack)
    torch.testing.assert_close(vir, ref, rtol=1e-6, atol=1e-6)
    assert not stack.any()


def test_torch_reference_off_the_kernel():
    """CPU tensors (and kernel_impl=reference) take the torch ops: same values."""
    a = torch.randn(4, 5, 6)
    b = torch.empty(4, 5, 6)
    r0 = _routes()
    SC.copy_(b, a)
    assert torch.equal(a, b) and SC.ROUTES["torch"] == r0["torch"] + 1
    vir, cell, st = torch.zeros(3, 3), torch.eye(3), torch.ones(2, 1, 3, 3)
    SC.virial_flush(vir, cell, st)
    assert torch.equal(vir, torch.full((3, 3), 2.0)) and not st.any()
    pb, cb, p, c = (
        torch.zeros(5, 3),
        torch.zeros(3, 3),
        torch.randn(5, 3, dtype=torch.float64),
        torch.randn(3, 3),
    )
    SC.refill_(pb, p, cb, c)
    assert torch.equal(pb, p.float()) and torch.equal(cb, c)
    dst, src, idx = (
        torch.zeros(4, 3),
        torch.randn(2, 3),
        torch.tensor([1, -1, 0, -1], dtype=torch.int32),
    )
    SC.gather_rows_(dst, src, idx)
    assert (
        torch.equal(dst[0], src[1])
        and torch.equal(dst[2], src[0])
        and not dst[1].any()
        and not dst[3].any()
    )


@pytest.mark.parametrize(
    "src_dt,dst_dt",
    [
        (torch.float32, torch.bfloat16),
        (torch.bfloat16, torch.float32),
        (torch.float32, torch.float32),
    ],
)
@pytest.mark.parametrize("aligned", [True, False])
def test_cvt_vector_and_scalar_paths_match_torch(src_dt, dst_dt, aligned):
    """rows.cvt: the VW-wide path (aligned operands) and the scalar path (a row stride that is not a multiple of VW) both equal torch's
    cast, with zeros on the padded heads; the compile key records which path ran."""
    import sys

    _need_kernel("rows")
    raw = sys.modules["_chi_strided_copy_rows"]
    g = torch.Generator(device="cuda").manual_seed(5)
    hs, h, n, dh = 4, 12, 515, 128
    rs = dh if aligned else dh + 1  # element row stride; dh + 1 forces the scalar path
    srcs = [
        torch.randn(hs * n * rs, device="cuda", generator=g)
        .to(src_dt)
        .as_strided((hs, n, dh), (n * rs, rs, 1))
        for _ in range(3)
    ]
    dsts = [
        torch.full((h * n * rs,), 7.0, device="cuda", dtype=dst_dt).as_strided(
            (h, n, dh), (n * rs, rs, 1)
        )
        for _ in range(3)
    ]
    raw.cvt(srcs, dsts, hs, h, n, (n * rs, rs), (n * rs, rs))
    for s, d in zip(srcs, dsts):
        assert torch.equal(d[:hs], s.to(dst_dt)) and not d[hs:].any()
    assert any(k[-1] is aligned and k[2] == 3 for k in raw._COMPILED)


def test_refill_strided_dst_takes_copy_route():
    """A strided pos_dst view never reaches the bundle refill (contiguous only): refill_ falls back to copy_ per pair, bitwise."""
    _need_kernel("elem")
    g = torch.Generator(device="cuda").manual_seed(6)
    base = torch.full((640, 6), float("nan"), device="cuda")
    pos_dst = base[:517, ::2]  # (517, 3) with row stride 6: not contiguous
    pos = torch.randn(517, 3, device="cuda", generator=g)
    cell_dst = torch.zeros(3, 3, device="cuda")
    cell = torch.randn(3, 3, device="cuda", generator=g)
    r0 = _routes()
    SC.refill_(pos_dst, pos, cell_dst, cell)
    assert (
        SC.ROUTES["kernel"] == r0["kernel"] + 2 and SC.ROUTES["torch"] == r0["torch"]
    )  # two copy_ launches
    assert (
        torch.equal(pos_dst, pos)
        and torch.equal(cell_dst, cell)
        and torch.isnan(base[:517, 1::2]).all()
    )
