# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The graph-parallel gradient chunk's column scatter-add (``list_col_gather.col_scatter_add``, ``_kernels/<arch>/list_column_gradient/kernel/common/list_col_scatter.py``)."""

from __future__ import annotations

import pytest
import torch

from nvalchemi_models.models.chi._backends.cute.attention import list_column_gradient as lcg


def _piece(n, m, d, device, seed=0, live_frac=0.6):
    """A chunk-layout-like piece: live idx strictly increasing (so unique) over [0, n), dead idx 0."""
    g = torch.Generator().manual_seed(seed)
    live = torch.rand(m, generator=g) < live_frac
    k = int(live.sum())
    idx = torch.zeros(m, dtype=torch.int64)
    idx[live] = torch.randperm(n, generator=g)[:k].sort().values
    dst = torch.randn(n, d + 3, generator=g)
    src = torch.randn(m, d, generator=g)
    return dst.to(device), src.to(device), idx.to(device), live.to(device)


def _expected(dst, src, idx, live):
    out = dst.clone()
    d = src.shape[1]
    for m in torch.nonzero(live).flatten().tolist():
        out[int(idx[m]), :d] += src[m]
    return out


def test_reference_is_the_live_slot_scatter_and_leaves_the_dpos_columns():
    dst, src, idx, live = _piece(97, 64, 256, "cpu")
    want = _expected(dst, src, idx, live)
    got = dst.clone()
    lcg.col_scatter_add_reference(got, src.clone(), idx, live)
    assert torch.equal(got, want)
    assert torch.equal(got[:, 256:], dst[:, 256:])  # the 3 position-gradient columns


def test_dispatch_falls_back_to_the_reference_off_the_gpu():
    dst, src, idx, live = _piece(50, 32, 128, "cpu", seed=3)
    want = _expected(dst, src, idx, live)
    lcg.col_scatter_add(dst, src, idx, live)
    assert torch.equal(dst, want)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
@pytest.mark.parametrize("d", [768, 256, 2048])
@pytest.mark.parametrize("n,m", [(5000, 128), (70001, 4096), (123457, 3333), (300000, 65536)])
def test_kernel_is_bitwise_the_torch_pair(d, n, m):
    mod = lcg.load_scatter_backend(required=True)
    dst, src, idx, live = _piece(n, m, d, "cuda", seed=n + m)
    assert mod.supports(dst, src, idx, live)
    want = dst.clone()
    lcg.col_scatter_add_reference(want, src.clone(), idx, live)
    mod.run(dst, src, idx, live)
    torch.cuda.synchronize()
    assert torch.equal(dst, want)
    assert len(mod._CACHE) <= 3  # one compile per D, not per (N, M)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
def test_every_idx_residue_and_a_dead_slot_sharing_row_zero():
    mod = lcg.load_scatter_backend(required=True)
    n, m, d = 4096, 512, 768
    dst, src, idx, live = _piece(n, m, d, "cuda", seed=7)
    # live rows at 0, 1, 2, 3 (every idx mod 4 residue at the start) and a live row 0 together with dead slots whose idx is also 0
    sel = torch.arange(m, device="cuda")
    live[:] = False
    idx[:] = 0
    live[:8] = True
    idx[:8] = torch.tensor([0, 1, 2, 3, 5, 6, 7, 4095], device="cuda")
    live[100:140] = True
    idx[100:140] = torch.arange(1000, 1040, device="cuda")
    want = dst.clone()
    lcg.col_scatter_add_reference(want, src.clone(), idx, live)
    mod.run(dst, src, idx, live)
    torch.cuda.synchronize()
    assert torch.equal(dst, want) and sel.numel() == m


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_properties(0).total_memory < 40 * 2**30,
    reason="needs a large GPU",
)
def test_destination_above_2_pow_31_elements():
    mod = lcg.load_scatter_backend(required=True)
    n, m, d = 2_900_000, 4096, 768  # n * 771 = 2.24e9 > 2^31
    dst, src, idx, live = _piece(n, m, d, "cuda", seed=11)
    rows = torch.nonzero(live).flatten()
    idx[rows] = torch.arange(
        n - 4096, n - 4096 + rows.numel(), device="cuda"
    )  # the last rows: element offsets above 2^31
    want = dst.clone()
    lcg.col_scatter_add_reference(want, src.clone(), idx, live)
    mod.run(dst, src, idx, live)
    torch.cuda.synchronize()
    assert torch.equal(dst, want)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
def test_misaligned_slices_take_the_reference():
    big_idx = torch.zeros(1000, dtype=torch.int64, device="cuda")
    dst, src, idx, live = _piece(3000, 600, 768, "cuda", seed=5)
    big_idx[1:601] = idx  # a base 8 bytes in: int64 alignment holds (8), 16 does not need to
    sl = big_idx[1:601]
    mod = lcg.load_scatter_backend(required=True)
    assert mod.supports(dst, src, sl, live)  # idx only needs 8-byte alignment
    src_mis = torch.randn(601 * 768, device="cuda")[3 : 3 + 600 * 768].view(
        600, 768
    )  # base 12 bytes in: not 16-aligned
    assert not mod.supports(dst, src_mis, sl, live)
    want = dst.clone()
    lcg.col_scatter_add_reference(want, src_mis.clone(), sl, live)
    lcg.col_scatter_add(dst, src_mis.clone(), sl, live)  # the dispatcher falls back
    torch.cuda.synchronize()
    assert torch.equal(dst, want)


def _compact_remap(idx: torch.Tensor, live: torch.Tensor, n: int) -> torch.Tensor:
    """The compact chunk set's source (mem62-f / C): int32, dead slots -> the dump row n - 1."""
    return torch.where(live, idx, torch.full_like(idx, n - 1)).to(torch.int32)


def test_int32_compact_source_reference_matches_int64():
    dst, src, idx, live = _piece(3000, 600, 768, "cpu", seed=11)
    idx32 = _compact_remap(idx, live, 3000)
    a, b = dst.clone(), dst.clone()
    lcg.col_scatter_add_reference(a, src.clone(), idx, live)
    lcg.col_scatter_add_reference(b, src.clone(), idx32, live)
    assert torch.equal(
        a[:-1], b[:-1]
    )  # only the dump row may differ (it receives zeros from the dead slots: unchanged)
    assert torch.equal(a, b)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
def test_int32_compact_source_takes_the_kernel_and_is_bitwise():
    """The compact chunk set hands the sink an int32 source whose dead slots point at the dump row (n - 1): the kernel must take it (not fall back) and match the torch pair."""
    mod = lcg.load_scatter_backend(required=True)
    dst, src, idx, live = _piece(5000, 1024, 768, "cuda", seed=12)
    idx32 = _compact_remap(idx, live, 5000)
    assert mod.supports(dst, src, idx32, live)
    want = dst.clone()
    lcg.col_scatter_add_reference(want, src.clone(), idx32, live)
    mod.run(dst, src, idx32, live)
    torch.cuda.synchronize()
    assert torch.equal(dst, want)
    # an int32 slice 4 bytes into a buffer (a piece's _src[a : a + n] with odd a): 4-byte aligned, still taken
    buf = torch.zeros(1030, dtype=torch.int32, device="cuda")
    buf[1:1025] = idx32
    sl = buf[1:1025]
    dst2, src2, _, live2 = _piece(5000, 1024, 768, "cuda", seed=12)
    want2 = dst2.clone()
    lcg.col_scatter_add_reference(want2, src2.clone(), sl, live2)
    assert mod.supports(dst2, src2, sl, live2)
    mod.run(dst2, src2, sl, live2)
    torch.cuda.synchronize()
    assert torch.equal(dst2, want2)


def test_route_counter_counts_the_reference_off_the_gpu():
    dst, src, idx, live = _piece(3000, 600, 768, "cpu", seed=21)
    lcg.col_scatter_routes(reset=True)
    lcg.col_scatter_add(dst, src, idx, live)
    assert lcg.col_scatter_routes() == {"kernel": 0, "reference": 1}


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
@pytest.mark.parametrize("idx_dtype", [torch.int64, torch.int32])
def test_in_contract_inputs_take_the_kernel_not_the_fallback(idx_dtype):
    """The sink must NOT silently fall back when the kernel is installed and the inputs are in contract (an int32 source once did)."""
    assert lcg.load_scatter_backend() is not None, "the scatter kernel does not load on this device"
    dst, src, idx, live = _piece(5000, 1024, 768, "cuda", seed=22)
    if idx_dtype == torch.int32:
        idx = _compact_remap(idx, live, 5000)
    want = dst.clone()
    lcg.col_scatter_add_reference(want, src.clone(), idx, live)
    lcg.col_scatter_routes(reset=True)
    lcg.col_scatter_add(dst, src, idx, live)
    torch.cuda.synchronize()
    assert lcg.col_scatter_routes() == {"kernel": 1, "reference": 0}
    assert torch.equal(dst, want)
