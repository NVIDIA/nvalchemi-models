# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Row chunking of the disp-moments calls past the bundles' int32 extent."""

from __future__ import annotations

import pytest
import torch

from nvalchemi_models.models.chi._backends.cute.embedding import displacement_moments as dm
from nvalchemi_models.models.chi._kernels import _operations as ck

INT32_MAX = (1 << 31) - 1
# owned rows per rank on 16 ranks (gate 87): 10M, 15M (two rank shapes), 20M
GATE_ROWS = {"10M": 625024, "15M_a": 937472, "15M_b": 937600, "20M": 1250048}


def test_row_cap_is_the_contract_bound():
    assert dm.DM_PN_MAX == INT32_MAX // 3072 == 699050
    assert dm.dm_row_cap(1024) == 699008 and dm.dm_row_cap(1024) % 128 == 0
    assert dm.dm_row_cap(1024) * 1024 * 3 <= INT32_MAX


@pytest.mark.parametrize("name", list(GATE_ROWS))
def test_gate_rows_chunk_inside_the_extent(monkeypatch, name):
    monkeypatch.setattr(dm, "DM_ROW_CHUNK", None)
    n = GATE_ROWS[name]
    chunks = dm.dm_row_chunks(1, n, 1024, rows_independent=True)
    if n <= dm.DM_PN_MAX:
        assert chunks is None  # the 10M cell: one call
        return
    assert chunks is not None and len(chunks) == 2
    assert chunks[0][0] == 0 and chunks[-1][1] == n
    for (a0, a1), (b0, _) in zip(chunks, chunks[1:], strict=False):
        assert a1 == b0
    for r0, r1 in chunks:
        assert r0 % 128 == 0 and 0 < r1 - r0 <= dm.dm_row_cap(1024)
        assert (r1 - r0) <= dm.DM_PN_MAX and (
            r1 - r0
        ) * 1024 * 3 <= INT32_MAX  # the contract's two bounds
    sizes = {r1 - r0 for r0, r1 in chunks[:-1]}
    assert len(sizes) == 1  # equal chunks (one kernel shape class)


def test_no_chunking_below_or_when_not_legal(monkeypatch):
    monkeypatch.setattr(dm, "DM_ROW_CHUNK", None)
    for n in (128, 625024, 699050):
        assert dm.dm_row_chunks(1, n, 1024, True) is None
    assert dm.dm_row_chunks(1, 699051, 1024, True) is not None
    assert (
        dm.dm_row_chunks(1, 937472, 1024, False) is None
    )  # dense group-1 pairs: the contract raises as before
    assert (
        dm.dm_row_chunks(2, 937472, 1024, True) is None
    )  # several packs: not a graph-parallel call
    # 40M on 16 ranks (2500096 rows): four chunks
    assert len(dm.dm_row_chunks(1, 2500096, 1024, True)) == 4


def test_forced_chunk(monkeypatch):
    monkeypatch.setattr(dm, "DM_ROW_CHUNK", 300)
    assert dm.dm_row_chunks(1, 600, 1024, True) == [(0, 256), (256, 512), (512, 600)]
    assert dm.dm_row_chunks(1, 256, 1024, True) is None
    assert dm.dm_row_chunks(1, 600, 1024, False) is None
    monkeypatch.setattr(dm, "DM_ROW_CHUNK", 64)
    with pytest.raises(ValueError):
        dm.dm_row_chunks(1, 600, 1024, True)


# ------------------------------------------------------------------------------------- the wrapper through fake bundles
class _Calls(list):
    pass


def _fakes(calls: _Calls):
    """Per-row stand-ins of dm_fwd / dm_bwd that check what the real contract checks (contiguous, aligned-by-construction
    views, an empty rowptr of the slice's tile count) and record the row count of every call."""

    def _check(*ts):
        for t in ts:
            assert t.is_contiguous()

    class _Fwd:
        @staticmethod
        def run(
            disp,
            dist,
            col,
            pos,
            amask,
            sid,
            centers,
            width,
            eparams,
            gm,
            lc,
            a,
            b,
            rowptr,
            cols,
            occ,
            moment,
        ):
            _check(disp, dist, col, pos, amask, sid, gm, rowptr, occ, moment)
            n = int(dist.shape[1])
            assert int(dist.shape[2]) == 1024 and tuple(rowptr.shape) == (1, -(-n // 128) + 1)
            assert not bool(rowptr.any())
            calls.append(("fwd", n))
            w = torch.where(dist < 2 * lc, torch.exp(-dist), torch.zeros_like(dist))
            m = torch.einsum("pnc,pncd->pnd", w, disp) + pos * amask[..., None] * gm[..., :1]
            moment.copy_(m[:, :, None, None, :].expand(moment.shape))
            occ.copy_((w.sum(-1) + sid)[:, :, None, None].expand(occ.shape))

    class _Bwd:
        @staticmethod
        def run(disp, dist, col, pos, amask, sid, centers, width, eparams, gm, lc, wg, wp, rowptr, cols, gocc, gmom,
                deparams, d_nbr_disp, dpos):  # fmt: skip
            _check(
                disp, dist, col, pos, amask, sid, gm, rowptr, gocc, gmom, deparams, d_nbr_disp, dpos
            )
            calls.append(("bwd", int(dist.shape[1])))
            w = torch.where(dist < 2 * lc, torch.exp(-dist), torch.zeros_like(dist))
            gs = gmom.sum((2, 3))
            d_nbr_disp.copy_(w[..., None] * gs[:, :, None, :])
            dpos.copy_(gs * amask[..., None] * gm[..., :1])
            deparams.copy_(
                amask.sum().to(deparams.dtype).expand(deparams.shape)
            )  # integer-valued: exact sums

    return _Fwd, _Bwd


def _run(n: int, c: int):
    g = torch.Generator().manual_seed(7)
    disp = torch.randn(1, n, c, 3, generator=g).requires_grad_(True)
    dist = torch.rand(1, n, c, generator=g) * 7.0
    dist[..., c // 2 :] = 12.0
    col = torch.randint(0, n, (1, n, c), generator=g, dtype=torch.int32)
    pos = torch.randn(1, n, 3, generator=g).requires_grad_(True)
    amask = torch.ones(1, n, dtype=torch.int32)
    amask[:, -5:] = 0
    sid = torch.where(amask > 0, 0, -1).to(torch.int32)
    centers, width = torch.zeros(2, 128), torch.ones(2, 128)
    eparams = torch.tensor([[5.0, 2.0, 3.0], [9.0, 2.0, 3.0]]).requires_grad_(True)
    gm = torch.ones(1, n, 2) * amask[..., None]
    rowptr = torch.zeros(1, -(-n // 128) + 1, dtype=torch.int32)
    cols = torch.full((1, 1), -1, dtype=torch.int32)
    mom, occ = dm._DmListMoments.apply(
        disp, dist, col, pos, amask, sid, centers, width, eparams, gm, 6.0, rowptr, cols, 1024, True
    )
    gw = torch.randn(mom.shape, generator=torch.Generator().manual_seed(9))
    grads = torch.autograd.grad((mom * gw).sum() + occ.sum(), [disp, pos, eparams])
    return [mom.detach(), occ.detach(), *grads]


@pytest.mark.parametrize("c", [64, 1024])
def test_chunked_equals_one_call(monkeypatch, c):
    """Forced 128-row chunks (300 rows -> 128 / 128 / 44) == one call: outputs and the list / position / envelope
    gradients bitwise; a narrow list is padded per slice."""
    calls = _Calls()
    fwd, bwd = _fakes(calls)
    monkeypatch.setattr(
        ck, "kernel", lambda name, dev=None: fwd if name == "displacement_moments_forward" else bwd
    )
    monkeypatch.setattr(dm, "DM_ROW_CHUNK", None)
    one = _run(300, c)
    assert calls == [("fwd", 300), ("bwd", 300)]
    calls.clear()
    monkeypatch.setattr(dm, "DM_ROW_CHUNK", 128)
    many = _run(300, c)
    assert calls == [
        ("fwd", 128),
        ("fwd", 128),
        ("fwd", 44),
        ("bwd", 128),
        ("bwd", 128),
        ("bwd", 44),
    ]
    for a, b in zip(one, many, strict=True):
        assert torch.equal(a, b)
