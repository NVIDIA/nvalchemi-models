# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The tile build's in-launch overflow clear: ``periodic_tiles.build(..., flag=)``, the captured step's form, replaces the torch check / clear of ``CapturedTableStep._tiles_stage`` (ne, sum, add_, ~, cast, mul_ x2)."""

from __future__ import annotations

import pytest
import torch


def _inputs(n: int, dev):
    g = torch.Generator().manual_seed(5)
    side = (n / 0.1) ** (1 / 3)  # liquid density, atoms / A^3
    cell0 = torch.eye(3, dtype=torch.float64) * side
    pos0 = torch.rand(n, 3, generator=g, dtype=torch.float64) * side
    npad = -(-n // 128) * 128
    pos = torch.zeros(1, npad, 3, device=dev)
    pos[0, :n] = pos0.float().to(dev)
    amask = torch.zeros(1, npad, dtype=torch.int32, device=dev)
    amask[0, :n] = 1
    sid = torch.zeros(1, npad, dtype=torch.int32, device=dev)
    cell = cell0.float().to(dev).reshape(1, 1, 3, 3).expand(1, npad, 3, 3).contiguous()
    inv = (
        torch.linalg.inv(cell0)
        .float()
        .to(dev)
        .reshape(1, 1, 3, 3)
        .expand(1, npad, 3, 3)
        .contiguous()
    )
    pbc = torch.ones(1, npad, 3, device=dev)
    prm = torch.tensor([6.0, 8.0, 3.0, -23.0], device=dev)
    return npad, (pos, cell, inv, pbc, amask, sid, prm)


def _record_keys(mod, monkeypatch):
    """The compile keys ``run`` asks for, (CPT, K, FUSED, UMAX, TMAX, S1MASK, S3, SYM, USC, LIGHT), in call order."""
    seen, real = [], mod._get_compiled

    def rec(*key):
        seen.append(key)
        return real(*key)

    monkeypatch.setattr(mod, "_get_compiled", rec)
    return seen


def _build(pt, npad, args, cap_t, cap_e, dev, flag=None):
    tab = pt.alloc_tables(npad, cap_t, cap_e, dev)
    for t in tab.tensors():
        t.fill_(7)  # every slot the build writes is compared, the rest equal by construction
    pt.build(*args, 0.5, tab, flag=flag)
    torch.cuda.synchronize()
    return tab


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA only")
@pytest.mark.parametrize(
    "n, which",
    [(1000, "capt"), (1000, "cape"), (3000, "capt"), (12000, "capt"), (12000, "cape")],
)
def test_flagged_build_empties_an_overflowed_table_and_keeps_the_rest(n, which, monkeypatch):
    from nvalchemi_models.models.chi._backends.cute.periodic_dense import tiles as pt

    mod = pt.load("build")
    if mod is None:
        pytest.skip(f"periodic tiles build bundle unavailable: {pt.backend_error('build')}")
    keys = _record_keys(mod, monkeypatch)
    dev = torch.device("cuda")
    npad, args = _inputs(n, dev)
    tr, tc = npad // 128, npad // 32
    big = _build(pt, npad, args, tr * tc, 16_000_000, dev)
    nnz, nent, ovf = (int(x) for x in big.counts[0].tolist())
    assert ovf == 0 and nnz > 4 and nent > 4
    cap_t, cap_e = (nnz // 2, 16_000_000) if which == "capt" else (tr * tc, nent // 2)

    eager = _build(pt, npad, args, cap_t, cap_e, dev)
    fused, sym = keys[-1][2], keys[-1][7]
    # the eager regrow's sizes: the TRUE totals, as before the clear existed
    assert eager.counts[0].tolist() == [nnz, nent, 1]
    assert int(eager.rowptr[0, -1]) == nnz

    flag = torch.zeros(1, dtype=torch.int32, device=dev)
    flagged = _build(pt, npad, args, cap_t, cap_e, dev, flag=flag)
    assert flagged.counts[0].tolist() == [0, 0, 1]
    assert int(flagged.rowptr.abs().max()) == 0
    assert int(flag[0]) == 1
    for name in ("cols", "lb", "off", "pair", "t", "b"):
        assert torch.equal(getattr(flagged, name), getattr(eager, name)), (
            f"{name} differs (fused {fused}, sym {sym})"
        )

    # a second overflowing build on the same flag: 2 (one writer per launch)
    _build(pt, npad, args, cap_t, cap_e, dev, flag=flag)
    assert int(flag[0]) == 2

    # a flagged build that fits is the eager one, flag untouched
    flag.zero_()
    ok = _build(pt, npad, args, tr * tc, 16_000_000, dev, flag=flag)
    assert int(flag[0]) == 0
    for name in ("rowptr", "cols", "lb", "off", "pair", "t", "b", "counts"):
        assert torch.equal(getattr(ok, name), getattr(big, name)), name


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA only")
def test_the_cases_reach_the_fused_and_the_non_fused_fill(monkeypatch):
    """Guard of the parametrisation above: n 1000 builds through the fused fill, n 12000 through the single-CTA scan launch."""
    from nvalchemi_models.models.chi._backends.cute.periodic_dense import tiles as pt

    mod = pt.load("build")
    if mod is None:
        pytest.skip(f"periodic tiles build bundle unavailable: {pt.backend_error('build')}")
    keys = _record_keys(mod, monkeypatch)
    dev = torch.device("cuda")
    fused = {}
    for n in (1000, 12000):
        npad, args = _inputs(n, dev)
        _build(pt, npad, args, (npad // 128) * (npad // 32), 16_000_000, dev)
        fused[n] = keys[-1][2]
    assert fused == {1000: True, 12000: False}
