# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The tiles forward's IN-PLACE dense-head output."""

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA")

HD, DH, DELTA, HL, G, SENT = 12, 128, 0.5, 12, 4, 7.0
PRM = (3.88, 6.61, 6.17, -23.0)


def _tables(pt, n, n_at, edge, prm, dev):
    g = torch.Generator().manual_seed(10 + n)
    cell = torch.diag(torch.tensor([edge, edge, edge]))
    pos = torch.rand(n_at, 3, generator=g) @ cell
    pos = torch.cat([pos, pos[-1:].expand(n - n_at, 3)]).to(dev)[None]
    cellp = cell.to(dev).expand(1, n, 3, 3).contiguous()
    inv = torch.linalg.inv(cell).to(dev).expand(1, n, 3, 3).contiguous()
    pbc = torch.ones(1, n, 3, device=dev)
    sid = torch.cat(
        [torch.zeros(n_at, dtype=torch.int32), torch.full((n - n_at,), -1, dtype=torch.int32)]
    ).to(dev)[None]
    amask = (sid >= 0).to(torch.int32)
    full_t = (n // 128) * (n // 32)
    t0 = pt.alloc_tables(n, full_t, 20_000, dev)
    pt.build(pos, cellp, inv, pbc, amask, sid, prm, DELTA, t0)
    cnt = t0.counts[0].cpu()
    cap = (min(full_t, int(1.15 * int(cnt[0])) + 8), int(1.25 * int(cnt[1])) + 4096)
    tab = pt.alloc_tables(n, cap[0], cap[1], dev)
    pt.build(pos, cellp, inv, pbc, amask, sid, prm, DELTA, tab)
    assert tab.counts[0].cpu().tolist()[2] == 0, "table overflow"
    return tab, cap, amask, sid


@pytest.mark.parametrize(("n", "n_at", "edge"), [(128, 123, 10.7), (512, 500, 17.1)])
@pytest.mark.parametrize("hd0", [4, 8, 12])
def test_direct_flag_and_no_store_outside_the_slice(n, n_at, edge, hd0):
    from nvalchemi_models.models.chi._backends.cute.periodic_dense import tiles as pt
    from nvalchemi_models.models.chi._backends.cute.periodic_dense.route import tiles_fwd_direct

    dev = torch.device("cuda")
    if pt.load("build") is None or pt.load("fwd") is None:
        pytest.skip(f"tiles bundles do not load here: {pt.backend_error('fwd')}")
    sm100 = torch.cuda.get_device_capability(dev)[0] >= 10
    o32 = torch.full((1, n, HL + hd0 + G, DH), SENT, device=dev)
    lse = torch.full((1, HL + hd0 + G, n), SENT, device=dev)
    oo, ll = o32[:, :, HL : HL + hd0], lse[:, HL : HL + hd0]
    direct = tiles_fwd_direct(oo, ll, hd0, HD, dev)
    assert direct == (sm100 or hd0 == HD), (torch.cuda.get_device_capability(dev), hd0, direct)
    if not direct:
        return  # H / A student: the forward writes its own od / ld (the copy route); nothing is passed in place
    prm = torch.tensor(PRM, device=dev)
    tab, cap, amask, sid = _tables(pt, n, n_at, edge, prm, dev)
    params = prm.reshape(1, 1, 4).expand(1, 2, 4).contiguous()
    # fwd_setup takes the HOST envelope table; the forward reads the device one
    st = pt.fwd_setup(n, cap[0], cap[1], dev, hd=HD, params=None if sm100 else params.cpu())
    torch.manual_seed(n + hd0)
    q, k, v = (torch.randn(1, 1, HD, n, DH, device=dev) for _ in range(3))
    o_ref = torch.full((1, 1, n, HD, DH), SENT, device=dev)
    l_ref = torch.full((1, 1, HD, n), SENT, device=dev)
    pt.fwd(q, k, v, params, tab, DH**-0.5, DELTA, st, o_ref, l_ref, amask, sid)
    o0, l0 = o32.clone(), lse.clone()
    pt.fwd(q, k, v, params, tab, DH**-0.5, DELTA, st, oo.unsqueeze(0), ll.unsqueeze(0), amask, sid)
    torch.cuda.synchronize()
    assert torch.equal(oo, o_ref[0][:, :, :hd0]) and torch.equal(ll, l_ref[0][:, :hd0]), (
        "in-place heads differ from the contiguous forward"
    )
    assert torch.isfinite(oo).all() and torch.isfinite(ll).all()
    for sl in (slice(0, HL), slice(HL + hd0, HL + hd0 + G)):
        assert torch.equal(o32[:, :, sl], o0[:, :, sl]), f"o heads {sl} overwritten"
        assert torch.equal(lse[:, sl], l0[:, sl]), f"lse heads {sl} overwritten"
