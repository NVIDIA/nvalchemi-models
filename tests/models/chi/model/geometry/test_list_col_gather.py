# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The gradient-head image list (``preprocess.lattice_pair_images`` with a grad-carrying ``pos``): the column gather and the zero-offset
rebuild (``preprocess._rebuild_list``)."""

from __future__ import annotations

import pytest
import torch

from nvalchemi_models.models.chi._geometry import preprocess as pre


def _packed_system(P, N, S, device, dtype, seed, *, singular=False):
    """Packs of ``S`` samples (half periodic triclinic, half molecules: zero cell, no PBC), 3 padding atoms per pack."""
    g = torch.Generator().manual_seed(seed)
    pos = torch.rand(P, N, 3, generator=g, dtype=torch.float64) * 9.0
    sid = torch.full((P, N), -1, dtype=torch.long)
    for p in range(P):
        cuts = sorted(torch.randperm(N - 4, generator=g)[: S - 1].add(1).tolist())
        bounds = [0, *cuts, N - 3]
        for s in range(S):
            sid[p, bounds[s] : bounds[s + 1]] = p * S + s
    amask = sid >= 0
    cell = torch.zeros(P * S, 3, 3, dtype=torch.float64)
    pbc = torch.zeros(P * S, 3, dtype=torch.bool)
    for s in range(P * S):
        if s % 2 == 0:
            cell[s] = torch.eye(3, dtype=torch.float64) * 8.5 + 0.8 * torch.rand(
                3, 3, generator=g, dtype=torch.float64
            )
            pbc[s] = True
    if singular:  # a periodic sample with a rank-deficient cell: the identity sentinel, no PBC
        cell[0] = torch.tensor(
            [[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [5.0, 5.0, 0.0]], dtype=torch.float64
        )
        pbc[0] = True
    return (
        pos.to(device, dtype),
        cell.to(device, dtype),
        pbc.to(device),
        amask.to(device),
        sid.to(device),
    )


def _energy_like(nd, nn, cutoff):
    live = nn < 2 * cutoff
    gen = torch.Generator(device=nd.device).manual_seed(1)
    w1 = torch.randn(nd.shape, generator=gen, device=nd.device, dtype=nd.dtype)
    w2 = torch.randn(nn.shape, generator=gen, device=nd.device, dtype=nd.dtype)
    return (
        (w1 * nd * live.unsqueeze(-1)).sum()
        + (w2 * torch.where(live, torch.exp(-nn), torch.zeros_like(nn))).sum()
        + 0.01 * torch.where(live, nn, torch.zeros_like(nn)).square().sum()
    )


def _run_images(fn, system, *, stress, row_range, cutoff=4.0, capacity=256):
    pos0, cell, pbc, amask, sid = system
    pos = pos0.clone().requires_grad_(True)
    ins = [pos]
    if stress:
        disp = torch.zeros_like(cell).requires_grad_(True)
        sym = 0.5 * (disp + disp.transpose(-1, -2))
        pos_s = pos + torch.einsum("pnd,pndk->pnk", pos, sym[sid.clamp(min=0)])
        cell_s = cell + cell @ sym
        ins.append(disp)
    else:
        pos_s, cell_s = pos, cell
    rc = pre._regularize_cell_and_pbc(cell_s, pbc)
    nd, nn, col = fn(pos_s, amask, sid, rc, capacity=capacity, cutoff=cutoff, row_range=row_range)
    e = _energy_like(nd, nn, cutoff)
    grads = torch.autograd.grad(e, ins, create_graph=True)
    v = torch.randn(grads[0].shape, generator=torch.Generator(device=pos.device).manual_seed(2), device=pos.device,
                    dtype=pos.dtype)  # fmt: skip
    (hv,) = torch.autograd.grad((grads[0] * v).sum(), pos)
    return nd.detach(), nn.detach(), col, e.detach(), [g.detach() for g in grads], hv


_CASES = [
    # P, N, S, stress, row_range, singular
    (1, 64, 1, False, None, False),
    (2, 80, 3, False, None, False),
    (2, 80, 3, True, None, False),
    (1, 96, 2, False, (32, 40), False),
    (2, 64, 2, True, None, True),
]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize(
    "case",
    _CASES,
    ids=lambda c: "P{}N{}S{}{}{}{}".format(
        *c[:3], "-stress" * c[3], "-rows" * bool(c[4]), "-singular" * c[5]
    ),
)
def test_image_list_gradients_are_deterministic_and_the_values_are_the_builders(case, dtype):
    P, N, S, stress, row_range, singular = case
    system = _packed_system(P, N, S, "cuda", dtype, seed=7 * P + N, singular=singular)
    # the repeat check needs deterministic algorithms: the torch gather's backward is an atomic scatter on CUDA (its fp32 / fp64
    # accumulation order changes run to run otherwise)
    prev = (
        torch.are_deterministic_algorithms_enabled(),
        torch.is_deterministic_algorithms_warn_only_enabled(),
    )
    torch.use_deterministic_algorithms(True, warn_only=True)
    try:
        b = _run_images(pre.lattice_pair_images, system, stress=stress, row_range=row_range)
        b2 = _run_images(pre.lattice_pair_images, system, stress=stress, row_range=row_range)
    finally:
        torch.use_deterministic_algorithms(prev[0], warn_only=prev[1])
    for gb, gb2 in zip(b[4] + [b[5]], b2[4] + [b2[5]]):
        assert torch.equal(gb, gb2)  # deterministic
    # the differentiable values ARE the builder's (no-grad call)
    with torch.no_grad():
        nd0, nn0, _ = pre.lattice_pair_images(
            system[0], system[3], system[4], pre._regularize_cell_and_pbc(system[1], system[2]), capacity=256,
            cutoff=4.0, row_range=row_range,
        )  # fmt: skip
    assert torch.equal(b[0], nd0) or torch.equal(b[0] + 0.0, nd0 + 0.0)
    assert torch.equal(b[1], nn0)


# ------------------------------------------------------------------------- fp64 model, fp32-precise builder
def _fp32_builder(monkeypatch):
    """Make the image-list builder hand back fp32-PRECISE values in the input dtype, as the builders do
    on B300 (fp32 compute, cast back)."""
    import nvalchemi_models.models.chi._geometry.list_images as wll

    real = wll.lattice_neighbors

    def fake(pos, *a, **k):
        d, r, c = real(pos, *a, **k)
        return d.float().to(d.dtype), r.float().to(r.dtype), c

    monkeypatch.setattr(wll, "lattice_neighbors", fake)


def _crystal64(seed=0, n=24):
    g = torch.Generator().manual_seed(seed)
    cell = torch.tensor([[[7.4, 0.0, 0.0], [0.9, 7.9, 0.0], [0.3, 0.6, 8.2]]], dtype=torch.float64)
    pos = (torch.rand(1, n, 3, generator=g, dtype=torch.float64) @ cell[0]).contiguous()
    amask = torch.ones(1, n, dtype=torch.bool)
    amask[:, -2:] = False
    sid = torch.zeros(1, n, dtype=torch.long)
    sid[:, -2:] = -1
    return pos, cell, torch.ones(1, 3, dtype=torch.bool), amask, sid


def _energy64(pos, cell, pbc, amask, sid, cutoff=4.0):
    nd, nn, _ = pre.lattice_pair_images(
        pos, amask, sid, pre._regularize_cell_and_pbc(cell, pbc), capacity=256, cutoff=cutoff
    )
    live = (nn < 2 * cutoff) & (nn > 0)
    env = torch.where(
        live, torch.cos(0.5 * torch.pi * nn.clamp(max=cutoff) / cutoff) ** 2, torch.zeros_like(nn)
    )
    return (env * (nd[..., 0] + 0.3 * nd[..., 1] ** 2 - 0.2 * nd[..., 2])).sum() + (
        env * nn.square()
    ).sum()


@pytest.mark.parametrize("grad", [False, True])
def test_fp64_model_gets_fp64_list_values_from_an_fp32_builder(grad, monkeypatch):
    """An fp64 model whose builder emits fp32-precise values sees fp64-accurate list geometry
    (recomputed from the positions and the integer image shifts), with or without a position gradient."""
    pos, cell, pbc, amask, sid = _crystal64()
    rc = pre._regularize_cell_and_pbc(cell, pbc)
    with torch.no_grad():
        ref_d, ref_r, ref_c = pre.lattice_pair_images(pos, amask, sid, rc, capacity=256, cutoff=4.0)
    _fp32_builder(monkeypatch)
    p = pos.clone().requires_grad_(grad)
    d, r, c = pre.lattice_pair_images(p, amask, sid, rc, capacity=256, cutoff=4.0)
    assert torch.equal(c, ref_c)
    torch.testing.assert_close(d.detach(), ref_d, rtol=0, atol=1e-13)
    torch.testing.assert_close(r.detach(), ref_r, rtol=0, atol=1e-13)
    assert (
        r.detach() - r.detach().float().double()
    ).abs().max() > 1e-9  # really fp64, not the fp32 values


def test_fp64_forces_match_finite_differences_with_an_fp32_builder(monkeypatch):
    _fp32_builder(monkeypatch)
    pos, cell, pbc, amask, sid = _crystal64(seed=3)
    p = pos.clone().requires_grad_(True)
    (f,) = torch.autograd.grad(_energy64(p, cell, pbc, amask, sid), p)
    h = 1e-6
    for atom, comp in [(0, 0), (5, 1), (11, 2), (17, 0)]:
        es = []
        for sign in (1.0, -1.0):
            q = pos.clone()
            q[0, atom, comp] += sign * h
            with torch.no_grad():
                es.append(_energy64(q, cell, pbc, amask, sid))
        fd = (es[0] - es[1]) / (2 * h)
        torch.testing.assert_close(f[0, atom, comp], fd, rtol=1e-6, atol=1e-8)
