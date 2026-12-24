# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The list attention's REAL double-backward kernels against the torch reference, at the head counts the variable-head models run.

Every other double-backward test of this tree uses stand-in kernels (the argument layout, the routing) or the reference route (the maths). This one
launches the bf16 and the six_term bundles on a GPU through the public entry (``fused_list_attention`` + ``double_backward.enable('kernel')``) and
compares every leaf's second-order gradient with the same call under ``enable('reference')`` (the Hessian-vector product by double autograd). It
runs at (H, HL) = (8, 4) (the small / mid native heads), the (16, 8) control and the (24, 12) teacher shape, on molecules (dense heads live) and
crystals (dense heads masked), at the smallest padded size (128 rows) and one larger.

Bounds: relative L2 error per leaf (``|kernel - ref| / |ref|``), see ``REL_TOL``; the six_term line is the tight one (fp32 operands), the bf16 line carries its operand rounding.
"""

from __future__ import annotations

import pytest
import torch

from nvalchemi_models.models.chi._backends.cute.attention import list_attention as lfa
from nvalchemi_models.models.chi._backends.cute.training import double_backward as db
from nvalchemi_models.models.chi._geometry.lattice_geom import LatticeGeom
from tests.models.chi._list_attn_inputs import system_inputs

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA only")

WRT = ("q", "k", "v", "gq", "gk", "pos", "nbr_disp", "params")
# relative L2 of a leaf's second-order gradient, kernel vs reference (measured on GB300 / H100 / A100: the REL line each case prints)
REL_TOL = {"bf16": 6e-2, "six_term": 2e-3}


def _geom_inputs(mode: str, h: int, hl: int, n_pad: int, m: float):
    dev = torch.device("cuda")
    packs = [[60], [40, 30]] if n_pad == 128 else [[150], [100, 90]]
    x = system_inputs(mode, seed=4, h=h, hl=hl, dh=128, n_pad=n_pad, cap=256, packs=packs)
    x["params"] = torch.tensor([[5.0, 2.0, 2.0, m], [9.0, 2.0, 3.0, m]], dtype=torch.float64)
    f32 = {}
    for n, t in x.items():
        if isinstance(t, torch.Tensor):
            t = t.to(dev)
            f32[n] = t.float() if t.is_floating_point() else t
        else:
            f32[n] = t
    for n in ("q", "k", "v", "gq", "gk", "pos", "nbr_disp", "params"):
        f32[n] = f32[n].detach().requires_grad_(True)
    return f32


def _run(x, precision: str, route: str):
    """Forward, the first-order gradients of <o, a> + <D, b> with ``create_graph`` (the force loss' shape), then the backward of
    <first, cot>: the leaves' second-order gradients."""
    db.enable(route)
    for n in WRT:
        x[n].grad = None
    lat = LatticeGeom(
        pos=x["pos"], cell=x["_cell"], inv=x["_inv"], pbc=x["_pbc"], amask=x["amask"], sid=x["sid"], differentiable=True,
    )  # fmt: skip
    o32, D, _ = lfa.fused_list_attention(
        x["q"], x["k"], x["v"], x["nbr_disp"], x["nbr_dist"], x["nbr_col"], x["gq"], x["gk"], lat, x["params"], x["head_mask"],
        x["scale"], list_cutoff=x["list_cutoff"], dv_cubic_scale=x["dv_cubic_scale"],
        tile_csr=(x["tile_rowptr"], x["tile_cols"]), kernel_precision=precision,
    )  # fmt: skip
    g = torch.Generator(device="cpu").manual_seed(11)
    w1 = torch.randn(o32.shape, generator=g).to(o32.device)
    w2 = torch.randn(D.shape, generator=g).to(D.device)
    wrt = [x[n] for n in WRT]
    firsts = torch.autograd.grad((o32, D), wrt, (w1, w2), create_graph=True, allow_unused=True)
    firsts = [torch.zeros_like(t) if f is None else f for f, t in zip(firsts, wrt, strict=True)]
    cots = [torch.randn(f.shape, generator=g).to(f.device) for f in firsts]
    sum((f * c).sum() for f, c in zip(firsts, cots, strict=True)).backward()
    return {n: (x[n].grad.detach().clone() if x[n].grad is not None else None) for n in WRT}


def _with_lattice(x, mode: str):
    """The fixture's fp64 cell / pbc are not in its dict: rebuild them the way ``system_inputs`` does (one cubic cell per system)."""
    P, N = x["pos"].shape[:2]
    dev = x["pos"].device
    cell = torch.zeros(P, N, 3, 3, device=dev)
    pts = x["pos"].detach()
    side = float(pts.amax() - pts.amin()) + 1.0
    # the system sides are per system: derive from the atom counts as the fixture does
    sid, amask = x["sid"], x["amask"]
    for p in range(P):
        for s in sorted({int(v) for v in sid[p][amask[p] > 0].tolist()}):
            sel = (sid[p] == s) & (amask[p] > 0)
            n = int(sel.sum())
            side = (n / 0.06) ** (1.0 / 3.0) if mode == "crystal" else 100.0
            cell[p, sel] = torch.eye(3, device=dev) * side
    cell[amask == 0] = torch.eye(3, device=dev)
    x["_cell"] = cell
    x["_inv"] = torch.linalg.inv(cell)
    x["_pbc"] = torch.full((P, N, 3), 1.0 if mode == "crystal" else 0.0, device=dev)
    return x


def _rel(a, b):
    return float((a - b).norm() / b.norm().clamp_min(1e-30))


@pytest.fixture(autouse=True)
def _restore():
    floor = lfa.list_floor_min()
    ref = lfa._REFERENCE
    yield
    db.disable()
    lfa.set_list_floor_min(floor)
    lfa._REFERENCE = ref


CASES = [(8, 4), (16, 8), (24, 12)]


@pytest.mark.parametrize("n_pad", [128, 256])
@pytest.mark.parametrize("mode", ["molecule", "crystal"])
@pytest.mark.parametrize("precision", ["six_term", "bf16"])
@pytest.mark.parametrize("h,hl", CASES, ids=[f"H{h}_HL{hl}" for h, hl in CASES])
def test_double_backward_kernel_matches_the_reference(h, hl, precision, mode, n_pad):
    if (
        precision == "six_term"
    ):  # the one documented unsupported shape: the arch gate of the six_term kernel (the route raises ValueError for it)
        gate = db._six_term_hl_reason(torch.cuda.get_device_capability()[0], hl)
        if gate is not None:
            pytest.skip(gate)
    lfa._REFERENCE = False
    lfa.set_list_floor_min(
        -23.0
    )  # bf16 kernel contract at HL < 8: the pair-bias floor must not bind
    x = _with_lattice(_geom_inputs(mode, h, hl, n_pad, m=-23.0), mode)
    got = _run(x, precision, "kernel")  # any refusal or kernel error here FAILS (no catch-all skip)
    want = _run(x, precision, "reference")
    rels = {}
    for n in WRT:
        if got[n] is None or want[n] is None:
            continue
        assert torch.isfinite(got[n]).all(), f"{n}: non-finite kernel output"
        rels[n] = _rel(got[n], want[n])
    sm = "".join(map(str, torch.cuda.get_device_capability()))
    print(
        f"REL sm_{sm} H{h}_HL{hl} {precision} {mode} n_pad={n_pad} "
        + " ".join(f"{n}={r:.2e}" for n, r in rels.items()),
        flush=True,
    )
    assert rels, "no leaf compared"
    bad = {n: r for n, r in rels.items() if r > REL_TOL[precision]}
    assert not bad, (
        f"H{h} HL{hl} {precision} {mode} n_pad={n_pad} (sm_{sm}): kernel vs reference rel L2 over {REL_TOL[precision]:g}: {bad}"
    )
