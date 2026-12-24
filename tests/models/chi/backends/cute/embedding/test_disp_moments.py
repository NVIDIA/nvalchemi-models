# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""The layer-0 cutoff-group moments: a generated kernel ``dm_list_r2`` kernels and their torch references."""

from __future__ import annotations

import pytest
import torch

from nvalchemi_models.models.chi._backends.cute.embedding import displacement_moments as dm

_CUDA = torch.cuda.is_available()
M = 128
LEAVES = ("nbr_disp", "pos", "eparams")


def _supported() -> bool:
    if not _CUDA:
        return False
    from nvalchemi_models.models.chi._kernels._operations import (
        cute_kernels_supported,
        kernel_usable,
    )

    return cute_kernels_supported() and kernel_usable("displacement_moments_forward")


needs_kernels = pytest.mark.skipif(
    not _supported(), reason="the dm_list_r2 kernels need a B300 and the CuTe DSL"
)


def _rel(a: torch.Tensor, b: torch.Tensor) -> float:
    a, b = a.double(), b.double()
    return float((a - b).norm() / b.norm().clamp_min(1e-30))


def _system(mode: str, *, seed: int = 0, packs=None, n_pad: int = 32, cap: int = 96, m: int = M,
            dtype=torch.float64, device="cpu") -> dict:  # fmt: skip
    """Packs of small systems: periodic crystals (group 1 masked, as the v3c periodic datasets) or molecules (both groups
    live), image lists from ``lattice_neighbors_dense`` (6 A), frozen ``m``-centre grids over 0.8 x the caps 6 / 12 A."""
    from nvalchemi_models.models.chi._geometry.lattice_geom import LatticeGeom
    from nvalchemi_models.models.chi._geometry.list_images import (
        lattice_neighbors_dense,
    )

    g = torch.Generator().manual_seed(seed)
    periodic = mode == "crystal"
    packs = packs or [[22], [12, 14]]
    p_ = len(packs)
    pos = torch.zeros(p_, n_pad, 3, dtype=torch.float64)
    cell = torch.zeros(p_, n_pad, 3, 3, dtype=torch.float64)
    amask = torch.zeros(p_, n_pad, dtype=torch.int32)
    sid = torch.full((p_, n_pad), -1, dtype=torch.int32)
    for p, sizes in enumerate(packs):
        a = 0
        for si, n in enumerate(sizes):
            side = (n / 0.06) ** (1.0 / 3.0)
            pts: list[torch.Tensor] = []
            while (
                len(pts) < n
            ):  # no pair closer than 1.2 A (minimum image): well-conditioned derivatives
                c = torch.rand(3, generator=g, dtype=torch.float64) * side
                d = [c - t for t in pts]
                d = [v - torch.round(v / side) * side for v in d] if periodic else d
                if all(float(v.norm()) > 1.2 for v in d):
                    pts.append(c)
            pos[p, a : a + n] = torch.stack(pts)
            cell[p, a : a + n] = torch.eye(3, dtype=torch.float64) * (side if periodic else 100.0)
            amask[p, a : a + n] = 1
            sid[p, a : a + n] = si
            a += n
    cell[amask == 0] = torch.eye(3, dtype=torch.float64)
    inv = torch.linalg.inv(cell)
    pbc = torch.full((p_, n_pad, 3), 1.0 if periodic else 0.0, dtype=torch.float64)
    disp, dist, col, _cnt = lattice_neighbors_dense(
        pos, cell, inv, pbc, amask, sid, capacity=cap, cutoff=6.0
    )
    am = amask.to(torch.float64)
    sp0, sp1 = 0.8 * 6.0 / (m - 1), 0.8 * 12.0 / (m - 1)
    out = {
        "nbr_disp": disp,
        "nbr_dist": dist,
        "nbr_col": col.to(torch.int32),
        "pos": pos,
        "cell": cell,
        "inv": inv,
        "pbc": pbc,
        "amask": amask,
        "sid": sid,
        "centers": torch.stack([torch.linspace(0, 4.8, m), torch.linspace(0, 9.6, m)]).to(
            torch.float64
        ),
        "width": torch.stack([torch.full((m,), 3.0 * sp0), torch.full((m,), 3.0 * sp1)]).to(
            torch.float64
        ),
        "eparams": torch.tensor([[5.0, 2.5, 3.0], [9.0, 2.0, 3.0]], dtype=torch.float64),
        "group_mask": torch.stack([am, am * (0.0 if periodic else 1.0)], dim=-1),
    }
    out = {k: (v.to(dtype) if v.is_floating_point() else v).to(device) for k, v in out.items()}
    out["lattice"] = LatticeGeom(*(out[k] for k in ("pos", "cell", "inv", "pbc", "amask", "sid")))
    return out


def _generic(x: dict, wide=(False, True), on=(True, True)):
    """``dm_groups_moments_reference`` on ``x`` (every row): ``(moment (P, N, 2, M, 3), occ (P, N, 2, M))``."""
    agg, occ = dm.dm_groups_moments_reference(
        x["nbr_disp"], x["nbr_dist"], x["pos"], x["sid"], x["pos"], x["amask"], x["sid"],
        list(x["centers"]), list(x["width"]), list(x["eparams"]), x["group_mask"], 6.0, list(on), list(wide), precision="bf16",
    )  # fmt: skip
    p_, n_ = x["nbr_dist"].shape[:2]
    m = int(x["centers"].shape[1])
    return agg.reshape(p_, n_, 2, m, 3), occ.reshape(p_, n_, 2, m)


def _kernel_reference(x: dict):
    """``dm_list_moments_rows_reference`` per pack."""
    occs, moms = [], []
    for b in range(int(x["nbr_dist"].shape[0])):
        o, mo = dm.dm_list_moments_rows_reference(
            x["nbr_disp"][b], x["nbr_dist"][b], x["pos"][b], x["amask"][b], x["sid"][b], x["centers"], x["width"],
            x["eparams"], x["group_mask"][b], 6.0, slice(None), precision="bf16",
        )  # fmt: skip
        occs.append(o)
        moms.append(mo)
    return torch.stack(moms), torch.stack(occs)


# ---------------------------------------------------------------------------
# 2. the torch references (CPU, fp64)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mode", ["crystal", "molecule"])
def test_generic_reference_is_the_kernel_contract(mode):
    """Group 0 over the list, group 1 over the plain same-sample pairs."""
    x = _system(mode, seed=3)
    mom_g, occ_g = _generic(x)
    mom_k, occ_k = _kernel_reference(x)
    torch.testing.assert_close(occ_g, occ_k, rtol=1e-12, atol=1e-14)
    torch.testing.assert_close(mom_g, mom_k, rtol=1e-12, atol=1e-14)
    group1 = float(occ_g[..., 1, :].abs().max())
    assert group1 > 0 if mode == "molecule" else group1 == 0  # group 1 masked on periodic samples


@pytest.mark.parametrize("seed", [5, 6])
def test_list_group_is_the_image_lattice_sum(seed):
    """A list group (cutoff <= the list radius) sums every periodic image inside it: == the dense image lattice sum of
    ``moments_reference``."""
    from nvalchemi_models.models.chi._geometry.lattice_geom import LatticeGeom
    from nvalchemi_models.models.chi._geometry.moments import lattice_moments_reference

    x = _system("crystal", seed=seed, packs=[[10], [9]], n_pad=16, m=16)
    mom_g, occ_g = _generic(x, on=(True, False))
    for b in range(2):
        lat_b = LatticeGeom(
            *(x[k][b : b + 1] for k in ("pos", "cell", "inv", "pbc", "amask", "sid"))
        )
        mom_r, occ_r = lattice_moments_reference(
            lat_b, x["centers"][0], x["width"][0], x["eparams"][0], precision="bf16"
        )
        live = x["amask"][b].bool()
        torch.testing.assert_close(occ_g[b, live, 0], occ_r[0, live], rtol=1e-9, atol=1e-11)
        torch.testing.assert_close(mom_g[b, live, 0], mom_r[0, live], rtol=1e-9, atol=1e-11)


def test_plain_pair_group_is_the_nonperiodic_lattice_sum():
    """A wide group sums the same-sample pairs at the plain distance: on non-periodic samples == the lattice sum."""
    from nvalchemi_models.models.chi._geometry.moments import lattice_moments_reference

    x = _system("molecule", seed=8, packs=[[11, 9]], n_pad=24, m=16)
    mom_g, occ_g = _generic(x, on=(False, True))
    mom_r, occ_r = lattice_moments_reference(
        x["lattice"], x["centers"][1], x["width"][1], x["eparams"][1], precision="bf16"
    )
    live = x["amask"].bool()
    torch.testing.assert_close(occ_g[..., 1, :][live], occ_r[live], rtol=1e-9, atol=1e-11)
    torch.testing.assert_close(mom_g[..., 1, :, :][live], mom_r[live], rtol=1e-9, atol=1e-11)


def test_rows_subset_matches_the_full_rows():
    """Graph parallelism's owned rows: the reference over a row window == those rows of the full call."""
    x = _system("molecule", seed=4, packs=[[14, 12]], n_pad=32)
    full_mom, full_occ = _generic(x)
    r0, nr = 8, 16
    rows = slice(r0, r0 + nr)
    agg, occ = dm.dm_groups_moments_reference(
        x["nbr_disp"][:, rows], x["nbr_dist"][:, rows], x["pos"][:, rows], x["sid"][:, rows], x["pos"], x["amask"],
        x["sid"], list(x["centers"]), list(x["width"]), list(x["eparams"]), x["group_mask"][:, rows], 6.0,
        [True, True], [False, True], precision="bf16",
    )  # fmt: skip
    torch.testing.assert_close(occ.reshape(1, nr, 2, M), full_occ[:, rows], rtol=1e-12, atol=1e-14)
    torch.testing.assert_close(
        agg.reshape(1, nr, 2, M, 3), full_mom[:, rows], rtol=1e-12, atol=1e-14
    )


def test_generic_reference_gradcheck():
    """The fallback is differentiable in the list, the positions and the envelope parameters (gradient twins). The list
    is perturbed on its LIVE NON-SELF slots only: the self slot (and padding) carry no gradient by contract (the self
    image's displacement is exactly 0 in the model; ``dm_list_moments_rows_reference``), so a finite step there has no
    analytical twin."""
    x = _system("molecule", seed=9, packs=[[5, 4]], n_pad=12, cap=24, m=4)
    dist = x["nbr_dist"]
    idx = ((dist > 0) & (dist < 12.0)).nonzero(as_tuple=True)
    nd = x["nbr_disp"][idx].clone().requires_grad_(True)
    pos = x["pos"].clone().requires_grad_(True)
    ep = x["eparams"].clone().requires_grad_(True)

    def f(nd_live, pos_, ep_):
        nd_ = x["nbr_disp"].index_put(idx, nd_live)
        agg, occ = dm.dm_groups_moments_reference(
            nd_, x["nbr_dist"], pos_, x["sid"], pos_, x["amask"], x["sid"], list(x["centers"]), list(x["width"]),
            list(ep_), x["group_mask"], 6.0, [True, True], [False, True], precision="bf16",
        )  # fmt: skip
        return agg.sum(-1), occ

    assert torch.autograd.gradcheck(f, (nd, pos, ep), atol=1e-6, rtol=1e-4)


# ---------------------------------------------------------------------------
# 3. the kernels (B300)
# ---------------------------------------------------------------------------


def _kernel_apply(x: dict, sid=None, capacity: int = 1024):
    from nvalchemi_models.models.chi._geometry.tiles.csr import build_tile_csr

    gm = (x["group_mask"] * x["amask"].unsqueeze(-1)).float().contiguous()
    rowptr, cols = build_tile_csr(
        x["pos"], x["amask"], x["sid"], (gm[..., 1] > 0).to(torch.int32), 9.0
    )
    return dm._DmListMoments.apply(
        x["nbr_disp"].contiguous(), x["nbr_dist"].contiguous(), x["nbr_col"].contiguous(), x["pos"].contiguous(),
        x["amask"].contiguous(), (x["sid"] if sid is None else sid).contiguous(), x["centers"].contiguous(),
        x["width"].contiguous(), x["eparams"], gm, 6.0, rowptr.contiguous(), cols.contiguous(), capacity,
    )  # fmt: skip


@needs_kernels
@pytest.mark.parametrize("mode", ["crystal", "molecule"])
def test_kernel_forward_and_first_order_match_the_reference(mode):
    x = _system(mode, seed=21, dtype=torch.float32, device="cuda", cap=1024)
    leaves = {k: x[k].clone().requires_grad_(True) for k in LEAVES}
    mom, occ = _kernel_apply({**x, **leaves})
    xr = {
        k: (v.double() if torch.is_tensor(v) and v.is_floating_point() else v) for k, v in x.items()
    }
    ref = {k: xr[k].clone().requires_grad_(True) for k in LEAVES}
    mom_r, occ_r = _kernel_reference({**xr, **ref})
    assert _rel(occ, occ_r) < 1e-4 and _rel(mom, mom_r) < 1e-4, (_rel(occ, occ_r), _rel(mom, mom_r))
    gen = torch.Generator(device="cuda").manual_seed(2)
    w_m = torch.randn(mom.shape, generator=gen, device="cuda")
    w_o = torch.randn(occ.shape, generator=gen, device="cuda")
    g_k = torch.autograd.grad((mom * w_m).sum() + (occ * w_o).sum(), [leaves[k] for k in LEAVES])
    # allow_unused: on crystals group 1 is masked on every row, so the oracle never reads ``pos`` or the group-1
    # envelope (identically zero, no gradient); the kernel must then return exact zeros there
    g_r = torch.autograd.grad(
        (mom_r * w_m.double()).sum() + (occ_r * w_o.double()).sum(),
        [ref[k] for k in LEAVES],
        allow_unused=True,
    )
    g_r = [torch.zeros_like(ref[k]) if g is None else g for k, g in zip(LEAVES, g_r, strict=True)]
    for name, a, b in zip(LEAVES, g_k, g_r, strict=True):
        if float(b.abs().max()) == 0:
            assert float(a.abs().max()) == 0, name
            continue
        assert _rel(a, b) < 1e-3, (name, _rel(a, b))


# the smooth_2150000 export's [clamped cutoff, alpha, beta] per group (the embedding's group envelopes)
TRAINED_EPARAMS = [
    [3.59885573387146, 3.0, 7.858526229858398],
    [4.1368536949157715, 3.0002145767211914, 7.740793704986572],
]


@needs_kernels
@pytest.mark.exact_capability(10, 3)
@pytest.mark.parametrize("eparams", ["synthetic", "trained"])
@pytest.mark.parametrize("mode", ["crystal", "molecule"])
def test_kernel_envelope_gradient_matches_fp64_per_entry(mode, eparams):
    """The REAL dm_bwd kernel's ``deparams`` (per group [cutoff, alpha, beta], fp32 atomics) vs fp64 autograd of the
    reference, ENTRY BY ENTRY: the tensor-level check above (rel 1e-3 over all six) lets one cutoff entry drift by
    ~1e-3 unseen. Measured: every entry within 5.3e-6 of fp64, bitwise run to run at these sizes; a 1e-3 error injected on
    the kernel's cutoff column reads 1.0e-3. Bound 5e-5 (~10x the measured max, 20x below that fault). Zero reference
    entries (crystals: group 1 masked) must be exact zeros."""
    x = _system(mode, seed=21, dtype=torch.float32, device="cuda", cap=1024)
    if eparams == "trained":
        x["eparams"] = torch.tensor(TRAINED_EPARAMS, dtype=torch.float32, device="cuda")
    ep = x["eparams"].clone().requires_grad_(True)
    mom, occ = _kernel_apply({**x, "eparams": ep})
    gen = torch.Generator(device="cuda").manual_seed(21)
    w_m = torch.randn(mom.shape, generator=gen, device="cuda")
    w_o = torch.randn(occ.shape, generator=gen, device="cuda")
    (g_k,) = torch.autograd.grad((mom * w_m).sum() + (occ * w_o).sum(), [ep])
    xr = {
        k: (v.double() if torch.is_tensor(v) and v.is_floating_point() else v) for k, v in x.items()
    }
    ep_r = xr["eparams"].clone().requires_grad_(True)
    mom_r, occ_r = _kernel_reference({**xr, "eparams": ep_r})
    (g_r,) = torch.autograd.grad(
        (mom_r * w_m.double()).sum() + (occ_r * w_o.double()).sum(), [ep_r], allow_unused=True
    )
    g_r = torch.zeros_like(ep_r) if g_r is None else g_r.detach()
    g_k = g_k.double()
    print(f"deparams kernel {g_k.tolist()} vs fp64 {g_r.tolist()}")
    for gi in range(2):
        for j, name in enumerate(("cutoff", "alpha", "beta")):
            a, b = float(g_k[gi, j]), float(g_r[gi, j])
            if b == 0.0:
                assert a == 0.0, (gi, name, a)
            else:
                assert abs(a - b) / abs(b) < 5e-5, (gi, name, a, b, abs(a - b) / abs(b))


@needs_kernels
def test_kernels_are_invariant_to_global_sample_ids():
    """``pack_batch`` emits batch-global sample ids (above N): the kernels use ids only for same-sample tests."""
    x = _system("molecule", seed=31, dtype=torch.float32, device="cuda", cap=1024)
    shift = (torch.arange(x["sid"].shape[0], device="cuda", dtype=torch.int32) * 1000 + 37)[:, None]
    gsid = torch.where(x["sid"] >= 0, x["sid"] + shift, x["sid"])
    assert int(gsid.max()) > x["pos"].shape[1]
    with torch.no_grad():
        m0, o0 = _kernel_apply(x)
        m1, o1 = _kernel_apply(x, sid=gsid)
    assert _rel(m1, m0) < 1e-6 and _rel(o1, o0) < 1e-6


@needs_kernels
@pytest.mark.parametrize("mode", ["crystal", "molecule"])
def test_kernels_at_configured_capacity_match_the_1024_padded_call(mode):
    """``model.list_attn_capacity = 768``: the moment kernels take the C = 768 list as is (forward, first-order backward,
    double backward) and agree with the same list padded to 1024 per call (what every call did before)."""
    x = _system(mode, seed=41, dtype=torch.float32, device="cuda", cap=768)
    assert int(x["nbr_dist"].shape[2]) == 768
    outs = {}
    for cap in (768, 1024):
        leaves = {k: x[k].clone().requires_grad_(True) for k in LEAVES}
        mom, occ = _kernel_apply({**x, **leaves}, capacity=cap)
        outs[cap] = (mom, occ, leaves)
    res = {}
    for cap, (mom, occ, leaves) in outs.items():
        g = torch.Generator(device="cuda").manual_seed(7)
        w_m = torch.randn(mom.shape, generator=g, device="cuda")
        w_o = torch.randn(occ.shape, generator=g, device="cuda")
        g1 = torch.autograd.grad(
            (mom * w_m).sum() + (occ * w_o).sum(),
            [leaves[k] for k in LEAVES],
            create_graph=True,
            allow_unused=True,
        )
        g1 = [
            torch.zeros_like(leaves[k]) if t is None else t for k, t in zip(LEAVES, g1, strict=True)
        ]
        # a scalar of the first-order gradients, differentiated again (the force loss's double backward)
        h = sum((t * torch.randn(t.shape, generator=g, device="cuda")).sum() for t in g1[:2])
        g2 = torch.autograd.grad(h, [leaves["nbr_disp"], leaves["pos"]], allow_unused=True)
        g2 = [
            torch.zeros_like(leaves[k]) if t is None else t
            for k, t in zip(("nbr_disp", "pos"), g2, strict=True)
        ]
        res[cap] = (mom, occ, g1, g2)
    a, b = res[768], res[1024]
    assert _rel(a[0], b[0]) < 1e-6 and _rel(a[1], b[1]) < 1e-6
    for ta, tb in zip(a[2] + a[3], b[2] + b[3], strict=True):
        assert float(tb.abs().max()) == 0 and float(ta.abs().max()) == 0 or _rel(ta, tb) < 1e-5
