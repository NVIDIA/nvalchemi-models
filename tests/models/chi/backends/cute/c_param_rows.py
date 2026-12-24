# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Row builder of the list-capacity C parametrisation checks: fp64 packs of mixed crystal / molecule samples (production composition: per-atom dense-head liveness, raw sample ids, empty packs), image lists at ANY capacity ``C`` from the torch builder (``lattice_neighbors_dense``, so the same content at every C), tile CSR, random operands."""

from __future__ import annotations

import numpy as np
import torch

from nvalchemi_models.models.chi._geometry.list_images import (
    lattice_neighbors_dense,
)
from nvalchemi_models.models.chi._geometry.tiles.csr import build_tile_csr, rect_tile_csr
from nvalchemi_models.models.chi._layers.attention import cutoff as cutoff_mode
from nvalchemi_models.models.chi._layers.attention import list_attention as ref_mod

# The production list-group envelope / floor parameters [cutoff c0, alpha, beta, m] (the in-model values of the live run).
PRODUCTION_LIST_PARAMS = (5.4167, 6.778, 3.0002, -23.0)  # c0 = list cutoff - 0.5833 (cap 8: 7.4167)
# The pair-bias floor b = log max(sum_L w_L, e^m) has a kink: a pair whose sum sits within FLOOR_EPS (in log) of e^m lands on the
# other side of it in the fp32 kernel than in the fp64 oracle (the g2_nbr_disp / g2_params excess of the m = -6 test rows; production
# m = -23 has no pairs there). One constant for the mask builder and the comparison: rows that keep m = -6 are gated after removing
# every pair (with all its images) whose floor margin is below FLOOR_EPS.
FLOOR_EPS = 1e-6


def _sizes(rng: np.random.Generator, budget: int) -> list[int]:
    """Sample sizes of one pack from the production histogram (lognormal: median 20, p90 ~140, clipped to [2, 296])."""
    out, left = [], budget
    while left >= 2:
        n = int(np.clip(rng.lognormal(np.log(20.0), 1.1), 2, min(296, left)))
        out.append(n)
        left -= n
        if left < 4 or len(out) >= 46:
            break
    return out


def _place(rng: np.random.Generator, n: int, periodic: bool, density: float = 0.06):
    side = (n / density) ** (1.0 / 3.0)
    pts: list[np.ndarray] = []
    tries = 0
    while len(pts) < n:
        c = rng.random(3) * side
        ok = True
        if pts:
            d = np.asarray(pts) - c
            if periodic:
                d = d - np.round(d / side) * side
            ok = bool((np.sqrt((d * d).sum(-1)) > 1.2).all())
        tries += 1
        if ok:
            pts.append(c)
        elif tries > 200 * n:
            side *= 1.05  # too dense for the rejection rule: loosen
            tries = 0
            pts = []
    return np.asarray(pts), side


def _params(cutoff: float, production_params: bool = False) -> torch.Tensor:
    """The envelope params of the checks; ``CHI_CP_PARAMS="c0,a,b,m"`` replaces the list group's row (production values)."""
    import os

    if (
        production_params
    ):  # the production list group (c0 = cutoff - 0.5833: 5.4167 at cap 6), m = -23 on both groups
        p = torch.tensor(
            [[cutoff - 0.5833, *PRODUCTION_LIST_PARAMS[1:]], [cutoff + 3.0, 2.0, 3.0, -23.0]],
            dtype=torch.float64,
        )
    else:
        p = torch.tensor(
            [[cutoff - 1.0, 2.0, 2.0, -6.0], [cutoff + 3.0, 2.0, 3.0, -6.0]], dtype=torch.float64
        )
    env = os.environ.get("CHI_CP_PARAMS", "")
    if env:
        p[0] = torch.tensor([float(x) for x in env.split(",")], dtype=torch.float64)
    return p


def make_case(
    *,
    packs,
    n_pad: int,
    C: int,
    hl: int = 12,
    cutoff: float = 6.0,
    qk_std: float = 1.0,
    seed: int = 0,
    raw_sids: dict | None = None,
    rows: tuple[int, int] | None = None,
    device: str = "cuda",
    production_params: bool = False,
    density: float = 0.06,
) -> dict:
    """``packs``: per pack a list of ``(n_atoms, periodic)`` samples (empty list = empty pack) or ``("real", budget)``.
    ``C``: the image-list capacity. Returns the ``_ListFusedAttentionR9.apply`` argument dict (fp64, no grads set)."""
    rng = np.random.default_rng(seed)
    g = torch.Generator().manual_seed(seed + 1000)
    h = 2 * hl
    P = len(packs)
    pos = torch.zeros(P, n_pad, 3, dtype=torch.float64)
    cell = torch.zeros(P, n_pad, 3, 3, dtype=torch.float64)
    amask = torch.zeros(P, n_pad, dtype=torch.int32)
    sid = torch.full((P, n_pad), -1, dtype=torch.int32)
    pbc = torch.zeros(P, n_pad, 3, dtype=torch.float64)
    mol = torch.zeros(P, n_pad, dtype=torch.bool)
    for p, spec in enumerate(packs):
        if isinstance(spec, tuple) and spec and spec[0] == "real":
            samples = [(n, bool(rng.random() < 0.57)) for n in _sizes(rng, int(spec[1]))]
        else:
            samples = list(spec)
        a = 0
        for si, (n, periodic) in enumerate(samples):
            pts, side = _place(rng, n, periodic, density)
            pos[p, a : a + n] = torch.from_numpy(pts)
            cell[p, a : a + n] = torch.eye(3, dtype=torch.float64) * (side if periodic else 100.0)
            amask[p, a : a + n] = 1
            sid[p, a : a + n] = si
            pbc[p, a : a + n] = 1.0 if periodic else 0.0
            mol[p, a : a + n] = not periodic
            a += n
    if raw_sids:
        s2 = sid.clone()
        for (p, s), lab in raw_sids.items():
            s2[p][sid[p] == s] = lab
        sid = s2
    cell[amask == 0] = torch.eye(3, dtype=torch.float64)
    inv = torch.linalg.inv(cell)
    dev = torch.device(device)
    disp, dist, col, cnt = lattice_neighbors_dense(
        pos.to(dev),
        cell.to(dev),
        inv.to(dev),
        pbc.to(dev),
        amask.to(dev),
        sid.to(dev),
        capacity=C,
        cutoff=cutoff,
    )
    disp, dist, col, cnt = disp.cpu(), dist.cpu(), col.cpu(), cnt.cpu()
    assert int(cnt.max()) <= C, f"live images {int(cnt.max())} exceed the capacity {C}"
    hm = amask.unsqueeze(-1).expand(P, n_pad, h).to(torch.float32).clone()
    hm[:, :, hl:] = (
        mol.unsqueeze(-1).to(torch.float32) * hm[:, :, hl:]
    )  # dense heads live on molecule atoms only
    trp, tcs = build_tile_csr(
        pos.float(), amask, sid, (hm[:, :, hl:].sum(-1) > 0).to(torch.int32), 12.0
    )

    def r(*s, std=1.0):
        return torch.randn(*s, generator=g, dtype=torch.float64) * std

    x = {
        "q": r(P, h, n_pad, 128, std=qk_std),
        "k": r(P, h, n_pad, 128, std=qk_std),
        "v": r(P, h, n_pad, 128),
        "nbr_disp": disp,
        "nbr_dist": dist,
        "nbr_col": col,
        "gq": r(P, n_pad, hl, 64, std=0.3),
        "gk": r(P, n_pad, hl, 64, std=0.3),
        "pos": pos.clone(),
        "amask": amask,
        "sid": sid,
        "params": _params(cutoff, production_params),
        "head_mask": hm,
        "scale": 128**-0.5,
        "list_cutoff": float(cutoff),
        "dv_cubic_scale": 1.0 / 36.0,
        "tile_rowptr": trp,
        "tile_cols": tcs,
        "row0": 0,
    }
    if rows is not None:
        r0, nr = rows
        y = dict(x)
        y["q"] = x["q"][:, :, r0 : r0 + nr]
        for n in ("nbr_disp", "nbr_dist", "nbr_col", "gq", "head_mask"):
            y[n] = x[n][:, r0 : r0 + nr]
        y["tile_rowptr"], y["tile_cols"] = rect_tile_csr(x["tile_rowptr"], x["tile_cols"], r0, nr)
        y["row0"] = r0
        x = y
    return x


ROWS = {
    # the production composition: P packs x N = 350 atoms, 43 % molecules (dense heads live), raw FFD-order ids
    "real_p58_n350": {
        "packs": [("real", 350)] * 58,
        "n_pad": 350,
        "seed": 11,
        "production_params": True,
    },
    "real_p8_n350_trained": {
        "packs": [("real", 350)] * 8,
        "n_pad": 350,
        "seed": 12,
        "qk_std": 0.52,
        "production_params": True,
    },
    "real_p8_n350_cap8": {
        "packs": [("real", 350)] * 8,
        "n_pad": 350,
        "seed": 13,
        "cutoff": 8.0,
        "production_params": True,
    },
    "mol_dense_wide_rect": {
        "packs": [[(700, False), (200, False)]],
        "n_pad": 1024,
        "seed": 14,
        "rows": (256, 128),
        "production_params": True,
    },
    "crystal_p2_unit": {
        "packs": [[(60, True)], [(30, True), (40, True)]],
        "n_pad": 128,
        "seed": 15,
    },
    "mol_p1_rawsid": {
        "packs": [[(90, False), (70, False)]],
        "n_pad": 256,
        "seed": 16,
        "raw_sids": {(0, 0): 1734, (0, 1): 12},
    },
    "mixed_p3_empty_rawsid": {
        "packs": [[(60, False)], [], [(30, True), (20, False)]],
        "n_pad": 128,
        "seed": 17,
        "raw_sids": {(0, 0): 4095, (2, 0): 900, (2, 1): 7},
    },
    "mol_rect_rows128": {"packs": [[(200, False)]], "n_pad": 256, "seed": 18, "rows": (128, 128)},
    "crystal_p4_n1000_trained": {
        "packs": [[(500, True), (400, True)]] * 4,
        "n_pad": 1000,
        "seed": 19,
        "qk_std": 0.52,
        "production_params": True,
    },
    # high-occupancy single-sample crystals (near-capacity lists: ~92 / ~400 live images per row at 6 A), P = 8 x N = 350
    "cry_p8_n350_live92": {
        "packs": [[(350, True)]] * 8,
        "n_pad": 350,
        "seed": 31,
        "density": 0.1,
        "production_params": True,
    },
    "cry_p8_n350_live400": {
        "packs": [[(350, True)]] * 8,
        "n_pad": 350,
        "seed": 32,
        "density": 0.45,
        "production_params": True,
    },
    "hl4_mixed": {"packs": [("real", 200)] * 4, "n_pad": 200, "seed": 20, "hl": 4},
    "hl8_mixed": {
        "packs": [("real", 200)] * 4,
        "n_pad": 200,
        "seed": 21,
        "hl": 8,
        "production_params": True,
    },
    "hl16_mixed": {
        "packs": [("real", 200)] * 4,
        "n_pad": 200,
        "seed": 22,
        "hl": 16,
        "production_params": True,
    },
    # the small / mid students (H8 = 4 + 4) and the large (HL8) at the production pack composition, production params (m = -23)
    "hl4_real_p8_n350_prod": {
        "packs": [("real", 350)] * 8,
        "n_pad": 350,
        "seed": 23,
        "hl": 4,
        "production_params": True,
    },
    "hl8_real_p8_n350_prod": {
        "packs": [("real", 350)] * 8,
        "n_pad": 350,
        "seed": 24,
        "hl": 8,
        "production_params": True,
    },
    # a pair-bias floor that BINDS (synthetic params, m = -6) at HL4 on the real mixed composition: the double backward is served by
    # the torch reference there (the double-backward kernel is inaccurate under a binding floor: ``training.double_backward._floor_net``)
    "hl4_floor_mixed": {"packs": [("real", 200)] * 4, "n_pad": 200, "seed": 25, "hl": 4},
}


def live_max(x: dict) -> int:
    """The densest row's live image count of a case (``dist < 2 list_cutoff``)."""
    return int((x["nbr_dist"] < 2.0 * x["list_cutoff"]).sum(-1).max())


def floor_margin(x: dict) -> torch.Tensor:
    """``(P, R, C)`` fp64: the image's pair (row, column) distance from the pair-bias floor kink, ``min`` over the list heads of
    ``|log(sum_L w_L / e^m)|`` (0 = exactly on it; +inf for images outside the window). The reference's own formulas
    (``list_attention_reference._list_rows``) in fp64, the soft gate clamp."""
    P, R, C = x["nbr_dist"].shape
    N = int(x["gk"].shape[1])
    c0, a0, b0, m = (float(v) for v in x["params"][0])
    delta = cutoff_mode.attn_cutoff_delta()
    HL = int(x["gq"].shape[2])
    out = torch.full((P, R, C), float("inf"), dtype=torch.float64)
    far = 2.0 * float(x["list_cutoff"])
    for p in range(P):
        disp, dist, col = (
            x["nbr_disp"][p].cuda(),
            x["nbr_dist"][p].cuda(),
            x["nbr_col"][p].cuda().long(),
        )
        live = dist < far
        ls = live & (dist > 0)
        d = torch.where(
            ls,
            torch.linalg.vector_norm(
                torch.where(ls.unsqueeze(-1), disp, torch.ones_like(disp)), dim=-1
            ),
            dist,
        )
        env = ref_mod._envelope(d, c0, a0, b0)
        inwin = live & (env > 0)
        phi = ref_mod._gate_basis(d, disp, float(x["list_cutoff"]), ls)
        gq, gk = x["gq"][p].cuda(), x["gk"][p].cuda()
        sat = ref_mod._gate_sat(torch.einsum("ihb,ilhb,ilb->ilh", gq, gk[col.clamp(0, N - 1)], phi))
        t = cutoff_mode.taper(d, c0, delta)
        w = torch.where(
            inwin.unsqueeze(-1),
            torch.exp(m * (1 - env).unsqueeze(-1) + t.unsqueeze(-1) * sat),
            torch.zeros_like(sat),
        )
        cidx = torch.where(inwin, col.clamp(0, N - 1), torch.zeros_like(col))
        den = w.new_zeros((R, N, HL)).scatter_add(1, cidx.unsqueeze(-1).expand(R, C, HL), w)
        lg = torch.log(den.gather(1, cidx.unsqueeze(-1).expand(R, C, HL)).clamp_min(1e-300)) - m
        out[p] = torch.where(inwin, lg.abs().amin(-1), torch.full_like(d, float("inf"))).cpu()
    return out


def floor_exclude(x: dict, eps: float = FLOOR_EPS) -> tuple[dict, int]:
    """``x`` without the pairs (all their images) whose floor margin is below ``eps``: dead slots (dist = far, disp 0, col 0),
    live slots compacted to the front. Returns ``(x', number of images removed)``; the kernel and the fp64 oracle both run x'."""
    mask = floor_margin(x) < eps
    if not bool(mask.any()):
        return x, 0
    far = 2.0 * float(x["list_cutoff"])
    y = dict(x)
    dist, disp, col = x["nbr_dist"].clone(), x["nbr_disp"].clone(), x["nbr_col"].clone()
    dist[mask], disp[mask], col[mask] = far, 0.0, 0
    idx = torch.argsort((dist >= far).to(torch.int8), dim=-1, stable=True)
    y["nbr_dist"] = dist.gather(2, idx)
    y["nbr_disp"] = disp.gather(2, idx.unsqueeze(-1).expand(-1, -1, -1, 3))
    y["nbr_col"] = col.gather(2, idx)
    return y, int(mask.sum())


def dense_cutoff_nudge(
    x: dict, eps: float = 1e-5, delta: float = 0.5, step: float = 1e-4, max_steps: int = 400
) -> tuple[dict, list[float]]:
    """The DENSE groups' twin of the list-image knee exclusion (``c_param_knee``): the taper's second derivative jumps at the ramp ends ``c - delta`` and ``c`` of every dense group
    (``params[g, 0]``, g >= 1), and a dense PAIR within fp32 geometry resolution of an end lands on opposite sides of the jump in the fp32 kernel and the fp64 oracle (known27: hl4_floor_mixed
    seed 37, a pair at d = 8.50000063 vs the ramp end 8.5 -> g2_params[1, 0] off by 0.165). Every dense cutoff is moved by the smallest multiple of ``step`` (alternating sides) that leaves
    every pair distance at least ``eps`` (~10 fp32 ulp at 9 A; the production-size rows hold ~5e4 pairs per A, so a wider band cannot be cleared) from both ends. The kernel and the oracle both run x' (it is a different, equally valid case, not a tolerance). Returns ``(x', shifts)``."""
    params = x["params"]
    if params.shape[0] < 2:
        return x, []
    pos = x["pos"].double()
    d = torch.cdist(pos, pos).flatten()
    d = d[d > 0]
    d = d.sort().values

    def clear(c: float, e: float) -> bool:  # no pair distance within e of either ramp end
        for edge in (c - delta, c):
            lo, hi = torch.searchsorted(
                d, torch.tensor([edge - e, edge + e], dtype=d.dtype, device=d.device)
            ).tolist()
            if hi > lo:
                return False
        return True

    y, new, shifts = dict(x), params.clone(), []
    for g in range(1, params.shape[0]):
        c0, moved = float(params[g, 0]), None
        for e in (
            eps,
            eps / 3,
            eps / 10,
        ):  # the production-size rows hold ~5e4 pairs per A: fall back to a narrower band (>= 1 fp32 ulp at 9 A) before giving up
            for k in range(max_steps + 1):
                for sgn in (1, -1) if k else (1,):
                    if clear(c0 + sgn * k * step, e):
                        moved = c0 + sgn * k * step
                        break
                if moved is not None:
                    break
            if moved is not None:
                break
        if (
            moved is None
        ):  # no clear window: the case runs unshifted, as before this helper existed (such a row passed its bars at the fp32 geometry noise)
            moved = c0
        new[g, 0] = moved
        shifts.append(moved - c0)
    y["params"] = new
    return y, shifts
