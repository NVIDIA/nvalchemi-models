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
"""ONE list distance in every ``list_images`` route: ``nbr_dist = 0 if d2 <= 1e-12 else sqrt.approx.ftz(d2)`` with the pinned ``d2 = (r0 r0 + r2 r2) + r1 r1`` of the slot's own displacement."""

from __future__ import annotations

import re

import pytest
import torch

from nvalchemi_models.models.chi._kernels._layout import KERNELS_ROOT

BUNDLE = KERNELS_ROOT / "common/list_images"
ROUTES = ("large_rows.py", "small_rows.py")
EPS = 1.0e-12
CUT = 6.0


def test_every_route_forms_its_distance_through_the_one_formula():
    for name in ROUTES:
        src = (BUNDLE / name).read_text()
        # the approximate roots allowed: the one list distance (_list_dist) and the cell-grid binning norm (_norm_bin)
        body = re.sub(
            r"def (_norm_bin|_list_dist)\(.*?\n(?=@cute\.jit|def )", "", src, flags=re.DOTALL
        )
        bad = [
            ln.strip() for ln in body.splitlines() if re.search(r"\b(r?sqrt)\([^)]*approx=True", ln)
        ]
        assert not bad, f"{name}: approximate root outside _list_dist / _norm_bin: {bad}"
    src = (BUNDLE / "large_rows.py").read_text()
    fn = re.search(r"def _list_dist\(.*?\n(?=@cute\.jit|def )", src, flags=re.DOTALL)
    assert fn, "large_rows._list_dist is gone"
    assert re.search(r"cute\.math\.sqrt\(dcl, approx=True, ftz=True\)", fn.group(0)), (
        "the one formula is sqrt.approx.ftz"
    )


def _native():
    if not torch.cuda.is_available():
        return False
    from nvalchemi_models.models.chi._kernels._operations import kernel_usable

    return kernel_usable("list_images")


def _pack(n_pad: int, mode: str, seed: int, dev):
    from tests.models.chi import _systems as systems

    live = int(0.9 * n_pad)
    args = systems.builder_args(
        n_atoms=live, mode=mode, seed=seed, structure="fcc" if mode == "crystal" else "lattice",
        elements="13,14,26,29" if mode == "crystal" else "1,6,7,8",
    )  # fmt: skip
    s = systems.make_system(args, dev)
    m = s.positions.shape[0]
    pos = torch.cat([s.positions.float(), torch.zeros(n_pad - m, 3, device=dev)])
    sid = torch.cat(
        [
            torch.zeros(m, dtype=torch.int32, device=dev),
            torch.full((n_pad - m,), -1, dtype=torch.int32, device=dev),
        ]
    )
    live_m = (sid >= 0)[:, None]
    cell = torch.where(
        live_m[..., None], s.cell.reshape(1, 3, 3).float(), torch.eye(3, device=dev)
    ).contiguous()
    pbc = torch.where(live_m, s.pbc.reshape(1, 3).float(), torch.zeros(3, device=dev)).contiguous()
    inv = torch.linalg.inv(cell.double()).float().contiguous()
    return (
        pos.contiguous(),
        cell,
        inv,
        pbc,
        (sid >= 0).to(torch.int32).contiguous(),
        sid.contiguous(),
    )


def _build(fn, x, cap: int):
    n = x[0].shape[0]
    dev = x[0].device
    disp = torch.full((n, cap, 3), float("nan"), device=dev)
    dist = torch.full((n, cap), float("nan"), device=dev)
    col = torch.full((n, cap), -7, dtype=torch.int32, device=dev)
    cnt = torch.full((n,), -7, dtype=torch.int32, device=dev)
    fn(*x, CUT, cap, 0, n, disp, dist, col, cnt)
    torch.cuda.synchronize()
    return disp, dist, col, cnt


def _sqrt_rn_of_own_disp(disp, dist, cnt):
    j = torch.arange(dist.shape[1], device=dist.device)[None, :]
    live = j < cnt.clamp(min=0)[:, None]
    r0, r1, r2 = disp[..., 0], disp[..., 1], disp[..., 2]
    d2 = (r0 * r0 + r2 * r2) + r1 * r1  # the pinned order; separate torch ops, no contraction
    want = torch.where(d2 <= EPS, torch.zeros_like(d2), d2.clamp_min(EPS).sqrt())
    return live, want


@pytest.mark.skipif(
    not _native(), reason="the native list_images builder does not load on this device"
)
@pytest.mark.parametrize("mode", ["molecule", "crystal"])
@pytest.mark.parametrize("n", [256, 352, 4096])
def test_every_route_and_capacity_writes_the_same_distance_within_2_ulp_of_sqrt_rn(n, mode):
    from nvalchemi_models.models.chi._backends.cute.planning.kernel_table import registry_module

    dev = torch.device("cuda", torch.cuda.current_device())
    mod = registry_module("list_images", dev)
    sib = getattr(mod, "_chi_bundle_siblings", {})
    x = _pack(n, mode, 0, dev)
    runs = {}
    for cap in (128, 256, 1024):
        runs[("dispatch", cap)] = (*_build(mod.run, x, cap), str(mod.LAST_ROUTE))
        # large_rows called directly: the route the dispatcher does not pick at n <= 350 (small_rows serves those);
        # (nbl_dispatch / square_direct / the bitmap path deleted) it serves every other call at every capacity, Ampere included
        if n <= 2048 and "large_rows" in sib:
            runs[("large_rows", cap)] = (*_build(sib["large_rows"].run, x, cap), "large_rows")
    amask = x[4].bool()
    j = torch.arange(1024, device=dev)[None, :]
    base = None
    for key, (disp, dist, col, cnt, route) in runs.items():
        live, want = _sqrt_rn_of_own_disp(disp, dist, cnt)
        live = live & amask[:, None]
        # both non-negative fp32: the ulp distance is the difference of the int32 bit patterns; the self image exactly 0
        ulp = (
            dist.contiguous().view(torch.int32).long() - want.contiguous().view(torch.int32).long()
        ).abs()
        bad = ((ulp > 2) | ((want == 0) & (dist != 0))) & live
        assert not bool(bad.any()), (key, route, int(bad.sum()), int(ulp[bad].max()))
        # the slots [0, min(cnt, 128)) of every live row: held by every capacity, the contract order fixes them
        pre = (j[:, :128] < cnt.clamp(min=0, max=128)[:, None]) & amask[:, None]
        got = (cnt, torch.where(pre[..., None], disp[:, :128], 0.0), torch.where(pre, dist[:, :128], 0.0),
               torch.where(pre, col[:, :128], -1))  # fmt: skip
        if base is None:
            base = (key, route, got)
            continue
        for a, b, what in zip(base[2], got, ("cnt", "disp", "dist", "col")):
            assert torch.equal(a, b), (what, base[:2], (key, route))
    routes = {r[-1] for r in runs.values()}
    # two routes where two exist (small_rows vs large_rows at n <= 350); above, one route at three capacities
    assert routes == ({"small_rows", "large_rows"} if n <= 350 else {"large_rows"}), routes
