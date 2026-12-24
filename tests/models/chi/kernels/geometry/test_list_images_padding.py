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

"""``list_images`` padding at big packs and a mid capacity (GPU; skips without the native kernels)."""

from __future__ import annotations

import numpy as np
import pytest
import torch

ROWS = 131072  # a single pack of 32^3 fcc cells: the shape of the original fault
DEAD = 4096  # trailing padding rows (sid = -1): count 0, i.e. C padding slots each (a "sparse row")
CUTOFF = 6.0


def _native() -> bool:
    if not torch.cuda.is_available():
        return False
    from nvalchemi_models.models.chi._backends.cute.planning.kernel_table import Internal, native_ok

    return native_ok(Internal.GEOM_PREP, torch.device("cuda"))


pytestmark = pytest.mark.skipif(
    not _native(), reason="needs the native list_images kernels (sm_103a)"
)


def _inputs():
    from nvalchemi_models.models.chi._backends.cute.planning.kernel_table import file_module

    a, k = 3.61, 32
    rng = np.random.default_rng(0)
    basis = np.array([[0, 0, 0], [0, 0.5, 0.5], [0.5, 0, 0.5], [0.5, 0.5, 0]])
    cells = np.stack(np.meshgrid(*[np.arange(k)] * 3, indexing="ij"), -1).reshape(-1, 3)
    pos = ((cells[:, None, :] + basis[None]) * a).reshape(-1, 3) + 0.05 * rng.standard_normal(
        (ROWS, 3)
    )
    dev, f32, i32 = "cuda", torch.float32, torch.int32
    pos_t = torch.as_tensor(pos.astype(np.float32), device=dev)
    cell = torch.as_tensor((np.eye(3) * a * k).astype(np.float32), device=dev)
    sid = torch.zeros(ROWS, dtype=i32, device=dev)
    sid[-DEAD:] = -1
    am = (sid >= 0).to(i32)
    cell_pa, inv_pa, pbc_pa = (torch.empty((ROWS, w), dtype=f32, device=dev) for w in (9, 9, 3))
    pbc = torch.ones((1, 3), dtype=torch.bool, device=dev)
    file_module("cell_geometry/cell_geometry.py").run(
        cell.reshape(1, 9).contiguous(), pbc.view(torch.uint8), sid.to(torch.int64),
        torch.empty((1, 9), dtype=f32, device=dev), torch.empty((1, 3), dtype=torch.bool, device=dev).view(torch.uint8),
        cell_pa, inv_pa, pbc_pa,
    )  # fmt: skip
    return pos_t, cell_pa.view(ROWS, 3, 3), inv_pa.view(ROWS, 3, 3), pbc_pa, am, sid


def _build(inp, cap):
    from nvalchemi_models.models.chi._backends.cute.planning.kernel_table import registry_module

    pos, cell, inv, pbc, am, sid = inp
    dev = pos.device
    nd = torch.full(
        (ROWS, cap, 3), 7.0, dtype=torch.float32, device=dev
    )  # poisoned: unwritten slots stay visible
    ndist = torch.full((ROWS, cap), 7.0, dtype=torch.float32, device=dev)
    ncol = torch.full((ROWS, cap), 7, dtype=torch.int32, device=dev)
    cnt = torch.full((ROWS,), -1, dtype=torch.int32, device=dev)
    registry_module("list_images", dev).run(
        pos, cell, inv, pbc, am, sid, CUTOFF, cap, 0, ROWS, nd, ndist, ncol, cnt
    )
    torch.cuda.synchronize()
    return nd, ndist, ncol, cnt


@pytest.mark.parametrize("cap", [224, 288, 384])
def test_bulk_padding_of_sparse_rows_is_exact_at_big_packs_and_matches_the_long_range_list(cap):
    inp = _inputs()
    nd, ndist, ncol, cnt = _build(inp, cap)
    assert int(cnt[-DEAD:].abs().max()) == 0 and int(cnt[:-DEAD].min()) > 0
    dead = torch.arange(cap, device=nd.device)[None, :] >= cnt.clamp(max=cap)[:, None]
    assert (
        bool((ndist[dead] == 2 * CUTOFF).all())
        and bool((ncol[dead] == 0).all())
        and bool((nd[dead] == 0).all())
    )
    ref = _build(inp, 1024)  # C >= 512: another kernel family
    assert torch.equal(cnt, ref[3])
    live = ~dead
    assert torch.equal(ncol[live], ref[2][:, :cap][live]) and torch.equal(
        nd[live], ref[0][:, :cap][live]
    )
