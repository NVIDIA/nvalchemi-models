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

"""The eager / first-call periodic geometry of the square layout on the captured native body's glue."""

from __future__ import annotations

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode


def _cuda():
    if not torch.cuda.is_available():
        pytest.skip("CUDA only")
    from nvalchemi_models.models.chi._backends.cute.periodic_dense import geometry as PT

    if PT.load_glue_backend(PT.table_arch(torch.device("cuda"), True)) is None:
        pytest.skip(f"periodic_tables_glue did not load: {PT.backend_error('glue')}")


def _cells():
    """(name, cell, pbc) of the three geometries: cubic, a strained triclinic cell (shear + anisotropic strain), a slab with vacuum."""
    cub = torch.eye(3, dtype=torch.float64) * 14.0
    tri = torch.tensor(
        [[13.1, 0.0, 0.0], [3.9, 12.4, 0.0], [-2.7, 3.1, 15.2]], dtype=torch.float64
    ) @ torch.tensor([[1.03, 0.02, 0.0], [0.0, 0.97, 0.015], [0.0, 0.0, 1.01]], dtype=torch.float64)
    slab = torch.diag(torch.tensor([13.0, 13.0, 40.0], dtype=torch.float64))
    t, f = True, False
    return [("cubic", cub, (t, t, t)), ("triclinic", tri, (t, t, t)), ("slab", slab, (t, t, f))]


def _system(cell, pbc, n, seed, n_live=None):
    g = torch.Generator().manual_seed(seed)
    frac = torch.rand(n, 3, generator=g, dtype=torch.float64)
    if not pbc[2]:
        frac[:, 2] = (
            0.35 + 0.3 * frac[:, 2]
        )  # the slab: atoms in the middle 30 % of z, vacuum above / below
    pos = (frac @ cell).float()
    sid = torch.zeros(n, dtype=torch.int32)
    if n_live is not None:
        sid[n_live:] = -1
    hm = (torch.rand(n, 4, generator=g) > 0.3).float()
    dev = torch.device("cuda")
    return pos.to(dev), cell.float().to(dev), torch.tensor(pbc, device=dev), sid.to(dev), hm.to(dev)


def _bits(t):
    t = t.contiguous()
    return t.view(torch.int32) if t.dtype == torch.float32 else t


KEYS = ("nbr_disp", "nbr_dist", "nbr_col", "pos", "sid", "col_amask", "amask", "head_mask")


@pytest.mark.parametrize("live", [True, False])
def test_native_square_geometry_is_bitwise_the_torch_build(monkeypatch, live):
    _cuda()
    from nvalchemi_models.models.chi._backends.cute.periodic_dense import route as PD

    for name, cell, pbc in _cells():
        for n, n_live in ((256, None), (1024, 1000)):
            pos, c, p, sid, hm = _system(cell, pbc, n, n, n_live)
            kw = {
                "list_cutoff": 6.0,
                "dense_cutoff": 12.0,
                "slots": 160,
                "native": True,
                "live_capacity": live,
            }
            geo = PD.build_home_geometry(pos, c, p, sid, hm, **kw)
            with (
                monkeypatch.context() as m
            ):  # the former torch build (cell_geometry_reference + masking + cat + CSR), same list builder
                m.setattr(PD._PT, "_native_mode", lambda: False)
                ref = PD.build_home_geometry(pos, c, p, sid, hm, **kw)
            assert torch.equal(geo.nbr_cnt, ref.nbr_cnt), name
            for k in KEYS:
                a, b = geo.g[k], ref.g[k]
                assert a.shape == b.shape and a.dtype == b.dtype, (
                    name,
                    n,
                    k,
                    a.shape,
                    b.shape,
                    a.dtype,
                    b.dtype,
                )
                assert torch.equal(_bits(a), _bits(b)), (name, n, k, live)
            rp, tc = geo.g["tile_rowptr"], geo.g["tile_cols"]  # the capture's empty CSR
            assert (
                rp.shape == (1, n // 128 + 1)
                and int(rp.abs().sum()) == 0
                and tc.shape == (1, 1)
                and int(tc[0, 0]) == -1
            )


def test_glue_layout_is_bitwise_the_torch_tiles_layout():
    _cuda()
    from nvalchemi_models.models.chi._backends.cute.periodic_dense import route as PD

    for name, cell, pbc in _cells():
        pos, c, p, sid, _ = _system(cell, pbc, 512, 5, 500)
        t = PD.glue_layout(pos, c, p, sid)
        n = 512
        ref = {
            "pos": pos.float().reshape(1, n, 3),
            "cell": c.reshape(1, 1, 3, 3).expand(1, n, 3, 3),
            "inv": PD._inv3(c).reshape(1, 1, 3, 3).expand(1, n, 3, 3),
            "pbc": p.reshape(1, 1, 3).float().expand(1, n, 3),
            "amask": (sid >= 0).to(torch.int32).reshape(1, n),
            "sid": sid.to(torch.int32).reshape(1, n),
        }  # fmt: skip  -- the former _tiles_prepare layout
        for k, v in ref.items():
            got = getattr(t, k)
            assert got.shape == v.shape and got.dtype == v.dtype, (name, k)
            assert torch.equal(_bits(got), _bits(v)), (
                name,
                k,
                float((got.double() - v.double()).abs().max()),
            )


def test_list_builder_dead_slots_hold_column_zero():
    """The eager square geometry drops the ``where(live, ncol, 0)`` masking: it relies on the builder writing column 0 in every slot past a
    row's count (``image_lists_live``'s docstring, ``_body_native``'s comment). Asserted here on the native builder, first call and held width."""
    _cuda()
    from nvalchemi_models.models.chi._backends.cute.periodic_dense import route as PD
    from nvalchemi_models.models.chi._backends.cute.periodic_dense.step import image_lists_live

    for name, cell, pbc in _cells():
        pos, c, p, sid, _ = _system(cell, pbc, 1024, 9, 1000)
        t = PD.glue_layout(pos, c, p, sid)
        for live in (True, False):
            nd, ndist, ncol, cnt, slots = image_lists_live(
                t.pos[0],
                t.cell[0],
                t.inv[0],
                t.pbc[0],
                t.amask[0],
                t.sid[0],
                6.0,
                160,
                0,
                1024,
                True,
                live,
            )
            dead = torch.arange(slots, device=ncol.device)[None, :] >= cnt.clamp(max=slots)[:, None]
            assert bool(dead.any()), "no dead slot to check"
            assert int(ncol[dead].abs().max()) == 0, (
                name,
                live,
                "a dead slot holds a non-zero column",
            )


class _Ops(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.ops: list[str] = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        self.ops.append(func.__name__)
        return func(*args, **(kwargs or {}))


_NO_WORK = {
    "empty.memory_format",
    "empty_strided.default",
    "view.default",
    "view.dtype",
    "_unsafe_view.default",
    "slice.Tensor",
    "select.int",
    "as_strided.default",
    "alias.default",
    "detach.default",
    "expand.default",
    "unsqueeze.default",
    "_record_function_enter_new.default",
    "_record_function_exit._RecordFunction",
}  # fmt: skip  -- profiler ranges: no device work


def test_native_square_geometry_torch_work_per_call(record_property):
    """Held-width call (an MD / NPT step after the first): the torch ops with device work are the two mask casts only."""
    _cuda()
    from nvalchemi_models.models.chi._backends.cute.periodic_dense import route as PD

    _, cell, pbc = _cells()[1]
    pos, c, p, sid, hm = _system(cell, pbc, 1024, 3, 1000)
    kw = {
        "list_cutoff": 6.0,
        "dense_cutoff": 12.0,
        "slots": 160,
        "native": True,
        "live_capacity": False,
    }
    PD.build_home_geometry(pos, c, p, sid, hm, **kw)  # the CSR stub is built once per n
    with _Ops() as rec:
        PD.build_home_geometry(pos, c, p, sid, hm, **kw)
    work = [o for o in rec.ops if o not in _NO_WORK]
    record_property("torch_ops_with_work", sorted(work))
    assert set(work) <= {"ge.Scalar", "clone.default"} and len(work) <= 2, (
        work
    )  # amask = sid >= 0; head_mask contiguous (a copy when expanded)
