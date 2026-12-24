# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The readout's per-atom glue folded into ``geom_glue.atoms`` (``dsid`` int64 + ``atomf`` (2, M) fp32): the torch ops it replaces are the reference, BITWISE."""

from __future__ import annotations

import pytest
import torch

import nvalchemi_models.models.chi._backends.cute.planning as R
from tests.models.chi.backends.cute.planning.test_embedding_native_glue import (  # noqa: F401
    SPEC,
    _fwd,
    _setup,
    native,
)


def _torch_ops(sid, dataset_id, charge, spin):
    """``embedding._readout_run``'s per-atom torch glue, verbatim."""
    m = sid.numel()
    amask = (sid >= 0).reshape(-1)
    sidc = torch.clamp(sid.reshape(-1), min=0).long()
    dsid = dataset_id.long()[sidc] * amask.long()
    atomf = torch.stack([charge[sidc], spin[sidc]]).reshape(2, m) * amask.view(1, m)
    return dsid, atomf


def test_native_route_requests_and_writes_the_glue_slices(native):  # noqa: F811
    _m, b, w, inp = _setup()
    plan, arena, _outs = _fwd(R.ARCH_SM103A, b, w, inp, 64)
    assert {"geom_dsid", "geom_atomf", "geom_zmask", "geom_ds32"} <= set(plan.workspace)
    m = int(b.sample_id.numel())
    dsid, atomf = _torch_ops(b.sample_id, b.dataset_id, b.charge, b.spin)
    assert (b.sample_id < 0).any(), "the batch must contain padding rows"
    assert torch.equal(arena.tensor("geom_dsid", torch.int64, (m,)), dsid)
    assert torch.equal(
        arena.tensor("geom_atomf", torch.float32, (2, m)).view(torch.int32), atomf.view(torch.int32)
    )


def test_non_fp32_charge_falls_back_to_the_torch_ops_with_the_same_result(native):  # noqa: F811
    _m, b, w, inp = _setup()
    _p, _a, o_glue = _fwd(R.ARCH_SM103A, b, w, inp, 64)
    inp64 = R.EmbeddingFwdInputs(
        pos=inp.pos, cell=inp.cell, pbc=inp.pbc, atomic_numbers=inp.atomic_numbers, sample_id=inp.sample_id,
        dataset_id=inp.dataset_id, charge=inp.charge.double(), spin=inp.spin.double(),
    )  # fmt: skip
    _p, _a, o_fb = _fwd(
        R.ARCH_SM103A, b, w, inp64, 64
    )  # charge not fp32: the readout keeps its own ops
    assert torch.equal(o_glue.x0, o_fb.x0)


def _gpu():
    if not torch.cuda.is_available():
        pytest.skip("no CUDA device")
    from nvalchemi_models.models.chi._backends.cute.planning.kernel_table import file_module

    return file_module("geometry_prep/geom_glue.py")


@pytest.mark.parametrize(
    "rows,samples", [(16, 1), (64, 7), (2048, 100), (4096, 513), (8192, 2049), (16384, 5000)]
)
@pytest.mark.parametrize("id_dtype", [torch.int32, torch.int64])
def test_kernel_glue_outputs_are_bitwise_the_torch_ops(rows, samples, id_dtype):
    glue = _gpu()
    dev = torch.device("cuda")
    g = torch.Generator(device="cpu").manual_seed(rows + samples)
    sid = torch.randint(0, samples, (rows,), generator=g)  # raw, non-monotone, gaps
    sid[torch.rand(rows, generator=g) < 0.1] = -1  # padding rows
    sid[0] = -1  # row 0 is padding: the clamp reads sample 0
    ds = torch.randint(0, 33, (samples,), generator=g)
    charge, spin = torch.randn(samples, generator=g), torch.randn(samples, generator=g)
    charge[::3], spin[1::3] = (
        -1.5,
        -2.5,
    )  # negatives on padding rows must come out -0.0, as in torch
    sid, ds, charge, spin = (t.to(dev) for t in (sid, ds, charge, spin))
    sid, ds = sid.to(id_dtype), ds.to(id_dtype)
    h, gg = 24, 3
    head, grp = (
        (torch.rand(33, h, device=dev) > 0.3).float(),
        (torch.rand(33, gg, device=dev) > 0.5).float(),
    )
    pos = torch.randn(rows, 3, device=dev)
    am8 = torch.empty(rows, dtype=torch.bool, device=dev)
    i32 = lambda *s: torch.empty(*s, dtype=torch.int32, device=dev)  # noqa: E731
    am32, sid32, dl = i32(rows), i32(rows), i32(rows)
    sid64 = torch.empty(rows, dtype=torch.int64, device=dev)
    pos_out, hm, hmm, gm = (torch.empty(rows, k, device=dev) for k in (3, h, h, gg))
    flag = i32(samples + 1)
    dsid = torch.empty(rows, dtype=torch.int64, device=dev)
    atomf = torch.empty(2, rows, device=dev)
    zin = (
        torch.randint(0, 100, (rows,), generator=g)
        .to(dev)
        .to(torch.int64 if id_dtype == torch.int32 else torch.int32)
    )
    zmask = torch.empty(rows, dtype=torch.int64, device=dev)
    ds32 = torch.empty(samples, dtype=torch.int32, device=dev)
    glue.atoms(
        sid,
        ds,
        pos,
        head,
        grp,
        am8,
        am32,
        sid32,
        sid64,
        pos_out,
        hm,
        hmm,
        gm,
        dl,
        flag,
        h,
        charge,
        spin,
        dsid,
        atomf,
        zin,
        zmask,
        ds32,
    )
    torch.cuda.synchronize()
    want_dsid, want_atomf = _torch_ops(sid.long(), ds, charge, spin)
    assert torch.equal(dsid, want_dsid)
    assert torch.equal(
        atomf.view(torch.int32), want_atomf.view(torch.int32)
    )  # bitwise incl. the sign of zero
    assert torch.equal(zmask, zin.long() * (sid >= 0).long()) and torch.equal(
        ds32, ds.to(torch.int32)
    )  # the FUSED_EMBEDDING forward's inputs
    assert torch.equal(am32.bool(), sid >= 0) and torch.equal(sid32.long(), sid.long())
