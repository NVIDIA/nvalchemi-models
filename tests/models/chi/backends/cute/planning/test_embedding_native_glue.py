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

"""The NATIVE route of the embedding wrappers on a CPU, with torch stand-ins for the kernels (``_fake_kernels``): the arena slices, the glue ops between kernels, the 1024-slot padding of the moment kernels, the per-pack launches, the dead-slot masking / sorted column sum / per-sample virial of the backward."""

from __future__ import annotations

import dataclasses

import pytest
import torch

import nvalchemi_models.models.chi._backends.cute.planning as R
from nvalchemi_models.models.chi._backends.cute.embedding import stage as E
from nvalchemi_models.models.chi._backends.cute.embedding.weights import (
    embedding_weights_from_state_dict,
)
from nvalchemi_models.models.chi._backends.cute.geometry import prep as GP
from tests.models.chi import _fake_kernels as fake
from tests.models.chi.conftest import (
    make_synthetic_atomicdata,
    make_tiny_atomistics,
    make_tiny_stacked_heads,
    pack_synthetic_samples,
    set_seed,
)

HIGH_PRECISION = R.PrecisionClass.HIGH_PRECISION
CAPS = (4.0, 6.0)
SPEC = R.ModelSpec(
    hidden=128, heads=8, head_dim=16, layers=2, mlp_dim=256, cutoff_caps=(6.0,), num_elements=20
)


@pytest.fixture
def native(monkeypatch):
    fake.install(monkeypatch)


def _model():
    return make_tiny_atomistics(
        make_tiny_stacked_heads(), hidden_size=128, intermediate_size=256, num_attention_heads=8, head_dim=16,
        embed_cutoff_caps=list(CAPS), embed_group_rbf_radius_scale=0.8, disp_rbf_count=128, lattice_max_neighbors=128,
        pairwise_disp_hidden_size=64,
    ).eval()  # fmt: skip


def _setup(natoms=(5, 6, 4), cell_size=3.5, pbc=True, slots=64):
    set_seed(0)
    model = _model()
    samples = [
        make_synthetic_atomicdata(n, seed=i, pbc=pbc, cell_size=cell_size)
        for i, n in enumerate(natoms)
    ]
    b = pack_synthetic_samples(samples)
    w = embedding_weights_from_state_dict(
        model.state_dict(), SPEC, embed_caps=CAPS, dataset_embed_group_mask=model.model.embed_tokens.dataset_embed_group_mask
    )  # fmt: skip
    inp = R.EmbeddingFwdInputs(
        pos=b.pos.detach(), cell=b.cell.detach(), pbc=b.pbc, atomic_numbers=b.atomic_numbers, sample_id=b.sample_id,
        dataset_id=b.dataset_id, charge=b.charge, spin=b.spin,
    )  # fmt: skip
    return model, b, w, inp


def _fwd(arch, b, w, inp, slots, *, want_saved=True, device="cpu"):
    p, n = b.pos.shape[:2]
    kw = {"readout_hidden": 64, "rbf_count": 128, "device": device if arch is not None else None}
    plan = E.embedding_fwd_plan(
        SPEC, HIGH_PRECISION, arch, rows=p * n, packs=p, samples=int(b.cell.shape[0]), slots=slots, want_saved=want_saved,
        **kw,
    )  # fmt: skip
    arena, outs = E.embedding_arena(plan, "cpu"), E.embedding_fwd_outputs(plan, "cpu")
    E.embedding_fwd_run(plan, inp, outs, w, arena)
    return plan, arena, outs


def test_native_plan_routes_every_stage_native_when_the_kernels_are_available(native):
    _m, b, w, inp = _setup()
    plan, _a, _o = _fwd(R.ARCH_SM103A, b, w, inp, 64)
    assert plan.options["impl"] == {"geom_prep": "native", "moments": "native", "readout": "torch"}
    assert plan.native
    assert {"geom_cell_pa", "geom_fbox", "mo_am32"} <= set(plan.workspace)
    assert not {"mo_disp", "mo_dist", "mo_col"} & set(
        plan.workspace
    )  # live C: dm_fwd reads the list at its own capacity
    plan1k, _a, _o = _fwd(R.ARCH_SM103A, b, w, inp, 1024)
    assert "mo_disp" not in plan1k.workspace


@pytest.mark.parametrize("slots", [64, 1024])
def test_native_forward_equals_the_reference_route(native, slots):
    _m, b, w, inp = _setup()
    _pn, _an, o_nat = _fwd(R.ARCH_SM103A, b, w, inp, slots)
    _pr, _ar, o_ref = _fwd(None, b, w, inp, slots)
    assert torch.equal(o_nat.x0, o_ref.x0) and torch.equal(o_nat.xn0, o_ref.xn0)
    for k in R.contracts.GEOM_BASE_KEYS + GP.GEOM_EXTRA_KEYS:
        assert torch.equal(o_nat.geom[k], o_ref.geom[k]), k
    assert torch.equal(o_nat.overflow, o_ref.overflow)
    for k in ("occ", "h_pre", "p2_pre", "node_pre"):
        assert torch.equal(getattr(o_nat.saved, k), getattr(o_ref.saved, k)), k


def test_native_overflow_bitmask_and_raw_ids(native):
    set_seed(0)
    _m, _b, w, _inp = _setup()
    samples = [
        make_synthetic_atomicdata(4, seed=0, pbc=False, cell_size=10.0),
        make_synthetic_atomicdata(6, seed=1, pbc=True, cell_size=2.0),
        make_synthetic_atomicdata(4, seed=2, pbc=False, cell_size=10.0),
    ]
    b = pack_synthetic_samples(samples)
    perm = torch.tensor([2, 0, 1])  # raw non-monotone ids: the dense sample (1) becomes id 0
    b.sample_id = torch.where(b.sample_id >= 0, perm[b.sample_id.clamp(min=0)], b.sample_id)
    inv = torch.argsort(perm)
    for k in ("cell", "pbc", "charge", "spin", "dataset_id"):
        setattr(b, k, getattr(b, k)[inv])
    inp = R.EmbeddingFwdInputs(
        pos=b.pos, cell=b.cell, pbc=b.pbc, atomic_numbers=b.atomic_numbers, sample_id=b.sample_id,
        dataset_id=b.dataset_id, charge=b.charge, spin=b.spin,
    )  # fmt: skip
    _p, _a, o = _fwd(R.ARCH_SM103A, b, w, inp, 32, want_saved=False)
    assert o.overflow.tolist() == [1 << int(perm[1])]
    _p, _a, o_ref = _fwd(None, b, w, inp, 32, want_saved=False)
    assert torch.equal(o.overflow, o_ref.overflow)
    pad = b.sample_id < 0
    assert pad.any() and not o.geom["amask"][pad].any() and not o.x0[pad.view(-1)].any()


@pytest.mark.parametrize("slots", [64, 1024])
def test_native_backward_equals_the_reference_route(native, slots):
    _m, b, w, inp = _setup()
    p, n = b.pos.shape[:2]
    s = int(b.cell.shape[0])
    results = []
    for arch in (R.ARCH_SM103A, None):
        _pl, _a, outs = _fwd(arch, b, w, inp, slots)
        bplan = E.embedding_bwd_plan(
            SPEC, HIGH_PRECISION, arch, rows=p * n, packs=p, samples=s, slots=slots, readout_hidden=64, rbf_count=128,
            device="cpu" if arch is not None else None,
        )  # fmt: skip
        assert (bplan.options["impl"]["moments_bwd"] == "native") == (arch is not None)
        assert (bplan.options["impl"]["col_segsum"] == "native") == (arch is not None)
        bouts = E.embedding_bwd_outputs(bplan, "cpu")
        torch.manual_seed(2)
        dx0 = torch.randn(p * n, 128) * b.atom_mask.view(-1, 1)
        acc = 0.01 * torch.randn(p, n, slots, 3)  # the layers' summed list cotangent
        dpos_acc = 0.1 * torch.randn(p, n, 3)
        bin_ = R.EmbeddingBwdInputs(
            dx0=dx0, d_nbr_disp_acc=acc, saved=outs.saved, geom=outs.geom, dpos_acc=dpos_acc
        )
        E.embedding_bwd_run(bplan, bin_, bouts, w, E.embedding_arena(bplan, "cpu"))
        results.append((bouts.dpos.clone(), bouts.virial.clone(), acc.clone()))
    (d1, v1, a1), (d2, v2, a2) = results
    for x, y in ((d1, d2), (v1, v2), (a1, a2)):
        assert float((x - y).abs().max()) <= 1e-5 * max(1.0, float(y.abs().max()))


def test_native_route_refusals_are_explained():
    reason = GP.native_reason("cpu", 64, 2, 3, 64)
    assert reason is not None and "no native" in reason
    # alignment: several packs of N not a multiple of 4
    import nvalchemi_models.models.chi._backends.cute.geometry.prep as g

    orig = g.native_ok
    g.native_ok = lambda internal, device: True
    try:
        assert "N=1" in g.native_reason("cuda", 16, 16, 2, 64)
        assert g.native_reason(
            "cuda", 64, 2, 2000000, 64
        ) is not None and "samples=2000000" in g.native_reason("cuda", 64, 2, 2000000, 64)
        assert g.native_reason("cuda", 64, 2, 3, 64) is None
        assert g.native_reason("cuda", 16, 1, 1, 64) is None  # one pack: any N
    finally:
        g.native_ok = orig


@pytest.mark.parametrize("bad", ["cell_f64", "cell_strided", "pbc_u8", "pbc_strided"])
def test_native_geom_prep_refuses_a_cell_or_pbc_outside_the_release_layout(native, bad):
    """No torch copy-in on the native chain: a cell that is not contiguous float32 or a pbc that is not contiguous
    bool is a plan-time ``BundleUnsupported`` (code ``cell_layout``); the runtime and the packer always build that layout."""
    _m, b, w, inp = _setup()
    cell, pbc = inp.cell, inp.pbc
    if bad == "cell_f64":
        cell = cell.double()
    elif bad == "cell_strided":
        cell = cell.transpose(1, 2).contiguous().transpose(1, 2)
    elif bad == "pbc_u8":
        pbc = pbc.to(torch.uint8)
    else:
        pbc = pbc.t().contiguous().t()
    bad_inp = dataclasses.replace(inp, cell=cell, pbc=pbc)
    with pytest.raises(R.BundleUnsupported) as ei:
        _fwd(R.ARCH_SM103A, b, w, bad_inp, 64)
    assert ei.value.code == "cell_layout", ei.value.code


def test_runtime_inputs_carry_a_contiguous_float32_cell():
    from types import SimpleNamespace

    from nvalchemi_models.models.chi._backends.cute.runtime import OptimizedRuntime

    _m, b, _w, _inp = _setup()
    batch = SimpleNamespace(
        **{
            k: getattr(b, k)
            for k in ("pos", "pbc", "atomic_numbers", "sample_id", "dataset_id", "charge", "spin")
        }
    )
    batch.cell = b.cell.double().transpose(1, 2).contiguous().transpose(1, 2)
    batch.pbc = b.pbc.t().contiguous().t()
    got = OptimizedRuntime._inputs_of(batch, R)
    assert (
        got.cell.dtype == torch.float32
        and got.cell.is_contiguous()
        and torch.equal(got.cell, b.cell.float())
    )
    assert got.pbc.dtype == torch.bool and got.pbc.is_contiguous() and torch.equal(got.pbc, b.pbc)
    assert got.cell.data_ptr() != b.cell.data_ptr()
