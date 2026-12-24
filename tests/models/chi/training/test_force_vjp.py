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

"""The eager vector-Jacobian product of the gradient head's force leg equals the monolithic ``autograd.grad`` path: forces, stress, energy and
every parameter gradient of a loss through the forces (the double backward), on a molecule-sized and a periodic batch.

The primal set is the correctness-critical part, so the tests also break it: a route that is severed must raise, never produce zeros.
"""

from __future__ import annotations

import pytest
import torch

from nvalchemi_models.models.chi._training.force_vjp import (
    DECODER_PRIMAL_FIELDS,
    CompiledForceVjp,
    StochasticDecoderRefused,
    primal_names,
)
from tests.models.chi.conftest import set_seed
from tests.models.chi.model._lattice_fixtures import _batch, _crystal, _grad_model


def _loss(out, batch):
    f = out["forces"]["forces"].reshape(-1, 3)[batch.atom_mask.reshape(-1)]
    stress = out["stress"]["stress"]
    return out["energy"]["energy"].sum() + (f**2).sum() + (stress**2).sum()


def _run(model, batch):
    model.zero_grad(set_to_none=True)
    out = model(batch)
    loss = _loss(out, batch)
    loss.backward()
    grads = {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}
    return out, loss.detach(), grads


@pytest.fixture(
    scope="module",
    params=[{}, {"attn_radial_gate": 4, "attn_radial_gate_lmax": 1}],
    ids=["plain", "gated"],
)
def case(request):
    set_seed(0)
    model = _grad_model(**request.param).train()
    batch = _batch([_crystal(5, seed=1), _crystal(7, seed=2)])
    return model, batch


def test_the_route_registers_and_names_itself(case):
    model, _ = case
    summary = CompiledForceVjp(compile=False).apply(model)
    try:
        assert model.force_vjp is not None
        assert "vector-Jacobian product" in summary and "eager" in summary
    finally:
        model.set_force_vjp(None)
    assert model.force_vjp is None


def test_eager_split_matches_the_monolithic_force_vjp(case):
    model, batch = case
    ref_out, ref_loss, ref_grads = _run(model, batch)
    CompiledForceVjp(compile=False).apply(model)
    try:
        out, loss, grads = _run(model, batch)
    finally:
        model.set_force_vjp(None)
    for key in (("energy", "energy"), ("forces", "forces"), ("stress", "stress")):
        torch.testing.assert_close(
            out[key[0]][key[1]], ref_out[key[0]][key[1]], rtol=1e-9, atol=1e-11
        )
    torch.testing.assert_close(loss, ref_loss, rtol=1e-9, atol=1e-11)
    assert grads.keys() == ref_grads.keys()
    worst = 0.0
    for name, g in grads.items():
        scale = max(1.0, float(ref_grads[name].abs().max()))
        worst = max(worst, float((g - ref_grads[name]).abs().max()) / scale)
    assert worst < 1e-8, (
        f"parameter gradients differ from the monolithic path by {worst:.2e} (relative to the largest entry)"
    )


def test_evaluation_split_keeps_no_double_backward_graph(case):
    model, batch = case
    CompiledForceVjp(compile=False).apply(model)
    model.eval()
    try:
        with torch.no_grad():
            out = model(batch)
    finally:
        model.set_force_vjp(None)
        model.train()
    assert not out["forces"]["forces"].requires_grad
    assert not out["energy"]["energy"].requires_grad


def test_primal_set_names_every_differentiable_decoder_route():
    class Ids:
        dist_pairwise = None
        disp_pairwise = None
        nbr_dist = torch.zeros(1)
        nbr_disp = torch.zeros(1)
        lattice = object()

    assert primal_names(Ids) == (
        "inputs_embeds",
        "nbr_dist",
        "nbr_disp",
        "lattice_pos",
        "lattice_cell",
    )
    assert set(DECODER_PRIMAL_FIELDS) == {"dist_pairwise", "disp_pairwise", "nbr_dist", "nbr_disp"}


def test_a_severed_primal_route_raises_instead_of_dropping_it(case, monkeypatch):
    model, batch = case
    from nvalchemi_models.models.chi._training import force_vjp as mod

    real = mod._Split._build

    def severed(self, *args, **kwargs):
        split = real(self, *args, **kwargs)
        inner = split.apply
        return mod.BackboneSplit(
            hidden=split.hidden,
            primals=split.primals,
            names=split.names,
            apply=lambda c, g: (None, *inner(c, g)[1:]),
        )

    monkeypatch.setattr(mod._Split, "_build", severed)
    CompiledForceVjp(compile=False).apply(model)
    try:
        with pytest.raises(RuntimeError, match="no cotangent"):
            model(batch)
    finally:
        model.set_force_vjp(None)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"head_in_region": "sometimes"},
        {"forward_memory_budget": 1.5},
        {"head_region_memory_budget": -0.1},
    ],
)
def test_route_fields_are_validated(kwargs):
    with pytest.raises(ValueError):
        CompiledForceVjp(**kwargs)


def _bf16w_model(device):
    """The production-like decoder: fp32 master weights through the bf16w linears, head cutoff caps (the list path)."""
    from tests.models.chi.conftest import make_tiny_atomistics, make_tiny_gradient_heads

    set_seed(0)
    return make_tiny_atomistics(
        make_tiny_gradient_heads(),
        direct_forces=False,
        head_cutoff_caps=[6.0, 12.0],
        embed_cutoff_caps=[6.0, 12.0],
        linear_gemm_impl="bf16w",
    ).to(device)


def _run32(model, batch):
    model.zero_grad(set_to_none=True)
    out = model(batch)
    real = batch.atom_mask.bool()
    loss = out["forces"]["forces"][real].square().sum() + out["energy"]["energy"].square().sum()
    loss.backward()
    grads = {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}
    return out["forces"]["forces"][real].detach(), loss.detach(), grads


def _worst_relative(grads, ref):
    worst = 0.0
    for name, g in grads.items():
        scale = max(1e-12, float(ref[name].abs().max()))
        worst = max(worst, float((g - ref[name]).abs().max()) / scale)
    return worst


def test_eager_split_matches_the_monolithic_path_on_bf16w_linears():
    from tests.models.chi.conftest import make_synthetic_packed_batch

    model = _bf16w_model("cpu").train()
    batch = make_synthetic_packed_batch()
    f_ref, loss_ref, g_ref = _run32(model, batch)
    CompiledForceVjp(compile=False).apply(model)
    try:
        f, loss, g = _run32(model, batch)
    finally:
        model.set_force_vjp(None)
    torch.testing.assert_close(f, f_ref, rtol=1e-4, atol=1e-6)
    torch.testing.assert_close(loss, loss_ref, rtol=1e-4, atol=1e-6)
    assert g.keys() == g_ref.keys()
    assert _worst_relative(g, g_ref) < 1e-3


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
@pytest.mark.parametrize("head_in_region", ["auto", "never"])
def test_compiled_split_matches_the_eager_split_on_gpu(head_in_region, record_property):
    """Compiled regions (head in the region, or the two-region form) vs the eager split on one fixed batch: forces, loss and every
    parameter gradient. The gap is recorded for the A/B pages; the bound is the loose cross-implementation one."""
    from tests.models.chi.conftest import make_synthetic_packed_batch

    model = _bf16w_model("cuda").train()
    batch = make_synthetic_packed_batch(device="cuda")
    CompiledForceVjp(compile=False).apply(model)
    f_ref, loss_ref, g_ref = _run32(model, batch)
    CompiledForceVjp(compile=True, head_in_region=head_in_region).apply(model)
    try:
        f, loss, g = _run32(model, batch)
    finally:
        model.set_force_vjp(None)
    df = float((f - f_ref).abs().max()) / max(1.0, float(f_ref.abs().max()))
    dg = _worst_relative(g, g_ref)
    record_property("force_rel", df)
    record_property("param_grad_rel", dg)
    record_property("loss_rel", float((loss - loss_ref).abs() / loss_ref.abs().clamp(min=1e-12)))
    assert df < 1e-3, f"forces differ by {df:.2e} (normalised)"
    assert dg < 5e-3, f"parameter gradients differ by {dg:.2e} (relative to the largest entry)"


def test_the_settings_have_no_stochastic_layer_field():
    """The compiled force vjp runs the decoder twice per step: a stochastic train-mode layer would break it. The settings have none;
    adding one (dropout, stochastic depth) must come with a refusal in ``CompiledForceVjp.apply``, so this test trips first."""
    import inspect

    from nvalchemi_models.models.chi._settings import ChiSettings

    names = set(inspect.signature(ChiSettings.__init__).parameters)
    assert not [n for n in names if "dropout" in n or "drop_path" in n or "stochastic" in n], (
        sorted(names)
    )


def test_compile_with_a_lora_rank_dropout_adapter_is_refused():
    from nvalchemi_models.models.chi._layers.lora import LoRAConfig, apply_lora

    model = _grad_model().train()
    apply_lora(model, LoRAConfig(rank=2, alpha=2.0, dropout=0.1, targets=("q_proj",)))
    with pytest.raises(StochasticDecoderRefused, match="rank-dropout"):
        CompiledForceVjp(compile=True).apply(model)
    CompiledForceVjp(compile=False).apply(model)  # the eager split runs the decoder once: allowed
    model.set_force_vjp(None)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
def test_the_graph_routes_apply_once_the_backend_registers_its_kernel_side():
    """Importing the backend's ``graph_kernel_side`` is what lets an enabled graph route apply (the model package imports no backend)."""
    from nvalchemi_models.models.chi._backends.cute.training import graph_kernel_side  # noqa: F401
    from nvalchemi_models.models.chi._training import cuda_graph_guard as guard
    from nvalchemi_models.models.chi._training.cuda_graph_guard import ForceVjpCudaGraph

    assert guard.kernel_side_registered()
    model = _grad_model().train()
    CompiledForceVjp(compile=False).apply(model)
    try:
        summary = ForceVjpCudaGraph().apply(model)
    finally:
        model.set_force_vjp(None)
    assert "on" in summary


def _two_slot_model(device):
    """Two gradient slots, one dataset each: ``ds_a`` -> slot 0, ``ds_b`` -> slot 1 (the routed head owns the sample's slot only)."""
    from tests.models.chi.conftest import make_tiny_atomistics, make_tiny_gradient_heads

    def slot(ds):
        return make_tiny_gradient_heads(
            dataset_keys=(ds,), energy_task=f"e_{ds}", forces_task=f"f_{ds}"
        )["grad_stack"]["slots"][0]

    heads = {
        "grad_stack": {
            "kind": "stacked_gradient_energy_force",
            "slots": [slot("ds_a"), slot("ds_b")],
        }
    }
    set_seed(0)
    return make_tiny_atomistics(
        heads,
        direct_forces=False,
        dataset_list=["ds_a", "ds_b"],
        num_datasets_for_embedding=2,
        head_cutoff_caps=[6.0, 12.0],
        embed_cutoff_caps=[6.0, 12.0],
        linear_gemm_impl="bf16w",
    ).to(device)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
@pytest.mark.parametrize("head_in_region", ["auto", "never"])
def test_compiled_split_returns_zeros_for_the_slots_that_do_not_own_the_sample(head_in_region):
    """The eager slot-routed head predicts only the owning slot; the compiled region traces the head dense. Both must return the same
    exact zeros for every unowned slot (energy, forces) and the same owned outputs."""
    from tests.models.chi.conftest import make_synthetic_packed_batch

    model = _two_slot_model("cuda").train()
    batch = make_synthetic_packed_batch(device="cuda")
    batch.dataset_id = torch.tensor([0, 1, 0], device="cuda")[: batch.dataset_id.shape[0]]
    # the routed head slices its rows by the collate's host-side lists: they must name the same datasets as the device tensor
    batch.meta = {**(batch.meta or {}), "dataset_id_list": [0, 1, 0][: batch.dataset_id.shape[0]]}

    def tensor(entry):
        return entry if isinstance(entry, torch.Tensor) else next(iter(entry.values()))

    def stacks(route):
        model.zero_grad(set_to_none=True)
        if route is not None:
            route.apply(model)
        try:
            out = model(batch)
        finally:
            model.set_force_vjp(None)
        energies = torch.stack(
            [tensor(out[f"e_{ds}"]).detach().reshape(-1).double() for ds in ("ds_a", "ds_b")]
        )
        forces = torch.stack([tensor(out[f"f_{ds}"]).detach().double() for ds in ("ds_a", "ds_b")])
        return energies, forces

    e_ref, f_ref = stacks(None)
    e, f = stacks(CompiledForceVjp(compile=True, head_in_region=head_in_region))
    from nvalchemi_models.models.chi._heads.stacked import routed_head_device_supported

    if routed_head_device_supported(torch.cuda.current_device()):
        dataset = batch.dataset_id.reshape(-1)[: e_ref.shape[1]]
        unowned = torch.stack([dataset != 0, dataset != 1])  # (2 slots, S)
        assert unowned.any()
        assert (e_ref[unowned] == 0).all(), (
            "eager must predict nothing for a slot that does not own the sample"
        )
        assert (e[unowned] == 0).all(), (
            "the compiled path predicts an energy for a slot that does not own the sample"
        )
        assert (e_ref[~unowned] != 0).all()
    # else: the eager head is dense on this architecture (every slot predicts every sample), and so is the compiled path
    torch.testing.assert_close(e, e_ref, rtol=1e-3, atol=1e-3)
    torch.testing.assert_close(f, f_ref, rtol=1e-3, atol=1e-4)
