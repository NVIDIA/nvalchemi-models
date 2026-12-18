# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest
import torch

from nvalchemi_models.models.pet import PETConfig, PETModel
from nvalchemi_models.models.pet._folding import (
    FOLDING_REWRITES,
    FoldedCombination,
    _pair_norm,
    _pair_plan,
    apply_inference_folding,
    fold_inference_weights_,
)
from nvalchemi_models.models.pet._layers import PETGNNLayer

DEVICES = ("cpu", pytest.param("cuda", marks=pytest.mark.cuda))
# Optional real checkpoint, e.g. pet-mad-s-v1.6.0.safetensors.
CHECKPOINT = os.environ.get("PET_FOLDING_CHECKPOINT")


def _water_inputs(device: str, side: int = 3, seed: int = 0):
    """A jittered periodic water box and a padded neighbor matrix at 4.5 A."""
    from nvalchemiops.torch.neighbors import neighbor_list

    rng = np.random.default_rng(seed)
    spacing = 3.104
    length = side * spacing
    molecule = np.array([[0.0, 0.0, 0.119], [0.0, 0.757, -0.477], [0.0, -0.757, -0.477]])
    positions = []
    for index in np.ndindex(side, side, side):
        q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        center = (np.array(index) + 0.5) * spacing + rng.normal(scale=0.1, size=3)
        positions.append(molecule @ q.T + center)
    positions = torch.tensor(np.concatenate(positions) % length, dtype=torch.float32, device=device)
    num_atoms = positions.shape[0]
    cell = torch.eye(3, device=device) * length
    pbc = torch.ones(1, 3, dtype=torch.bool, device=device)
    batch_ptr = torch.tensor([0, num_atoms], dtype=torch.int32, device=device)
    nm, nn_, shifts = neighbor_list(
        positions, 4.5, cell=cell[None], pbc=pbc, batch_ptr=batch_ptr, fill_value=num_atoms
    )
    k = int(nn_.max())
    nm, shifts = nm[:, :k].contiguous(), shifts[:, :k]
    valid = torch.arange(k, device=device)[None] < nn_[:, None]
    safe = torch.where(valid, nm, 0).long()
    offsets = shifts.to(torch.float32) @ cell
    inputs = {
        "atomic_numbers": torch.tensor([8, 1, 1] * side**3, dtype=torch.int32, device=device),
        "batch_idx": torch.zeros(num_atoms, dtype=torch.int32, device=device),
        "batch_ptr": batch_ptr,
        "neighbor_matrix": nm,
        "num_neighbors": nn_,
    }

    volume = float(length**3)

    def energy_and_forces(model, p, *, stress=False):
        """Energy and forces; with ``stress``, also the stress from a strain derivative."""
        p = p.detach().requires_grad_(True)
        vectors = p[safe] - p[:, None] + offsets
        targets = (p,)
        if stress:
            # As nvalchemi_models: positions and cell strained by I + sym(strain).
            strain = torch.zeros(3, 3, device=device, requires_grad=True)
            vectors = vectors @ (torch.eye(3, device=device) + 0.5 * (strain + strain.mT))
            targets = (p, strain)
        vectors = torch.where(valid[..., None], vectors, 0.0)
        energy = model({**inputs, "matrix_vectors": vectors})["energy"].sum()
        grads = torch.autograd.grad(energy, targets)
        if stress:
            return energy.detach(), -grads[0], grads[1] / volume
        return energy.detach(), -grads[0]

    # Raw batch for make_predictor (positions instead of matrix_vectors).
    energy_and_forces.predictor_batch = {
        **inputs,
        "positions": positions,
        "cell": cell[None],
        "pbc": pbc,
        "neighbor_matrix_shifts": shifts.contiguous(),
    }
    return positions, energy_and_forces


def _randomize_affine(model: PETModel) -> PETModel:
    """Give norms non-trivial gains and biases, so folding them is tested."""
    generator = torch.Generator().manual_seed(1)
    with torch.no_grad():
        for module in model.modules():
            if isinstance(module, (torch.nn.LayerNorm, torch.nn.RMSNorm)):
                shape = module.weight.shape
                module.weight.copy_(1 + 0.3 * torch.randn(shape, generator=generator))
                if getattr(module, "bias", None) is not None:
                    module.bias.copy_(0.2 * torch.randn(shape, generator=generator))
            elif isinstance(module, torch.nn.Linear) and module.bias is not None:
                bias = 0.1 * torch.randn(module.bias.shape, generator=generator)
                module.bias.copy_(bias)
    return model


def _model(device: str, **options) -> PETModel:
    torch.manual_seed(0)
    config = PETConfig(atomic_numbers=(1, 8), **{"num_neighbors_adaptive": 16, **options})
    model = PETModel(config, device=device).eval().requires_grad_(False)
    return _randomize_affine(model)


def _errors(model, folded, device, run=None, side=3):
    positions, energy_and_forces = _water_inputs(device, side=side)
    energy_ref, forces_ref = energy_and_forces(model, positions)
    energy, forces = energy_and_forces(run or folded, positions)
    energy_error = abs(float(energy - energy_ref)) / abs(float(energy_ref))
    force_error = float((forces - forces_ref).abs().max())
    return energy_error, force_error, float(forces_ref.abs().max())


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize(
    "options",
    [
        {},
        {"normalization": "layer_norm"},
        {"transformer_type": "post_ln", "attention_temperature": 1.7},
        {"d_node": 128, "num_gnn_layers": 3},
        {"num_neighbors_adaptive": None, "cutoff": 4.5},
    ],
    ids=["rms-pre", "layer-norm", "post-ln", "no-expansion", "fixed-cutoff"],
)
def test_folded_matches_canonical(device, options):
    model = _model(device, **options)
    folded = apply_inference_folding(model)
    energy_error, force_error, scale = _errors(model, folded, device)
    assert energy_error < 1e-6, energy_error
    assert force_error < 1e-5 * scale, (force_error, scale)


@pytest.mark.parametrize("rewrite", FOLDING_REWRITES)
def test_each_rewrite_alone(rewrite):
    model = _model("cpu")
    folded = apply_inference_folding(model, (rewrite,))
    assert (folded.folded_combinations is not None) == (rewrite == "combination")
    assert all(
        (layer.folded_edge_tokens is not None) == (rewrite == "edge_tokens")
        for layer in folded.gnn_layers
    )
    energy_error, force_error, scale = _errors(model, folded, "cpu")
    assert energy_error < 1e-6 and force_error < 1e-5 * scale, (energy_error, force_error)
    with pytest.raises(ValueError, match="already folded"):
        fold_inference_weights_(folded, (rewrite,))


def test_canonical_model_is_unchanged():
    model = _model("cpu")
    before = {key: value.clone() for key, value in model.state_dict().items()}
    folded = apply_inference_folding(model)
    assert type(model) is PETModel and model.state_dict().keys() == before.keys()
    assert all(torch.equal(before[key], value) for key, value in model.state_dict().items())
    assert type(folded) is PETModel
    assert all(type(layer) is PETGNNLayer for layer in folded.gnn_layers)
    for original, prepared in zip(model.gnn_layers, folded.gnn_layers, strict=True):
        torch.testing.assert_close(
            prepared.trans.state_dict(), original.trans.state_dict(), rtol=0, atol=0
        )
        assert [layer.attention.scale for layer in prepared.trans.layers] == [
            layer.attention.scale for layer in original.trans.layers
        ]
    # Folded models are inference-only and drop the folded canonical keys.
    keys = folded.state_dict().keys()
    assert not any(key.startswith("combination_mlps") for key in keys)
    assert not any(".compress." in key for key in keys)
    with pytest.raises(ValueError, match="already folded"):
        apply_inference_folding(folded)


@pytest.mark.parametrize("device", DEVICES)
def test_folded_modules_follow_model_device_move(device):
    folded = apply_inference_folding(_model("cpu")).to(device=device)
    folded_modules = [
        *(layer.folded_edge_tokens for layer in folded.gnn_layers),
        *folded.folded_combinations,
    ]
    for module in folded_modules:
        assert not module.training
        for tensor in (*module.parameters(), *module.buffers()):
            assert not tensor.requires_grad
            assert tensor.device.type == device
            assert tensor.dtype == torch.float32


def test_forward_with_operations_replaces_folded_combination():
    folded = apply_inference_folding(_model("cpu"))
    positions, energy_and_forces = _water_inputs("cpu")
    calls = []

    def combine(index, messages, edges, reverse_index):
        calls.append(index)
        return folded._combine(index, messages, edges, reverse_index)

    def run(inputs):
        return folded._forward_with_operations(
            inputs,
            operation_table={"combination.0": combine},
        )

    expected = energy_and_forces(folded, positions)
    actual = energy_and_forces(run, positions)
    assert calls == [0]
    torch.testing.assert_close(actual, expected)


def test_overflowing_budget_matches_canonical():
    # A tight edge budget leaves real rows without a reverse partner; they are
    # dead rows, so the pairwise combination must still match exactly.
    model = _model("cpu")
    construction = model.export_construction().model_copy(update={"adaptive_edge_budget": 6})
    tight = PETModel.from_construction(construction, device="cpu")
    tight.load_state_dict(model.state_dict())
    tight.eval().requires_grad_(False)
    folded = apply_inference_folding(tight)
    energy_error, force_error, scale = _errors(tight, folded, "cpu")
    assert energy_error < 1e-6 and force_error < 1e-5 * scale, (energy_error, force_error)


def test_pair_plan_and_pairwise_combination():
    torch.manual_seed(0)
    d = 16
    # Pairs (0,5), (1,2), (3,7); 4 maps to itself; 6 and 8 are slack rows.
    reverse = torch.tensor([5, 2, 1, 7, 4, 0, 3, 3, 1])
    pair_rows, row_pairs = _pair_plan(reverse)
    # Lower and upper row of each of the 5 pair slots; slots 3 and 4 are unused.
    assert pair_rows.tolist() == [0, 5, 1, 2, 3, 7, -1, -1, -1, -1]
    assert row_pairs.tolist() == [0, 2, 3, 4, -1, 1, -1, 5, -1]
    # Dead rows 4, 6 and 8 take the unused buffer rows in order; one is spare.

    norm = torch.nn.LayerNorm(2 * d)
    mlp = torch.nn.Sequential(
        torch.nn.Linear(2 * d, 2 * d), torch.nn.SiLU(), torch.nn.Linear(2 * d, d)
    )
    with torch.no_grad():
        norm.weight.normal_(1.0, 0.3)
        norm.bias.normal_(0.0, 0.3)
    folded = FoldedCombination(norm, mlp)
    edges, messages = torch.randn(9, d), torch.randn(9, d)
    reversed_edges = edges.index_select(0, reverse)
    expected = messages + edges + mlp(norm(torch.cat((edges, reversed_edges), 1)))
    actual = folded(messages, edges, reverse)
    live = [0, 1, 2, 3, 5, 7]
    torch.testing.assert_close(actual[live], expected[live], rtol=1e-5, atol=1e-5)
    assert torch.isfinite(actual).all()


def test_pair_norm_second_derivative_matches_torch():
    generator = torch.Generator().manual_seed(1)
    pairs = torch.randn(6, 4, generator=generator, dtype=torch.float64, requires_grad=True)
    direction = torch.randn(6, 4, generator=generator, dtype=torch.float64)

    def derivatives(fn):
        total, difference, _ = fn(pairs, 1e-5)
        loss = (total.square() + 0.3 * difference.sin()).sum()
        (grad,) = torch.autograd.grad(loss, pairs, create_graph=True)
        (hessian_vector,) = torch.autograd.grad((grad * direction).sum(), pairs)
        return grad, hessian_vector

    torch.testing.assert_close(
        derivatives(torch.ops.nvalchemi_pet.pair_norm),
        derivatives(_pair_norm),
        rtol=1e-12,
        atol=1e-12,
    )


@pytest.mark.cuda
@pytest.mark.compile
def test_compiled_folded_matches_canonical():
    model = _model("cuda")
    folded = apply_inference_folding(model)
    run = torch.compile(lambda inputs: folded(inputs), fullgraph=True)
    energy_error, force_error, scale = _errors(model, folded, "cuda", run=run)
    assert energy_error < 1e-6 and force_error < 1e-5 * scale, (energy_error, force_error)


@pytest.mark.cuda
@pytest.mark.skipif(not CHECKPOINT, reason="set PET_FOLDING_CHECKPOINT")
@pytest.mark.parametrize(
    "compiled",
    [
        pytest.param(False, id="eager"),
        pytest.param(True, marks=pytest.mark.compile, id="compiled"),
    ],
)
def test_real_checkpoint(compiled):
    from nvalchemi_models import load_model

    model = load_model(Path(CHECKPOINT), device="cuda").eval().requires_grad_(False)
    folded = apply_inference_folding(model)
    run = torch.compile(lambda inputs: folded(inputs), fullgraph=True) if compiled else None
    energy_error, force_error, _ = _errors(model, folded, "cuda", run=run)
    assert energy_error < 1e-6 and force_error < 1e-4, (energy_error, force_error)
