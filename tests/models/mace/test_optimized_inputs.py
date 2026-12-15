# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Raw integer metadata may be unversioned; owned numerical packs may not."""

import pytest
import torch

from nvalchemi_models.geometry import coo_geometry
from nvalchemi_models.potentials import PotentialRequest
from nvalchemi_models.runners import make_predictor
from tests.contracts.test_optimized_execution import _batch
from tests.models.mace.test_optimized_owner import _prepare
from tests.models.mace.test_optimized_owner import backend as _owner_backend


@pytest.fixture
def backend(monkeypatch):
    yield from _owner_backend.__wrapped__(monkeypatch)


@pytest.mark.parametrize("field", ("atomic_numbers", "batch_idx", "batch_ptr"))
@pytest.mark.parametrize("dtype", (torch.int32, torch.int64))
def test_inference_integer_input_binds_outside_inference_with_live_geometry(backend, field, dtype):
    execution = _prepare()
    batch = {
        **_batch(),
        "atomic_numbers": torch.tensor([1, 8], dtype=torch.int32),
        "cell": (2 * torch.eye(3)).unsqueeze(0).requires_grad_(),
        "edge_shifts": torch.tensor([[1, 0, 0], [-1, 0, 0]], dtype=torch.int32),
    }
    batch["positions"].requires_grad_()
    with torch.inference_mode():
        batch[field] = batch[field].to(dtype=dtype, copy=True)
    assert torch.is_inference(batch[field])

    predictor = make_predictor(
        execution, batch, PotentialRequest(("energy", "forces")), auto_convert_inputs=True
    )
    for _ in range(2):
        result = predictor(batch)
        torch.testing.assert_close(result["energy"], torch.tensor([[36.5]]))
        torch.testing.assert_close(
            result["forces"], torch.tensor([[24.0, 0.0, 0.0], [-24.0, 0.0, 0.0]])
        )
    with torch.inference_mode():
        batch[field] = batch[field].clone()
    torch.testing.assert_close(predictor(batch)["energy"], torch.tensor([[36.5]]))

    # Binding must not require inference-created differentiable inputs or detach
    # ordinary caller geometry: the unchanged energy seam retains both graphs.
    inputs, _ = coo_geometry(predictor._model._prepare_optimized_batch(batch))
    energy = predictor._model._energy(inputs)["energy"]
    positions_grad, cell_grad = torch.autograd.grad(
        energy.sum(), (batch["positions"], batch["cell"])
    )
    torch.testing.assert_close(positions_grad, torch.tensor([[-24.0, 0.0, 0.0], [24.0, 0.0, 0.0]]))
    torch.testing.assert_close(
        cell_grad, torch.tensor([[[24.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]])
    )


@pytest.mark.parametrize(
    ("field", "changed"),
    (
        ("atomic_numbers", (1, 6)),
        ("atomic_numbers", (8, 1)),
        ("batch_idx", (0, 1)),
        ("batch_ptr", (0, 1)),
    ),
    ids=("species", "atom_order", "batch_indices", "batch_pointer"),
)
@pytest.mark.parametrize("replace_input", (False, True), ids=("in_place", "replacement"))
@pytest.mark.parametrize("dtype", (torch.int32, torch.int64))
def test_checked_prediction_rejects_changed_unversioned_species_or_partition(
    backend, field, changed, replace_input, dtype
):
    batch = {**_batch(), "atomic_numbers": torch.tensor([1, 8], dtype=torch.int32)}
    with torch.inference_mode():
        batch[field] = batch[field].to(dtype=dtype, copy=True)
    predictor = make_predictor(
        _prepare(validate_inputs=True),
        batch,
        PotentialRequest(("energy",)),
        auto_convert_inputs=True,
    )
    torch.testing.assert_close(predictor(batch)["energy"], torch.tensor([[4.5]]))
    with torch.inference_mode():
        if replace_input:
            batch[field] = torch.tensor(changed, dtype=dtype)
        else:
            batch[field].copy_(torch.tensor(changed, dtype=dtype))
    with pytest.raises((ValueError, RuntimeError), match="species|ordering"):
        predictor(batch)
