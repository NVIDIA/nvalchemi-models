# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0
"""Frozen routing trusts equivalent metadata unless value diagnostics are requested."""

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from tests.models.uma.backends.fastf32 import test_activation as helpers


@pytest.fixture
def fake_backend(monkeypatch):
    return helpers.fake_backend.__wrapped__(monkeypatch)


@pytest.fixture
def host_compiler(monkeypatch):
    return helpers.host_compiler.__wrapped__(monkeypatch)


class _NoHostValues(TorchDispatchMode):
    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if func is torch.ops.aten._local_scalar_dense.default:
            pytest.fail("a bound routing query read tensor values on the host")
        return func(*args, **(kwargs or {}))


@pytest.mark.parametrize("implicit_count", [False, True])
def test_trusted_binding_accepts_fresh_metadata_without_host_values(fake_backend, implicit_count):
    batch = helpers._batch()
    if implicit_count:
        batch.pop("batch_ptr")
    bound = helpers._bound(helpers._execution(helpers._model(validate_inputs=False)), batch)
    fresh = {name: value.clone() for name, value in batch.items()}
    fresh["edge_index"] = fresh["edge_index"][:, :2].contiguous()

    with _NoHostValues():
        assert bound._call_model._requires_optimized_rebind(fresh) is False
        bound._call_model._validate_optimized_batch(fresh)


def test_trusted_predictor_uses_bound_system_count_without_host_values(fake_backend, host_compiler):
    from nvalchemi_models.potentials import PotentialRequest
    from nvalchemi_models.runners import make_predictor

    batch = helpers._batch()
    batch.pop("batch_ptr")
    predictor = make_predictor(
        helpers._execution(helpers._model(validate_inputs=False)),
        batch,
        PotentialRequest(("energy",)),
    )
    expected = predictor(batch)["energy"]
    fresh = {name: value.clone() for name, value in batch.items()}
    with _NoHostValues():
        actual = predictor(fresh)["energy"]
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


def test_trusted_binding_keeps_structural_checks_for_fresh_metadata(fake_backend):
    batch = helpers._batch()
    bound = helpers._bound(helpers._execution(helpers._model(validate_inputs=False)), batch)
    invalid = {**batch, "edge_index": batch["edge_index"].to(torch.float32)}
    with pytest.raises(ValueError, match="integer dtype"):
        bound._call_model._requires_optimized_rebind(invalid)


@pytest.mark.parametrize("field", ["atomic_numbers", "charge", "spin"])
def test_diagnostics_classify_changed_routing_values(fake_backend, field):
    batch = helpers._batch()
    bound = helpers._bound(helpers._execution(helpers._model(validate_inputs=True)), batch)
    changed = {name: value.clone() for name, value in batch.items()}
    changed[field][0] += 1
    assert bound._call_model._requires_optimized_rebind(changed) is True
    with pytest.raises(ValueError, match="composition or conditioning changed"):
        bound._call_model._validate_optimized_batch(changed)


def test_trusted_compiled_routing_check_does_not_recount_composition(fake_backend):
    from nvalchemi_models.models.uma._backends.fastf32.activation import _normalized_batch

    batch = helpers._batch()
    bound = helpers._bound(helpers._execution(helpers._model(validate_inputs=False)), batch)
    args = _normalized_batch(bound._call_model.model, batch)
    operations = []

    class Capture(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            operations.append(func)
            return func(*args, **(kwargs or {}))

    with Capture():
        bound._call_model.runtime.check_call(*args)
    assert torch.ops.aten.scatter_add.default not in operations
    assert torch.ops.aten.searchsorted.Tensor not in operations


@pytest.mark.parametrize("invalid_kind", ["edge", "task", "charge"])
def test_diagnostics_reject_invalid_raw_values_with_recoverable_errors(fake_backend, invalid_kind):
    batch = helpers._batch()
    bound = helpers._bound(helpers._execution(helpers._model(validate_inputs=True)), batch)
    invalid = {name: value.clone() for name, value in batch.items()}
    if invalid_kind == "edge":
        invalid["edge_index"][0, 0] = batch["atomic_numbers"].numel()
    elif invalid_kind == "task":
        invalid["task_index"] += bound._call_model.model.config.num_public_tasks
    else:
        invalid["charge"] = torch.tensor([0.25, 0.0])
    with pytest.raises(ValueError, match="range|outside|integral"):
        bound._call_model._requires_optimized_rebind(invalid)
    assert bound._call_model._requires_optimized_rebind(batch) is False
