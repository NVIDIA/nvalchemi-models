# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Public runner and compiled-calculation behavior for analytical fixtures."""

from __future__ import annotations

import importlib
from collections.abc import Callable
from dataclasses import replace
from typing import Any
from uuid import uuid4

import pytest
import torch
from torch import nn

from nvalchemi_models import load_model, runners, save_model
from nvalchemi_models.compilation import compile_calculation
from nvalchemi_models.potentials import PotentialRequest
from nvalchemi_models.specs import ConditioningSpec, TensorSpec
from tests._support.analytical import AnalyticalPotential
from tests._support.family import coo_edge_index
from tests._support.installed_family import write_external_family_package
from tests._support.scenarios import PERIODIC_THREE_SYSTEMS


def _batch() -> dict[str, torch.Tensor]:
    scenario = PERIODIC_THREE_SYSTEMS
    return {
        "atomic_numbers": torch.tensor(scenario.atomic_numbers, dtype=torch.int32),
        "batch_idx": torch.tensor(scenario.batch_idx, dtype=torch.int32),
        "batch_ptr": torch.tensor(scenario.batch_ptr, dtype=torch.int32),
        "positions": torch.tensor(scenario.positions, dtype=torch.float32),
        "edge_index": coo_edge_index(scenario, torch.device("cpu")),
        "cell": torch.tensor(scenario.cells, dtype=torch.float32),
        "edge_shifts": torch.tensor(scenario.lattice_shifts, dtype=torch.int32),
        "edge_weights": torch.tensor(scenario.edge_weights, dtype=torch.float32),
    }


def _stub_compilation(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep public runner contracts independent of compiler tracing."""

    def identity(runner: Callable[..., Any], *_args: Any, **_kwargs: Any) -> Callable[..., Any]:
        return runner

    monkeypatch.setattr(runners, "compile_calculation", identity)
    monkeypatch.setattr(runners, "create_compiled_runner", identity)


def test_predictor_outputs_are_detached_from_higher_order_graphs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _stub_compilation(monkeypatch)
    model = AnalyticalPotential().eval()
    batch = _batch()
    predictor = runners.make_predictor(
        model, batch, PotentialRequest(("energy", "forces", "stress"))
    )

    outputs = predictor(batch)

    assert tuple(outputs) == ("energy", "forces", "stress")
    assert all(not value.requires_grad and value.grad_fn is None for value in outputs.values())


def test_training_runner_derivatives_are_detached_from_caller_positions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _stub_compilation(monkeypatch)
    model = AnalyticalPotential().eval()
    batch = _batch()
    positions = batch["positions"].detach().clone().requires_grad_(True)
    batch["positions"] = positions
    before = positions.detach().clone()
    runner = runners.make_training_runner(
        model, batch, PotentialRequest(("energy", "forces", "stress"))
    )

    outputs = runner(batch)
    caller_gradient = torch.autograd.grad(
        outputs["forces"].square().sum() + outputs["stress"].square().sum(),
        positions,
        allow_unused=True,
    )[0]

    assert caller_gradient is None
    assert positions.grad is None
    torch.testing.assert_close(positions, before, rtol=0, atol=0)


def test_training_runner_reads_live_buffer_state_each_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _stub_compilation(monkeypatch)
    model = AnalyticalPotential()
    batch = _batch()
    runner = runners.make_training_runner(model, batch, PotentialRequest(("energy",)))

    before = runner(batch)["energy"]
    with torch.no_grad():
        model.energy_scale.mul_(2)
    after = runner(batch)["energy"]

    assert not torch.allclose(before, after)


def test_training_runner_respects_frozen_parameter_flags_for_derivative_losses(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _stub_compilation(monkeypatch)
    model = AnalyticalPotential()
    model.a.requires_grad_(False)
    runner = runners.make_training_runner(model, _batch(), PotentialRequest(("forces",)))

    runner(_batch())["forces"].square().sum().backward()

    assert model.a.grad is None
    assert model.b.grad is not None
    assert torch.isfinite(model.b.grad).all()
    assert torch.count_nonzero(model.b.grad) > 0
    # ``c`` contributes a constant per-atom energy, so it may remain connected
    # through the derivative graph while its force-loss gradient is exactly zero.
    assert model.c.grad is None or torch.count_nonzero(model.c.grad) == 0


def test_predictor_rejects_nested_mode_changes_and_selects_requested_outputs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _stub_compilation(monkeypatch)
    model = AnalyticalPotential().eval()
    batch = _batch()
    request = PotentialRequest(("stress", "energy"))
    predictor = runners.make_predictor(model, batch, request)

    assert tuple(predictor(batch)) == ("energy", "stress")
    model.energy.train()
    with pytest.raises(RuntimeError, match="module modes changed"):
        predictor(batch)


def test_public_runner_validates_output_requests(monkeypatch: pytest.MonkeyPatch) -> None:
    _stub_compilation(monkeypatch)
    model = AnalyticalPotential()
    batch = _batch()

    with pytest.raises(TypeError, match="PotentialRequest"):
        runners.make_predictor(model, batch, object())  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="does not support"):
        runners.make_predictor(model, batch, PotentialRequest(("charges",)))
    with pytest.raises(TypeError, match="PotentialRequest"):
        runners.make_training_runner(model, batch, None)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="does not support"):
        runners.make_training_runner(model, batch, PotentialRequest(("charges",)))


def test_complete_calculation_keeps_conditioning_and_live_registered_state() -> None:
    class ConditioningCalculation(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.offset = nn.Parameter(torch.tensor(5.0))

        def forward(self, inputs: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
            energy = (
                inputs["charge"].sum().to(torch.float64)
                + inputs["spin"].sum().to(torch.float64)
                + 10 * inputs["task_index"].to(torch.float64)
                + self.offset.to(torch.float64)
            )
            return {"energy": energy.reshape(1, 1)}

    calculation = ConditioningCalculation()
    first_batch = {
        "charge": torch.tensor([1], dtype=torch.int32),
        "spin": torch.tensor([2], dtype=torch.int32),
        "task_index": torch.tensor(0, dtype=torch.int32),
    }
    runner = compile_calculation(calculation, first_batch)
    second_batch = {
        "charge": torch.tensor([3], dtype=torch.int32),
        "spin": torch.tensor([4], dtype=torch.int32),
        "task_index": torch.tensor(1, dtype=torch.int32),
    }

    first = runner(first_batch)["energy"]
    second = runner(second_batch)["energy"]

    torch.testing.assert_close(first, torch.tensor([[8.0]], dtype=torch.float64))
    torch.testing.assert_close(second, torch.tensor([[22.0]], dtype=torch.float64))
    assert torch.autograd.grad(second.sum(), calculation.offset)[0].item() == 1.0


class _ConditionedPotential(AnalyticalPotential):
    """Exercise optional extension conditioning through actual runner variants."""

    def __init__(self, *, compiled: bool) -> None:
        super().__init__()
        charge = TensorSpec(
            shape="[B]",
            native_dtype=torch.float32,
            quantity="charge",
            unit="e",
            convertible_shapes=("[B,1]",),
            convertible_dtypes=("int", "real"),
        )
        self.spec = replace(
            self.spec,
            optional_inputs=self.spec.optional_inputs | {"charge"},
            tensors=dict(self.spec.tensors) | {"charge": charge},
            conditioning={
                "charge": ConditioningSpec(
                    meaning="test conditioning",
                    omission="model_default",
                    domain="fractional",
                )
            },
        )
        self.canonical_transforms = replace(
            self.canonical_transforms,
            compilation=compiled,
            fullgraph_forward_required=compiled,
            fullgraph_derivatives_required=compiled,
        )

    def forward(self, inputs, *, halo=None):
        result = super().forward(inputs, halo=halo)
        charge = inputs.get("charge")
        if charge is not None:
            result["energy"] = result["energy"] + charge[:, None]
        return result


@pytest.mark.parametrize("factory", [runners.make_predictor, runners.make_training_runner])
def test_extension_runner_prepares_example_and_every_later_batch(factory):
    model = _ConditionedPotential(compiled=False)
    batch = _batch()
    batch_size = batch["batch_ptr"].shape[0] - 1
    native = batch | {"charge": torch.full((batch_size,), 0.5)}
    converted = batch | {"charge": torch.full((batch_size, 1), 0.5, dtype=torch.float64)}
    with pytest.raises(ValueError, match="native"):
        factory(model, converted, PotentialRequest(("energy",)))
    strict = factory(model, native, PotentialRequest(("energy",)))
    with pytest.raises(ValueError, match="native"):
        strict(converted)
    runner = factory(model, converted, PotentialRequest(("energy",)), auto_convert_inputs=True)
    torch.testing.assert_close(runner(converted)["energy"], runner(native)["energy"])
    omitted = runner(batch)["energy"]
    torch.testing.assert_close(runner(native)["energy"], omitted + 0.5)
    torch.testing.assert_close(runner(batch | {"charge": None})["energy"], omitted)
    assert converted["charge"].shape == (batch_size, 1)
    assert converted["charge"].dtype == torch.float64


@pytest.mark.parametrize("freeze_parameters", (False, True))
def test_compiled_runner_selects_variants_after_preparation_and_preserves_input_gradients(
    freeze_parameters: bool,
):
    model = _ConditionedPotential(compiled=True)
    if freeze_parameters:
        model.requires_grad_(False)
    parameter_flags = tuple(parameter.requires_grad for parameter in model.parameters())
    batch = _batch()
    batch_size = batch["batch_ptr"].shape[0] - 1
    charge = torch.full((batch_size, 1), 0.5, dtype=torch.float64, requires_grad=True)
    with torch.no_grad():
        runner = runners.make_training_runner(
            model,
            batch | {"charge": charge},
            PotentialRequest(("energy",)),
            auto_convert_inputs=True,
        )
        first = runner(batch | {"charge": charge})["energy"]
    torch.testing.assert_close(torch.autograd.grad(first.sum(), charge)[0], torch.ones_like(charge))
    assert tuple(parameter.requires_grad for parameter in model.parameters()) == parameter_flags
    second = runner(batch | {"charge": torch.ones(batch_size, dtype=torch.int64)})["energy"]
    torch.testing.assert_close(second, first.detach() + 0.5)
    omitted = runner(batch)["energy"]
    torch.testing.assert_close(second, omitted + 1)
    with pytest.raises(ValueError, match="shape"):
        runner(batch | {"charge": torch.ones(1, batch_size)})


@pytest.mark.parametrize("name", ["atomic_numbers", "batch_idx", "batch_ptr", "edge_index"])
def test_runner_checks_original_declared_indices_before_geometry_without_diagnostics(name):
    model = AnalyticalPotential(validate_inputs=False)
    model.canonical_transforms = replace(
        model.canonical_transforms,
        compilation=False,
        fullgraph_forward_required=False,
        fullgraph_derivatives_required=False,
    )
    model.spec = replace(
        model.spec,
        tensors={
            key: replace(value, convertible_dtypes=("int",))
            if key in {"atomic_numbers", "batch_idx", "batch_ptr", "edge_index"}
            else value
            for key, value in model.spec.tensors.items()
        },
    )
    batch = _batch()
    batch[name] = batch[name].to(torch.int64)
    batch[name].reshape(-1)[0] = 2**32 + 1
    with pytest.raises(ValueError, match="representable"):
        runners.make_predictor(
            model, batch, PotentialRequest(("energy",)), auto_convert_inputs=True
        )


@pytest.mark.parametrize("name", ["neighbor_matrix", "num_neighbors"])
def test_matrix_runner_checks_original_indices_before_geometry(name):
    model = AnalyticalPotential(validate_inputs=False)
    model.canonical_transforms = replace(
        model.canonical_transforms,
        compilation=False,
        fullgraph_forward_required=False,
        fullgraph_derivatives_required=False,
    )
    fields = {
        "atomic_numbers": ("[N]", torch.int32),
        "batch_idx": ("[N]", torch.int32),
        "batch_ptr": ("[B+1]", torch.int32),
        "neighbor_matrix": ("[N,K]", torch.int32),
        "num_neighbors": ("[N]", torch.int32),
        "matrix_vectors": ("[N,K,3]", torch.float32),
    }
    model.spec = replace(
        model.spec,
        neighbors=(
            replace(
                model.spec.neighbors[0],
                layout="matrix",
                direction="neighbor_minus_central",
                padding="valid_prefix",
            ),
        ),
        required_inputs=frozenset(fields),
        optional_inputs=frozenset(),
        tensors={
            key: TensorSpec(
                shape=shape,
                native_dtype=dtype,
                quantity=key,
                unit=None,
                convertible_dtypes=("int",) if dtype == torch.int32 else (),
            )
            for key, (shape, dtype) in fields.items()
        },
    )
    batch = {
        "atomic_numbers": torch.ones(2, dtype=torch.int32),
        "batch_idx": torch.zeros(2, dtype=torch.int32),
        "batch_ptr": torch.tensor([0, 2], dtype=torch.int32),
        "neighbor_matrix": torch.tensor([[1], [0]], dtype=torch.int32),
        "num_neighbors": torch.ones(2, dtype=torch.int32),
        "positions": torch.zeros(2, 3),
    }
    batch[name] = batch[name].to(torch.int64)
    batch[name].reshape(-1)[0] = 2**32 + 1
    with pytest.raises(ValueError, match="representable"):
        runners.make_predictor(
            model, batch, PotentialRequest(("energy",)), auto_convert_inputs=True
        )


@pytest.mark.parametrize("freeze_parameters", (True, False))
def test_predictor_freezing_preserves_registered_identity_and_modes(
    monkeypatch: pytest.MonkeyPatch, freeze_parameters: bool
) -> None:
    """Freeze plain parameters in place by default, retaining explicit opt-out flags."""
    _stub_compilation(monkeypatch)
    model = AnalyticalPotential().train()
    model.a.requires_grad_(False)
    model.parameter_alias = model.a
    parameters = tuple(model.parameters())
    buffers = tuple(model.buffers())
    flags = tuple(parameter.requires_grad for parameter in parameters)
    modes = tuple(module.training for module in model.modules())
    predictor = runners.make_predictor(
        model, _batch(), PotentialRequest(("energy",)), freeze_parameters=freeze_parameters
    )
    assert all(
        actual is original for actual, original in zip(model.parameters(), parameters, strict=True)
    )
    assert all(
        actual is original for actual, original in zip(model.buffers(), buffers, strict=True)
    )
    assert tuple(parameter.requires_grad for parameter in model.parameters()) == (
        (False,) * len(parameters) if freeze_parameters else flags
    )
    assert tuple(module.training for module in model.modules()) == modes
    assert model.parameter_alias is model.a
    assert not predictor(_batch())["energy"].requires_grad


def test_predictor_input_validation_failure_restores_mixed_parameter_trainability(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _stub_compilation(monkeypatch)
    model = AnalyticalPotential()
    model.parameter_alias = model.a
    model.b.requires_grad_(False)
    parameters = tuple(model.parameters())
    flags = tuple(parameter.requires_grad for parameter in parameters)

    with pytest.raises(ValueError):
        runners.make_predictor(model, {}, PotentialRequest(("energy",)))

    assert tuple(parameter.requires_grad for parameter in parameters) == flags
    assert model.parameter_alias is model.a


def test_predictor_restores_flags_when_partial_freeze_raises_baseexception() -> None:
    failure = KeyboardInterrupt("freeze interrupted")

    class PartialFreezePotential(AnalyticalPotential):
        def requires_grad_(self, requires_grad: bool = True):
            if not requires_grad:
                self.a.requires_grad_(False)
                raise failure
            return super().requires_grad_(requires_grad)

    model = PartialFreezePotential()
    model.b.requires_grad_(False)
    model.parameter_alias = model.a
    parameters = tuple(model.parameters())
    flags = tuple(parameter.requires_grad for parameter in parameters)

    with pytest.raises(KeyboardInterrupt) as captured:
        runners.make_predictor(model, _batch(), PotentialRequest(("energy",)))

    assert captured.value is failure
    assert tuple(parameter.requires_grad for parameter in parameters) == flags
    assert model.parameter_alias is model.a


def test_predictor_compiler_failure_restores_registered_trainability_and_checkpoint(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    token = uuid4().hex
    module_name = f"runner_failure_family_{token}"
    model_type = f"tests.runtime.runner_failure_{token}"
    write_external_family_package(tmp_path, module_name=module_name, model_type=model_type)
    monkeypatch.syspath_prepend(str(tmp_path))
    importlib.invalidate_caches()
    family = importlib.import_module(module_name)
    model = family.ExternalModel(family.Construction(scale=2.0))
    parameters = tuple(model.parameters())
    flags = tuple(parameter.requires_grad for parameter in parameters)
    assert flags == (True,)

    failure = RuntimeError("compiler setup failed")

    def fail_compilation(*_args, **_kwargs):
        raise failure

    monkeypatch.setattr(runners, "create_compiled_runner", fail_compilation)
    example_batch = {
        "atomic_numbers": torch.tensor([1, 1], dtype=torch.int32),
        "batch_idx": torch.tensor([0, 0], dtype=torch.int32),
        "batch_ptr": torch.tensor([0, 2], dtype=torch.int32),
        "edge_index": torch.tensor([[0, 1], [1, 0]], dtype=torch.int32),
        "edge_vectors": torch.tensor([[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]]),
    }

    with pytest.raises(RuntimeError) as captured:
        runners.make_predictor(model, example_batch, PotentialRequest(("energy",)))

    assert captured.value is failure
    assert tuple(parameter.requires_grad for parameter in parameters) == flags
    assert model.scale is model.scale_alias

    checkpoint = tmp_path / "after-failed-predictor.safetensors"
    save_model(model, checkpoint)
    restored = load_model(checkpoint, device="cpu")
    assert restored.scale is restored.scale_alias
    assert tuple(parameter.requires_grad for parameter in restored.parameters()) == flags
