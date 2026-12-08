# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0
"""Shared captured UMA boundaries; host plans preserve the real model arithmetic."""

import pytest
import torch

from nvalchemi_models.execution import prepare_execution
from nvalchemi_models.potentials import PotentialRequest
from nvalchemi_models.runners import make_predictor, make_training_runner
from tests.models.uma.backends.fastf32 import test_activation as activation_tests
from tests.models.uma.backends.fastf32.test_activation import (
    _active_runner,
    _batch,
    _bound,
    _evaluate,
    _execution,
    _model,
)


@pytest.fixture
def fake_backend(monkeypatch):
    return activation_tests.fake_backend.__wrapped__(monkeypatch)


@pytest.fixture
def host_compiler(monkeypatch):
    return activation_tests.host_compiler.__wrapped__(monkeypatch)


def test_optimized_selector_captures_without_changing_canonical_model(fake_backend):
    model = _model()
    parameters = dict(model.named_parameters())
    buffers = dict(model.named_buffers())
    modes = {name: module.training for name, module in model.named_modules()}
    flags = {name: parameter.requires_grad for name, parameter in parameters.items()}
    values = {name: value.clone() for name, value in model.state_dict().items()}

    execution = prepare_execution(model, mode="optimized", state="specialized")

    assert execution._report.mode == "optimized"
    assert execution.report.state == "specialized"
    assert not execution.report.derivatives.parameter_gradients
    assert all(value is parameters[name] for name, value in model.named_parameters())
    assert all(value is buffers[name] for name, value in model.named_buffers())
    assert {name: module.training for name, module in model.named_modules()} == modes
    assert {name: value.requires_grad for name, value in model.named_parameters()} == flags
    assert tuple(model.state_dict()) == tuple(values)
    for name, value in model.state_dict().items():
        torch.testing.assert_close(value, values[name], atol=0, rtol=0)


def test_captured_snapshot_ignores_original_mutations_and_remains_differentiable(fake_backend):
    source = _model().eval()
    bound = _bound(_execution(source))
    batch = _batch()
    batch["positions"].requires_grad_()
    expected = _evaluate(bound, batch)["energy"]
    expected_grad = torch.autograd.grad(expected.sum(), batch["positions"])[0]
    with torch.no_grad():
        source.backbone.source_embedding.weight.add_(3)
        source.backbone.target_embedding.weight.zero_()
        source._default_charge.add_(1)
    layer = source.backbone.blocks[0].edge_wise.so2_conv_1.fc_m0
    layer.weight = torch.nn.Parameter(torch.zeros_like(layer.weight))
    source.train().requires_grad_(True)
    actual = _evaluate(bound, batch)["energy"]
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    torch.testing.assert_close(
        torch.autograd.grad(actual.sum(), batch["positions"])[0], expected_grad, atol=0, rtol=0
    )
    assert source.training and all(value.requires_grad for value in source.parameters())
    canonical = _evaluate(source, _batch())["energy"]
    assert torch.isfinite(canonical).all() and not torch.equal(canonical, expected)
    canonical.sum().backward()
    assert source.backbone.source_embedding.weight.grad is not None


@pytest.mark.parametrize("compile_derivatives", (False, True))
def test_two_predictors_share_static_packs_and_keep_routes_independent(
    fake_backend, host_compiler, compile_derivatives
):
    source = _model().eval().requires_grad_(False)
    execution = _execution(source)
    first_batch, second_batch = _batch(), _batch(delta=0.03)
    second_batch["atomic_numbers"][0] = 2
    second_batch["charge"] += 1
    second_batch["spin"] += 1
    request = PotentialRequest(("energy", "atomic_energies", "forces"))
    first = make_predictor(execution, first_batch, request, compile_derivatives=compile_derivatives)
    second = make_predictor(
        execution, second_batch, request, compile_derivatives=compile_derivatives
    )
    assert _active_runner(first)._model is not _active_runner(second)._model
    assert (
        _active_runner(first)._model.packs
        is _active_runner(second)._model.packs
        is execution._call_model
    )
    assert _active_runner(first)._model.runtime is not _active_runner(second)._model.runtime
    assert _active_runner(first)._model.runtime.stem is _active_runner(second)._model.runtime.stem
    assert (
        _active_runner(first)._model.runtime.pairs
        is not _active_runner(second)._model.runtime.pairs
    )
    assert (
        _active_runner(first)._model.runtime.head is not _active_runner(second)._model.runtime.head
    )
    assert source.backbone._fastf32_backend is None
    assert execution._call_model.model.backbone._fastf32_backend is None
    first_banks = _active_runner(first)._model.runtime.pairs[0][0].banks
    second_banks = _active_runner(second)._model.runtime.pairs[0][0].banks
    assert any(not torch.equal(a, b) for a, b in zip(first_banks, second_banks, strict=True))
    for predictor, batch in (
        (first, first_batch),
        (second, second_batch),
        (first, first_batch),
        (second, second_batch),
    ):
        result = predictor(batch)
        reference_batch = {key: value.clone() for key, value in batch.items()}
        positions = reference_batch["positions"].requires_grad_()
        expected = _evaluate(source, reference_batch)
        expected["forces"] = -torch.autograd.grad(expected["energy"].sum(), positions)[0]
        for name in request.outputs:
            torch.testing.assert_close(result[name], expected[name], atol=3e-5, rtol=3e-5)
        assert _active_runner(first)._model.runtime.pairs[0][0].banks is first_banks
        assert _active_runner(second)._model.runtime.pairs[0][0].banks is second_banks


@pytest.mark.parametrize("dtype", (torch.int8, torch.int16, torch.int64, torch.uint8))
@pytest.mark.parametrize("converted_example", (False, True), ids=("replay", "constructor"))
def test_declared_integer_task_conversion_matches_native_constructor_and_replay(
    fake_backend, host_compiler, dtype, converted_example
):
    source = _two_task_model(validate_inputs=True)
    execution = _execution(source)
    batch = _batch()
    converted = {**batch, "task_index": batch["task_index"].to(dtype)}
    request = PotentialRequest(("energy",))
    reference = make_predictor(source, batch, request)
    canonical = make_predictor(source, converted, request, auto_convert_inputs=True)
    strict = make_predictor(execution, batch, request)
    with pytest.raises(ValueError, match="task_index"):
        make_predictor(execution, converted, request)
    with pytest.raises(ValueError, match="task_index"):
        strict(converted)
    optimized = make_predictor(
        execution, converted if converted_example else batch, request, auto_convert_inputs=True
    )
    for task_index in (0, 1, 0):
        native_batch = {**batch, "task_index": torch.tensor(task_index, dtype=torch.int32)}
        converted_batch = {**batch, "task_index": torch.tensor(task_index, dtype=dtype)}
        expected = reference(native_batch)["energy"]
        torch.testing.assert_close(canonical(converted_batch)["energy"], expected, atol=0, rtol=0)
        torch.testing.assert_close(
            optimized(converted_batch)["energy"], expected, atol=3e-6, rtol=3e-6
        )


@pytest.mark.parametrize(
    "task",
    (
        torch.tensor([0], dtype=torch.int64),
        torch.tensor(-1, dtype=torch.int64),
        torch.tensor(2, dtype=torch.int64),
        torch.tensor(2**32, dtype=torch.int64),
        torch.tensor(-(2**32), dtype=torch.int64),
        torch.tensor(False),
        torch.tensor(0.0),
        torch.tensor(0, dtype=torch.uint16),
        torch.tensor(0, dtype=torch.uint32),
        torch.tensor(0, dtype=torch.uint64),
        torch.tensor(0, dtype=torch.int64, device="meta"),
    ),
    ids=(
        "shape",
        "negative",
        "range",
        "positive_wrap",
        "negative_wrap",
        "bool",
        "float",
        "uint16",
        "uint32",
        "uint64",
        "device",
    ),
)
def test_task_conversion_rejects_invalid_raw_values_before_binding_and_replay(
    fake_backend, host_compiler, monkeypatch, task
):
    from nvalchemi_models.models.uma._kernels import conv1

    execution = _execution(_two_task_model())
    batch = _batch()
    request = PotentialRequest(("energy",))
    predictor = make_predictor(execution, batch, request, auto_convert_inputs=True)
    expected = predictor(batch)["energy"]

    def invalid_task_reached_packing(*args, **kwargs):
        pytest.fail("invalid raw task_index reached route preparation")

    monkeypatch.setattr(conv1, "prepare_uma_conv1", invalid_task_reached_packing)
    invalid = {**batch, "task_index": task}
    with pytest.raises((ValueError, RuntimeError), match="task_index"):
        make_predictor(execution, invalid, request, auto_convert_inputs=True)
    with pytest.raises((ValueError, RuntimeError), match="task_index"):
        predictor(invalid)
    torch.testing.assert_close(predictor(batch)["energy"], expected, atol=0, rtol=0)


@pytest.mark.parametrize("invalid_field", ("edge_index", "task_index", "charge"))
def test_raw_diagnostics_check_original_domains_before_public_conversion(
    fake_backend, monkeypatch, invalid_field
):
    import nvalchemi_models.inputs as inputs_api

    batch = _batch()
    bound = _bound(_execution(_model(validate_inputs=True)), batch)
    raw = dict(batch)
    if invalid_field == "edge_index":
        raw[invalid_field] = batch[invalid_field].long().clone()
        raw[invalid_field][0, 0] = 2**32 + 1
    elif invalid_field == "task_index":
        raw[invalid_field] = torch.tensor(2**32, dtype=torch.int64)
    else:
        raw[invalid_field] = torch.tensor([0.25, 0.0], dtype=torch.float64)

    def unexpected_conversion(*_args, **_kwargs):
        pytest.fail("invalid original UMA inputs reached dtype conversion")

    monkeypatch.setattr(inputs_api, "prepare_inputs", unexpected_conversion)
    with pytest.raises(ValueError, match="range|outside|integral"):
        bound._call_model._validate_optimized_raw_inputs(raw)


@pytest.mark.parametrize("diagnostics", (False, True))
@pytest.mark.parametrize("field", ("charge", "spin"))
def test_original_conditioning_rejects_invalid_values_before_narrowing(
    fake_backend, host_compiler, monkeypatch, diagnostics, field
):
    from nvalchemi_models.models.uma._kernels import conv1

    model = _model(validate_inputs=diagnostics).eval()
    execution = _execution(model)
    batch = _batch()
    batch[field] = batch[field].double()
    predictor = make_predictor(
        execution, batch, PotentialRequest(("energy",)), auto_convert_inputs=True
    )
    expected = predictor(batch)["energy"]

    def invalid_input_reached_packing(*args, **kwargs):
        pytest.fail("invalid original conditioning reached route preparation")

    monkeypatch.setattr(conv1, "prepare_uma_conv1", invalid_input_reached_packing)
    # Fresh owners and reused storage must be checked in their original domain.
    invalid = (0.25, float("nan"), float("inf"), -float("inf"), float(2**63), -float(2**63))
    for value in invalid:
        fresh = {**batch, field: torch.tensor([value, 1.0], dtype=torch.float64)}
        with pytest.raises((ValueError, RuntimeError), match="finite|integral|range"):
            make_predictor(
                execution, fresh, PotentialRequest(("energy",)), auto_convert_inputs=True
            )
        with pytest.raises((ValueError, RuntimeError), match="finite|integral|range"):
            predictor(fresh)
        saved = batch[field].clone()
        batch[field][0] = value
        with pytest.raises((ValueError, RuntimeError), match="finite|integral|range"):
            predictor(batch)
        batch[field].copy_(saved)
    unsigned = {**batch, field: torch.tensor([2**64 - 1, 1], dtype=torch.uint64)}
    with pytest.raises((ValueError, RuntimeError), match="range|integral"):
        predictor(unsigned)
    torch.testing.assert_close(predictor(batch)["energy"], expected)
    # Alias writes may leave the metadata owner's version unchanged: original
    # conditioning validation must still run before the cached-signature fast path.
    saved = batch[field].clone()
    batch[field].data[0] = 0.25
    with pytest.raises((ValueError, RuntimeError), match="integral|range"):
        predictor(batch)
    batch[field].data.copy_(saved)
    torch.testing.assert_close(predictor(batch)["energy"], expected)


@pytest.mark.parametrize("field", ("charge", "spin"))
@pytest.mark.parametrize("dtype", (torch.float64, torch.uint16, torch.uint32, torch.uint64))
def test_binding_preserves_integral_and_unsigned_conditioning_values(fake_backend, field, dtype):
    model = _model().eval().requires_grad_(False)
    batch = _batch()
    minimum = (
        model.config.charge_min if field == "charge" else model.config.spin_multiplicity_min - 1
    )
    maximum = (
        model.config.charge_max if field == "charge" else model.config.spin_multiplicity_max - 1
    )
    batch[field] = torch.tensor([minimum if dtype == torch.float64 else 0, maximum], dtype=dtype)
    bound = _bound(_execution(model), batch)
    native_batch = {**batch, field: batch[field].to(torch.int32)}
    torch.testing.assert_close(
        _evaluate(bound, native_batch)["energy"],
        _evaluate(model, native_batch)["energy"],
        atol=2e-6,
        rtol=2e-6,
    )


@pytest.mark.parametrize("field", ("charge", "spin"))
def test_optional_conditioning_presence_is_fixed_before_execution(
    fake_backend, host_compiler, field
):
    batch = _batch()
    predictor = make_predictor(_execution(), batch, PotentialRequest(("energy",)))
    changed = dict(batch)
    changed.pop(field)
    with pytest.raises(
        (ValueError, RuntimeError), match="presence|constructor|conditioning|predictor"
    ):
        predictor(changed)


def test_bound_report_advertises_only_supported_inference_derivatives(fake_backend, host_compiler):
    execution = _execution()
    predictor = make_predictor(execution, _batch(), PotentialRequest(("energy",)))
    support = execution.report.derivatives
    assert support.forward and support.input_adjoints
    assert not support.parameter_gradients
    assert not support.force_stress_parameter_gradients
    assert not execution.report.transforms.halo
    operations = _active_runner(predictor)._execution._report.operations
    assert operations
    assert all(operation.selected != "canonical" for operation in operations)
    with pytest.raises(ValueError, match="specialized|training|parameter"):
        make_training_runner(execution, _batch(), PotentialRequest(("energy",)))
    with pytest.raises(ValueError, match="specialized"):
        prepare_execution(_model(), mode="optimized", state="live")


@pytest.mark.parametrize("fail", (False, True))
def test_predictor_replacement_is_transactional_and_preserves_rng(
    fake_backend, host_compiler, monkeypatch, fail
):
    import random

    import numpy as np

    import nvalchemi_models.runners as runners

    execution = _execution()
    first_batch = _batch()
    first = make_predictor(execution, first_batch, PotentialRequest(("energy",)))
    before = first(first_batch)["energy"]
    old_runtime = _active_runner(first)._model.runtime
    old_signature = old_runtime.signature
    original = runners.create_compiled_runner

    def stage(*args, **kwargs):
        random.random()
        np.random.random()
        torch.rand(2)
        if fail:
            raise RuntimeError("injected replacement compilation failure")
        return original(*args, **kwargs)

    monkeypatch.setattr(runners, "create_compiled_runner", stage)
    changed = _batch()
    changed["atomic_numbers"][0] = 2
    python_rng, numpy_rng, torch_rng = (
        random.getstate(),
        np.random.get_state(),
        torch.get_rng_state(),
    )
    if fail:
        with pytest.raises(RuntimeError, match="injected replacement"):
            make_predictor(execution, changed, PotentialRequest(("energy",)))
    else:
        replacement = make_predictor(execution, changed, PotentialRequest(("energy",)))
        assert torch.isfinite(replacement(changed)["energy"]).all()
        assert _active_runner(replacement)._model.runtime.signature != old_signature
    assert (
        _active_runner(first)._model.runtime is old_runtime
        and old_runtime.signature == old_signature
    )
    torch.testing.assert_close(first(first_batch)["energy"], before)
    assert random.getstate() == python_rng
    actual_numpy = np.random.get_state()
    assert actual_numpy[0] == numpy_rng[0] and actual_numpy[2:] == numpy_rng[2:]
    np.testing.assert_array_equal(actual_numpy[1], numpy_rng[1])
    assert torch.equal(torch.get_rng_state(), torch_rng)


def test_equivalent_routing_metadata_keeps_weight_binding(fake_backend, host_compiler):
    model = _model().eval().requires_grad_(False)
    batch = _batch()
    predictor = make_predictor(_execution(model), batch, PotentialRequest(("energy",)))
    runtime, pairs = (
        _active_runner(predictor)._model.runtime,
        _active_runner(predictor)._model.runtime.pairs,
    )
    equivalent = {name: value.clone() for name, value in batch.items()}
    expanded = dict(equivalent)
    expanded["atomic_numbers"] = torch.cat(
        (batch["atomic_numbers"][:3].repeat(2), batch["atomic_numbers"][3:].repeat(2))
    )
    expanded["positions"] = torch.cat(
        (batch["positions"][:3].repeat(2, 1), batch["positions"][3:].repeat(2, 1))
    )
    expanded["batch_idx"] = torch.tensor([0] * 6 + [1] * 4, dtype=torch.int32)
    expanded["batch_ptr"] = torch.tensor([0, 6, 10], dtype=torch.int32)
    expanded["edge_index"] = torch.empty((2, 0), dtype=torch.int32)
    for live in (equivalent, _batch(edges="partial", delta=0.03), expanded, batch):
        torch.testing.assert_close(
            predictor(live)["energy"], _evaluate(model, live)["energy"], atol=2e-6, rtol=2e-6
        )
        assert _active_runner(predictor)._model.runtime is runtime
        assert runtime.pairs is pairs


@pytest.mark.parametrize("change", ("composition", "charge", "spin", "task", "systems"))
def test_predictor_rebind_keeps_other_predictor_and_outstanding_graph_valid(
    fake_backend, host_compiler, change
):
    from nvalchemi_models.models.uma import UMAModel

    config = _model().config.model_copy(
        update={
            "task_names": ("one", "two"),
            "conditioning_slots": ("one", "two"),
            "public_to_conditioning": (0, 1),
            "readout_slots": ("one", "two"),
            "public_to_readout": (0, 1),
            "default_charge": (0, 0),
            "default_spin_multiplicity": (1, 1),
        }
    )
    source = UMAModel(config, device="cpu", validate_inputs=True).eval().requires_grad_(False)
    execution = _execution(source)
    first_batch, second_batch = _batch(), _batch(delta=0.03)
    second_batch["charge"] += 1
    request = PotentialRequest(("energy",))
    first = make_predictor(execution, first_batch, request)
    second = make_predictor(execution, second_batch, request)
    second_result = second(second_batch)["energy"]
    old_bound, old_runtime = (
        _active_runner(first)._prepared_execution,
        _active_runner(first)._model.runtime,
    )
    second_owner, second_pairs = (
        _active_runner(second)._model,
        _active_runner(second)._model.runtime.pairs,
    )
    graph_batch = _batch()
    positions = graph_batch["positions"].requires_grad_()
    outstanding = _evaluate(old_bound, graph_batch)["energy"]
    expected = _evaluate(source, graph_batch)["energy"]
    changed = _batch(delta=0.02)
    if change == "composition":
        changed["atomic_numbers"][0] = 2
    elif change == "systems":
        for key in ("atomic_numbers", "positions", "batch_idx"):
            changed[key] = changed[key][:3].clone()
        changed["batch_ptr"] = torch.tensor([0, 3], dtype=torch.int32)
        changed["edge_index"] = changed["edge_index"][:, :6].clone()
        changed["charge"], changed["spin"] = changed["charge"][:1], changed["spin"][:1]
    else:
        changed["task_index" if change == "task" else change] += 1
    actual = first(changed)
    torch.testing.assert_close(
        actual["energy"], _evaluate(source, changed)["energy"], atol=2e-6, rtol=2e-6
    )
    assert _active_runner(first)._model.runtime is not old_runtime
    assert _active_runner(first)._model.runtime.stem is old_runtime.stem
    assert (
        _active_runner(second)._model is second_owner
        and _active_runner(second)._model.runtime.pairs is second_pairs
    )
    torch.testing.assert_close(second(second_batch)["energy"], second_result, atol=0, rtol=0)
    torch.testing.assert_close(
        torch.autograd.grad(outstanding.sum(), positions, retain_graph=True)[0],
        torch.autograd.grad(expected.sum(), positions)[0],
        atol=3e-5,
        rtol=3e-5,
    )
    torch.testing.assert_close(
        _evaluate(old_bound, _batch())["energy"], outstanding, atol=0, rtol=0
    )
    torch.testing.assert_close(first(first_batch)["energy"], expected, atol=2e-6, rtol=2e-6)
    torch.testing.assert_close(second(second_batch)["energy"], second_result, atol=0, rtol=0)


@pytest.mark.parametrize("stage", ("bank", "runner", "first_result"))
def test_failed_automatic_rebind_preserves_existing_predictors_and_rng(
    fake_backend, host_compiler, monkeypatch, stage
):
    import random

    import numpy as np

    import nvalchemi_models.runners as runners
    from nvalchemi_models.models.uma._kernels import conv1

    execution = _execution(_model(validate_inputs=True))
    batch, other_batch = _batch(), _batch(delta=0.02)
    other_batch["charge"] += 1
    request = PotentialRequest(("energy",))
    first = make_predictor(execution, batch, request)
    second = make_predictor(execution, other_batch, request)
    expected, other_expected = first(batch), second(other_batch)
    owner, compiled = _active_runner(first)._model, _active_runner(first)._compiled_geometry
    other_owner, other_pairs = (
        _active_runner(second)._model,
        _active_runner(second)._model.runtime.pairs,
    )
    changed = _batch()
    changed["atomic_numbers"][0] = 2

    def fail(*args, **kwargs):
        random.random()
        np.random.random()
        torch.rand(2)
        raise RuntimeError(f"injected {stage} failure")

    if stage == "bank":
        target, name, replacement = conv1, "prepare_uma_conv1", fail
    elif stage == "runner":
        target, name, replacement = runners, "create_compiled_runner", fail
    else:
        compiler = runners.create_compiled_runner

        def fail_first_result(module, **kwargs):
            if isinstance(module, (runners._GeometryCalculation, runners._PreparedExecutionCore)):
                return fail
            return compiler(module, **kwargs)

        target, name, replacement = runners, "create_compiled_runner", fail_first_result
    original = getattr(target, name)
    monkeypatch.setattr(target, name, replacement)
    python_rng, numpy_rng, torch_rng = (
        random.getstate(),
        np.random.get_state(),
        torch.get_rng_state(),
    )
    with pytest.raises(RuntimeError, match=f"injected {stage}"):
        first(changed)
    assert (
        _active_runner(first)._model is owner
        and _active_runner(first)._compiled_geometry is compiled
    )
    assert (
        _active_runner(second)._model is other_owner
        and _active_runner(second)._model.runtime.pairs is other_pairs
    )
    assert random.getstate() == python_rng
    actual_numpy = np.random.get_state()
    assert actual_numpy[0] == numpy_rng[0] and actual_numpy[2:] == numpy_rng[2:]
    np.testing.assert_array_equal(actual_numpy[1], numpy_rng[1])
    assert torch.equal(torch.get_rng_state(), torch_rng)
    torch.testing.assert_close(first(batch)["energy"], expected["energy"], atol=0, rtol=0)
    torch.testing.assert_close(
        second(other_batch)["energy"], other_expected["energy"], atol=0, rtol=0
    )
    monkeypatch.setattr(target, name, original)
    assert torch.isfinite(first(changed)["energy"]).all()
    assert _active_runner(first)._model is not owner
    torch.testing.assert_close(
        second(other_batch)["energy"], other_expected["energy"], atol=0, rtol=0
    )


@pytest.mark.parametrize("field", ("charge", "spin"))
@pytest.mark.parametrize("compile_derivatives", (False, True))
def test_none_conditioning_matches_omission_at_construction_and_replay(
    fake_backend, host_compiler, field, compile_derivatives
):
    source = _model().eval().requires_grad_(False)
    execution = _execution(source)
    omitted = _batch()
    omitted.pop(field)
    explicit_none = {**omitted, field: None}
    request = PotentialRequest(("energy", "forces"))
    from_omitted = make_predictor(
        execution,
        omitted,
        request,
        compile_derivatives=compile_derivatives,
        auto_convert_inputs=True,
    )
    expected = from_omitted(omitted)
    from_none = make_predictor(
        execution,
        explicit_none,
        request,
        compile_derivatives=compile_derivatives,
        auto_convert_inputs=True,
    )
    for predictor, batch in (
        (from_omitted, explicit_none),
        (from_none, omitted),
        (from_none, explicit_none),
    ):
        actual = predictor(batch)
        for name in request.outputs:
            torch.testing.assert_close(actual[name], expected[name], atol=0, rtol=0)


def test_cached_implicit_system_count_avoids_scalar_reads_with_dynamic_edges(fake_backend):
    from torch.utils._python_dispatch import TorchDispatchMode

    class ScalarReads(TorchDispatchMode):
        def __init__(self):
            self.reads = []

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            if func is torch.ops.aten._local_scalar_dense.default:
                self.reads.append(func)
            return func(*args, **(kwargs or {}))

    batch = _batch()
    batch.pop("batch_ptr")
    bound = _bound(_execution(), batch)
    bound._call_model._validate_optimized_batch(batch)
    changed_neighbors = {**batch, "edge_index": batch["edge_index"][:, :2].clone()}
    with ScalarReads() as capture:
        bound._call_model._validate_optimized_batch(batch)
        bound._call_model._validate_optimized_batch(changed_neighbors)
    assert capture.reads == []


def test_rebind_query_unchanged_metadata_is_false_without_host_reads(fake_backend, monkeypatch):
    from torch.utils._python_dispatch import TorchDispatchMode

    from nvalchemi_models.models.uma._backends.fastf32 import activation

    class RejectScalarReads(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            if func is torch.ops.aten._local_scalar_dense.default:
                pytest.fail("unchanged rebind query read scalar metadata on host")
            return func(*args, **(kwargs or {}))

    batch = _batch()
    batch.pop("batch_ptr")
    bound = _bound(_execution(), batch)

    def forbidden(*args, **kwargs):
        pytest.fail("unchanged rebind query rebuilt the host signature")

    monkeypatch.setattr(activation, "public_batch_signature", forbidden)
    with RejectScalarReads():
        assert bound._call_model._requires_optimized_rebind(batch) is False
        neighbors = {**batch, "edge_index": batch["edge_index"][:, :2].clone()}
        assert bound._call_model._requires_optimized_rebind(neighbors) is False


def _two_task_model(*, validate_inputs=False):
    from nvalchemi_models.models.uma import UMAModel

    config = _model().config.model_copy(
        update={
            "task_names": ("one", "two"),
            "conditioning_slots": ("one", "two"),
            "public_to_conditioning": (0, 1),
            "readout_slots": ("one", "two"),
            "public_to_readout": (0, 1),
            "default_charge": (0, 0),
            "default_spin_multiplicity": (1, 1),
        }
    )
    return (
        UMAModel(config, device="cpu", validate_inputs=validate_inputs).eval().requires_grad_(False)
    )


def _single_system_batch(batch):
    changed = {name: value.clone() for name, value in batch.items()}
    for key in ("atomic_numbers", "positions", "batch_idx"):
        changed[key] = changed[key][:3].clone()
    changed["batch_ptr"] = torch.tensor([0, 3], dtype=torch.int32)
    changed["edge_index"] = changed["edge_index"][:, :6].clone()
    changed["charge"], changed["spin"] = changed["charge"][:1], changed["spin"][:1]
    return changed


def test_rebind_query_classifies_routes_without_packing_binding_or_rng_mutation(
    fake_backend, monkeypatch
):
    import random

    import numpy as np

    from nvalchemi_models.models.uma._kernels import conv1

    batch = _batch()
    bound = _bound(_execution(_two_task_model(validate_inputs=True)), batch)
    owner = bound._call_model
    runtime, signature, pairs, head = (
        owner.runtime,
        owner.runtime.signature,
        owner.runtime.pairs,
        owner.runtime.head,
    )
    metadata_key, metadata_refs = owner._metadata_key, owner._metadata_refs

    def forbidden(*args, **kwargs):
        pytest.fail("rebind query must not prepare or bind routes")

    monkeypatch.setattr(conv1, "prepare_uma_conv1", forbidden)
    monkeypatch.setattr(type(owner.packs), "_bind_optimized_execution", forbidden)
    python_rng, numpy_rng, torch_rng = (
        random.getstate(),
        np.random.get_state(),
        torch.get_rng_state(),
    )
    equivalent = {name: value.clone() for name, value in batch.items()}
    assert owner._requires_optimized_rebind(equivalent) is False
    expanded = dict(equivalent)
    expanded["atomic_numbers"] = torch.cat(
        (batch["atomic_numbers"][:3].repeat(2), batch["atomic_numbers"][3:].repeat(2))
    )
    expanded["positions"] = torch.cat(
        (batch["positions"][:3].repeat(2, 1), batch["positions"][3:].repeat(2, 1))
    )
    expanded["batch_idx"] = torch.tensor([0] * 6 + [1] * 4, dtype=torch.int32)
    expanded["batch_ptr"] = torch.tensor([0, 6, 10], dtype=torch.int32)
    expanded["edge_index"] = torch.empty((2, 0), dtype=torch.int32)
    assert owner._requires_optimized_rebind(expanded) is False
    for field in ("atomic_numbers", "charge", "spin", "task_index"):
        changed = {name: value.clone() for name, value in batch.items()}
        if field == "atomic_numbers":
            changed[field][0] = 2
        else:
            changed[field] += 1
        assert owner._requires_optimized_rebind(changed) is True
    assert owner._requires_optimized_rebind(_single_system_batch(batch)) is True
    reordered = {name: value.clone() for name, value in batch.items()}
    order = torch.tensor([3, 4, 0, 1, 2])
    for field in ("atomic_numbers", "positions"):
        reordered[field] = reordered[field][order]
    for field in ("charge", "spin"):
        reordered[field] = reordered[field].flip(0)
    reordered["batch_idx"] = torch.tensor([0, 0, 1, 1, 1], dtype=torch.int32)
    reordered["batch_ptr"] = torch.tensor([0, 2, 5], dtype=torch.int32)
    reordered["edge_index"] = torch.empty((2, 0), dtype=torch.int32)
    assert owner._requires_optimized_rebind(reordered) is True
    assert owner.runtime is runtime and runtime.signature is signature
    assert runtime.pairs is pairs and runtime.head is head
    assert owner._metadata_key is metadata_key and owner._metadata_refs is metadata_refs
    bound.validate_state()
    assert random.getstate() == python_rng
    actual_numpy = np.random.get_state()
    assert actual_numpy[0] == numpy_rng[0] and actual_numpy[2:] == numpy_rng[2:]
    np.testing.assert_array_equal(actual_numpy[1], numpy_rng[1])
    assert torch.equal(torch.get_rng_state(), torch_rng)


def test_rebind_query_rejects_invalid_conditioning_and_presence_before_preparation(
    fake_backend, monkeypatch
):
    from nvalchemi_models.models.uma._kernels import conv1

    batch = _batch()
    bound = _bound(_execution(), batch)
    owner = bound._call_model
    original_signature = owner.runtime.signature

    def forbidden(*args, **kwargs):
        pytest.fail("invalid rebind query reached route preparation")

    monkeypatch.setattr(conv1, "prepare_uma_conv1", forbidden)
    for field in ("charge", "spin"):
        for value in (0.25, float("nan"), float("inf"), float(2**63)):
            changed = {**batch, field: torch.tensor([value, 0.0])}
            with pytest.raises((ValueError, RuntimeError), match="integral|finite|range"):
                owner._requires_optimized_rebind(changed)
        changed = dict(batch)
        changed.pop(field)
        with pytest.raises(ValueError, match="presence"):
            owner._requires_optimized_rebind(changed)
    invalid_indices = {**batch, "edge_index": batch["edge_index"].long().clone()}
    invalid_indices["edge_index"][0, 0] = 2**32 + 1
    with pytest.raises((ValueError, RuntimeError), match="range|indices"):
        owner._requires_optimized_rebind(invalid_indices)
    assert owner.runtime.signature is original_signature
    bound.validate_state()


def test_rebind_query_rejects_merged_conditioning_changes(fake_backend):
    batch = _single_system_batch(_batch())
    source = _two_task_model(validate_inputs=True).merge_mole(
        atomic_numbers=batch["atomic_numbers"],
        charge=batch["charge"][0],
        spin=batch["spin"][0],
        task_index=batch["task_index"],
    )
    bound = _bound(_execution(source), batch)
    for field in ("atomic_numbers", "charge", "spin", "task_index"):
        changed = {name: value.clone() for name, value in batch.items()}
        if field == "atomic_numbers":
            changed[field][0] = 2
        else:
            changed[field] += 1
        with pytest.raises(ValueError, match="merged.*conditioning"):
            bound._call_model._requires_optimized_rebind(changed)
    assert bound._call_model._requires_optimized_rebind(batch) is False
    bound.validate_state()


def test_rebind_geometry_mode_change_rejected_before_binding(
    fake_backend, host_compiler, monkeypatch
):
    execution = _execution()
    batch = _batch()
    predictor = make_predictor(execution, batch, PotentialRequest(("energy",)))
    expected = predictor(batch)["energy"]
    owner = _active_runner(predictor)._model
    changed = dict(batch)
    positions = changed.pop("positions")
    changed["edge_vectors"] = positions[batch["edge_index"][0]] - positions[batch["edge_index"][1]]
    changed["charge"] = batch["charge"] + 1

    def forbidden(*args, **kwargs):
        pytest.fail("geometry mode change reached replacement binding")

    monkeypatch.setattr(type(execution._call_model), "_bind_optimized_execution", forbidden)
    with pytest.raises(ValueError, match="geometry|constructor|positions"):
        predictor(changed)
    assert _active_runner(predictor)._model is owner
    torch.testing.assert_close(predictor(batch)["energy"], expected, atol=0, rtol=0)
