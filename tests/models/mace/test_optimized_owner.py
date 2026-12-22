# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU ownership/graph contracts; CUDA pack builders are isolated test doubles."""

from __future__ import annotations

import copy
import importlib
import sys
from dataclasses import dataclass, replace
from types import ModuleType, SimpleNamespace

import pytest
import torch

import nvalchemi_models.compilation as compilation
import nvalchemi_models.runners as runners
from nvalchemi_models._kernels.fastf32.linear._validation import (
    _check_parameter_binding,
    _parameter_binding_metadata,
)
from nvalchemi_models.execution import (
    _registered_tensors,
    _specialized_execution_for_compilation,
    prepare_execution,
)
from nvalchemi_models.geometry import coo_geometry
from nvalchemi_models.potentials import PotentialRequest
from nvalchemi_models.runners import make_predictor
from tests.contracts.test_optimized_execution import _batch
from tests.contracts.test_prepared_execution import _GeometryToyModel


@dataclass
class _Pack:
    tensor: torch.Tensor

    def __call__(self, value):
        return value * self.tensor


@torch.library.custom_op("mace_owner_test::guarded_pack", mutates_args=())
def _guarded_pack(value: torch.Tensor, weight: torch.Tensor, metadata: list[int]) -> torch.Tensor:
    _check_parameter_binding(
        weight, None, metadata, [], input_width=1, output_width=1, device=value.device
    )
    return value * weight


@_guarded_pack.register_fake
def _guarded_pack_fake(value, weight, metadata):
    return value * weight


def _guarded_pack_setup(ctx, inputs, output):
    ctx.save_for_backward(inputs[1])


def _guarded_pack_backward(ctx, grad):
    return grad * ctx.saved_tensors[0], None, None


_guarded_pack.register_autograd(_guarded_pack_backward, setup_context=_guarded_pack_setup)


@dataclass
class _GuardedPack:
    weight: torch.Tensor
    metadata: tuple[int, ...]

    def __call__(self, value):
        return _guarded_pack(value, self.weight, list(self.metadata))


@dataclass
class _Prepared:
    atomic_numbers: torch.Tensor
    batch_idx: torch.Tensor
    num_graphs: int


class _Native(_GeometryToyModel):
    def __init__(self):
        super().__init__()
        # Exercise the native conversion opt-in with the existing int64 raw
        # fixtures; binding still validates the untouched caller tensors first.
        self._spec = replace(
            self.spec,
            tensors={
                name: replace(declaration, convertible_dtypes=("int",))
                if declaration.native_dtype == torch.int32
                else declaration
                for name, declaration in self.spec.tensors.items()
            },
        )

    def _prepare_optimized_execution(self, *, example_inputs):
        from nvalchemi_models.models.mace._backends.fastf32.execution import prepare_optimized_mace

        return prepare_optimized_mace(self, example_inputs=example_inputs)

    def _prepare_inputs(self, atomic_numbers, batch_idx, num_graphs):
        return _Prepared(atomic_numbers=atomic_numbers, batch_idx=batch_idx, num_graphs=num_graphs)

    def _forward_impl(self, edges, prepared, vectors, distances=None, **options):
        assert options["_fastf32_system_plan"].rows == prepared.atomic_numbers.numel()
        assert options["_fastf32_pair_features"]
        atom_energy = self._fastf32_plan(vectors.square().sum()) + self.offset
        return atom_energy.expand(prepared.atomic_numbers.numel()), atom_energy.reshape(1)


class _StatefulNative(_Native):
    def __init__(self):
        super().__init__()
        self.register_buffer("matrix", torch.arange(4.0).reshape(2, 2))
        self.child = torch.nn.Identity()


class _RichStatefulNative(_StatefulNative):
    construction_count = 0

    def __init__(self):
        super().__init__()
        self.matrix.data = torch.rand(2, 3).t()
        self.register_buffer("matrix_alias", self.matrix, persistent=False)

    @classmethod
    def from_construction(cls, construction, *, device=None, validate_inputs=False):
        cls.construction_count += 1
        return super().from_construction(
            construction, device=device, validate_inputs=validate_inputs
        )


def _reconstruction_tensor(record, name):
    return next(tensor for _, tensor_name, tensor in record.tensors if tensor_name == name)


def _replace_reconstruction_tensor(record, name, tensor):
    object.__setattr__(
        record,
        "tensors",
        tuple(
            (kind, tensor_name, tensor if tensor_name == name else value)
            for kind, tensor_name, value in record.tensors
        ),
    )


@pytest.fixture
def backend(monkeypatch):
    torch._dynamo.reset()
    name = "nvalchemi_models.models.mace._backends.fastf32.execution"
    assert importlib.util.find_spec(name) is not None, "MACE optimized owner is missing"
    owner = importlib.import_module(name)
    monkeypatch.setattr(owner, "derive_mace_spec", lambda model: object())

    def install_base(model, *, mace_spec):
        model._fastf32_plan = _Pack(model.scale.detach().clone())
        return SimpleNamespace(backend="test.bf16x6")

    monkeypatch.setattr(owner, "_install_fastf32_from_spec", install_base)
    monkeypatch.setattr(
        owner,
        "_install_fastf32_mpa_if_compatible",
        lambda model, **kwargs: SimpleNamespace(
            backend="mace_mpa_fastf32",
            architecture="sm90",
            reciprocal_radial_backend="test.fp32",
            pair_vjp_backend="test.fp32",
            exact_k64_backend="test.bf16x6",
            tensor_product_backend="test.fp32",
            reciprocal_features_backend="test.fp32",
            full_radial_backend="test.bf16x6",
            hidden_radial_backend=None,
            symmetric_contraction_backend="test.fp32",
            i1_forward_backend="test.fp32",
            pair_feature_weight_vjp_backend="test.fp32",
            pair_feature_node_edge_vjp_backend="test.fp32",
        ),
    )

    def bind(model, atomic_numbers):
        return SimpleNamespace(
            rows=atomic_numbers.numel(),
            atomic_numbers=atomic_numbers,
            bound_skips=(_Pack(atomic_numbers.clone()),),
            model=model,
        )

    def validate(model, plan, atomic_numbers):
        if model is not plan.model or not torch.equal(atomic_numbers, plan.atomic_numbers):
            raise RuntimeError("bound species changed")

    monkeypatch.setattr(owner, "bind_fastf32_system", bind)
    monkeypatch.setattr(owner, "validate_fastf32_system_plan", validate)
    yield owner
    torch._dynamo.reset()


def _prepare(*, validate_inputs=False):
    execution = prepare_execution(_Native().eval(), mode="optimized", state="specialized")
    execution._call_model.validate_inputs = validate_inputs
    return execution


def test_registered_static_packs_and_independent_predictor_bindings(backend):
    execution = _prepare(validate_inputs=True)
    a = make_predictor(
        execution, _batch(1), PotentialRequest(("energy", "forces")), auto_convert_inputs=True
    )
    b = make_predictor(
        execution, _batch(8), PotentialRequest(("energy", "forces")), auto_convert_inputs=True
    )
    assert a._model is not b._model
    assert a._model.packs is b._model.packs is execution._call_model
    assert a._model.system_plan is not b._model.system_plan
    packed_tensor = a._model.packs.model._fastf32_plan.tensor
    assert any(value is packed_tensor for value in a._model.buffers())
    assert not hasattr(a._model.packs.model, "system_plan")
    assert a.report.operations[0].selected == "mace_mpa_fastf32.sm90"
    assert "BF16x6" in a.report.numerical_policy
    assert not a.report.derivatives.parameter_gradients
    assert not a.report.derivatives.force_stress_parameter_gradients
    outputs = a(_batch())
    assert all(not value.requires_grad and value.grad_fn is None for value in outputs.values())
    with pytest.raises(ValueError, match="specialized|parameter|training"):
        runners.make_training_runner(execution, _batch(), PotentialRequest(("energy", "forces")))
    torch.testing.assert_close(a(_batch())["energy"], b(_batch(8))["energy"])
    with pytest.raises((ValueError, RuntimeError), match="species|ordering"):
        a(_batch(8))


def test_raw_graph_pairing_is_live_and_before_geometry(backend):
    predictor = make_predictor(
        _prepare(), _batch(), PotentialRequest(("energy", "forces")), auto_convert_inputs=True
    )
    batch = _batch()
    reversed_order = {**batch, "edge_index": batch["edge_index"].flip(1)}
    transformed = predictor._model._prepare_optimized_batch(reversed_order)
    assert transformed["edge_index"].tolist() == [[0, 1], [1, 0]]
    assert transformed["edge_index"].dtype == torch.int32
    assert batch["edge_index"].dtype == torch.int64
    repeated = {**batch, "edge_index": batch["edge_index"].repeat(1, 2)}
    assert predictor._model._prepare_optimized_batch(repeated)["edge_index"].shape[1] == 4
    one, two = predictor(batch), predictor(repeated)
    scale = predictor._model.packs.model.scale
    torch.testing.assert_close(two["energy"] - one["energy"], 2 * scale.reshape(1, 1))
    torch.testing.assert_close(two["forces"], 2 * one["forces"])


@pytest.mark.parametrize("field", ("edge_vectors", "edge_distances"))
def test_independent_geometry_rejected_only_by_mace_owner(backend, field):
    with pytest.raises(ValueError, match="independent|positions"):
        make_predictor(
            _prepare(),
            {**_batch(), field: torch.ones(2, 3)},
            PotentialRequest(("energy",)),
            auto_convert_inputs=True,
        )


@pytest.mark.parametrize(
    "edges",
    (
        torch.empty((2, 0), dtype=torch.int64),
        torch.tensor([[0, 0], [1, 1]]),
        torch.tensor([[0, 1], [1, 0]]) + 2**32,
        torch.tensor([[0, -1], [1, 0]]),
    ),
)
def test_original_graph_invalid_before_narrowing_or_reconstruction(backend, edges):
    with pytest.raises((ValueError, RuntimeError), match="positive even|reciprocal|bounds|range"):
        make_predictor(
            _prepare(),
            {**_batch(), "edge_index": edges},
            PotentialRequest(("energy",)),
            auto_convert_inputs=True,
        )


@pytest.mark.parametrize("replay", (False, True), ids=("binding", "replay"))
def test_zero_edge_optimized_error_recommends_canonical_predictor(backend, replay):
    request = PotentialRequest(("energy",))
    batch = _batch()
    empty = {**batch, "edge_index": torch.empty((2, 0), dtype=torch.int32)}
    execution = _prepare()
    if replay:
        predictor = make_predictor(execution, batch, request, auto_convert_inputs=True)
    with pytest.raises(ValueError, match="zero-edge.*unsupported.*canonical"):
        if replay:
            predictor(empty)
        else:
            make_predictor(execution, empty, request, auto_convert_inputs=True)


@pytest.mark.parametrize("shift", (2**31, 2**32, -(2**31)))
def test_checked_reciprocal_images_are_checked_before_narrowing(backend, shift):
    batch = {
        **_batch(),
        "edge_shifts": torch.tensor([[shift, 0, 0], [-shift, 0, 0]], dtype=torch.int64),
    }
    with pytest.raises(ValueError, match="edge_shifts reciprocal"):
        _prepare()._call_model._bind_optimized_execution(
            example_batch=batch, request=PotentialRequest(("energy",))
        )


def test_periodic_self_edges_and_images_are_validated_on_original_graph(backend):
    batch = {
        **_batch(),
        "edge_index": torch.tensor([[0, 0], [0, 0]]),
        "edge_shifts": torch.tensor([[-1, 0, 0], [1, 0, 0]]),
    }
    bound = _prepare()._call_model._bind_optimized_execution(
        example_batch=batch, request=PotentialRequest(("energy",))
    )
    paired = bound._prepare_optimized_batch(batch)
    assert paired["edge_shifts"].tolist() == [[1, 0, 0], [-1, 0, 0]]
    with pytest.raises(ValueError, match="reciprocal"):
        _prepare()._call_model._bind_optimized_execution(
            example_batch={**batch, "edge_shifts": torch.zeros(2, 3, dtype=torch.int64)},
            request=PotentialRequest(("energy",)),
        )


def test_no_silent_partial_install(backend, monkeypatch):
    monkeypatch.setattr(backend, "_install_fastf32_mpa_if_compatible", lambda *a, **k: None)
    monkeypatch.setattr(
        backend,
        "_preflight_fastf32_mpa",
        lambda *a, **k: SimpleNamespace(reason=None),
        raising=False,
    )
    with pytest.raises(ValueError, match="complete|supported"):
        _prepare()


@pytest.mark.parametrize("missing", ("guard_module", "run"))
def test_public_optimized_setup_preserves_missing_cueq_capability_reason(
    backend, monkeypatch, missing
):
    import nvalchemi_models.models.mace._backends.fastf32.activation as activation
    from tests.models.mace.backends.fastf32.test_activation import _BaseFastF32Model

    spec = _BaseFastF32Model()._fastf32_mace_spec
    install_base = backend._install_fastf32_from_spec

    def install_host_base(model, *, mace_spec):
        object.__setattr__(model, "_fastf32_mace_spec", mace_spec)
        return install_base(model, mace_spec=mace_spec)

    monkeypatch.setattr(backend, "derive_mace_spec", lambda model: spec)
    monkeypatch.setattr(backend, "_install_fastf32_from_spec", install_host_base)
    monkeypatch.setattr(
        backend, "_install_fastf32_mpa_if_compatible", activation._install_fastf32_mpa_if_compatible
    )
    monkeypatch.setattr(
        backend, "_preflight_fastf32_mpa", activation._preflight_fastf32_mpa, raising=False
    )
    # Isolate unrelated CUDA/component qualification while retaining the real
    # installer, compatibility record, symmetric preflight, and API loader.
    monkeypatch.setattr(activation, "_validate_base_fastf32", lambda model: None)
    monkeypatch.setattr(activation, "_cheap_compatibility_reason", lambda *args: None)
    monkeypatch.setattr(activation, "_device_capability", lambda model: (9, 0))
    monkeypatch.setattr(
        activation,
        "_full_compatibility_reason",
        activation._symmetric_contraction_compatibility_reason,
    )
    package = ModuleType("cuequivariance_ops_torch")
    package.__path__ = []
    ext = ModuleType("cuequivariance_ops_torch._ext")
    ext.uniform_1d = SimpleNamespace(run=lambda *args: pytest.fail("native run executed"))
    guard = ModuleType("cuequivariance_ops_torch._sm107_guard")
    guard._require_rubin_build = lambda *args: pytest.fail("native guard executed")
    monkeypatch.setitem(sys.modules, "cuequivariance_ops_torch", package)
    monkeypatch.setitem(sys.modules, ext.__name__, ext)
    monkeypatch.setitem(sys.modules, guard.__name__, guard)
    if missing == "guard_module":
        monkeypatch.setitem(sys.modules, guard.__name__, None)
        expected = guard.__name__
    else:
        monkeypatch.delattr(ext.uniform_1d, "run")
        expected = "uniform_1d.run"
    source = _Native().eval()
    state_before = {name: tensor.clone() for name, tensor in source.state_dict().items()}

    with pytest.raises(ValueError) as error:
        prepare_execution(source, mode="optimized", state="specialized")

    assert "complete supported SM80/SM90 MPA stack" in str(error.value)
    assert "cuequivariance-ops-torch" in str(error.value)
    assert expected in str(error.value)
    assert not hasattr(source, "_fastf32_mace_spec")
    assert not hasattr(source, "_fastf32_plan")
    for name, tensor in source.state_dict().items():
        torch.testing.assert_close(tensor, state_before[name], rtol=0, atol=0)


def test_successful_public_optimized_setup_does_not_repeat_preflight(backend, monkeypatch):
    def unexpected_preflight(*args, **kwargs):
        pytest.fail("successful or warm execution must not repeat capability preflight")

    monkeypatch.setattr(backend, "_preflight_fastf32_mpa", unexpected_preflight, raising=False)
    predictor = make_predictor(
        _prepare(), _batch(), PotentialRequest(("energy",)), auto_convert_inputs=True
    )

    first = predictor(_batch())["energy"]
    second = predictor(_batch())["energy"]
    torch.testing.assert_close(first, second)


def test_explicit_audit_rejects_weight_and_derived_pack_mutations(backend):
    for mutate_pack in (False, True):
        predictor = make_predictor(
            _prepare(), _batch(), PotentialRequest(("energy",)), auto_convert_inputs=True
        )
        model = predictor._model.packs.model
        with torch.no_grad():
            (model._fastf32_plan.tensor if mutate_pack else model.scale).add_(1)
        with pytest.raises(RuntimeError, match="changed|modified"):
            predictor.validate_state()


def test_deepcopy_reprepares_and_rebinds_without_copying_plans(backend):
    predictor = make_predictor(
        _prepare(), _batch(), PotentialRequest(("energy",)), auto_convert_inputs=True
    )
    original = predictor._model
    duplicate = copy.deepcopy(predictor._prepared_execution)
    copied = duplicate._call_model
    assert copied is not original
    assert copied.packs.model is not original.packs.model
    assert copied.system_plan.model is copied.packs.model
    assert copied.system_plan.atomic_numbers is copied.atomic_numbers
    assert copied.packs.model.scale.data_ptr() != original.packs.model.scale.data_ptr()
    assert duplicate._operations["energy"].__self__ is copied
    copied._validate_optimized_state()
    copied._validate_optimized_batch(_batch())


def test_binding_failure_does_not_change_other_predictor(backend):
    execution = _prepare()
    predictor = make_predictor(
        execution, _batch(), PotentialRequest(("energy",)), auto_convert_inputs=True
    )
    expected = predictor(_batch())["energy"]
    with pytest.raises(ValueError):
        make_predictor(
            execution,
            {**_batch(), "edge_index": torch.zeros(2, 2, dtype=torch.int64)},
            PotentialRequest(("energy",)),
            auto_convert_inputs=True,
        )
    torch.testing.assert_close(predictor(_batch())["energy"], expected)


def test_bound_callable_schedule_tensors_are_registered(backend):
    predictor = make_predictor(
        _prepare(), _batch(), PotentialRequest(("energy",)), auto_convert_inputs=True
    )
    schedule = predictor._model.system_plan.bound_skips[0].tensor
    assert any(value is schedule for value in predictor._model.buffers())


@pytest.mark.parametrize(
    "validate_inputs", (False, True), ids=("diagnostics-off", "diagnostics-on")
)
def test_omitted_batch_pointer_and_none_system_count_keep_fixed_predictor(backend, validate_inputs):
    batch = _batch()
    batch.pop("batch_ptr")
    predictor = make_predictor(
        _prepare(validate_inputs=validate_inputs),
        batch,
        PotentialRequest(("energy",)),
        auto_convert_inputs=True,
    )
    assert predictor._model.batch_ptr.tolist() == [0, 2]
    live = {**batch, "num_systems": None}
    predictor(live)
    predictor(live)
    assert predictor._model.batch_ptr.tolist() == [0, 2]
    with pytest.raises(TypeError, match="batch_ptr must be an int32 or int64 tensor"):
        predictor({**live, "batch_ptr": None})


def test_int32_hot_path_uses_metadata_not_value_synchronization(backend, monkeypatch):
    batch = {
        key: value.to(torch.int32) if not value.is_floating_point() else value
        for key, value in _batch().items()
    }
    predictor = make_predictor(
        _prepare(), batch, PotentialRequest(("energy",)), auto_convert_inputs=True
    )

    def forbidden(*args, **kwargs):
        raise AssertionError("hot-path tensor value synchronization")

    monkeypatch.setattr(backend, "validate_fastf32_system_plan", forbidden)
    monkeypatch.setattr(torch.Tensor, "__bool__", forbidden)
    monkeypatch.setattr(torch, "equal", forbidden)
    predictor._model._validate_optimized_batch(batch)


@pytest.mark.parametrize("dtype", (torch.int32, torch.int64))
def test_trusted_replacement_metadata_uses_owned_buffers_without_value_reads(
    backend, monkeypatch, dtype
):
    batch = {
        name: value.to(dtype) if not value.is_floating_point() else value
        for name, value in _batch().items()
    }
    owner = _prepare()._call_model._bind_optimized_execution(
        example_batch=batch, request=PotentialRequest(("energy",))
    )
    live = {name: value.clone() for name, value in batch.items()}

    def forbidden(*args, **kwargs):
        raise AssertionError("trusted validation read tensor values")

    monkeypatch.setattr(torch.Tensor, "__bool__", forbidden)
    monkeypatch.setattr(torch, "equal", forbidden)
    owner._validate_optimized_batch(live)
    transformed = owner._prepare_optimized_batch(live)
    for name in ("atomic_numbers", "batch_idx", "batch_ptr"):
        assert transformed[name] is getattr(owner, name)
    assert transformed["edge_index"].dtype == torch.int32


@pytest.mark.parametrize("reuse_inputs", (False, True))
def test_live_input_validation_does_not_audit_immutable_system_plan(
    backend, monkeypatch, reuse_inputs
):
    batch = _batch()
    owner = _prepare()._call_model._bind_optimized_execution(
        example_batch=batch, request=PotentialRequest(("energy",))
    )

    def immutable_plan_audit_is_not_input_validation(*args):
        raise AssertionError("live input validation audited an immutable system plan")

    monkeypatch.setattr(
        backend, "validate_fastf32_system_plan", immutable_plan_audit_is_not_input_validation
    )
    for count in (1, 2, 3):
        live = batch if reuse_inputs else {name: value.clone() for name, value in batch.items()}
        live = {**live, "edge_index": live["edge_index"].flip(1).repeat(1, count)}
        owner._validate_optimized_batch(live)


@pytest.mark.parametrize("field", ("atomic_numbers", "batch_idx", "batch_ptr"))
@pytest.mark.parametrize("reuse_inputs", (False, True))
def test_live_input_validation_rejects_changed_species_order_or_partition(
    backend, field, reuse_inputs
):
    batch = {**_batch(), "atomic_numbers": torch.tensor([1, 8], dtype=torch.int32)}
    owner = _prepare(validate_inputs=not reuse_inputs)._call_model._bind_optimized_execution(
        example_batch=batch, request=PotentialRequest(("energy",))
    )
    live = batch if reuse_inputs else {name: value.clone() for name, value in batch.items()}
    if field == "atomic_numbers":
        live[field].copy_(torch.tensor([8, 1], dtype=live[field].dtype))
    else:
        live[field][1] = 1
    with pytest.raises((ValueError, RuntimeError), match="species|ordering"):
        owner._validate_optimized_batch(live)


@pytest.mark.parametrize("bound", (False, True))
@pytest.mark.parametrize("cuda_autocast", (False, True))
def test_optimized_context_checks_cuda_autocast_without_scanning_state(
    backend, monkeypatch, bound, cuda_autocast
):
    owner = _prepare()._call_model
    if bound:
        owner = owner._bind_optimized_execution(
            example_batch=_batch(), request=PotentialRequest(("energy",))
        )

    def immutable_state_scan_is_not_context_validation(*args, **kwargs):
        raise AssertionError("context validation scanned immutable state")

    def autocast_enabled(device_type):
        assert device_type == "cuda"
        return cuda_autocast

    monkeypatch.setattr(torch, "is_autocast_enabled", autocast_enabled)
    monkeypatch.setattr(torch.nn.Module, "modules", immutable_state_scan_is_not_context_validation)
    monkeypatch.setattr(
        backend, "validate_fastf32_system_plan", immutable_state_scan_is_not_context_validation
    )
    if cuda_autocast:
        with pytest.raises(RuntimeError, match="CUDA autocast is unsupported"):
            owner._validate_optimized_context()
    else:
        owner._validate_optimized_context()


def test_normal_prediction_does_not_audit_fixed_owner_or_system_plan(backend, monkeypatch):
    predictor = make_predictor(
        _prepare(), _batch(), PotentialRequest(("energy", "forces")), auto_convert_inputs=True
    )
    expected = predictor(_batch())

    def immutable_audit_is_not_a_prediction(*args, **kwargs):
        raise AssertionError("normal prediction audited fixed prepared state")

    for owner in (predictor._model, predictor._model.packs):
        monkeypatch.setattr(owner, "_validate_optimized_state", immutable_audit_is_not_a_prediction)
        monkeypatch.setattr(
            owner, "_validate_optimized_extra_state", immutable_audit_is_not_a_prediction
        )
    for owner in (predictor._model, predictor._model.packs, predictor._model.packs.model):
        for name in ("modules", "named_modules", "named_parameters", "named_buffers"):
            monkeypatch.setattr(owner, name, immutable_audit_is_not_a_prediction)
    monkeypatch.setattr(
        backend, "validate_fastf32_system_plan", immutable_audit_is_not_a_prediction
    )
    actual = predictor(_batch())
    for key in expected:
        torch.testing.assert_close(actual[key], expected[key])


@pytest.mark.parametrize("complete", (False, True))
@pytest.mark.parametrize("pointer_guard", (False, True))
def test_real_compiler_owns_packs_and_pairs_dynamic_graph_once(
    backend, monkeypatch, complete, pointer_guard
):
    if pointer_guard:

        def install_guarded(model, *, mace_spec):
            model._fastf32_plan = _GuardedPack(
                model.scale, _parameter_binding_metadata(model.scale)
            )
            return SimpleNamespace(backend="test.actual_core_pointer_guard")

        monkeypatch.setattr(backend, "_install_fastf32_from_spec", install_guarded)
    execution = _prepare()
    execution._call_model.canonical_transforms = replace(
        execution._call_model.canonical_transforms,
        compilation=True,
        fullgraph_forward_required=True,
        fullgraph_derivatives_required=True,
    )
    monkeypatch.setattr(
        runners,
        "create_compiled_runner",
        lambda model, preserve_setup_rng=False, **kw: torch.compile(
            model, backend="eager", dynamic=True, **kw
        ),
    )
    monkeypatch.setattr(compilation, "create_compiled_runner", lambda graph, **kw: graph)
    batch = _batch()
    predictor = make_predictor(
        execution,
        batch,
        PotentialRequest(("energy", "forces")),
        compile_derivatives=complete,
        auto_convert_inputs=True,
    )
    for count in (1, 2, 3):
        changed = {**batch, "edge_index": batch["edge_index"].flip(1).repeat(1, count)}
        result = predictor(changed)
        scale = execution._call_model.model.scale
        offset = execution._call_model.model.offset
        torch.testing.assert_close(result["energy"], (2 * count * scale + offset).reshape(1, 1))
        torch.testing.assert_close(
            result["forces"], count * scale * torch.tensor([[4.0, 0.0, 0.0], [-4.0, 0.0, 0.0]])
        )
    with monkeypatch.context() as warm:

        def immutable_audit_is_not_a_compiled_replay(*args, **kwargs):
            raise AssertionError("compiled replay audited fixed prepared state")

        warm.setattr(
            backend, "validate_fastf32_system_plan", immutable_audit_is_not_a_compiled_replay
        )
        for owner in (predictor._model, predictor._model.packs):
            warm.setattr(
                owner, "_validate_optimized_state", immutable_audit_is_not_a_compiled_replay
            )
            warm.setattr(
                owner, "_validate_optimized_extra_state", immutable_audit_is_not_a_compiled_replay
            )
        predictor(batch)
    with torch.no_grad():
        execution._call_model.model.scale.add_(1)
    with pytest.raises(RuntimeError, match="changed"):
        predictor.validate_state()


def test_diagnostic_reciprocity_and_source_versions_not_bypassed(backend):
    execution = _prepare()
    execution._call_model.validate_inputs = True
    batch = _batch()
    predictor = make_predictor(
        execution, batch, PotentialRequest(("energy",)), auto_convert_inputs=True
    )
    invalid = {**batch, "edge_index": torch.tensor([[0, 0], [1, 1]], dtype=torch.int32)}
    with pytest.raises(ValueError, match="reciprocal"):
        predictor(invalid)
    with torch.no_grad():
        batch["atomic_numbers"].add_(1)
    with pytest.raises(RuntimeError, match="changed"):
        predictor(batch)


def test_explicit_audit_rejects_replaced_plan(backend):
    predictor = make_predictor(
        _prepare(), _batch(), PotentialRequest(("energy",)), auto_convert_inputs=True
    )
    predictor._model.packs.model._fastf32_plan = _Pack(torch.tensor(20.0))
    with pytest.raises(RuntimeError, match="changed|ownership"):
        predictor.validate_state()


@pytest.mark.parametrize(
    "mutation",
    (
        "version",
        "storage",
        "replacement",
        "layout",
        "requires_grad",
        "module_mode",
        "module_replacement",
        "structure",
        "parameter_alias",
        "buffer_alias",
        "module_alias",
    ),
)
def test_static_model_guard_rejects_state_changes(backend, mutation):
    owner = prepare_execution(
        _StatefulNative().eval(), mode="optimized", state="specialized"
    )._call_model
    model = owner.model
    owner._validate_optimized_state()
    with torch.no_grad():
        if mutation == "version":
            model.matrix.add_(1)
        elif mutation == "storage":
            model.matrix.data = model.matrix.clone()
        elif mutation == "replacement":
            model.matrix = model.matrix.clone()
        elif mutation == "layout":
            model.matrix.data = model.matrix.t()
        elif mutation == "requires_grad":
            model.scale.requires_grad_(not model.scale.requires_grad)
        elif mutation == "module_mode":
            model.child.training = True
        elif mutation == "module_replacement":
            model.child = torch.nn.Identity().eval()
        elif mutation == "structure":
            model.register_buffer("new_state", torch.tensor(0.0))
        elif mutation == "parameter_alias":
            model.register_parameter("scale_alias", model.scale)
        elif mutation == "buffer_alias":
            model.register_buffer("matrix_alias", model.matrix)
        elif mutation == "module_alias":
            model.child_alias = model.child
    with pytest.raises(RuntimeError, match="captured weights"):
        owner._validate_optimized_state()


@pytest.mark.parametrize("mutation", ("version", "storage", "layout", "replacement"))
def test_reconstruction_record_guard_rejects_host_state_changes(backend, mutation):
    owner = prepare_execution(
        _StatefulNative().eval(), mode="optimized", state="specialized"
    )._call_model
    reconstruction = owner._reconstruction
    matrix = _reconstruction_tensor(reconstruction, "matrix")
    assert matrix.device.type == "cpu"
    with torch.no_grad():
        if mutation == "version":
            matrix.add_(1)
        elif mutation == "storage":
            matrix.data = matrix.clone()
        elif mutation == "layout":
            matrix.data = matrix.t()
        else:
            _replace_reconstruction_tensor(reconstruction, "matrix", matrix.clone())
    with pytest.raises(RuntimeError, match="canonical reconstruction snapshot changed"):
        owner._validate_optimized_state()


def test_reconstruction_record_guard_rejects_typed_record_replacement(backend):
    owner = prepare_execution(
        _StatefulNative().eval(), mode="optimized", state="specialized"
    )._call_model
    owner._reconstruction = replace(
        owner._reconstruction, construction=copy.deepcopy(owner._reconstruction.construction)
    )
    with pytest.raises(RuntimeError, match="canonical reconstruction snapshot changed"):
        owner._validate_optimized_state()


def test_reconstruction_record_guard_rejects_changed_typed_construction(backend):
    owner = prepare_execution(
        _StatefulNative().eval(), mode="optimized", state="specialized"
    )._call_model
    object.__setattr__(owner._reconstruction.construction, "version", 2)
    with pytest.raises(RuntimeError, match="canonical reconstruction snapshot changed"):
        owner._validate_optimized_state()


def test_reconstruction_capture_and_restore_preserve_rich_host_state(backend, monkeypatch):
    _RichStatefulNative.construction_count = 0
    captured = []
    capture = backend._MACEReconstruction.capture

    def capture_once(cls, model):
        captured.append(model)
        return capture(model)

    monkeypatch.setattr(backend._MACEReconstruction, "capture", classmethod(capture_once))
    install_base = backend._install_fastf32_from_spec

    def verify_capture_precedes_install(model, *, mace_spec):
        installed_models.append(model)
        assert model.child.training
        if len(installed_models) == 1:
            assert captured == [model]
        else:
            assert captured == [installed_models[0]]
        return install_base(model, mace_spec=mace_spec)

    monkeypatch.setattr(backend, "_install_fastf32_from_spec", verify_capture_precedes_install)
    installed_models = []
    source = _RichStatefulNative().eval()
    source.child.training = True
    source.offset.fill_(7.5)
    source.matrix.copy_(torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]))
    execution = prepare_execution(source, mode="optimized", state="specialized")
    packs = execution._call_model
    record = packs._reconstruction

    assert captured == [packs.model]
    assert execution._canonical_model is source
    assert _RichStatefulNative.construction_count == 1
    assert record.model_type is type(packs.model)
    assert record.construction == packs.model.export_construction()
    assert all(tensor.device.type == "cpu" for _, _, tensor in record.tensors)
    assert record.tensor_devices == tuple(
        tensor.device for _, _, tensor in _registered_tensors(packs.model)
    )
    owned_tensor_ids = {id(tensor) for _, _, tensor in _registered_tensors(packs.model)}
    assert owned_tensor_ids.isdisjoint(id(tensor) for _, _, tensor in record.tensors)
    assert "offset" not in source.state_dict()
    recorded_matrix = _reconstruction_tensor(record, "matrix")
    recorded_alias = _reconstruction_tensor(record, "matrix_alias")
    assert recorded_matrix is recorded_alias
    assert recorded_matrix.stride() == (1, 3)
    assert recorded_matrix.data_ptr() != packs.model.matrix.data_ptr()
    torch.testing.assert_close(_reconstruction_tensor(record, "offset"), source.offset)

    construction_count = _RichStatefulNative.construction_count
    rng_before = torch.random.get_rng_state()
    duplicate = copy.deepcopy(packs)
    assert torch.equal(torch.random.get_rng_state(), rng_before)
    assert _RichStatefulNative.construction_count == construction_count + 1
    assert captured == [packs.model]
    assert duplicate.model is not packs.model
    assert duplicate._reconstruction is not record
    assert duplicate._reconstruction.construction == record.construction
    duplicate_matrix = _reconstruction_tensor(duplicate._reconstruction, "matrix")
    assert duplicate_matrix is _reconstruction_tensor(duplicate._reconstruction, "matrix_alias")
    assert duplicate_matrix is not recorded_matrix
    assert duplicate_matrix.data_ptr() != recorded_matrix.data_ptr()
    assert duplicate.model.matrix is duplicate.model.matrix_alias
    assert duplicate.model.matrix.stride() == (1, 3)
    torch.testing.assert_close(duplicate.model.matrix, source.matrix)
    torch.testing.assert_close(duplicate.model.offset, source.offset)
    assert duplicate.model.training is False
    assert duplicate.model.child.training is False
    assert duplicate._reconstruction.module_modes[-1][2] is True

    # The model alias inside a copied container must resolve to the rebuilt model.
    duplicate_owner, duplicate_model = copy.deepcopy([packs, packs.model])
    assert duplicate_model is duplicate_owner.model


@pytest.mark.parametrize("mutation", ("version", "storage", "replacement", "layout", "alias"))
def test_bound_owner_guard_rejects_binding_buffer_changes(backend, mutation):
    owner = _prepare()._call_model._bind_optimized_execution(
        example_batch=_batch(), request=PotentialRequest(("energy",))
    )
    owner._validate_optimized_state()
    with torch.no_grad():
        if mutation == "version":
            owner.atomic_numbers.add_(1)
        elif mutation == "storage":
            owner.atomic_numbers.data = owner.atomic_numbers.clone()
        elif mutation == "replacement":
            owner.atomic_numbers = owner.atomic_numbers.clone()
        elif mutation == "layout":
            owner.atomic_numbers.data = owner.atomic_numbers.as_strided((2,), (0,))
        elif mutation == "alias":
            owner.register_buffer("atomic_numbers_alias", owner.atomic_numbers)
    with pytest.raises(RuntimeError, match="predictor binding state changed"):
        owner._validate_optimized_state()


def test_deepcopy_guards_follow_rebuilt_owners_not_original_state(backend):
    original = _prepare()._call_model._bind_optimized_execution(
        example_batch=_batch(), request=PotentialRequest(("energy",))
    )
    duplicate = copy.deepcopy(original)
    with torch.no_grad():
        original.atomic_numbers.add_(1)
        original.packs.model.scale.add_(1)
        _reconstruction_tensor(original.packs._reconstruction, "scale").add_(1)
    duplicate._validate_optimized_state()
    duplicate._validate_optimized_batch(_batch())
    with torch.no_grad():
        _reconstruction_tensor(duplicate.packs._reconstruction, "scale").add_(1)
    with pytest.raises(RuntimeError, match="canonical reconstruction snapshot changed"):
        duplicate._validate_optimized_state()


def test_internal_common_guard_uses_extra_hook_instead_of_full_owner_guard(backend, monkeypatch):
    predictor = make_predictor(
        _prepare(), _batch(), PotentialRequest(("energy",)), auto_convert_inputs=True
    )
    owner = predictor._model

    def redundant_full_guard(*args):
        raise AssertionError(
            "common validation must not repeat full family registered-state checks"
        )

    monkeypatch.setattr(type(owner), "_validate_optimized_state", redundant_full_guard)
    monkeypatch.setattr(type(owner.packs), "_validate_optimized_state", redundant_full_guard)
    monkeypatch.setattr(owner._state_guard, "matches", redundant_full_guard)
    monkeypatch.setattr(owner.packs._state_guard, "matches", redundant_full_guard)
    predictor._prepared_execution._validate_current_state()


@pytest.mark.parametrize("where", ("model", "pack", "binding"))
@pytest.mark.parametrize("mutation", ("version", "storage", "replacement", "shape", "alias"))
def test_prepared_owner_combined_common_extra_guards_preserve_mutation_detection(
    backend, where, mutation
):
    execution = prepare_execution(_StatefulNative().eval(), mode="optimized", state="specialized")
    predictor = make_predictor(
        execution, _batch(), PotentialRequest(("energy",)), auto_convert_inputs=True
    )
    owner = predictor._model
    if where == "model":
        module, name = owner.packs.model, "matrix"
    elif where == "pack":
        module = owner.packs
        packed = owner.packs.model._fastf32_plan.tensor
        name = next(key for key, tensor in module._buffers.items() if tensor is packed)
    else:
        module, name = owner, "atomic_numbers"
    value = getattr(module, name)
    with torch.no_grad():
        if mutation == "version":
            value.add_(1)
        elif mutation == "storage":
            value.data = value.clone()
        elif mutation == "replacement":
            setattr(module, name, value.clone())
        elif mutation == "shape":
            value.data = value.reshape(-1, 1)
        else:
            module.register_buffer("new_alias", value)
    with pytest.raises(RuntimeError, match="changed|ownership"):
        predictor.validate_state()


def test_prepared_extra_hook_keeps_adapter_and_plan_guards(backend, monkeypatch):
    predictor = make_predictor(
        _prepare(), _batch(), PotentialRequest(("energy",)), auto_convert_inputs=True
    )
    owner = predictor._model

    def fail_adapter():
        raise RuntimeError("adapter sentinel")

    monkeypatch.setattr(owner.packs.model, "_validate_prepared_state", fail_adapter, raising=False)
    with pytest.raises(RuntimeError, match="adapter sentinel"):
        predictor.validate_state()
    monkeypatch.delattr(owner.packs.model, "_validate_prepared_state")
    owner.system_plan = copy.copy(owner.system_plan)
    with pytest.raises(RuntimeError, match="system plan ownership"):
        predictor.validate_state()


@pytest.mark.parametrize("mutation", ("storage", "shape"))
def test_extra_hook_rejects_no_version_adapter_mutation(backend, monkeypatch, mutation):
    execution = prepare_execution(_StatefulNative().eval(), mode="optimized", state="specialized")
    predictor = make_predictor(
        execution, _batch(), PotentialRequest(("energy",)), auto_convert_inputs=True
    )
    model = predictor._model.packs.model
    version = model.matrix._version

    def mutate_adapter():
        if mutation == "storage":
            model.matrix.data = model.matrix.clone()
        else:
            model.matrix.data = model.matrix.reshape(-1, 1)
        assert model.matrix._version == version

    monkeypatch.setattr(model, "_validate_prepared_state", mutate_adapter, raising=False)
    with pytest.raises(RuntimeError, match="binding state changed"):
        predictor.validate_state()


@pytest.mark.parametrize("bound", (False, True))
def test_execution_extras_do_not_scan_reconstruction_snapshot(backend, monkeypatch, bound):
    packs = _prepare()._call_model
    owner = (
        packs._bind_optimized_execution(
            example_batch=_batch(), request=PotentialRequest(("energy",))
        )
        if bound
        else packs
    )

    def reconstruction_scan_is_not_a_warm_guard(*args):
        raise AssertionError("execution extras scanned the reconstruction snapshot")

    monkeypatch.setattr(
        type(packs._reconstruction), "state_signature", reconstruction_scan_is_not_a_warm_guard
    )
    owner._validate_optimized_extra_state()


def test_warm_prediction_neither_scans_nor_consumes_reconstruction_snapshot(backend, monkeypatch):
    predictor = make_predictor(
        _prepare(), _batch(), PotentialRequest(("energy", "forces")), auto_convert_inputs=True
    )
    expected = predictor(_batch())
    packs = predictor._model.packs
    with torch.no_grad():
        _reconstruction_tensor(packs._reconstruction, "scale").add_(100)
        _reconstruction_tensor(packs._reconstruction, "offset").add_(100)

    def reconstruction_scan_is_not_a_warm_guard(*args):
        raise AssertionError("prediction scanned the unused reconstruction snapshot")

    monkeypatch.setattr(
        type(packs._reconstruction), "state_signature", reconstruction_scan_is_not_a_warm_guard
    )
    actual = predictor(_batch())
    for key in expected:
        torch.testing.assert_close(actual[key], expected[key])


@pytest.mark.parametrize("bound", (False, True))
@pytest.mark.parametrize("mutation", ("version", "storage", "replacement", "shape", "alias"))
def test_corrupt_reconstruction_snapshot_rejects_full_validation_and_copy_before_restore(
    backend, monkeypatch, bound, mutation
):
    model_type = _RichStatefulNative if mutation == "alias" else _StatefulNative
    packs = prepare_execution(
        model_type().eval(), mode="optimized", state="specialized"
    )._call_model
    owner = (
        packs._bind_optimized_execution(
            example_batch=_batch(), request=PotentialRequest(("energy",))
        )
        if bound
        else packs
    )
    snapshot = packs._reconstruction
    matrix = _reconstruction_tensor(snapshot, "matrix")
    with torch.no_grad():
        if mutation == "version":
            matrix.add_(1)
        elif mutation == "storage":
            matrix.data = matrix.clone()
        elif mutation == "replacement":
            _replace_reconstruction_tensor(snapshot, "matrix", matrix.clone())
        elif mutation == "shape":
            matrix.data = matrix.reshape(-1, 1)
        else:
            _replace_reconstruction_tensor(
                snapshot, "matrix_alias", _reconstruction_tensor(snapshot, "matrix_alias").clone()
            )

    def restore_must_not_start(*args, **kwargs):
        raise AssertionError("corrupt reconstruction source reached restore")

    monkeypatch.setattr(backend._MACEReconstruction, "restore", restore_must_not_start)
    owner._validate_optimized_extra_state()
    with pytest.raises(RuntimeError, match="canonical reconstruction snapshot changed"):
        owner._validate_optimized_state()
    with pytest.raises(RuntimeError, match="canonical reconstruction snapshot changed"):
        copy.deepcopy(owner)


def test_deepcopy_rechecks_snapshot_after_adapter_callbacks_before_restore(backend, monkeypatch):
    packs = _prepare()._call_model

    def mutate_reconstruction_source():
        with torch.no_grad():
            _reconstruction_tensor(packs._reconstruction, "scale").add_(1)

    def restore_must_not_start(*args, **kwargs):
        raise AssertionError("adapter-corrupted reconstruction source reached restore")

    monkeypatch.setattr(
        packs.model, "_validate_prepared_state", mutate_reconstruction_source, raising=False
    )
    monkeypatch.setattr(backend._MACEReconstruction, "restore", restore_must_not_start)
    with pytest.raises(RuntimeError, match="canonical reconstruction snapshot changed"):
        copy.deepcopy(packs)


def test_deepcopy_rechecks_source_after_restore_before_publish(backend, monkeypatch):
    packs = _prepare()._call_model
    restore = backend._MACEReconstruction.restore
    restores = []

    def restore_then_corrupt(reconstruction, previous_model):
        model = restore(reconstruction, previous_model)
        restores.append(model)
        with torch.no_grad():
            _reconstruction_tensor(packs._reconstruction, "scale").add_(1)
        return model

    monkeypatch.setattr(backend._MACEReconstruction, "restore", restore_then_corrupt)
    memo = {}
    with pytest.raises(RuntimeError, match="canonical reconstruction snapshot changed"):
        copy.deepcopy(packs, memo)
    assert len(restores) == 1
    assert id(packs) not in memo
    assert id(packs.model) not in memo


def test_compilation_rejects_corrupt_reconstruction_snapshot_before_restore(backend, monkeypatch):
    predictor = make_predictor(
        _prepare(), _batch(), PotentialRequest(("energy",)), auto_convert_inputs=True
    )

    class Calculation(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = predictor._model
            self.execution = _specialized_execution_for_compilation(predictor._prepared_execution)

        def forward(self, inputs):
            return self.execution(inputs)

    calculation = Calculation()
    inputs, _ = coo_geometry(_batch())
    with torch.no_grad():
        _reconstruction_tensor(predictor._model.packs._reconstruction, "scale").add_(1)

    def restore_must_not_start(*args, **kwargs):
        raise AssertionError("compiler reached a corrupt reconstruction source")

    monkeypatch.setattr(backend._MACEReconstruction, "restore", restore_must_not_start)
    with pytest.raises(RuntimeError, match="canonical reconstruction snapshot changed"):
        compiled = compilation.compile_calculation(calculation, inputs, fullgraph=True)
        compiled(inputs)
