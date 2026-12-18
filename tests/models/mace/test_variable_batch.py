# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Host checks for routing without calling the fixed compiled predictor."""

from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch

from nvalchemi_models.models.mace._backends.fastf32.execution import _tensor_signature


@pytest.fixture
def authenticated_batch():
    batch = {
        "atomic_numbers": torch.tensor([11, 17, 11, 17], dtype=torch.int32),
        "batch_idx": torch.tensor([0, 0, 1, 1], dtype=torch.int32),
        "batch_ptr": torch.tensor([0, 2, 4], dtype=torch.int32),
    }
    owner = SimpleNamespace(
        **{name: value.clone() for name, value in batch.items()},
        _input_contracts={name: (value, _tensor_signature(value)) for name, value in batch.items()},
    )
    return owner, batch


@pytest.mark.parametrize("trailing_empty", (False, True), ids=("occupied", "trailing-empty"))
def test_same_versioned_inputs_route_without_value_reads(
    authenticated_batch, monkeypatch, trailing_empty
):
    from nvalchemi_models.models.mace._backends.fastf32.variable_batch import _matches_fixed_batch

    owner, batch = authenticated_batch
    if trailing_empty:
        pointer = torch.tensor([0, 2, 4, 4], dtype=torch.int32)
        batch["batch_ptr"] = pointer
        owner.batch_ptr = pointer.clone()
        owner._input_contracts["batch_ptr"] = (pointer, _tensor_signature(pointer))

    def unexpected_equal(*args):
        pytest.fail("the versioned identity route must not compare tensor values")

    monkeypatch.setattr(torch, "equal", unexpected_equal)
    assert _matches_fixed_batch(owner, {**batch, "num_systems": 3 if trailing_empty else 2})
    assert _matches_fixed_batch(owner, {**batch, "num_systems": None})
    assert _matches_fixed_batch(owner, {k: v for k, v in batch.items() if k != "batch_ptr"})


def test_same_shape_reordered_replacement_is_not_the_fixed_system(authenticated_batch):
    from nvalchemi_models.models.mace._backends.fastf32.variable_batch import _matches_fixed_batch

    owner, batch = authenticated_batch
    assert not _matches_fixed_batch(owner, {key: value.clone() for key, value in batch.items()})
    assert not _matches_fixed_batch(
        owner, {**batch, "atomic_numbers": batch["atomic_numbers"].flip(0)}
    )
    assert not _matches_fixed_batch(owner, {**batch, "num_systems": 3})


def test_mutating_original_tensor_never_replays_fixed_binding(authenticated_batch):
    from nvalchemi_models.models.mace._backends.fastf32.variable_batch import _matches_fixed_batch

    owner, batch = authenticated_batch
    batch["atomic_numbers"].copy_(owner.atomic_numbers)
    with pytest.raises(RuntimeError, match="bound species/system input changed"):
        _matches_fixed_batch(owner, batch)


def test_variable_runner_is_published_only_after_success_and_reused(
    authenticated_batch, monkeypatch
):
    from nvalchemi_models.models.mace._backends.fastf32 import variable_batch

    monkeypatch.setattr(
        variable_batch, "_preserve_optimized_rng", lambda *args, **kwargs: nullcontext()
    )

    owner, batch = authenticated_batch

    class FixedRunner:
        _model = owner
        report = object()

        def _validate_grad_context(self):
            pass

        def __call__(self, batch, *, halo=None):
            return "fixed"

    class RecordingPredictor(variable_batch._MACEBatchPredictor):
        builds = 0

        def _make_variable(self, batch):
            self.builds += 1
            build = self.builds

            def run(batch, *, halo=None):
                if build == 1:
                    raise RuntimeError("first variable replay failed")
                return "variable"

            return run

    fixed = FixedRunner()
    predictor = RecordingPredictor(
        SimpleNamespace(_call_model=owner), fixed, None, compile_derivatives=True
    )
    live = {**batch, "atomic_numbers": batch["atomic_numbers"].flip(0)}
    assert predictor.report is fixed.report
    assert predictor(batch) == "fixed"
    assert predictor.variable is None and predictor.builds == 0
    with pytest.raises(RuntimeError, match="first variable replay failed"):
        predictor(live)
    assert predictor.variable is None
    assert predictor(live) == "variable"
    active = predictor.variable
    assert active is not None
    assert predictor({**live, "atomic_numbers": live["atomic_numbers"].clone()}) == "variable"
    assert predictor(batch) == "fixed"
    assert predictor.builds == 2 and predictor.variable is active


def test_multi_system_axes_are_marked_only_on_new_views():
    from nvalchemi_models.models.mace._backends.fastf32.variable_batch import (
        _mark_variable_system_axes,
    )

    batch_ptr = torch.tensor([-1, 0, -1, 2, -1, 4, -1], dtype=torch.int32)[1::2]
    cell = torch.arange(72.0).reshape(4, 3, 6)[1::2, :, ::2]
    pbc = (torch.arange(24).reshape(4, 6) % 3 == 0)[1::2, ::2]
    positions = torch.randn(4, 3)
    original = {"batch_ptr": batch_ptr, "cell": cell, "pbc": pbc, "positions": positions}

    prepared = _mark_variable_system_axes(original)

    assert set(prepared) == set(original)
    assert prepared["positions"] is positions
    for name in ("batch_ptr", "cell", "pbc"):
        source, view = original[name], prepared[name]
        assert view is not source
        assert view.untyped_storage().data_ptr() == source.untyped_storage().data_ptr()
        assert view.storage_offset() == source.storage_offset()
        assert view.stride() == source.stride()
        assert view.layout == source.layout
        torch.testing.assert_close(view, source)
        assert view._dynamo_dynamic_indices == {0}
        assert not getattr(view, "_dynamo_weak_dynamic_indices", set())
        assert not hasattr(source, "_dynamo_dynamic_indices")
        assert not hasattr(source, "_dynamo_dynamic_range")
        assert not hasattr(source, "_has_dynamo_dim_marking")

    second = _mark_variable_system_axes(original)
    for name in ("batch_ptr", "cell", "pbc"):
        prepared[name]._dynamo_dynamic_indices.clear()
        assert second[name]._dynamo_dynamic_indices == {0}
        assert not hasattr(original[name], "_dynamo_dynamic_indices")


def test_single_system_metadata_is_not_marked():
    from nvalchemi_models.models.mace._backends.fastf32.variable_batch import (
        _mark_variable_system_axes,
    )

    original = {
        "batch_ptr": torch.tensor([0, 2], dtype=torch.int32),
        "cell": torch.eye(3).unsqueeze(0),
        "pbc": torch.tensor([[True, False, True]]),
    }

    prepared = _mark_variable_system_axes(original)

    for name, source in original.items():
        assert prepared[name] is source
        assert not hasattr(source, "_dynamo_dynamic_indices")


def test_authenticated_fixed_batch_bypasses_dynamic_marking(authenticated_batch, monkeypatch):
    from nvalchemi_models.models.mace._backends.fastf32 import variable_batch

    owner, batch = authenticated_batch

    class FixedRunner:
        _model = owner

        def __call__(self, inputs, *, halo=None):
            assert inputs is batch
            return "fixed"

    def unexpected_marking(_):
        pytest.fail("the authenticated fixed route must not mark dynamic axes")

    monkeypatch.setattr(variable_batch, "_mark_variable_system_axes", unexpected_marking)
    predictor = variable_batch._MACEBatchPredictor(
        None, FixedRunner(), None, compile_derivatives=True
    )
    assert predictor(batch) == "fixed"


def test_variable_compiler_batch_reuses_toy_graph_across_system_counts():
    from nvalchemi_models.models.mace._backends.fastf32.variable_batch import _MarkedVariableRunner

    captures = []

    def record_graph(graph, example_inputs):
        captures.append(graph)
        return graph.forward

    def calculate(inputs):
        ptr, cell, pbc = (inputs["batch_ptr"], inputs["cell"], inputs["pbc"])
        return (ptr[1:] - ptr[:-1]) + cell[:, 0, 0] * pbc[:, 0]

    # Exercise shape capture at the runner's normalized boundary without loading
    # a model or requiring Inductor; this does not characterize MACE recompiles.
    runner = _MarkedVariableRunner.__new__(_MarkedVariableRunner)
    runner._fixed_graph_values = None
    compiled = torch.compile(
        calculate, backend=record_graph, fullgraph=True, dynamic=True, isolate_recompiles=True
    )
    for systems in (2, 3, 4, 2):
        batch = {
            "batch_ptr": torch.arange(systems + 1, dtype=torch.int32) * 2,
            "cell": torch.eye(3).repeat(systems, 1, 1),
            "pbc": torch.ones(systems, 3, dtype=torch.bool),
        }
        prepared = runner._compiler_batch(batch)
        assert all(value._dynamo_dynamic_indices == {0} for value in prepared.values())
        torch.testing.assert_close(compiled(prepared), torch.full((systems,), 3.0))
    assert len(captures) == 1


def test_variable_owner_disables_constant_folding_only_on_its_compiler():
    from torch._inductor import config

    from nvalchemi_models import compilation
    from nvalchemi_models._runtime.compile import _default_inductor_backend
    from nvalchemi_models.models.mace._backends.fastf32.execution import _MACEBoundOwner
    from nvalchemi_models.models.mace._backends.fastf32.variable_batch import _MACEVariableOwner

    fixed = _MACEBoundOwner.__new__(_MACEBoundOwner)
    variable = _MACEVariableOwner.__new__(_MACEVariableOwner)
    original = config.joint_graph_constant_folding

    assert compilation._specialized_compile_kwargs(()) == {}
    fixed_kwargs = compilation._specialized_compile_kwargs((fixed,))
    assert fixed_kwargs == {"preserve_setup_rng": True}
    assert "joint_graph_constant_folding" not in _default_inductor_backend(None).config

    variable_kwargs = compilation._specialized_compile_kwargs((variable,))
    assert variable_kwargs == {
        "preserve_setup_rng": True,
        "compile_options": {"joint_graph_constant_folding": False},
    }
    options = variable_kwargs["compile_options"]
    assert _default_inductor_backend(options).config["joint_graph_constant_folding"] is False
    options["joint_graph_constant_folding"] = True
    assert compilation._specialized_compile_kwargs((variable,))["compile_options"] == {
        "joint_graph_constant_folding": False,
    }
    assert config.joint_graph_constant_folding is original
    assert compilation._specialized_compile_kwargs((fixed,)) == fixed_kwargs


def test_specialized_owners_cannot_request_conflicting_compiler_options():
    from nvalchemi_models import compilation
    from nvalchemi_models.models.mace._backends.fastf32.variable_batch import _MACEVariableOwner

    class ConflictingOwner(_MACEVariableOwner):
        _inductor_compile_options = (("joint_graph_constant_folding", True),)

    variable = _MACEVariableOwner.__new__(_MACEVariableOwner)
    conflicting = ConflictingOwner.__new__(ConflictingOwner)
    with pytest.raises(ValueError):
        compilation._specialized_compile_kwargs((variable, conflicting))
