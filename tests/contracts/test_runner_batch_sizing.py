# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Preserve bound graph sizing through the shared runner's real intake."""

from types import SimpleNamespace

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from nvalchemi_models.runners import _ModelRunner
from nvalchemi_models.specs import ModelSpec, RepresentationSpec, TensorSpec


class _RejectScalarReads(TorchDispatchMode):
    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if func is torch.ops.aten._local_scalar_dense.default:
            raise AssertionError("bound runner read graph sizing from tensor values")
        return func(*args, **(kwargs or {}))


def _runner(*, hint=3, fixed_values=None):
    fields = {
        "atomic_numbers": TensorSpec(
            shape="[N]", native_dtype=torch.int32, quantity="atomic_number", unit=None
        ),
        "batch_idx": TensorSpec(
            shape="[N]", native_dtype=torch.int32, quantity="graph_index", unit=None
        ),
        "batch_ptr": TensorSpec(
            shape="[P]", native_dtype=torch.int32, quantity="graph_pointer", unit=None
        ),
    }
    model = SimpleNamespace(
        spec=ModelSpec(
            representation=RepresentationSpec(name="runner-sizing", assumptions=()),
            neighbors=(),
            required_inputs={"atomic_numbers", "batch_idx"},
            optional_inputs={"batch_ptr"},
            tensors=fields,
            conditioning={},
            outputs={},
        ),
        _optimized_num_systems=hint,
    )
    return SimpleNamespace(
        _model=model,
        _family_raw_diagnostics=False,
        _fixed_graph_values=fixed_values,
        _auto_convert_inputs=False,
        _check_index_values=False,
        _wide_indices=frozenset(),
    )


def _batch():
    return {
        "atomic_numbers": torch.tensor([6, 6, 8], dtype=torch.int32),
        "batch_idx": torch.tensor([0, 0, 1], dtype=torch.int32),
    }


def test_bound_count_avoids_scalar_reads_and_retains_trailing_empty_system():
    batch = _batch()
    with _RejectScalarReads():
        prepared = _ModelRunner._prepare_batch(_runner(), batch)
    torch.testing.assert_close(prepared["batch_ptr"], torch.tensor([0, 2, 3, 3], dtype=torch.int32))
    assert prepared["atomic_numbers"] is batch["atomic_numbers"]
    assert prepared["batch_idx"] is batch["batch_idx"]
    assert "batch_ptr" not in batch


def test_explicit_count_takes_precedence_over_bound_count():
    batch = {**_batch(), "num_systems": 3}
    with _RejectScalarReads():
        prepared = _ModelRunner._prepare_batch(_runner(hint=1), batch)
    torch.testing.assert_close(prepared["batch_ptr"], torch.tensor([0, 2, 3, 3], dtype=torch.int32))
    assert "num_systems" not in prepared
    assert batch["num_systems"] == 3


def test_supplied_pointer_takes_precedence_over_bound_count():
    pointer = torch.tensor([0, 2, 3, 3], dtype=torch.int32)
    with _RejectScalarReads():
        prepared = _ModelRunner._prepare_batch(_runner(hint=1), {**_batch(), "batch_ptr": pointer})
    assert prepared["batch_ptr"] is pointer


def test_owned_fixed_pointer_takes_precedence_over_bound_count():
    fixed = {**_batch(), "batch_ptr": torch.tensor([0, 2, 3, 3], dtype=torch.int32)}
    with _RejectScalarReads():
        prepared = _ModelRunner._prepare_batch(_runner(hint=1, fixed_values=fixed), _batch())
    for name, value in fixed.items():
        assert prepared[name] is value


def test_explicit_count_and_pointer_still_validate_consistency():
    batch = {
        **_batch(),
        "num_systems": 2,
        "batch_ptr": torch.tensor([0, 2, 3, 3], dtype=torch.int32),
    }
    with pytest.raises(ValueError, match="batch_ptr must have shape"):
        _ModelRunner._prepare_batch(_runner(), batch)


def test_native_intake_still_rejects_bad_dtypes_before_sizing():
    batch = _batch()
    batch["batch_idx"] = batch["batch_idx"].float()
    with _RejectScalarReads(), pytest.raises(ValueError, match="native dtype"):
        _ModelRunner._prepare_batch(_runner(), batch)


def test_raw_diagnostics_receive_original_indices_before_conversion():
    batch = {**_batch(), "num_systems": 3}
    batch["batch_idx"] = batch["batch_idx"].long() + 2**32
    runner = _runner()
    runner._family_raw_diagnostics = True
    runner._auto_convert_inputs = True

    def validate_raw(original):
        assert original["batch_idx"] is batch["batch_idx"]
        assert original["batch_idx"].dtype == torch.int64
        raise ValueError("original graph indices are outside the supported range")

    runner._model._validate_optimized_raw_inputs = validate_raw
    with pytest.raises(ValueError, match="original graph indices"):
        _ModelRunner._prepare_batch(runner, batch)


def test_unbound_count_inference_remains_available():
    runner = _runner()
    del runner._model._optimized_num_systems
    prepared = _ModelRunner._prepare_batch(runner, _batch())
    torch.testing.assert_close(prepared["batch_ptr"], torch.tensor([0, 2, 3], dtype=torch.int32))
