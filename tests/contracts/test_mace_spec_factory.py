# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Public MACE specification factory contract."""

from __future__ import annotations

import torch

from nvalchemi_models.models import mace as mace_package
from nvalchemi_models.models.mace import MACEConfig, MACEModel, make_spec
from nvalchemi_models.models.mace import model as mace_model


def test_mace_spec_factory_is_public_and_builds_metadata_without_model() -> None:
    config = MACEConfig(atomic_numbers=(1, 6), cutoff=5.5)

    assert "make_spec" in mace_package.__all__
    assert "make_spec" in mace_model.__all__
    assert mace_package.make_spec is mace_model.make_spec is make_spec

    spec = make_spec(config)

    assert spec.representation.name == "ordinary"
    assert spec.neighbors[0].cutoff == config.cutoff
    assert spec.required_inputs == frozenset(
        {"atomic_numbers", "batch_idx", "batch_ptr", "edge_index", "edge_vectors"}
    )
    assert spec.optional_inputs == frozenset({"edge_distances"})
    assert spec.tensors["edge_index"].shape == "[2,E]"
    assert spec.outputs["energy"].tensor.shape == "[B,1]"
    assert spec.outputs["atomic_energies"].tensor.shape == "[N]"


def test_mace_spec_declares_native_and_opt_in_integer_dtypes() -> None:
    spec = make_spec(MACEConfig(atomic_numbers=(1, 6)))

    for name in ("atomic_numbers", "batch_idx", "batch_ptr", "edge_index"):
        declaration = spec.tensors[name]
        assert declaration.native_dtype is torch.int32
        assert declaration.convertible_shapes == ()
        assert declaration.convertible_dtypes == ("int",)

    for name in ("edge_vectors", "edge_distances"):
        declaration = spec.tensors[name]
        assert declaration.native_dtype is torch.float32
        assert declaration.convertible_shapes == ()
        assert declaration.convertible_dtypes == ()

    for name in ("energy", "atomic_energies"):
        declaration = spec.outputs[name].tensor
        assert declaration.native_dtype is torch.float64
        assert declaration.convertible_shapes == ()
        assert declaration.convertible_dtypes == ()


def test_mace_runner_conveniences_forward_opt_in_conversion(monkeypatch) -> None:
    calls = []
    model = MACEModel.__new__(MACEModel)
    example_batch = {}
    request = object()

    def capture(*args, **kwargs):
        calls.append((args, kwargs))
        return "runner"

    monkeypatch.setattr(mace_model, "make_predictor", capture)
    assert model.make_predictor(example_batch, request) == "runner"
    assert calls[-1][1]["auto_convert_inputs"] is False
    assert model.make_predictor(example_batch, request, auto_convert_inputs=True) == "runner"
    assert calls[-1][1]["auto_convert_inputs"] is True

    monkeypatch.setattr(mace_model, "make_training_runner", capture)
    assert model.make_training_runner(example_batch, request) == "runner"
    assert calls[-1][1]["auto_convert_inputs"] is False
    assert model.make_training_runner(example_batch, request, auto_convert_inputs=True) == "runner"
    assert calls[-1][1]["auto_convert_inputs"] is True
