# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Validate caller COO diagnostics without rejecting MACE's internal pair order."""

from types import SimpleNamespace

import pytest
import torch

import nvalchemi_models.compilation as compilation
import nvalchemi_models.runners as runners
from nvalchemi_models._runtime.model import NativeModelBase
from nvalchemi_models.execution import prepare_execution
from nvalchemi_models.geometry import coo_geometry
from nvalchemi_models.models.mace.model import MACEModel
from nvalchemi_models.potentials import PotentialRequest
from nvalchemi_models.runners import make_predictor
from tests.models.mace.test_optimized_geometry import _PeriodicNative
from tests.models.mace.test_optimized_owner import backend as _owner_backend


class _DiagnosticNative(_PeriodicNative):
    """Host arithmetic/pack double with the real native MACE input validator."""

    validate_prepared_inputs = MACEModel.validate_prepared_inputs
    _validate_execution = NativeModelBase._validate_execution
    device = NativeModelBase.device

    def __init__(self):
        super().__init__()
        self.validate_inputs = True
        self.config = SimpleNamespace(atomic_numbers=(1, 6))
        self._family_name = "MACE"
        self._forbid_cuda_autocast = True


@pytest.fixture
def backend(monkeypatch):
    yield from _owner_backend.__wrapped__(monkeypatch)


def _batch():
    # Six reciprocal pairs, source-sorted publicly but not after pair-major layout.
    edges = torch.tensor(
        [[0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3], [1, 2, 3, 0, 2, 3, 0, 1, 3, 0, 1, 2]],
        dtype=torch.int32,
    )
    shifts = torch.zeros((12, 3), dtype=torch.int32)
    shifts[:, 0] = torch.where(edges[0] < edges[1], 1, -1)
    return {
        "atomic_numbers": torch.tensor([1, 6, 1, 6], dtype=torch.int32),
        "batch_idx": torch.zeros(4, dtype=torch.int32),
        "batch_ptr": torch.tensor([0, 4], dtype=torch.int32),
        "positions": torch.tensor([[0.0, 0, 0], [1.0, 0, 0], [0.0, 1, 0], [0.0, 0, 1]]),
        "edge_index": edges,
        "edge_shifts": shifts,
        "cell": (3 * torch.eye(3))[None],
        "pbc": torch.ones((1, 3), dtype=torch.bool),
    }


def _predictor(monkeypatch, batch, *, stress=False, complete=False):
    # Keep real FX derivative capture; isolate only the host compiler backend.
    monkeypatch.setattr(runners, "create_compiled_runner", lambda model, **kwargs: model)
    monkeypatch.setattr(compilation, "create_compiled_runner", lambda graph, **kwargs: graph)
    execution = prepare_execution(_DiagnosticNative().eval(), mode="optimized", state="specialized")
    return make_predictor(
        execution,
        batch,
        PotentialRequest(("energy", "forces", "stress") if stress else ("energy", "forces")),
        compile_derivatives=complete,
        auto_convert_inputs=True,
    )


@pytest.mark.parametrize("complete", (False, True), ids=("separate", "complete"))
@pytest.mark.parametrize("stress", (False, True), ids=("ef", "efs"))
def test_four_atom_diagnostics_accept_trusted_pair_layout(backend, monkeypatch, complete, stress):
    batch = _batch()
    batch["positions"].requires_grad_()
    batch["cell"].requires_grad_()
    predictor = _predictor(monkeypatch, batch, stress=stress, complete=complete)
    for factor in (1, 2, 1):
        live = {**batch, "positions": factor * batch["positions"], "cell": factor * batch["cell"]}
        result = predictor(live)
        torch.testing.assert_close(result["energy"], torch.tensor([[228.0 * factor**2 + 0.5]]))
        torch.testing.assert_close(
            result["forces"],
            factor * torch.tensor([[80.0, 8, 8], [0.0, 8, 8], [-16.0, -24, 8], [-64.0, 8, -24]]),
        )
        if stress:
            expected = torch.tensor([[[51.0, 2, 8], [2, 3, -1], [8, -1, 3]]]) * (8 / 27 / factor)
            torch.testing.assert_close(result["stress"], expected)
        assert all(value.grad_fn is None and not value.requires_grad for value in result.values())
    assert batch["positions"].is_leaf and batch["positions"].grad is None
    assert batch["cell"].is_leaf and batch["cell"].grad is None


@pytest.mark.parametrize("complete", (False, True), ids=("separate", "complete"))
@pytest.mark.parametrize("sizing", ("pointer", "num_systems", "implicit"))
def test_raw_diagnostics_accept_wide_indices_and_normalized_sizing(
    backend, monkeypatch, complete, sizing
):
    batch = _batch()
    for name in ("atomic_numbers", "batch_idx", "batch_ptr", "edge_index", "edge_shifts"):
        batch[name] = batch[name].long()
    if sizing != "pointer":
        batch.pop("batch_ptr")
        if sizing == "num_systems":
            batch["num_systems"] = 1
    predictor = _predictor(monkeypatch, batch, complete=complete)
    for _ in range(2):
        torch.testing.assert_close(predictor(batch)["energy"], torch.tensor([[228.5]]))
    assert batch["edge_index"].dtype == torch.int64


def _malformed(batch, case):
    if case == "reciprocity":
        batch["edge_shifts"][0, 0] = 2
    elif case == "range":
        batch["edge_index"][0, 0] = 4
    elif case == "dtype":
        batch["edge_index"] = batch["edge_index"].to(torch.uint8)
    elif case == "source_order":
        batch["edge_index"] = batch["edge_index"].flip(1)
        batch["edge_shifts"] = batch["edge_shifts"].flip(0)
    elif case == "grouping":
        batch["batch_idx"] = torch.tensor([0, 1, 0, 1], dtype=torch.int32)
        batch["batch_ptr"] = torch.tensor([0, 2, 4], dtype=torch.int32)
        batch["cell"] = batch["cell"].repeat(2, 1, 1)
        batch["pbc"] = batch["pbc"].repeat(2, 1)
    elif case == "cross_system":
        _malformed(batch, "grouping")
        batch["batch_idx"] = torch.tensor([0, 0, 1, 1], dtype=torch.int32)
    elif case in ("positions", "cell"):
        batch[case].view(-1)[0] = float("nan")
    elif case == "shifts":
        batch["edge_shifts"] = batch["edge_shifts"].float()
        batch["edge_shifts"][0, 0] = float("nan")
    elif case == "device":
        batch["positions"] = batch["positions"].to("meta")
    elif case == "species":
        batch["atomic_numbers"][0] = 8
    return batch


@pytest.mark.parametrize("complete", (False, True), ids=("separate", "complete"))
@pytest.mark.parametrize("when", ("construction", "prediction"))
@pytest.mark.parametrize(
    ("case", "message"),
    (
        ("reciprocity", "reciprocal|reverse"),
        ("range", "bounds|range"),
        ("dtype", "int32|int64"),
        ("source_order", "nondecreasing"),
        ("grouping", "sorted|contiguous|group|species|ordering"),
        ("cross_system", "same system|species|ordering"),
        ("positions", "finite"),
        ("cell", "finite"),
        ("shifts", "finite"),
        ("device", "device"),
        ("species", "atomic number|species|ordering"),
    ),
)
def test_raw_diagnostics_still_reject_malformed_graphs(
    backend, monkeypatch, complete, when, case, message
):
    predictor = None
    if when == "prediction":
        predictor = _predictor(monkeypatch, _batch(), complete=complete)
    malformed = _malformed(_batch(), case)
    with pytest.raises((ValueError, TypeError, RuntimeError), match=message):
        if predictor is None:
            _predictor(monkeypatch, malformed, complete=complete)
        else:
            predictor(malformed)


def test_native_and_public_geometry_still_reject_unsorted_sources(backend):
    batch = _malformed(_batch(), "source_order")
    with pytest.raises(ValueError, match="nondecreasing"):
        coo_geometry(batch, validate_inputs=True)
    inputs, _ = coo_geometry(batch)
    with pytest.raises(ValueError, match="nondecreasing"):
        _DiagnosticNative().validate_prepared_inputs(inputs, check_values=True)
