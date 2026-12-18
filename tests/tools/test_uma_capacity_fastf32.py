# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Host contracts for the optional FastF32 alpha-quartz benchmark series."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from tools._checkpoints import ResolvedCheckpoint, load_manifest
from tools.capacity import _uma, run
from tools.capacity._validation import compare_outputs


def _request(*, model: str = "uma-s-1p2p1-omat") -> run.BenchmarkRequest:
    return run.BenchmarkRequest(
        model,
        "uma",
        "fixture.safetensors",
        "omat",
        "cuda:0",
        run.Timing(0, 1, 0),
        run.Execution("native", "EFS", "compiled", "fastf32"),
        charge=0,
        spin_multiplicity=1,
        unpaired_spin=0,
        representation="merged" if model.startswith("uma-m-") else "unmerged",
    )


def test_fastf32_capacity_execution_is_an_explicit_uma_inference_variant() -> None:
    assert run.execution_for("uma", "native", "EFS", variant="fastf32") == _request().execution
    _uma._validate(_request().point(576))
    assert run.execution_for("uma", "native", "EFS").variant == "nvalchemi_models"


@pytest.mark.parametrize(
    "family,implementation,mode",
    (("sevennet", "native", "EFS"), ("uma", "upstream", "EFS"), ("uma", "native", "training")),
)
def test_fastf32_capacity_rejects_unsupported_execution(
    family: str, implementation: str, mode: str
) -> None:
    with pytest.raises(ValueError, match="FastF32.*UMA.*EFS"):
        run.execution_for(family, implementation, mode, variant="fastf32")
    with pytest.raises(ValueError, match="FastF32.*EFS"):
        _uma._validate({**_request().point(576), "mode": "training"})


def test_fastf32_capacity_reuses_one_public_prepared_predictor_across_sizes(monkeypatch) -> None:
    import nvalchemi_models.execution as execution_api
    import nvalchemi_models.runners as runner_api

    calls = []
    report = SimpleNamespace(
        mode="optimized",
        state="specialized",
        numerical_policy="host fixture",
        operations=(SimpleNamespace(path="uma", selected="uma.fastf32"),),
    )

    class Model(torch.nn.Linear):
        def make_predictor(self, *args, **kwargs):
            raise AssertionError("FastF32 selected the canonical model predictor")

    class Predictor:
        def __init__(self):
            self.report = report

        def __call__(self, batch):
            calls.append(("predict", batch["point"]))
            return {
                "energy": torch.ones(1, 1),
                "forces": torch.ones(1, 3),
                "stress": torch.ones(1, 3, 3),
            }

    model = Model(1, 1)
    prepared = object()
    predictor = Predictor()

    def prepare(actual, *, mode, state):
        assert actual is model and not actual.training
        assert all(not parameter.requires_grad for parameter in actual.parameters())
        assert (mode, state) == ("optimized", "specialized")
        calls.append(("prepare",))
        return prepared

    def make(actual, batch, request, *, compile_derivatives):
        assert actual is prepared and batch == {"point": 576}
        assert request == _uma.predictor_request("EFS") and compile_derivatives is True
        calls.append(("make_predictor",))
        return predictor

    monkeypatch.setattr(execution_api, "prepare_execution", prepare)
    monkeypatch.setattr(runner_api, "make_predictor", make)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda _device: None)
    monkeypatch.setattr(_uma, "_versions", lambda *args: {"runtime": "host-contract-only"})
    session = object.__new__(_uma._UMASession)
    session.seed_request = _request().point(576)
    session.device = torch.device("cpu")
    session.implementation, session.mode, session.variant = "native", "EFS", "fastf32"
    session.representation, session.model = "unmerged", model
    session._native_trainability_mask = None
    session._representation_proof = None
    session.optimizer, session.closed = None, False
    session._build_batch = lambda request: {"point": request["atom_count"]}
    session._session_timing = lambda request, batch: {"host_contract_only": True}
    session._prepare_execution({"point": 576})
    for atoms in (576, 1125):
        outcome = session.run_point(_request().point(atoms))
        assert outcome["status"] == "PASS"
        assert session.predictor is predictor
    assert calls == [("prepare",), ("make_predictor",), ("predict", 576), ("predict", 1125)]


@pytest.mark.parametrize("canonical_pass", (True, False))
def test_fastf32_capacity_controller_uses_matching_canonical_checkpoint_reference(
    monkeypatch, tmp_path: Path, canonical_pass: bool
) -> None:
    spec = next(item for item in load_manifest() if item.model == "uma-m-1p1-omat")
    source, native = tmp_path / "source.pt", tmp_path / "native.safetensors"
    source.write_bytes(b"host-contract-only")
    native.write_bytes(b"host-contract-only")
    resolved = ResolvedCheckpoint(spec, source, native)
    monkeypatch.setattr(run, "ensure_artifacts", lambda *args, **kwargs: resolved)
    monkeypatch.setattr(run, "runtime_versions", lambda *args: {"runtime": "host-contract-only"})
    upstream = {"energy": [10.0], "forces": [1.0], "stress": [0.1]}
    canonical = {"energy": [11.0], "forces": [2.0], "stress": [0.2]}
    variants = []

    def reference(python, requests):
        assert python.resolve() == Path(sys.executable).resolve()
        (request,) = requests
        assert request["implementation"] == "upstream"
        assert request["mode"] == "EFS"
        assert request["atom_count"] == 576
        assert request["checkpoint_path"] == str(source)
        assert request["representation"] == "merged"
        variants.append(request["variant"])
        return [{"status": "PASS", "validation_outputs": upstream}]

    def measure(python, request, atoms, *, expected=None, tolerances=None):
        del python
        variants.append(request.execution.variant)
        assert request.execution.implementation == "native"
        assert request.checkpoint_path == str(native)
        assert request.representation == "merged"
        if request.execution.variant == "fastf32":
            assert expected is canonical
            assert tolerances == run._fastf32_tolerances(576, family="uma")
        else:
            assert expected is upstream
            if not canonical_pass:
                return [{"status": "FAIL", "reason": "host-contract-only"}]
        return [
            {
                "status": "PASS",
                "validation_outputs": canonical,
                "validation": {"status": "PASS"},
                "representation_proof": {"active_representation": "merged"},
            }
            for _ in (576, *(n for n in atoms if n != 576))
        ]

    monkeypatch.setattr(run, "run_child_batch", reference)
    monkeypatch.setattr(run, "_measure", measure)
    args = run.parse_args(
        [
            "--output",
            str(tmp_path / "out.jsonl"),
            "--models",
            spec.model,
            "--atoms",
            "576,1125",
            "--fastf32",
            "--device",
            "cpu",
            "--upstream-python",
            f"uma={sys.executable}",
        ]
    )
    rows = run.run(args)
    fast = [row for row in rows if row["variant"] == "fastf32"]
    assert len(fast) == 2
    assert all(row["provenance"]["representation"] == "merged" for row in fast)
    assert {row["status"] for row in fast} == ({"PASS"} if canonical_pass else {"UNAVAILABLE"})
    assert variants == (
        ["upstream", "nvalchemi_models", "fastf32"]
        if canonical_pass
        else ["upstream", "nvalchemi_models"]
    )


def test_fastf32_capacity_accuracy_gate_uses_maximum_errors_without_relative_allowance() -> None:
    tolerances = run._fastf32_tolerances(576, family="uma")
    reference = {"energy": [100_000.0], "forces": [1000.0], "stress": [1.0]}
    passing = {
        "energy": [100_000.0 + 576 * 4e-5],
        "forces": [1000.0 + 4e-5],
        "stress": [1.0 + 4e-5],
    }
    compare_outputs(reference, passing, "EFS", tolerances)
    for quantity, excess in (("energy", 576 * 6e-5), ("forces", 6e-5), ("stress", 6e-5)):
        invalid = {**reference, quantity: [reference[quantity][0] + excess]}
        with pytest.raises(ValueError, match=quantity):
            compare_outputs(reference, invalid, "EFS", tolerances)
