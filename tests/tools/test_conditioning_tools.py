# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

"""AIMNet2 and UMA conditioning contracts for conversion and qualification tools."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

import tools.capacity._aimnet2 as capacity_aimnet2
import tools.conversion.aimnet2 as aimnet2_conversion
import tools.converter._driver as conversion_driver
import tools.qualify_uma as qualify_uma
from nvalchemi_models.models._checkpoint import read_native_checkpoint
from tests._support.conversion import aimnet2_export_tensors as _aimnet2_export_tensors
from tools.capacity.run import BenchmarkRequest, Execution, Timing
from tools.conversion.recipes import get_recipe
from tools.converter import ExportBundle, convert_checkpoint
from tools.qualify_uma import _make_fixture_systems, _native_input_batch, _to_fixture_json


@pytest.mark.parametrize(
    ("spin_multiplicity", "native_spin", "upstream_multiplicity"),
    ((None, 0, 1), (1, 0, 1), (2, 1, 2)),
)
def test_aimnet2_capacity_translates_spin_at_external_boundary(
    monkeypatch: pytest.MonkeyPatch,
    spin_multiplicity: int | None,
    native_spin: int,
    upstream_multiplicity: int,
) -> None:
    geometry = SimpleNamespace(
        atomic_numbers=torch.tensor([1, 1], dtype=torch.int32),
        positions=torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]),
        cell=torch.eye(3),
    )
    graph = SimpleNamespace(
        geometry=geometry,
        edge_index=torch.tensor([[0, 1], [1, 0]], dtype=torch.int32),
        lattice_shifts=torch.zeros((2, 3), dtype=torch.int32),
    )
    monkeypatch.setattr(capacity_aimnet2, "alpha_quartz_neighbor_graph", lambda *a, **k: graph)

    request = {"atom_count": 2, "charge": 0, "spin_multiplicity": spin_multiplicity}
    batch = capacity_aimnet2._build_batch(request, 3.0, torch.device("cpu"))
    upstream = capacity_aimnet2._upstream_inputs(batch)

    torch.testing.assert_close(batch.spin, torch.tensor([native_spin], dtype=torch.float32))
    torch.testing.assert_close(
        upstream["mult"], torch.tensor([upstream_multiplicity], dtype=torch.float32)
    )


def test_capacity_request_keeps_unset_multiplicity_distinct_from_zero(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    geometry = SimpleNamespace(
        atomic_numbers=torch.tensor([1, 1], dtype=torch.int32),
        positions=torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]),
        cell=torch.eye(3),
    )
    graph = SimpleNamespace(
        geometry=geometry,
        edge_index=torch.tensor([[0, 1], [1, 0]], dtype=torch.int32),
        lattice_shifts=torch.zeros((2, 3), dtype=torch.int32),
    )
    monkeypatch.setattr(capacity_aimnet2, "alpha_quartz_neighbor_graph", lambda *a, **k: graph)
    request = BenchmarkRequest(
        model="aimnet2-test",
        family="aimnet2",
        checkpoint_path="unused.safetensors",
        task=None,
        device="cpu",
        timing=Timing(warmups=0, samples=1, min_elapsed_ms=0.0),
        execution=Execution(
            implementation="native",
            mode="EFS",
            execution="eager",
            variant="default",
        ),
    ).point(2)

    assert request["spin_multiplicity"] is None
    assert "multiplicity" not in request
    batch = capacity_aimnet2._build_batch(request, 3.0, torch.device("cpu"))
    torch.testing.assert_close(batch.spin, torch.zeros(1, dtype=torch.float32))

    explicit_zero = {**request, "spin_multiplicity": 0}
    with pytest.raises(ValueError, match="spin_multiplicity must be at least 1"):
        capacity_aimnet2._build_batch(explicit_zero, 3.0, torch.device("cpu"))


def test_aimnet2_converter_records_source_bytes_and_export_identity(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    source = tmp_path / "trusted-source.bin"
    source.write_bytes(b"source bytes used by the conversion fixture")
    exported = {
        "schema_version": 1,
        "family": "aimnet2",
        "source_model_class": "SyntheticAIMNetCentral",
        "config": {
            "coulomb_sr_envelope": "cosine",
            "implemented_species": [1],
        },
    }

    def fake_upstream(_python: Path, *, entry: str, job: dict[str, object], work_dir: Path) -> None:
        assert Path(entry.split(":", 1)[0]).is_absolute()
        output_dir = Path(str(job["output_dir"]))
        save_file(_aimnet2_export_tensors(), str(output_dir / "state.safetensors"))
        metadata = {"schema_version": 1, **exported}
        (output_dir / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
        (output_dir / "upstream_environment.json").write_text(
            json.dumps({"python": "fixture", "packages": {"torch": "fixture"}}), encoding="utf-8"
        )

    monkeypatch.setattr(conversion_driver, "run_upstream", fake_upstream)
    output = tmp_path / "native.safetensors"
    convert_checkpoint(
        source,
        output,
        recipe=get_recipe("aimnet2"),
        upstream_python=Path(sys.executable),
        skip_numerical_validation=True,
    )

    envelope, _ = read_native_checkpoint(output)
    conversion = envelope.provenance["conversion"]
    assert conversion["source"]["sha256"] == hashlib.sha256(source.read_bytes()).hexdigest()
    assert conversion["export"] == {
        "schema_version": 1,
        "source_model_class": "SyntheticAIMNetCentral",
        "metadata": {
            "schema_version": 1,
            **exported,
            "upstream_environment": {"python": "fixture", "packages": {"torch": "fixture"}},
        },
    }


def test_aimnet2_converter_rejects_double_neural_state_before_load(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    source = tmp_path / "trusted-source.bin"
    source.write_bytes(b"double neural tensor fixture")
    exported = {
        "schema_version": 1,
        "family": "aimnet2",
        "source_model_class": "SyntheticAIMNetCentral",
        "config": {
            "coulomb_sr_envelope": "cosine",
            "implemented_species": [1],
        },
    }
    state = _aimnet2_export_tensors()
    state["afv.weight"] = state["afv.weight"].to(torch.float64)

    with pytest.raises(ValueError, match="unsupported AIMNetCentral source tensor.*float64"):
        aimnet2_conversion.map_export(
            ExportBundle(
                tensors=state,
                metadata={"schema_version": 1, **exported},
            ),
            {},
        )


def test_uma_qualification_keeps_physical_fixtures_and_adds_default_cases(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    systems = _make_fixture_systems(torch.device("cpu"))
    assert int(systems["h2o"]["spin"]) == 0
    assert systems["h2o"]["charge"].item() == 0
    assert systems["alpha_quartz_9"]["charge"].item() == 0
    assert int(systems["alpha_quartz_9"]["spin"]) == 0

    def fixed_graph(_system: dict[str, torch.Tensor], _cutoff: float) -> dict[str, torch.Tensor]:
        return {
            "edge_index": torch.tensor([[0, 1], [1, 0]], dtype=torch.int32),
            "shifts": torch.zeros((2, 3), dtype=torch.int32),
        }

    monkeypatch.setattr(qualify_uma, "_build_fixed_graph", fixed_graph)
    fixture, native = _to_fixture_json(
        systems,
        cutoff=3.0,
        config=SimpleNamespace(task_names=("omol", "omat", "omc")),
        stress_tasks=("omat",),
    )
    assert fixture["default_conditioning_tasks"] == ["omol", "omat"]
    assert fixture["task_names"] == ["omol", "omat", "omc"]
    assert fixture["stress_tasks"] == ["omat"]
    assert fixture["finite_difference_task"] == "omat"
    assert fixture["graphs"]["h2o"]["charge"] == 0
    assert fixture["graphs"]["h2o"]["spin"] == 0
    assert fixture["graphs"]["alpha_quartz_9"]["charge"] == 0
    assert fixture["graphs"]["alpha_quartz_9"]["spin"] == 0

    default_system = {
        name: value for name, value in native["h2o"].items() if name not in ("charge", "spin")
    }
    omitted = _native_input_batch(default_system, task_index=1)
    assert "charge" not in omitted and "spin" not in omitted


@pytest.mark.parametrize(
    ("stress_tasks", "omc_has_stress"),
    (
        (("omat",), False),
        (("omat", "omc"), True),
    ),
    ids=("omc-energy-forces-only", "omc-stress-supervised"),
)
def test_uma_qualification_compares_omc_energy_forces_and_supervised_stress(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    stress_tasks: tuple[str, ...],
    omc_has_stress: bool,
) -> None:
    public_tasks = ("omol", "omat", "omc")
    task_indices = {name: index for index, name in enumerate(public_tasks)}

    class Model:
        config = SimpleNamespace(task_names=public_tasks)

        def make_predictor(self, _batch: object, _request: object):
            def predict(batch: dict[str, int]) -> dict[str, torch.Tensor]:
                return {
                    "energy": torch.zeros((1, 1)),
                    "forces": torch.zeros((1, 3)),
                    "stress": torch.zeros((1, 3, 3)),
                }

            return predict

    graph = {
        "atomic_numbers": torch.ones(1, dtype=torch.int32),
        "edge_index": torch.empty((2, 0), dtype=torch.int32),
        "pbc": torch.zeros(3, dtype=torch.bool),
    }
    source_tasks = {}
    for task in public_tasks:
        reference = {"energy": [0.0], "forces": [[0.0, 0.0, 0.0]]}
        if task in stress_tasks:
            reference["stress"] = [0.0] * 9
        source_tasks[task] = reference
    source_output = {"graphs": {"h2o": source_tasks}}
    monkeypatch.setattr(
        qualify_uma,
        "_native_input_batch",
        lambda _graph, task_index: {"task_index": task_index},
    )
    output = tmp_path / "omc-qualification.json"
    report = {"graphs": {}}

    native_results = qualify_uma._compare_native_outputs(
        Model(),
        {"h2o": graph},
        source_output,
        task_indices,
        stress_tasks,
        report,
        output,
    )

    assert native_results is not None
    omc_metrics = report["graphs"]["h2o"]["tasks"]["omc"]
    assert set(omc_metrics) == (
        {"energy", "forces", "stress"} if omc_has_stress else {"energy", "forces"}
    )
