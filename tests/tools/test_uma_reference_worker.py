# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

"""CPU checks for the FairChem reference worker's device boundary."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
import torch

from tools.conversion import _uma_reference_worker
from tools.conversion._uma_source import source_tasks_for_dataset
from tools.converter._process import run_upstream


def test_cuda_index_is_kept_for_local_tensors_and_normalized_for_fairchem(
    monkeypatch,
    tmp_path: Path,
) -> None:
    source = tmp_path / "source.pt"
    graphs = tmp_path / "graphs.json"
    output = tmp_path / "reference.json"
    source.write_bytes(b"source checkpoint")
    graphs.write_text(
        json.dumps(
            {
                "task_names": ["omol"],
                "stress_tasks": [],
                "graphs": {"h2o": {}},
                "default_conditioning_tasks": [],
                "finite_difference_graphs": {},
            }
        ),
        encoding="utf-8",
    )

    calls: dict[str, str] = {}
    tasks = {
        "energy": SimpleNamespace(
            property="energy", level="system", datasets=("omol",), name="omol_energy"
        ),
        "forces": SimpleNamespace(
            property="forces", level="atom", datasets=("omol",), name="omol_forces"
        ),
    }
    unit = SimpleNamespace(model=SimpleNamespace(module=SimpleNamespace(tasks=tasks)))

    class _InferenceSettings:
        def __init__(self, **kwargs: object) -> None:
            self.kwargs = kwargs

    def load_predict_unit(
        unused_source: Path,
        *,
        inference_settings: object,
        overrides: dict[str, object],
        device: str,
        seed: int,
    ) -> SimpleNamespace:
        calls["fairchem_device"] = device
        calls["seed"] = str(seed)
        calls["overrides"] = str(overrides)
        return unit

    def prediction_values(*args: object, device, **kwargs: object) -> dict[str, object]:
        calls["input_device"] = str(device)
        return {"energy": [0.0], "forces": [[0.0, 0.0, 0.0]]}

    module_names = (
        "fairchem",
        "fairchem.core",
        "fairchem.core.units",
        "fairchem.core.units.mlip_unit",
    )
    modules = {name: ModuleType(name) for name in module_names}
    for name in module_names[:-1]:
        modules[name].__path__ = []
    modules["fairchem.core.units.mlip_unit"].InferenceSettings = _InferenceSettings
    modules["fairchem.core.units.mlip_unit"].load_predict_unit = load_predict_unit
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)

    monkeypatch.setattr(_uma_reference_worker.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        _uma_reference_worker.torch.cuda,
        "set_device",
        lambda device: calls.__setitem__("selected_device", str(device)),
    )
    monkeypatch.setattr(_uma_reference_worker.torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(
        _uma_reference_worker.torch.cuda, "get_device_name", lambda index: "Fixture GPU"
    )
    monkeypatch.setattr(
        _uma_reference_worker.torch.cuda, "get_device_capability", lambda index: (8, 9)
    )
    monkeypatch.setattr(
        _uma_reference_worker.importlib.metadata,
        "version",
        lambda name: "fixture-version",
    )
    monkeypatch.setattr(
        _uma_reference_worker,
        "_prediction_values",
        prediction_values,
    )
    monkeypatch.setattr(
        _uma_reference_worker,
        "source_predictor_configuration",
        lambda _path: ({"backbone": {"charge_balanced_channels": []}}, False, ()),
    )

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "uma-reference-worker",
            "--source",
            str(source),
            "--graphs",
            str(graphs),
            "--output",
            str(output),
            "--device",
            "cuda:0",
        ],
    )
    status = _uma_reference_worker.main()
    report = json.loads(output.read_text(encoding="utf-8"))

    assert status == 0
    assert calls["selected_device"] == "cuda:0"
    assert calls["fairchem_device"] == "cuda"
    assert calls["input_device"] == "cuda:0"
    assert calls["seed"] == "41"
    assert "charge_balanced_channels" in calls["overrides"]
    assert report["device"] == "cuda:0"
    assert report["device_identity"] == {
        "resolved": "cuda:0",
        "name": "Fixture GPU",
        "capability": [8, 9],
    }


def test_reference_and_capacity_share_task_selection_and_live_physical_gradients(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tools.capacity import _uma as capacity_uma

    class Normalizer:
        @staticmethod
        def denorm(value):
            return 2.0 * value

    value = torch.tensor(1.5, requires_grad=True)
    tasks = {
        "energy": SimpleNamespace(
            name="osc_energy",
            property="energy",
            level="system",
            datasets=("osc",),
            normalizer=Normalizer(),
            element_references=None,
        ),
        "forces": SimpleNamespace(
            name="osc_forces",
            property="forces",
            level="atom",
            datasets=("osc",),
            normalizer=Normalizer(),
            element_references=None,
        ),
        "stress": SimpleNamespace(
            name="osc_stress",
            property="stress",
            level="system",
            datasets=("osc",),
            normalizer=Normalizer(),
            element_references=None,
        ),
    }
    selected_tasks = source_tasks_for_dataset(tasks, "osc")
    assert capacity_uma._source_tasks(tasks, "osc") == selected_tasks
    outputs = {"osc_energy": value, "osc_forces": value.reshape(1), "osc_stress": value}
    assert capacity_uma._select_source_outputs(outputs, selected_tasks) == {
        name: outputs[task.name] for name, task in selected_tasks.items()
    }

    physical = capacity_uma._physical_source_outputs(
        {"osc_energy": {"energy": value}},
        {},
        {"energy": tasks["energy"]},
    )
    gradient = torch.autograd.grad(physical["energy"], value)[0]
    assert gradient.item() == 2.0

    monkeypatch.setattr(_uma_reference_worker, "_atomic_data", lambda *_args: object())
    prediction = {"osc_energy": value, "osc_forces": value.reshape(1)}
    unit = SimpleNamespace(
        model=SimpleNamespace(module=SimpleNamespace(tasks=tasks)),
        predict=lambda *_args, **_kwargs: prediction,
    )
    result = _uma_reference_worker._prediction_values(
        unit, {}, "osc", want_stress=False, device=torch.device("cpu")
    )
    assert result["energy"] == [1.5]
    assert result["forces"] == [1.5]


def test_source_task_selection_uses_property_specific_levels() -> None:
    tasks = {
        "system_energy": SimpleNamespace(
            property="energy", level="system", datasets=("osc",), name="system_energy"
        ),
        "unrelated_atom_energy": SimpleNamespace(
            property="energy", level="atom", datasets=("osc",), name="atom_energy"
        ),
        "atom_forces": SimpleNamespace(
            property="forces", level="atom", datasets=("osc",), name="atom_forces"
        ),
        "unrelated_system_forces": SimpleNamespace(
            property="forces", level="system", datasets=("osc",), name="system_forces"
        ),
        "system_stress": SimpleNamespace(
            property="stress", level="system", datasets=("osc",), name="system_stress"
        ),
    }

    selected = source_tasks_for_dataset(tasks, "osc")

    assert selected == {
        "energy": tasks["system_energy"],
        "forces": tasks["atom_forces"],
        "stress": tasks["system_stress"],
    }


@pytest.mark.parametrize(
    ("records", "expected_count"),
    (
        ((), 0),
        ((SimpleNamespace(property="energy", datasets=("osc",)),), 0),
        (
            (SimpleNamespace(property="energy", level="atom", datasets=("osc",)),),
            0,
        ),
        (
            (
                SimpleNamespace(property="energy", level="system", datasets=("osc",)),
                SimpleNamespace(property="energy", level="system", datasets=("osc",)),
            ),
            2,
        ),
    ),
    ids=("absent", "missing-level", "wrong-level", "duplicate-correct-level"),
)
def test_source_task_selection_rejects_missing_or_ambiguous_expected_level(
    records: tuple[object, ...], expected_count: int
) -> None:
    with pytest.raises(ValueError) as error:
        source_tasks_for_dataset(records, "osc", properties=("energy",))

    message = str(error.value)
    assert "energy" in message
    assert "osc" in message
    assert "'system'" in message
    assert f"found {expected_count}" in message


@pytest.mark.parametrize("want_stress", (False, True), ids=("energy-forces", "with-stress"))
def test_omc_reference_outputs_include_stress_only_when_supervised(
    monkeypatch: pytest.MonkeyPatch, want_stress: bool
) -> None:
    tasks = {
        "energy": SimpleNamespace(
            name="omc_energy", property="energy", level="system", datasets=("omc",)
        ),
        "forces": SimpleNamespace(
            name="omc_forces", property="forces", level="atom", datasets=("omc",)
        ),
        "stress": SimpleNamespace(
            name="omc_stress", property="stress", level="system", datasets=("omc",)
        ),
    }
    prediction = {
        "omc_energy": torch.tensor(1.0),
        "omc_forces": torch.zeros((1, 3)),
        "omc_stress": torch.zeros((1, 3, 3)),
    }
    unit = SimpleNamespace(
        model=SimpleNamespace(module=SimpleNamespace(tasks=tasks)),
        predict=lambda *_args, **_kwargs: prediction,
    )
    monkeypatch.setattr(_uma_reference_worker, "_atomic_data", lambda *_args: object())

    result = _uma_reference_worker._prediction_values(
        unit, {}, "omc", want_stress=want_stress, device=torch.device("cpu")
    )

    assert set(result) == ({"energy", "forces", "stress"} if want_stress else {"energy", "forces"})


@pytest.mark.parametrize(
    "worker_name",
    ("_uma_upstream_worker.py", "_uma_reference_worker.py"),
)
def test_uma_workers_start_as_isolated_jobs_from_an_unrelated_directory(
    tmp_path: Path, worker_name: str
) -> None:
    worker = Path(__file__).resolve().parents[2] / "tools" / "conversion" / worker_name
    with pytest.raises(subprocess.CalledProcessError) as caught:
        run_upstream(
            sys.executable,
            entry=f"{worker}:extract",
            job={"invalid": True},
            work_dir=tmp_path,
        )

    assert "job must contain exactly" in caught.value.stderr
