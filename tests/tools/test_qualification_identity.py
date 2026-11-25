# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

"""Deterministic source and artifact identity checks for qualification reports."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

import tools.qualify_uma as parity_qualifier
from tools._checkpoints import sha256_file
from tools._qualification_identity import build_qualification_identity, source_file_manifest


def _uma_provenance(source_digest: str, stress_tasks: list[str]) -> dict[str, object]:
    """Build the current nested UMA conversion record for qualifier fixtures."""
    return {
        "conversion": {
            "source": {"sha256": source_digest},
            "export": {
                "schema_version": 1,
                "source_model_class": "Fixture",
                "metadata": {
                    "schema_version": 1,
                    "source_model_class": "Fixture",
                    "tasks": [
                        {"property": "stress", "level": "system", "datasets": [name]}
                        for name in stress_tasks
                    ],
                },
            },
        }
    }


def _install_numerical_parity_fixtures(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    *,
    native_energy: torch.Tensor,
    reference_error: Exception | None = None,
    runner_error: Exception | None = None,
    prediction_error: Exception | None = None,
) -> tuple[list[str], dict[str, int], dict[str, Path], str]:
    checkpoint = tmp_path / "native.safetensors"
    source = tmp_path / "source.pt"
    upstream_python = tmp_path / "python"
    output = tmp_path / "parity.json"
    work_dir = tmp_path / "work"
    checkpoint.write_bytes(b"native checkpoint fixture")
    source.write_bytes(b"trusted source fixture")
    upstream_python.write_bytes(b"upstream interpreter fixture")
    source_digest = sha256_file(source)
    calls = {"reference": 0, "predictor_created": 0, "predictor_called": 0}

    class _Config:
        cutoff = 6.0
        task_names = ("omol", "omat")

        @staticmethod
        def task_index(name: str) -> int:
            return _Config.task_names.index(name)

    class _Model:
        config = _Config()
        _source_provenance = _uma_provenance(source_digest, ["omat"])

        def requires_grad_(self, unused_value: bool) -> _Model:
            return self

        def eval(self) -> _Model:
            return self

        def make_predictor(self, *args: object, **kwargs: object):
            calls["predictor_created"] += 1
            if runner_error is not None:
                raise runner_error

            def predict(unused_batch: object) -> dict[str, torch.Tensor]:
                calls["predictor_called"] += 1
                if prediction_error is not None:
                    raise prediction_error
                return {
                    "energy": native_energy,
                    "forces": torch.zeros((1, 3), dtype=torch.float32),
                    "stress": torch.zeros((1, 3, 3), dtype=torch.float32),
                }

            return predict

    model = _Model()
    monkeypatch.setattr(
        parity_qualifier.UMAModel,
        "from_checkpoint",
        classmethod(lambda cls, *args, **kwargs: model),
    )
    graphs = {
        "h2o": {
            "atomic_numbers": torch.ones(3, dtype=torch.int32),
            "edge_index": torch.tensor(((0,), (1,)), dtype=torch.int32),
            "pbc": torch.zeros(3, dtype=torch.bool),
        },
        "alpha_quartz_9": {
            "atomic_numbers": torch.ones(9, dtype=torch.int32),
            "edge_index": torch.tensor(((0,), (1,)), dtype=torch.int32),
            "pbc": torch.ones(3, dtype=torch.bool),
        },
    }
    monkeypatch.setattr(parity_qualifier, "_make_fixture_systems", lambda device: {})
    monkeypatch.setattr(
        parity_qualifier, "_to_fixture_json", lambda systems, cutoff, config, tasks: ({}, graphs)
    )
    monkeypatch.setattr(parity_qualifier, "_native_input_batch", lambda graph, task_index: {})

    def run_reference(**kwargs: object) -> dict[str, object]:
        calls["reference"] += 1
        if reference_error is not None:
            raise reference_error
        return {
            "source_sha256": source_digest,
            "torch_version": "fixture-torch",
            "torch_cuda_version": None,
            "torch_git_version": "fixture-git",
            "fairchem_core_version": "fixture-fairchem",
            "device_identity": {"resolved": "cpu"},
            "graphs": {
                "h2o": {
                    "omol": {"energy": [1.0], "forces": [[0.0, 0.0, 0.0]]},
                }
            },
            "conditioning_defaults": {},
            "finite_difference": {},
        }

    monkeypatch.setattr(parity_qualifier, "_run_reference", run_reference)
    arguments = [
        "--source",
        str(source),
        "--checkpoint",
        str(checkpoint),
        "--upstream-python",
        str(upstream_python),
        "--device",
        "cpu",
        "--output",
        str(output),
        "--work-dir",
        str(work_dir),
    ]
    paths = {
        "checkpoint": checkpoint,
        "source": source,
        "output": output,
    }
    return arguments, calls, paths, source_digest


def test_source_file_manifest_is_stably_ordered_and_tracks_content(tmp_path: Path) -> None:
    (tmp_path / "nvalchemi_models").mkdir()
    (tmp_path / "nvalchemi_models" / "conversion").mkdir(parents=True)
    (tmp_path / "nvalchemi_models" / "conversion" / "_uma_source.py").write_text(
        "source = 1\n", encoding="utf-8"
    )
    (tmp_path / "nvalchemi_models" / "conversion" / "_qualification_report.py").write_text(
        "report = 1\n", encoding="utf-8"
    )
    (tmp_path / "nvalchemi_models" / "z.py").write_text("z = 1\n", encoding="utf-8")
    (tmp_path / "nvalchemi_models" / "a.py").write_text("a = 1\n", encoding="utf-8")
    (tmp_path / "nvalchemi_models" / "conversion" / "convert.py").write_text(
        "convert = 1\n", encoding="utf-8"
    )

    first = source_file_manifest(tmp_path)
    second = source_file_manifest(tmp_path)

    assert first == second
    assert [entry["path"] for entry in first["files"]] == sorted(
        entry["path"] for entry in first["files"]
    )
    manifest_paths = {entry["path"] for entry in first["files"]}
    assert "nvalchemi_models/conversion/_uma_source.py" in manifest_paths
    assert "nvalchemi_models/conversion/_qualification_report.py" in manifest_paths
    assert first["files"][0]["path"] == "nvalchemi_models/a.py"
    (tmp_path / "nvalchemi_models" / "a.py").write_text("a = 2\n", encoding="utf-8")
    assert source_file_manifest(tmp_path)["sha256"] != first["sha256"]
    for helper in ("_uma_source.py", "_qualification_report.py"):
        before = source_file_manifest(tmp_path)["sha256"]
        path = tmp_path / "nvalchemi_models" / "conversion" / helper
        path.write_text(path.read_text(encoding="utf-8") + "changed = True\n", encoding="utf-8")
        assert source_file_manifest(tmp_path)["sha256"] != before


def test_qualification_defaults_and_fixed_tolerance_boundaries(tmp_path: Path) -> None:
    arguments = [
        "--source",
        str(tmp_path / "source.pt"),
        "--checkpoint",
        str(tmp_path / "native.safetensors"),
        "--output",
        str(tmp_path / "report.json"),
    ]
    parsed = parity_qualifier.parse_args(arguments)
    assert parsed.work_dir == Path(tempfile.gettempdir()) / "uma-qualification"
    explicit_work_dir = tmp_path / "custom-work"
    assert parity_qualifier.parse_args(
        [*arguments, "--work-dir", str(explicit_work_dir)]
    ).work_dir == (explicit_work_dir)

    assert parity_qualifier._TOLERANCES == {
        "energy_max_abs": 1.0e-3,
        "energy_rms_abs": 1.0e-3,
        "force_relative_rms": 1.0e-3,
        "near_zero_force_reference_rms": 1.0e-5,
        "near_zero_force_max_abs": 1.0e-5,
        "stress_max_abs": 1.0e-3,
        "stress_rms_abs": 1.0e-4,
        "stress_fd_max_abs": 5.0e-3,
        "stress_fd_rms_abs": 2.0e-3,
    }
    assert parity_qualifier._energy_passes({"max_abs": 1.0e-3, "rms_abs": 1.0e-3})
    assert not parity_qualifier._energy_passes({"max_abs": 1.0001e-3, "rms_abs": 0.0})
    assert parity_qualifier._force_passes(
        {"reference_rms": 0.999e-5, "max_abs": 1.0e-5, "relative_rms": 1.0}
    )
    assert not parity_qualifier._force_passes(
        {"reference_rms": 0.999e-5, "max_abs": 1.0001e-5, "relative_rms": 0.0}
    )
    assert parity_qualifier._force_passes(
        {"reference_rms": 1.0e-5, "max_abs": 1.0, "relative_rms": 1.0e-3}
    )
    assert parity_qualifier._stress_passes({"max_abs": 1.0e-3, "rms_abs": 1.0e-4})
    assert parity_qualifier._fd_stress_passes({"max_abs": 5.0e-3, "rms_abs": 2.0e-3})


def test_parity_cli_help_describes_release_task_coverage(
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit) as result:
        parity_qualifier.parse_args(["--help"])

    assert result.value.code == 0
    help_text = " ".join(capsys.readouterr().out.split())
    assert "public ``omol`` and ``omat`` tasks" in help_text
    assert "including ``omc``" in help_text
    assert "stress supervision for ``omat``" in help_text


def test_identity_matches_supplied_source_to_checkpoint_provenance(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[2]
    checkpoint = tmp_path / "native.pt"
    source = tmp_path / "source.pt"
    checkpoint.write_bytes(b"native checkpoint")
    source.write_bytes(b"upstream checkpoint")
    source_digest = sha256_file(source)
    identity = build_qualification_identity(
        root=root,
        checkpoint=checkpoint,
        source=source,
        source_provenance={"source_model_class": "Fixture", "source_sha256": source_digest},
        device="cpu",
        fixture={"name": "fixture"},
        tasks=("energy",),
        tolerances={"rtol": 1.0e-3},
        environment={"python": "test"},
    )

    assert identity["native_checkpoint"]["sha256"] == sha256_file(checkpoint)
    assert identity["source_artifact"]["sha256"] == source_digest
    assert identity["source_matches_provenance"] is True
    assert identity["identity_failures"] == []


@pytest.mark.parametrize(
    ("native_energy", "reference_error", "expected_stage", "preexisting_success"),
    (
        (
            torch.tensor([float("nan")]),
            None,
            "native_output:h2o:omol:energy",
            False,
        ),
        (
            torch.tensor([1.0, 2.0]),
            None,
            "native_output:h2o:omol:energy",
            True,
        ),
        (
            torch.tensor([1.0]),
            ValueError("reference worker rejected nonfinite energy"),
            "fairchem_reference_execution",
            False,
        ),
    ),
    ids=("nonfinite-native", "shape-mismatch-native", "reference-execution"),
)
def test_parity_cli_writes_identity_rich_report_for_numerical_failures(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    native_energy: torch.Tensor,
    reference_error: Exception | None,
    expected_stage: str,
    preexisting_success: bool,
) -> None:
    arguments, calls, paths, source_digest = _install_numerical_parity_fixtures(
        monkeypatch,
        tmp_path,
        native_energy=native_energy,
        reference_error=reference_error,
    )
    output = paths["output"]
    if preexisting_success:
        output.write_text(json.dumps({"passed": True}), encoding="utf-8")
    else:
        assert not output.exists()

    status = parity_qualifier.main(arguments)

    assert status == 1
    assert output.is_file()
    report = json.loads(output.read_text(encoding="utf-8"))
    identity = report["identity"]
    assert report["passed"] is False
    assert report["tolerances"] == parity_qualifier._TOLERANCES
    assert identity["native_checkpoint"]["sha256"] == sha256_file(paths["checkpoint"])
    assert identity["source_artifact"]["sha256"] == sha256_file(paths["source"])
    assert identity["source_provenance"]["source_sha256"] == source_digest
    assert identity["source_matches_provenance"] is True
    root = Path(__file__).resolve().parents[2]
    assert identity["source_files"]["sha256"] == source_file_manifest(root)["sha256"]
    assert report["failure"]["stage"] == expected_stage
    assert report["failure"]["type"] == "ValueError"
    if reference_error is None:
        assert "finite and have matching shapes" in report["failure"]["message"]
        assert calls["predictor_created"] == 1
        assert calls["predictor_called"] == 1
    else:
        assert report["failure"]["message"] == str(reference_error)
        assert calls["predictor_created"] == 0
        assert calls["predictor_called"] == 0
    assert calls["reference"] == 1


@pytest.mark.parametrize(
    ("runner_error", "prediction_error", "expected_stage"),
    (
        (RuntimeError("native runner failed"), None, "native_runner_creation"),
        (None, RuntimeError("native prediction failed"), "native_output:h2o:omol:execution"),
    ),
)
def test_parity_cli_reports_native_runner_and_prediction_failures(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    runner_error: Exception | None,
    prediction_error: Exception | None,
    expected_stage: str,
) -> None:
    arguments, _calls, paths, _source_digest = _install_numerical_parity_fixtures(
        monkeypatch,
        tmp_path,
        native_energy=torch.tensor([1.0]),
        runner_error=runner_error,
        prediction_error=prediction_error,
    )
    output = paths["output"]
    output.write_text(json.dumps({"passed": True}), encoding="utf-8")

    assert parity_qualifier.main(arguments) == 1
    report = json.loads(output.read_text(encoding="utf-8"))
    printed = json.loads(capsys.readouterr().out)

    assert printed == report
    assert report["passed"] is False
    assert report["failure"]["stage"] == expected_stage
    assert report["failure"]["type"] == "RuntimeError"
    assert report["failure"]["message"] == str(runner_error or prediction_error)
    assert report["identity"]["source_matches_provenance"] is True
    if expected_stage.startswith("native_output:"):
        assert report["failure"]["graph"] == "h2o"
        assert report["failure"]["task"] == "omol"


def test_parity_cli_reports_native_checkpoint_load_failure_without_fake_identity(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    arguments, _calls, paths, _source_digest = _install_numerical_parity_fixtures(
        monkeypatch,
        tmp_path,
        native_energy=torch.tensor([1.0]),
    )

    def fail_load(cls: type, *args: object, **kwargs: object) -> None:
        raise OSError("native load failed")

    monkeypatch.setattr(parity_qualifier.UMAModel, "from_checkpoint", classmethod(fail_load))
    paths["output"].write_text(json.dumps({"passed": True}), encoding="utf-8")

    assert parity_qualifier.main(arguments) == 1
    report = json.loads(paths["output"].read_text(encoding="utf-8"))

    assert report["passed"] is False
    assert "identity" not in report
    assert report["failure"] == {
        "stage": "native_checkpoint_loading",
        "type": "OSError",
        "message": "native load failed",
    }


@pytest.mark.parametrize(
    ("task_names", "stress_tasks", "expected_message"),
    (
        (("omat",), ["omat"], "public tasks"),
        (("omol",), [], "public tasks"),
        (("omol", "omat"), [], "stress supervision"),
    ),
    ids=("missing-omol", "missing-omat", "omat-not-stress-supervised"),
)
def test_qualifier_prerequisites_fail_before_fixture_creation_with_identity(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    task_names: tuple[str, ...],
    stress_tasks: list[str],
    expected_message: str,
) -> None:
    arguments, _calls, paths, _source_digest = _install_numerical_parity_fixtures(
        monkeypatch,
        tmp_path,
        native_energy=torch.tensor([1.0]),
    )
    loaded_model = parity_qualifier.UMAModel.from_checkpoint(
        paths["checkpoint"], device=torch.device("cpu")
    )
    loaded_model.config.task_names = task_names
    loaded_model._source_provenance["conversion"]["export"]["metadata"]["tasks"] = [
        {"property": "stress", "level": "system", "datasets": [name]} for name in stress_tasks
    ]
    monkeypatch.setattr(
        parity_qualifier,
        "_make_fixture_systems",
        lambda _device: pytest.fail("qualification prerequisite reached fixture creation"),
    )

    assert parity_qualifier.main(arguments) == 1
    report = json.loads(paths["output"].read_text(encoding="utf-8"))

    assert report["passed"] is False
    assert report["failure"]["stage"] == "qualification_fixture_preparation"
    assert expected_message in report["failure"]["message"]
    assert report["identity"]["source_artifact"]["sha256"] == sha256_file(paths["source"])
    assert report["identity"]["source_matches_provenance"] is True


def test_parity_cli_preserves_completed_comparisons_when_stress_stencil_fails(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    checkpoint = tmp_path / "native.safetensors"
    source = tmp_path / "source.pt"
    upstream_python = tmp_path / "python"
    output = tmp_path / "parity.json"
    checkpoint.write_bytes(b"native checkpoint fixture")
    source.write_bytes(b"trusted source fixture")
    upstream_python.write_bytes(b"upstream interpreter fixture")
    source_digest = sha256_file(source)

    def graph(num_atoms: int) -> dict[str, torch.Tensor]:
        return {
            "atomic_numbers": torch.ones(num_atoms, dtype=torch.int32),
            "positions": torch.zeros((num_atoms, 3), dtype=torch.float32),
            "edge_index": torch.tensor([[0, 1], [1, 0]], dtype=torch.int32),
            "shifts": torch.zeros((2, 3), dtype=torch.int32),
            "cell": torch.eye(3, dtype=torch.float32) * 8,
            "pbc": torch.ones(3, dtype=torch.bool),
            "charge": torch.tensor(0, dtype=torch.int32),
            "spin": torch.tensor(0, dtype=torch.int32),
        }

    native_graphs = {"h2o": graph(3), "alpha_quartz_9": graph(9)}

    class _Config:
        cutoff = 6.0
        task_names = ("omol", "omat")

        @staticmethod
        def task_index(name: str) -> int:
            return _Config.task_names.index(name)

    class _Model:
        config = _Config()
        _source_provenance = _uma_provenance(source_digest, ["omat"])

        def requires_grad_(self, unused_value: bool) -> _Model:
            return self

        def eval(self) -> _Model:
            return self

        def make_predictor(self, unused_batch: object, unused_request: object):
            def predict(batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
                num_atoms = batch["atomic_numbers"].numel()
                return {
                    "energy": torch.zeros((1, 1)),
                    "forces": torch.zeros((num_atoms, 3)),
                    "stress": torch.zeros((1, 3, 3)),
                }

            return predict

    model = _Model()
    monkeypatch.setattr(
        parity_qualifier.UMAModel,
        "from_checkpoint",
        classmethod(lambda cls, *args, **kwargs: model),
    )
    monkeypatch.setattr(parity_qualifier, "_make_fixture_systems", lambda device: {})
    monkeypatch.setattr(
        parity_qualifier,
        "_to_fixture_json",
        lambda systems, cutoff, config, tasks: ({}, native_graphs),
    )

    def reference_graph(current: dict[str, torch.Tensor], *, stress: bool) -> dict[str, object]:
        values: dict[str, object] = {
            "energy": [0.0],
            "forces": [[0.0, 0.0, 0.0] for _ in range(current["atomic_numbers"].numel())],
        }
        if stress:
            values["stress"] = [0.0] * 9
        return values

    source_output = {
        "source_sha256": source_digest,
        "torch_version": "fixture-torch",
        "torch_cuda_version": None,
        "torch_git_version": "fixture-git",
        "fairchem_core_version": "fixture-fairchem",
        "device_identity": {"resolved": "cpu"},
        "graphs": {
            name: {
                task: reference_graph(current, stress=task == "omat") for task in _Config.task_names
            }
            for name, current in native_graphs.items()
        },
        "conditioning_defaults": {
            task: reference_graph(native_graphs["h2o"], stress=False)
            for task in parity_qualifier._DEFAULT_CONDITIONING_TASKS
        },
        "finite_difference": {
            "alpha_quartz_9": {
                f"{component}_{suffix}": 0.0
                for component in parity_qualifier._STRESS_COMPONENTS
                for suffix in ("plus", "minus")
            }
        },
    }
    monkeypatch.setattr(parity_qualifier, "_run_reference", lambda **kwargs: source_output)

    def fail_native_energy(*args: object, **kwargs: object) -> float:
        raise RuntimeError("stencil failed")

    monkeypatch.setattr(parity_qualifier, "_native_energy", fail_native_energy)

    status = parity_qualifier.main(
        [
            "--source",
            str(source),
            "--checkpoint",
            str(checkpoint),
            "--upstream-python",
            str(upstream_python),
            "--device",
            "cpu",
            "--output",
            str(output),
            "--work-dir",
            str(tmp_path / "work"),
        ]
    )
    report = json.loads(output.read_text(encoding="utf-8"))

    assert status == 1
    assert report["passed"] is False
    assert report["graphs"]["h2o"]["tasks"]["omol"]["energy"]["passed"] is True
    assert report["conditioning_defaults"]["omat"]["forces"]["passed"] is True
    assert report["failure"] == {
        "stage": "finite_difference:xx_plus",
        "type": "RuntimeError",
        "message": "stencil failed",
        "graph": "alpha_quartz_9",
        "task": "omat",
        "component": "xx",
    }


@pytest.mark.parametrize(
    ("source_provenance", "failure_message"),
    (
        ({}, "missing valid source provenance identity or digest"),
        (
            _uma_provenance("0" * 64, ["omat"]),
            "supplied source SHA-256 does not match native checkpoint provenance",
        ),
    ),
    ids=("missing", "digest-mismatch"),
)
def test_parity_report_rejects_bad_source_identity_before_prediction(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    source_provenance: dict[str, object],
    failure_message: str,
) -> None:
    checkpoint = tmp_path / "scratch.safetensors"
    source = tmp_path / "source.pt"
    upstream_python = tmp_path / "python"
    output = tmp_path / "parity.json"
    checkpoint.write_bytes(b"scratch model")
    source.write_bytes(b"upstream fixture")
    upstream_python.write_bytes(b"interpreter")

    class _Model:
        config = SimpleNamespace(cutoff=6.0, task_names=("omol", "omat"))

        def __init__(self) -> None:
            self._source_provenance = source_provenance

        def requires_grad_(self, unused_value: bool) -> _Model:
            return self

        def eval(self) -> _Model:
            return self

        def make_predictor(self, *args: object, **kwargs: object) -> None:
            pytest.fail("identity failure reached native predictor execution")

    model = _Model()
    monkeypatch.setattr(
        parity_qualifier.UMAModel,
        "from_checkpoint",
        classmethod(lambda cls, *args, **kwargs: model),
    )
    monkeypatch.setattr(
        parity_qualifier,
        "_run_reference",
        lambda **kwargs: pytest.fail("identity failure reached reference execution"),
    )

    status = parity_qualifier.main(
        [
            "--source",
            str(source),
            "--checkpoint",
            str(checkpoint),
            "--upstream-python",
            str(upstream_python),
            "--device",
            "cpu",
            "--output",
            str(output),
        ]
    )
    report = json.loads(output.read_text(encoding="utf-8"))

    assert status == 1
    assert report["passed"] is False
    assert report["identity"]["source_artifact"]["sha256"] == sha256_file(source)
    assert report["identity"]["source_matches_provenance"] is False
    assert any(failure_message in reason for reason in report["identity"]["identity_failures"])


def test_parity_cli_reports_native_device_identity_failure_with_built_identity(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    arguments, _calls, paths, _source_digest = _install_numerical_parity_fixtures(
        monkeypatch,
        tmp_path,
        native_energy=torch.tensor([1.0]),
    )
    arguments[arguments.index("--device") + 1] = "cuda"
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)

    def fail_identity(unused_device: torch.device) -> dict[str, object] | None:
        raise RuntimeError("native CUDA identity query failed")

    monkeypatch.setattr(parity_qualifier, "_native_device_identity", fail_identity)

    assert parity_qualifier.main(arguments) == 1
    report = json.loads(paths["output"].read_text(encoding="utf-8"))

    assert report["failure"] == {
        "stage": "native_device_identity",
        "type": "RuntimeError",
        "message": "native CUDA identity query failed",
    }
    assert report["identity"]["native_checkpoint"]["sha256"] == sha256_file(paths["checkpoint"])
    assert report["identity"]["source_artifact"]["sha256"]


def test_parity_cli_reports_device_setup_failure_after_path_admission(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    arguments, calls, paths, _source_digest = _install_numerical_parity_fixtures(
        monkeypatch,
        tmp_path,
        native_energy=torch.tensor([1.0]),
    )
    arguments[arguments.index("--device") + 1] = "cuda"
    paths["output"].write_text(json.dumps({"passed": True, "stale": True}), encoding="utf-8")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    assert parity_qualifier.main(arguments) == 1
    report = json.loads(paths["output"].read_text(encoding="utf-8"))

    assert report["passed"] is False
    assert "stale" not in report
    assert report["failure"]["stage"] == "runtime_setup"
    assert report["failure"]["type"] == "RuntimeError"
    assert calls["predictor_created"] == 0


def test_parity_retains_energy_when_force_comparison_fails_within_same_task(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    arguments, _calls, paths, _source_digest = _install_numerical_parity_fixtures(
        monkeypatch,
        tmp_path,
        native_energy=torch.tensor([1.0]),
    )
    original_metric = parity_qualifier._metric

    def fail_force_metric(reference: object, actual: object) -> dict[str, float]:
        if isinstance(actual, torch.Tensor) and actual.ndim == 2:
            raise RuntimeError("same-task force metric failed")
        return original_metric(reference, actual)  # type: ignore[arg-type]

    monkeypatch.setattr(parity_qualifier, "_metric", fail_force_metric)

    assert parity_qualifier.main(arguments) == 1
    report = json.loads(paths["output"].read_text(encoding="utf-8"))
    task_report = report["graphs"]["h2o"]["tasks"]["omol"]

    assert report["failure"]["stage"] == "native_output:h2o:omol:forces"
    assert report["failure"]["graph"] == "h2o"
    assert report["failure"]["task"] == "omol"
    assert task_report["energy"]["passed"] is True
    assert "forces" not in task_report


def test_conditioning_defaults_retains_energy_when_same_task_force_comparison_fails(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    class _Model:
        def make_predictor(self, unused_batch: object, unused_request: object):
            return lambda unused_current: {
                "energy": torch.tensor([0.0]),
                "forces": torch.zeros((1, 3)),
            }

    monkeypatch.setattr(parity_qualifier, "_native_input_batch", lambda batch, index: batch)
    original_metric = parity_qualifier._metric

    def fail_force_metric(reference: object, actual: object) -> dict[str, float]:
        if isinstance(actual, torch.Tensor) and actual.ndim == 2:
            raise RuntimeError("conditioning force metric failed")
        return original_metric(reference, actual)  # type: ignore[arg-type]

    monkeypatch.setattr(parity_qualifier, "_metric", fail_force_metric)
    output = tmp_path / "conditioning.json"
    report: dict[str, object] = {"conditioning_defaults": {}}
    source_output = {
        "conditioning_defaults": {
            task: {"energy": [0.0], "forces": [[0.0, 0.0, 0.0]]}
            for task in parity_qualifier._DEFAULT_CONDITIONING_TASKS
        }
    }

    assert not parity_qualifier._compare_conditioning_defaults(
        _Model(),
        {},
        source_output,
        {"omol": 0, "omat": 1},
        torch.device("cpu"),
        report,  # type: ignore[arg-type]
        output,
    )
    written = json.loads(output.read_text(encoding="utf-8"))

    assert written["failure"]["stage"] == "conditioning_defaults:omol:forces"
    assert written["failure"]["task"] == "omol"
    assert written["conditioning_defaults"]["omol"]["energy"]["passed"] is True
    assert "forces" not in written["conditioning_defaults"]["omol"]


def test_conditioning_defaults_reports_input_preparation_failure(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    def fail_input(*_args: object, **_kwargs: object) -> None:
        raise RuntimeError("conditioning batch construction failed")

    monkeypatch.setattr(parity_qualifier, "_native_input_batch", fail_input)
    output = tmp_path / "conditioning-input.json"
    report: dict[str, object] = {"conditioning_defaults": {}}

    assert not parity_qualifier._compare_conditioning_defaults(
        object(),
        {},
        {},
        {"omol": 0},
        torch.device("cpu"),
        report,
        output,  # type: ignore[arg-type]
    )
    written = json.loads(output.read_text(encoding="utf-8"))

    assert written["failure"] == {
        "stage": "conditioning_defaults:input_preparation",
        "type": "RuntimeError",
        "message": "conditioning batch construction failed",
    }


def test_stress_stencil_reports_direction_setup_failure(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    original_zeros = torch.zeros

    def fail_direction(size: object, *args: object, **kwargs: object) -> torch.Tensor:
        if tuple(size) == (3, 3):  # type: ignore[arg-type]
            raise RuntimeError("stress direction allocation failed")
        return original_zeros(size, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(parity_qualifier.torch, "zeros", fail_direction)
    output = tmp_path / "stress-setup.json"
    report: dict[str, object] = {"finite_difference": {}}
    quartz = {"positions": original_zeros((9, 3)), "cell": torch.eye(3)}

    assert not parity_qualifier._compare_finite_difference_stress(
        object(),
        quartz,
        {"finite_difference": {"alpha_quartz_9": {}}},
        {},
        0,
        torch.device("cpu"),
        report,  # type: ignore[arg-type]
        output,
    )
    written = json.loads(output.read_text(encoding="utf-8"))

    assert written["failure"] == {
        "stage": "finite_difference:xx:setup",
        "type": "RuntimeError",
        "message": "stress direction allocation failed",
        "graph": "alpha_quartz_9",
        "task": "omat",
        "component": "xx",
    }
