# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Capacity command result-file contracts."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from tools import _process, _runtime_metadata
from tools._checkpoints import CheckpointSpec, ResolvedCheckpoint
from tools.capacity import _child, _common, _validation, run
from tools.capacity._outcomes import is_cuda_oom
from tools.capacity._protocol import AIMNET2_NSE_MODEL, BenchmarkRequest, Execution, Timing


def _row(*, status: str) -> dict[str, object]:
    row: dict[str, object] = {
        "schema_version": 1,
        "model": "fixture",
        "family": "mace",
        "implementation": "native",
        "mode": "EFS",
        "execution": "compiled",
        "workload": "alpha_quartz",
        "atom_count": 576,
        "status": status,
    }
    if status == "PASS":
        row["validation"] = {"status": "PASS"}
    return row


def _request(*, atom_count: int = 576) -> dict[str, object]:
    return {
        "model": "fixture",
        "family": "mace",
        "checkpoint_path": "fixture.safetensors",
        "task": None,
        "device": "cpu",
        "atom_count": atom_count,
        "implementation": "native",
        "mode": "EFS",
        "execution": "eager",
        "variant": "nvalchemi_models",
        "precision": "float32",
        "workload_definition": {"kind": "alpha_quartz"},
        "charge": None,
        "spin_multiplicity": None,
        "timing": {"warmups": 0, "samples": 1, "min_elapsed_ms": 0.0},
    }


def test_existing_output_is_protected_before_capacity_execution(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    output = tmp_path / "results.jsonl"
    output.write_text("existing results\n", encoding="utf-8")
    monkeypatch.setattr(run, "run", lambda unused: pytest.fail("capacity unexpectedly ran"))

    with pytest.raises(FileExistsError):
        run.main(["--output", str(output)])


def test_handled_model_failure_is_serialized_as_a_schema_row(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    output = tmp_path / "results.jsonl"
    monkeypatch.setattr(run, "run", lambda unused: [_row(status="FAIL")])

    assert run.main(["--output", str(output)]) == 1
    assert json.loads(output.read_text(encoding="utf-8")) == _row(status="FAIL")


def test_native_oom_is_written_as_a_failure_row_and_returns_nonzero(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    output = tmp_path / "results.jsonl"
    row = _row(status="OOM")
    row["error"] = "CUDA out of memory"
    monkeypatch.setattr(run, "run", lambda unused: [row])

    assert run.main(["--output", str(output)]) == 1
    assert json.loads(output.read_text(encoding="utf-8")) == row


def test_force_replaces_output_only_after_a_complete_result_set(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    output = tmp_path / "results.jsonl"
    output.write_text("old\n", encoding="utf-8")
    monkeypatch.setattr(run, "run", lambda unused: [_row(status="PASS")])

    assert run.main(["--output", str(output), "--force"]) == 0
    assert json.loads(output.read_text(encoding="utf-8")) == _row(status="PASS")


@pytest.mark.parametrize(
    (
        "base_backend",
        "probe_backend",
        "probe_status",
        "later_status",
        "canonical_status",
        "qualification",
        "exit_code",
    ),
    [
        ("cute", "cute", "PASS", "PASS", "PASS", "PASS", 0),
        ("cute", "cute", "COMPILE_FAILED", "PASS", "PASS", "COMPILE_FAILED", 1),
        ("canonical_warp", "canonical_warp", "PASS", "PASS", "PASS", "UNAVAILABLE", 1),
        ("cute", "canonical_warp", "PASS", "PASS", "PASS", "UNAVAILABLE", 1),
        ("canonical_warp", "cute", "PASS", "PASS", "PASS", "UNAVAILABLE", 1),
        (None, "cute", "PASS", "PASS", "PASS", "FAIL", 1),
        ("cute", "cute", "PASS", "FAIL", "PASS", "PASS", 1),
        ("cute", "cute", "PASS", "COMPILE_FAILED", "PASS", "PASS", 1),
        ("cute", "cute", "PASS", "OOM", "PASS", "PASS", 0),
        ("cute", "cute", "PASS", "UNAVAILABLE", "PASS", "PASS", 1),
        ("cute", "cute", "PASS", "UNAVAILABLE", "OOM", "PASS", 0),
        ("cute", "cute", "PASS", "UNAVAILABLE", "MALFORMED", "PASS", 1),
        ("cute", "cute", "PASS", "UNAVAILABLE", "MISSING", "PASS", 1),
        (None, None, None, None, "PASS", "UNAVAILABLE", 1),
    ],
)
def test_aimnet2_comparison_qualification_and_ladder_results(
    monkeypatch,
    tmp_path,
    base_backend,
    probe_backend,
    probe_status,
    later_status,
    canonical_status,
    qualification,
    exit_code,
) -> None:
    source = tmp_path / "source.pt"
    native = tmp_path / "native.safetensors"
    interpreter = tmp_path / "upstream-python"
    output = tmp_path / "results.jsonl"
    source.touch()
    native.write_bytes(b"one native checkpoint")
    interpreter.touch()
    upstream = {"energy": [1.0], "forces": [0.0] * (576 * 3), "stress": [0.0] * 9}
    canonical_base = {**upstream, "energy": [1.0001]}
    canonical_next = {"energy": [2.0], "forces": [0.1] * (1125 * 3), "stress": [0.2] * 9}
    calls = []

    def ensure(spec: CheckpointSpec, **kwargs) -> ResolvedCheckpoint:
        assert spec.model == AIMNET2_NSE_MODEL
        assert spec.source_filename == "aimnet2nse_wb97m_0.pt"
        assert spec.source_sha256 == (
            "b98b3449b2a3765de6a188edff9344a38cc72df75f9d9bf68f4b898a253c5864"
        )
        return ResolvedCheckpoint(spec, source, native)

    def child(python, requests, *, expected=None, tolerances=None, same_size_reference=None):
        seed = requests[0]
        variant = seed["variant"]
        calls.append(variant)
        assert seed["atom_count"] == 576
        assert seed["mode"] == "EFS"
        if variant == "upstream":
            assert len(requests) == 1
            assert seed["checkpoint_path"] == str(source)
            return [{"status": "PASS", "validation_outputs": upstream}]
        assert seed["checkpoint_path"] == str(native)
        assert seed["timing"] == {"warmups": 1, "samples": 2, "min_elapsed_ms": 0.0}
        assert [point["atom_count"] for point in requests] == [576, 1125, 2268]
        assert tolerances == _validation.TOLERANCES
        cute = variant == "aimnet2-cute"
        assert expected == (canonical_base if cute else upstream)
        reference_status = {"MALFORMED": "INVALID", "MISSING": "INVALID"}.get(
            canonical_status, canonical_status
        )
        if not cute:
            assert same_size_reference is None
        elif reference_status == "PASS":
            assert same_size_reference == {"status": "PASS", "outputs": canonical_next}
        else:
            assert same_size_reference["status"] == reference_status
            assert "outputs" not in same_size_reference
        if cute and later_status is None:
            return [{"status": "UNAVAILABLE", "reason": "use canonical preparation"}]

        def proof(backend):
            return {"backend": backend, "fallback": cute and backend == "canonical_warp"}

        observed_base = base_backend if cute else "canonical_warp"
        observed_probe = probe_backend if cute else "canonical_warp"
        passed = {
            "status": "PASS",
            "median_ms": 2.0,
            "validation": {"status": "PASS", "kind": "finite_efs"},
        }
        if not cute:
            candidate = {
                **passed,
                "validation": {"status": "PASS", "kind": "canonical_reference"},
                "validation_outputs": canonical_next,
            }
            if canonical_status == "MALFORMED":
                candidate["validation_outputs"] = {"energy": [2.0]}
            elif canonical_status == "MISSING":
                del candidate["validation_outputs"]
            elif canonical_status == "OOM":
                candidate = {"status": "OOM"}
        elif later_status == "PASS":
            candidate = {
                **passed,
                "validation": {"status": "PASS", "kind": "cross_route_parity"},
                "execution_proof": proof("cute"),
            }
        elif reference_status != "PASS":
            candidate = {
                "status": "UNAVAILABLE",
                "validation": {"status": "UNAVAILABLE", "reference_status": reference_status},
                "reason": same_size_reference["reason"],
            }
        else:
            candidate = {"status": later_status}

        return [
            {
                "status": "PASS",
                "median_ms": 1.5,
                "first_shape_wall_ms": 1200.0,
                "validation": {"status": "PASS", "kind": "candidate"},
                "validation_outputs": canonical_base,
                "versions": {"torch": f"child-{variant}"},
                "benchmark_runtime": {
                    "configured_nse_interaction_input": "norms_first" if cute else "protected"
                },
                "execution_proof": proof(observed_base),
                "neighbor_capacity_probe": {
                    "status": probe_status if cute else "PASS",
                    "first_call_wall_ms": 370.0,
                    "execution_proof": proof(observed_probe),
                },
            },
            candidate,
            {"status": "SKIPPED_AFTER_OOM"} if candidate["status"] == "OOM" else passed,
        ]

    monkeypatch.setattr(run, "ensure_artifacts", ensure)
    monkeypatch.setattr(run, "run_child_batch", child)
    status = run.main(
        [
            "--aimnet2-cute",
            "--models",
            AIMNET2_NSE_MODEL,
            "--atoms",
            "2268,1125",
            "--device",
            "cpu",
            "--warmups",
            "1",
            "--samples",
            "2",
            "--min-elapsed-ms",
            "0",
            "--cache-dir",
            str(tmp_path),
            "--upstream-python",
            f"aimnet2={interpreter}",
            "--output",
            str(output),
        ]
    )
    rows = [json.loads(line) for line in output.read_text().splitlines()]
    assert status == exit_code
    assert calls == ["upstream", "aimnet2-canonical", "aimnet2-cute"]
    assert [row["atom_count"] for row in rows[:3]] == [576, 1125, 2268]
    if canonical_status == "OOM":
        assert [row["status"] for row in rows[:3]] == ["PASS", "OOM", "SKIPPED_AFTER_OOM"]
    else:
        assert all(row["status"] == "PASS" for row in rows[:3])
        assert rows[1]["validation"] == {
            "status": "PASS",
            "kind": "canonical_reference",
            "cross_route_parity": {"status": "REFERENCE", "reference_atom_count": 1125},
        }
        assert rows[2]["validation"]["kind"] == "finite_efs"
        assert rows[2]["validation"]["cross_route_parity"] == {"status": "NOT_RUN"}
    assert rows[1]["versions"] == {"torch": "child-aimnet2-canonical"}
    assert rows[1]["provenance"]["measurement_runtime"] == {
        "configured_nse_interaction_input": "protected"
    }
    assert rows[1]["provenance"]["measurement_order"]["native_atom_counts"] == [576, 1125, 2268]
    assert len({row["provenance"]["native_sha256"] for row in rows}) == 1
    cute = rows[3]
    assert cute["cute_qualification"]["status"] == qualification
    if later_status is None:
        assert cute["status"] == "UNAVAILABLE"
        assert cute["cute_qualification"]["reason"] == "use canonical preparation"
        return
    assert cute["status"] == "PASS"
    assert cute["provenance"]["validation_reference"]["variant"] == "aimnet2-canonical"
    assert cute["provenance"]["measurement_runtime"] == {
        "configured_nse_interaction_input": "norms_first"
    }
    assert cute["median_ms"] == 1.5
    assert cute["first_shape_wall_ms"] == 1200.0
    assert cute["execution_proof"]["fallback"] == (base_backend == "canonical_warp")
    probe = cute["neighbor_capacity_probe"]
    assert probe["status"] == probe_status
    assert probe["first_call_wall_ms"] == 370.0
    assert probe["execution_proof"]["fallback"] == (probe_backend == "canonical_warp")
    assert [row["atom_count"] for row in rows[3:]] == [576, 1125, 2268]
    assert rows[4]["status"] == later_status
    if later_status == "PASS":
        assert rows[4]["validation"]["cross_route_parity"] == {
            "status": "PASS",
            "reference_atom_count": 1125,
        }
        assert rows[4]["provenance"]["validation_reference"]["atom_count"] == 1125
    else:
        assert rows[4]["validation"]["cross_route_parity"] == {"status": "NOT_RUN"}
        assert rows[4]["median_ms"] is None
    if later_status == "OOM":
        assert rows[5]["status"] == "SKIPPED_AFTER_OOM"


@pytest.mark.parametrize("cache_from_env", [False, True])
def test_capacity_resolves_relative_paths_before_running_from_checkout(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, cache_from_env: bool
) -> None:
    monkeypatch.chdir(tmp_path)
    cache = tmp_path / "checkpoints"
    cache.mkdir()
    python = tmp_path / "runtime" / "bin" / "python"
    python.parent.mkdir(parents=True)
    python.symlink_to(sys.executable)
    output = tmp_path / "capacity.jsonl"
    monkeypatch.setenv(
        "NVALCHEMI_MODELS_CHECKPOINT_CACHE", "checkpoints" if cache_from_env else "ignored"
    )

    def ensure(spec: CheckpointSpec, *, cache_dir: Path, **kwargs: object) -> ResolvedCheckpoint:
        source = cache_dir / spec.source_filename
        native = cache_dir / f"{spec.model}.safetensors"
        source.write_bytes(b"upstream")
        native.write_bytes(b"native")
        return ResolvedCheckpoint(spec, source, native)

    def launch(command: list[str], *, cwd: Path) -> SimpleNamespace:
        assert cwd == _child.ROOT
        requests = json.loads(command[4])["requests"]
        for request in requests:
            checkpoint = Path(request["checkpoint_path"])
            assert checkpoint.is_absolute(), f"relative checkpoint sent to child: {checkpoint}"
            assert checkpoint.parent == cache
            expected = request["implementation"]
            assert (cwd / checkpoint).read_bytes() == expected.encode()
            if expected == "upstream":
                assert command[0] == str(python)
        outcome = {
            "status": "PASS",
            "validation": {"status": "PASS"},
            "validation_outputs": {"energy": [1.0], "forces": [0.0], "stress": [0.0]},
        }
        return SimpleNamespace(
            returncode=0, stdout=json.dumps([outcome] * len(requests)), stderr=""
        )

    monkeypatch.setattr(run, "ensure_artifacts", ensure)
    monkeypatch.setattr(_child, "run_with_bounded_stderr", launch)
    cache_args = [] if cache_from_env else ["--cache-dir", "checkpoints"]
    assert (
        run.main(
            [
                "--output",
                str(output),
                "--models",
                AIMNET2_NSE_MODEL,
                "--atoms",
                "576",
                "--device",
                "cpu",
                "--upstream-python",
                "aimnet2=runtime/bin/python",
                *cache_args,
            ]
        )
        == 0
    )


def test_conversion_failure_marks_only_that_model_and_preserves_jsonl(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    specs = tuple(
        CheckpointSpec(
            model=model,
            family="mace",
            task=None,
            source_url=f"https://example.invalid/{model}",
            source_sha256="0" * 64,
            source_filename=f"{model}.model",
            conversion="mace",
        )
        for model in ("first", "broken", "last")
    )
    cache_dir = tmp_path / "cache"
    python = tmp_path / "upstream-python"
    python.touch()
    output = tmp_path / "capacity.jsonl"
    upstream_points: list[tuple[str, int]] = []
    native_measurements: list[tuple[str, str, tuple[int, ...]]] = []
    monkeypatch.setattr(run, "load_manifest", lambda: specs)
    monkeypatch.setattr(run, "resolve_cache_dir", lambda unused: cache_dir)

    def ensure(spec: CheckpointSpec, **kwargs: object) -> SimpleNamespace:
        if spec.model == "broken":
            raise subprocess.CalledProcessError(
                7, ["fixture-exporter"], stderr="conversion failed in exporter"
            )
        source = cache_dir / spec.source_filename
        native = cache_dir / f"{spec.model}.safetensors"
        source.parent.mkdir(parents=True, exist_ok=True)
        source.write_bytes(b"source")
        native.write_bytes(b"native")
        status = "rebuilt" if spec.model == "first" else "reused"
        return SimpleNamespace(spec=spec, source=source, native=native, native_cache_status=status)

    monkeypatch.setattr(run, "ensure_artifacts", ensure)

    def measure(unused_python, request, atoms, **kwargs):
        assert request.execution.implementation == "native"
        native_measurements.append((request.model, request.execution.mode, atoms))
        if request.model == "first" and request.execution.implementation == "native":
            return [{"status": "FAIL", "error": "reference mismatch"}]
        return [
            {
                "status": "PASS",
                "validation_outputs": {"energy": [1.0], "forces": [1.0], "stress": [0.1]},
            }
            for _ in range(1 + len(atoms))
        ]

    def reference(unused_python, requests, **kwargs):
        assert len(requests) == 1
        point = requests[0]
        upstream_points.append((point["mode"], point["atom_count"]))
        return [
            {
                "status": "PASS",
                "validation_outputs": {
                    "energy": [1.0],
                    "forces": [1.0],
                    "stress": [0.1],
                },
                "versions": {"python": "upstream-fixture"},
            }
        ]

    monkeypatch.setattr(run, "_measure", measure)
    monkeypatch.setattr(run, "run_child_batch", reference)

    exit_code = run.main(
        [
            "--output",
            str(output),
            "--models",
            "first,broken,last",
            "--atoms",
            "1125,2268",
            "--cache-dir",
            str(cache_dir),
            "--device",
            "cpu",
            "--upstream-python",
            f"mace={python}",
        ]
    )

    rows = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
    captured = capsys.readouterr()
    assert exit_code == 1
    assert len(rows) == 14
    assert {row["model"] for row in rows} == {"first", "broken", "last"}
    assert any(
        row["model"] == "first"
        and row["implementation"] == "native"
        and row["mode"] == "EFS"
        and row["status"] == "FAIL"
        and row["error"] == "reference mismatch"
        for row in rows
    )
    assert all(row["status"] == "UNAVAILABLE" for row in rows if row["model"] == "broken")
    assert all(row["status"] == "PASS" for row in rows if row["model"] == "last")
    assert {
        (row["model"], row["provenance"]["native_checkpoint_status"])
        for row in rows
        if row["model"] in {"first", "last"}
    } == {("first", "rebuilt"), ("last", "reused")}
    assert all(
        "conversion failed in exporter" in row["reason"] for row in rows if row["model"] == "broken"
    )
    assert "conversion failed in exporter" in captured.err
    assert upstream_points == [("EFS", 576), ("training", 576), ("EFS", 576), ("training", 576)]
    assert native_measurements == [
        ("first", "EFS", (1125, 2268)),
        ("last", "EFS", (1125, 2268)),
        ("last", "training", (1125, 2268)),
    ]
    assert {row["implementation"] for row in rows} == {"native"}
    assert {
        row["atom_count"] for row in rows if row["model"] == "first" and row["status"] == "FAIL"
    } == {576}
    assert "upstream correctness reference EFS" in captured.err
    assert "upstream correctness reference EFS: PASS" in captured.err
    assert "native candidate EFS (compiled)" in captured.err
    assert "native candidate EFS: FAIL" in captured.err
    assert "native candidate training: skipped; native E/F/S qualification failed" in captured.err


@pytest.mark.parametrize(
    ("status", "expected_reason"),
    (
        ("UNAVAILABLE", "upstream model unavailable"),
        ("FAIL", "upstream model unavailable"),
        ("MISSING", "upstream validation failed with status invalid response"),
    ),
)
def test_failed_or_missing_upstream_reference_creates_only_native_unavailable_rows(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, status: str, expected_reason: str
) -> None:
    spec = CheckpointSpec("fixture", "mace", None, "url", "0" * 64, "fixture", "mace")
    source = tmp_path / "source.model"
    native = tmp_path / "native.safetensors"
    python = tmp_path / "upstream-python"
    source.write_bytes(b"source")
    native.write_bytes(b"native")
    python.touch()
    observed: list[tuple[str, int]] = []
    monkeypatch.setattr(run, "load_manifest", lambda: (spec,))
    monkeypatch.setattr(run, "resolve_cache_dir", lambda unused: tmp_path)
    monkeypatch.setattr(
        run,
        "ensure_artifacts",
        lambda *args, **kwargs: SimpleNamespace(
            spec=spec,
            source=source,
            native=native,
            native_cache_status="reused",
        ),
    )
    monkeypatch.setattr(run, "_git_provenance", lambda: {"git_commit": "test", "git_dirty": False})

    def reference(unused_python, requests, **kwargs):
        assert len(requests) == 1
        point = requests[0]
        observed.append((point["mode"], point["atom_count"]))
        if status == "MISSING":
            return []
        return [{"status": status, "reason": "upstream model unavailable"}]

    monkeypatch.setattr(run, "run_child_batch", reference)
    monkeypatch.setattr(
        run,
        "_measure",
        lambda *args, **kwargs: pytest.fail("native should be gated by the failed reference"),
    )

    rows = run.run(
        run.parse_args(
            [
                "--output",
                str(tmp_path / "results.jsonl"),
                "--models",
                spec.model,
                "--atoms",
                "1125",
                "--cache-dir",
                str(tmp_path),
                "--device",
                "cpu",
                "--upstream-python",
                f"mace={python}",
            ]
        )
    )

    assert observed == [("EFS", 576), ("training", 576)]
    assert len(rows) == 4
    assert {row["implementation"] for row in rows} == {"native"}
    assert {row["status"] for row in rows} == {"UNAVAILABLE"}
    assert {row["reason"] for row in rows} == {expected_reason}
    assert {row["atom_count"] for row in rows} == {576, 1125}


def test_native_measure_keeps_mandatory_reference_and_requested_sizes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    request = BenchmarkRequest(
        "fixture",
        "mace",
        "checkpoint",
        None,
        "cpu",
        Timing(0, 1, 0),
        Execution("native", "EFS", "compiled", "nvalchemi_models"),
    )
    observed: list[tuple[int, ...]] = []

    def child_batch(unused_python, requests, **kwargs):
        observed.append(tuple(point["atom_count"] for point in requests))
        return [{"status": "PASS"} for _ in requests]

    monkeypatch.setattr(run, "run_child_batch", child_batch)

    outcomes = run._measure(Path("python"), request, (1125, 2268))

    assert observed == [(576, 1125, 2268)]
    assert len(outcomes) == 3


def test_request_label_uses_human_readable_implementation_names() -> None:
    assert (
        _common.request_label(
            {"model": "fixture", "implementation": "upstream", "mode": "EFS", "atom_count": 576}
        )
        == "model=fixture upstream reference EFS atoms=576"
    )
    assert (
        _common.request_label(
            {"model": "fixture", "implementation": "native", "mode": "training", "atom_count": 576}
        )
        == "model=fixture native candidate training atoms=576"
    )


@pytest.mark.parametrize("message", ["CUDA out of memory", "cudaErrorMemoryAllocation"])
def test_cuda_allocator_failures_are_reported_as_oom(message: str) -> None:
    assert is_cuda_oom(RuntimeError(message))


def test_capacity_force_gate_uses_relative_rms_and_reports_maximum() -> None:
    reference = {
        "energy": [1.0],
        "forces": [1.0] * 100,
        "stress": [0.1],
    }
    candidate = {
        "energy": [1.0],
        "forces": [1.003, *([1.0] * 99)],
        "stress": [0.1],
    }

    metrics = _validation.compare_outputs(
        reference,
        candidate,
        "EFS",
        _validation.TOLERANCES,
    )

    assert metrics["forces"]["max_abs"] > 2e-3
    assert metrics["forces"]["relative_rms"] < 1e-3


def test_capacity_comparison_rejects_nonfinite_outputs() -> None:
    reference = {"energy": [1.0], "forces": [1.0], "stress": [0.1]}
    candidate = {"energy": [float("nan")], "forces": [1.0], "stress": [0.1]}

    with pytest.raises(ValueError, match="energy is missing or non-finite"):
        _validation.compare_outputs(reference, candidate, "EFS", _validation.TOLERANCES)


@pytest.mark.parametrize(
    ("returncode", "stdout", "stderr", "expected_reason"),
    (
        (
            1,
            "adapter traceback",
            "",
            "capacity child exited with code 1: stdout: adapter traceback",
        ),
        (
            1,
            "stdout detail",
            "stderr detail",
            "capacity child exited with code 1: stderr detail",
        ),
        (0, "not json", "", "capacity child emitted invalid JSON"),
        (0, "{}", "", "capacity child emitted invalid response"),
        (0, '["not an outcome"]', "", "capacity child emitted invalid response"),
    ),
)
def test_child_batch_reports_exit_and_malformed_responses_as_failures(
    monkeypatch: pytest.MonkeyPatch,
    returncode: int,
    stdout: str,
    stderr: str,
    expected_reason: str,
) -> None:
    observed: dict[str, object] = {}

    def fake_run(command, *, cwd):
        observed["command"] = command
        observed["cwd"] = cwd
        return SimpleNamespace(returncode=returncode, stdout=response_text, stderr=stderr)

    response_text = stdout
    monkeypatch.setattr(_child, "run_with_bounded_stderr", fake_run)

    outcomes = _child.run_child_batch(Path("python"), [_request()])

    assert outcomes == [
        {
            "status": "FAIL",
            "validation_outputs": None,
            "error": expected_reason,
            "reason": expected_reason,
        }
    ]
    command = observed["command"]
    assert isinstance(command, list)
    child_flag = command.index("--_child")
    assert json.loads(command[child_flag + 1]) == {
        "requests": [_request()],
        "expected": None,
        "tolerances": None,
    }
    assert command[-2:] == ["--output", "/dev/null"]
    assert observed["cwd"] == _child.ROOT


def test_child_batch_uses_stderr_tail_when_failed_child_has_no_stdout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        _child,
        "run_with_bounded_stderr",
        lambda *args, **kwargs: SimpleNamespace(
            returncode=7, stdout="", stderr="model load failed"
        ),
    )

    outcomes = _child.run_child_batch(Path("python"), [_request()])

    assert outcomes == [
        {
            "status": "FAIL",
            "validation_outputs": None,
            "error": "capacity child exited with code 7: model load failed",
            "reason": "capacity child exited with code 7: model load failed",
        }
    ]


def test_child_batch_keeps_json_stdout_clean_when_child_writes_stderr(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        _child,
        "run_with_bounded_stderr",
        lambda *args, **kwargs: SimpleNamespace(
            returncode=0, stdout='[{"status":"PASS"}]', stderr="worker chatter"
        ),
    )

    outcomes = _child.run_child_batch(Path("python"), [_request()])

    assert outcomes == [{"status": "PASS"}]


def test_child_batch_transports_same_size_reference_outside_argv() -> None:
    first = {
        **_request(),
        "family": "aimnet2",
        "execution": "compiled",
        "variant": "aimnet2-cute",
        "device": "cpu",
    }
    reference = {"energy": [1.0], "forces": [0.5] * 50_000, "stress": [0.25] * 9}

    outcomes = _child.run_child_batch(
        Path(sys.executable),
        [first, {**first, "atom_count": 1125}],
        expected=reference,
        tolerances=_validation.TOLERANCES,
        same_size_reference={"status": "PASS", "outputs": reference},
    )

    (outcome,) = outcomes
    assert outcome["status"] == "UNAVAILABLE"
    assert outcome["reason"] == "AIMNet2 capacity execution requires CUDA"
    assert outcome["versions"]["torch"] != "unavailable"
    assert outcome["benchmark_runtime"]["configured_nse_interaction_input"] is None


def test_bounded_subprocess_pump_keeps_json_and_tails_unterminated_stderr(
    capsys: pytest.CaptureFixture[str],
) -> None:
    stderr = "x" * 120000 + "TAIL"
    command = [
        sys.executable,
        "-c",
        'import sys; sys.stdout.write(\'[{\\"status\\":\\"PASS\\"}]\'); '
        "sys.stderr.write('x' * 120000 + 'TAIL')",
    ]

    completed = _process.run_with_bounded_stderr(command)

    captured = capsys.readouterr()
    assert completed.returncode == 0
    assert completed.stdout == '[{"status":"PASS"}]'
    assert completed.stderr == stderr[-4096:]
    assert captured.out == ""
    assert captured.err == stderr


@pytest.mark.parametrize(
    "stdout",
    (
        "[]",
        '[{"status":"PASS"},{"status":"PASS"}]',
        '[{"status":"PASS"},{"status":"PASS"},{"status":"PASS"},{"status":"PASS"}]',
        '[{"status":"UNKNOWN"}]',
        '[{"status":[]}]',
        '[{"status":{}}]',
    ),
)
def test_child_batch_requires_full_cardinality_except_first_point_failure(
    monkeypatch: pytest.MonkeyPatch, stdout: str
) -> None:
    monkeypatch.setattr(
        _child,
        "run_with_bounded_stderr",
        lambda *args, **kwargs: SimpleNamespace(returncode=0, stdout=stdout),
    )

    outcomes = _child.run_child_batch(Path("python"), [_request() for _ in range(3)])

    assert len(outcomes) == 3
    assert all(outcome["status"] == "FAIL" for outcome in outcomes)
    assert all(
        outcome["error"] == "capacity child emitted invalid response" for outcome in outcomes
    )


def test_child_batch_accepts_one_failed_first_reference_record(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        _child,
        "run_with_bounded_stderr",
        lambda *args, **kwargs: SimpleNamespace(
            returncode=0, stdout='[{"status":"FAIL","error":"reference failed"}]'
        ),
    )

    outcomes = _child.run_child_batch(Path("python"), [_request() for _ in range(3)])

    assert outcomes == [{"status": "FAIL", "error": "reference failed"}]


def test_child_stops_after_a_failed_first_reference_point(
    monkeypatch: pytest.MonkeyPatch, capsys, tmp_path
) -> None:
    class Session:
        points = 0

        def run_point(self, request, workload):
            self.points += 1
            return {"status": "UNAVAILABLE", "reason": "reference unavailable"}

        def close(self) -> None:
            pass

    session = Session()
    monkeypatch.setattr(
        _child,
        "load_adapter",
        lambda family: SimpleNamespace(open_session=lambda request: session),
    )
    payload = {
        "requests": [_request(atom_count=size) for size in (576, 1125, 2268)],
        "expected": None,
        "tolerances": None,
    }

    assert run.main(["--_child", json.dumps(payload), "--output", str(tmp_path / "unused")]) == 0

    outcomes = json.loads(capsys.readouterr().out)
    assert [outcome["status"] for outcome in outcomes] == ["UNAVAILABLE"]
    assert session.points == 1


@pytest.mark.parametrize("raises", [False, True])
def test_child_session_closes_after_success_or_failure(
    monkeypatch: pytest.MonkeyPatch, capsys, tmp_path, raises: bool
) -> None:
    class Session:
        closed = False

        def run_point(self, request, workload):
            if raises:
                raise RuntimeError("point failed")
            return {
                "status": "PASS",
                "validation_outputs": {"energy": [1.0], "forces": [1.0], "stress": [0.1]},
            }

        def close(self) -> None:
            self.closed = True

    session = Session()
    monkeypatch.setattr(
        _child,
        "load_adapter",
        lambda family: SimpleNamespace(open_session=lambda request: session),
    )
    payload = {"requests": [_request()], "expected": None, "tolerances": None}

    assert (
        run.main(["--_child", json.dumps(payload), "--output", str(tmp_path / "unused.jsonl")]) == 0
    )

    outcomes = json.loads(capsys.readouterr().out)
    assert outcomes[0]["status"] == ("FAIL" if raises else "PASS")
    assert session.closed


def test_child_serializes_oom_and_skips_larger_points(
    monkeypatch: pytest.MonkeyPatch, capsys, tmp_path
) -> None:
    class Session:
        closed = False
        points = 0

        def run_point(self, request, workload):
            self.points += 1
            if self.points == 1:
                return {
                    "status": "PASS",
                    "validation_outputs": {"energy": [1.0], "forces": [1.0], "stress": [0.1]},
                }
            return {
                "status": "OOM",
                "validation_outputs": None,
                "reason": "CUDA out of memory",
                "error": "CUDA out of memory",
            }

        def close(self) -> None:
            self.closed = True

    session = Session()
    monkeypatch.setattr(
        _child,
        "load_adapter",
        lambda family: SimpleNamespace(open_session=lambda request: session),
    )
    payload = {
        "requests": [
            _request(),
            _request(atom_count=1125),
            _request(atom_count=2268),
        ],
        "expected": None,
        "tolerances": None,
    }

    assert (
        run.main(["--_child", json.dumps(payload), "--output", str(tmp_path / "unused.jsonl")]) == 0
    )

    outcomes = json.loads(capsys.readouterr().out)
    assert [outcome["status"] for outcome in outcomes] == [
        "PASS",
        "OOM",
        "SKIPPED_AFTER_OOM",
    ]
    assert outcomes[1]["error"] == "CUDA out of memory"
    assert session.points == 2
    assert session.closed


@pytest.mark.parametrize("throws", [False, True])
def test_child_continues_after_returned_failure_but_fills_after_thrown_failure(
    monkeypatch: pytest.MonkeyPatch, capsys, tmp_path, throws: bool
) -> None:
    class Session:
        closed = False
        points = 0

        def run_point(self, request, workload):
            self.points += 1
            if self.points == 3:
                if throws:
                    raise RuntimeError("third point failed")
                return {"status": "FAIL", "error": "reported third-point failure"}
            return {"status": "PASS", "validation_outputs": None}

        def close(self) -> None:
            self.closed = True

    session = Session()
    monkeypatch.setattr(
        _child,
        "load_adapter",
        lambda family: SimpleNamespace(open_session=lambda request: session),
    )
    requests = [_request(atom_count=size) for size in (576, 1125, 2268, 4608)]
    payload = {"requests": requests, "expected": None, "tolerances": None}

    assert run.main(["--_child", json.dumps(payload), "--output", str(tmp_path / "unused")]) == 0

    outcomes = json.loads(capsys.readouterr().out)
    if throws:
        assert [outcome["status"] for outcome in outcomes] == ["PASS", "PASS", "FAIL", "FAIL"]
        assert outcomes[-1]["reason"] == "aborted after point 3 failed: third point failed"
        assert session.points == 3
    else:
        assert [outcome["status"] for outcome in outcomes] == ["PASS", "PASS", "FAIL", "PASS"]
        assert outcomes[2]["error"] == "reported third-point failure"
        assert session.points == 4
    assert session.closed


def test_child_thrown_oom_fills_later_points_with_attributed_skips(
    monkeypatch: pytest.MonkeyPatch, capsys, tmp_path
) -> None:
    class Session:
        points = 0

        def run_point(self, request, workload):
            self.points += 1
            if self.points == 1:
                return {"status": "PASS", "validation_outputs": None}
            raise RuntimeError("CUDA out of memory")

        def close(self) -> None:
            pass

    session = Session()
    monkeypatch.setattr(
        _child,
        "load_adapter",
        lambda family: SimpleNamespace(open_session=lambda request: session),
    )
    requests = [_request(atom_count=size) for size in (576, 1125, 2268, 4608)]
    payload = {"requests": requests, "expected": None, "tolerances": None}

    assert run.main(["--_child", json.dumps(payload), "--output", str(tmp_path / "unused")]) == 0

    outcomes = json.loads(capsys.readouterr().out)
    assert [outcome["status"] for outcome in outcomes] == [
        "PASS",
        "OOM",
        "SKIPPED_AFTER_OOM",
        "SKIPPED_AFTER_OOM",
    ]
    spec = CheckpointSpec("fixture", "mace", None, "url", "0" * 64, "fixture", "mace")
    request = BenchmarkRequest(
        "fixture",
        "mace",
        "checkpoint",
        None,
        "cuda:0",
        Timing(0, 1, 0),
        Execution("native", "EFS", "compiled", "nvalchemi_models"),
    )
    rows = run._rows(spec, request, (576, 1125, 2268, 4608), outcomes, {})
    assert [(row["atom_count"], row["status"]) for row in rows] == [
        (576, "PASS"),
        (1125, "OOM"),
        (2268, "SKIPPED_AFTER_OOM"),
        (4608, "SKIPPED_AFTER_OOM"),
    ]


def test_child_preserves_points_when_close_fails_and_marks_pass_failed(
    monkeypatch: pytest.MonkeyPatch, capsys, tmp_path
) -> None:
    class Session:
        def run_point(self, request, workload):
            return {"status": "PASS", "validation_outputs": {"energy": [1.0]}}

        def close(self) -> None:
            raise RuntimeError("cleanup broke")

    session = Session()
    monkeypatch.setattr(
        _child,
        "load_adapter",
        lambda family: SimpleNamespace(open_session=lambda request: session),
    )
    requests = [_request(atom_count=size) for size in (576, 1125, 2268)]
    payload = {"requests": requests, "expected": None, "tolerances": None}

    assert run.main(["--_child", json.dumps(payload), "--output", str(tmp_path / "unused")]) == 0

    outcomes = json.loads(capsys.readouterr().out)
    assert len(outcomes) == 3
    assert [outcome["status"] for outcome in outcomes] == ["PASS", "PASS", "FAIL"]
    assert "session close failed: RuntimeError: cleanup broke" in outcomes[-1]["error"]


def test_child_close_error_augments_original_failure_without_replacing_it(
    monkeypatch: pytest.MonkeyPatch, capsys, tmp_path
) -> None:
    class Session:
        def run_point(self, request, workload):
            raise ValueError("model failed")

        def close(self) -> None:
            raise RuntimeError("cleanup failed")

    monkeypatch.setattr(
        _child,
        "load_adapter",
        lambda family: SimpleNamespace(open_session=lambda request: Session()),
    )
    payload = {"requests": [_request()], "expected": None, "tolerances": None}

    run.main(["--_child", json.dumps(payload), "--output", str(tmp_path / "unused")])

    outcome = json.loads(capsys.readouterr().out)[0]
    assert outcome["status"] == "FAIL"
    assert "model failed" in outcome["error"]
    assert "session close failed: RuntimeError: cleanup failed" in outcome["error"]


def test_child_close_error_attaches_to_last_attempted_point_after_abort_fill(
    monkeypatch: pytest.MonkeyPatch, capsys, tmp_path
) -> None:
    class Session:
        points = 0

        def run_point(self, request, workload):
            self.points += 1
            if self.points == 3:
                raise RuntimeError("third point failed")
            return {"status": "PASS", "validation_outputs": None}

        def close(self) -> None:
            raise RuntimeError("cleanup failed")

    monkeypatch.setattr(
        _child,
        "load_adapter",
        lambda family: SimpleNamespace(open_session=lambda request: Session()),
    )
    requests = [_request(atom_count=size) for size in (576, 1125, 2268, 4608)]
    payload = {"requests": requests, "expected": None, "tolerances": None}

    run.main(["--_child", json.dumps(payload), "--output", str(tmp_path / "unused")])

    outcomes = json.loads(capsys.readouterr().out)
    spec = CheckpointSpec("fixture", "mace", None, "url", "0" * 64, "fixture", "mace")
    request = BenchmarkRequest(
        "fixture",
        "mace",
        "checkpoint",
        None,
        "cpu",
        Timing(0, 1, 0),
        Execution("native", "EFS", "eager", "nvalchemi_models"),
    )
    rows = run._rows(spec, request, (576, 1125, 2268, 4608), outcomes, {})

    assert [(row["atom_count"], row["status"]) for row in rows] == [
        (576, "PASS"),
        (1125, "PASS"),
        (2268, "FAIL"),
        (4608, "FAIL"),
    ]
    assert "third point failed" in rows[2]["error"]
    assert "session close failed: RuntimeError: cleanup failed" in rows[2]["error"]
    assert "session close failed" not in rows[3]["error"]
    assert rows[3]["reason"] == "aborted after point 3 failed: third point failed"


def test_child_first_reference_comparison_failure_preserves_adapter_measurements(
    monkeypatch: pytest.MonkeyPatch, capsys, tmp_path
) -> None:
    class Session:
        def run_point(self, request, workload):
            return {
                "status": "PASS",
                "validation_outputs": {"energy": [1.0], "forces": [1.0], "stress": [0.1]},
                "samples_ms": [2.0],
                "median_ms": 2.0,
                "first_shape_wall_ms": 3.0,
                "versions": {"torch": "2.14"},
                "error": None,
                "reason": None,
            }

        def close(self) -> None:
            pass

    monkeypatch.setattr(
        _child,
        "load_adapter",
        lambda family: SimpleNamespace(open_session=lambda request: Session()),
    )

    def fail_comparison(*args, **kwargs):
        raise ValueError("expected mismatch")

    monkeypatch.setattr(
        _child,
        "compare_outputs",
        fail_comparison,
    )
    payload = {
        "requests": [_request(), _request(atom_count=1125)],
        "expected": {"energy": [1.0]},
        "tolerances": {},
    }

    run.main(["--_child", json.dumps(payload), "--output", str(tmp_path / "unused")])

    outcomes = json.loads(capsys.readouterr().out)
    assert len(outcomes) == 1
    outcome = outcomes[0]
    assert outcome["status"] == "FAIL"
    assert outcome["validation"] == {"status": "FAIL", "reason": "expected mismatch"}
    assert outcome["error"] == outcome["reason"] == "expected mismatch"
    assert outcome["validation_outputs"] == {
        "energy": [1.0],
        "forces": [1.0],
        "stress": [0.1],
    }
    assert outcome["samples_ms"] == [2.0]
    assert outcome["median_ms"] == 2.0
    assert outcome["first_shape_wall_ms"] == 3.0
    assert outcome["versions"] == {"torch": "2.14"}


def test_conditioned_native_request_round_trips_through_child_and_row(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    proof = {"representation": "precomputed", "charge_sum": -1.0, "spin_sum": 1.0}
    request = BenchmarkRequest(
        model="fixture",
        family="mace",
        checkpoint_path="fixture.safetensors",
        task="task-a",
        device="cpu",
        timing=Timing(warmups=0, samples=1, min_elapsed_ms=0.0),
        execution=Execution(
            implementation="native",
            mode="EFS",
            execution="compiled",
            variant="native-variant",
        ),
        charge=-1,
        spin_multiplicity=2,
        unpaired_spin=1,
        representation="precomputed",
    )
    point = request.point(576)
    payload = json.dumps({"requests": [point], "expected": None, "tolerances": None})
    opened: list[dict[str, object]] = []
    executed: list[dict[str, object]] = []

    class Session:
        def run_point(
            self, observed: dict[str, object], validation: dict[str, object]
        ) -> dict[str, object]:
            executed.append(observed)
            assert validation == {"kind": "reference"}
            return {"status": "PASS", "versions": {"python": "test"}, "representation_proof": proof}

        def close(self) -> None:
            pass

    class Adapter:
        def open_session(self, seed: dict[str, object]) -> Session:
            opened.append(seed)
            return Session()

    monkeypatch.setattr(_child, "load_adapter", lambda family: Adapter())
    assert _child.child_main(payload) == 0
    outcomes = json.loads(capsys.readouterr().out)

    expected_conditioning = {
        "task": "task-a",
        "device": "cpu",
        "execution": point["execution"],
        "variant": point["variant"],
        "charge": -1,
        "spin_multiplicity": 2,
        "unpaired_spin": 1,
        "representation": "precomputed",
    }
    assert len(opened) == 1
    assert len(executed) == 1
    for field, value in expected_conditioning.items():
        assert opened[0][field] == value
        assert executed[0][field] == value
    assert outcomes[0]["representation_proof"] == proof

    spec = CheckpointSpec("fixture", "mace", "task-a", "url", "0" * 64, "fixture", "mace")
    provenance = {"source_sha256": "fixture"}
    rows = run._rows(spec, request, (576,), outcomes, provenance)
    output = tmp_path / "conditioned.jsonl"
    run._write_rows(output, rows, force=False)
    serialized_rows = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]

    assert len(serialized_rows) == 1
    row = serialized_rows[0]
    assert row["model"] == "fixture"
    assert row["family"] == "mace"
    assert row["task"] == "task-a"
    assert row["mode"] == "EFS"
    assert row["implementation"] == "native"
    assert row["execution"] == point["execution"]
    assert row["variant"] == point["variant"]
    assert row["representation_proof"] == proof
    assert row["provenance"] == provenance


def test_production_rows_include_requested_device_for_outcomes_and_fallbacks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    device = "cuda:2"
    monkeypatch.setattr(run, "runtime_versions", lambda requested: {"requested": requested})
    spec = CheckpointSpec("fixture", "mace", None, "url", "0" * 64, "fixture", "mace")
    request = BenchmarkRequest(
        "fixture",
        "mace",
        "checkpoint",
        None,
        device,
        Timing(0, 1, 0),
        Execution("native", "EFS", "eager", "nvalchemi_models"),
    )

    supplied_versions = run._row(
        spec,
        request,
        576,
        {"status": "PASS", "versions": {"torch": "test"}},
        {},
        {"status": "PASS"},
    )
    fallback_versions = run._row(
        spec, request, 576, {"status": "FAIL", "error": "fixture"}, {}, {"status": "FAIL"}
    )
    unavailable = run._unavailable_rows(spec, (576,), "fixture unavailable", device)

    assert supplied_versions["device"] == device
    assert supplied_versions["versions"] == {"torch": "test"}
    assert fallback_versions["device"] == device
    assert fallback_versions["versions"] == {"requested": device}
    assert len(unavailable) == len(run.MODES)
    assert {row["implementation"] for row in unavailable} == {"native"}
    assert all(row["device"] == device for row in unavailable)
    assert all(row["versions"] == {"requested": device} for row in unavailable)


def test_unavailable_device_metadata_does_not_replace_original_row_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(_common.torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(
        _runtime_metadata.subprocess,
        "run",
        lambda *args, **kwargs: pytest.fail("unavailable CUDA must not invoke nvidia-smi"),
    )
    spec = CheckpointSpec("fixture", "mace", None, "url", "0" * 64, "fixture", "mace")
    request = BenchmarkRequest(
        "fixture",
        "mace",
        "checkpoint",
        None,
        "cuda:0",
        Timing(0, 1, 0),
        Execution("native", "EFS", "eager", "nvalchemi_models"),
    )

    row = run._row(
        spec,
        request,
        576,
        {"status": "FAIL", "error": "original model failure"},
        {},
        {"status": "FAIL"},
    )

    assert row["device"] == "cuda:0"
    assert row["status"] == "FAIL"
    assert row["error"] == "original model failure"
    assert row["versions"]["gpu_name"] == "unavailable"
    assert row["versions"]["gpu_uuid"] == "unavailable"
    assert row["versions"]["cuda_driver"] == "unavailable"


@pytest.mark.parametrize(
    ("field", "changed"),
    (
        ("task", "task-b"),
        ("device", "cuda:1"),
        ("execution", "eager"),
        ("variant", "other-variant"),
        ("charge", 0),
        ("spin_multiplicity", 3),
        ("unpaired_spin", 0),
        ("representation", "periodic"),
    ),
)
def test_child_rejects_conditioning_changes_before_opening_session(
    field: str,
    changed: object,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    request = BenchmarkRequest(
        model="fixture",
        family="mace",
        checkpoint_path="fixture.safetensors",
        task="task-a",
        device="cpu",
        timing=Timing(warmups=0, samples=1, min_elapsed_ms=0.0),
        execution=Execution("native", "EFS", "compiled", "native-variant"),
        charge=-1,
        spin_multiplicity=2,
        unpaired_spin=1,
        representation="precomputed",
    )
    first = request.point(576)
    second = request.point(1125)
    second[field] = changed
    opens: list[object] = []

    class Adapter:
        def open_session(self, seed: dict[str, object]) -> None:
            opens.append(seed)
            raise AssertionError("session opened before invariant validation")

    monkeypatch.setattr(_child, "load_adapter", lambda family: Adapter())
    payload = json.dumps({"requests": [first, second], "expected": None, "tolerances": None})
    with pytest.raises(ValueError, match="share one session"):
        _child.child_main(payload)
    assert not opens


def test_request_defaults_keep_original_conditioning_payload_shape() -> None:
    request = BenchmarkRequest(
        model="fixture",
        family="mace",
        checkpoint_path="fixture.safetensors",
        task=None,
        device="cpu",
        timing=Timing(warmups=0, samples=1, min_elapsed_ms=0.0),
        execution=Execution("native", "EFS", "compiled", "native-variant"),
    )

    point = request.point(576)
    assert point["charge"] is None
    assert point["spin_multiplicity"] is None
    assert "unpaired_spin" not in point
    assert "representation" not in point
