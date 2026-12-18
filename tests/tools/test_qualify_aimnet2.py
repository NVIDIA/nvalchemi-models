# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

"""Test local qualification failure modes without weights, downloads or CUDA."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from tools import qualify_aimnet2 as qualify


def test_qualification_reports_wrong_source_before_cuda(tmp_path, monkeypatch) -> None:
    envelope = SimpleNamespace(provenance={"conversion": {"source": {"sha256": "0" * 64}}})
    monkeypatch.setattr(qualify, "read_native_checkpoint", lambda *a, **kw: (envelope, {}))
    output = tmp_path / "result.json"
    assert qualify.main(["--base", "base", "--nse", "nse", "--output", str(output)]) == 1
    report = json.loads(output.read_text())
    assert not report["passed"]
    assert "expected converted aimnet2-wB97M-member-0" in report["error"]
    assert len(report["source_sha256"]) == 64
    assert len(report["qualifier_sha256"]) == 64
    assert len(report["qualification_source"]["sha256"]) == 64


def test_qualification_checks_passed_conversion_and_tensor_identity(tmp_path, monkeypatch) -> None:
    spec = next(item for item in qualify.load_manifest() if item.family == "aimnet2")
    conversion = {"source": {"sha256": spec.source_sha256}, "qualification": {"status": "skipped"}}
    envelope = SimpleNamespace(provenance={"conversion": conversion})
    monkeypatch.setattr(qualify, "read_native_checkpoint", lambda *a, **kw: (envelope, {}))
    path = tmp_path / "base"
    with pytest.raises(ValueError, match="passed conversion"):
        qualify._checkpoint_identity(path, "aimnet2")
    conversion["qualification"]["status"] = "passed"
    monkeypatch.setattr(qualify, "_payload_fingerprint", lambda *a: {"digest": "new"})
    conversion["qualified_payload_fingerprint"] = {"digest": "stale"}
    with pytest.raises(ValueError, match="payload differs"):
        qualify._checkpoint_identity(path, "aimnet2")


def test_qualification_preserves_topology_on_shape_changes() -> None:
    matrix = torch.tensor([[1, 3], [0, 3], [3, 3]], dtype=torch.int32)
    batch = {
        "positions": torch.zeros(3, 3),
        "cell": torch.eye(3).repeat(2, 1, 1),
        "batch_ptr": torch.tensor([0, 2, 3]),
        "neighbor_matrix": matrix,
        "neighbor_matrix_shifts": torch.zeros(3, 2, 3, dtype=torch.int32),
        "num_neighbors": torch.tensor([1, 1, 0]),
    }
    cases = qualify._cases(batch)
    assert not cases["neutral"]["spin"].any()
    assert cases["charged"]["spin"].all() and cases["charged"]["charge"].all()
    assert cases["single"]["neighbor_matrix"].tolist() == [[1, 2], [0, 2]]
    assert cases["single"]["batch_ptr"].tolist() == [0, 2]
    assert cases["empty"]["neighbor_matrix"].shape == (3, 0)
    assert not cases["empty"]["num_neighbors"].any()
    for name, width in (("padded", 18), ("oversized", 4096)):
        padded = cases[name]["neighbor_matrix"]
        assert padded.shape == (3, width)
        assert torch.equal(padded[:, :2], matrix)
        assert (padded[:, 2:] == 3).all()


@pytest.mark.parametrize(("case", "expected_failure"), [("charged", True), ("oversized", False)])
def test_qualification_requires_observed_cute_on_supported_shapes(
    monkeypatch, case, expected_failure
) -> None:
    def observe(run, selected, *, mode, neighbor_capacity):
        assert selected == ("cute", "cute")
        assert mode == "optimized"
        assert neighbor_capacity == 42
        run()
        return {"backend": "canonical_warp"}

    monkeypatch.setattr(qualify, "observe_backend", observe)
    expected = {name: torch.ones(1, 1) for name in qualify._REQUEST.outputs}
    batch = {"positions": torch.zeros(1, 3), "neighbor_matrix": torch.empty(1, 42)}

    def predict(_):
        return expected

    predict.report = SimpleNamespace(selected_implementations=("cute", "cute"))
    result = qualify._check_case(predict, batch, expected, mode="optimized", case=case)
    assert bool(result["failures"]) == expected_failure

    full_outputs = dict(expected)
    del expected["spin_charges"]
    with pytest.raises(ValueError, match="first_call: spin_charges shape"):
        qualify._check_case(predict, batch, full_outputs, mode="optimized", case=case)


@pytest.mark.parametrize(
    ("bad_call", "phase", "metric_field"),
    [(1, "first_call", "first_call_metrics"), (2, "replay", "metrics")],
)
@pytest.mark.parametrize(("bad_value", "non_finite"), [(float("nan"), True), (2.0, False)])
def test_qualification_checks_both_calls_before_output_storage_is_reused(
    monkeypatch, bad_call, phase, metric_field, bad_value, non_finite
) -> None:
    calls = 0

    def observe(run, *args, **kwargs):
        assert calls == 1
        run()
        return {"backend": "cute"}

    monkeypatch.setattr(qualify, "observe_backend", observe)
    expected = {name: torch.ones(1, 1) for name in qualify._REQUEST.outputs}
    output = {name: value.clone() for name, value in expected.items()}
    batch = {"positions": torch.zeros(1, 3), "neighbor_matrix": torch.empty(1, 42)}

    def predict(_):
        nonlocal calls
        calls += 1
        output["energy"].fill_(bad_value if calls == bad_call else 1.0)
        return output

    predict.report = SimpleNamespace(selected_implementations=("cute", "cute"))
    if non_finite:
        with pytest.raises(ValueError, match=f"{phase}: energy contains non-finite values"):
            qualify._check_case(predict, batch, expected, mode="optimized", case="charged")
        assert calls == bad_call
        return

    result = qualify._check_case(predict, batch, expected, mode="optimized", case="charged")

    assert calls == 2
    assert result["execution"]["backend"] == "cute"
    assert result["failures"] == [f"{phase}: energy exceeded tolerance"]
    good_field = "metrics" if bad_call == 1 else "first_call_metrics"
    assert result[good_field]["energy"]["max_abs"] == 0.0
    assert result[metric_field]["energy"]["max_abs"] == 1.0
    json.dumps(result, allow_nan=False)


def test_qualification_uses_common_manifest_for_explicit_nse(tmp_path, monkeypatch) -> None:
    source_sha = "b98b3449b2a3765de6a188edff9344a38cc72df75f9d9bf68f4b898a253c5864"
    fingerprint = {"digest": "qualified"}
    conversion = {
        "source": {"sha256": source_sha},
        "qualification": {"status": "passed"},
        "qualified_payload_fingerprint": fingerprint,
    }
    envelope = SimpleNamespace(provenance={"conversion": conversion})
    monkeypatch.setattr(qualify, "read_native_checkpoint", lambda *a, **kw: (envelope, {}))
    monkeypatch.setattr(qualify, "_payload_fingerprint", lambda *a: fingerprint)
    path = tmp_path / "nse.safetensors"
    path.write_bytes(b"native checkpoint")
    assert qualify._checkpoint_identity(path, "aimnet2-nse") == {
        "model": "aimnet2-nse-wB97M-member-0",
        "source_sha256": source_sha,
        "native_sha256": qualify.sha256_file(path),
        "payload_sha256": "qualified",
    }
    with pytest.raises(ValueError, match="expected converted aimnet2-wB97M-member-0 source"):
        qualify._checkpoint_identity(path, "aimnet2")


def _write_source_fixture(root: Path) -> None:
    for relative in qualify._REQUIRED_QUALIFICATION_SOURCES:
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(relative, encoding="utf-8")


def test_qualification_source_records_are_stable_and_track_dependency_drift(tmp_path) -> None:
    _write_source_fixture(tmp_path)

    baseline = qualify._qualification_source_manifest(tmp_path)
    assert baseline == qualify._qualification_source_manifest(tmp_path)
    files = baseline["files"]
    assert [entry["path"] for entry in files] == sorted(entry["path"] for entry in files)
    assert all(qualify.sha256_file(tmp_path / entry["path"]) == entry["sha256"] for entry in files)

    for relative in (
        "nvalchemi_models/models/aimnet2/model.py",
        "tools/qualify_aimnet2.py",
        "tools/_aimnet2_qualification.py",
        "tools/_e2e.py",
        "tools/_e2e_systems.py",
        "tools/_runtime_metadata.py",
        "tools/checkpoints.v1.json",
        "tools/converter/_payload_fingerprint.py",
    ):
        path = tmp_path / relative
        original = path.read_bytes()
        path.write_bytes(original + b" changed")
        revised = qualify._qualification_source_manifest(tmp_path)
        assert revised["sha256"] != baseline["sha256"]
        assert [entry["path"] for entry in revised["files"]] == [entry["path"] for entry in files]
        path.write_bytes(original)


def test_qualification_fails_closed_when_dependency_identity_is_missing(
    tmp_path, monkeypatch
) -> None:
    _write_source_fixture(tmp_path)
    missing = "tools/checkpoints.v1.json"
    (tmp_path / missing).unlink()
    monkeypatch.setattr(qualify, "_ROOT", tmp_path)
    monkeypatch.setattr(
        qualify, "_checkpoint_identity", lambda *args: pytest.fail("checkpoint setup must wait")
    )
    output = tmp_path / "result.json"

    assert qualify.main(["--base", "base", "--nse", "nse", "--output", str(output)]) == 1
    report = json.loads(output.read_text())
    assert not report["passed"]
    assert report["qualification_source"] is None
    assert report["models"] == {}
    assert report["error"] == f"FileNotFoundError: missing qualification source: {missing}"
