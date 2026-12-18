# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The tools-owned E2E command prepares fresh conversion artifacts."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

import tools.e2e as e2e
from nvalchemi_models.potentials import PotentialRequest
from tools import _e2e as native_e2e
from tools._checkpoints import CheckpointSpec, load_manifest, select_models
from tools._qualification_policy import (
    qualification_tolerances,
)


def _spec() -> CheckpointSpec:
    return CheckpointSpec(
        model="fixture",
        family="mace",
        task=None,
        source_url="https://example.invalid/fixture",
        source_sha256="0" * 64,
        source_filename="fixture.model",
        conversion="mace",
    )


def test_e2e_command_help_lists_models_option() -> None:
    # Run the fixed help command with the active test interpreter and shell-free argv.
    result = subprocess.run(  # noqa: S603
        [sys.executable, "-m", "tools.e2e", "--help"], text=True, capture_output=True, check=False
    )

    assert result.returncode == 0, result.stderr
    assert "--models" in result.stdout


def test_e2e_default_selection_excludes_explicit_nse() -> None:
    selected = select_models(e2e._parse_models(None), manifest=load_manifest())
    assert [spec.model for spec in selected] == [
        "sevennet-0-2024-07",
        "sevennet-omni",
        "aimnet2-wB97M-member-0",
        "mace-mpa-0",
    ]


def test_e2e_mace_passes_canonical_coo_view_to_predictor(monkeypatch: pytest.MonkeyPatch) -> None:
    from nvalchemi_models.models.mace import MACEModel

    edge_pairs = torch.tensor([[0, 1], [1, 0]], dtype=torch.int32)
    edge_index = edge_pairs.mT
    inputs = {
        "atomic_numbers": torch.tensor([1, 8], dtype=torch.int32),
        "positions": torch.zeros((2, 3)),
        "edge_index": edge_index,
        "lattice_shifts": torch.zeros((2, 3), dtype=torch.int32),
        "batch_idx": torch.zeros(2, dtype=torch.int32),
        "batch_ptr": torch.tensor([0, 2], dtype=torch.int32),
        "cell": torch.eye(3).unsqueeze(0),
    }
    observed: dict[str, object] = {}

    class Model:
        config = SimpleNamespace(cutoff=5.0)

        def make_predictor(self, batch, request):
            observed["example"] = batch
            observed["request"] = request

            def predict(actual_batch):
                observed["batch"] = actual_batch
                return {"energy": torch.zeros((1, 1))}

            return predict

    model = Model()
    monkeypatch.setattr(
        MACEModel,
        "from_checkpoint",
        classmethod(lambda cls, path, *, device=None: model),
    )
    monkeypatch.setattr(native_e2e, "build_periodic_inputs", lambda *, cutoff, device: inputs)

    output = e2e._native_outputs(_spec(), Path("unused.safetensors"), torch.device("cpu"))

    assert set(output) == {"energy"}
    example = observed["example"]
    assert isinstance(example, dict)
    assert example["edge_index"] is edge_index
    assert example["edge_index"].shape == (2, 2)
    assert not example["edge_index"].is_contiguous()
    assert example["edge_shifts"] is inputs["lattice_shifts"]
    assert "neighbor_list" not in example and "neighbor_list_shifts" not in example
    assert observed["batch"] is example
    assert observed["request"] == PotentialRequest(("energy", "forces", "stress"))


def test_release_command_binds_documented_mace() -> None:
    repository = Path(__file__).resolve().parents[2]
    documentation = (repository / "docs" / "release_operations.md").read_text(encoding="utf-8")
    e2e_command = documentation.split("uv run --no-sync python -m tools.e2e", maxsplit=1)[1].split(
        "```", maxsplit=1
    )[0]
    assert "--models mace-mpa-0" in e2e_command
    assert '--upstream-python "mace=' in e2e_command


def test_e2e_force_gate_uses_relative_rms_and_keeps_maximum_visible() -> None:
    upstream = torch.ones(100, dtype=torch.float32)
    accepted = upstream.clone()
    accepted[0] += 3e-3
    rejected = upstream.clone()
    rejected[0] += 2e-2

    tolerances = qualification_tolerances("aimnet2")
    metrics, failures = e2e.compare_outputs(
        {"forces": upstream}, {"forces": accepted}, tolerances=tolerances
    )
    assert failures == []
    assert metrics["forces"]["max_abs"] > 2e-3
    assert metrics["forces"]["relative_rms"] < 1e-3

    _, failures = e2e.compare_outputs(
        {"forces": upstream}, {"forces": rejected}, tolerances=tolerances
    )
    assert failures == ["forces"]


def test_e2e_uses_shared_family_tolerances() -> None:
    spec = _spec()

    assert e2e._tolerances(spec) == qualification_tolerances("mace")


def test_e2e_reconverts_and_reports_one_selected_model(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    spec = _spec()
    python = tmp_path / "python"
    python.write_text("", encoding="utf-8")
    calls: list[dict[str, object]] = []
    monkeypatch.setattr(e2e.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(e2e, "load_manifest", lambda: (spec,))
    monkeypatch.setattr(e2e, "resolve_cache_dir", lambda unused: tmp_path)

    def ensure(*unused: object, **kwargs: object) -> SimpleNamespace:
        calls.append(kwargs)
        return SimpleNamespace(spec=spec, source=tmp_path / "source", native=tmp_path / "native")

    monkeypatch.setattr(e2e, "ensure_artifacts", ensure)
    monkeypatch.setattr(
        e2e,
        "_result",
        lambda **unused: {"model": spec.model, "family": spec.family, "status": "PASS"},
    )

    assert e2e.main(["--models", "fixture", "--upstream-python", f"mace={python}"]) == 0
    assert calls == [{"cache_dir": tmp_path, "upstream_python": python, "force": True}]
    assert '"status": "PASS"' in capsys.readouterr().out


def test_e2e_keeps_conversion_diagnostics_out_of_jsonl_stdout(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    spec = _spec()
    python = tmp_path / "python"
    python.write_text("", encoding="utf-8")
    monkeypatch.setattr(e2e.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(e2e, "load_manifest", lambda: (spec,))
    monkeypatch.setattr(e2e, "resolve_cache_dir", lambda unused: tmp_path)

    def ensure(*unused: object, **unused_kw: object) -> SimpleNamespace:
        print("conversion diagnostic")
        return SimpleNamespace(spec=spec, source=tmp_path / "source", native=tmp_path / "native")

    monkeypatch.setattr(e2e, "ensure_artifacts", ensure)
    monkeypatch.setattr(
        e2e,
        "_result",
        lambda **unused: {"model": spec.model, "family": spec.family, "status": "PASS"},
    )

    assert e2e.main(["--models", "fixture", "--upstream-python", f"mace={python}"]) == 0
    captured = capsys.readouterr()
    assert captured.out == '{"family": "mace", "model": "fixture", "status": "PASS"}\n'
    assert captured.err == "conversion diagnostic\n"


def test_e2e_returns_nonzero_for_a_selected_model_failure(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    spec = _spec()
    python = tmp_path / "python"
    python.write_text("", encoding="utf-8")
    monkeypatch.setattr(e2e.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(e2e, "load_manifest", lambda: (spec,))
    monkeypatch.setattr(e2e, "resolve_cache_dir", lambda unused: tmp_path)
    monkeypatch.setattr(
        e2e,
        "ensure_artifacts",
        lambda *unused, **unused_kw: (_ for _ in ()).throw(RuntimeError("conversion failed")),
    )

    assert e2e.main(["--models", "fixture", "--upstream-python", f"mace={python}"]) == 1


def test_e2e_serializes_a_model_failure_row(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    spec = _spec()
    python = tmp_path / "python"
    python.write_text("", encoding="utf-8")
    monkeypatch.setattr(e2e.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(e2e, "load_manifest", lambda: (spec,))
    monkeypatch.setattr(e2e, "resolve_cache_dir", lambda unused: tmp_path)
    monkeypatch.setattr(
        e2e,
        "ensure_artifacts",
        lambda *unused, **unused_kw: SimpleNamespace(
            spec=spec, source=tmp_path / "source", native=tmp_path / "native"
        ),
    )
    monkeypatch.setattr(
        e2e,
        "_result",
        lambda **unused: {
            "model": spec.model,
            "family": spec.family,
            "status": "FAIL",
        },
    )

    assert e2e.main(["--models", "fixture", "--upstream-python", f"mace={python}"]) == 1
    payload = capsys.readouterr().out
    assert '"model": "fixture"' in payload
    assert '"family": "mace"' in payload
    assert '"status": "FAIL"' in payload
