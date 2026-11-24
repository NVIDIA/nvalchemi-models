# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

"""Focused checks for UMA output and parameter-gradient qualification gates."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

import tools.qualify_uma_gradients as qualifier
from tools.qualify_uma_gradients import (
    _deterministic_target,
    _variant_comparison,
)


def _case(
    compiled_output: torch.Tensor,
    eager_output: torch.Tensor,
    compiled_gradient: torch.Tensor,
    eager_gradient: torch.Tensor,
) -> dict[str, object]:
    parameter = torch.nn.Parameter(torch.tensor(1.0))
    return _variant_comparison(
        compiled_output,
        eager_output,
        (compiled_gradient,),
        (eager_gradient,),
        (("weight", parameter),),
    )


def test_nonzero_target_and_matching_output_and_gradient_pass() -> None:
    output = torch.tensor((0.2, -0.3, 0.4))
    target = _deterministic_target(output)

    assert torch.isfinite(target).all()
    assert torch.count_nonzero(target) == target.numel()
    result = _case(output, output.clone(), torch.tensor((0.5, -0.2)), torch.tensor((0.5, -0.2)))

    assert result["passed"] is True


@pytest.mark.parametrize(
    ("compiled_output", "eager_output", "compiled_gradient", "eager_gradient", "failed_gate"),
    (
        (
            torch.tensor((1.0,)),
            torch.tensor((-1.0,)),
            torch.tensor((1.0,)),
            torch.tensor((1.0,)),
            "output",
        ),
        (
            torch.tensor((1.01,)),
            torch.tensor((1.0,)),
            torch.tensor((1.0,)),
            torch.tensor((1.0,)),
            "output",
        ),
        (
            torch.tensor((float("nan"),)),
            torch.tensor((1.0,)),
            torch.tensor((1.0,)),
            torch.tensor((1.0,)),
            "output",
        ),
        (
            torch.tensor((1.0,)),
            torch.tensor((1.0,)),
            torch.tensor((-1.0,)),
            torch.tensor((1.0,)),
            "gradients",
        ),
    ),
)
def test_output_and_gradient_negative_controls_fail(
    compiled_output: torch.Tensor,
    eager_output: torch.Tensor,
    compiled_gradient: torch.Tensor,
    eager_gradient: torch.Tensor,
    failed_gate: str,
) -> None:
    result = _case(compiled_output, eager_output, compiled_gradient, eager_gradient)

    assert result["passed"] is False
    assert result[failed_gate]["passed"] is False


class _QualificationModel(torch.nn.Module):
    def __init__(self, provenance: dict[str, object], *, mismatch: bool) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor(0.5))
        self._source_provenance = provenance
        self.mismatch = mismatch

    def make_training_runner(self, batch: dict[str, torch.Tensor], request: object):
        def run(unused_batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
            offset = 0.01 if self.mismatch else 0.0
            return {
                "forces": self.weight * torch.ones(9) + offset,
                "stress": self.weight * torch.ones(6),
            }

        return run


def _qualification_provenance() -> dict[str, object]:
    return {
        "conversion": {
            "source": {"path": "/verified/source.pt", "sha256": "a" * 64},
            "export": {
                "schema_version": 1,
                "source_model_class": "Fixture",
                "metadata": {
                    "schema_version": 1,
                    "source_model_class": "Fixture",
                    "tasks": [
                        {
                            "name": "omat_stress",
                            "property": "stress",
                            "level": "system",
                            "datasets": ["omat"],
                        }
                    ],
                },
            },
        }
    }


def _install_qualification_fixtures(
    monkeypatch: pytest.MonkeyPatch,
    model: _QualificationModel,
) -> dict[str, torch.Tensor]:
    batch = {
        "atomic_numbers": torch.ones(9, dtype=torch.int32),
        "edge_index": torch.zeros((2, 650), dtype=torch.int32),
        "batch_ptr": torch.tensor((0, 9), dtype=torch.int32),
        "charge": torch.zeros(1, dtype=torch.int32),
        "spin": torch.zeros(1, dtype=torch.int32),
    }
    monkeypatch.setattr(
        qualifier.UMAModel,
        "from_checkpoint",
        classmethod(lambda cls, *args, **kwargs: model),
    )
    monkeypatch.setattr(qualifier, "_fixed_quartz_batch", lambda *args: batch)
    monkeypatch.setattr(
        qualifier,
        "_eager_conservative_outputs",
        lambda current, unused_batch: (
            current.weight.reshape(1),
            current.weight * torch.ones(9),
            current.weight * torch.ones(6),
        ),
    )
    return batch


def test_eager_reference_uses_fresh_leaf_sharing_read_only_position_storage(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    position_storage = torch.tensor(
        [9.0, 9.0, 9.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0], dtype=torch.float32
    )
    positions = position_storage[3:].view(2, 3).requires_grad_()
    positions.grad = torch.full_like(positions, 0.25)
    batch = {
        "atomic_numbers": torch.tensor([1, 1], dtype=torch.int32),
        "batch_idx": torch.tensor([0, 0], dtype=torch.int32),
        "batch_ptr": torch.tensor([0, 2], dtype=torch.int32),
        "positions": positions,
        "cell": torch.eye(3, dtype=torch.float32).unsqueeze(0) * 3,
        "edge_index": torch.tensor([[0, 1], [1, 0]], dtype=torch.int32),
        "edge_shifts": torch.zeros((2, 3), dtype=torch.int32),
        "charge": torch.zeros(1, dtype=torch.int32),
        "spin": torch.zeros(1, dtype=torch.int32),
        "task_index": torch.zeros(1, dtype=torch.int32),
    }
    snapshots = {
        name: (
            value,
            value.detach().clone(),
            (value.shape, value.stride(), value.storage_offset(), value.dtype, value.device),
            value.requires_grad,
            None if value.grad is None else value.grad.clone(),
        )
        for name, value in batch.items()
    }

    class _EdgeEnergy(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.weight = torch.nn.Parameter(torch.tensor(0.75))

        def forward(self, inputs: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
            energy = self.weight * inputs["edge_vectors"].square().sum()
            return {"energy": energy.reshape(1, 1)}

    model = _EdgeEnergy()
    model.weight.grad = torch.tensor(0.5)
    parameter_gradient = model.weight.grad.clone()
    coordinate_leaves: list[torch.Tensor] = []
    original_deform = qualifier.deform_positions_and_cell

    def capture_leaf(leaf, *args, **kwargs):
        coordinate_leaves.append(leaf)
        return original_deform(leaf, *args, **kwargs)

    monkeypatch.setattr(qualifier, "deform_positions_and_cell", capture_leaf)
    first = qualifier._eager_conservative_outputs(model, batch)  # type: ignore[arg-type]
    second = qualifier._eager_conservative_outputs(model, batch)  # type: ignore[arg-type]

    assert len(coordinate_leaves) == 2
    for leaf in coordinate_leaves:
        assert leaf is not positions
        assert leaf.is_leaf and leaf.requires_grad and leaf.grad is None
        assert leaf.data_ptr() == positions.data_ptr()
        assert leaf.stride() == positions.stride()
        assert leaf.storage_offset() == positions.storage_offset()
    for first_output, second_output in zip(first, second, strict=True):
        torch.testing.assert_close(first_output, second_output, rtol=0, atol=0)
    for name, (original, values, metadata, requires_grad, gradient) in snapshots.items():
        current = batch[name]
        assert current is original
        assert (
            current.shape,
            current.stride(),
            current.storage_offset(),
            current.dtype,
            current.device,
        ) == metadata
        assert current.requires_grad is requires_grad
        torch.testing.assert_close(current, values, rtol=0, atol=0)
        if gradient is None:
            assert current.grad is None
        else:
            torch.testing.assert_close(current.grad, gradient, rtol=0, atol=0)
    torch.testing.assert_close(model.weight.grad, parameter_gradient, rtol=0, atol=0)


@pytest.mark.parametrize(("mismatch", "expected_status"), ((False, 0), (True, 1)))
def test_qualification_cli_report_uses_identity_and_numerical_gates(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    mismatch: bool,
    expected_status: int,
) -> None:
    checkpoint = tmp_path / "native.safetensors"
    checkpoint.write_bytes(b"native fixture")
    model = _QualificationModel(
        _qualification_provenance(),
        mismatch=mismatch,
    )
    _install_qualification_fixtures(monkeypatch, model)
    output = tmp_path / "qualification.json"

    status = qualifier.main(
        ["--checkpoint", str(checkpoint), "--device", "cpu", "--output", str(output)]
    )
    report = json.loads(output.read_text(encoding="utf-8"))

    assert status == expected_status
    assert report["passed"] is (expected_status == 0)
    assert report["identity"]["native_checkpoint"]["sha256"]
    assert report["identity"]["source_provenance"]["valid"] is True
    assert report["identity"]["identity_failures"] == []
    if mismatch:
        assert report["variants"]["forces"]["output"]["passed"] is False


def test_qualification_cli_fails_missing_identity_before_runner(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    checkpoint = tmp_path / "scratch.safetensors"
    checkpoint.write_bytes(b"scratch model")
    model = _QualificationModel({}, mismatch=False)

    def unexpected_runner(*args: object, **kwargs: object):
        pytest.fail("qualification ran without source identity")

    monkeypatch.setattr(model, "make_training_runner", unexpected_runner)
    _install_qualification_fixtures(monkeypatch, model)
    output = tmp_path / "qualification.json"

    status = qualifier.main(
        ["--checkpoint", str(checkpoint), "--device", "cpu", "--output", str(output)]
    )
    report = json.loads(output.read_text(encoding="utf-8"))

    assert status == 1
    assert report["passed"] is False
    assert report["variants"] == {}
    assert report["identity"]["identity_failures"]


@pytest.mark.parametrize(
    ("failure_point", "expected_stage", "completed_variant"),
    (
        ("load", "native_checkpoint_loading", None),
        ("runner", "training_runner_creation", None),
        ("compiled_stress", "compiled_gradient:stress", "forces"),
        ("eager_stress", "eager_gradient:stress", "forces"),
    ),
)
def test_qualification_cli_reports_execution_failures_and_keeps_completed_variants(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    failure_point: str,
    expected_stage: str,
    completed_variant: str | None,
) -> None:
    checkpoint = tmp_path / "native.safetensors"
    checkpoint.write_bytes(b"native fixture")
    model = _QualificationModel(_qualification_provenance(), mismatch=False)
    _install_qualification_fixtures(monkeypatch, model)
    output = tmp_path / "qualification.json"
    output.write_text(json.dumps({"passed": True, "stale": True}), encoding="utf-8")

    if failure_point == "load":

        def fail_load(cls: type, *args: object, **kwargs: object) -> None:
            raise OSError("native checkpoint unavailable")

        monkeypatch.setattr(qualifier.UMAModel, "from_checkpoint", classmethod(fail_load))
    elif failure_point == "runner":

        def fail_runner(*args: object, **kwargs: object) -> None:
            raise RuntimeError("training runner construction failed")

        monkeypatch.setattr(model, "make_training_runner", fail_runner)
    elif failure_point == "compiled_stress":
        original_factory = model.make_training_runner
        call_count = 0

        def make_runner(*args: object, **kwargs: object):
            run = original_factory(*args, **kwargs)

            def fail_second_run(batch: dict[str, torch.Tensor]):
                nonlocal call_count
                call_count += 1
                if call_count == 2:
                    raise RuntimeError("compiled stress execution failed")
                return run(batch)

            return fail_second_run

        monkeypatch.setattr(model, "make_training_runner", make_runner)
    else:
        original_eager = qualifier._eager_conservative_outputs
        call_count = 0

        def fail_second_eager(current: object, batch: dict[str, torch.Tensor]):
            nonlocal call_count
            call_count += 1
            if call_count == 2:
                raise RuntimeError("eager stress gradients failed")
            return original_eager(current, batch)  # type: ignore[arg-type]

        monkeypatch.setattr(qualifier, "_eager_conservative_outputs", fail_second_eager)

    status = qualifier.main(
        ["--checkpoint", str(checkpoint), "--device", "cpu", "--output", str(output)]
    )
    report = json.loads(output.read_text(encoding="utf-8"))

    assert status == 1
    assert report["passed"] is False
    assert report["failure"]["stage"] == expected_stage
    if failure_point in {"compiled_stress", "eager_stress"}:
        assert report["failure"]["gradient_variant"] == "stress"
    else:
        assert "gradient_variant" not in report["failure"]
    assert "stale" not in report
    if completed_variant is None:
        assert report["variants"] == {}
    else:
        assert report["variants"][completed_variant]["passed"] is True
    assert json.loads(capsys.readouterr().out) == report


def test_qualification_reports_fixture_identity_assembly_failure(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    checkpoint = tmp_path / "native.safetensors"
    checkpoint.write_bytes(b"native fixture")
    model = _QualificationModel(_qualification_provenance(), mismatch=False)
    batch = _install_qualification_fixtures(monkeypatch, model)

    class _BadScalar:
        def item(self) -> int:
            raise RuntimeError("fixture charge extraction failed")

    batch["charge"] = _BadScalar()  # type: ignore[assignment]
    output = tmp_path / "fixture-failure.json"

    assert (
        qualifier.main(
            ["--checkpoint", str(checkpoint), "--device", "cpu", "--output", str(output)]
        )
        == 1
    )
    report = json.loads(output.read_text(encoding="utf-8"))

    assert report["failure"]["stage"] == "qualification_fixture_preparation"
    assert report["failure"]["message"] == "fixture charge extraction failed"
    assert "identity" not in report


def test_qualification_reports_named_parameter_admission_failure_with_identity(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    checkpoint = tmp_path / "native.safetensors"
    checkpoint.write_bytes(b"native fixture")
    model = _QualificationModel(_qualification_provenance(), mismatch=False)
    _install_qualification_fixtures(monkeypatch, model)

    def fail_named_parameters(*_args: object, **_kwargs: object) -> None:
        raise RuntimeError("named parameter admission failed")

    monkeypatch.setattr(model, "named_parameters", fail_named_parameters)
    output = tmp_path / "admission-failure.json"

    assert (
        qualifier.main(
            ["--checkpoint", str(checkpoint), "--device", "cpu", "--output", str(output)]
        )
        == 1
    )
    report = json.loads(output.read_text(encoding="utf-8"))

    assert report["failure"]["stage"] == "training_admission"
    assert report["failure"]["message"] == "named parameter admission failed"
    assert report["identity"]["native_checkpoint"]["sha256"]


def test_qualification_reports_native_device_identity_failure_with_identity(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    checkpoint = tmp_path / "native.safetensors"
    checkpoint.write_bytes(b"native fixture")
    model = _QualificationModel(_qualification_provenance(), mismatch=False)
    _install_qualification_fixtures(monkeypatch, model)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)

    def fail_current_device() -> int:
        raise RuntimeError("native CUDA identity query failed")

    monkeypatch.setattr(torch.cuda, "current_device", fail_current_device)
    output = tmp_path / "device-identity-failure.json"

    assert (
        qualifier.main(
            ["--checkpoint", str(checkpoint), "--device", "cuda", "--output", str(output)]
        )
        == 1
    )
    report = json.loads(output.read_text(encoding="utf-8"))

    assert report["failure"]["stage"] == "native_device_identity"
    assert report["failure"]["message"] == "native CUDA identity query failed"
    assert report["identity"]["native_checkpoint"]["sha256"]


def test_qualification_reports_runtime_setup_exception_after_path_admission(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    checkpoint = tmp_path / "native.safetensors"
    checkpoint.write_bytes(b"native fixture")
    output = tmp_path / "setup-failure.json"
    output.write_text(json.dumps({"passed": True, "stale": True}), encoding="utf-8")

    def fail_precision(*_args: object, **_kwargs: object) -> None:
        raise RuntimeError("matmul precision setup failed")

    monkeypatch.setattr(torch, "set_float32_matmul_precision", fail_precision)

    assert (
        qualifier.main(
            ["--checkpoint", str(checkpoint), "--device", "cpu", "--output", str(output)]
        )
        == 1
    )
    report = json.loads(output.read_text(encoding="utf-8"))

    assert report["passed"] is False
    assert "stale" not in report
    assert report["failure"]["stage"] == "runtime_setup"
    assert report["failure"]["message"] == "matmul precision setup failed"


def test_qualification_reports_cuda_admission_failure_after_path_admission(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    checkpoint = tmp_path / "native.safetensors"
    checkpoint.write_bytes(b"native fixture")
    output = tmp_path / "cuda-admission-failure.json"
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    assert (
        qualifier.main(
            ["--checkpoint", str(checkpoint), "--device", "cuda", "--output", str(output)]
        )
        == 1
    )
    report = json.loads(output.read_text(encoding="utf-8"))

    assert report["failure"]["stage"] == "runtime_setup"
    assert report["failure"]["type"] == "RuntimeError"
    assert "unavailable" in report["failure"]["message"]
