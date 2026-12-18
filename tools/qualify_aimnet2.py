# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

"""Locally qualify compiled AIMNet2 inference with converted wB97M checkpoints."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import torch
from torch.nn import functional as F

from nvalchemi_models.derivatives import resolve_outputs
from nvalchemi_models.geometry import matrix_geometry
from nvalchemi_models.models._checkpoint import read_native_checkpoint
from nvalchemi_models.models.aimnet2 import AIMNet2Model
from nvalchemi_models.potentials import PotentialRequest
from nvalchemi_models.runners import make_predictor
from tools._aimnet2_qualification import (
    AIMNet2ExecutionMode,
    aimnet2_runtime,
    configured_interaction_input,
    observe_backend,
    prepare_aimnet2_execution,
)
from tools._checkpoints import load_manifest, select_models, sha256_file
from tools._e2e import build_periodic_inputs, compare_outputs
from tools._qualification_identity import source_file_manifest, source_files
from tools._qualification_policy import qualification_tolerances
from tools._qualification_report import write_qualification_report
from tools._runtime_metadata import runtime_versions
from tools.converter._payload_fingerprint import _payload_fingerprint

_ROOT = Path(__file__).resolve().parents[1]
_REQUEST = PotentialRequest(("energy", "forces", "stress", "charges", "spin_charges"))
_TOLERANCES = qualification_tolerances("aimnet2")
_TOLERANCES["spin_charges_max_abs"] = _TOLERANCES["charges_max_abs"]
_Batch = dict[str, torch.Tensor]
_MODES: tuple[AIMNet2ExecutionMode, ...] = ("canonical", "optimized")
_REQUIRED_QUALIFICATION_SOURCES = (
    "nvalchemi_models/derivatives.py",
    "nvalchemi_models/execution.py",
    "nvalchemi_models/geometry.py",
    "nvalchemi_models/models/_checkpoint.py",
    "nvalchemi_models/models/aimnet2/_cute/_dispatch.py",
    "nvalchemi_models/models/aimnet2/_cute/_ops.py",
    "nvalchemi_models/models/aimnet2/model.py",
    "nvalchemi_models/runners.py",
    "tools/_aimnet2_qualification.py",
    "tools/_checkpoints.py",
    "tools/checkpoints.v1.json",
    "tools/_e2e.py",
    "tools/_e2e_systems.py",
    "tools/_qualification_identity.py",
    "tools/_qualification_policy.py",
    "tools/_qualification_report.py",
    "tools/_runtime_metadata.py",
    "tools/_workloads.py",
    "tools/converter/_manifest.py",
    "tools/converter/_payload_fingerprint.py",
    "tools/qualify_aimnet2.py",
)


def _qualification_source_manifest(root: Path) -> dict[str, Any]:
    """Identify the local source of the qualification, including its required inputs."""
    records = []
    for relative in sorted(set(source_files(root)).union(_REQUIRED_QUALIFICATION_SOURCES)):
        path = root / relative
        if not path.is_file():
            raise FileNotFoundError(f"missing qualification source: {relative}")
        records.append({"path": relative, "sha256": sha256_file(path)})
    identity = json.dumps(records, sort_keys=True, separators=(",", ":"))
    return {
        "ordering": "sorted repository-relative POSIX paths",
        "files": records,
        "sha256": hashlib.sha256(identity.encode("utf-8")).hexdigest(),
    }


def _checkpoint_identity(path: Path, variant: str) -> dict[str, str]:
    """Reject swapped, unqualified or modified payloads before CUDA setup."""
    (spec,) = select_models((f"{variant}-wB97M-member-0",), manifest=load_manifest())
    envelope, tensors = read_native_checkpoint(path, device="cpu")
    conversion = envelope.provenance.get("conversion", {})
    if conversion.get("source", {}).get("sha256") != spec.source_sha256:
        raise ValueError(f"expected converted {spec.model} source")
    if conversion.get("qualification", {}).get("status") != "passed":
        raise ValueError(f"{spec.model} requires a passed conversion qualification")
    fingerprint = _payload_fingerprint(envelope, tensors)
    if conversion.get("qualified_payload_fingerprint") != fingerprint:
        raise ValueError(f"{spec.model} payload differs from the qualified conversion")
    return {
        "model": spec.model,
        "source_sha256": spec.source_sha256,
        "native_sha256": sha256_file(path),
        "payload_sha256": str(fingerprint["digest"]),
    }


def _cases(batch: _Batch) -> dict[str, _Batch]:
    """Vary conditioning, atom count and matrix width on the periodic E2E inputs."""
    neutral = {k: v for k, v in batch.items() if k not in {"edge_index", "lattice_shifts"}}
    zeros = batch["positions"].new_zeros(batch["cell"].shape[0])
    neutral.update(charge=zeros, spin=zeros.clone())
    charged = dict(neutral, charge=zeros + 0.25, spin=zeros + 1.0)
    rows, width = charged["neighbor_matrix"].shape

    def padded(capacity: int) -> _Batch:
        extra = capacity - width
        return dict(
            charged,
            neighbor_matrix=F.pad(charged["neighbor_matrix"], (0, extra), value=rows),
            neighbor_matrix_shifts=F.pad(charged["neighbor_matrix_shifts"], (0, 0, 0, extra)),
        )

    # System zero is a contiguous prefix. Replace the old padding sentinel with
    # the new atom count so every active neighbor remains in the same system.
    end = int(batch["batch_ptr"][1])
    limits = {"cell": 1, "batch_ptr": 2, "charge": 1, "spin": 1}
    single = {k: v[: limits.get(k, end)] for k, v in charged.items()}
    single["neighbor_matrix"] = single["neighbor_matrix"].clamp_max(end)
    empty = dict(
        neutral,
        neighbor_matrix=neutral["neighbor_matrix"][:, :0],
        neighbor_matrix_shifts=neutral["neighbor_matrix_shifts"][:, :0],
        num_neighbors=torch.zeros_like(neutral["num_neighbors"]),
    )
    return {
        "neutral": neutral,
        "charged": charged,
        "single": single,
        "padded": padded(width + 16),
        "empty": empty,
        "oversized": padded(4096),
    }


def _reference(model: AIMNet2Model, batch: _Batch) -> _Batch:
    inputs, geometry = matrix_geometry(batch, forces=True, stress=True)
    outputs = resolve_outputs(
        model(inputs), geometry, _REQUEST, spec=model.spec, create_graph=False
    )
    return {key: outputs[key].detach().cpu() for key in _REQUEST.outputs}


def _compare_call(
    expected: _Batch, observed: _Batch, *, phase: str
) -> tuple[dict[str, Any], list[str]]:
    """Compare outputs and identify the call that produced any failure."""
    try:
        metrics, differences = compare_outputs(expected, observed, tolerances=_TOLERANCES)
    except ValueError as error:
        raise ValueError(f"{phase}: {error}") from error
    return metrics, [f"{phase}: {name} exceeded tolerance" for name in differences]


def _check_case(
    predictor: Any, batch: _Batch, expected: _Batch, *, mode: AIMNet2ExecutionMode, case: str
) -> dict[str, Any]:
    """Check the first call and a separate warmed replay of the same input."""
    # Finish reading the first outputs before the replay can reuse their storage.
    first_call_metrics, first_call_failures = _compare_call(
        expected, predictor(batch), phase="first_call"
    )
    observed: _Batch = {}

    def replay_predictor() -> None:
        observed.update(predictor(batch))

    proof = observe_backend(
        replay_predictor,
        predictor.report.selected_implementations,
        mode=mode,
        neighbor_capacity=batch["neighbor_matrix"].shape[1],
    )
    if case == "empty":
        required = "empty"
    elif mode == "optimized" and case != "oversized":
        required = "cute"
    else:
        required = "canonical_warp"
    metrics, replay_failures = _compare_call(expected, observed, phase="replay")
    if proof["backend"] != required:
        replay_failures.insert(0, f"replay: expected {required}, observed {proof['backend']}")
    return {
        "atoms": len(batch["positions"]),
        "first_call_metrics": first_call_metrics,
        "metrics": metrics,
        "execution": proof,
        "failures": first_call_failures + replay_failures,
    }


def _qualify(model: AIMNet2Model, device: torch.device, result: dict[str, Any]) -> None:
    batches = _cases(build_periodic_inputs(cutoff=model.config.cutoff, device=device))
    expected = {name: _reference(model, batch) for name, batch in batches.items()}
    for mode in _MODES:
        execution = prepare_aimnet2_execution(model, mode=mode)
        policy = configured_interaction_input(
            model.config.variant, execution.report.selected_implementations, mode=mode
        )
        predictor = make_predictor(
            execution, batches["neutral"], _REQUEST, compile_derivatives=True
        )
        versions, runtime = aimnet2_runtime(nse_interaction_policy=policy)
        cases = {}
        result[mode] = {"versions": versions, "runtime": runtime, "cases": cases}
        for name, batch in batches.items():
            cases[name] = _check_case(predictor, batch, expected[name], mode=mode, case=name)


def main(argv: list[str] | None = None) -> int:
    """Write a machine-readable result, returning nonzero on any failed check."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True, help="Converted AIMNet2 wB97M member 0")
    parser.add_argument(
        "--nse", type=Path, required=True, help="Converted AIMNet2-NSE wB97M member 0"
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    paths = {"aimnet2": args.base, "aimnet2-nse": args.nse}
    if args.output.resolve() in {path.resolve() for path in paths.values()}:
        parser.error("report must be separate from the checkpoints")

    report: dict[str, Any] = {
        "passed": False,
        "source_sha256": None,
        "qualifier_sha256": None,
        "qualification_source": None,
        "tolerances": _TOLERANCES,
        "models": {},
    }
    try:
        report["source_sha256"] = source_file_manifest(_ROOT)["sha256"]
        report["qualifier_sha256"] = sha256_file(Path(__file__))
        report["qualification_source"] = _qualification_source_manifest(_ROOT)
        models = report["models"]
        for variant, path in paths.items():
            models[variant] = {"checkpoint": _checkpoint_identity(path, variant)}
        device = torch.device(args.device)
        if device.type != "cuda":
            raise ValueError("AIMNet2 optimized qualification requires CUDA")
        with torch.cuda.device(device), torch._inductor.config.patch({"triton.cudagraphs": False}):
            report["environment"] = runtime_versions(str(device))
            torch.set_float32_matmul_precision("highest")
            for variant, path in paths.items():
                model = AIMNet2Model.from_checkpoint(path, device=device)
                if model.config.variant != variant:
                    raise ValueError(f"expected {variant}, got {model.config.variant}")
                _qualify(model, device, models[variant])
        report["passed"] = all(
            not case["failures"]
            for model_result in models.values()
            for mode in _MODES
            for case in model_result[mode]["cases"].values()
        )
    except Exception as error:
        report["error"] = f"{type(error).__name__}: {error}"
    write_qualification_report(args.output, report, allow_nan=False)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
