# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Generate or check the H100 seeded numerical references for family lifecycles."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import torch

from tests._support.family_runtime import raw_energy_efs
from tests._support.family_test_data import family_lifecycle_batches, lifecycle_index_variants
from tests._support.seeded_lifecycle import LIFECYCLE_FAMILY_CASES as FAMILY_CASES
from tests._support.seeded_references import (
    SEED,
    ReferenceFormatError,
    ReferenceMismatch,
    compare_family_metadata,
    compare_to_case,
    environment_details,
    family_metadata,
    load_document,
    load_outputs,
    make_case,
    make_expectation,
    seeded_model,
    validate_document,
)

_REPOSITORY = Path(__file__).resolve().parents[1]
_DEFAULT_PATH = _REPOSITORY / "tests" / "fixtures" / "numerical_references.json"
_MACE_ENERGY_TOLERANCE = {"atol": 1e-5, "rtol": 1.3e-6}
_MACE_ATOMIC_ENERGY_TOLERANCE = {"atol": 1e-5, "rtol": 1e-5}
_DEFAULT_OUTPUT_TOLERANCES = {
    "float64": {"atol": 1e-7, "rtol": 1e-7},
    "float32": {"atol": 1e-5, "rtol": 1.3e-6},
    "float16": {"atol": 1e-5, "rtol": 1e-3},
    "bfloat16": {"atol": 1e-5, "rtol": 1.6e-2},
}


def _record_tolerances(case, outputs: dict[str, torch.Tensor]) -> dict[str, dict[str, float]]:
    """Match live family tolerances and dtype-specific PyTorch defaults.

    Parameters
    ----------
    case : FamilyCase
        Family definition used to select family-specific output tolerances.
    outputs : mapping of str to torch.Tensor
        Eager output tensors whose dtypes select the recorded tolerance.

    Returns
    -------
    dict of str to dict of str to float
        ``atol`` and ``rtol`` for each named output.

    Raises
    ------
    ReferenceFormatError
        If an output dtype has no existing tolerance policy.
    """
    tolerances: dict[str, dict[str, float]] = {}
    for name, value in outputs.items():
        if name == "energy" and case.name == "mace":
            tolerance = _MACE_ENERGY_TOLERANCE
        elif name == "atomic_energies" and case.name == "mace":
            tolerance = _MACE_ATOMIC_ENERGY_TOLERANCE
        else:
            dtype_name = str(value.dtype).removeprefix("torch.")
            try:
                tolerance = _DEFAULT_OUTPUT_TOLERANCES[dtype_name]
            except KeyError as exc:
                raise ReferenceFormatError(
                    f"no existing comparison tolerance for output dtype {value.dtype}"
                ) from exc
        tolerances[name] = dict(tolerance)
    return tolerances


def _git(args: list[str]) -> bytes:
    """Run a fixed argument-vector Git query and return its standard output.

    Parameters
    ----------
    args : list of str
        Git arguments; they are passed directly without shell evaluation.

    Returns
    -------
    bytes
        Captured standard output.

    Raises
    ------
    RuntimeError
        If the Git executable is unavailable.
    subprocess.CalledProcessError
        If Git rejects the requested query.
    """
    git = shutil.which("git")
    if git is None:
        raise RuntimeError("git is required to record reference provenance")
    result = subprocess.run(  # noqa: S603
        [git, *args], cwd=_REPOSITORY, check=True, capture_output=True
    )
    return result.stdout


def _dirty_diff_sha256(exclude_path: Path) -> str:
    """Hash tracked and untracked checkout changes except one generated artifact.

    Parameters
    ----------
    exclude_path : pathlib.Path
        Artifact path excluded from its own source identity when it is inside
        the repository.

    Returns
    -------
    str
        SHA-256 digest of the tracked diff and sorted untracked path/content pairs.

    Raises
    ------
    OSError
        If an untracked file cannot be read.
    RuntimeError
        If Git is unavailable.
    subprocess.CalledProcessError
        If a Git query fails.
    """
    digest = hashlib.sha256()
    try:
        excluded = exclude_path.resolve().relative_to(_REPOSITORY).as_posix()
    except ValueError:
        excluded = None
    diff_args = ["diff", "HEAD", "--binary"]
    if excluded is not None:
        diff_args.extend(["--", ".", f":(exclude){excluded}"])
    tracked = _git(diff_args)
    digest.update(b"tracked\0")
    digest.update(tracked)
    untracked = _git(["ls-files", "--others", "--exclude-standard", "-z"])
    for encoded_path in sorted(part for part in untracked.split(b"\0") if part):
        path = os.fsdecode(encoded_path)
        if excluded == path:
            continue
        digest.update(b"untracked\0")
        digest.update(encoded_path)
        digest.update(b"\0")
        digest.update((_REPOSITORY / path).read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def _source_identity(
    exclude_path: Path,
    source_revision: str | None,
    source_diff_sha256: str | None,
) -> tuple[str, str]:
    """Resolve an explicit archived revision/hash pair or inspect the checkout.

    Parameters
    ----------
    exclude_path : pathlib.Path
        Generated reference file excluded from the dirty-source digest.
    source_revision : str or None
        Optional verified 40- or 64-digit lowercase Git revision.
    source_diff_sha256 : str or None
        Optional paired SHA-256 digest for the source snapshot.

    Returns
    -------
    tuple of str
        Source revision and tracked/untracked source digest.

    Raises
    ------
    ValueError
        If only one explicit provenance value is supplied or either value is
        malformed.
    RuntimeError
        If Git provenance cannot be collected and no verified pair was supplied.
    """
    if (source_revision is None) != (source_diff_sha256 is None):
        raise ValueError("--source-revision and --source-diff-sha256 must be supplied together")
    if source_revision is not None:
        if re.fullmatch(r"(?:[0-9a-f]{40}|[0-9a-f]{64})", source_revision) is None:
            raise ValueError("--source-revision must be a lowercase 40- or 64-character Git hash")
        if re.fullmatch(r"[0-9a-f]{64}", source_diff_sha256 or "") is None:
            raise ValueError("--source-diff-sha256 must be a lowercase SHA-256 digest")
        return source_revision, source_diff_sha256

    try:
        revision = _git(["rev-parse", "HEAD"]).decode().strip()
        dirty_hash = _dirty_diff_sha256(exclude_path)
    except (OSError, RuntimeError, subprocess.CalledProcessError) as exc:
        raise RuntimeError(
            "Git source metadata is unavailable; pass both --source-revision and "
            "--source-diff-sha256 from the verified source snapshot"
        ) from exc
    if re.fullmatch(r"(?:[0-9a-f]{40}|[0-9a-f]{64})", revision) is None:
        raise RuntimeError(f"git returned an invalid source revision {revision!r}")
    return revision, dirty_hash


def _provenance(
    device: torch.device,
    source_revision: str,
    source_diff_sha256: str,
) -> dict[str, Any]:
    """Build reproducibility metadata for one validated CUDA environment.

    Parameters
    ----------
    device : torch.device
        CUDA device used to compute references.
    source_revision : str
        Git revision or externally verified archive revision.
    source_diff_sha256 : str
        Matching source-state digest.

    Returns
    -------
    dict
        Revision, dirty digest, generation command, device, driver, and library
        versions.

    Raises
    ------
    RuntimeError
        If driver or required library-version metadata is unavailable.
    """
    environment = environment_details(device)
    if not environment.get("driver"):
        raise RuntimeError(
            "nvidia-smi did not provide a GPU driver version for reference provenance"
        )
    versions = environment["versions"]
    missing_versions = sorted(key for key, value in versions.items() if not value)
    if missing_versions:
        raise RuntimeError(
            f"installed library versions are unavailable for reference provenance: {missing_versions}"
        )
    return {
        "head": source_revision,
        "dirty_diff_sha256": source_diff_sha256,
        "generation_command": shlex.join([sys.executable, *sys.argv]),
        **environment,
    }


def _case_id(family: str, geometry_input_mode: str, scenario: str, variant: str = "base") -> str:
    """Format the stable family/geometry/scenario reference identifier."""
    suffix = "" if variant == "base" else f"/{variant}"
    return f"{family}/{geometry_input_mode}/{scenario}{suffix}"


def _unique_lifecycle_batches(case, device: torch.device, geometry_input_mode: str):
    """Encode unique lifecycle inputs while preserving scenario order.

    Parameters
    ----------
    case : FamilyCase
        Family-specific encoder and geometry-mode capabilities.
    device : torch.device
        Device on which reference input tensors are constructed.
    geometry_input_mode : str
        One supported geometry construction mode for this family.

    Returns
    -------
    dict of str to dict of str to torch.Tensor
        First batch for each unique lifecycle scenario, in lifecycle order.
        The returned-original scenario may duplicate the original input and is
        then omitted; other duplicate inputs are rejected.

    Raises
    ------
    ReferenceFormatError
        If an unexpected duplicate occurs or required endpoint scenarios move.
    """
    batches = family_lifecycle_batches(case, device, geometry_input_mode)
    unique: dict[str, dict[str, torch.Tensor]] = {}
    seen_inputs: dict[tuple[tuple[str, tuple[int, ...], str, bytes], ...], str] = {}
    for scenario, batch in batches:
        signature = tuple(
            (
                name,
                tuple(value.shape),
                str(value.dtype),
                value.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes(),
            )
            for name, value in sorted(batch.items())
        )
        previous = seen_inputs.get(signature)
        if previous is not None:
            if scenario != "returned_original" or previous != "original":
                raise ReferenceFormatError(
                    f"{case.name}/{geometry_input_mode}: unexpected duplicate lifecycle input "
                    f"{scenario!r} matching {previous!r}"
                )
            continue
        seen_inputs[signature] = scenario
        unique[scenario] = batch
    if tuple(unique)[0] != "original" or tuple(unique)[-1] != "three_systems_off_axis_periodic":
        raise ReferenceFormatError(
            f"{case.name}/{geometry_input_mode}: lifecycle IDs changed unexpectedly"
        )
    return unique


def _reference_document(
    device: torch.device, source_revision: str, source_diff_sha256: str
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Generate seeded family metadata, lifecycle inputs, and output expectations.

    Parameters
    ----------
    device : torch.device
        CUDA device used for model construction and evaluation.
    source_revision : str
        Source revision recorded in provenance.
    source_diff_sha256 : str
        Source-state digest recorded in provenance.

    Returns
    -------
    document : dict
        Validated reference document with families, expectations, cases, and
        provenance.
    family_models : dict
        Seeded evaluation-mode models used to compute the document's expectations.

    Raises
    ------
    RuntimeError
        If the requested device is not CUDA.
    ReferenceFormatError
        If output tolerance policy changes across a family's scenarios or the
        generated document violates the frozen lifecycle schema.

    Notes
    -----
    This function constructs candidate expectations; writing or comparing the
    artifact is controlled by ``main`` and its explicit CLI mode.
    """
    if device.type != "cuda":
        raise RuntimeError("numerical references require a CUDA device")
    family_models: dict[str, Any] = {}
    families: dict[str, Any] = {}
    expectations: dict[str, dict[str, Any]] = {}
    cases: dict[str, dict[str, Any]] = {}
    for case in FAMILY_CASES:
        model = seeded_model(case, device, seed=SEED, validate_inputs=True).eval()
        family_models[case.name] = model
        families[case.name] = family_metadata(model, seed=SEED)
        lattice_batches = _unique_lifecycle_batches(case, device, "lattice_shifts")
        lattice_expectations: dict[str, str] = {}
        for scenario, batch in lattice_batches.items():
            case_id = _case_id(case.name, "lattice_shifts", scenario)
            expected = raw_energy_efs(
                case,
                model,
                batch,
                create_graph=False,
                include_extra_outputs=True,
            )
            tolerances = _record_tolerances(case, expected)
            family = families[case.name]
            if "tolerances" in family and family["tolerances"] != tolerances:
                raise ReferenceFormatError(
                    f"{case.name}: output tolerances changed across lifecycle scenarios"
                )
            family["tolerances"] = {name: tolerances[name] for name in sorted(tolerances)}
            expectation_id = f"{case.name}/{scenario}"
            expectations[expectation_id] = make_expectation(
                family=case.name, scenario=scenario, outputs=expected
            )
            cases[case_id] = make_case(
                case_id=case_id,
                expectation_id=expectation_id,
                geometry_input_mode="lattice_shifts",
                batch=batch,
            )
            lattice_expectations[scenario] = expectation_id

        if "edge_vectors" in case.capabilities.geometry_modes:
            vector_batches = _unique_lifecycle_batches(case, device, "edge_vectors")
            for scenario, batch in vector_batches.items():
                case_id = _case_id(case.name, "edge_vectors", scenario)
                cases[case_id] = make_case(
                    case_id=case_id,
                    expectation_id=lattice_expectations[scenario],
                    geometry_input_mode="edge_vectors",
                    batch=batch,
                )

            representative_scenario = "three_systems_off_axis_periodic"
            representative = vector_batches[representative_scenario]
            without_distances = dict(representative)
            without_distances.pop("edge_distances", None)
            case_id = _case_id(
                case.name, "edge_vectors", representative_scenario, "without_edge_distances"
            )
            cases[case_id] = make_case(
                case_id=case_id,
                expectation_id=lattice_expectations[representative_scenario],
                geometry_input_mode="edge_vectors",
                batch=without_distances,
                variant="without_edge_distances",
            )

        representative_scenario = "three_systems_off_axis_periodic"
        representative = lattice_batches[representative_scenario]
        expectation_id = lattice_expectations[representative_scenario]
        for variant, variant_batch in lifecycle_index_variants(case, representative):
            case_id = _case_id(case.name, "lattice_shifts", representative_scenario, variant)
            cases[case_id] = make_case(
                case_id=case_id,
                expectation_id=expectation_id,
                geometry_input_mode="lattice_shifts",
                batch=variant_batch,
                variant=variant,
            )

    document = {
        "provenance": _provenance(device, source_revision, source_diff_sha256),
        "families": {name: families[name] for name in sorted(families)},
        "expectations": {name: expectations[name] for name in sorted(expectations)},
        "cases": {name: cases[name] for name in sorted(cases)},
    }
    validate_document(
        document,
        expected_case_ids=list(cases),
        expected_families=[case.name for case in FAMILY_CASES],
    )
    return document, family_models


def _seeded_document(
    device: torch.device, source_revision: str, source_diff_sha256: str
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build the reference document using the seeded family-model lifecycle.

    See :func:`_reference_document` for input, output, and device requirements.
    """
    return _reference_document(device, source_revision, source_diff_sha256)


def _compare_documents(
    current: dict[str, Any],
    current_models: dict[str, Any],
    frozen: dict[str, Any],
    device: torch.device,
) -> dict[str, dict[str, Any]]:
    """Check candidate schemas, metadata, inputs, and outputs against the frozen artifact.

    Parameters
    ----------
    current : dict
        Newly generated reference structure.
    current_models : dict
        Models associated with the candidate family metadata.
    frozen : dict
        Loaded reference artifact used as the oracle.
    device : torch.device
        Device used for output comparison diagnostics.

    Returns
    -------
    dict
        Drift metrics grouped by expectation and output.

    Raises
    ------
    ReferenceMismatch
        If family metadata, tolerance policy, case schema/input, or numerical
        outputs differ from the frozen artifact.
    ReferenceFormatError
        If either document violates the reference schema.
    """
    validate_document(
        frozen,
        expected_case_ids=list(current["cases"]),
        expected_families=[case.name for case in FAMILY_CASES],
    )
    for case in FAMILY_CASES:
        compare_family_metadata(
            current["families"][case.name],
            frozen["families"][case.name],
            model_name=type(current_models[case.name]).__name__,
            device=device,
        )
        if (
            current["families"][case.name]["tolerances"]
            != frozen["families"][case.name]["tolerances"]
        ):
            raise ReferenceMismatch(f"{case.name}: family output tolerances differ from reference")

    for case_id, current_case in current["cases"].items():
        frozen_case = frozen["cases"][case_id]
        for field in ("expectation_id", "geometry_input_mode", "variant", "input"):
            if current_case.get(field) != frozen_case.get(field):
                label = "canonical input contents" if field == "input" else field
                raise ReferenceMismatch(f"{case_id}: {label} differs from reference")

    metrics_by_expectation: dict[str, dict[str, Any]] = {}
    for expectation_id, current_expectation in current["expectations"].items():
        frozen_expectation = frozen["expectations"][expectation_id]
        if (
            current_expectation["family"] != frozen_expectation["family"]
            or current_expectation["scenario"] != frozen_expectation["scenario"]
        ):
            raise ReferenceMismatch(f"{expectation_id}: family/scenario differs from reference")
        representative_case = next(
            case_id
            for case_id, case in current["cases"].items()
            if case["expectation_id"] == expectation_id
        )
        metrics_by_expectation[expectation_id] = compare_to_case(
            load_outputs(current, representative_case), frozen, representative_case
        )
    return metrics_by_expectation


def _require_h100_cu12(device: torch.device) -> None:
    """Require an available H100 device and CUDA 12 runtime for artifact writes.

    Parameters
    ----------
    device : torch.device
        Active CUDA device selected for the write operation.

    Raises
    ------
    RuntimeError
        If CUDA is unavailable or the device/runtime is not H100/CUDA 12.
    """
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("--write requires a usable H100 CUDA device with CUDA 12")
    capability = torch.cuda.get_device_capability(device)
    name = torch.cuda.get_device_name(device)
    runtime = torch.version.cuda or ""
    if capability != (9, 0) or "H100" not in name or not runtime.startswith("12."):
        raise RuntimeError(
            "--write is restricted to H100 with CUDA 12; "
            f"found gpu={name!r}, capability={capability}, cuda_runtime={runtime!r}"
        )


def main(argv: list[str] | None = None) -> int:
    """Run the seeded numerical-reference write or comparison command.

    Parameters
    ----------
    argv : list of str or None, optional
        CLI arguments, defaulting to ``sys.argv[1:]``.

    Returns
    -------
    int
        Zero after a successful write or frozen-reference comparison.

    Raises
    ------
    RuntimeError
        If CUDA is unavailable or a requested write does not use H100/CUDA 12.
    ReferenceFormatError, ReferenceMismatch
        If generated data is malformed or differs from the checked artifact.

    Notes
    -----
    ``--check`` is read-only. ``--write`` is restricted to H100 with CUDA 12
    and atomically replaces the requested artifact after validating a temporary
    JSON file.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write", action="store_true", help="write the canonical H100/cu12 baseline")
    mode.add_argument("--check", action="store_true", help="read and compare without writing")
    parser.add_argument("--path", type=Path, default=_DEFAULT_PATH)
    parser.add_argument(
        "--source-revision",
        help="verified snapshot Git revision (required with --source-diff-sha256 in archives)",
    )
    parser.add_argument(
        "--source-diff-sha256",
        help="verified tracked/untracked source identity (paired with --source-revision)",
    )
    arguments = parser.parse_args(argv)
    try:
        source_revision, source_diff_sha256 = _source_identity(
            arguments.path,
            arguments.source_revision,
            arguments.source_diff_sha256,
        )
    except (RuntimeError, ValueError) as exc:
        parser.error(str(exc))
    if not torch.cuda.is_available():
        raise RuntimeError("numerical reference generation/checking requires a usable CUDA device")
    device = torch.device("cuda", torch.cuda.current_device())
    if arguments.write:
        _require_h100_cu12(device)
    current, models = _seeded_document(device, source_revision, source_diff_sha256)
    if arguments.write:
        arguments.path.parent.mkdir(parents=True, exist_ok=True)
        temp_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=arguments.path.parent,
                prefix=f".{arguments.path.name}.",
                suffix=".tmp",
                delete=False,
            ) as temporary:
                temp_path = Path(temporary.name)
                temporary.write(json.dumps(current, indent=2, allow_nan=False))
                temporary.write("\n")
            load_document(
                temp_path,
                expected_case_ids=list(current["cases"]),
                expected_families=[case.name for case in FAMILY_CASES],
            )
            os.replace(temp_path, arguments.path)
        finally:
            if temp_path is not None:
                temp_path.unlink(missing_ok=True)
        print(f"wrote seeded numerical references to {arguments.path}")
        return 0

    frozen = load_document(
        arguments.path,
        expected_case_ids=list(current["cases"]),
        expected_families=[case.name for case in FAMILY_CASES],
    )
    metrics = _compare_documents(current, models, frozen, device)
    print(
        f"output drift RMS/max_abs by family, scenario, and output: {json.dumps(metrics, sort_keys=True)}"
    )
    print(f"verified seeded numerical references from {arguments.path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
