# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Private conversion transaction, cache validation and native publication."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import torch
from filelock import FileLock
from platformdirs import user_cache_path
from safetensors.torch import load_file

from nvalchemi_models.models._checkpoint import (
    NativeEnvelope,
    canonical_model_inventory,
    read_native_checkpoint,
    restore_canonical_state,
)
from nvalchemi_models.registry import _model_type_registration, load_model, save_model
from tools.converter._identity import _copy_json_object
from tools.converter._manifest import _build_conversion_identity, _file_sha256
from tools.converter._payload_fingerprint import (
    _is_valid_payload_fingerprint,
    _payload_fingerprint,
)
from tools.converter._process import run_upstream
from tools.converter._records import (
    ConversionRecipe,
    ConversionResult,
    ExportBundle,
    QualificationContext,
    QualificationResult,
)
from tools.converter._validation import (
    _validate_conversion_coverage,
    _validate_qualification_result,
)

_EXPORT_SCHEMA_VERSION = 1
_ENVELOPE_VERSION = 1
_UPSTREAM_PROJECT_URL = "https://github.com/NVIDIA/nvalchemi_models"


@dataclass(frozen=True, slots=True)
class _ConversionOutcome:
    """Return the public path with the cache decision made by this transaction."""

    path: Path
    cache_status: Literal["reused", "rebuilt"]


def convert_checkpoint(
    source: str | Path,
    output: str | Path | None = None,
    *,
    recipe: ConversionRecipe,
    upstream_python: str | Path | None = None,
    options: Mapping[str, object] | None = None,
    reconvert: bool = False,
    cache_dir: str | Path | None = None,
    skip_numerical_validation: bool = False,
) -> Path:
    """Convert one source checkpoint and atomically publish a validated native file.

    Parameters
    ----------
    source : str or pathlib.Path
        Existing upstream checkpoint consumed by the selected recipe.
    output : str or pathlib.Path or None, optional
        Native destination, or None for the content-addressed platform cache.
        A prior artifact remains intact on failure.
    recipe : ConversionRecipe
        Explicit target, extractor, mapper, identities and qualification policy.
        A repository checkout builds the maintained recipes with
        ``tools.conversion.get_recipe``.
    upstream_python : str or pathlib.Path or None, optional
        Explicit interpreter required on a cache miss. Its symlink spelling is
        preserved to select the requested virtual environment.
    options : mapping of str to JSON value or None, optional
        JSON object copied before it is passed to recipe callbacks or identity.
    reconvert : bool, default=False
        Rebuild even when the destination has matching identity and structure.
    cache_dir : str or pathlib.Path or None, optional
        Automatic cache root, overriding NVALCHEMI_MODELS_CACHE_DIR and platformdirs.
    skip_numerical_validation : bool, default=False
        Explicitly publish a structurally valid artifact with qualification status
        ``skipped`` and a recorded explanation.

    Returns
    -------
    pathlib.Path
        Absolute published native checkpoint path.

    Raises
    ------
    TypeError, ValueError
        If public arguments or fixed recipe contracts are invalid.
    RuntimeError
        If identity, extraction, mapping, coverage, qualification or publication
        fails. The underlying stage exception is retained as the cause.

    Notes
    -----
    A compatible cache hit is structurally reconstructed and checked without
    rerunning upstream numerical qualification. Concurrent local writers wait for
    the destination lock and recheck the cache. Distributed filesystem coordination
    is unsupported. For custom recipes, see :class:`ConversionRecipe`,
    :class:`ImplementationIdentity` and :class:`QualificationPolicy` for the
    extractor, mapper, declared source-file and qualification contracts.
    """
    outcome = _convert_checkpoint_with_status(
        source,
        output,
        recipe=recipe,
        upstream_python=upstream_python,
        options=options,
        reconvert=reconvert,
        cache_dir=cache_dir,
        skip_numerical_validation=skip_numerical_validation,
    )
    return outcome.path


def _convert_checkpoint_with_status(
    source: str | Path,
    output: str | Path | None = None,
    *,
    recipe: ConversionRecipe,
    upstream_python: str | Path | None = None,
    options: Mapping[str, object] | None = None,
    reconvert: bool = False,
    cache_dir: str | Path | None = None,
    skip_numerical_validation: bool = False,
) -> _ConversionOutcome:
    """Validate, stage and atomically publish one conversion.

    Parameters
    ----------
    source : str or pathlib.Path
        Upstream source checkpoint.
    output : str or pathlib.Path or None, optional
        Destination native checkpoint, or None for the automatic cache.
    recipe : ConversionRecipe
        Fixed target, extractor, mapper and qualification contract.
    upstream_python : str or pathlib.Path or None, optional
        Selected worker/reference interpreter, required on a cache miss.
    options : mapping of str to object or None, optional
        JSON options copied for cache identity and each recipe callback.
    reconvert : bool, default=False
        Bypass an existing compatible cache entry.
    cache_dir : str or pathlib.Path or None, optional
        Automatic cache root, overriding NVALCHEMI_MODELS_CACHE_DIR and platformdirs.
    skip_numerical_validation : bool, default=False
        Record explicit skipped qualification rather than running a qualifier.

    Returns
    -------
    _ConversionOutcome
        Absolute destination path and the cache action performed by this call.

    Notes
    -----
    The candidate stays on the destination filesystem until extraction, mapping,
    strict restoration, qualification and final readback pass. One ``os.replace``
    performs the only destination-changing operation.
    """
    _validate_arguments(
        source, output, recipe, upstream_python, reconvert, cache_dir, skip_numerical_validation
    )
    options_snapshot = _copy_json_object(options)
    source_path = Path(source).expanduser().resolve(strict=True)
    if not source_path.is_file():
        raise ValueError("source is not a regular file")

    registration = _model_type_registration(recipe.model_type)
    if registration.construction_version != recipe.construction_version:
        raise ValueError(
            f"recipe construction version {recipe.construction_version} does not match "
            f"registered {recipe.model_type!r} version {registration.construction_version}"
        )
    if recipe.qualify is None and not skip_numerical_validation:
        raise ValueError(
            "recipe has no numerical qualifier; explicitly set "
            "skip_numerical_validation=True to record a skipped result"
        )

    try:
        source_sha256 = _file_sha256(source_path)
        identity, root_provenance = _build_conversion_identity(
            source_sha256,
            recipe,
            options_snapshot,
            envelope_version=_ENVELOPE_VERSION,
            export_schema_version=_EXPORT_SCHEMA_VERSION,
            skip_numerical_validation=skip_numerical_validation,
            working_directory=Path.cwd(),
        )
    except Exception as error:
        _raise_stage_error("identity", source_path, Path(output or cache_dir or "."), error)

    if output is None:
        cache_root = Path(
            cache_dir
            if cache_dir is not None
            else os.environ.get("NVALCHEMI_MODELS_CACHE_DIR")
            or user_cache_path("nvalchemi_models", appauthor=False)
        ).expanduser()
        output = cache_root / "conversions" / "v1" / str(identity["sha256"]) / "model.safetensors"
    output_input = Path(output).expanduser()
    output_input.parent.mkdir(parents=True, exist_ok=True)
    destination = output_input.parent.resolve(strict=True) / output_input.name
    if destination.resolve() == source_path:
        raise ValueError("output must differ from the upstream source checkpoint")

    # Serialize writers while rechecking and publishing this destination.
    with FileLock(str(destination) + ".lock"):
        if _file_sha256(source_path) != source_sha256:
            raise ValueError("source checkpoint changed while waiting for the conversion lock")
        if not reconvert:
            reusable, reason = _cache_candidate(
                destination,
                identity,
                recipe,
                registration.model_class,
            )
            if reusable:
                return _ConversionOutcome(destination, "reused")
            _write_stderr(f"conversion cache rebuilt: {reason}\n")
        else:
            _write_stderr("conversion cache rebuilt: reconversion requested by caller\n")

        interpreter = _require_interpreter(upstream_python, recipe)

        try:
            staging = Path(
                tempfile.mkdtemp(prefix=f".{destination.name}.conversion-", dir=destination.parent)
            )
        except Exception as error:
            _raise_stage_error("publication", source_path, destination, error)

        try:
            try:
                export = _extract_export(
                    source_path,
                    staging,
                    interpreter,
                    recipe,
                    options_snapshot,
                    Path.cwd(),
                )
                if _file_sha256(source_path) != source_sha256:
                    raise ValueError("source checkpoint changed during extraction")
            except Exception as error:
                _raise_stage_error("extraction", source_path, destination, error, candidate=staging)

            try:
                result = recipe.map_export(export, _copy_json_object(options_snapshot))
                model, inventory, target_state = _mapped_model(result, recipe, registration)
            except Exception as error:
                _raise_stage_error("mapping", source_path, destination, error, candidate=staging)

            try:
                _validate_conversion_coverage(result, export.tensors, target_state)
                restore_canonical_state(
                    model,
                    result.state_dict,
                    inventory,
                    excluded_name_markers=registration.excluded_name_markers,
                )
            except Exception as error:
                _raise_stage_error("coverage", source_path, destination, error, candidate=staging)

            candidate = staging / destination.name
            provisional = _conversion_provenance(
                identity,
                root_provenance,
                recipe,
                source_path,
                source_sha256,
                interpreter,
                export,
                result,
                None,
                skip_numerical_validation,
            )
            try:
                save_model(model, candidate, provenance=provisional)
                candidate_envelope, candidate_tensors = read_native_checkpoint(
                    candidate, device="cpu"
                )
                qualified_payload_fingerprint = _payload_fingerprint(
                    candidate_envelope, candidate_tensors
                )
                load_model(candidate, device=recipe.construction_device)
            except Exception as error:
                _raise_stage_error("mapping", source_path, destination, error, candidate=candidate)

            try:
                qualification_dir = staging / "qualification"
                qualification_dir.mkdir()
                context = QualificationContext(
                    source=source_path,
                    source_sha256=source_sha256,
                    upstream_python=interpreter,
                    candidate_checkpoint=candidate,
                    work_dir=qualification_dir,
                )
                if skip_numerical_validation:
                    qualification = QualificationResult(
                        status="skipped",
                        routes=(),
                        metrics={},
                        tolerances=recipe.qualification.tolerances,
                        devices=recipe.qualification.devices,
                        reason="numerical validation explicitly skipped by caller",
                    )
                else:
                    qualifier = recipe.qualify
                    if qualifier is None:
                        raise ValueError("recipe has no numerical qualifier")
                    qualification = qualifier(
                        export,
                        context,
                        _copy_json_object(options_snapshot),
                    )
                _validate_qualification_result(
                    recipe.qualification,
                    qualification,
                    skip_numerical_validation=skip_numerical_validation,
                )
                candidate_envelope, candidate_tensors = read_native_checkpoint(
                    candidate, device="cpu"
                )
                if (
                    _payload_fingerprint(candidate_envelope, candidate_tensors)
                    != qualified_payload_fingerprint
                ):
                    raise ValueError("candidate payload changed during qualification")
                if _file_sha256(source_path) != source_sha256:
                    raise ValueError("source checkpoint changed during qualification")
            except Exception as error:
                _raise_stage_error(
                    "qualification", source_path, destination, error, candidate=candidate
                )

            final_provenance = _conversion_provenance(
                identity,
                root_provenance,
                recipe,
                source_path,
                source_sha256,
                interpreter,
                export,
                result,
                qualification,
                skip_numerical_validation,
                payload_fingerprint=qualified_payload_fingerprint,
            )
            try:
                save_model(model, candidate, provenance=final_provenance)
                envelope, tensors = read_native_checkpoint(candidate, device="cpu")
                _validate_published_candidate(envelope, identity, recipe)
                if _payload_fingerprint(envelope, tensors) != qualified_payload_fingerprint:
                    raise ValueError("final payload differs from the qualified candidate")
                load_model(candidate, device=recipe.construction_device)
                # The staged artifact is on the destination filesystem; this is the
                # transaction's only operation that changes the prior destination.
                os.replace(candidate, destination)
            except Exception as error:
                _raise_stage_error(
                    "publication", source_path, destination, error, candidate=candidate
                )
        except BaseException:
            _cleanup_staging(staging)
            raise
        else:
            _cleanup_staging(staging)
            if skip_numerical_validation:
                _write_stderr("conversion numerical qualification skipped by explicit request\n")
            return _ConversionOutcome(destination, "rebuilt")


def _validate_arguments(
    source: str | Path,
    output: str | Path | None,
    recipe: ConversionRecipe,
    upstream_python: str | Path | None,
    reconvert: bool,
    cache_dir: str | Path | None,
    skip_numerical_validation: bool,
) -> None:
    """Reject malformed public call arguments before starting any work."""
    if not isinstance(source, (str, Path)):
        raise TypeError("source must be a path string or pathlib.Path")
    for name, value in (
        ("output", output),
        ("upstream_python", upstream_python),
        ("cache_dir", cache_dir),
    ):
        if value is not None and not isinstance(value, (str, Path)):
            raise TypeError(f"{name} must be a path string, pathlib.Path or None")
    if not isinstance(recipe, ConversionRecipe):
        raise TypeError(
            "recipe must be a ConversionRecipe; a repository checkout builds the maintained "
            "recipes with tools.conversion.get_recipe"
        )
    if type(reconvert) is not bool:
        raise TypeError("reconvert must be a bool")
    if type(skip_numerical_validation) is not bool:
        raise TypeError("skip_numerical_validation must be a bool")


def _require_interpreter(value: str | Path | None, recipe: ConversionRecipe) -> Path:
    """Require an explicitly selected upstream environment only after a cache miss."""
    # Do not resolve symlinks: their spelling selects the virtual environment.
    interpreter = None if value is None else Path(value).expanduser().absolute()
    if interpreter is not None and interpreter.is_file() and os.access(interpreter, os.X_OK):
        return interpreter
    maintained_family = {
        f"nvalchemi_models.{family}.maintained": family
        for family in ("aimnet2", "mace", "sevennet", "uma")
    }.get(recipe.name)
    if maintained_family is None:
        guidance = "Follow the recipe author's instructions to prepare its upstream environment. "
    else:
        environment_path = f"tools/upstream_envs/{maintained_family}"
        guidance = (
            f"For a repository checkout, use {environment_path}/pyproject.toml and uv.lock, "
            f"then run 'uv sync --locked --project {environment_path} --python 3.12'. "
            "Release-matched environment files will be published at "
            f"{_UPSTREAM_PROJECT_URL}; use the matching release when available. "
        )
    raise ValueError(
        f"Conversion cache miss; upstream interpreter is unavailable: {value!r}. "
        "Supply upstream_python from an explicitly prepared upstream environment. "
        f"See the conversion guide. {guidance}Selected recipe: {recipe.name}."
    )


def _extract_export(
    source: Path,
    staging: Path,
    interpreter: Path,
    recipe: ConversionRecipe,
    options: Mapping[str, object],
    working_directory: Path,
) -> ExportBundle:
    """Run the isolated extractor and validate its common export hand-off.

    Parameters
    ----------
    source : pathlib.Path
        Verified source checkpoint.
    staging : pathlib.Path
        Destination-filesystem directory for this transaction's artifacts.
    interpreter : pathlib.Path
        Selected upstream interpreter, retaining any venv symlink spelling.
    recipe : ConversionRecipe
        Recipe whose explicit extractor owns the worker call.
    options : mapping of str to object
        Detached JSON options included in the extraction job.
    working_directory : pathlib.Path
        Caller directory used to resolve relative extractor files.

    Returns
    -------
    ExportBundle
        CPU tensors and strict JSON metadata after schema validation.
    """
    output_directory = staging / "export"
    output_directory.mkdir()
    entry = _resolve_extractor_entry(recipe.extractor, working_directory)
    job = {
        "source": str(source),
        "output_dir": str(output_directory.absolute()),
        "options": _copy_json_object(options),
        "export_schema_version": _EXPORT_SCHEMA_VERSION,
    }
    run_upstream(interpreter, entry=entry, job=job, work_dir=staging)

    metadata_path = output_directory / "metadata.json"
    tensors_path = output_directory / "state.safetensors"
    if not metadata_path.is_file() or not tensors_path.is_file():
        raise RuntimeError("extractor did not create metadata.json and state.safetensors")
    metadata = _read_export_metadata(metadata_path)
    metadata["upstream_environment"] = json.loads(
        (output_directory / "upstream_environment.json").read_text(encoding="utf-8")
    )
    tensors = load_file(tensors_path, device="cpu")
    return ExportBundle(tensors=tensors, metadata=metadata)


def _resolve_extractor_entry(entry: str, working_directory: Path) -> str:
    """Resolve a relative recipe file entry before isolated worker dispatch."""
    target, callable_name = entry.split(":", 1)
    if target.startswith("/") or "/" in target or "\\" in target or target.endswith(".py"):
        path = Path(target).expanduser()
        if not path.is_absolute():
            path = working_directory / path
        resolved = path.resolve(strict=True)
        if not resolved.is_file():
            raise ValueError(f"extractor entry is not a file: {resolved}")
        return f"{resolved}:{callable_name}"
    return entry


def _read_export_metadata(path: Path) -> dict[str, object]:
    """Read strict JSON metadata and check the common export envelope fields."""
    try:
        value = json.loads(
            path.read_text(encoding="utf-8"),
            object_pairs_hook=_unique_object,
            parse_constant=_reject_constant,
        )
    except (OSError, UnicodeError, json.JSONDecodeError, TypeError, ValueError) as error:
        raise ValueError(f"invalid export metadata at {path}: {error}") from error
    if not isinstance(value, dict):
        raise ValueError("export metadata must be a JSON object")
    if (
        type(value.get("schema_version")) is not int
        or value["schema_version"] != _EXPORT_SCHEMA_VERSION
    ):
        raise ValueError(f"unsupported export schema version: {value.get('schema_version')!r}")
    source_model_class = value.get("source_model_class")
    if "source_model_class" in value and (
        not isinstance(source_model_class, str) or not source_model_class.strip()
    ):
        raise ValueError("source_model_class must be a nonempty string when supplied")
    return value


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """Build one JSON object while rejecting duplicate keys."""
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON object key: {key!r}")
        result[key] = value
    return result


def _reject_constant(value: str) -> None:
    """Reject non-finite JSON constants from an extractor metadata file."""
    raise ValueError(f"non-finite JSON number is not allowed: {value}")


def _mapped_model(
    result: ConversionResult,
    recipe: ConversionRecipe,
    registration: Any,
) -> tuple[torch.nn.Module, dict[str, dict[str, object]], dict[str, torch.Tensor]]:
    """Build the declared model type and obtain its canonical structural inventory.

    Parameters
    ----------
    result : ConversionResult
        Typed construction and explicitly produced mapped state.
    recipe : ConversionRecipe
        Fixed target model type, construction version and structural device.
    registration : model-type registration
        Exact registry record resolved for the recipe model type.

    Returns
    -------
    tuple
        ``(model, inventory, target_state)`` where ``model`` is constructed from
        the registered schema on the recipe's construction device, ``inventory``
        is its canonical tensor metadata with the mapper's parameter trainability
        copied into parameter entries, and ``target_state`` contains the matching
        canonical tensors used by the independent coverage validator. The model's
        live trainability flags are not changed here.

    Raises
    ------
    TypeError
        If the result, construction schema or parameter-trainability values are
        invalid for the registered model type.
    ValueError
        If the result targets another model type/version, its construction differs
        from the model's exported construction, or the trainability keys do not
        exactly match canonical parameter names.
    """
    if not isinstance(result, ConversionResult):
        raise TypeError("map_export must return a ConversionResult")
    if result.model_type != recipe.model_type:
        raise ValueError(
            f"mapped model_type {result.model_type!r} does not match recipe {recipe.model_type!r}"
        )
    if result.construction_version != recipe.construction_version:
        raise ValueError("mapped construction version does not match the fixed recipe")
    if type(result.construction) is not registration.construction_type:
        raise TypeError("mapped construction has the wrong registered model schema")
    construction = registration.construction_type.model_validate(
        result.construction.model_dump(mode="python")
    )
    model = registration.model_class.from_construction(
        construction,
        device=recipe.construction_device,
        validate_inputs=False,
    )
    exported_construction = model.export_construction()
    if type(exported_construction) is not registration.construction_type:
        raise TypeError("from_construction model exported the wrong construction schema")
    if exported_construction != construction:
        raise ValueError("mapped construction is inconsistent with the constructed model")
    inventory = canonical_model_inventory(
        model,
        excluded_name_markers=registration.excluded_name_markers,
    )
    parameter_names = {name for name, entry in inventory.items() if entry["kind"] == "parameter"}
    trainability_names = set(result.parameter_trainability)
    missing_trainability = sorted(parameter_names - trainability_names)
    unexpected_trainability = sorted(trainability_names - parameter_names)
    if missing_trainability or unexpected_trainability:
        raise ValueError(
            "parameter_trainability mismatch: "
            f"missing={missing_trainability}, unexpected={unexpected_trainability}"
        )
    inventory = {name: dict(entry) for name, entry in inventory.items()}
    for name in parameter_names:
        trainable = result.parameter_trainability[name]
        if type(trainable) is not bool:
            raise TypeError(f"parameter_trainability[{name!r}] must be a bool")
        inventory[name]["requires_grad"] = trainable
    state = model.state_dict(keep_vars=True)
    target_state = {name: state[name] for name in inventory}
    return model, inventory, target_state


def _cache_candidate(
    destination: Path,
    identity: dict[str, object],
    recipe: ConversionRecipe,
    expected_model_type: type[torch.nn.Module],
) -> tuple[bool, str]:
    """Check identity and restore structure before accepting an existing cache.

    Parameters
    ----------
    destination : pathlib.Path
        Candidate native checkpoint.
    identity : dict of str to object
        Fresh identity computed from this source and recipe.
    recipe : ConversionRecipe
        Fixed model type, construction and numerical policy.
    expected_model_type : type of torch.nn.Module
        Concrete model class associated with the registered target identifier.

    Returns
    -------
    tuple of bool and str
        ``(reusable, reason)``. A false result explains why the cache must be
        rebuilt; a true result means identity, qualification record, registered
        model type and native structural validation all matched.

    Notes
    -----
    A compatible entry avoids upstream extraction and numerical parity. The
    cached qualification is decoded into the public result record and passed
    through the same policy validator used for a fresh qualifier result. Any
    malformed or stale cache is treated as a miss rather than as a conversion
    failure.
    """
    if not destination.is_file():
        return False, f"no existing native checkpoint at {destination}"
    try:
        envelope, tensors = read_native_checkpoint(destination, device="cpu")
        if envelope.model_type != recipe.model_type:
            return False, (
                f"cached model_type {envelope.model_type!r} does not match {recipe.model_type!r}"
            )
        if envelope.construction_version != recipe.construction_version:
            return False, "cached construction version changed"
        cached_identity = envelope.provenance.get("conversion", {}).get("identity")
        if cached_identity != identity:
            return False, "cached conversion identity is missing or changed"
        conversion = envelope.provenance["conversion"]
        cached_fingerprint = conversion.get("qualified_payload_fingerprint")
        if not _is_valid_payload_fingerprint(cached_fingerprint):
            return False, "cached qualified payload fingerprint is missing or unsupported"
        if cached_fingerprint != _payload_fingerprint(envelope, tensors):
            return False, "cached qualified payload fingerprint changed"
        qualification = conversion.get("qualification")
        policy = conversion.get("qualification_policy")
        expected_skip = identity["components"]["skip_numerical_validation"]
        if not isinstance(qualification, dict) or qualification.get("status") not in {
            "passed",
            "skipped",
        }:
            return False, "cached checkpoint has no successful qualification outcome"
        expected_policy = {
            "routes": list(recipe.qualification.routes),
            "comparator_revision": recipe.qualification.comparator_revision,
            "tolerances": dict(recipe.qualification.tolerances),
            "devices": dict(recipe.qualification.devices),
            "skipped_by_caller": expected_skip,
        }
        if policy != expected_policy:
            return False, "cached qualification policy is incomplete or changed"
        cached_result = QualificationResult(
            status=qualification["status"],
            routes=qualification["routes"],
            metrics=qualification["metrics"],
            tolerances=qualification["tolerances"],
            devices=qualification["devices"],
            reason=qualification["reason"],
        )
        _validate_qualification_result(
            recipe.qualification,
            cached_result,
            skip_numerical_validation=expected_skip,
        )
        model = load_model(destination, device=recipe.construction_device)
        if type(model) is not expected_model_type:
            return False, "cached model_type resolved to an unexpected model class"
    except Exception as error:
        return False, f"cached native checkpoint failed structural validation: {error}"
    return True, "matching conversion identity, qualified payload and canonical structure"


def _conversion_provenance(
    identity: dict[str, object],
    root_provenance: dict[str, object],
    recipe: ConversionRecipe,
    source: Path,
    source_sha256: str,
    interpreter: Path,
    export: ExportBundle,
    result: ConversionResult,
    qualification: QualificationResult | None,
    skipped: bool,
    *,
    payload_fingerprint: Mapping[str, object] | None = None,
) -> dict[str, object]:
    """Create JSON provenance for the source, mapping and qualification outcome.

    Parameters
    ----------
    identity : dict of str to object
        Relocatable identity used by the cache transaction.
    root_provenance : dict of str to object
        Resolved implementation roots kept outside content identity.
    recipe : ConversionRecipe
        Fixed recipe and comparison policy.
    source : pathlib.Path
        Resolved source checkpoint path.
    source_sha256 : str
        Verified source content digest.
    interpreter : pathlib.Path
        Selected upstream interpreter path spelling.
    export : ExportBundle
        Extractor output used by the mapper and qualifier.
    result : ConversionResult
        Target construction and two-sided mapping report.
    qualification : QualificationResult or None
        Final result or ``None`` while preparing the candidate for qualification.
    skipped : bool
        Whether the caller explicitly selected numerical validation skip.
    payload_fingerprint : mapping of str to object or None, optional
        Fingerprint of the validated candidate's saved model payload.

    Returns
    -------
    dict of str to object
        Finite JSON-compatible provenance for the native checkpoint writer.
    """
    coverage = result.coverage
    qualification_data: dict[str, object]
    if qualification is None:
        qualification_data = {"status": "pending"}
    else:
        qualification_data = {
            "status": qualification.status,
            "routes": list(qualification.routes),
            "metrics": dict(qualification.metrics),
            "tolerances": dict(qualification.tolerances),
            "devices": dict(qualification.devices),
            "reason": qualification.reason,
        }
    conversion_provenance: dict[str, object] = {
        "identity": identity,
        "recipe": {
            "name": recipe.name,
            "revision": recipe.revision,
            "model_type": recipe.model_type,
            "construction_version": recipe.construction_version,
            "construction_device": recipe.construction_device,
        },
        "source": {"path": str(source), "sha256": source_sha256},
        "upstream_python": str(interpreter),
        "export": {
            "schema_version": export.metadata["schema_version"],
            **(
                {"source_model_class": export.metadata["source_model_class"]}
                if "source_model_class" in export.metadata
                else {}
            ),
            "metadata": _copy_json_object(export.metadata),
        },
        "coverage": {
            "consumed_source": sorted(coverage.consumed_source),
            "dropped_source": dict(coverage.dropped_source),
            "mapped_target": sorted(coverage.mapped_target),
            "reconstructed_target": dict(coverage.reconstructed_target),
        },
        "qualification_policy": {
            "routes": list(recipe.qualification.routes),
            "comparator_revision": recipe.qualification.comparator_revision,
            "tolerances": dict(recipe.qualification.tolerances),
            "devices": dict(recipe.qualification.devices),
            "skipped_by_caller": skipped,
        },
        "qualification": qualification_data,
        "producer": {"python": sys.version.split()[0], "torch": str(torch.__version__)},
    }
    if payload_fingerprint is not None:
        conversion_provenance["qualified_payload_fingerprint"] = dict(payload_fingerprint)
    return {
        "conversion": conversion_provenance,
        "implementation_roots": root_provenance["implementation_roots"],
    }


def _validate_published_candidate(
    envelope: NativeEnvelope,
    identity: dict[str, object],
    recipe: ConversionRecipe,
) -> None:
    """Check that a staged header records this conversion's successful outcome.

    Parameters
    ----------
    envelope : NativeEnvelope
        Parsed metadata from the staged candidate after its tensor payload has
        passed the shared native checkpoint reader.
    identity : dict of str to object
        Fresh source and recipe identity expected in conversion provenance.
    recipe : ConversionRecipe
        Fixed model type and construction version expected in the envelope.

    Raises
    ------
    ValueError
        If the envelope, target identity or qualification outcome is inconsistent
        with this transaction.
    """
    if envelope.envelope_version != _ENVELOPE_VERSION:
        raise ValueError("staged checkpoint has an unexpected native envelope version")
    if envelope.model_type != recipe.model_type:
        raise ValueError("staged checkpoint model_type does not match the recipe")
    if envelope.construction_version != recipe.construction_version:
        raise ValueError("staged checkpoint construction version does not match the recipe")
    conversion = envelope.provenance.get("conversion")
    if not isinstance(conversion, dict) or conversion.get("identity") != identity:
        raise ValueError("staged checkpoint does not contain the verified conversion identity")
    qualification = conversion.get("qualification")
    if not isinstance(qualification, dict) or qualification.get("status") not in {
        "passed",
        "skipped",
    }:
        raise ValueError("staged checkpoint does not contain a successful qualification outcome")


def _raise_stage_error(
    stage: str,
    source: Path,
    destination: Path,
    error: Exception,
    *,
    candidate: Path | None = None,
) -> None:
    """Raise a stage-labelled error while retaining the original exception.

    Parameters
    ----------
    stage : str
        Failed conversion phase, such as extraction or qualification.
    source : pathlib.Path
        Resolved source checkpoint path included in the diagnostic.
    destination : pathlib.Path
        Intended published checkpoint path.
    error : Exception
        Original stage exception to preserve as ``__cause__``.
    candidate : pathlib.Path or None, optional
        Staged candidate path to include when the phase had created one.

    Raises
    ------
    RuntimeError
        Always, with stage context and the bounded worker stderr tail when the
        original failure is a non-zero worker exit.
    """
    detail = str(error)
    if isinstance(error, subprocess.CalledProcessError) and isinstance(error.stderr, str):
        detail = f"{detail}\nworker stderr tail:\n{error.stderr.rstrip()}"
    location = f"candidate {candidate}" if candidate is not None else f"output {destination}"
    raise RuntimeError(
        f"conversion {stage} failed for source {source}; {location}: {detail}"
    ) from error


def _cleanup_staging(path: Path) -> None:
    """Best-effort remove staging files and report any path left behind.

    Parameters
    ----------
    path : pathlib.Path
        Transaction directory on the destination filesystem.

    Notes
    -----
    Cleanup errors are reported but never replace a conversion failure or undo a
    completed atomic replacement.
    """
    try:
        shutil.rmtree(path)
    except FileNotFoundError:
        return
    except Exception as error:
        message = f"could not remove conversion staging directory {path}: {error}"
        _write_stderr(message + "\n")


def _write_stderr(message: str) -> None:
    """Write progress and cleanup diagnostics without affecting the transaction."""
    try:
        sys.stderr.write(message)
        sys.stderr.flush()
    except (OSError, ValueError):
        pass
