# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Seed isolation, family metadata, and strict numerical reference files."""

from __future__ import annotations

import importlib.metadata
import json
import math
import shutil
import subprocess
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import torch

from nvalchemi_models.models._checkpoint import canonical_model_inventory
from nvalchemi_models.registry import _model_type_registration_for_model
from tests._support.family import FamilyCase

SEED = 0
PROFILE = "tiny-family-lifecycle-v1"
_HASH_LENGTH = 64  # Provenance source/artifact identity only; model values are never hashed.
_OUTPUT_DTYPES = {
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
    "float32": torch.float32,
    "float64": torch.float64,
}
_TENSOR_DTYPES = {
    **_OUTPUT_DTYPES,
    "bool": torch.bool,
    "int8": torch.int8,
    "int16": torch.int16,
    "int32": torch.int32,
    "int64": torch.int64,
    "uint8": torch.uint8,
}


class ReferenceFormatError(ValueError):
    """A reference document violates the JSON contract."""


class ReferenceMismatch(AssertionError):
    """The live family model or input differs from its frozen reference."""


def seeded_model(
    case: FamilyCase,
    device: torch.device | str,
    *,
    seed: int = SEED,
    validate_inputs: bool = False,
) -> Any:
    """Construct a family's existing tiny profile without leaking RNG changes.

    CPU state and only the selected CUDA device are forked. In particular this
    does not call ``torch.manual_seed``, which would seed every CUDA generator.
    The fork restores state on both successful construction and exceptions.
    """
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError("seed must be an integer")
    target = torch.device(device)
    cuda_devices: list[int] = []
    if target.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("cannot construct a CUDA family model without CUDA")
        selected = torch.cuda.current_device() if target.index is None else target.index
        cuda_devices.append(selected)
        target = torch.device("cuda", selected)
    elif target.type != "cpu":
        raise ValueError("seeded family construction supports only explicit CPU or CUDA devices")

    with torch.random.fork_rng(devices=cuda_devices):
        torch.random.default_generator.manual_seed(seed)
        if cuda_devices:
            torch.cuda.default_generators[cuda_devices[0]].manual_seed(seed)
        model = case.make_model(target, validate_inputs)
        model.eval()
        return model


def _json_value(value: Any) -> Any:
    """Convert immutable public configuration values to deterministic JSON data."""
    if hasattr(value, "model_dump"):
        return _json_value(value.model_dump(mode="json"))
    if isinstance(value, Mapping):
        return {str(key): _json_value(item) for key, item in sorted(value.items())}
    if isinstance(value, (tuple, list)):
        return [_json_value(item) for item in value]
    if isinstance(value, torch.dtype):
        return str(value).removeprefix("torch.")
    if isinstance(value, (str, int, bool)) or value is None:
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ReferenceFormatError("configuration contains a non-finite float")
        return value
    raise TypeError(f"configuration value {type(value).__name__} is not JSON serializable")


def normalized_config(model: Any) -> dict[str, Any]:
    """Return the deterministic public configuration stored with a reference."""
    if not hasattr(model, "config"):
        raise TypeError("family model does not expose its public config")
    result = _json_value(model.config)
    if not isinstance(result, dict):
        raise TypeError("family model config must normalize to a JSON object")
    return result


def _family_native_state(model: Any) -> Mapping[str, torch.Tensor]:
    """Select directly saved state using the registered family's private filter."""
    try:
        _family_id, registration = _model_type_registration_for_model(model)
    except ValueError as error:
        raise TypeError(
            f"unsupported native family model class: {type(model).__qualname__}"
        ) from error
    inventory = canonical_model_inventory(
        model, excluded_name_markers=registration.excluded_name_markers
    )
    state = model.state_dict()
    return {name: state[name] for name in inventory}


def _native_state_inventory(model: Any) -> dict[str, dict[str, Any]]:
    """Describe sorted public checkpoint entries without hashing tensor values."""
    entries: dict[str, dict[str, Any]] = {}
    for name, value in sorted(_family_native_state(model).items()):
        tensor = value.detach().cpu().contiguous()
        entries[name] = {
            "shape": list(tensor.shape),
            "dtype": str(tensor.dtype).removeprefix("torch."),
        }
    return entries


def family_metadata(
    model: Any,
    *,
    seed: int = SEED,
    tolerances: Mapping[str, Mapping[str, float]] | None = None,
) -> dict[str, Any]:
    """Return the profile, normalized config, and public state inventory."""
    config = normalized_config(model)
    metadata = {
        "profile": PROFILE,
        "seed": seed,
        "config": config,
        "state_entries": _native_state_inventory(model),
    }
    if tolerances is not None:
        metadata["tolerances"] = _json_value(tolerances)
    return metadata


def _tensor_payload(value: torch.Tensor) -> dict[str, Any]:
    """Encode a finite real strided tensor with exact dtype and shape metadata."""
    if value.layout != torch.strided or value.is_complex():
        raise ReferenceFormatError("reference tensors must use real strided values")
    cpu_value = value.detach().cpu().contiguous()
    if cpu_value.is_floating_point() and not bool(torch.isfinite(cpu_value).all()):
        raise ReferenceFormatError("reference tensors must contain only finite values")
    return {
        "dtype": str(cpu_value.dtype).removeprefix("torch."),
        "shape": list(cpu_value.shape),
        "values": cpu_value.tolist(),
    }


def _input_value_payload(value: Any) -> dict[str, Any]:
    """Encode one supported tensor or scalar input while preserving its type."""
    if isinstance(value, torch.Tensor):
        return {"kind": "tensor", **_tensor_payload(value)}
    if isinstance(value, bool):
        return {"kind": "scalar", "type": "bool", "value": value}
    if isinstance(value, int):
        return {"kind": "scalar", "type": "int", "value": value}
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ReferenceFormatError("reference inputs must contain only finite values")
        return {"kind": "scalar", "type": "float", "value": value}
    if isinstance(value, str):
        return {"kind": "scalar", "type": "str", "value": value}
    if value is None:
        return {"kind": "scalar", "type": "none", "value": None}
    raise ReferenceFormatError(f"unsupported input value type: {type(value).__name__}")


def canonical_input_payload(batch: Mapping[str, Any]) -> dict[str, Any]:
    """Encode every public input key, presence, shape, dtype, and value."""
    if any(not isinstance(name, str) or not name for name in batch):
        raise ReferenceFormatError("input names must be non-empty strings")
    return {name: _input_value_payload(batch[name]) for name in sorted(batch)}


def assert_input_matches(
    case_id: str,
    case: Mapping[str, Any],
    batch: Mapping[str, Any],
) -> None:
    """Require all current public input names, types, shapes, and values to match."""
    actual_payload = canonical_input_payload(batch)
    if actual_payload != case["input"]:
        raise ReferenceMismatch(f"{case_id}: canonical input contents differ from reference")


def output_payload(outputs: Mapping[str, torch.Tensor]) -> dict[str, Any]:
    """Encode named numerical outputs with exact dtype and shape metadata."""
    if not outputs or any(not isinstance(name, str) or not name for name in outputs):
        raise ReferenceFormatError("output names must be non-empty strings")
    return {name: _tensor_payload(outputs[name]) for name in sorted(outputs)}


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """Build a JSON object while rejecting repeated property names."""
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ReferenceFormatError(f"duplicate JSON key {key!r}")
        result[key] = value
    return result


def _reject_nonstandard_constant(value: str) -> None:
    """Reject JSON parser extensions such as NaN and Infinity."""
    raise ReferenceFormatError(f"non-finite JSON constant {value!r} is not allowed")


def _require_keys(value: Mapping[str, Any], required: set[str], where: str) -> None:
    """Require an exact object-key set and include its schema location on error."""
    missing = sorted(required - set(value))
    unknown = sorted(set(value) - required)
    if missing or unknown:
        raise ReferenceFormatError(f"{where}: missing keys={missing}, unknown keys={unknown}")


def _is_hash(value: Any) -> bool:
    """Return whether a value is a lowercase hexadecimal digest of expected length."""
    return (
        isinstance(value, str)
        and len(value) == _HASH_LENGTH
        and all(character in "0123456789abcdef" for character in value)
    )


def _flat_values(values: Any) -> list[Any]:
    """Flatten nested JSON lists into row-major scalar order."""
    if isinstance(values, list):
        return [item for child in values for item in _flat_values(child)]
    return [values]


def _check_shape(values: Any, shape: list[int], where: str) -> None:
    """Validate declared dimensions against both flat count and nested list layout."""
    if any(isinstance(size, bool) or not isinstance(size, int) or size < 0 for size in shape):
        raise ReferenceFormatError(f"{where}: shape must contain non-negative integers")
    if math.prod(shape) != len(_flat_values(values)):
        raise ReferenceFormatError(f"{where}: values do not match declared shape {shape}")

    def check_nested(value: Any, dimensions: list[int]) -> None:
        """Check each nested list level against its corresponding dimension."""
        if not dimensions:
            if isinstance(value, list):
                raise ReferenceFormatError(f"{where}: scalar values must not be a list")
            return
        if not isinstance(value, list) or len(value) != dimensions[0]:
            raise ReferenceFormatError(
                f"{where}: nested values do not match declared shape {shape}"
            )
        for child in value:
            check_nested(child, dimensions[1:])

    check_nested(values, shape)


def _validate_encoded_tensor(value: Any, where: str, *, output: bool) -> None:
    """Validate an encoded tensor's schema, values, and representability.

    Parameters
    ----------
    value : Any
        JSON value expected to contain dtype, shape, and nested tensor values.
    where : str
        Record path included in format errors.
    output : bool
        Select the permitted input or output dtype table.

    Raises
    ------
    ReferenceFormatError
        If metadata is malformed, values have the wrong scalar type, numbers
        are nonfinite, or values cannot be represented by the declared dtype.
    """
    if not isinstance(value, dict):
        raise ReferenceFormatError(f"{where}: tensor value must be an object")
    _require_keys(value, {"dtype", "shape", "values"}, where)
    dtype_map = _OUTPUT_DTYPES if output else _TENSOR_DTYPES
    if not isinstance(value["dtype"], str) or value["dtype"] not in dtype_map:
        raise ReferenceFormatError(f"{where}: unsupported dtype {value['dtype']!r}")
    if not isinstance(value["shape"], list):
        raise ReferenceFormatError(f"{where}: shape must be a list")
    _check_shape(value["values"], value["shape"], where)
    flat = _flat_values(value["values"])
    dtype = dtype_map[value["dtype"]]
    for item in flat:
        if dtype is torch.bool:
            if not isinstance(item, bool):
                raise ReferenceFormatError(f"{where}: boolean dtype requires boolean values")
            continue
        if isinstance(item, bool) or not isinstance(item, (int, float)):
            raise ReferenceFormatError(f"{where}: values must be numeric")
        if dtype in {
            torch.int8,
            torch.int16,
            torch.int32,
            torch.int64,
            torch.uint8,
        } and not isinstance(item, int):
            raise ReferenceFormatError(f"{where}: integer dtype requires integer values")
        if isinstance(item, float) and not math.isfinite(item):
            raise ReferenceFormatError(f"{where}: values must be finite")
    try:
        converted = torch.tensor(value["values"], dtype=dtype).reshape(value["shape"])
    except (RuntimeError, TypeError, ValueError) as exc:
        raise ReferenceFormatError(
            f"{where}: values cannot be represented with its dtype/shape"
        ) from exc
    if converted.is_floating_point() and not bool(torch.isfinite(converted).all()):
        raise ReferenceFormatError(f"{where}: values are non-finite after dtype conversion")


def _validate_provenance(provenance: Any, where: str) -> None:
    """Validate a complete source and environment record without inherited fields."""
    if not isinstance(provenance, dict):
        raise ReferenceFormatError(f"{where} must be an object")
    provenance_keys = {
        "head",
        "dirty_diff_sha256",
        "generation_command",
        "versions",
        "device",
        "gpu",
        "capability",
        "driver",
    }
    _require_keys(provenance, provenance_keys, where)
    for key in ("head", "generation_command", "device", "gpu", "driver"):
        if not isinstance(provenance[key], str) or not provenance[key]:
            raise ReferenceFormatError(f"{where}.{key} must be a non-empty string")
    if not _is_hash(provenance["dirty_diff_sha256"]):
        raise ReferenceFormatError(f"{where}.dirty_diff_sha256 must be lowercase SHA-256")
    version_keys = {
        "python",
        "nvalchemi_models",
        "torch",
        "cuda_runtime",
        "numpy",
        "cuequivariance",
        "cuequivariance_torch",
        "warp_lang",
        "nvalchemi_toolkit_ops",
    }
    versions = provenance["versions"]
    if not isinstance(versions, dict):
        raise ReferenceFormatError(f"{where}.versions must be an object")
    _require_keys(versions, version_keys, f"{where}.versions")
    for key, value in versions.items():
        if not isinstance(value, str) or not value:
            raise ReferenceFormatError(f"{where}.versions.{key} must be a non-empty string")
    capability = provenance["capability"]
    if (
        not isinstance(capability, list)
        or len(capability) != 2
        or any(
            isinstance(value, bool) or not isinstance(value, int) or value < 0
            for value in capability
        )
    ):
        raise ReferenceFormatError(f"{where}.capability must contain two non-negative integers")


def validate_document(
    document: Any,
    *,
    expected_case_ids: Sequence[str] | None = None,
    expected_families: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Validate family references and complete optional expectation provenance.

    An expectation inherits document provenance when its own record is absent.
    A present record replaces that provenance completely; partial records reject.
    """
    if not isinstance(document, dict):
        raise ReferenceFormatError("reference document must be a JSON object")
    _assert_finite_json(document, "document")
    _require_keys(
        document,
        {"provenance", "families", "expectations", "cases"},
        "document",
    )
    _validate_provenance(document["provenance"], "provenance")
    families = document["families"]
    expectations = document["expectations"]
    cases = document["cases"]
    if not isinstance(families, dict) or not families:
        raise ReferenceFormatError("families must be a non-empty object")
    if not isinstance(expectations, dict) or not expectations:
        raise ReferenceFormatError("expectations must be a non-empty object")
    if not isinstance(cases, dict) or not cases:
        raise ReferenceFormatError("cases must be a non-empty object")
    if expected_families is not None:
        actual_families = set(families)
        expected = set(expected_families)
        if actual_families != expected:
            raise ReferenceFormatError(
                f"family IDs differ: missing={sorted(expected - actual_families)}, "
                f"unknown={sorted(actual_families - expected)}"
            )

    for family_name, metadata in families.items():
        if not isinstance(family_name, str) or not family_name or not isinstance(metadata, dict):
            raise ReferenceFormatError("family names and metadata must be non-empty objects")
        where = f"family {family_name}"
        _require_keys(
            metadata,
            {"profile", "seed", "config", "state_entries", "tolerances"},
            where,
        )
        if metadata["profile"] != PROFILE:
            raise ReferenceFormatError(f"{where}: unsupported profile {metadata['profile']!r}")
        if isinstance(metadata["seed"], bool) or not isinstance(metadata["seed"], int):
            raise ReferenceFormatError(f"{where}: seed must be an integer")
        if metadata["seed"] != SEED:
            raise ReferenceFormatError(f"{where}: unsupported seed {metadata['seed']!r}")
        if not isinstance(metadata["config"], dict):
            raise ReferenceFormatError(f"{where}: normalized config must be an object")
        entries = metadata["state_entries"]
        if not isinstance(entries, dict) or not entries:
            raise ReferenceFormatError(f"{where}: state_entries must be a non-empty object")
        for parameter_name, entry in entries.items():
            entry_where = f"{where}.state_entries.{parameter_name}"
            if (
                not isinstance(parameter_name, str)
                or not parameter_name
                or not isinstance(entry, dict)
            ):
                raise ReferenceFormatError(f"{entry_where}: entry must be a named object")
            _require_keys(entry, {"shape", "dtype"}, entry_where)
            if not isinstance(entry["shape"], list) or any(
                isinstance(size, bool) or not isinstance(size, int) or size < 0
                for size in entry["shape"]
            ):
                raise ReferenceFormatError(
                    f"{entry_where}: shape must contain non-negative integers"
                )
            if not isinstance(entry["dtype"], str) or entry["dtype"] not in _TENSOR_DTYPES:
                raise ReferenceFormatError(f"{entry_where}: unsupported dtype {entry['dtype']!r}")
        tolerances = metadata["tolerances"]
        if not isinstance(tolerances, dict) or not tolerances:
            raise ReferenceFormatError(f"{where}: tolerances must be a non-empty object")
        for output_name, tolerance in tolerances.items():
            tolerance_where = f"{where}.tolerances.{output_name}"
            if (
                not isinstance(output_name, str)
                or not output_name
                or not isinstance(tolerance, dict)
            ):
                raise ReferenceFormatError(f"{tolerance_where}: tolerance must be a named object")
            _require_keys(tolerance, {"atol", "rtol"}, tolerance_where)
            for tolerance_name, amount in tolerance.items():
                if (
                    isinstance(amount, bool)
                    or not isinstance(amount, (int, float))
                    or not math.isfinite(amount)
                    or amount < 0
                ):
                    raise ReferenceFormatError(
                        f"{tolerance_where}.{tolerance_name} must be finite and non-negative"
                    )

    for expectation_id, expectation in expectations.items():
        where = f"expectations.{expectation_id}"
        if not isinstance(expectation_id, str) or not expectation_id:
            raise ReferenceFormatError("expectation IDs must be non-empty strings")
        if not isinstance(expectation, dict):
            raise ReferenceFormatError(f"{where}: expectation must be an object")
        expectation_keys = {"family", "scenario", "outputs"}
        if "provenance" in expectation:
            expectation_keys.add("provenance")
            _validate_provenance(expectation["provenance"], f"{where}.provenance")
        _require_keys(expectation, expectation_keys, where)
        family = expectation["family"]
        scenario = expectation["scenario"]
        if not isinstance(family, str) or family not in families:
            raise ReferenceFormatError(f"{where}: unknown family {family!r}")
        if not isinstance(scenario, str) or not scenario or "/" in scenario:
            raise ReferenceFormatError(f"{where}: scenario must be a non-empty ID segment")
        if expectation_id != f"{family}/{scenario}":
            raise ReferenceFormatError(
                f"{where}: expectation ID must equal family/scenario {family}/{scenario}"
            )
        outputs = expectation["outputs"]
        if not isinstance(outputs, dict) or not outputs:
            raise ReferenceFormatError(f"{where}: outputs must be a non-empty object")
        family_tolerances = families[family]["tolerances"]
        if set(outputs) != set(family_tolerances):
            raise ReferenceFormatError(
                f"{where}: output names differ from family tolerances; "
                f"outputs={sorted(outputs)}, tolerances={sorted(family_tolerances)}"
            )
        for output_name, encoded in outputs.items():
            if not isinstance(output_name, str) or not output_name:
                raise ReferenceFormatError(f"{where}: output names must be non-empty strings")
            _validate_encoded_tensor(encoded, f"{where}.outputs.{output_name}", output=True)

    referenced_expectations: set[str] = set()
    for case_id, case in cases.items():
        if not isinstance(case_id, str) or not case_id:
            raise ReferenceFormatError("case IDs must be non-empty strings")
        parts = case_id.split("/")
        if len(parts) not in {3, 4} or any(not part for part in parts):
            raise ReferenceFormatError(
                f"{case_id}: case ID must be family/geometry_input_mode/scenario[/variant]"
            )
        family_id, geometry_mode_id, scenario_id = parts[:3]
        variant_id = parts[3] if len(parts) == 4 else None
        if family_id not in families:
            raise ReferenceFormatError(f"{case_id}: unknown family {family_id!r}")
        if not isinstance(case, dict):
            raise ReferenceFormatError(f"{case_id}: case must be an object")
        case_keys = {"expectation_id", "geometry_input_mode", "input"}
        if variant_id is not None:
            case_keys.add("variant")
        _require_keys(case, case_keys, f"case {case_id}")
        if case["geometry_input_mode"] != geometry_mode_id:
            raise ReferenceFormatError(f"{case_id}: geometry input mode disagrees with case ID")
        if variant_id is not None and case["variant"] != variant_id:
            raise ReferenceFormatError(f"{case_id}: variant disagrees with case ID")
        expectation_id = case["expectation_id"]
        if not isinstance(expectation_id, str) or not expectation_id:
            raise ReferenceFormatError(f"{case_id}: expectation_id must be non-empty")
        if expectation_id not in expectations:
            raise ReferenceFormatError(f"{case_id}: unknown expectation ID {expectation_id!r}")
        expectation = expectations[expectation_id]
        if expectation["family"] != family_id or expectation["scenario"] != scenario_id:
            raise ReferenceFormatError(
                f"{case_id}: expectation {expectation_id!r} belongs to "
                f"{expectation['family']}/{expectation['scenario']}, not {family_id}/{scenario_id}"
            )
        referenced_expectations.add(expectation_id)
        if not isinstance(case["input"], dict):
            raise ReferenceFormatError(f"{case_id}: input must be an object")
        for input_name, encoded in case["input"].items():
            input_where = f"{case_id}.input.{input_name}"
            if not isinstance(input_name, str) or not input_name:
                raise ReferenceFormatError(f"{case_id}: input names must be non-empty strings")
            if not isinstance(encoded, dict):
                raise ReferenceFormatError(f"{input_where}: encoded value must be an object")
            kind = encoded.get("kind")
            if kind == "tensor":
                _require_keys(encoded, {"kind", "dtype", "shape", "values"}, input_where)
                _validate_encoded_tensor(
                    {key: encoded[key] for key in encoded if key != "kind"},
                    input_where,
                    output=False,
                )
            elif kind == "scalar":
                _require_keys(encoded, {"kind", "type", "value"}, input_where)
                scalar_type = encoded["type"]
                scalar = encoded["value"]
                if scalar_type == "bool":
                    valid = isinstance(scalar, bool)
                elif scalar_type == "int":
                    valid = isinstance(scalar, int) and not isinstance(scalar, bool)
                elif scalar_type == "float":
                    valid = isinstance(scalar, (int, float)) and not isinstance(scalar, bool)
                    valid = valid and math.isfinite(scalar)
                elif scalar_type == "str":
                    valid = isinstance(scalar, str)
                elif scalar_type == "none":
                    valid = scalar is None
                else:
                    valid = False
                if not valid:
                    raise ReferenceFormatError(f"{input_where}: value does not match scalar type")
            else:
                raise ReferenceFormatError(f"{input_where}: kind must be 'tensor' or 'scalar'")

    unreferenced = set(expectations) - referenced_expectations
    if unreferenced:
        raise ReferenceFormatError(f"unreferenced expectations: {sorted(unreferenced)}")
    if expected_case_ids is not None:
        expected = set(expected_case_ids)
        if len(expected) != len(expected_case_ids):
            raise ValueError("expected_case_ids must be unique")
        actual = set(cases)
        if actual != expected:
            raise ReferenceFormatError(
                f"case IDs differ: missing={sorted(expected - actual)}, unknown={sorted(actual - expected)}"
            )
    return document


def _assert_finite_json(value: Any, where: str) -> None:
    """Reject nonfinite JSON numbers recursively with a path to the value."""
    if isinstance(value, float) and not math.isfinite(value):
        raise ReferenceFormatError(f"{where}: JSON numbers must be finite")
    if isinstance(value, dict):
        for key, item in value.items():
            _assert_finite_json(item, f"{where}.{key}")
    elif isinstance(value, list):
        for index, item in enumerate(value):
            _assert_finite_json(item, f"{where}[{index}]")


def load_document(
    path: str | Path,
    *,
    expected_case_ids: Sequence[str] | None = None,
    expected_families: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Read a finite, duplicate-free reference file and validate all IDs."""
    try:
        document = json.loads(
            Path(path).read_text(encoding="utf-8"),
            object_pairs_hook=_reject_duplicate_keys,
            parse_constant=_reject_nonstandard_constant,
        )
    except (json.JSONDecodeError, OSError) as exc:
        raise ReferenceFormatError(f"cannot read numerical references from {path}: {exc}") from exc
    return validate_document(
        document,
        expected_case_ids=expected_case_ids,
        expected_families=expected_families,
    )


def verify_family_metadata(
    model: Any,
    expected: Mapping[str, Any],
    *,
    seed: int = SEED,
    device: torch.device | str | None = None,
) -> None:
    """Stop with environment context when a family profile cannot apply."""
    actual = family_metadata(model, seed=seed)
    compare_family_metadata(
        actual,
        expected,
        model_name=type(model).__name__,
        device=device or getattr(model, "device", "cpu"),
    )


def compare_family_metadata(
    actual: Mapping[str, Any],
    expected: Mapping[str, Any],
    *,
    model_name: str,
    device: torch.device | str,
) -> None:
    """Compare profile/config/state inventory with environment context on mismatch."""
    differences = {
        key: (expected.get(key), actual.get(key))
        for key in ("profile", "seed", "config")
        if expected.get(key) != actual.get(key)
    }
    expected_entries = expected.get("state_entries", {})
    actual_entries = actual["state_entries"]
    if expected_entries != actual_entries:
        differing_names = sorted(set(expected_entries) | set(actual_entries))
        differences["state_entries"] = {
            name: {"expected": expected_entries.get(name), "actual": actual_entries.get(name)}
            for name in differing_names
            if expected_entries.get(name) != actual_entries.get(name)
        }
    if differences:
        details = environment_details(device)
        raise ReferenceMismatch(
            f"{model_name} seeded numerical reference mismatch: {differences}; environment={details}"
        )


def _case_expectation(
    document: Mapping[str, Any], case_id: str
) -> tuple[Mapping[str, Any], Mapping[str, Any]]:
    """Resolve a case and its shared expectation, reporting unknown IDs clearly."""
    cases = document["cases"]
    try:
        case = cases[case_id]
    except KeyError as exc:
        raise ReferenceFormatError(f"unknown numerical reference case {case_id!r}") from exc
    expectation_id = case.get("expectation_id")
    try:
        expectation = document["expectations"][expectation_id]
    except KeyError as exc:
        raise ReferenceFormatError(f"{case_id}: unknown expectation ID {expectation_id!r}") from exc
    return case, expectation


def resolve_outputs(document: Mapping[str, Any], case_id: str) -> dict[str, Any]:
    """Return the named outputs of a case's direct expectation."""
    _, expectation = _case_expectation(document, case_id)
    return expectation["outputs"]


def _encoded_input_tensor(case_id: str, case: Mapping[str, Any], name: str) -> torch.Tensor | None:
    """Decode one named tensor input, returning None when that input is absent."""
    encoded = case["input"].get(name)
    if encoded is None:
        return None
    if encoded.get("kind") != "tensor":
        raise ReferenceFormatError(f"{case_id}.input.{name}: expected a tensor")
    return torch.tensor(encoded["values"], dtype=_TENSOR_DTYPES[encoded["dtype"]]).reshape(
        encoded["shape"]
    )


def _grouped_total(
    values: torch.Tensor, graph_index: torch.Tensor, graph_count: int
) -> torch.Tensor:
    """Accumulate atomwise values by graph in CPU float64 for diagnostics."""
    totals = torch.zeros(graph_count, dtype=torch.float64)
    if graph_index.numel():
        totals.scatter_add_(0, graph_index, values.detach().cpu().reshape(-1).to(torch.float64))
    return totals


def compare_to_case(
    actual: Mapping[str, torch.Tensor],
    document: Mapping[str, Any],
    case_id: str,
) -> dict[str, Any]:
    """Compare outputs elementwise and return independent float64 drift metrics."""
    case, expectation = _case_expectation(document, case_id)
    family = expectation["family"]
    expected_outputs = expectation["outputs"]
    tolerances = document["families"][family]["tolerances"]
    if set(actual) != set(expected_outputs):
        raise ReferenceMismatch(
            f"{case_id}: output names differ; expected={sorted(expected_outputs)}, "
            f"actual={sorted(actual)}"
        )
    metrics: dict[str, Any] = {}
    for name, tensor in actual.items():
        expected = expected_outputs[name]
        expected_shape = tuple(expected["shape"])
        expected_dtype = _OUTPUT_DTYPES[expected["dtype"]]
        if tuple(tensor.shape) != expected_shape or tensor.dtype != expected_dtype:
            raise ReferenceMismatch(
                f"{case_id}.{name}: expected shape/dtype={expected_shape}/{expected_dtype}, "
                f"actual={tuple(tensor.shape)}/{tensor.dtype}"
            )
        target = torch.tensor(
            expected["values"], dtype=expected_dtype, device=tensor.device
        ).reshape(expected_shape)
        if tensor.is_floating_point() and not bool(torch.isfinite(tensor).all()):
            raise ReferenceMismatch(f"{case_id}.{name}: actual output contains non-finite values")
        difference = tensor.detach().to(device="cpu", dtype=torch.float64) - target.detach().to(
            device="cpu", dtype=torch.float64
        )
        if difference.numel() == 0:
            rms = 0.0
            max_abs = 0.0
        else:
            rms = float(difference.square().mean().sqrt())
            max_abs = float(difference.abs().max())
        metrics[name] = {"rms": rms, "max_abs": max_abs}
        tolerance = tolerances[name]
        try:
            torch.testing.assert_close(
                tensor, target, atol=tolerance["atol"], rtol=tolerance["rtol"]
            )
        except AssertionError as exc:
            raise ReferenceMismatch(
                f"{case_id}.{name}: RMS={rms:.9g}, max_abs={max_abs:.9g}; {exc}"
            ) from exc

    conditioning_residuals: dict[str, dict[str, float]] = {}
    for output_name, condition_name in (("charges", "charge"), ("spin_charges", "spin")):
        if output_name not in actual:
            continue
        graph_index = _encoded_input_tensor(case_id, case, "batch_idx")
        condition = _encoded_input_tensor(case_id, case, condition_name)
        if graph_index is None or condition is None:
            raise ReferenceFormatError(
                f"{case_id}: {output_name} requires batch_idx and {condition_name} inputs"
            )
        graph_index = graph_index.reshape(-1).to(torch.long)
        output = actual[output_name]
        if output.ndim != 1 or output.numel() != graph_index.numel():
            raise ReferenceMismatch(
                f"{case_id}.{output_name}: per-atom output must match batch_idx shape"
            )
        encoded_expected = expected_outputs[output_name]
        expected_output = torch.tensor(
            encoded_expected["values"], dtype=_OUTPUT_DTYPES[encoded_expected["dtype"]]
        ).reshape(encoded_expected["shape"])
        graph_count = condition.numel()
        if graph_index.numel() and (
            int(graph_index.min()) < 0 or int(graph_index.max()) >= graph_count
        ):
            raise ReferenceFormatError(f"{case_id}: batch_idx is outside conditioning graph range")
        actual_totals = _grouped_total(output, graph_index, graph_count)
        expected_totals = _grouped_total(expected_output, graph_index, graph_count)
        expected_absolute_totals = _grouped_total(expected_output.abs(), graph_index, graph_count)
        counts = torch.bincount(graph_index, minlength=graph_count).to(torch.float64)
        tolerance = tolerances[output_name]
        aggregate_bound = counts * tolerance["atol"] + expected_absolute_totals * tolerance["rtol"]
        aggregate_error = (actual_totals - expected_totals).abs()
        if bool((aggregate_error > aggregate_bound).any()):
            raise ReferenceMismatch(
                f"{case_id}.{output_name}: per-graph totals differ from saved outputs; "
                f"actual={actual_totals.tolist()} expected={expected_totals.tolist()}"
            )
        residual = actual_totals - condition.reshape(-1).to(torch.float64)
        if residual.numel() == 0:
            residual_rms = 0.0
            residual_max = 0.0
        else:
            residual_rms = float(residual.square().mean().sqrt())
            residual_max = float(residual.abs().max())
        conditioning_residuals[output_name] = {"rms": residual_rms, "max_abs": residual_max}
    if conditioning_residuals:
        metrics["conditioning_target_residuals"] = conditioning_residuals
    return metrics


def environment_details(device: torch.device | str | None = None) -> dict[str, Any]:
    """Return compact runtime details used in mismatch and generation reports."""
    target = None if device is None else torch.device(device)
    distributions = {
        "nvalchemi_models": "nvalchemi-models",
        "numpy": "numpy",
        "cuequivariance": "cuequivariance",
        "cuequivariance_torch": "cuequivariance-torch",
        "warp_lang": "warp-lang",
        "nvalchemi_toolkit_ops": "nvalchemi-toolkit-ops",
    }
    versions: dict[str, str | None] = {"python": sys.version.split()[0], "torch": torch.__version__}
    versions["cuda_runtime"] = torch.version.cuda
    for key, distribution in distributions.items():
        try:
            versions[key] = importlib.metadata.version(distribution)
        except importlib.metadata.PackageNotFoundError:
            versions[key] = None
    details: dict[str, Any] = {
        "versions": versions,
        "device": None if target is None else str(target),
    }
    if target is not None and target.type == "cuda" and torch.cuda.is_available():
        index = torch.cuda.current_device() if target.index is None else target.index
        details["gpu"] = torch.cuda.get_device_name(index)
        details["capability"] = list(torch.cuda.get_device_capability(index))
        nvidia_smi = shutil.which("nvidia-smi")
        try:
            if nvidia_smi is None:
                raise FileNotFoundError("nvidia-smi is unavailable")
            # Fixed diagnostic argv invokes the driver-installed nvidia-smi; no shell is involved.
            driver = subprocess.run(  # noqa: S603
                [nvidia_smi, "--query-gpu=driver_version", "--format=csv,noheader"],
                check=True,
                capture_output=True,
                text=True,
                timeout=10,
            ).stdout.splitlines()
            details["driver"] = driver[index].strip() if index < len(driver) else None
        except (FileNotFoundError, subprocess.CalledProcessError, subprocess.TimeoutExpired):
            details["driver"] = None
    return details


def make_case(
    *,
    case_id: str,
    expectation_id: str,
    geometry_input_mode: str,
    batch: Mapping[str, Any],
    variant: str | None = None,
) -> dict[str, Any]:
    """Create one case with its complete canonical input mapping."""
    parts = case_id.split("/")
    if len(parts) not in {3, 4} or parts[1] != geometry_input_mode:
        raise ReferenceFormatError(f"{case_id}: case ID and geometry input mode disagree")
    expected_variant = parts[3] if len(parts) == 4 else None
    if expected_variant != variant:
        raise ReferenceFormatError(f"{case_id}: case ID and variant disagree")
    case = {
        "expectation_id": expectation_id,
        "geometry_input_mode": geometry_input_mode,
        "input": canonical_input_payload(batch),
    }
    if variant is not None:
        case["variant"] = variant
    return case


def make_expectation(
    *, family: str, scenario: str, outputs: Mapping[str, torch.Tensor]
) -> dict[str, Any]:
    """Create the shared output payload for one family/scenario expectation."""
    return {"family": family, "scenario": scenario, "outputs": output_payload(outputs)}


def load_outputs(document: Mapping[str, Any], case_id: str) -> dict[str, torch.Tensor]:
    """Materialize a case's expected outputs on CPU after validating its document."""
    payload = resolve_outputs(document, case_id)
    return {
        name: torch.tensor(value["values"], dtype=_OUTPUT_DTYPES[value["dtype"]]).reshape(
            value["shape"]
        )
        for name, value in payload.items()
    }
