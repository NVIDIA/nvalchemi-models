# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

"""Versioned identity for a validated native model payload."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from typing import Any

import torch

from nvalchemi_models.models._checkpoint import NativeEnvelope

_FINGERPRINT_VERSION = 1
_FINGERPRINT_ALGORITHM = "sha256"
_FINGERPRINT_DOMAIN = b"nvalchemi_models.qualified-payload"
_FINGERPRINT_FIELDS = {"algorithm", "digest", "version"}


def _payload_fingerprint(
    envelope: NativeEnvelope, tensors: Mapping[str, torch.Tensor]
) -> dict[str, object]:
    """Return a versioned digest over canonical metadata and tensor bytes.

    Provenance, tensor strides, device, and backing-storage details are excluded;
    named logical values and the validated native construction define the payload.
    """
    if set(tensors) != set(envelope.tensor_inventory):
        raise ValueError("payload tensors do not match the native checkpoint inventory")

    inventory: dict[str, dict[str, object]] = {}
    for name in sorted(envelope.tensor_inventory):
        entry = envelope.tensor_inventory[name]
        normalized: dict[str, object] = {
            "dtype": entry["dtype"],
            "kind": entry["kind"],
            "shape": list(entry["shape"]),
        }
        if entry["kind"] == "parameter":
            normalized["requires_grad"] = entry["requires_grad"]
        inventory[name] = normalized

    metadata = {
        "fingerprint_version": _FINGERPRINT_VERSION,
        "envelope_version": envelope.envelope_version,
        "model_type": envelope.model_type,
        "construction_version": envelope.construction_version,
        "construction": envelope.construction,
        "tensor_inventory": inventory,
    }
    encoded_metadata = json.dumps(
        metadata,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")

    digest = hashlib.sha256()
    _update_frame(digest, _FINGERPRINT_DOMAIN)
    _update_frame(digest, encoded_metadata)
    for name in sorted(envelope.tensor_inventory):
        tensor = tensors[name]
        if tensor.device.type != "cpu" or tensor.layout != torch.strided:
            raise ValueError("payload fingerprinting requires dense CPU tensors")
        raw = tensor.detach().contiguous().reshape(-1).view(torch.uint8).numpy()
        _update_frame(digest, name.encode("utf-8"))
        _update_frame(digest, memoryview(raw))

    return {
        "version": _FINGERPRINT_VERSION,
        "algorithm": _FINGERPRINT_ALGORITHM,
        "digest": digest.hexdigest(),
    }


def _is_valid_payload_fingerprint(value: object) -> bool:
    """Return whether a stored record uses the currently supported digest format."""
    if type(value) is not dict or set(value) != _FINGERPRINT_FIELDS:
        return False
    if type(value["version"]) is not int or value["version"] != _FINGERPRINT_VERSION:
        return False
    if value["algorithm"] != _FINGERPRINT_ALGORITHM:
        return False
    digest = value["digest"]
    return (
        isinstance(digest, str)
        and len(digest) == 64
        and all(character in "0123456789abcdef" for character in digest)
    )


def _update_frame(digest: Any, value: bytes | memoryview) -> None:
    """Add a length-prefixed field so adjacent values cannot alias encodings."""
    digest.update(len(value).to_bytes(8, byteorder="big"))
    digest.update(value)
